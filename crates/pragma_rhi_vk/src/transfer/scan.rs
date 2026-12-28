//! Two reusable headless scan slots. Each owns a private storage arena.
//! See decision #43 and the public consumer in tests/scan.rs.
use super::{Buffer, Device, Error, Mapping, NEXT, compute::Handles, next_id};
use ash::vk;

const WORDS: usize = 776;
const SIZE: u64 = 3104;
const TOTAL: u64 = SIZE + 12;

/// Hardware support for the closed integer profile.
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    /// Core uint32 storage atomics and 32-wide workgroups.
    pub atomics: bool,
    /// Compute subgroup arithmetic and election.
    pub subgroup: bool,
    /// Timestamps on the selected queue.
    pub timestamps: bool,
}

/// Explicit variant and application identity. Default selects the portable path.
/// ```
/// let request = pragma_rhi_vk::scan::Request { tick: 7, ..Default::default() };
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Request {
    /// Component identity.
    pub workload: u64,
    /// Source frame or simulation tick.
    pub tick: u64,
    /// Pass within this tick.
    pub pass: u32,
    /// Require subgroup acceleration for counting.
    pub subgroup: bool,
    /// Require asynchronous pass timing.
    pub timestamps: bool,
}
impl Request {
    /// Reject unavailable variants before reserving a slot.
    pub fn validate(self, c: Capabilities, n: usize) -> Result<(), Error> {
        if n > 256 || !c.atomics || self.subgroup && !c.subgroup || self.timestamps && !c.timestamps
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
/// Globally unique through device recovery. Cancel abandoned requests explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub struct Ticket(u64);
/// Exact exclusive scan and stable compaction of odd input words.
#[derive(Debug)]
pub struct Output {
    /// Original identity and selected variant.
    pub request: Request,
    /// First n words are the prefix sums.
    pub prefix: [u32; 256],
    /// First count words are the retained values.
    pub compact: [u32; 256],
    /// Number of retained values.
    pub count: u32,
    /// First retained index, or u32::MAX.
    pub min: u32,
    /// Last retained index, or zero.
    pub max: u32,
    /// Atomic compare-exchange indicator.
    pub any: u32,
    /// End-to-end GPU interval in nanoseconds, independent of host latency.
    pub nanos: Option<f64>,
}
#[derive(Default)]
pub(super) struct Slot {
    buffer: Option<Buffer>,
    profiles: [Profile; 2],
    pending: Option<(Ticket, Request)>,
    canceled: bool,
}
impl Slot {
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        for p in &mut self.profiles {
            p.destroy(r)
        }
        if let Some(b) = self.buffer.take() {
            b.destroy(r)
        }
    }
    fn profile(&self, subgroup: bool) -> &Profile {
        let [portable, wave] = &self.profiles;
        if subgroup { wave } else { portable }
    }
    fn ready(&self, r: &ash::Device) -> Result<bool, Error> {
        let (_, req) = self.pending.ok_or(Error::Invalid)?;
        self.profile(req.subgroup).ready(r)
    }
}
#[derive(Default)]
struct Profile {
    h: Handles,
    compact: vk::Pipeline,
    set: vk::DescriptorSet,
    query: vk::QueryPool,
    fence: vk::Fence,
    cmd: vk::CommandBuffer,
}
impl Profile {
    fn prepared(&self, timed: bool) -> bool {
        self.set != vk::DescriptorSet::null() && (!timed || self.query != vk::QueryPool::null())
    }
    #[allow(unsafe_code)]
    fn destroy(&mut self, r: &ash::Device) {
        let old = std::mem::take(self);
        // SAFETY: never submitted, fence signaled, or device drained/lost.
        // All handles belong to r. Partial construction leaves null handles.
        unsafe {
            r.destroy_fence(old.fence, None);
            r.destroy_query_pool(old.query, None);
            r.destroy_pipeline(old.compact, None);
        }
        old.h.destroy(r);
    }
    #[allow(unsafe_code)]
    fn ready(&self, r: &ash::Device) -> Result<bool, Error> {
        #[cfg(test)]
        {
            if super::fault(super::Fault::ScanDelay).is_err() {
                return Ok(false);
            }
            super::fault(super::Fault::ScanPoll)?;
        }
        // SAFETY: only called for a pending slot with a live submission fence.
        unsafe { Ok(r.get_fence_status(self.fence)?) }
    }
    #[allow(unsafe_code)]
    fn init(
        &mut self,
        (r, cache): (&ash::Device, vk::PipelineCache),
        family: u32,
        b: vk::Buffer,
        k: &crate::ScanKernel,
        timed: bool,
        builds: &mut u32,
    ) -> Result<(), Error> {
        let h = &mut self.h;
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let stage = vk::ShaderStageFlags::COMPUTE;
        // SAFETY: checked words for this profile, set 0 binding 0 spans
        // 776 aligned words in the slot's private live allocation. The slot
        // is idle, each profile owns its handles and the device pins both.
        let set = unsafe {
            if timed && self.query == vk::QueryPool::null() {
                self.query = r.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )?;
            }
            if self.set != vk::DescriptorSet::null() {
                return Ok(());
            }
            h.shader = r.create_shader_module(
                &vk::ShaderModuleCreateInfo::default().code(k.words()),
                None,
            )?;
            h.set = r.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(stage),
                ]),
                None,
            )?;
            h.layout = r.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[h.set]),
                None,
            )?;
            for (phase, target) in [(0u32, &mut h.pipeline), (1, &mut self.compact)] {
                let entries = [vk::SpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: 4,
                }];
                let data = phase.to_ne_bytes();
                let spec = vk::SpecializationInfo::default()
                    .map_entries(&entries)
                    .data(&data);
                let info = vk::ComputePipelineCreateInfo::default()
                    .layout(h.layout)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .module(h.shader)
                            .stage(stage)
                            .name(c"main")
                            .specialization_info(&spec),
                    );
                *builds = builds.saturating_add(1);
                let pipelines =
                    r.create_compute_pipelines(cache, &[info], None)
                        .map_err(|(partial, e)| {
                            for p in partial {
                                r.destroy_pipeline(p, None)
                            }
                            Error::from(e)
                        })?;
                *target = *pipelines.first().ok_or(Error::Invalid)?;
                #[cfg(test)]
                super::fault(super::Fault::ScanPipeline)?;
            }
            h.pool = r.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )?;
            self.cmd = *r
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(h.pool)
                        .command_buffer_count(1),
                )?
                .first()
                .ok_or(Error::Invalid)?;
            self.fence = r.create_fence(&vk::FenceCreateInfo::default(), None)?;
            h.descriptors = r.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)]),
                None,
            )?;
            let sets = r.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(h.descriptors)
                    .set_layouts(&[h.set]),
            )?;
            let set = *sets.first().ok_or(Error::Invalid)?;
            r.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(ty)
                    .buffer_info(&[vk::DescriptorBufferInfo::default().buffer(b).range(SIZE)])],
                &[],
            );
            set
        };

        self.set = set;
        Ok(())
    }
    #[allow(unsafe_code)]
    fn submit(
        &self,
        r: &ash::Device,
        queue: vk::Queue,
        groups: u32,
        b: vk::Buffer,
        timed: bool,
    ) -> Result<(), Error> {
        use vk::{AccessFlags as A, PipelineStageFlags as S};

        let cmd = self.cmd;
        let h = &self.h;
        let point = vk::PipelineBindPoint::COMPUTE;

        // SAFETY: private pool and fence are idle. Both reviewed phases share
        // one bounded binding. Copy the three generated words outside it before
        // indirect use. Slot ownership lasts through the fence or device teardown.
        unsafe {
            r.reset_fences(&[self.fence])?;
            r.reset_command_pool(h.pool, vk::CommandPoolResetFlags::empty())?;
            r.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
            if timed {
                r.cmd_reset_query_pool(cmd, self.query, 0, 2);
                r.cmd_write_timestamp(cmd, S::TOP_OF_PIPE, self.query, 0);
            }
            r.cmd_bind_descriptor_sets(cmd, point, h.layout, 0, &[self.set], &[]);
            r.cmd_bind_pipeline(cmd, point, h.pipeline);
            r.cmd_dispatch(cmd, groups, 1, 1);
            let barrier = |src, dst, read, write| {
                r.cmd_pipeline_barrier(
                    cmd,
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(read)
                        .dst_access_mask(write)],
                    &[],
                    &[],
                );
            };
            barrier(
                S::COMPUTE_SHADER,
                S::TRANSFER | S::COMPUTE_SHADER,
                A::SHADER_WRITE,
                A::TRANSFER_READ | A::SHADER_READ | A::SHADER_WRITE,
            );
            r.cmd_copy_buffer(
                cmd,
                b,
                b,
                &[vk::BufferCopy {
                    src_offset: 20,
                    dst_offset: SIZE,
                    size: 12,
                }],
            );
            barrier(
                S::TRANSFER,
                S::DRAW_INDIRECT | S::COMPUTE_SHADER,
                A::TRANSFER_WRITE,
                A::INDIRECT_COMMAND_READ,
            );
            r.cmd_bind_pipeline(cmd, point, self.compact);
            r.cmd_dispatch_indirect(cmd, b, SIZE);
            barrier(S::COMPUTE_SHADER, S::HOST, A::SHADER_WRITE, A::HOST_READ);
            if timed {
                r.cmd_write_timestamp(cmd, S::BOTTOM_OF_PIPE, self.query, 1);
            }
            r.end_command_buffer(cmd)?;
            r.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                self.fence,
            )?;
        }
        Ok(())
    }
    #[allow(unsafe_code)]
    fn output(
        &self,
        r: &ash::Device,
        buffer: &Buffer,
        request: Request,
        bits: u32,
        period: f32,
    ) -> Result<Output, Error> {
        let nanos = if request.timestamps {
            let mut pair = [0u64; 2];
            // SAFETY: signaled fence covers both writes to this live two-query pool.
            // The destination holds exactly two 64-bit results. Never request WAIT.
            unsafe {
                r.get_query_pool_results(self.query, 0, &mut pair, vk::QueryResultFlags::TYPE_64)?;
            }
            let [start, end] = pair;
            Some(elapsed(start, end, bits) as f64 * f64::from(period))
        } else {
            None
        };
        let mut words = [0; WORDS];
        buffer.access(r, 0, SIZE, Mapping::Read, |src| {
            for (word, bytes) in words.iter_mut().zip(src.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(*bytes);
            }
        })?;
        let (_, tail) = words.split_at(1);
        let [count, min, max, any, _, _, _, rest @ ..] = tail else {
            return Err(Error::Invalid);
        };
        let (_, results) = rest.split_at(256);
        let (prefix, compact) = results.split_at(256);
        Ok(Output {
            request,
            count: *count,
            min: *min,
            max: *max,
            any: *any,
            nanos,
            prefix: prefix.try_into().map_err(|_| Error::Invalid)?,
            compact: compact.try_into().map_err(|_| Error::Invalid)?,
        })
    }
}
fn elapsed(start: u64, end: u64, bits: u32) -> u64 {
    end.wrapping_sub(start)
        & u64::MAX
            .checked_shr(64u32.saturating_sub(bits))
            .unwrap_or(0)
}

fn dispatch(n: usize, limit: u32, storage: u32, offset: u64, bytes: u64) -> Result<u32, Error> {
    let groups = u32::try_from(n)
        .map_err(|_| Error::Invalid)?
        .div_ceil(32)
        .max(1);
    if n > 256
        || groups > limit
        || u64::from(storage) < SIZE
        || !offset.is_multiple_of(4)
        || offset < SIZE
        || offset.checked_add(12).is_none_or(|end| end > bytes)
    {
        return Err(Error::Invalid);
    }
    Ok(groups)
}
impl Device {
    pub(super) fn allocation_count(&self) -> usize {
        self.buffers
            .len()
            .saturating_add(self.scans.iter().filter(|s| s.buffer.is_some()).count())
            .saturating_add(self.dispatch.textures.images())
            .saturating_add(self.staging.allocations())
    }
    /// Bytes of device memory allocated and the number of allocations, destroyed resources that
    /// the GPU may still use and blocks for staged copies included.
    pub fn memory_use(&self) -> (u64, u64) {
        let bytes = self.accounts.total().saturating_add(self.staging.bytes());
        (bytes, self.allocation_count() as u64)
    }
    /// Query this queue's optional operations before choosing a variant.
    pub fn scan_capabilities(&self) -> Capabilities {
        let l = self.adapter.props.limits;
        Capabilities {
            atomics: l.max_compute_work_group_invocations >= 32
                && l.max_compute_work_group_size
                    .first()
                    .is_some_and(|x| *x >= 32)
                && u64::from(l.max_storage_buffer_range) >= SIZE,
            subgroup: self.adapter.wave,
            timestamps: self.adapter.bits > 0 && l.timestamp_compute_and_graphics != 0,
        }
    }
    /// Number of scan pipeline creation attempts in this epoch.
    pub fn scan_pipeline_builds(&self) -> u32 {
        self.scan_builds
    }
    fn retire_canceled_scans(&mut self) -> Result<(), Error> {
        for s in &mut self.scans {
            if s.canceled && s.ready(&self.raw)? {
                s.pending = None;
                s.canceled = false;
            }
        }
        Ok(())
    }
    /// Prepare both slots during loading. Existing variants remain usable
    /// after a failed addition. A timed variant also accepts untimed work.
    pub fn prepare_scan(&mut self, k: &crate::ScanKernel, timestamps: bool) -> Result<(), Error> {
        self.run(|d| {
            let req = Request {
                subgroup: k.subgroup(),
                timestamps,
                ..Default::default()
            };
            req.validate(d.scan_capabilities(), 0)?;
            d.retire_canceled_scans()?;
            if d.scans.iter().any(|s| s.pending.is_some()) {
                return Err(Error::Invalid);
            }
            for i in 0..d.scans.len() {
                if d.scans.get(i).ok_or(Error::Invalid)?.buffer.is_none() {
                    let (id, _) = d.allocate_with(TOTAL, false, true)?;
                    let b = d.buffers.remove(&id).ok_or(Error::Invalid)?;
                    d.scans.get_mut(i).ok_or(Error::Invalid)?.buffer = Some(b);
                }
                let slot = d.scans.get_mut(i).ok_or(Error::Invalid)?;
                let b = slot.buffer.as_ref().ok_or(Error::Invalid)?.raw;
                let profile = slot
                    .profiles
                    .get_mut(usize::from(k.subgroup()))
                    .ok_or(Error::Invalid)?;
                if profile.prepared(timestamps) {
                    continue;
                }
                if let Err(e) = profile.init(
                    (&d.raw, d.cache.raw),
                    d.adapter.family,
                    b,
                    k,
                    timestamps,
                    &mut d.scan_builds,
                ) {
                    if !profile.prepared(false) {
                        profile.destroy(&d.raw)
                    }
                    return Err(e);
                }
            }
            Ok(())
        })
    }
    /// Submit without waiting. None means both slots are occupied.
    pub fn submit_scan(&mut self, req: Request, input: &[u32]) -> Result<Option<Ticket>, Error> {
        self.run(|d| {
            req.validate(d.scan_capabilities(), input.len())?;
            if !d
                .scans
                .iter()
                .all(|s| s.profile(req.subgroup).prepared(req.timestamps))
            {
                return Err(Error::ScanUnprepared);
            }
            let l = d.adapter.props.limits;
            let groups = dispatch(
                input.len(),
                *l.max_compute_work_group_count
                    .first()
                    .ok_or(Error::Invalid)?,
                l.max_storage_buffer_range,
                SIZE,
                TOTAL,
            )?;
            d.retire_canceled_scans()?;
            let Some(index) = d.scans.iter().position(|s| s.pending.is_none()) else {
                return Ok(None);
            };
            let ticket = Ticket(next_id(&NEXT)?);
            let slot = d.scans.get_mut(index).ok_or(Error::Invalid)?;
            let buffer = slot.buffer.as_ref().ok_or(Error::Invalid)?;
            let n = input.len() as u32;
            buffer.access(&d.raw, 0, SIZE, Mapping::Write, |dst| {
                dst.fill(0);
                for (word, value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(
                    [n, 0, u32::MAX, 0, 0, 0, 0, 0]
                        .into_iter()
                        .chain(input.iter().copied()),
                ) {
                    *word = value.to_le_bytes();
                }
            })?;
            #[cfg(test)]
            super::fault(super::Fault::Submit)?;
            slot.profile(req.subgroup).submit(
                &d.raw,
                d.raw.queue().raw,
                groups,
                buffer.raw,
                req.timestamps,
            )?;
            slot.pending = Some((ticket, req));
            Ok(Some(ticket))
        })
    }
    /// Discard a timeout or cancellation. Only completion permits physical reuse.
    pub fn cancel_scan(&mut self, t: Ticket) -> Result<(), Error> {
        self.run(|d| {
            d.find_scan(t)?.canceled = true;
            Ok(())
        })
    }
    fn find_scan(&mut self, t: Ticket) -> Result<&mut Slot, Error> {
        self.scans
            .iter_mut()
            .find(|s| !s.canceled && s.pending.is_some_and(|(id, _)| id == t))
            .ok_or(Error::Invalid)
    }
    /// Consume once after a successful fence poll. None means still pending.
    pub fn poll_scan(&mut self, t: Ticket) -> Result<Option<Output>, Error> {
        self.run(|d| {
            let slot = d
                .scans
                .iter_mut()
                .find(|s| !s.canceled && s.pending.is_some_and(|(id, _)| id == t))
                .ok_or(Error::Invalid)?;
            if !slot.ready(&d.raw)? {
                return Ok(None);
            }
            let (_, req) = slot.pending.ok_or(Error::Invalid)?;
            let output = slot.profile(req.subgroup).output(
                &d.raw,
                slot.buffer.as_ref().ok_or(Error::Invalid)?,
                req,
                d.adapter.bits,
                d.adapter.props.limits.timestamp_period,
            )?;
            slot.pending = None;
            Ok(Some(output))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_variants() {
        assert_eq!(dispatch(0, 1, 3104, SIZE, TOTAL).ok(), Some(1));
        assert_eq!(dispatch(256, 8, 3104, SIZE, TOTAL).ok(), Some(8));
        for (n, limit, storage, offset, bytes) in [
            (257, 9, 3104, SIZE, TOTAL),
            (usize::MAX, 8, 3104, SIZE, TOTAL),
            (33, 1, 3104, SIZE, TOTAL),
            (1, 8, 3103, SIZE, TOTAL),
            (1, 8, 3104, SIZE, 3115),
            (1, 8, 3104, 3105, 3120),
            (1, 8, 3104, 3100, TOTAL),
            (1, 8, 3104, u64::MAX - 3, u64::MAX),
        ] {
            assert!(dispatch(n, limit, storage, offset, bytes).is_err());
        }
        let caps = Capabilities {
            atomics: true,
            ..Default::default()
        };
        assert!(Request::default().validate(caps, 0).is_ok());
        assert!(
            Request {
                subgroup: true,
                ..Default::default()
            }
            .validate(caps, 0)
            .is_err()
        );
        assert!(
            Request {
                timestamps: true,
                ..Default::default()
            }
            .validate(caps, 0)
            .is_err()
        );
        assert_eq!(elapsed(255, 1, 8), 2);
        assert_eq!(elapsed(1, 1, 64), 0);
    }
    #[test]
    #[ignore = "Vulkan hardware"]
    fn delayed_timeout_and_retry() -> Result<(), Error> {
        use super::super::{FAILURE, Fault};
        let mut d = crate::Loader::load()?
            .try_adapters()?
            .first()
            .ok_or(Error::Unavailable)?
            .open()?;
        let req = Request::default();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        let (k, _) = crate::load_scan(&root.join("slang"), &root.join("leaf-scan-cache"), false)
            .map_err(|_| Error::Invalid)?;
        FAILURE.set(Some(Fault::Bound));
        assert!(d.prepare_scan(&k, false).is_err());
        assert!(matches!(
            d.submit_scan(req, &[1]),
            Err(Error::ScanUnprepared)
        ));
        FAILURE.set(Some(Fault::ScanPipeline));
        assert!(d.prepare_scan(&k, false).is_err());
        assert_eq!(d.scan_pipeline_builds(), 1);
        assert!(matches!(
            d.submit_scan(req, &[1]),
            Err(Error::ScanUnprepared)
        ));
        d.prepare_scan(&k, false)?;
        assert_eq!(d.scan_pipeline_builds(), 5);
        FAILURE.set(Some(Fault::Submit));
        assert!(d.submit_scan(req, &[1]).is_err());
        let first = d.submit_scan(req, &[1])?.ok_or(Error::Invalid)?;
        let second = d.submit_scan(req, &[3])?.ok_or(Error::Invalid)?;
        let bytes = d.accounts.total();
        FAILURE.set(Some(Fault::ScanPoll));
        assert!(d.poll_scan(first).is_err());
        FAILURE.set(Some(Fault::ScanDelay));
        assert!(d.poll_scan(first)?.is_none());
        // Simulate an expired consumer deadline. Continue on CPU without waiting.
        d.cancel_scan(first)?;
        FAILURE.set(Some(Fault::ScanDelay));
        assert!(d.submit_scan(req, &[7])?.is_none());
        assert!(d.poll_scan(first).is_err());
        let start = std::time::Instant::now();
        loop {
            if let Some(done) = d.poll_scan(second)? {
                assert_eq!(done.compact.first(), Some(&3));
                assert!(done.nanos.is_none());
                break;
            }
            if start.elapsed().as_secs() > 10 {
                return Err(Error::Invalid);
            }
        }
        let replacement = d.submit_scan(req, &[7])?.ok_or(Error::Invalid)?;
        assert_ne!(first, replacement);
        assert_eq!(bytes, d.accounts.total());
        assert!(d.poll_scan(first).is_err());
        d.lose();
        assert!(matches!(d.poll_scan(replacement), Err(Error::Lost)));
        Ok(())
    }
}
