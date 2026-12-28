//! Where buffers live, and the staged copies that reach the ones the host does not map
//! (DECISIONS.md #67, #68). Queue writes to such a buffer go into bounded staging blocks and
//! are copied at the start of the next submission, or by the lane: a command buffer of the
//! leaf's own on the same queue, waited for at once, which signals its own timeline. The
//! caller's submission indices never move.
use super::{Buffer, Device, Error, Mapping, memory_type, select_memory};
use ash::vk;

/// Bytes of one staging block, and of the readback block.
pub(super) const BLOCK: u64 = 4 << 20;
/// Most upload blocks: 32 MiB. They and the readback block come on top of the limits
/// for buffers and textures, and stay until the device is dropped.
pub(super) const BLOCKS: usize = 8;
/// Most copies that wait for a submission; fewer in the unit tests, which reach the bound
/// under the validation layer.
const MAX_COPIES: usize = if cfg!(test) { 1024 } else { 65_536 };
/// Start of each write in its block: whole words, and more than most copy engines ask for.
const ALIGN: u64 = 16;

/// Which memory holds a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BufferMemory {
    /// Memory of the device, reached by staged copies only.
    Device,
    /// Memory of the device that the host can map as well.
    Shared,
    /// Memory of the host.
    Host,
}

/// Where a buffer lives and whether the host reads it through a cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Home {
    pub(super) memory: BufferMemory,
    pub(super) cached: bool,
}

/// How a new buffer's memory is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// The host maps it: the choice of DECISIONS #63.
    Mapped { non_coherent: bool, host_read: bool },
    /// The host does not map it: memory of the device first.
    Unmapped { host_read: bool },
}

fn usable(
    memory: &vk::PhysicalDeviceMemoryProperties,
) -> impl Iterator<Item = (u32, vk::MemoryPropertyFlags, u64)> {
    memory
        .memory_types
        .iter()
        .take(memory.memory_type_count as usize)
        .zip(0u32..32)
        .filter_map(|(t, i)| {
            let heap = memory
                .memory_heaps
                .iter()
                .take(memory.memory_heap_count as usize)
                .nth(t.heap_index as usize)?;
            Some((i, t.property_flags, heap.size))
        })
}

fn bits(types: impl Iterator<Item = u32>) -> u32 {
    types.fold(0, |bits, i| bits | 1u32.checked_shl(i).unwrap_or(0))
}

/// The memory types to try for a buffer the host does not map, in order; the second only when
/// the driver has no memory left in the first.
///
/// 1. Memory of the device. Where the largest heap of the device is visible to the host
///    (integrated GPUs, software drivers, a BAR over all of the memory) it is `Shared`, and an
///    idle buffer is written without a copy. A smaller visible heap is the BAR window of a
///    discrete GPU, a scarce resource, and is never taken.
/// 2. Memory of the host, slower for the GPU but correct.
pub(super) fn homes(
    memory: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    host_read: bool,
    share: bool,
) -> [Option<(u32, Home)>; 2] {
    use vk::MemoryPropertyFlags as F;
    let largest = usable(memory)
        .filter(|(_, flags, _)| flags.contains(F::DEVICE_LOCAL))
        .map(|(_, _, heap)| heap)
        .max()
        .unwrap_or(0);
    let of = |keep: &dyn Fn(F, u64) -> bool| vk::MemoryRequirements {
        memory_type_bits: req.memory_type_bits
            & bits(
                usable(memory)
                    .filter(|(_, flags, heap)| keep(*flags, *heap))
                    .map(|(i, _, _)| i),
            ),
        ..req
    };
    let home = |index: u32, kind: BufferMemory| {
        let cached =
            usable(memory).any(|(i, flags, _)| i == index && flags.contains(F::HOST_CACHED));
        (
            index,
            Home {
                memory: kind,
                cached,
            },
        )
    };
    let shared = of(&|flags, heap| flags.contains(F::DEVICE_LOCAL) && heap >= largest);
    let shared = share
        .then(|| memory_type(memory, shared, false, host_read).ok())
        .flatten()
        .map(|i| home(i, BufferMemory::Shared));
    let device = shared.or_else(|| {
        // Without sharing, host-visible memory of the largest heap is as good as any other.
        let hidden =
            of(&|flags, _| flags.contains(F::DEVICE_LOCAL) && !flags.contains(F::HOST_VISIBLE));
        let any = of(&|flags, heap| flags.contains(F::DEVICE_LOCAL) && heap >= largest);
        select_memory(memory, hidden, false, false)
            .or_else(|_| select_memory(memory, any, false, false))
            .ok()
            .map(|i| home(i, BufferMemory::Device))
    });
    let host = of(&|flags, heap| !flags.contains(F::DEVICE_LOCAL) || heap >= largest);
    let host = memory_type(memory, host, false, host_read)
        .ok()
        .map(|i| home(i, BufferMemory::Host));
    [device, host]
}

/// Whether buffers may be shared with the host. Off in tests of the staged path, which the
/// software driver's single memory type would otherwise never take: per thread in the unit
/// tests, for a whole build with `--cfg pragma_staging`.
pub(super) fn share() -> bool {
    #[cfg(test)]
    if DISCRETE.get() {
        return false;
    }
    !cfg!(pragma_staging)
}
#[cfg(test)]
thread_local! { pub(super) static DISCRETE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// The range of a buffer that waiting copies write, for the barrier between overlapping ones.
#[derive(Clone, Copy, Default)]
pub(super) struct Waiting {
    /// The batch the buffer has copies in; the device's current one while they wait.
    batch: u64,
    /// The copies since the last barrier the range covers.
    epoch: u64,
    start: u64,
    end: u64,
}

/// One waiting command: a copy out of a staging block, or a fill with zeros.
#[derive(Clone, Copy)]
struct Staged {
    /// Block and offset; zeros without one.
    source: Option<(usize, u64)>,
    buffer: u64,
    offset: u64,
    size: u64,
    /// An earlier command since the last barrier may write the same bytes.
    after: bool,
}

struct Block {
    buffer: Buffer,
    used: u64,
    /// Holds bytes no submission has taken yet.
    waiting: bool,
}

/// The leaf's own command buffer and timeline.
struct Lane {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    semaphore: vk::Semaphore,
    value: u64,
}

/// The staging side of a device.
pub(super) struct State {
    blocks: Vec<Block>,
    current: Option<usize>,
    commands: Vec<Staged>,
    readback: Option<Buffer>,
    lane: Option<Lane>,
    batch: u64,
    epoch: u64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            blocks: Vec::new(),
            current: None,
            commands: Vec::new(),
            readback: None,
            lane: None,
            // A buffer without copies has zero.
            batch: 1,
            epoch: 1,
        }
    }
}

impl State {
    /// Bytes of device memory this holds.
    pub(super) fn bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|b| &b.buffer)
            .chain(&self.readback)
            .fold(0, |sum, b| sum.saturating_add(b.bytes))
    }

    /// Allocations this holds, at most [`BLOCKS`] and one.
    pub(super) fn allocations(&self) -> usize {
        self.blocks
            .len()
            .saturating_add(usize::from(self.readback.is_some()))
    }

    /// Queue `command`, for which `wait_room` made room, and widen the buffer's range.
    fn push(&mut self, waiting: &mut Waiting, mut command: Staged) {
        let end = command.offset.saturating_add(command.size);
        let known = waiting.batch == self.batch && waiting.epoch == self.epoch;
        command.after = known && command.offset < waiting.end && waiting.start < end;
        if command.after {
            self.epoch = self.epoch.saturating_add(1);
        }
        let (start, end) = if known && !command.after {
            (waiting.start.min(command.offset), waiting.end.max(end))
        } else {
            (command.offset, end)
        };
        *waiting = Waiting {
            batch: self.batch,
            epoch: self.epoch,
            start,
            end,
        };
        self.commands.push(command);
    }

    #[allow(unsafe_code)]
    pub(super) fn destroy(&mut self, raw: &ash::Device) {
        for block in self.blocks.drain(..) {
            block.buffer.destroy(raw);
        }
        if let Some(buffer) = self.readback.take() {
            buffer.destroy(raw);
        }
        if let Some(lane) = self.lane.take() {
            // SAFETY: teardown after the queue drained, or construction failed before any
            // use. The pool frees its command buffer; null handles are allowed.
            unsafe {
                raw.destroy_command_pool(lane.pool, None);
                raw.destroy_semaphore(lane.semaphore, None);
            }
        }
    }
}

impl Device {
    /// Which memory holds a live buffer.
    pub fn buffer_memory(&self, id: u64) -> Option<BufferMemory> {
        self.get(id).ok().map(|b| b.home.memory)
    }

    fn waits(&self, b: &Buffer) -> bool {
        b.waiting.batch == self.staging.batch
    }

    /// Room for one more waiting command.
    pub(super) fn wait_room(&mut self) -> Result<(), Error> {
        if self.staging.commands.len() >= MAX_COPIES {
            self.run_lane(None)?;
        }
        self.staging
            .commands
            .try_reserve(1)
            .map_err(|_| Error::Memory(0))
    }

    /// Zero a new buffer before anything else touches it. `wait_room` was called.
    pub(super) fn stage_zeros(&mut self, b: &mut Buffer, id: u64) {
        let command = Staged {
            source: None,
            buffer: id,
            offset: 0,
            size: b.size.next_multiple_of(4),
            after: false,
        };
        self.staging.push(&mut b.waiting, command);
    }

    /// Whether the host may touch the buffer's own memory now: its last use retired and no
    /// staged copy waits for it.
    fn idle(&self, b: &Buffer) -> bool {
        b.last <= self.completed && !self.waits(b)
    }

    pub(super) fn write_inner(&mut self, id: u64, offset: u64, data: &[u8]) -> Result<(), Error> {
        let size = data.len() as u64;
        let b = self.get(id)?;
        b.check(offset, size)?;
        let direct = match b.home.memory {
            BufferMemory::Host => true,
            BufferMemory::Shared => self.idle(b),
            BufferMemory::Device => false,
        };
        if direct {
            self.ready(id, offset, size)?;
            return self
                .get(id)?
                .access(&self.raw, offset, size, Mapping::Write, |dst| {
                    dst.copy_from_slice(data)
                });
        }
        let mut offset = offset;
        let mut rest = data;
        while !rest.is_empty() {
            self.wait_room()?;
            let at = self.open_block()?;
            let block = self.staging.blocks.get_mut(at).ok_or(Error::Invalid)?;
            let start = block.used;
            let room = BLOCK.saturating_sub(start).min(rest.len() as u64);
            let (now, later) = rest.split_at_checked(room as usize).ok_or(Error::Invalid)?;
            block
                .buffer
                .access(&self.raw, start, room, Mapping::Write, |dst| {
                    dst.copy_from_slice(now)
                })?;
            block.used = start
                .saturating_add(room)
                .checked_next_multiple_of(ALIGN)
                .unwrap_or(BLOCK);
            block.waiting = true;
            let b = self.buffers.get_mut(&id).ok_or(Error::ForeignOwner)?;
            self.staging.push(
                &mut b.waiting,
                Staged {
                    source: Some((at, start)),
                    buffer: id,
                    offset,
                    size: room,
                    after: false,
                },
            );
            offset = offset.saturating_add(room);
            rest = later;
        }
        Ok(())
    }

    /// A block with room, not used by any submission. In order: the open one, a retired one,
    /// a new one up to the bound; then wait for the oldest in flight, or send what waits.
    fn open_block(&mut self) -> Result<usize, Error> {
        if let Some(at) = self.staging.current
            && self.staging.blocks.get(at).is_some_and(|b| b.used < BLOCK)
        {
            return Ok(at);
        }
        let mut found = self.retired_block();
        if found.is_none() && !self.staging.blocks.is_empty() {
            self.poll(None)?;
            found = self.retired_block();
        }
        if found.is_none() && self.staging.blocks.len() < BLOCKS {
            let grown = self.add_block();
            match grown {
                Ok(at) => found = Some(at),
                // Without the memory for another block the existing ones have to do.
                Err(Error::Memory(_) | Error::Limit { .. }) if !self.staging.blocks.is_empty() => {}
                Err(e) => return Err(e),
            }
        }
        if found.is_none() {
            let oldest = self
                .staging
                .blocks
                .iter()
                .filter(|b| !b.waiting)
                .map(|b| b.buffer.last)
                .min();
            match oldest {
                Some(index) => {
                    self.poll(Some(index))?;
                }
                None => self.run_lane(None)?,
            }
            found = self.retired_block();
        }
        let at = found.ok_or(Error::Memory(BLOCK))?;
        self.staging.blocks.get_mut(at).ok_or(Error::Invalid)?.used = 0;
        self.staging.current = Some(at);
        Ok(at)
    }

    fn retired_block(&self) -> Option<usize> {
        self.staging
            .blocks
            .iter()
            .position(|b| !b.waiting && b.buffer.last <= self.completed)
    }

    fn add_block(&mut self) -> Result<usize, Error> {
        self.staging
            .blocks
            .try_reserve(1)
            .map_err(|_| Error::Memory(BLOCK))?;
        let buffer = self.staging_buffer(vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        self.staging.blocks.push(Block {
            buffer,
            used: 0,
            waiting: false,
        });
        Ok(self.staging.blocks.len().saturating_sub(1))
    }

    fn staging_buffer(
        &mut self,
        usage: vk::BufferUsageFlags,
        host_read: bool,
    ) -> Result<Buffer, Error> {
        #[cfg(test)]
        super::fault(super::Fault::Staging)?;
        self.check_count()?;
        let place = Place::Mapped {
            non_coherent: false,
            host_read,
        };
        Ok(self.make_buffer(BLOCK, usage, place, false)?.0)
    }

    pub(super) fn read_inner(&mut self, id: u64, offset: u64, size: u64) -> Result<Vec<u8>, Error> {
        let b = self.get(id)?;
        b.check(offset, size)?;
        let (home, waits) = (b.home, self.waits(b));
        let mut out = Vec::new();
        out.try_reserve_exact(size as usize)
            .map_err(|_| Error::Memory(size))?;
        // Uncached memory of the device reads slower through a mapping than by a copy.
        let direct = match home.memory {
            BufferMemory::Host => true,
            BufferMemory::Shared => home.cached,
            BufferMemory::Device => false,
        };
        if direct {
            if waits {
                self.run_lane(None)?;
            }
            self.ready(id, offset, size)?;
            self.get(id)?
                .access(&self.raw, offset, size, Mapping::Read, |src| {
                    out.extend_from_slice(src)
                })?;
            return Ok(out);
        }
        if self.staging.readback.is_none() && size > 0 {
            let buffer = self.staging_buffer(vk::BufferUsageFlags::TRANSFER_DST, true)?;
            self.staging.readback = Some(buffer);
        }
        let mut done = 0u64;
        while done < size {
            let part = size.saturating_sub(done).min(BLOCK);
            self.run_lane(Some((id, offset.saturating_add(done), part)))?;
            self.staging
                .readback
                .as_ref()
                .ok_or(Error::Invalid)?
                .access(&self.raw, 0, part, Mapping::Read, |src| {
                    out.extend_from_slice(src)
                })?;
            done = done.saturating_add(part);
        }
        Ok(out)
    }

    /// Record the waiting copies ahead of everything else in `cmd`. Nothing is recorded, and
    /// no barrier, without any.
    ///
    /// # Safety
    /// `cmd` belongs to this device and is recording outside a render pass. When it is
    /// submitted to this device's queue, [`Device::staged_sent`] must be told, or the lane
    /// waited for, before any buffer or block it uses is released.
    #[allow(unsafe_code)]
    pub(super) unsafe fn record_staged(&self, cmd: vk::CommandBuffer) -> Result<(), Error> {
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        if self.staging.commands.is_empty() {
            return Ok(());
        }
        // SAFETY: per the contract. Every range was checked when its write was accepted;
        // blocks live until teardown and hold these bytes until `staged_sent`. A buffer that
        // was released meanwhile is skipped: nobody can see its bytes. The first dependency
        // covers all earlier work on the queue, so no copy overtakes a submission that still
        // reads or writes the buffer; the last covers everything after, on the queue and the
        // host. Copies that may overlap have a dependency between them.
        unsafe {
            let transfer = A::TRANSFER_READ | A::TRANSFER_WRITE;
            self.order(
                cmd,
                (P::ALL_COMMANDS, A::MEMORY_WRITE),
                (P::TRANSFER, transfer),
            );
            for command in &self.staging.commands {
                if command.after {
                    self.order(
                        cmd,
                        (P::TRANSFER, A::TRANSFER_WRITE),
                        (P::TRANSFER, A::TRANSFER_WRITE),
                    );
                }
                let Ok(target) = self.get(command.buffer) else {
                    continue;
                };
                match command.source {
                    Some((block, offset)) => {
                        let block = self.staging.blocks.get(block).ok_or(Error::Invalid)?;
                        self.raw.cmd_copy_buffer(
                            cmd,
                            block.buffer.raw,
                            target.raw,
                            &[vk::BufferCopy {
                                src_offset: offset,
                                dst_offset: command.offset,
                                size: command.size,
                            }],
                        );
                    }
                    None => {
                        self.raw
                            .cmd_fill_buffer(cmd, target.raw, command.offset, command.size, 0)
                    }
                }
            }
            self.order(
                cmd,
                (P::TRANSFER, A::TRANSFER_WRITE),
                (
                    P::ALL_COMMANDS | P::HOST,
                    A::MEMORY_READ | A::MEMORY_WRITE | A::HOST_READ | A::HOST_WRITE,
                ),
            );
        }
        Ok(())
    }

    /// A global dependency.
    ///
    /// # Safety
    /// `cmd` belongs to this device and is recording outside a render pass, and each access
    /// belongs to one of its stages.
    #[allow(unsafe_code)]
    unsafe fn order(
        &self,
        cmd: vk::CommandBuffer,
        from: (vk::PipelineStageFlags, vk::AccessFlags),
        to: (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(from.1)
            .dst_access_mask(to.1)];
        // SAFETY: per the contract; the borrowed barrier lives through the call.
        unsafe {
            self.raw.cmd_pipeline_barrier(
                cmd,
                from.0,
                to.0,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// The queue accepted the recorded copies. They retire with submission `index`, or have
    /// retired already with zero.
    pub(super) fn staged_sent(&mut self, index: u64) {
        if self.staging.commands.is_empty() {
            return;
        }
        for command in self.staging.commands.drain(..) {
            if let Some(b) = self.buffers.get_mut(&command.buffer)
                && !b.dead
            {
                b.last = b.last.max(index);
            }
        }
        for block in &mut self.staging.blocks {
            if std::mem::take(&mut block.waiting) {
                block.buffer.last = index;
            }
        }
        self.staging.current = None;
        self.staging.batch = self.staging.batch.saturating_add(1);
        self.staging.epoch = self.staging.epoch.saturating_add(1);
    }

    /// Submit the waiting copies now, and with `read` a copy of that range into the readback
    /// block after them; wait for both. The caller's timeline does not move.
    #[allow(unsafe_code)]
    fn run_lane(&mut self, read: Option<(u64, u64, u64)>) -> Result<(), Error> {
        use vk::{AccessFlags as A, PipelineStageFlags as P};
        self.ensure_lane()?;
        let lane = self.staging.lane.as_ref().ok_or(Error::Invalid)?;
        let (pool, cmd, semaphore) = (lane.pool, lane.cmd, lane.semaphore);
        let value = lane.value.checked_add(1).ok_or(Error::Invalid)?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let signals = [semaphore];
        let values = [value];
        let commands = [cmd];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let info = vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        // SAFETY: the lane is idle: every earlier use was waited for below, or ended the
        // epoch. `record_staged` gets a recording command buffer outside a pass, and its uses
        // end before this function returns. The read range was checked by the caller, lies in
        // the source and fits the readback block, which only this lane writes and nobody maps
        // now; one dependency orders it after everything before it, one before the host. The
        // queue is exclusive, the signal value increases, arrays live through the calls.
        unsafe {
            self.raw
                .reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            self.raw.begin_command_buffer(cmd, &begin)?;
            self.record_staged(cmd)?;
            if let Some((id, offset, size)) = read {
                let source = self.get(id)?.raw;
                let target = self.staging.readback.as_ref().ok_or(Error::Invalid)?.raw;
                self.order(
                    cmd,
                    (P::ALL_COMMANDS, A::MEMORY_WRITE),
                    (P::TRANSFER, A::TRANSFER_READ | A::TRANSFER_WRITE),
                );
                self.raw.cmd_copy_buffer(
                    cmd,
                    source,
                    target,
                    &[vk::BufferCopy {
                        src_offset: offset,
                        dst_offset: 0,
                        size,
                    }],
                );
                self.order(
                    cmd,
                    (P::TRANSFER, A::TRANSFER_WRITE),
                    (P::HOST, A::HOST_READ),
                );
            }
            self.raw.end_command_buffer(cmd)?;
            #[cfg(test)]
            super::fault(super::Fault::Lane)?;
            self.raw
                .queue_submit(self.raw.queue().raw, &[info], vk::Fence::null())?;
        }
        if let Some(lane) = &mut self.staging.lane {
            lane.value = value;
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&signals)
            .values(&values);
        // SAFETY: the signal was accepted by this live device; arrays live through the wait.
        let waited = unsafe { self.raw.wait_semaphores(&wait, u64::MAX) };
        #[cfg(test)]
        let waited = waited.and(
            super::fault(super::Fault::LaneWait).map_err(|_| vk::Result::ERROR_OUT_OF_HOST_MEMORY),
        );
        // Without the wait the lane, the blocks and the buffers may be in use for good.
        waited.map_err(|_| Error::Lost)?;
        self.staged_sent(0);
        self.poll(None).map(|_| ())
    }

    #[allow(unsafe_code)]
    fn ensure_lane(&mut self) -> Result<(), Error> {
        if self.staging.lane.is_some() {
            return Ok(());
        }
        let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.adapter.family);
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let signal = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let mut lane = Lane {
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            semaphore: vk::Semaphore::null(),
            value: 0,
        };
        // SAFETY: the family of this device's queue, timelines enabled at creation, one
        // primary buffer from the new exclusive pool. A partial lane is destroyed unused.
        let made = unsafe {
            (|| {
                lane.pool = self.raw.create_command_pool(&info, None)?;
                lane.semaphore = self.raw.create_semaphore(&signal, None)?;
                let alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(lane.pool)
                    .command_buffer_count(1);
                let made = self.raw.allocate_command_buffers(&alloc)?;
                lane.cmd = *made.first().ok_or(Error::Invalid)?;
                Ok::<_, Error>(())
            })()
        };
        if let Err(e) = made {
            // SAFETY: never used; null handles are allowed.
            unsafe {
                self.raw.destroy_command_pool(lane.pool, None);
                self.raw.destroy_semaphore(lane.semaphore, None);
            }
            return Err(e);
        }
        self.staging.lane = Some(lane);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{FAILURE, Fault, SLOTS, Transfer};
    use super::*;
    use crate::{BufferUse, Command};
    use vk::MemoryPropertyFlags as F;

    const LOCAL: F = F::DEVICE_LOCAL;
    const PLAIN: F = F::from_raw(F::HOST_VISIBLE.as_raw() | F::HOST_COHERENT.as_raw());
    const CACHED: F = F::from_raw(PLAIN.as_raw() | F::HOST_CACHED.as_raw());

    fn table(types: &[(F, u32)], heaps: &[u64]) -> vk::PhysicalDeviceMemoryProperties {
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: types.len() as u32,
            memory_heap_count: heaps.len() as u32,
            ..Default::default()
        };
        for (heap, size) in props.memory_heaps.iter_mut().zip(heaps) {
            heap.size = *size;
        }
        for (t, (flags, heap)) in props.memory_types.iter_mut().zip(types) {
            t.property_flags = *flags;
            t.heap_index = *heap;
        }
        props
    }
    fn chosen(
        props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        bits: u32,
        host_read: bool,
    ) -> [Option<(u32, BufferMemory)>; 2] {
        let req = vk::MemoryRequirements {
            size,
            memory_type_bits: bits,
            ..Default::default()
        };
        homes(props, req, host_read, true).map(|h| h.map(|(i, h)| (i, h.memory)))
    }

    #[test]
    fn each_kind_of_device_has_its_memory() {
        use BufferMemory::{Device as Own, Host, Shared};
        // A discrete GPU with a 256 MiB window: the window is never taken.
        let window = table(
            &[
                (F::empty(), 1),
                (LOCAL, 0),
                (PLAIN, 1),
                (CACHED, 1),
                (LOCAL | PLAIN, 2),
            ],
            &[1024, 4096, 256],
        );
        let expect = |host| [Some((1, Own)), Some((host, Host))];
        assert_eq!(chosen(&window, 64, 0b11111, false), expect(2));
        assert_eq!(chosen(&window, 64, 0b11111, true), expect(3));
        // Too large for the device, or the window all that is left.
        assert_eq!(
            chosen(&window, 2048, 0b11111, false),
            [None, Some((2, Host))]
        );
        assert_eq!(chosen(&window, 64, 0b10000, false), [None, None]);
        // The window reaches all of the memory.
        let whole = table(
            &[(LOCAL, 0), (PLAIN, 1), (LOCAL | PLAIN, 0), (CACHED, 1)],
            &[1024, 4096],
        );
        assert_eq!(
            chosen(&whole, 64, 0b1111, false),
            [Some((2, Shared)), Some((1, Host))]
        );
        assert_eq!(
            chosen(&whole, 64, 0b0001, false),
            [Some((0, Own)), None],
            "a buffer the shared type does not take"
        );
        // One heap for both, with and without a cache.
        let unified = table(&[(LOCAL | PLAIN, 0), (LOCAL | CACHED, 0)], &[4096]);
        assert_eq!(
            chosen(&unified, 64, 0b11, false),
            [Some((0, Shared)), Some((0, Host))]
        );
        assert_eq!(
            chosen(&unified, 64, 0b11, true),
            [Some((1, Shared)), Some((1, Host))]
        );
        // Sharing off: staged even there.
        let req = vk::MemoryRequirements {
            size: 64,
            memory_type_bits: 0b11,
            ..Default::default()
        };
        let [first, _] = homes(&unified, req, false, false);
        assert_eq!(first.map(|(_, h)| h.memory), Some(Own));
    }

    #[test]
    fn overlapping_writes_get_a_dependency() {
        let mut s = State::default();
        let (mut a, mut b) = (Waiting::default(), Waiting::default());
        let mut put = |w: &mut Waiting, offset, size| {
            s.push(
                w,
                Staged {
                    source: None,
                    buffer: 1,
                    offset,
                    size,
                    after: false,
                },
            );
            s.commands.last().is_some_and(|c| c.after)
        };
        assert!(!put(&mut a, 0, 16));
        assert!(!put(&mut b, 0, 16), "another buffer");
        assert!(!put(&mut a, 16, 16), "next to it");
        assert!(put(&mut a, 8, 4));
        assert!(!put(&mut a, 0, 8), "that dependency covers the first copy");
        assert!(!put(&mut b, 0, 16), "and the other buffer's");
        assert!(put(&mut b, 4, 4));
        assert!(put(&mut b, 7, 1));
    }

    /// A device of the first adapter, whose unmapped buffers are staged or shared.
    fn device(discrete: bool) -> Result<Device, Error> {
        DISCRETE.set(discrete);
        let a = crate::Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?;
        eprintln!("{a:?} discrete={discrete}");
        a.open()
    }
    fn buffer(d: &mut Device, size: u64) -> Result<u64, Error> {
        d.allocate_buffer(size, BufferUse::new(true, false, false))
    }
    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    /// Reports where this adapter puts each kind of buffer.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn placement() -> Result<(), Error> {
        let mut d = device(false)?;
        let mut read = BufferUse::new(true, false, false);
        read.host_read = true;
        let mapped = BufferUse {
            mapped: true,
            ..Default::default()
        };
        for (name, usage) in [
            ("storage", BufferUse::new(true, false, false)),
            ("uniform", BufferUse::new(false, true, false)),
            ("indirect", BufferUse::new(false, false, true)),
            ("storage, read back", read),
            ("mapped", mapped),
        ] {
            let id = d.allocate_buffer(65536, usage)?;
            let home = d.get(id)?.home;
            eprintln!("placement {name}: {home:?}");
            assert_eq!(home.memory == BufferMemory::Host, usage.mapped);
        }
        let id = d.allocate(64)?;
        assert_eq!(d.buffer_memory(id), Some(BufferMemory::Host));
        d.release(id);
        assert_eq!(d.buffer_memory(id), None);
        Ok(())
    }

    /// Every step of a long random sequence leaves the bytes a naive model has: writes that
    /// overlap, submissions of both kinds between them, rejected and refused ones, reads, and
    /// buffers destroyed with writes waiting.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn bytes_match_a_model() -> Result<(), Error> {
        const SIZES: [u64; 4] = [64, 256, 1022, 40_000];
        for discrete in [true, false] {
            let mut d = device(discrete)?;
            let mut ids = Vec::new();
            let mut model: Vec<Vec<u8>> = Vec::new();
            for size in SIZES {
                ids.push(buffer(&mut d, size)?);
                model.push(vec![0; size as usize]);
            }
            let mut state = 0x9e37_79b9_u64;
            let mut next = |below: u64| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.checked_rem(below).unwrap_or(0)
            };
            let mut index = 0u64;
            for step in 0..4000u32 {
                let a = next(4) as usize;
                let b = (a.saturating_add(1).saturating_add(next(3) as usize)) % 4;
                let (Some(&ia), Some(&ib), Some(&sa), Some(&sb)) =
                    (ids.get(a), ids.get(b), SIZES.get(a), SIZES.get(b))
                else {
                    return Err(Error::Invalid);
                };
                match next(16) {
                    0..=7 => {
                        // Any byte range, not only words.
                        let offset = next(sa);
                        let n = next(sa.saturating_sub(offset).min(300).saturating_add(1)) as usize;
                        let data = bytes(n, step as u8);
                        d.write(ia, offset, &data)?;
                        let at = offset as usize;
                        model
                            .get_mut(a)
                            .and_then(|m| m.get_mut(at..at.saturating_add(n)))
                            .ok_or(Error::Invalid)?
                            .copy_from_slice(&data);
                    }
                    8..=12 => {
                        let whole = sa.min(sb) & !3;
                        let x = next(whole) & !3;
                        let n = (next(whole.saturating_sub(x)) & !3).max(4);
                        let kind = next(6);
                        let result = match kind {
                            0 => {
                                FAILURE.set(Some(Fault::Submit));
                                d.submit(
                                    &[Transfer::Copy(ia, x, ib, 0, n)],
                                    index.saturating_add(1),
                                )
                            }
                            1 => d.submit(
                                &[Transfer::Copy(ia, x, ib, 0, n), Transfer::Clear(ib, 1, 4)],
                                index.saturating_add(1),
                            ),
                            2 | 3 => d.submit(
                                &[Transfer::Copy(ia, x, ib, 0, n)],
                                index.saturating_add(1),
                            ),
                            _ => d.submit_commands(
                                &[Command::Copy(ia, x, ib, 0, n)],
                                &[],
                                index.saturating_add(1),
                            ),
                        };
                        if kind < 2 {
                            assert!(result.is_err());
                            continue;
                        }
                        result?;
                        index = index.saturating_add(1);
                        let (x, n) = (x as usize, n as usize);
                        let part = model
                            .get(a)
                            .and_then(|m| m.get(x..x.saturating_add(n)))
                            .ok_or(Error::Invalid)?
                            .to_vec();
                        model
                            .get_mut(b)
                            .and_then(|m| m.get_mut(..n))
                            .ok_or(Error::Invalid)?
                            .copy_from_slice(&part);
                    }
                    13 => {
                        d.release(ia);
                        assert!(d.write(ia, 0, &[1]).is_err());
                        let made = buffer(&mut d, sa)?;
                        if let (Some(id), Some(m)) = (ids.get_mut(a), model.get_mut(a)) {
                            *id = made;
                            m.fill(0);
                        }
                    }
                    14 => {
                        d.poll(None)?;
                    }
                    _ => {
                        let offset = next(sa);
                        let n = next(sa.saturating_sub(offset));
                        let at = offset as usize;
                        let end = at.saturating_add(n as usize);
                        assert_eq!(
                            Some(d.read(ia, offset, n)?.as_slice()),
                            model.get(a).and_then(|m| m.get(at..end)),
                            "step {step}"
                        );
                    }
                }
            }
            for ((id, size), m) in ids.iter().zip(SIZES).zip(&model) {
                assert_eq!(&d.read(*id, 0, size)?, m);
            }
            assert_eq!(d.staging.lane.is_some(), discrete || index > 0);
        }
        Ok(())
    }

    /// A write behind a submission that still reads the buffer does not reach back into it.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn a_write_does_not_overtake_a_submission() -> Result<(), Error> {
        const N: u64 = 8 << 20;
        for discrete in [true, false] {
            let mut d = device(discrete)?;
            let source = buffer(&mut d, N)?;
            let (first, second) = (buffer(&mut d, N)?, buffer(&mut d, N)?);
            d.write(source, 0, &vec![1; N as usize])?;
            d.submit(&[Transfer::Copy(source, 0, first, 0, N)], 1)?;
            d.write(source, 0, &vec![2; N as usize])?;
            d.write(source, N / 2, &[3; 4])?;
            d.submit(&[Transfer::Copy(source, 0, second, 0, N)], 2)?;
            assert!(d.read(first, 0, N)?.iter().all(|b| *b == 1));
            let got = d.read(second, 0, N)?;
            let (low, high) = got.split_at((N / 2) as usize);
            assert!(low.iter().all(|b| *b == 2));
            assert_eq!(high.first_chunk(), Some(&[3u8, 3, 3, 3, 2, 2, 2, 2]));
        }
        Ok(())
    }

    /// Writes in every frame need one block per submission in flight and one to fill, and the
    /// list of copies does not grow.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn frames_reuse_their_blocks() -> Result<(), Error> {
        let mut d = device(true)?;
        let (a, b) = (buffer(&mut d, 65536)?, buffer(&mut d, 65536)?);
        let held = d.accounts.total();
        let mut settled = None;
        for frame in 1..=200u64 {
            for i in 0..64u64 {
                d.write(a, i.saturating_mul(1024), &[frame as u8; 512])?;
            }
            d.submit(&[Transfer::Copy(a, 0, b, 0, 65536)], frame)?;
            assert!(d.staging.blocks.len() <= SLOTS.saturating_add(1));
            let capacity = d.staging.commands.capacity();
            assert_eq!(*settled.get_or_insert(capacity), capacity);
        }
        assert_eq!(d.accounts.total(), held, "staging has its own bound");
        assert_eq!(d.read(b, 63 << 10, 4)?, [200; 4]);
        Ok(())
    }

    /// A write and a read beyond all blocks together, and more copies than may wait.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn the_bounds_hold() -> Result<(), Error> {
        let mut d = device(true)?;
        let size = BLOCK.saturating_mul(BLOCKS as u64).saturating_add(12_345);
        let id = buffer(&mut d, size)?;
        let data = bytes(size as usize, 5);
        d.write(id, 0, &data)?;
        assert_eq!(d.staging.blocks.len(), BLOCKS);
        assert!(d.read(id, 0, size)? == data);
        assert_eq!(d.submitted, 0, "the caller's timeline stands still");
        let small = buffer(&mut d, 4)?;
        for i in 0..=MAX_COPIES {
            d.write(small, 0, &(i as u32).to_le_bytes())?;
            assert!(d.staging.commands.len() <= MAX_COPIES);
        }
        assert_eq!(d.read(small, 0, 4)?, (MAX_COPIES as u32).to_le_bytes());
        assert!(d.staging.blocks.len() <= BLOCKS);
        // Every block belongs to a submission: the next write waits for the oldest.
        let part = vec![9; (BLOCK as usize).saturating_mul(4)];
        for index in 1..=6 {
            d.write(id, 0, &part)?;
            d.submit(&[], index)?;
        }
        assert_eq!(d.staging.blocks.len(), BLOCKS);
        Ok(())
    }

    /// A buffer destroyed while its writes wait gives its memory back at once.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn destruction_with_writes_waiting() -> Result<(), Error> {
        let mut d = device(true)?;
        let keep = buffer(&mut d, 64)?;
        let held = d.accounts.total();
        let gone = buffer(&mut d, 1 << 20)?;
        d.write(gone, 0, &[1; 64])?;
        d.write(keep, 0, &[2; 64])?;
        d.write(gone, 0, &[3; 64])?;
        d.write(keep, 0, &[4; 32])?;
        d.release(gone);
        assert_eq!(d.accounts.total(), held);
        d.submit(&[], 1)?;
        assert_eq!(d.read(keep, 0, 64)?, [[4; 32], [2; 32]].concat());
        // And one that a submission uses stays until then.
        let used = buffer(&mut d, 64)?;
        d.write(used, 0, &[5; 64])?;
        d.submit(&[Transfer::Copy(used, 0, keep, 0, 64)], 2)?;
        d.write(used, 0, &[6; 64])?;
        d.release(used);
        d.submit(&[], 3)?;
        assert_eq!(d.read(keep, 0, 64)?, [5; 64]);
        assert_eq!(d.accounts.total(), held);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn failures_are_typed_and_change_nothing() -> Result<(), Error> {
        for discrete in [true, false] {
            let mut d = device(discrete)?;
            // No device memory left: memory of the host, zeroed and usable.
            FAILURE.set(Some(Fault::DeviceMemory));
            let id = buffer(&mut d, 64)?;
            assert_eq!(d.buffer_memory(id), Some(BufferMemory::Host));
            assert_eq!(d.read(id, 0, 64)?, [0; 64]);
            d.write(id, 0, &[1; 8])?;
            assert_eq!(d.read(id, 0, 8)?, [1; 8]);
            d.release(id);
            FAILURE.set(Some(Fault::Bound));
            assert!(buffer(&mut d, 64).is_err());
            assert_eq!(d.accounts.total(), 0);
            let most = d.adapter.limits().max_buffer_size;
            assert!(buffer(&mut d, most.saturating_add(1)).is_err());
        }
        let mut d = device(true)?;
        let id = buffer(&mut d, 64)?;
        FAILURE.set(Some(Fault::Staging));
        assert!(matches!(d.write(id, 0, &[1; 4]), Err(Error::Memory(0))));
        d.write(id, 0, &[2; 4])?;
        assert!(d.write(id, 62, &[1; 4]).is_err());
        FAILURE.set(Some(Fault::Staging));
        assert!(matches!(d.read(id, 0, 4), Err(Error::Memory(0))));
        FAILURE.set(Some(Fault::Lane));
        assert!(matches!(d.read(id, 0, 4), Err(Error::Memory(0))));
        assert_eq!(d.read(id, 0, 8)?, [2, 2, 2, 2, 0, 0, 0, 0]);
        assert!(!d.is_lost());
        // Nobody knows whether the copy ended: the epoch does.
        FAILURE.set(Some(Fault::LaneWait));
        assert!(matches!(d.read(id, 0, 4), Err(Error::Lost)));
        assert!(d.is_lost());
        let mut d = device(true)?;
        let id = buffer(&mut d, 64)?;
        FAILURE.set(Some(Fault::Flush));
        assert!(matches!(d.write(id, 0, &[1; 4]), Err(Error::Flush(-1))));
        assert!(d.is_lost());
        Ok(())
    }
}
