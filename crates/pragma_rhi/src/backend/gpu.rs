//! The wgpu backend (DECISIONS.md #8). No wgpu type leaves this module through the public API.
//!
//! wgpu reports most failures asynchronously, through error scopes; every creation runs inside
//! an out-of-memory and a validation scope and turns what they caught into an [`RhiError`]. The
//! uncaptured-error handler is replaced, because wgpu's default one panics. Error scopes are
//! per thread in wgpu, so a pipeline compiled on a blocking-pool thread gets its own scopes
//! there.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use super::{
    Batch, BufRegion, ComputeOp, MapFlag, MapMode, Op, RenderOp, TexRegion, convert, wgpu_of,
};
use crate::binding::BindGroupLayoutEntry;
use crate::pipeline::{ComputeKey, RenderKey};
use crate::surface::{
    CompositeAlphaMode, PresentMode, SurfaceCapabilities, SurfaceConfiguration, SurfaceError,
};
use crate::{Backend, BufferInfo, Limits, RhiError, SamplerInfo, TextureInfo, TextureViewInfo};

/// What a creation on any thread needs: the device and its loss flag. Cheap to clone (wgpu's
/// device is reference-counted), `Send` and `Sync`.
#[derive(Clone)]
pub(crate) struct GpuContext {
    device: wgpu::Device,
    lost: Arc<AtomicBool>,
}

impl GpuContext {
    pub(crate) fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    /// Runs `create` inside error scopes and maps what they caught.
    fn scoped<R>(
        &self,
        bytes: u64,
        create: impl FnOnce(&wgpu::Device) -> R,
    ) -> Result<R, RhiError> {
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = create(&self.device);
        let validation = pollster::block_on(validation.pop());
        let oom = pollster::block_on(oom.pop());
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        if oom.is_some() {
            return Err(RhiError::OutOfMemory { bytes });
        }
        match validation {
            None => Ok(value),
            Some(wgpu::Error::Validation { description, .. }) => {
                Err(RhiError::backend(description))
            }
            Some(other) => Err(RhiError::backend(other.to_string())),
        }
    }

    /// Compiles a render pipeline from its validated cache key.
    pub(crate) fn compile_render(
        &self,
        label: Option<&str>,
        layout: &wgpu::PipelineLayout,
        vertex: &wgpu::ShaderModule,
        fragment: Option<&wgpu::ShaderModule>,
        key: &RenderKey,
    ) -> Result<wgpu::RenderPipeline, RhiError> {
        let attributes: Vec<Vec<wgpu::VertexAttribute>> = key
            .buffers
            .iter()
            .map(|buffer| {
                buffer
                    .attributes
                    .iter()
                    .map(|attribute| wgpu::VertexAttribute {
                        format: convert::vertex_format(attribute.format),
                        offset: attribute.offset,
                        shader_location: attribute.shader_location,
                    })
                    .collect()
            })
            .collect();
        let buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = key
            .buffers
            .iter()
            .zip(&attributes)
            .map(|(buffer, attributes)| {
                Some(wgpu::VertexBufferLayout {
                    array_stride: buffer.array_stride,
                    step_mode: convert::step_mode(buffer.step_mode),
                    attributes,
                })
            })
            .collect();
        let targets: Vec<Option<wgpu::ColorTargetState>> = key
            .fragment
            .as_ref()
            .map(|fragment| {
                fragment
                    .targets
                    .iter()
                    .map(|target| target.as_ref().map(convert::color_target))
                    .collect()
            })
            .unwrap_or_default();
        let fragment_state = match (fragment, &key.fragment) {
            (Some(module), Some(fragment)) => Some(wgpu::FragmentState {
                module,
                entry_point: Some(&fragment.stage.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &targets,
            }),
            _ => None,
        };
        let desc = wgpu::RenderPipelineDescriptor {
            label,
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: vertex,
                entry_point: Some(&key.vertex.entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            primitive: convert::primitive(&key.primitive),
            depth_stencil: key.depth_stencil.as_ref().map(convert::depth_stencil),
            multisample: convert::multisample(&key.multisample),
            fragment: fragment_state,
            multiview_mask: None,
            cache: None,
        };
        self.scoped(0, |device| device.create_render_pipeline(&desc))
    }

    /// Compiles a compute pipeline from its validated cache key.
    pub(crate) fn compile_compute(
        &self,
        label: Option<&str>,
        layout: &wgpu::PipelineLayout,
        module: &wgpu::ShaderModule,
        key: &ComputeKey,
    ) -> Result<wgpu::ComputePipeline, RhiError> {
        let desc = wgpu::ComputePipelineDescriptor {
            label,
            layout: Some(layout),
            module,
            entry_point: Some(&key.stage.entry_point),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        };
        self.scoped(0, |device| device.create_compute_pipeline(&desc))
    }
}

pub(crate) struct GpuDevice {
    context: GpuContext,
    adapter: wgpu::Adapter,
    queue: wgpu::Queue,
    backend: Backend,
    /// The last of our submission indices whose work the GPU has finished; written by
    /// `on_submitted_work_done` callbacks, which run inside a device poll.
    completed: Arc<AtomicU64>,
    /// Our submission index and wgpu's, for every submission not known to be complete.
    pending: VecDeque<(u64, wgpu::SubmissionIndex)>,
    /// Pass timestamp storage, once enabled (DECISIONS.md #47).
    timing: Option<GpuTiming>,
    /// Test hook: the next `execute` submits, then reports an error, as a failed scope does.
    #[cfg(test)]
    pub(crate) fail_execute: bool,
    /// Test hook: how the next timestamp readback fails.
    #[cfg(test)]
    pub(crate) fail_map: FailMap,
}

/// A failure injected into the next timestamp readback.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum FailMap {
    #[default]
    No,
    /// The buffer maps, but the callback reports a failure.
    Mapped,
    /// No mapping is requested and the callback reports a failure, leaving the buffer idle as
    /// a failed mapping does.
    Idle,
}

/// Query sets and readback buffers for a fixed ring of timed submissions.
struct GpuTiming {
    period_ns: f32,
    max_passes: u32,
    slots: Vec<GpuSlot>,
}

/// One timed submission's timestamps: two per pass, resolved and copied to a mappable buffer.
struct GpuSlot {
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    read: wgpu::Buffer,
    flag: MapFlag,
    /// Passes timed in the last submission using this slot.
    used: u32,
}

/// Hands out timestamp query pairs to passes in recording order.
struct PassTimer<'a> {
    queries: Option<&'a wgpu::QuerySet>,
    next: u32,
    max: u32,
}

impl PassTimer<'_> {
    /// The query pair of the next pass, while queries remain.
    fn next(&mut self) -> Option<(&wgpu::QuerySet, u32, u32)> {
        let queries = self.queries?;
        if self.next >= self.max {
            return None;
        }
        let begin = self.next.checked_mul(2)?;
        self.next = self.next.checked_add(1)?;
        Some((queries, begin, begin.checked_add(1)?))
    }
}

impl core::fmt::Debug for GpuDevice {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuDevice")
            .field("backend", &self.backend)
            .field("lost", &self.is_lost())
            .finish_non_exhaustive()
    }
}

/// Maps a wgpu backend to ours; `None` for backends this crate does not enable.
pub(crate) fn map_backend(backend: wgpu::Backend) -> Option<Backend> {
    match backend {
        wgpu::Backend::Vulkan => Some(Backend::Vulkan),
        wgpu::Backend::Dx12 => Some(Backend::Dx12),
        _ => None,
    }
}

/// A resource bound to a bind group entry, resolved to its wgpu object.
pub(crate) enum GpuBinding<'a> {
    Buffer {
        buffer: &'a wgpu::Buffer,
        offset: u64,
        size: core::num::NonZeroU64,
    },
    Sampler(&'a wgpu::Sampler),
    TextureView(&'a wgpu::TextureView),
}

impl GpuDevice {
    pub(crate) fn request(
        adapter: &wgpu::Adapter,
        backend: Backend,
        label: Option<&str>,
        limits: &Limits,
        features: crate::DeviceFeatures,
    ) -> Result<Self, RhiError> {
        // The adapter's own limits are always requestable; ours narrow the ones we validate.
        let mut required_limits = adapter.limits();
        limits.apply_to_wgpu(&mut required_limits);
        let desc = wgpu::DeviceDescriptor {
            label,
            required_limits,
            required_features: features.to_wgpu(),
            ..wgpu::DeviceDescriptor::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc))
            .map_err(|err| RhiError::backend(err.to_string()))?;
        let lost = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&lost);
        device.set_device_lost_callback(move |_reason, _message| {
            flag.store(true, Ordering::Release);
        });
        // Every operation runs in error scopes; anything that still escapes is dropped instead
        // of hitting wgpu's default handler, which panics.
        device.on_uncaptured_error(Arc::new(|_error: wgpu::Error| {}));
        Ok(Self {
            context: GpuContext { device, lost },
            adapter: adapter.clone(),
            queue,
            backend,
            completed: Arc::new(AtomicU64::new(0)),
            pending: VecDeque::new(),
            timing: None,
            #[cfg(test)]
            fail_execute: false,
            #[cfg(test)]
            fail_map: FailMap::No,
        })
    }

    pub(crate) const fn backend(&self) -> Backend {
        self.backend
    }

    pub(crate) const fn context(&self) -> &GpuContext {
        &self.context
    }

    pub(crate) fn is_lost(&self) -> bool {
        self.context.is_lost()
    }

    pub(crate) fn lose(&mut self) {
        self.context.device.destroy();
        self.context.lost.store(true, Ordering::Release);
    }

    pub(crate) fn create_buffer(
        &self,
        label: Option<&str>,
        info: &BufferInfo,
    ) -> Result<wgpu::Buffer, RhiError> {
        let desc = wgpu::BufferDescriptor {
            label,
            size: info.size,
            usage: convert::buffer_usages(info.usage),
            mapped_at_creation: false,
        };
        self.context
            .scoped(info.size, |device| device.create_buffer(&desc))
    }

    pub(crate) fn create_texture(
        &self,
        label: Option<&str>,
        info: &TextureInfo,
        bytes: u64,
    ) -> Result<wgpu::Texture, RhiError> {
        let desc = wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width: info.size.width,
                height: info.size.height,
                depth_or_array_layers: info.size.depth_or_array_layers,
            },
            mip_level_count: info.mip_level_count,
            sample_count: info.sample_count,
            dimension: convert::texture_dimension(info.dimension),
            format: convert::texture_format(info.format),
            usage: convert::texture_usages(info.usage),
            view_formats: &[],
        };
        self.context
            .scoped(bytes, |device| device.create_texture(&desc))
    }

    pub(crate) fn create_texture_view(
        &self,
        label: Option<&str>,
        texture: &wgpu::Texture,
        info: &TextureViewInfo,
    ) -> Result<wgpu::TextureView, RhiError> {
        let desc = wgpu::TextureViewDescriptor {
            label,
            format: Some(convert::texture_format(info.format)),
            dimension: Some(convert::view_dimension(info.dimension)),
            usage: None,
            aspect: convert::texture_aspect(info.aspect),
            base_mip_level: info.base_mip_level,
            mip_level_count: Some(info.mip_level_count),
            base_array_layer: info.base_array_layer,
            array_layer_count: Some(info.array_layer_count),
        };
        self.context.scoped(0, |_| texture.create_view(&desc))
    }

    pub(crate) fn create_sampler(
        &self,
        label: Option<&str>,
        info: &SamplerInfo,
    ) -> Result<wgpu::Sampler, RhiError> {
        let [u, v, w] = info.address_modes;
        let [lod_min_clamp, lod_max_clamp] = info.lod_clamp;
        let desc = wgpu::SamplerDescriptor {
            label,
            address_mode_u: convert::address_mode(u),
            address_mode_v: convert::address_mode(v),
            address_mode_w: convert::address_mode(w),
            mag_filter: convert::filter_mode(info.mag_filter),
            min_filter: convert::filter_mode(info.min_filter),
            mipmap_filter: convert::mipmap_filter_mode(info.mipmap_filter),
            lod_min_clamp,
            lod_max_clamp,
            compare: info.compare.map(convert::compare_function),
            anisotropy_clamp: info.anisotropy_clamp,
            border_color: None,
        };
        self.context
            .scoped(0, |device| device.create_sampler(&desc))
    }

    /// Hands a module naga has already validated to wgpu as IR (DECISIONS.md #13).
    pub(crate) fn create_shader_module(
        &self,
        label: Option<&str>,
        module: &naga::Module,
    ) -> Result<wgpu::ShaderModule, RhiError> {
        let desc = wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Naga(Cow::Owned(module.clone())),
        };
        self.context
            .scoped(0, |device| device.create_shader_module(desc))
    }

    pub(crate) fn create_bind_group_layout(
        &self,
        label: Option<&str>,
        entries: &[BindGroupLayoutEntry],
    ) -> Result<wgpu::BindGroupLayout, RhiError> {
        let entries: Vec<wgpu::BindGroupLayoutEntry> = entries
            .iter()
            .map(convert::bind_group_layout_entry)
            .collect();
        let desc = wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &entries,
        };
        self.context
            .scoped(0, |device| device.create_bind_group_layout(&desc))
    }

    pub(crate) fn create_bind_group(
        &self,
        label: Option<&str>,
        layout: &wgpu::BindGroupLayout,
        entries: &[(u32, GpuBinding<'_>)],
    ) -> Result<wgpu::BindGroup, RhiError> {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = entries
            .iter()
            .map(|(binding, resource)| wgpu::BindGroupEntry {
                binding: *binding,
                resource: match *resource {
                    GpuBinding::Buffer {
                        buffer,
                        offset,
                        size,
                    } => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset,
                        size: Some(size),
                    }),
                    GpuBinding::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
                    GpuBinding::TextureView(view) => wgpu::BindingResource::TextureView(view),
                },
            })
            .collect();
        let desc = wgpu::BindGroupDescriptor {
            label,
            layout,
            entries: &entries,
        };
        self.context
            .scoped(0, |device| device.create_bind_group(&desc))
    }

    pub(crate) fn create_pipeline_layout(
        &self,
        label: Option<&str>,
        groups: &[&wgpu::BindGroupLayout],
    ) -> Result<wgpu::PipelineLayout, RhiError> {
        let groups: Vec<Option<&wgpu::BindGroupLayout>> =
            groups.iter().copied().map(Some).collect();
        let desc = wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &groups,
            immediate_size: 0,
        };
        self.context
            .scoped(0, |device| device.create_pipeline_layout(&desc))
    }

    // -- queue ----------------------------------------------------------------------------

    /// Encodes every validated command buffer and submits them in order, inside error scopes,
    /// as our submission `index`. A probe receives the recording and queue submission times;
    /// with a slot, the first passes of the caller's buffers (from `probe.first`) write
    /// timestamps, which the last command buffer resolves and copies. The copy is mapped only
    /// after the submission succeeded, for [`Self::read_timestamps`].
    pub(crate) fn execute(
        &mut self,
        batches: &[Batch<'_>],
        index: u64,
        probe: Option<&mut crate::timing::Probe>,
    ) -> Result<(), RhiError> {
        self.pending
            .try_reserve(1)
            .map_err(|_| RhiError::OutOfMemory { bytes: 16 })?;
        let slot_index = probe.as_ref().and_then(|probe| probe.slot);
        let first = probe.as_ref().map_or(0, |probe| probe.first);
        if let Some(slot) = slot_index {
            self.reset_timestamps(slot);
        }
        let timed = slot_index.and_then(|slot| {
            let timing = self.timing.as_ref()?;
            Some((timing.slots.get(slot)?, timing.max_passes))
        });
        let measure = probe.is_some();
        #[cfg(test)]
        let fail = core::mem::take(&mut self.fail_execute);
        let queue = &self.queue;
        let completed = &self.completed;
        let (submission, used, record, submit) = self.context.scoped(0, |device| {
            let start = measure.then(std::time::Instant::now);
            let mut buffers = Vec::new();
            buffers
                .try_reserve_exact(batches.len())
                .map_err(|_| RhiError::OutOfMemory {
                    bytes: batches.len() as u64,
                })?;
            let mut timer = PassTimer {
                queries: None,
                next: 0,
                max: timed.map_or(0, |(_, max)| max),
            };
            let last = batches.len().checked_sub(1);
            for (position, batch) in batches.iter().enumerate() {
                // Uploads precede the caller's buffers and are never timed.
                timer.queries = timed
                    .filter(|_| position >= first)
                    .map(|(slot, _)| &slot.queries);
                let mut encoder = device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: batch.label });
                for op in &batch.ops {
                    encode(&mut encoder, batch, op, &mut timer)?;
                }
                // Resolve in the last buffer: no extra encoder per submission.
                if Some(position) == last
                    && let Some((slot, _)) = timed.filter(|_| timer.next > 0)
                {
                    let used = timer.next;
                    encoder.resolve_query_set(
                        &slot.queries,
                        0..used.saturating_mul(2),
                        &slot.resolve,
                        0,
                    );
                    let bytes = u64::from(used).saturating_mul(16);
                    encoder.copy_buffer_to_buffer(&slot.resolve, 0, &slot.read, 0, Some(bytes));
                }
                buffers.push(encoder.finish());
            }
            let recorded = measure.then(std::time::Instant::now);
            let submission = queue.submit(buffers);
            let submitted = measure.then(std::time::Instant::now);
            let completed = Arc::clone(completed);
            queue.on_submitted_work_done(move || {
                completed.fetch_max(index, Ordering::AcqRel);
            });
            #[cfg(test)]
            if fail {
                return Err(RhiError::backend("injected execute failure"));
            }
            let span = |from: Option<std::time::Instant>, to: Option<std::time::Instant>| {
                from.zip(to)
                    .map(|(from, to)| to.saturating_duration_since(from))
            };
            Ok::<_, RhiError>((
                submission,
                timer.next,
                span(start, recorded),
                span(recorded, submitted),
            ))
        })??;
        if let Some(probe) = probe {
            probe.record = record;
            probe.queue = submit;
            probe.timed = used;
        }
        #[cfg(test)]
        let fail_map = core::mem::take(&mut self.fail_map);
        // Map only once the submission is accepted: a failed one leaves the slot idle.
        if let (Some(slot), Some(timing)) = (slot_index, self.timing.as_mut())
            && let Some(slot) = timing.slots.get_mut(slot)
            && used > 0
        {
            slot.used = used;
            let flag = slot.flag.clone();
            #[cfg(test)]
            if fail_map == FailMap::Idle {
                flag.resolve(false);
                self.pending.push_back((index, submission));
                return Ok(());
            }
            #[cfg(test)]
            let ok = fail_map == FailMap::No;
            #[cfg(not(test))]
            let ok = true;
            slot.read
                .slice(..u64::from(used).saturating_mul(16))
                .map_async(wgpu::MapMode::Read, move |result| {
                    flag.resolve(ok && result.is_ok());
                });
        }
        self.pending.push_back((index, submission));
        Ok(())
    }

    /// Returns a slot to idle: unmaps its readback if a mapping was requested and forgets
    /// its pass count. Errors of the unmap are absorbed by an error scope.
    pub(crate) fn reset_timestamps(&mut self, slot: usize) {
        let Some(entry) = self
            .timing
            .as_mut()
            .and_then(|timing| timing.slots.get_mut(slot))
        else {
            return;
        };
        if entry.used > 0 {
            let read = &entry.read;
            // Unmapping also aborts a pending mapping. An unmapped buffer (a failed mapping)
            // reports NotMapped, which the scope absorbs.
            let _ = self.context.scoped(0, |_| read.unmap());
        }
        entry.used = 0;
        entry.flag.reset();
    }

    /// What this device measures, given that it was created with timestamp queries.
    pub(crate) fn timestamp_support(&self) -> crate::TimestampSupport {
        if self
            .context
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            crate::TimestampSupport::Measured {
                period_ns: self.queue.get_timestamp_period(),
            }
        } else {
            crate::TimestampSupport::Unsupported
        }
    }

    /// Creates `slots` query sets of `2 * max_passes` timestamps with their resolve and
    /// readback buffers, replacing earlier ones.
    pub(crate) fn enable_timestamps(
        &mut self,
        max_passes: u32,
        slots: u32,
    ) -> Result<(), RhiError> {
        let crate::TimestampSupport::Measured { period_ns } = self.timestamp_support() else {
            return Err(RhiError::backend("the device has no timestamp queries"));
        };
        let queries = max_passes.saturating_mul(2);
        let bytes = u64::from(queries).saturating_mul(8);
        let mut ring = Vec::new();
        ring.try_reserve_exact(slots as usize)
            .map_err(|_| RhiError::OutOfMemory {
                bytes: u64::from(slots),
            })?;
        for _ in 0..slots {
            let set = self.context.scoped(0, |device| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("pass timestamps"),
                    ty: wgpu::QueryType::Timestamp,
                    count: queries,
                })
            })?;
            let buffer = |usage| {
                self.context.scoped(bytes, |device| {
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("pass timestamps"),
                        size: bytes,
                        usage,
                        mapped_at_creation: false,
                    })
                })
            };
            ring.push(GpuSlot {
                queries: set,
                resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC)?,
                read: buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST)?,
                flag: MapFlag::default(),
                used: 0,
            });
        }
        self.timing = Some(GpuTiming {
            period_ns,
            max_passes,
            slots: ring,
        });
        Ok(())
    }

    /// Converts a finished slot's timestamps into pass times and returns the slot to idle;
    /// `Ok(false)` while the readback is still mapping. `passes` lists the timed passes first,
    /// in recording order. A failed mapping marks them [`PassTime::Missed`](crate::PassTime::Missed).
    pub(crate) fn read_timestamps(
        &mut self,
        slot: usize,
        passes: &mut [crate::PassTiming],
    ) -> Result<bool, RhiError> {
        let timing = self
            .timing
            .as_ref()
            .ok_or_else(|| RhiError::backend("timestamps are not enabled"))?;
        let entry = timing
            .slots
            .get(slot)
            .ok_or_else(|| RhiError::backend("unknown timestamp slot"))?;
        let used = entry.used as usize;
        let period_ns = timing.period_ns;
        match entry.flag.state() {
            _ if used == 0 => {}
            super::MapState::Pending => return Ok(false),
            super::MapState::Failed => {
                for pass in passes.iter_mut().take(used) {
                    pass.time = crate::PassTime::Missed;
                }
            }
            super::MapState::Ready => {
                let bytes = u64::from(entry.used).saturating_mul(16);
                match entry.read.get_mapped_range(..bytes) {
                    Ok(view) => {
                        let pairs = view.as_chunks::<16>().0;
                        for (pass, pair) in passes.iter_mut().zip(pairs).take(used) {
                            let (begin, end) = pair.split_at(8);
                            pass.time = match (<[u8; 8]>::try_from(begin), <[u8; 8]>::try_from(end))
                            {
                                (Ok(begin), Ok(end)) => crate::timing::pass_time(
                                    u64::from_le_bytes(begin),
                                    u64::from_le_bytes(end),
                                    period_ns,
                                ),
                                _ => crate::PassTime::Missed,
                            };
                        }
                    }
                    Err(_) => {
                        for pass in passes.iter_mut().take(used) {
                            pass.time = crate::PassTime::Missed;
                        }
                    }
                }
            }
        }
        self.reset_timestamps(slot);
        Ok(true)
    }

    /// The allocator's view of device memory, where wgpu sub-allocates.
    pub(crate) fn memory_report(&self) -> Option<crate::MemoryReport> {
        let report = self.context.device.generate_allocator_report()?;
        Some(crate::MemoryReport {
            allocated: report.total_allocated_bytes,
            reserved: report.total_reserved_bytes,
            allocations: report.allocations.len() as u64,
            blocks: report.blocks.len() as u64,
        })
    }

    /// Learns what the GPU finished; with `wait`, first blocks until our submission `wait` (or
    /// the last one before it) is done. Returns the last finished submission.
    pub(crate) fn poll(&mut self, wait: Option<u64>) -> Result<u64, RhiError> {
        let target = wait.and_then(|index| {
            self.pending
                .iter()
                .take_while(|(ours, _)| *ours <= index)
                .last()
                .cloned()
        });
        let poll = match &target {
            Some((_, submission)) => wgpu::PollType::Wait {
                submission_index: Some(submission.clone()),
                timeout: None,
            },
            None => wgpu::PollType::Poll,
        };
        let polled = self.context.device.poll(poll);
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        polled.map_err(|err| RhiError::backend(err.to_string()))?;
        if let Some((index, _)) = target {
            // A submission waited for is done, whether or not its callback has run yet.
            self.completed.fetch_max(index, Ordering::AcqRel);
        }
        let completed = self.completed.load(Ordering::Acquire);
        while self
            .pending
            .front()
            .is_some_and(|(index, _)| *index <= completed)
        {
            self.pending.pop_front();
        }
        Ok(completed)
    }

    /// Blocks until every pending buffer mapping has resolved.
    pub(crate) fn wait_for_maps(&self) -> Result<(), RhiError> {
        let polled = self
            .context
            .device
            .poll(wgpu::PollType::wait_indefinitely());
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        polled
            .map(|_| ())
            .map_err(|err| RhiError::backend(err.to_string()))
    }

    // -- mapped staging -------------------------------------------------------------------

    /// A buffer created mapped, for the CPU to write before its first use.
    pub(crate) fn create_mapped_buffer(
        &self,
        label: Option<&str>,
        info: &BufferInfo,
    ) -> Result<wgpu::Buffer, RhiError> {
        let desc = wgpu::BufferDescriptor {
            label,
            size: info.size,
            usage: convert::buffer_usages(info.usage),
            mapped_at_creation: true,
        };
        self.context
            .scoped(info.size, |device| device.create_buffer(&desc))
    }

    /// Writes into a mapped range; `offset` is a multiple of 8, the length a multiple of 4.
    pub(crate) fn write_mapped(
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RhiError> {
        let end = offset.saturating_add(data.len() as u64);
        let mut view = buffer
            .get_mapped_range_mut(offset..end)
            .map_err(|err| RhiError::backend(err.to_string()))?;
        if view.len() != data.len() {
            return Err(RhiError::backend("a mapped range of the wrong length"));
        }
        view.copy_from_slice(data);
        Ok(())
    }

    /// Reads a mapped range.
    pub(crate) fn read_mapped(
        buffer: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, RhiError> {
        buffer
            .get_mapped_range(offset..offset.saturating_add(size))
            .map(|view| view.to_vec())
            .map_err(|err| RhiError::backend(err.to_string()))
    }

    /// Starts mapping a range; `flag` resolves inside a later poll.
    pub(crate) fn map_async(
        &self,
        buffer: &wgpu::Buffer,
        mode: MapMode,
        offset: u64,
        size: u64,
        flag: &MapFlag,
    ) -> Result<(), RhiError> {
        let mode = match mode {
            MapMode::Read => wgpu::MapMode::Read,
            MapMode::Write => wgpu::MapMode::Write,
        };
        let flag = flag.clone();
        self.context.scoped(0, |_| {
            buffer.map_async(mode, offset..offset.saturating_add(size), move |result| {
                flag.resolve(result.is_ok());
            });
        })
    }

    // -- surfaces -------------------------------------------------------------------------

    pub(crate) fn surface_capabilities(
        &self,
        surface: &GpuSurface,
    ) -> Result<SurfaceCapabilities, RhiError> {
        surface.capabilities(&self.adapter)
    }

    pub(crate) fn configure_surface(
        &self,
        surface: &wgpu::Surface<'_>,
        config: &SurfaceConfiguration,
    ) -> Result<(), RhiError> {
        let config = wgpu::SurfaceConfiguration {
            usage: convert::texture_usages(config.usage),
            format: convert::texture_format(config.format),
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: config.width,
            height: config.height,
            desired_maximum_frame_latency: config.desired_maximum_frame_latency,
            present_mode: present_mode(config.present_mode),
            alpha_mode: alpha_mode(config.alpha_mode),
            view_formats: Vec::new(),
        };
        self.context
            .scoped(0, |device| surface.configure(device, &config))
    }

    /// Acquires the next swapchain texture; `true` when it is suboptimal.
    pub(crate) fn acquire(
        &self,
        surface: &wgpu::Surface<'_>,
    ) -> Result<(wgpu::SurfaceTexture, bool), RhiError> {
        match self.context.scoped(0, |_| surface.get_current_texture())? {
            wgpu::CurrentSurfaceTexture::Success(texture) => Ok((texture, false)),
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok((texture, true)),
            wgpu::CurrentSurfaceTexture::Timeout => Err(SurfaceError::Timeout.into()),
            wgpu::CurrentSurfaceTexture::Occluded => Err(SurfaceError::Occluded.into()),
            wgpu::CurrentSurfaceTexture::Outdated => Err(SurfaceError::Outdated.into()),
            wgpu::CurrentSurfaceTexture::Lost => Err(SurfaceError::Lost.into()),
            wgpu::CurrentSurfaceTexture::Validation => Err(RhiError::backend(
                "acquiring a swapchain texture failed validation",
            )),
        }
    }

    pub(crate) fn present(&self, texture: wgpu::SurfaceTexture) -> Result<(), RhiError> {
        self.context.scoped(0, |_| self.queue.present(texture))
    }

    pub(crate) fn write_buffer(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RhiError> {
        self.context.scoped(data.len() as u64, |_| {
            self.queue.write_buffer(buffer, offset, data);
        })
    }

    /// Reads a validated range of a buffer with `MAP_READ` or `COPY_SRC`, after every
    /// submission so far (and every pending queue write) has finished.
    pub(crate) fn read_buffer(
        &self,
        buffer: &wgpu::Buffer,
        info: &BufferInfo,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, RhiError> {
        if size == 0 {
            return Ok(Vec::new());
        }
        if info.usage.contains(crate::BufferUsages::MAP_READ) {
            // Flushes pending queue writes, which run before the next submission.
            self.context.scoped(0, |_| {
                self.queue.submit([]);
            })?;
            // A mapping starts at a multiple of `MAP_ALIGNMENT` (8); offsets are multiples of 4.
            let start = offset & !(wgpu::MAP_ALIGNMENT - 1);
            let skip = offset.saturating_sub(start);
            let bytes = self.map_read(buffer, start, size.saturating_add(skip))?;
            let skip = usize::try_from(skip).unwrap_or(0);
            return Ok(bytes.get(skip..).map(<[u8]>::to_vec).unwrap_or_default());
        }
        let staging = self.context.scoped(size, |device| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pragma_rhi readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })?;
        let copied = self.context.scoped(0, |device| {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pragma_rhi readback"),
            });
            encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, Some(size));
            self.queue.submit([encoder.finish()]);
        });
        let bytes = copied.and_then(|()| self.map_read(&staging, 0, size));
        staging.destroy();
        bytes
    }

    /// Maps `size` bytes of a `MAP_READ` buffer at `offset`, waits, copies them out, unmaps.
    fn map_read(&self, buffer: &wgpu::Buffer, offset: u64, size: u64) -> Result<Vec<u8>, RhiError> {
        let end = offset.saturating_add(size);
        let (sender, receiver) = std::sync::mpsc::channel();
        self.context.scoped(0, |_| {
            buffer.map_async(wgpu::MapMode::Read, offset..end, move |result| {
                // The receiver waits below; a failed send only means it gave up.
                let _ = sender.send(result);
            });
        })?;
        let polled = self
            .context
            .device
            .poll(wgpu::PollType::wait_indefinitely());
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        polled.map_err(|err| RhiError::backend(err.to_string()))?;
        receiver
            .recv()
            .map_err(|_| RhiError::backend("the buffer mapping was dropped"))?
            .map_err(|err| RhiError::backend(err.to_string()))?;
        let bytes = buffer
            .get_mapped_range(offset..end)
            .map(|view| view.to_vec())
            .map_err(|err| RhiError::backend(err.to_string()));
        buffer.unmap();
        bytes
    }
}

fn texture_copy<'a>(region: &TexRegion<'a>) -> Result<wgpu::TexelCopyTextureInfo<'a>, RhiError> {
    Ok(wgpu::TexelCopyTextureInfo {
        texture: wgpu_of(region.obj)?,
        mip_level: region.mip,
        origin: convert::origin(region.origin),
        aspect: wgpu::TextureAspect::All,
    })
}

fn buffer_copy<'a>(region: &BufRegion<'a>) -> Result<wgpu::TexelCopyBufferInfo<'a>, RhiError> {
    Ok(wgpu::TexelCopyBufferInfo {
        buffer: wgpu_of(region.obj)?,
        layout: convert::buffer_layout(region.layout),
    })
}

/// Records one validated command into a wgpu encoder.
fn encode(
    encoder: &mut wgpu::CommandEncoder,
    batch: &Batch<'_>,
    op: &Op<'_>,
    timer: &mut PassTimer<'_>,
) -> Result<(), RhiError> {
    match op {
        Op::CopyBufferToBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        } => encoder.copy_buffer_to_buffer(
            wgpu_of(src)?,
            *src_offset,
            wgpu_of(dst)?,
            *dst_offset,
            Some(*size),
        ),
        Op::ClearBuffer { obj, offset, size } => {
            encoder.clear_buffer(wgpu_of(obj)?, *offset, Some(*size));
        }
        Op::CopyBufferToTexture { src, dst, size } => encoder.copy_buffer_to_texture(
            buffer_copy(src)?,
            texture_copy(dst)?,
            convert::extent(*size),
        ),
        Op::CopyTextureToBuffer { src, dst, size } => encoder.copy_texture_to_buffer(
            texture_copy(src)?,
            buffer_copy(dst)?,
            convert::extent(*size),
        ),
        Op::CopyTextureToTexture { src, dst, size } => encoder.copy_texture_to_texture(
            texture_copy(src)?,
            texture_copy(dst)?,
            convert::extent(*size),
        ),
        Op::RenderPass(index) => {
            let pass = batch.pass(*index)?;
            let colors = pass
                .colors
                .iter()
                .map(|color| {
                    color
                        .as_ref()
                        .map(|color| {
                            Ok(wgpu::RenderPassColorAttachment {
                                view: wgpu_of(color.target.view)?,
                                depth_slice: None,
                                resolve_target: color
                                    .resolve
                                    .map(|resolve| wgpu_of(resolve.view))
                                    .transpose()?,
                                ops: convert::operations(color.ops, convert::color),
                            })
                        })
                        .transpose()
                })
                .collect::<Result<Vec<_>, RhiError>>()?;
            let depth_stencil_attachment = pass
                .depth
                .as_ref()
                .map(|depth| {
                    Ok::<_, RhiError>(wgpu::RenderPassDepthStencilAttachment {
                        view: wgpu_of(depth.target.view)?,
                        depth_ops: depth.depth.map(|ops| convert::operations(ops, |v| v)),
                        stencil_ops: depth.stencil.map(|ops| convert::operations(ops, |v| v)),
                    })
                })
                .transpose()?;
            let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: pass.label,
                color_attachments: &colors,
                depth_stencil_attachment,
                timestamp_writes: timer.next().map(|(query_set, begin, end)| {
                    wgpu::RenderPassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: Some(end),
                    }
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // A pass starts with transparent black on every provider; wgpu would
            // otherwise require the constant before a draw that reads it.
            render.set_blend_constant(wgpu::Color::TRANSPARENT);
            for op in &pass.ops {
                match op {
                    RenderOp::SetPipeline(pipeline) => render.set_pipeline(pipeline.wgpu()?),
                    RenderOp::SetBindGroup(index, group, offsets) => {
                        render.set_bind_group(*index, wgpu_of(group)?, offsets);
                    }
                    RenderOp::SetVertexBuffer(slot, buffer, offset, size) => render
                        .set_vertex_buffer(
                            *slot,
                            wgpu_of(buffer)?.slice(*offset..offset.saturating_add(*size)),
                        ),
                    RenderOp::SetIndexBuffer(buffer, format, offset, size) => render
                        .set_index_buffer(
                            wgpu_of(buffer)?.slice(*offset..offset.saturating_add(*size)),
                            convert::index_format(*format),
                        ),
                    RenderOp::SetViewport([x, y, width, height, min, max]) => {
                        render.set_viewport(*x, *y, *width, *height, *min, *max);
                    }
                    RenderOp::SetScissorRect([x, y, width, height]) => {
                        render.set_scissor_rect(*x, *y, *width, *height);
                    }
                    RenderOp::Draw(vertices, instances) => {
                        render.draw(vertices.clone(), instances.clone());
                    }
                    RenderOp::DrawIndexed(indices, base_vertex, instances) => {
                        render.draw_indexed(indices.clone(), *base_vertex, instances.clone());
                    }
                    RenderOp::StencilReference(value) => render.set_stencil_reference(*value),
                    RenderOp::BlendConstant(color) => {
                        render.set_blend_constant(convert::color(*color));
                    }
                    RenderOp::DrawIndirect(buffer, offset) => {
                        render.draw_indirect(wgpu_of(buffer)?, *offset);
                    }
                    RenderOp::DrawIndexedIndirect(buffer, offset) => {
                        render.draw_indexed_indirect(wgpu_of(buffer)?, *offset);
                    }
                }
            }
        }
        Op::ComputePass(pass) => {
            let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: pass.label,
                timestamp_writes: timer.next().map(|(query_set, begin, end)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set,
                        beginning_of_pass_write_index: Some(begin),
                        end_of_pass_write_index: Some(end),
                    }
                }),
            });
            for op in &pass.ops {
                match op {
                    ComputeOp::SetPipeline(pipeline) => compute.set_pipeline(pipeline.wgpu()?),
                    ComputeOp::SetBindGroup(index, group, offsets) => {
                        compute.set_bind_group(*index, wgpu_of(group)?, offsets);
                    }
                    ComputeOp::Dispatch([x, y, z]) => compute.dispatch_workgroups(*x, *y, *z),
                    ComputeOp::DispatchIndirect(buffer, offset) => {
                        compute.dispatch_workgroups_indirect(wgpu_of(buffer)?, *offset);
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Surfaces

/// A wgpu surface and the adapters that could present to it when they were asked. wgpu answers
/// for a destroyed window as for a surface the adapter does not support, so this tells them
/// apart. Adapters are kept by what they are: enumerating again makes new ones.
pub(crate) struct GpuSurface {
    pub(crate) raw: wgpu::Surface<'static>,
    presented_by: Mutex<Vec<wgpu::AdapterInfo>>,
}

impl GpuSurface {
    pub(crate) fn new(raw: wgpu::Surface<'static>) -> Self {
        Self {
            raw,
            presented_by: Mutex::default(),
        }
    }

    /// What it supports on `adapter`: no formats when it cannot present there,
    /// [`SurfaceError::Lost`] when it could before.
    pub(crate) fn capabilities(
        &self,
        adapter: &wgpu::Adapter,
    ) -> Result<SurfaceCapabilities, RhiError> {
        let caps = capabilities(&self.raw, adapter);
        let info = adapter.get_info();
        let mut known = self
            .presented_by
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match (known.contains(&info), caps.is_supported()) {
            (true, false) => return Err(SurfaceError::Lost.into()),
            (false, true) => known.push(info),
            _ => {}
        }
        Ok(caps)
    }
}

fn capabilities(surface: &wgpu::Surface<'_>, adapter: &wgpu::Adapter) -> SurfaceCapabilities {
    let caps = surface.get_capabilities(adapter);
    SurfaceCapabilities {
        formats: caps
            .formats
            .iter()
            .filter_map(|format| convert::texture_format_from_wgpu(*format))
            .collect(),
        present_modes: caps
            .present_modes
            .iter()
            .filter_map(|mode| present_mode_from_wgpu(*mode))
            .collect(),
        alpha_modes: caps
            .alpha_modes
            .iter()
            .map(|mode| alpha_mode_from_wgpu(*mode))
            .collect(),
        usages: convert::texture_usages_from_wgpu(caps.usages),
        // Known to wgpu-hal, which only `unsafe` code can ask.
        current_size: None,
    }
}

const fn present_mode(mode: PresentMode) -> wgpu::PresentMode {
    match mode {
        PresentMode::AutoVsync => wgpu::PresentMode::AutoVsync,
        PresentMode::AutoNoVsync => wgpu::PresentMode::AutoNoVsync,
        PresentMode::Fifo => wgpu::PresentMode::Fifo,
        PresentMode::FifoRelaxed => wgpu::PresentMode::FifoRelaxed,
        PresentMode::Immediate => wgpu::PresentMode::Immediate,
        PresentMode::Mailbox => wgpu::PresentMode::Mailbox,
    }
}

const fn present_mode_from_wgpu(mode: wgpu::PresentMode) -> Option<PresentMode> {
    match mode {
        wgpu::PresentMode::Fifo => Some(PresentMode::Fifo),
        wgpu::PresentMode::FifoRelaxed => Some(PresentMode::FifoRelaxed),
        wgpu::PresentMode::Immediate => Some(PresentMode::Immediate),
        wgpu::PresentMode::Mailbox => Some(PresentMode::Mailbox),
        // Capabilities list concrete modes only.
        wgpu::PresentMode::AutoVsync | wgpu::PresentMode::AutoNoVsync => None,
    }
}

const fn alpha_mode(mode: CompositeAlphaMode) -> wgpu::CompositeAlphaMode {
    match mode {
        CompositeAlphaMode::Auto => wgpu::CompositeAlphaMode::Auto,
        CompositeAlphaMode::Opaque => wgpu::CompositeAlphaMode::Opaque,
        CompositeAlphaMode::PreMultiplied => wgpu::CompositeAlphaMode::PreMultiplied,
        CompositeAlphaMode::PostMultiplied => wgpu::CompositeAlphaMode::PostMultiplied,
        CompositeAlphaMode::Inherit => wgpu::CompositeAlphaMode::Inherit,
    }
}

const fn alpha_mode_from_wgpu(mode: wgpu::CompositeAlphaMode) -> CompositeAlphaMode {
    match mode {
        wgpu::CompositeAlphaMode::Auto => CompositeAlphaMode::Auto,
        wgpu::CompositeAlphaMode::Opaque => CompositeAlphaMode::Opaque,
        wgpu::CompositeAlphaMode::PreMultiplied => CompositeAlphaMode::PreMultiplied,
        wgpu::CompositeAlphaMode::PostMultiplied => CompositeAlphaMode::PostMultiplied,
        wgpu::CompositeAlphaMode::Inherit => CompositeAlphaMode::Inherit,
    }
}
