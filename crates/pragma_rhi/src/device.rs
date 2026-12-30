//! The device: creates, inspects and destroys resources.

use core::num::NonZeroU64;
use core::sync::atomic::{AtomicU32, Ordering};
use core::time::Duration;
use std::collections::HashMap;

use pragma_core::tasks::Executor;

use crate::backend::{
    AdmittedShader, BindGroupLayoutObj, BindGroupObj, BoundObj, BufferObj, ComputeJob,
    ComputePipelineObj, DeviceBackend, PipelineLayoutObj, PipelineObj, RenderJob,
    RenderPipelineObj, SamplerObj, ShaderModuleObj, TextureObj, TextureViewObj,
};
use crate::binding::{
    check_buffer_binding, check_sampler_binding, check_texture_binding, validate_bind_group_layout,
    validate_pipeline_layout,
};
use crate::frame::{Garbage, Timeline};
use crate::handle::Table;
use crate::pending::{Finished, Pending, Sources};
use crate::pipeline::{
    ComputeKey, PipelineMeta, RenderKey, Stage, late_sizes, validate_compute, validate_render,
};
use crate::resource::{validate_buffer, validate_sampler, validate_texture, validate_texture_view};
use crate::shader::{EntryReflection, ParsedShader};
use crate::surface::{AcquiredFrame, SurfaceError};
use crate::upload::{Belt, Readbacks, UploadConfig};
use crate::{
    Backend, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupInfo, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindGroupLayoutInfo, BindingResource,
    BindingType, Buffer, BufferDescriptor, BufferInfo, ComputePipeline, ComputePipelineDescriptor,
    ComputePipelineInfo, DeviceFeatures, FormatCapabilities, Limits, PendingComputePipeline,
    PendingRenderPipeline, PendingShaderModule, PipelineCacheStats, PipelineLayout,
    PipelineLayoutDescriptor, PipelineLayoutInfo, RenderPipeline, RenderPipelineDescriptor,
    RenderPipelineInfo, RenderPipelineOptions, ResourceKind, RhiError, Sampler, SamplerDescriptor,
    SamplerInfo, ShaderModule, ShaderModuleDescriptor, ShaderModuleInfo, ShaderSource, ShaderStage,
    Texture, TextureDescriptor, TextureFormat, TextureInfo, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension, TextureViewInfo,
};

/// Describes a [`Device`].
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError, UploadConfig};
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let device = adapter.request_device(&DeviceDescriptor {
///     label: Some("main"),
///     frames_in_flight: 3,
///     upload: UploadConfig { capacity: 16 << 20, ..UploadConfig::default() },
///     ..DeviceDescriptor::default()
/// })?;
/// assert_eq!(device.frames_in_flight(), 3);
/// // Zero frames in flight would never let a frame begin.
/// let result = adapter.request_device(&DeviceDescriptor { frames_in_flight: 0, ..DeviceDescriptor::default() });
/// assert!(result.is_err());
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceDescriptor<'a> {
    /// A debug label. No backend uses it in this version.
    pub label: Option<&'a str>,
    /// The limits the device validates every descriptor against; at most the adapter's.
    pub required_limits: Limits,
    /// How many frames may be in flight at once, 1 to
    /// [`MAX_FRAMES_IN_FLIGHT`](crate::MAX_FRAMES_IN_FLIGHT); 2 by default. See
    /// [`Device::begin_frame`].
    pub frames_in_flight: u32,
    /// The upload belt's chunk size and memory bound ([`Device::upload_buffer`]).
    pub upload: UploadConfig,
}

impl Default for DeviceDescriptor<'_> {
    fn default() -> Self {
        Self {
            label: None,
            required_limits: Limits::default(),
            frames_in_flight: 2,
            upload: UploadConfig::default(),
        }
    }
}

// Dependency counters (`users`) count the bind groups, pipeline layouts and pipelines that
// reference a resource; a resource with users cannot be destroyed (`RhiError::ResourceInUse`).
// They saturate instead of overflowing: a saturated counter only keeps a resource alive.

#[derive(Debug)]
pub(crate) struct BufferEntry {
    pub(crate) info: BufferInfo,
    pub(crate) users: u32,
    pub(crate) obj: BufferObj,
}

#[derive(Debug)]
pub(crate) struct TextureEntry {
    pub(crate) info: TextureInfo,
    pub(crate) bytes: u64,
    pub(crate) views: u32,
    /// A swapchain texture: it goes with its surface frame, not with `destroy_texture`.
    pub(crate) surface: bool,
    pub(crate) obj: TextureObj,
}

#[derive(Debug)]
pub(crate) struct ViewEntry {
    pub(crate) info: TextureViewInfo,
    users: u32,
    pub(crate) obj: TextureViewObj,
}

#[derive(Debug)]
struct SamplerEntry {
    info: SamplerInfo,
    users: u32,
    obj: SamplerObj,
}

#[derive(Debug)]
struct ModuleEntry {
    parsed: ParsedShader,
    /// Never reused on this device; names the module in pipeline cache keys.
    serial: u64,
    obj: ShaderModuleObj,
}

#[derive(Debug)]
pub(crate) struct GroupLayoutEntry {
    pub(crate) info: BindGroupLayoutInfo,
    users: u32,
    obj: BindGroupLayoutObj,
}

#[derive(Debug)]
pub(crate) struct GroupEntry {
    pub(crate) info: BindGroupInfo,
    pub(crate) obj: BindGroupObj,
}

#[derive(Debug)]
pub(crate) struct PipelineLayoutEntry {
    pub(crate) info: PipelineLayoutInfo,
    /// See [`ModuleEntry::serial`].
    serial: u64,
    users: u32,
    obj: PipelineLayoutObj,
}

#[derive(Debug)]
pub(crate) struct RenderEntry {
    pub(crate) info: RenderPipelineInfo,
    pub(crate) meta: PipelineMeta,
    pub(crate) obj: RenderPipelineObj,
}

#[derive(Debug)]
pub(crate) struct ComputeEntry {
    pub(crate) info: ComputePipelineInfo,
    pub(crate) meta: PipelineMeta,
    pub(crate) obj: ComputePipelineObj,
}

/// Compiled pipelines by everything they depend on. An entry is dropped when its shader module
/// or pipeline layout is destroyed, or when the backend has no room for another pipeline and
/// nothing else refers to it; pipelines created from it keep their own reference.
#[derive(Debug, Default)]
struct PipelineCache {
    render: HashMap<RenderKey, RenderPipelineObj>,
    compute: HashMap<ComputeKey, ComputePipelineObj>,
    hits: u64,
    misses: u64,
}

impl PipelineCache {
    fn purge(&mut self, serial: u64) {
        self.render.retain(|key, _| !key.uses(serial));
        self.compute.retain(|key, _| !key.uses(serial));
    }
}

/// Whether creating a pipeline failed because the backend's table is full, and dropping what
/// only the cache keeps made room.
fn make_room<J, K>(
    made: &Result<J, RhiError>,
    table: &str,
    cache: &mut HashMap<K, PipelineObj>,
) -> bool {
    if !matches!(made, Err(RhiError::LimitExceeded { limit, .. }) if *limit == table) {
        return false;
    }
    let before = cache.len();
    cache.retain(|_, pipeline| pipeline.shared());
    cache.len() < before
}

/// A validated pipeline: either already in the cache or a compilation to run.
enum Prepared<O, J> {
    Cached(O),
    Compile(J),
}

/// A validated render pipeline: its cache key, its info and draw metadata, its object or job.
type PreparedRender = (
    RenderKey,
    (RenderPipelineInfo, PipelineMeta),
    Prepared<RenderPipelineObj, RenderJob>,
);

/// See [`PreparedRender`].
type PreparedCompute = (
    ComputeKey,
    (ComputePipelineInfo, PipelineMeta),
    Prepared<ComputePipelineObj, ComputeJob>,
);

/// Device ids start at 1 and are never reused within a process, so a handle of a dropped
/// device is foreign to every later device.
static NEXT_DEVICE_ID: AtomicU32 = AtomicU32::new(1);

fn next_device_id() -> Result<u32, RhiError> {
    let mut id = NEXT_DEVICE_ID.load(Ordering::Relaxed);
    loop {
        let next = id
            .checked_add(1)
            .ok_or_else(|| RhiError::limit("devices per process", u32::MAX, u32::MAX - 1))?;
        match NEXT_DEVICE_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(current) => id = current,
        }
    }
}

const fn in_use(resource: ResourceKind, users: u32) -> Result<(), RhiError> {
    if users > 0 {
        Err(RhiError::ResourceInUse {
            resource,
            dependents: users,
        })
    } else {
        Ok(())
    }
}

/// A logical device of an [`Adapter`](crate::Adapter): owns its resources.
///
/// Resources are created and destroyed explicitly and named by `Copy` handles
/// (DECISIONS.md #9). Every descriptor is validated against [`Self::limits`] first. A resource
/// another one depends on — a buffer, sampler or view in a bind group, a layout used by a bind
/// group, pipeline layout or pipeline — cannot be destroyed before its dependents. After a
/// device loss every call returns [`RhiError::DeviceLost`]; create a new device.
///
/// ```
/// use pragma_rhi::{
///     BufferDescriptor, BufferUsages, DeviceDescriptor, Instance, InstanceDescriptor, RhiError,
/// };
///
/// let instance = Instance::new(&InstanceDescriptor::null());
/// let adapter = instance.adapters().into_iter().next().ok_or(RhiError::DeviceLost)?;
/// let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let buffer = device.create_buffer(&BufferDescriptor {
///     label: Some("vertices"),
///     size: 1024,
///     usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
/// })?;
/// assert_eq!(device.buffer_info(buffer)?.size, 1024);
/// device.destroy_buffer(buffer)?;
/// assert!(matches!(device.buffer_info(buffer), Err(RhiError::StaleHandle { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug)]
pub struct Device {
    features: crate::DeviceFeatures,
    pub(crate) limits: Limits,
    pub(crate) backend: DeviceBackend,
    next_serial: u64,
    pub(crate) buffers: Table<Buffer, BufferEntry>,
    pub(crate) textures: Table<Texture, TextureEntry>,
    pub(crate) views: Table<TextureView, ViewEntry>,
    samplers: Table<Sampler, SamplerEntry>,
    shader_modules: Table<ShaderModule, ModuleEntry>,
    pub(crate) bind_group_layouts: Table<BindGroupLayout, GroupLayoutEntry>,
    pub(crate) bind_groups: Table<BindGroup, GroupEntry>,
    pub(crate) pipeline_layouts: Table<PipelineLayout, PipelineLayoutEntry>,
    pub(crate) render_pipelines: Table<RenderPipeline, RenderEntry>,
    pub(crate) compute_pipelines: Table<ComputePipeline, ComputeEntry>,
    cache: PipelineCache,
    /// The device's id, as its handles carry it.
    pub(crate) id: u32,
    pub(crate) timeline: Timeline,
    pub(crate) belt: Belt,
    /// The storage of the usage scopes, for the next submission.
    pub(crate) scope: crate::submit::Scope,
    pub(crate) readbacks: Readbacks,
    /// The surface frames acquired and not ended.
    pub(crate) acquired: Vec<AcquiredFrame>,
    /// Pass timing reports, once enabled.
    pub(crate) timing: Option<crate::timing::Timing>,
    /// What [`Self::simulate_gpu_time`] set.
    pub(crate) gpu_time: Option<Duration>,
    failures: Failures,
    wait_limit: Option<Duration>,
}

/// As the native provider's own.
const DEFAULT_WAIT_LIMIT: Duration = Duration::from_secs(60);

/// What [`Device::simulate_failure`] makes fail.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let desc = BufferDescriptor { label: None, size: 16, usage: BufferUsages::COPY_DST };
/// device.simulate_failure(SimulatedFailure::OutOfMemory);
/// assert!(matches!(device.create_buffer(&desc), Err(RhiError::OutOfMemory { .. })));
/// // Once for each call.
/// device.create_buffer(&desc)?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SimulatedFailure {
    /// The driver fails to compile the next pipeline that is not in the cache:
    /// [`RhiError::Backend`], from `create_*_pipeline` at once and from `compile_*_pipeline`
    /// when polling.
    Pipeline,
    /// The driver has no memory for the next buffer or texture, those of the upload belt
    /// included: [`RhiError::OutOfMemory`] without a limit.
    OutOfMemory,
    /// The GPU does not finish: the next call that has to wait for a submission returns
    /// [`RhiError::GpuHung`] at once, and the device is lost.
    Hang,
}

/// The failures asked for and not met yet.
#[derive(Debug, Default)]
struct Failures {
    pipelines: u32,
    memory: u32,
    hangs: u32,
}

impl Failures {
    fn pipeline(&mut self) -> Result<(), RhiError> {
        if self.pipelines == 0 {
            return Ok(());
        }
        self.pipelines = self.pipelines.saturating_sub(1);
        Err(RhiError::backend(
            "a simulated failure of the pipeline compiler",
        ))
    }

    fn memory(&mut self, bytes: u64) -> Result<(), RhiError> {
        if self.memory == 0 {
            return Ok(());
        }
        self.memory = self.memory.saturating_sub(1);
        Err(RhiError::out_of_memory(bytes))
    }
}

impl Device {
    /// Optional capabilities enabled for this device.
    #[must_use]
    pub const fn features(&self) -> crate::DeviceFeatures {
        self.features
    }

    pub(crate) fn new(
        backend: DeviceBackend,
        desc: &DeviceDescriptor<'_>,
        features: crate::DeviceFeatures,
    ) -> Result<Self, RhiError> {
        let timeline = Timeline::new(desc.frames_in_flight)?;
        let belt = Belt::new(desc.upload)?;
        let id = next_device_id()?;
        Ok(Self {
            features,
            limits: desc.required_limits,
            backend,
            id,
            timeline,
            belt,
            readbacks: Readbacks::default(),
            acquired: Vec::new(),
            timing: None,
            gpu_time: None,
            failures: Failures::default(),
            scope: crate::submit::Scope::default(),
            wait_limit: Some(DEFAULT_WAIT_LIMIT),
            next_serial: 0,
            buffers: Table::new(id),
            textures: Table::new(id),
            views: Table::new(id),
            samplers: Table::new(id),
            shader_modules: Table::new(id),
            bind_group_layouts: Table::new(id),
            bind_groups: Table::new(id),
            pipeline_layouts: Table::new(id),
            render_pipelines: Table::new(id),
            compute_pipelines: Table::new(id),
            cache: PipelineCache::default(),
        })
    }

    /// The backend.
    #[must_use]
    pub const fn backend(&self) -> Backend {
        self.backend.backend()
    }

    /// The limits descriptors are validated against.
    #[must_use]
    pub const fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Whether the device was lost.
    #[must_use]
    pub fn is_lost(&self) -> bool {
        self.backend.is_lost()
    }

    /// Loses the device on purpose, as a driver reset would, to test recovery paths: every
    /// later call returns [`RhiError::DeviceLost`]. On a GPU backend this destroys the device.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage: BufferUsages::COPY_DST })?;
    /// device.simulate_device_loss();
    /// assert!(matches!(device.write_buffer(buffer, 0, &[0; 16]), Err(RhiError::DeviceLost)));
    /// // Recovery: a new device from the same adapter; resources are created again.
    /// let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage: BufferUsages::COPY_DST })?;
    /// device.write_buffer(buffer, 0, &[0; 16])?;
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn simulate_device_loss(&mut self) {
        self.backend.lose();
    }

    /// How long a call may wait for the GPU: 60 seconds unless [`Self::set_wait_limit`] says
    /// otherwise.
    #[must_use]
    pub const fn wait_limit(&self) -> Option<Duration> {
        self.wait_limit
    }

    /// Sets how long a call may wait for the GPU: [`Self::wait`], [`Self::begin_frame`], blocking
    /// reads, and everything else that has to wait for a submission, the teardown of the device
    /// included. When the limit is over, the GPU counts as hung: the call returns
    /// [`RhiError::GpuHung`] and the device is lost, instead of holding the program for ever.
    ///
    /// Drivers reset a GPU that hangs after 2 to 10 seconds, which is [`RhiError::DeviceLost`].
    /// The limit is for those that do not, so an honest frame should never come near it: a lower
    /// one than some seconds loses devices that are only slow. `None` waits for ever, which a GPU
    /// debugger needs.
    ///
    /// Vulkan has no limit for a driver that does not return from a submission, a presentation or
    /// the compiler.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// use std::time::Duration;
    /// device.set_wait_limit(Some(Duration::from_secs(20)));
    /// device.simulate_failure(SimulatedFailure::Hang);
    /// let index = device.submit([])?;
    /// assert!(matches!(device.wait(index), Err(RhiError::GpuHung { .. })));
    /// // As after any loss: a new device, and everything in it again.
    /// assert!(device.is_lost());
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn set_wait_limit(&mut self, limit: Option<Duration>) {
        self.wait_limit = limit;
        self.backend.set_wait_limit(limit);
    }

    /// The hang that a test asked for, at a wait that would find it.
    pub(crate) fn simulated_hang(&mut self) -> Result<(), RhiError> {
        if self.failures.hangs == 0 {
            return Ok(());
        }
        self.failures.hangs = self.failures.hangs.saturating_sub(1);
        self.backend.lose();
        Err(RhiError::GpuHung {
            limit: self.wait_limit.unwrap_or(Duration::MAX),
        })
    }

    /// Makes the next operation of a kind fail once, on every backend, to test what a program
    /// does about it. Each call asks for one more failure.
    ///
    /// A full executor needs no such call: give the test one with
    /// `AsyncConfig::with_blocking_capacity(1)` and a task that waits, and every compilation ends
    /// with [`RhiError::Task`] of `AsyncError::Overloaded`.
    pub fn simulate_failure(&mut self, failure: SimulatedFailure) {
        let count = match failure {
            SimulatedFailure::Pipeline => &mut self.failures.pipelines,
            SimulatedFailure::OutOfMemory => &mut self.failures.memory,
            SimulatedFailure::Hang => &mut self.failures.hangs,
        };
        *count = count.saturating_add(1);
    }

    /// The number of live resources of a kind.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let a = device.create_sampler(&SamplerDescriptor::default())?;
    /// let _b = device.create_sampler(&SamplerDescriptor::default())?;
    /// assert_eq!(device.live(ResourceKind::Sampler), 2);
    /// device.destroy_sampler(a)?;
    /// assert_eq!(device.live(ResourceKind::Sampler), 1);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub const fn live(&self, kind: ResourceKind) -> usize {
        match kind {
            ResourceKind::Buffer => self.buffers.len(),
            ResourceKind::Texture => self.textures.len(),
            ResourceKind::TextureView => self.views.len(),
            ResourceKind::Sampler => self.samplers.len(),
            ResourceKind::ShaderModule => self.shader_modules.len(),
            ResourceKind::BindGroupLayout => self.bind_group_layouts.len(),
            ResourceKind::BindGroup => self.bind_groups.len(),
            ResourceKind::PipelineLayout => self.pipeline_layouts.len(),
            ResourceKind::RenderPipeline => self.render_pipelines.len(),
            ResourceKind::ComputePipeline => self.compute_pipelines.len(),
        }
    }

    /// Device memory in use by buffers and textures, if the backend accounts it (the null
    /// backend does; [`Self::memory_report`] is the native one). Staging memory kept for later uploads and
    /// readbacks counts.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// assert_eq!(device.allocated_bytes(), Some(0));
    /// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 4096, usage: BufferUsages::STORAGE })?;
    /// assert_eq!(device.allocated_bytes(), Some(4096));
    /// device.destroy_buffer(buffer)?;
    /// device.wait_idle()?;
    /// assert_eq!(device.allocated_bytes(), Some(0));
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub const fn allocated_bytes(&self) -> Option<u64> {
        self.backend.allocated()
    }

    /// An error with the features of `needed` this device was created without.
    fn require(&self, needed: DeviceFeatures) -> Result<(), RhiError> {
        self.features.require(needed)
    }

    pub(crate) fn alive(&self) -> Result<(), RhiError> {
        if self.backend.is_lost() {
            Err(RhiError::DeviceLost)
        } else {
            Ok(())
        }
    }

    fn next_serial(&mut self) -> Result<u64, RhiError> {
        let serial = self.next_serial;
        self.next_serial = serial.checked_add(1).ok_or_else(|| {
            RhiError::limit(
                "shader modules and pipeline layouts",
                u64::MAX,
                u64::MAX - 1,
            )
        })?;
        Ok(serial)
    }

    /// Makes an object with `bytes` of memory. If there is none, frees what the GPU is done with, without
    /// waiting, and tries once more.
    #[inline]
    fn allocate<T>(
        &mut self,
        bytes: u64,
        make: impl Fn(&mut DeviceBackend) -> Result<T, RhiError>,
    ) -> Result<T, RhiError> {
        self.failures.memory(bytes)?;
        // One place that calls `make`, so that it is inlined.
        let mut again = false;
        loop {
            match make(&mut self.backend) {
                Err(error) if !again => {
                    self.make_room(error)?;
                    again = true;
                }
                made => return made,
            }
        }
    }

    /// Frees what the GPU is done with, if `error` is that there is no memory.
    #[cold]
    fn make_room(&mut self, error: RhiError) -> Result<(), RhiError> {
        match error {
            RhiError::OutOfMemory { .. } => self.poll(),
            error => Err(error),
        }
    }

    // -- buffers --------------------------------------------------------------------------

    /// Creates a buffer.
    ///
    /// # Errors
    ///
    /// [`RhiError::InvalidDescriptor`] / [`RhiError::LimitExceeded`] for a descriptor the
    /// device cannot create, [`RhiError::OutOfMemory`], [`RhiError::DeviceLost`],
    /// [`RhiError::Backend`].
    ///
    /// Memory of a destroyed resource that the GPU is done with is free here, even if nobody
    /// polled since; memory that a submission in flight still needs is not. To take a large
    /// resource's place where both do not fit, wait for it:
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let instance = Instance::new(&InstanceDescriptor {
    /// #     null: NullConfig { latency: 2, ..NullConfig::default() },
    /// #     ..InstanceDescriptor::null()
    /// # });
    /// # let adapter = instance.adapters().remove(0).with_memory_limit(6 << 20);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let desc = BufferDescriptor { label: None, size: 4 << 20, usage: BufferUsages::STORAGE };
    /// let old = device.create_buffer(&desc)?;
    /// let used_in = device.submit([])?;
    /// device.destroy_buffer(old)?;
    /// let new = match device.create_buffer(&desc) {
    ///     Err(RhiError::OutOfMemory { .. }) => {
    ///         device.wait(used_in)?;
    ///         device.create_buffer(&desc)?
    ///     }
    ///     made => made?,
    /// };
    /// # device.buffer_info(new)?;
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn create_buffer(&mut self, desc: &BufferDescriptor<'_>) -> Result<Buffer, RhiError> {
        self.alive()?;
        let info = validate_buffer(desc, &self.limits)?;
        self.buffers.reserve()?;
        let obj = self.allocate(info.size, |backend| backend.create_buffer(&info))?;
        self.buffers.insert(BufferEntry {
            info,
            users: 0,
            obj,
        })
    }

    /// A buffer's properties.
    ///
    /// # Errors
    ///
    /// [`RhiError::StaleHandle`], [`RhiError::ForeignHandle`], [`RhiError::DeviceLost`].
    pub fn buffer_info(&self, buffer: Buffer) -> Result<BufferInfo, RhiError> {
        self.alive()?;
        Ok(self.buffers.get(buffer)?.info)
    }

    /// Destroys a buffer; the handle and its copies go stale at once. Its memory is freed when
    /// every submission made so far has retired (deferred destruction, see [`Self::poll`]);
    /// pending uploads are submitted first ([`Self::flush_uploads`]).
    ///
    /// # Errors
    ///
    /// [`RhiError::ResourceInUse`] while a bind group uses it, [`RhiError::StaleHandle`] (also
    /// on a second destroy), [`RhiError::ForeignHandle`], [`RhiError::DeviceLost`]; the errors
    /// of [`Self::flush_uploads`].
    ///
    /// ```
    /// use pragma_rhi::{BufferDescriptor, BufferUsages, DeviceDescriptor, Instance, InstanceDescriptor, NullConfig, RhiError};
    ///
    /// // A null device that keeps one submission in flight, like a GPU a frame behind.
    /// let instance = Instance::new(&InstanceDescriptor {
    ///     null: NullConfig { latency: 1, ..NullConfig::default() },
    ///     ..InstanceDescriptor::null()
    /// });
    /// let mut device = instance.adapters().remove(0).request_device(&DeviceDescriptor::default())?;
    /// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 256, usage: BufferUsages::VERTEX })?;
    /// device.submit([])?;
    /// device.destroy_buffer(buffer)?;
    /// // The handle is stale at once; the memory waits for the submission to retire.
    /// assert!(device.buffer_info(buffer).is_err());
    /// assert_eq!(device.deferred_destructions(), 1);
    /// device.wait_idle()?;
    /// assert_eq!(device.deferred_destructions(), 0);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn destroy_buffer(&mut self, buffer: Buffer) -> Result<(), RhiError> {
        self.alive()?;
        in_use(ResourceKind::Buffer, self.buffers.get(buffer)?.users)?;
        self.flush_uploads()?;
        let entry = self.buffers.remove(buffer)?;
        self.bury(Garbage::Buffer(entry.obj, entry.info))
    }

    // -- textures -------------------------------------------------------------------------

    /// Creates a texture.
    ///
    /// # Errors
    ///
    /// As [`Self::create_buffer`].
    pub fn create_texture(&mut self, desc: &TextureDescriptor<'_>) -> Result<Texture, RhiError> {
        self.alive()?;
        self.require(desc.format.required_features())?;
        let (info, bytes) = validate_texture(desc, &self.limits)?;
        self.textures.reserve()?;
        let obj = self.allocate(bytes, |backend| backend.create_texture(&info, bytes))?;
        self.textures.insert(TextureEntry {
            info,
            bytes,
            views: 0,
            surface: false,
            obj,
        })
    }

    /// What textures of a format can do here: what this crate allows of the format and the
    /// driver supports. Creating a 2D texture with these usages, or one of them, succeeds unless
    /// it is too large; for a 1D or 3D texture the driver may support less. On the Null backend
    /// it is what the rules allow, so a program that asks for more fails there, too.
    ///
    /// It asks the driver each time: ask when a device is made, not in a frame.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let velocity = device.format_capabilities(TextureFormat::Rg16Float)?;
    /// assert!(velocity.usages.contains(TextureUsages::RENDER_ATTACHMENT));
    /// assert!(velocity.filterable && velocity.blendable);
    /// assert_eq!(velocity.sample_counts, [1, 4]);
    /// // This device was made without the feature for BC formats.
    /// let bc = device.format_capabilities(TextureFormat::Bc7RgbaUnorm)?;
    /// assert!(bc.usages.is_empty() && bc.sample_counts.is_empty());
    /// # Ok::<(), RhiError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`RhiError::DeviceLost`], and what the driver reports.
    pub fn format_capabilities(
        &self,
        format: TextureFormat,
    ) -> Result<FormatCapabilities, RhiError> {
        self.alive()?;
        if !self.features.contains(format.required_features()) {
            return Ok(FormatCapabilities {
                usages: TextureUsages::empty(),
                filterable: false,
                blendable: false,
                sample_counts: &[],
            });
        }
        self.backend.format_capabilities(format, format.allowed())
    }

    /// A texture's properties.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn texture_info(&self, texture: Texture) -> Result<TextureInfo, RhiError> {
        self.alive()?;
        Ok(self.textures.get(texture)?.info)
    }

    /// Destroys a texture; deferred like [`Self::destroy_buffer`].
    ///
    /// # Errors
    ///
    /// [`RhiError::ResourceInUse`] while the texture has views; [`SurfaceError::SurfaceTexture`]
    /// for a surface frame's texture; otherwise as [`Self::destroy_buffer`].
    pub fn destroy_texture(&mut self, texture: Texture) -> Result<(), RhiError> {
        self.alive()?;
        let entry = self.textures.get(texture)?;
        if entry.surface {
            return Err(SurfaceError::SurfaceTexture.into());
        }
        in_use(ResourceKind::Texture, entry.views)?;
        self.flush_uploads()?;
        let entry = self.textures.remove(texture)?;
        self.bury(Garbage::Texture(entry.obj, entry.bytes))
    }

    // -- texture views --------------------------------------------------------------------

    /// Creates a view of a texture.
    ///
    /// # Errors
    ///
    /// The texture handle's errors, [`RhiError::UnsupportedFeatures`] for an array of cubes on a
    /// device without [`DeviceFeatures::CUBE_ARRAY_TEXTURES`], then as [`Self::create_buffer`].
    pub fn create_texture_view(
        &mut self,
        texture: Texture,
        desc: &TextureViewDescriptor<'_>,
    ) -> Result<TextureView, RhiError> {
        self.alive()?;
        let parent = self.textures.get(texture)?;
        let dependents = parent.views.checked_add(1).ok_or(RhiError::limit(
            "views per texture",
            u64::from(u32::MAX) + 1,
            u32::MAX,
        ))?;
        let info = validate_texture_view(texture, &parent.info, desc)?;
        if info.dimension == TextureViewDimension::CubeArray {
            self.require(DeviceFeatures::CUBE_ARRAY_TEXTURES)?;
        }
        self.views.reserve()?;
        let obj = self.backend.create_texture_view(&parent.obj, &info)?;
        let view = self.views.insert(ViewEntry {
            info,
            users: 0,
            obj,
        })?;
        self.textures.get_mut(texture)?.views = dependents;
        Ok(view)
    }

    /// A view's properties.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn texture_view_info(&self, view: TextureView) -> Result<TextureViewInfo, RhiError> {
        self.alive()?;
        Ok(self.views.get(view)?.info)
    }

    /// Destroys a view.
    ///
    /// # Errors
    ///
    /// As [`Self::destroy_buffer`].
    pub fn destroy_texture_view(&mut self, view: TextureView) -> Result<(), RhiError> {
        self.alive()?;
        self.check_view_unused(view)?;
        let entry = self.views.remove(view)?;
        self.backend.destroy_texture_view(entry.obj);
        // A texture cannot be destroyed while it has views, so the parent is alive.
        let parent = self.textures.get_mut(entry.info.texture)?;
        parent.views = parent.views.saturating_sub(1);
        Ok(())
    }

    /// [`RhiError::ResourceInUse`] while a bind group names the view.
    pub(crate) fn check_view_unused(&self, view: TextureView) -> Result<(), RhiError> {
        in_use(ResourceKind::TextureView, self.views.get(view)?.users)
    }

    // -- samplers -------------------------------------------------------------------------

    /// Creates a sampler.
    ///
    /// # Errors
    ///
    /// As [`Self::create_buffer`].
    pub fn create_sampler(&mut self, desc: &SamplerDescriptor<'_>) -> Result<Sampler, RhiError> {
        self.alive()?;
        let info = validate_sampler(desc)?;
        self.samplers.reserve()?;
        let obj = self.backend.create_sampler(&info)?;
        self.samplers.insert(SamplerEntry {
            info,
            users: 0,
            obj,
        })
    }

    /// A sampler's properties.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn sampler_info(&self, sampler: Sampler) -> Result<SamplerInfo, RhiError> {
        self.alive()?;
        Ok(self.samplers.get(sampler)?.info)
    }

    /// Destroys a sampler.
    ///
    /// # Errors
    ///
    /// As [`Self::destroy_buffer`].
    pub fn destroy_sampler(&mut self, sampler: Sampler) -> Result<(), RhiError> {
        self.alive()?;
        in_use(ResourceKind::Sampler, self.samplers.get(sampler)?.users)?;
        let entry = self.samplers.remove(sampler)?;
        self.backend.destroy_sampler(entry.obj);
        Ok(())
    }

    // -- shader modules -------------------------------------------------------------------

    /// Creates a shader module from SPIR-V. naga parses and validates it here, on every
    /// backend, by the same rules.
    ///
    /// The native provider passes the driver a reviewed registry binary unchanged, and for any other module SPIR-V that this crate writes itself from naga's
    /// validated representation, with bounds checks (`docs/architecture.md`, "Shader
    /// admission", lists the subset and the rules).
    ///
    /// # What admission does not promise
    ///
    /// - An admitted shader still returns undefined *values* where the API does: a derivative in
    ///   non-uniform control flow, a function outside its domain such as the square root of a
    ///   negative number, the size of a mip level that does not exist, an index out of range
    ///   (which reads some element of the same array).
    /// - Data races between invocations give undefined values, as on every provider.
    /// - A loop that never ends is not refused. The driver may reset the device
    ///   ([`RhiError::DeviceLost`]), or the wait for the submission may not return.
    /// - A loop that is left from inside a `switch`, which Slang writes for a `continue`, is
    ///   refused by the rule `loop-exit`, because naga misreads it.
    ///
    /// DECISIONS.md #64 has the reasons.
    ///
    /// # Panics inside naga
    ///
    /// They are returned as [`RhiError::ShaderRejected`] with the rule `translator-panic`. The
    /// process's panic hook runs first, so the default hook prints the panic to stderr. A
    /// program built with `panic = "abort"` still ends.
    ///
    /// # Errors
    ///
    /// [`RhiError::ShaderRejected`] with the rule that refused the module, [`RhiError::Shader`]
    /// when naga finds it invalid, [`RhiError::UnsupportedFeatures`] when it has an array of cubes
    /// and the device was created without [`DeviceFeatures::CUBE_ARRAY_TEXTURES`]; otherwise as
    /// [`Self::create_buffer`].
    pub fn create_shader_module(
        &mut self,
        desc: &ShaderModuleDescriptor<'_>,
    ) -> Result<ShaderModule, RhiError> {
        self.alive()?;
        let admitted = self.backend.admission().admit(desc.source, self.features)?;
        self.install_module(admitted)
    }

    fn install_module(&mut self, module: AdmittedShader) -> Result<ShaderModule, RhiError> {
        self.alive()?;
        let serial = self.next_serial()?;
        self.shader_modules.reserve()?;
        self.shader_modules.insert(ModuleEntry {
            parsed: module.parsed,
            serial,
            obj: module.obj,
        })
    }

    /// Checks a shader module on `executor`'s blocking pool, off the frame thread; the words are
    /// copied here. Install the result with [`Self::poll_shader_module`] or
    /// [`Self::wait_shader_module`]. The checks are those of [`Self::create_shader_module`] and
    /// take milliseconds for a large module; installing it takes none of that time.
    ///
    /// Unlike a pipeline, a module has no check that is made here: whatever is wrong with it
    /// is told when polling.
    ///
    /// # Errors
    ///
    /// [`RhiError::OutOfMemory`] when there is no room for the copy; [`RhiError::DeviceLost`].
    pub fn compile_shader_module(
        &self,
        desc: &ShaderModuleDescriptor<'_>,
        executor: &Executor,
    ) -> Result<PendingShaderModule, RhiError> {
        self.alive()?;
        let ShaderSource::SpirV(source) = desc.source;
        let mut words = Vec::new();
        words.try_reserve_exact(source.len()).map_err(|_| {
            RhiError::out_of_memory(u64::try_from(size_of_val(source)).unwrap_or(u64::MAX))
        })?;
        words.extend_from_slice(source);
        let (admission, features) = (self.backend.admission(), self.features);
        let check = move || admission.admit(ShaderSource::SpirV(&words), features);
        Ok(PendingShaderModule::new(self.id, executor, check))
    }

    /// Installs a checked shader module: `None` while it is checked, then its result once.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::create_shader_module`]; [`RhiError::Task`] if the task failed or the
    /// result was already taken; [`RhiError::ForeignHandle`] if another device began it, which
    /// leaves the result for that device; [`RhiError::DeviceLost`].
    pub fn poll_shader_module(
        &mut self,
        pending: &mut PendingShaderModule,
    ) -> Option<Result<ShaderModule, RhiError>> {
        let module = pending.poll(self.id)?;
        Some(module.and_then(|module| self.install_module(module)))
    }

    /// Blocks until a shader module is checked and installs it. Only outside pool work, as
    /// [`Self::wait_render_pipeline`].
    ///
    /// # Errors
    ///
    /// As [`Self::poll_shader_module`].
    pub fn wait_shader_module(
        &mut self,
        pending: PendingShaderModule,
    ) -> Result<ShaderModule, RhiError> {
        let module = pending.wait(self.id)?;
        self.install_module(module)
    }

    /// A shader module's entry points.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn shader_module_info(&self, module: ShaderModule) -> Result<ShaderModuleInfo, RhiError> {
        self.alive()?;
        Ok(self.shader_modules.get(module)?.parsed.info.clone())
    }

    /// Destroys a shader module. Pipelines created from it stay valid; cached pipelines
    /// compiled from it are dropped from the cache.
    ///
    /// # Errors
    ///
    /// [`RhiError::StaleHandle`], [`RhiError::ForeignHandle`], [`RhiError::DeviceLost`].
    pub fn destroy_shader_module(&mut self, module: ShaderModule) -> Result<(), RhiError> {
        self.alive()?;
        let entry = self.shader_modules.remove(module)?;
        self.cache.purge(entry.serial);
        self.backend.collect_pipelines();
        Ok(())
    }

    // -- bind group layouts ---------------------------------------------------------------

    /// Creates a bind group layout. It may have no entries: such a layout, and a group over it,
    /// fill a gap between two groups of a pipeline layout.
    ///
    /// # Errors
    ///
    /// As [`Self::create_buffer`]. The native provider also returns
    /// [`RhiError::LimitExceeded`] when too many distinct objects are alive: 8192 bind group
    /// layouts, pipeline layouts, render pipelines and compute pipelines each, 16384 bind
    /// groups. Destroying some makes room once the GPU is done with them; a creation at the
    /// limit waits for those that are only waiting for the GPU.
    pub fn create_bind_group_layout(
        &mut self,
        desc: &BindGroupLayoutDescriptor<'_>,
    ) -> Result<BindGroupLayout, RhiError> {
        self.alive()?;
        let entries = validate_bind_group_layout(desc, &self.limits)?;
        self.bind_group_layouts.reserve()?;
        let obj = self.backend.create_bind_group_layout(&entries)?;
        self.bind_group_layouts.insert(GroupLayoutEntry {
            info: BindGroupLayoutInfo { entries },
            users: 0,
            obj,
        })
    }

    /// A bind group layout's bindings.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn bind_group_layout_info(
        &self,
        layout: BindGroupLayout,
    ) -> Result<BindGroupLayoutInfo, RhiError> {
        self.alive()?;
        Ok(self.bind_group_layouts.get(layout)?.info.clone())
    }

    /// Destroys a bind group layout.
    ///
    /// # Errors
    ///
    /// [`RhiError::ResourceInUse`] while a bind group or pipeline layout uses it; otherwise as
    /// [`Self::destroy_shader_module`].
    pub fn destroy_bind_group_layout(&mut self, layout: BindGroupLayout) -> Result<(), RhiError> {
        self.alive()?;
        in_use(
            ResourceKind::BindGroupLayout,
            self.bind_group_layouts.get(layout)?.users,
        )?;
        let entry = self.bind_group_layouts.remove(layout)?;
        self.backend.destroy_bind_group_layout(entry.obj);
        Ok(())
    }

    // -- bind groups ----------------------------------------------------------------------

    /// Creates a bind group: one resource for every binding of `layout`. While it lives, the
    /// layout and every bound buffer, sampler and texture view cannot be destroyed.
    ///
    /// # Errors
    ///
    /// The handles' errors; [`RhiError::InvalidDescriptor`] for a missing, extra or duplicate
    /// binding, a resource of the wrong kind, usage, range or format; otherwise as
    /// [`Self::create_buffer`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
    ///     label: None,
    ///     entries: &[BindGroupLayoutEntry {
    ///         binding: 0,
    ///         visibility: ShaderStages::COMPUTE,
    ///         ty: BindingType::Buffer {
    ///             ty: BufferBindingType::Storage { read_only: true },
    ///             has_dynamic_offset: false,
    ///             min_binding_size: None,
    ///         },
    ///     }],
    /// })?;
    /// // A uniform buffer where the layout asks for a storage buffer: the usage is checked.
    /// let uniform = device.create_buffer(&BufferDescriptor { label: None, size: 64, usage: BufferUsages::UNIFORM })?;
    /// let result = device.create_bind_group(layout, &BindGroupDescriptor {
    ///     label: None,
    ///     entries: &[BindGroupEntry {
    ///         binding: 0,
    ///         resource: BindingResource::Buffer(BufferBinding { buffer: uniform, offset: 0, size: None }),
    ///     }],
    /// });
    /// assert!(matches!(result, Err(RhiError::InvalidDescriptor { .. })));
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn create_bind_group(
        &mut self,
        layout: BindGroupLayout,
        desc: &BindGroupDescriptor<'_>,
    ) -> Result<BindGroup, RhiError> {
        const KIND: ResourceKind = ResourceKind::BindGroup;
        self.alive()?;
        let layout_entry = self.bind_group_layouts.get(layout)?;
        let slots = &layout_entry.info.entries;
        if desc.entries.len() != slots.len() {
            return Err(RhiError::invalid(
                KIND,
                "a bind group has exactly one entry for every binding of its layout",
            ));
        }
        let mut entries: Vec<BindGroupEntry> = desc.entries.to_vec();
        entries.sort_by_key(|entry| entry.binding);
        for (entry, slot) in entries.iter_mut().zip(slots) {
            if entry.binding != slot.binding {
                return Err(RhiError::invalid(
                    KIND,
                    "an entry's binding is missing from the layout or appears twice",
                ));
            }
            match (slot.ty, &mut entry.resource) {
                (
                    BindingType::Buffer {
                        ty,
                        min_binding_size,
                        ..
                    },
                    BindingResource::Buffer(binding),
                ) => {
                    let buffer = &self.buffers.get(binding.buffer)?.info;
                    let size =
                        check_buffer_binding(ty, min_binding_size, buffer, binding, &self.limits)?;
                    binding.size = NonZeroU64::new(size);
                }
                (BindingType::Sampler(ty), BindingResource::Sampler(sampler)) => {
                    check_sampler_binding(ty, &self.samplers.get(*sampler)?.info)?;
                }
                (
                    ty @ (BindingType::Texture { .. } | BindingType::StorageTexture { .. }),
                    BindingResource::TextureView(view),
                ) => {
                    let view = &self.views.get(*view)?.info;
                    let texture = &self.textures.get(view.texture)?.info;
                    check_texture_binding(&ty, view, texture)?;
                }
                _ => {
                    return Err(RhiError::invalid(
                        KIND,
                        "an entry's resource is not of its binding's kind",
                    ));
                }
            }
        }
        self.bind_groups.reserve()?;
        let bound = entries
            .iter()
            .map(|entry| {
                let obj = match entry.resource {
                    BindingResource::Buffer(binding) => BoundObj::Buffer {
                        obj: &self.buffers.get(binding.buffer)?.obj,
                        offset: binding.offset,
                        size: binding
                            .size
                            .ok_or(RhiError::invalid(KIND, "a buffer range is empty"))?,
                    },
                    BindingResource::Sampler(sampler) => {
                        BoundObj::Sampler(&self.samplers.get(sampler)?.obj)
                    }
                    BindingResource::TextureView(view) => {
                        BoundObj::TextureView(&self.views.get(view)?.obj)
                    }
                };
                Ok((entry.binding, obj))
            })
            .collect::<Result<Vec<_>, RhiError>>()?;
        let obj = self.backend.create_bind_group(&layout_entry.obj, &bound)?;
        drop(bound);
        for entry in &entries {
            self.add_user(entry.resource, true)?;
        }
        let layout_entry = self.bind_group_layouts.get_mut(layout)?;
        layout_entry.users = layout_entry.users.saturating_add(1);
        self.bind_groups.insert(GroupEntry {
            info: BindGroupInfo { layout, entries },
            obj,
        })
    }

    /// Counts a bind group as a user of a bound resource (`add`) or stops counting it.
    fn add_user(&mut self, resource: BindingResource, add: bool) -> Result<(), RhiError> {
        let users = match resource {
            BindingResource::Buffer(binding) => &mut self.buffers.get_mut(binding.buffer)?.users,
            BindingResource::Sampler(sampler) => &mut self.samplers.get_mut(sampler)?.users,
            BindingResource::TextureView(view) => &mut self.views.get_mut(view)?.users,
        };
        *users = if add {
            users.saturating_add(1)
        } else {
            users.saturating_sub(1)
        };
        Ok(())
    }

    /// A bind group's layout and entries.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn bind_group_info(&self, group: BindGroup) -> Result<BindGroupInfo, RhiError> {
        self.alive()?;
        Ok(self.bind_groups.get(group)?.info.clone())
    }

    /// Destroys a bind group, releasing its layout and resources.
    ///
    /// # Errors
    ///
    /// As [`Self::destroy_shader_module`].
    pub fn destroy_bind_group(&mut self, group: BindGroup) -> Result<(), RhiError> {
        self.alive()?;
        let entry = self.bind_groups.remove(group)?;
        // Resources with users cannot be destroyed, so everything referenced is alive.
        for bound in &entry.info.entries {
            self.add_user(bound.resource, false)?;
        }
        let layout = self.bind_group_layouts.get_mut(entry.info.layout)?;
        layout.users = layout.users.saturating_sub(1);
        self.backend.destroy_bind_group(entry.obj);
        Ok(())
    }

    // -- pipeline layouts -----------------------------------------------------------------

    /// Creates a pipeline layout. Its bind group layouts cannot be destroyed while it lives.
    ///
    /// # Errors
    ///
    /// The handles' errors; [`RhiError::LimitExceeded`] for too many groups or bindings per
    /// stage; otherwise as [`Self::create_bind_group_layout`].
    pub fn create_pipeline_layout(
        &mut self,
        desc: &PipelineLayoutDescriptor<'_>,
    ) -> Result<PipelineLayout, RhiError> {
        self.alive()?;
        let serial = self.next_serial()?;
        let groups = desc
            .bind_group_layouts
            .iter()
            .map(|layout| self.bind_group_layouts.get(*layout))
            .collect::<Result<Vec<_>, RhiError>>()?;
        let entries: Vec<&[BindGroupLayoutEntry]> = groups
            .iter()
            .map(|group| group.info.entries.as_slice())
            .collect();
        validate_pipeline_layout(&entries, &self.limits)?;
        self.pipeline_layouts.reserve()?;
        let objs: Vec<&BindGroupLayoutObj> = groups.iter().map(|group| &group.obj).collect();
        let obj = self.backend.create_pipeline_layout(&objs)?;
        for layout in desc.bind_group_layouts {
            let group = self.bind_group_layouts.get_mut(*layout)?;
            group.users = group.users.saturating_add(1);
        }
        self.pipeline_layouts.insert(PipelineLayoutEntry {
            info: PipelineLayoutInfo {
                bind_group_layouts: desc.bind_group_layouts.to_vec(),
            },
            serial,
            users: 0,
            obj,
        })
    }

    /// A pipeline layout's bind group layouts.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn pipeline_layout_info(
        &self,
        layout: PipelineLayout,
    ) -> Result<PipelineLayoutInfo, RhiError> {
        self.alive()?;
        Ok(self.pipeline_layouts.get(layout)?.info.clone())
    }

    /// Destroys a pipeline layout; cached pipelines compiled with it are dropped.
    ///
    /// # Errors
    ///
    /// [`RhiError::ResourceInUse`] while a pipeline uses it; otherwise as
    /// [`Self::destroy_shader_module`].
    pub fn destroy_pipeline_layout(&mut self, layout: PipelineLayout) -> Result<(), RhiError> {
        self.alive()?;
        in_use(
            ResourceKind::PipelineLayout,
            self.pipeline_layouts.get(layout)?.users,
        )?;
        let entry = self.pipeline_layouts.remove(layout)?;
        for group in &entry.info.bind_group_layouts {
            let group = self.bind_group_layouts.get_mut(*group)?;
            group.users = group.users.saturating_sub(1);
        }
        self.cache.purge(entry.serial);
        self.backend.collect_pipelines();
        self.backend.destroy_pipeline_layout(entry.obj);
        Ok(())
    }

    // -- render pipelines -----------------------------------------------------------------

    fn prepare_render(
        &mut self,
        desc: &RenderPipelineDescriptor<'_>,
        options: &RenderPipelineOptions,
    ) -> Result<PreparedRender, RhiError> {
        self.alive()?;
        self.require(options.required_features())?;
        let layout = self.pipeline_layouts.get(desc.layout)?;
        let groups = layout
            .info
            .bind_group_layouts
            .iter()
            .map(|group| {
                self.bind_group_layouts
                    .get(*group)
                    .map(|group| group.info.entries.as_slice())
            })
            .collect::<Result<Vec<_>, RhiError>>()?;
        let vertex_module = self.shader_modules.get(desc.vertex.module)?;
        let vertex = Stage {
            module: vertex_module.serial,
            entry: vertex_module
                .parsed
                .entry_point(ShaderStage::Vertex, desc.vertex.entry_point)?,
        };
        let fragment_module = desc
            .fragment
            .map(|fragment| self.shader_modules.get(fragment.module))
            .transpose()?;
        let fragment = match (desc.fragment, fragment_module) {
            (Some(state), Some(module)) => Some(Stage {
                module: module.serial,
                entry: module
                    .parsed
                    .entry_point(ShaderStage::Fragment, state.entry_point)?,
            }),
            _ => None,
        };
        let (key, info) = validate_render(
            desc,
            options,
            layout.serial,
            &groups,
            vertex,
            fragment,
            &self.limits,
        )?;
        // Vulkan counts an output without a color target too (DECISIONS.md #66). Outputs are
        // sorted by location.
        if self.backend.native()
            && let Some((location, _)) = fragment.and_then(|stage| stage.entry.outputs.last())
            && *location >= self.limits.max_color_attachments
        {
            return Err(RhiError::limit(
                "max_color_attachments",
                u64::from(*location).saturating_add(1),
                self.limits.max_color_attachments,
            ));
        }
        let stages: Vec<&EntryReflection> = core::iter::once(vertex.entry)
            .chain(fragment.map(|stage| stage.entry))
            .collect();
        let meta = key.meta(late_sizes(&stages, &groups));
        let info = (info, meta);
        if let Some(obj) = self.cache.render.get(&key) {
            let obj = obj.clone();
            self.cache.hits = self.cache.hits.saturating_add(1);
            return Ok((key, info, Prepared::Cached(obj)));
        }
        let backend = &mut self.backend;
        let mut compile = || {
            backend.render_job(
                &layout.obj,
                &vertex_module.obj,
                fragment_module.map(|module| &module.obj),
                &key,
            )
        };
        let mut job = compile();
        if make_room(&job, "live_render_pipelines", &mut self.cache.render) {
            job = compile();
        }
        let job = job?;
        self.cache.misses = self.cache.misses.saturating_add(1);
        Ok((key, info, Prepared::Compile(job)))
    }

    fn install_render(
        &mut self,
        finished: Finished<RenderKey, (RenderPipelineInfo, PipelineMeta), RenderPipelineObj>,
    ) -> Result<RenderPipeline, RhiError> {
        self.alive()?;
        // The layout may have been destroyed while the pipeline compiled.
        self.pipeline_layouts.get(finished.sources.layout)?;
        self.render_pipelines.reserve()?;
        self.backend.finish_pipeline(&finished.obj)?;
        if finished.compiled && self.reachable(&finished.sources) {
            self.cache
                .render
                .entry(finished.key)
                .or_insert_with(|| finished.obj.clone());
        }
        let layout = self.pipeline_layouts.get_mut(finished.sources.layout)?;
        layout.users = layout.users.saturating_add(1);
        let (info, meta) = finished.info;
        self.render_pipelines.insert(RenderEntry {
            info,
            meta,
            obj: finished.obj,
        })
    }

    /// Creates a render pipeline, compiling it on the calling thread unless an equal one is in
    /// the pipeline cache. Its layout cannot be destroyed while it lives.
    ///
    /// While [`Self::compile_render_pipeline`] works on an equal
    /// pipeline, this one compiles it itself if that has not begun, and waits for it if it has:
    /// a pipeline that is needed now never stands behind others in the executor's queue.
    ///
    /// # Errors
    ///
    /// The handles' errors; [`RhiError::ShaderInterface`] when a shader does not fit the
    /// layout, the vertex buffers or the color targets; [`RhiError::InvalidDescriptor`] /
    /// [`RhiError::LimitExceeded`] for the descriptor's own rules; otherwise as
    /// [`Self::create_buffer`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
    /// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
    /// # let source = ShaderSource::SpirV(&spirv);
    /// # let module = device.create_shader_module(&ShaderModuleDescriptor { label: None, source })?;
    /// # let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    /// // The fragment shader writes floats to `@location(0)`, but the target holds integers.
    /// let result = device.create_render_pipeline(&RenderPipelineDescriptor {
    ///     label: Some("mismatch"),
    ///     layout,
    ///     vertex: VertexState { module, entry_point: Some("vs"), buffers: &[] },
    ///     primitive: PrimitiveState::default(),
    ///     depth_stencil: None,
    ///     multisample: MultisampleState::default(),
    ///     fragment: Some(FragmentState { module, entry_point: Some("fs"), targets: &[Some(TextureFormat::R32Uint.into())] }),
    /// });
    /// assert!(matches!(result, Err(RhiError::ShaderInterface { stage: ShaderStage::Fragment, .. })));
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn create_render_pipeline(
        &mut self,
        desc: &RenderPipelineDescriptor<'_>,
    ) -> Result<RenderPipeline, RhiError> {
        self.create_render_pipeline_with(desc, &RenderPipelineOptions::default())
    }

    /// [`Self::create_render_pipeline`] with state that needs an optional feature.
    ///
    /// # Errors
    ///
    /// [`RhiError::UnsupportedFeatures`] for an option whose feature the device was created
    /// without, then as [`Self::create_render_pipeline`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
    /// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
    /// # let source = ShaderSource::SpirV(&spirv);
    /// let clamp = adapter.features() & DeviceFeatures::DEPTH_CLAMP;
    /// let mut device = adapter.request_device_with_features(&DeviceDescriptor::default(), clamp)?;
    /// # let module = device.create_shader_module(&ShaderModuleDescriptor { label: None, source })?;
    /// # let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    /// let casters = RenderPipelineDescriptor {
    ///     label: Some("shadow casters"),
    ///     layout,
    ///     vertex: VertexState { module, entry_point: Some("vs"), buffers: &[] },
    ///     primitive: PrimitiveState::default(),
    ///     depth_stencil: Some(DepthStencilState {
    ///         format: TextureFormat::Depth32Float,
    ///         depth_write_enabled: true,
    ///         depth_compare: CompareFunction::Less,
    ///         stencil: StencilState::default(),
    ///         bias: DepthBiasState::default(),
    ///     }),
    ///     multisample: MultisampleState::default(),
    ///     fragment: None,
    /// };
    /// let options = RenderPipelineOptions::default().with_depth_clamp(!clamp.is_empty());
    /// device.create_render_pipeline_with(&casters, &options)?;
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn create_render_pipeline_with(
        &mut self,
        desc: &RenderPipelineDescriptor<'_>,
        options: &RenderPipelineOptions,
    ) -> Result<RenderPipeline, RhiError> {
        let (key, info, prepared) = self.prepare_render(desc, options)?;
        let sources = Sources {
            layout: desc.layout,
            modules: [Some(desc.vertex.module), desc.fragment.map(|f| f.module)],
        };
        let made = match prepared {
            Prepared::Cached(obj) => Ok((obj, false)),
            Prepared::Compile(job) => (self.failures.pipeline())
                .and_then(|()| job.run())
                .map(|obj| (obj, true)),
        };
        let finished = made.map(|(obj, compiled)| Finished {
            sources,
            key,
            info,
            obj,
            compiled,
        });
        self.install(finished, Self::install_render)
    }

    /// Validates a render pipeline now and compiles it on `executor`'s blocking pool, off the
    /// frame thread (a cache hit needs no compilation). Install the result with
    /// [`Self::poll_render_pipeline`] or [`Self::wait_render_pipeline`].
    ///
    /// Equal requests share one compilation: while one compiles, the others hold no thread of the
    /// pool. One that has not begun can be taken back with [`PendingRenderPipeline::cancel`].
    ///
    /// # Errors
    ///
    /// The descriptor errors of [`Self::create_render_pipeline`]; compilation errors arrive
    /// when polling.
    pub fn compile_render_pipeline(
        &mut self,
        desc: &RenderPipelineDescriptor<'_>,
        executor: &Executor,
    ) -> Result<PendingRenderPipeline, RhiError> {
        self.compile_render_pipeline_with(desc, &RenderPipelineOptions::default(), executor)
    }

    /// [`Self::compile_render_pipeline`] with state that needs an optional feature.
    ///
    /// # Errors
    ///
    /// [`RhiError::UnsupportedFeatures`] for an option whose feature the device was created
    /// without, then as [`Self::compile_render_pipeline`].
    pub fn compile_render_pipeline_with(
        &mut self,
        desc: &RenderPipelineDescriptor<'_>,
        options: &RenderPipelineOptions,
        executor: &Executor,
    ) -> Result<PendingRenderPipeline, RhiError> {
        let (key, info, prepared) = self.prepare_render(desc, options)?;
        let sources = Sources {
            layout: desc.layout,
            modules: [Some(desc.vertex.module), desc.fragment.map(|f| f.module)],
        };
        let (kind, parts) = ((self.id, ResourceKind::RenderPipeline), (key, info));
        Ok(PendingRenderPipeline(match prepared {
            Prepared::Cached(obj) => Pending::ready(kind, sources, parts, Ok(obj)),
            Prepared::Compile(job) => match self.failures.pipeline() {
                Err(error) => Pending::ready(kind, sources, parts, Err(error)),
                Ok(()) => {
                    let shared = job.shared();
                    let job = move || job.run_unless_shared();
                    Pending::compiling(kind, sources, parts, executor, shared, job)
                }
            },
        }))
    }

    /// Installs a compiled render pipeline: `None` while it compiles, then its result once.
    ///
    /// # Errors
    ///
    /// The compilation's errors, [`RhiError::Task`] if the task failed (or the result was
    /// already taken), [`RhiError::StaleHandle`] if the layout was destroyed meanwhile,
    /// [`RhiError::DeviceLost`].
    pub fn poll_render_pipeline(
        &mut self,
        pending: &mut PendingRenderPipeline,
    ) -> Option<Result<RenderPipeline, RhiError>> {
        let finished = pending.0.poll(self.id)?;
        Some(self.install(finished, Self::install_render))
    }

    /// Blocks until a render pipeline is compiled and installs it. Only outside pool work
    /// (a loading screen, a test); from a worker or a frame it returns
    /// [`RhiError::Task`] with `AsyncError::WouldBlock`.
    ///
    /// # Errors
    ///
    /// As [`Self::poll_render_pipeline`].
    pub fn wait_render_pipeline(
        &mut self,
        pending: PendingRenderPipeline,
    ) -> Result<RenderPipeline, RhiError> {
        let finished = pending.0.wait(self.id);
        self.install(finished, Self::install_render)
    }

    /// A render pipeline's properties.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn render_pipeline_info(
        &self,
        pipeline: RenderPipeline,
    ) -> Result<RenderPipelineInfo, RhiError> {
        self.alive()?;
        Ok(self.render_pipelines.get(pipeline)?.info.clone())
    }

    /// Destroys a render pipeline, releasing its layout. A cached copy stays in the cache until
    /// one of its shader modules or its pipeline layout is destroyed, or, on the native provider, until a
    /// new pipeline needs its place.
    ///
    /// # Errors
    ///
    /// As [`Self::destroy_shader_module`].
    pub fn destroy_render_pipeline(&mut self, pipeline: RenderPipeline) -> Result<(), RhiError> {
        self.alive()?;
        let entry = self.render_pipelines.remove(pipeline)?;
        let layout = self.pipeline_layouts.get_mut(entry.info.layout)?;
        layout.users = layout.users.saturating_sub(1);
        drop(entry);
        self.backend.collect_pipelines();
        Ok(())
    }

    // -- compute pipelines ----------------------------------------------------------------

    fn prepare_compute(
        &mut self,
        desc: &ComputePipelineDescriptor<'_>,
    ) -> Result<PreparedCompute, RhiError> {
        self.alive()?;
        let layout = self.pipeline_layouts.get(desc.layout)?;
        let groups = layout
            .info
            .bind_group_layouts
            .iter()
            .map(|group| {
                self.bind_group_layouts
                    .get(*group)
                    .map(|group| group.info.entries.as_slice())
            })
            .collect::<Result<Vec<_>, RhiError>>()?;
        let module = self.shader_modules.get(desc.module)?;
        let stage = Stage {
            module: module.serial,
            entry: module
                .parsed
                .entry_point(ShaderStage::Compute, desc.entry_point)?,
        };
        let (key, info) = validate_compute(desc, layout.serial, &groups, stage, &self.limits)?;
        let meta = PipelineMeta {
            late_sizes: late_sizes(&[stage.entry], &groups),
            ..PipelineMeta::default()
        };
        let info = (info, meta);
        if let Some(obj) = self.cache.compute.get(&key) {
            let obj = obj.clone();
            self.cache.hits = self.cache.hits.saturating_add(1);
            return Ok((key, info, Prepared::Cached(obj)));
        }
        let backend = &mut self.backend;
        let mut compile = || backend.compute_job(&layout.obj, &module.obj, &key);
        let mut job = compile();
        if make_room(&job, "live_compute_pipelines", &mut self.cache.compute) {
            job = compile();
        }
        let job = job?;
        self.cache.misses = self.cache.misses.saturating_add(1);
        Ok((key, info, Prepared::Compile(job)))
    }

    fn install_compute(
        &mut self,
        finished: Finished<ComputeKey, (ComputePipelineInfo, PipelineMeta), ComputePipelineObj>,
    ) -> Result<ComputePipeline, RhiError> {
        self.alive()?;
        self.pipeline_layouts.get(finished.sources.layout)?;
        self.compute_pipelines.reserve()?;
        self.backend.finish_pipeline(&finished.obj)?;
        if finished.compiled && self.reachable(&finished.sources) {
            self.cache
                .compute
                .entry(finished.key)
                .or_insert_with(|| finished.obj.clone());
        }
        let layout = self.pipeline_layouts.get_mut(finished.sources.layout)?;
        layout.users = layout.users.saturating_add(1);
        let (info, meta) = finished.info;
        self.compute_pipelines.insert(ComputeEntry {
            info,
            meta,
            obj: finished.obj,
        })
    }

    /// Creates a compute pipeline; see [`Self::create_render_pipeline`].
    ///
    /// # Errors
    ///
    /// As [`Self::create_render_pipeline`]; a workgroup over the limits is a
    /// [`RhiError::ShaderInterface`].
    pub fn create_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDescriptor<'_>,
    ) -> Result<ComputePipeline, RhiError> {
        let (key, info, prepared) = self.prepare_compute(desc)?;
        let sources = Sources {
            layout: desc.layout,
            modules: [Some(desc.module), None],
        };
        let made = match prepared {
            Prepared::Cached(obj) => Ok((obj, false)),
            Prepared::Compile(job) => (self.failures.pipeline())
                .and_then(|()| job.run())
                .map(|obj| (obj, true)),
        };
        let finished = made.map(|(obj, compiled)| Finished {
            sources,
            key,
            info,
            obj,
            compiled,
        });
        self.install(finished, Self::install_compute)
    }

    /// Compiles a compute pipeline off the frame thread; see
    /// [`Self::compile_render_pipeline`].
    ///
    /// # Errors
    ///
    /// The descriptor errors of [`Self::create_compute_pipeline`].
    pub fn compile_compute_pipeline(
        &mut self,
        desc: &ComputePipelineDescriptor<'_>,
        executor: &Executor,
    ) -> Result<PendingComputePipeline, RhiError> {
        let (key, info, prepared) = self.prepare_compute(desc)?;
        let sources = Sources {
            layout: desc.layout,
            modules: [Some(desc.module), None],
        };
        let (kind, parts) = ((self.id, ResourceKind::ComputePipeline), (key, info));
        Ok(PendingComputePipeline(match prepared {
            Prepared::Cached(obj) => Pending::ready(kind, sources, parts, Ok(obj)),
            Prepared::Compile(job) => match self.failures.pipeline() {
                Err(error) => Pending::ready(kind, sources, parts, Err(error)),
                Ok(()) => {
                    let shared = job.shared();
                    let job = move || job.run_unless_shared();
                    Pending::compiling(kind, sources, parts, executor, shared, job)
                }
            },
        }))
    }

    /// Installs a compiled compute pipeline; see [`Self::poll_render_pipeline`].
    ///
    /// # Errors
    ///
    /// As [`Self::poll_render_pipeline`].
    pub fn poll_compute_pipeline(
        &mut self,
        pending: &mut PendingComputePipeline,
    ) -> Option<Result<ComputePipeline, RhiError>> {
        let finished = pending.0.poll(self.id)?;
        Some(self.install(finished, Self::install_compute))
    }

    /// Blocks until a compute pipeline is compiled; see [`Self::wait_render_pipeline`].
    ///
    /// # Errors
    ///
    /// As [`Self::poll_render_pipeline`].
    pub fn wait_compute_pipeline(
        &mut self,
        pending: PendingComputePipeline,
    ) -> Result<ComputePipeline, RhiError> {
        let finished = pending.0.wait(self.id);
        self.install(finished, Self::install_compute)
    }

    /// A compute pipeline's properties.
    ///
    /// # Errors
    ///
    /// As [`Self::buffer_info`].
    pub fn compute_pipeline_info(
        &self,
        pipeline: ComputePipeline,
    ) -> Result<ComputePipelineInfo, RhiError> {
        self.alive()?;
        Ok(self.compute_pipelines.get(pipeline)?.info)
    }

    /// Destroys a compute pipeline; see [`Self::destroy_render_pipeline`].
    ///
    /// # Errors
    ///
    /// As [`Self::destroy_shader_module`].
    pub fn destroy_compute_pipeline(&mut self, pipeline: ComputePipeline) -> Result<(), RhiError> {
        self.alive()?;
        let entry = self.compute_pipelines.remove(pipeline)?;
        let layout = self.pipeline_layouts.get_mut(entry.info.layout)?;
        layout.users = layout.users.saturating_sub(1);
        drop(entry);
        self.backend.collect_pipelines();
        Ok(())
    }

    /// Installs what a compilation came to. If that is nothing, what it held goes back, and
    /// the device learns if the driver lost it meanwhile.
    fn install<F, H>(
        &mut self,
        finished: Result<F, RhiError>,
        with: impl FnOnce(&mut Self, F) -> Result<H, RhiError>,
    ) -> Result<H, RhiError> {
        let installed = finished.and_then(|finished| with(self, finished));
        if installed.is_err() {
            self.backend.collect_pipelines();
        }
        installed
    }

    /// Whether a pipeline may enter the cache. Serials are never reused, so once a module is
    /// gone nothing asks for its pipelines again, and nothing would take them out.
    fn reachable(&self, sources: &Sources) -> bool {
        let mut modules = sources.modules.iter().flatten();
        modules.all(|module| self.shader_modules.get(*module).is_ok())
    }

    // -- pipeline cache -------------------------------------------------------------------

    /// The pipeline cache's counters.
    #[must_use]
    pub fn pipeline_cache_stats(&self) -> PipelineCacheStats {
        PipelineCacheStats {
            hits: self.cache.hits,
            misses: self.cache.misses,
            entries: self
                .cache
                .render
                .len()
                .saturating_add(self.cache.compute.len()),
        }
    }

    /// Drops every cached pipeline; live pipelines are not affected. The counters stay.
    pub fn clear_pipeline_cache(&mut self) {
        self.cache.render.clear();
        self.cache.compute.clear();
        self.backend.collect_pipelines();
    }
}
