//! Pipelines and shader modules compiled off the frame thread, as pragma.core async tasks (DECISIONS.md #2).
//!
//! [`Device::compile_render_pipeline`](crate::Device::compile_render_pipeline) validates the
//! descriptor on the calling thread — every descriptor error is reported there, synchronously —
//! and hands only the backend compilation to the executor's blocking pool. The result is
//! installed on the device when the caller polls it, at a point of its choosing (usually the
//! start of a frame): the device itself is never touched from another thread.
//!
//! Equal requests share one compilation. A task that finds another one compiling the same
//! pipeline ends at once, so that it does not hold a thread the program needs, and its request
//! then waits for the other (DECISIONS.md #116).

use core::fmt;
use core::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use pragma_core::tasks::{AsyncError, AsyncHandle, Executor};

use crate::backend::{AdmittedShader, ComputePipelineObj, RenderPipelineObj, Shared};
use crate::pipeline::{
    ComputeKey, ComputePipelineInfo, PipelineMeta, RenderKey, RenderPipelineInfo,
};
use crate::{PipelineLayout, ResourceKind, RhiError, ShaderModule};

/// Where a task stands, as it and the program see it. Whoever moves it out of `WAITING` has it.
#[derive(Debug, Default)]
struct Progress(AtomicU8);

impl Progress {
    const WAITING: u8 = 0;
    const BEGUN: u8 = 1;
    const CANCELLED: u8 = 2;
    /// It ended, and an equal task brings its result.
    const LEFT: u8 = 3;

    fn leave_waiting(&self, to: u8) -> bool {
        // The result travels through the task, so nothing else is ordered by this.
        let order = Ordering::Relaxed;
        let moved = self.0.compare_exchange(Self::WAITING, to, order, order);
        moved.is_ok()
    }

    fn is(&self, state: u8) -> bool {
        self.0.load(Ordering::Acquire) == state
    }
}

enum State<T> {
    /// There without a task: from the pipeline cache, or failed before one was made.
    Ready(Result<T, RhiError>),
    Running(AsyncHandle<Result<T, RhiError>>),
    Taken,
}

/// Work for one device on the blocking pool of an executor.
struct Work<T> {
    device: u32,
    resource: ResourceKind,
    state: State<T>,
    progress: Arc<Progress>,
    /// The compilation that equal requests share, if there are any.
    shared: Shared,
}

impl<T: Send + 'static> Work<T> {
    fn ready(device: u32, resource: ResourceKind, result: Result<T, RhiError>) -> Self {
        let progress = Progress(AtomicU8::new(Progress::BEGUN));
        Self {
            device,
            resource,
            state: State::Ready(result),
            progress: Arc::new(progress),
            shared: Shared::default(),
        }
    }

    /// Hands `work` to the executor. It says whether it left the result to an equal one.
    fn begin(
        device: u32,
        resource: ResourceKind,
        executor: &Executor,
        shared: Shared,
        work: impl FnOnce() -> Result<(T, bool), RhiError> + Send + 'static,
    ) -> Self {
        let progress = Arc::new(Progress::default());
        let task = {
            let progress = Arc::clone(&progress);
            executor.unblock(move || {
                if !progress.leave_waiting(Progress::BEGUN) {
                    return Err(RhiError::Task(AsyncError::Cancelled));
                }
                let (made, left) = work()?;
                if left {
                    progress.0.store(Progress::LEFT, Ordering::Release);
                }
                Ok(made)
            })
        };
        Self {
            device,
            resource,
            state: State::Running(task),
            progress,
            shared,
        }
    }

    fn is_ready(&self) -> bool {
        match &self.state {
            State::Ready(_) | State::Taken => true,
            State::Running(task) => {
                task.is_finished() && (!self.progress.is(Progress::LEFT) || self.shared.ended())
            }
        }
    }

    fn has_begun(&self) -> bool {
        !self.progress.is(Progress::WAITING) && !self.progress.is(Progress::CANCELLED)
    }

    fn cancel(&mut self) -> bool {
        // A task that the executor refused has nothing to take back.
        if self.is_ready() || !self.progress.leave_waiting(Progress::CANCELLED) {
            return false;
        }
        // Dropping the task gives its place in the executor's queue back.
        self.state = State::Ready(Err(RhiError::Task(AsyncError::Cancelled)));
        true
    }

    /// Work was checked for the device that began it, and its objects belong to that one.
    const fn owned_by(&self, device: u32) -> Result<(), RhiError> {
        if self.device == device {
            return Ok(());
        }
        Err(RhiError::ForeignHandle {
            resource: self.resource,
        })
    }

    /// `None` while it runs; the result once, then [`AsyncError::Consumed`]. Another device gets
    /// an error and leaves the result.
    fn poll(&mut self, device: u32) -> Option<Result<T, RhiError>> {
        if let Err(foreign) = self.owned_by(device) {
            return Some(Err(foreign));
        }
        if !self.is_ready() {
            return None;
        }
        match core::mem::replace(&mut self.state, State::Taken) {
            State::Ready(result) => Some(result),
            State::Running(mut task) => match task.poll_ready() {
                Some(result) => Some(self.join(result, Shared::result)),
                None => {
                    self.state = State::Running(task);
                    None
                }
            },
            State::Taken => Some(Err(RhiError::Task(AsyncError::Consumed))),
        }
    }

    /// Blocks until it ends. What went wrong with it is told to any device.
    fn wait(mut self, device: u32) -> Result<T, RhiError> {
        let result = match core::mem::replace(&mut self.state, State::Taken) {
            State::Ready(result) => result,
            State::Running(task) => {
                let result = task.wait();
                self.join(result, Shared::wait)
            }
            State::Taken => Err(RhiError::Task(AsyncError::Consumed)),
        };
        let made = result?;
        self.owned_by(device)?;
        Ok(made)
    }

    /// The result of the task, or of the equal one it left its result to.
    fn join(
        &self,
        result: Result<Result<T, RhiError>, AsyncError>,
        shared: impl FnOnce(&Shared) -> Result<(), RhiError>,
    ) -> Result<T, RhiError> {
        let made = result.map_err(RhiError::Task)??;
        if self.progress.is(Progress::LEFT) {
            shared(&self.shared)?;
        }
        Ok(made)
    }
}

/// The handles a pipeline was requested with. Any of them may be gone when it arrives.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sources {
    pub(crate) layout: PipelineLayout,
    pub(crate) modules: [Option<ShaderModule>; 2],
}

/// What a finished compilation installs on the device.
pub(crate) struct Finished<K, I, O> {
    pub(crate) sources: Sources,
    pub(crate) key: K,
    pub(crate) info: I,
    pub(crate) obj: O,
    /// Whether the object was compiled now (and belongs in the cache) or came from it.
    pub(crate) compiled: bool,
}

pub(crate) struct Pending<K, I, O> {
    sources: Sources,
    parts: Option<(K, I)>,
    /// The object, and whether it was compiled now.
    work: Work<(O, bool)>,
}

impl<K, I, O: Send + 'static> Pending<K, I, O> {
    /// A pipeline that is there already, or that will never be.
    pub(crate) fn ready(
        (device, resource): (u32, ResourceKind),
        sources: Sources,
        (key, info): (K, I),
        obj: Result<O, RhiError>,
    ) -> Self {
        Self {
            sources,
            parts: Some((key, info)),
            work: Work::ready(device, resource, obj.map(|obj| (obj, false))),
        }
    }

    /// Hands the compilation to the executor.
    pub(crate) fn compiling(
        (device, resource): (u32, ResourceKind),
        sources: Sources,
        (key, info): (K, I),
        executor: &Executor,
        shared: Shared,
        job: impl FnOnce() -> Result<(O, bool), RhiError> + Send + 'static,
    ) -> Self {
        let work = move || job().map(|(obj, left)| ((obj, true), left));
        Self {
            sources,
            parts: Some((key, info)),
            work: Work::begin(device, resource, executor, shared, work),
        }
    }

    pub(crate) fn poll(&mut self, device: u32) -> Option<Result<Finished<K, I, O>, RhiError>> {
        let result = self.work.poll(device)?;
        Some(result.and_then(|made| Self::finish(self.sources, self.parts.take(), made)))
    }

    /// Blocks until the compilation finishes; only outside pool work (see
    /// [`AsyncHandle::wait`]), otherwise [`AsyncError::WouldBlock`].
    pub(crate) fn wait(self, device: u32) -> Result<Finished<K, I, O>, RhiError> {
        Self::finish(self.sources, self.parts, self.work.wait(device)?)
    }

    fn finish(
        sources: Sources,
        parts: Option<(K, I)>,
        (obj, compiled): (O, bool),
    ) -> Result<Finished<K, I, O>, RhiError> {
        let (key, info) = parts.ok_or(RhiError::Task(AsyncError::Consumed))?;
        Ok(Finished {
            sources,
            key,
            info,
            obj,
            compiled,
        })
    }
}

impl<K, I, O: Send + 'static> fmt::Debug for Pending<K, I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pending")
            .field("layout", &self.sources.layout)
            .field("ready", &self.work.is_ready())
            .finish_non_exhaustive()
    }
}

/// A render pipeline being compiled on a pragma.core executor's blocking pool; returned by
/// [`Device::compile_render_pipeline`](crate::Device::compile_render_pipeline) and turned into
/// a [`RenderPipeline`](crate::RenderPipeline) by
/// [`Device::poll_render_pipeline`](crate::Device::poll_render_pipeline) or
/// [`Device::wait_render_pipeline`](crate::Device::wait_render_pipeline). Dropping it discards
/// the result.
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
/// # use pragma_core::jobs::{PoolConfig, ThreadPool};
/// # use pragma_core::tasks::{AsyncConfig, Executor};
/// # let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
/// # let executor = Executor::new(&pool, AsyncConfig::default())?;
/// let targets = [Some(TextureFormat::Rgba8Unorm.into())];
/// let desc = RenderPipelineDescriptor {
///     label: Some("compiled on the pool"),
///     layout,
///     vertex: VertexState { module, entry_point: Some("vs"), buffers: &[] },
///     primitive: PrimitiveState::default(),
///     depth_stencil: None,
///     multisample: MultisampleState::default(),
///     fragment: Some(FragmentState { module, entry_point: Some("fs"), targets: &targets }),
/// };
/// let mut pending = device.compile_render_pipeline(&desc, &executor)?;
/// // In a frame loop: poll once per frame and keep drawing the old pipeline until it is ready.
/// let pipeline = loop {
///     if let Some(result) = device.poll_render_pipeline(&mut pending) {
///         break result?;
///     }
///     std::thread::yield_now();
/// };
/// assert!(device.render_pipeline_info(pipeline).is_ok());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
#[must_use = "a compiled pipeline is installed only by polling or waiting on it"]
pub struct PendingRenderPipeline(
    pub(crate) Pending<RenderKey, (RenderPipelineInfo, PipelineMeta), RenderPipelineObj>,
);

impl PendingRenderPipeline {
    /// Whether polling would return a result now.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.0.work.is_ready()
    }

    /// Whether a thread of the executor has begun to compile it. One that waits in the queue has
    /// not, and can still be taken back with [`Self::cancel`]; one from the cache has.
    #[must_use]
    pub fn has_begun(&self) -> bool {
        self.0.work.has_begun()
    }

    /// Takes the compilation back if no thread has begun it: it then never enters the driver, its
    /// place in the executor's queue is free, and polling ends with [`RhiError::Task`] of
    /// `AsyncError::Cancelled`. `false` if it is too late; the result arrives as before. Equal
    /// compilations are not concerned.
    ///
    /// To have a pipeline now that waits in the queue, take it back and create it:
    /// `create_*_pipeline` compiles on the calling thread, also while an equal compilation waits.
    /// If one has begun, creating waits for that one and does not compile twice.
    pub fn cancel(&mut self) -> bool {
        self.0.work.cancel()
    }
}

/// A compute pipeline being compiled; see [`PendingRenderPipeline`].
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
/// # use pragma_core::jobs::{PoolConfig, ThreadPool};
/// # use pragma_core::tasks::{AsyncConfig, Executor};
/// # let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
/// # let executor = Executor::new(&pool, AsyncConfig::default())?;
/// let desc = ComputePipelineDescriptor { label: Some("culling"), layout, module, entry_point: Some("cs") };
/// let pending = device.compile_compute_pipeline(&desc, &executor)?;
/// // Outside pool work (a loading screen), waiting is allowed.
/// let pipeline = device.wait_compute_pipeline(pending)?;
/// assert!(device.compute_pipeline_info(pipeline).is_ok());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
#[must_use = "a compiled pipeline is installed only by polling or waiting on it"]
pub struct PendingComputePipeline(
    pub(crate) Pending<ComputeKey, (ComputePipelineInfo, PipelineMeta), ComputePipelineObj>,
);

impl PendingComputePipeline {
    /// Whether polling would return a result now.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.0.work.is_ready()
    }

    /// Whether a thread of the executor has begun to compile it. One that waits in the queue has
    /// not, and can still be taken back with [`Self::cancel`]; one from the cache has.
    #[must_use]
    pub fn has_begun(&self) -> bool {
        self.0.work.has_begun()
    }

    /// Takes the compilation back if no thread has begun it: it then never enters the driver, its
    /// place in the executor's queue is free, and polling ends with [`RhiError::Task`] of
    /// `AsyncError::Cancelled`. `false` if it is too late; the result arrives as before. Equal
    /// compilations are not concerned.
    ///
    /// To have a pipeline now that waits in the queue, take it back and create it:
    /// `create_*_pipeline` compiles on the calling thread, also while an equal compilation waits.
    /// If one has begun, creating waits for that one and does not compile twice.
    pub fn cancel(&mut self) -> bool {
        self.0.work.cancel()
    }
}

/// A shader module being checked on a pragma.core executor's blocking pool; returned by
/// [`Device::compile_shader_module`](crate::Device::compile_shader_module) and turned into a
/// [`ShaderModule`] by [`Device::poll_shader_module`](crate::Device::poll_shader_module) or
/// [`Device::wait_shader_module`](crate::Device::wait_shader_module) of the same device. Dropping
/// it discards the result.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// # use pragma_core::jobs::{PoolConfig, ThreadPool};
/// # use pragma_core::tasks::{AsyncConfig, Executor};
/// # let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
/// # let executor = Executor::new(&pool, AsyncConfig::default())?;
/// let desc = ShaderModuleDescriptor { label: Some("forward"), source: ShaderSource::SpirV(&spirv) };
/// let mut pending = device.compile_shader_module(&desc, &executor)?;
/// // In a frame loop: poll once per frame, and compile the pipelines once it is there.
/// let module = loop {
///     if let Some(result) = device.poll_shader_module(&mut pending) {
///         break result?;
///     }
///     std::thread::yield_now();
/// };
/// assert_eq!(device.shader_module_info(module)?.entry_points.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use = "a checked module is installed only by polling or waiting on it"]
pub struct PendingShaderModule(Work<AdmittedShader>);

impl PendingShaderModule {
    pub(crate) fn new(
        device: u32,
        executor: &Executor,
        check: impl FnOnce() -> Result<AdmittedShader, RhiError> + Send + 'static,
    ) -> Self {
        let check = move || check().map(|module| (module, false));
        let resource = ResourceKind::ShaderModule;
        Self(Work::begin(
            device,
            resource,
            executor,
            Shared::default(),
            check,
        ))
    }

    /// Whether polling would return a result now.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.0.is_ready()
    }

    /// Whether a thread of the executor has begun to check it.
    #[must_use]
    pub fn has_begun(&self) -> bool {
        self.0.has_begun()
    }

    /// Takes the check back if no thread has begun it; see [`PendingRenderPipeline::cancel`].
    pub fn cancel(&mut self) -> bool {
        self.0.cancel()
    }

    /// What was checked may have been checked for less than another device needs.
    pub(crate) fn poll(&mut self, device: u32) -> Option<Result<AdmittedShader, RhiError>> {
        self.0.poll(device)
    }

    pub(crate) fn wait(self, device: u32) -> Result<AdmittedShader, RhiError> {
        self.0.wait(device)
    }
}

impl fmt::Debug for PendingShaderModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingShaderModule")
            .field("ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}
