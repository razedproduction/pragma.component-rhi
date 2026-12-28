//! Pipelines and shader modules compiled off the frame thread, as pragma.core async tasks (DECISIONS.md #2).
//!
//! [`Device::compile_render_pipeline`](crate::Device::compile_render_pipeline) validates the
//! descriptor on the calling thread — every descriptor error is reported there, synchronously —
//! and hands only the backend compilation to the executor's blocking pool. The result is
//! installed on the device when the caller polls it, at a point of its choosing (usually the
//! start of a frame): the device itself is never touched from another thread.

use core::fmt;

use pragma_core::tasks::{AsyncError, AsyncHandle};

use crate::backend::{AdmittedShader, ComputePipelineObj, RenderPipelineObj};
use crate::pipeline::{
    ComputeKey, ComputePipelineInfo, PipelineMeta, RenderKey, RenderPipelineInfo,
};
use crate::{PipelineLayout, ResourceKind, RhiError, ShaderModule};

enum State<O> {
    /// Served from the pipeline cache: nothing to compile.
    Cached(O),
    Compiling(AsyncHandle<Result<O, RhiError>>),
    Taken,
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
    state: State<O>,
}

impl<K, I, O> Pending<K, I, O> {
    pub(crate) const fn cached(sources: Sources, key: K, info: I, obj: O) -> Self {
        Self {
            sources,
            parts: Some((key, info)),
            state: State::Cached(obj),
        }
    }

    pub(crate) const fn compiling(
        sources: Sources,
        key: K,
        info: I,
        task: AsyncHandle<Result<O, RhiError>>,
    ) -> Self {
        Self {
            sources,
            parts: Some((key, info)),
            state: State::Compiling(task),
        }
    }

    fn is_ready(&self) -> bool {
        match &self.state {
            State::Cached(_) | State::Taken => true,
            State::Compiling(task) => task.is_finished(),
        }
    }

    /// `None` while compiling; the result once, then [`AsyncError::Consumed`].
    pub(crate) fn poll(&mut self) -> Option<Result<Finished<K, I, O>, RhiError>> {
        if let State::Compiling(task) = &self.state
            && !task.is_finished()
        {
            return None;
        }
        Some(match core::mem::replace(&mut self.state, State::Taken) {
            State::Cached(obj) => self.finish(Ok(Ok(obj)), false),
            // Finished: `poll_ready` returns the result without waiting.
            State::Compiling(mut task) => match task.poll_ready() {
                Some(result) => self.finish(result, true),
                None => {
                    self.state = State::Compiling(task);
                    return None;
                }
            },
            State::Taken => Err(RhiError::Task(AsyncError::Consumed)),
        })
    }

    /// Blocks until the compilation finishes; only outside pool work (see
    /// [`AsyncHandle::wait`]), otherwise [`AsyncError::WouldBlock`].
    pub(crate) fn wait(mut self) -> Result<Finished<K, I, O>, RhiError> {
        match core::mem::replace(&mut self.state, State::Taken) {
            State::Cached(obj) => self.finish(Ok(Ok(obj)), false),
            State::Compiling(task) => {
                let result = task.wait();
                self.finish(result, true)
            }
            State::Taken => Err(RhiError::Task(AsyncError::Consumed)),
        }
    }

    fn finish(
        &mut self,
        result: Result<Result<O, RhiError>, AsyncError>,
        compiled: bool,
    ) -> Result<Finished<K, I, O>, RhiError> {
        let obj = result.map_err(RhiError::Task)??;
        let (key, info) = self
            .parts
            .take()
            .ok_or(RhiError::Task(AsyncError::Consumed))?;
        Ok(Finished {
            sources: self.sources,
            key,
            info,
            obj,
            compiled,
        })
    }
}

impl<K, I, O> fmt::Debug for Pending<K, I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pending")
            .field("layout", &self.sources.layout)
            .field("ready", &self.is_ready())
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
        self.0.is_ready()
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
        self.0.is_ready()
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
pub struct PendingShaderModule {
    device: u32,
    task: Option<AsyncHandle<Result<AdmittedShader, RhiError>>>,
}

impl PendingShaderModule {
    pub(crate) const fn new(
        device: u32,
        task: AsyncHandle<Result<AdmittedShader, RhiError>>,
    ) -> Self {
        Self {
            device,
            task: Some(task),
        }
    }

    /// Whether polling would return a result now.
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.task.as_ref().is_none_or(AsyncHandle::is_finished)
    }

    /// What was checked may have been checked for less than another device needs.
    const fn owned_by(&self, device: u32) -> Result<(), RhiError> {
        if self.device == device {
            return Ok(());
        }
        Err(RhiError::ForeignHandle {
            resource: ResourceKind::ShaderModule,
        })
    }

    pub(crate) fn poll(&mut self, device: u32) -> Option<Result<AdmittedShader, RhiError>> {
        if let Err(foreign) = self.owned_by(device) {
            return Some(Err(foreign));
        }
        let Some(task) = &mut self.task else {
            return Some(Err(RhiError::Task(AsyncError::Consumed)));
        };
        if !task.is_finished() {
            return None;
        }
        let result = task.poll_ready()?;
        self.task = None;
        Some(result.map_err(RhiError::Task).and_then(|checked| checked))
    }

    pub(crate) fn wait(self, device: u32) -> Result<AdmittedShader, RhiError> {
        self.owned_by(device)?;
        let task = self.task.ok_or(RhiError::Task(AsyncError::Consumed))?;
        task.wait().map_err(RhiError::Task)?
    }
}

impl fmt::Debug for PendingShaderModule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingShaderModule")
            .field("ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}
