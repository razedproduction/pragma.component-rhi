//! Native pipelines compile on the executor's blocking pool, never on the calling thread
//! (DECISIONS.md #77). Nothing here measures time: the pool is held, or the driver's
//! compilations are counted.
use std::sync::mpsc;

use pragma_core::jobs::{PoolConfig, ThreadPool};
use pragma_core::tasks::{AsyncConfig, AsyncHandle, Executor};

use super::DeviceBackend;
use crate::*;

type T<R = ()> = Result<R, Box<dyn std::error::Error>>;

const COUNT: u64 = 8;

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

struct Scene {
    device: Device,
    draw: PipelineLayout,
    vertex: ShaderModule,
    dispatch: PipelineLayout,
    kernel: ShaderModule,
}

impl Scene {
    fn new() -> T<Self> {
        let instance = Instance::try_new(&InstanceDescriptor::default(), Provider::Native)?;
        let adapter = instance
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or("no adapter")?;
        let mut device = adapter.request_device(&DeviceDescriptor::default())?;
        let entry = |binding, visibility, ty| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        };
        let storage = |read_only| BufferBindingType::Storage { read_only };
        let mut layout = |entries: &[BindGroupLayoutEntry]| -> Result<PipelineLayout, RhiError> {
            let group = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries,
            })?;
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[group],
            })
        };
        let draw = layout(&[entry(0, ShaderStages::VERTEX, storage(true))])?;
        let dispatch = layout(&[
            entry(0, ShaderStages::COMPUTE, storage(false)),
            entry(1, ShaderStages::COMPUTE, BufferBindingType::Uniform),
        ])?;
        let mut module = |bytes: &[u8]| {
            device.create_shader_module(&ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::SpirV(&words(bytes)),
            })
        };
        let vertex = module(include_bytes!(
            "../../../pragma_rhi_vk/shaders/particleVS.spv"
        ))?;
        let kernel = module(include_bytes!(
            "../../../pragma_rhi_vk/shaders/particle.spv"
        ))?;
        Ok(Self {
            device,
            draw,
            vertex,
            dispatch,
            kernel,
        })
    }

    /// A render pipeline that differs from others by its depth bias.
    fn render(&mut self, n: u64, executor: &Executor) -> T<PendingRenderPipeline> {
        let depth = DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Less,
            stencil: StencilState::default(),
            bias: DepthBiasState {
                constant: i32::try_from(n)?,
                ..DepthBiasState::default()
            },
        };
        Ok(self.device.compile_render_pipeline(
            &RenderPipelineDescriptor {
                label: None,
                layout: self.draw,
                vertex: VertexState {
                    module: self.vertex,
                    entry_point: None,
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: Some(depth),
                multisample: MultisampleState::default(),
                fragment: None,
            },
            executor,
        )?)
    }

    fn compute(&mut self, executor: &Executor) -> T<PendingComputePipeline> {
        Ok(self.device.compile_compute_pipeline(
            &ComputePipelineDescriptor {
                label: None,
                layout: self.dispatch,
                module: self.kernel,
                entry_point: None,
            },
            executor,
        )?)
    }

    /// How often the driver was asked for a pipeline.
    fn builds(&self) -> u64 {
        match &self.device.backend {
            DeviceBackend::Native(d) => d.pipeline_builds(),
            _ => u64::MAX,
        }
    }
}

/// An executor whose only blocking thread waits until the sender goes.
struct Held {
    release: Option<mpsc::Sender<()>>,
    blocker: AsyncHandle<()>,
    executor: Executor,
    _pool: ThreadPool,
}

impl Held {
    fn new() -> T<Self> {
        let pool = ThreadPool::new(PoolConfig::default().with_workers(1))?;
        let executor = Executor::new(&pool, AsyncConfig::default().with_blocking_threads(1))?;
        let (release, gate) = mpsc::channel::<()>();
        let blocker = executor.unblock(move || {
            gate.recv().ok();
        });
        Ok(Self {
            release: Some(release),
            blocker,
            executor,
            _pool: pool,
        })
    }

    fn release(&mut self) {
        self.release = None;
    }
}

#[test]
#[ignore = "Vulkan hardware"]
fn the_calling_thread_never_enters_the_driver_to_compile() -> T {
    let mut held = Held::new()?;
    let mut scene = Scene::new()?;
    let before = scene.builds();
    let mut render = Vec::new();
    for n in 0..COUNT {
        render.push(scene.render(n, &held.executor)?);
    }
    let compute = scene.compute(&held.executor)?;
    assert_eq!(scene.builds(), before, "compiled by the caller");
    assert!(render.iter().all(|p| !p.is_ready()) && !compute.is_ready());
    held.release();
    for pending in render {
        scene.device.wait_render_pipeline(pending)?;
    }
    scene.device.wait_compute_pipeline(compute)?;
    assert_eq!(scene.builds(), before + COUNT + 1);
    assert!(held.blocker.is_finished());
    Ok(())
}

/// A module that is checked while the pool is held is not checked at all, and gives the same
/// pipelines as one checked by the caller.
#[test]
#[ignore = "Vulkan hardware"]
fn the_calling_thread_never_checks_a_module() -> T {
    let mut held = Held::new()?;
    let mut scene = Scene::new()?;
    let source = words(include_bytes!("../../tests/shaders/docs.spv"));
    let desc = ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&source),
    };
    let mut pending = scene.device.compile_shader_module(&desc, &held.executor)?;
    let dropped = scene.device.compile_shader_module(&desc, &held.executor)?;
    assert!(!pending.is_ready() && scene.device.poll_shader_module(&mut pending).is_none());
    drop(dropped);
    held.release();
    let there = scene.device.wait_shader_module(pending)?;
    let here = scene.device.create_shader_module(&desc)?;
    let layout = scene
        .device
        .create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    for module in [here, there] {
        let desc = ComputePipelineDescriptor {
            label: None,
            layout,
            module,
            entry_point: Some("cs"),
        };
        scene.device.create_compute_pipeline(&desc)?;
    }
    // Equal words, so the leaf compiled one pipeline.
    assert_eq!(scene.builds(), 1);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_dropped_compilation_never_runs_and_leaves_the_equal_one() -> T {
    let mut held = Held::new()?;
    let mut scene = Scene::new()?;
    let before = scene.builds();
    let alone = scene.render(0, &held.executor)?;
    let first = scene.render(1, &held.executor)?;
    let second = scene.render(1, &held.executor)?;
    drop((alone, first));
    held.release();
    scene.device.wait_render_pipeline(second)?;
    assert_eq!(scene.builds(), before + 1);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_device_goes_without_waiting_for_the_queue() -> T {
    let mut held = Held::new()?;
    let mut scene = Scene::new()?;
    let render = scene.render(0, &held.executor)?;
    let compute = scene.compute(&held.executor)?;
    // The pool is held, so waiting for these compilations would never end.
    drop(scene);
    held.release();
    let mut other = Scene::new()?;
    // They end with a typed error that does not concern the other device.
    let ended = other.device.wait_render_pipeline(render);
    assert!(matches!(ended, Err(RhiError::DeviceLost)), "{ended:?}");
    let ended = other.device.wait_compute_pipeline(compute);
    assert!(matches!(ended, Err(RhiError::DeviceLost)), "{ended:?}");
    let next = other.compute(&held.executor)?;
    other.device.wait_compute_pipeline(next)?;
    Ok(())
}

/// Both threads of the pool get an equal job at once. One compiles, and the other is free for the
/// program meanwhile; each request still ends only with the pipeline.
#[test]
#[ignore = "Vulkan hardware"]
fn equal_compilations_share_one_and_block_no_thread() -> T {
    let pool = ThreadPool::new(PoolConfig::default().with_workers(1))?;
    let executor = Executor::new(&pool, AsyncConfig::default().with_blocking_threads(2))?;
    for _ in 0..10 {
        let mut scene = Scene::new()?;
        let mut polled = scene.compute(&executor)?;
        let waited = scene.compute(&executor)?;
        while !polled.is_ready() {
            std::thread::yield_now();
        }
        let first = scene.device.poll_compute_pipeline(&mut polled);
        first.ok_or("ready, but there is no result")??;
        scene.device.wait_compute_pipeline(waited)?;
        assert_eq!(scene.builds(), 1);
    }
    Ok(())
}
