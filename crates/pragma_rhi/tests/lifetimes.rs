//! Lifetimes of layouts, pipelines and bind groups (DECISIONS.md #72): the same program on
//! every provider. Null runs always; run wgpu and native with `--ignored` on a Vulkan adapter.
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
use core::num::NonZeroU64;
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

/// What the native provider keeps alive of one kind (`pragma_rhi_vk::dispatch::MAX_OBJECTS`).
#[cfg(feature = "native")]
const LIVE: usize = 8192;

fn device(provider: Provider) -> Result<Device> {
    let backends = if provider == Provider::Null {
        Backends::NULL
    } else {
        Backends::VULKAN
    };
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends,
            ..Default::default()
        },
        provider,
    )?;
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    Ok(adapter.request_device(&DeviceDescriptor::default())?)
}

/// The reviewed SPIR-V words of a module, which every provider takes.
fn module(d: &mut Device, words: &[u32]) -> Result<ShaderModule> {
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })?)
}

const PARTICLE: &[u8] = include_bytes!("../../pragma_rhi_vk/shaders/particle.spv");
const VERTEX: &[u8] = include_bytes!("../../pragma_rhi_vk/shaders/particleVS.spv");
const FRAGMENT: &[u8] = include_bytes!("../../pragma_rhi_vk/shaders/particlePS.spv");

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn buffer(binding: u32, visibility: ShaderStages, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    }
}

/// The bindings of the `particle` kernel and five more whose visibility spells `n` in base 7.
fn entries(n: usize) -> Vec<BindGroupLayoutEntry> {
    let storage = BufferBindingType::Storage { read_only: false };
    let mut all = vec![
        buffer(0, ShaderStages::COMPUTE, storage),
        buffer(1, ShaderStages::COMPUTE, BufferBindingType::Uniform),
    ];
    let mut rest = n;
    for binding in 2..7 {
        let bits = rest % 7 + 1;
        rest /= 7;
        let mut stages = ShaderStages::empty();
        for (bit, stage) in [
            ShaderStages::COMPUTE,
            ShaderStages::VERTEX,
            ShaderStages::FRAGMENT,
        ]
        .into_iter()
        .enumerate()
        {
            if bits >> bit & 1 == 1 {
                stages |= stage;
            }
        }
        all.push(buffer(binding, stages, BufferBindingType::Uniform));
    }
    all
}

struct Kernel {
    set: BindGroupLayout,
    layout: PipelineLayout,
    pipeline: ComputePipeline,
}

impl Kernel {
    fn new(d: &mut Device, module: ShaderModule, n: usize) -> Result<Self> {
        let set = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &entries(n),
        })?;
        let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[set],
        })?;
        let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout,
            module,
            entry_point: Some("main"),
        })?;
        Ok(Self {
            set,
            layout,
            pipeline,
        })
    }

    fn destroy(self, d: &mut Device) -> Result {
        d.destroy_compute_pipeline(self.pipeline)?;
        d.destroy_pipeline_layout(self.layout)?;
        Ok(d.destroy_bind_group_layout(self.set)?)
    }
}

/// What the particle draw needs; its pipelines differ by their depth bias.
struct Draw {
    layout: PipelineLayout,
    vertex: ShaderModule,
    fragment: ShaderModule,
}

const TARGETS: [Option<ColorTargetState>; 1] = [Some(ColorTargetState {
    format: TextureFormat::Rgba8Unorm,
    blend: None,
    write_mask: ColorWrites::ALL,
})];

impl Draw {
    fn new(d: &mut Device) -> Result<Self> {
        let storage = BufferBindingType::Storage { read_only: true };
        let set = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[buffer(0, ShaderStages::VERTEX, storage)],
        })?;
        Ok(Self {
            layout: d.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[set],
            })?,
            vertex: module(d, &words(VERTEX))?,
            fragment: module(d, &words(FRAGMENT))?,
        })
    }

    fn descriptor(&self, n: usize) -> RenderPipelineDescriptor<'static> {
        RenderPipelineDescriptor {
            label: None,
            layout: self.layout,
            vertex: VertexState {
                module: self.vertex,
                entry_point: Some("main"),
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState {
                    constant: n as i32,
                    ..Default::default()
                },
            }),
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: self.fragment,
                entry_point: Some("main"),
                targets: &TARGETS,
            }),
        }
    }
}

/// `rounds` distinct layouts and pipelines of every kind, each destroyed before the next.
fn objects_come_and_go(d: &mut Device, rounds: usize) -> Result {
    let kernel = module(d, &words(PARTICLE))?;
    for n in 0..rounds {
        Kernel::new(d, kernel, n)?.destroy(d)?;
    }
    // The layout and modules stay, so the cache keeps every variant: it must not be what
    // stops the next one.
    let draw = Draw::new(d)?;
    for n in 0..rounds {
        let pipeline = d.create_render_pipeline(&draw.descriptor(n))?;
        d.destroy_render_pipeline(pipeline)?;
    }
    // A hot reload: new modules, and the old ones with their pipelines go.
    for _ in 0..rounds / 16 {
        let vertex = module(d, &words(VERTEX))?;
        let reloaded = Draw { vertex, ..draw };
        let pipeline = d.create_render_pipeline(&reloaded.descriptor(1))?;
        d.destroy_render_pipeline(pipeline)?;
        d.destroy_shader_module(vertex)?;
    }
    Ok(())
}

/// Compilations nobody waits for hold nothing.
fn dropped_compilations_are_freed(d: &mut Device, rounds: usize) -> Result {
    use pragma_core::jobs::{PoolConfig, ThreadPool};
    use pragma_core::tasks::{AsyncConfig, Executor};
    let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
    let executor = Executor::new(&pool, AsyncConfig::default())?;
    let draw = Draw::new(d)?;
    for n in 0..rounds {
        let pending = d.compile_render_pipeline(&draw.descriptor(n), &executor)?;
        if n % 2 == 0 {
            drop(pending);
        } else {
            let pipeline = d.wait_render_pipeline(pending)?;
            d.destroy_render_pipeline(pipeline)?;
        }
    }
    Ok(())
}

/// Everything a dispatch uses is destroyed while it may still run; its result is right.
fn objects_die_in_flight(d: &mut Device, rounds: usize) -> Result {
    let words = words(PARTICLE);
    let particles = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let params = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })?;
    let bytes = |w: [i32; 4]| w.map(i32::to_le_bytes).concat();
    d.write_buffer(particles, 0, &bytes([0, 1000, 3, 0]))?;
    // One particle, no gravity.
    d.write_buffer(params, 0, &bytes([1, 0, 0, 0]))?;
    for n in 0..rounds {
        let module = module(d, &words)?;
        let kernel = Kernel::new(d, module, n)?;
        let range = |buffer| {
            BindingResource::Buffer(BufferBinding {
                buffer,
                offset: 0,
                size: NonZeroU64::new(16),
            })
        };
        let bound: Vec<_> = (0..7)
            .map(|binding| BindGroupEntry {
                binding,
                resource: range(if binding == 0 { particles } else { params }),
            })
            .collect();
        let group = d.create_bind_group(
            kernel.set,
            &BindGroupDescriptor {
                label: None,
                entries: &bound,
            },
        )?;
        let mut encoder = CommandEncoder::new(None);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kernel.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        d.submit([encoder.finish()])?;
        d.destroy_bind_group(group)?;
        kernel.destroy(d)?;
        d.destroy_shader_module(module)?;
    }
    if d.backend() != Backend::Null {
        let got = d.read_buffer(particles, 0, 16)?;
        assert_eq!(got, bytes([3 * rounds as i32, 1000, 3, 0]));
    }
    d.wait_idle()?;
    Ok(())
}

/// Commands recorded with a pipeline that is destroyed before the submission are refused, and
/// the device goes on.
fn a_recording_does_not_keep_its_pipeline(d: &mut Device) -> Result {
    let module = module(d, &words(PARTICLE))?;
    let kernel = Kernel::new(d, module, 0)?;
    let mut encoder = CommandEncoder::new(None);
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
    pass.set_pipeline(kernel.pipeline);
    drop(pass);
    let recorded = encoder.finish();
    kernel.destroy(d)?;
    let refused = d.submit([recorded]);
    assert!(
        matches!(refused, Err(RhiError::StaleHandle { .. })),
        "{refused:?}"
    );
    objects_die_in_flight(d, 1)
}

/// A hot reload that overtakes the compiler: the modules go before the pipelines arrive. Such
/// a pipeline works, but nothing could ever ask the cache for it again.
fn late_pipelines_are_not_cached(d: &mut Device, rounds: usize) -> Result {
    use pragma_core::jobs::{PoolConfig, ThreadPool};
    use pragma_core::tasks::{AsyncConfig, Executor};
    let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
    let executor = Executor::new(&pool, AsyncConfig::default())?;
    let draw = Draw::new(d)?;
    let kernel = module(d, &words(PARTICLE))?;
    let base = Kernel::new(d, kernel, 0)?;
    d.clear_pipeline_cache();
    for n in 0..rounds {
        // The vertex and the fragment module in turn: either is enough.
        let mut reloaded = Draw { ..draw };
        let old = if n % 2 == 0 {
            reloaded.vertex = module(d, &words(VERTEX))?;
            reloaded.vertex
        } else {
            reloaded.fragment = module(d, &words(FRAGMENT))?;
            reloaded.fragment
        };
        let mut pending = d.compile_render_pipeline(&reloaded.descriptor(n), &executor)?;
        d.destroy_shader_module(old)?;
        let pipeline = loop {
            match d.poll_render_pipeline(&mut pending) {
                Some(pipeline) => break pipeline?,
                None => std::thread::yield_now(),
            }
        };
        assert!(d.render_pipeline_info(pipeline).is_ok());
        d.destroy_render_pipeline(pipeline)?;
        let old = module(d, &words(PARTICLE))?;
        let desc = ComputePipelineDescriptor {
            label: None,
            layout: base.layout,
            module: old,
            entry_point: Some("main"),
        };
        let pending = d.compile_compute_pipeline(&desc, &executor)?;
        d.destroy_shader_module(old)?;
        let pipeline = d.wait_compute_pipeline(pending)?;
        d.destroy_compute_pipeline(pipeline)?;
    }
    assert_eq!(d.pipeline_cache_stats().entries, 0);
    // One that arrives in time is cached as before.
    let pending = d.compile_render_pipeline(&draw.descriptor(0), &executor)?;
    let pipeline = d.wait_render_pipeline(pending)?;
    assert_eq!(d.pipeline_cache_stats().entries, 1);
    d.destroy_render_pipeline(pipeline)?;
    base.destroy(d)
}

fn all(provider: Provider, rounds: usize) -> Result {
    let mut d = device(provider)?;
    objects_come_and_go(&mut d, rounds)?;
    dropped_compilations_are_freed(&mut d, rounds)?;
    late_pipelines_are_not_cached(&mut d, 50)?;
    objects_die_in_flight(&mut d, 300)?;
    a_recording_does_not_keep_its_pipeline(&mut d)
}

#[test]
fn null_frees_what_nobody_needs() -> Result {
    all(Provider::Null, 600)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "Vulkan hardware"]
fn wgpu_frees_what_nobody_needs() -> Result {
    all(Provider::Wgpu, 600)
}

#[cfg(feature = "native")]
#[test]
#[ignore = "Vulkan hardware"]
fn native_frees_what_nobody_needs() -> Result {
    all(Provider::Native, LIVE + 100)
}

/// The limit counts live objects, is a typed error and ends with the first destruction.
#[cfg(feature = "native")]
#[test]
#[ignore = "Vulkan hardware"]
fn native_live_limits_recover() -> Result {
    let mut d = device(Provider::Native)?;
    let over = |r: std::result::Result<RenderPipeline, RhiError>| match r {
        Err(RhiError::LimitExceeded { limit, max, .. }) => Some((limit, max)),
        _ => None,
    };
    let draw = Draw::new(&mut d)?;
    let mut live = Vec::new();
    for n in 0..LIVE {
        live.push(d.create_render_pipeline(&draw.descriptor(n))?);
    }
    for _ in 0..2 {
        let full = d.create_render_pipeline(&draw.descriptor(LIVE));
        assert_eq!(over(full), Some(("live_render_pipelines", LIVE as u64)));
    }
    // An equal pipeline is not a new one.
    let same = d.create_render_pipeline(&draw.descriptor(5))?;
    d.destroy_render_pipeline(live[5])?;
    let full = d.create_render_pipeline(&draw.descriptor(LIVE));
    assert!(over(full).is_some(), "the second handle holds it");
    d.destroy_render_pipeline(same)?;
    d.create_render_pipeline(&draw.descriptor(LIVE))?;
    // Compute pipelines and layouts are counted apart.
    let module = module(&mut d, &words(PARTICLE))?;
    let mut kernels = Vec::new();
    // `Draw` holds one layout of each kind.
    for n in 0..LIVE - 1 {
        kernels.push(Kernel::new(&mut d, module, n)?);
    }
    let full = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries(LIVE),
    });
    assert!(
        matches!(
            full,
            Err(RhiError::LimitExceeded {
                limit: "live_bind_group_layouts",
                ..
            })
        ),
        "{full:?}"
    );
    kernels.swap_remove(3).destroy(&mut d)?;
    Kernel::new(&mut d, module, LIVE)?;
    Ok(())
}
