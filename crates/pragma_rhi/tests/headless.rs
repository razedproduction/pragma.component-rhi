//! Run each hardware provider explicitly. Missing hardware must fail an opted-in run.
#![forbid(unsafe_code)]
use pragma_rhi::{
    pragma_core::{
        graph::Resources,
        jobs::{PoolConfig, ThreadPool},
    },
    *,
};
type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn null_transfer() -> Result {
    exercise(Provider::Null)
}
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_transfer() -> Result {
    exercise(Provider::Native)
}
/// Loss with an upload pending and a readback requested, then a new device on the same
/// adapter: the old handles and late results are rejected and the resources rebuild.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_loss_and_rebuild() -> Result {
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends: Backends::VULKAN,
            ..Default::default()
        },
        Provider::Native,
    )?;
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    let desc = BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    };
    let mut old = adapter.request_device(&DeviceDescriptor::default())?;
    let buffer = old.create_buffer(&desc)?;
    old.upload_buffer(buffer, 0, &[7; 16])?;
    assert_eq!(old.upload_stats().pending, 16);
    old.simulate_device_loss();
    assert!(old.is_lost());
    assert!(matches!(
        old.read_buffer(buffer, 0, 16),
        Err(RhiError::DeviceLost)
    ));
    assert!(matches!(
        old.write_buffer(buffer, 0, &[1; 4]),
        Err(RhiError::DeviceLost)
    ));
    let mut encoder = CommandEncoder::new(None);
    encoder.clear_buffer(buffer, 0, None);
    assert!(matches!(
        old.submit([encoder.finish()]),
        Err(RhiError::DeviceLost)
    ));
    // Rebuild everything on a new device; the lost device's handle is foreign there.
    let mut new = adapter.request_device(&DeviceDescriptor::default())?;
    assert!(!new.is_lost());
    assert!(matches!(
        new.buffer_info(buffer),
        Err(RhiError::ForeignHandle { .. })
    ));
    assert!(matches!(
        new.read_buffer(buffer, 0, 16),
        Err(RhiError::ForeignHandle { .. })
    ));
    let rebuilt = new.create_buffer(&desc)?;
    new.write_buffer(rebuilt, 0, &[7; 16])?;
    assert_eq!(new.read_buffer(rebuilt, 0, 16)?, [7; 16]);
    assert!(old.is_lost());
    Ok(())
}
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires wgpu Vulkan"]
fn reference_transfer() -> Result {
    exercise(Provider::Wgpu)
}

struct Input(Buffer);
struct Output(Buffer);
struct Independent(Buffer);
fn exercise(provider: Provider) -> Result {
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends: if provider == Provider::Null {
                Backends::NULL
            } else {
                Backends::VULKAN
            },
            ..Default::default()
        },
        provider,
    )?;
    assert_eq!(instance.provider(), provider);
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    eprintln!("{provider:?}: {:?}", adapter.info());
    if provider != Provider::Null {
        assert_eq!(adapter.info().backend, Backend::Vulkan)
    }
    let mut d = adapter.request_device(&DeviceDescriptor::default())?;
    let mut other = adapter.request_device(&DeviceDescriptor::default())?;
    let desc = BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    };
    assert!(
        d.create_buffer(&BufferDescriptor {
            size: u64::MAX,
            ..desc
        })
        .is_err()
    );
    let src = d.create_buffer(&desc)?;
    let dst = d.create_buffer(&desc)?;
    let scratch = d.create_buffer(&desc)?;
    let foreign = other.create_buffer(&desc)?;
    assert!(matches!(
        d.buffer_info(foreign),
        Err(RhiError::ForeignHandle { .. })
    ));
    let pattern: Vec<u8> = (1u8..=32).map(|i| i.wrapping_mul(73)).collect();
    d.write_buffer(src, 8, &[255; 32])?;
    d.upload_buffer(src, 8, &pattern)?;
    d.write_buffer(dst, 0, &[99; 64])?;
    let mut early = CommandEncoder::new(None);
    early.clear_buffer(dst, 0, None);
    let mut late = CommandEncoder::new(None);
    late.clear_buffer(foreign, 0, None);
    assert!(d.submit([early.finish(), late.finish()]).is_err());
    assert_eq!(d.last_submission(), None);
    assert_eq!(d.upload_stats().pending, 32);
    if provider == Provider::Native {
        let mut bad = CommandEncoder::new(None);
        bad.clear_buffer(dst, 0, None);
        // A dispatch with no pipeline: rejected whole, before anything is recorded.
        bad.begin_compute_pass(&ComputePassDescriptor::default())
            .dispatch_workgroups(1, 1, 1);
        assert!(matches!(
            d.submit([bad.finish()]),
            Err(RhiError::InvalidCommand { .. })
        ));
        assert_eq!(d.upload_stats().pending, 32);
        assert_eq!(d.last_submission(), None);
    }
    assert_eq!(d.read_buffer(dst, 0, 64)?, [99; 64]);
    assert_eq!(d.upload_stats().pending, 0);
    let expected = [&[0; 8][..], &pattern, &[0; 24]].concat();
    let mut resources = Resources::new();
    resources.insert(Input(src));
    resources.insert(Output(dst));
    resources.insert(Independent(scratch));
    let mut g = CommandGraph::builder();
    g.record(
        "clear",
        |t| t.writes::<Output>(),
        |ctx, e| {
            e.clear_buffer(ctx.read::<Output>()?.0, 0, None);
            Ok(())
        },
    );
    g.record(
        "independent",
        |t| t.writes::<Independent>(),
        |ctx, e| {
            e.clear_buffer(ctx.read::<Independent>()?.0, 0, None);
            Ok(())
        },
    );
    g.record(
        "copy",
        |t| t.reads::<Input>().writes::<Output>().after("clear"),
        |ctx, e| {
            e.copy_buffer_to_buffer(ctx.read::<Input>()?.0, 0, ctx.read::<Output>()?.0, 0, 64);
            Ok(())
        },
    );
    let mut graph = g.build()?;
    let mut buffers = Vec::new();
    let mut first = None;
    for workers in [1, 8] {
        let pool = ThreadPool::new(PoolConfig::default().with_workers(workers))?;
        for _ in 0..12 {
            graph.record_into(&pool, &mut resources, &mut buffers)?;
            assert_eq!(&buffers, first.get_or_insert_with(|| buffers.clone()));
            d.submit_ref(&buffers)?;
        }
        let read = d.read_buffer_async(dst, 0, 64)?;
        assert_eq!(d.wait_readback(read)?, expected);
        eprintln!("{workers} workers: {expected:02x?}");
    }
    let last = d.submit_ref(&buffers)?;
    d.destroy_buffer(src)?;
    assert!(matches!(
        d.buffer_info(src),
        Err(RhiError::StaleHandle { .. })
    ));
    assert!(d.submit_ref(&buffers).is_err());
    assert!(d.deferred_destructions() > 0);
    d.wait(last)?;
    assert!(d.is_complete(last));
    assert_eq!(d.deferred_destructions(), 0);
    assert_eq!(d.read_buffer(dst, 0, 64)?, expected);
    if provider == Provider::Native {
        // Render commands are not translated yet (V5b part B).
        let target = d.create_texture(&TextureDescriptor {
            usage: TextureUsages::RENDER_ATTACHMENT,
            ..Default::default()
        })?;
        let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
        let mut render = CommandEncoder::new(None);
        render.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        assert!(matches!(
            d.submit([render.finish()]),
            Err(RhiError::NativeUnsupported(_))
        ));
        d.destroy_texture_view(view)?;
        d.destroy_texture(target)?;
    }
    let mut pending = CommandEncoder::new(None);
    pending.clear_buffer(dst, 0, None);
    d.submit([pending.finish()])?;
    d.simulate_device_loss();
    assert!(matches!(d.poll(), Err(RhiError::DeviceLost)));
    other.write_buffer(foreign, 0, &pattern)?;
    assert_eq!(other.read_buffer(foreign, 0, 32)?, pattern);
    Ok(())
}

/// The registry describes trusted binaries, so the null provider takes stages naga cannot
/// read; push constants are refused by name.
#[cfg(feature = "native")]
#[test]
fn trusted_stages_reflect_from_the_registry() -> Result {
    use pragma_rhi::{ShaderModuleDescriptor, ShaderSource, ShaderStage};
    fn words(bytes: &[u8]) -> Vec<u32> {
        let (chunks, _) = bytes.as_chunks::<4>();
        chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
    }
    let adapter = Instance::new(&InstanceDescriptor::null())
        .adapters()
        .into_iter()
        .next()
        .ok_or("no null adapter")?;
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    let quad = words(include_bytes!("../../pragma_rhi_vk/shaders/quadVS.spv"));
    let module = device.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&quad),
    })?;
    let info = device.shader_module_info(module)?;
    let entry = info.entry_points.first().ok_or("no entry point")?;
    assert_eq!(
        (entry.name.as_str(), entry.stage),
        ("main", ShaderStage::Vertex)
    );
    let pushing = words(include_bytes!("../../pragma_rhi_vk/shaders/colorVS.spv"));
    let refused = device.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&pushing),
    });
    assert!(
        matches!(&refused, Err(RhiError::Shader { message, .. }) if message.contains("push constants")),
        "{refused:?}"
    );
    Ok(())
}
