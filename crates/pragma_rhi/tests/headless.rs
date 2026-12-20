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
        drop(bad.begin_compute_pass(&ComputePassDescriptor::default()));
        assert!(matches!(
            d.submit([bad.finish()]),
            Err(RhiError::NativeUnsupported(_))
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
        assert!(matches!(
            d.create_sampler(&SamplerDescriptor::default()),
            Err(RhiError::NativeUnsupported(_))
        ))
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
