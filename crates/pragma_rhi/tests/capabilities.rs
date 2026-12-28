//! What a device says about itself: its memory (DECISIONS.md #88). Null and native run the same
//! programs; the native ones are ignored by default and print what they found, for a person at
//! the machine:
//!
//! cargo test -p pragma_rhi --test capabilities -- --include-ignored --nocapture --test-threads=1
#![forbid(unsafe_code)]
use pragma_rhi::*;
use std::error::Error;
use std::time::Instant;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

fn adapter(provider: Provider) -> Result<Adapter> {
    let desc = InstanceDescriptor::default();
    let mut adapters = Instance::try_new(&desc, provider)?.try_adapters()?;
    if adapters.is_empty() {
        return Err("no adapter".into());
    }
    let adapter = adapters.remove(0);
    eprintln!("{provider:?}: {:?}", adapter.info());
    Ok(adapter)
}

fn memory(provider: Provider) -> Result {
    const MIB: u64 = 1 << 20;
    let adapter = adapter(provider)?;
    let has = adapter.memory();
    assert!(has.largest_heap > 0 && has.largest_heap <= has.device_local);
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    let before = device.memory_budget()?;
    eprintln!(
        "memory: heap={} MiB of {} MiB device local, budget={} MiB, used={} MiB, \
         available={} MiB, measured={}",
        before.heap / MIB,
        has.device_local / MIB,
        before.budget / MIB,
        before.used / MIB,
        before.available() / MIB,
        before.measured
    );
    assert_eq!(before.heap, has.largest_heap);
    assert!(before.budget > 0);
    assert!(before.available() <= before.budget);

    // 16 MiB, which is above every granularity a driver allocates in.
    let texture = device.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 2048,
            height: 2048,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    })?;
    let with = device.memory_budget()?;
    eprintln!(
        "with 16 MiB more: used={} MiB, allocated={} MiB",
        with.used / MIB,
        with.allocated / MIB
    );
    assert!(with.allocated >= before.allocated.saturating_add(16 * MIB));
    if provider == Provider::Null {
        assert_eq!(with.used, with.allocated);
        assert_eq!(
            before.available().checked_sub(with.available()),
            Some(16 * MIB)
        );
    }
    device.destroy_texture(texture)?;
    device.poll()?;
    assert_eq!(device.memory_budget()?.allocated, before.allocated);

    const QUESTIONS: u32 = 1000;
    let start = Instant::now();
    for _ in 0..QUESTIONS {
        std::hint::black_box(device.memory_budget()?);
    }
    let each = start.elapsed().checked_div(QUESTIONS).unwrap_or_default();
    eprintln!("a question costs {each:?}");

    device.simulate_device_loss();
    assert_eq!(device.memory_budget(), Err(RhiError::DeviceLost));
    Ok(())
}

#[test]
fn memory_null() -> Result {
    memory(Provider::Null)
}

#[test]
#[ignore = "Vulkan hardware"]
fn memory_native() -> Result {
    memory(Provider::Native)
}

#[test]
fn a_small_null_adapter_says_so_before_an_allocation_fails() -> Result {
    let instance = Instance::new(&InstanceDescriptor {
        null: NullConfig {
            memory_budget: 1000,
            ..NullConfig::default()
        },
        ..InstanceDescriptor::null()
    });
    let mut device = instance
        .adapters()
        .remove(0)
        .request_device(&DeviceDescriptor::default())?;
    let buffer = |size| BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::STORAGE,
    };
    device.create_buffer(&buffer(600))?;
    let room = device.memory_budget()?.available();
    assert_eq!(room, 400);
    assert!(device.create_buffer(&buffer(room + 1)).is_err());
    device.create_buffer(&buffer(room))?;
    assert_eq!(device.memory_budget()?.available(), 0);
    Ok(())
}
