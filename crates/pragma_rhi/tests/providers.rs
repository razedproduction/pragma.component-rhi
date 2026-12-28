//! Provider selection across the Cargo feature matrix.
#![forbid(unsafe_code)]
use pragma_rhi::*;

/// `Instance::new` opens everything the mask asks for: the GPUs first, the null adapter last,
/// and a cause instead of a silent fallback when there is no GPU.
#[test]
fn new_opens_every_backend_of_the_mask() {
    let all = Instance::new(&InstanceDescriptor::default());
    let adapters = all.adapters();
    let null = adapters.last().map(|a| a.info().backend);
    assert_eq!(null, Some(Backend::Null));
    let gpus = adapters.len().saturating_sub(1);
    eprintln!("{:?} with {gpus} GPUs", all.provider());
    match all.try_adapters() {
        Ok(found) => {
            assert!(cfg!(feature = "native") && gpus > 0);
            assert_eq!(all.provider(), Provider::Native);
            assert_eq!(found.len(), adapters.len());
            assert!(
                found
                    .iter()
                    .take(gpus)
                    .all(|a| a.info().backend == Backend::Vulkan)
            );
        }
        Err(why) => {
            eprintln!("{why}");
            assert_eq!(gpus, 0);
            assert_eq!(
                cfg!(feature = "native"),
                why != ProviderError::NotCompiled(Provider::Native)
            );
        }
    }
    // Vulkan alone lists the same GPUs and nothing else.
    let vulkan = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    });
    assert_eq!(vulkan.adapters().len(), gpus);
    assert_eq!(vulkan.try_adapters().is_ok(), gpus > 0);
    // Without the bit no GPU is looked for, and that is no error.
    let null = Instance::new(&InstanceDescriptor::null());
    assert_eq!(null.provider(), Provider::Null);
    assert_eq!(null.try_adapters().map(|a| a.len()), Ok(1));
    let none = Instance::new(&InstanceDescriptor {
        backends: Backends::empty(),
        ..Default::default()
    });
    assert_eq!(none.try_adapters().map(|a| a.len()), Ok(0));
}

/// Stored masks keep their meaning: the values of 1.x, and the bit of Direct3D 12 reserved.
#[test]
fn backend_bits_are_stable() {
    assert_eq!(Backends::VULKAN.bits(), 1);
    assert_eq!(Backends::NULL.bits(), 4);
    assert_eq!(Backends::all().bits(), 5);
    assert_eq!(Backends::from_bits(2), None);
    assert_eq!(Backends::from_bits_truncate(3), Backends::VULKAN);
    // A setting of Direct3D 12 alone selects nothing, and a strict request says so.
    let desc = InstanceDescriptor {
        backends: Backends::from_bits_truncate(2),
        ..Default::default()
    };
    assert_eq!(desc.backends, Backends::empty());
    for provider in [Provider::Native, Provider::Null] {
        let refused = Instance::try_new(&desc, provider).err();
        assert_eq!(refused, Some(ProviderError::Disabled(provider)));
    }
}

#[test]
fn try_new_opens_exactly_one_provider() {
    assert_eq!(
        Instance::try_new(&InstanceDescriptor::null(), Provider::Native).err(),
        Some(ProviderError::Disabled(Provider::Native))
    );
    #[cfg(not(feature = "native"))]
    assert_eq!(
        Instance::try_new(&InstanceDescriptor::default(), Provider::Native).err(),
        Some(ProviderError::NotCompiled(Provider::Native))
    );
}

#[cfg(feature = "native")]
#[test]
fn native_never_falls_back() -> Result<(), ProviderError> {
    match Instance::try_new(&InstanceDescriptor::default(), Provider::Native) {
        Ok(instance) => {
            eprintln!("explicit provider: {:?}", instance.provider());
            assert_eq!(instance.provider(), Provider::Native);
            match instance.try_adapters() {
                Ok(list) => assert!(
                    !list.is_empty() && list.iter().all(|a| a.info().backend == Backend::Vulkan)
                ),
                Err(e @ ProviderError::Unavailable(Provider::Native)) => {
                    eprintln!("{e}");
                    assert!(instance.adapters().is_empty())
                }
                Err(e) => return Err(e),
            }
        }
        Err(e @ (ProviderError::Loader(_) | ProviderError::Unsupported(Provider::Native))) => {
            eprintln!("{e}")
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

#[test]
fn headless_siblings_isolate_handles_and_loss() -> Result<(), Box<dyn std::error::Error>> {
    let instance = Instance::try_new(&InstanceDescriptor::default(), Provider::Null)?;
    let adapter = instance.try_adapters()?.remove(0);
    let mut a = adapter.request_device(&DeviceDescriptor::default())?;
    let mut b = adapter.request_device(&DeviceDescriptor::default())?;
    let desc = BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::STORAGE,
    };
    let first = a.create_buffer(&desc)?;
    let second = b.create_buffer(&desc)?;
    assert!(matches!(
        b.buffer_info(first),
        Err(RhiError::ForeignHandle { .. })
    ));
    a.simulate_device_loss();
    assert_eq!(a.buffer_info(first), Err(RhiError::DeviceLost));
    assert!(!b.is_lost());
    b.destroy_buffer(second)?;
    Ok(())
}
