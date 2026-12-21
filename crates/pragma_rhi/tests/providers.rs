//! Provider selection across the Cargo feature matrix.
#![forbid(unsafe_code)]
use pragma_rhi::*;

#[test]
fn legacy_and_explicit_selection() {
    let desc = InstanceDescriptor {
        backends: Backends::all(),
        null: NullConfig::default(),
    };
    let legacy = Instance::new(&desc);
    eprintln!("legacy provider: {:?}", legacy.provider());
    assert_eq!(
        legacy.provider(),
        if cfg!(feature = "wgpu") {
            Provider::Wgpu
        } else {
            Provider::Null
        }
    );
    assert_eq!(
        legacy.adapters().last().map(|a| a.info().backend),
        Some(Backend::Null)
    );
    assert!(matches!(
        Instance::try_new(&InstanceDescriptor::null(), Provider::Native),
        Err(ProviderError::Disabled(Provider::Native))
    ));
    #[cfg(not(feature = "wgpu"))]
    assert!(matches!(
        Instance::try_new(&desc, Provider::Wgpu),
        Err(ProviderError::NotCompiled(Provider::Wgpu))
    ));
    #[cfg(feature = "wgpu")]
    {
        assert!(matches!(
            Instance::try_new(&desc, Provider::Wgpu),
            Ok(i) if i.provider() == Provider::Wgpu
        ));
        let result = legacy.try_adapters();
        assert!(
            matches!(&result, Ok(list) if list.iter().any(|a| a.info().backend != Backend::Null))
                || matches!(result, Err(ProviderError::Unsupported(Provider::Wgpu)))
        );
    }
    #[cfg(not(feature = "native"))]
    assert!(matches!(
        Instance::try_new(&desc, Provider::Native),
        Err(ProviderError::NotCompiled(Provider::Native))
    ));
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
                Err(ProviderError::Unavailable(Provider::Native)) => {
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
