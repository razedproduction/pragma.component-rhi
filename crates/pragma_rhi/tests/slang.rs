//! Native Slang startup, validation and hardware oracle.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
use pragma_rhi::{
    pragma_core::{
        jobs::{PoolConfig, ThreadPool},
        tasks::{AsyncConfig, Executor},
    },
    slang::*,
    *,
};
use std::{fs, path::PathBuf};
type Result = std::result::Result<(), Box<dyn std::error::Error>>;

fn exercise(provider: Provider, kernel: &IntegerKernel) -> Result {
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
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("missing device")?;
    eprintln!("{provider:?}: {:?}", adapter.info());
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;

    let input = std::array::from_fn(|i| i as u8);
    assert!(device.integer_tile(kernel, 1, &input, Tile::Rgba).is_err());
    let mut expected = Vec::new();
    for word in input.as_chunks::<4>().0 {
        let x = u32::from_le_bytes(*word);
        expected.extend(x.wrapping_mul(9).wrapping_add(28).to_le_bytes());
    }
    for row in [0..64, 128..192] {
        expected.extend_from_within(row);
        expected.extend([0; 64]);
    }
    let bc = DeviceFeatures::TILE_BC1;
    let astc = DeviceFeatures::TILE_ASTC_4X4;
    let supported = adapter.features();
    eprintln!("supported {supported:?}");
    if provider == Provider::Native {
        // A tile needs its compression family, which the adapter reports for textures.
        for (tile, family) in [
            (bc, DeviceFeatures::TEXTURE_COMPRESSION_BC),
            (astc, DeviceFeatures::TEXTURE_COMPRESSION_ASTC),
        ] {
            assert!(!supported.contains(tile) || supported.contains(family));
        }
    } else {
        assert!(supported.contains(bc | astc));
    }
    assert!(device.features().is_empty());
    let check = |d: &mut Device, tile| -> Result {
        match d.integer_tile(kernel, 0, &input, tile)? {
            None => assert_eq!(provider, Provider::Null),
            Some(bytes) => {
                assert_eq!(provider, Provider::Native);
                assert_eq!(bytes, expected);
                eprintln!("{tile:?} exact");
            }
        }
        Ok(())
    };
    check(&mut device, Tile::Rgba)?;
    for (flag, tile) in [(bc, Tile::Bc1), (astc, Tile::Astc)] {
        assert_eq!(
            device.integer_tile(kernel, 0, &input, tile),
            Err(RhiError::UnsupportedFeatures(flag))
        );
    }
    for requested in [
        bc,
        astc,
        bc | astc,
        DeviceFeatures::TEXTURE_COMPRESSION_BC,
        DeviceFeatures::TEXTURE_COMPRESSION_ASTC,
    ] {
        let result = adapter.request_device_with_features(&DeviceDescriptor::default(), requested);
        if !supported.contains(requested) {
            assert!(
                matches!(result,Err(RhiError::UnsupportedFeatures(missing)) if missing==requested.difference(supported))
            );
            continue;
        }
        let mut enabled = result?;
        assert_eq!(enabled.features(), requested);
        for (flag, tile) in [(bc, Tile::Bc1), (astc, Tile::Astc)] {
            if requested.contains(flag) {
                check(&mut enabled, tile)?;
            } else {
                assert_eq!(
                    enabled.integer_tile(kernel, 0, &input, tile),
                    Err(RhiError::UnsupportedFeatures(flag))
                );
            }
        }
    }
    Ok(())
}
#[test]
#[ignore = "Vulkan and packaged compiler"]
fn native() -> Result {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let install = root.join("slang");
    let cache = root.join(format!("cache-{}", std::process::id()));
    let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
    let executor = Executor::new(&pool, AsyncConfig::default())?;
    if let Some(path) = std::env::var_os("PRAGMA_TEST_WARM_CACHE") {
        let (_, calls) = prepare(&executor, root.join("missing"), path.into())?;
        assert_eq!(calls, 0);
        eprintln!("fresh process: zero compiler starts");
        return Ok(());
    }
    assert!(prepare(&executor, root.join("missing"), cache.clone()).is_err());
    for (n, want) in [1, 0, 1, 0].into_iter().enumerate() {
        if n == 2 {
            fs::write(cache.join("integer-v1.bin"), b"short")?;
        }
        let start = std::time::Instant::now();
        let (kernel, calls) = prepare(
            &executor,
            if want == 0 {
                root.join("missing")
            } else {
                install.clone()
            },
            cache.clone(),
        )?;
        eprintln!("slangc calls={calls} {:?}", start.elapsed());
        assert_eq!(calls, want);
        exercise(Provider::Null, &kernel)?;
        if n == 0 {
            assert!(
                std::process::Command::new(std::env::current_exe()?)
                    .args(["--ignored", "--exact", "native", "--nocapture"])
                    .env("PRAGMA_TEST_WARM_CACHE", &cache)
                    .status()?
                    .success()
            );
        }
        if n == 3 {
            exercise(Provider::Native, &kernel)?;
        }
    }
    // A regular file in place of a directory prevents publication even as root.
    let (_, calls) = prepare(&executor, install, cache.join("integer-v1.bin"))?;
    assert_eq!(calls, 1);
    fs::remove_dir_all(cache)?;
    Ok(())
}
