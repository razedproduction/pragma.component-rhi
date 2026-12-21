//! Device loss and recovery on the headless native paths (DECISIONS.md #49). The loss is
//! injected through `Device::lose`, which ends the epoch exactly as a driver loss does for
//! every later call; a real TDR cannot be provoked on the test machines. Run with `--ignored`.
use pragma_rhi_vk::{
    Adapter, DriverCache, DriverCacheConfig, Error, Loader, ScanKernel, Transfer, load_scan,
    scan::Request,
};
use std::{fs, path::PathBuf};

type T = Result<(), Error>;

fn adapter() -> Result<Adapter, Error> {
    Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target")
}

fn kernel() -> Result<ScanKernel, Error> {
    load_scan(
        &root().join("slang"),
        &root().join("leaf-scan-cache"),
        false,
    )
    .map(|(k, _)| k)
    .map_err(|_| Error::Invalid)
}

#[test]
#[ignore = "Vulkan hardware"]
fn pending_uploads_and_readbacks_across_loss() -> T {
    let a = adapter()?;
    let mut old = a.open()?;
    let src = old.allocate(256)?;
    let dst = old.allocate(256)?;
    old.write(src, 0, &[0x5a; 256])?;
    old.submit(&[Transfer::Copy(src, 0, dst, 0, 256)], 1)?;
    // Loss with the copy accepted but its readback not taken.
    old.lose();
    assert!(matches!(old.poll(Some(1)), Err(Error::Lost)));
    assert!(matches!(old.read(dst, 0, 256), Err(Error::Lost)));
    assert!(matches!(old.write(src, 0, &[0; 4]), Err(Error::Lost)));
    assert!(matches!(
        old.submit(&[Transfer::Clear(dst, 0, 4)], 2),
        Err(Error::Lost)
    ));
    // Rebuild every resource on a new device from the application's own state.
    let mut new = a.open()?;
    assert!(matches!(new.read(dst, 0, 4), Err(Error::ForeignOwner)));
    assert!(matches!(
        new.submit(&[Transfer::Copy(src, 0, dst, 0, 4)], 1),
        Err(Error::ForeignOwner)
    ));
    let src2 = new.allocate(256)?;
    let dst2 = new.allocate(256)?;
    assert_ne!((src2, dst2), (src, dst), "buffer ids are never recycled");
    new.write(src2, 0, &[0x5a; 256])?;
    new.submit(&[Transfer::Copy(src2, 0, dst2, 0, 256)], 1)?;
    new.poll(Some(1))?;
    assert_eq!(new.read(dst2, 0, 256)?, vec![0x5a; 256]);
    // The old epoch stays dead after the new one works.
    assert!(matches!(old.poll(None), Err(Error::Lost)));
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and packaged Slang"]
fn compilation_and_scan_results_across_loss() -> T {
    let a = adapter()?;
    let k = kernel()?;
    // Loss before pipeline construction: nothing is built, the kernel is unharmed.
    let mut early = a.open()?;
    early.lose();
    assert!(matches!(early.prepare_scan(&k, false), Err(Error::Lost)));
    drop(early);

    // Loss with a scan in flight: its late result is never delivered.
    let mut old = a.open()?;
    old.prepare_scan(&k, false)?;
    let ticket = old
        .submit_scan(Request::default(), &[7])?
        .ok_or(Error::Invalid)?;
    old.lose();
    assert!(matches!(old.poll_scan(ticket), Err(Error::Lost)));
    assert!(matches!(
        old.submit_scan(Request::default(), &[7]),
        Err(Error::Lost)
    ));

    // The same compiled kernel prepares on a new device, the old ticket is invalid there,
    // and the replacement result arrives.
    let mut new = a.open()?;
    assert!(matches!(
        new.submit_scan(Request::default(), &[7]),
        Err(Error::ScanUnprepared)
    ));
    new.prepare_scan(&k, false)?;
    assert!(new.poll_scan(ticket).is_err());
    let fresh = new
        .submit_scan(Request::default(), &[7])?
        .ok_or(Error::Invalid)?;
    assert_ne!(fresh, ticket);
    let start = std::time::Instant::now();
    loop {
        if let Some(done) = new.poll_scan(fresh)? {
            assert_eq!(done.compact.first(), Some(&7));
            break;
        }
        assert!(start.elapsed().as_secs() < 10, "scan never completed");
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and packaged Slang"]
fn lost_devices_never_persist_the_driver_cache() -> T {
    let a = adapter()?;
    let k = kernel()?;
    let dir = root().join(format!("driver-cache-loss-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let cache = DriverCache::open(DriverCacheConfig::new(&dir)).map_err(|_| Error::Invalid)?;
    let mut d = a.with_driver_cache(&cache).open()?;
    d.prepare_scan(&k, false)?;
    d.lose();
    assert!(matches!(d.persist_driver_cache(), Err(Error::Lost)));
    assert!(matches!(d.driver_cache_bytes(), Err(Error::Lost)));
    drop(d);
    let any = fs::read_dir(&dir)
        .map(|rd| rd.flatten().count())
        .unwrap_or(0);
    assert_eq!(any, 0, "a lost device wrote driver data");
    // The recovered device builds and persists normally.
    let mut next = a.with_driver_cache(&cache).open()?;
    next.prepare_scan(&k, false)?;
    // Drivers without cache data (lavapipe) persist nothing; others write one entry.
    let n = next.persist_driver_cache()?;
    assert_eq!(
        fs::read_dir(&dir)
            .map(|rd| rd.flatten().count())
            .unwrap_or(0),
        usize::from(n > 0)
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
