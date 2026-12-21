//! Persistent Vulkan pipeline cache on hardware (DECISIONS.md #50). Run with `--ignored`
//! after packaging Slang (`tools/package_slang.py`).
use pragma_rhi_vk::{
    Adapter, CacheLoad, DriverCache, DriverCacheConfig, Error, Loader, Reject, ScanKernel,
    load_scan, scan::Request,
};
use std::{fs, path::PathBuf, time::Instant};

type T = Result<(), Error>;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target")
}

fn scratch(name: &str) -> PathBuf {
    let dir = root().join(format!("driver-cache-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    dir
}

fn adapter() -> Result<Adapter, Error> {
    Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)
}

fn kernel(dir: &std::path::Path) -> Result<ScanKernel, Error> {
    load_scan(&root().join("slang"), dir, false)
        .map(|(k, _)| k)
        .map_err(|_| Error::Invalid)
}

/// Run one scan and return its first compact word.
fn scan(d: &mut pragma_rhi_vk::Device, input: u32) -> Result<u32, Error> {
    let t = d
        .submit_scan(Request::default(), &[input])?
        .ok_or(Error::Invalid)?;
    let start = Instant::now();
    loop {
        if let Some(done) = d.poll_scan(t)? {
            return done.compact.first().copied().ok_or(Error::Invalid);
        }
        if start.elapsed().as_secs() > 10 {
            return Err(Error::Invalid);
        }
    }
}

fn entries(dir: &std::path::Path, prefix: &str) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with(prefix))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn build(
    a: &Adapter,
    cache: &DriverCache,
    k: &ScanKernel,
) -> Result<(pragma_rhi_vk::Device, f64), Error> {
    let mut d = a.with_driver_cache(cache).open()?;
    let start = Instant::now();
    d.prepare_scan(k, false)?;
    Ok((d, start.elapsed().as_secs_f64() * 1e3))
}

#[test]
#[ignore = "Vulkan hardware and packaged Slang"]
fn reuse_rejection_and_independent_reset() -> T {
    let a = adapter()?;
    let dir = scratch("reuse");
    // Shader entries and driver entries share one directory on purpose.
    let k = kernel(&dir)?;
    let shader_files = entries(&dir, "scan");
    assert!(!shader_files.is_empty(), "shader cache entries are missing");
    let cache = DriverCache::open(DriverCacheConfig::new(&dir)).map_err(|_| Error::Invalid)?;

    // Cold: nothing persisted, the driver cache starts with its header only.
    let (mut cold, cold_ms) = build(&a, &cache, &k)?;
    let report = cold.driver_cache_report();
    assert_eq!(report.load, CacheLoad::Missing);
    let expected = scan(&mut cold, 3)?;
    let grown = cold.driver_cache_bytes()?;
    assert!(
        grown >= report.initial_bytes,
        "{grown} {}",
        report.initial_bytes
    );
    let saved = cold.persist_driver_cache()?;
    if grown <= report.initial_bytes {
        // The driver (lavapipe) keeps no pipeline data: nothing to persist or reuse.
        eprintln!("driver exposes no pipeline cache data ({grown} bytes): persistence is a no-op");
        assert_eq!(saved, 0);
        assert!(entries(&dir, "pipeline-cache-").is_empty());
        return Ok(());
    }
    assert_eq!(saved, grown);
    drop(cold);
    let files = entries(&dir, "pipeline-cache-");
    assert_eq!(files.len(), 1);
    eprintln!(
        "cold prepare {cold_ms:.2} ms, driver cache {saved} bytes (header only {})",
        report.initial_bytes
    );

    // Warm: the validated entry is handed to the driver and results are unchanged.
    let (mut warm, warm_ms) = build(&a, &cache, &k)?;
    let r = warm.driver_cache_report();
    assert_eq!(r.load, CacheLoad::Loaded(saved));
    eprintln!(
        "warm prepare {warm_ms:.2} ms, driver kept {} of {saved} bytes at creation",
        r.initial_bytes
    );
    assert_eq!(scan(&mut warm, 3)?, expected);
    drop(warm);

    // Damage: one flipped byte is rejected by the integrity check and the entry removed.
    let path = files.first().ok_or(Error::Invalid)?.clone();
    let mut bytes = fs::read(&path).map_err(|_| Error::Invalid)?;
    let mid = bytes.len() / 2;
    if let Some(b) = bytes.get_mut(mid) {
        *b ^= 0x5a;
    }
    fs::write(&path, &bytes).map_err(|_| Error::Invalid)?;
    let (mut damaged, _) = build(&a, &cache, &k)?;
    assert_eq!(
        damaged.driver_cache_report().load,
        CacheLoad::Rejected(Reject::Integrity)
    );
    assert!(!path.exists());
    assert_eq!(scan(&mut damaged, 3)?, expected);
    // The rejection did not touch shader entries and a fresh persist replaces the entry.
    assert_eq!(entries(&dir, "scan"), shader_files);
    damaged.persist_driver_cache()?;
    drop(damaged);
    assert_eq!(entries(&dir, "pipeline-cache-").len(), 1);

    // Truncation (an interrupted copy) is a length failure.
    let bytes = fs::read(&path).map_err(|_| Error::Invalid)?;
    fs::write(&path, bytes.get(..bytes.len() / 3).unwrap_or(&[])).map_err(|_| Error::Invalid)?;
    let (truncated, _) = build(&a, &cache, &k)?;
    assert!(matches!(
        truncated.driver_cache_report().load,
        CacheLoad::Rejected(Reject::Length)
    ));
    drop(truncated);

    // A foreign file under the entry name is rejected as unknown schema.
    fs::write(&path, vec![0u8; 256]).map_err(|_| Error::Invalid)?;
    let (foreign, _) = build(&a, &cache, &k)?;
    assert!(matches!(
        foreign.driver_cache_report().load,
        CacheLoad::Rejected(Reject::Schema)
    ));
    drop(foreign);

    // Independent reset removes only driver entries; shader entries keep serving.
    let (mut again, _) = build(&a, &cache, &k)?;
    again.persist_driver_cache()?;
    drop(again);
    assert_eq!(cache.clear().map_err(|_| Error::Invalid)?, 1);
    assert!(entries(&dir, "pipeline-cache-").is_empty());
    assert_eq!(entries(&dir, "scan"), shader_files);
    let (_, launches) =
        load_scan(&root().join("slang"), &dir, false).map_err(|_| Error::Invalid)?;
    assert_eq!(launches, 0, "shader entries were not served from the cache");
    let issues = cache.take_issues();
    eprintln!("issues: {issues:?}");
    assert!(issues.len() >= 3);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and packaged Slang"]
fn failed_persistence_keeps_the_memory_cache() -> T {
    let a = adapter()?;
    let dir = scratch("fail");
    let k = kernel(&dir)?;
    let cache = DriverCache::open(DriverCacheConfig::new(dir.join("driver")))
        .map_err(|_| Error::Invalid)?;
    let (mut d, _) = build(&a, &cache, &k)?;
    if d.driver_cache_bytes()? <= d.driver_cache_report().initial_bytes {
        eprintln!("driver exposes no pipeline cache data: failure path not reachable");
        return Ok(());
    }
    // The directory vanishes (a cleaner, a read-only or full volume): persisting fails and
    // reports, the device and its in-memory cache continue.
    fs::remove_dir_all(dir.join("driver")).map_err(|_| Error::Invalid)?;
    assert!(matches!(d.persist_driver_cache(), Err(Error::Cache(_))));
    assert!(!cache.take_issues().is_empty());
    assert_eq!(scan(&mut d, 5)?, 5);
    assert!(d.driver_cache_bytes()? > 0);
    // Without a configured cache nothing is persisted or loaded.
    let mut plain = a.open()?;
    assert_eq!(plain.driver_cache_report().load, CacheLoad::Disabled);
    assert_eq!(plain.persist_driver_cache()?, 0);
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and packaged Slang"]
fn size_limits_and_concurrent_writers() -> T {
    let a = adapter()?;
    let dir = scratch("limits");
    let k = std::sync::Arc::new(kernel(&dir)?);
    // An entry limit below the driver output refuses to persist and reports it.
    let mut config = DriverCacheConfig::new(dir.join("small"));
    config.max_entry_bytes = 64;
    let small = DriverCache::open(config).map_err(|_| Error::Invalid)?;
    let (mut d, _) = build(&a, &small, &k)?;
    if d.driver_cache_bytes()? <= d.driver_cache_report().initial_bytes {
        eprintln!("driver exposes no pipeline cache data: limits not reachable");
        return Ok(());
    }
    assert!(matches!(d.persist_driver_cache(), Err(Error::Cache(_))));
    assert!(entries(&dir.join("small"), "pipeline-cache-").is_empty());
    drop(d);
    // Two launches persist the same entry at once; the result is always one complete entry.
    let shared = dir.join("shared");
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let (a, k, shared) = (a.clone(), std::sync::Arc::clone(&k), shared.clone());
            std::thread::spawn(move || -> T {
                let cache = DriverCache::open(DriverCacheConfig::new(&shared))
                    .map_err(|_| Error::Invalid)?;
                let (mut d, _) = build(&a, &cache, &k)?;
                for _ in 0..3 {
                    d.persist_driver_cache()?;
                }
                Ok(())
            })
        })
        .collect();
    for h in handles {
        h.join().map_err(|_| Error::Invalid)??;
    }
    let cache = DriverCache::open(DriverCacheConfig::new(&shared)).map_err(|_| Error::Invalid)?;
    let (d, _) = build(&a, &cache, &k)?;
    assert!(matches!(d.driver_cache_report().load, CacheLoad::Loaded(_)));
    assert_eq!(entries(&shared, "pipeline-cache-").len(), 1);
    assert!(
        entries(&shared, ".pipeline-cache-").is_empty(),
        "temporary files leaked"
    );
    let _ = fs::remove_dir_all(&dir);
    Ok(())
}
