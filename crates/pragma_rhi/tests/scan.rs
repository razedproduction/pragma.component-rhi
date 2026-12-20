//! Standalone CPU oracle and GPU consumer.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
use pragma_rhi::pragma_core::{
    jobs::{PoolConfig, ThreadPool},
    tasks::{AsyncConfig, Executor},
};
use pragma_rhi::{scan::*, *};
use std::time::{Duration, Instant};
use std::{fs, path::PathBuf};
type Result = std::result::Result<(), Box<dyn std::error::Error>>;
#[test]
fn null() -> Result {
    exercise(Provider::Null)
}
#[test]
#[ignore = "Vulkan hardware"]
fn native() -> Result {
    exercise(Provider::Native)
}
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
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("missing device")?;
    eprintln!("{provider:?}: {:?}", adapter.info());
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;

    let caps = device.scan_capabilities();
    eprintln!("{caps:?}");
    assert!(device.submit_scan(Request::default(), &[0; 257]).is_err());
    let pool = ThreadPool::new(PoolConfig::default().with_workers(2))?;
    let executor = Executor::new(&pool, AsyncConfig::default())?;
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target");
    let missing = root.join("missing");
    let install = root.join("slang");
    let cache = root.join(format!("scan-cache-{}", std::process::id()));
    let portable = Request::default();
    if provider == Provider::Null {
        assert_eq!(device.prepare_scan(&executor, missing, cache, portable)?, 0);
        assert_eq!(device.scan_pipeline_builds(), 0);
        assert!(matches!(
            device.submit_scan(Request::default(), &[])?,
            Submission::Validated
        ));
        return Ok(());
    }
    if let Some(path) = std::env::var_os("PRAGMA_SCAN_WARM_CACHE") {
        for subgroup in [false, true] {
            if !subgroup || caps.subgroup {
                let req = Request {
                    subgroup,
                    timestamps: caps.timestamps,
                    ..portable
                };
                assert_eq!(
                    device.prepare_scan(&executor, missing.clone(), PathBuf::from(&path), req)?,
                    0
                );
            }
        }
        eprintln!("scan restart: zero compiler starts");
        return Ok(());
    }
    let mut second = adapter.request_device(&DeviceDescriptor::default())?;
    assert!(matches!(
        device.submit_scan(portable, &[])?,
        Submission::Unprepared
    ));
    let prepare = |d: &mut Device, req: Request, compiler: bool| {
        d.prepare_scan(
            &executor,
            if compiler {
                install.clone()
            } else {
                missing.clone()
            },
            cache.clone(),
            req,
        )
    };
    assert!(prepare(&mut device, portable, false).is_err());
    assert_eq!(prepare(&mut device, portable, true)?, 1);
    assert!(!cache.join("scan1-v1.bin").exists());
    assert_eq!(device.scan_pipeline_builds(), 4);
    let timed = Request {
        timestamps: caps.timestamps,
        ..portable
    };
    if caps.timestamps {
        assert!(matches!(
            device.submit_scan(timed, &[])?,
            Submission::Unprepared
        ));
    }
    assert_eq!(prepare(&mut device, timed, false)?, 0);
    assert_eq!(device.scan_pipeline_builds(), 4);
    let wave = Request {
        subgroup: true,
        ..timed
    };
    if caps.subgroup {
        assert!(matches!(
            device.submit_scan(wave, &[])?,
            Submission::Unprepared
        ));
        assert_eq!(prepare(&mut device, wave, true)?, 1);
        assert_eq!(device.scan_pipeline_builds(), 8);
    }
    let entry = cache.join("scan0-v1.bin");
    fs::write(&entry, b"truncated")?;
    assert!(prepare(&mut second, timed, false).is_err());
    if caps.subgroup {
        assert_eq!(prepare(&mut second, wave, false)?, 0);
    }
    assert_eq!(prepare(&mut second, timed, true)?, 1);
    assert_eq!(prepare(&mut second, timed, false)?, 0);
    if caps.subgroup {
        assert_eq!(prepare(&mut second, wave, false)?, 0);
    }
    assert!(
        std::process::Command::new(std::env::current_exe()?)
            .args(["--ignored", "--exact", "native", "--nocapture"])
            .env("PRAGMA_SCAN_WARM_CACHE", &cache)
            .status()?
            .success()
    );
    // No disk entries remain during the simulation.
    fs::remove_dir_all(&cache)?;
    let builds = device.scan_pipeline_builds();
    for round in 0u32..8 {
        let req = Request {
            subgroup: caps.subgroup && round & 1 != 0,
            timestamps: caps.timestamps && round & 2 != 0,
            ..portable
        };
        let Submission::Queued(a) = device.submit_scan(req, &[1])? else {
            return Err("slot one".into());
        };
        let Submission::Queued(b) = device.submit_scan(req, &[3])? else {
            return Err("slot two".into());
        };
        assert!(matches!(device.submit_scan(timed, &[])?, Submission::Busy));
        for (ticket, value) in [(b, 3), (a, 1)] {
            let start = Instant::now();
            loop {
                if let Some(done) = device.poll_scan(ticket)? {
                    assert_eq!(done.nanos.is_some(), req.timestamps);
                    assert_eq!(done.compact.first(), Some(&value));
                    break;
                }
                if start.elapsed() > Duration::from_secs(10) {
                    return Err("alternating timeout".into());
                }
                std::thread::yield_now()
            }
        }
        assert_eq!(device.scan_pipeline_builds(), builds);
    }
    eprintln!("scan cold=1 warm=0 repaired=1 builds={builds} alternating=8");
    for subgroup in [false, true] {
        let cases = [0, 1, 29, 32, 97, 256, 256]
            .into_iter()
            .map(|n| {
                (0..n)
                    .map(|i: u32| i.wrapping_mul(123456789))
                    .collect::<Vec<_>>()
            })
            .chain([
                vec![u32::MAX; 256],
                vec![0; 256],
                vec![3, 4, 0, 1, 1, 9, 10],
            ]);
        for (tick, input) in cases.enumerate() {
            let n = input.len();
            let req = Request {
                workload: 4,
                tick: tick as u64,
                pass: 2,
                subgroup,
                timestamps: caps.timestamps,
            };

            if subgroup && !caps.subgroup {
                assert!(device.submit_scan(req, &input).is_err());
                eprintln!("subgroup unavailable, portable fallback");
                break;
            }
            let cpu = Instant::now();
            let mut prefix = Vec::new();
            let mut compact = Vec::new();
            let mut min = u32::MAX;
            let mut max = 0;
            for (i, &word) in input.iter().enumerate() {
                prefix.push(compact.len() as u32);
                if word & 1 != 0 {
                    compact.push(word);
                    min = min.min(i as u32);
                    max = i as u32;
                }
            }
            let host = cpu.elapsed();
            let start = Instant::now();
            let Submission::Queued(ticket) = device.submit_scan(req, &input)? else {
                return Err("no slot".into());
            };
            let out = loop {
                if let Some(done) = device.poll_scan(ticket)? {
                    break done;
                }
                if start.elapsed() > Duration::from_secs(10) {
                    device.cancel_scan(ticket)?;
                    return Err("timeout".into());
                }
                std::thread::yield_now();
            };
            let total = start.elapsed();
            assert!(device.poll_scan(ticket).is_err());
            assert_eq!(out.request.tick, req.tick);
            assert_eq!((out.request.workload, out.request.pass), (4, 2));
            assert_eq!(out.prefix.get(..n), Some(prefix.as_slice()));
            assert_eq!(out.count as usize, compact.len());
            assert_eq!(out.compact.get(..compact.len()), Some(compact.as_slice()));
            assert_eq!(
                (out.min, out.max, out.any),
                (min, max, u32::from(!compact.is_empty()))
            );
            assert_eq!(out.nanos.is_some(), caps.timestamps);
            prefix.resize(256, 0);
            compact.resize(256, 0);
            assert_eq!(out.prefix.as_slice(), prefix);
            assert_eq!(out.compact.as_slice(), compact);
            eprintln!(
                "exact {n} subgroup={subgroup} cpu={host:?} total={total:?} gpu_ns={:?}",
                out.nanos
            );
        }
    }
    // A worker can defer delivery while the CPU continues to supply results.
    // No queue access, allocation or waiting belongs in the callback.
    let req = Request {
        workload: 9,
        tick: 41,
        pass: 3,
        timestamps: caps.timestamps,
        ..Default::default()
    };
    let Submission::Queued(a) = device.submit_scan(req, &[1])? else {
        return Err("first".into());
    };
    let Submission::Queued(b) = device.submit_scan(Request { tick: 42, ..req }, &[3])? else {
        return Err("second".into());
    };
    let mut delivered = [0; 4];
    for (tick, value) in (43u32..).zip(&mut delivered) {
        let input = [tick, tick.checked_add(1).ok_or("tick overflow")?];
        match device.submit_scan(
            Request {
                tick: u64::from(tick),
                ..req
            },
            &input,
        )? {
            Submission::Busy => *value = input.into_iter().find(|x| x & 1 != 0).ok_or("CPU")?,
            _ => return Err("overwrote an outstanding result".into()),
        }
    }
    assert_eq!(delivered, [43, 45, 45, 47]);
    device.cancel_scan(a)?;
    assert!(device.poll_scan(a).is_err());
    assert!(second.poll_scan(b).is_err());
    let start = Instant::now();
    loop {
        if let Some(late) = device.poll_scan(b)? {
            assert_eq!(
                (late.request.workload, late.request.tick, late.request.pass),
                (9, 42, 3)
            );
            assert_eq!(late.nanos.is_some(), caps.timestamps);
            assert_eq!(late.compact.first(), Some(&3));
            break;
        }
        if start.elapsed() > Duration::from_secs(10) {
            return Err("late query timeout".into());
        }
        std::thread::yield_now();
    }
    let Submission::Queued(b) = device.submit_scan(req, &[7])? else {
        return Err("recovery".into());
    };
    assert_eq!(device.scan_pipeline_builds(), builds);
    device.simulate_device_loss();
    assert!(matches!(device.poll_scan(b), Err(RhiError::DeviceLost)));
    Ok(())
}
