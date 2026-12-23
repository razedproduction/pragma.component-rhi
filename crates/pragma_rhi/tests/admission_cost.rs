//! What shader admission costs (DECISIONS #64): the reviewed `particle` binary of the registry
//! against the same kernel admitted, with every guard, and the time one module takes to admit.
//! Also the host time of a submission by the number of bindings in its group (DECISIONS #66).
//! Admission runs in the caller's thread, so use a release build:
//!
//! ```text
//! cargo test --release -p pragma_rhi --no-default-features --features native \
//!   --test admission_cost -- --ignored --nocapture
//! ```
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use pragma_rhi::*;
use std::error::Error;
use std::time::Instant;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const SAMPLES: usize = 21;
const STEPS: u32 = 64;

/// A device with the default limits, raised by `raise`.
fn device(raise: impl FnOnce(&mut Limits)) -> Result<Device> {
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
        .find(|a| a.features().contains(DeviceFeatures::PASS_TIMESTAMPS))
        .ok_or("no adapter with timestamp queries")?;
    println!("adapter {:?}", adapter.info());
    let mut required_limits = Limits::default();
    raise(&mut required_limits);
    let mut device = adapter.request_device_with_features(
        &DeviceDescriptor {
            required_limits,
            ..DeviceDescriptor::default()
        },
        DeviceFeatures::PASS_TIMESTAMPS,
    )?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 2))?;
    Ok(device)
}

fn create(d: &mut Device, words: &[u32]) -> Result<ShaderModule> {
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })?)
}

/// The words with another generator number: the same program, no longer the registry's bytes.
fn foreign(mut words: Vec<u32>) -> Result<Vec<u32>> {
    words[2] ^= 1;
    if TrustedModule::find(&words).is_some() {
        return Err("still a registry binary".into());
    }
    Ok(words)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct Job {
    pipeline: ComputePipeline,
    data: Buffer,
    group: BindGroup,
}

/// The kernel's two bindings, then `extra` more that it does not read.
fn job(d: &mut Device, module: ShaderModule, start: &[u32], extra: u32) -> Result<Job> {
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    };
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, BufferBindingType::Storage { read_only: false }),
            entry(1, BufferBindingType::Uniform),
        ]
        .into_iter()
        .chain((0..extra).map(|i| entry(i + 2, BufferBindingType::Storage { read_only: true })))
        .collect::<Vec<_>>(),
    })?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: pipeline_layout,
        module,
        entry_point: Some("main"),
    })?;
    let data = d.create_buffer(&BufferDescriptor {
        label: None,
        size: (start.len() * 4) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(data, 0, &bytes(start))?;
    let uniform = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(uniform, 0, &bytes(&[(start.len() / 4) as u32, 5, 0, 0]))?;
    let unread = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::STORAGE,
    })?;
    let bound = |binding, buffer| BindGroupEntry {
        binding,
        resource: BindingResource::Buffer(BufferBinding {
            buffer,
            offset: 0,
            size: None,
        }),
    };
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[bound(0, data), bound(1, uniform)]
                .into_iter()
                .chain((0..extra).map(|i| bound(i + 2, unread)))
                .collect::<Vec<_>>(),
        },
    )?;
    Ok(Job {
        pipeline,
        data,
        group,
    })
}

/// Milliseconds of `STEPS` dispatches on the GPU clock.
fn run(d: &mut Device, job: &Job, particles: usize) -> Result<f64> {
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(job.pipeline);
        pass.set_bind_group(0, job.group, &[]);
        for _ in 0..STEPS {
            pass.dispatch_workgroups(particles.div_ceil(64) as u32, 1, 1);
        }
    }
    let index = d.submit([encoder.finish()])?;
    d.wait(index)?;
    let mut report = PassTimes::default();
    if !d.poll_pass_times(&mut report)? {
        return Err("no pass times".into());
    }
    match report.passes() {
        [
            PassTiming {
                time: PassTime::Measured(time),
                ..
            },
        ] => Ok(time.as_secs_f64() * 1e3),
        other => Err(format!("not one measured pass: {other:?}").into()),
    }
}

#[test]
#[ignore = "a measurement; requires Vulkan 1.2 with timelines and timestamps"]
fn guarded_particle_against_the_registry() -> Result {
    let mut d = device(|_| ())?;
    let words = TrustedModule::named("particle")
        .ok_or("unregistered")?
        .words();
    let trusted = create(&mut d, &words)?;
    let admitted = create(&mut d, &foreign(words)?)?;
    for exponent in [10, 14, 18] {
        let particles = 1usize << exponent;
        let start: Vec<u32> = (0..particles * 4)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) >> 12)
            .collect();
        let jobs = [
            job(&mut d, trusted, &start, 0)?,
            job(&mut d, admitted, &start, 0)?,
        ];
        let mut times = [Vec::new(), Vec::new()];
        for sample in 0..WARMUPS + SAMPLES {
            // The order alternates, so that a drift of the clock falls on both.
            for i in [sample % 2, 1 - sample % 2] {
                let time = run(&mut d, &jobs[i], particles)?;
                if sample >= WARMUPS {
                    times[i].push(time);
                }
            }
        }
        let size = (particles * 16) as u64;
        assert_eq!(
            d.read_buffer(jobs[0].data, 0, size)?,
            d.read_buffer(jobs[1].data, 0, size)?,
            "the guards changed the result"
        );
        let [registry, guarded] = times.map(median);
        println!(
            "cost particles={particles} steps={STEPS} registry_ms={registry:.4} \
             guarded_ms={guarded:.4} ratio={:.3}",
            guarded / registry
        );
    }
    Ok(())
}

#[test]
#[ignore = "a measurement; requires Vulkan 1.2 with timelines and timestamps"]
fn admission_time_per_module() -> Result {
    let mut d = device(|_| ())?;
    let mut modules: Vec<(&str, Vec<u32>)> = Vec::new();
    for name in ["reduce", "scanblock", "particle"] {
        let words = TrustedModule::named(name).ok_or("unregistered")?.words();
        modules.push((name, foreign(words)?));
    }
    for (name, bytes) in [
        ("mask", &include_bytes!("shaders/mask.spv")[..]),
        ("outline", include_bytes!("shaders/outline.spv")),
        ("forward", include_bytes!("shaders/forward.spv")),
        ("memory", include_bytes!("shaders/memory.spv")),
    ] {
        let (chunks, _) = bytes.as_chunks::<4>();
        modules.push((
            name,
            chunks.iter().map(|w| u32::from_le_bytes(*w)).collect(),
        ));
    }
    for (name, words) in &modules {
        let mut times = Vec::new();
        for sample in 0..WARMUPS + SAMPLES {
            let start = Instant::now();
            let module = create(&mut d, words)?;
            let time = start.elapsed().as_secs_f64() * 1e3;
            d.destroy_shader_module(module)?;
            if sample >= WARMUPS {
                times.push(time);
            }
        }
        println!(
            "admission module={name} bytes={} ms={:.3}",
            words.len() * 4,
            median(times)
        );
    }
    Ok(())
}

#[test]
#[ignore = "a measurement; requires Vulkan 1.2 with timelines and timestamps"]
fn submit_time_by_bindings() -> Result {
    let mut d = device(|limits| {
        limits.max_bindings_per_bind_group = 1000;
        limits.max_storage_buffers_per_shader_stage = 1000;
    })?;
    let words = TrustedModule::named("particle")
        .ok_or("unregistered")?
        .words();
    let module = create(&mut d, &words)?;
    for bindings in [2, 32, 1000] {
        let job = job(&mut d, module, &[0; 4], bindings - 2)?;
        let mut times = Vec::new();
        for sample in 0..WARMUPS + SAMPLES {
            let mut encoder = CommandEncoder::new(None);
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
                pass.set_pipeline(job.pipeline);
                pass.set_bind_group(0, job.group, &[]);
                for _ in 0..1000 {
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            let commands = encoder.finish();
            let start = Instant::now();
            let index = d.submit([commands])?;
            let time = start.elapsed().as_secs_f64() * 1e3;
            d.wait(index)?;
            if sample >= WARMUPS {
                times.push(time);
            }
        }
        println!(
            "cost bindings={bindings} dispatches=1000 submit_ms={:.3}",
            median(times)
        );
    }
    Ok(())
}
