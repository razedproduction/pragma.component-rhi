//! V5c: a Physis-style tick coupling harness over a tiny reference simulation. It is a
//! harness for the coupling rules, not solver acceptance: Physis M9 acceptance is not
//! available.
//!
//! Tick N submits a job, tick N+1 and later poll it without blocking. What became ready or
//! failed is written into a [`TickInput`], in the manner of the engine's `FrameInput`, and the
//! simulation advances only from that record: [`World::apply`] takes no device. So a log
//! replays without a GPU.
//!
//! - *Strict* state is computed on the CPU and never reads a GPU result.
//! - The *view* state holds the last valid prediction: the kernel's result, or after a
//!   failure the CPU's reduced prediction, which covers a quarter of the particles.
//!
//! Faults are injected: Null completes a submission `latency` submissions late, and on both
//! providers the harness can be told not to look at a job before some tick (a late or lost
//! result) or to lose the device. `lockstep` waits for the GPU before polling, which takes
//! real GPU timing out of the run so that the ticks of a scenario are exact on native; the
//! harness itself never waits.
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes; the simulation wraps explicitly.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use core::num::NonZeroU64;
use pragma_rhi::pragma_core::jobs::{Grain, PoolConfig, ThreadPool};
use pragma_rhi::*;
use std::error::Error;
use std::time::Duration;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const PARTICLES: usize = 4096;
/// Steps the prediction looks ahead.
const AHEAD: u32 = 8;
const GRAVITY: i32 = 5;
/// Jobs that can be in flight.
const RING: usize = 2;
/// A job this many ticks old and still not ready is abandoned.
const TIMEOUT: u64 = 4;
const MAX_BACKOFF: u64 = 8;
/// The chunk of the Strict step; it does not depend on the worker count.
const CHUNK: usize = 512;

// ---- The reference simulation -----------------------------------------------------------

type Particle = [i32; 4];

/// The arithmetic of the `particle` kernel; returns whether the particle bounced.
fn step(p: &mut Particle, gravity: i32) -> bool {
    p[3] = p[3].wrapping_sub(gravity);
    p[0] = p[0].wrapping_add(p[2]);
    p[1] = p[1].wrapping_add(p[3]);
    let bounced = p[1] < 0;
    if bounced {
        p[1] = p[1].wrapping_neg();
        p[3] = p[3].wrapping_neg();
    }
    bounced
}

fn seed() -> Vec<Particle> {
    let mut x = 0x1234_5679u32;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x as i32) >> 20
    };
    (0..PARTICLES)
        .map(|_| [next(), next().wrapping_abs(), next(), next()])
        .collect()
}

fn words_of(particles: &[Particle]) -> Vec<u32> {
    particles.iter().flatten().map(|v| *v as u32).collect()
}

fn predict(particles: &[Particle]) -> Vec<u32> {
    let mut out = particles.to_vec();
    for p in &mut out {
        for _ in 0..AHEAD {
            step(p, GRAVITY);
        }
    }
    words_of(&out)
}

/// The reduced path: the prediction of the first quarter only.
fn predict_reduced(particles: &[Particle]) -> Vec<u32> {
    predict(&particles[..PARTICLES / 4])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Nothing,
    Gpu,
    CpuReduced,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct View {
    /// The tick whose Strict state the prediction starts from.
    job: u64,
    source: Source,
    words: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cause {
    Timeout,
    Lost,
}

/// What the GPU side did, as the simulation is told it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Arrival {
    Ready { job: u64, words: Vec<u32> },
    Failed { job: u64, cause: Cause },
}

/// The explicit external input of one tick.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TickInput {
    tick: u64,
    arrivals: Vec<Arrival>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct World {
    strict: Vec<Particle>,
    /// A digest of every bounce so far; it feeds the next tick's gravity, so a split that
    /// depended on the worker count would change the state.
    digest: u64,
    view: View,
    reduced_due: bool,
}

impl World {
    fn new() -> Self {
        Self {
            strict: seed(),
            digest: 0,
            view: View {
                job: 0,
                source: Source::Nothing,
                words: Vec::new(),
            },
            reduced_due: false,
        }
    }

    /// One tick: the Strict step, then what the record says about the GPU.
    fn apply(&mut self, input: &TickInput, pool: &ThreadPool) -> Result {
        let gravity = GRAVITY + (self.digest % 3) as i32;
        pool.parallel_for_chunks(&mut self.strict, Grain::Fixed(CHUNK), |_, chunk| {
            for p in chunk {
                step(p, gravity);
            }
        })?;
        let mixed = pool.parallel_reduce(
            &self.strict,
            Grain::Fixed(CHUNK),
            |_, chunk| {
                chunk
                    .iter()
                    .flatten()
                    .fold(0u64, |h, v| h.wrapping_mul(31).wrapping_add(*v as u64))
            },
            |a, b| a.wrapping_mul(1_000_003).wrapping_add(b),
        )?;
        self.digest = self.digest.wrapping_mul(31) ^ mixed.unwrap_or(0);
        if std::mem::take(&mut self.reduced_due) {
            self.view = View {
                job: input.tick,
                source: Source::CpuReduced,
                words: predict_reduced(&self.strict),
            };
        }
        for arrival in &input.arrivals {
            match arrival {
                // A result older than what is shown is late: the last valid one stays.
                Arrival::Ready { job, words } if *job > self.view.job => {
                    self.view = View {
                        job: *job,
                        source: Source::Gpu,
                        words: words.clone(),
                    };
                }
                Arrival::Ready { .. } => {}
                Arrival::Failed { .. } => self.reduced_due = true,
            }
        }
        Ok(())
    }
}

// ---- The coupling -----------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Kernel {
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
}

fn kernel(d: &mut Device) -> Result<Kernel> {
    let words = particle_words();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    })?;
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
        ],
    })?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: pipeline_layout,
        module,
        entry_point: None,
    })?;
    Ok(Kernel { pipeline, layout })
}

/// The reviewed words of the registry's `particle` kernel; Null takes the same ones.
fn particle_words() -> Vec<u32> {
    words(include_bytes!("../../pragma_rhi_vk/shaders/particle.spv"))
}

/// The resources of one ring slot.
#[derive(Clone, Copy)]
struct Resources {
    data: Buffer,
    uniform: Buffer,
    group: BindGroup,
}

fn resources(d: &mut Device, kernel: Kernel) -> Result<Resources> {
    let data = d.create_buffer(&BufferDescriptor {
        label: None,
        size: (PARTICLES * 16) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let uniform = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })?;
    let params: Vec<u8> = [PARTICLES as u32, GRAVITY as u32, 0, 0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    d.write_buffer(uniform, 0, &params)?;
    let whole = |buffer, size| {
        BindingResource::Buffer(BufferBinding {
            buffer,
            offset: 0,
            size: NonZeroU64::new(size),
        })
    };
    let group = d.create_bind_group(
        kernel.layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: whole(data, 0),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: whole(uniform, 16),
                },
            ],
        },
    )?;
    Ok(Resources {
        data,
        uniform,
        group,
    })
}

struct Gpu {
    device: Device,
    kernel: Kernel,
    slots: [Option<Resources>; RING],
}

struct Flight {
    job: u64,
    slot: usize,
    pending: PendingReadback,
}

/// The timing and faults of one run.
#[derive(Clone, Copy)]
struct Schedule {
    provider: Provider,
    latency: u32,
    lockstep: bool,
    /// Ticks after `job + 1` before the harness looks at a job's result; `None` never.
    delay: fn(u64) -> Option<u64>,
    lose_at: Option<u64>,
    /// Host time between ticks, so a free run gives the GPU time to finish.
    pace: Duration,
}

impl Schedule {
    fn new(provider: Provider) -> Self {
        Self {
            provider,
            latency: 0,
            lockstep: true,
            delay: |_| Some(0),
            lose_at: None,
            pace: Duration::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Submit {
    Job,
    Backpressure,
    Backoff,
}

struct Run {
    log: Vec<TickInput>,
    /// The view after each tick.
    views: Vec<View>,
    /// The Strict digest after each tick.
    digests: Vec<u64>,
    submits: Vec<Submit>,
    /// The data buffer each submitted job used, by tick.
    buffers: Vec<(u64, Buffer)>,
    /// The Strict state each tick's job started from, by tick.
    inputs: Vec<Vec<Particle>>,
    max_in_flight: usize,
    devices: u32,
    world: World,
}

fn adapter(provider: Provider, latency: u32) -> Result<Adapter> {
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends: if provider == Provider::Null {
                Backends::NULL
            } else {
                Backends::VULKAN
            },
            null: NullConfig {
                latency,
                ..NullConfig::default()
            },
        },
        provider,
    )?;
    Ok(instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?)
}

fn gpu(adapter: &Adapter) -> Result<Gpu> {
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    let kernel = kernel(&mut device)?;
    Ok(Gpu {
        device,
        kernel,
        slots: [None; RING],
    })
}

/// Abandons a slot's resources; the device frees them once no submission uses them.
fn discard(g: &mut Gpu, slot: usize) -> Result {
    if let Some(r) = g.slots[slot].take() {
        g.device.destroy_bind_group(r.group)?;
        g.device.destroy_buffer(r.data)?;
        g.device.destroy_buffer(r.uniform)?;
    }
    Ok(())
}

/// Encodes and submits the job of one slot and asks for its result without waiting.
fn submit(g: &mut Gpu, slot: usize, input: &[u8]) -> Result<(Buffer, PendingReadback)> {
    let r = match g.slots[slot] {
        Some(r) => r,
        None => resources(&mut g.device, g.kernel)?,
    };
    g.slots[slot] = Some(r);
    g.device.write_buffer(r.data, 0, input)?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(g.kernel.pipeline);
        pass.set_bind_group(0, r.group, &[]);
        for _ in 0..AHEAD {
            pass.dispatch_workgroups((PARTICLES as u32).div_ceil(64), 1, 1);
        }
    }
    g.device.submit([encoder.finish()])?;
    let pending = g
        .device
        .read_buffer_async(r.data, 0, (PARTICLES * 16) as u64)?;
    Ok((r.data, pending))
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn is_lost(error: &(dyn Error + 'static)) -> bool {
    matches!(error.downcast_ref(), Some(RhiError::DeviceLost))
}

fn run(schedule: Schedule, ticks: u64, workers: usize) -> Result<Run> {
    let pool = ThreadPool::new(PoolConfig::default().with_workers(workers))?;
    let adapter = adapter(schedule.provider, schedule.latency)?;
    let mut live = Some(gpu(&adapter)?);
    let mut flights: Vec<Flight> = Vec::new();
    let mut failures = 0u32;
    let mut retry_at = 0u64;
    // Failures seen while submitting are part of the next tick's input.
    let mut carried: Vec<Arrival> = Vec::new();
    let mut out = Run {
        log: Vec::new(),
        views: Vec::new(),
        digests: Vec::new(),
        submits: Vec::new(),
        buffers: Vec::new(),
        inputs: Vec::new(),
        max_in_flight: 0,
        devices: 1,
        world: World::new(),
    };
    for tick in 1..=ticks {
        std::thread::sleep(schedule.pace);
        // Poll, without blocking.
        if let Some(g) = &mut live {
            if schedule.lose_at == Some(tick) {
                g.device.simulate_device_loss();
            }
            if schedule.lockstep && !g.device.is_lost() {
                g.device.wait_idle()?;
            }
        }
        let mut arrivals = std::mem::take(&mut carried);
        let mut lost = false;
        let mut waiting = Vec::new();
        for mut flight in std::mem::take(&mut flights) {
            let g = live.as_mut().ok_or("a flight without a device")?;
            let due = (schedule.delay)(flight.job).is_some_and(|d| tick > flight.job + d);
            // A lost device is seen whether or not the result is due.
            let polled = if due || g.device.is_lost() {
                g.device.poll_readback(&mut flight.pending)
            } else {
                None
            };
            match polled {
                Some(Ok(bytes)) => {
                    failures = 0;
                    arrivals.push(Arrival::Ready {
                        job: flight.job,
                        words: words(&bytes),
                    });
                }
                Some(Err(RhiError::DeviceLost)) => {
                    lost = true;
                    arrivals.push(Arrival::Failed {
                        job: flight.job,
                        cause: Cause::Lost,
                    });
                }
                Some(Err(error)) => return Err(error.into()),
                None if tick - flight.job >= TIMEOUT => {
                    discard(g, flight.slot)?;
                    arrivals.push(Arrival::Failed {
                        job: flight.job,
                        cause: Cause::Timeout,
                    });
                }
                None => waiting.push(flight),
            }
        }
        flights = waiting;
        // A lost device may also be found with nothing in flight.
        lost |= live.as_ref().is_some_and(|g| g.device.is_lost());
        if lost {
            // Every handle and readback of the lost device goes with it.
            live = None;
            flights.clear();
        }
        if arrivals.iter().any(|a| matches!(a, Arrival::Failed { .. })) {
            retry_at = tick + (1u64 << failures.min(3)).min(MAX_BACKOFF);
            failures += 1;
        }

        // Simulate from the record alone.
        let input = TickInput { tick, arrivals };
        out.world.apply(&input, &pool)?;
        out.log.push(input);
        out.views.push(out.world.view.clone());
        out.digests.push(out.world.digest);
        out.inputs.push(out.world.strict.clone());

        // Submit this tick's job.
        // After a failure one job at a time probes the GPU until a result comes back.
        let submitted = if tick < retry_at || (failures > 0 && !flights.is_empty()) {
            Submit::Backoff
        } else if flights.len() == RING {
            Submit::Backpressure
        } else {
            if live.is_none() {
                live = Some(gpu(&adapter)?);
                out.devices += 1;
            }
            let g = live.as_mut().ok_or("no device")?;
            let slot = (0..RING)
                .find(|s| flights.iter().all(|f| f.slot != *s))
                .ok_or("no free slot")?;
            let bytes: Vec<u8> = words_of(&out.world.strict)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            match submit(g, slot, &bytes) {
                Ok((buffer, pending)) => {
                    out.buffers.push((tick, buffer));
                    flights.push(Flight {
                        job: tick,
                        slot,
                        pending,
                    });
                }
                Err(error) if is_lost(error.as_ref()) => {
                    carried.push(Arrival::Failed {
                        job: tick,
                        cause: Cause::Lost,
                    });
                    live = None;
                    flights.clear();
                }
                Err(error) => return Err(error),
            }
            Submit::Job
        };
        out.submits.push(submitted);
        out.max_in_flight = out.max_in_flight.max(flights.len());
    }
    Ok(out)
}

// ---- The rules --------------------------------------------------------------------------

/// The Strict digests of `ticks` ticks with no GPU at all, on one worker.
fn reference(ticks: u64) -> Result<Vec<u64>> {
    let pool = ThreadPool::new(PoolConfig::default().with_workers(1))?;
    let mut world = World::new();
    (1..=ticks)
        .map(|tick| {
            world.apply(
                &TickInput {
                    tick,
                    arrivals: Vec::new(),
                },
                &pool,
            )?;
            Ok(world.digest)
        })
        .collect()
}

/// Replays a log with no device and returns the views after each tick.
fn replay(log: &[TickInput], workers: usize) -> Result<(World, Vec<View>)> {
    let pool = ThreadPool::new(PoolConfig::default().with_workers(workers))?;
    let mut world = World::new();
    let mut views = Vec::new();
    for input in log {
        world.apply(input, &pool)?;
        views.push(world.view.clone());
    }
    Ok((world, views))
}

/// Every GPU result in the log is what the provider must give: the kernel's prediction on
/// native, and on Null, which runs no kernel, the job's input unchanged.
fn check_results(run: &Run, provider: Provider) {
    for input in &run.log {
        for arrival in &input.arrivals {
            if let Arrival::Ready { job, words } = arrival {
                let start = &run.inputs[*job as usize - 1];
                let expected = if provider == Provider::Null {
                    words_of(start)
                } else {
                    predict(start)
                };
                assert!(words == &expected, "job {job} returned other words");
            }
        }
    }
}

fn arrivals(run: &Run, tick: u64) -> &[Arrival] {
    &run.log[tick as usize - 1].arrivals
}

fn view(run: &Run, tick: u64) -> &View {
    &run.views[tick as usize - 1]
}

fn late_result_keeps_the_last_valid_one(provider: Provider) -> Result {
    let run = run(
        Schedule {
            // Job 5 is seen two ticks late, after job 6; job 7 one tick late, so job 5
            // arrives alone.
            delay: |job| {
                Some(match job {
                    5 => 2,
                    7 => 1,
                    _ => 0,
                })
            },
            ..Schedule::new(provider)
        },
        12,
        2,
    )?;
    check_results(&run, provider);
    // Tick 6 has nothing new: the result of job 4 stays.
    assert!(arrivals(&run, 6).is_empty());
    assert_eq!((view(&run, 6).job, view(&run, 6).source), (4, Source::Gpu));
    assert_eq!(view(&run, 6).words, view(&run, 5).words);
    assert_eq!(view(&run, 7).job, 6);
    // Job 5 arrives after job 6 and does not replace it.
    assert!(matches!(arrivals(&run, 8), [Arrival::Ready { job: 5, .. }]));
    assert_eq!(view(&run, 8), view(&run, 7));
    Ok(())
}

fn timeout_runs_the_cpu_path_next_tick(provider: Provider) -> Result {
    let run = run(
        Schedule {
            delay: |job| (job != 5).then_some(0),
            ..Schedule::new(provider)
        },
        16,
        2,
    )?;
    check_results(&run, provider);
    let at = 5 + TIMEOUT;
    assert!(arrivals(&run, at).contains(&Arrival::Failed {
        job: 5,
        cause: Cause::Timeout
    }));
    assert_eq!(view(&run, at).source, Source::Gpu);
    let next = view(&run, at + 1);
    assert!(
        next.job > at && next.source == Source::CpuReduced,
        "the CPU path on the next tick: job {} {:?}",
        next.job,
        next.source
    );
    assert!(next.words == predict_reduced(&run.inputs[at as usize]));
    // The GPU is used again afterwards.
    assert_eq!(run.views.last().ok_or("no tick")?.source, Source::Gpu);
    Ok(())
}

fn retry_backs_off_on_fresh_resources(provider: Provider) -> Result {
    let run = run(
        Schedule {
            // Nothing submitted before tick 30 is ever seen.
            delay: |job| (job >= 30).then_some(0),
            ..Schedule::new(provider)
        },
        48,
        2,
    )?;
    check_results(&run, provider);
    let failed: Vec<u64> = run
        .log
        .iter()
        .filter(|i| {
            i.arrivals
                .iter()
                .any(|a| matches!(a, Arrival::Failed { .. }))
        })
        .map(|i| i.tick)
        .collect();
    // Jobs 1 and 2 time out at ticks 5 and 6, so the waits are 1 and 2 ticks; the lone
    // retries then fail at 12, 20 and 32 with waits of 4, 8 and 8 (the cap).
    assert_eq!(&failed[..], [5, 6, 12, 20, 32], "{failed:?}");
    let jobs: Vec<u64> = run.buffers.iter().map(|(tick, _)| *tick).collect();
    assert_eq!(&jobs[..6], [1, 2, 8, 16, 28, 40], "{jobs:?}");
    for tick in [5, 6, 7, 12, 15, 20, 27] {
        assert_eq!(run.submits[tick - 1], Submit::Backoff, "tick {tick}");
    }
    // No abandoned buffer is used again.
    for (i, (tick, buffer)) in run.buffers.iter().enumerate() {
        if *tick < 30 {
            assert!(
                run.buffers[i + 1..]
                    .iter()
                    .all(|(_, later)| later != buffer),
                "the buffer of job {tick} was reused"
            );
        }
    }
    assert_eq!(run.views.last().ok_or("no tick")?.source, Source::Gpu);
    Ok(())
}

fn device_loss_rebuilds(provider: Provider) -> Result {
    let run = run(
        Schedule {
            lose_at: Some(8),
            ..Schedule::new(provider)
        },
        16,
        2,
    )?;
    check_results(&run, provider);
    assert_eq!(
        arrivals(&run, 8),
        [Arrival::Failed {
            job: 7,
            cause: Cause::Lost
        }]
    );
    assert_eq!(view(&run, 8).job, 6, "the last valid result stays");
    assert_eq!(view(&run, 9).source, Source::CpuReduced);
    assert_eq!(run.devices, 2);
    let last = run.views.last().ok_or("no tick")?;
    assert_eq!((last.source, last.job), (Source::Gpu, 15));
    Ok(())
}

fn a_full_ring_skips_without_blocking(provider: Provider) -> Result {
    let run = run(
        Schedule {
            delay: |_| Some(2),
            ..Schedule::new(provider)
        },
        18,
        2,
    )?;
    check_results(&run, provider);
    assert_eq!(run.max_in_flight, RING);
    assert_eq!(run.submits[2], Submit::Backpressure, "tick 3");
    let skipped = run
        .submits
        .iter()
        .filter(|s| **s == Submit::Backpressure)
        .count();
    assert_eq!(skipped, 6, "{:?}", run.submits);
    assert!(run.log.iter().all(|i| {
        i.arrivals
            .iter()
            .all(|a| matches!(a, Arrival::Ready { .. }))
    }));
    Ok(())
}

/// Strict state is the same on 1, 2 and 8 workers whatever the GPU did and when, and a
/// recorded log replays to the same state with no device.
fn strict_ignores_gpu_timing(provider: Provider) -> Result {
    const TICKS: u64 = 40;
    let expected = reference(TICKS)?;
    let base = Schedule::new(provider);
    let free = Schedule {
        lockstep: false,
        ..base
    };
    let schedules = [
        base,
        free,
        Schedule { latency: 3, ..free },
        Schedule {
            latency: 1000,
            ..free
        },
        Schedule {
            delay: |job| Some(job % 4),
            ..base
        },
        Schedule {
            delay: |job| (job % 7 != 3).then_some(0),
            ..base
        },
        Schedule {
            lose_at: Some(11),
            ..base
        },
    ];
    let mut logs = Vec::new();
    for (i, schedule) in schedules.into_iter().enumerate() {
        for workers in [1, 2, 8] {
            let run = run(schedule, TICKS, workers)?;
            assert!(
                run.digests == expected,
                "schedule {i}, {workers} workers: Strict differs"
            );
            check_results(&run, provider);
            for other in [1, 2, 8] {
                let (world, views) = replay(&run.log, other)?;
                assert!(
                    world == run.world && views == run.views,
                    "schedule {i}: replay on {other} workers differs"
                );
            }
            logs.push(run.log);
        }
    }
    // The schedules did differ in what the GPU side did.
    let mut distinct = logs.clone();
    distinct.dedup();
    assert!(distinct.len() >= 4, "only {} distinct logs", distinct.len());
    Ok(())
}

/// What depends on the GPU repeats on the same adapter: two runs with the same schedule give
/// the same results, word for word.
fn gpu_results_repeat(provider: Provider) -> Result {
    let schedule = Schedule {
        delay: |job| Some(job % 3),
        ..Schedule::new(provider)
    };
    let (first, second) = (run(schedule, 24, 2)?, run(schedule, 24, 8)?);
    check_results(&first, provider);
    assert!(first.log == second.log, "the records differ");
    assert!(first.world == second.world);
    let results = first
        .log
        .iter()
        .flat_map(|i| &i.arrivals)
        .filter(|a| matches!(a, Arrival::Ready { .. }))
        .count();
    assert!(results >= 8, "only {results} results");
    Ok(())
}

#[cfg(feature = "native")]
/// Real GPU timing, nothing injected: whatever arrives, the results are right, Strict is
/// untouched and the record replays.
fn free_running(provider: Provider) -> Result {
    const TICKS: u64 = 120;
    let expected = reference(TICKS)?;
    let schedule = Schedule {
        lockstep: false,
        pace: Duration::from_millis(2),
        ..Schedule::new(provider)
    };
    for workers in [1, 2, 8] {
        let run = run(schedule, TICKS, workers)?;
        assert!(run.digests == expected, "{workers} workers: Strict differs");
        check_results(&run, provider);
        let (world, views) = replay(&run.log, 2)?;
        assert!(world == run.world && views == run.views, "replay differs");
        let count = |wanted: fn(&Arrival) -> bool| {
            run.log
                .iter()
                .flat_map(|i| &i.arrivals)
                .filter(|a| wanted(a))
                .count()
        };
        assert!(count(|a| matches!(a, Arrival::Ready { .. })) > 0);
        eprintln!(
            "{workers} workers: {} ready, {} failed, {} skipped for a full ring",
            count(|a| matches!(a, Arrival::Ready { .. })),
            count(|a| matches!(a, Arrival::Failed { .. })),
            run.submits
                .iter()
                .filter(|s| **s == Submit::Backpressure)
                .count()
        );
    }
    Ok(())
}

#[test]
fn null_late_result_keeps_the_last_valid_one() -> Result {
    late_result_keeps_the_last_valid_one(Provider::Null)
}

#[test]
fn null_timeout_runs_the_cpu_path_next_tick() -> Result {
    timeout_runs_the_cpu_path_next_tick(Provider::Null)
}

#[test]
fn null_retry_backs_off_on_fresh_resources() -> Result {
    retry_backs_off_on_fresh_resources(Provider::Null)
}

#[test]
fn null_device_loss_rebuilds() -> Result {
    device_loss_rebuilds(Provider::Null)
}

#[test]
fn null_full_ring_skips_without_blocking() -> Result {
    a_full_ring_skips_without_blocking(Provider::Null)
}

#[test]
fn null_strict_ignores_gpu_timing() -> Result {
    strict_ignores_gpu_timing(Provider::Null)
}

#[test]
fn null_results_repeat() -> Result {
    gpu_results_repeat(Provider::Null)
}

/// The scenarios above and a free run on the native provider, one after another: each needs
/// the adapter to itself.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_coupling() -> Result {
    let p = Provider::Native;
    late_result_keeps_the_last_valid_one(p)?;
    timeout_runs_the_cpu_path_next_tick(p)?;
    retry_backs_off_on_fresh_resources(p)?;
    device_loss_rebuilds(p)?;
    a_full_ring_skips_without_blocking(p)?;
    strict_ignores_gpu_timing(p)?;
    gpu_results_repeat(p)?;
    free_running(p)
}
