//! V5c cost study: a CPU implementation against the native compute path, end to end through
//! the facade, on the reviewed kernels `reduce`, `scanblock`/`scanadd` and `particle`.
//! Run it through `tools/compute_cost.py`, which starts one process per mode and driver:
//!
//! ```text
//! PRAGMA_COST_MODE=cpu|gpu|frame cargo test --release -p pragma_rhi --no-default-features \
//!   --features native --test compute_cost -- --ignored --exact measure --nocapture
//! ```
//!
//! Every line `cost key=value ...` is the median of one process over the timed iterations.
//! Times are milliseconds of host wall clock unless the column says `render` or `gpu`.
//!
//! - `run`, `pack` and `write` (frame mode) are the host parts of the `cpu` frame: the work,
//!   laying it out as bytes (a safe copy a consumer with a plain cast would not make) and
//!   `write_buffer`.
//! - `cpu`: the CPU work alone on data already in host memory, on one thread
//!   (`cpu1`) and on a `pragma_core` pool (`cpun`).
//! - `gpu`: `upload` is `write_buffer` plus `flush_uploads` (on native a host copy into the
//!   mapped buffer the kernel binds, with no copy submission); `submit` encodes and submits
//!   the dispatches; `wait` blocks until they finish; `readback` is `read_buffer` after that,
//!   a host copy out of the mapped buffer; `total` is the whole span. `gpu` is the sum of the
//!   pass timestamps of the kernels. Buffers, pipelines and bind groups are created once,
//!   outside the timed span.
//! - `frame`: one submission that draws into a 1280x720 target, waited for: `draw` alone,
//!   `gpu` with the kernel in front of the same draw, `cpu` with the CPU doing the kernel's
//!   work and uploading its result before the same draw. Nothing is read back: the kernel's
//!   buffer stays on the device's side and is declared without host reads, as the upload
//!   target is. `render_*` is the draw pass alone on the GPU clock. Drawing from the buffer a
//!   kernel wrote is `tests/render.rs`.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation
)]

use core::num::NonZeroU64;
use pragma_rhi::pragma_core::jobs::{Grain, PoolConfig, ThreadPool};
use pragma_rhi::*;
use std::error::Error;
use std::time::Instant;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const WARMUPS: usize = 3;
const SAMPLES: usize = 15;
const GRAVITY: i32 = 5;
/// Particles the frame scenarios draw, and the size of their target.
const DRAWN: usize = 2048;
const TARGET: (u32, u32) = (1280, 720);
/// From this size the frame's CPU scenario uses the pool.
const POOL_FROM: usize = 1 << 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Work {
    Reduce,
    Scan,
    /// The `particle` kernel dispatched this many times over the same particles.
    Particle(u32),
}

impl Work {
    const ALL: [Self; 4] = [
        Self::Reduce,
        Self::Scan,
        Self::Particle(1),
        Self::Particle(64),
    ];

    fn name(self) -> String {
        match self {
            Self::Reduce => "reduce".into(),
            Self::Scan => "scan".into(),
            Self::Particle(steps) => format!("particle{steps}"),
        }
    }
}

/// The largest size of the short agreement run made without a mode.
const CHECKED_UP_TO: usize = 1 << 16;

/// 2^8 to 2^22 words, up to `largest`.
fn sizes(largest: usize) -> impl Iterator<Item = usize> {
    (8..=22)
        .step_by(2)
        .map(|e| 1usize << e)
        .take_while(move |n| *n <= largest)
}

/// Small signed values: particle positions stay far from overflow.
fn pseudo(n: usize) -> Vec<u32> {
    let mut x = 0x9E37_79B9u32;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x as i32) >> 8) as u32
        })
        .collect()
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn particles_of(words: &[u32]) -> Vec<[i32; 4]> {
    let (chunks, _) = words.as_chunks::<4>();
    chunks.iter().map(|p| p.map(|w| w as i32)).collect()
}

fn words_of(particles: &[[i32; 4]]) -> Vec<u32> {
    particles.iter().flatten().map(|v| *v as u32).collect()
}

// ---- CPU reference ----------------------------------------------------------------------

/// The `particle` kernel's arithmetic, all steps of one particle before the next: the data is
/// walked once, not once per step.
#[inline]
fn step_particle(p: &mut [i32; 4], steps: u32) {
    let [mut x, mut y, vx, mut vy] = *p;
    for _ in 0..steps {
        vy = vy.wrapping_sub(GRAVITY);
        x = x.wrapping_add(vx);
        y = y.wrapping_add(vy);
        if y < 0 {
            y = y.wrapping_neg();
            vy = vy.wrapping_neg();
        }
    }
    *p = [x, y, vx, vy];
}

fn sum(words: &[u32]) -> u32 {
    words.iter().fold(0, |a, w| a.wrapping_add(*w))
}

fn scan_in_place(words: &mut [u32], mut running: u32) {
    for w in words {
        running = running.wrapping_add(*w);
        *w = running;
    }
}

struct Cpu {
    pool: ThreadPool,
    input: Vec<u32>,
    output: Vec<u32>,
    particles: Vec<[i32; 4]>,
    /// The particles as bytes, ready for `write_buffer`.
    upload: Vec<u8>,
}

impl Cpu {
    fn new(words: usize) -> Result<Self> {
        let input = pseudo(words);
        let workers = std::thread::available_parallelism()?.get();
        Ok(Self {
            pool: ThreadPool::new(PoolConfig::default().with_workers(workers))?,
            particles: particles_of(&input),
            output: vec![0; words],
            upload: vec![0; words * 4],
            input,
        })
    }

    /// Runs the work once. Particles advance in place; reduce and scan read `input`.
    fn run(&mut self, work: Work, pooled: bool) -> Result {
        let size = (self.input.len() / (self.pool.workers() * 4)).max(4096);
        match (work, pooled) {
            (Work::Reduce, false) => self.output[0] = sum(&self.input),
            (Work::Reduce, true) => {
                self.output[0] = self
                    .pool
                    .parallel_reduce(
                        &self.input,
                        Grain::Fixed(size),
                        |_, c| sum(c),
                        u32::wrapping_add,
                    )?
                    .unwrap_or(0);
            }
            (Work::Scan, false) => {
                self.output.copy_from_slice(&self.input);
                scan_in_place(&mut self.output, 0);
            }
            (Work::Scan, true) => {
                // Block totals, their prefix, then each block scanned from its offset.
                let input = &self.input;
                let mut totals: Vec<u32> = vec![0; input.len().div_ceil(size)];
                self.pool
                    .parallel_for_chunks(&mut totals, Grain::Fixed(1), |at, chunk| {
                        for (i, total) in chunk.iter_mut().enumerate() {
                            let start = (at + i) * size;
                            *total = sum(&input[start..(start + size).min(input.len())]);
                        }
                    })?;
                scan_in_place(&mut totals, 0);
                self.pool.parallel_for_chunks(
                    &mut self.output,
                    Grain::Fixed(size),
                    |at, out| {
                        out.copy_from_slice(&input[at..at + out.len()]);
                        let before = (at / size).checked_sub(1).map_or(0, |b| totals[b]);
                        scan_in_place(out, before);
                    },
                )?;
            }
            (Work::Particle(steps), false) => {
                for p in &mut self.particles {
                    step_particle(p, steps);
                }
            }
            (Work::Particle(steps), true) => {
                let size = (self.particles.len() / (self.pool.workers() * 4)).max(1024);
                self.pool.parallel_for_chunks(
                    &mut self.particles,
                    Grain::Fixed(size),
                    |_, chunk| {
                        for p in chunk {
                            step_particle(p, steps);
                        }
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Lays the particles out as the bytes of the device buffer.
    fn pack(&mut self, pooled: bool) -> Result {
        let copy = |at: usize, chunk: &mut [[u8; 16]], particles: &[[i32; 4]]| {
            for (out, p) in chunk.iter_mut().zip(&particles[at..]) {
                let (words, _) = out.as_chunks_mut::<4>();
                for (word, value) in words.iter_mut().zip(p) {
                    *word = value.to_le_bytes();
                }
            }
        };
        let particles = &self.particles;
        let (chunks, _) = self.upload.as_chunks_mut::<16>();
        if pooled {
            let size = (particles.len() / (self.pool.workers() * 4)).max(1024);
            self.pool
                .parallel_for_chunks(chunks, Grain::Fixed(size), |at, c| {
                    copy(at, c, particles);
                })?;
        } else {
            copy(0, chunks, particles);
        }
        Ok(())
    }

    /// What the GPU readback must hold after one run over a fresh `input`.
    fn oracle(&self, work: Work) -> Vec<u32> {
        match work {
            Work::Reduce => vec![sum(&self.input)],
            Work::Scan => {
                let mut out = self.input.clone();
                scan_in_place(&mut out, 0);
                out
            }
            Work::Particle(steps) => {
                let mut p = particles_of(&self.input);
                p.iter_mut().for_each(|p| step_particle(p, steps));
                words_of(&p)
            }
        }
    }
}

// ---- GPU path ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Binding {
    ReadOnly,
    ReadWrite,
    Uniform,
    Dynamic,
}

fn layout_of(
    d: &mut Device,
    visibility: ShaderStages,
    slots: &[Binding],
) -> Result<BindGroupLayout> {
    let entries: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(binding, slot)| BindGroupLayoutEntry {
            binding: binding as u32,
            visibility,
            ty: BindingType::Buffer {
                ty: match slot {
                    Binding::ReadOnly => BufferBindingType::Storage { read_only: true },
                    Binding::ReadWrite => BufferBindingType::Storage { read_only: false },
                    Binding::Uniform | Binding::Dynamic => BufferBindingType::Uniform,
                },
                has_dynamic_offset: matches!(slot, Binding::Dynamic),
                min_binding_size: None,
            },
        })
        .collect();
    Ok(d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?)
}

fn module(d: &mut Device, name: &str) -> Result<ShaderModule> {
    let words = TrustedModule::named(name).ok_or("unregistered")?.words();
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: Some(name),
        source: ShaderSource::SpirV(&words),
    })?)
}

#[derive(Clone, Copy)]
struct Kernel {
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
}

fn kernel(d: &mut Device, name: &str, slots: &[Binding]) -> Result<Kernel> {
    let module = module(d, name)?;
    let layout = layout_of(d, ShaderStages::COMPUTE, slots)?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: pipeline_layout,
        module,
        entry_point: None,
    })?;
    Ok(Kernel { pipeline, layout })
}

/// Binds buffers in binding order; a size of zero binds the whole buffer.
fn group(d: &mut Device, layout: BindGroupLayout, buffers: &[(Buffer, u64)]) -> Result<BindGroup> {
    let entries: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, (buffer, size))| BindGroupEntry {
            binding: binding as u32,
            resource: BindingResource::Buffer(BufferBinding {
                buffer: *buffer,
                offset: 0,
                size: NonZeroU64::new(*size),
            }),
        })
        .collect();
    Ok(d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?)
}

fn buffer(d: &mut Device, size: usize, usage: BufferUsages) -> Result<Buffer> {
    Ok(d.create_buffer(&BufferDescriptor {
        label: None,
        size: size as u64,
        usage: usage | BufferUsages::COPY_DST,
    })?)
}

fn storage(d: &mut Device, words: usize) -> Result<Buffer> {
    buffer(
        d,
        words.max(4) * 4,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    )
}

/// A storage buffer the host never reads.
fn device_side(d: &mut Device, words: usize) -> Result<Buffer> {
    buffer(d, words.max(4) * 4, BufferUsages::STORAGE)
}

/// One dispatch of a compute job.
struct Step {
    pipeline: ComputePipeline,
    group: BindGroup,
    offset: Option<u32>,
    groups: u32,
    new_pass: bool,
}

/// A workload bound to its persistent buffers.
struct Job {
    input: Buffer,
    output: Buffer,
    output_bytes: u64,
    steps: Vec<Step>,
    /// The buffers of a reduction, input first, with their word counts.
    levels: Vec<(Buffer, usize)>,
}

impl Job {
    /// With `read_back`, the buffers can be read on the host; without, they are declared as a
    /// consumer that only draws from them would declare them.
    fn new(d: &mut Device, work: Work, words: usize, read_back: bool) -> Result<Self> {
        match work {
            Work::Particle(steps) => Self::particle(d, words, steps, read_back),
            Work::Reduce => Self::reduce(d, words),
            Work::Scan => Self::scan(d, words),
        }
    }

    /// A uniform buffer of one four-word block per count, 256 bytes apart.
    fn params(d: &mut Device, counts: &[usize]) -> Result<Buffer> {
        let params = buffer(d, counts.len() * 256 + 16, BufferUsages::UNIFORM)?;
        for (i, count) in counts.iter().enumerate() {
            d.write_buffer(params, (i * 256) as u64, &bytes(&[*count as u32, 0, 0, 0]))?;
        }
        Ok(params)
    }

    fn particle(d: &mut Device, words: usize, steps: u32, read_back: bool) -> Result<Self> {
        let kernel = kernel(d, "particle", &[Binding::ReadWrite, Binding::Uniform])?;
        let data = if read_back {
            storage(d, words)?
        } else {
            device_side(d, words)?
        };
        let count = (words / 4) as u32;
        let uniform = buffer(d, 16, BufferUsages::UNIFORM)?;
        d.write_buffer(uniform, 0, &bytes(&[count, GRAVITY as u32, 0, 0]))?;
        let bound = group(d, kernel.layout, &[(data, 0), (uniform, 0)])?;
        Ok(Self {
            input: data,
            output: data,
            output_bytes: (words * 4) as u64,
            levels: Vec::new(),
            steps: (0..steps)
                .map(|i| Step {
                    pipeline: kernel.pipeline,
                    group: bound,
                    offset: None,
                    groups: count.div_ceil(64),
                    new_pass: i == 0,
                })
                .collect(),
        })
    }

    fn reduce(d: &mut Device, words: usize) -> Result<Self> {
        let kernel = kernel(
            d,
            "reduce",
            &[Binding::ReadOnly, Binding::ReadWrite, Binding::Dynamic],
        )?;
        let mut counts = vec![words];
        while counts[counts.len() - 1] > 1 {
            counts.push(counts[counts.len() - 1].div_ceil(256));
        }
        let buffers = counts
            .iter()
            .map(|c| storage(d, *c))
            .collect::<Result<Vec<_>>>()?;
        let params = Self::params(d, &counts[..counts.len() - 1])?;
        let mut steps = Vec::new();
        for (i, pair) in buffers.windows(2).enumerate() {
            let bound = [(pair[0], 0), (pair[1], 0), (params, 16)];
            steps.push(Step {
                pipeline: kernel.pipeline,
                group: group(d, kernel.layout, &bound)?,
                offset: Some((i * 256) as u32),
                groups: counts[i].div_ceil(256) as u32,
                new_pass: i == 0,
            });
        }
        Ok(Self {
            input: buffers[0],
            output: buffers[buffers.len() - 1],
            output_bytes: 4,
            levels: buffers.iter().copied().zip(counts).collect(),
            steps,
        })
    }

    fn scan(d: &mut Device, words: usize) -> Result<Self> {
        let slots = |second| [Binding::ReadWrite, second, Binding::Dynamic];
        let block = kernel(d, "scanblock", &slots(Binding::ReadWrite))?;
        let add = kernel(d, "scanadd", &slots(Binding::ReadOnly))?;
        let mut counts = vec![words];
        while counts[counts.len() - 1] > 256 {
            counts.push(counts[counts.len() - 1].div_ceil(256));
        }
        let top = counts.len() - 1;
        let buffers = counts
            .iter()
            .map(|c| storage(d, *c))
            .collect::<Result<Vec<_>>>()?;
        let dummy = storage(d, 1)?;
        // Up the tree with `scanblock`, then back down with `scanadd`.
        let mut order: Vec<(bool, usize)> = (0..=top).map(|l| (false, l)).collect();
        order.extend((0..top).rev().map(|l| (true, l)));
        let per_step: Vec<usize> = order.iter().map(|(_, l)| counts[*l]).collect();
        let params = Self::params(d, &per_step)?;
        let mut steps = Vec::new();
        for (i, (adding, level)) in order.iter().enumerate() {
            let sums = if *level < top {
                buffers[level + 1]
            } else {
                dummy
            };
            let kernel = if *adding { add } else { block };
            let bound = [(buffers[*level], 0), (sums, 0), (params, 16)];
            steps.push(Step {
                pipeline: kernel.pipeline,
                group: group(d, kernel.layout, &bound)?,
                offset: Some((i * 256) as u32),
                groups: counts[*level].div_ceil(256) as u32,
                new_pass: true,
            });
        }
        Ok(Self {
            input: buffers[0],
            output: buffers[0],
            output_bytes: (words * 4) as u64,
            levels: Vec::new(),
            steps,
        })
    }

    fn encode(&self, encoder: &mut CommandEncoder) {
        let mut at = 0;
        while at < self.steps.len() {
            let end = self.steps[at + 1..]
                .iter()
                .position(|s| s.new_pass)
                .map_or(self.steps.len(), |p| at + 1 + p);
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            for step in &self.steps[at..end] {
                pass.set_pipeline(step.pipeline);
                match step.offset {
                    Some(offset) => pass.set_bind_group(0, step.group, &[offset]),
                    None => pass.set_bind_group(0, step.group, &[]),
                }
                pass.dispatch_workgroups(step.groups, 1, 1);
            }
            at = end;
        }
    }
}

struct Gpu {
    device: Device,
    timed: bool,
    report: PassTimes,
}

impl Gpu {
    fn new() -> Result<Self> {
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
            .next()
            .ok_or("no adapter")?;
        let info = adapter.info();
        println!(
            "adapter name=\"{}\" vendor={:#06x} type={:?}",
            info.name, info.vendor, info.device_type
        );
        let timestamps = adapter.features().contains(DeviceFeatures::PASS_TIMESTAMPS);
        let features = if timestamps {
            DeviceFeatures::PASS_TIMESTAMPS
        } else {
            DeviceFeatures::empty()
        };
        let mut device =
            adapter.request_device_with_features(&DeviceDescriptor::default(), features)?;
        let timed = timestamps
            && device.enable_pass_timing(&PassTimingDescriptor::default())?
                != TimestampSupport::Unsupported;
        println!("timestamps supported={timed}");
        Ok(Self {
            device,
            timed,
            report: PassTimes::default(),
        })
    }

    /// GPU milliseconds of the delivered reports' passes of `kind`, if all were timed.
    fn gpu_ms(&mut self, kind: PassKind) -> Result<Option<f64>> {
        let mut total = None;
        while self.timed && self.device.poll_pass_times(&mut self.report)? {
            let mut sum = 0.0;
            let mut passes = 0;
            let mut complete = self.report.untimed_passes() == 0;
            for pass in self.report.passes().iter().filter(|p| p.kind == kind) {
                passes += 1;
                match pass.time {
                    PassTime::Measured(time) => sum += time.as_secs_f64() * 1e3,
                    _ => complete = false,
                }
            }
            if complete && passes > 0 {
                total = Some(sum);
            }
        }
        Ok(total)
    }
}

// ---- Measurement ------------------------------------------------------------------------

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn median(mut values: Vec<f64>) -> String {
    values.sort_by(f64::total_cmp);
    values
        .get(values.len() / 2)
        .map_or_else(|| "unsupported".into(), |v| format!("{v:.4}"))
}

fn measure_cpu(samples: usize, largest: usize) -> Result {
    for work in Work::ALL {
        for n in sizes(largest) {
            let mut cpu = Cpu::new(n)?;
            let mut columns = Vec::new();
            for pooled in [false, true] {
                let mut times = Vec::new();
                for i in 0..WARMUPS + samples {
                    let start = Instant::now();
                    cpu.run(work, pooled)?;
                    std::hint::black_box((&cpu.output, &cpu.particles));
                    if i >= WARMUPS {
                        times.push(ms(start));
                    }
                }
                columns.push(median(times));
                // Both CPU forms give the oracle.
                cpu.particles = particles_of(&cpu.input);
                cpu.run(work, pooled)?;
                let got = match work {
                    Work::Reduce => cpu.output[..1].to_vec(),
                    Work::Scan => cpu.output.clone(),
                    Work::Particle(_) => words_of(&cpu.particles),
                };
                assert_eq!(got, cpu.oracle(work), "{} {n}", work.name());
            }
            println!(
                "cost mode=cpu work={} words={n} cpu1={} cpun={}",
                work.name(),
                columns[0],
                columns[1]
            );
        }
    }
    Ok(())
}

fn measure_gpu(samples: usize, largest: usize) -> Result {
    let mut gpu = Gpu::new()?;
    for work in Work::ALL {
        for n in sizes(largest) {
            let cpu = Cpu::new(n)?;
            let oracle = cpu.oracle(work);
            let data = bytes(&cpu.input);
            let job = Job::new(&mut gpu.device, work, n, true)?;
            gpu.device.wait_idle()?;
            gpu.gpu_ms(PassKind::Compute)?;
            let mut columns: [Vec<f64>; 6] = Default::default();
            for i in 0..WARMUPS + samples {
                let d = &mut gpu.device;
                let start = Instant::now();
                d.write_buffer(job.input, 0, &data)?;
                d.flush_uploads()?;
                let upload = ms(start);
                let mark = Instant::now();
                let mut encoder = CommandEncoder::new(None);
                job.encode(&mut encoder);
                let done = d.submit([encoder.finish()])?;
                let submit = ms(mark);
                let mark = Instant::now();
                d.wait(done)?;
                let wait = ms(mark);
                let mark = Instant::now();
                let out = d.read_buffer(job.output, 0, job.output_bytes)?;
                let readback = ms(mark);
                let total = ms(start);
                let what = format!("{} {n} words, iteration {i}", work.name());
                agree(&mut gpu.device, &job, &data, &words(&out), &oracle, &what)?;
                let kernel = gpu.gpu_ms(PassKind::Compute)?;
                if i >= WARMUPS {
                    for (column, value) in columns
                        .iter_mut()
                        .zip([upload, submit, wait, readback, total])
                    {
                        column.push(value);
                    }
                    columns[5].extend(kernel);
                }
            }
            let [upload, submit, wait, readback, total, kernel] = columns.map(median);
            println!(
                "cost mode=gpu work={} words={n} upload={upload} submit={submit} wait={wait} \
                 readback={readback} total={total} gpu={kernel}",
                work.name()
            );
        }
    }
    Ok(())
}

/// The readback must equal the CPU result. A difference fails the run, after saying where,
/// how much, and whether reading the same buffer again gives the same words.
fn agree(
    d: &mut Device,
    job: &Job,
    data: &[u8],
    got: &[u32],
    oracle: &[u32],
    what: &str,
) -> Result {
    if got == oracle {
        return Ok(());
    }
    assert_eq!(got.len(), oracle.len(), "{what}: lengths");
    let bad: Vec<usize> = (0..oracle.len())
        .filter(|i| got[*i] != oracle[*i])
        .collect();
    let bits: u32 = bad
        .iter()
        .map(|i| (got[*i] ^ oracle[*i]).count_ones())
        .sum();
    let again = words(&d.read_buffer(job.output, 0, job.output_bytes)?);
    let (first, last) = (bad[0], bad[bad.len() - 1]);
    let report = format!(
        "{what}: {} words ({bits} bits) differ from the CPU, indices {first}..={last}; \
         first got {:#010x} want {:#010x}; reread equals the first read: {}, equals the CPU: {}",
        bad.len(),
        got[first],
        oracle[first],
        again == got,
        again == oracle
    );
    let level = broken_level(d, job, data)?;
    let repeated = repeat(d, job, data, oracle)?;
    Err(format!("{report}{level}{repeated}").into())
}

/// Where a reduction went wrong: the input buffer, or the first partial sum that is not the
/// sum of the words under it. Empty for the other kernels, which work in place.
fn broken_level(d: &mut Device, job: &Job, data: &[u8]) -> Result<String> {
    let mut below = words(data);
    for (level, (buffer, count)) in job.levels.iter().enumerate() {
        let here = words(&d.read_buffer(*buffer, 0, (*count * 4) as u64)?);
        let want: Vec<u32> = if level == 0 {
            below
        } else {
            below.chunks(256).map(sum).collect()
        };
        if let Some(i) = (0..*count).find(|i| here[*i] != want[*i]) {
            return Ok(format!(
                "; level {level} of {count} words, index {i}: {:#010x} want {:#010x}",
                here[i], want[i]
            ));
        }
        below = here;
    }
    Ok(String::new())
}

/// Runs the job once more from a fresh upload, to tell a lasting fault from a passing one.
fn repeat(d: &mut Device, job: &Job, data: &[u8], oracle: &[u32]) -> Result<String> {
    d.write_buffer(job.input, 0, data)?;
    let mut encoder = CommandEncoder::new(None);
    job.encode(&mut encoder);
    let done = d.submit([encoder.finish()])?;
    d.wait(done)?;
    let out = words(&d.read_buffer(job.output, 0, job.output_bytes)?);
    Ok(format!("; a repeat equals the CPU: {}", out == oracle))
}

/// The draw every frame scenario makes: `DRAWN` triangles of the reviewed particle pair.
struct Draw {
    view: TextureView,
    pipeline: RenderPipeline,
    group: BindGroup,
}

impl Draw {
    fn new(d: &mut Device) -> Result<Self> {
        let layout = layout_of(d, ShaderStages::VERTEX, &[Binding::ReadOnly])?;
        let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[layout],
        })?;
        let vertex = module(d, "particleVS")?;
        let fragment = module(d, "particlePS")?;
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: pipeline_layout,
            vertex: VertexState {
                module: vertex,
                entry_point: None,
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: None,
                targets: &[Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))],
            }),
        })?;
        let target = d.create_texture(&TextureDescriptor {
            size: Extent3d {
                width: TARGET.0,
                height: TARGET.1,
                depth_or_array_layers: 1,
            },
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT,
            ..Default::default()
        })?;
        let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
        let particles = device_side(d, DRAWN * 4)?;
        // Positions spread over clip space, fixed point 16.16.
        let data: Vec<u32> = pseudo(DRAWN * 4)
            .iter()
            .map(|w| ((*w as i32) % 65536) as u32)
            .collect();
        d.write_buffer(particles, 0, &bytes(&data))?;
        let group = group(d, layout, &[(particles, 0)])?;
        Ok(Self {
            view,
            pipeline,
            group,
        })
    }

    fn encode(&self, encoder: &mut CommandEncoder) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                self.view,
                Color::new(0.0, 0.0, 0.0, 1.0),
            ))],
            ..RenderPassDescriptor::default()
        });
        pass.set_pipeline(self.pipeline);
        pass.set_bind_group(0, self.group, &[]);
        pass.draw(0..(DRAWN as u32) * 3, 0..1);
    }
}

#[derive(Clone, Copy)]
enum Frame {
    DrawOnly,
    WithGpu,
    WithCpu,
}

fn measure_frame(samples: usize, largest: usize) -> Result {
    let mut gpu = Gpu::new()?;
    let draw = Draw::new(&mut gpu.device)?;
    for work in [Work::Particle(1), Work::Particle(64)] {
        for n in sizes(largest) {
            let mut cpu = Cpu::new(n)?;
            let job = Job::new(&mut gpu.device, work, n, false)?;
            gpu.device.write_buffer(job.input, 0, &bytes(&cpu.input))?;
            let uploaded = device_side(&mut gpu.device, n)?;
            gpu.device.wait_idle()?;
            gpu.gpu_ms(PassKind::Render)?;
            let mut walls = Vec::new();
            let mut renders = Vec::new();
            let mut host: [Vec<f64>; 3] = Default::default();
            for scenario in [Frame::DrawOnly, Frame::WithGpu, Frame::WithCpu] {
                let (mut wall, mut render) = (Vec::new(), Vec::new());
                for i in 0..WARMUPS + samples {
                    let start = Instant::now();
                    let mut encoder = CommandEncoder::new(None);
                    let mut parts = None;
                    match scenario {
                        Frame::DrawOnly => {}
                        Frame::WithGpu => job.encode(&mut encoder),
                        Frame::WithCpu => {
                            let pooled = n >= POOL_FROM;
                            let mark = Instant::now();
                            cpu.run(work, pooled)?;
                            let run = ms(mark);
                            let mark = Instant::now();
                            cpu.pack(pooled)?;
                            let pack = ms(mark);
                            let mark = Instant::now();
                            gpu.device.write_buffer(uploaded, 0, &cpu.upload)?;
                            parts = Some([run, pack, ms(mark)]);
                        }
                    }
                    draw.encode(&mut encoder);
                    let done = gpu.device.submit([encoder.finish()])?;
                    gpu.device.wait(done)?;
                    let elapsed = ms(start);
                    let pass = gpu.gpu_ms(PassKind::Render)?;
                    if i >= WARMUPS {
                        wall.push(elapsed);
                        render.extend(pass);
                        for (column, value) in host.iter_mut().zip(parts.into_iter().flatten()) {
                            column.push(value);
                        }
                    }
                }
                walls.push(median(wall));
                renders.push(median(render));
            }
            let [run, pack, write] = host.map(median);
            println!(
                "cost mode=frame work={} words={n} draw={} gpu={} cpu={} render_draw={} \
                 render_gpu={} render_cpu={} run={run} pack={pack} write={write}",
                work.name(),
                walls[0],
                walls[1],
                walls[2],
                renders[0],
                renders[1],
                renders[2]
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "measurement: run through tools/compute_cost.py"]
fn measure() -> Result {
    let samples = std::env::var("PRAGMA_COST_SAMPLES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(SAMPLES);
    let all = usize::MAX;
    match std::env::var("PRAGMA_COST_MODE").as_deref() {
        Ok("cpu") => measure_cpu(samples, all),
        Ok("gpu") => measure_gpu(samples, all),
        Ok("frame") => measure_frame(samples, all),
        // `--include-ignored` runs without a mode: every path once, the smaller sizes, so
        // that agreement is checked, also under validation.
        Err(_) => {
            measure_cpu(1, CHECKED_UP_TO)?;
            measure_gpu(1, CHECKED_UP_TO)?;
            measure_frame(1, CHECKED_UP_TO)
        }
        Ok(other) => Err(format!("unknown PRAGMA_COST_MODE {other}").into()),
    }
}
