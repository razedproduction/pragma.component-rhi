//! Matched, serialized 64x64 draws. Run alone with --ignored --nocapture; see
//! `tools/golden_cost.py` for the full protocol (DECISIONS.md #46, #47).
//!
//! `PRAGMA_COST_PROVIDER` selects what one process runs: `both` (default) replays wgpu and
//! native in lockstep and compares every readback byte; `wgpu` or `native` runs one provider
//! alone so the process memory it prints belongs to that provider. Every run prints one
//! `cost` line per adapter, scene and provider with medians over 31 timed rounds after one
//! warm-up, and a `process` line at the end. `PRAGMA_COST_TIMING=off` leaves wgpu pass timing
//! disabled to measure its overhead; the phase and GPU columns are then zero.
//!
//! Columns (nanoseconds unless named bytes):
//! - `submit`: wgpu `Device::submit_ref` as the caller sees it. Facade validation and
//!   translation, wgpu recording, timestamp resolve encoding, error scopes and queue
//!   submission. Native has no counterpart: its command buffer is recorded once at prepare.
//! - `validate`, `record`, `queue`: wgpu phases from `PassTimes::cpu`. `queue` is
//!   `wgpu::Queue::submit` alone (wgpu-core tracking and barriers, then `vkQueueSubmit`).
//! - native `queue`: `vkQueueSubmit` of the resident command buffer alone.
//! - `gpu_pass`: timestamps written at the beginning and end of the render pass on both
//!   providers. native `gpu_all` also covers the layout transitions and the image copy.
//! - `allocs`, `peak`: Rust heap calls and peak live bytes per round (submission, wait,
//!   readback and report delivery). Driver heaps are outside this counter.
//! - `device`, `reserved`, `scene_device`: wgpu allocator bytes for the whole device, its
//!   reserved blocks and the growth across preparing and running this scene; native bytes of
//!   Vulkan memory held by the scene's private device.
#![cfg(all(feature = "native", feature = "wgpu"))]

#[allow(
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "shared bench setup, which fails loudly"
)]
#[path = "../benches/common/mod.rs"]
mod common;
#[allow(dead_code)]
#[path = "../examples/rhi_golden/main.rs"]
mod golden;
use pragma_rhi::{
    Backends, BlendState, Color, DeviceDescriptor, DeviceFeatures, Instance, InstanceDescriptor,
    PassTime, PassTimes, PassTimingDescriptor, TexelCopyTextureInfo, TextureFormat,
};
use pragma_rhi_vk::{Loader, graphics::Scene, load_golden};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::{Duration, Instant},
};

struct Meter;
#[global_allocator]
static METER: Meter = Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: transparent System forwarding. No allocation, locks or unwinding in counters.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: pass the caller's valid nonempty layout through unchanged.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            CALLS.fetch_add(1, Relaxed);
            let before = LIVE.fetch_add(l.size(), Relaxed);
            PEAK.fetch_max(before.saturating_add(l.size()), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: same allocator, exact original pointer and layout, released once.
        unsafe { System.dealloc(p, l) }
    }
}
fn measure<T>(op: impl FnOnce() -> T) -> (T, usize, usize) {
    let base = LIVE.load(Relaxed);
    PEAK.store(base, Relaxed);
    CALLS.store(0, Relaxed);
    let value = op();
    (
        value,
        CALLS.load(Relaxed),
        PEAK.load(Relaxed).saturating_sub(base),
    )
}

/// Heap calls per warm Null frame (`begin_frame`, `submit_ref`, `end_frame`) of one render
/// pass with one color attachment and `draws` draws.
fn warm_frame_allocations(draws: u32) -> Result<usize, pragma_rhi::RhiError> {
    use pragma_rhi::{CommandEncoder, RenderPassColorAttachment, RenderPassDescriptor};
    let mut device = common::null_device();
    let scene = common::draw_scene(&mut device, 192);
    let mut encoder = CommandEncoder::new(Some("frame"));
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("frame"),
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                scene.view,
                Color::new(0.0, 0.0, 0.0, 1.0),
            ))],
            depth_stencil_attachment: None,
        });
        if draws > 0 {
            pass.set_pipeline(scene.pipeline);
            pass.set_vertex_buffer(0, scene.vertices, 0, None);
        }
        // The scene's 192 vertices form 64 triangles; cycle through them.
        for first in (0..192u32).step_by(3).cycle().take(draws as usize) {
            pass.draw(first..first.saturating_add(3), 0..1);
        }
    }
    let buffers = [encoder.finish()];
    let mut frame = || -> Result<(), pragma_rhi::RhiError> {
        device.begin_frame()?;
        device.submit_ref(&buffers)?;
        device.end_frame()
    };
    for _ in 0..8 {
        frame()?;
    }
    let (result, calls, _) = measure(|| (0..64).try_for_each(|_| frame()));
    result?;
    Ok(calls / 64)
}

/// One test: another test thread releasing memory or allocating during a window would
/// disturb the global meter.
#[test]
fn meter_tracks_live_bytes_and_process_memory_is_measured() -> Result<(), Box<dyn std::error::Error>>
{
    let (bytes, n, peak) = measure(|| vec![0u8; 4096]);
    assert_eq!(std::hint::black_box(bytes).len(), 4096);
    assert!(n > 0 && peak >= 4096);
    let memory = process_memory().ok_or("process memory unavailable")?;
    assert!(memory.peak_resident >= memory.resident && memory.resident > 0);
    // A one-color render pass stays allocation-free per frame (DECISIONS.md #31, #52);
    // a812ed3 took 13 heap calls for a frame of 1000 draws.
    let (clear, draws) = (warm_frame_allocations(0)?, warm_frame_allocations(1000)?);
    eprintln!("warm Null frame heap calls: clear pass {clear}, 1000 draws {draws}");
    assert_eq!(clear, 0);
    assert!(draws <= 13, "{draws} heap calls per frame of 1000 draws");
    Ok(())
}

/// Process memory read from outside the Rust heap without unsafe code: PowerShell's view of
/// this process on Windows (`PeakWorkingSet64`, and `PeakPagedMemorySize64`, the peak commit
/// charge), or `/proc/self/status` on Linux, which has no private peak.
#[derive(Debug, Clone, Copy)]
struct ProcessMemory {
    resident: u64,
    peak_resident: u64,
    private: u64,
    peak_private: Option<u64>,
}

#[cfg(windows)]
fn process_memory() -> Option<ProcessMemory> {
    let script = format!(
        "$p = Get-Process -Id {}; \"$($p.WorkingSet64) $($p.PeakWorkingSet64) $($p.PrivateMemorySize64) $($p.PeakPagedMemorySize64)\"",
        std::process::id()
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &script])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let mut values = text.split_whitespace().map(str::parse::<u64>);
    Some(ProcessMemory {
        resident: values.next()?.ok()?,
        peak_resident: values.next()?.ok()?,
        private: values.next()?.ok()?,
        peak_private: Some(values.next()?.ok()?),
    })
}

#[cfg(not(windows))]
fn process_memory() -> Option<ProcessMemory> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|rest| {
                rest.trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
            .map(|kib| kib.saturating_mul(1024))
    };
    Some(ProcessMemory {
        resident: field("VmRSS:")?,
        peak_resident: field("VmHWM:")?,
        private: field("RssAnon:")?,
        peak_private: None,
    })
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn median(mut values: Vec<u128>) -> u128 {
    values.sort_unstable();
    values.get(values.len() / 2).copied().unwrap_or_default()
}

fn ns(duration: Option<Duration>) -> u128 {
    duration.map_or(0, |d| d.as_nanos())
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Both,
    Wgpu,
    Native,
}

type Data = &'static [([f32; 6], [[u8; 4]; 3])];
type Case = (Scene, Data, Option<BlendState>, f64, TextureFormat);
fn cases() -> [Case; 3] {
    [
        (
            Scene::Triangles,
            golden::triangles_data(),
            None,
            0.1,
            TextureFormat::Rgba8Unorm,
        ),
        (
            Scene::Blend,
            golden::blend_data(),
            Some(BlendState::ALPHA_BLENDING),
            0.,
            TextureFormat::Rgba8Unorm,
        ),
        (
            Scene::Srgb,
            golden::srgb_data(),
            None,
            0.5,
            TextureFormat::Rgba8UnormSrgb,
        ),
    ]
}

const ROUNDS: usize = 32;

/// One wgpu round: submit, wait, read back and find the submission's timing report.
type WgpuRound = (
    Duration,
    Vec<u8>,
    pragma_rhi::SubmitCpuTime,
    Option<PassTime>,
);

fn wgpu_round(
    device: &mut pragma_rhi::Device,
    texture: pragma_rhi::Texture,
    commands: &pragma_rhi::CommandBuffer,
    report: &mut PassTimes,
    timed: bool,
) -> Result<WgpuRound, pragma_rhi::RhiError> {
    let t = Instant::now();
    let index = device.submit_ref(std::slice::from_ref(commands))?;
    let submit = t.elapsed();
    device.wait(index)?;
    let bytes = device.read_texture(TexelCopyTextureInfo::new(texture), golden::extent(64, 64))?;
    if !timed {
        return Ok((submit, bytes, pragma_rhi::SubmitCpuTime::default(), None));
    }
    // The readback is a later submission with a report of its own.
    for _ in 0..1000 {
        let mut found = None;
        while device.poll_pass_times(report)? {
            if report.submission() == Some(index) {
                found = Some((report.cpu(), report.passes().first().map(|p| p.time)));
            }
        }
        if let Some((cpu, time)) = found {
            return Ok((submit, bytes, cpu, time));
        }
        device.wait_idle()?;
    }
    Err(pragma_rhi::RhiError::DeviceLost)
}

#[test]
#[ignore = "requires both Vulkan providers and packaged Slang"]
fn matched() -> Result<(), Box<dyn std::error::Error>> {
    let mode = match std::env::var("PRAGMA_COST_PROVIDER").as_deref() {
        Ok("wgpu") => Mode::Wgpu,
        Ok("native") => Mode::Native,
        Ok("both") | Err(_) => Mode::Both,
        Ok(other) => return Err(format!("unknown provider {other}").into()),
    };
    let timed = std::env::var("PRAGMA_COST_TIMING").as_deref() != Ok("off");
    let start = process_memory().ok_or("process memory unavailable")?;
    let shaders = if mode == Mode::Wgpu {
        None
    } else {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/slang")
            .canonicalize()?;
        Some(load_golden(&root, &root.join("golden-cache"))?.0)
    };
    let natives = if mode == Mode::Wgpu {
        Vec::new()
    } else {
        Loader::load()?.try_adapters()?
    };
    let instance = (mode != Mode::Native).then(|| {
        Instance::new(&InstanceDescriptor {
            backends: Backends::VULKAN,
            ..Default::default()
        })
    });
    let names: Vec<String> = match &instance {
        Some(instance) => instance
            .adapters()
            .iter()
            .map(|a| a.info().name.clone())
            .collect(),
        None => natives.iter().map(|a| a.name()).collect(),
    };
    let mut ran = false;
    for name in names {
        let vk = match mode {
            Mode::Wgpu => None,
            _ => Some(
                natives
                    .iter()
                    .find(|a| a.name() == name)
                    .ok_or("adapter mismatch")?,
            ),
        };
        let mut device = match &instance {
            Some(instance) => {
                let adapter = instance
                    .adapters()
                    .into_iter()
                    .find(|a| a.info().name == name)
                    .ok_or("adapter vanished")?;
                let features = adapter.features() & DeviceFeatures::PASS_TIMESTAMPS;
                let mut device =
                    adapter.request_device_with_features(&DeviceDescriptor::default(), features)?;
                if timed {
                    let support = device.enable_pass_timing(&PassTimingDescriptor::new(1, 4))?;
                    println!("{name} wgpu timestamps={support:?}");
                }
                Some(device)
            }
            None => None,
        };
        for (scene, data, blend, clear, format) in cases() {
            let mut native = match (vk, &shaders) {
                (Some(vk), Some(shaders)) => {
                    Some(vk.prepare_golden(shaders, scene, &golden::colored(data))?)
                }
                _ => None,
            };
            let before = device
                .as_ref()
                .and_then(|d| d.memory_report())
                .map_or(0, |m| m.allocated);
            let wgpu = match device.as_mut() {
                Some(device) => Some(golden::prepare_colored(
                    device,
                    format,
                    blend,
                    Color::new(clear, clear, clear, 1.),
                    data,
                )?),
                None => None,
            };
            let mut w_rows: Vec<[u128; 8]> = Vec::with_capacity(ROUNDS);
            let mut n_rows: Vec<[u128; 5]> = Vec::with_capacity(ROUNDS);
            let (mut w_hash, mut n_hash, mut n_allocated) = (None, None, 0);
            let mut report = PassTimes::default();
            for round in 0..ROUNDS {
                let mut w_bytes = None;
                if let (Some(device), Some((texture, commands))) = (device.as_mut(), wgpu.as_ref())
                {
                    let (result, calls, peak) =
                        measure(|| wgpu_round(device, *texture, commands, &mut report, timed));
                    let (submit, bytes, cpu, time) = result?;
                    let gpu = match time {
                        Some(PassTime::Measured(time)) => time.as_nanos(),
                        _ => 0,
                    };
                    if round > 0 {
                        w_rows.push([
                            submit.as_nanos(),
                            cpu.validate.as_nanos(),
                            ns(cpu.record),
                            ns(cpu.queue),
                            gpu,
                            calls as u128,
                            peak as u128,
                            u128::from(matches!(time, Some(PassTime::Measured(_)))),
                        ]);
                    }
                    w_hash = Some(fnv(&bytes));
                    w_bytes = Some(bytes);
                }
                if let Some(native) = native.as_mut() {
                    let (output, calls, peak) = measure(|| native.render());
                    let output = output?;
                    if let Some(bytes) = &w_bytes {
                        assert_eq!(bytes, &output.bytes, "{name} {scene:?} round {round}");
                    }
                    if round > 0 {
                        n_rows.push([
                            output.submit.as_nanos(),
                            output.pass_ns.unwrap_or_default() as u128,
                            output.gpu_ns.unwrap_or_default() as u128,
                            calls as u128,
                            peak as u128,
                        ]);
                    }
                    n_hash = Some(fnv(&output.bytes));
                    n_allocated = output.allocated;
                }
            }
            if let (Some(device), Some(hash)) = (device.as_ref(), w_hash) {
                let column =
                    |i: usize| median(w_rows.iter().filter_map(|r| r.get(i).copied()).collect());
                let memory = device.memory_report().ok_or("no wgpu allocator report")?;
                println!(
                    "cost adapter={name:?} scene={scene:?} provider=wgpu hash={hash:016x} submit={} validate={} record={} queue={} gpu_pass={} timed={} allocs={} peak={} device={} reserved={} scene_device={}",
                    column(0),
                    column(1),
                    column(2),
                    column(3),
                    column(4),
                    column(7) != 0,
                    column(5),
                    column(6),
                    memory.allocated,
                    memory.reserved,
                    memory.allocated.saturating_sub(before),
                );
            }
            if let Some(hash) = n_hash {
                let column =
                    |i: usize| median(n_rows.iter().filter_map(|r| r.get(i).copied()).collect());
                println!(
                    "cost adapter={name:?} scene={scene:?} provider=native hash={hash:016x} queue={} gpu_pass={} gpu_all={} allocs={} peak={} scene_device={n_allocated}",
                    column(0),
                    column(1),
                    column(2),
                    column(3),
                    column(4),
                );
            }
            ran = true;
        }
    }
    assert!(ran);
    let end = process_memory().ok_or("process memory unavailable")?;
    println!(
        "process provider={} start_resident={} start_private={} peak_resident={} peak_private={} end_resident={} end_private={}",
        match mode {
            Mode::Both => "both",
            Mode::Wgpu => "wgpu",
            Mode::Native => "native",
        },
        start.resident,
        start.private,
        end.peak_resident,
        end.peak_private
            .map_or_else(|| "n/a".to_owned(), |v| v.to_string()),
        end.resident,
        end.private,
    );
    Ok(())
}
