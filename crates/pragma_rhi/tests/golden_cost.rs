//! Matched, serialized 64x64 draws. Run alone with --ignored --nocapture.
//! Rust allocator traffic includes the returned bytes and excludes driver heaps.
#![cfg(all(feature = "native", feature = "wgpu"))]

#[allow(dead_code)]
#[path = "../examples/rhi_golden/main.rs"]
mod golden;
use pragma_rhi::{
    Backends, BlendState, Color, Instance, InstanceDescriptor, TexelCopyTextureInfo, TextureFormat,
};
use pragma_rhi_vk::{Loader, graphics::Scene, load_golden};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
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

#[test]
fn meter_tracks_live_bytes() {
    let (bytes, n, peak) = measure(|| vec![0u8; 4096]);
    assert_eq!(std::hint::black_box(bytes).len(), 4096);
    assert!(n > 0 && peak >= 4096);
}

#[test]
#[ignore = "requires both Vulkan providers and packaged Slang"]
fn matched() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/slang")
        .canonicalize()?;
    let (shaders, _) = load_golden(&root, &root.join("golden-cache"))?;
    let adapters = Loader::load()?.try_adapters()?;
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    });
    let mut ran = false;
    for adapter in instance.adapters() {
        let info = adapter.info();
        let vk = adapters
            .iter()
            .find(|a| a.name() == info.name)
            .ok_or("adapter mismatch")?;
        let mut device = adapter.request_device(&Default::default())?;
        for (scene, data, blend, clear, format) in [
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
        ] {
            let mut native = vk.prepare_golden(&shaders, scene, &golden::colored(data))?;
            let (texture, commands) = golden::prepare_colored(
                &mut device,
                format,
                blend,
                Color::new(clear, clear, clear, 1.),
                data,
            )?;
            let mut records = Vec::with_capacity(31);
            for round in 0..=31 {
                let (reference, w_calls, w_peak) =
                    measure(|| -> Result<_, pragma_rhi::RhiError> {
                        let t = Instant::now();
                        let index = device.submit_ref(std::slice::from_ref(&commands))?;
                        let cpu = t.elapsed();
                        device.wait(index)?;
                        let bytes = device.read_texture(
                            TexelCopyTextureInfo::new(texture),
                            golden::extent(64, 64),
                        )?;
                        Ok((cpu, bytes))
                    });
                let (cpu, bytes) = reference?;
                let (output, n_calls, n_peak) = measure(|| native.render());
                let output = output?;
                assert_eq!(bytes, output.bytes);
                if round > 0 {
                    records.push([
                        cpu.as_nanos(),
                        output.submit.as_nanos(),
                        output.gpu_ns.unwrap_or_default() as u128,
                        w_calls as u128,
                        n_calls as u128,
                        w_peak as u128,
                        n_peak as u128,
                    ]);
                }
                if round == 31 {
                    println!(
                        "{} {scene:?} native timestamps={} Vulkan bytes={}",
                        info.name,
                        output.gpu_ns.is_some(),
                        output.allocated
                    );
                }
            }
            let medians: [u128; 7] = std::array::from_fn(|i| {
                let mut values: Vec<_> = records
                    .iter()
                    .filter_map(|row| row.get(i).copied())
                    .collect();
                values.sort_unstable();
                values.get(15).copied().unwrap_or_default()
            });
            println!(
                "median wgpu/native submit ns, native GPU ns if supported, wgpu/native allocations and peak bytes: {medians:?}"
            );
            ran = true;
        }
    }
    assert!(ran);
    Ok(())
}
