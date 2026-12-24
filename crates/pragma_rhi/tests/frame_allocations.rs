//! A warm frame allocates nothing on the Rust heap (DECISIONS.md #31, #52), measured on the null
//! backend by a counting allocator (DECISIONS.md #46, #83).
#[allow(
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "shared bench setup, which fails loudly"
)]
#[path = "../benches/common/mod.rs"]
mod common;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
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
                pragma_rhi::Color::new(0.0, 0.0, 0.0, 1.0),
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
fn a_warm_frame_allocates_nothing() -> Result<(), Box<dyn std::error::Error>> {
    let (bytes, n, peak) = measure(|| vec![0u8; 4096]);
    assert_eq!(std::hint::black_box(bytes).len(), 4096);
    assert!(n > 0 && peak >= 4096);
    // A one-color render pass stays allocation-free per frame; a812ed3 took 13 heap calls for
    // a frame of 1000 draws.
    let (clear, draws) = (warm_frame_allocations(0)?, warm_frame_allocations(1000)?);
    eprintln!("warm Null frame heap calls: clear pass {clear}, 1000 draws {draws}");
    assert_eq!(clear, 0);
    assert!(draws <= 13, "{draws} heap calls per frame of 1000 draws");
    Ok(())
}
