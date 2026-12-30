//! Submission (roadmap M5, DECISIONS #23): validating and executing on a null device a command
//! buffer of 1000 draws (pipeline compatibility, vertex ranges, attachments, usage scopes) or
//! 1000 buffer copies (usages, alignment, ranges), and a frame of `begin_frame` → submit →
//! `end_frame` with 1000 draws, and a pass that uses up to 20,000 buffers or textures. The null backend runs no shaders and its copies are a few
//! bytes, so this is `pragma_rhi`'s own submission-time validation. Against the `HashMap`
//! reference.
//!
//! `cargo bench -p pragma_rhi --bench submission` (report: `target/criterion/report/index.html`).
#![allow(
    missing_docs,
    clippy::expect_used,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

mod common;

use std::hint::black_box;

use common::{DrawScene, N, draw_scene, null_device, reference, wide_pass};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use pragma_rhi::{
    BufferDescriptor, BufferUsages, Color, CommandBuffer, CommandEncoder, PassTimes,
    PassTimingDescriptor, RenderPassColorAttachment, RenderPassDescriptor,
};

/// A render pass of `n` draws.
fn drawn(scene: &DrawScene, n: usize) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(Some("draws"));
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("draws"),
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                scene.view,
                Color::new(0.0, 0.0, 0.0, 1.0),
            ))],
            depth_stencil_attachment: None,
        });
        pass.set_pipeline(scene.pipeline);
        pass.set_vertex_buffer(0, scene.vertices, 0, None);
        for i in 0..n as u32 {
            let first = (i % 64) * 3;
            pass.draw(first..first + 3, 0..1);
        }
    }
    encoder.finish()
}

fn submission(c: &mut Criterion) {
    // Opt in explicitly so the ordinary bench gate needs no GPU.
    #[cfg(feature = "native")]
    if std::env::var_os("PRAGMA_RHI_BENCH_NATIVE").is_some() {
        return native_transfer(c);
    }
    let mut group = c.benchmark_group("submission");
    reference(&mut group);
    let mut device = null_device();
    let scene = draw_scene(&mut device, 192);
    let draws = |n: usize| drawn(&scene, n);

    group.bench_with_input(BenchmarkId::new("submit_draws", N), &N, |b, &n| {
        b.iter_batched(
            || draws(n),
            |buffer| black_box(device.submit([buffer]).expect("submitted")),
            BatchSize::SmallInput,
        );
    });

    let copy = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
    let src = device
        .create_buffer(&BufferDescriptor {
            label: Some("src"),
            size: 1024,
            usage: copy,
        })
        .expect("a buffer");
    let dst = device
        .create_buffer(&BufferDescriptor {
            label: Some("dst"),
            size: 1024,
            usage: copy,
        })
        .expect("a buffer");
    group.bench_with_input(BenchmarkId::new("submit_copies", N), &N, |b, &n| {
        b.iter_batched(
            || {
                let mut encoder = CommandEncoder::new(Some("copies"));
                for i in 0..n as u64 {
                    encoder.copy_buffer_to_buffer(src, (i % 64) * 16, dst, ((i + 7) % 64) * 16, 16);
                }
                encoder.finish()
            },
            |buffer| black_box(device.submit([buffer]).expect("submitted")),
            BatchSize::SmallInput,
        );
    });

    group.bench_with_input(BenchmarkId::new("frame_draws", N), &N, |b, &n| {
        b.iter_batched(
            || draws(n),
            |buffer| {
                device.begin_frame().expect("a frame");
                black_box(device.submit([buffer]).expect("submitted"));
                device.end_frame().expect("ended");
            },
            BatchSize::SmallInput,
        );
    });

    // The same frame with timing on, and one of a pass without draws (#121).
    for n in [0, N] {
        let mut device = null_device();
        let scene = draw_scene(&mut device, 192);
        device
            .enable_pass_timing(&PassTimingDescriptor::default())
            .expect("timing");
        let mut report = PassTimes::default();
        group.throughput(Throughput::Elements(n.max(1) as u64));
        group.bench_with_input(BenchmarkId::new("frame_timed", n), &n, |b, &n| {
            b.iter_batched(
                || drawn(&scene, n),
                |buffer| {
                    device.begin_frame().expect("a frame");
                    black_box(device.submit([buffer]).expect("submitted"));
                    device.end_frame().expect("ended");
                    assert!(device.poll_pass_times(&mut report).expect("a report"));
                },
                BatchSize::SmallInput,
            );
        });
    }

    // Resources of one usage scope: a pass over a small, a large and an enormous scene (#118).
    for (name, textures) in [("scope_buffers", false), ("scope_textures", true)] {
        for count in [8, 100, 2_000, 20_000] {
            let mut device = null_device();
            let pass = [wide_pass(&mut device, count, textures)];
            group.throughput(Throughput::Elements(count as u64));
            group.bench_with_input(BenchmarkId::new(name, count), &count, |b, _| {
                b.iter(|| black_box(device.submit_ref(&pass).expect("submitted")));
            });
        }
    }
    group.finish();
}

#[cfg(feature = "native")]
fn native_transfer(c: &mut Criterion) {
    use pragma_rhi::{Instance, InstanceDescriptor, Provider};
    let instance =
        Instance::try_new(&InstanceDescriptor::default(), Provider::Native).expect("native loader");
    let adapter = instance
        .try_adapters()
        .expect("enumerate")
        .into_iter()
        .next()
        .expect("native adapter");
    eprintln!(
        "benchmark provider: {:?}, {:?}",
        instance.provider(),
        adapter.info()
    );
    let mut device = adapter
        .request_device(&Default::default())
        .expect("timeline device");
    let desc = BufferDescriptor {
        label: None,
        size: 65536,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    };
    let src = device.create_buffer(&desc).expect("source");
    let dst = device.create_buffer(&desc).expect("destination");
    let mut encoder = CommandEncoder::new(None);
    encoder.copy_buffer_to_buffer(src, 0, dst, 0, desc.size);
    let commands = [encoder.finish()];
    c.bench_function("native/copy_wait_64KiB", |b| {
        b.iter(|| {
            let index = device.submit_ref(&commands).expect("submit");
            device.wait(index).expect("retire");
        })
    });
}

criterion_group!(benches, submission);
criterion_main!(benches);
