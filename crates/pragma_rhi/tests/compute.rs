//! Component compute on the native translator (V5a, DECISIONS.md #53): reduce, scan and a
//! particle step over 2^8..2^20 words on one device with no renderer, surface, texture or
//! graphics object, against a CPU oracle. Null accepts and validates the same program (it
//! never executes shaders), native executes it. Run the native tests with `--ignored`.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes; the oracle needs wrapping semantics spelled out.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::chunks_exact_to_as_chunks,
    clippy::indexing_slicing
)]
use core::num::NonZeroU64;
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

fn device(provider: Provider) -> Result<Device> {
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
        .ok_or("no adapter")?;
    eprintln!("{provider:?}: {:?}", adapter.info());
    Ok(adapter.request_device(&DeviceDescriptor::default())?)
}

/// A pass that only loads and stores runs (render commands are translated since V5b part B).
fn an_empty_pass_runs(d: &mut Device) -> Result {
    let target = d.create_texture(&TextureDescriptor {
        usage: TextureUsages::RENDER_ATTACHMENT,
        ..Default::default()
    })?;
    let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
    let mut encoder = CommandEncoder::new(None);
    encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment {
            view,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Load,
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    let done = d.submit([encoder.finish()])?;
    d.wait(done)?;
    d.destroy_texture_view(view)?;
    d.destroy_texture(target)?;
    Ok(())
}

#[derive(Clone, Copy)]
enum Slot {
    ReadOnly,
    ReadWrite,
    Uniform,
    Dynamic,
}

struct Kernel {
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
}

fn layout_of(d: &mut Device, slots: &[Slot]) -> Result<BindGroupLayout> {
    let entries: Vec<_> = slots
        .iter()
        .enumerate()
        .map(|(binding, slot)| BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: match slot {
                    Slot::ReadOnly => BufferBindingType::Storage { read_only: true },
                    Slot::ReadWrite => BufferBindingType::Storage { read_only: false },
                    Slot::Uniform | Slot::Dynamic => BufferBindingType::Uniform,
                },
                has_dynamic_offset: matches!(slot, Slot::Dynamic),
                min_binding_size: None,
            },
        })
        .collect();
    Ok(d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?)
}

fn kernel(d: &mut Device, name: &str, slots: &[Slot]) -> Result<Kernel> {
    let words = TrustedModule::named(name).ok_or("unregistered")?.words();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: Some(name),
        source: ShaderSource::SpirV(&words),
    })?;
    let layout = layout_of(d, slots)?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: pipeline_layout,
        module,
        entry_point: Some("main"),
    })?;
    Ok(Kernel { pipeline, layout })
}

struct Kit {
    reduce: Kernel,
    scanblock: Kernel,
    scanadd: Kernel,
    particle: Kernel,
}

impl Kit {
    fn new(d: &mut Device) -> Result<Self> {
        use Slot::{Dynamic, ReadOnly, ReadWrite, Uniform};
        Ok(Self {
            reduce: kernel(d, "reduce", &[ReadOnly, ReadWrite, Dynamic])?,
            scanblock: kernel(d, "scanblock", &[ReadWrite, ReadWrite, Dynamic])?,
            scanadd: kernel(d, "scanadd", &[ReadWrite, ReadOnly, Dynamic])?,
            particle: kernel(d, "particle", &[ReadWrite, Uniform])?,
        })
    }
}

fn storage(d: &mut Device, words: usize) -> Result<Buffer> {
    Ok(d.create_buffer(&BufferDescriptor {
        label: None,
        size: (words.max(1) * 4) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?)
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn pseudo(n: usize, seed: u32) -> Vec<u32> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        })
        .collect()
}

fn range(buffer: Buffer, size: Option<u64>) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: size.and_then(NonZeroU64::new),
    })
}

fn group(d: &mut Device, k: &Kernel, resources: &[BindingResource]) -> Result<BindGroup> {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| BindGroupEntry {
            binding: binding as u32,
            resource: *resource,
        })
        .collect();
    Ok(d.create_bind_group(
        k.layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?)
}

/// A uniform buffer of four-word parameter blocks, 256 bytes apart.
fn params(d: &mut Device, blocks: &[[u32; 4]]) -> Result<Buffer> {
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size: (blocks.len() as u64) * 256 + 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    })?;
    for (i, block) in blocks.iter().enumerate() {
        d.write_buffer(buffer, (i as u64) * 256, &bytes(block))?;
    }
    Ok(buffer)
}

const fn groups(n: usize) -> u32 {
    n.div_ceil(256) as u32
}

/// Wrapping sum of all words, by repeated block reduction on the device.
fn gpu_reduce(d: &mut Device, kit: &Kit, data: &[u32]) -> Result<u32> {
    let mut counts = vec![data.len()];
    while counts.last().is_some_and(|c| *c > 1) {
        counts.push(counts.last().copied().unwrap_or(1).div_ceil(256));
    }
    let buffers: Vec<Buffer> = counts
        .iter()
        .map(|c| storage(d, *c))
        .collect::<Result<_>>()?;
    d.write_buffer(buffers[0], 0, &bytes(data))?;
    let blocks: Vec<[u32; 4]> = counts[..counts.len() - 1]
        .iter()
        .map(|c| [*c as u32, 0, 0, 0])
        .collect();
    let params = params(d, &blocks)?;
    let mut encoder = CommandEncoder::new(Some("reduce"));
    let mut bound = Vec::new();
    for pair in buffers.windows(2) {
        bound.push(group(
            d,
            &kit.reduce,
            &[
                range(pair[0], None),
                range(pair[1], None),
                range(params, Some(16)),
            ],
        )?);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.reduce.pipeline);
        for (i, g) in bound.iter().enumerate() {
            pass.set_bind_group(0, *g, &[(i as u32) * 256]);
            pass.dispatch_workgroups(groups(counts[i]), 1, 1);
        }
    }
    d.submit([encoder.finish()])?;
    let top = *buffers.last().ok_or("no buffers")?;
    let out = words(&d.read_buffer(top, 0, 4)?)[0];
    for g in bound {
        d.destroy_bind_group(g)?;
    }
    for b in buffers {
        d.destroy_buffer(b)?;
    }
    d.destroy_buffer(params)?;
    d.wait_idle()?;
    Ok(out)
}

/// Inclusive wrapping prefix sums by the three-phase block scan on the device.
fn gpu_scan(d: &mut Device, kit: &Kit, data: &[u32]) -> Result<Vec<u32>> {
    let mut counts = vec![data.len()];
    while counts.last().is_some_and(|c| *c > 256) {
        counts.push(counts.last().copied().unwrap_or(1).div_ceil(256));
    }
    let top = counts.len() - 1;
    let buffers: Vec<Buffer> = counts
        .iter()
        .map(|c| storage(d, *c))
        .collect::<Result<_>>()?;
    let dummy = storage(d, 1)?;
    d.write_buffer(buffers[0], 0, &bytes(data))?;
    // Up the tree with scanblock, then back down with scanadd; one parameter block each.
    let mut steps: Vec<(bool, usize)> = (0..=top).map(|l| (false, l)).collect();
    steps.extend((0..top).rev().map(|l| (true, l)));
    let blocks: Vec<[u32; 4]> = steps
        .iter()
        .map(|(_, level)| [counts[*level] as u32, 0, 0, 0])
        .collect();
    let params = params(d, &blocks)?;
    let mut bound = Vec::new();
    for (add, level) in &steps {
        let sums = if *level < top {
            buffers[level + 1]
        } else {
            dummy
        };
        let kernel = if *add { &kit.scanadd } else { &kit.scanblock };
        bound.push(group(
            d,
            kernel,
            &[
                range(buffers[*level], None),
                range(sums, None),
                range(params, Some(16)),
            ],
        )?);
    }
    let mut encoder = CommandEncoder::new(Some("scan"));
    for (i, (add, level)) in steps.iter().enumerate() {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(if *add {
            kit.scanadd.pipeline
        } else {
            kit.scanblock.pipeline
        });
        pass.set_bind_group(0, bound[i], &[(i as u32) * 256]);
        pass.dispatch_workgroups(groups(counts[*level]), 1, 1);
    }
    d.submit([encoder.finish()])?;
    let out = words(&d.read_buffer(buffers[0], 0, (data.len() * 4) as u64)?);
    for g in bound {
        d.destroy_bind_group(g)?;
    }
    for b in buffers {
        d.destroy_buffer(b)?;
    }
    d.destroy_buffer(dummy)?;
    d.destroy_buffer(params)?;
    d.wait_idle()?;
    Ok(out)
}

fn cpu_scan(data: &[u32]) -> Vec<u32> {
    let mut sum = 0u32;
    data.iter()
        .map(|w| {
            sum = sum.wrapping_add(*w);
            sum
        })
        .collect()
}

fn cpu_particles(p: &mut [i32], steps: u32, gravity: i32) {
    for _ in 0..steps {
        for q in p.chunks_exact_mut(4) {
            q[3] = q[3].wrapping_sub(gravity);
            q[0] = q[0].wrapping_add(q[2]);
            q[1] = q[1].wrapping_add(q[3]);
            if q[1] < 0 {
                q[1] = q[1].wrapping_neg();
                q[3] = q[3].wrapping_neg();
            }
        }
    }
}

/// Three particle steps in one pass. With `indirect`, the workgroup count travels from a
/// source buffer through a copy into an indirect buffer in the same submission.
fn gpu_particles(
    d: &mut Device,
    kit: &Kit,
    start: &[i32],
    gravity: i32,
    indirect: bool,
) -> Result<Vec<i32>> {
    let n = start.len() / 4;
    let buffer = storage(d, start.len())?;
    let raw: Vec<u32> = start.iter().map(|v| *v as u32).collect();
    d.write_buffer(buffer, 0, &bytes(&raw))?;
    let uniform = params(d, &[[n as u32, gravity as u32, 0, 0]])?;
    let g = group(
        d,
        &kit.particle,
        &[range(buffer, None), range(uniform, Some(16))],
    )?;
    let groups = (n as u32).div_ceil(64);
    let source = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 12,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let args = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 12,
        usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(source, 0, &bytes(&[groups, 1, 1]))?;
    let mut encoder = CommandEncoder::new(Some("particles"));
    if indirect {
        encoder.copy_buffer_to_buffer(source, 0, args, 0, 12);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, g, &[]);
        for _ in 0..3 {
            if indirect {
                pass.dispatch_workgroups_indirect(args, 0);
            } else {
                pass.dispatch_workgroups(groups, 1, 1);
            }
        }
    }
    d.submit([encoder.finish()])?;
    let out = words(&d.read_buffer(buffer, 0, (start.len() * 4) as u64)?)
        .into_iter()
        .map(|w| w as i32)
        .collect();
    d.destroy_bind_group(g)?;
    for b in [buffer, uniform, source, args] {
        d.destroy_buffer(b)?;
    }
    d.wait_idle()?;
    Ok(out)
}

fn sizes() -> impl Iterator<Item = usize> {
    (8..=20).map(|e| 1usize << e)
}

#[test]
fn null_runs_the_same_program() -> Result {
    let mut d = device(Provider::Null)?;
    let kit = Kit::new(&mut d)?;
    // Null validates and stores transfers but never runs shaders: only the API outcome is
    // compared with native, never the numbers.
    for n in [256usize, 1000, 4096] {
        let data = pseudo(n, 7);
        gpu_reduce(&mut d, &kit, &data)?;
        let scanned = gpu_scan(&mut d, &kit, &data)?;
        assert_eq!(scanned, data);
        let start: Vec<i32> = pseudo(n, 3).iter().map(|w| *w as i32).collect();
        for indirect in [false, true] {
            gpu_particles(&mut d, &kit, &start[..(n / 4) * 4], 9, indirect)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_matches_the_cpu_oracle() -> Result {
    let mut d = device(Provider::Native)?;
    let kit = Kit::new(&mut d)?;
    // Compute-only startup: nothing but buffers, layouts, groups and pipelines exists.
    an_empty_pass_runs(&mut d)?;
    for n in sizes() {
        let data = pseudo(n, n as u32 | 5);
        let sum = data.iter().fold(0u32, |a, w| a.wrapping_add(*w));
        assert_eq!(gpu_reduce(&mut d, &kit, &data)?, sum, "reduce {n}");
        assert_eq!(gpu_scan(&mut d, &kit, &data)?, cpu_scan(&data), "scan {n}");
        let mut start: Vec<i32> = pseudo(n, 11).iter().map(|w| (*w as i32) >> 8).collect();
        start.truncate((start.len() / 4) * 4);
        for indirect in [false, true] {
            let mut expected = start.clone();
            cpu_particles(&mut expected, 3, 5);
            assert_eq!(
                gpu_particles(&mut d, &kit, &start, 5, indirect)?,
                expected,
                "particles {n} indirect={indirect}"
            );
        }
        eprintln!("native = oracle at {n} words");
    }
    // Odd sizes exercise the bounds guards of the last block.
    for n in [257usize, 1000, 65_537, 300_001] {
        let data = pseudo(n, 99);
        assert_eq!(
            gpu_reduce(&mut d, &kit, &data)?,
            data.iter().fold(0u32, |a, w| a.wrapping_add(*w))
        );
        assert_eq!(gpu_scan(&mut d, &kit, &data)?, cpu_scan(&data));
    }
    Ok(())
}

/// Compute-only startup: a device that only ever runs kernels holds no texture, view,
/// sampler, render pipeline or surface, and needs none to give a result.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_compute_only_startup() -> Result {
    let mut d = device(Provider::Native)?;
    let kit = Kit::new(&mut d)?;
    let data = pseudo(4096, 13);
    assert_eq!(
        gpu_scan(&mut d, &kit, &data)?,
        cpu_scan(&data),
        "a kernel ran on the fresh device"
    );
    for kind in [
        ResourceKind::Texture,
        ResourceKind::TextureView,
        ResourceKind::Sampler,
        ResourceKind::RenderPipeline,
    ] {
        assert_eq!(d.live(kind), 0, "{kind:?}");
    }
    Ok(())
}

/// Resources and submissions destroyed while the GPU may still run them: the descriptor
/// pool, the groups and the buffers retire after their last submission.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_destroy_while_pending() -> Result {
    let mut d = device(Provider::Native)?;
    let kit = Kit::new(&mut d)?;
    let n = 1 << 20;
    let start: Vec<u32> = pseudo(n, 5)
        .iter()
        .map(|w| ((*w as i32) >> 8) as u32)
        .collect();
    let buffer = storage(&mut d, n)?;
    d.write_buffer(buffer, 0, &bytes(&start))?;
    let uniform = params(&mut d, &[[(n / 4) as u32, 5, 0, 0]])?;
    let g = group(
        &mut d,
        &kit.particle,
        &[range(buffer, None), range(uniform, Some(16))],
    )?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, g, &[]);
        for _ in 0..64 {
            pass.dispatch_workgroups((n / 4) as u32 / 64, 1, 1);
        }
    }
    let submission = d.submit([encoder.finish()])?;
    d.destroy_bind_group(g)?;
    d.destroy_buffer(uniform)?;
    d.destroy_buffer(buffer)?;
    d.wait(submission)?;
    assert_eq!(d.deferred_destructions(), 0);
    // The handles are stale at once.
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, g, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    assert!(matches!(
        d.submit([encoder.finish()]),
        Err(RhiError::StaleHandle { .. })
    ));
    Ok(())
}

/// Mismatches the facade must reject identically on Null and native.
fn rejects_bindings(provider: Provider) -> Result {
    let mut d = device(provider)?;
    let kit = Kit::new(&mut d)?;
    let ok = storage(&mut d, 256)?;
    let sink = storage(&mut d, 1)?;
    let blocks = params(&mut d, &[[256, 0, 0, 0], [256, 0, 0, 0]])?;
    // A buffer without STORAGE usage where the layout asks for storage.
    let plain = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 1024,
        usage: BufferUsages::COPY_DST,
    })?;
    let entries = |a: Buffer| {
        [
            BindGroupEntry {
                binding: 0,
                resource: range(a, None),
            },
            BindGroupEntry {
                binding: 1,
                resource: range(sink, None),
            },
            BindGroupEntry {
                binding: 2,
                resource: range(blocks, Some(16)),
            },
        ]
    };
    assert!(matches!(
        d.create_bind_group(
            kit.reduce.layout,
            &BindGroupDescriptor {
                label: None,
                entries: &entries(plain)
            }
        ),
        Err(RhiError::InvalidDescriptor { .. })
    ));
    // A missing binding.
    assert!(matches!(
        d.create_bind_group(
            kit.reduce.layout,
            &BindGroupDescriptor {
                label: None,
                entries: &entries(ok)[..2]
            }
        ),
        Err(RhiError::InvalidDescriptor { .. })
    ));
    // A pipeline whose layout disagrees with the module: binding 2 as a storage buffer.
    let words = TrustedModule::named("reduce").ok_or("module")?.words();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    })?;
    let wrong = layout_of(&mut d, &[Slot::ReadOnly, Slot::ReadWrite, Slot::ReadWrite])?;
    let wrong_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[wrong],
    })?;
    assert!(matches!(
        d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: wrong_layout,
            module,
            entry_point: Some("main"),
        }),
        Err(RhiError::ShaderInterface { .. })
    ));
    // Right kinds, but the writable binding declared read-only.
    let read_only = layout_of(&mut d, &[Slot::ReadOnly, Slot::ReadOnly, Slot::Dynamic])?;
    let ro_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[read_only],
    })?;
    assert!(
        d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: ro_layout,
            module,
            entry_point: Some("main"),
        })
        .is_err()
    );
    let group_ok = group(
        &mut d,
        &kit.reduce,
        &[range(ok, None), range(sink, None), range(blocks, Some(16))],
    )?;
    let submit = |d: &mut Device, offsets: &[u32], set: bool, counts: [u32; 3]| {
        let mut encoder = CommandEncoder::new(None);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(kit.reduce.pipeline);
            if set {
                pass.set_bind_group(0, group_ok, offsets);
            }
            pass.dispatch_workgroups(counts[0], counts[1], counts[2]);
        }
        d.submit([encoder.finish()])
    };
    submit(&mut d, &[0], true, [1, 1, 1])?;
    // No bind group, too few or too many dynamic offsets, an offset out of range or off
    // alignment, counts above the device limit.
    for (offsets, set, counts) in [
        (&[][..], false, [1, 1, 1]),
        (&[][..], true, [1, 1, 1]),
        (&[0, 0][..], true, [1, 1, 1]),
        (&[1024][..], true, [1, 1, 1]),
        (&[16][..], true, [1, 1, 1]),
        (&[0][..], true, [u32::MAX, 1, 1]),
    ] {
        let result = submit(&mut d, offsets, set, counts);
        assert!(
            matches!(result, Err(RhiError::InvalidCommand { .. })),
            "{offsets:?} {set} {counts:?}: {result:?}"
        );
    }
    // The group pins its buffers and layout.
    assert!(matches!(
        d.destroy_buffer(ok),
        Err(RhiError::ResourceInUse { .. })
    ));
    assert!(matches!(
        d.destroy_bind_group_layout(kit.reduce.layout),
        Err(RhiError::ResourceInUse { .. })
    ));
    // A storage binding smaller than the module's declared element.
    let tiny = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 8,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    })?;
    let uniform = params(&mut d, &[[1, 0, 0, 0]])?;
    let small = group(
        &mut d,
        &kit.particle,
        &[range(tiny, None), range(uniform, Some(16))],
    )?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, small, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    assert!(matches!(
        d.submit([encoder.finish()]),
        Err(RhiError::InvalidCommand { .. })
    ));
    // Indirect: missing usage, misaligned, out of bounds.
    let no_usage = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::COPY_DST,
    })?;
    let args = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 64,
        usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
    })?;
    for (buffer, offset) in [(no_usage, 0), (args, 2), (args, 56), (args, u64::MAX - 3)] {
        let mut encoder = CommandEncoder::new(None);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(kit.reduce.pipeline);
            pass.set_bind_group(0, group_ok, &[0]);
            pass.dispatch_workgroups_indirect(buffer, offset);
        }
        let result = d.submit([encoder.finish()]);
        assert!(
            matches!(result, Err(RhiError::InvalidCommand { .. })),
            "{offset}: {result:?}"
        );
    }
    // A destroyed group is stale.
    d.destroy_bind_group(group_ok)?;
    assert!(matches!(
        submit(&mut d, &[0], true, [1, 1, 1]),
        Err(RhiError::StaleHandle { .. })
    ));
    Ok(())
}

#[test]
fn null_rejects_binding_mismatches() -> Result {
    rejects_bindings(Provider::Null)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_rejects_binding_mismatches() -> Result {
    rejects_bindings(Provider::Native)
}

/// Only the reviewed registry binaries are native shader modules.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_admits_only_registered_modules() -> Result {
    let mut d = device(Provider::Native)?;
    let wgsl = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}"),
    });
    assert!(matches!(wgsl, Err(RhiError::UntrustedShader)));
    let mut words = TrustedModule::named("particle").ok_or("module")?.words();
    let last = words.len() - 1;
    words[last] ^= 1;
    let changed = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    });
    assert!(matches!(
        changed,
        Err(RhiError::UntrustedShader | RhiError::Shader { .. })
    ));
    // The same module on Null is only parsed: any valid shader is a module there.
    let mut null = device(Provider::Null)?;
    null.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}"),
    })?;
    Ok(())
}

/// Whether an indirect particle dispatch with these counts moved any particle. The counts
/// come from the host or, with `from_kernel`, from the `reduce` kernel's block sums.
fn indirect_moves(d: &mut Device, kit: &Kit, counts: [u32; 3], from_kernel: bool) -> Result<bool> {
    let start: Vec<u32> = (0..64).flat_map(|_| [0u32, 100, 1, 0]).collect();
    let particles = storage(d, start.len())?;
    d.write_buffer(particles, 0, &bytes(&start))?;
    let uniform = params(d, &[[64, 0, 0, 0]])?;
    let args = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 12,
        usage: BufferUsages::STORAGE
            | BufferUsages::INDIRECT
            | BufferUsages::COPY_DST
            | BufferUsages::COPY_SRC,
    })?;
    let g = group(
        d,
        &kit.particle,
        &[range(particles, None), range(uniform, Some(16))],
    )?;
    let mut encoder = CommandEncoder::new(None);
    let mut keep = Vec::new();
    if from_kernel {
        // Three blocks of 256 words whose sums are the three counts.
        let mut input = vec![0u32; 768];
        for (block, count) in counts.iter().enumerate() {
            input[block * 256] = *count;
        }
        let source = storage(d, 768)?;
        d.write_buffer(source, 0, &bytes(&input))?;
        let block = params(d, &[[768, 0, 0, 0]])?;
        let reduce = group(
            d,
            &kit.reduce,
            &[
                range(source, None),
                range(args, None),
                range(block, Some(16)),
            ],
        )?;
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.reduce.pipeline);
        pass.set_bind_group(0, reduce, &[0]);
        pass.dispatch_workgroups(3, 1, 1);
        drop(pass);
        keep.push((reduce, [source, block]));
    } else {
        d.write_buffer(args, 0, &bytes(&counts))?;
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, g, &[]);
        pass.dispatch_workgroups_indirect(args, 0);
    }
    d.submit([encoder.finish()])?;
    let out = words(&d.read_buffer(particles, 0, 16)?);
    let moved = out != [0, 100, 1, 0];
    d.destroy_bind_group(g)?;
    for (reduce, buffers) in keep {
        d.destroy_bind_group(reduce)?;
        for b in buffers {
            d.destroy_buffer(b)?;
        }
    }
    for b in [particles, uniform, args] {
        d.destroy_buffer(b)?;
    }
    d.wait_idle()?;
    Ok(moved)
}

/// Indirect counts above the limit dispatch nothing: out-of-range arguments from the host
/// and from a kernel never reach the driver (DECISIONS.md #53).
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_clamps_indirect_counts() -> Result {
    let mut d = device(Provider::Native)?;
    let kit = Kit::new(&mut d)?;
    for from_kernel in [false, true] {
        for (counts, runs) in [
            ([1, 1, 1], true),
            ([65535, 1, 1], true),
            ([0, 1, 1], false),
            ([65536, 1, 1], false),
            ([1, 65536, 1], false),
            ([1, 1, 65536], false),
            ([u32::MAX, 1, 1], false),
            ([1, u32::MAX, 1], false),
            ([1, 1, u32::MAX], false),
            ([u32::MAX; 3], false),
        ] {
            assert_eq!(
                indirect_moves(&mut d, &kit, counts, from_kernel)?,
                runs,
                "{counts:?} from_kernel={from_kernel}"
            );
        }
    }
    Ok(())
}

/// Each indirect dispatch of one submission owns its scratch slot: a skipped one and a valid
/// one in the same pass give exactly one particle step, in either order, at 256 per submission.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_indirect_slots() -> Result {
    let mut d = device(Provider::Native)?;
    let kit = Kit::new(&mut d)?;
    let start: Vec<i32> = (0..64).flat_map(|_| [0, 100, 1, 0]).collect();
    let mut expected = start.clone();
    cpu_particles(&mut expected, 1, 0);
    for order in [[true, false], [false, true]] {
        let raw: Vec<u32> = start.iter().map(|v| *v as u32).collect();
        let particles = storage(&mut d, raw.len())?;
        d.write_buffer(particles, 0, &bytes(&raw))?;
        let uniform = params(&mut d, &[[64, 0, 0, 0]])?;
        let g = group(
            &mut d,
            &kit.particle,
            &[range(particles, None), range(uniform, Some(16))],
        )?;
        let mut args = Vec::new();
        for good in order {
            let buffer = d.create_buffer(&BufferDescriptor {
                label: None,
                size: 12,
                usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            })?;
            let counts = if good { [1, 1, 1] } else { [u32::MAX, 1, 1] };
            d.write_buffer(buffer, 0, &bytes(&counts))?;
            args.push(buffer);
        }
        let mut encoder = CommandEncoder::new(None);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(kit.particle.pipeline);
            pass.set_bind_group(0, g, &[]);
            for buffer in &args {
                pass.dispatch_workgroups_indirect(*buffer, 0);
            }
        }
        d.submit([encoder.finish()])?;
        let out: Vec<i32> = words(&d.read_buffer(particles, 0, raw.len() as u64 * 4)?)
            .into_iter()
            .map(|w| w as i32)
            .collect();
        assert_eq!(out, expected, "{order:?}");
    }
    // 256 indirect dispatches fit one submission, 257 are refused on every provider.
    for provider in [Provider::Native, Provider::Null] {
        let mut d = device(provider)?;
        let kit = Kit::new(&mut d)?;
        let particles = storage(&mut d, 256)?;
        let uniform = params(&mut d, &[[64, 0, 0, 0]])?;
        let g = group(
            &mut d,
            &kit.particle,
            &[range(particles, None), range(uniform, Some(16))],
        )?;
        let args = d.create_buffer(&BufferDescriptor {
            label: None,
            size: 12,
            usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        })?;
        for (count, fits) in [(256, true), (257, false)] {
            let mut encoder = CommandEncoder::new(None);
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
                pass.set_pipeline(kit.particle.pipeline);
                pass.set_bind_group(0, g, &[]);
                for _ in 0..count {
                    pass.dispatch_workgroups_indirect(args, 0);
                }
            }
            let result = d.submit([encoder.finish()]);
            assert_eq!(result.is_ok(), fits, "{provider:?} {count}");
            if !fits {
                assert!(matches!(result, Err(RhiError::InvalidCommand { .. })));
            }
        }
    }
    Ok(())
}

/// A buffer that is the indirect argument of a dispatch cannot also be bound writable in
/// it: the facade's usage scope rejects the conflict on every provider.
fn rejects_indirect_alias(provider: Provider) -> Result {
    let mut d = device(provider)?;
    let kit = Kit::new(&mut d)?;
    let both = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 1024,
        usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
    })?;
    let uniform = params(&mut d, &[[64, 0, 0, 0]])?;
    let g = group(
        &mut d,
        &kit.particle,
        &[range(both, None), range(uniform, Some(16))],
    )?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kit.particle.pipeline);
        pass.set_bind_group(0, g, &[]);
        pass.dispatch_workgroups_indirect(both, 0);
    }
    let result = d.submit([encoder.finish()]);
    assert!(
        matches!(result, Err(RhiError::InvalidCommand { .. })),
        "{result:?}"
    );
    Ok(())
}

#[test]
fn null_rejects_an_indirect_buffer_bound_writable() -> Result {
    rejects_indirect_alias(Provider::Null)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_rejects_an_indirect_buffer_bound_writable() -> Result {
    rejects_indirect_alias(Provider::Native)
}
