//! What a device says about itself: its memory (DECISIONS.md #88), and what it does with each
//! format (#91). Null and native run the same
//! programs; the native ones are ignored by default and print what they found, for a person at
//! the machine:
//!
//! cargo test -p pragma_rhi --test capabilities -- --include-ignored --nocapture --test-threads=1
#![forbid(unsafe_code)]
#[path = "common/wgsl.rs"]
mod wgsl;

use pragma_rhi::*;
use std::error::Error;
use std::num::NonZeroU64;
use std::time::Instant;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

fn adapter(provider: Provider) -> Result<Adapter> {
    let desc = InstanceDescriptor::default();
    let mut adapters = Instance::try_new(&desc, provider)?.try_adapters()?;
    if adapters.is_empty() {
        return Err("no adapter".into());
    }
    let adapter = adapters.remove(0);
    eprintln!("{provider:?}: {:?}", adapter.info());
    Ok(adapter)
}

fn memory(provider: Provider) -> Result {
    const MIB: u64 = 1 << 20;
    let adapter = adapter(provider)?;
    let has = adapter.memory();
    assert!(has.largest_heap > 0 && has.largest_heap <= has.device_local);
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    let before = device.memory_budget()?;
    eprintln!(
        "memory: heap={} MiB of {} MiB device local, budget={} MiB, used={} MiB, \
         available={} MiB, measured={}, limit={} MiB, host limit={} MiB",
        before.heap / MIB,
        has.device_local / MIB,
        before.budget / MIB,
        before.used / MIB,
        before.available() / MIB,
        before.measured,
        before.limit / MIB,
        before.host_limit / MIB
    );
    assert_eq!(before.heap, has.largest_heap);
    assert!(before.budget > 0);
    assert!(before.available() <= before.budget);

    // 16 MiB, which is above every granularity a driver allocates in.
    let texture = device.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 2048,
            height: 2048,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    })?;
    let with = device.memory_budget()?;
    eprintln!(
        "with 16 MiB more: used={} MiB, allocated={} MiB",
        with.used / MIB,
        with.allocated / MIB
    );
    assert!(with.allocated >= before.allocated.saturating_add(16 * MIB));
    if provider == Provider::Null {
        assert_eq!(with.used, with.allocated);
        assert_eq!(
            before.available().checked_sub(with.available()),
            Some(16 * MIB)
        );
    }
    device.destroy_texture(texture)?;
    device.poll()?;
    assert_eq!(device.memory_budget()?.allocated, before.allocated);

    const QUESTIONS: u32 = 1000;
    let start = Instant::now();
    for _ in 0..QUESTIONS {
        std::hint::black_box(device.memory_budget()?);
    }
    let each = start.elapsed().checked_div(QUESTIONS).unwrap_or_default();
    eprintln!("a question costs {each:?}");

    // A buffer above 256 MiB, bound as far as a binding reaches, where there is room for it.
    let limits = adapter.limits();
    let most = limits.max_buffer_size;
    let large = 320 * MIB;
    if most >= large && before.available() >= large + 64 * MIB {
        let mut device = adapter.request_device(&DeviceDescriptor {
            required_limits: *limits,
            ..DeviceDescriptor::default()
        })?;
        let buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: large,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        device.write_buffer(buffer, large - 4, &[1, 2, 3, 4])?;
        assert_eq!(
            device.read_buffer(buffer, large - 8, 8)?,
            [0, 0, 0, 0, 1, 2, 3, 4]
        );
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            }],
        })?;
        device.create_bind_group(
            layout,
            &BindGroupDescriptor {
                label: None,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer,
                        offset: 0,
                        size: NonZeroU64::new(large.min(limits.max_storage_buffer_binding_size)),
                    }),
                }],
            },
        )?;
        eprintln!("a buffer of {} MiB works", large / MIB);
    } else {
        eprintln!(
            "no buffer of {} MiB: the largest here is {most}",
            large / MIB
        );
    }

    device.simulate_device_loss();
    assert_eq!(device.memory_budget(), Err(RhiError::DeviceLost));
    Ok(())
}

#[test]
fn memory_null() -> Result {
    memory(Provider::Null)
}

#[test]
#[ignore = "Vulkan hardware"]
fn memory_native() -> Result {
    memory(Provider::Native)
}

/// A program's limit: what is over it is an error with the limit in it, memory of the host is
/// apart, and what was destroyed comes back once the GPU is done with it.
fn limited(provider: Provider) -> Result {
    const LIMIT: u64 = 24 << 20;
    let adapter = match provider {
        // Two submissions stay in flight, as on a GPU that is two frames behind.
        Provider::Null => Instance::new(&InstanceDescriptor {
            null: NullConfig {
                latency: 2,
                ..NullConfig::default()
            },
            ..InstanceDescriptor::null()
        })
        .adapters()
        .remove(0),
        _ => adapter(provider)?,
    };
    let default = adapter.request_device(&DeviceDescriptor::default())?;
    let default = default.memory_budget()?;
    assert!(default.limit > LIMIT && default.limit <= default.heap);
    // A higher limit than the card's own changes nothing.
    let same = adapter.with_memory_limit(u64::MAX);
    let same = same.request_device(&DeviceDescriptor::default())?;
    assert_eq!(same.memory_budget()?.limit, default.limit);

    let mut device = adapter
        .with_memory_limit(LIMIT)
        .request_device(&DeviceDescriptor::default())?;
    assert_eq!(device.memory_budget()?.limit, LIMIT);
    // 16 MiB: one fits and two do not.
    let texture = TextureDescriptor {
        size: Extent3d {
            width: 2048,
            height: 2048,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    };
    let over = |made: std::result::Result<_, RhiError>| {
        assert!(
            matches!(made, Err(RhiError::OutOfMemory { bytes, limit: Some(LIMIT), .. })
                if bytes >= 16 << 20),
            "{made:?}"
        );
    };
    let mut held = device.create_texture(&texture)?;
    over(device.create_texture(&texture).map(|_| ()));
    let buffer = BufferDescriptor {
        label: None,
        size: 16 << 20,
        usage: BufferUsages::STORAGE,
    };
    // Not in memory of the host instead.
    over(device.create_buffer(&buffer).map(|_| ()));
    let now = device.memory_budget()?;
    assert_eq!(now.available(), now.available().min(LIMIT - (16 << 20)));
    if now.host_limit != now.limit {
        // Memory of the host is apart: four times what the limit leaves.
        let mut mapped = Vec::new();
        for _ in 0..2 {
            mapped.push(device.create_buffer(&BufferDescriptor {
                usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                ..buffer
            })?);
        }
        let with = device.memory_budget()?;
        assert_eq!(with.allocated, now.allocated);
        assert!(with.host_allocated >= now.host_allocated.saturating_add(32 << 20));
        for one in mapped {
            device.destroy_buffer(one)?;
        }
    }

    // Another of the same size again and again, each used by a submission of its own. A wait for
    // the last use is always enough, and never more than one is held after it.
    let texel = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4,
        usage: BufferUsages::COPY_SRC,
    })?;
    let touch = |encoder: &mut CommandEncoder, texture| {
        encoder.copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer: texel,
                layout: TexelCopyBufferLayout::default(),
            },
            TexelCopyTextureInfo::new(texture),
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    };
    let mut waits = 0_u32;
    for _ in 0..6 {
        let mut encoder = CommandEncoder::new(None);
        touch(&mut encoder, held);
        let used = device.submit([encoder.finish()])?;
        device.destroy_texture(held)?;
        held = match device.create_texture(&texture) {
            Err(RhiError::OutOfMemory { limit, .. }) => {
                assert_eq!(limit, Some(LIMIT));
                waits = waits.saturating_add(1);
                device.wait(used)?;
                device.create_texture(&texture)?
            }
            made => made?,
        };
        assert_eq!(device.deferred_destructions(), 0);
    }
    eprintln!("{waits} of 6 textures waited for the one before");
    if provider == Provider::Null {
        assert_eq!(waits, 6);
    }
    // Once the GPU is done, nobody has to poll: the creation looks by itself.
    let mut encoder = CommandEncoder::new(None);
    touch(&mut encoder, held);
    let used = device.submit([encoder.finish()])?;
    device.destroy_texture(held)?;
    if provider == Provider::Null {
        // Two more submissions, and the null GPU is done with the first.
        device.submit([])?;
        device.submit([])?;
        assert!(!device.is_complete(used));
        device.create_texture(&texture)?;
    }
    Ok(())
}

#[test]
fn a_program_sets_a_lower_limit_null() -> Result {
    limited(Provider::Null)
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_program_sets_a_lower_limit_native() -> Result {
    limited(Provider::Native)
}

/// What small resources cost that have an allocation each: the numbers by which to decide
/// whether to put them into shared blocks. It asserts little and prints a line for each kind.
#[test]
#[ignore = "Vulkan hardware"]
fn the_cost_of_small_resources_native() -> Result {
    const COUNT: u32 = 256;
    let mut device = adapter(Provider::Native)?.request_device(&DeviceDescriptor::default())?;
    let texture = |side| TextureDescriptor {
        size: Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    };
    let buffer = |size| BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    };
    type Make = Box<dyn Fn(&mut Device) -> std::result::Result<(), RhiError>>;
    let of_buffer = |size| -> Make { Box::new(move |d| d.create_buffer(&buffer(size)).map(drop)) };
    let of_texture =
        |side| -> Make { Box::new(move |d| d.create_texture(&texture(side)).map(drop)) };
    for (name, asked, make) in [
        ("buffer of 256 B", 256, of_buffer(256)),
        ("buffer of 64 KiB", 64 << 10, of_buffer(64 << 10)),
        ("texture of 4x4", 64, of_texture(4)),
        ("texture of 256x256", 256 << 10, of_texture(256)),
    ] {
        device.wait_idle()?;
        let before = device.memory_report().ok_or("no report")?;
        let start = Instant::now();
        for _ in 0..COUNT {
            make(&mut device)?;
        }
        let each = start.elapsed().checked_div(COUNT).unwrap_or_default();
        let after = device.memory_report().ok_or("no report")?;
        let bytes = after.allocated.saturating_sub(before.allocated);
        assert!(bytes >= u64::saturating_mul(asked, COUNT.into()));
        eprintln!(
            "small: {name}: {} B allocated for {asked} B, made in {each:?}",
            bytes.checked_div(u64::from(COUNT)).unwrap_or(0)
        );
    }
    Ok(())
}

#[test]
fn a_small_null_adapter_says_so_before_an_allocation_fails() -> Result {
    let instance = Instance::new(&InstanceDescriptor {
        null: NullConfig {
            memory_budget: 1000,
            ..NullConfig::default()
        },
        ..InstanceDescriptor::null()
    });
    let mut device = instance
        .adapters()
        .remove(0)
        .request_device(&DeviceDescriptor::default())?;
    let buffer = |size| BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::STORAGE,
    };
    device.create_buffer(&buffer(600))?;
    let room = device.memory_budget()?.available();
    assert_eq!(room, 400);
    assert!(device.create_buffer(&buffer(room + 1)).is_err());
    device.create_buffer(&buffer(room))?;
    assert_eq!(device.memory_budget()?.available(), 0);
    Ok(())
}

const FORMATS: [TextureFormat; 45] = {
    use TextureFormat as F;
    [
        F::R8Unorm,
        F::R8Snorm,
        F::R8Uint,
        F::R8Sint,
        F::Rg8Unorm,
        F::Rg8Snorm,
        F::Rg8Uint,
        F::Rg8Sint,
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Bgra8UnormSrgb,
        F::R16Uint,
        F::R16Sint,
        F::R16Float,
        F::Rg16Uint,
        F::Rg16Sint,
        F::Rg16Float,
        F::Rgba16Float,
        F::R32Uint,
        F::R32Sint,
        F::R32Float,
        F::Rg32Uint,
        F::Rg32Sint,
        F::Rg32Float,
        F::Rgba32Float,
        F::Depth32Float,
        F::Depth24Plus,
        F::Depth24PlusStencil8,
        F::Bc1RgbaUnorm,
        F::Bc1RgbaUnormSrgb,
        F::Bc2RgbaUnorm,
        F::Bc2RgbaUnormSrgb,
        F::Bc3RgbaUnorm,
        F::Bc3RgbaUnormSrgb,
        F::Bc4RUnorm,
        F::Bc4RSnorm,
        F::Bc5RgUnorm,
        F::Bc5RgSnorm,
        F::Bc6hRgbUfloat,
        F::Bc6hRgbFloat,
        F::Bc7RgbaUnorm,
        F::Bc7RgbaUnormSrgb,
        F::Astc4x4Unorm,
        F::Astc4x4UnormSrgb,
    ]
};

const SIDE: u32 = 8;

fn texture(
    format: TextureFormat,
    sample_count: u32,
    usage: TextureUsages,
) -> TextureDescriptor<'static> {
    TextureDescriptor {
        size: Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
        sample_count,
        format,
        usage,
        ..TextureDescriptor::default()
    }
}

/// Every feature of the adapter, so that the compressed formats are answered for.
fn open(provider: Provider) -> Result<Device> {
    let adapter = adapter(provider)?;
    let desc = DeviceDescriptor::default();
    Ok(adapter.request_device_with_features(&desc, adapter.features())?)
}

/// The type of `format` as a shader reads it.
fn sample_type(format: TextureFormat, filterable: bool) -> TextureSampleType {
    let name = format!("{format:?}");
    if format.has_depth() {
        TextureSampleType::Depth
    } else if name.ends_with("Uint") {
        TextureSampleType::Uint
    } else if name.ends_with("Sint") {
        TextureSampleType::Sint
    } else {
        TextureSampleType::Float { filterable }
    }
}

/// Binds a view of the format as `sample_type`.
fn binds(d: &mut Device, view: TextureView, sample_type: TextureSampleType) -> Result<bool> {
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
        }],
    })?;
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::TextureView(view),
            }],
        },
    );
    Ok(group.is_ok())
}

/// Prints the table, and holds each answer against what the device then does.
fn formats(provider: Provider) -> Result {
    let mut d = open(provider)?;
    let d = &mut d;
    let shader = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&wgsl::spirv(
            "@vertex fn vs() -> @builtin(position) vec4f { return vec4f(); }
             @fragment fn fs() -> @location(0) vec4f { return vec4f(); }",
        )),
    })?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    let single = [
        (TextureUsages::COPY_SRC, "copy-src"),
        (TextureUsages::COPY_DST, "copy-dst"),
        (TextureUsages::TEXTURE_BINDING, "sampled"),
        (TextureUsages::STORAGE_BINDING, "storage"),
        (TextureUsages::RENDER_ATTACHMENT, "attachment"),
    ];
    eprintln!("format table:");
    for format in FORMATS {
        let can = d.format_capabilities(format)?;
        let mut line = String::new();
        for (usage, name) in single {
            let on = can.usages.contains(usage);
            line.push_str(&format!("{:<11}", if on { name } else { "-" }));
            let created = d.create_texture(&texture(format, 1, usage)).is_ok();
            // The native backend creates these, but its shaders cannot name the format.
            let unnamed = provider == Provider::Native
                && (format, usage) == (TextureFormat::Rg32Float, TextureUsages::STORAGE_BINDING);
            assert_eq!(created, on || unnamed, "{format:?} {name}");
        }
        eprintln!(
            "{:<20} {line} {:<7} {:<6} samples {:?}",
            format!("{format:?}"),
            if can.filterable { "filter" } else { "-" },
            if can.blendable { "blend" } else { "-" },
            can.sample_counts
        );
        assert_eq!(can.usages.is_empty(), can.sample_counts.is_empty());
        if can.usages.is_empty() {
            continue;
        }
        let all = d.create_texture(&texture(format, 1, can.usages))?;
        let four = texture(format, 4, TextureUsages::RENDER_ATTACHMENT);
        assert_eq!(
            d.create_texture(&four).is_ok(),
            can.sample_counts.contains(&4),
            "{format:?} with four samples"
        );
        if !format.has_stencil() {
            let view = d.create_texture_view(all, &TextureViewDescriptor::default())?;
            assert!(binds(d, view, sample_type(format, false))?, "{format:?}");
            let filtered = TextureSampleType::Float { filterable: true };
            assert_eq!(
                binds(d, view, filtered)?,
                can.filterable,
                "{format:?} filtered"
            );
        }
        // The shader writes floats, so this asks nothing of the integer formats.
        let target = ColorTargetState {
            blend: Some(BlendState::ALPHA_BLENDING),
            ..ColorTargetState::from(format)
        };
        let blends = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module: shader,
                entry_point: None,
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: shader,
                entry_point: None,
                targets: &[Some(target)],
            }),
        });
        assert_eq!(blends.is_ok(), can.blendable, "{format:?} blended");
    }
    // A device that was made without a feature says so of its formats.
    let adapter = adapter(provider)?;
    let plain = adapter.request_device(&DeviceDescriptor::default())?;
    let bc = plain.format_capabilities(TextureFormat::Bc1RgbaUnorm)?;
    assert!(bc.usages.is_empty() && !bc.filterable && bc.sample_counts.is_empty());
    d.simulate_device_loss();
    let lost = d.format_capabilities(TextureFormat::R8Unorm);
    assert_eq!(lost, Err(RhiError::DeviceLost));
    Ok(())
}

#[test]
fn formats_null() -> Result {
    formats(Provider::Null)
}

#[test]
#[ignore = "Vulkan hardware"]
fn formats_native() -> Result {
    formats(Provider::Native)
}

fn first_texel(d: &mut Device, buffer: Buffer, format: TextureFormat) -> Result<Vec<u8>> {
    let mut bytes = d.read_buffer(buffer, 0, 16)?;
    bytes.truncate(format.block_size() as usize);
    Ok(bytes)
}

/// The bytes of the first texel after a pass that clears to `color`.
fn cleared(d: &mut Device, format: TextureFormat, color: Color) -> Result<Vec<u8>> {
    let target = d.create_texture(&texture(
        format,
        1,
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
    ))?;
    let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 256 * u64::from(SIDE),
        usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    })?;
    let mut e = CommandEncoder::new(None);
    e.begin_render_pass(&RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(RenderPassColorAttachment::clear(view, color))],
        depth_stencil_attachment: None,
    })
    .end();
    e.copy_texture_to_buffer(
        TexelCopyTextureInfo::new(target),
        TexelCopyBufferInfo {
            buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        },
    );
    d.submit([e.finish()])?;
    first_texel(d, buffer, format)
}

/// Every new color format cleared to values inside and outside its range.
fn clears(provider: Provider) -> Result {
    use TextureFormat as F;
    let mut d = open(provider)?;
    let d = &mut d;
    let two = |a: &[u8], b: &[u8]| [a, b].concat();
    let color = Color::new(300.75, -70_000.25, 0.0, 0.0);
    for (format, expected) in [
        (F::R8Uint, vec![255]),
        (F::R8Sint, vec![127]),
        (F::Rg8Uint, vec![255, 0]),
        (F::Rg8Sint, vec![127, 0x80]),
        (F::R16Uint, 300_u16.to_le_bytes().to_vec()),
        (F::R16Sint, 300_i16.to_le_bytes().to_vec()),
        (F::Rg16Uint, two(&300_u16.to_le_bytes(), &[0, 0])),
        (
            F::Rg16Sint,
            two(&300_i16.to_le_bytes(), &i16::MIN.to_le_bytes()),
        ),
        (F::R32Sint, 300_i32.to_le_bytes().to_vec()),
        (F::Rg32Uint, two(&300_u32.to_le_bytes(), &[0; 4])),
        (
            F::Rg32Sint,
            two(&300_i32.to_le_bytes(), &(-70_000_i32).to_le_bytes()),
        ),
    ] {
        assert_eq!(cleared(d, format, color)?, expected, "{format:?}");
    }
    let color = Color::new(0.5, -2.0, 0.0, 0.0);
    assert_eq!(cleared(d, F::Rg16Float, color)?, [0, 0x38, 0, 0xc0]);
    Ok(())
}

#[test]
fn clears_null() -> Result {
    clears(Provider::Null)
}

#[test]
#[ignore = "Vulkan hardware"]
fn clears_native() -> Result {
    clears(Provider::Native)
}

/// A shader reads each new format, and what it writes into a target of the format it reads
/// comes back.
#[test]
#[ignore = "Vulkan hardware"]
fn shaders_read_and_write_the_formats_native() -> Result {
    use TextureFormat as F;
    let mut d = open(Provider::Native)?;
    let d = &mut d;
    // One texel in bytes, with a negative number where the format has one.
    for (format, texel) in [
        (F::R8Snorm, vec![0x81]),
        (F::Rg8Snorm, vec![0x81, 64]),
        (F::R8Uint, vec![200]),
        (F::R8Sint, vec![200]),
        (F::Rg8Uint, vec![200, 3]),
        (F::Rg8Sint, vec![200, 3]),
        (F::R16Uint, vec![1, 200]),
        (F::R16Sint, vec![1, 200]),
        (F::Rg16Uint, vec![1, 200, 3, 4]),
        (F::Rg16Sint, vec![1, 200, 3, 4]),
        (F::Rg16Float, vec![0, 0x38, 0, 0xc0]),
        (F::R32Sint, vec![1, 2, 3, 200]),
        (F::Rg32Uint, vec![1, 2, 3, 200, 5, 6, 7, 8]),
        (F::Rg32Sint, vec![1, 2, 3, 200, 5, 6, 7, 8]),
    ] {
        let kind = sample_type(format, false);
        let (scalar, signed_norm) = match kind {
            TextureSampleType::Uint => ("u32", false),
            TextureSampleType::Sint => ("i32", false),
            _ => ("f32", !format.supports_render_attachment()),
        };
        // The signed normalized formats are no targets; a float target takes what was read.
        let target = if signed_norm { F::Rg32Float } else { format };
        let source = format!(
            "@group(0) @binding(0) var t: texture_2d<{scalar}>;
             @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {{
                 return vec4f(f32(i % 2u) * 4.0 - 1.0, f32(i / 2u) * 4.0 - 1.0, 0.0, 1.0);
             }}
             @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4<{scalar}> {{
                 return textureLoad(t, vec2i(at.xy), 0);
             }}"
        );
        let module = d.create_shader_module(&ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::SpirV(&wgsl::spirv(&source)),
        })?;
        let from = d.create_texture(&texture(
            format,
            1,
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        ))?;
        let size = Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        };
        let texels = texel.repeat((SIDE * SIDE) as usize);
        d.upload_texture(
            TexelCopyTextureInfo::new(from),
            &texels,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIDE * format.block_size()),
                rows_per_image: None,
            },
            size,
        )?;
        let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: kind,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            }],
        })?;
        let view = d.create_texture_view(from, &TextureViewDescriptor::default())?;
        let group = d.create_bind_group(
            layout,
            &BindGroupDescriptor {
                label: None,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(view),
                }],
            },
        )?;
        let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[layout],
        })?;
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module,
                entry_point: None,
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module,
                entry_point: None,
                targets: &[Some(target.into())],
            }),
        })?;
        let to = d.create_texture(&texture(
            target,
            1,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ))?;
        let view = d.create_texture_view(to, &TextureViewDescriptor::default())?;
        let buffer = d.create_buffer(&BufferDescriptor {
            label: None,
            size: 256 * u64::from(SIDE),
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::BLACK))],
                depth_stencil_attachment: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo::new(to),
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            size,
        );
        d.submit([e.finish()])?;
        let read = first_texel(d, buffer, target)?;
        if signed_norm {
            let read: Vec<f32> = read
                .as_chunks()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect();
            let green = if format == F::Rg8Snorm {
                64.0 / 127.0
            } else {
                0.0
            };
            assert!(
                (read[0] + 1.0).abs() < 1.0e-6 && (read[1] - green).abs() < 1.0e-6,
                "{format:?}: {read:?}"
            );
        } else {
            assert_eq!(read, texel, "{format:?}");
        }
    }
    Ok(())
}
