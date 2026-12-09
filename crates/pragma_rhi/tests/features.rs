//! Optional device features and compressed texture formats (1.1.0, DECISIONS #32): requesting
//! features, validation against the device's features, block-wise copies, uploads and readback
//! on the null backend and on every GPU adapter with BC support.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use pragma_rhi::{
    Adapter, AstcBlock, AstcChannel, Backends, BufferDescriptor, BufferUsages, ColorTargetState,
    CommandEncoder, Device, DeviceDescriptor, Extent3d, Features, FragmentState, Instance,
    InstanceDescriptor, MultisampleState, Origin3d, PipelineLayoutDescriptor, PrimitiveState,
    RenderPipelineDescriptor, ResourceKind, RhiError, ShaderModuleDescriptor, ShaderSource,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureDescriptor,
    TextureFormat, TextureUsages, VertexState,
};

fn null_adapter() -> Adapter {
    Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0)
}

fn null_device(features: Features) -> Device {
    null_adapter()
        .request_device_with_features(&DeviceDescriptor::default(), features)
        .expect("a null device")
}

/// A device with BC compression on every Vulkan / D3D12 adapter that supports it.
fn gpu_bc_devices() -> Vec<(String, Device)> {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN | Backends::DX12,
        ..InstanceDescriptor::default()
    });
    instance
        .adapters()
        .into_iter()
        .filter_map(|adapter| {
            let name = format!("{:?} {}", adapter.info().backend, adapter.info().name);
            if !adapter
                .features()
                .contains(Features::TEXTURE_COMPRESSION_BC)
            {
                eprintln!("skipping {name}: no BC compression");
                return None;
            }
            adapter
                .request_device_with_features(
                    &DeviceDescriptor::default(),
                    Features::TEXTURE_COMPRESSION_BC,
                )
                .map_err(|err| eprintln!("skipping {name}: {err}"))
                .ok()
                .map(|device| (name, device))
        })
        .collect()
}

const fn extent(width: u32, height: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

fn texture_desc(
    format: TextureFormat,
    (width, height): (u32, u32),
    mip_level_count: u32,
) -> TextureDescriptor<'static> {
    TextureDescriptor {
        label: Some("compressed"),
        size: extent(width, height),
        mip_level_count,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    }
}

fn invalid_reason(result: Result<Texture, RhiError>) -> &'static str {
    match result {
        Err(RhiError::InvalidDescriptor {
            resource: ResourceKind::Texture,
            reason,
            ..
        }) => reason,
        other => panic!("expected an invalid texture descriptor, got {other:?}"),
    }
}

fn command_reason(result: Result<(), RhiError>) -> String {
    match result {
        Err(RhiError::InvalidCommand { reason, .. }) => reason,
        other => panic!("expected an invalid command, got {other:?}"),
    }
}

/// `count` distinct bytes.
fn pattern(count: usize, seed: u8) -> Vec<u8> {
    (0..count)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Requesting features

#[test]
fn devices_have_exactly_the_requested_features() {
    let adapter = null_adapter();
    assert_eq!(adapter.features(), Features::all());
    let plain = adapter
        .request_device(&DeviceDescriptor::default())
        .expect("a device");
    assert_eq!(plain.features(), Features::empty());
    let wanted = Features::TEXTURE_COMPRESSION_ASTC | Features::INDIRECT_FIRST_INSTANCE;
    let device = adapter
        .request_device_with_features(&DeviceDescriptor::default(), wanted)
        .expect("a device");
    assert_eq!(device.features(), wanted);
}

#[test]
fn timestamps_inside_encoders_or_passes_need_timestamp_queries() {
    let adapter = null_adapter();
    for inside in [
        Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        Features::TIMESTAMP_QUERY_INSIDE_PASSES,
    ] {
        assert!(matches!(
            adapter.request_device_with_features(&DeviceDescriptor::default(), inside),
            Err(RhiError::MissingFeatures {
                what: "timestamps inside encoders or passes",
                missing: Features::TIMESTAMP_QUERY,
                ..
            })
        ));
        assert!(
            adapter
                .request_device_with_features(
                    &DeviceDescriptor::default(),
                    inside | Features::TIMESTAMP_QUERY,
                )
                .is_ok()
        );
    }
}

#[test]
fn gpu_adapters_refuse_features_they_lack() {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN | Backends::DX12,
        ..InstanceDescriptor::default()
    });
    for adapter in instance.adapters() {
        let missing = Features::all().difference(adapter.features());
        if missing.is_empty() {
            continue;
        }
        assert!(matches!(
            adapter.request_device_with_features(&DeviceDescriptor::default(), missing),
            Err(RhiError::MissingFeatures { .. })
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// Compressed textures

#[test]
fn compressed_formats_need_their_feature() {
    let mut plain = null_device(Features::empty());
    assert!(matches!(
        plain.create_texture(&texture_desc(TextureFormat::Bc7RgbaUnorm, (8, 8), 1)),
        Err(RhiError::MissingFeatures {
            what: "a compressed texture format",
            missing: Features::TEXTURE_COMPRESSION_BC,
            ..
        })
    ));
    let astc = TextureFormat::astc(AstcBlock::B6x6, AstcChannel::Unorm);
    assert_eq!(astc, TextureFormat::Astc6x6Unorm);
    assert_eq!(
        astc.astc_parts(),
        Some((AstcBlock::B6x6, AstcChannel::Unorm))
    );
    let mut bc_only = null_device(Features::TEXTURE_COMPRESSION_BC);
    assert!(
        bc_only
            .create_texture(&texture_desc(TextureFormat::Bc7RgbaUnorm, (8, 8), 1))
            .is_ok()
    );
    assert!(matches!(
        bc_only.create_texture(&texture_desc(astc, (12, 12), 1)),
        Err(RhiError::MissingFeatures {
            missing: Features::TEXTURE_COMPRESSION_ASTC,
            ..
        })
    ));
    let mut both =
        null_device(Features::TEXTURE_COMPRESSION_BC | Features::TEXTURE_COMPRESSION_ASTC);
    assert!(
        both.create_texture(&texture_desc(astc, (12, 12), 1))
            .is_ok()
    );
}

#[test]
fn compressed_textures_follow_webgpus_rules() {
    let mut device = null_device(Features::TEXTURE_COMPRESSION_BC);
    let bc1 = TextureFormat::Bc1RgbaUnorm;
    assert!(
        invalid_reason(device.create_texture(&texture_desc(bc1, (6, 8), 1)))
            .contains("multiple of its block dimensions")
    );
    for usage in [
        TextureUsages::RENDER_ATTACHMENT,
        TextureUsages::STORAGE_BINDING,
    ] {
        let desc = TextureDescriptor {
            usage,
            ..texture_desc(bc1, (8, 8), 1)
        };
        assert!(invalid_reason(device.create_texture(&desc)).contains("render attachment"));
    }
    let volume = TextureDescriptor {
        dimension: pragma_rhi::TextureDimension::D3,
        size: Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 4,
        },
        ..texture_desc(bc1, (8, 8), 1)
    };
    assert!(invalid_reason(device.create_texture(&volume)).contains("2D texture"));
    // Mips below the block size are allowed: 8x8 → 4x4 → 2x2 → 1x1, each at least one block.
    let chain = device
        .create_texture(&texture_desc(bc1, (8, 8), 4))
        .expect("a full mip chain");
    // 4 + 1 + 1 + 1 blocks of 8 bytes on the null backend.
    assert_eq!(device.allocated_bytes(), Some(7 * 8));
    device.destroy_texture(chain).expect("destroyed");
}

#[test]
fn compressed_formats_are_not_color_targets() {
    let mut device = null_device(Features::TEXTURE_COMPRESSION_BC);
    let module = device
        .create_shader_module(&ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::Wgsl(
                "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(); }
                 @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(); }",
            ),
        })
        .expect("a module");
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDescriptor::default())
        .expect("a layout");
    let result = device.create_render_pipeline(&RenderPipelineDescriptor {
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
            targets: &[Some(ColorTargetState::from(TextureFormat::Bc7RgbaUnorm))],
        }),
    });
    assert!(matches!(
        result,
        Err(RhiError::InvalidDescriptor {
            reason: "a color target has a compressed format",
            ..
        })
    ));
}

#[test]
fn copies_of_compressed_textures_are_whole_blocks() {
    let mut device = null_device(Features::TEXTURE_COMPRESSION_BC);
    let texture = device
        .create_texture(&texture_desc(TextureFormat::Bc3RgbaUnorm, (8, 8), 3))
        .expect("a texture");
    let buffer = device
        .create_buffer(&BufferDescriptor {
            label: None,
            size: 1024,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        })
        .expect("a buffer");
    let copy = |device: &mut Device, mip: u32, origin: (u32, u32), size: Extent3d| {
        let mut encoder = CommandEncoder::new(Some("copy"));
        encoder.copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            TexelCopyTextureInfo {
                texture,
                mip_level: mip,
                origin: Origin3d {
                    x: origin.0,
                    y: origin.1,
                    z: 0,
                },
            },
            size,
        );
        device.submit([encoder.finish()]).map(drop)
    };
    assert_eq!(copy(&mut device, 0, (4, 4), extent(4, 4)), Ok(()));
    assert!(command_reason(copy(&mut device, 0, (2, 0), extent(4, 4))).contains("4x4 blocks"));
    assert!(command_reason(copy(&mut device, 0, (0, 0), extent(4, 2))).contains("4x4 blocks"));
    // Mip 2 is 2x2 texels; its physical size is one whole 4x4 block.
    assert_eq!(copy(&mut device, 2, (0, 0), extent(4, 4)), Ok(()));
    assert!(command_reason(copy(&mut device, 2, (0, 0), extent(8, 4))).contains("out of"));
}

/// Uploads `blocks` into an 8x8 BC1 texture (2x2 blocks of 8 bytes), copies its top-right
/// block to a second texture and reads both back.
fn bc1_round_trip(device: &mut Device) -> Result<(Vec<u8>, Vec<u8>), RhiError> {
    let format = TextureFormat::Bc1RgbaUnorm;
    let a = device.create_texture(&texture_desc(format, (8, 8), 1))?;
    let b = device.create_texture(&texture_desc(format, (8, 8), 1))?;
    let blocks = pattern(32, 7);
    // Rows of blocks are 16 bytes, given with a 20-byte stride to exercise the repacking.
    let mut strided = Vec::new();
    for row in blocks.chunks(16) {
        strided.extend_from_slice(row);
        strided.extend_from_slice(&[0xee; 4]);
    }
    device.upload_texture(
        TexelCopyTextureInfo::new(a),
        &strided,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(20),
            rows_per_image: None,
        },
        extent(8, 8),
    )?;
    let mut encoder = CommandEncoder::new(Some("copy"));
    encoder.copy_texture_to_texture(
        TexelCopyTextureInfo {
            texture: a,
            mip_level: 0,
            origin: Origin3d { x: 4, y: 0, z: 0 },
        },
        TexelCopyTextureInfo {
            texture: b,
            mip_level: 0,
            origin: Origin3d { x: 0, y: 4, z: 0 },
        },
        extent(4, 4),
    );
    device.submit([encoder.finish()])?;
    let whole = device.read_texture(TexelCopyTextureInfo::new(a), extent(8, 8))?;
    let moved = device.read_texture(
        TexelCopyTextureInfo {
            texture: b,
            mip_level: 0,
            origin: Origin3d { x: 0, y: 4, z: 0 },
        },
        extent(4, 4),
    )?;
    Ok((whole, moved))
}

#[test]
fn compressed_blocks_round_trip_on_null() {
    let mut device = null_device(Features::TEXTURE_COMPRESSION_BC);
    let (whole, moved) = bc1_round_trip(&mut device).expect("the round trip");
    let blocks = pattern(32, 7);
    assert_eq!(whole, blocks);
    assert_eq!(moved, blocks[8..16]);
}

#[test]
fn gpu_adapters_round_trip_compressed_blocks() {
    for (name, mut device) in gpu_bc_devices() {
        let (whole, moved) = bc1_round_trip(&mut device).expect(&name);
        let blocks = pattern(32, 7);
        assert_eq!(whole, blocks, "{name}: the uploaded blocks");
        assert_eq!(moved, blocks[8..16], "{name}: the copied block");
        eprintln!("checked {name}");
    }
}

#[test]
fn uploads_of_partial_blocks_are_rejected() {
    let mut device = null_device(Features::TEXTURE_COMPRESSION_BC);
    let texture = device
        .create_texture(&texture_desc(TextureFormat::Bc1RgbaUnorm, (8, 8), 1))
        .expect("a texture");
    let result = device.upload_texture(
        TexelCopyTextureInfo::new(texture),
        &[0; 64],
        TexelCopyBufferLayout::default(),
        extent(3, 4),
    );
    assert!(command_reason(result).contains("block dimensions"));
}
