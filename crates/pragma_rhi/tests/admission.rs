//! Application shaders on the native provider (DECISIONS.md #64): what is refused and by
//! which rule, the operations SPIR-V leaves undefined, and shaders reduced from the renderer
//! drawn on native and on wgpu. The programs that need a device are ignored by default.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const FORWARD: &[u8] = include_bytes!("shaders/forward.spv");
const OUTLINE: &[u8] = include_bytes!("shaders/outline.spv");
const MASK: &[u8] = include_bytes!("shaders/mask.spv");
const EDGE: &[u8] = include_bytes!("shaders/edge.spv");
const QUAD_VS: &[u8] = include_bytes!("../../pragma_rhi_vk/shaders/quadVS.spv");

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

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn le(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn spirv(d: &mut Device, words: &[u32]) -> std::result::Result<ShaderModule, RhiError> {
    d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })
}

fn module(d: &mut Device, bytes: &[u8]) -> Result<ShaderModule> {
    Ok(spirv(d, &words(bytes))?)
}

fn buffer(d: &mut Device, usage: BufferUsages, data: &[u8]) -> Result<Buffer> {
    let id = d.create_buffer(&BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    })?;
    d.write_buffer(id, 0, data)?;
    Ok(id)
}

const fn storage(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

const UNIFORM: BindingType = BindingType::Buffer {
    ty: BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};

const fn texture(sample_type: TextureSampleType) -> BindingType {
    BindingType::Texture {
        sample_type,
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    }
}

const fn whole(buffer: Buffer) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: None,
    })
}

/// A layout and a group over it with the bindings numbered from zero.
fn group(
    d: &mut Device,
    visibility: ShaderStages,
    list: &[(BindingType, BindingResource)],
) -> Result<(BindGroupLayout, BindGroup)> {
    let entries: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(binding, (ty, _))| BindGroupLayoutEntry {
            binding: binding as u32,
            visibility,
            ty: *ty,
        })
        .collect();
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?;
    let entries: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(binding, (_, resource))| BindGroupEntry {
            binding: binding as u32,
            resource: *resource,
        })
        .collect();
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?;
    Ok((layout, group))
}

fn compute(
    d: &mut Device,
    module: ShaderModule,
    entry: &str,
    layout: BindGroupLayout,
) -> Result<ComputePipeline> {
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    Ok(d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: Some(entry),
    })?)
}

fn dispatch(
    d: &mut Device,
    pipeline: ComputePipeline,
    group: BindGroup,
    size: [u32; 3],
) -> std::result::Result<(), RhiError> {
    let mut e = CommandEncoder::new(None);
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size[0], size[1], size[2]);
    }
    d.submit([e.finish()]).map(|_| ())
}

fn rule(result: std::result::Result<ShaderModule, RhiError>) -> String {
    match result {
        Ok(_) => "accepted".into(),
        Err(RhiError::ShaderRejected { rule, .. }) => rule.into(),
        Err(other) => format!("{other:?}"),
    }
}

/// A module with one more instruction after its capabilities.
fn with_capability(bytes: &[u8], capability: u32) -> Vec<u32> {
    let mut words = words(bytes);
    words.splice(5..5, [(2 << 16) | 17, capability]);
    words
}

/// The structure rules hold on Null, which has no subset: first vertex and instance included.
#[test]
fn null_refuses_structure_and_keeps_the_rest() -> Result {
    let mut d = device(Provider::Null)?;
    let good = words(FORWARD);
    assert_eq!(rule(spirv(&mut d, &good[..4])), "header");
    let mut long = good.clone();
    long.push(2 << 16);
    assert_eq!(rule(spirv(&mut d, &long)), "instruction-length");
    assert_ne!(rule(spirv(&mut d, &good[..good.len() / 2])), "accepted");
    let mut wide = good;
    wide[3] = 65_537;
    assert_eq!(rule(spirv(&mut d, &wide)), "id-bound");
    for bytes in [FORWARD, OUTLINE, MASK, EDGE, QUAD_VS] {
        module(&mut d, bytes)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_names_the_rule() -> Result {
    let mut d = device(Provider::Native)?;
    for bytes in [FORWARD, OUTLINE, MASK, EDGE, QUAD_VS] {
        module(&mut d, bytes)?;
    }
    // Geometry, and variable pointers.
    for capability in [2, 4442] {
        let words = with_capability(MASK, capability);
        assert_eq!(rule(spirv(&mut d, &words)), "capability");
    }
    let wgsl = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}"),
    });
    assert!(matches!(wgsl, Err(RhiError::UntrustedShader)));
    Ok(())
}

/// A pipeline outlives its module, and a refused module leaves the device working.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_pipelines_outlive_their_module() -> Result {
    let mut d = device(Provider::Native)?;
    let shader = module(&mut d, EDGE)?;
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&[1, 2, 0, 0]))?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &[0; 64])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    d.destroy_shader_module(shader)?;
    assert_ne!(rule(spirv(&mut d, &[0; 8])), "accepted");
    dispatch(&mut d, pipeline, bound, [1, 1, 1])?;
    assert_eq!(words(&d.read_buffer(output, 0, 4)?), [1 << 2]);
    Ok(())
}

const RESULTS: usize = 16;

/// What `edge.slang` must compute: shift counts taken modulo 32, `x / 0 = x`, `x % 0 = 0`,
/// `MIN / -1 = MIN`, conversions clamped to the largest float in range with NaN as zero, and
/// indices clamped to the last element.
fn oracle(rows: &[[u32; 4]], at: usize) -> [u32; RESULTS] {
    let [a, b, f, index] = rows[at];
    let f = f32::from_bits(f);
    let (x, y) = (a as i32, b as i32);
    let signed = |f: f32| (f.clamp(-2_147_483_648.0, 2_147_483_520.0)) as i32 as u32;
    let last = index.min(3);
    [
        a.wrapping_shl(b),
        a.wrapping_shr(b),
        x.wrapping_shr(b) as u32,
        a.checked_div(b).unwrap_or(a),
        a.checked_rem(b).unwrap_or(0),
        x.checked_div(y).unwrap_or(x) as u32,
        x.checked_rem(y).unwrap_or(0) as u32,
        signed(f),
        f.clamp(0.0, 4_294_967_040.0) as u32,
        signed(f),
        1,
        signed(-f),
        a.wrapping_shl(b).wrapping_add(2),
        104,
        204,
        (last + 1) ^ rows[(index as usize).min(rows.len() - 1)][0],
    ]
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_defines_the_undefined() -> Result {
    let mut d = device(Provider::Native)?;
    let integers = [
        0,
        1,
        7,
        31,
        32,
        33,
        63,
        64,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        u32::MAX - 1,
        u32::MAX,
    ];
    let reals = [
        f32::NAN.to_bits(),
        0xffc0_0001,
        0x7f80_0001,
        0xff80_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        f32::MAX.to_bits(),
        f32::MIN.to_bits(),
        2_147_483_648.0f32.to_bits(),
        (-2_147_483_648.0f32).to_bits(),
        2_147_483_520.0f32.to_bits(),
        4_294_967_296.0f32.to_bits(),
        4_294_967_040.0f32.to_bits(),
        (-1.5f32).to_bits(),
        (-0.0f32).to_bits(),
        1.99f32.to_bits(),
        1e-40f32.to_bits(),
    ];
    let mut rows = Vec::new();
    for a in integers {
        for b in integers {
            let n = rows.len();
            rows.push([
                a,
                b,
                reals[n % reals.len()],
                integers[(n / 3) % integers.len()],
            ]);
        }
    }
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(rows.as_flattened()))?;
    let size = rows.len() * RESULTS * 4;
    let output = buffer(&mut d, BufferUsages::STORAGE, &vec![0xcd; size])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    let shader = module(&mut d, EDGE)?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    dispatch(&mut d, pipeline, bound, [rows.len() as u32, 1, 1])?;
    let got = words(&d.read_buffer(output, 0, size as u64)?);
    let mut wrong = Vec::new();
    for (at, row) in rows.iter().enumerate() {
        for (n, expected) in oracle(&rows, at).into_iter().enumerate() {
            let found = got[at * RESULTS + n];
            if found != expected {
                wrong.push(format!(
                    "result {n} of {row:x?}: {found:#x}, not {expected:#x}"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(12)]
    );
    Ok(())
}

/// Far more invocations than elements write past the bound range: nothing outside it changes.
/// A range too small for one element is refused, so a runtime array is never empty.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_stays_inside_the_binding() -> Result {
    let mut d = device(Provider::Native)?;
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&[1, 1, 0, 0]))?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &[0xcd; 1024])?;
    let part = |size| {
        BindingResource::Buffer(BufferBinding {
            buffer: output,
            offset: 256,
            size: core::num::NonZeroU64::new(size),
        })
    };
    let kinds = [storage(true), storage(false)];
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[(kinds[0], whole(input)), (kinds[1], part(68))],
    )?;
    let shader = module(&mut d, EDGE)?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    dispatch(&mut d, pipeline, bound, [64, 1, 1])?;
    let after = d.read_buffer(output, 0, 1024)?;
    assert!(
        after[..256]
            .iter()
            .chain(&after[256 + 68..])
            .all(|b| *b == 0xcd)
    );
    assert_ne!(after[256..260], [0xcd; 4]);

    let short = buffer(&mut d, BufferUsages::STORAGE, &[0; 12])?;
    let (_, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[(kinds[0], whole(short)), (kinds[1], part(64))],
    )?;
    assert!(dispatch(&mut d, pipeline, bound, [1, 1, 1]).is_err());
    Ok(())
}

const SIDE: u32 = 64;

const EXTENT: Extent3d = Extent3d {
    width: SIDE,
    height: SIDE,
    depth_or_array_layers: 1,
};

fn target(
    d: &mut Device,
    format: TextureFormat,
    usage: TextureUsages,
) -> Result<(Texture, TextureView)> {
    let texture = d.create_texture(&TextureDescriptor {
        label: None,
        size: EXTENT,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::COPY_SRC,
    })?;
    let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
    Ok((texture, view))
}

fn read(d: &mut Device, texture: Texture) -> Result<Vec<u32>> {
    let out = buffer(d, BufferUsages::COPY_DST, &vec![0; (256 * SIDE) as usize])?;
    let mut e = CommandEncoder::new(None);
    e.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        TexelCopyBufferInfo {
            buffer: out,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        EXTENT,
    );
    d.submit([e.finish()])?;
    Ok(words(&d.read_buffer(out, 0, u64::from(256 * SIDE))?))
}

/// What the three reduced renderer shaders draw and compute.
struct Frame {
    color: Vec<u32>,
    ids: Vec<u32>,
    outlined: Vec<u32>,
    mask: Vec<u32>,
}

/// Column-major: scale, then translation.
fn matrix(scale: f32, x: f32, y: f32) -> [f32; 16] {
    let mut m = [0.0; 16];
    (m[0], m[5], m[10], m[15]) = (scale, scale, scale, 1.0);
    (m[12], m[13]) = (x, y);
    m
}

/// Two skinned grids with object ids 3 and 5, an outline around them, and a half-size mask.
#[allow(clippy::too_many_lines)]
fn frame(d: &mut Device) -> Result<Frame> {
    use ShaderStages as S;
    let sampled = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    let (color, color_view) = target(d, TextureFormat::Rgba8Unorm, sampled)?;
    let (ids, ids_view) = target(d, TextureFormat::R32Uint, sampled)?;
    let (albedo, albedo_view) = target(
        d,
        TextureFormat::Rgba8Unorm,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    )?;
    let texels: Vec<u32> = (0..SIDE * SIDE)
        .map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let checker = (((x / 8) ^ (y / 8)) & 1) * 200;
            0xff00_0000 | (x * 4) | ((y * 4) << 8) | (checker << 16)
        })
        .collect();
    let mut e = CommandEncoder::new(None);
    let source = buffer(d, BufferUsages::COPY_SRC, &le(&texels))?;
    e.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: source,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIDE * 4),
                rows_per_image: None,
            },
        },
        TexelCopyTextureInfo {
            texture: albedo,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        EXTENT,
    );
    let sampler = d.create_sampler(&SamplerDescriptor {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..Default::default()
    })?;

    let mut view = matrix(1.0, 0.0, 0.0).to_vec();
    view.extend([0.8, 0.0, 0.0, 0.0]);
    let view = buffer(d, BufferUsages::UNIFORM, &floats(&view))?;
    let material = buffer(
        d,
        BufferUsages::UNIFORM,
        &floats(&[1.0, 0.9, 0.8, 1.0, 0.25, 0.0, 0.0, 0.0]),
    )?;
    let mut records = Vec::new();
    for (object, x) in [(3u32, -0.45f32), (5, 0.4)] {
        records.push(matrix(0.8, x, 0.0));
        let mut extra = [0.0; 16];
        (extra[12], extra[13]) = (f32::from_bits(object), f32::from_bits(4));
        records.push(extra);
    }
    for joint in 0..4u8 {
        let at = f32::from(joint);
        records.push(matrix(1.0 - 0.1 * at, 0.05 * at, 0.1 * at - 0.1));
    }
    let records = buffer(d, BufferUsages::STORAGE, &floats(records.as_flattened()))?;
    let (view_layout, view_group) = group(d, S::VERTEX_FRAGMENT, &[(UNIFORM, whole(view))])?;
    let (material_layout, material_group) = group(
        d,
        S::FRAGMENT,
        &[
            (UNIFORM, whole(material)),
            (
                texture(TextureSampleType::Float { filterable: true }),
                BindingResource::TextureView(albedo_view),
            ),
            (
                BindingType::Sampler(SamplerBindingType::Filtering),
                BindingResource::Sampler(sampler),
            ),
        ],
    )?;
    let (record_layout, record_group) = group(d, S::VERTEX, &[(storage(true), whole(records))])?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[view_layout, material_layout, record_layout],
    })?;
    // Both stages in one source module, which an NVIDIA driver once mixed up.
    let forward = module(d, FORWARD)?;
    let attribute = |format, offset, shader_location| VertexAttribute {
        format,
        offset,
        shader_location,
    };
    let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: forward,
            entry_point: Some("vs_skin"),
            buffers: &[VertexBufferLayout {
                array_stride: 40,
                step_mode: VertexStepMode::Vertex,
                attributes: &[
                    attribute(VertexFormat::Float32x4, 0, 0),
                    attribute(VertexFormat::Float32x2, 16, 1),
                    attribute(VertexFormat::Float32x2, 24, 2),
                    attribute(VertexFormat::Uint8x4, 32, 3),
                    attribute(VertexFormat::Unorm8x4, 36, 4),
                ],
            }],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: forward,
            entry_point: Some("fs_ids"),
            targets: &[
                Some(TextureFormat::Rgba8Unorm.into()),
                Some(TextureFormat::R32Uint.into()),
            ],
        }),
    })?;
    let mut vertices = Vec::new();
    for cell in 0..16u8 {
        let (left, bottom) = (f32::from(cell % 4) / 4.0, f32::from(cell / 4) / 4.0);
        for (dx, dy) in [
            (0.0, 0.0),
            (0.25, 0.0),
            (0.25, 0.25),
            (0.0, 0.0),
            (0.25, 0.25),
            (0.0, 0.25),
        ] {
            let (x, y) = (left + dx, bottom + dy);
            vertices.extend(floats(&[
                x - 0.5,
                y - 0.5,
                0.25,
                1.0,
                x - 0.5,
                y - 0.5,
                x,
                y,
            ]));
            vertices.extend([0, 1, 2, 3]);
            let (right, top) = ((x * 127.0) as u8, (y * 127.0) as u8);
            vertices.extend([127 - right, right, 128 - top, top]);
        }
    }
    let vertices = buffer(d, BufferUsages::VERTEX, &vertices)?;

    let (outlined, outlined_view) = target(
        d,
        TextureFormat::Rgba8Unorm,
        TextureUsages::RENDER_ATTACHMENT,
    )?;
    let mut head = vec![0.0f32; 20];
    head[..8].copy_from_slice(&[1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0, 1.0]);
    head[16..18].copy_from_slice(&[3.0, 1.5]);
    let mut head = floats(&head);
    head.extend(le(&[8, 4, 0, 0]));
    let head = buffer(d, BufferUsages::STORAGE, &head)?;
    let groups = buffer(d, BufferUsages::STORAGE, &le(&[0, 0, 0, 1, 0, 2, 0, 0]))?;
    let (outline_layout, outline_group) = group(
        d,
        S::FRAGMENT,
        &[
            (
                texture(TextureSampleType::Uint),
                BindingResource::TextureView(ids_view),
            ),
            (storage(true), whole(head)),
            (storage(true), whole(groups)),
        ],
    )?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[outline_layout],
    })?;
    let shader = module(d, OUTLINE)?;
    let outline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs"),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some("fs"),
            targets: &[Some(TextureFormat::Rgba8Unorm.into())],
        }),
    })?;

    let packed = buffer(
        d,
        BufferUsages::STORAGE,
        &vec![0; (SIDE / 2 * SIDE / 2) as usize],
    )?;
    let (mask_layout, mask_group) = group(
        d,
        S::COMPUTE,
        &[
            (
                texture(TextureSampleType::Float { filterable: true }),
                BindingResource::TextureView(color_view),
            ),
            (storage(false), whole(packed)),
        ],
    )?;
    let shader = module(d, MASK)?;
    let mask = compute(d, shader, "mask", mask_layout)?;

    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[
                Some(RenderPassColorAttachment::clear(
                    color_view,
                    Color::default(),
                )),
                Some(RenderPassColorAttachment::clear(ids_view, Color::default())),
            ],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, view_group, &[]);
        pass.set_bind_group(1, material_group, &[]);
        pass.set_bind_group(2, record_group, &[]);
        pass.set_vertex_buffer(0, vertices, 0, None);
        pass.draw(0..96, 0..2);
    }
    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                outlined_view,
                Color::default(),
            ))],
            ..Default::default()
        });
        pass.set_pipeline(outline);
        pass.set_bind_group(0, outline_group, &[]);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(mask);
        pass.set_bind_group(0, mask_group, &[]);
        pass.dispatch_workgroups(1, 4, 1);
    }
    d.submit([e.finish()])?;
    Ok(Frame {
        color: read(d, color)?,
        ids: read(d, ids)?,
        outlined: read(d, outlined)?,
        mask: words(&d.read_buffer(packed, 0, u64::from(SIDE / 2 * SIDE / 2))?),
    })
}

fn channel(texel: u32, index: u32) -> u32 {
    (texel >> (8 * index)) & 255
}

/// The picture is the one the scene describes, so that two equal blanks do not pass.
fn check(frame: &Frame) {
    let count = |id| frame.ids.iter().filter(|v| **v == id).count();
    let outlined = |color: u32| {
        let near = |c: u32| {
            channel(c, 3) != 0 && (0..3).all(|i| channel(c, i).abs_diff(channel(color, i)) < 2)
        };
        frame.outlined.iter().filter(|c| near(**c)).count()
    };
    let lit = frame
        .color
        .iter()
        .filter(|c| **c & 0x00ff_ffff != 0)
        .count();
    let found = (
        count(3),
        count(5),
        count(0),
        lit,
        outlined(0x0000_80ff),
        outlined(0x00ff_8000),
    );
    eprintln!("ids 3, 5 and none; lit; outlined 1 and 2: {found:?}");
    assert!(found.0 > 200 && found.1 > 200 && found.2 > 1000 && found.3 > 400);
    assert!(found.4 > 60 && found.5 > 30);
    assert!(frame.mask.iter().any(|w| *w != 0));
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_draws_renderer_shaders() -> Result {
    check(&frame(&mut device(Provider::Native)?)?);
    Ok(())
}

/// Both providers on the same Vulkan adapter: ids are equal, and each colour channel is
/// within one step.
#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_matches_wgpu() -> Result {
    let native = frame(&mut device(Provider::Native)?)?;
    let mut wgpu = device(Provider::Wgpu)?;
    let reference = frame(&mut wgpu)?;
    check(&reference);
    assert!(native.ids == reference.ids, "the object ids differ");
    let (mut different, mut largest) = (0, 0);
    for (a, b) in [
        (&native.color, &reference.color),
        (&native.outlined, &reference.outlined),
        (&native.mask, &reference.mask),
    ] {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            for i in 0..4 {
                let step = channel(*a, i).abs_diff(channel(*b, i));
                different += usize::from(step != 0);
                largest = largest.max(step);
            }
        }
    }
    eprintln!("native against wgpu: {different} channels differ, by at most {largest}");
    assert!(largest <= 1);
    // The first instance of a draw reaches a shader on native only.
    assert_eq!(rule(spirv(&mut wgpu, &words(QUAD_VS))), "draw-parameters");
    Ok(())
}
