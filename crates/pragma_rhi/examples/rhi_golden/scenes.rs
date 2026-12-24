//! The scenes, drawn through the facade from registry modules (DECISIONS.md #59, #60).
use super::*;
use pragma_rhi::{
    BlendComponent, BlendFactor, BlendOperation, ColorWrites, CompareFunction, DepthBiasState,
    StencilFaceState, StencilState,
};

/// The fixture transform the closed profile gives `colorVS` as push constants, for its uniform twin.
const TRANSFORM: &[u8] = include_bytes!("../../../pragma_rhi_vk/shaders/transform.bin");

macro_rules! spirv {
    ($device:expr, $name:literal) => {
        registry(
            $device,
            include_bytes!(concat!("../../../pragma_rhi_vk/shaders/", $name, ".spv")),
        )
    };
}

fn registry(device: &mut Device, bytes: &[u8]) -> Res<ShaderModule> {
    let (chunks, _) = bytes.as_chunks::<4>();
    let words: Vec<u32> = chunks.iter().map(|w| u32::from_le_bytes(*w)).collect();
    Ok(device.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    })?)
}

struct Colored<'a> {
    format: TextureFormat,
    blend: Option<BlendState>,
    clear: Color,
    /// XY or XYZ positions followed by RGBA8.
    vertices: &'a [u8],
    depth: bool,
    samples: u32,
}

impl Default for Colored<'_> {
    fn default() -> Self {
        Self {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            clear: Color::new(0.0, 0.0, 0.0, 1.0),
            vertices: &[],
            depth: false,
            samples: 1,
        }
    }
}

/// `colorUniformVS` and `colorPS` with the closed profile's fixed state.
fn colored_scene(d: &mut Device, scene: &Colored<'_>) -> Res<Vec<u8>> {
    let (format, stride) = if scene.depth {
        (VertexFormat::Float32x3, 16u64)
    } else {
        (VertexFormat::Float32x2, 12)
    };
    let group_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::VERTEX,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        }],
    })?;
    let uniform = vertices(d, BufferUsages::UNIFORM, TRANSFORM)?;
    let group = d.create_bind_group(
        group_layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: uniform,
                    offset: 0,
                    size: None,
                }),
            }],
        },
    )?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[group_layout],
    })?;
    let vertex = spirv!(d, "colorUniformVS")?;
    let fragment = spirv!(d, "colorPS")?;
    let face = StencilFaceState {
        compare: CompareFunction::Equal,
        ..StencilFaceState::IGNORE
    };
    let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: vertex,
            entry_point: None,
            buffers: &[VertexBufferLayout {
                array_stride: stride,
                step_mode: VertexStepMode::Vertex,
                attributes: &[
                    VertexAttribute {
                        format,
                        offset: 0,
                        shader_location: 0,
                    },
                    VertexAttribute {
                        format: VertexFormat::Unorm8x4,
                        offset: stride - 4,
                        shader_location: 1,
                    },
                ],
            }],
        },
        primitive: PrimitiveState {
            cull_mode: scene.depth.then_some(Face::Back),
            ..PrimitiveState::default()
        },
        depth_stencil: scene.depth.then_some(DepthStencilState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Less,
            stencil: StencilState {
                front: face,
                back: face,
                read_mask: 255,
                ..StencilState::default()
            },
            bias: DepthBiasState::default(),
        }),
        multisample: MultisampleState {
            count: scene.samples,
            ..MultisampleState::default()
        },
        fragment: Some(FragmentState {
            module: fragment,
            entry_point: None,
            targets: &[Some(ColorTargetState {
                format: scene.format,
                blend: scene.blend,
                write_mask: ColorWrites::ALL,
            })],
        }),
    })?;
    let geometry = vertices(d, BufferUsages::VERTEX, scene.vertices)?;
    let (texture, view) = target(d, scene.format, 1)?;
    let multisampled = (scene.samples > 1)
        .then(|| target(d, scene.format, scene.samples))
        .transpose()?;
    let depth = if scene.depth {
        let depth = d.create_texture(&TextureDescriptor {
            label: None,
            size: extent(SIZE, SIZE),
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsages::RENDER_ATTACHMENT,
            ..TextureDescriptor::default()
        })?;
        Some(d.create_texture_view(depth, &TextureViewDescriptor::default())?)
    } else {
        None
    };
    let count = u32::try_from(scene.vertices.len() as u64 / stride)?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment {
                view: multisampled.map_or(view, |(_, view)| view),
                resolve_target: multisampled.map(|_| view),
                ops: Operations {
                    load: LoadOp::Clear(scene.clear),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: depth.map(|view| RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: Some(Operations {
                    load: LoadOp::Clear(7),
                    store: StoreOp::Discard,
                }),
            }),
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_vertex_buffer(0, geometry, 0, None);
        pass.set_stencil_reference(7);
        pass.set_blend_constant(Color::new(1.0, 1.0, 1.0, 1.0));
        pass.draw(0..count, 0..1);
    }
    d.submit([encoder.finish()])?;
    Ok(read_image(d, texture)?.bytes)
}

fn textured_layout(device: &mut Device) -> Res<BindGroupLayout> {
    let sampler = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Sampler(SamplerBindingType::Filtering),
    };
    Ok(device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("textured"),
        entries: &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            },
            sampler(1),
            sampler(2),
        ],
    })?)
}

/// A checkerboard texture on two instances of an indexed quad — one sampled nearest, one
/// bilinear — inside a viewport, clipped by a scissor rectangle.
fn quad(d: &mut Device) -> Res<Vec<u8>> {
    let group_layout = textured_layout(d)?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[group_layout],
    })?;
    let vertex = spirv!(d, "quadVS")?;
    let fragment = spirv!(d, "quadPS")?;
    let attributes = [
        VertexAttribute {
            format: VertexFormat::Float32x2,
            offset: 0,
            shader_location: 0,
        },
        VertexAttribute {
            format: VertexFormat::Float32x2,
            offset: 8,
            shader_location: 1,
        },
    ];
    let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: vertex,
            entry_point: None,
            buffers: &[VertexBufferLayout {
                array_stride: 16,
                step_mode: VertexStepMode::Vertex,
                attributes: &attributes,
            }],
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
    let image = d.create_texture(&TextureDescriptor {
        label: None,
        size: extent(8, 8),
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        ..TextureDescriptor::default()
    })?;
    let mut texels = Vec::with_capacity(8 * 8 * 4);
    for y in 0u8..8 {
        for x in 0u8..8 {
            let on = (x ^ y) & 1 == 0;
            texels.extend([
                if on { 255 } else { x << 5 },
                y << 5,
                if on { 64 } else { 200 },
                255,
            ]);
        }
    }
    d.upload_texture(
        TexelCopyTextureInfo::new(image),
        &texels,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(32),
            rows_per_image: None,
        },
        extent(8, 8),
    )?;
    let image = d.create_texture_view(image, &TextureViewDescriptor::default())?;
    let nearest = d.create_sampler(&SamplerDescriptor::default())?;
    let bilinear = d.create_sampler(&SamplerDescriptor {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..SamplerDescriptor::default()
    })?;
    let group = d.create_bind_group(
        group_layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(image),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(bilinear),
                },
            ],
        },
    )?;
    let geometry = vertices(d, BufferUsages::VERTEX, &textured_bytes())?;
    let indices: Vec<u8> = [0_u16, 1, 2, 0, 2, 3]
        .iter()
        .flat_map(|i| i.to_le_bytes())
        .collect();
    let indices = vertices(d, BufferUsages::INDEX, &indices)?;
    let (texture, view) = target(d, TextureFormat::Rgba8Unorm, 1)?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                view,
                Color::new(0.2, 0.0, 0.2, 1.0),
            ))],
            depth_stencil_attachment: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_vertex_buffer(0, geometry, 0, None);
        pass.set_index_buffer(indices, IndexFormat::Uint16, 0, None);
        pass.set_viewport(4.0, 2.0, 56.0, 60.0, 0.0, 1.0);
        pass.set_scissor_rect(2, 6, 58, 50);
        pass.draw_indexed(0..6, 0, 0..2);
    }
    d.submit([encoder.finish()])?;
    Ok(read_image(d, texture)?.bytes)
}

/// A compute shader writing a gradient into a storage texture and mixed bits into a buffer;
/// both are read back.
fn gradient(d: &mut Device) -> Res<Vec<u8>> {
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty,
    };
    let group_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(
                3,
                BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba8Unorm,
                    view_dimension: TextureViewDimension::D2,
                },
            ),
            entry(
                4,
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ],
    })?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[group_layout],
    })?;
    let module = spirv!(d, "gradient")?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: None,
    })?;
    let image = d.create_texture(&TextureDescriptor {
        label: None,
        size: extent(SIZE, SIZE),
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    })?;
    let view = d.create_texture_view(image, &TextureViewDescriptor::default())?;
    let words = u64::from(SIZE * SIZE) * 4;
    let data = d.create_buffer(&BufferDescriptor {
        label: None,
        size: words,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    })?;
    let group = d.create_bind_group(
        group_layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: data,
                        offset: 0,
                        size: None,
                    }),
                },
            ],
        },
    )?;
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: None });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(SIZE / 8, SIZE / 8, 1);
    }
    d.submit([encoder.finish()])?;
    let mut bytes = d.read_texture(TexelCopyTextureInfo::new(image), extent(SIZE, SIZE))?;
    bytes.extend(d.read_buffer(data, 0, words)?);
    Ok(bytes)
}

pub(super) const SCENES: [&str; 7] = [
    "triangles",
    "blend",
    "depth_cull",
    "msaa_resolve",
    "textured",
    "srgb",
    "compute",
];

/// The scene `label` through the facade.
pub(super) fn render(d: &mut Device, label: &str) -> Res<Output> {
    let gray = |v| Color::new(v, v, v, 1.0);
    let bytes = match label {
        "triangles" => colored_scene(
            d,
            &Colored {
                clear: gray(0.1),
                vertices: &colored(triangles_data()),
                ..Colored::default()
            },
        ),
        "blend" => {
            let blend = BlendState {
                color: BlendComponent {
                    src_factor: BlendFactor::SrcAlpha,
                    dst_factor: BlendFactor::OneMinusSrcAlpha,
                    operation: BlendOperation::Add,
                },
                alpha: BlendComponent {
                    src_factor: BlendFactor::Constant,
                    dst_factor: BlendFactor::OneMinusSrcAlpha,
                    operation: BlendOperation::Add,
                },
            };
            colored_scene(
                d,
                &Colored {
                    blend: Some(blend),
                    vertices: &colored(blend_data()),
                    ..Colored::default()
                },
            )
        }
        "depth_cull" => colored_scene(
            d,
            &Colored {
                vertices: &depth_cull_bytes(),
                depth: true,
                ..Colored::default()
            },
        ),
        "msaa_resolve" => colored_scene(
            d,
            &Colored {
                clear: Color::new(0.05, 0.05, 0.1, 1.0),
                vertices: &colored(msaa_resolve_data()),
                samples: 4,
                ..Colored::default()
            },
        ),
        "textured" => quad(d),
        "srgb" => colored_scene(
            d,
            &Colored {
                format: TextureFormat::Rgba8UnormSrgb,
                clear: gray(0.5),
                vertices: &colored(srgb_data()),
                ..Colored::default()
            },
        ),
        "compute" => gradient(d),
        _ => Err("unknown scene".into()),
    }?;
    Ok(Output {
        bytes,
        image: label != "compute",
    })
}
