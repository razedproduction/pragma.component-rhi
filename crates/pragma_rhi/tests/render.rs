//! Render passes of registry modules through the facade (V5b part B, DECISIONS.md #59,
//! #60). Validation runs on Null; the pixel programs need a Vulkan adapter and are
//! ignored by default. Run those with `--ignored`.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const SIDE: u32 = 16;
const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
/// The column-major transform and scale under which `colorUniformVS` passes positions
/// through.
const TRANSFORM: [f32; 20] = [
    0.0, 2.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
    0.25, 0.5, 1.0, 1.0,
];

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

fn module(d: &mut Device, bytes: &[u8]) -> Result<ShaderModule> {
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words(bytes)),
    })?)
}

fn buffer(d: &mut Device, usage: BufferUsages, data: &[u8]) -> Result<Buffer> {
    let id = d.create_buffer(&BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage: usage | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(id, 0, data)?;
    Ok(id)
}

fn le(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A colour target, its readback buffer, and the pipeline of `colorUniformVS` and
/// `colorPS` with blending by the blend constant and a stencil test on the reference.
struct Scene {
    target: Texture,
    view: TextureView,
    depth: TextureView,
    out: Buffer,
    pipeline: RenderPipeline,
    group: BindGroup,
    group_layout: BindGroupLayout,
    vertices: Buffer,
}

impl Scene {
    fn new(d: &mut Device) -> Result<Self> {
        let size = Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 1,
        };
        let mut attachment = |format, usage| -> Result<(Texture, TextureView)> {
            let texture = d.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
            })?;
            let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
            Ok((texture, view))
        };
        let (target, view) = attachment(
            TextureFormat::Rgba8Unorm,
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        )?;
        let (_, depth) = attachment(
            TextureFormat::Depth24PlusStencil8,
            TextureUsages::RENDER_ATTACHMENT,
        )?;
        let out = d.create_buffer(&BufferDescriptor {
            label: None,
            size: 256 * u64::from(SIDE),
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        let uniform = buffer(
            d,
            BufferUsages::UNIFORM,
            &TRANSFORM.map(f32::to_le_bytes).concat(),
        )?;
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
        let vertex = module(
            d,
            include_bytes!("../../pragma_rhi_vk/shaders/colorUniformVS.spv"),
        )?;
        let fragment = module(d, include_bytes!("../../pragma_rhi_vk/shaders/colorPS.spv"))?;
        let constant = BlendComponent {
            src_factor: BlendFactor::Constant,
            dst_factor: BlendFactor::Zero,
            operation: BlendOperation::Add,
        };
        let inside = StencilFaceState {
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
                    array_stride: 12,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &[
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Unorm8x4,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write_enabled: false,
                depth_compare: CompareFunction::Always,
                stencil: StencilState {
                    front: inside,
                    back: inside,
                    ..StencilState::default()
                },
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: None,
                targets: &[Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: Some(BlendState {
                        color: constant,
                        alpha: BlendComponent::REPLACE,
                    }),
                    write_mask: ColorWrites::ALL,
                })],
            }),
        })?;
        // Six red vertices: three at one point, then a triangle over the whole target.
        let mut bytes = Vec::new();
        for [x, y] in [
            [0.0f32, 0.0],
            [0.0, 0.0],
            [0.0, 0.0],
            [-1.0, -1.0],
            [3.0, -1.0],
            [-1.0, 3.0],
        ] {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&RED);
        }
        let vertices = buffer(d, BufferUsages::VERTEX, &bytes)?;
        Ok(Self {
            target,
            view,
            depth,
            out,
            pipeline,
            group,
            group_layout,
            vertices,
        })
    }

    /// One pass cleared to blue with a zero stencil, `record` inside it; returns the pixel
    /// in the middle.
    fn render(&self, d: &mut Device, record: impl FnOnce(&mut RenderPass<'_>)) -> Result<[u8; 4]> {
        let mut e = CommandEncoder::new(None);
        self.encode(&mut e, record);
        self.copy_out(&mut e);
        d.submit([e.finish()])?;
        let pixels = d.read_buffer(self.out, 256 * 8 + 8 * 4, 4)?;
        Ok([pixels[0], pixels[1], pixels[2], pixels[3]])
    }

    fn copy_out(&self, e: &mut CommandEncoder) {
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: self.target,
                mip_level: 0,
                origin: Origin3d::default(),
            },
            TexelCopyBufferInfo {
                buffer: self.out,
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
    }

    fn encode(&self, e: &mut CommandEncoder, record: impl FnOnce(&mut RenderPass<'_>)) {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                self.view,
                Color {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            ))],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: self.depth,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: Some(Operations {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Discard,
                }),
            }),
            ..RenderPassDescriptor::default()
        });
        pass.set_pipeline(self.pipeline);
        pass.set_bind_group(0, self.group, &[]);
        pass.set_vertex_buffer(0, self.vertices, 0, None);
        record(&mut pass);
    }
}

fn white() -> Color {
    Color {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    }
}

/// The blend constant scales the drawn colour, and the stencil reference must equal the
/// cleared stencil for a fragment to pass; both start at zero.
fn constants_and_references(d: &mut Device) -> Result {
    let s = Scene::new(d)?;
    assert_eq!(s.render(d, |p| p.draw(3..6, 0..1))?, [0, 0, 0, 255]);
    let lit = s.render(d, |p| {
        p.set_blend_constant(white());
        p.draw(3..6, 0..1);
    })?;
    assert_eq!(lit, RED);
    let masked = s.render(d, |p| {
        p.set_blend_constant(white());
        p.set_stencil_reference(1);
        p.draw(3..6, 0..1);
    })?;
    assert_eq!(masked, BLUE);
    Ok(())
}

/// Indirect arguments draw when they stay inside the buffers and nothing otherwise.
fn indirect_draws(d: &mut Device) -> Result {
    let s = Scene::new(d)?;
    let index = buffer(d, BufferUsages::INDEX, &le(&[3, 4, 5, 9]))?;
    for (words, drawn) in [
        ([3, 1, 3, 0], true),
        ([3, 1, 0, 0], false),
        ([7, 1, 0, 0], false),
        ([3, 1, 4, 0], false),
        ([3, 1, u32::MAX, 0], false),
        ([3, 1, 3, 1], false),
    ] {
        let args = buffer(d, BufferUsages::INDIRECT, &le(&words))?;
        let got = s.render(d, |p| {
            p.set_blend_constant(white());
            p.draw_indirect(args, 0);
        })?;
        assert_eq!(got, if drawn { RED } else { BLUE }, "{words:?}");
    }
    for (words, drawn) in [
        ([3, 1, 0, 0, 0], true),
        ([5, 1, 0, 0, 0], false),
        ([3, 1, u32::MAX, 0, 0], false),
        ([3, 1, 0, 7, 0], false),
        ([3, 1, 0, 0, 1], false),
    ] {
        let args = buffer(d, BufferUsages::INDIRECT, &le(&words))?;
        let got = s.render(d, |p| {
            p.set_blend_constant(white());
            p.set_index_buffer(index, IndexFormat::Uint32, 0, None);
            p.draw_indexed_indirect(args, 0);
        })?;
        assert_eq!(got, if drawn { RED } else { BLUE }, "indexed {words:?}");
    }
    Ok(())
}

/// An empty mesh is drawn as nothing and leaves the rest of its frame alone, wherever its range
/// is and however it is drawn. A draw that needs more than nothing is refused by name.
fn empty_meshes(provider: Provider) -> Result {
    let d = &mut device(provider)?;
    // Null draws nothing; what it accepts and refuses is the same.
    let native = provider == Provider::Native;
    let s = Scene::new(d)?;
    let index = buffer(d, BufferUsages::INDEX, &le(&[3, 4, 5, 9]))?;
    let some = buffer(d, BufferUsages::INDIRECT, &le(&[3, 1, 0, 0]))?;
    let some_indexed = buffer(d, BufferUsages::INDIRECT, &le(&[3, 1, 0, 0, 0]))?;
    let end = d.buffer_info(s.vertices)?.size;
    let empty = [(0, Some(0)), (12, Some(0)), (end, None), (end, Some(0))];
    for (offset, size) in empty {
        let got = s.render(d, |p| {
            p.set_blend_constant(white());
            p.set_vertex_buffer(0, s.vertices, offset, size);
            p.draw(0..0, 0..1);
            p.draw(7..7, 0..1);
            p.draw(0..3, 2..2);
            p.draw_indirect(some, 0);
            p.set_index_buffer(index, IndexFormat::Uint32, 0, None);
            p.draw_indexed_indirect(some_indexed, 0);
            p.draw_indexed(9..9, 0, 0..1);
        })?;
        assert!(!native || got == BLUE, "vertices {offset} {size:?}");
        // The mesh after an empty one is drawn.
        let got = s.render(d, |p| {
            p.set_blend_constant(white());
            p.set_vertex_buffer(0, s.vertices, offset, size);
            p.draw(0..0, 0..1);
            p.set_vertex_buffer(0, s.vertices, 0, None);
            p.draw(3..6, 0..1);
        })?;
        assert!(!native || got == RED, "after vertices {offset} {size:?}");
        for (name, record) in [
            ("draw", (|p| p.draw(0..1, 0..1)) as fn(&mut RenderPass<'_>)),
            ("draw_indexed", |p| p.draw_indexed(0..1, 0, 0..1)),
        ] {
            let mut e = CommandEncoder::new(None);
            s.encode(&mut e, |p| {
                p.set_vertex_buffer(0, s.vertices, offset, size);
                p.set_index_buffer(index, IndexFormat::Uint32, 0, None);
                record(p);
            });
            let refused = d.submit([e.finish()]);
            assert!(
                matches!(refused, Err(RhiError::InvalidCommand { command, .. }) if command == name),
                "{refused:?}"
            );
        }
    }
    for (offset, size) in [(0, Some(0)), (4, Some(0)), (16, None), (16, Some(0))] {
        let got = s.render(d, |p| {
            p.set_blend_constant(white());
            p.set_index_buffer(index, IndexFormat::Uint32, offset, size);
            p.draw_indexed(0..0, 0, 0..1);
            p.draw_indexed_indirect(some_indexed, 0);
            p.set_index_buffer(index, IndexFormat::Uint16, offset, size);
            p.draw_indexed(0..0, 0, 0..1);
        })?;
        assert!(!native || got == BLUE, "indices {offset} {size:?}");
        let mut e = CommandEncoder::new(None);
        s.encode(&mut e, |p| {
            p.set_index_buffer(index, IndexFormat::Uint32, offset, size);
            p.draw_indexed(0..3, 0, 0..1);
        });
        let refused = d.submit([e.finish()]);
        assert!(
            matches!(
                refused,
                Err(RhiError::InvalidCommand {
                    command: "draw_indexed",
                    ..
                })
            ),
            "{refused:?}"
        );
    }
    Ok(())
}

/// The particle kernel moves a particle and the particle pair draws it from the same buffer
/// in one submission; only the image is read back.
fn compute_then_draw(d: &mut Device) -> Result {
    let storage = |read_only| BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let uniform = BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let entry = |binding, visibility, ty| BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
    };
    // One step of +1.0 clip units in x puts the triangle's centroid on the centre of
    // pixel (12, 7).
    let start = [-28672i32, 5461, 65536, 0];
    let particles = buffer(
        d,
        BufferUsages::STORAGE,
        &start.map(i32::to_le_bytes).concat(),
    )?;
    let params = buffer(d, BufferUsages::UNIFORM, &le(&[1, 0, 0, 0]))?;
    let whole = |buffer| {
        BindingResource::Buffer(BufferBinding {
            buffer,
            offset: 0,
            size: None,
        })
    };

    let kernel_group_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(0, ShaderStages::COMPUTE, storage(false)),
            entry(1, ShaderStages::COMPUTE, uniform),
        ],
    })?;
    let kernel_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[kernel_group_layout],
    })?;
    let kernel_module = module(
        d,
        include_bytes!("../../pragma_rhi_vk/shaders/particle.spv"),
    )?;
    let kernel = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: kernel_layout,
        module: kernel_module,
        entry_point: None,
    })?;
    let kernel_group = d.create_bind_group(
        kernel_group_layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: whole(particles),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: whole(params),
                },
            ],
        },
    )?;

    let draw_group_layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[entry(0, ShaderStages::VERTEX, storage(true))],
    })?;
    let draw_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[draw_group_layout],
    })?;
    let vertex = module(
        d,
        include_bytes!("../../pragma_rhi_vk/shaders/particleVS.spv"),
    )?;
    let fragment = module(
        d,
        include_bytes!("../../pragma_rhi_vk/shaders/particlePS.spv"),
    )?;
    let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout: draw_layout,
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
    let draw_group = d.create_bind_group(
        draw_group_layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: whole(particles),
            }],
        },
    )?;

    let s = Scene::new(d)?;
    let mut e = CommandEncoder::new(None);
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor { label: None });
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, kernel_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                s.view,
                Color::new(0.0, 0.0, 1.0, 1.0),
            ))],
            ..RenderPassDescriptor::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, draw_group, &[]);
        pass.draw(0..3, 0..1);
    }
    s.copy_out(&mut e);
    d.submit([e.finish()])?;
    let mut pixel = |x: u64| d.read_buffer(s.out, 256 * 7 + x * 4, 4);
    assert_eq!(pixel(12)?, [0, 255, 0, 255]);
    assert_eq!(pixel(4)?, BLUE);
    Ok(())
}

/// A colour target list may end in gaps wherever the pass does. Run under validation: a
/// pipeline that disagrees with its pass still draws on some drivers. Leading gaps and empty
/// lists are tested on the leaf: every registry fragment stage writes location 0, which
/// validation reports when nothing is attached there.
fn target_lists(d: &mut Device) -> Result {
    let s = Scene::new(d)?;
    let vertex = module(
        d,
        include_bytes!("../../pragma_rhi_vk/shaders/colorUniformVS.spv"),
    )?;
    let fragment = module(d, include_bytes!("../../pragma_rhi_vk/shaders/colorPS.spv"))?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[s.group_layout],
    })?;
    let written = ColorTargetState::from(TextureFormat::Rgba8Unorm);
    let lists: [&[Option<ColorTargetState>]; 2] =
        [&[Some(written), None], &[Some(written), None, None]];
    for targets in lists {
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module: vertex,
                entry_point: None,
                buffers: &[VertexBufferLayout {
                    array_stride: 12,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &[
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Unorm8x4,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: None,
                targets,
            }),
        })?;
        let colors: Vec<_> = targets
            .iter()
            .map(|t| {
                t.map(|_| RenderPassColorAttachment::clear(s.view, Color::new(0.0, 0.0, 1.0, 1.0)))
            })
            .collect();
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &colors,
                ..RenderPassDescriptor::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, s.group, &[]);
            pass.set_vertex_buffer(0, s.vertices, 0, None);
            pass.draw(3..6, 0..1);
        }
        d.submit([e.finish()])?;
        d.wait_idle()?;
    }
    Ok(())
}

/// An indexed draw of a strip pipeline needs the pipeline's `strip_index_format`, as WebGPU
/// requires: direct and indirect, on every provider.
fn strip_formats(d: &mut Device) -> Result {
    let s = Scene::new(d)?;
    let vertex = module(
        d,
        include_bytes!("../../pragma_rhi_vk/shaders/colorUniformVS.spv"),
    )?;
    let fragment = module(d, include_bytes!("../../pragma_rhi_vk/shaders/colorPS.spv"))?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[s.group_layout],
    })?;
    let index = buffer(d, BufferUsages::INDEX, &le(&[3, 4, 5]))?;
    let args = buffer(d, BufferUsages::INDIRECT, &le(&[3, 1, 0, 0, 0]))?;
    for format in [None, Some(IndexFormat::Uint16), Some(IndexFormat::Uint32)] {
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module: vertex,
                entry_point: None,
                buffers: &[VertexBufferLayout {
                    array_stride: 12,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &[
                        VertexAttribute {
                            format: VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Unorm8x4,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                }],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleStrip,
                strip_index_format: format,
                ..PrimitiveState::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: None,
                targets: &[Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))],
            }),
        })?;
        for indirect in [false, true] {
            let mut e = CommandEncoder::new(None);
            {
                let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment::clear(
                        s.view,
                        Color::new(0.0, 0.0, 1.0, 1.0),
                    ))],
                    ..RenderPassDescriptor::default()
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, s.group, &[]);
                pass.set_vertex_buffer(0, s.vertices, 0, None);
                pass.set_index_buffer(index, IndexFormat::Uint32, 0, None);
                if indirect {
                    pass.draw_indexed_indirect(args, 0);
                } else {
                    pass.draw_indexed(0..3, 0, 0..1);
                }
            }
            let got = d.submit([e.finish()]);
            if format == Some(IndexFormat::Uint32) {
                got?;
            } else {
                assert!(
                    matches!(got, Err(RhiError::InvalidCommand { .. })),
                    "{format:?} indirect={indirect}: {got:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn null_requires_the_strip_index_format() -> Result {
    strip_formats(&mut device(Provider::Null)?)
}

/// Every provider refuses the same broken indirect draws and non-finite constants.
#[test]
fn null_rejects_broken_render_commands() -> Result {
    let d = &mut device(Provider::Null)?;
    let s = Scene::new(d)?;
    let args = buffer(d, BufferUsages::INDIRECT, &[0; 32])?;
    let plain = buffer(d, BufferUsages::VERTEX, &[0; 32])?;
    type Record<'a> = &'a dyn Fn(&mut RenderPass<'_>);
    let cases: [(&str, Record<'_>); 6] = [
        ("usage", &|p| p.draw_indirect(plain, 0)),
        ("alignment", &|p| p.draw_indirect(args, 2)),
        ("bounds", &|p| p.draw_indirect(args, 20)),
        ("index", &|p| p.draw_indexed_indirect(args, 0)),
        ("constant", &|p| {
            p.set_blend_constant(Color {
                r: f64::NAN,
                ..white()
            });
        }),
        ("count", &|p| {
            for _ in 0..=256 {
                p.draw_indirect(args, 0);
            }
        }),
    ];
    for (name, record) in cases {
        let mut e = CommandEncoder::new(None);
        s.encode(&mut e, record);
        let got = d.submit([e.finish()]);
        assert!(
            matches!(got, Err(RhiError::InvalidCommand { .. })),
            "{name}: {got:?}"
        );
    }
    let mut e = CommandEncoder::new(None);
    s.encode(&mut e, |p| {
        p.set_stencil_reference(7);
        p.draw_indirect(args, 16);
    });
    d.submit([e.finish()])?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_constants_and_references() -> Result {
    constants_and_references(&mut device(Provider::Native)?)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_empty_meshes() -> Result {
    empty_meshes(Provider::Native)
}

#[test]
fn null_empty_meshes() -> Result {
    empty_meshes(Provider::Null)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_indirect_draws() -> Result {
    indirect_draws(&mut device(Provider::Native)?)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_compute_then_draw() -> Result {
    compute_then_draw(&mut device(Provider::Native)?)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_target_lists() -> Result {
    target_lists(&mut device(Provider::Native)?)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_strip_formats() -> Result {
    strip_formats(&mut device(Provider::Native)?)
}
