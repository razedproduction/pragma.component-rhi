//! One coloured quad that can be placed anywhere on a target: what the window tests and the
//! `rhi_window` example draw. The modules are trusted ones of the native registry, which wgpu
//! takes as SPIR-V.
#![allow(dead_code, clippy::missing_docs_in_private_items)]

use pragma_rhi::*;

pub struct Quad {
    pipeline: RenderPipeline,
    uniform: Buffer,
    group: BindGroup,
    vertices: Buffer,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl Quad {
    /// A quad for targets of `format`.
    pub fn new(d: &mut Device, format: TextureFormat) -> Result<Self, RhiError> {
        let vs = include_bytes!("../../../pragma_rhi_vk/shaders/colorUniformVS.spv");
        let ps = include_bytes!("../../../pragma_rhi_vk/shaders/colorPS.spv");
        let mut buffer = |size, usage| {
            d.create_buffer(&BufferDescriptor {
                label: Some("quad"),
                size,
                usage: usage | BufferUsages::COPY_DST,
            })
        };
        let uniform = buffer(80, BufferUsages::UNIFORM)?;
        let vertices = buffer(6 * 28, BufferUsages::VERTEX)?;
        let mut data = Vec::new();
        for (x, y) in [
            (-0.5, -0.5),
            (0.5, -0.5),
            (0.5, 0.5),
            (-0.5, -0.5),
            (0.5, 0.5),
            (-0.5, 0.5),
        ] {
            data.extend(floats(&[x, y, 0.0, 1.0, 0.5 + x, 0.5 + y, 1.0]));
        }
        d.write_buffer(vertices, 0, &data)?;
        let bindings = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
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
            bindings,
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
            bind_group_layouts: &[bindings],
        })?;
        let mut module = |bytes: &[u8]| {
            d.create_shader_module(&ShaderModuleDescriptor {
                label: None,
                source: ShaderSource::SpirV(&words(bytes)),
            })
        };
        let (vertex, fragment) = (module(vs)?, module(ps)?);
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("quad"),
            layout,
            vertex: VertexState {
                module: vertex,
                entry_point: None,
                buffers: &[VertexBufferLayout {
                    array_stride: 28,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &[
                        VertexAttribute {
                            format: VertexFormat::Float32x3,
                            offset: 0,
                            shader_location: 0,
                        },
                        VertexAttribute {
                            format: VertexFormat::Float32x4,
                            offset: 12,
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
                targets: &[Some(format.into())],
            }),
        })?;
        Ok(Self {
            pipeline,
            uniform,
            group,
            vertices,
        })
    }

    /// Put the quad's centre at `x`, `y` of the target's -1..1 for the submissions after this.
    pub fn place(&self, d: &mut Device, x: f32, y: f32) -> Result<(), RhiError> {
        // The shader's own rotation undone, and the place as the fourth column.
        let mut data = [
            0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            1.0, //
            1.0, 1.0, 1.0, 1.0,
        ];
        data[12..14].copy_from_slice(&[x, y]);
        d.write_buffer(self.uniform, 0, &floats(&data))
    }

    /// A pass that clears `view` to `clear`, or keeps it, and draws the quad.
    pub fn draw(&self, encoder: &mut CommandEncoder, view: TextureView, clear: Option<Color>) {
        let ops = Operations {
            load: clear.map_or(LoadOp::Load, LoadOp::Clear),
            store: StoreOp::Store,
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops,
            })],
            ..RenderPassDescriptor::default()
        });
        pass.set_pipeline(self.pipeline);
        pass.set_bind_group(0, self.group, &[]);
        pass.set_vertex_buffer(0, self.vertices, 0, None);
        pass.draw(0..6, 0..1);
        pass.end();
    }
}
