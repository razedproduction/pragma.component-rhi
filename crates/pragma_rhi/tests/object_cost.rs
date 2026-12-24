//! S2d object benchmark: many objects drawn by the native provider and by wgpu on the same
//! Vulkan adapter, from the same SPIR-V, through the public facade only. Run it through
//! `tools/object_cost.py`, which starts several processes and can alternate two checkouts:
//!
//! ```text
//! PRAGMA_OBJECT_ROUNDS=3 cargo test --release -p pragma_rhi --all-features \
//!   --test object_cost -- --ignored --exact measure --nocapture
//! ```
//!
//! **Scene.** 1000 or 10000 objects, each one of 128 meshes of 153 vertices (48 bytes: position,
//! normal, tangent, uv) and 256 triangles in one shared vertex and one shared index buffer, and
//! one of 16 materials: its own mipmapped 128x128 texture and uniform range, and one of 4
//! pipelines. 1280x720, one colour target, 32-bit depth. Nothing is presented.
//!
//! | variant | what changes between draws |
//! |---|---|
//! | `change` | objects in no order: pipeline and material group as they come, and for every draw the object group with another dynamic offset |
//! | `sorted` | sorted by material: groups change 16 times; an object's data is a per-instance vertex attribute picked by `first_instance` |
//! | `update` | `sorted`, and every object's data is written with `write_buffer` in every frame |
//! | `instanced` | one draw of one mesh and one material with an instance per object: another picture, the lower bound of host cost |
//!
//! **Windows**, in milliseconds, the same code around both providers. One frame is recorded,
//! submitted and waited for before the next starts, so nothing overlaps. A variant runs in
//! bursts of 3 measured frames after 3 that are not: a submission also resets command memory
//! that an earlier frame filled, up to 3 frames back, and that must be the same variant's.
//!
//! - `write`: the `write_buffer` call of `update`; 0 elsewhere.
//! - `record`: from `CommandEncoder::new` to `finish`. This is the facade's own list and the
//!   same code for both providers.
//! - `submit`: the `submit_ref` call: validation, the driver's command recording and the queue
//!   submission. Of it, `validate` is the facade's check and `execute` the provider (from
//!   `PassTimes::cpu`).
//! - `wait`: the `wait` call after it.
//! - `frame`: from before `write` until `wait` returned.
//! - `gpu`: the render pass between its two timestamps. Native writes the first before the
//!   pass and its image barriers, wgpu with the beginning of the pass; both write the second
//!   at its end. The clock is the device's.
//!
//! Reading timestamps and checking pictures is outside every window. `memory` is
//! `Device::memory_report`, which only wgpu has.
//!
//! **Equality.** Each variant's picture is read from both devices before anything is measured.
//! They agree when no channel of any pixel differs by more than one step of 255, except in at
//! most one pixel of a thousand, where the two translations of the shader may round a
//! triangle's edge to the other side. The numbers found are printed.
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use core::num::NonZeroU64;
use pragma_rhi::*;
use std::error::Error;
use std::time::Instant;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const OBJECTS_SPV: &[u8] = include_bytes!("shaders/objects.spv");
const COUNTS: [usize; 2] = [1000, 10_000];
/// Frames of one variant on one provider in a row: first unmeasured ones, then the measured.
const LEAD: usize = 3;
const BURST: usize = 3;
const TARGET: Extent3d = Extent3d {
    width: 1280,
    height: 720,
    depth_or_array_layers: 1,
};

const MATERIALS: usize = 16;
const PIPELINES: usize = 4;
const MESHES: usize = 128;
const RINGS: usize = 8;
const SEGMENTS: usize = 16;
const VERTICES: usize = (RINGS + 1) * (SEGMENTS + 1);
const INDICES: usize = RINGS * SEGMENTS * 6;
const VERTEX_FLOATS: usize = 12;
const TEXTURE_SIDE: u32 = 128;
const MIPS: u32 = 8;
/// Three rows of an affine transform and a tint.
const OBJECT_FLOATS: usize = 16;
/// The distance of two objects or materials in a uniform buffer.
const STRIDE: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Variant {
    Change,
    Sorted,
    Update,
    Instanced,
}

impl Variant {
    const ALL: [Self; 4] = [Self::Change, Self::Sorted, Self::Update, Self::Instanced];

    const fn name(self) -> &'static str {
        match self {
            Self::Change => "change",
            Self::Sorted => "sorted",
            Self::Update => "update",
            Self::Instanced => "instanced",
        }
    }
}

// ---- The scene as data ------------------------------------------------------------------

/// A small fixed generator: the same scene in every process.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// In `low..high`.
    fn between(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * ((self.next() >> 8) as f32 / 16_777_216.0)
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Spheres with a different wave each. Every value is made on the host, once.
fn meshes() -> (Vec<u8>, Vec<u8>) {
    let mut vertices = Vec::with_capacity(MESHES * VERTICES * VERTEX_FLOATS);
    for mesh in 0..MESHES {
        for ring in 0..=RINGS {
            for segment in 0..=SEGMENTS {
                let (v, u) = (ring as f32 / RINGS as f32, segment as f32 / SEGMENTS as f32);
                let (theta, phi) = (v * core::f32::consts::PI, u * core::f32::consts::TAU);
                let n = [
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ];
                let wave = (phi * (2 + mesh % 5) as f32).cos() * theta.sin();
                let r = 1.0 + 0.15 * wave * (1 + mesh % 3) as f32 / 3.0;
                vertices.extend(n.map(|c| c * r));
                vertices.extend(n);
                vertices.extend([-phi.sin(), 0.0, phi.cos(), 1.0]);
                vertices.extend([u * 2.0, v]);
            }
        }
    }
    let mut indices = Vec::with_capacity(MESHES * INDICES * 2);
    for _ in 0..MESHES {
        for ring in 0..RINGS {
            for segment in 0..SEGMENTS {
                let a = (ring * (SEGMENTS + 1) + segment) as u16;
                let b = a + SEGMENTS as u16 + 1;
                for i in [a, a + 1, b, b, a + 1, b + 1] {
                    indices.extend(i.to_le_bytes());
                }
            }
        }
    }
    (bytes(&vertices), indices)
}

#[derive(Clone, Copy)]
struct Object {
    mesh: usize,
    material: usize,
    data: [f32; OBJECT_FLOATS],
}

/// Objects in a box before the camera, in no order of material or mesh.
fn objects(count: usize) -> Vec<Object> {
    let mut rng = Rng(0x9E37_79B9);
    let size = 9.0 / (count as f32).sqrt();
    (0..count)
        .map(|_| {
            let (mesh, material) = (
                (rng.next() >> 8) as usize % MESHES,
                (rng.next() >> 8) as usize % MATERIALS,
            );
            let scale = size * rng.between(0.6, 1.2);
            let (sin, cos) = rng.between(0.0, core::f32::consts::TAU).sin_cos();
            let at = [
                rng.between(-8.0, 8.0),
                rng.between(-4.5, 4.5),
                rng.between(-4.0, 4.0),
            ];
            let tint = [0; 3].map(|_| rng.between(0.5, 1.0));
            Object {
                mesh,
                material,
                data: [
                    scale * cos,
                    0.0,
                    scale * sin,
                    at[0],
                    0.0,
                    scale,
                    0.0,
                    at[1],
                    -scale * sin,
                    0.0,
                    scale * cos,
                    at[2],
                    tint[0],
                    tint[1],
                    tint[2],
                    1.0,
                ],
            }
        })
        .collect()
}

/// By pipeline, then material.
fn sorted(objects: &[Object]) -> Vec<Object> {
    let mut list = objects.to_vec();
    list.sort_by_key(|o| (o.material % PIPELINES, o.material, o.mesh));
    list
}

fn packed(objects: &[Object]) -> Vec<u8> {
    objects.iter().flat_map(|o| bytes(&o.data)).collect()
}

/// `size` bytes every [`STRIDE`] bytes.
fn spread<'a>(items: impl Iterator<Item = &'a [f32]>) -> Vec<u8> {
    items
        .flat_map(|item| {
            let mut block = bytes(item);
            block.resize(STRIDE, 0);
            block
        })
        .collect()
}

/// A mip chain of a texture whose four channels depend on `seed`; each texel of a smaller mip
/// is the average of four.
fn texture_mips(seed: u32) -> Vec<Vec<u8>> {
    let mut rng = Rng(0x1234_5677 ^ (seed << 8));
    let (period, low) = (4 + seed % 13, 64 + (seed * 11) % 96);
    let side = TEXTURE_SIDE;
    let first: Vec<u8> = (0..side * side)
        .flat_map(|i| {
            let (x, y) = (i % side, i / side);
            let on = ((x / period) ^ (y / period)) & 1 == 1;
            let noise = (rng.next() >> 24) / 8;
            let value = if on { 220 } else { low } + noise;
            [value as u8, (value * 3 / 4) as u8, (255 - value) as u8, 255]
        })
        .collect();
    let mut mips = vec![first];
    for level in 1..MIPS {
        let side = (TEXTURE_SIDE >> level) as usize;
        let above = &mips[level as usize - 1];
        let texel = |x: usize, y: usize, c: usize| u32::from(above[(y * side * 2 + x) * 4 + c]);
        let next = (0..side * side * 4)
            .map(|i| {
                let (x, y, c) = (i / 4 % side * 2, i / 4 / side * 2, i % 4);
                let sum = texel(x, y, c)
                    + texel(x + 1, y, c)
                    + texel(x, y + 1, c)
                    + texel(x + 1, y + 1, c);
                (sum / 4) as u8
            })
            .collect();
        mips.push(next);
    }
    mips
}

/// Column-major: a perspective camera at z = 12 looking along -z, depth in 0..1.
fn frame_uniform() -> Vec<u8> {
    let (near, far, eye) = (1.0f32, 30.0f32, 12.0f32);
    let focal = 1.6f32;
    let a = far / (near - far);
    let mut m = [0.0f32; 20];
    m[0] = focal * 720.0 / 1280.0;
    m[5] = focal;
    m[10] = a;
    m[11] = -1.0;
    m[14] = a * (near - eye);
    m[15] = eye;
    // A direction of length one, then the ambient part.
    m[16..].copy_from_slice(&[0.48, 0.6, 0.64, 0.25]);
    bytes(&m)
}

// ---- The scene on a device --------------------------------------------------------------

fn buffer(d: &mut Device, usage: BufferUsages, data: &[u8]) -> Result<Buffer> {
    let id = d.create_buffer(&BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage: usage | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(id, 0, data)?;
    Ok(id)
}

const fn uniform(has_dynamic_offset: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset,
        min_binding_size: None,
    }
}

fn range(buffer: Buffer, offset: usize, size: u64) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: offset as u64,
        size: NonZeroU64::new(size),
    })
}

fn layout_of(
    d: &mut Device,
    visibility: ShaderStages,
    types: &[BindingType],
) -> Result<BindGroupLayout> {
    let entries: Vec<_> = (0u32..)
        .zip(types)
        .map(|(binding, ty)| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: *ty,
        })
        .collect();
    Ok(d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?)
}

fn group_of(
    d: &mut Device,
    layout: BindGroupLayout,
    resources: &[BindingResource],
) -> Result<BindGroup> {
    let entries: Vec<_> = (0u32..)
        .zip(resources)
        .map(|(binding, resource)| BindGroupEntry {
            binding,
            resource: *resource,
        })
        .collect();
    Ok(d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?)
}

fn target(d: &mut Device, format: TextureFormat) -> Result<(Texture, TextureView)> {
    let depth = format == TextureFormat::Depth32Float;
    let texture = d.create_texture(&TextureDescriptor {
        size: TARGET,
        format,
        usage: if depth {
            TextureUsages::RENDER_ATTACHMENT
        } else {
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC
        },
        ..Default::default()
    })?;
    let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
    Ok((texture, view))
}

/// What every object count shares on one device.
struct Assets {
    color: Texture,
    color_view: TextureView,
    depth_view: TextureView,
    vertices: Buffer,
    indices: Buffer,
    frame: BindGroup,
    materials: Vec<BindGroup>,
    object_layout: BindGroupLayout,
    /// With the object in a uniform range, and in instance attributes.
    by_uniform: Vec<RenderPipeline>,
    by_instance: Vec<RenderPipeline>,
}

impl Assets {
    fn new(d: &mut Device) -> Result<Self> {
        let (color, color_view) = target(d, TextureFormat::Rgba8Unorm)?;
        let (_, depth_view) = target(d, TextureFormat::Depth32Float)?;
        let (vertices, indices) = meshes();
        let vertices = buffer(d, BufferUsages::VERTEX, &vertices)?;
        let indices = buffer(d, BufferUsages::INDEX, &indices)?;

        let frame_layout = layout_of(d, ShaderStages::VERTEX_FRAGMENT, &[uniform(false)])?;
        let data = frame_uniform();
        let camera = buffer(d, BufferUsages::UNIFORM, &data)?;
        let frame = group_of(d, frame_layout, &[range(camera, 0, data.len() as u64)])?;

        let material_layout = layout_of(
            d,
            ShaderStages::FRAGMENT,
            &[
                uniform(false),
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingType::Sampler(SamplerBindingType::Filtering),
            ],
        )?;
        let materials = Self::materials(d, material_layout)?;

        let object_layout = layout_of(d, ShaderStages::VERTEX, &[uniform(true)])?;
        let words: Vec<u32> = OBJECTS_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let module = d.create_shader_module(&ShaderModuleDescriptor {
            label: Some("objects"),
            source: ShaderSource::SpirV(&words),
        })?;
        let sets = [frame_layout, material_layout, object_layout];
        let mut pipelines = |instanced: bool| -> Result<Vec<RenderPipeline>> {
            let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: if instanced { &sets[..2] } else { &sets },
            })?;
            (0..PIPELINES)
                .map(|i| Self::pipeline(d, layout, module, instanced, i))
                .collect()
        };
        Ok(Self {
            color,
            color_view,
            depth_view,
            vertices,
            indices,
            frame,
            materials,
            object_layout,
            by_uniform: pipelines(false)?,
            by_instance: pipelines(true)?,
        })
    }

    fn materials(d: &mut Device, layout: BindGroupLayout) -> Result<Vec<BindGroup>> {
        let values: Vec<[f32; 8]> = (0..MATERIALS)
            .map(|m| {
                let t = m as f32 / MATERIALS as f32;
                [1.0 - 0.5 * t, 0.6, 0.4 + 0.6 * t, 1.0, 0.8, 0.3, 0.0, 0.0]
            })
            .collect();
        let uniforms = spread(values.iter().map(<[f32; 8]>::as_slice));
        let uniforms = buffer(d, BufferUsages::UNIFORM, &uniforms)?;
        let sampler = d.create_sampler(&SamplerDescriptor {
            address_mode_u: AddressMode::Repeat,
            address_mode_v: AddressMode::Repeat,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..Default::default()
        })?;
        let mut groups = Vec::new();
        for m in 0..MATERIALS {
            let texture = d.create_texture(&TextureDescriptor {
                size: Extent3d {
                    width: TEXTURE_SIDE,
                    height: TEXTURE_SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: MIPS,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                ..Default::default()
            })?;
            for (level, texels) in (0u32..).zip(texture_mips(m as u32)) {
                let side = TEXTURE_SIDE >> level;
                d.upload_texture(
                    TexelCopyTextureInfo {
                        mip_level: level,
                        ..TexelCopyTextureInfo::new(texture)
                    },
                    &texels,
                    TexelCopyBufferLayout::default(),
                    Extent3d {
                        width: side,
                        height: side,
                        depth_or_array_layers: 1,
                    },
                )?;
            }
            let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
            groups.push(group_of(
                d,
                layout,
                &[
                    range(uniforms, m * STRIDE, 32),
                    BindingResource::TextureView(view),
                    BindingResource::Sampler(sampler),
                ],
            )?);
        }
        Ok(groups)
    }

    fn pipeline(
        d: &mut Device,
        layout: PipelineLayout,
        module: ShaderModule,
        instanced: bool,
        index: usize,
    ) -> Result<RenderPipeline> {
        let attribute = |shader_location, format, offset| VertexAttribute {
            format,
            offset,
            shader_location,
        };
        let vertex = [
            attribute(0, VertexFormat::Float32x3, 0),
            attribute(1, VertexFormat::Float32x3, 12),
            attribute(2, VertexFormat::Float32x4, 24),
            attribute(3, VertexFormat::Float32x2, 40),
        ];
        let instance = [4, 5, 6, 7]
            .map(|at: u32| attribute(at, VertexFormat::Float32x4, u64::from(at - 4) * 16));
        let buffers = [
            VertexBufferLayout {
                array_stride: (VERTEX_FLOATS * 4) as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: &vertex,
            },
            VertexBufferLayout {
                array_stride: (OBJECT_FLOATS * 4) as u64,
                step_mode: VertexStepMode::Instance,
                attributes: &instance,
            },
        ];
        Ok(d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module,
                entry_point: Some(if instanced {
                    "vs_instance"
                } else {
                    "vs_uniform"
                }),
                buffers: if instanced { &buffers } else { &buffers[..1] },
            },
            primitive: PrimitiveState {
                cull_mode: (index < 2).then_some(Face::Back),
                ..PrimitiveState::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module,
                entry_point: Some(if index.is_multiple_of(2) {
                    "fs_lit"
                } else {
                    "fs_bump"
                }),
                targets: &[Some(TextureFormat::Rgba8Unorm.into())],
            }),
        })?)
    }
}

/// The objects of one count on one device.
struct Scene {
    objects: Vec<Object>,
    sorted: Vec<Object>,
    /// `sorted` as the bytes of `instances`.
    data: Vec<u8>,
    instances: Buffer,
    group: BindGroup,
}

impl Scene {
    fn new(d: &mut Device, assets: &Assets, count: usize) -> Result<Self> {
        let objects = objects(count);
        let sorted = sorted(&objects);
        let data = packed(&sorted);
        let instances = buffer(d, BufferUsages::VERTEX, &data)?;
        let uniforms = spread(objects.iter().map(|o| o.data.as_slice()));
        let uniforms = buffer(d, BufferUsages::UNIFORM, &uniforms)?;
        let size = (OBJECT_FLOATS * 4) as u64;
        let group = group_of(d, assets.object_layout, &[range(uniforms, 0, size)])?;
        Ok(Self {
            objects,
            sorted,
            data,
            instances,
            group,
        })
    }

    /// Records the pass of a variant, setting only what changed, as a renderer does.
    fn record(&self, assets: &Assets, variant: Variant) -> CommandBuffer {
        let mut encoder = CommandEncoder::new(Some(variant.name()));
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                assets.color_view,
                Color::new(0.02, 0.03, 0.05, 1.0),
            ))],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: assets.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..RenderPassDescriptor::default()
        });
        pass.set_vertex_buffer(0, assets.vertices, 0, None);
        pass.set_index_buffer(assets.indices, IndexFormat::Uint16, 0, None);
        pass.set_bind_group(0, assets.frame, &[]);
        let mesh = |mesh: usize| {
            let first = (mesh * INDICES) as u32;
            (first..first + INDICES as u32, (mesh * VERTICES) as i32)
        };
        let uniform = variant == Variant::Change;
        let (list, pipelines) = if uniform {
            (&self.objects, &assets.by_uniform)
        } else {
            pass.set_vertex_buffer(1, self.instances, 0, None);
            (&self.sorted, &assets.by_instance)
        };
        if variant == Variant::Instanced {
            let (indices, base) = mesh(0);
            pass.set_pipeline(pipelines[0]);
            pass.set_bind_group(1, assets.materials[0], &[]);
            pass.draw_indexed(indices, base, 0..list.len() as u32);
            pass.end();
            return encoder.finish();
        }
        let (mut pipeline, mut material) = (None, None);
        for (at, object) in (0u32..).zip(list) {
            let wanted = object.material % PIPELINES;
            if pipeline.replace(wanted) != Some(wanted) {
                pass.set_pipeline(pipelines[wanted]);
            }
            if material.replace(object.material) != Some(object.material) {
                pass.set_bind_group(1, assets.materials[object.material], &[]);
            }
            let (indices, base) = mesh(object.mesh);
            let instance = if uniform {
                pass.set_bind_group(2, self.group, &[at * STRIDE as u32]);
                0
            } else {
                at
            };
            pass.draw_indexed(indices, base, instance..instance + 1);
        }
        pass.end();
        encoder.finish()
    }
}

// ---- Devices ----------------------------------------------------------------------------

struct Gpu {
    name: &'static str,
    device: Device,
    assets: Assets,
    scenes: Vec<Scene>,
    timed: bool,
    report: PassTimes,
}

/// The milliseconds of one frame.
#[derive(Clone, Copy, Default)]
struct Times {
    write: f64,
    record: f64,
    submit: f64,
    validate: f64,
    execute: f64,
    wait: f64,
    frame: f64,
    gpu: Option<f64>,
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

impl Gpu {
    fn new(name: &'static str, adapter: &Adapter, counts: &[usize]) -> Result<Self> {
        let info = adapter.info();
        println!(
            "adapter provider={name} name=\"{}\" vendor={:#06x} type={:?}",
            info.name, info.vendor, info.device_type
        );
        let timestamps = adapter.features() & DeviceFeatures::PASS_TIMESTAMPS;
        let mut device =
            adapter.request_device_with_features(&DeviceDescriptor::default(), timestamps)?;
        let timed = device.enable_pass_timing(&PassTimingDescriptor::default())?
            != TimestampSupport::Unsupported;
        println!("timestamps provider={name} supported={timed}");
        let assets = Assets::new(&mut device)?;
        let scenes = counts
            .iter()
            .map(|n| Scene::new(&mut device, &assets, *n))
            .collect::<Result<Vec<_>>>()?;
        device.flush_uploads()?;
        device.wait_idle()?;
        let mut gpu = Self {
            name,
            device,
            assets,
            scenes,
            timed,
            report: PassTimes::default(),
        };
        while gpu.device.poll_pass_times(&mut gpu.report)? {}
        Ok(gpu)
    }

    fn frame(&mut self, scene: usize, variant: Variant) -> Result<Times> {
        let scene = &self.scenes[scene];
        let d = &mut self.device;
        let mut times = Times::default();
        let start = Instant::now();
        if variant == Variant::Update {
            d.write_buffer(scene.instances, 0, &scene.data)?;
            times.write = ms(start);
        }
        let mark = Instant::now();
        let commands = [scene.record(&self.assets, variant)];
        times.record = ms(mark);
        let mark = Instant::now();
        let done = d.submit_ref(&commands)?;
        times.submit = ms(mark);
        let mark = Instant::now();
        d.wait(done)?;
        times.wait = ms(mark);
        times.frame = ms(start);
        // The report of this frame, outside the windows.
        while self.report.submission() != Some(done) {
            if !d.poll_pass_times(&mut self.report)? {
                std::thread::yield_now();
            }
        }
        let cpu = self.report.cpu();
        times.validate = cpu.validate.as_secs_f64() * 1e3;
        times.execute = cpu.execute.as_secs_f64() * 1e3;
        times.gpu = match self.report.passes().first().map(|p| p.time) {
            Some(PassTime::Measured(time)) if self.timed => Some(time.as_secs_f64() * 1e3),
            _ => None,
        };
        Ok(times)
    }

    fn picture(&mut self, scene: usize, variant: Variant) -> Result<Vec<u8>> {
        self.frame(scene, variant)?;
        Ok(self
            .device
            .read_texture(TexelCopyTextureInfo::new(self.assets.color), TARGET)?)
    }
}

/// The compiled hardware providers on one Vulkan adapter: native's first, and wgpu's of the
/// same vendor and device.
fn gpus(counts: &[usize]) -> Result<Vec<Gpu>> {
    let mut found: Vec<Gpu> = Vec::new();
    let mut same: Option<AdapterInfo> = None;
    for (name, provider, compiled) in [
        ("native", Provider::Native, cfg!(feature = "native")),
        ("wgpu", Provider::Wgpu, cfg!(feature = "wgpu")),
    ] {
        if !compiled {
            continue;
        }
        let instance = Instance::try_new(
            &InstanceDescriptor {
                backends: Backends::VULKAN,
                ..Default::default()
            },
            provider,
        )?;
        let adapter = instance
            .try_adapters()?
            .into_iter()
            .find(|a| {
                let info = a.info();
                same.as_ref()
                    .is_none_or(|s| (s.vendor, s.device) == (info.vendor, info.device))
            })
            .ok_or("no adapter")?;
        same.get_or_insert_with(|| adapter.info().clone());
        found.push(Gpu::new(name, &adapter, counts)?);
    }
    if found.is_empty() {
        return Err("no hardware provider is compiled".into());
    }
    Ok(found)
}

// ---- Measurement ------------------------------------------------------------------------

/// Blocks of the target, `BLOCK` pixels a side.
const BLOCK: usize = 40;

/// The mean colour of every block, which does not depend on where a rasterizer puts an edge.
fn blocks(picture: &[u8]) -> Vec<u8> {
    let (pixels, _) = picture.as_chunks::<4>();
    let (width, height) = (TARGET.width as usize, TARGET.height as usize);
    let mut means = Vec::new();
    for top in (0..height).step_by(BLOCK) {
        for left in (0..width).step_by(BLOCK) {
            for channel in 0..3 {
                let sum: usize = (0..BLOCK * BLOCK)
                    .map(|i| (top + i / BLOCK) * width + left + i % BLOCK)
                    .map(|at| pixels[at])
                    .map(|pixel: [u8; 4]| usize::from(pixel[channel]))
                    .sum();
                means.push(((sum + BLOCK * BLOCK / 2) / (BLOCK * BLOCK)) as u8);
            }
        }
    }
    means
}

/// The blocks of the scene of 200 objects are those both providers drew on lavapipe on
/// 2026-12-24, before wgpu was removed (DECISIONS.md #83), within two steps of 255 on any
/// adapter. `PRAGMA_BLESS=1` writes the file instead.
fn check_expected(variant: Variant, picture: &[u8]) -> Result {
    let name = match variant {
        Variant::Instanced => "objects-instanced.bin",
        _ => "objects.bin",
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/expected");
    let found = blocks(picture);
    if std::env::var_os("PRAGMA_BLESS").is_some() {
        return Ok(std::fs::write(path.join(name), found)?);
    }
    let expected = std::fs::read(path.join(name))?;
    assert_eq!(found.len(), expected.len());
    let steps = found.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
    let largest = steps.max().unwrap_or(0);
    println!("expected variant={} largest={largest}", variant.name());
    assert!(largest <= 2, "{variant:?} is not the expected picture");
    Ok(())
}

/// Every variant's picture is drawn, and is the same from every provider (see the header).
fn compare(gpus: &mut [Gpu], scene: usize, count: usize) -> Result {
    for variant in Variant::ALL {
        let pictures = gpus
            .iter_mut()
            .map(|g| g.picture(scene, variant))
            .collect::<Result<Vec<_>>>()?;
        if count == 200 {
            for picture in &pictures {
                check_expected(variant, picture)?;
            }
        }
        let first = pictures.first().ok_or("no picture")?;
        let (pixels, _) = first.as_chunks::<4>();
        let covered = pixels.iter().filter(|p| **p != pixels[0]).count();
        assert!(
            covered * 20 > pixels.len(),
            "{variant:?} drew {covered} pixels"
        );
        for other in pictures.iter().skip(1) {
            let (others, _) = other.as_chunks::<4>();
            assert_eq!(others.len(), pixels.len());
            let (mut unequal, mut far, mut largest) = (0, 0, 0);
            for (a, b) in pixels.iter().zip(others) {
                let step = (0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0);
                unequal += usize::from(step > 0);
                far += usize::from(step > 1);
                largest = largest.max(step);
            }
            println!(
                "picture objects={count} variant={} covered={covered} unequal={unequal} \
                 over_one_step={far} largest={largest}",
                variant.name()
            );
            assert!(
                far * 1000 <= pixels.len(),
                "{variant:?}: the pictures differ"
            );
        }
    }
    Ok(())
}

fn quartiles(mut values: Vec<f64>) -> String {
    values.sort_by(f64::total_cmp);
    let at = |part: usize| values.get((values.len().max(1) - 1) * part / 4);
    match (at(2), at(1), at(3)) {
        (Some(mid), Some(low), Some(high)) => format!("{mid:.4}:{low:.4}:{high:.4}"),
        _ => "unsupported".into(),
    }
}

/// Every round runs a burst of each variant on each provider, and the provider that goes first
/// alternates, so a clock that drifts reaches all of them alike.
fn rounds(gpus: &mut [Gpu], counts: &[usize], rounds: usize) -> Result {
    let mut samples = vec![Vec::new(); gpus.len() * counts.len() * Variant::ALL.len()];
    for scene in 0..counts.len() {
        for round in 0..rounds {
            for (v, variant) in Variant::ALL.into_iter().enumerate() {
                for step in 0..gpus.len() {
                    let g = (step + round + v) % gpus.len();
                    for at in 0..LEAD + BURST {
                        let times = gpus[g].frame(scene, variant)?;
                        if at >= LEAD {
                            samples[(g * counts.len() + scene) * Variant::ALL.len() + v]
                                .push(times);
                        }
                    }
                }
            }
        }
    }
    let mut samples = samples.into_iter();
    for gpu in gpus {
        for count in counts {
            for variant in Variant::ALL {
                let list: Vec<Times> = samples.next().ok_or("no samples")?;
                let column =
                    |f: &dyn Fn(&Times) -> f64| quartiles(list.iter().map(f).collect::<Vec<_>>());
                println!(
                    "cost provider={} objects={count} variant={} write={} record={} submit={} \
                     validate={} execute={} wait={} frame={} gpu={}",
                    gpu.name,
                    variant.name(),
                    column(&|t| t.write),
                    column(&|t| t.record),
                    column(&|t| t.submit),
                    column(&|t| t.validate),
                    column(&|t| t.execute),
                    column(&|t| t.wait),
                    column(&|t| t.frame),
                    quartiles(list.iter().filter_map(|t| t.gpu).collect()),
                );
            }
        }
        match gpu.device.memory_report() {
            Some(m) => println!(
                "memory provider={} live_kib={} reserved_kib={} allocations={} blocks={}",
                gpu.name,
                m.allocated / 1024,
                m.reserved / 1024,
                m.allocations,
                m.blocks
            ),
            None => println!("memory provider={} unsupported", gpu.name),
        }
    }
    Ok(())
}

#[test]
#[ignore = "measurement: run through tools/object_cost.py"]
fn measure() -> Result {
    let asked = std::env::var("PRAGMA_OBJECT_ROUNDS").ok();
    // `--include-ignored` runs without the variable: one small round, so that the pictures
    // are compared, also under validation.
    let (counts, count): (&[usize], usize) = match &asked {
        Some(n) => (&COUNTS, n.parse::<usize>()?.max(1)),
        None => (&[200], 1),
    };
    let mut gpus = gpus(counts)?;
    for (scene, objects) in counts.iter().enumerate() {
        compare(&mut gpus, scene, *objects)?;
    }
    rounds(&mut gpus, counts, count)
}

/// What the benchmark submits is valid and complete, on the null provider: every variant but
/// `instanced` draws every object once with its own mesh, material and data.
#[test]
fn null_accepts_every_variant() -> Result {
    let adapter = Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0);
    let mut gpu = Gpu::new("null", &adapter, &[300])?;
    for variant in Variant::ALL {
        let times = gpu.frame(0, variant)?;
        assert_eq!(times.gpu, None);
        assert!(times.frame >= times.submit);
    }
    let scene = &gpu.scenes[0];
    let key = |o: &Object| (o.mesh, o.material, o.data.map(f32::to_bits));
    let (mut a, mut b): (Vec<_>, Vec<_>) = (
        scene.objects.iter().map(key).collect(),
        scene.sorted.iter().map(key).collect(),
    );
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
    let changes = |list: &[Object]| {
        1 + list
            .windows(2)
            .filter(|w| w[0].material != w[1].material)
            .count()
    };
    assert_eq!(changes(&scene.sorted), MATERIALS);
    assert!(changes(&scene.objects) > scene.objects.len() / 2);
    Ok(())
}
