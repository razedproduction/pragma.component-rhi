//! What shaders may do since the renderer asked for it: read single samples (DECISIONS.md #95),
//! bound the depth they write (#96), unpack halves (#97), ask an array for its layers (#98), and read
//! a depth texture that they also compare with (#110).
//! The shaders are Slang's. Null runs the same programs without executing a shader.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
#[path = "common/wgsl.rs"]
mod wgsl;

use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

macro_rules! shader {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("shaders/reads/", $name, ".spv")) as &[u8],
        )
    };
    (shadows $name:literal) => {
        (
            $name,
            include_bytes!(concat!("shaders/shadows/", $name, ".spv")) as &[u8],
        )
    };
}
type Entry = (&'static str, &'static [u8]);

const SIDE: u32 = 4;
const SIZE: Extent3d = Extent3d {
    width: SIDE,
    height: SIDE,
    depth_or_array_layers: 1,
};
/// The clear value of the color targets.
const NOTHING: f64 = 0.5;

/// Covers the target once for each instance, with a depth and a color of its own.
const WRITER: &str = "
struct Out { @builtin(position) at: vec4f, @location(0) color: vec4f }
@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
    let x = f32(v & 1u) * 4.0 - 1.0;
    let y = f32(v & 2u) * 2.0 - 1.0;
    let n = f32(i + 1u);
    return Out(vec4f(x, y, n / 8.0, 1.0), vec4f(n / 8.0, 1.0 - n / 8.0, f32(i % 2u), 1.0));
}
@fragment fn fs(in: Out) -> @location(0) vec4f { return in.color; }
";

fn sample_depth(sample: u32) -> f32 {
    (sample + 1) as f32 / 8.0
}
fn sample_color(sample: u32) -> [f32; 4] {
    let n = sample_depth(sample);
    [n, 1.0 - n, (sample % 2) as f32, 1.0]
}

struct Bench {
    device: Device,
    native: bool,
    empty: PipelineLayout,
}

impl Bench {
    fn new(provider: Provider) -> Result<Self> {
        let instance = Instance::try_new(&InstanceDescriptor::default(), provider)?;
        let adapter = instance.try_adapters()?.into_iter().next();
        let adapter = adapter.ok_or("no adapter")?;
        let mut device = adapter.request_device(&DeviceDescriptor::default())?;
        let empty = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
        Ok(Self {
            device,
            native: provider == Provider::Native,
            empty,
        })
    }

    fn module(&mut self, words: &[u32]) -> Result<ShaderModule> {
        Ok(self.device.create_shader_module(&ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::SpirV(words),
        })?)
    }

    fn slang(&mut self, entry: Entry) -> Result<(ShaderModule, &'static str)> {
        let words: Vec<u32> = entry
            .1
            .as_chunks()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        Ok((self.module(&words)?, entry.0))
    }

    fn buffer(&mut self, data: &[u8]) -> Result<Buffer> {
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size: data.len() as u64,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        self.device.write_buffer(buffer, 0, data)?;
        Ok(buffer)
    }

    fn floats(&mut self, buffer: Buffer, count: usize) -> Result<Vec<[f32; 4]>> {
        let bytes = self.device.read_buffer(buffer, 0, count as u64 * 16)?;
        let words: Vec<_> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        Ok(words.as_chunks().0.to_vec())
    }

    /// A layout, a pipeline layout of it, and a group.
    fn bind(
        &mut self,
        visibility: ShaderStages,
        entries: &[(u32, BindingType, BindingResource)],
    ) -> std::result::Result<(PipelineLayout, BindGroup), RhiError> {
        let types: Vec<_> = entries
            .iter()
            .map(|(binding, ty, _)| BindGroupLayoutEntry {
                binding: *binding,
                visibility,
                ty: *ty,
            })
            .collect();
        let layout = self
            .device
            .create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: None,
                entries: &types,
            })?;
        let resources: Vec<_> = entries
            .iter()
            .map(|(binding, _, resource)| BindGroupEntry {
                binding: *binding,
                resource: *resource,
            })
            .collect();
        let group = self.device.create_bind_group(
            layout,
            &BindGroupDescriptor {
                label: None,
                entries: &resources,
            },
        )?;
        let layout = self
            .device
            .create_pipeline_layout(&PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[layout],
            })?;
        Ok((layout, group))
    }

    fn compute(
        &mut self,
        entry: Entry,
        entries: &[(u32, BindingType, BindingResource)],
        groups: u32,
    ) -> Result {
        let (module, name) = self.slang(entry)?;
        let (layout, group) = self.bind(ShaderStages::COMPUTE, entries)?;
        let pipeline = self
            .device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout,
                module,
                entry_point: Some(name),
            })?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.device.submit([e.finish()])?;
        Ok(())
    }

    fn target(
        &mut self,
        format: TextureFormat,
        samples: u32,
        usage: TextureUsages,
    ) -> Result<(Texture, TextureView)> {
        let texture = self.device.create_texture(&TextureDescriptor {
            size: SIZE,
            sample_count: samples,
            format,
            usage: usage | TextureUsages::RENDER_ATTACHMENT,
            ..TextureDescriptor::default()
        })?;
        let view = self
            .device
            .create_texture_view(texture, &TextureViewDescriptor::default())?;
        Ok((texture, view))
    }

    fn pipeline(
        &mut self,
        layout: PipelineLayout,
        vertex: (ShaderModule, &str),
        fragment: (ShaderModule, &str),
        color: TextureFormat,
        depth: Option<CompareFunction>,
        multisample: MultisampleState,
    ) -> std::result::Result<RenderPipeline, RhiError> {
        self.device
            .create_render_pipeline(&RenderPipelineDescriptor {
                label: None,
                layout,
                vertex: VertexState {
                    module: vertex.0,
                    entry_point: Some(vertex.1),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: depth.map(|depth_compare| DepthStencilState {
                    format: TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare,
                    stencil: StencilState::default(),
                    bias: DepthBiasState::default(),
                }),
                multisample,
                fragment: Some(FragmentState {
                    module: fragment.0,
                    entry_point: Some(fragment.1),
                    targets: &[Some(color.into())],
                }),
            })
    }

    /// Multisampled color and depth whose four samples all differ.
    fn four_samples(&mut self) -> Result<[TextureView; 2]> {
        let format = TextureFormat::Rgba16Float;
        let usage = TextureUsages::TEXTURE_BINDING;
        let (_, color) = self.target(format, 4, usage)?;
        let (_, depth) = self.target(TextureFormat::Depth32Float, 4, usage)?;
        let module = self.module(&wgsl::spirv(WRITER))?;
        let mut pipelines = Vec::new();
        for sample in 0..4 {
            let multisample = MultisampleState {
                count: 4,
                mask: 1 << sample,
                ..MultisampleState::default()
            };
            let always = Some(CompareFunction::Always);
            let (vs, fs) = ((module, "vs"), (module, "fs"));
            pipelines.push(self.pipeline(self.empty, vs, fs, format, always, multisample)?);
        }
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment::clear(
                    color,
                    Color::default(),
                ))],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(Operations::clear(1.0)),
                    stencil_ops: None,
                }),
            });
            for (sample, pipeline) in (0u32..).zip(pipelines) {
                pass.set_pipeline(pipeline);
                pass.draw(0..3, sample..sample + 1);
            }
        }
        self.device.submit([e.finish()])?;
        Ok([color, depth])
    }

    fn picture(&mut self, texture: Texture) -> Result<Vec<[f32; 4]>> {
        let bytes = self
            .device
            .read_texture(TexelCopyTextureInfo::new(texture), SIZE)?;
        let words: Vec<_> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect();
        Ok(words.as_chunks().0.to_vec())
    }
}

const fn storage(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
const fn whole(buffer: Buffer) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: None,
    })
}
const fn samples(multisampled: bool) -> BindingType {
    BindingType::Texture {
        sample_type: TextureSampleType::Float { filterable: false },
        view_dimension: TextureViewDimension::D2,
        multisampled,
    }
}
fn bytes(rows: &[[i32; 4]]) -> Vec<u8> {
    rows.iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}
fn near(is: [f32; 4], want: [f32; 4]) -> bool {
    is.iter().zip(want).all(|(a, b)| (a - b).abs() < 1.0e-6)
}

/// Every sample of a color and a depth texture in a compute stage, and what does not exist.
fn reads_samples(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let [color, depth] = b.four_samples()?;
    let last = SIDE as i32 - 1;
    let mut rows: Vec<_> = (0..4).map(|s| [s % 2, last, s, 0]).collect();
    let real = rows.len();
    rows.extend([
        [0, 0, 4, 0],
        [0, 0, -1, 0],
        [0, 0, i32::MAX, 0],
        [0, 0, i32::MIN, 0],
        [last + 1, 0, 1, 0],
        [0, -1, 2, 0],
    ]);
    let asked = b.buffer(&bytes(&rows))?;
    let count = 1 + 2 * rows.len();
    let output = b.buffer(&vec![0; count * 16])?;
    b.compute(
        shader!("samples"),
        &[
            (0, storage(true), whole(asked)),
            (1, storage(false), whole(output)),
            (2, samples(true), BindingResource::TextureView(color)),
            (3, samples(true), BindingResource::TextureView(depth)),
        ],
        rows.len() as u32,
    )?;
    let is = b.floats(output, count)?;
    if !b.native {
        return Ok(());
    }
    assert!(near(is[0], [4.0; 4]), "the size: {:?}", is[0]);
    for (at, row) in rows.iter().enumerate() {
        let (color, depth) = (is[1 + 2 * at], is[2 + 2 * at][0]);
        if at < real {
            let sample = row[2] as u32;
            assert!(near(color, sample_color(sample)), "{row:?}: {color:?}");
            assert!(
                (depth - sample_depth(sample)).abs() < 1.0e-6,
                "{row:?}: {depth}"
            );
        } else {
            // Zeros from a device that checks loads itself, else some sample that exists.
            let zero = color[..3] == [0.0; 3] && depth == 0.0;
            let clamped = (0..4).any(|s| near(color, sample_color(s)));
            assert!(zero || clamped, "{row:?}: {color:?} {depth}");
        }
    }
    Ok(())
}

/// A pass that resolves depth and color itself, in a fragment stage.
fn resolves(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let [color, depth] = b.four_samples()?;
    let (layout, group) = b.bind(
        ShaderStages::FRAGMENT,
        &[
            (2, samples(true), BindingResource::TextureView(color)),
            (3, samples(true), BindingResource::TextureView(depth)),
        ],
    )?;
    let format = TextureFormat::Rgba32Float;
    let (texture, view) = b.target(format, 1, TextureUsages::COPY_SRC)?;
    let (vs, fs) = (b.slang(shader!("cover"))?, b.slang(shader!("resolve"))?);
    let single = MultisampleState::default();
    let pipeline = b.pipeline(layout, vs, fs, format, None, single)?;
    let mut e = CommandEncoder::new(None);
    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                view,
                Color::default(),
            ))],
            depth_stencil_attachment: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
    b.device.submit([e.finish()])?;
    let picture = b.picture(texture)?;
    if b.native {
        // The means of 1, 2, 3, 4 eighths, of the rest to one, and of 0, 1, 0, 1.
        let want = [0.3125, 0.6875, 0.5, 0.5];
        for texel in picture {
            assert!(near(texel, want), "{texel:?}");
        }
    }

    // The layout, the texture and the shader must agree on the samples.
    let (_, one) = b.target(
        TextureFormat::Rgba16Float,
        1,
        TextureUsages::TEXTURE_BINDING,
    )?;
    for (multisampled, view) in [(true, one), (false, color)] {
        let entry = (2, samples(multisampled), BindingResource::TextureView(view));
        let result = b.bind(ShaderStages::FRAGMENT, &[entry]);
        assert!(
            matches!(result, Err(RhiError::InvalidDescriptor { .. })),
            "{multisampled}: {result:?}"
        );
    }
    let (_, plain) = b.target(
        TextureFormat::Depth32Float,
        1,
        TextureUsages::TEXTURE_BINDING,
    )?;
    let (layout, _) = b.bind(
        ShaderStages::FRAGMENT,
        &[
            (2, samples(false), BindingResource::TextureView(one)),
            (3, samples(false), BindingResource::TextureView(plain)),
        ],
    )?;
    let result = b.pipeline(layout, vs, fs, format, None, single);
    assert!(
        matches!(result, Err(RhiError::ShaderInterface { .. })),
        "{result:?}"
    );
    Ok(())
}

/// The depth a shader writes decides, not the one it was given, and it is what is stored.
fn bounds_depth(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let format = TextureFormat::Rgba32Float;
    let (texture, view) = b.target(format, 1, TextureUsages::COPY_SRC)?;
    let (_, depth) = b.target(TextureFormat::Depth32Float, 1, TextureUsages::empty())?;
    let writer = b.module(&wgsl::spirv(WRITER))?;
    let cover = b.slang(shader!("cover"))?;
    let (less, greater) = (b.slang(shader!("less"))?, b.slang(shader!("greater"))?);
    // `cover` is at 0.5: `less` writes 0.25 and `greater` 0.75. The instances of `writer` are at
    // eighths, so 1 is at 0.25 and 5 at 0.75.
    use CompareFunction as C;
    for (fragment, compare, clear, passes, stored) in [
        (less, C::Less, 0.375, true, 1),
        (less, C::Greater, 0.375, false, 1),
        (greater, C::Less, 0.625, false, 5),
        (greater, C::Greater, 0.625, true, 5),
    ] {
        let single = MultisampleState::default();
        let empty = b.empty;
        let first = b.pipeline(empty, cover, fragment, format, Some(compare), single)?;
        let (vs, fs) = ((writer, "vs"), (writer, "fs"));
        let second = b.pipeline(empty, vs, fs, format, Some(C::Equal), single)?;
        for (check, expected) in [
            (
                false,
                if passes {
                    [1.0; 4]
                } else {
                    [NOTHING as f32; 4]
                },
            ),
            (
                true,
                if passes {
                    sample_color(stored)
                } else {
                    [NOTHING as f32; 4]
                },
            ),
        ] {
            let mut e = CommandEncoder::new(None);
            {
                let gray = Color::new(NOTHING, NOTHING, NOTHING, NOTHING);
                let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(RenderPassColorAttachment::clear(view, gray))],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: depth,
                        depth_ops: Some(Operations::clear(clear)),
                        stencil_ops: None,
                    }),
                });
                pass.set_pipeline(first);
                pass.draw(0..3, 0..1);
                if check {
                    pass.set_pipeline(second);
                    pass.draw(0..3, stored..stored + 1);
                }
            }
            b.device.submit([e.finish()])?;
            let picture = b.picture(texture)?;
            if b.native {
                for texel in picture {
                    assert!(
                        near(texel, expected),
                        "{} {compare:?}: {texel:?}",
                        fragment.1
                    );
                }
            }
        }
    }
    // A mode without a use here is refused by name, on every provider.
    let early = include_bytes!("shaders/refused/early_tests.spv");
    let result = b.slang(("early_tests", early));
    let error = result.err().ok_or("accepted")?;
    assert!(
        matches!(
            error.downcast_ref(),
            Some(RhiError::ShaderRejected {
                rule: "depth-mode",
                ..
            })
        ),
        "{error}"
    );
    Ok(())
}

/// The value of a half, by its definition.
fn half(bits: u32) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (bits >> 10 & 31, (bits & 0x3ff) as f32);
    sign * match exponent {
        0 => fraction * 2.0_f32.powi(-24),
        31 if fraction == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + fraction / 1024.0) * 2.0_f32.powi(exponent as i32 - 15),
    }
}

fn unpacks_halves(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let mut words = vec![
        0x3c00_0000_u32,
        0xc000_3555,
        0x7bff_0400,
        0xfbff_8400,
        0x7c00_fc00,
        0x7e00_3c00,
    ];
    // Every exponent with several fractions, in both halves.
    words.extend((0..256).map(|i| (i * 0x0101 % 0x7c00) << 16 | (i * 0x0379 % 0x7c00) | 0x8000));
    let rows: Vec<_> = words.iter().map(|w| [w.cast_signed(), 0, 0, 0]).collect();
    let asked = b.buffer(&bytes(&rows))?;
    let output = b.buffer(&vec![0; rows.len() * 32])?;
    b.compute(
        shader!("halves"),
        &[
            (0, storage(true), whole(asked)),
            (1, storage(false), whole(output)),
        ],
        rows.len() as u32,
    )?;
    let is = b.floats(output, 2 * rows.len())?;
    if !b.native {
        return Ok(());
    }
    for (word, is) in words.iter().zip(is.as_chunks::<2>().0) {
        let [[low, high, again, _], [unorm8, _, unorm16, snorm16]] = *is;
        for (is, bits) in [(low, word & 0xffff), (high, word >> 16)] {
            let want = half(bits);
            // A device may flush what is below the smallest normal number of a half.
            let flushed = bits & 0x7c00 == 0 && is == 0.0;
            assert!(
                is == want || flushed || (is.is_nan() && want.is_nan()),
                "{word:#x}: {is} not {want}"
            );
        }
        let special = |bits: u32| matches!(bits >> 10 & 31, 0 | 31);
        if !special(*word) && !special(word >> 16) {
            assert_eq!(again.to_bits(), *word, "packed again");
        }
        assert_eq!(unorm8.to_bits(), *word);
        assert_eq!(unorm16.to_bits(), *word);
        if word & 0xffff != 0x8000 && word >> 16 != 0x8000 {
            assert_eq!(snorm16.to_bits(), *word);
        }
    }
    Ok(())
}

fn counts_layers(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let texture = b.device.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 16,
            height: 8,
            depth_or_array_layers: 7,
        },
        mip_level_count: 3,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    })?;
    // The view counts, not the texture.
    let view = b.device.create_texture_view(
        texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            base_array_layer: 2,
            array_layer_count: Some(5),
            ..TextureViewDescriptor::default()
        },
    )?;
    let output = b.buffer(&[0; 32])?;
    b.compute(
        shader!("layers"),
        &[
            (1, storage(false), whole(output)),
            (
                4,
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2Array,
                    multisampled: false,
                },
                BindingResource::TextureView(view),
            ),
        ],
        1,
    )?;
    let is = b.floats(output, 2)?;
    if b.native {
        assert_eq!(is, [[16.0, 8.0, 5.0, 0.0], [8.0, 4.0, 5.0, 3.0]]);
    }
    Ok(())
}

/// The width and height of the shadow map and of what it is drawn to.
const MAP: usize = 8;
/// The depth of a texel of its first level, in an order that is no slope.
fn map_depth(x: usize, y: usize) -> f32 {
    ((x * 5 + y * 11) % 64) as f32 / 64.0
}
/// The depth of its other levels, 1 to 3.
fn level_depth(level: usize) -> f32 {
    level as f32 / 16.0
}
fn map_color(x: usize, y: usize) -> [u8; 4] {
    [0, (x * 30) as u8, (y * 30) as u8, 255]
}

struct Shadows {
    map: TextureView,
    color: TextureView,
    compare: Sampler,
    point: Sampler,
}

impl Shadows {
    /// A shadow map drawn by a pass, and a texture of colors.
    fn new(b: &mut Bench) -> Result<Self> {
        let side = MAP as u32;
        let size = Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        };
        let texture = b.device.create_texture(&TextureDescriptor {
            size,
            mip_level_count: 4,
            format: TextureFormat::Depth32Float,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            ..TextureDescriptor::default()
        })?;
        let writer = b.module(&wgsl::spirv(
            "@fragment fn fs(@builtin(position) at: vec4f) -> @builtin(frag_depth) f32 {
                let p = vec2u(at.xy);
                return f32((p.x * 5 + p.y * 11) % 64) / 64.0;
            }",
        ))?;
        let cover = b.slang(shader!(shadows "cover"))?;
        let pipeline = b.device.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout: b.empty,
            vertex: VertexState {
                module: cover.0,
                entry_point: Some(cover.1),
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Always,
                stencil: StencilState::default(),
                bias: DepthBiasState::default(),
            }),
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: writer,
                entry_point: Some("fs"),
                targets: &[],
            }),
        })?;
        let mut e = CommandEncoder::new(None);
        for level in 0..4 {
            let view = b.device.create_texture_view(
                texture,
                &TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..TextureViewDescriptor::default()
                },
            )?;
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(Operations::clear(level_depth(level as usize))),
                    stencil_ops: None,
                }),
                ..RenderPassDescriptor::default()
            });
            if level == 0 {
                pass.set_pipeline(pipeline);
                pass.draw(0..3, 0..1);
            }
        }
        b.device.submit([e.finish()])?;

        let colors = b.device.create_texture(&TextureDescriptor {
            size,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            ..TextureDescriptor::default()
        })?;
        let texels: Vec<_> = (0..MAP * MAP)
            .flat_map(|i| map_color(i % MAP, i / MAP))
            .collect();
        b.device.upload_texture(
            TexelCopyTextureInfo::new(colors),
            &texels,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MAP as u32 * 4),
                rows_per_image: None,
            },
            size,
        )?;
        let whole = TextureViewDescriptor::default();
        Ok(Self {
            map: b.device.create_texture_view(texture, &whole)?,
            color: b.device.create_texture_view(colors, &whole)?,
            compare: b.device.create_sampler(&SamplerDescriptor {
                compare: Some(CompareFunction::LessEqual),
                ..SamplerDescriptor::default()
            })?,
            point: b.device.create_sampler(&SamplerDescriptor::default())?,
        })
    }

    /// What `soft` and `ways` read. `map` is one depth texture for reading and comparing.
    fn entries(&self) -> Vec<(u32, BindingType, BindingResource)> {
        let sampler = |ty, sampler| (BindingType::Sampler(ty), BindingResource::Sampler(sampler));
        let compare = sampler(SamplerBindingType::Comparison, self.compare);
        let point = sampler(SamplerBindingType::NonFiltering, self.point);
        vec![
            (
                0,
                depth_of(TextureViewDimension::D2),
                BindingResource::TextureView(self.map),
            ),
            (1, compare.0, compare.1),
            (2, point.0, point.1),
            (3, samples(false), BindingResource::TextureView(self.color)),
        ]
    }
}

const fn depth_of(view_dimension: TextureViewDimension) -> BindingType {
    BindingType::Texture {
        sample_type: TextureSampleType::Depth,
        view_dimension,
        multisampled: false,
    }
}

/// A picture of a shadow whose shader searches the map for casters and compares with it.
fn draws_soft_shadows(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let shadows = Shadows::new(&mut b)?;
    let (layout, group) = b.bind(ShaderStages::FRAGMENT, &shadows.entries())?;
    let format = TextureFormat::Rgba32Float;
    let size = Extent3d {
        width: MAP as u32,
        height: MAP as u32,
        depth_or_array_layers: 1,
    };
    let target = b.device.create_texture(&TextureDescriptor {
        size,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    })?;
    let view = b
        .device
        .create_texture_view(target, &TextureViewDescriptor::default())?;
    let (vs, fs) = (
        b.slang(shader!(shadows "cover"))?,
        b.slang(shader!(shadows "soft"))?,
    );
    let single = MultisampleState::default();
    let pipeline = b.pipeline(layout, vs, fs, format, None, single)?;
    let mut e = CommandEncoder::new(None);
    {
        let clear = RenderPassColorAttachment::clear(view, Color::default());
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(clear)],
            ..RenderPassDescriptor::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
    b.device.submit([e.finish()])?;
    let bytes = b
        .device
        .read_texture(TexelCopyTextureInfo::new(target), size)?;
    if b.native {
        let numbers = bytes.as_chunks().0.iter().map(|w| f32::from_le_bytes(*w));
        let numbers: Vec<_> = numbers.collect();
        for (i, texel) in numbers.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i % MAP, i / MAP);
            let around = |v: usize| v.saturating_sub(1)..=(v + 1).min(MAP - 1);
            let casters = around(y).flat_map(|y| around(x).map(move |x| map_depth(x, y)));
            let nearest = casters.fold(1.0, f32::min);
            let lit = if 0.5 <= map_depth(x, y) { 1.0 } else { 0.0 };
            let green = f32::from(map_color(x, y)[1]) / 255.0;
            let want = [lit, nearest, map_depth(x, y), green];
            assert!(near(*texel, want), "{x} {y}: {texel:?} not {want:?}");
        }
    }

    // The layout has to say depth: another texture cannot be compared with.
    let mut entries = shadows.entries();
    entries[0].1 = samples(false);
    let (layout, _) = b.bind(ShaderStages::FRAGMENT, &entries)?;
    let result = b.pipeline(layout, vs, fs, format, None, single);
    assert!(
        matches!(result, Err(RhiError::ShaderInterface { .. })),
        "{result:?}"
    );
    Ok(())
}

/// Every way to read a texture that the same shader compares with.
fn reads_what_it_compares(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let shadows = Shadows::new(&mut b)?;
    let output = b.buffer(&[0; MAP * 64])?;
    let mut entries = shadows.entries();
    entries.push((4, storage(false), whole(output)));
    b.compute(shader!(shadows "ways"), &entries, 1)?;
    let is = b.floats(output, MAP * 4)?;
    if !b.native {
        return Ok(());
    }
    let y = 3;
    for (x, rows) in is.as_chunks::<4>().0.iter().enumerate() {
        let here = map_depth(x, y);
        let level = x % 4;
        let of_level = if level == 0 { here } else { level_depth(level) };
        assert!(
            near(rows[0], [here, here, of_level, here]),
            "{x}: {:?} not {here} and {of_level}",
            rows[0]
        );
        // Which of the four a texel's center gathers is a matter of rounding: some 2 by 2 texels
        // with this one, in the order of the API.
        let found = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            .into_iter()
            .any(|(right, below)| {
                let at = |x: usize, y: usize| {
                    map_depth(x.saturating_sub(1).min(MAP - 1), y.saturating_sub(1))
                };
                let (left, above) = (right, below);
                let four = [
                    at(left, above + 1),
                    at(left + 1, above + 1),
                    at(left + 1, above),
                    at(left, above),
                ];
                let lit = four.map(|depth| if 0.5 <= depth { 1.0 } else { 0.0 });
                near(rows[1], four) && near(rows[2], lit)
            });
        assert!(found, "{x}: {:?} {:?}", rows[1], rows[2]);
        let lit = if 0.5 <= here { 1.0 } else { 0.0 };
        let blue = f32::from(map_color(x, y)[2]) / 255.0;
        // The last is the texel to the left, which the first column has not.
        let left = x.checked_sub(1).map_or(rows[3][3], |x| map_depth(x, y));
        assert!(near(rows[3], [lit, blue, 4.0, left]), "{x}: {:?}", rows[3]);
    }
    Ok(())
}

/// Arrays and cubes, and all four components of a read: a depth is `(d, 0, 0, 1)`.
fn reads_shapes_it_compares(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    let shadows = Shadows::new(&mut b)?;
    let texture = b.device.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 6,
        },
        format: TextureFormat::Depth32Float,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    })?;
    let mut e = CommandEncoder::new(None);
    for layer in 0..6u32 {
        let view = b.device.create_texture_view(
            texture,
            &TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..TextureViewDescriptor::default()
            },
        )?;
        e.begin_render_pass(&RenderPassDescriptor {
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(Operations::clear((layer + 5) as f32 / 16.0)),
                stencil_ops: None,
            }),
            ..RenderPassDescriptor::default()
        });
    }
    b.device.submit([e.finish()])?;
    let mut view = |dimension| {
        b.device.create_texture_view(
            texture,
            &TextureViewDescriptor {
                dimension: Some(dimension),
                ..TextureViewDescriptor::default()
            },
        )
    };
    let (array, cube) = (TextureViewDimension::D2Array, TextureViewDimension::Cube);
    let (layers, faces) = (view(array)?, view(cube)?);
    let output = b.buffer(&[0; 48])?;
    let samplers = &shadows.entries()[1..3];
    let entries = [
        samplers[0],
        samplers[1],
        (4, storage(false), whole(output)),
        (5, depth_of(array), BindingResource::TextureView(layers)),
        (6, depth_of(cube), BindingResource::TextureView(faces)),
    ];
    b.compute(shader!(shadows "shapes"), &entries, 1)?;
    let is = b.floats(output, 3)?;
    if b.native {
        let second = [6.0 / 16.0, 0.0, 0.0, 1.0];
        // The first face is at 5/16 and the second at 6/16, both nearer than one half.
        let want = [second, second, [0.0, 0.0, 5.0 / 16.0, 6.0 / 16.0]];
        for (is, want) in is.iter().zip(want) {
            assert!(near(*is, want), "{is:?} not {want:?}");
        }
    }

    // Loads with an offset, of a texture that is only read, of a layer, and of the map.
    let mut entries = shadows.entries();
    entries.push((4, storage(false), whole(output)));
    let mut only_read = depth_of(array);
    if let BindingType::Texture { sample_type, .. } = &mut only_read {
        *sample_type = TextureSampleType::Float { filterable: false };
    }
    entries.push((5, only_read, BindingResource::TextureView(layers)));
    b.compute(shader!(shadows "beside"), &entries, 1)?;
    let is = b.floats(output, 3)?;
    if b.native {
        let color = map_color(5, 2).map(|v| f32::from(v) / 255.0);
        let map = [map_depth(0, 7); 4];
        let want = [color, [9.0 / 16.0, 0.0, 0.0, 1.0], map];
        for (is, want) in is.iter().zip(want) {
            assert!(near(*is, want), "{is:?} not {want:?}");
        }
    }
    Ok(())
}

/// What the translation cannot say of such a texture is refused by name, not guessed.
fn refuses_what_it_cannot_say(provider: Provider) -> Result {
    let mut b = Bench::new(provider)?;
    for entry in [
        shader!(shadows "between"),
        shader!(shadows "alpha"),
        shader!(shadows "bias"),
        shader!(shadows "level"),
    ] {
        let error = b.slang(entry).err().ok_or("accepted")?;
        assert!(
            matches!(
                error.downcast_ref(),
                Some(RhiError::ShaderRejected {
                    rule: "depth-texture",
                    ..
                })
            ),
            "{}: {error}",
            entry.0
        );
    }
    Ok(())
}

macro_rules! providers {
    ($($null:ident, $native:ident: $program:ident;)*) => {$(
        #[test]
        fn $null() -> Result {
            $program(Provider::Null)
        }
        #[test]
        #[ignore = "Vulkan hardware"]
        fn $native() -> Result {
            $program(Provider::Native)
        }
    )*};
}
providers! {
    samples_null, samples_native: reads_samples;
    resolve_null, resolve_native: resolves;
    depth_null, depth_native: bounds_depth;
    halves_null, halves_native: unpacks_halves;
    layers_null, layers_native: counts_layers;
    soft_null, soft_native: draws_soft_shadows;
    ways_null, ways_native: reads_what_it_compares;
    shapes_null, shapes_native: reads_shapes_it_compares;
    unsaid_null, unsaid_native: refuses_what_it_cannot_say;
}
