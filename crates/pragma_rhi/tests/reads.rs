//! What shaders may do since the renderer asked for it: read single samples (DECISIONS.md #95),
//! bound the depth they write (#96), unpack halves (#97) and ask an array for its layers (#98).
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
}
