//! Depth textures beyond a plain depth test: copies of a part (DECISIONS.md #92), depth clamp
//! (#93) and an attachment that is only read (#94). Null runs the same commands; the pictures
//! are checked on the native device alone.
#![forbid(unsafe_code)]
#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]
#[path = "common/wgsl.rs"]
mod wgsl;

use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const SIDE: u32 = 8;
const SIZE: Extent3d = Extent3d {
    width: SIDE,
    height: SIDE,
    depth_or_array_layers: 1,
};
/// What a pixel holds that nothing drew.
const NOTHING: f32 = -1.0;

/// `vs` draws a quad over the columns `x0..x1` (in halves of the target) at a depth, both by the
/// instance. `mark` writes 1, `read` what the depth texture holds at the pixel, `stencil` what
/// its stencil holds.
const SHADER: &str = "
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var stencil_bits: texture_2d<u32>;

@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32)
    -> @builtin(position) vec4f {
    var x = array<vec2f, 8>(vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0),
        vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0));
    var z = array<f32, 8>(0.25, 0.75, 0.5, 1.5, -0.5, 0.0, 0.0, 0.0);
    let right = f32(v % 2u);
    let up = f32(v / 2u % 2u) * 2.0 - 1.0;
    return vec4f(mix(x[i].x, x[i].y, right), up, z[i], 1.0);
}
@fragment fn mark() -> @location(0) vec4f { return vec4f(1.0); }
@fragment fn read(@builtin(position) at: vec4f) -> @location(0) vec4f {
    return vec4f(textureLoad(depth, vec2i(at.xy), 0));
}
@fragment fn read_stencil(@builtin(position) at: vec4f) -> @location(0) vec4f {
    return vec4f(f32(textureLoad(stencil_bits, vec2i(at.xy), 0).x));
}
";
/// Instances of `vs`.
const LEFT_NEAR: u32 = 0;
const RIGHT_FAR: u32 = 1;
const MIDDLE: u32 = 2;
const BEHIND: u32 = 3;
const BEFORE: u32 = 4;

struct Bench {
    device: Device,
    native: bool,
    module: ShaderModule,
    empty: PipelineLayout,
    /// One texture of depth (binding 0) or of stencil (binding 1), and its pipeline layout.
    reads: [(BindGroupLayout, PipelineLayout); 2],
    color: Texture,
    color_view: TextureView,
}

fn bench(provider: Provider, features: DeviceFeatures) -> Result<Bench> {
    let instance = Instance::try_new(&InstanceDescriptor::default(), provider)?;
    let adapter = instance.try_adapters()?.into_iter().next();
    let mut adapter = adapter.ok_or("no adapter")?;
    // The runner's suite `depth-stored`: a good driver as one without the store operation `NONE`.
    if std::env::var_os("PRAGMA_RHI_DEPTH_STORED").is_some() {
        adapter = adapter.without_features(DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL);
    }
    if provider == Provider::Native {
        let any = adapter.features();
        let any = any.contains(DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL);
        eprintln!("read-only depth, any texel: {any}");
    }
    let mut device = adapter.request_device_with_features(
        &DeviceDescriptor::default(),
        adapter.features() & features,
    )?;
    let d = &mut device;
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&wgsl::spirv(SHADER)),
    })?;
    let mut read = |binding, sample_type| -> Result<(BindGroupLayout, PipelineLayout)> {
        let group = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: None,
            entries: &[BindGroupLayoutEntry {
                binding,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            }],
        })?;
        let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[group],
        })?;
        Ok((group, layout))
    };
    let reads = [
        read(0, TextureSampleType::Depth)?,
        read(1, TextureSampleType::Uint)?,
    ];
    let empty = d.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    let color = d.create_texture(&TextureDescriptor {
        size: SIZE,
        format: TextureFormat::R32Float,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    })?;
    let color_view = d.create_texture_view(color, &TextureViewDescriptor::default())?;
    Ok(Bench {
        native: provider == Provider::Native,
        module,
        empty,
        reads,
        color,
        color_view,
        device,
    })
}

/// A depth state that tests with `compare` and may write.
fn state(format: TextureFormat, compare: CompareFunction, write: bool) -> DepthStencilState {
    DepthStencilState {
        format,
        depth_write_enabled: write,
        depth_compare: compare,
        stencil: StencilState::default(),
        bias: DepthBiasState::default(),
    }
}

impl Bench {
    /// A pipeline of `vs` and `fragment` (none: depth alone).
    fn pipeline(
        &mut self,
        layout: PipelineLayout,
        fragment: Option<&str>,
        depth: Option<DepthStencilState>,
        options: RenderPipelineOptions,
    ) -> std::result::Result<RenderPipeline, RhiError> {
        let targets = [Some(TextureFormat::R32Float.into())];
        self.device.create_render_pipeline_with(
            &RenderPipelineDescriptor {
                label: None,
                layout,
                vertex: VertexState {
                    module: self.module,
                    entry_point: Some("vs"),
                    buffers: &[],
                },
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::TriangleStrip,
                    ..PrimitiveState::default()
                },
                depth_stencil: depth,
                multisample: MultisampleState::default(),
                fragment: fragment.map(|entry_point| FragmentState {
                    module: self.module,
                    entry_point: Some(entry_point),
                    targets: &targets,
                }),
            },
            &options,
        )
    }

    fn depth(&mut self, format: TextureFormat, layers: u32, mips: u32) -> Result<Texture> {
        Ok(self.device.create_texture(&TextureDescriptor {
            size: Extent3d {
                depth_or_array_layers: layers,
                ..SIZE
            },
            mip_level_count: mips,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::COPY_DST,
            ..TextureDescriptor::default()
        })?)
    }

    fn view(
        &mut self,
        texture: Texture,
        aspect: TextureAspect,
        layer: u32,
        mip: u32,
    ) -> Result<TextureView> {
        Ok(self.device.create_texture_view(
            texture,
            &TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                aspect,
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..TextureViewDescriptor::default()
            },
        )?)
    }

    fn group(&mut self, stencil: bool, view: TextureView) -> Result<BindGroup> {
        let layout = self.reads[usize::from(stencil)].0;
        Ok(self.device.create_bind_group(
            layout,
            &BindGroupDescriptor {
                label: None,
                entries: &[BindGroupEntry {
                    binding: u32::from(stencil),
                    resource: BindingResource::TextureView(view),
                }],
            },
        )?)
    }

    fn picture(&mut self) -> Result<Vec<f32>> {
        let bytes = self
            .device
            .read_texture(TexelCopyTextureInfo::new(self.color), SIZE)?;
        let texels = bytes.as_chunks().0.iter();
        Ok(texels.map(|bytes| f32::from_le_bytes(*bytes)).collect())
    }

    /// Checks the color target, pixel by pixel, on the native device.
    fn expect(&mut self, what: &str, expected: impl Fn(u32, u32) -> f32) -> Result {
        let picture = self.picture()?;
        if !self.native {
            return Ok(());
        }
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (is, want) = (picture[(y * SIDE + x) as usize], expected(x, y));
                assert!(
                    (is - want).abs() < 1.0e-6,
                    "{what} at {x} {y}: {is}, not {want}"
                );
            }
        }
        Ok(())
    }

    /// Reads a whole mip of a depth or stencil aspect through a shader and checks it.
    fn expect_depth(
        &mut self,
        what: &str,
        texture: Texture,
        [layer, mip]: [u32; 2],
        stencil: bool,
        expected: impl Fn(u32, u32) -> f32,
    ) -> Result {
        let aspect = if stencil {
            TextureAspect::StencilOnly
        } else {
            TextureAspect::DepthOnly
        };
        let view = self.view(texture, aspect, layer, mip)?;
        let group = self.group(stencil, view)?;
        let entry = if stencil { "read_stencil" } else { "read" };
        let layout = self.reads[usize::from(stencil)].1;
        let pipeline =
            self.pipeline(layout, Some(entry), None, RenderPipelineOptions::default())?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = self.pass(&mut e, None);
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.set_scissor_rect(0, 0, SIDE >> mip, SIDE >> mip);
            pass.draw(0..4, MIDDLE..MIDDLE + 1);
        }
        self.device.submit([e.finish()])?;
        self.expect(what, |x, y| {
            if x < SIDE >> mip && y < SIDE >> mip {
                expected(x, y)
            } else {
                NOTHING
            }
        })
    }

    /// A pass over the cleared color target.
    fn pass<'e>(
        &self,
        encoder: &'e mut CommandEncoder,
        depth_stencil_attachment: Option<RenderPassDepthStencilAttachment>,
    ) -> RenderPass<'e> {
        let clear = Color::new(f64::from(NOTHING), 0.0, 0.0, 0.0);
        encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                self.color_view,
                clear,
            ))],
            depth_stencil_attachment,
        })
    }

    /// Clears one subresource, then draws the near quad on the left and the far one on the right.
    fn halves(&mut self, format: TextureFormat, view: TextureView, stencil: u32) -> Result {
        let mut depth = state(format, CompareFunction::Always, true);
        if format.has_stencil() {
            depth.stencil.front.pass_op = StencilOperation::Replace;
            depth.stencil.back.pass_op = StencilOperation::Replace;
        }
        let pipeline = self.pipeline(
            self.empty,
            None,
            Some(depth),
            RenderPipelineOptions::default(),
        )?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(written(format, view)),
            });
            pass.set_pipeline(pipeline);
            pass.set_stencil_reference(stencil);
            pass.draw(0..4, LEFT_NEAR..LEFT_NEAR + 1);
            pass.set_stencil_reference(stencil + 1);
            pass.draw(0..4, RIGHT_FAR..RIGHT_FAR + 1);
        }
        self.device.submit([e.finish()])?;
        Ok(())
    }
}

fn written(format: TextureFormat, view: TextureView) -> RenderPassDepthStencilAttachment {
    RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(Operations::clear(1.0)),
        stencil_ops: format.has_stencil().then(|| Operations::clear(9)),
    }
}

fn half(x: u32) -> f32 {
    if x < SIDE / 2 { 0.25 } else { 0.75 }
}

const FORMATS: [TextureFormat; 3] = [
    TextureFormat::Depth32Float,
    TextureFormat::Depth24Plus,
    TextureFormat::Depth24PlusStencil8,
];

/// A part of one layer into another layer of an atlas, and a part of a smaller mip; what lies
/// around the part stays.
fn copies(provider: Provider) -> Result {
    let mut b = bench(provider, DeviceFeatures::empty())?;
    for format in FORMATS {
        let (from, to) = (b.depth(format, 2, 2)?, b.depth(format, 2, 1)?);
        let layer = b.view(from, TextureAspect::All, 1, 0)?;
        b.halves(format, layer, 3)?;
        let mut e = CommandEncoder::new(None);
        // 4 by 3 texels across the middle, to the lower right.
        let at = |texture, x, y, z| TexelCopyTextureInfo {
            origin: Origin3d { x, y, z },
            ..TexelCopyTextureInfo::new(texture)
        };
        let part = Extent3d {
            width: 4,
            height: 3,
            depth_or_array_layers: 1,
        };
        e.copy_texture_to_texture(at(from, 2, 1, 1), at(to, 4, 5, 0), part);
        // The same into a mip of the first texture, whose other layers nobody wrote.
        let mip = TexelCopyTextureInfo {
            mip_level: 1,
            ..at(from, 1, 0, 0)
        };
        let small = Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        };
        e.copy_texture_to_texture(at(from, 3, 0, 1), mip, small);
        b.device.submit([e.finish()])?;
        let inside = |x: u32, y: u32| (4..8).contains(&x) && (5..8).contains(&y);
        b.expect_depth("the part", to, [0, 0], false, |x, y| match inside(x, y) {
            true => half(x - 2),
            false => 0.0,
        })?;
        b.expect_depth("the other layer", to, [1, 0], false, |_, _| 0.0)?;
        b.expect_depth("the source", from, [1, 0], false, |x, _| half(x))?;
        b.expect_depth("the mip", from, [0, 1], false, |x, y| match (x, y) {
            (1, 0..2) => 0.25,
            (2, 0..2) => 0.75,
            _ => 0.0,
        })?;
        if format.has_stencil() {
            b.expect_depth("stencil", to, [0, 0], true, |x, y| match inside(x, y) {
                true if x < 6 => 3.0,
                true => 4.0,
                false => 0.0,
            })?;
        }
    }
    // What stays refused, and changes nothing.
    let one = b.depth(TextureFormat::Depth32Float, 1, 1)?;
    let other = b.depth(TextureFormat::Depth24Plus, 1, 1)?;
    let buffer = b.device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4096,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let place = TexelCopyBufferInfo {
        buffer,
        layout: TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(256),
            rows_per_image: None,
        },
    };
    let info = TexelCopyTextureInfo::new;
    let refused: [&dyn Fn(&mut CommandEncoder); 4] = [
        &|e| e.copy_texture_to_texture(info(one), info(other), SIZE),
        &|e| e.copy_texture_to_buffer(info(one), place, SIZE),
        &|e| e.copy_buffer_to_texture(place, info(one), SIZE),
        &|e| e.copy_texture_to_texture(info(one), info(one), SIZE),
    ];
    for (at, record) in refused.iter().enumerate() {
        let mut e = CommandEncoder::new(None);
        record(&mut e);
        let result = b.device.submit([e.finish()]);
        assert!(
            matches!(result, Err(RhiError::InvalidCommand { .. })),
            "{at}: {result:?}"
        );
    }
    Ok(())
}

/// A pass tests against depth while its shader reads the same texels.
fn read_only(provider: Provider) -> Result {
    let mut b = bench(provider, DeviceFeatures::empty())?;
    for format in FORMATS {
        let texture = b.depth(format, 1, 1)?;
        let whole = b.view(texture, TextureAspect::All, 0, 0)?;
        let depth_view = b.view(texture, TextureAspect::DepthOnly, 0, 0)?;
        let group = b.group(false, depth_view)?;
        b.halves(format, whole, 3)?;
        let layout = b.reads[0].1;
        let less = state(format, CompareFunction::Less, false);
        let options = RenderPipelineOptions::default();
        let reader = b.pipeline(layout, Some("read"), Some(less), options)?;
        let attachment = RenderPassDepthStencilAttachment::read_only(whole);
        let draw = |b: &mut Bench, pipeline, group: Option<BindGroup>, attachment, reference| {
            let mut e = CommandEncoder::new(None);
            {
                let mut pass = b.pass(&mut e, Some(attachment));
                pass.set_pipeline(pipeline);
                pass.set_stencil_reference(reference);
                if let Some(group) = group {
                    pass.set_bind_group(0, group, &[]);
                }
                pass.draw(0..4, MIDDLE..MIDDLE + 1);
            }
            b.device.submit([e.finish()])
        };
        // Twice: the second pass finds the texture as the first left it.
        for _ in 0..2 {
            draw(&mut b, reader, Some(group), attachment, 0)?;
            b.expect("tested and read", |x, _| match x < SIDE / 2 {
                true => NOTHING,
                false => 0.75,
            })?;
        }
        if format.has_stencil() {
            let stencil_view = b.view(texture, TextureAspect::StencilOnly, 0, 0)?;
            let bits = b.group(true, stencil_view)?;
            let mut equal = state(format, CompareFunction::Always, false);
            equal.stencil.front.compare = CompareFunction::Equal;
            equal.stencil.back.compare = CompareFunction::Equal;
            let layout = b.reads[1].1;
            let pipeline = b.pipeline(layout, Some("read_stencil"), Some(equal), options)?;
            draw(&mut b, pipeline, Some(bits), attachment, 3)?;
            b.expect("stencil tested and read", |x, _| match x < SIDE / 2 {
                true => 3.0,
                false => NOTHING,
            })?;
        }
        b.expect_depth("depth afterwards", texture, [0, 0], false, |x, _| half(x))?;

        // An attachment that is written excludes the shader, as before.
        let load = RenderPassDepthStencilAttachment {
            view: whole,
            depth_ops: Some(Operations::load()),
            stencil_ops: format.has_stencil().then(Operations::load),
        };
        let writes = state(format, CompareFunction::Less, true);
        let empty = b.empty;
        let writer = b.pipeline(empty, Some("mark"), Some(writes), options)?;
        let mut stencil_writer = state(format, CompareFunction::Less, false);
        stencil_writer.stencil.back.fail_op = StencilOperation::Zero;
        let one_aspect = RenderPassDepthStencilAttachment {
            stencil_ops: Some(Operations::load()),
            ..attachment
        };
        let mut wrong = vec![
            draw(&mut b, reader, Some(group), load, 0),
            draw(&mut b, writer, None, attachment, 0),
            draw(&mut b, reader, Some(group), one_aspect, 0),
        ];
        if format.has_stencil() {
            let pipeline = b.pipeline(empty, Some("mark"), Some(stencil_writer), options)?;
            wrong.push(draw(&mut b, pipeline, None, attachment, 0));
        }
        for (at, result) in wrong.into_iter().enumerate() {
            assert!(
                matches!(result, Err(RhiError::InvalidCommand { .. })),
                "{format:?} {at}: {result:?}"
            );
        }
        // A pass that writes again, in the same submission as one that reads.
        let mut e = CommandEncoder::new(None);
        for (pipeline, group, attachment) in [
            (reader, Some(group), attachment),
            (writer, None, load),
            (reader, Some(group), attachment),
        ] {
            let mut pass = b.pass(&mut e, Some(attachment));
            pass.set_pipeline(pipeline);
            if let Some(group) = group {
                pass.set_bind_group(0, group, &[]);
            }
            pass.draw(0..4, MIDDLE..MIDDLE + 1);
        }
        b.device.submit([e.finish()])?;
        b.expect("nothing is nearer now", |_, _| NOTHING)?;
        b.expect_depth("written", texture, [0, 0], false, |x, _| half(x).min(0.5))?;
    }
    Ok(())
}

/// Quads before the near and behind the far plane.
fn clamp(provider: Provider) -> Result {
    let mut b = bench(provider, DeviceFeatures::DEPTH_CLAMP)?;
    if !b.device.features().contains(DeviceFeatures::DEPTH_CLAMP) {
        println!("no depth clamp on this device");
        return Ok(());
    }
    let format = TextureFormat::Depth32Float;
    let texture = b.depth(format, 1, 1)?;
    let whole = b.view(texture, TextureAspect::All, 0, 0)?;
    let clamped = RenderPipelineOptions::default().with_depth_clamp(true);
    let misses = b.device.pipeline_cache_stats().misses;
    let state = state(format, CompareFunction::Always, true);
    for (options, instance, range, expected) in [
        (RenderPipelineOptions::default(), BEHIND, [0.0, 1.0], 0.4),
        (RenderPipelineOptions::default(), BEFORE, [0.0, 1.0], 0.4),
        (clamped, BEHIND, [0.0, 1.0], 1.0),
        (clamped, BEFORE, [0.0, 1.0], 0.0),
        (clamped, BEHIND, [0.25, 0.5], 0.5),
        (clamped, BEFORE, [0.25, 0.5], 0.25),
        (clamped, MIDDLE, [0.0, 1.0], 0.5),
    ] {
        let empty = b.empty;
        let pipeline = b.pipeline(empty, None, Some(state), options)?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: whole,
                    depth_ops: Some(Operations::clear(0.4)),
                    stencil_ops: None,
                }),
            });
            pass.set_pipeline(pipeline);
            pass.set_viewport(0.0, 0.0, SIDE as f32, SIDE as f32, range[0], range[1]);
            pass.draw(0..4, instance..instance + 1);
        }
        b.device.submit([e.finish()])?;
        let what = format!("{options:?} instance {instance} in {range:?}");
        b.expect_depth(&what, texture, [0, 0], false, |_, _| expected)?;
    }
    // The option is part of what makes two pipelines equal: the two kinds, and the reader.
    assert_eq!(b.device.pipeline_cache_stats().misses - misses, 3);
    Ok(())
}

/// Every provider can do without the clamp, and without the guarantee for reads of other texels
/// than one's own, and says so.
fn missing_features(provider: Provider) -> Result {
    let instance = Instance::try_new(&InstanceDescriptor::default(), provider)?;
    let whole = instance.try_adapters()?.remove(0);
    for feature in [
        DeviceFeatures::DEPTH_CLAMP,
        DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL,
    ] {
        let adapter = whole.without_features(feature);
        assert!(!adapter.features().contains(feature));
        let desc = DeviceDescriptor::default();
        let asked = adapter.request_device_with_features(&desc, feature);
        assert_eq!(asked.err(), Some(RhiError::UnsupportedFeatures(feature)));
        if whole.features().contains(feature) {
            let device = whole.request_device_with_features(&desc, feature)?;
            assert_eq!(device.features(), feature);
        }
    }
    let missing = RhiError::UnsupportedFeatures(DeviceFeatures::DEPTH_CLAMP);

    let mut b = bench(provider, DeviceFeatures::empty())?;
    let state = state(TextureFormat::Depth32Float, CompareFunction::Less, true);
    let options = RenderPipelineOptions::default().with_depth_clamp(true);
    let empty = b.empty;
    assert_eq!(b.pipeline(empty, None, Some(state), options), Err(missing));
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
    copies_null, copies_native: copies;
    read_only_null, read_only_native: read_only;
    clamp_null, clamp_native: clamp;
    missing_features_null, missing_features_native: missing_features;
}
