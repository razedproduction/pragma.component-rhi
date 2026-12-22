//! Native render passes, graphics pipelines from registry stages and draws (DECISIONS.md
//! #60). Run with `--ignored` on Vulkan hardware.
#![forbid(unsafe_code)]
#![allow(clippy::chunks_exact_to_as_chunks)]
use pragma_rhi_vk::{
    Adapter, Address, BindingKind, BufferKind, BufferLayout, BufferUse, ColorAttachmentSpec,
    ColorTargetSpec, Command, Device, Error, GroupEntry, ImageKind, ImageUse, LayoutBinding,
    Loader, PassSpec, RenderPipelineSpec, SampleKind, SamplerSpec, Stages, TexelFormat,
    TexturePoint, TextureSpec, TrustedModule, VertexAttributeSpec, VertexBufferSpec, VertexFormat,
    ViewAspect, ViewKind, ViewSpec,
};

type T = Result<(), Error>;
const SIDE: u32 = 16;
const BYTES: u64 = (SIDE * SIDE * 4) as u64;

fn adapter() -> Result<Adapter, Error> {
    Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)
}

fn module(name: &str) -> Result<TrustedModule, Error> {
    TrustedModule::named(name).ok_or(Error::Invalid)
}

/// The column-major transform and scale under which `colorUniformVS` passes positions
/// through: the closed profile's fixture.
const TRANSFORM: [f32; 20] = [
    0.0, 2.0, 0.0, 0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
    0.25, 0.5, 1.0, 1.0,
];

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
/// One triangle over the whole target.
const FULL: [[f32; 2]; 3] = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
/// Two triangles over the upper half (+Y is up).
const UPPER: [[f32; 2]; 6] = [
    [-1.0, 0.0],
    [1.0, 0.0],
    [-1.0, 1.0],
    [-1.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
];

fn pixel(bytes: &[u8], x: u32, y: u32) -> [u8; 4] {
    let at = y.saturating_mul(SIDE).saturating_add(x).saturating_mul(4) as usize;
    bytes
        .get(at..)
        .and_then(|rest| rest.first_chunk::<4>().copied())
        .unwrap_or([9; 4])
}

fn draw(vertices: u32) -> Command {
    Command::Draw {
        vertices,
        instances: 1,
        first_vertex: 0,
        first_instance: 0,
    }
}

fn targets() -> [Option<ColorTargetSpec>; 1] {
    [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm))]
}

/// A device with one colour target, a readback buffer and the pipeline of
/// `colorUniformVS` and `colorPS`.
struct Scene {
    d: Device,
    target: u64,
    view: u64,
    out: u64,
    pipeline: u64,
    group: u64,
    index: u64,
}

impl Scene {
    fn new() -> Result<Self, Error> {
        let mut d = adapter()?.open()?;
        let target = d.create_texture(&TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [SIDE, SIDE, 1],
            1,
            1,
            ImageUse::new(true, false, true, false, true),
        ))?;
        let view = d.create_texture_view(
            target,
            &ViewSpec::new(ViewKind::D2, ViewAspect::All, [0, 1], [0, 1]),
        )?;
        let out = d.allocate_buffer(BYTES, BufferUse::default())?;
        let set = d.create_set_layout(&[LayoutBinding::new(
            0,
            BufferKind::Uniform,
            false,
            Stages::new(false, true, false),
        )])?;
        let layout = d.create_pipeline_layout(&[set])?;
        let uniform = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
        d.write(uniform, 0, &TRANSFORM.map(f32::to_le_bytes).concat())?;
        let group = d.create_bind_group(set, &[GroupEntry::new(0, uniform, 0, 80)])?;
        let attributes = [
            VertexAttributeSpec::new(0, VertexFormat::Float32x2, 0),
            VertexAttributeSpec::new(1, VertexFormat::Unorm8x4, 8),
        ];
        let buffers = [VertexBufferSpec::new(12, false, &attributes)];
        let targets = targets();
        let mut spec = RenderPipelineSpec::new(layout, module("colorUniformVS")?);
        spec.fragment = Some(module("colorPS")?);
        spec.buffers = &buffers;
        spec.targets = &targets;
        let pipeline = d.create_render_pipeline(&spec)?;
        assert_eq!(pipeline, d.create_render_pipeline(&spec)?);
        Ok(Self {
            d,
            target,
            view,
            out,
            pipeline,
            group,
            index: 0,
        })
    }

    fn pass(&self, clear: bool) -> PassSpec {
        let mut color = ColorAttachmentSpec::new(self.view);
        color.clear = clear.then_some([0.0, 0.0, 1.0, 1.0]);
        let mut pass = PassSpec::default();
        pass.colors[0] = Some(color);
        pass
    }

    /// A vertex buffer of `positions`, all red.
    fn vertices(&mut self, positions: &[[f32; 2]]) -> Result<u64, Error> {
        let mut bytes = Vec::new();
        for [x, y] in positions {
            bytes.extend_from_slice(&x.to_le_bytes());
            bytes.extend_from_slice(&y.to_le_bytes());
            bytes.extend_from_slice(&RED);
        }
        let mut usage = BufferUse::default();
        usage.vertex = true;
        let id = self.d.allocate_buffer(bytes.len() as u64, usage)?;
        self.d.write(id, 0, &bytes)?;
        Ok(id)
    }

    fn start(&mut self, pass: &PassSpec, vertices: u64, size: u64) -> T {
        self.d.record_pass(pass)?;
        self.d.record(Command::RenderPipeline(self.pipeline))?;
        self.d.record_group(0, self.group, &[])?;
        self.d.record(Command::VertexBuffer {
            slot: 0,
            buffer: vertices,
            offset: 0,
            size,
        })
    }

    /// Submits the recorded stream plus a readback; returns the pixels.
    fn finish(&mut self) -> Result<Vec<u8>, Error> {
        self.d.record(Command::FromTexture {
            src: TexturePoint::new(self.target, 0, [0; 3]),
            dst: self.out,
            layout: BufferLayout::new(0, u64::from(SIDE) * 4, u64::from(SIDE)),
            size: [SIDE, SIDE, 1],
        })?;
        self.d.submit_recorded(self.index.saturating_add(1))?;
        self.index = self.index.saturating_add(1);
        self.d.poll(Some(self.index))?;
        self.d.read(self.out, 0, BYTES)
    }

    fn rejected(&mut self) -> bool {
        matches!(
            self.d.submit_recorded(self.index.saturating_add(1)),
            Err(Error::Interface(_))
        )
    }
}

#[test]
#[ignore = "Vulkan hardware"]
fn clears_draws_and_loads_with_y_up() -> T {
    let mut s = Scene::new()?;
    let upper = s.vertices(&UPPER)?;
    let pass = s.pass(true);
    s.start(&pass, upper, 72)?;
    s.d.record(draw(6))?;
    s.d.record(Command::EndPass)?;
    let pixels = s.finish()?;
    assert_eq!(pixel(&pixels, 8, 2), RED);
    assert_eq!(pixel(&pixels, 8, 13), BLUE);
    // A load keeps what the last pass stored.
    let pass = s.pass(false);
    s.d.record_pass(&pass)?;
    s.d.record(Command::EndPass)?;
    assert_eq!(s.finish()?, pixels);
    Ok(())
}

/// Every draw that would read past a bound buffer, or a pass used wrongly, rejects the
/// whole stream and changes nothing.
#[test]
#[ignore = "Vulkan hardware"]
fn rejects_out_of_range_draws_and_broken_streams() -> T {
    let mut s = Scene::new()?;
    let full = s.vertices(&FULL)?;
    let pass = s.pass(true);
    s.start(&pass, full, 36)?;
    s.d.record(draw(3))?;
    s.d.record(Command::EndPass)?;
    let before = s.finish()?;
    assert_eq!(pixel(&before, 0, 15), RED);
    for bad in [
        draw(4),
        draw(u32::MAX),
        Command::Draw {
            vertices: 3,
            instances: 1,
            first_vertex: u32::MAX,
            first_instance: 0,
        },
        // A transfer inside a pass.
        Command::Clear(s.out, 0, 4),
    ] {
        let pass = s.pass(true);
        s.start(&pass, full, 36)?;
        s.d.record(bad)?;
        s.d.record(Command::EndPass)?;
        assert!(s.rejected(), "accepted {bad:?}");
    }
    // A pass without its end, and a draw outside a pass.
    let pass = s.pass(true);
    s.start(&pass, full, 36)?;
    assert!(s.rejected());
    s.d.record(draw(3))?;
    assert!(s.rejected());
    assert_eq!(s.finish()?, before);
    Ok(())
}

/// Indirect arguments are bounded on the device: a draw past a buffer or with a first
/// instance draws nothing, a draw in range draws.
#[test]
#[ignore = "Vulkan hardware"]
fn indirect_arguments_are_bounded_on_the_device() -> T {
    let mut s = Scene::new()?;
    let full = s.vertices(&FULL)?;
    let args =
        s.d.allocate_buffer(256, BufferUse::new(false, false, true))?;
    for (words, drawn) in [
        ([3u32, 1, 0, 0], true),
        ([4, 1, 0, 0], false),
        ([3, 1, 1, 0], false),
        ([3, 1, u32::MAX, 0], false),
        ([u32::MAX, 1, 0, 0], false),
        ([3, 1, 0, 1], false),
    ] {
        s.d.write(args, 0, &words.map(u32::to_le_bytes).concat())?;
        let pass = s.pass(true);
        s.start(&pass, full, 36)?;
        s.d.record(Command::DrawIndirect(args, 0))?;
        s.d.record(Command::EndPass)?;
        let expected = if drawn { RED } else { BLUE };
        assert_eq!(pixel(&s.finish()?, 8, 8), expected, "{words:?}");
    }
    // Indexed: indices 0, 1, 2 and one past the vertices.
    let mut usage = BufferUse::default();
    usage.index = true;
    let index = s.d.allocate_buffer(16, usage)?;
    s.d.write(index, 0, &[0u32, 1, 2, 7].map(u32::to_le_bytes).concat())?;
    for (words, drawn) in [
        ([3u32, 1, 0, 0, 0], true),
        ([3, 1, 2, 0, 0], false),
        ([5, 1, 0, 0, 0], false),
        ([3, 1, u32::MAX, 0, 0], false),
        ([3, 1, 0, 4, 0], false),
        ([3, 1, 0, u32::MAX - 3, 0], false),
        ([3, 1, 0, 0, 1], false),
    ] {
        s.d.write(args, 0, &words.map(u32::to_le_bytes).concat())?;
        let pass = s.pass(true);
        s.start(&pass, full, 36)?;
        s.d.record(Command::IndexBuffer {
            buffer: index,
            offset: 0,
            size: 16,
            wide: true,
        })?;
        s.d.record(Command::DrawIndexedIndirect(args, 0))?;
        s.d.record(Command::EndPass)?;
        let expected = if drawn { RED } else { BLUE };
        assert_eq!(pixel(&s.finish()?, 8, 8), expected, "{words:?}");
    }
    Ok(())
}

/// The particle kernel moves a particle and the particle pair draws it from the same
/// buffer; only the image is read back.
#[test]
#[ignore = "Vulkan hardware"]
fn compute_then_draw_from_one_buffer() -> T {
    let mut s = Scene::new()?;
    let particles =
        s.d.allocate_buffer(16, BufferUse::new(true, false, false))?;
    // One step of +1.0 clip units in x puts the triangle's centroid on the centre of
    // pixel (12, 7); it is one pixel wide.
    let start = [-28672i32, 5461, 65536, 0];
    s.d.write(particles, 0, &start.map(i32::to_le_bytes).concat())?;
    let params =
        s.d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    s.d.write(params, 0, &1u32.to_le_bytes())?;
    let compute = Stages::new(true, false, false);
    let kernel_set = s.d.create_set_layout(&[
        LayoutBinding::new(0, BufferKind::Storage, false, compute),
        LayoutBinding::new(1, BufferKind::Uniform, false, compute),
    ])?;
    let kernel_layout = s.d.create_pipeline_layout(&[kernel_set])?;
    let kernel =
        s.d.create_compute_pipeline(kernel_layout, module("particle")?)?;
    let kernel_group = s.d.create_bind_group(
        kernel_set,
        &[
            GroupEntry::new(0, particles, 0, 16),
            GroupEntry::new(1, params, 0, 16),
        ],
    )?;
    let draw_set = s.d.create_set_layout(&[LayoutBinding::new(
        0,
        BufferKind::Storage,
        false,
        Stages::new(false, true, false),
    )])?;
    let draw_layout = s.d.create_pipeline_layout(&[draw_set])?;
    let targets = targets();
    let mut spec = RenderPipelineSpec::new(draw_layout, module("particleVS")?);
    spec.fragment = Some(module("particlePS")?);
    spec.targets = &targets;
    let particle_pipeline = s.d.create_render_pipeline(&spec)?;
    let draw_group =
        s.d.create_bind_group(draw_set, &[GroupEntry::new(0, particles, 0, 16)])?;

    s.d.record(Command::Pipeline(kernel))?;
    s.d.record_group(0, kernel_group, &[])?;
    s.d.record(Command::Dispatch([1, 1, 1]))?;
    let pass = s.pass(true);
    s.d.record_pass(&pass)?;
    s.d.record(Command::RenderPipeline(particle_pipeline))?;
    s.d.record_group(0, draw_group, &[])?;
    s.d.record(draw(3))?;
    s.d.record(Command::EndPass)?;
    let pixels = s.finish()?;
    // The particle is now in column 12 of 16, and no longer in column 4.
    assert_eq!(pixel(&pixels, 12, 7), [0, 255, 0, 255]);
    assert_eq!(pixel(&pixels, 4, 7), BLUE);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn an_attachment_cannot_be_sampled_in_its_own_pass() -> T {
    let mut s = Scene::new()?;
    let fragment = Stages::new(false, false, true);
    let texture = BindingKind::Texture {
        view: ViewKind::D2,
        sample: SampleKind::Float,
    };
    let sampler = BindingKind::Sampler {
        comparison: false,
        filtering: true,
    };
    let set = s.d.create_set_layout(&[
        LayoutBinding::resource(0, texture, fragment),
        LayoutBinding::resource(1, sampler, fragment),
        LayoutBinding::resource(2, sampler, fragment),
    ])?;
    let layout = s.d.create_pipeline_layout(&[set])?;
    let attributes = [
        VertexAttributeSpec::new(0, VertexFormat::Float32x2, 0),
        VertexAttributeSpec::new(1, VertexFormat::Float32x2, 8),
    ];
    let buffers = [VertexBufferSpec::new(16, false, &attributes)];
    let targets = targets();
    let mut spec = RenderPipelineSpec::new(layout, module("quadVS")?);
    spec.fragment = Some(module("quadPS")?);
    spec.buffers = &buffers;
    spec.targets = &targets;
    let pipeline = s.d.create_render_pipeline(&spec)?;
    let linear = s.d.create_sampler(&SamplerSpec::new(
        [Address::ClampToEdge; 3],
        [false; 3],
        [0.0, 32.0],
        None,
        1,
    ))?;
    let group = s.d.create_bind_group(
        set,
        &[
            GroupEntry::view(0, s.view),
            GroupEntry::sampler(1, linear),
            GroupEntry::sampler(2, linear),
        ],
    )?;
    let mut usage = BufferUse::default();
    usage.vertex = true;
    let vertices = s.d.allocate_buffer(48, usage)?;
    let pass = s.pass(true);
    s.d.record_pass(&pass)?;
    s.d.record(Command::RenderPipeline(pipeline))?;
    s.d.record_group(0, group, &[])?;
    s.d.record(Command::VertexBuffer {
        slot: 0,
        buffer: vertices,
        offset: 0,
        size: 48,
    })?;
    s.d.record(draw(3))?;
    s.d.record(Command::EndPass)?;
    assert!(s.rejected());
    Ok(())
}
