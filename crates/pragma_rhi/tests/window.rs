//! The contract of `tests/surface.rs` on real windows (DECISIONS.md #69 to #71): every program
//! runs on every window system of the session (Win32, or
//! Xlib and Xcb where `DISPLAY` is set, and Wayland where `WAYLAND_DISPLAY` is). They need a
//! display and a Vulkan driver, so they are ignored by default:
//!
//! ```text
//! xvfb-run -a cargo test -p pragma_rhi --all-features --test window -- --ignored --nocapture --test-threads=1
//! ```
//!
//! `PRAGMA_WINDOW` names one window system to run alone.
#![cfg(feature = "native")]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::expect_used,
    clippy::panic
)]

#[path = "common/quad.rs"]
mod quad;
#[path = "common/window.rs"]
mod window;

use pragma_rhi::*;
use quad::Quad;
use std::error::Error;
use std::sync::Arc;
use std::time::{Duration, Instant};
use window::{Kind, Window};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const SIZE: (u32, u32) = (96, 64);
const BACK: Color = Color::new(0.2, 0.4, 0.6, 1.0);

fn kinds() -> Vec<Kind> {
    let only = std::env::var("PRAGMA_WINDOW").ok();
    let mut kinds = Kind::available();
    kinds.retain(|k| {
        only.as_deref()
            .is_none_or(|only| format!("{k:?}").eq_ignore_ascii_case(only))
    });
    assert!(!kinds.is_empty(), "no window system in this session");
    kinds
}

/// Run `program` on every window system.
fn each(program: impl Fn(Kind) -> Result) -> Result {
    for kind in kinds() {
        eprintln!("-- Native on {kind:?}");
        program(kind)?;
    }
    Ok(())
}

fn instance() -> Result<Instance> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    Ok(Instance::try_new(&desc, Provider::Native)?)
}

/// The first adapter that presents to `surface`.
fn adapter(instance: &Instance, surface: &Surface) -> Result<Adapter> {
    let found = instance
        .try_adapters()?
        .into_iter()
        .find(|a| a.surface_capabilities(surface).is_supported());
    Ok(found.ok_or("no adapter presents to this window")?)
}

struct Rig {
    window: Arc<Window>,
    // The drop orders have their own program.
    surface: Surface,
    device: Device,
    adapter: Adapter,
    instance: Instance,
}

fn rig(kind: Kind) -> Result<Rig> {
    let window = Window::open(kind, SIZE.0, SIZE.1).ok_or("no window")?;
    let instance = instance()?;
    let surface = instance.create_surface(window.clone())?;
    let adapter = adapter(&instance, &surface)?;
    let device = adapter.request_device(&DeviceDescriptor::default())?;
    Ok(Rig {
        window,
        surface,
        device,
        adapter,
        instance,
    })
}

fn config(caps: &SurfaceCapabilities, (width, height): (u32, u32)) -> SurfaceConfiguration {
    let unorm = [TextureFormat::Bgra8Unorm, TextureFormat::Rgba8Unorm];
    let format = unorm.into_iter().find(|f| caps.formats.contains(f));
    let copies = TextureUsages::COPY_SRC | TextureUsages::COPY_DST;
    SurfaceConfiguration {
        format: format.unwrap_or(caps.formats[0]),
        usage: TextureUsages::RENDER_ATTACHMENT | (caps.usages & copies),
        width,
        height,
        ..SurfaceConfiguration::default()
    }
}

impl Rig {
    fn configure(&mut self, size: (u32, u32)) -> Result<SurfaceConfiguration> {
        let config = config(&self.device.surface_capabilities(&self.surface), size);
        self.device.configure_surface(&mut self.surface, &config)?;
        Ok(config)
    }
}

impl Rig {
    /// The size in the capabilities once it is `size`: a window system may take a moment. None
    /// on Wayland, where the swapchain sets the size.
    fn size_becomes(&self, kind: Kind, size: (u32, u32)) -> Result<Option<(u32, u32)>> {
        let expected = (kind.sized()).then_some(size);
        let mut current = None;
        for _ in 0..50 {
            self.window.pump();
            let caps = self.device.surface_capabilities(&self.surface);
            assert!(caps.is_supported());
            current = caps.current_size;
            if current == expected {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(current, expected);
        let seen = self.adapter.surface_capabilities(&self.surface);
        assert_eq!(seen.current_size, expected);
        Ok(current)
    }
}

fn fault<T: std::fmt::Debug>(result: std::result::Result<T, RhiError>) -> SurfaceError {
    match result {
        Err(RhiError::Surface(error)) => error,
        other => panic!("expected a surface error, got {other:?}"),
    }
}

/// The next frame. A window that just changed may need a few tries and a new configuration.
fn acquire(d: &mut Device, surface: &mut Surface) -> Result<SurfaceFrame> {
    let config = surface.configuration().ok_or("not configured")?;
    for _ in 0..50 {
        match d.acquire_frame(surface) {
            Ok(frame) => return Ok(frame),
            Err(RhiError::Surface(SurfaceError::Outdated)) => {
                d.configure_surface(surface, &config)?;
            }
            Err(RhiError::Surface(SurfaceError::Timeout | SurfaceError::Occluded)) => {}
            Err(err) => return Err(err.into()),
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    Err("no frame within the tries".into())
}

fn clear(view: TextureView, color: Color) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(Some("clear"));
    encoder
        .begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(view, color))],
            ..RenderPassDescriptor::default()
        })
        .end();
    encoder.finish()
}

fn row(width: u32) -> u32 {
    (width * 4).next_multiple_of(256)
}

/// A buffer for the texels of one image, and the command that copies them.
fn readback(d: &mut Device, texture: Texture, size: (u32, u32)) -> Result<(Buffer, CommandBuffer)> {
    let bytes = u64::from(row(size.0)) * u64::from(size.1);
    let out = d.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
    })?;
    let mut encoder = CommandEncoder::new(Some("readback"));
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo::new(texture),
        TexelCopyBufferInfo {
            buffer: out,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row(size.0)),
                rows_per_image: None,
            },
        },
        extent(size),
    );
    Ok((out, encoder.finish()))
}

fn extent((width, height): (u32, u32)) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

/// The texels without the padding of the rows; frees the buffer.
fn texels(d: &mut Device, buffer: Buffer, size: (u32, u32)) -> Result<Vec<u8>> {
    let row = row(size.0) as usize;
    let bytes = d.read_buffer(buffer, 0, row as u64 * u64::from(size.1))?;
    d.destroy_buffer(buffer)?;
    let used = size.0 as usize * 4;
    Ok(bytes.chunks(row).flat_map(|r| r[..used].to_vec()).collect())
}

/// Acquire, present or discard, and what each refuses. As `tests/surface.rs` on Null.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn the_protocol_is_that_of_the_null_backend() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let (d, s) = (&mut r.device, &mut r.surface);
        assert_eq!(fault(d.acquire_frame(s)), SurfaceError::NotConfigured);
        assert_eq!(fault(d.present(s)), SurfaceError::NoFrame);
        assert_eq!(fault(d.discard_frame(s)), SurfaceError::NoFrame);
        let good = config(&d.surface_capabilities(s), SIZE);
        for bad in [
            SurfaceConfiguration { width: 0, ..good },
            SurfaceConfiguration {
                format: TextureFormat::R8Unorm,
                ..good
            },
        ] {
            let refused = fault(d.configure_surface(s, &bad));
            assert!(matches!(refused, SurfaceError::InvalidConfiguration(_)));
        }
        assert_eq!(s.configuration(), None);
        d.configure_surface(s, &good)?;
        let frame = acquire(d, s)?;
        assert!(s.has_frame());
        assert_eq!(d.texture_info(frame.texture)?.format, good.format);
        assert_eq!(d.texture_info(frame.texture)?.size, extent(SIZE));
        assert_eq!(fault(d.acquire_frame(s)), SurfaceError::FrameAcquired);
        assert_eq!(
            fault(d.configure_surface(s, &good)),
            SurfaceError::FrameAcquired
        );
        assert_eq!(
            fault(d.destroy_texture(frame.texture)),
            SurfaceError::SurfaceTexture
        );
        let extra = d.create_texture_view(frame.texture, &TextureViewDescriptor::default())?;
        assert!(matches!(
            d.present(s),
            Err(RhiError::ResourceInUse { dependents: 1, .. })
        ));
        // The extra view is a view like any other.
        d.submit([clear(extra, BACK)])?;
        d.destroy_texture_view(extra)?;
        d.present(s)?;
        assert_eq!(s.presents(), 1);
        assert!(matches!(
            d.texture_info(frame.texture),
            Err(RhiError::StaleHandle { .. })
        ));
        assert!(d.submit([clear(frame.view, BACK)]).is_err(), "a stale view");
        let frame = acquire(d, s)?;
        d.submit([clear(frame.view, BACK)])?;
        d.discard_frame(s)?;
        assert_eq!(s.presents(), 1, "a discarded frame is not presented");
        assert!(matches!(
            d.texture_info(frame.texture),
            Err(RhiError::StaleHandle { .. })
        ));
        acquire(d, s)?;
        d.present(s)?;
        assert_eq!(d.live(ResourceKind::Texture), 0);
        assert_eq!(d.live(ResourceKind::TextureView), 0);

        // Another device configures the surface for itself, also with a frame acquired here.
        let mut other = r.adapter.request_device(&DeviceDescriptor::default())?;
        assert_eq!(fault(other.acquire_frame(s)), SurfaceError::OtherDevice);
        let frame = acquire(d, s)?;
        d.submit([clear(frame.view, BACK)])?;
        other.configure_surface(s, &good)?;
        let frame = acquire(&mut other, s)?;
        other.submit([clear(frame.view, BACK)])?;
        other.present(s)?;
        assert_eq!(fault(d.acquire_frame(s)), SurfaceError::OtherDevice);
        d.wait_idle()?;
        Ok(())
    })
}

/// The commands of one picture in three submissions: a cleared pass, a pass that keeps it and
/// draws, and the copy out.
fn picture(d: &mut Device, quad: &Quad, target: (Texture, TextureView)) -> Result<Vec<u8>> {
    quad.place(d, -0.25, 0.25)?;
    d.submit([clear(target.1, BACK)])?;
    let mut encoder = CommandEncoder::new(Some("quad"));
    quad.draw(&mut encoder, target.1, None);
    d.submit([encoder.finish()])?;
    let (out, copy) = readback(d, target.0, SIZE)?;
    d.submit([copy])?;
    texels(d, out, SIZE)
}

/// The picture as the commands define it: the cleared colour, and a quad over 48 x 32 pixels
/// whose colour runs from corner to corner. Each channel is within one step of 255.
fn check_drawn(format: TextureFormat, picture: &[u8]) {
    let (swapped, srgb) = match format {
        TextureFormat::Bgra8Unorm => (true, false),
        TextureFormat::Bgra8UnormSrgb => (true, true),
        TextureFormat::Rgba8Unorm => (false, false),
        TextureFormat::Rgba8UnormSrgb => (false, true),
        other => return eprintln!("{other:?}: the picture is compared, not computed"),
    };
    let encode = |c: f64| {
        let c = match (srgb, c <= 0.003_130_8) {
            (false, _) => c,
            (true, true) => c * 12.92,
            (true, false) => 1.055 * c.powf(1.0 / 2.4) - 0.055,
        };
        (c * 255.0).round()
    };
    let (pixels, _) = picture.as_chunks::<4>();
    for (at, pixel) in (0..).zip(pixels) {
        let (x, y) = (at % SIZE.0, at / SIZE.0);
        let color = if (12..60).contains(&x) && (8..40).contains(&y) {
            let across = (f64::from(x - 12) + 0.5) / 48.0;
            let up = 1.0 - (f64::from(y - 8) + 0.5) / 32.0;
            [1.0, across, up]
        } else {
            [BACK.r, BACK.g, BACK.b]
        };
        let mut expected = color.map(encode);
        if swapped {
            expected.reverse();
        }
        for (found, expected) in pixel.iter().zip(expected) {
            assert!(
                (f64::from(*found) - expected).abs() <= 1.0,
                "{format:?} at {x}, {y}: {pixel:?}, not {expected:?}"
            );
        }
        assert_eq!(pixel[3], 255);
    }
}

/// What is rendered into an acquired image is what the commands define and what they render
/// offscreen.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn pixels_are_the_computed_ones_and_those_of_an_offscreen_target() -> Result {
    let pictures = std::cell::RefCell::new(Vec::new());
    each(|kind| {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        let (d, s) = (&mut r.device, &mut r.surface);
        if !config.usage.contains(TextureUsages::COPY_SRC) {
            eprintln!("the surface has no COPY_SRC: pixels not checked");
            return Ok(());
        }
        let quad = Quad::new(d, config.format)?;
        let texture = d.create_texture(&TextureDescriptor {
            label: None,
            size: extent(SIZE),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        })?;
        let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
        let expected = picture(d, &quad, (texture, view))?;
        let corner = &expected[..4];
        assert_ne!(corner, [0; 4]);
        assert!(expected.chunks(4).any(|t| t != corner), "the quad is there");
        check_drawn(config.format, &expected);
        // More frames than images, so every image is used again.
        for _ in 0..8 {
            let frame = acquire(d, s)?;
            assert!(picture(d, &quad, (frame.texture, frame.view))? == expected);
            d.present(s)?;
        }
        pictures.borrow_mut().push((config.format, expected));
        Ok(())
    })?;
    let pictures = pictures.into_inner();
    for (format, picture) in &pictures {
        let first = &pictures[0];
        assert!(*format != first.0 || *picture == first.1);
    }
    eprintln!("pictures equal: {}", pictures.len());
    Ok(())
}

/// The acquired image as a copy destination and, where the surface allows it, as a texture.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn an_acquired_image_takes_copies_and_is_sampled() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let caps = r.device.surface_capabilities(&r.surface);
        eprintln!("{caps:?}");
        let copies = TextureUsages::COPY_SRC | TextureUsages::COPY_DST;
        if !caps.usages.contains(copies) {
            eprintln!("the surface has no copies: not checked");
            return Ok(());
        }
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT
                | (caps.usages & (copies | TextureUsages::TEXTURE_BINDING)),
            ..config(&caps, SIZE)
        };
        let (d, s) = (&mut r.device, &mut r.surface);
        d.configure_surface(s, &config)?;
        let data: Vec<u8> = (0..row(SIZE.0) * SIZE.1)
            .map(|i| (i % 256 * 7) as u8)
            .collect();
        let layout = TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row(SIZE.0)),
            rows_per_image: None,
        };
        let source = d.create_buffer(&BufferDescriptor {
            label: None,
            size: data.len() as u64,
            usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        })?;
        d.write_buffer(source, 0, &data)?;
        for _ in 0..4 {
            let frame = acquire(d, s)?;
            let target = TexelCopyTextureInfo::new(frame.texture);
            let mut encoder = CommandEncoder::new(Some("upload"));
            let from = TexelCopyBufferInfo {
                buffer: source,
                layout,
            };
            encoder.copy_buffer_to_texture(from, target, extent(SIZE));
            let (out, copy) = readback(d, frame.texture, SIZE)?;
            d.submit([encoder.finish(), copy])?;
            let used = SIZE.0 as usize * 4;
            let rows = data.chunks(row(SIZE.0) as usize);
            let mut expected: Vec<u8> = rows.flat_map(|r| r[..used].to_vec()).collect();
            assert!(texels(d, out, SIZE)? == expected);
            if config.usage.contains(TextureUsages::TEXTURE_BINDING) {
                if config.format == TextureFormat::Bgra8Unorm {
                    expected.chunks_mut(4).for_each(|t| t.swap(0, 2));
                }
                sample(d, frame.view, &expected)?;
            }
            d.present(s)?;
        }
        Ok(())
    })
}

/// Reads the frame through a sampler in a compute shader: `expected` texels as red, green, blue
/// and alpha, one word each.
fn sample(d: &mut Device, view: TextureView, expected: &[u8]) -> Result {
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty,
    };
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            entry(
                0,
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
            ),
            entry(1, BindingType::Sampler(SamplerBindingType::NonFiltering)),
            entry(
                2,
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ],
    })?;
    let size = expected.len() as u64;
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    })?;
    let sampler = d.create_sampler(&SamplerDescriptor::default())?;
    let resources = [
        BindingResource::TextureView(view),
        BindingResource::Sampler(sampler),
        BindingResource::Buffer(BufferBinding {
            buffer,
            offset: 0,
            size: None,
        }),
    ];
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| BindGroupEntry { binding, resource })
        .collect();
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let bytes = include_bytes!("../../pragma_rhi_vk/shaders/texsample.spv");
    let words: Vec<_> = bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout: pipeline_layout,
        module,
        entry_point: Some("main"),
    })?;
    let mut encoder = CommandEncoder::new(Some("sample"));
    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(SIZE.0.div_ceil(8), SIZE.1.div_ceil(8), 1);
    pass.end();
    d.submit([encoder.finish()])?;
    assert!(d.read_buffer(buffer, 0, size)? == expected, "sampled");
    d.destroy_bind_group(group)?;
    Ok(())
}

/// A frame without a submission is zero, also when its image was drawn to before.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_frame_without_a_submission_is_presented_empty() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        let (d, s) = (&mut r.device, &mut r.surface);
        for round in 0..12 {
            let frame = acquire(d, s)?;
            match round % 4 {
                0 => {
                    d.submit([clear(frame.view, Color::WHITE)])?;
                }
                // Read before anything is written.
                1 if config.usage.contains(TextureUsages::COPY_SRC) => {
                    let (out, copy) = readback(d, frame.texture, SIZE)?;
                    d.submit([copy])?;
                    let zero = texels(d, out, SIZE)?.iter().all(|b| *b == 0);
                    assert!(zero, "round {round}");
                }
                // Drawn and given back.
                2 => {
                    d.submit([clear(frame.view, Color::WHITE)])?;
                    d.discard_frame(s)?;
                    continue;
                }
                _ => {}
            }
            d.present(s)?;
        }
        d.wait_idle()?;
        Ok(())
    })
}

/// Frames discarded one after another never use up the swapchain.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn discarded_frames_are_not_lost() -> Result {
    for kind in kinds() {
        let mut r = rig(kind)?;
        r.configure(SIZE)?;
        let (d, s) = (&mut r.device, &mut r.surface);
        for round in 0..20 {
            let frame = acquire(d, s)?;
            if round % 3 != 0 {
                d.submit([clear(frame.view, BACK)])?;
            }
            d.discard_frame(s)?;
        }
        acquire(d, s)?;
        d.present(s)?;
    }
    Ok(())
}

/// The window changes under the swapchain: reported, then configured again.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_resized_window_is_outdated_until_configured() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        let frame = acquire(&mut r.device, &mut r.surface)?;
        r.device.submit([clear(frame.view, BACK)])?;
        r.device.present(&mut r.surface)?;
        for size in [(150, 70), (40, 90), SIZE] {
            r.window.resize(size.0, size.1);
            if kind.sized() {
                // An X11 driver learns of it from the server, within a few frames.
                let mut told = false;
                for _ in 0..50 {
                    match r.device.acquire_frame(&mut r.surface) {
                        Err(RhiError::Surface(SurfaceError::Outdated)) => told = true,
                        Ok(frame) => {
                            told = frame.suboptimal;
                            r.device.present(&mut r.surface)?;
                        }
                        Err(err) => return Err(err.into()),
                    }
                    if told {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                assert!(told, "nobody reported the new size");
            }
            // What the surface says, or the window where nobody tells.
            let current = r.size_becomes(kind, size)?;
            let (width, height) = current.unwrap_or(size);
            let config = SurfaceConfiguration {
                width,
                height,
                ..config
            };
            r.device.configure_surface(&mut r.surface, &config)?;
            let frame = acquire(&mut r.device, &mut r.surface)?;
            assert_eq!(r.device.texture_info(frame.texture)?.size, extent(size));
            r.device.submit([clear(frame.view, BACK)])?;
            r.device.present(&mut r.surface)?;
        }
        // Configured ahead of the window: a size it does not have yet gives no frame.
        if kind.sized() {
            r.configure((200, 100))?;
            assert_eq!(
                fault(r.device.acquire_frame(&mut r.surface)),
                SurfaceError::Outdated
            );
            r.window.resize(200, 100);
            let frame = acquire(&mut r.device, &mut r.surface)?;
            assert_eq!(
                r.device.texture_info(frame.texture)?.size,
                extent((200, 100))
            );
            r.device.present(&mut r.surface)?;
        }
        if r.window.minimize(true) {
            let minimized = r.device.acquire_frame(&mut r.surface);
            eprintln!("minimized: {minimized:?}");
            match minimized {
                Ok(_) => r.device.discard_frame(&mut r.surface)?,
                Err(RhiError::Surface(
                    SurfaceError::Occluded | SurfaceError::Outdated | SurfaceError::Timeout,
                )) => {}
                Err(err) => return Err(err.into()),
            }
            r.size_becomes(kind, (0, 0))?;
            r.window.minimize(false);
            acquire(&mut r.device, &mut r.surface)?;
            r.device.present(&mut r.surface)?;
        }
        Ok(())
    })
}

/// Two windows of one device, drawn in one submission and presented in either order.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn several_surfaces_share_a_device() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        let window = Window::open(kind, 50, 40).ok_or("no window")?;
        let mut second = r.instance.create_surface(window)?;
        let small = SurfaceConfiguration {
            width: 50,
            height: 40,
            ..config
        };
        r.device.configure_surface(&mut second, &small)?;
        for round in 0..12 {
            let (d, s) = (&mut r.device, &mut r.surface);
            let (a, b) = (acquire(d, s)?, acquire(d, &mut second)?);
            d.submit([clear(a.view, BACK), clear(b.view, Color::WHITE)])?;
            if round % 3 == 0 {
                // One of them once more, so the last use of the two differs.
                d.submit([clear(b.view, BACK)])?;
            }
            if round % 2 == 0 {
                d.present(s)?;
                d.present(&mut second)?;
            } else {
                d.present(&mut second)?;
                d.present(s)?;
            }
        }
        // One goes, the other keeps presenting.
        drop(second);
        let frame = acquire(&mut r.device, &mut r.surface)?;
        r.device.submit([clear(frame.view, BACK)])?;
        r.device.present(&mut r.surface)?;
        Ok(())
    })
}

/// Surface, device and instance go in every order, with a frame acquired and work in flight.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn everything_can_be_dropped_in_any_order() -> Result {
    each(|kind| {
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            for acquired in [false, true] {
                let mut r = rig(kind)?;
                r.configure(SIZE)?;
                let (d, s) = (&mut r.device, &mut r.surface);
                for _ in 0..3 {
                    let frame = acquire(d, s)?;
                    d.submit([clear(frame.view, BACK)])?;
                    d.present(s)?;
                }
                if acquired {
                    let frame = acquire(d, s)?;
                    d.submit([clear(frame.view, BACK)])?;
                }
                let window = Arc::downgrade(&r.window);
                let mut surface = Some(r.surface);
                let mut device = Some(r.device);
                let mut rest = Some((r.instance, r.adapter));
                drop(r.window);
                for what in order {
                    match what {
                        0 => {
                            assert!(window.upgrade().is_some(), "the surface keeps the window");
                            drop(surface.take());
                        }
                        1 => drop(device.take()),
                        _ => drop(rest.take()),
                    }
                }
                assert!(window.upgrade().is_none(), "the window is let go");
            }
        }
        Ok(())
    })
}

/// The frame's handles outlive its surface, but nothing can be done with them.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_frame_is_dead_without_its_surface() -> Result {
    for kind in kinds() {
        let mut r = rig(kind)?;
        r.configure(SIZE)?;
        let frame = acquire(&mut r.device, &mut r.surface)?;
        let drawn = [clear(frame.view, BACK)];
        r.device.submit_ref(&drawn)?;
        drop(r.surface);
        let refused = r.device.submit_ref(&drawn);
        eprintln!("after the surface: {refused:?}");
        assert!(refused.is_err());
        // The device goes on, also with a new surface of the same window.
        r.device.wait_idle()?;
        r.surface = r.instance.create_surface(r.window.clone())?;
        r.configure(SIZE)?;
        let frame = acquire(&mut r.device, &mut r.surface)?;
        r.device.submit([clear(frame.view, BACK)])?;
        r.device.present(&mut r.surface)?;
    }
    Ok(())
}

/// A surface ends on another thread while its device draws into the frame.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_surface_ends_while_its_frame_is_drawn_to() -> Result {
    for kind in kinds() {
        let mut r = rig(kind)?;
        r.configure(SIZE)?;
        let (mut drawn, mut refused) = (0, 0);
        for round in 0..60 {
            let frame = acquire(&mut r.device, &mut r.surface)?;
            let config = *r.surface.configuration().as_ref().ok_or("configured")?;
            let next = r.instance.create_surface(r.window.clone());
            let old = std::mem::replace(&mut r.surface, next?);
            let end = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_micros(round * 20));
                drop(old);
            });
            for _ in 0..20 {
                match r.device.submit([clear(frame.view, BACK)]) {
                    Ok(_) => drawn += 1,
                    Err(RhiError::DeviceLost) => return Err("the device was lost".into()),
                    Err(_) => {
                        refused += 1;
                        break;
                    }
                }
                let view = TextureViewDescriptor::default();
                if let Ok(view) = r.device.create_texture_view(frame.texture, &view) {
                    r.device.destroy_texture_view(view)?;
                }
            }
            end.join().map_err(|_| "the other thread panicked")?;
            r.device.configure_surface(&mut r.surface, &config)?;
        }
        eprintln!("{kind:?}: drawn {drawn}, refused {refused}");
        assert!(drawn > 0 && refused > 0);
    }
    Ok(())
}

/// A lost device's surface goes on with a new device.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_new_device_takes_the_surface_over_after_a_loss() -> Result {
    each(|kind| {
        for acquired in [false, true] {
            let mut r = rig(kind)?;
            let config = r.configure(SIZE)?;
            let frame = acquire(&mut r.device, &mut r.surface)?;
            r.device.submit([clear(frame.view, BACK)])?;
            if !acquired {
                r.device.present(&mut r.surface)?;
            }
            r.device.simulate_device_loss();
            assert!(matches!(
                r.device.present(&mut r.surface),
                Err(RhiError::DeviceLost | RhiError::Surface(SurfaceError::NoFrame))
            ));
            assert!(matches!(
                r.device.acquire_frame(&mut r.surface),
                Err(RhiError::DeviceLost)
            ));
            let mut device = r.adapter.request_device(&DeviceDescriptor::default())?;
            device.configure_surface(&mut r.surface, &config)?;
            let frame = acquire(&mut device, &mut r.surface)?;
            device.submit([clear(frame.view, BACK)])?;
            device.present(&mut r.surface)?;
            // The old device goes last.
            let old = std::mem::replace(&mut r.device, device);
            drop(old);
            acquire(&mut r.device, &mut r.surface)?;
            r.device.present(&mut r.surface)?;
        }
        Ok(())
    })
}

/// The window is destroyed under the surface: a surface error, and the device lives on.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_destroyed_window_is_a_surface_error() -> Result {
    for kind in kinds() {
        // The object is gone for the compositor too: using it would end the connection.
        if kind == Kind::Wayland {
            continue;
        }
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        acquire(&mut r.device, &mut r.surface)?;
        r.device.present(&mut r.surface)?;
        r.window.destroy();
        let mut reported = None;
        for _ in 0..16 {
            match r.device.acquire_frame(&mut r.surface) {
                Ok(_) => r.device.present(&mut r.surface)?,
                Err(RhiError::Surface(error)) => {
                    reported = Some(error);
                    break;
                }
                Err(err) => return Err(err.into()),
            }
        }
        eprintln!("destroyed window: {reported:?}");
        assert!(matches!(
            reported,
            Some(SurfaceError::Lost | SurfaceError::Outdated | SurfaceError::Occluded)
        ));
        let again = r.device.configure_surface(&mut r.surface, &config);
        assert_eq!(fault(again), SurfaceError::Lost);
        assert_eq!(r.surface.configuration(), None);
        // A new window on the same device.
        let window = Window::open(kind, SIZE.0, SIZE.1).ok_or("no window")?;
        r.surface = r.instance.create_surface(window)?;
        r.device.configure_surface(&mut r.surface, &config)?;
        let frame = acquire(&mut r.device, &mut r.surface)?;
        r.device.submit([clear(frame.view, BACK)])?;
        r.device.present(&mut r.surface)?;
    }
    Ok(())
}

/// Configuring for a window that is gone says so, whether the surface was configured before or
/// an adapter was only asked about it.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_surface_of_a_destroyed_window_is_lost() -> Result {
    each(|kind| {
        if kind == Kind::Wayland {
            return Ok(());
        }
        for configured in [false, true] {
            let mut r = rig(kind)?;
            let config = config(&r.adapter.surface_capabilities(&r.surface), SIZE);
            if configured {
                r.device.configure_surface(&mut r.surface, &config)?;
            }
            r.window.destroy();
            for _ in 0..2 {
                assert_eq!(
                    fault(r.device.configure_surface(&mut r.surface, &config)),
                    SurfaceError::Lost
                );
                assert_eq!(r.surface.configuration(), None);
                let caps = r.device.surface_capabilities(&r.surface);
                assert_eq!(caps, SurfaceCapabilities::default());
            }
            assert_eq!(
                fault(r.device.acquire_frame(&mut r.surface)),
                SurfaceError::NotConfigured
            );
        }
        Ok(())
    })
}

/// Every offered mode, format, alpha mode and latency, with the frame loop of the crate docs.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn every_offered_configuration_presents() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let caps = r.device.surface_capabilities(&r.surface);
        assert!(caps.is_supported());
        assert!(caps.present_modes.contains(&PresentMode::Fifo));
        assert!(caps.usages.contains(TextureUsages::RENDER_ATTACHMENT));
        let base = config(&caps, SIZE);
        let mut all = Vec::new();
        for present_mode in [PresentMode::AutoVsync, PresentMode::AutoNoVsync]
            .iter()
            .chain(&caps.present_modes)
        {
            all.push(SurfaceConfiguration {
                present_mode: *present_mode,
                ..base
            });
        }
        for format in &caps.formats {
            all.push(SurfaceConfiguration {
                format: *format,
                ..base
            });
        }
        for alpha_mode in [CompositeAlphaMode::Auto].iter().chain(&caps.alpha_modes) {
            all.push(SurfaceConfiguration {
                alpha_mode: *alpha_mode,
                ..base
            });
        }
        for desired_maximum_frame_latency in [1, 2, 3, 8] {
            all.push(SurfaceConfiguration {
                desired_maximum_frame_latency,
                ..base
            });
        }
        let (d, s) = (&mut r.device, &mut r.surface);
        // Usages are the window's; a format may not have them all.
        for format in &caps.formats {
            let config = SurfaceConfiguration {
                format: *format,
                usage: caps.usages,
                ..base
            };
            match d.configure_surface(s, &config) {
                Ok(()) => {
                    acquire(d, s)?;
                    d.present(s)?;
                }
                Err(RhiError::Surface(SurfaceError::InvalidConfiguration(why))) => {
                    eprintln!("{format:?} with every usage: {why}");
                }
                Err(err) => return Err(err.into()),
            }
        }
        for config in all {
            d.configure_surface(s, &config)
                .map_err(|err| format!("{config:?}: {err}"))?;
            for _ in 0..5 {
                d.begin_frame()?;
                let frame = acquire(d, s)?;
                d.submit([clear(frame.view, BACK)])?;
                d.present(s)?;
                d.end_frame()?;
            }
        }
        Ok(())
    })
}

/// What cannot present says so: other instances, the null backend.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn foreign_surfaces_are_unsupported() -> Result {
    for kind in kinds() {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        let foreign = instance()?;
        for adapter in foreign.try_adapters()? {
            assert!(!adapter.surface_capabilities(&r.surface).is_supported());
            let mut device = adapter.request_device(&DeviceDescriptor::default())?;
            assert_eq!(
                fault(device.configure_surface(&mut r.surface, &config)),
                SurfaceError::Unsupported
            );
        }
        let null = Instance::new(&InstanceDescriptor::null());
        assert_eq!(
            fault(null.create_surface(r.window.clone())),
            SurfaceError::Unsupported
        );
        let null = null.adapters().remove(0);
        assert!(!null.surface_capabilities(&r.surface).is_supported());
        // Nothing of this touched the surface.
        acquire(&mut r.device, &mut r.surface)?;
        r.device.present(&mut r.surface)?;
    }
    Ok(())
}

/// A `Send` surface moves to another thread with its device, as a render thread does.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_render_thread_presents() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        r.configure(SIZE)?;
        let (mut device, mut surface) = (r.device, r.surface);
        let back = std::thread::spawn(move || -> std::result::Result<_, String> {
            for _ in 0..5 {
                let frame = acquire(&mut device, &mut surface).map_err(|e| e.to_string())?;
                device
                    .submit([clear(frame.view, BACK)])
                    .map_err(|e| e.to_string())?;
                device.present(&mut surface).map_err(|e| e.to_string())?;
            }
            Ok((device, surface))
        });
        // The window's thread keeps handling its events, which Win32 may need to present.
        while !back.is_finished() {
            r.window.pump();
            std::thread::sleep(Duration::from_millis(1));
        }
        let (device, surface) = back.join().map_err(|_| "the render thread panicked")??;
        drop(surface);
        drop(device);
        Ok(())
    })
}

/// The median and the 95th percentile, in microseconds.
fn spread(mut times: Vec<Duration>) -> (f64, f64) {
    times.sort_unstable();
    let at = |part: usize| times[(times.len() - 1) * part / 100].as_secs_f64() * 1e6;
    (at(50), at(95))
}

/// The host time of `acquire_frame`, `submit` and `present`, 4 seconds for each
/// mode; the first 100 frames are not counted. A frame is one cleared pass.
///
/// `acquire` covers the wait for a free image and for the frame
/// that last used its semaphore. `present` covers the queue's present and what the provider
/// submits for a frame without the right layout. `frame` is from one acquire to the next.
#[test]
#[ignore = "a measurement: run alone and in release"]
fn measure_acquire_and_present() -> Result {
    let seconds = std::env::var("PRAGMA_SECONDS").ok();
    let span = Duration::from_secs(seconds.and_then(|s| s.parse().ok()).unwrap_or(4));
    for kind in kinds() {
        for mode in [
            PresentMode::Immediate,
            PresentMode::Mailbox,
            PresentMode::Fifo,
        ] {
            let mut r = rig(kind)?;
            let caps = r.device.surface_capabilities(&r.surface);
            if !caps.present_modes.contains(&mode) {
                continue;
            }
            let config = SurfaceConfiguration {
                present_mode: mode,
                usage: TextureUsages::RENDER_ATTACHMENT,
                ..config(&caps, SIZE)
            };
            let (d, s) = (&mut r.device, &mut r.surface);
            d.configure_surface(s, &config)?;
            let mut times = [const { Vec::new() }; 4];
            let end = Instant::now() + span;
            let mut last = Instant::now();
            while last < end {
                r.window.pump();
                let start = Instant::now();
                let frame = d.acquire_frame(s)?;
                let acquired = Instant::now();
                d.submit([clear(frame.view, BACK)])?;
                let submitted = Instant::now();
                d.present(s)?;
                let presented = Instant::now();
                d.poll()?;
                times[0].push(acquired - start);
                times[1].push(submitted - acquired);
                times[2].push(presented - submitted);
                times[3].push(start - last);
                last = start;
            }
            let frames = times[0].len();
            let mut line = format!("present-cost Native {kind:?} {mode:?} n={frames}");
            for (name, times) in ["acquire", "submit", "present", "frame"].iter().zip(times) {
                let (median, high) = spread(times.into_iter().skip(100).collect());
                line += &format!(" {name}={median:.1}/{high:.1}us");
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// An upload into the frame that no submission took along is made before the frame goes, and
/// the device stays usable. As in `tests/surface.rs` on Null.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_frame_ends_after_the_uploads_that_wait_for_it() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let config = r.configure(SIZE)?;
        if !config.usage.contains(TextureUsages::COPY_DST) {
            eprintln!("{kind:?}: no copies into its images");
            return Ok(());
        }
        let (d, s) = (&mut r.device, &mut r.surface);
        let beside = d.create_buffer(&BufferDescriptor {
            label: None,
            size: 4,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        let texels = vec![9; SIZE.0 as usize * SIZE.1 as usize * 4];
        for (round, present) in [true, false, true].into_iter().enumerate() {
            let marker = [round as u8 + 1; 4];
            let frame = acquire(d, s)?;
            d.upload_buffer(beside, 0, &marker)?;
            d.upload_texture(
                TexelCopyTextureInfo::new(frame.texture),
                &texels,
                TexelCopyBufferLayout::default(),
                extent(SIZE),
            )?;
            if present {
                d.present(s)?;
            } else {
                d.discard_frame(s)?;
            }
            d.submit([])?;
            assert_eq!(d.read_buffer(beside, 0, 4)?, marker);
        }
        // The surface goes first: its upload goes with it, and the one beside it stays.
        let frame = acquire(d, s)?;
        d.upload_buffer(beside, 0, &[7; 4])?;
        d.upload_texture(
            TexelCopyTextureInfo::new(frame.texture),
            &texels,
            TexelCopyBufferLayout::default(),
            extent(SIZE),
        )?;
        let next = r.instance.create_surface(r.window.clone())?;
        drop(std::mem::replace(s, next));
        d.submit([])?;
        assert_eq!(d.read_buffer(beside, 0, 4)?, [7; 4]);
        assert_eq!(d.live(ResourceKind::Texture), 0);
        assert_eq!(d.live(ResourceKind::TextureView), 0);
        d.destroy_buffer(beside)?;
        Ok(())
    })
}

/// A device that fails to take the surface over leaves the frame with its owner.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_refused_takeover_leaves_the_frame_to_its_owner() -> Result {
    each(|kind| {
        let mut r = rig(kind)?;
        let good = r.configure(SIZE)?;
        let mut other = r.adapter.request_device(&DeviceDescriptor::default())?;
        for bad in [
            SurfaceConfiguration { width: 0, ..good },
            SurfaceConfiguration {
                format: TextureFormat::R8Unorm,
                ..good
            },
        ] {
            let frame = acquire(&mut r.device, &mut r.surface)?;
            assert!(other.configure_surface(&mut r.surface, &bad).is_err());
            r.device.submit([clear(frame.view, BACK)])?;
            r.device.present(&mut r.surface)?;
            acquire(&mut r.device, &mut r.surface)?;
            assert!(other.configure_surface(&mut r.surface, &bad).is_err());
            r.device.discard_frame(&mut r.surface)?;
        }
        // One that succeeds takes the frame along, and it leaves the tables of its owner.
        acquire(&mut r.device, &mut r.surface)?;
        other.configure_surface(&mut r.surface, &good)?;
        r.device.poll()?;
        assert_eq!(r.device.live(ResourceKind::Texture), 0);
        acquire(&mut other, &mut r.surface)?;
        other.present(&mut r.surface)?;
        Ok(())
    })
}

/// The time of a frame holds its work and not the wait for the image, which the display decides.
#[test]
#[ignore = "a display and a Vulkan driver"]
fn a_timed_frame_leaves_out_the_wait_for_its_image() -> Result {
    each(|kind| {
        let mut rig = rig(kind)?;
        let features = DeviceFeatures::PASS_TIMESTAMPS;
        if !rig.adapter.features().contains(features) {
            eprintln!("skipped: no timestamps");
            return Ok(());
        }
        rig.device = rig
            .adapter
            .request_device_with_features(&DeviceDescriptor::default(), features)?;
        rig.configure(SIZE)?;
        let Rig {
            surface, device: d, ..
        } = &mut rig;
        d.enable_pass_timing(&PassTimingDescriptor::new(4, 8))?;
        let mut report = PassTimes::default();
        let (mut slowest, mut frames) = (Duration::ZERO, 0);
        let start = Instant::now();
        for turn in 0..40 {
            if turn < 30 {
                d.begin_frame()?;
                let frame = acquire(d, surface)?;
                d.submit([clear(frame.view, BACK)])?;
                d.present(surface)?;
                d.end_frame()?;
            } else {
                d.wait_idle()?;
            }
            while d.poll_pass_times(&mut report)? {
                assert!(report.ends_frame());
                let PassTime::Measured(time) = report.gpu() else {
                    panic!("{report:?}");
                };
                assert!(!time.is_zero());
                slowest = slowest.max(time);
                frames += 1;
            }
        }
        assert_eq!(frames, 30);
        eprintln!(
            "30 frames in {:?}, the slowest took the GPU {slowest:?}",
            start.elapsed()
        );
        Ok(())
    })
}
