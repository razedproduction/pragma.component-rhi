//! A window for some seconds with a coloured square going round in it, on the provider of
//! your choice. The same code presents through native Vulkan and through wgpu:
//!
//! ```text
//! cargo run -p pragma_rhi --all-features --example rhi_window -- native 10
//! cargo run -p pragma_rhi --all-features --example rhi_window -- wgpu 10 xcb
//! ```
//!
//! Arguments, all optional: `native` or `wgpu`, the seconds, and the window system (`win32`,
//! `xlib`, `xcb`, `wayland`; the first available by default). The bare window comes from the
//! tests of this crate: a program brings its own from a windowing library.

#[cfg(feature = "native")]
#[path = "../tests/common/quad.rs"]
mod quad;
#[cfg(feature = "native")]
#[path = "../tests/common/window.rs"]
mod window;

#[cfg(not(feature = "native"))]
fn main() {
    eprintln!("this example needs the `native` feature, whose shaders both providers draw with");
}

#[cfg(feature = "native")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use pragma_rhi::*;
    use std::time::{Duration, Instant};
    use window::{Kind, Window};

    let (mut provider, mut seconds, mut kind) = (Provider::Native, 5, None);
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "native" => provider = Provider::Native,
            "wgpu" => provider = Provider::Wgpu,
            "win32" => kind = Some(Kind::Win32),
            "xlib" => kind = Some(Kind::Xlib),
            "xcb" => kind = Some(Kind::Xcb),
            "wayland" => kind = Some(Kind::Wayland),
            other => seconds = other.parse()?,
        }
    }
    let kind = kind.or_else(|| Kind::available().into_iter().next());
    let (width, height) = (640, 480);
    let window = kind
        .and_then(|kind| Window::open(kind, width, height))
        .ok_or("no window system")?;

    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::default()
    };
    let instance = Instance::try_new(&desc, provider)?;
    let mut surface = instance.create_surface(window.clone())?;
    let mut adapters = instance.try_adapters()?.into_iter();
    let adapter = adapters
        .find(|a| a.surface_capabilities(&surface).is_supported())
        .ok_or("no adapter presents to the window")?;
    println!("{provider:?} on {}, {:?}", adapter.info().name, window.kind);
    let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    let formats = device.surface_capabilities(&surface).formats;
    let config = SurfaceConfiguration {
        format: *formats.first().ok_or("no format")?,
        width,
        height,
        ..SurfaceConfiguration::default()
    };
    device.configure_surface(&mut surface, &config)?;
    let quad = quad::Quad::new(&mut device, config.format)?;

    let (start, span) = (Instant::now(), Duration::from_secs(seconds));
    let mut skipped = 0_u32;
    while start.elapsed() < span {
        window.pump();
        device.begin_frame()?;
        let drawn = device.acquire_frame(&mut surface).and_then(|frame| {
            let angle = start.elapsed().as_secs_f32() * 2.0;
            quad.place(&mut device, 0.45 * angle.cos(), 0.45 * angle.sin())?;
            let mut encoder = CommandEncoder::new(Some("frame"));
            let back = Color::new(0.02, 0.02, 0.05, 1.0);
            quad.draw(&mut encoder, frame.view, Some(back));
            device.submit([encoder.finish()])?;
            device.present(&mut surface)
        });
        device.end_frame()?;
        match drawn {
            Ok(()) => {}
            Err(RhiError::Surface(SurfaceError::Outdated)) => {
                device.configure_surface(&mut surface, &config)?;
            }
            Err(RhiError::Surface(SurfaceError::Timeout | SurfaceError::Occluded)) => {
                skipped = skipped.saturating_add(1);
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(err) => return Err(err.into()),
        }
    }
    println!(
        "{} frames in {seconds} s, {skipped} skipped",
        surface.presents()
    );
    Ok(())
}
