//! Native presentation on a real Win32 window (DECISIONS.md #49, #51). Hardware tests, run
//! with `--ignored`. The helper window is the only unsafe code here: it declares a few user32
//! functions so no windowing dependency is needed. Other platforms are unverified.
#![cfg(windows)]
#![allow(unsafe_code)]

use pragma_rhi_vk::{
    Adapter, Device, Error, Frame, Loader, PresentConfig, Surface, SurfaceFault, SurfaceFormat,
};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawWindowHandle,
    Win32WindowHandle, WindowHandle,
};
use std::{ffi::c_void, num::NonZeroIsize, sync::Arc};

#[repr(C)]
#[derive(Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}
#[repr(C)]
#[derive(Default)]
struct Msg {
    hwnd: isize,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: [i32; 2],
}

#[link(name = "user32")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> isize;
    fn CreateWindowExW(
        ex: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        parent: isize,
        menu: isize,
        instance: isize,
        param: *const c_void,
    ) -> isize;
    fn DestroyWindow(hwnd: isize) -> i32;
    fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
    fn SetWindowPos(hwnd: isize, after: isize, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
    fn GetClientRect(hwnd: isize, rect: *mut Rect) -> i32;
    fn PeekMessageW(msg: *mut Msg, hwnd: isize, min: u32, max: u32, remove: u32) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> isize;
}

/// A top-level window of the system STATIC class, owned by the test and shared with RHI.
struct TestWindow {
    hwnd: isize,
    instance: isize,
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(Some(0)).collect()
}

impl TestWindow {
    fn new(w: i32, h: i32) -> Option<Arc<Self>> {
        let (class, title) = (wide("STATIC"), wide("pragma_rhi_vk presentation test"));
        // SAFETY: valid NUL terminated strings live through the calls, a null module name
        // asks for this process, the window belongs to the calling thread.
        let (instance, hwnd) = unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                0x00CF_0000 | 0x1000_0000,
                100,
                100,
                w,
                h,
                0,
                0,
                instance,
                std::ptr::null(),
            );
            (instance, hwnd)
        };
        (hwnd != 0).then(|| Arc::new(Self { hwnd, instance }))
    }
    fn destroy(&self) {
        // SAFETY: the handle came from CreateWindowExW; a repeated destroy only fails.
        unsafe { DestroyWindow(self.hwnd) };
    }
    fn show(&self, cmd: i32) {
        // SAFETY: valid or already destroyed handle, no pointers.
        unsafe { ShowWindow(self.hwnd, cmd) };
        self.pump();
    }
    fn resize(&self, w: i32, h: i32) {
        // SAFETY: valid or already destroyed handle, no pointers. NOMOVE | NOZORDER.
        unsafe { SetWindowPos(self.hwnd, 0, 0, 0, w, h, 0x0006) };
        self.pump();
    }
    fn client(&self) -> (i32, i32) {
        let mut r = Rect::default();
        // SAFETY: exclusive output rectangle for the call.
        unsafe { GetClientRect(self.hwnd, &mut r) };
        (
            r.right.saturating_sub(r.left),
            r.bottom.saturating_sub(r.top),
        )
    }
    fn pump(&self) {
        let mut m = Msg::default();
        // SAFETY: exclusive message storage; messages of this thread only, remove = PM_REMOVE.
        unsafe {
            while PeekMessageW(&mut m, 0, 0, 0, 1) != 0 {
                DispatchMessageW(&m);
            }
        }
    }
}

impl Drop for TestWindow {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl HasWindowHandle for TestWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let hwnd = NonZeroIsize::new(self.hwnd).ok_or(HandleError::Unavailable)?;
        let mut h = Win32WindowHandle::new(hwnd);
        h.hinstance = NonZeroIsize::new(self.instance);
        // SAFETY: the window is alive until this object drops, which the surface prevents.
        Ok(unsafe { WindowHandle::borrow_raw(RawWindowHandle::Win32(h)) })
    }
}
impl HasDisplayHandle for TestWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        Ok(DisplayHandle::windows())
    }
}

type T = Result<(), Error>;

struct Rig {
    window: Arc<TestWindow>,
    adapter: Adapter,
    surface: Surface,
}

/// The first adapter that can present to a fresh window, or the reason there is none.
fn rig(size: i32) -> Result<Rig, Error> {
    let window = TestWindow::new(size, size).ok_or(Error::Unavailable)?;
    window.pump();
    let adapters = Loader::load()?.try_presentation_adapters()?;
    let first = adapters.first().ok_or(Error::Unavailable)?;
    let surface = first.create_surface(window.clone())?;
    for a in &adapters {
        if a.surface_support(&surface).is_ok() {
            eprintln!("presenting on {}", a.name());
            return Ok(Rig {
                window,
                adapter: a.clone(),
                surface,
            });
        }
    }
    Err(Error::Unavailable)
}

fn config(rig: &Rig) -> PresentConfig {
    let (w, h) = rig.window.client();
    PresentConfig::new(w.max(0) as u32, h.max(0) as u32)
}

fn expected(format: SurfaceFormat, rgba: [u8; 4]) -> [u8; 4] {
    match format {
        SurfaceFormat::Bgra8Unorm | SurfaceFormat::Bgra8Srgb => {
            [rgba[2], rgba[1], rgba[0], rgba[3]]
        }
        _ => rgba,
    }
}

fn draw(d: &mut Device, rgba: [f32; 4]) -> Result<Frame, Error> {
    let frame = d.acquire_frame(5_000_000_000)?;
    d.present_clear(frame, rgba)?;
    Ok(frame)
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn clear_present_and_semaphore_reuse() -> T {
    let rig = rig(320)?;
    let support = rig.adapter.surface_support(&rig.surface)?;
    assert!(support.transfer_dst && !support.formats.is_empty());
    let mut d = rig.adapter.open_presenting(&rig.surface)?;
    let info = d.configure_surface(&rig.surface, &config(&rig))?;
    assert!(info.images >= 2 && info.width > 0 && info.height > 0);
    assert!(rig.surface.in_use());
    // Many more frames than images: acquire and render-finished semaphores are reused.
    let colors = [
        [255u8, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [9, 99, 200, 255],
    ];
    for n in 0..48usize {
        let c = colors[n % colors.len()];
        let f = c.map(|b| f32::from(b) / 255.0);
        draw(&mut d, f)?;
        // Unorm formats store the byte exactly; sRGB would encode, so only check unorm.
        if info.probe
            && matches!(
                info.format,
                SurfaceFormat::Bgra8Unorm | SurfaceFormat::Rgba8Unorm
            )
        {
            assert_eq!(
                d.frame_probe()?,
                Some(expected(info.format, c)),
                "frame {n}"
            );
        }
    }
    d.poll(None)?;
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn frame_ownership_discard_and_timeout() -> T {
    let rig = rig(256)?;
    let mut d = rig.adapter.open_presenting(&rig.surface)?;
    assert!(matches!(
        d.acquire_frame(0),
        Err(Error::Surface(SurfaceFault::NotConfigured))
    ));
    d.configure_surface(&rig.surface, &config(&rig))?;
    let a = d.acquire_frame(5_000_000_000)?;
    assert!(matches!(
        d.acquire_frame(0),
        Err(Error::Surface(SurfaceFault::FrameAcquired))
    ));
    assert!(matches!(
        d.configure_surface(&rig.surface, &config(&rig)),
        Err(Error::Surface(SurfaceFault::FrameAcquired))
    ));
    // Discard keeps the image: the next acquire returns the same index with a new serial.
    d.discard_frame(a)?;
    assert!(
        d.present_clear(a, [0.0; 4]).is_err(),
        "discarded frame is stale"
    );
    let b = d.acquire_frame(5_000_000_000)?;
    assert_eq!(a.image, b.image);
    assert_ne!(a, b);
    d.present_clear(b, [0.2, 0.4, 0.6, 1.0])?;
    assert!(matches!(
        d.present_clear(b, [0.0; 4]),
        Err(Error::Surface(SurfaceFault::NoFrame))
    ));
    // Present faster than the display consumes with a zero timeout until it reports one. A
    // compositor that recycles images at once may never starve the swapchain.
    let mut timeouts = 0;
    for _ in 0..400 {
        match d.acquire_frame(0) {
            Ok(f) => {
                d.present_clear(f, [0.5; 4])?;
            }
            Err(Error::Surface(SurfaceFault::Timeout)) => {
                timeouts += 1;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    // A minimized window stops presenting; a short acquire may time out there as well.
    if timeouts == 0 {
        rig.window.show(6);
        match d.acquire_frame(20_000_000) {
            Err(Error::Surface(SurfaceFault::Timeout)) => timeouts += 1,
            Ok(f) => d.discard_frame(f)?,
            Err(Error::Surface(SurfaceFault::Outdated)) => {}
            Err(e) => return Err(e),
        }
        rig.window.show(9);
    }
    eprintln!("acquire timeouts observed: {timeouts}");
    // Whatever happened, the swapchain recovers: reconfigure after the window changed.
    d.configure_surface(&rig.surface, &config(&rig))?;
    // The slot is still usable afterwards.
    draw(&mut d, [1.0; 4])?;
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn resize_minimize_and_reconfigure() -> T {
    let rig = rig(300)?;
    let mut d = rig.adapter.open_presenting(&rig.surface)?;
    let first = d.configure_surface(&rig.surface, &config(&rig))?;
    draw(&mut d, [0.1, 0.2, 0.3, 1.0])?;
    // Resize: the window extent changes; acquiring reports outdated or suboptimal until the
    // swapchain is recreated, then the old chain is retired and a frame presents.
    rig.window.resize(500, 420);
    let (w, h) = rig.window.client();
    assert_ne!((w as u32, h as u32), (first.width, first.height));
    assert_eq!(d.surface_extent(&rig.surface)?, Some((w as u32, h as u32)));
    match d.acquire_frame(1_000_000_000) {
        Err(Error::Surface(SurfaceFault::Outdated)) => {}
        Ok(f) => {
            eprintln!("resize: acquire succeeded (suboptimal {})", f.suboptimal);
            d.discard_frame(f)?;
        }
        Err(e) => return Err(e),
    }
    let second = d.configure_surface(&rig.surface, &config(&rig))?;
    assert_eq!((second.width as i32, second.height as i32), (w, h));
    draw(&mut d, [0.3, 0.2, 0.1, 1.0])?;
    assert_eq!(d.parked_swapchains(), 0);
    // Minimize: zero extent cannot be configured, the swapchain keeps working or reports
    // outdated, and restoring the window allows configuring again.
    rig.window.show(6);
    let minimized = d.surface_extent(&rig.surface)?;
    eprintln!("minimized extent: {minimized:?}");
    if matches!(minimized, Some((0, _) | (_, 0))) {
        assert!(matches!(
            d.configure_surface(&rig.surface, &config(&rig)),
            Err(Error::Surface(SurfaceFault::ZeroExtent))
        ));
    }
    match d.acquire_frame(100_000_000) {
        Ok(f) => d.discard_frame(f)?,
        Err(Error::Surface(SurfaceFault::Outdated | SurfaceFault::Timeout)) => {}
        Err(e) => return Err(e),
    }
    rig.window.show(9);
    let third = d.configure_surface(&rig.surface, &config(&rig))?;
    assert!(third.width > 0 && third.height > 0);
    draw(&mut d, [0.9, 0.8, 0.7, 1.0])?;
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn surface_lost_and_replacement() -> T {
    let rig = rig(256)?;
    let mut d = rig.adapter.open_presenting(&rig.surface)?;
    d.configure_surface(&rig.surface, &config(&rig))?;
    draw(&mut d, [0.5; 4])?;
    rig.window.destroy();
    let mut lost = false;
    for _ in 0..16 {
        match d.acquire_frame(100_000_000) {
            Ok(f) => match d.present_clear(f, [1.0; 4]) {
                Err(Error::Surface(e @ (SurfaceFault::Lost | SurfaceFault::Outdated))) => {
                    eprintln!("present after window destroy: {e}");
                    lost = true;
                    break;
                }
                Ok(_) => {}
                Err(e) => return Err(e),
            },
            Err(Error::Surface(e @ (SurfaceFault::Lost | SurfaceFault::Outdated))) => {
                eprintln!("acquire after window destroy: {e}");
                lost = true;
                break;
            }
            Err(e) => return Err(e),
        }
    }
    // Software presentation (device type CPU = 4) copies through GDI and may not notice.
    let software = rig.adapter.identity().2 == 4;
    assert!(
        lost || software,
        "destroying the window never surfaced as lost or outdated"
    );
    eprintln!("surface loss reported: {lost}");
    // The device is unharmed. Release the dead surface and replace it from a new window.
    assert!(!d.is_lost());
    d.release_surface()?;
    assert!(!rig.surface.in_use());
    let window = TestWindow::new(200, 200).ok_or(Error::Unavailable)?;
    // A new loader instance owns its own surfaces: they are foreign to this adapter.
    let adapters = Loader::load()?.try_presentation_adapters()?;
    let a = adapters.first().ok_or(Error::Unavailable)?;
    let replacement = a.create_surface(window.clone())?;
    assert!(matches!(
        rig.adapter.surface_support(&replacement),
        Err(Error::ForeignOwner)
    ));
    assert!(matches!(
        d.configure_surface(&replacement, &PresentConfig::new(200, 200)),
        Err(Error::ForeignOwner)
    ));
    // Replacement on the same instance: a new surface from a new window.
    let window = TestWindow::new(220, 180).ok_or(Error::Unavailable)?;
    let surface = rig.adapter.create_surface(window.clone())?;
    d.configure_surface(&surface, &PresentConfig::new(220, 180))?;
    draw(&mut d, [0.3; 4])?;
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn device_loss_with_acquired_frame_and_surface_takeover() -> T {
    let rig = rig(256)?;
    let mut old = rig.adapter.open_presenting(&rig.surface)?;
    let cfg = config(&rig);
    old.configure_surface(&rig.surface, &cfg)?;
    draw(&mut old, [0.1; 4])?;
    // An acquired frame, an allocated buffer and a lost device.
    let held = old.acquire_frame(5_000_000_000)?;
    let buffer = old.allocate(64)?;
    old.lose();
    assert!(old.is_lost());
    assert!(matches!(
        old.present_clear(held, [1.0; 4]),
        Err(Error::Lost)
    ));
    assert!(matches!(old.acquire_frame(0), Err(Error::Lost)));
    assert!(matches!(old.read(buffer, 0, 4), Err(Error::Lost)));
    assert!(matches!(old.frame_probe(), Err(Error::Lost)));
    // Rebuild on a new device. The surface is still owned by the lost epoch until released.
    let mut new = rig.adapter.open_presenting(&rig.surface)?;
    assert_ne!(old.epoch(), new.epoch());
    assert!(matches!(
        new.configure_surface(&rig.surface, &cfg),
        Err(Error::Surface(SurfaceFault::InUse))
    ));
    // Takeover: the lost epoch gives the surface back, the new device configures it.
    old.release_surface()?;
    assert!(!rig.surface.in_use());
    new.configure_surface(&rig.surface, &cfg)?;
    // Old handles and late results are rejected by the new epoch.
    assert!(matches!(
        new.present_clear(held, [1.0; 4]),
        Err(Error::Surface(
            SurfaceFault::NoFrame | SurfaceFault::StaleFrame
        ))
    ));
    let f = new.acquire_frame(5_000_000_000)?;
    assert!(matches!(
        new.present_clear(held, [1.0; 4]),
        Err(Error::Surface(SurfaceFault::StaleFrame))
    ));
    assert!(matches!(new.read(buffer, 0, 4), Err(Error::ForeignOwner)));
    new.present_clear(f, [0.2, 0.9, 0.4, 1.0])?;
    // Dropping a device that still owns the surface also gives it back.
    drop(old);
    drop(new);
    assert!(!rig.surface.in_use());
    let mut third = rig.adapter.open_presenting(&rig.surface)?;
    third.configure_surface(&rig.surface, &cfg)?;
    let held = third.acquire_frame(5_000_000_000)?;
    third.lose();
    drop(third);
    assert!(!rig.surface.in_use());
    let mut fourth = rig.adapter.open_presenting(&rig.surface)?;
    fourth.configure_surface(&rig.surface, &cfg)?;
    assert!(fourth.present_clear(held, [0.0; 4]).is_err());
    draw(&mut fourth, [0.7; 4])?;
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware and a window"]
fn unsupported_combinations_are_reported() -> T {
    let window = TestWindow::new(200, 200).ok_or(Error::Unavailable)?;
    // A headless adapter has no surface extension.
    let headless = Loader::load()?.try_adapters()?;
    let a = headless.first().ok_or(Error::Unavailable)?;
    assert!(matches!(
        a.create_surface(window.clone()),
        Err(Error::Surface(SurfaceFault::Unsupported))
    ));
    // A headless device cannot configure a swapchain.
    let rig = rig(200)?;
    let mut plain = rig.adapter.open()?;
    assert!(matches!(
        plain.configure_surface(&rig.surface, &PresentConfig::new(64, 64)),
        Err(Error::Surface(SurfaceFault::Unsupported))
    ));
    Ok(())
}

/// An acquired frame holds a pending acquire-semaphore signal. Releasing the surface or
/// dropping the device must consume it before destroying the swapchain (validation layer
/// clean), and an old frame is stale after release and configure on the same epoch.
#[test]
#[ignore = "Vulkan hardware and a window"]
fn release_and_drop_with_acquired_frame() -> T {
    let rig = rig(256)?;
    let cfg = config(&rig);
    let mut d = rig.adapter.open_presenting(&rig.surface)?;
    d.configure_surface(&rig.surface, &cfg)?;
    draw(&mut d, [0.1; 4])?;
    // Acquire, then release with the frame still held.
    let old = d.acquire_frame(5_000_000_000)?;
    d.release_surface()?;
    assert!(!rig.surface.in_use());
    // Same epoch configures again: the pre-release frame must not validate.
    d.configure_surface(&rig.surface, &cfg)?;
    assert!(matches!(
        d.present_clear(old, [1.0; 4]),
        Err(Error::Surface(
            SurfaceFault::NoFrame | SurfaceFault::StaleFrame
        ))
    ));
    let fresh = d.acquire_frame(5_000_000_000)?;
    assert!(matches!(
        d.present_clear(old, [1.0; 4]),
        Err(Error::Surface(SurfaceFault::StaleFrame))
    ));
    d.present_clear(fresh, [0.3, 0.6, 0.9, 1.0])?;
    // Acquire again and drop the device with the frame held, then take over.
    let _held = d.acquire_frame(5_000_000_000)?;
    drop(d);
    assert!(!rig.surface.in_use());
    let mut next = rig.adapter.open_presenting(&rig.surface)?;
    next.configure_surface(&rig.surface, &cfg)?;
    draw(&mut next, [0.5; 4])?;
    Ok(())
}
