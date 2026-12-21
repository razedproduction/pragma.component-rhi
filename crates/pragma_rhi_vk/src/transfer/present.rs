//! Closed presentation profile (DECISIONS.md #49): one swapchain per device that clears the
//! acquired image to a color, optionally copies its first texel into a probe buffer and
//! presents. General rendering into swapchain images arrives with the facade integration (V5).
//!
//! Window ownership stays with the caller: a [`Surface`] retains the caller's window object
//! (`Arc`) so the native handle stays valid while Vulkan uses it.
//!
//! Presentation completion. Without present fences the only proof that the presentation
//! engine finished with an image is acquiring it again. The tracker therefore reuses an
//! image's render-finished semaphore only after that image is re-acquired, reuses an acquire
//! semaphore only after the submission that waited on it completed on the timeline, and retires
//! an old swapchain only when no frame is acquired, every submission touching its images
//! completed and the queue drained.
use super::{Adapter, Device, Error, Runtime, retired, vk};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::{
    ffi::CStr,
    sync::{Arc, Mutex},
};

const MAX_IMAGES: u32 = 8;
/// Retired swapchains that may wait for a conclusive drain.
const MAX_PARKED: usize = 2;

/// Why a presentation call failed without ending the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SurfaceFault {
    /// No presentation extension, or the window system is not supported by this build.
    #[error("presentation is not supported here")]
    Unsupported,
    /// The adapter's graphics queue family cannot present to this surface.
    #[error("the graphics queue family cannot present to the surface")]
    QueueFamily,
    /// The window handle is missing a field Vulkan needs.
    #[error("unusable window handle")]
    Handle,
    /// The window is minimized or has no area. Skip frames until it has one.
    #[error("zero surface extent")]
    ZeroExtent,
    /// The window changed. Configure the surface again.
    #[error("surface is outdated")]
    Outdated,
    /// The surface is gone. Release it and create a new one from the window.
    #[error("surface lost")]
    Lost,
    /// No image became available in time.
    #[error("acquire timed out")]
    Timeout,
    /// Another device or swapchain owns the surface. Release it there first.
    #[error("surface is owned by another device")]
    InUse,
    /// Configure the surface first.
    #[error("surface is not configured")]
    NotConfigured,
    /// Present or discard the acquired frame first.
    #[error("a frame is acquired")]
    FrameAcquired,
    /// No frame is acquired.
    #[error("no frame is acquired")]
    NoFrame,
    /// The frame belongs to another device, swapchain or an earlier acquire.
    #[error("stale frame")]
    StaleFrame,
    /// The surface cannot be written by transfers or has no usable format.
    #[error("no usable surface format or usage")]
    Format,
    /// The driver's image count limits are inconsistent or exceed this profile's eight.
    #[error("unusable swapchain image count limits")]
    ImageCount,
    /// Retired swapchains are still in use after an inconclusive drain. Try again later.
    #[error("too many retired swapchains pending")]
    Parked,
}

impl From<SurfaceFault> for Error {
    fn from(f: SurfaceFault) -> Self {
        Self::Surface(f)
    }
}

/// Window systems this build can create surfaces for, from the enabled instance extensions.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Platforms {
    win32: bool,
    xlib: bool,
    xcb: bool,
    wayland: bool,
}

impl Platforms {
    pub(crate) fn any(self) -> bool {
        self.win32 || self.xlib || self.xcb || self.wayland
    }
}

/// Instance extensions to enable for presentation: surface plus every platform one offered.
#[allow(unsafe_code)]
pub(crate) fn instance_extensions(
    entry: &ash::Entry,
) -> Result<(Vec<&'static CStr>, Platforms), Error> {
    // SAFETY: global query on a live loader entry, no instance involved.
    let have = unsafe { entry.enumerate_instance_extension_properties(None) }?;
    let has = |name: &CStr| {
        have.iter()
            .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
    };
    let mut list = Vec::new();
    let mut platforms = Platforms::default();
    if has(ash::khr::surface::NAME) {
        list.push(ash::khr::surface::NAME);
        for (name, flag) in [
            (ash::khr::win32_surface::NAME, &mut platforms.win32),
            (ash::khr::xlib_surface::NAME, &mut platforms.xlib),
            (ash::khr::xcb_surface::NAME, &mut platforms.xcb),
            (ash::khr::wayland_surface::NAME, &mut platforms.wayland),
        ] {
            if has(name) {
                list.push(name);
                *flag = true;
            }
        }
    }
    if !platforms.any() {
        return Ok((Vec::new(), Platforms::default()));
    }
    Ok((list, platforms))
}

/// A window surface. Keeps the caller's window alive. One device owns it at a time.
///
/// Window teardown is the caller's. The surface holds an `Arc` of the window so its native
/// handle stays valid while Vulkan may use it, which also means the last `Arc` may be dropped
/// by whichever thread drops the last `Surface` clone or device. Windows with thread affinity
/// (Win32, X11) must therefore be dropped on their owning thread: keep your own `Arc` and drop
/// the surface and its devices there first, or make the window type's `Drop` thread safe.
/// ```no_run
/// # fn run(a: &pragma_rhi_vk::Adapter, window: std::sync::Arc<impl raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle + Send + Sync + 'static>) -> Result<(), pragma_rhi_vk::Error> {
/// let surface = a.create_surface(window)?;
/// let support = a.surface_support(&surface)?;
/// assert!(!support.formats.is_empty());
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct Surface(Arc<SurfaceInner>);

struct SurfaceInner {
    runtime: Arc<Runtime>,
    raw: vk::SurfaceKHR,
    owner: Mutex<Option<u64>>,
    _window: Arc<dyn std::any::Any + Send + Sync>,
}

impl Drop for SurfaceInner {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if let Some(s) = &self.runtime.surface {
            // SAFETY: the last reference. Chains that used the surface held a reference and
            // were destroyed first. The runtime keeps the instance alive.
            unsafe { s.destroy_surface(self.raw, None) }
        }
    }
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("in_use", &self.in_use())
            .finish_non_exhaustive()
    }
}

impl SurfaceInner {
    /// Claim the surface for `epoch` in one atomic step. `Ok(true)` if newly claimed,
    /// `Ok(false)` if this epoch already owned it.
    fn claim(&self, epoch: u64) -> Result<bool, SurfaceFault> {
        let mut owner = self.owner.lock().map_err(|_| SurfaceFault::InUse)?;
        match *owner {
            None => {
                *owner = Some(epoch);
                Ok(true)
            }
            Some(e) if e == epoch => Ok(false),
            Some(_) => Err(SurfaceFault::InUse),
        }
    }
    fn unclaim(&self, epoch: u64) {
        if let Ok(mut o) = self.owner.lock()
            && *o == Some(epoch)
        {
            *o = None;
        }
    }
}

impl Surface {
    /// Whether a device currently owns the surface through a swapchain.
    pub fn in_use(&self) -> bool {
        self.0.owner.lock().map(|o| o.is_some()).unwrap_or(true)
    }
}

#[allow(unsafe_code)]
fn make_surface(
    rt: &Runtime,
    display: RawDisplayHandle,
    window: RawWindowHandle,
) -> Result<vk::SurfaceKHR, Error> {
    let (e, i, p) = (&rt._entry, &rt.instance, rt.platforms);
    let handle = || Error::Surface(SurfaceFault::Handle);
    // Each arm's unsafe call relies on this: the instance enabled the matching extension (`platforms`), the
    // descriptor borrows handles the caller's window reports as valid for the duration of
    // this call, and the caller's window is retained by the returned surface.
    match (display, window) {
        (RawDisplayHandle::Windows(_), RawWindowHandle::Win32(h)) if p.win32 => {
            let inst = h.hinstance.ok_or_else(handle)?;
            let info = vk::Win32SurfaceCreateInfoKHR::default()
                .hinstance(inst.get() as vk::HINSTANCE)
                .hwnd(h.hwnd.get() as vk::HWND);
            let l = ash::khr::win32_surface::Instance::new(e, i);
            // SAFETY: extension enabled, handles valid and window retained, see above.
            unsafe { l.create_win32_surface(&info, None) }.map_err(Error::from)
        }
        (RawDisplayHandle::Xlib(d), RawWindowHandle::Xlib(w)) if p.xlib => {
            let dpy = d.display.ok_or_else(handle)?;
            let info = vk::XlibSurfaceCreateInfoKHR::default()
                .dpy(dpy.as_ptr().cast())
                .window(w.window);
            let l = ash::khr::xlib_surface::Instance::new(e, i);
            // SAFETY: extension enabled, handles valid and window retained, see above.
            unsafe { l.create_xlib_surface(&info, None) }.map_err(Error::from)
        }
        (RawDisplayHandle::Xcb(d), RawWindowHandle::Xcb(w)) if p.xcb => {
            let conn = d.connection.ok_or_else(handle)?;
            let info = vk::XcbSurfaceCreateInfoKHR::default()
                .connection(conn.as_ptr().cast())
                .window(w.window.get());
            let l = ash::khr::xcb_surface::Instance::new(e, i);
            // SAFETY: extension enabled, handles valid and window retained, see above.
            unsafe { l.create_xcb_surface(&info, None) }.map_err(Error::from)
        }
        (RawDisplayHandle::Wayland(d), RawWindowHandle::Wayland(w)) if p.wayland => {
            let info = vk::WaylandSurfaceCreateInfoKHR::default()
                .display(d.display.as_ptr().cast())
                .surface(w.surface.as_ptr().cast());
            let l = ash::khr::wayland_surface::Instance::new(e, i);
            // SAFETY: extension enabled, handles valid and window retained, see above.
            unsafe { l.create_wayland_surface(&info, None) }.map_err(Error::from)
        }
        _ => Err(SurfaceFault::Unsupported.into()),
    }
}

/// Swapchain formats this profile can clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SurfaceFormat {
    /// `B8G8R8A8_UNORM`
    Bgra8Unorm,
    /// `R8G8B8A8_UNORM`
    Rgba8Unorm,
    /// `B8G8R8A8_SRGB`
    Bgra8Srgb,
    /// `R8G8B8A8_SRGB`
    Rgba8Srgb,
}

impl SurfaceFormat {
    const ORDER: [(Self, vk::Format); 4] = [
        (Self::Bgra8Unorm, vk::Format::B8G8R8A8_UNORM),
        (Self::Rgba8Unorm, vk::Format::R8G8B8A8_UNORM),
        (Self::Bgra8Srgb, vk::Format::B8G8R8A8_SRGB),
        (Self::Rgba8Srgb, vk::Format::R8G8B8A8_SRGB),
    ];
}

/// How frames reach the display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PresentModeKind {
    /// Vertical blank, queued. Always available.
    Fifo,
    /// As Fifo, late frames show at once.
    FifoRelaxed,
    /// Vertical blank, newest frame replaces the queued one.
    Mailbox,
    /// No waiting.
    Immediate,
}

impl PresentModeKind {
    fn raw(self) -> vk::PresentModeKHR {
        match self {
            Self::Fifo => vk::PresentModeKHR::FIFO,
            Self::FifoRelaxed => vk::PresentModeKHR::FIFO_RELAXED,
            Self::Mailbox => vk::PresentModeKHR::MAILBOX,
            Self::Immediate => vk::PresentModeKHR::IMMEDIATE,
        }
    }
    fn of(raw: vk::PresentModeKHR) -> Option<Self> {
        [
            Self::Fifo,
            Self::FifoRelaxed,
            Self::Mailbox,
            Self::Immediate,
        ]
        .into_iter()
        .find(|m| m.raw() == raw)
    }
}

/// What a surface offers on an adapter that can present to it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SurfaceSupport {
    /// Formats this profile can use, preferred first.
    pub formats: Vec<SurfaceFormat>,
    /// Present modes the surface offers.
    pub modes: Vec<PresentModeKind>,
    /// Smallest image count.
    pub min_images: u32,
    /// Largest image count, zero for unlimited.
    pub max_images: u32,
    /// Fixed extent of the window now, `None` when the swapchain chooses. Zero sides mean
    /// a minimized window.
    pub extent: Option<(u32, u32)>,
    /// Swapchain images can be cleared by transfers.
    pub transfer_dst: bool,
    /// Swapchain images can be copied from for the probe.
    pub transfer_src: bool,
}

/// Swapchain request.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PresentConfig {
    /// Wanted width. A fixed window extent wins.
    pub width: u32,
    /// Wanted height.
    pub height: u32,
    /// Wait for vertical blank (Fifo). Otherwise Mailbox, Immediate, then Fifo.
    pub vsync: bool,
    /// Wanted image count, clamped to the surface and to eight.
    pub images: u32,
}

impl PresentConfig {
    /// Vsync on, three images.
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            vsync: true,
            images: 3,
        }
    }
}

/// The swapchain in effect.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SurfaceInfo {
    /// Chosen format.
    pub format: SurfaceFormat,
    /// Chosen extent.
    pub width: u32,
    /// Chosen extent.
    pub height: u32,
    /// Chosen mode.
    pub mode: PresentModeKind,
    /// Image count.
    pub images: u32,
    /// The probe texel can be read back.
    pub probe: bool,
}

/// An acquired swapchain image. Valid until presented, discarded or the chain changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Frame {
    epoch: u64,
    serial: u64,
    /// The swapchain image index.
    pub image: u32,
    /// The swapchain no longer matches the window. Configure again soon.
    pub suboptimal: bool,
}

/// A presented frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Presented {
    /// Timeline index of the submission that drew it.
    pub submission: u64,
    /// The swapchain no longer matches the window.
    pub suboptimal: bool,
}

/// Host-side bookkeeping of images, semaphores and the single acquired frame. No Vulkan.
#[derive(Debug)]
pub(crate) struct Tracker {
    /// Per image: timeline value of its last submission.
    images: Vec<u64>,
    /// Per acquire semaphore: timeline value of the submission that waited on it.
    ring: Vec<u64>,
    next: usize,
    current: Option<Current>,
    held: Option<u32>,
    serial: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Current {
    pub serial: u64,
    pub image: u32,
    pub sem: Option<usize>,
}

impl Tracker {
    pub(crate) fn new(images: usize, serial: u64) -> Self {
        Self {
            images: vec![0; images],
            ring: vec![0; images.max(1)],
            next: 0,
            current: None,
            held: None,
            serial,
        }
    }
    /// The acquire semaphore to hand to the next acquire and the timeline value to wait for
    /// before reusing it. `None` when a frame is already acquired.
    pub(crate) fn reserve(&self) -> Result<(usize, u64), SurfaceFault> {
        if self.current.is_some() {
            return Err(SurfaceFault::FrameAcquired);
        }
        let at = self.next.checked_rem(self.ring.len()).unwrap_or(0);
        Ok((at, self.ring.get(at).copied().unwrap_or(0)))
    }
    pub(crate) fn held(&self) -> Option<u32> {
        self.held
    }
    /// Record a successful acquire of `image` that will signal semaphore `sem`.
    pub(crate) fn acquired(&mut self, image: u32, sem: usize) -> Result<Current, SurfaceFault> {
        if self.current.is_some() || (image as usize) >= self.images.len() {
            return Err(SurfaceFault::FrameAcquired);
        }
        self.next = self.next.wrapping_add(1);
        self.serial = self.serial.saturating_add(1);
        let c = Current {
            serial: self.serial,
            image,
            sem: Some(sem),
        };
        self.current = Some(c);
        Ok(c)
    }
    /// Take back the image a discarded frame kept. Its acquire semaphore was consumed.
    pub(crate) fn reacquire_held(&mut self) -> Result<Current, SurfaceFault> {
        let image = self.held.take().ok_or(SurfaceFault::NoFrame)?;
        self.serial = self.serial.saturating_add(1);
        let c = Current {
            serial: self.serial,
            image,
            sem: None,
        };
        self.current = Some(c);
        Ok(c)
    }
    pub(crate) fn check(&self, serial: u64) -> Result<Current, SurfaceFault> {
        match self.current {
            Some(c) if c.serial == serial => Ok(c),
            Some(_) => Err(SurfaceFault::StaleFrame),
            None => Err(SurfaceFault::NoFrame),
        }
    }
    /// The frame's submission with timeline `value` was accepted.
    pub(crate) fn submitted(
        &mut self,
        serial: u64,
        value: u64,
        keep: bool,
    ) -> Result<(), SurfaceFault> {
        let c = self.check(serial)?;
        if let Some(v) = self.images.get_mut(c.image as usize) {
            *v = value;
        }
        if let Some(s) = c.sem
            && let Some(v) = self.ring.get_mut(s)
        {
            *v = value;
        }
        self.current = None;
        if keep {
            self.held = Some(c.image);
        }
        Ok(())
    }
    /// An old chain may be destroyed: nothing acquired and all its submissions completed.
    /// The caller still drains the queue for presents.
    pub(crate) fn can_retire(&self, completed: u64) -> bool {
        self.current.is_none()
            && self
                .images
                .iter()
                .chain(self.ring.iter())
                .all(|&v| v <= completed)
    }
    pub(crate) fn current(&self) -> Option<Current> {
        self.current
    }
    pub(crate) fn has_frame(&self) -> bool {
        self.current.is_some()
    }
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }
}

/// Vulkan objects of one swapchain.
pub(crate) struct Chain {
    surface: Arc<SurfaceInner>,
    loader: ash::khr::swapchain::Device,
    raw: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    acquire: Vec<vk::Semaphore>,
    done: Vec<vk::Semaphore>,
    info: SurfaceInfo,
    track: Tracker,
    owned: bool,
}

impl Chain {
    #[allow(unsafe_code)]
    fn destroy(&mut self, d: &ash::Device) {
        // SAFETY: the owner proved all uses complete and the queue drained (or the device is
        // lost). Handles are consumed once, null and empty after partial construction.
        unsafe {
            for s in self.acquire.drain(..).chain(self.done.drain(..)) {
                d.destroy_semaphore(s, None)
            }
            if self.raw != vk::SwapchainKHR::null() {
                self.loader.destroy_swapchain(self.raw, None);
                self.raw = vk::SwapchainKHR::null();
            }
        }
        if self.owned
            && let Ok(mut o) = self.surface.owner.lock()
        {
            *o = None;
        }
        self.owned = false;
    }
}

/// Presentation state of a device.
pub(crate) struct State {
    loader: Option<ash::khr::swapchain::Device>,
    chain: Option<Chain>,
    /// Retired chains whose drain was inconclusive. Bounded by one live and one pending.
    stuck: Vec<Chain>,
    probe: Option<u64>,
    serial: u64,
}

impl State {
    pub(crate) fn none() -> Self {
        Self {
            loader: None,
            chain: None,
            stuck: Vec::new(),
            probe: None,
            serial: 0,
        }
    }
    pub(crate) fn enable(&mut self, loader: ash::khr::swapchain::Device) {
        self.loader = Some(loader);
    }
    /// Destroy every chain. Called with the queue drained or the device lost, before the
    /// device goes away.
    pub(crate) fn destroy(&mut self, d: &ash::Device) {
        for c in self.chain.iter_mut().chain(self.stuck.iter_mut()) {
            // Frame serials never repeat on one device, also after a release.
            self.serial = self.serial.max(c.track.serial());
            c.destroy(d)
        }
        self.chain = None;
        self.stuck.clear();
    }
    /// Leak on an inconclusive teardown drain: images and semaphores stay allocated.
    pub(crate) fn forget(&mut self) {
        std::mem::forget(self.chain.take());
        std::mem::forget(std::mem::take(&mut self.stuck));
    }
}

/// Acquire results: not ready and timeout are the caller's cue to skip a frame. Only this
/// call site maps them, so no other call reports a surface fault for them.
fn acquire_error(r: vk::Result) -> Error {
    match r {
        vk::Result::TIMEOUT | vk::Result::NOT_READY => SurfaceFault::Timeout.into(),
        r => r.into(),
    }
}

/// Wait arrays of at most one acquire semaphore, on the stack: no per-frame allocation.
fn wait_arrays(
    wait: Option<vk::Semaphore>,
) -> (
    [vk::Semaphore; 1],
    [vk::PipelineStageFlags; 1],
    [u64; 1],
    usize,
) {
    (
        [wait.unwrap_or_default()],
        [vk::PipelineStageFlags::TRANSFER],
        [0],
        usize::from(wait.is_some()),
    )
}

fn pick_format(formats: &[vk::SurfaceFormatKHR]) -> Option<(SurfaceFormat, vk::SurfaceFormatKHR)> {
    SurfaceFormat::ORDER.iter().find_map(|(kind, raw)| {
        formats
            .iter()
            .find(|f| f.format == *raw && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .map(|f| (*kind, *f))
    })
}

fn pick_mode(vsync: bool, offered: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    let order: &[vk::PresentModeKHR] = if vsync {
        &[vk::PresentModeKHR::FIFO]
    } else {
        &[
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::FIFO,
        ]
    };
    order
        .iter()
        .copied()
        .find(|m| offered.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO)
}

/// Pick the swapchain extent: a fixed window extent wins, a free one takes the request.
fn pick_extent(
    caps: &vk::SurfaceCapabilitiesKHR,
    w: u32,
    h: u32,
) -> Result<(u32, u32), SurfaceFault> {
    let cur = caps.current_extent;
    let (x, y) = if cur.width == u32::MAX {
        (
            bounded(w, caps.min_image_extent.width, caps.max_image_extent.width),
            bounded(
                h,
                caps.min_image_extent.height,
                caps.max_image_extent.height,
            ),
        )
    } else {
        (cur.width, cur.height)
    };
    if x == 0 || y == 0 {
        return Err(SurfaceFault::ZeroExtent);
    }
    Ok((x, y))
}

/// `v` limited to `[lo, hi]` without panicking on inconsistent driver limits (`hi < lo` wins
/// for `lo`) and never below one.
fn bounded(v: u32, lo: u32, hi: u32) -> u32 {
    v.max(lo).min(hi.max(lo)).max(1)
}

fn pick_images(caps: &vk::SurfaceCapabilitiesKHR, wanted: u32) -> Result<u32, SurfaceFault> {
    let lo = caps.min_image_count.max(1);
    let hi = if caps.max_image_count == 0 {
        MAX_IMAGES
    } else {
        caps.max_image_count.min(MAX_IMAGES)
    };
    if lo > hi {
        return Err(SurfaceFault::ImageCount);
    }
    Ok(wanted.max(lo).min(hi))
}

struct Probe {
    caps: vk::SurfaceCapabilitiesKHR,
    formats: Vec<vk::SurfaceFormatKHR>,
    modes: Vec<vk::PresentModeKHR>,
    shared: bool,
}

impl Adapter {
    fn runtime_surface(&self) -> Result<&ash::khr::surface::Instance, Error> {
        self.runtime
            .surface
            .as_ref()
            .ok_or(Error::Surface(SurfaceFault::Unsupported))
    }

    /// Create a surface for a window that outlives it through the `Arc`. The adapter must
    /// come from [`crate::Loader::try_presentation_adapters`].
    pub fn create_surface<W>(&self, window: Arc<W>) -> Result<Surface, Error>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        self.runtime_surface()?;
        let display = window
            .display_handle()
            .map_err(|_| Error::Surface(SurfaceFault::Handle))?
            .as_raw();
        let handle = window
            .window_handle()
            .map_err(|_| Error::Surface(SurfaceFault::Handle))?
            .as_raw();
        let raw = make_surface(&self.runtime, display, handle)?;
        Ok(Surface(Arc::new(SurfaceInner {
            runtime: self.runtime.clone(),
            raw,
            owner: Mutex::new(None),
            _window: window,
        })))
    }

    fn check_surface(&self, s: &Surface) -> Result<(), Error> {
        if Arc::ptr_eq(&s.0.runtime, &self.runtime) {
            Ok(())
        } else {
            Err(Error::ForeignOwner)
        }
    }

    #[allow(unsafe_code)]
    fn probe(&self, s: &Surface) -> Result<Probe, Error> {
        self.check_surface(s)?;
        let ext = self.runtime_surface()?;
        let (p, raw, fam) = (self.physical, s.0.raw, self.family);
        // SAFETY: live physical device and surface of one instance, the runtime keeps both
        // alive, outputs are owned vectors.
        unsafe {
            Ok(Probe {
                shared: ext.get_physical_device_surface_support(p, fam, raw)?,
                caps: ext.get_physical_device_surface_capabilities(p, raw)?,
                formats: ext.get_physical_device_surface_formats(p, raw)?,
                modes: ext.get_physical_device_surface_present_modes(p, raw)?,
            })
        }
    }

    /// Probe graphics and present support of the selected surface. The profile requires one
    /// queue family for both, so any other combination is reported as
    /// [`SurfaceFault::QueueFamily`].
    pub fn surface_support(&self, s: &Surface) -> Result<SurfaceSupport, Error> {
        let pr = self.probe(s)?;
        if !pr.shared {
            return Err(SurfaceFault::QueueFamily.into());
        }
        let usage = pr.caps.supported_usage_flags;
        let cur = pr.caps.current_extent;
        Ok(SurfaceSupport {
            formats: SurfaceFormat::ORDER
                .iter()
                .filter(|(_, raw)| pr.formats.iter().any(|f| f.format == *raw))
                .map(|(k, _)| *k)
                .collect(),
            modes: pr
                .modes
                .iter()
                .filter_map(|m| PresentModeKind::of(*m))
                .collect(),
            min_images: pr.caps.min_image_count,
            max_images: pr.caps.max_image_count,
            extent: (cur.width != u32::MAX).then_some((cur.width, cur.height)),
            transfer_dst: usage.contains(vk::ImageUsageFlags::TRANSFER_DST),
            transfer_src: usage.contains(vk::ImageUsageFlags::TRANSFER_SRC),
        })
    }

    /// Open a device that can present to the surface (graphics and present on one family).
    #[allow(unsafe_code)]
    pub fn open_presenting(&self, s: &Surface) -> Result<Device, Error> {
        if !self.surface_support(s)?.transfer_dst {
            return Err(SurfaceFault::Format.into());
        }
        // SAFETY: live physical device of this instance, owned output vector.
        let have = unsafe {
            self.runtime
                .instance
                .enumerate_device_extension_properties(self.physical)
        }?;
        if !have.iter().any(|e| {
            e.extension_name_as_c_str()
                .is_ok_and(|n| n == ash::khr::swapchain::NAME)
        }) {
            return Err(SurfaceFault::Unsupported.into());
        }
        self.open_profile(
            super::TileFeatures::default(),
            Default::default(),
            false,
            true,
        )
    }
}

impl Device {
    /// Unique identity of this device epoch. Frames and surface ownership carry it.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    fn chain_mut(&mut self) -> Result<&mut Chain, Error> {
        self.present
            .chain
            .as_mut()
            .ok_or(Error::Surface(SurfaceFault::NotConfigured))
    }

    /// Current window extent, `None` if the swapchain chooses. Zero sides mean minimized.
    pub fn surface_extent(&self, s: &Surface) -> Result<Option<(u32, u32)>, Error> {
        let pr = self.adapter.probe(s)?;
        let c = pr.caps.current_extent;
        Ok((c.width != u32::MAX).then_some((c.width, c.height)))
    }

    /// Create or replace this device's swapchain for the surface. The old swapchain is
    /// retired once no frame is acquired and every submission that used it completed.
    pub fn configure_surface(
        &mut self,
        s: &Surface,
        cfg: &PresentConfig,
    ) -> Result<SurfaceInfo, Error> {
        self.run(|d| d.configure(s, cfg))
    }

    fn configure(&mut self, s: &Surface, cfg: &PresentConfig) -> Result<SurfaceInfo, Error> {
        self.retry_parked();
        if self.present.stuck.len() >= MAX_PARKED {
            return Err(SurfaceFault::Parked.into());
        }
        // One atomic step: two devices can never both own the surface.
        let newly = s.0.claim(self.epoch)?;
        let result = self.configure_claimed(s, cfg);
        if result.is_err() && newly {
            s.0.unclaim(self.epoch);
        }
        result
    }

    /// On failure after the swapchain creation call began, the previous swapchain is retired by
    /// Vulkan whether or not creation succeeded, so the device is left without a swapchain
    /// (`NotConfigured`) and the old one goes through retirement.
    #[allow(unsafe_code)]
    fn configure_claimed(
        &mut self,
        s: &Surface,
        cfg: &PresentConfig,
    ) -> Result<SurfaceInfo, Error> {
        let loader = self
            .present
            .loader
            .clone()
            .ok_or(Error::Surface(SurfaceFault::Unsupported))?;
        let pr = self.adapter.probe(s)?;
        if !pr.shared {
            return Err(SurfaceFault::QueueFamily.into());
        }
        if let Some(c) = &self.present.chain {
            if !Arc::ptr_eq(&c.surface, &s.0) {
                return Err(SurfaceFault::InUse.into());
            }
            if c.track.has_frame() {
                return Err(SurfaceFault::FrameAcquired.into());
            }
        }
        let usage = pr.caps.supported_usage_flags;
        if !usage.contains(vk::ImageUsageFlags::TRANSFER_DST) {
            return Err(SurfaceFault::Format.into());
        }
        // Frame serials never repeat across swapchains of one device.
        if let Some(c) = &self.present.chain {
            self.present.serial = self.present.serial.max(c.track.serial());
        }
        let probe = usage.contains(vk::ImageUsageFlags::TRANSFER_SRC);
        let (kind, format) = pick_format(&pr.formats).ok_or(SurfaceFault::Format)?;
        let (width, height) = pick_extent(&pr.caps, cfg.width, cfg.height)?;
        let mode = pick_mode(cfg.vsync, &pr.modes);
        let count = pick_images(&pr.caps, cfg.images)?;
        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::INHERIT,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
        ]
        .into_iter()
        .find(|a| pr.caps.supported_composite_alpha.contains(*a))
        .ok_or(SurfaceFault::Format)?;
        let mut image_usage = vk::ImageUsageFlags::TRANSFER_DST;
        if probe {
            image_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        let old = self
            .present
            .chain
            .as_ref()
            .map_or(vk::SwapchainKHR::null(), |c| c.raw);
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(s.0.raw)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(vk::Extent2D { width, height })
            .image_array_layers(1)
            .image_usage(image_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(pr.caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(mode)
            .clipped(true)
            .old_swapchain(old);
        // SAFETY: surface and device share the instance, the surface is not owned by another
        // swapchain (checked above), the old swapchain is this device's and retired by this
        // call, descriptor borrows live through the call.
        let created = unsafe { loader.create_swapchain(&info, None) };
        let raw = match created {
            Ok(raw) => raw,
            Err(e) => {
                self.drop_retired_by_failure();
                return Err(e.into());
            }
        };
        let mut chain = Chain {
            surface: s.0.clone(),
            loader: loader.clone(),
            raw,
            images: Vec::new(),
            acquire: Vec::new(),
            done: Vec::new(),
            info: SurfaceInfo {
                format: kind,
                width,
                height,
                mode: PresentModeKind::of(mode).unwrap_or(PresentModeKind::Fifo),
                images: 0,
                probe,
            },
            track: Tracker::new(0, self.present.serial),
            owned: false,
        };
        if let Err(e) = self.populate(&mut chain) {
            // The new chain never reached the presentation engine's use, destroy it at once.
            chain.destroy(&self.raw);
            self.drop_retired_by_failure();
            return Err(e);
        }
        // The old swapchain is retired by the creation call. Destroy it once safe.
        let retired = self.present.chain.replace(chain);
        if let Some(old) = retired {
            self.retire_chain(old);
        }
        if probe && self.present.probe.is_none() {
            // Best effort: a missing probe never blocks presentation.
            self.present.probe = self.allocate(64).ok();
        }
        let chain = self.chain_mut()?;
        chain.owned = true;
        Ok(chain.info.clone())
    }

    /// Creation failed after Vulkan retired the previous swapchain: take it out of service.
    fn drop_retired_by_failure(&mut self) {
        if let Some(old) = self.present.chain.take() {
            self.retire_chain(old);
        }
    }

    #[allow(unsafe_code)]
    fn populate(&self, chain: &mut Chain) -> Result<(), Error> {
        // SAFETY: the swapchain was just created by this loader and device.
        chain.images = unsafe { chain.loader.get_swapchain_images(chain.raw) }?;
        let n = chain.images.len();
        chain.info.images = n as u32;
        chain.track = Tracker::new(n, self.present.serial);
        for list in 0..2 {
            for _ in 0..n {
                // SAFETY: device is live; the chain owns the semaphore and destroys it on
                // every path, including partial construction.
                let sem = unsafe {
                    self.raw
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                }?;
                if list == 0 {
                    chain.acquire.push(sem)
                } else {
                    chain.done.push(sem)
                }
            }
        }
        Ok(())
    }

    /// Try to destroy a chain: needs every accepted submission complete, no acquired frame and
    /// a drained queue (presents have no fences). Folds its serial either way.
    #[allow(unsafe_code)]
    fn try_retire(&mut self, old: &mut Chain) -> bool {
        self.present.serial = self.present.serial.max(old.track.serial());
        let waited = self.submitted <= self.completed || self.poll(Some(self.submitted)).is_ok();
        let proved = waited
            && old.track.can_retire(self.completed)
            // SAFETY: only this device's single queue ever submitted or presented.
            && retired(unsafe { self.raw.queue_wait_idle(self.queue) });
        if proved {
            old.destroy(&self.raw);
        }
        proved
    }

    /// Destroy a replaced chain when its use is provably over, else park it. `configure`
    /// guarantees room before it starts, so parking never overflows.
    fn retire_chain(&mut self, mut old: Chain) {
        if !self.try_retire(&mut old) {
            if self.present.stuck.len() < MAX_PARKED {
                self.present.stuck.push(old);
            } else {
                // Unreachable through the public API; leak rather than free a chain in use.
                std::mem::forget(old);
            }
        }
    }

    /// Retry parked chains; called before configure and acquire.
    fn retry_parked(&mut self) {
        let parked = std::mem::take(&mut self.present.stuck);
        for mut c in parked {
            if !self.try_retire(&mut c) {
                self.present.stuck.push(c);
            }
        }
    }

    /// Consume an acquired frame's acquire semaphore so the swapchain can be destroyed. The
    /// image is kept by the application as after a discard. Not an error when nothing is
    /// acquired.
    pub(crate) fn settle_frame(&mut self) -> Result<(), Error> {
        let Some(c) = self.present.chain.as_ref().and_then(|c| c.track.current()) else {
            return Ok(());
        };
        let value = if c.sem.is_some() {
            self.submit_consume(c)?
        } else {
            0
        };
        self.chain_mut()?.track.submitted(c.serial, value, true)?;
        Ok(())
    }

    /// Acquire the next image. `timeout_ns` zero polls without waiting.
    pub fn acquire_frame(&mut self, timeout_ns: u64) -> Result<Frame, Error> {
        self.run(|d| d.acquire(timeout_ns))
    }

    #[allow(unsafe_code)]
    fn acquire(&mut self, timeout_ns: u64) -> Result<Frame, Error> {
        if !self.present.stuck.is_empty() {
            self.retry_parked();
        }
        let epoch = self.epoch;
        let (sem_at, until) = {
            let chain = self.chain_mut()?;
            if chain.track.held().is_some() {
                let c = chain.track.reacquire_held()?;
                return Ok(Frame {
                    epoch,
                    serial: c.serial,
                    image: c.image,
                    suboptimal: false,
                });
            }
            chain.track.reserve()?
        };
        if until > self.completed {
            self.poll(Some(until))?;
        }
        let chain = self.chain_mut()?;
        let sem = *chain.acquire.get(sem_at).ok_or(Error::Invalid)?;
        // SAFETY: the swapchain and the unsignaled acquire semaphore (its previous wait
        // completed on the timeline) belong to this device, no fence is used.
        let got = unsafe {
            chain
                .loader
                .acquire_next_image(chain.raw, timeout_ns, sem, vk::Fence::null())
        };
        let (image, suboptimal) = got.map_err(acquire_error)?;
        let c = chain.track.acquired(image, sem_at)?;
        Ok(Frame {
            epoch,
            serial: c.serial,
            image,
            suboptimal,
        })
    }

    fn frame(&mut self, f: Frame) -> Result<Current, Error> {
        if f.epoch != self.epoch {
            return Err(SurfaceFault::StaleFrame.into());
        }
        Ok(self.chain_mut()?.track.check(f.serial)?)
    }

    /// Return an acquired frame without presenting it. The image stays with the application
    /// and the next acquire returns it.
    pub fn discard_frame(&mut self, f: Frame) -> Result<(), Error> {
        self.run(|d| {
            let c = d.frame(f)?;
            let value = d.submit_consume(c)?;
            d.chain_mut()?.track.submitted(f.serial, value, true)?;
            Ok(())
        })
    }

    /// Clear the frame's image to `rgba`, then present it. With a probe the first texel is
    /// copied for [`Device::frame_probe`]. The frame is consumed even on `Outdated`.
    pub fn present_clear(&mut self, f: Frame, rgba: [f32; 4]) -> Result<Presented, Error> {
        self.run(|d| d.present_inner(f, rgba))
    }

    #[allow(unsafe_code)]
    fn present_inner(&mut self, f: Frame, rgba: [f32; 4]) -> Result<Presented, Error> {
        let c = self.frame(f)?;
        let probe = self
            .present
            .probe
            .filter(|_| self.present.chain.as_ref().is_some_and(|c| c.info.probe))
            .and_then(|id| self.buffers.get(&id).map(|b| (id, b.raw)));
        let value = self.submit_draw(c, probe, rgba)?;
        let queue = self.queue;
        let chain = self.chain_mut()?;
        chain.track.submitted(f.serial, value, false)?;
        let wait = [*chain.done.get(c.image as usize).ok_or(Error::Invalid)?];
        let chains = [chain.raw];
        let indices = [c.image];
        let info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait)
            .swapchains(&chains)
            .image_indices(&indices);
        // SAFETY: the render-finished semaphore is signaled by the submission just accepted,
        // the image was acquired from this swapchain and its ownership returns to the engine.
        let presented = unsafe { chain.loader.queue_present(queue, &info) };
        match presented {
            Ok(suboptimal) => Ok(Presented {
                submission: value,
                suboptimal,
            }),
            Err(e) => Err(e.into()),
        }
    }

    /// Consume the frame's acquire semaphore without touching the image: an empty submission
    /// that waits it and signals the timeline only.
    #[allow(unsafe_code)]
    fn submit_consume(&mut self, c: Current) -> Result<u64, Error> {
        let index = self.submitted.checked_add(1).ok_or(Error::Invalid)?;
        let wait = {
            let chain = self.chain_mut()?;
            c.sem.and_then(|s| chain.acquire.get(s).copied())
        };
        let (waits, stages, wait_values, n) = wait_arrays(wait);
        let (waits, stages, wait_values) = (
            waits.get(..n).unwrap_or(&[]),
            stages.get(..n).unwrap_or(&[]),
            wait_values.get(..n).unwrap_or(&[]),
        );
        let signals = [self.semaphore];
        let signal_values = [index];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(wait_values)
            .signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(waits)
            .wait_dst_stage_mask(stages)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        // SAFETY: the semaphore was signaled by the acquire of this frame and is waited
        // exactly once here, no commands, matching wait and signal arrays on the one queue.
        unsafe {
            self.raw
                .queue_submit(self.queue, &[submit], vk::Fence::null())
        }?;
        self.submitted = index;
        Ok(index)
    }

    /// Record, submit and return the timeline index. Waits the acquire semaphore if any,
    /// signals the image's render-finished semaphore.
    #[allow(unsafe_code)]
    fn submit_draw(
        &mut self,
        c: Current,
        probe: Option<(u64, vk::Buffer)>,
        rgba: [f32; 4],
    ) -> Result<u64, Error> {
        let index = self.submitted.checked_add(1).ok_or(Error::Invalid)?;
        let (image, done, wait) = {
            let chain = self.chain_mut()?;
            (
                *chain.images.get(c.image as usize).ok_or(Error::Invalid)?,
                *chain.done.get(c.image as usize).ok_or(Error::Invalid)?,
                c.sem.and_then(|s| chain.acquire.get(s).copied()),
            )
        };
        let at = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.until)
            .map(|(i, _)| i)
            .ok_or(Error::Invalid)?;
        let until = self.slots.get(at).ok_or(Error::Invalid)?.until;
        if until > self.completed {
            self.poll(Some(until))?;
        }
        let slot = self.slots.get(at).ok_or(Error::Invalid)?;
        let (pool, cmd) = (slot.pool, slot.cmd);
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let none = vk::AccessFlags::empty();
        let write = vk::AccessFlags::TRANSFER_WRITE;
        let read = vk::AccessFlags::TRANSFER_READ;
        let color = vk::ClearColorValue { float32: rgba };
        let (waits, wait_stages, wait_values, n) = wait_arrays(wait);
        let (waits, wait_stages, wait_values) = (
            waits.get(..n).unwrap_or(&[]),
            wait_stages.get(..n).unwrap_or(&[]),
            wait_values.get(..n).unwrap_or(&[]),
        );
        let signals = [self.semaphore, done];
        let signal_values = [index, 0];
        let commands = [cmd];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(wait_values)
            .signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(waits)
            .wait_dst_stage_mask(wait_stages)
            .command_buffers(&commands)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(write)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            });
        let d = &self.raw;
        // SAFETY: the slot's previous submission completed (timeline), so its pool resets.
        // The image is acquired by this frame (owned by the application), the layout starts
        // undefined, ends in present layout, every barrier names the whole single mip image.
        // The acquire wait stage covers the first transition. The probe buffer is a live
        // device buffer of 64 bytes retained through this submission, its copy covers one
        // texel and a host barrier publishes it. Signal arrays match their value arrays.
        unsafe {
            d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            d.begin_command_buffer(cmd, &begin)?;
            d.cmd_pipeline_barrier(
                cmd,
                transfer,
                transfer,
                vk::DependencyFlags::empty(),
                // Order this copy's probe write after the previous submission's.
                &[vk::MemoryBarrier::default()
                    .src_access_mask(write)
                    .dst_access_mask(write)],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    none,
                    write,
                )],
            );
            d.cmd_clear_color_image(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &color,
                &[range],
            );
            let mut last = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            if let Some((_, buffer)) = probe {
                d.cmd_pipeline_barrier(
                    cmd,
                    transfer,
                    transfer,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier(
                        last,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        write,
                        read,
                    )],
                );
                last = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                d.cmd_copy_image_to_buffer(cmd, image, last, buffer, &[region]);
                d.cmd_pipeline_barrier(
                    cmd,
                    transfer,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host,
                    &[],
                    &[],
                );
            }
            d.cmd_pipeline_barrier(
                cmd,
                transfer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    last,
                    vk::ImageLayout::PRESENT_SRC_KHR,
                    if probe.is_some() { read } else { write },
                    none,
                )],
            );
            d.end_command_buffer(cmd)?;
            d.queue_submit(self.queue, &[submit], vk::Fence::null())?;
        }
        if let Some(slot) = self.slots.get_mut(at) {
            slot.until = index;
        }
        self.submitted = index;
        if let Some((id, _)) = probe
            && let Some(b) = self.buffers.get_mut(&id)
        {
            b.last = index;
        }
        Ok(index)
    }

    /// The first texel of the last presented frame as stored in the swapchain format's
    /// byte order. `None` without a probe. Waits for the submission.
    pub fn frame_probe(&mut self) -> Result<Option<[u8; 4]>, Error> {
        let Some(id) = self.present.probe else {
            return Ok(None);
        };
        if self.present.chain.as_ref().is_none_or(|c| !c.info.probe) {
            return Ok(None);
        }
        let bytes = self.read(id, 0, 4)?;
        Ok(bytes.as_slice().try_into().ok())
    }

    /// Destroy this device's swapchain and give the surface back. Drains the queue first.
    /// Use it before a new device takes the surface over, or after the surface was lost.
    #[allow(unsafe_code)]
    pub fn release_surface(&mut self) -> Result<(), Error> {
        // An acquired frame holds a pending acquire-semaphore signal that draining the queue
        // does not cover: consume it first. A lost device has no pending work.
        match self.settle_frame() {
            Ok(()) | Err(Error::Lost) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: only this device's single queue ever used the swapchain. Loss counts as
        // drained; any other failure keeps the chain and reports it.
        let drained = unsafe { self.raw.queue_wait_idle(self.queue) };
        if !retired(drained) {
            return Err(Error::from(drained.err().unwrap_or(vk::Result::SUCCESS)));
        }
        self.present.destroy(&self.raw);
        Ok(())
    }

    /// Whether this device has a swapchain.
    pub fn has_swapchain(&self) -> bool {
        self.present.chain.is_some()
    }

    /// Chains parked after an inconclusive drain, for diagnostics.
    pub fn parked_swapchains(&self) -> usize {
        self.present.stuck.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_semaphore_reuse_and_retirement() -> Result<(), SurfaceFault> {
        let mut t = Tracker::new(3, 0);
        assert_eq!(t.reserve()?, (0, 0));
        let a = t.acquired(1, 0)?;
        // One acquired frame at a time.
        assert_eq!(t.reserve(), Err(SurfaceFault::FrameAcquired));
        assert_eq!(t.acquired(2, 1), Err(SurfaceFault::FrameAcquired));
        assert!(!t.can_retire(u64::MAX));
        assert_eq!(t.check(a.serial + 1), Err(SurfaceFault::StaleFrame));
        t.submitted(a.serial, 5, false)?;
        assert_eq!(t.check(a.serial), Err(SurfaceFault::NoFrame));
        // Semaphore 0 is busy until value 5, the others are free.
        assert_eq!(t.reserve()?, (1, 0));
        let b = t.acquired(0, 1)?;
        t.submitted(b.serial, 6, false)?;
        let c = t.acquired(2, 2)?;
        t.submitted(c.serial, 7, false)?;
        assert_eq!(t.reserve()?, (0, 5));
        assert!(!t.can_retire(6));
        assert!(t.can_retire(7));
        // Out of range images are rejected.
        assert_eq!(t.acquired(3, 0), Err(SurfaceFault::FrameAcquired));
        Ok(())
    }

    #[test]
    fn driver_results_map_to_typed_faults() {
        let fault = |r: vk::Result| match Error::from(r) {
            Error::Surface(f) => Some(f),
            _ => None,
        };
        // Timeout is an acquire-site mapping only.
        assert_eq!(fault(vk::Result::NOT_READY), None);
        assert_eq!(fault(vk::Result::TIMEOUT), None);
        let at_acquire = |r: vk::Result| match acquire_error(r) {
            Error::Surface(f) => Some(f),
            _ => None,
        };
        assert_eq!(
            at_acquire(vk::Result::NOT_READY),
            Some(SurfaceFault::Timeout)
        );
        assert_eq!(at_acquire(vk::Result::TIMEOUT), Some(SurfaceFault::Timeout));
        assert_eq!(
            fault(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Some(SurfaceFault::Outdated)
        );
        assert_eq!(
            fault(vk::Result::ERROR_SURFACE_LOST_KHR),
            Some(SurfaceFault::Lost)
        );
        assert_eq!(
            fault(vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR),
            Some(SurfaceFault::InUse)
        );
        // Device loss and memory exhaustion keep their device level meaning.
        assert!(matches!(
            Error::from(vk::Result::ERROR_DEVICE_LOST),
            Error::Lost
        ));
        assert!(matches!(
            Error::from(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY),
            Error::Memory(_)
        ));
    }

    #[test]
    fn old_frame_is_stale_after_release_and_configure() -> Result<(), SurfaceFault> {
        // Mirrors State::destroy (fold the serial) then configure (seed the new tracker).
        let mut old = Tracker::new(2, 0);
        let frame = old.acquired(0, 0)?;
        let mut folded = 0u64;
        folded = folded.max(old.serial());
        let mut fresh = Tracker::new(2, folded);
        let next = fresh.acquired(0, 0)?;
        assert_ne!(next.serial, frame.serial);
        assert_eq!(fresh.check(frame.serial), Err(SurfaceFault::StaleFrame));
        assert!(fresh.check(next.serial).is_ok());
        Ok(())
    }

    #[test]
    fn discard_keeps_the_image() -> Result<(), SurfaceFault> {
        let mut t = Tracker::new(2, 10);
        let a = t.acquired(1, 0)?;
        assert!(a.serial > 10);
        t.submitted(a.serial, 3, true)?;
        assert_eq!(t.held(), Some(1));
        let again = t.reacquire_held()?;
        assert_eq!((again.image, again.sem), (1, None));
        assert_ne!(again.serial, a.serial);
        // The discarded serial is stale for the new frame.
        assert_eq!(t.check(a.serial), Err(SurfaceFault::StaleFrame));
        assert_eq!(t.reacquire_held(), Err(SurfaceFault::NoFrame));
        Ok(())
    }

    #[test]
    fn extent_format_and_mode_choice() {
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: vk::Extent2D {
                width: u32::MAX,
                height: u32::MAX,
            },
            min_image_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            max_image_extent: vk::Extent2D {
                width: 100,
                height: 50,
            },
            min_image_count: 2,
            max_image_count: 0,
            ..Default::default()
        };
        assert_eq!(pick_extent(&caps, 200, 20), Ok((100, 20)));
        assert_eq!(pick_extent(&caps, 0, 20), Ok((1, 20)));
        caps.current_extent = vk::Extent2D {
            width: 0,
            height: 0,
        };
        assert_eq!(pick_extent(&caps, 10, 10), Err(SurfaceFault::ZeroExtent));
        caps.current_extent = vk::Extent2D {
            width: 64,
            height: 32,
        };
        assert_eq!(pick_extent(&caps, 10, 10), Ok((64, 32)));
        assert_eq!(pick_images(&caps, 1), Ok(2));
        assert_eq!(pick_images(&caps, 99), Ok(MAX_IMAGES));
        caps.max_image_count = 3;
        assert_eq!(pick_images(&caps, 99), Ok(3));
        caps.min_image_count = 9;
        caps.max_image_count = 0;
        assert_eq!(pick_images(&caps, 2), Err(SurfaceFault::ImageCount));
        let modes = [vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE];
        assert_eq!(
            pick_mode(true, &modes).as_raw(),
            vk::PresentModeKHR::FIFO.as_raw()
        );
        assert_eq!(
            pick_mode(false, &modes).as_raw(),
            vk::PresentModeKHR::IMMEDIATE.as_raw()
        );
        assert_eq!(
            pick_mode(false, &[]).as_raw(),
            vk::PresentModeKHR::FIFO.as_raw()
        );
        let f = |format| vk::SurfaceFormatKHR {
            format,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let picked = pick_format(&[f(vk::Format::R8G8B8A8_SRGB), f(vk::Format::B8G8R8A8_UNORM)]);
        assert_eq!(picked.map(|p| p.0), Some(SurfaceFormat::Bgra8Unorm));
        assert!(pick_format(&[f(vk::Format::R16G16B16A16_SFLOAT)]).is_none());
    }
}
