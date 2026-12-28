//! Surfaces and swapchains (DECISIONS.md #49, #69).
//!
//! A [`Surface`] owns the caller's window object, so the native handle stays valid while Vulkan
//! uses it, and at most one swapchain. The images of the swapchain are ordinary entries of the
//! texture table of the device that configured the surface, each with one view that lives as long
//! as the swapchain: a frame creates no Vulkan object.
//!
//! The swapchain itself is in the [`Queue`] of its device, behind the lock every submission
//! takes. A surface can therefore retire a swapchain (a new configuration, another device, a
//! dropped surface) without its device's help: it takes the lock, waits for the queue and
//! destroys, whatever thread the device is on.
//!
//! Semaphores. Every submission that uses the acquired image waits for the semaphore the image
//! last had signaled (the acquire's, then the previous submission's), leaves the image in the
//! present layout and signals one of the two semaphores of the image, in turn; presenting waits
//! for the last one. An image's semaphores are free again once the image is acquired again; an
//! acquire semaphore once the submission that waited for it completed. A frame presented
//! without a use of its image takes a prerecorded submission of the swapchain, on a timeline of
//! its own. A discarded frame keeps its image and its pending semaphore, and the next acquire
//! returns them. A swapchain is destroyed only after a pending acquire semaphore was consumed
//! and the queue drained; when that cannot be proved it is parked, and leaked in the end (#42).
use super::{Adapter, Core, Device, Error, NEXT, Runtime, next_id, retired, vk};
use crate::{ImageKind, ImageUse, TexelFormat, TextureSpec};
use raw_window_handle::{HasDisplayHandle, HasWindowHandle, RawDisplayHandle, RawWindowHandle};
use std::{
    ffi::CStr,
    sync::{Arc, Mutex, PoisonError, atomic::Ordering},
};

/// Retired swapchains of one surface that may wait for a conclusive drain.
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
    #[error("the window has no area")]
    Occluded,
    /// The window changed. Configure the surface again.
    #[error("surface is outdated")]
    Outdated,
    /// The surface is gone. Drop it and create a new one from the window.
    #[error("surface lost")]
    Lost,
    /// No image became available in time.
    #[error("acquire timed out")]
    Timeout,
    /// Something outside this instance presents to the window.
    #[error("the window is in use")]
    InUse,
    /// The surface is configured for another device.
    #[error("surface is configured for another device")]
    OtherDevice,
    /// Configure the surface first.
    #[error("surface is not configured")]
    NotConfigured,
    /// Present or discard the acquired frame first.
    #[error("a frame is acquired")]
    FrameAcquired,
    /// No frame is acquired.
    #[error("no frame is acquired")]
    NoFrame,
    /// The texture's frame was presented or discarded, or its swapchain is gone.
    #[error("the frame of the swapchain texture has ended")]
    StaleFrame,
    /// The surface or the device does not support the configuration.
    #[error("unsupported surface configuration")]
    Configuration,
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

/// A window surface. Keeps the caller's window alive, and the swapchain of the device that
/// configured it.
///
/// Dropping it waits for that device's queue, destroys the swapchain and the Vulkan surface,
/// then drops the window. Windows with thread affinity (Win32, X11) must therefore be dropped
/// on their owning thread, or make their own `Drop` thread safe.
/// ```no_run
/// # fn run(window: impl raw_window_handle::HasWindowHandle + raw_window_handle::HasDisplayHandle + Send + Sync + 'static) -> Result<(), pragma_rhi_vk::Error> {
/// use pragma_rhi_vk::{ImageUse, Loader, SurfaceConfig, TexelFormat};
/// let instance = Loader::load()?.instance()?;
/// let mut surface = instance.create_surface(window)?;
/// for adapter in instance.adapters()? {
///     let Ok(support) = adapter.surface_support(&surface) else { continue };
///     let mut device = adapter.open()?;
///     let usage = ImageUse::new(false, false, false, false, true);
///     let format = support.formats[0];
///     device.configure_surface(&mut surface, &SurfaceConfig::new(format, usage, [640, 480]))?;
///     let frame = device.acquire_frame(&mut surface, 1_000_000_000)?;
///     // ... `device.dispatch(..)` a stream that draws into `frame.view` ...
///     device.present_frame(&mut surface)?;
/// }
/// # Ok(()) }
/// ```
pub struct Surface {
    runtime: Arc<Runtime>,
    raw: vk::SurfaceKHR,
    configured: Option<Configured>,
    /// Retired swapchains whose drain was inconclusive.
    parked: Vec<(Arc<Core>, u64)>,
    /// The adapters that could present to it when they were asked. One that no longer can has
    /// lost the window: drivers report a destroyed one as a surface they do not support.
    presented_by: Mutex<Vec<vk::PhysicalDevice>>,
    /// Dropped last, or leaked with the Vulkan surface.
    window: Option<Box<dyn std::any::Any + Send + Sync>>,
}

struct Configured {
    core: Arc<Core>,
    config: SurfaceConfig,
    /// The swapchain; none while the window does not have the configured size.
    chain: Option<Linked>,
}

/// A swapchain in its device's queue, with the table entries of its images.
struct Linked {
    id: u64,
    raw: vk::SwapchainKHR,
    textures: Vec<(u64, u64)>,
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface")
            .field("config", &self.configured.as_ref().map(|c| c.config))
            .field("swapchain", &self.has_swapchain())
            .finish_non_exhaustive()
    }
}

impl Drop for Surface {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        self.unconfigure();
        self.retry_parked();
        if !self.parked.is_empty() {
            // Swapchains that may be in use need their device, the surface and the window.
            for (core, _) in self.parked.drain(..) {
                std::mem::forget(core);
            }
            std::mem::forget(self.window.take());
            std::mem::forget(Arc::clone(&self.runtime));
            return;
        }
        if let Some(s) = &self.runtime.surface {
            // SAFETY: every swapchain of the surface was destroyed above, `&mut self` is the
            // only reference and the runtime keeps the instance alive.
            unsafe { s.destroy_surface(self.raw, None) }
        }
    }
}

impl Surface {
    /// Whether a device holds a swapchain of this surface.
    pub fn has_swapchain(&self) -> bool {
        self.configured.as_ref().is_some_and(|c| c.chain.is_some())
    }

    /// Whether the last configuration still holds; one that failed late ended the one before.
    pub fn is_configured(&self) -> bool {
        self.configured.is_some()
    }

    /// Swapchains that wait for a conclusive drain of their queue, for diagnostics.
    pub fn parked_swapchains(&self) -> usize {
        self.parked.len()
    }

    /// Ends the configuration: waits for the queue of the device that holds the swapchain and
    /// destroys it. An acquired frame ends with it.
    pub fn unconfigure(&mut self) {
        if let Some(Configured {
            core,
            chain: Some(chain),
            ..
        }) = self.configured.take()
        {
            self.retire(core, chain.id);
        }
    }

    fn retire(&mut self, core: Arc<Core>, id: u64) {
        if !core.retire_chain(id) {
            self.parked.push((core, id));
        }
    }

    fn retry_parked(&mut self) {
        self.parked.retain(|(core, id)| !core.retire_chain(*id));
    }

    /// The configuration of `device`.
    fn of(&mut self, device: &Device) -> Result<&mut Configured, SurfaceFault> {
        let configured = self
            .configured
            .as_mut()
            .ok_or(SurfaceFault::NotConfigured)?;
        if !Arc::ptr_eq(&configured.core, &device.raw) {
            return Err(SurfaceFault::OtherDevice);
        }
        Ok(configured)
    }
}

#[allow(unsafe_code)]
fn make_surface(
    rt: &Runtime,
    display: RawDisplayHandle,
    window: RawWindowHandle,
) -> Result<vk::SurfaceKHR, Error> {
    let _loader = crate::loader_lock();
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

/// A Vulkan instance: adapters, and surfaces they can present to. Cheap to clone. Loaded with
/// the surface extensions of every window system the loader offers; without any of them it
/// still enumerates adapters, and only [`Self::create_surface`] fails.
/// ```no_run
/// # fn run() -> Result<(), pragma_rhi_vk::Error> {
/// for adapter in pragma_rhi_vk::Loader::load()?.instance()?.adapters()? {
///     println!("{}", adapter.name());
/// }
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct Instance {
    runtime: Arc<Runtime>,
}

impl std::fmt::Debug for Instance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instance")
            .field("presentation", &self.can_present())
            .finish_non_exhaustive()
    }
}

impl Instance {
    pub(super) fn new(runtime: Arc<Runtime>) -> Self {
        Self { runtime }
    }

    /// Whether the loader offered a window system.
    pub fn can_present(&self) -> bool {
        self.runtime.surface.is_some()
    }

    /// The adapters with Vulkan 1.2 timelines; each can be asked about every surface of this
    /// instance.
    pub fn adapters(&self) -> Result<Vec<Adapter>, Error> {
        super::enumerate(&self.runtime)
    }

    /// Create a surface for a window, which it keeps alive.
    pub fn create_surface<W>(&self, window: W) -> Result<Surface, Error>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        if !self.can_present() {
            return Err(SurfaceFault::Unsupported.into());
        }
        // Handles are read from the place the window stays at.
        let window = Box::new(window);
        let display = window
            .display_handle()
            .map_err(|_| Error::Surface(SurfaceFault::Handle))?
            .as_raw();
        let handle = window
            .window_handle()
            .map_err(|_| Error::Surface(SurfaceFault::Handle))?
            .as_raw();
        let raw = make_surface(&self.runtime, display, handle)?;
        Ok(Surface {
            runtime: self.runtime.clone(),
            raw,
            configured: None,
            parked: Vec::new(),
            presented_by: Mutex::default(),
            window: Some(window),
        })
    }
}

/// How frames reach the display.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PresentModeKind {
    /// Vertical blank, queued. Always available.
    #[default]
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

/// How the compositor blends the alpha of a presented image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AlphaKind {
    /// Alpha is ignored.
    #[default]
    Opaque,
    /// Color is premultiplied.
    PreMultiplied,
    /// The compositor multiplies.
    PostMultiplied,
    /// What the window system sets.
    Inherit,
}

impl AlphaKind {
    /// Preferred first.
    const ALL: [Self; 4] = [
        Self::Opaque,
        Self::PreMultiplied,
        Self::PostMultiplied,
        Self::Inherit,
    ];
    fn raw(self) -> vk::CompositeAlphaFlagsKHR {
        match self {
            Self::Opaque => vk::CompositeAlphaFlagsKHR::OPAQUE,
            Self::PreMultiplied => vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            Self::PostMultiplied => vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            Self::Inherit => vk::CompositeAlphaFlagsKHR::INHERIT,
        }
    }
}

/// What a surface offers on an adapter that can present to it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SurfaceSupport {
    /// Formats of the sRGB color space, those that encode sRGB first, then as the driver
    /// orders them. Never empty.
    pub formats: Vec<TexelFormat>,
    /// Present modes the surface offers.
    pub modes: Vec<PresentModeKind>,
    /// Alpha modes, preferred first.
    pub alphas: Vec<AlphaKind>,
    /// What the images can be used for.
    pub usage: ImageUse,
    /// Fixed size of the window now, `None` when the swapchain chooses. Zero sides mean a
    /// minimized window.
    pub extent: Option<[u32; 2]>,
}

/// Swapchain request. Everything must be within the [`SurfaceSupport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SurfaceConfig {
    /// Image format.
    pub format: TexelFormat,
    /// Image usages.
    pub usage: ImageUse,
    /// Width and height. While the window has another size, frames cannot be acquired.
    pub size: [u32; 2],
    /// Present mode.
    pub mode: PresentModeKind,
    /// Alpha mode.
    pub alpha: AlphaKind,
    /// Frames the presentation engine may queue. One image more, within the surface's bounds.
    pub latency: u32,
}

impl SurfaceConfig {
    /// Fifo, opaque, two queued frames.
    pub const fn new(format: TexelFormat, usage: ImageUse, size: [u32; 2]) -> Self {
        Self {
            format,
            usage,
            size,
            mode: PresentModeKind::Fifo,
            alpha: AlphaKind::Opaque,
            latency: 2,
        }
    }
}

/// An acquired swapchain image, valid until it is presented or discarded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Frame {
    /// The image as a texture of the device. It reads as zero until written. Later frames
    /// get the same id again; between frames its use is refused.
    pub texture: u64,
    /// Its default view, which lives as long as the swapchain.
    pub view: u64,
    /// The swapchain no longer matches the window. Configure again soon.
    pub suboptimal: bool,
}

/// What an acquire semaphore still waits for before it can be used again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Busy {
    #[default]
    Free,
    /// A submission of the device's timeline.
    Queue(u64),
    /// A submission of the swapchain's own timeline.
    Fill(u64),
}

/// The semaphore the next use of an acquired image waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pending {
    /// The acquire semaphore at this place of the ring.
    Acquire(usize),
    /// This one of the image's two.
    Done(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Current {
    image: usize,
    pending: Pending,
    /// A submission since the acquire used the image: it holds the frame's contents and is in
    /// the present layout.
    used: bool,
}

/// Host-side bookkeeping of the semaphores and the acquired image. No Vulkan.
#[derive(Debug, Default)]
struct Tracker {
    images: usize,
    ring: Vec<Busy>,
    next: usize,
    current: Option<Current>,
    /// The image of a discarded frame.
    held: Option<Current>,
}

impl Tracker {
    fn new(images: usize) -> Self {
        Self {
            images,
            ring: vec![Busy::Free; images],
            ..Self::default()
        }
    }
    /// The acquire semaphore for the next acquire and what it waits for.
    fn reserve(&self) -> Result<(usize, Busy), SurfaceFault> {
        if self.current.is_some() {
            return Err(SurfaceFault::FrameAcquired);
        }
        let busy = self.ring.get(self.next).ok_or(SurfaceFault::Outdated)?;
        Ok((self.next, *busy))
    }
    /// An acquire of `image` that signals semaphore `next` was accepted.
    fn acquired(&mut self, image: usize) -> Result<(), SurfaceFault> {
        if self.current.is_some() || image >= self.images {
            return Err(SurfaceFault::FrameAcquired);
        }
        self.current = Some(Current {
            image,
            pending: Pending::Acquire(self.next),
            used: false,
        });
        self.next = self
            .next
            .checked_add(1)
            .filter(|n| *n < self.ring.len())
            .unwrap_or(0);
        Ok(())
    }
    /// Take back the image a discarded frame kept, with new contents.
    fn reacquire(&mut self) -> Option<usize> {
        let held = self.held.take()?;
        self.current = Some(Current {
            used: false,
            ..held
        });
        Some(held.image)
    }
    fn discard(&mut self) -> Result<(), SurfaceFault> {
        self.held = Some(self.current.take().ok_or(SurfaceFault::NoFrame)?);
        Ok(())
    }
    /// The semaphore a submission using `image` waits for and the one of the image it signals.
    fn step(&self, image: usize) -> Result<(Pending, usize), SurfaceFault> {
        let current = self
            .current
            .filter(|c| c.image == image)
            .ok_or(SurfaceFault::StaleFrame)?;
        let signal = match current.pending {
            Pending::Done(0) => 1,
            _ => 0,
        };
        Ok((current.pending, signal))
    }
    /// The queue accepted that submission.
    fn stepped(&mut self, signal: usize, busy: Busy) {
        if let Some(c) = &mut self.current {
            if let Pending::Acquire(at) = c.pending
                && let Some(b) = self.ring.get_mut(at)
            {
                *b = busy;
            }
            c.pending = Pending::Done(signal);
            c.used = true;
        }
    }
    /// The acquire semaphore nothing waited for yet.
    fn unconsumed(&self) -> Option<usize> {
        match self.current.or(self.held)?.pending {
            Pending::Acquire(at) => Some(at),
            Pending::Done(_) => None,
        }
    }
}

/// A swapchain. In the [`Queue`] of its device from creation to destruction.
pub(super) struct Chain {
    id: u64,
    raw: vk::SwapchainKHR,
    acquire: Vec<vk::Semaphore>,
    done: Vec<[vk::Semaphore; 2]>,
    track: Tracker,
    /// Prerecorded per image: zero it and leave it in the present layout.
    pool: vk::CommandPool,
    fills: Vec<(vk::CommandBuffer, u64)>,
    timeline: vk::Semaphore,
    filled: u64,
    /// A failed present left a semaphore in an unknown state.
    broken: bool,
}

impl Chain {
    fn semaphore(&self, image: usize, pending: Pending) -> Result<vk::Semaphore, Error> {
        match pending {
            Pending::Acquire(at) => self.acquire.get(at).copied(),
            Pending::Done(which) => self.done.get(image).and_then(|d| d.get(which)).copied(),
        }
        .ok_or(Error::Invalid)
    }

    /// # Safety
    /// No submission or presentation uses anything of the chain, now or later, and the chain
    /// is not used afterwards.
    #[allow(unsafe_code)]
    unsafe fn destroy(&mut self, d: &ash::Device, loader: &ash::khr::swapchain::Device) {
        // SAFETY: per the contract. Handles are consumed once; null handles are allowed.
        unsafe {
            for s in self
                .acquire
                .drain(..)
                .chain(self.done.drain(..).flatten())
                .chain([self.timeline])
            {
                d.destroy_semaphore(s, None);
            }
            d.destroy_command_pool(self.pool, None);
            loader.destroy_swapchain(self.raw, None);
        }
    }
}

/// The device's queue and what every submission may have to know of its swapchains.
pub(super) struct Queue {
    pub(super) raw: vk::Queue,
    chains: Vec<Chain>,
}

impl Queue {
    fn chain(&mut self, id: u64) -> Result<&mut Chain, SurfaceFault> {
        self.chains
            .iter_mut()
            .find(|c| c.id == id)
            .ok_or(SurfaceFault::StaleFrame)
    }

    /// Whether the swapchain still exists.
    pub(super) fn has(&self, at: Swapped) -> bool {
        self.chains.iter().any(|c| c.id == at.chain)
    }

    pub(super) fn new(raw: vk::Queue) -> Self {
        Self {
            raw,
            chains: Vec::new(),
        }
    }

    /// Whether every swapchain is gone.
    pub(super) fn idle(&self) -> bool {
        self.chains.is_empty()
    }
}

/// The place of a texture in a swapchain.
#[derive(Clone, Copy, Debug)]
pub(super) struct Swapped {
    chain: u64,
    image: usize,
}

/// Semaphores of one stream's submission, reused from stream to stream.
#[derive(Default)]
pub(super) struct Gates {
    pub(super) waits: Vec<vk::Semaphore>,
    pub(super) stages: Vec<vk::PipelineStageFlags>,
    pub(super) wait_values: Vec<u64>,
    pub(super) signals: Vec<vk::Semaphore>,
    pub(super) signal_values: Vec<u64>,
    steps: Vec<(u64, usize)>,
    /// The swapchain textures the stream touched.
    pub(super) images: Vec<u64>,
}

impl Gates {
    /// Room for a stream that uses a frame of each of `surfaces` surfaces.
    fn reserve(&mut self, surfaces: usize) -> Result<(), Error> {
        let n = surfaces.saturating_add(1);
        let gone = |_| Error::Memory(0);
        // Empty between streams, so this is the capacity.
        self.waits.try_reserve(n).map_err(gone)?;
        self.stages.try_reserve(n).map_err(gone)?;
        self.wait_values.try_reserve(n).map_err(gone)?;
        self.signals.try_reserve(n).map_err(gone)?;
        self.signal_values.try_reserve(n).map_err(gone)?;
        self.steps.try_reserve(n).map_err(gone)?;
        self.images.try_reserve(n).map_err(gone)
    }

    /// Start a submission that signals `timeline` with `index`.
    pub(super) fn open(&mut self, timeline: vk::Semaphore, index: u64) {
        self.waits.clear();
        self.stages.clear();
        self.wait_values.clear();
        self.signals.clear();
        self.signal_values.clear();
        self.steps.clear();
        self.signals.push(timeline);
        self.signal_values.push(index);
    }

    /// The submission uses the acquired image `at`.
    pub(super) fn pass(&mut self, queue: &mut Queue, at: Swapped) -> Result<(), Error> {
        let chain = queue.chain(at.chain)?;
        let (pending, signal) = chain.track.step(at.image)?;
        self.waits.push(chain.semaphore(at.image, pending)?);
        self.stages.push(ACQUIRED);
        self.wait_values.push(0);
        self.signals
            .push(chain.semaphore(at.image, Pending::Done(signal))?);
        self.signal_values.push(0);
        self.steps.push((at.chain, signal));
        Ok(())
    }

    /// The queue accepted the submission as `index`.
    pub(super) fn passed(&mut self, queue: &mut Queue, index: u64) {
        for (id, signal) in self.steps.drain(..) {
            if let Ok(chain) = queue.chain(id) {
                chain.track.stepped(signal, Busy::Queue(index));
            }
        }
    }
}

/// Where work waits for an acquired image: every barrier of a stream starts from this stage
/// among others, so the first transition of the image comes after the wait.
const ACQUIRED: vk::PipelineStageFlags = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;

impl Core {
    /// Destroy a swapchain once nothing uses it. `false` when that could not be proved.
    #[allow(unsafe_code)]
    pub(super) fn retire_chain(&self, id: u64) -> bool {
        let Some(loader) = &self.swapchain else {
            return true;
        };
        let mut queue = self.queue();
        let raw = queue.raw;
        let Some(at) = queue.chains.iter().position(|c| c.id == id) else {
            // Its device was dropped first and took it along.
            return true;
        };
        let Some(chain) = queue.chains.get_mut(at) else {
            return true;
        };
        if let Some(sem) = chain
            .track
            .unconsumed()
            .and_then(|s| chain.acquire.get(s).copied())
        {
            // Draining the queue does not cover the pending signal of the acquire.
            let waits = [sem];
            let stages = [ACQUIRED];
            let info = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&stages);
            // SAFETY: the acquire signals the semaphore and nothing else waits for it. The
            // queue is locked, the arrays live through the call.
            let sent = unsafe { self.queue_submit(raw, &[info], vk::Fence::null()) };
            if !retired(sent) {
                return false;
            }
            if let Some(c) = chain.track.current.take().or(chain.track.held.take()) {
                // Keeps nothing pending if the drain below has to be repeated.
                chain.track.held = Some(Current {
                    pending: Pending::Done(0),
                    ..c
                });
            }
        }
        #[cfg(test)]
        if super::fault(super::Fault::ChainDrain).is_err() {
            return false;
        }
        // SAFETY: the locked queue is the only one of the device, so it is the only one that
        // ever submitted or presented anything of the chain.
        if !retired(unsafe { self.queue_wait_idle(raw) }) {
            return false;
        }
        let mut chain = queue.chains.swap_remove(at);
        // SAFETY: drained or lost, and no longer in the queue's list. Device entries of its
        // images refuse their use without the chain.
        unsafe { chain.destroy(&self.raw, loader) };
        self.retired.fetch_add(1, Ordering::Release);
        true
    }

    /// The device goes away: retire its swapchains, which surfaces may still hold.
    pub(super) fn retire_chains(&self) {
        let ids: Vec<u64> = self.queue().chains.iter().map(|c| c.id).collect();
        for id in ids {
            self.retire_chain(id);
        }
    }

    /// Submit the prerecorded fill of the acquired image, which no submission used.
    #[allow(unsafe_code)]
    fn fill(&self, queue: vk::Queue, chain: &mut Chain, image: usize) -> Result<(), Error> {
        let (pending, signal) = chain.track.step(image)?;
        let value = chain.filled.checked_add(1).ok_or(Error::Invalid)?;
        let (cmd, last) = *chain.fills.get(image).ok_or(Error::Invalid)?;
        self.wait_fill(chain.timeline, last)?;
        let waits = [chain.semaphore(image, pending)?];
        let signals = [
            chain.timeline,
            chain.semaphore(image, Pending::Done(signal))?,
        ];
        let (stages, commands) = ([ACQUIRED], [cmd]);
        let values = [value, 0];
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&[0])
            .signal_semaphore_values(&values);
        let info = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .command_buffers(&commands)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        // SAFETY: the caller locked the queue. The image is acquired; its pending semaphore is
        // signaled by the acquire or the last submission and waited for once. The command
        // buffer's previous use completed (waited above), the signaled semaphores are free by
        // the module's rules, the timeline value increases, arrays live through the call.
        unsafe { self.queue_submit(queue, &[info], vk::Fence::null()) }?;
        chain.filled = value;
        if let Some(fill) = chain.fills.get_mut(image) {
            fill.1 = value;
        }
        chain.track.stepped(signal, Busy::Fill(value));
        Ok(())
    }

    #[allow(unsafe_code)]
    fn wait_fill(&self, timeline: vk::Semaphore, value: u64) -> Result<(), Error> {
        if value == 0 {
            return Ok(());
        }
        let (semaphores, values) = ([timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: a value an accepted submission signals; arrays live through the wait.
        unsafe { self.wait_semaphores(&info, u64::MAX) }?;
        Ok(())
    }

    /// The semaphores and fills of a new swapchain's images. The caller destroys the chain on
    /// failure.
    #[allow(unsafe_code)]
    fn populate(&self, chain: &mut Chain, images: &[vk::Image], family: u32) -> Result<(), Error> {
        chain.track = Tracker::new(images.len());
        let pool = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let timeline = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let binary = vk::SemaphoreCreateInfo::default();
        let begin = vk::CommandBufferBeginInfo::default();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as P};
        // SAFETY: the live device, its queue's family, timelines enabled at creation. Every
        // object is in the chain before the next call can fail. The commands name the whole
        // single-mip image of a swapchain with the transfer destination usage, start after the
        // stage the submission waits at, and are recorded in new buffers of an exclusive pool.
        unsafe {
            chain.pool = self.create_command_pool(&pool, None)?;
            chain.timeline = self.create_semaphore(&timeline, None)?;
            for &image in images {
                chain.acquire.push(self.create_semaphore(&binary, None)?);
                chain.done.push([vk::Semaphore::null(); 2]);
                if let Some(done) = chain.done.last_mut() {
                    for slot in done {
                        *slot = self.create_semaphore(&binary, None)?;
                    }
                }
                let alloc = vk::CommandBufferAllocateInfo::default()
                    .command_pool(chain.pool)
                    .command_buffer_count(1);
                let made = self.allocate_command_buffers(&alloc)?;
                let cmd = *made.first().ok_or(Error::Invalid)?;
                let change = |from, to, before, after| {
                    [vk::ImageMemoryBarrier::default()
                        .old_layout(from)
                        .new_layout(to)
                        .src_access_mask(before)
                        .dst_access_mask(after)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(image)
                        .subresource_range(range)]
                };
                let target = L::TRANSFER_DST_OPTIMAL;
                self.begin_command_buffer(cmd, &begin)?;
                self.cmd_pipeline_barrier(
                    cmd,
                    ACQUIRED,
                    P::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &change(L::UNDEFINED, target, A::empty(), A::TRANSFER_WRITE),
                );
                self.cmd_clear_color_image(
                    cmd,
                    image,
                    target,
                    &vk::ClearColorValue::default(),
                    &[range],
                );
                self.cmd_pipeline_barrier(
                    cmd,
                    P::TRANSFER,
                    P::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &change(target, L::PRESENT_SRC_KHR, A::TRANSFER_WRITE, A::empty()),
                );
                self.end_command_buffer(cmd)?;
                chain.fills.push((cmd, 0));
            }
        }
        Ok(())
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

/// Drivers report a window that is going away as a failed initialization of its swapchain.
fn create_error(r: vk::Result) -> Error {
    match r {
        vk::Result::ERROR_INITIALIZATION_FAILED => SurfaceFault::Lost.into(),
        r => r.into(),
    }
}

/// Whether a swapchain of `size` fits the window now.
fn fits(caps: &vk::SurfaceCapabilitiesKHR, size: [u32; 2]) -> Result<(), SurfaceFault> {
    let [width, height] = size;
    let now = caps.current_extent;
    if now.width != u32::MAX {
        return if now.width == 0 || now.height == 0 {
            Err(SurfaceFault::Occluded)
        } else if (now.width, now.height) == (width, height) {
            Ok(())
        } else {
            Err(SurfaceFault::Outdated)
        };
    }
    // The swapchain chooses the size, within bounds.
    let (least, most) = (caps.min_image_extent, caps.max_image_extent);
    let inside = width >= least.width
        && height >= least.height
        && width <= most.width
        && height <= most.height;
    if inside {
        Ok(())
    } else {
        Err(SurfaceFault::Configuration)
    }
}

/// One image more than may be queued, within what the surface allows.
fn image_count(caps: &vk::SurfaceCapabilitiesKHR, latency: u32) -> u32 {
    let most = match caps.max_image_count {
        0 => u32::MAX,
        n => n,
    };
    latency
        .saturating_add(1)
        .min(most)
        .max(caps.min_image_count)
}

fn usages(flags: vk::ImageUsageFlags) -> ImageUse {
    use vk::ImageUsageFlags as U;
    ImageUse::new(
        flags.contains(U::TRANSFER_SRC),
        flags.contains(U::TRANSFER_DST),
        flags.contains(U::SAMPLED),
        flags.contains(U::STORAGE),
        flags.contains(U::COLOR_ATTACHMENT),
    )
}

fn usage_flags(usage: ImageUse) -> vk::ImageUsageFlags {
    use vk::ImageUsageFlags as U;
    let mut flags = NEEDED;
    for (used, flag) in [
        (usage.copy_src, U::TRANSFER_SRC),
        (usage.sampled, U::SAMPLED),
        (usage.storage, U::STORAGE),
    ] {
        if used {
            flags |= flag;
        }
    }
    flags
}

/// Every swapchain image has these usages: the default view needs one a view can have, and an
/// image nobody wrote is zeroed.
const NEEDED: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

fn formats(offered: &[vk::SurfaceFormatKHR]) -> Vec<TexelFormat> {
    use TexelFormat as F;
    let known = [
        F::Bgra8UnormSrgb,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Rgba8Unorm,
        F::Rgba16Float,
    ];
    let srgb = |f: &F| matches!(f, F::Bgra8UnormSrgb | F::Rgba8UnormSrgb);
    let mut list: Vec<F> = Vec::with_capacity(known.len());
    for o in offered {
        if o.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            && let Some(f) = known.iter().find(|f| f.vk() == o.format)
            && !list.contains(f)
        {
            list.push(*f);
        }
    }
    list.sort_by_key(|f| !srgb(f));
    list
}

impl Adapter {
    #[allow(unsafe_code)]
    fn surface_caps(&self, s: &Surface) -> Result<vk::SurfaceCapabilitiesKHR, Error> {
        if !Arc::ptr_eq(&s.runtime, &self.runtime) {
            return Err(Error::ForeignOwner);
        }
        let ext = self
            .runtime
            .surface
            .as_ref()
            .ok_or(SurfaceFault::Unsupported)?;
        // SAFETY: live physical device and surface of one instance, which the runtime keeps.
        Ok(unsafe { ext.get_physical_device_surface_capabilities(self.physical, s.raw) }?)
    }

    /// What the surface offers here. Fails with [`Error::ForeignOwner`] for a surface of
    /// another [`Instance`], and with [`SurfaceFault::QueueFamily`],
    /// [`SurfaceFault::Unsupported`] when the adapter cannot present to it: one queue family
    /// does graphics, compute and presentation. [`SurfaceFault::Lost`] when the window is gone:
    /// the surface says so, or the adapter could present to it before and cannot any more.
    pub fn surface_support(&self, s: &Surface) -> Result<SurfaceSupport, Error> {
        let support = self.query_support(s);
        let mut known = s
            .presented_by
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let before = known.contains(&self.physical);
        match support {
            Ok(_) if !before => known.push(self.physical),
            Err(Error::Surface(SurfaceFault::Unsupported | SurfaceFault::QueueFamily))
                if before =>
            {
                return Err(SurfaceFault::Lost.into());
            }
            _ => {}
        }
        support
    }

    #[allow(unsafe_code)]
    fn query_support(&self, s: &Surface) -> Result<SurfaceSupport, Error> {
        if !Arc::ptr_eq(&s.runtime, &self.runtime) {
            return Err(Error::ForeignOwner);
        }
        let ext = self
            .runtime
            .surface
            .as_ref()
            .filter(|_| self.swapchain)
            .ok_or(SurfaceFault::Unsupported)?;
        let (p, raw) = (self.physical, s.raw);
        // SAFETY: as in `surface_caps`; the outputs are owned.
        unsafe {
            if !ext.get_physical_device_surface_support(p, self.family, raw)? {
                return Err(SurfaceFault::QueueFamily.into());
            }
            let caps = self.surface_caps(s)?;
            let formats = formats(&ext.get_physical_device_surface_formats(p, raw)?);
            let modes = ext.get_physical_device_surface_present_modes(p, raw)?;
            if formats.is_empty() || !caps.supported_usage_flags.contains(NEEDED) {
                return Err(SurfaceFault::Unsupported.into());
            }
            let now = caps.current_extent;
            Ok(SurfaceSupport {
                formats,
                modes: modes
                    .iter()
                    .filter_map(|m| PresentModeKind::of(*m))
                    .collect(),
                alphas: AlphaKind::ALL
                    .into_iter()
                    .filter(|a| caps.supported_composite_alpha.contains(a.raw()))
                    .collect(),
                usage: usages(caps.supported_usage_flags),
                extent: (now.width != u32::MAX).then_some([now.width, now.height]),
            })
        }
    }
}

impl Device {
    /// Unique identity of this device epoch.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// As [`Adapter::surface_support`], for the adapter of this device.
    pub fn surface_support(&self, s: &Surface) -> Result<SurfaceSupport, Error> {
        self.adapter.surface_support(s)
    }

    /// Configure the surface for this device, or again. A swapchain it already has is replaced,
    /// after a wait for the queue that used it; one of another device is taken over, with its
    /// acquired frame, whether that device is lost, dropped or working.
    ///
    /// The window may have another size than the configuration, or none: then the swapchain
    /// is created by the first acquire that finds the configured size, and until then acquiring
    /// reports [`SurfaceFault::Outdated`] or [`SurfaceFault::Occluded`].
    pub fn configure_surface(&mut self, s: &mut Surface, cfg: &SurfaceConfig) -> Result<(), Error> {
        self.run(|d| d.configure(s, cfg))
    }

    fn configure(&mut self, s: &mut Surface, cfg: &SurfaceConfig) -> Result<(), Error> {
        s.retry_parked();
        if s.parked.len() >= MAX_PARKED {
            return Err(SurfaceFault::Parked.into());
        }
        let own = s
            .configured
            .as_ref()
            .is_some_and(|c| Arc::ptr_eq(&c.core, &self.raw));
        if own && self.has_frame(s) {
            return Err(SurfaceFault::FrameAcquired.into());
        }
        self.check_config(s, cfg)?;
        // The previous swapchain is only of use for the next one on the same device.
        let old = if own {
            s.configured.take().and_then(|c| c.chain)
        } else {
            s.unconfigure();
            None
        };
        let made = self.create_chain(s, cfg, old.as_ref());
        if let Some(old) = old {
            // Views and framebuffers of the old images first; a failure leaves them to the
            // next submission that completes.
            self.release_swapped(&old.textures);
            if self.submitted > self.completed {
                let _ = self.poll(Some(self.submitted));
            }
            s.retire(self.raw.clone(), old.id);
        }
        let chain = match made {
            Ok(chain) => Some(chain),
            Err(Error::Surface(SurfaceFault::Outdated | SurfaceFault::Occluded)) => None,
            Err(e) => return Err(e),
        };
        s.configured = Some(Configured {
            core: self.raw.clone(),
            config: *cfg,
            chain,
        });
        Ok(())
    }

    fn has_frame(&self, s: &Surface) -> bool {
        s.configured
            .as_ref()
            .and_then(|c| c.chain.as_ref())
            .is_some_and(|c| {
                self.raw
                    .queue()
                    .chain(c.id)
                    .is_ok_and(|c| c.track.current.is_some())
            })
    }

    /// Everything but the size, which can change at any time.
    #[allow(unsafe_code)]
    fn check_config(&self, s: &Surface, cfg: &SurfaceConfig) -> Result<(), Error> {
        let have = self.adapter.surface_support(s)?;
        let within = |a: bool, b: bool| !a || b;
        let (want, can) = (cfg.usage, have.usage);
        let [width, height] = cfg.size;
        let side = self.adapter.props.limits.max_image_dimension2_d;
        let ok = have.formats.contains(&cfg.format)
            && have.modes.contains(&cfg.mode)
            && have.alphas.contains(&cfg.alpha)
            && within(want.copy_src, can.copy_src)
            && within(want.sampled, can.sampled)
            && within(want.storage, can.storage)
            && (1..=side).contains(&width)
            && (1..=side).contains(&height);
        if !ok {
            return Err(SurfaceFault::Configuration.into());
        }
        // SAFETY: a live adapter of this instance, core formats and usages.
        let format = unsafe {
            self.adapter
                .runtime
                .instance
                .get_physical_device_image_format_properties(
                    self.adapter.physical,
                    cfg.format.vk(),
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    usage_flags(cfg.usage),
                    vk::ImageCreateFlags::empty(),
                )
        };
        match format {
            Ok(_) => Ok(()),
            // The surface's usages do not hold for each of its formats (storage and sRGB).
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Err(SurfaceFault::Configuration.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Create a swapchain and its table entries. Vulkan retires `old` even on failure.
    #[allow(unsafe_code)]
    fn create_chain(
        &mut self,
        s: &Surface,
        cfg: &SurfaceConfig,
        old: Option<&Linked>,
    ) -> Result<Linked, Error> {
        let core = self.raw.clone();
        let loader = core.swapchain.as_ref().ok_or(SurfaceFault::Unsupported)?;
        let caps = self.adapter.surface_caps(s)?;
        fits(&caps, cfg.size)?;
        let identity = vk::SurfaceTransformFlagsKHR::IDENTITY;
        let transform = if caps.supported_transforms.contains(identity) {
            identity
        } else {
            caps.current_transform
        };
        let [width, height] = cfg.size;
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(s.raw)
            .min_image_count(image_count(&caps, cfg.latency))
            .image_format(cfg.format.vk())
            .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
            .image_extent(vk::Extent2D { width, height })
            .image_array_layers(1)
            .image_usage(usage_flags(cfg.usage))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(transform)
            .composite_alpha(cfg.alpha.raw())
            .present_mode(cfg.mode.raw())
            .clipped(true)
            .old_swapchain(old.map_or(vk::SwapchainKHR::null(), |c| c.raw));
        let id = next_id(&NEXT)?;
        // Room first, so that the chain is in the list as soon as it exists.
        let mut queue = core.queue();
        queue.chains.try_reserve(1).map_err(|_| Error::Memory(0))?;
        // SAFETY: surface and device share the instance and the caller holds the surface
        // exclusively. Its only other live swapchain is `old`, of this device. Format, usage,
        // modes and size were checked against the surface; the size can still change before
        // the call, which drivers answer with an error or an outdated swapchain.
        let raw = unsafe { loader.create_swapchain(&info, None) }.map_err(create_error)?;
        let mut chain = Chain {
            id,
            raw,
            acquire: Vec::new(),
            done: Vec::new(),
            track: Tracker::default(),
            pool: vk::CommandPool::null(),
            fills: Vec::new(),
            timeline: vk::Semaphore::null(),
            filled: 0,
            broken: false,
        };
        let filled = (|| {
            // SAFETY: the swapchain this loader just created.
            let images = unsafe { loader.get_swapchain_images(raw) }?;
            core.populate(&mut chain, &images, self.adapter.family)?;
            Ok::<_, Error>(images)
        })();
        let images = match filled {
            Ok(images) => images,
            Err(e) => {
                // SAFETY: never submitted, presented or acquired from.
                unsafe { chain.destroy(&core.raw, loader) };
                return Err(e);
            }
        };
        queue.chains.push(chain);
        let surfaces = queue.chains.len();
        drop(queue);
        let mut linked = Linked {
            id,
            raw,
            textures: Vec::with_capacity(images.len()),
        };
        let spec = TextureSpec::new(
            ImageKind::D2,
            cfg.format,
            [width, height, 1],
            1,
            1,
            ImageUse {
                attachment: true,
                ..cfg.usage
            },
        );
        let entered = (|| {
            self.dispatch.textures.gates.reserve(surfaces)?;
            for (image, raw) in images.into_iter().enumerate() {
                let entry = self.adopt_image(raw, &spec, Swapped { chain: id, image })?;
                linked.textures.push(entry);
            }
            Ok(())
        })();
        if let Err(e) = entered {
            self.release_swapped(&linked.textures);
            // Nothing used it, so only a failing driver keeps it, for the device's teardown.
            let _ = core.retire_chain(id);
            return Err(e);
        }
        Ok(linked)
    }

    /// Acquire the next image, waiting at most `timeout_ns`. Its contents are undefined until
    /// written, and read as zero.
    pub fn acquire_frame(&mut self, s: &mut Surface, timeout_ns: u64) -> Result<Frame, Error> {
        self.run(|d| d.acquire(s, timeout_ns))
    }

    #[allow(unsafe_code)]
    fn acquire(&mut self, s: &mut Surface, timeout_ns: u64) -> Result<Frame, Error> {
        let configured = s.of(self)?;
        if configured.chain.is_none() {
            let config = configured.config;
            let chain = self.create_chain(s, &config, None)?;
            s.of(self)?.chain = Some(chain);
        }
        let core = self.raw.clone();
        let loader = core.swapchain.as_ref().ok_or(SurfaceFault::Unsupported)?;
        let id = s
            .of(self)?
            .chain
            .as_ref()
            .ok_or(SurfaceFault::NotConfigured)?
            .id;
        let (raw, semaphore, busy, timeline, held) = {
            let mut queue = core.queue();
            let chain = queue.chain(id).map_err(|_| SurfaceFault::Outdated)?;
            let (at, busy) = chain.track.reserve()?;
            if chain.broken {
                return Err(SurfaceFault::Outdated.into());
            }
            let semaphore = chain.semaphore(0, Pending::Acquire(at))?;
            let held = chain.track.held.is_some();
            (chain.raw, semaphore, busy, chain.timeline, held)
        };
        let (image, suboptimal) = if held {
            // No acquire tells whether the window changed since the frame was discarded.
            let size = s.of(self)?.config.size;
            fits(&self.adapter.surface_caps(s)?, size)?;
            let image = core.queue().chain(id)?.track.reacquire();
            (image.ok_or(SurfaceFault::NoFrame)?, false)
        } else {
            match busy {
                Busy::Queue(index) if index > self.completed => {
                    self.poll(Some(index))?;
                }
                Busy::Fill(value) => core.wait_fill(timeline, value)?,
                _ => {}
            }
            // SAFETY: the swapchain and an unsignaled semaphore without pending uses (waited
            // above) of this device. `s` is borrowed exclusively, so nobody retires or
            // acquires from the swapchain meanwhile, and the queue is not involved.
            let got =
                unsafe { loader.acquire_next_image(raw, timeout_ns, semaphore, vk::Fence::null()) };
            let (image, suboptimal) = got.map_err(acquire_error)?;
            let image = usize::try_from(image).map_err(|_| Error::Invalid)?;
            core.queue().chain(id)?.track.acquired(image)?;
            (image, suboptimal)
        };
        let (texture, view) = s
            .of(self)?
            .chain
            .as_ref()
            .and_then(|c| c.textures.get(image))
            .copied()
            .ok_or(Error::Invalid)?;
        self.dispatch.textures.renew(texture);
        Ok(Frame {
            texture,
            view,
            suboptimal,
        })
    }

    /// Return the acquired frame without presenting it. The image stays with the surface and
    /// the next acquire returns it.
    pub fn discard_frame(&mut self, s: &mut Surface) -> Result<(), Error> {
        self.run(|d| {
            let id = s.of(d)?.chain.as_ref().ok_or(SurfaceFault::NoFrame)?.id;
            Ok(d.raw.queue().chain(id)?.track.discard()?)
        })
    }

    /// Present the acquired frame after every submission that used it; an image none of them
    /// wrote is shown as zero. Returns whether the swapchain still matches the window: a
    /// window that changed or went away is no error here, and the next acquire reports it.
    /// The frame ends in any case.
    #[allow(unsafe_code)]
    pub fn present_frame(&mut self, s: &mut Surface) -> Result<bool, Error> {
        self.run(|d| {
            let id = s.of(d)?.chain.as_ref().ok_or(SurfaceFault::NoFrame)?.id;
            let core = d.raw.clone();
            let loader = core.swapchain.as_ref().ok_or(SurfaceFault::Unsupported)?;
            let mut queue = core.queue();
            let raw = queue.raw;
            let chain = queue.chain(id)?;
            let current = chain.track.current.ok_or(SurfaceFault::NoFrame)?;
            if !current.used
                && let Err(e) = core.fill(raw, chain, current.image)
            {
                // The frame ends all the same; the next acquire returns its image.
                chain.track.discard()?;
                return Err(e);
            }
            let current = chain.track.current.take().ok_or(SurfaceFault::NoFrame)?;
            let waits = [chain.semaphore(current.image, current.pending)?];
            let chains = [chain.raw];
            let indices = [u32::try_from(current.image).map_err(|_| Error::Invalid)?];
            let info = vk::PresentInfoKHR::default()
                .wait_semaphores(&waits)
                .swapchains(&chains)
                .image_indices(&indices);
            // SAFETY: the queue is locked. The last submission that used the image left it in
            // the present layout and signals the semaphore, which nothing else waits for. The
            // image was acquired from this swapchain and its ownership ends here.
            match unsafe { loader.queue_present(raw, &info) } {
                Ok(suboptimal) => Ok(!suboptimal),
                // The semaphore wait and the release of the image happen all the same.
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_SURFACE_LOST_KHR) => {
                    Ok(false)
                }
                Err(e) => {
                    chain.broken = true;
                    Err(e.into())
                }
            }
        })
    }

    /// Release the table entries of swapchain images. Uses still in flight keep the views.
    fn release_swapped(&mut self, entries: &[(u64, u64)]) {
        for (texture, _) in entries {
            self.release_adopted(*texture);
        }
        self.retire_images();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semaphores_are_reused_only_when_free() -> Result<(), SurfaceFault> {
        let mut t = Tracker::new(3);
        assert_eq!(t.reserve()?, (0, Busy::Free));
        t.acquired(1)?;
        // One acquired frame at a time.
        assert_eq!(t.reserve(), Err(SurfaceFault::FrameAcquired));
        assert_eq!(t.acquired(2), Err(SurfaceFault::FrameAcquired));
        assert_eq!(t.unconsumed(), Some(0));
        // Other images of the swapchain are not usable.
        assert_eq!(t.step(0), Err(SurfaceFault::StaleFrame));
        assert_eq!(t.step(1)?, (Pending::Acquire(0), 0));
        t.stepped(0, Busy::Queue(5));
        assert_eq!(t.unconsumed(), None);
        // Several submissions of one frame alternate between two semaphores.
        assert_eq!(t.step(1)?, (Pending::Done(0), 1));
        t.stepped(1, Busy::Queue(6));
        assert_eq!(t.step(1)?, (Pending::Done(1), 0));
        t.stepped(0, Busy::Queue(7));
        // Presented: the image is not usable any more.
        t.current = None;
        assert_eq!(t.step(1), Err(SurfaceFault::StaleFrame));
        for (image, value) in [(0, 8), (2, 9)] {
            assert_eq!(t.reserve()?.1, Busy::Free);
            t.acquired(image)?;
            t.stepped(0, Busy::Fill(value));
            t.current = None;
        }
        // The first acquire semaphore waits for its first submission, not the last.
        assert_eq!(t.reserve()?, (0, Busy::Queue(5)));
        // Out of range images are rejected.
        assert_eq!(t.acquired(3), Err(SurfaceFault::FrameAcquired));
        Ok(())
    }

    #[test]
    fn discard_keeps_the_image_and_its_semaphore() -> Result<(), SurfaceFault> {
        let mut t = Tracker::new(2);
        assert_eq!(t.discard(), Err(SurfaceFault::NoFrame));
        t.acquired(1)?;
        t.discard()?;
        assert_eq!(t.unconsumed(), Some(0));
        assert_eq!(t.step(1), Err(SurfaceFault::StaleFrame));
        assert_eq!(t.reacquire(), Some(1));
        assert_eq!(t.step(1)?, (Pending::Acquire(0), 0));
        t.stepped(0, Busy::Queue(1));
        t.discard()?;
        assert_eq!(t.reacquire(), Some(1));
        // The contents are new, the order is not.
        assert_eq!(t.current.map(|c| c.used), Some(false));
        assert_eq!(t.step(1)?, (Pending::Done(0), 1));
        assert_eq!(t.reacquire(), None);
        Ok(())
    }

    #[test]
    fn driver_results_map_to_typed_faults() {
        let fault = |e: Error| match e {
            Error::Surface(f) => Some(f),
            _ => None,
        };
        use vk::Result as R;
        // Timeouts and failed initializations are surface faults at their call sites only.
        for r in [R::NOT_READY, R::TIMEOUT] {
            assert_eq!(fault(r.into()), None);
            assert_eq!(fault(acquire_error(r)), Some(SurfaceFault::Timeout));
        }
        assert_eq!(fault(R::ERROR_INITIALIZATION_FAILED.into()), None);
        assert_eq!(
            fault(create_error(R::ERROR_INITIALIZATION_FAILED)),
            Some(SurfaceFault::Lost)
        );
        for (r, f) in [
            (R::ERROR_OUT_OF_DATE_KHR, SurfaceFault::Outdated),
            (R::ERROR_SURFACE_LOST_KHR, SurfaceFault::Lost),
            (R::ERROR_NATIVE_WINDOW_IN_USE_KHR, SurfaceFault::InUse),
        ] {
            assert_eq!(fault(r.into()), Some(f));
            assert_eq!(fault(acquire_error(r)), Some(f));
            assert_eq!(fault(create_error(r)), Some(f));
        }
        // Device loss and memory exhaustion keep their device level meaning.
        assert!(matches!(acquire_error(R::ERROR_DEVICE_LOST), Error::Lost));
        assert!(matches!(
            create_error(R::ERROR_OUT_OF_DEVICE_MEMORY),
            Error::Memory(_)
        ));
    }

    #[test]
    fn sizes_and_image_counts() {
        let side = |width, height| vk::Extent2D { width, height };
        let mut caps = vk::SurfaceCapabilitiesKHR {
            current_extent: side(u32::MAX, u32::MAX),
            min_image_extent: side(1, 1),
            max_image_extent: side(100, 50),
            min_image_count: 2,
            ..Default::default()
        };
        assert_eq!(fits(&caps, [100, 50]), Ok(()));
        assert_eq!(fits(&caps, [101, 50]), Err(SurfaceFault::Configuration));
        caps.current_extent = side(64, 32);
        assert_eq!(fits(&caps, [64, 32]), Ok(()));
        assert_eq!(fits(&caps, [64, 33]), Err(SurfaceFault::Outdated));
        caps.current_extent = side(0, 0);
        assert_eq!(fits(&caps, [64, 32]), Err(SurfaceFault::Occluded));
        assert_eq!(image_count(&caps, 1), 2);
        assert_eq!(image_count(&caps, 8), 9);
        caps.max_image_count = 3;
        assert_eq!(image_count(&caps, 8), 3);
        // The smallest count wins over inconsistent bounds.
        caps.min_image_count = 5;
        assert_eq!(image_count(&caps, 1), 5);
    }

    #[test]
    fn formats_keep_the_drivers_order_behind_srgb() {
        let f = |format| vk::SurfaceFormatKHR {
            format,
            color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
        };
        let offered = [
            f(vk::Format::R8G8B8A8_UNORM),
            f(vk::Format::A2B10G10R10_UNORM_PACK32),
            f(vk::Format::B8G8R8A8_UNORM),
            f(vk::Format::R8G8B8A8_SRGB),
            vk::SurfaceFormatKHR {
                format: vk::Format::R16G16B16A16_SFLOAT,
                color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
            },
            f(vk::Format::B8G8R8A8_UNORM),
        ];
        use TexelFormat as F;
        assert_eq!(
            formats(&offered),
            [F::Rgba8UnormSrgb, F::Rgba8Unorm, F::Bgra8Unorm]
        );
    }

    fn entry() -> Result<Arc<ash::Entry>, Error> {
        Ok(crate::Loader::load()?.entry)
    }

    /// What headless use needs is there without any surface extension.
    #[test]
    #[ignore = "Vulkan hardware"]
    fn an_instance_without_surface_extensions_is_headless() -> Result<(), Error> {
        let none = (Vec::new(), Platforms::default());
        let instance = super::super::instance_with(entry()?, none)?;
        let adapter = instance.adapters()?.into_iter().next();
        let adapter = adapter.ok_or(Error::Unavailable)?;
        assert!(!adapter.swapchain);
        let mut device = adapter.open()?;
        assert!(device.raw.swapchain.is_none());
        let buffer = device.allocate(64)?;
        device.write(buffer, 0, &[7; 64])?;
        assert_eq!(device.read(buffer, 0, 64)?, [7; 64]);
        Ok(())
    }

    /// A drain that proves nothing parks the swapchain, for the next configuration or, with
    /// its device, surface and window, for good.
    #[test]
    #[ignore = "Vulkan hardware and a window"]
    fn an_inconclusive_drain_parks_the_swapchain() -> Result<(), Error> {
        use super::super::{FAILURE, Fault};
        use crate::window::{Kind, Window};
        let kind = Kind::available().into_iter().next();
        let kind = kind.ok_or(Error::Unavailable)?;
        let instance = super::super::instance(entry()?)?;
        let window = Window::open(kind, 64, 64).ok_or(Error::Unavailable)?;
        let mut surface = instance.create_surface(window.clone())?;
        let adapters = instance.adapters()?;
        let mut found = adapters.iter();
        let adapter = found.find(|a| a.surface_support(&surface).is_ok());
        let mut device = adapter.ok_or(Error::Unavailable)?.open()?;
        let support = device.surface_support(&surface)?;
        let format = support.formats.first().ok_or(Error::Unavailable)?;
        let usage = ImageUse::new(false, false, false, false, true);
        let config = SurfaceConfig::new(*format, usage, [64, 64]);
        let frame = |d: &mut Device, s: &mut Surface| {
            d.acquire_frame(s, 1_000_000_000)?;
            d.present_frame(s)
        };
        device.configure_surface(&mut surface, &config)?;
        frame(&mut device, &mut surface)?;
        FAILURE.set(Some(Fault::ChainDrain));
        surface.unconfigure();
        assert_eq!(surface.parked_swapchains(), 1);
        assert!(!surface.is_configured() && !surface.has_swapchain());
        assert!(matches!(
            device.acquire_frame(&mut surface, 0),
            Err(Error::Surface(SurfaceFault::NotConfigured))
        ));
        device.configure_surface(&mut surface, &config)?;
        assert_eq!(surface.parked_swapchains(), 0);
        // With an acquired frame: its semaphore is consumed once, however often this repeats.
        device.acquire_frame(&mut surface, 1_000_000_000)?;
        FAILURE.set(Some(Fault::ChainDrain));
        surface.unconfigure();
        assert_eq!(surface.parked_swapchains(), 1);
        device.configure_surface(&mut surface, &config)?;
        assert_eq!(surface.parked_swapchains(), 0);
        frame(&mut device, &mut surface)?;
        // The device takes its parked swapchains along.
        FAILURE.set(Some(Fault::ChainDrain));
        surface.unconfigure();
        drop(device);
        drop(surface);
        assert_eq!(Arc::strong_count(&window), 1, "nothing was leaked");
        Ok(())
    }
}
