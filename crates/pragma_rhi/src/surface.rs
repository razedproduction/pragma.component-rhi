//! Surfaces and the swapchain (DECISIONS.md #18).
//!
//! A [`Surface`] comes from a window the engine owns — anything with `raw-window-handle`'s
//! [`HasWindowHandle`] and [`HasDisplayHandle`]; this crate opens no windows — or, for tests,
//! from the null backend ([`Instance::create_null_surface`]). A device configures it
//! ([`Device::configure_surface`]), acquires one frame at a time ([`Device::acquire_frame`]),
//! whose texture is an ordinary [`Texture`] handle for the frame's commands, and presents it
//! ([`Device::present`]). A resized window makes acquiring fail with
//! [`SurfaceError::Outdated`] until the surface is configured again with the new size.

use core::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};

use crate::backend::{DeviceBackend, NullId, Obj};
#[cfg(feature = "native")]
use crate::backend::{native, native_error};
use crate::device::TextureEntry;
use crate::frame::{Garbage, MAX_FRAMES_IN_FLIGHT};
use crate::instance::AdapterInner;
use crate::{
    Adapter, Device, Extent3d, Instance, ResourceKind, RhiError, Texture, TextureDimension,
    TextureFormat, TextureInfo, TextureUsages, TextureView, TextureViewDescriptor,
};

/// How long the native provider waits for an image.
#[cfg(feature = "native")]
const NATIVE_TIMEOUT_NS: u64 = 1_000_000_000;

/// How presented frames reach the display.
///
/// ```
/// use pragma_rhi::{PresentMode, SurfaceConfiguration};
///
/// // No vsync where the surface supports it; the `Auto*` modes fall back to what it has.
/// let config = SurfaceConfiguration { present_mode: PresentMode::AutoNoVsync, ..SurfaceConfiguration::default() };
/// assert_eq!(SurfaceConfiguration::default().present_mode, PresentMode::Fifo);
/// # let _ = config;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum PresentMode {
    /// [`Self::FifoRelaxed`] where supported, otherwise [`Self::Fifo`].
    AutoVsync,
    /// [`Self::Immediate`], else [`Self::Mailbox`], else [`Self::Fifo`].
    AutoNoVsync,
    /// Wait for vertical blank; frames queue up. Supported everywhere.
    #[default]
    Fifo,
    /// As [`Self::Fifo`], but a late frame is shown at once (may tear).
    FifoRelaxed,
    /// No waiting: lowest latency, may tear.
    Immediate,
    /// Wait for vertical blank, replacing the queued frame with a newer one.
    Mailbox,
}

/// How the compositor blends a presented frame's alpha.
///
/// ```
/// use pragma_rhi::{CompositeAlphaMode, SurfaceConfiguration};
///
/// // A transparent overlay window composited with premultiplied alpha.
/// let overlay = SurfaceConfiguration { alpha_mode: CompositeAlphaMode::PreMultiplied, ..SurfaceConfiguration::default() };
/// # let _ = overlay;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum CompositeAlphaMode {
    /// The first mode the surface supports.
    #[default]
    Auto,
    /// Alpha is ignored.
    Opaque,
    /// Color is premultiplied by alpha.
    PreMultiplied,
    /// Color is not premultiplied; the compositor multiplies.
    PostMultiplied,
    /// Whatever the platform's window system sets.
    Inherit,
}

/// What a surface supports on an adapter or a device. No formats means it cannot present
/// there at all.
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError, TextureUsages};
///
/// let instance = Instance::new(&InstanceDescriptor::null());
/// let surface = instance.create_null_surface(640, 480)?;
/// // Choose an adapter that can present to the window.
/// let adapter = instance
///     .adapters()
///     .into_iter()
///     .find(|adapter| adapter.surface_capabilities(&surface).is_supported())
///     .ok_or(RhiError::DeviceLost)?;
/// let device = adapter.request_device(&DeviceDescriptor::default())?;
/// let caps = device.surface_capabilities(&surface);
/// assert!(caps.usages.contains(TextureUsages::RENDER_ATTACHMENT));
/// let format = caps.formats[0];
/// # let _ = format;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct SurfaceCapabilities {
    /// The texture formats of the swapchain, preferred first (only formats of
    /// [`TextureFormat`]).
    pub formats: Vec<TextureFormat>,
    /// The concrete present modes ([`PresentMode::Fifo`] and others, not the `Auto` ones).
    pub present_modes: Vec<PresentMode>,
    /// The alpha modes, preferred first.
    pub alpha_modes: Vec<CompositeAlphaMode>,
    /// The usages a swapchain texture may have.
    pub usages: TextureUsages,
    /// The window's size in pixels when this was asked, to configure the surface with after
    /// [`SurfaceError::Outdated`]:
    ///
    /// - `Some((0, 0))` while the window has no area, as a minimized one on Windows. Such a
    ///   size cannot be configured: skip frames until the window is back. X11 and Wayland do not
    ///   change the size of a minimized window.
    /// - `None` when nobody dictates a size. On Wayland the window takes that of the swapchain,
    ///   so the application chooses, usually what its window library says.
    ///
    /// The window may change right after: a frame loop still has to expect
    /// [`SurfaceError::Outdated`].
    pub current_size: Option<(u32, u32)>,
}

impl SurfaceCapabilities {
    /// Whether the surface can present on this adapter or device.
    #[must_use]
    pub fn is_supported(&self) -> bool {
        !self.formats.is_empty()
    }
}

/// Configures a [`Surface`] for a device ([`Device::configure_surface`]).
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError, SurfaceConfiguration, SurfaceError};
///
/// let instance = Instance::new(&InstanceDescriptor::null());
/// let mut surface = instance.create_null_surface(800, 600)?;
/// let mut device = instance.adapters().remove(0).request_device(&DeviceDescriptor::default())?;
/// let caps = device.surface_capabilities(&surface);
/// let config = SurfaceConfiguration {
///     format: caps.formats[0],
///     width: 800,
///     height: 600,
///     ..SurfaceConfiguration::default()
/// };
/// device.configure_surface(&mut surface, &config)?;
/// // `Auto` modes are resolved to what the surface supports.
/// let applied = surface.configuration().ok_or(RhiError::DeviceLost)?;
/// assert_eq!((applied.width, applied.height, applied.format), (800, 600, config.format));
/// // A zero-sized swapchain (a minimized window) cannot be configured.
/// let minimized = SurfaceConfiguration { width: 0, ..config };
/// assert!(matches!(
///     device.configure_surface(&mut surface, &minimized),
///     Err(RhiError::Surface(SurfaceError::InvalidConfiguration(_)))
/// ));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceConfiguration {
    /// The usages of the swapchain textures; within [`SurfaceCapabilities::usages`].
    pub usage: TextureUsages,
    /// The swapchain format; one of [`SurfaceCapabilities::formats`].
    pub format: TextureFormat,
    /// The width in pixels, usually the window's inner width; not zero.
    pub width: u32,
    /// The height in pixels; not zero.
    pub height: u32,
    /// How frames reach the display.
    pub present_mode: PresentMode,
    /// How the compositor blends alpha.
    pub alpha_mode: CompositeAlphaMode,
    /// How many frames the presentation engine may queue (1 to 8); 2 by default.
    pub desired_maximum_frame_latency: u32,
}

impl Default for SurfaceConfiguration {
    fn default() -> Self {
        Self {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format: TextureFormat::Bgra8UnormSrgb,
            width: 0,
            height: 0,
            present_mode: PresentMode::Fifo,
            alpha_mode: CompositeAlphaMode::Auto,
            desired_maximum_frame_latency: 2,
        }
    }
}

/// Why a surface operation failed, or what state the surface is in that the call does not
/// allow.
///
/// ```
/// use pragma_rhi::{Device, RhiError, Surface, SurfaceConfiguration, SurfaceError};
///
/// // The usual reaction to a failed acquire in a frame loop.
/// fn acquire(device: &mut Device, surface: &mut Surface, config: &SurfaceConfiguration) -> Result<bool, RhiError> {
///     match device.acquire_frame(surface) {
///         Ok(_frame) => Ok(true),
///         // The window was resized: configure again with its size, skip this frame.
///         Err(RhiError::Surface(SurfaceError::Outdated)) => {
///             // Where nobody dictates a size, `config` has the one the window library told.
///             let now = device.surface_capabilities(surface).current_size;
///             let (width, height) = now.unwrap_or((config.width, config.height));
///             if width > 0 && height > 0 {
///                 device.configure_surface(surface, &SurfaceConfiguration { width, height, ..*config })?;
///             }
///             Ok(false)
///         }
///         // Minimized or a slow compositor: skip this frame.
///         Err(RhiError::Surface(SurfaceError::Timeout | SurfaceError::Occluded)) => Ok(false),
///         Err(other) => Err(other),
///     }
/// }
/// # let _ = acquire;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
#[non_exhaustive]
pub enum SurfaceError {
    /// The window changed (usually resized): configure the surface again with its size, then
    /// retry. The native provider also reports this while the configured size is not the
    /// window's.
    #[error("the surface is outdated (the window changed); configure it again")]
    Outdated,
    /// The surface was lost: create a new one from the window and configure it. Where the
    /// window is gone too, open one first. On the native provider, as on the null backend, this
    /// also ends the configuration, and on every provider when configuring reports it.
    ///
    /// Configuring reports a destroyed window this way if this adapter, or a device of it, was
    /// asked for the surface's capabilities or configured it while the window lived. Without
    /// that a driver's answer can be the one for a surface it does not support.
    #[error("the surface was lost; create it again")]
    Lost,
    /// Acquiring the next frame timed out: skip this frame.
    #[error("acquiring the next frame timed out")]
    Timeout,
    /// The window is occluded or minimized: skip frames until it is visible again. The native
    /// provider reports a window without area this way.
    #[error("the window is occluded")]
    Occluded,
    /// The adapter or device cannot present to this surface (a null surface on a GPU device,
    /// a window surface on the null device, an instance without the needed backend or without
    /// support for the window's system).
    #[error("this adapter or device cannot present to the surface")]
    Unsupported,
    /// The surface has not been configured, or not since it was lost.
    #[error("the surface is not configured")]
    NotConfigured,
    /// The surface is configured for another device.
    #[error("the surface is configured for another device")]
    OtherDevice,
    /// A frame is acquired and not yet presented or discarded.
    #[error("a frame of the surface is acquired and not yet presented")]
    FrameAcquired,
    /// No frame is acquired.
    #[error("no frame of the surface is acquired")]
    NoFrame,
    /// The texture is a swapchain texture: it goes away with [`Device::present`] or
    /// [`Device::discard_frame`], not with `destroy_texture`.
    #[error("the texture belongs to a surface; present or discard its frame instead")]
    SurfaceTexture,
    /// The configuration does not fit the surface's capabilities or the device's limits.
    #[error("invalid surface configuration: {0}")]
    InvalidConfiguration(&'static str),
}

/// An acquired frame: render into [`Self::view`] (or copy into [`Self::texture`]), submit, then
/// [`Device::present`].
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError, SurfaceConfiguration};
///
/// let instance = Instance::new(&InstanceDescriptor::null());
/// let mut surface = instance.create_null_surface(4, 4)?;
/// let mut device = instance.adapters().remove(0).request_device(&DeviceDescriptor::default())?;
/// let config = SurfaceConfiguration { width: 4, height: 4, ..SurfaceConfiguration::default() };
/// device.configure_surface(&mut surface, &config)?;
/// let frame = device.acquire_frame(&mut surface)?;
/// assert_eq!(device.texture_info(frame.texture)?.size.width, 4);
/// assert!(!frame.suboptimal);
/// // A frame that is not presented has to be discarded before the next acquire.
/// device.discard_frame(&mut surface)?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct SurfaceFrame {
    /// The swapchain texture, valid until the frame is presented or discarded.
    pub texture: Texture,
    /// A default view of [`Self::texture`], destroyed with the frame.
    pub view: TextureView,
    /// The swapchain no longer matches the window exactly; it still works, but configuring
    /// the surface again is recommended.
    pub suboptimal: bool,
}

/// The null backend's stand-in for a window.
#[derive(Debug)]
pub(crate) struct NullSurface {
    width: u32,
    height: u32,
    lost: bool,
    /// The window is gone, so no configuration brings the surface back.
    gone: bool,
    presented: Option<Vec<u8>>,
}

pub(crate) enum SurfaceBackend {
    #[cfg(feature = "native")]
    Native(Box<pragma_rhi_vk::Surface>),
    Null(NullSurface),
}

/// The backend part of an acquired frame.
pub(crate) enum Acquired {
    /// The surface keeps it.
    #[cfg(feature = "native")]
    Native,
    Null(NullId),
}

#[derive(Debug, Clone, Copy)]
struct Configured {
    device: u32,
    config: SurfaceConfiguration,
}

struct Frame {
    device: u32,
    texture: Texture,
    view: TextureView,
    bytes: u64,
    acquired: Acquired,
}

/// Which frame of a surface is acquired, as a number that no other frame of the surface has;
/// 0 for none. The device that acquired it holds a copy and so learns when the surface was
/// dropped or went to another device (DECISIONS.md #113). A steady frame allocates nothing for it.
#[derive(Debug, Default)]
struct Current {
    live: Arc<AtomicU64>,
    last: u64,
}

impl Current {
    fn begin(&mut self) -> (Arc<AtomicU64>, u64) {
        self.last = self.last.wrapping_add(1).max(1);
        self.live.store(self.last, Ordering::Release);
        (Arc::clone(&self.live), self.last)
    }

    fn end(&self) {
        self.live.store(0, Ordering::Release);
    }
}

impl Drop for Current {
    fn drop(&mut self) {
        self.end();
    }
}

/// A frame in the tables of the device that acquired it.
#[derive(Debug)]
pub(crate) struct AcquiredFrame {
    live: Arc<AtomicU64>,
    number: u64,
    texture: Texture,
    view: TextureView,
}

impl AcquiredFrame {
    fn lost(&self) -> bool {
        self.live.load(Ordering::Acquire) != self.number
    }
}

/// A presentable surface: a window's swapchain, or a null surface for headless tests.
///
/// ```
/// use pragma_rhi::{
///     Color, CommandEncoder, DeviceDescriptor, Instance, InstanceDescriptor,
///     RenderPassColorAttachment, RenderPassDescriptor, RhiError, SurfaceConfiguration,
///     SurfaceError, TextureFormat, TextureUsages,
/// };
///
/// let instance = Instance::new(&InstanceDescriptor::null());
/// let mut surface = instance.create_null_surface(4, 2)?;
/// let adapter = instance.adapters().remove(0);
/// let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let mut config = SurfaceConfiguration {
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::RENDER_ATTACHMENT,
///     width: 4,
///     height: 2,
///     ..SurfaceConfiguration::default()
/// };
/// device.configure_surface(&mut surface, &config)?;
///
/// let frame = device.acquire_frame(&mut surface)?;
/// let mut encoder = CommandEncoder::new(Some("clear"));
/// encoder.begin_render_pass(&RenderPassDescriptor {
///     color_attachments: &[Some(RenderPassColorAttachment::clear(frame.view, Color::WHITE))],
///     ..RenderPassDescriptor::default()
/// });
/// device.submit([encoder.finish()])?;
/// device.present(&mut surface)?;
/// assert_eq!(surface.null_presented(), Some(&[255u8; 4 * 2 * 4][..]));
///
/// // The window is resized: acquiring fails until the surface is configured again.
/// surface.set_null_size(8, 8)?;
/// assert!(matches!(device.acquire_frame(&mut surface), Err(RhiError::Surface(SurfaceError::Outdated))));
/// (config.width, config.height) = (8, 8);
/// device.configure_surface(&mut surface, &config)?;
/// device.acquire_frame(&mut surface)?;
/// device.discard_frame(&mut surface)?;
/// # Ok::<(), RhiError>(())
/// ```
pub struct Surface {
    inner: SurfaceBackend,
    configured: Option<Configured>,
    frame: Option<Frame>,
    current: Current,
    presents: u64,
}

impl fmt::Debug for Surface {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let backend = match &self.inner {
            #[cfg(feature = "native")]
            SurfaceBackend::Native(_) => "native",
            SurfaceBackend::Null(_) => "null",
        };
        f.debug_struct("Surface")
            .field("backend", &backend)
            .field("configuration", &self.configuration())
            .field("frame", &self.frame.as_ref().map(|frame| frame.texture))
            .field("presents", &self.presents)
            .finish()
    }
}

impl Surface {
    fn new(inner: SurfaceBackend) -> Self {
        Self {
            inner,
            configured: None,
            frame: None,
            current: Current::default(),
            presents: 0,
        }
    }

    /// Lets go of a frame that this surface no longer shows.
    fn forget_frame(&mut self) {
        self.frame = None;
        self.current.end();
    }

    /// The configuration in effect, if any (with `Auto` modes resolved).
    #[must_use]
    pub fn configuration(&self) -> Option<SurfaceConfiguration> {
        self.configured.map(|configured| configured.config)
    }

    /// Whether a frame is acquired and not yet presented or discarded.
    #[must_use]
    pub const fn has_frame(&self) -> bool {
        self.frame.is_some()
    }

    /// How many frames have been presented.
    #[must_use]
    pub const fn presents(&self) -> u64 {
        self.presents
    }

    /// Whether this is a null surface.
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self.inner, SurfaceBackend::Null(_))
    }

    fn null_mut(&mut self) -> Result<&mut NullSurface, RhiError> {
        match &mut self.inner {
            SurfaceBackend::Null(surface) => Ok(surface),
            #[cfg(feature = "native")]
            _ => Err(SurfaceError::Unsupported.into()),
        }
    }

    /// Resizes a null surface's "window": acquiring a frame of a configuration of another size
    /// fails with [`SurfaceError::Outdated`], as it does after a real window is resized.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Unsupported`] on a window surface.
    pub fn set_null_size(&mut self, width: u32, height: u32) -> Result<(), RhiError> {
        let surface = self.null_mut()?;
        (surface.width, surface.height) = (width, height);
        Ok(())
    }

    /// Loses a null surface on purpose, as a window system can: the next acquire fails with
    /// [`SurfaceError::Lost`] and drops the configuration, so the surface must be configured
    /// again.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Unsupported`] on a window surface.
    pub fn simulate_surface_loss(&mut self) -> Result<(), RhiError> {
        self.null_mut()?.lost = true;
        Ok(())
    }

    /// Destroys a null surface's "window": from now on [`Device::acquire_frame`] and
    /// [`Device::configure_surface`] fail with [`SurfaceError::Lost`] and drop the
    /// configuration, as they do for a window that was closed. Only a new surface helps.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Unsupported`] on a window surface.
    pub fn simulate_window_loss(&mut self) -> Result<(), RhiError> {
        let surface = self.null_mut()?;
        (surface.lost, surface.gone) = (true, true);
        Ok(())
    }

    /// The texels of the frame a null surface presented last, row after row with no padding;
    /// `None` on a window surface or before the first present.
    #[must_use]
    pub fn null_presented(&self) -> Option<&[u8]> {
        match &self.inner {
            SurfaceBackend::Null(surface) => surface.presented.as_deref(),
            #[cfg(feature = "native")]
            _ => None,
        }
    }
}

const fn null_capabilities() -> (
    [TextureFormat; 4],
    [PresentMode; 4],
    [CompositeAlphaMode; 1],
    TextureUsages,
) {
    (
        [
            TextureFormat::Bgra8UnormSrgb,
            TextureFormat::Bgra8Unorm,
            TextureFormat::Rgba8UnormSrgb,
            TextureFormat::Rgba8Unorm,
        ],
        [
            PresentMode::Fifo,
            PresentMode::FifoRelaxed,
            PresentMode::Immediate,
            PresentMode::Mailbox,
        ],
        [CompositeAlphaMode::Opaque],
        TextureUsages::RENDER_ATTACHMENT
            .union(TextureUsages::COPY_SRC)
            .union(TextureUsages::COPY_DST)
            .union(TextureUsages::TEXTURE_BINDING),
    )
}

fn null_surface_capabilities(surface: &NullSurface) -> SurfaceCapabilities {
    let (formats, present_modes, alpha_modes, usages) = null_capabilities();
    SurfaceCapabilities {
        formats: formats.to_vec(),
        present_modes: present_modes.to_vec(),
        alpha_modes: alpha_modes.to_vec(),
        usages,
        current_size: Some((surface.width, surface.height)),
    }
}

const fn invalid(reason: &'static str) -> RhiError {
    RhiError::Surface(SurfaceError::InvalidConfiguration(reason))
}

/// Checks a configuration against the capabilities and the limits and resolves its `Auto`
/// modes.
fn validate(
    config: &SurfaceConfiguration,
    caps: &SurfaceCapabilities,
    max_side: u32,
) -> Result<SurfaceConfiguration, RhiError> {
    if config.width == 0 || config.height == 0 {
        return Err(invalid("the width and the height must not be zero"));
    }
    for side in [config.width, config.height] {
        if side > max_side {
            return Err(RhiError::limit(
                "max_texture_dimension_2d",
                u64::from(side),
                u64::from(max_side),
            ));
        }
    }
    if !caps.formats.contains(&config.format) {
        return Err(invalid("the surface does not support the format"));
    }
    if config.usage.is_empty() || !caps.usages.contains(config.usage) {
        return Err(invalid(
            "the usage is empty or outside the surface's supported usages",
        ));
    }
    if !(1..=MAX_FRAMES_IN_FLIGHT).contains(&config.desired_maximum_frame_latency) {
        return Err(invalid(
            "desired_maximum_frame_latency must be between 1 and 8",
        ));
    }
    let supports = |mode: PresentMode| caps.present_modes.contains(&mode);
    let present_mode = match config.present_mode {
        PresentMode::AutoVsync => [PresentMode::FifoRelaxed, PresentMode::Fifo]
            .into_iter()
            .find(|mode| supports(*mode)),
        PresentMode::AutoNoVsync => [
            PresentMode::Immediate,
            PresentMode::Mailbox,
            PresentMode::Fifo,
        ]
        .into_iter()
        .find(|mode| supports(*mode)),
        mode => supports(mode).then_some(mode),
    }
    .ok_or(invalid("the surface does not support the present mode"))?;
    let alpha_mode = match config.alpha_mode {
        CompositeAlphaMode::Auto => caps.alpha_modes.first().copied(),
        mode => caps.alpha_modes.contains(&mode).then_some(mode),
    }
    .ok_or(invalid("the surface does not support the alpha mode"))?;
    Ok(SurfaceConfiguration {
        present_mode,
        alpha_mode,
        ..*config
    })
}

impl Instance {
    /// Creates a surface for a window the engine owns (winit, SDL, a native window): anything
    /// with a window and a display handle. The surface keeps `window` alive.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Unsupported`] when the instance has no Vulkan;
    /// [`RhiError::Backend`] when the window system refuses.
    pub fn create_surface<W>(&self, window: W) -> Result<Surface, RhiError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        #[cfg(feature = "native")]
        if let Some(instance) = self.native_instance() {
            use pragma_rhi_vk::Error;
            let surface =
                instance
                    .and_then(|i| i.create_surface(window))
                    .map_err(|err| match err {
                        // No driver: there is no adapter a surface could be for.
                        Error::Unavailable => SurfaceError::Unsupported.into(),
                        err => crate::backend::native_error(err),
                    })?;
            return Ok(Surface::new(SurfaceBackend::Native(Box::new(surface))));
        }
        let _ = window;
        Err(SurfaceError::Unsupported.into())
    }

    /// Creates a surface of the null backend, with a "window" of `width` × `height` pixels:
    /// configure, acquire and present work as on a window, and the presented texels can be
    /// read back ([`Surface::null_presented`]).
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Unsupported`] when the instance has no null backend.
    ///
    /// ```
    /// use pragma_rhi::{Instance, InstanceDescriptor};
    ///
    /// // Headless presentation for tests and CI: no window, no GPU.
    /// let instance = Instance::new(&InstanceDescriptor::null());
    /// let surface = instance.create_null_surface(1920, 1080).expect("the null backend is enabled");
    /// assert!(surface.is_null() && surface.configuration().is_none());
    /// ```
    pub fn create_null_surface(&self, width: u32, height: u32) -> Result<Surface, RhiError> {
        if self.null.is_none() {
            return Err(SurfaceError::Unsupported.into());
        }
        Ok(Surface::new(SurfaceBackend::Null(NullSurface {
            width,
            height,
            lost: false,
            gone: false,
            presented: None,
        })))
    }
}

impl Adapter {
    /// What `surface` supports on this adapter; no formats when the adapter cannot present
    /// to it or its window was destroyed. Pick an adapter for a window with this.
    #[must_use]
    pub fn surface_capabilities(&self, surface: &Surface) -> SurfaceCapabilities {
        match (&self.inner, &surface.inner) {
            #[cfg(feature = "native")]
            (AdapterInner::Native(adapter), SurfaceBackend::Native(surface)) => adapter
                .surface_support(surface)
                .map(|s| native::surface_capabilities(&s))
                .unwrap_or_default(),
            (AdapterInner::Null(_), SurfaceBackend::Null(surface)) => {
                null_surface_capabilities(surface)
            }
            #[cfg(feature = "native")]
            _ => SurfaceCapabilities::default(),
        }
    }
}

impl Device {
    /// What `surface` supports on this device; see [`Adapter::surface_capabilities`].
    #[must_use]
    pub fn surface_capabilities(&self, surface: &Surface) -> SurfaceCapabilities {
        self.offered(surface).unwrap_or_default()
    }

    /// The capabilities, or why there are none; no error where the backends do not match.
    fn offered(&self, surface: &Surface) -> Result<SurfaceCapabilities, RhiError> {
        Ok(match (&self.backend, &surface.inner) {
            #[cfg(feature = "native")]
            (DeviceBackend::Native(device), SurfaceBackend::Native(surface)) => {
                match device.surface_support(surface) {
                    Ok(support) => native::surface_capabilities(&support),
                    // A surface of another instance.
                    Err(pragma_rhi_vk::Error::ForeignOwner) => SurfaceCapabilities::default(),
                    Err(err) => return Err(native_error(err)),
                }
            }
            (DeviceBackend::Null(_), SurfaceBackend::Null(surface)) => {
                if surface.gone {
                    return Err(SurfaceError::Lost.into());
                }
                null_surface_capabilities(surface)
            }
            #[cfg(feature = "native")]
            _ => SurfaceCapabilities::default(),
        })
    }

    /// Configures (or reconfigures, after a resize) `surface` for this device. A frame acquired
    /// on another device is dropped unpresented once this device has the surface; after an
    /// error that leaves the surface to the other device, its frame is still there.
    ///
    /// # Errors
    ///
    /// [`SurfaceError::FrameAcquired`] while a frame of this device is acquired;
    /// [`SurfaceError::Unsupported`]; [`SurfaceError::Lost`] when the window was destroyed,
    /// which also ends the configuration; [`SurfaceError::InvalidConfiguration`] or
    /// [`RhiError::LimitExceeded`] for a configuration the surface or the device does not
    /// support; [`RhiError::DeviceLost`]; [`RhiError::Backend`].
    pub fn configure_surface(
        &mut self,
        surface: &mut Surface,
        config: &SurfaceConfiguration,
    ) -> Result<(), RhiError> {
        self.alive()?;
        if matches!(&surface.frame, Some(frame) if frame.device == self.id) {
            return Err(SurfaceError::FrameAcquired.into());
        }
        let caps = match self.offered(surface) {
            Ok(caps) => caps,
            Err(err) => {
                if err == RhiError::Surface(SurfaceError::Lost) {
                    surface.configured = None;
                }
                return Err(err);
            }
        };
        if !caps.is_supported() {
            return Err(SurfaceError::Unsupported.into());
        }
        let config = validate(config, &caps, self.limits.max_texture_dimension_2d)?;
        match (&mut self.backend, &mut surface.inner) {
            #[cfg(feature = "native")]
            (DeviceBackend::Native(device), SurfaceBackend::Native(inner)) => {
                let configured = device.configure_surface(inner, &native::surface_config(&config));
                if let Err(err) = configured {
                    if !inner.is_configured() {
                        // The swapchain of the other device is gone, and its frame with it.
                        surface.configured = None;
                        surface.forget_frame();
                    }
                    return Err(native_error(err));
                }
            }
            (DeviceBackend::Null(_), SurfaceBackend::Null(inner)) => inner.lost = false,
            #[cfg(feature = "native")]
            _ => return Err(SurfaceError::Unsupported.into()),
        }
        surface.forget_frame();
        surface.configured = Some(Configured {
            device: self.id,
            config,
        });
        Ok(())
    }

    /// Acquires the surface's next frame. Its texture is a [`Texture`] of this device with the
    /// configured format and usages, for the frame's commands; present it with
    /// [`Self::present`] (or drop it with [`Self::discard_frame`]).
    ///
    /// # Errors
    ///
    /// [`SurfaceError::Outdated`] after the window changed — configure again and retry;
    /// [`SurfaceError::Lost`]; [`SurfaceError::Timeout`] / [`SurfaceError::Occluded`] — skip
    /// the frame; [`SurfaceError::NotConfigured`], [`SurfaceError::OtherDevice`],
    /// [`SurfaceError::FrameAcquired`]; [`RhiError::OutOfMemory`]; [`RhiError::DeviceLost`];
    /// [`RhiError::Backend`].
    pub fn acquire_frame(&mut self, surface: &mut Surface) -> Result<SurfaceFrame, RhiError> {
        self.alive()?;
        let configured = surface.configured.ok_or(SurfaceError::NotConfigured)?;
        if configured.device != self.id {
            return Err(SurfaceError::OtherDevice.into());
        }
        if surface.frame.is_some() {
            return Err(SurfaceError::FrameAcquired.into());
        }
        self.sweep_frames()?;
        self.acquired
            .try_reserve(1)
            .map_err(|_| RhiError::out_of_memory(32))?;
        let config = configured.config;
        let info = TextureInfo {
            size: Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: config.format,
            usage: config.usage,
        };
        let bytes = u64::from(config.width)
            .saturating_mul(u64::from(config.height))
            .saturating_mul(u64::from(config.format.block_size()));
        self.textures.reserve()?;
        self.views.reserve()?;
        let (obj, acquired, suboptimal) = match (&mut self.backend, &mut surface.inner) {
            #[cfg(feature = "native")]
            (DeviceBackend::Native(device), SurfaceBackend::Native(inner)) => {
                let frame = match device.acquire_frame(inner, NATIVE_TIMEOUT_NS) {
                    Ok(frame) => frame,
                    Err(err) => {
                        let err = native_error(err);
                        if err == RhiError::Surface(SurfaceError::Lost) {
                            surface.configured = None;
                        }
                        return Err(err);
                    }
                };
                (
                    Obj::Native(frame.texture),
                    Acquired::Native,
                    frame.suboptimal,
                )
            }
            (DeviceBackend::Null(device), SurfaceBackend::Null(inner)) => {
                if inner.lost {
                    surface.configured = None;
                    return Err(SurfaceError::Lost.into());
                }
                if (inner.width, inner.height) != (config.width, config.height) {
                    return Err(SurfaceError::Outdated.into());
                }
                let id = device.allocate(bytes)?;
                (Obj::Null(id), Acquired::Null(id), false)
            }
            #[cfg(feature = "native")]
            _ => return Err(SurfaceError::Unsupported.into()),
        };
        let texture = self.textures.insert(TextureEntry {
            info,
            bytes,
            views: 0,
            surface: true,
            obj,
        })?;
        let view = match self.create_texture_view(
            texture,
            &TextureViewDescriptor {
                label: Some("pragma_rhi surface"),
                ..TextureViewDescriptor::default()
            },
        ) {
            Ok(view) => view,
            Err(err) => {
                #[cfg(feature = "native")]
                if let (DeviceBackend::Native(device), SurfaceBackend::Native(inner)) =
                    (&mut self.backend, &mut surface.inner)
                {
                    // Kept for the next acquire. This only fails on a lost device.
                    let _ = device.discard_frame(inner);
                }
                if let Ok(entry) = self.textures.remove(texture) {
                    self.release_swapchain_texture(entry.obj, bytes, acquired);
                }
                return Err(err);
            }
        };
        let (live, number) = surface.current.begin();
        self.acquired.push(AcquiredFrame {
            live,
            number,
            texture,
            view,
        });
        surface.frame = Some(Frame {
            device: self.id,
            texture,
            view,
            bytes,
            acquired,
        });
        Ok(SurfaceFrame {
            texture,
            view,
            suboptimal,
        })
    }

    /// Presents the acquired frame: its texture and view go stale. Submit the frame's
    /// commands first; they are not waited for. Uploads into the frame that wait for a
    /// submission are submitted here first ([`Self::flush_uploads`]).
    ///
    /// # Errors
    ///
    /// [`SurfaceError::NoFrame`], [`SurfaceError::OtherDevice`];
    /// [`RhiError::ResourceInUse`] while the frame's texture has views other than
    /// [`SurfaceFrame::view`] or that view is in a bind group; the errors of
    /// [`Self::flush_uploads`]. After these the frame is still acquired. [`RhiError::DeviceLost`];
    /// [`RhiError::Backend`].
    ///
    /// ```
    /// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError, SurfaceConfiguration};
    ///
    /// let instance = Instance::new(&InstanceDescriptor::null());
    /// let mut surface = instance.create_null_surface(2, 2)?;
    /// let mut device = instance.adapters().remove(0).request_device(&DeviceDescriptor::default())?;
    /// device.configure_surface(&mut surface, &SurfaceConfiguration { width: 2, height: 2, ..SurfaceConfiguration::default() })?;
    /// for _ in 0..3 {
    ///     let frame = device.acquire_frame(&mut surface)?;
    ///     // ... record and submit commands drawing into `frame.view` ...
    ///     device.present(&mut surface)?;
    ///     // The frame's texture went stale with the present.
    ///     assert!(device.texture_info(frame.texture).is_err());
    /// }
    /// assert_eq!(surface.presents(), 3);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn present(&mut self, surface: &mut Surface) -> Result<(), RhiError> {
        self.end_surface_frame(surface, true)
    }

    /// Releases the acquired frame without presenting it (an error path, a skipped frame).
    ///
    /// # Errors
    ///
    /// As [`Self::present`].
    pub fn discard_frame(&mut self, surface: &mut Surface) -> Result<(), RhiError> {
        self.end_surface_frame(surface, false)
    }

    fn end_surface_frame(&mut self, surface: &mut Surface, present: bool) -> Result<(), RhiError> {
        self.alive()?;
        let frame = surface.frame.as_ref().ok_or(SurfaceError::NoFrame)?;
        if frame.device != self.id {
            return Err(SurfaceError::OtherDevice.into());
        }
        let (texture, view) = (frame.texture, frame.view);
        self.check_frame_unused(texture, view)?;
        if self.belt.fills_frame() {
            self.flush_uploads()?;
        }
        let entry = self.take_frame(texture, view)?;
        let Some(frame) = surface.frame.take() else {
            return Err(SurfaceError::NoFrame.into());
        };
        surface.current.end();
        self.acquired.retain(|frame| frame.texture != texture);
        if present {
            #[cfg_attr(not(feature = "native"), allow(irrefutable_let_patterns))]
            if let (Acquired::Null(id), DeviceBackend::Null(device), SurfaceBackend::Null(inner)) =
                (&frame.acquired, &self.backend, &mut surface.inner)
            {
                inner.presented = Some(device.read(*id, 0, frame.bytes)?);
            }
            surface.presents = surface.presents.saturating_add(1);
        }
        match frame.acquired {
            #[cfg(feature = "native")]
            Acquired::Native => {
                if let (DeviceBackend::Native(device), SurfaceBackend::Native(inner)) =
                    (&mut self.backend, &mut surface.inner)
                {
                    // A window that changed or went away is reported by the next acquire.
                    if present {
                        device.present_frame(inner).map(|_| ())
                    } else {
                        device.discard_frame(inner)
                    }
                    .map_err(native_error)?;
                }
            }
            Acquired::Null(_) => {}
        }
        self.bury(Garbage::SurfaceTexture(entry.obj, frame.bytes))
    }

    /// Whether nothing but the frame's own view, if the program left it, uses its texture.
    fn check_frame_unused(&self, texture: Texture, view: TextureView) -> Result<(), RhiError> {
        let own = self.views.get(view).is_ok();
        let others = self
            .textures
            .get(texture)?
            .views
            .saturating_sub(u32::from(own));
        if others > 0 {
            return Err(RhiError::ResourceInUse {
                resource: ResourceKind::Texture,
                dependents: others,
            });
        }
        if own {
            self.check_view_unused(view)?;
        }
        Ok(())
    }

    /// Takes an unused frame out of the tables.
    fn take_frame(
        &mut self,
        texture: Texture,
        view: TextureView,
    ) -> Result<TextureEntry, RhiError> {
        if self.views.get(view).is_ok() {
            self.destroy_texture_view(view)?;
        }
        self.textures.remove(texture)
    }

    /// Frees the frames whose surface was dropped or went to another device. The uploads that
    /// wait for such a frame go at once, because no submission could run them; the texture goes
    /// with the last view or bind group of the program that uses it.
    #[inline]
    pub(crate) fn sweep_frames(&mut self) -> Result<(), RhiError> {
        if self.acquired.iter().any(AcquiredFrame::lost) {
            self.free_lost_frames()?;
        }
        Ok(())
    }

    #[cold]
    fn free_lost_frames(&mut self) -> Result<(), RhiError> {
        let mut at = 0_usize;
        while let Some(frame) = self.acquired.get(at) {
            let (texture, view) = (frame.texture, frame.view);
            if !frame.lost() {
                at = at.saturating_add(1);
                continue;
            }
            self.belt.forget_texture(texture);
            if self.check_frame_unused(texture, view).is_err() {
                at = at.saturating_add(1);
                continue;
            }
            self.acquired.swap_remove(at);
            let entry = self.take_frame(texture, view)?;
            self.bury(Garbage::SurfaceTexture(entry.obj, entry.bytes))?;
        }
        Ok(())
    }

    /// Gives a swapchain texture that never made it into a frame back.
    fn release_swapchain_texture(
        &mut self,
        obj: crate::backend::TextureObj,
        bytes: u64,
        acquired: Acquired,
    ) {
        let _ = acquired;
        self.backend.release_surface_texture(obj, bytes);
    }
}
