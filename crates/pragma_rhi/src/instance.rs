//! The instance, adapter enumeration and device creation.

#[cfg(feature = "wgpu")]
use crate::backend::{GpuDevice, map_backend};
use bitflags::bitflags;

use crate::backend::{DeviceBackend, NullDevice};
use crate::{Device, DeviceDescriptor, Limits, RhiError};

bitflags! {
    /// The backends an [`Instance`] enumerates adapters of.
    ///
    /// ```
    /// use pragma_rhi::{Backends, Instance, InstanceDescriptor};
    ///
    /// // The GPU backends only, without the null adapter.
    /// let gpus = Instance::new(&InstanceDescriptor {
    ///     backends: Backends::VULKAN | Backends::DX12,
    ///     ..InstanceDescriptor::default()
    /// });
    /// # let _ = gpus;
    /// assert!(Backends::all().contains(Backends::NULL));
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Backends: u8 {
        /// Vulkan (Windows, Linux).
        const VULKAN = 1 << 0;
        /// Direct3D 12 (Windows).
        const DX12 = 1 << 1;
        /// The headless null backend (everywhere).
        const NULL = 1 << 2;
    }
}

impl Default for Backends {
    fn default() -> Self {
        Self::all()
    }
}

/// The backend of an adapter or a device.
///
/// ```
/// use pragma_rhi::{Backend, Instance, InstanceDescriptor};
///
/// let instance = Instance::new(&InstanceDescriptor::default());
/// // Prefer a GPU and fall back to the null adapter, which always exists when enabled.
/// let adapter = instance
///     .adapters()
///     .into_iter()
///     .min_by_key(|adapter| adapter.info().backend == Backend::Null);
/// assert!(adapter.is_some());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// Vulkan, through wgpu or directly: see [`Instance::provider`].
    Vulkan,
    /// Direct3D 12, through wgpu.
    Dx12,
    /// The headless null backend.
    Null,
}

/// The kind of an adapter's device.
///
/// ```
/// use pragma_rhi::{DeviceType, Instance, InstanceDescriptor};
///
/// // Rank discrete GPUs first, software adapters last.
/// let rank = |ty: DeviceType| match ty {
///     DeviceType::DiscreteGpu => 0,
///     DeviceType::IntegratedGpu => 1,
///     DeviceType::Cpu => 3,
///     _ => 2,
/// };
/// let mut adapters = Instance::new(&InstanceDescriptor::default()).adapters();
/// adapters.sort_by_key(|adapter| rank(adapter.info().device_type));
/// # let _ = adapters;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceType {
    /// Unknown.
    Other,
    /// A GPU sharing memory with the CPU.
    IntegratedGpu,
    /// A GPU with its own memory.
    DiscreteGpu,
    /// A GPU of a virtual machine.
    VirtualGpu,
    /// A software rasterizer (WARP, lavapipe) or the null backend.
    Cpu,
}

/// What an adapter is.
///
/// ```
/// use pragma_rhi::{Backend, DeviceType, Instance, InstanceDescriptor};
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let info = adapter.info();
/// assert_eq!((info.backend, info.device_type), (Backend::Null, DeviceType::Cpu));
/// println!("{} ({:04x}:{:04x})", info.name, info.vendor, info.device);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct AdapterInfo {
    /// The adapter's name, as the driver reports it.
    pub name: String,
    /// The PCI vendor id (0 when unknown).
    pub vendor: u32,
    /// The PCI device id (0 when unknown).
    pub device: u32,
    /// The kind of device.
    pub device_type: DeviceType,
    /// The backend.
    pub backend: Backend,
}

/// The configuration of the null adapter.
///
/// ```
/// use pragma_rhi::{BufferDescriptor, BufferUsages, DeviceDescriptor, Instance, InstanceDescriptor, NullConfig, RhiError};
///
/// // A null adapter with 1 KiB of device memory, to test out-of-memory handling.
/// let instance = Instance::new(&InstanceDescriptor {
///     null: NullConfig { memory_budget: 1024, ..NullConfig::default() },
///     ..InstanceDescriptor::null()
/// });
/// let mut device = instance.adapters().remove(0).request_device(&DeviceDescriptor::default())?;
/// let big = BufferDescriptor { label: None, size: 2048, usage: BufferUsages::STORAGE };
/// assert!(matches!(device.create_buffer(&big), Err(RhiError::OutOfMemory { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NullConfig {
    /// The limits the null adapter reports.
    pub limits: Limits,
    /// The device memory, in bytes, a null device may allocate before it reports
    /// [`RhiError::OutOfMemory`].
    pub memory_budget: u64,
    /// How many submissions a null device keeps "in flight" when polled without waiting:
    /// commands run at once, but a submission is reported complete only `latency` submissions
    /// later (or when waited for), so frame pacing and deferred destruction can be tested.
    /// 0 (the default) completes every submission at once.
    pub latency: u32,
}

impl Default for NullConfig {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            memory_budget: 1 << 30,
            latency: 0,
        }
    }
}

/// Describes an [`Instance`].
///
/// ```
/// use pragma_rhi::{Backend, Instance, InstanceDescriptor};
///
/// let adapters = Instance::new(&InstanceDescriptor::null()).adapters();
/// assert!(adapters.iter().all(|adapter| adapter.info().backend == Backend::Null));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct InstanceDescriptor {
    /// The backends to enumerate; all by default.
    pub backends: Backends,
    /// The null adapter's configuration, if [`Backends::NULL`] is enabled.
    pub null: NullConfig,
}

impl InstanceDescriptor {
    /// Only the null backend: no GPU is touched (tests, CI, servers).
    #[must_use]
    pub fn null() -> Self {
        Self {
            backends: Backends::NULL,
            null: NullConfig::default(),
        }
    }
}

/// Implementation selected for hardware enumeration, or Null alone.
/// ```
/// use pragma_rhi::{Instance, InstanceDescriptor, Provider};
/// assert_eq!(Instance::new(&InstanceDescriptor::null()).provider(), Provider::Null);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Provider {
    /// Only the deterministic headless implementation.
    Null,
    /// The 1.x Vulkan and DX12 reference implementation.
    Wgpu,
    /// Direct Vulkan.
    Native,
}

/// A provider selection or enumeration failure.
/// ```
/// use pragma_rhi::{Instance, InstanceDescriptor, Provider, ProviderError};
/// assert!(matches!(Instance::try_new(&InstanceDescriptor::null(), Provider::Native),
///     Err(ProviderError::Disabled(Provider::Native))));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProviderError {
    /// No appropriate backend enabled by the descriptor.
    #[error("{0:?} disabled by backend mask")]
    Disabled(Provider),
    /// Missing Cargo feature.
    #[error("{0:?} provider not compiled")]
    NotCompiled(Provider),
    /// The native loader could not be opened.
    #[error("Vulkan loader unavailable: {0}")]
    Loader(String),
    /// No suitable runtime or adapter.
    #[error("unsupported {0:?} runtime or device")]
    Unsupported(Provider),
    /// Enumeration is unavailable or no adapter meets the required profile.
    #[error("{0:?} adapter enumeration unavailable")]
    Unavailable(Provider),
    /// Other initialization error.
    #[error("{0}")]
    Initialization(String),
}

#[cfg(feature = "native")]
fn native_error(error: pragma_rhi_vk::Error) -> ProviderError {
    use pragma_rhi_vk::Error;
    match error {
        Error::Loader(message) => ProviderError::Loader(message),
        Error::Version(_) => ProviderError::Unsupported(Provider::Native),
        Error::Unavailable => ProviderError::Unavailable(Provider::Native),
        other => ProviderError::Initialization(other.to_string()),
    }
}

#[cfg(all(test, feature = "native"))]
#[test]
fn native_startup_diagnostics() {
    use pragma_rhi_vk::Error;
    assert!(
        matches!(native_error(Error::Loader("missing".into())), ProviderError::Loader(message) if message == "missing")
    );
    assert!(matches!(
        native_error(Error::Version(0)),
        ProviderError::Unsupported(Provider::Native)
    ));
    assert!(matches!(
        native_error(Error::Query(-1)),
        ProviderError::Initialization(_)
    ));
    assert!(matches!(
        native_error(Error::Unavailable),
        ProviderError::Unavailable(Provider::Native)
    ));
}

/// The loaded library and the one Vulkan instance of the adapters and surfaces. A driver that
/// is missing is an enumeration error, so the instance is created when it is first needed.
#[cfg(feature = "native")]
struct NativeInstance {
    loader: pragma_rhi_vk::Loader,
    instance: std::sync::Mutex<Option<pragma_rhi_vk::Instance>>,
}

#[cfg(feature = "native")]
impl NativeInstance {
    fn get(&self) -> Result<pragma_rhi_vk::Instance, pragma_rhi_vk::Error> {
        let mut slot = self
            .instance
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(instance) = &*slot {
            return Ok(instance.clone());
        }
        let instance = self.loader.instance()?;
        *slot = Some(instance.clone());
        Ok(instance)
    }
}

/// The entry point: enumerates adapters.
///
/// ```
/// use pragma_rhi::{Instance, InstanceDescriptor};
///
/// // Every backend: the GPU adapters found on this machine, then the null adapter.
/// let instance = Instance::new(&InstanceDescriptor::default());
/// for adapter in instance.adapters() {
///     println!("{:?}: {}", adapter.info().backend, adapter.info().name);
/// }
/// ```
pub struct Instance {
    #[cfg(feature = "native")]
    native: Option<NativeInstance>,
    #[cfg(feature = "wgpu")]
    pub(crate) wgpu: Option<wgpu::Instance>,
    pub(crate) null: Option<NullConfig>,
}

impl core::fmt::Debug for Instance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Instance")
            .field("provider", &self.provider())
            .field("null", &self.null)
            .finish()
    }
}

impl Instance {
    /// Creates an instance. Loading a GPU API never fails here: a missing driver only means
    /// that [`Self::adapters`] lists no adapter of that backend.
    #[must_use]
    pub fn new(desc: &InstanceDescriptor) -> Self {
        #[cfg(feature = "wgpu")]
        let wgpu = {
            let mut gpu = wgpu::Backends::empty();
            if desc.backends.contains(Backends::VULKAN) {
                gpu |= wgpu::Backends::VULKAN;
            }
            if desc.backends.contains(Backends::DX12) {
                gpu |= wgpu::Backends::DX12;
            }
            (!gpu.is_empty()).then(|| {
                let mut instance = wgpu::InstanceDescriptor::new_without_display_handle();
                instance.backends = gpu;
                wgpu::Instance::new(instance)
            })
        };
        Self {
            #[cfg(feature = "wgpu")]
            wgpu,
            #[cfg(feature = "native")]
            native: None,
            null: desc.backends.contains(Backends::NULL).then_some(desc.null),
        }
    }

    /// Select exactly one provider. Hardware providers may also list Null
    /// last if enabled. Native requires Vulkan and ignores the DX12 bit.
    /// Use [`Self::try_adapters`] to retain enumeration diagnostics.
    ///
    /// # Errors
    /// Returns mask, feature or loader errors without trying another provider.
    /// ```
    /// use pragma_rhi::{Instance, InstanceDescriptor, Provider, ProviderError};
    /// let instance = Instance::try_new(&InstanceDescriptor::default(), Provider::Null)?;
    /// assert_eq!(instance.try_adapters()?.len(), 1);
    /// # Ok::<(), ProviderError>(())
    /// ```
    pub fn try_new(desc: &InstanceDescriptor, provider: Provider) -> Result<Self, ProviderError> {
        let mask = match provider {
            Provider::Null => Backends::NULL,
            Provider::Wgpu => Backends::VULKAN | Backends::DX12,
            Provider::Native => Backends::VULKAN,
        };
        if !desc.backends.intersects(mask) {
            return Err(ProviderError::Disabled(provider));
        }
        match provider {
            Provider::Null => Ok(Self::new(&InstanceDescriptor {
                backends: Backends::NULL,
                ..*desc
            })),
            #[cfg(feature = "wgpu")]
            Provider::Wgpu => Ok(Self::new(desc)),
            #[cfg(feature = "native")]
            Provider::Native => Ok(Self {
                native: Some(NativeInstance {
                    loader: pragma_rhi_vk::Loader::load().map_err(native_error)?,
                    instance: std::sync::Mutex::new(None),
                }),
                #[cfg(feature = "wgpu")]
                wgpu: None,
                null: desc.backends.contains(Backends::NULL).then_some(desc.null),
            }),
            #[cfg(not(feature = "native"))]
            Provider::Native => Err(ProviderError::NotCompiled(provider)),
            #[cfg(not(feature = "wgpu"))]
            Provider::Wgpu => Err(ProviderError::NotCompiled(provider)),
        }
    }

    /// The Vulkan instance of the native provider, if that is the selected one.
    #[cfg(feature = "native")]
    pub(crate) fn native_instance(
        &self,
    ) -> Option<Result<pragma_rhi_vk::Instance, pragma_rhi_vk::Error>> {
        self.native.as_ref().map(NativeInstance::get)
    }

    /// Selected implementation. Legacy construction only uses wgpu or Null.
    #[must_use]
    pub fn provider(&self) -> Provider {
        #[cfg(feature = "native")]
        if self.native.is_some() {
            return Provider::Native;
        }
        #[cfg(feature = "wgpu")]
        if self.wgpu.is_some() {
            return Provider::Wgpu;
        }
        Provider::Null
    }

    /// Enumerate without mistaking a Null adapter for hardware success.
    ///
    /// # Errors
    /// Reports unavailable operations and empty hardware searches.
    pub fn try_adapters(&self) -> Result<Vec<Adapter>, ProviderError> {
        #[cfg(feature = "native")]
        if let Some(instance) = self.native_instance() {
            let adapters = instance.and_then(|i| i.adapters());
            return adapters.map_err(native_error).map(|adapters| {
                adapters
                    .into_iter()
                    .map(|a| {
                        let (vendor, device, kind) = a.identity();
                        let device_type = match kind {
                            1 => DeviceType::IntegratedGpu,
                            2 => DeviceType::DiscreteGpu,
                            3 => DeviceType::VirtualGpu,
                            4 => DeviceType::Cpu,
                            _ => DeviceType::Other,
                        };
                        Adapter {
                            info: AdapterInfo {
                                name: a.name(),
                                vendor,
                                device,
                                device_type,
                                backend: Backend::Vulkan,
                            },
                            limits: Limits::from_native(&a.limits()),
                            inner: AdapterInner::Native(Box::new(a)),
                        }
                    })
                    .collect()
            });
        }
        let adapters = self.reference_and_null();
        if self.provider() != Provider::Null
            && adapters.iter().all(|a| a.info.backend == Backend::Null)
        {
            return Err(ProviderError::Unsupported(self.provider()));
        }
        Ok(adapters)
    }

    /// Every adapter of the enabled backends: GPU adapters in the driver's order, then the null
    /// adapter. A failed native enumeration yields an empty list. Use
    /// [`Self::try_adapters`] for the cause.
    ///
    /// ```
    /// use pragma_rhi::{Backend, Instance, InstanceDescriptor};
    ///
    /// let adapters = Instance::new(&InstanceDescriptor::default()).adapters();
    /// // The null adapter comes last, after every GPU adapter.
    /// assert_eq!(adapters.last().map(|adapter| adapter.info().backend), Some(Backend::Null));
    /// ```
    #[must_use]
    pub fn adapters(&self) -> Vec<Adapter> {
        #[cfg(feature = "native")]
        if self.native.is_some() {
            return self.try_adapters().unwrap_or_default();
        }
        self.reference_and_null()
    }

    fn reference_and_null(&self) -> Vec<Adapter> {
        #[cfg(not(feature = "wgpu"))]
        let mut adapters = Vec::new();
        #[cfg(feature = "wgpu")]
        let mut adapters: Vec<Adapter> = match &self.wgpu {
            Some(instance) => {
                pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()))
                    .into_iter()
                    .filter_map(Adapter::from_wgpu)
                    .collect()
            }
            None => Vec::new(),
        };
        if let Some(config) = self.null {
            adapters.push(Adapter::null(config));
        }
        adapters
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AdapterInner {
    #[cfg(feature = "native")]
    Native(Box<pragma_rhi_vk::Adapter>),
    #[cfg(feature = "wgpu")]
    Wgpu(wgpu::Adapter),
    Null(NullConfig),
}

/// A physical (or software, or null) device that devices are created on.
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError};
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// // Ask for what the adapter supports, never more.
/// let mut limits = *adapter.limits();
/// limits.max_buffer_size = limits.max_buffer_size.min(1 << 28);
/// let device = adapter.request_device(&DeviceDescriptor { required_limits: limits, ..DeviceDescriptor::default() })?;
/// assert_eq!(device.limits().max_buffer_size, limits.max_buffer_size);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Adapter {
    info: AdapterInfo,
    limits: Limits,
    pub(crate) inner: AdapterInner,
}

bitflags::bitflags! {
    /// Optional capabilities enabled explicitly at device creation.
    /// ```
    /// use pragma_rhi::*;
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let requested = adapter.features() & DeviceFeatures::TEXTURE_COMPRESSION_BC;
    /// let device = adapter.request_device_with_features(&DeviceDescriptor::default(), requested)?;
    /// assert_eq!(device.features(), requested);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct DeviceFeatures: u32 {
        /// BC block compression.
        const TEXTURE_COMPRESSION_BC = 1;
        /// ASTC low dynamic range block compression.
        const TEXTURE_COMPRESSION_ASTC = 2;
        /// GPU timestamps around render and compute passes for
        /// [`Device::enable_pass_timing`](crate::Device::enable_pass_timing). Null accepts it
        /// for portable tests and reports [`PassTime::Unsupported`](crate::PassTime::Unsupported).
        const PASS_TIMESTAMPS = 16;
        /// BC1 RGBA UNORM for the integer probe only. No general BC support.
        #[cfg(feature="native")]
        const TILE_BC1 = 4;
        /// ASTC 4x4 LDR for the integer probe only. No general ASTC support.
        #[cfg(feature="native")]
        const TILE_ASTC_4X4 = 8;
    }
}

#[cfg(feature = "wgpu")]
impl DeviceFeatures {
    fn flags() -> [(Self, wgpu::Features); 3] {
        [
            (Self::PASS_TIMESTAMPS, wgpu::Features::TIMESTAMP_QUERY),
            (
                Self::TEXTURE_COMPRESSION_BC,
                wgpu::Features::TEXTURE_COMPRESSION_BC,
            ),
            (
                Self::TEXTURE_COMPRESSION_ASTC,
                wgpu::Features::TEXTURE_COMPRESSION_ASTC,
            ),
        ]
    }

    pub(crate) fn to_wgpu(self) -> wgpu::Features {
        Self::flags()
            .into_iter()
            .filter_map(|(flag, raw)| self.contains(flag).then_some(raw))
            .fold(wgpu::Features::empty(), |set, flag| set | flag)
    }
}

impl Adapter {
    /// Optional capabilities this adapter can enable. Null stores opaque blocks for both families.
    #[must_use]
    pub fn features(&self) -> DeviceFeatures {
        match &self.inner {
            #[cfg(feature = "native")]
            AdapterInner::Native(a) => {
                let tiles = a.tile_features();
                let mut flags = DeviceFeatures::empty();
                flags.set(DeviceFeatures::TILE_BC1, tiles.bc1);
                flags.set(DeviceFeatures::TILE_ASTC_4X4, tiles.astc_4x4);
                let families = a.compression();
                flags.set(DeviceFeatures::TEXTURE_COMPRESSION_BC, families.bc);
                flags.set(DeviceFeatures::TEXTURE_COMPRESSION_ASTC, families.astc);
                flags.set(
                    DeviceFeatures::PASS_TIMESTAMPS,
                    a.timestamp_period_ns().is_some(),
                );
                flags
            }
            AdapterInner::Null(_) => DeviceFeatures::all(),
            #[cfg(feature = "wgpu")]
            AdapterInner::Wgpu(adapter) => {
                let supported = adapter.features();
                DeviceFeatures::flags()
                    .into_iter()
                    .filter_map(|(flag, raw)| supported.contains(raw).then_some(flag))
                    .collect()
            }
        }
    }

    #[cfg(feature = "wgpu")]
    fn from_wgpu(adapter: wgpu::Adapter) -> Option<Self> {
        let info = adapter.get_info();
        let backend = map_backend(info.backend)?;
        let device_type = match info.device_type {
            wgpu::DeviceType::IntegratedGpu => DeviceType::IntegratedGpu,
            wgpu::DeviceType::DiscreteGpu => DeviceType::DiscreteGpu,
            wgpu::DeviceType::VirtualGpu => DeviceType::VirtualGpu,
            wgpu::DeviceType::Cpu => DeviceType::Cpu,
            wgpu::DeviceType::Other => DeviceType::Other,
        };
        Some(Self {
            limits: Limits::from_wgpu(&adapter.limits()),
            info: AdapterInfo {
                name: info.name,
                vendor: info.vendor,
                device: info.device,
                device_type,
                backend,
            },
            inner: AdapterInner::Wgpu(adapter),
        })
    }

    fn null(config: NullConfig) -> Self {
        Self {
            info: AdapterInfo {
                name: "pragma null adapter".to_owned(),
                vendor: 0,
                device: 0,
                device_type: DeviceType::Cpu,
                backend: Backend::Null,
            },
            limits: config.limits,
            inner: AdapterInner::Null(config),
        }
    }

    /// What the adapter is.
    #[must_use]
    pub const fn info(&self) -> &AdapterInfo {
        &self.info
    }

    /// The best limits a device of this adapter can request.
    #[must_use]
    pub const fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Creates a device.
    ///
    /// # Errors
    ///
    /// [`RhiError::LimitExceeded`] when `desc.required_limits` exceed [`Self::limits`];
    /// [`RhiError::Backend`] when the driver refuses to create the device.
    ///
    /// ```
    /// use pragma_rhi::{DeviceDescriptor, Instance, InstanceDescriptor, RhiError};
    ///
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let mut one = adapter.request_device(&DeviceDescriptor { label: Some("one"), ..DeviceDescriptor::default() })?;
    /// let two = adapter.request_device(&DeviceDescriptor { label: Some("two"), ..DeviceDescriptor::default() })?;
    /// // Devices are independent: a lost one leaves the other working.
    /// one.simulate_device_loss();
    /// assert!(one.is_lost() && !two.is_lost());
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn request_device(&self, desc: &DeviceDescriptor<'_>) -> Result<Device, RhiError> {
        self.request_device_with_features(desc, DeviceFeatures::empty())
    }

    /// Requests exactly the given optional features. See [`DeviceFeatures`].
    ///
    /// # Errors
    /// Like [`Self::request_device`], also rejects unsupported or unknown flags.
    pub fn request_device_with_features(
        &self,
        desc: &DeviceDescriptor<'_>,
        features: DeviceFeatures,
    ) -> Result<Device, RhiError> {
        let supported = self.features();
        if !supported.contains(features) {
            return Err(RhiError::UnsupportedFeatures(
                features.difference(supported),
            ));
        }
        desc.required_limits.check_within(&self.limits)?;
        let backend = match &self.inner {
            #[cfg(feature = "native")]
            AdapterInner::Native(a) => {
                DeviceBackend::Native(crate::backend::native::NativeDevice::new(
                    a.open_with_features(
                        pragma_rhi_vk::TileFeatures {
                            bc1: features.contains(DeviceFeatures::TILE_BC1),
                            astc_4x4: features.contains(DeviceFeatures::TILE_ASTC_4X4),
                        },
                        pragma_rhi_vk::Compression::new(
                            features.contains(DeviceFeatures::TEXTURE_COMPRESSION_BC),
                            features.contains(DeviceFeatures::TEXTURE_COMPRESSION_ASTC),
                        ),
                    )
                    .map_err(crate::backend::native_error)?,
                ))
            }
            #[cfg(feature = "wgpu")]
            AdapterInner::Wgpu(adapter) => DeviceBackend::Wgpu(GpuDevice::request(
                adapter,
                self.info.backend,
                desc.label,
                &desc.required_limits,
                features,
            )?),
            AdapterInner::Null(config) => {
                DeviceBackend::Null(NullDevice::new(config.memory_budget, config.latency))
            }
        };
        Device::new(backend, desc, features)
    }
}
