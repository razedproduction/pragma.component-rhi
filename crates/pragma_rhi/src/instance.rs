//! The instance, adapter enumeration and device creation.

use bitflags::bitflags;

use crate::backend::{DeviceBackend, NullDevice};
use crate::{Device, DeviceDescriptor, Limits, RhiError};

bitflags! {
    /// The backends an [`Instance`] enumerates adapters of.
    ///
    /// The values are stable, so a program may store them. Bit 1 was Direct3D 12 in version 1
    /// and stays reserved: read a stored mask with [`Self::from_bits_truncate`], which drops it,
    /// and choose a backend again if nothing is left.
    ///
    /// ```
    /// use pragma_rhi::{Backends, Instance, InstanceDescriptor};
    ///
    /// // Vulkan only, without the null adapter.
    /// let gpus = Instance::new(&InstanceDescriptor {
    ///     backends: Backends::VULKAN,
    ///     ..InstanceDescriptor::default()
    /// });
    /// # let _ = gpus;
    /// // A setting of version 1: Vulkan and Direct3D 12.
    /// assert_eq!(Backends::from_bits_truncate(0b011), Backends::VULKAN);
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Backends: u8 {
        /// Vulkan (Windows, Linux).
        const VULKAN = 1 << 0;
        // 1 << 1 was DX12 until 2.0 and is never used again (DECISIONS.md #84).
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
    /// Vulkan.
    Vulkan,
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
    /// A software rasterizer (lavapipe) or the null backend.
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

/// An implementation that [`Instance::try_new`] opens alone.
/// ```
/// use pragma_rhi::{Instance, InstanceDescriptor, Provider};
/// assert_eq!(Instance::new(&InstanceDescriptor::null()).provider(), Provider::Null);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Provider {
    /// Only the deterministic headless implementation.
    Null,
    /// Vulkan, on the device's own driver.
    Native,
}

/// A provider selection or enumeration failure.
/// ```
/// use pragma_rhi::{Instance, InstanceDescriptor, Provider, ProviderError};
/// assert!(matches!(Instance::try_new(&InstanceDescriptor::null(), Provider::Native),
///     Err(ProviderError::Disabled(Provider::Native))));
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ProviderError {
    /// No appropriate backend enabled by the descriptor.
    #[error("{0:?} disabled by backend mask")]
    Disabled(Provider),
    /// Missing Cargo feature.
    #[error("{0:?} provider not compiled")]
    NotCompiled(Provider),
    /// The native loader could not be opened.
    #[error("no Vulkan driver is installed: the Vulkan library did not load ({0})")]
    Loader(String),
    /// The Vulkan library is older than the provider needs.
    #[error("the {0:?} provider needs Vulkan 1.2, and the Vulkan library here is older")]
    Unsupported(Provider),
    /// There is no driver, or no device of the machine meets the required profile.
    #[error(
        "the {0:?} provider found no GPU to use: no Vulkan driver is installed, or no device has \
         Vulkan 1.2, timeline semaphores and a queue for graphics and compute"
    )]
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
    // Each says in words what is missing.
    for (error, words) in [
        (
            Error::Loader("missing".into()),
            "no Vulkan driver is installed",
        ),
        (Error::Version(0), "needs Vulkan 1.2"),
        (
            Error::Unavailable,
            "no Vulkan driver is installed, or no device",
        ),
    ] {
        let message = native_error(error).to_string();
        assert!(message.contains(words), "{message}");
    }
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

/// The Vulkan side of an instance.
enum Hardware {
    /// Not asked for.
    None,
    #[cfg(feature = "native")]
    Native(NativeInstance),
    /// Asked for, but not to be had: the adapters are missing for this reason.
    Missing(ProviderError),
}

impl Hardware {
    #[cfg(feature = "native")]
    fn open() -> Self {
        match pragma_rhi_vk::Loader::load() {
            Ok(loader) => Self::Native(NativeInstance {
                loader,
                instance: std::sync::Mutex::new(None),
            }),
            Err(error) => Self::Missing(native_error(error)),
        }
    }

    #[cfg(not(feature = "native"))]
    const fn open() -> Self {
        Self::Missing(ProviderError::NotCompiled(Provider::Native))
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
/// if let Err(why) = instance.try_adapters() {
///     println!("no GPU: {why}");
/// }
/// ```
pub struct Instance {
    hardware: Hardware,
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
    /// Opens every backend of `desc.backends`: Vulkan through the native provider (the Cargo
    /// feature `native`, on by default), and the null backend. This is the way to open an
    /// instance; [`Self::try_new`] is for a program that wants one provider or an error.
    ///
    /// It never fails: without a Vulkan library or driver, [`Self::adapters`] lists no GPU and
    /// [`Self::try_adapters`] says why. No Vulkan is touched when [`Backends::VULKAN`] is not
    /// asked for.
    #[must_use]
    pub fn new(desc: &InstanceDescriptor) -> Self {
        Self {
            hardware: if desc.backends.contains(Backends::VULKAN) {
                Hardware::open()
            } else {
                Hardware::None
            },
            null: desc.backends.contains(Backends::NULL).then_some(desc.null),
        }
    }

    /// Opens exactly one provider and nothing else: a native instance has no null adapter,
    /// whatever `desc.backends` says beside [`Backends::VULKAN`].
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
        let backends = match provider {
            Provider::Null => Backends::NULL,
            Provider::Native => Backends::VULKAN,
        };
        if !desc.backends.contains(backends) {
            return Err(ProviderError::Disabled(provider));
        }
        let instance = Self::new(&InstanceDescriptor { backends, ..*desc });
        match instance.hardware {
            Hardware::Missing(why) => Err(why),
            _ => Ok(instance),
        }
    }

    /// The Vulkan instance of the native provider, if its library is open.
    #[cfg(feature = "native")]
    pub(crate) fn native_instance(
        &self,
    ) -> Option<Result<pragma_rhi_vk::Instance, pragma_rhi_vk::Error>> {
        match &self.hardware {
            Hardware::Native(instance) => Some(instance.get()),
            _ => None,
        }
    }

    /// [`Provider::Native`] when the Vulkan library is open, though it may have no adapter;
    /// [`Provider::Null`] when there is no hardware behind this instance.
    #[must_use]
    pub const fn provider(&self) -> Provider {
        match self.hardware {
            #[cfg(feature = "native")]
            Hardware::Native(_) => Provider::Native,
            _ => Provider::Null,
        }
    }

    /// As [`Self::adapters`], but an error if Vulkan was asked for and has no adapter, so the
    /// null adapter is never taken for a GPU.
    ///
    /// # Errors
    /// Why there is no Vulkan adapter: the feature is not compiled in, no Vulkan library, no
    /// driver, or no device that meets the profile.
    /// ```
    /// use pragma_rhi::{Backend, Backends, Instance, InstanceDescriptor};
    ///
    /// let vulkan = InstanceDescriptor { backends: Backends::VULKAN, ..Default::default() };
    /// match Instance::new(&vulkan).try_adapters() {
    ///     Ok(gpus) => assert!(gpus.iter().all(|gpu| gpu.info().backend == Backend::Vulkan)),
    ///     Err(why) => eprintln!("{why}"),
    /// }
    /// ```
    pub fn try_adapters(&self) -> Result<Vec<Adapter>, ProviderError> {
        let mut adapters = match &self.hardware {
            Hardware::None => Vec::new(),
            #[cfg(feature = "native")]
            Hardware::Native(instance) => {
                let adapters = instance.get().and_then(|i| i.adapters());
                let adapters = adapters.map_err(native_error)?;
                adapters.into_iter().map(Adapter::native).collect()
            }
            Hardware::Missing(why) => return Err(why.clone()),
        };
        adapters.extend(self.null.map(Adapter::null));
        Ok(adapters)
    }

    /// Every adapter of the enabled backends: GPU adapters in the driver's order, then the null
    /// adapter. Without a GPU only the null adapter is left; [`Self::try_adapters`] has the
    /// cause.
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
        self.try_adapters()
            .unwrap_or_else(|_| self.null.map(Adapter::null).into_iter().collect())
    }
}

#[derive(Debug, Clone)]
pub(crate) enum AdapterInner {
    #[cfg(feature = "native")]
    Native(Box<pragma_rhi_vk::Adapter>),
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
    /// What [`Adapter::without_features`] took away.
    hidden: DeviceFeatures,
    /// What [`Adapter::with_memory_limit`] set.
    memory_limit: Option<u64>,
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
        /// GPU timestamps around render, compute and copy passes for
        /// [`Device::enable_pass_timing`](crate::Device::enable_pass_timing). Null accepts it
        /// for portable tests and reports [`PassTime::Unsupported`](crate::PassTime::Unsupported).
        const PASS_TIMESTAMPS = 16;
        /// Arrays of cube maps: views of
        /// [`TextureViewDimension::CubeArray`](crate::TextureViewDimension::CubeArray) and shaders
        /// that sample one (`TextureCubeArray` in Slang). Without it both are
        /// [`RhiError::UnsupportedFeatures`].
        const CUBE_ARRAY_TEXTURES = 32;
        /// Render pipelines that clamp depth instead of clipping
        /// ([`RenderPipelineOptions::depth_clamp`](crate::RenderPipelineOptions::depth_clamp)).
        const DEPTH_CLAMP = 64;
        /// In a pass whose depth attachment is only read
        /// ([`read_only`](crate::RenderPassDepthStencilAttachment::read_only)) a shader may read
        /// every texel of it. Without this such a pass works, but only the read of the fragment's
        /// own texel is guaranteed: the driver lacks `VK_EXT_load_store_op_none`, so the pass ends
        /// with a store of what was there, which Vulkan counts as a write. A program that reads
        /// neighbours, as ambient occlusion or a blur does, then copies the depth first.
        ///
        /// A device behaves the same whether it was requested or not; requesting it makes sure.
        const READ_ONLY_DEPTH_ANY_TEXEL = 128;
        /// BC1 RGBA UNORM for the integer probe only. No general BC support.
        #[cfg(feature="native")]
        const TILE_BC1 = 4;
        /// ASTC 4x4 LDR for the integer probe only. No general ASTC support.
        #[cfg(feature="native")]
        const TILE_ASTC_4X4 = 8;
    }
}

impl DeviceFeatures {
    /// An error with what of `needed` is missing here.
    pub(crate) fn require(self, needed: Self) -> Result<(), RhiError> {
        if self.contains(needed) {
            Ok(())
        } else {
            Err(RhiError::UnsupportedFeatures(needed.difference(self)))
        }
    }
}

impl Adapter {
    /// Optional capabilities this adapter can enable. Null stores opaque blocks for both families.
    #[must_use]
    pub fn features(&self) -> DeviceFeatures {
        let has = match &self.inner {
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
                flags.set(DeviceFeatures::CUBE_ARRAY_TEXTURES, a.cube_arrays());
                flags.set(DeviceFeatures::DEPTH_CLAMP, a.depth_clamp());
                flags.set(
                    DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL,
                    a.read_only_depth_is_unwritten(),
                );
                flags
            }
            AdapterInner::Null(_) => DeviceFeatures::all(),
        };
        has.difference(self.hidden)
    }

    /// The adapter as if it had none of `features`: for a test, or a run on a good card, of what
    /// a program does without them. It works on every backend.
    ///
    /// ```
    /// use pragma_rhi::*;
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let old = adapter.without_features(DeviceFeatures::DEPTH_CLAMP);
    /// assert!(!old.features().contains(DeviceFeatures::DEPTH_CLAMP));
    /// let asked = old.request_device_with_features(&DeviceDescriptor::default(), DeviceFeatures::DEPTH_CLAMP);
    /// assert!(matches!(asked, Err(RhiError::UnsupportedFeatures(DeviceFeatures::DEPTH_CLAMP))));
    /// ```
    #[must_use]
    pub fn without_features(&self, features: DeviceFeatures) -> Self {
        let mut adapter = self.clone();
        adapter.hidden |= features;
        adapter
    }

    /// The adapter with a lower limit on what one device takes of its memory: `bytes` of the
    /// largest heap for buffers and textures together. By default the limit follows the card
    /// ([`MemoryBudget::limit`](crate::MemoryBudget::limit)), and a higher one than that changes
    /// nothing. Buffers in memory of the machine keep a limit of their own
    /// ([`MemoryBudget::host_limit`](crate::MemoryBudget::host_limit)).
    ///
    /// ```
    /// use pragma_rhi::*;
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// // A tool that leaves the card to the game beside it.
    /// let device = adapter.with_memory_limit(64 << 20).request_device(&DeviceDescriptor::default())?;
    /// assert_eq!(device.memory_budget()?.limit, 64 << 20);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub fn with_memory_limit(&self, bytes: u64) -> Self {
        let mut adapter = self.clone();
        adapter.memory_limit = Some(bytes);
        adapter
    }

    #[cfg(feature = "native")]
    fn native(adapter: pragma_rhi_vk::Adapter) -> Self {
        let (vendor, device, kind) = adapter.identity();
        let device_type = match kind {
            1 => DeviceType::IntegratedGpu,
            2 => DeviceType::DiscreteGpu,
            3 => DeviceType::VirtualGpu,
            4 => DeviceType::Cpu,
            _ => DeviceType::Other,
        };
        Self {
            info: AdapterInfo {
                name: adapter.name(),
                vendor,
                device,
                device_type,
                backend: Backend::Vulkan,
            },
            limits: Limits::from_native(&adapter.limits()),
            hidden: DeviceFeatures::empty(),
            memory_limit: None,
            inner: AdapterInner::Native(Box::new(adapter)),
        }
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
            hidden: DeviceFeatures::empty(),
            memory_limit: None,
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

    /// How much memory of its own the device has. It never changes; what is left of it is
    /// [`Device::memory_budget`]. On Null both numbers are [`NullConfig::memory_budget`].
    #[must_use]
    pub fn memory(&self) -> crate::AdapterMemory {
        let (device_local, largest_heap) = match &self.inner {
            #[cfg(feature = "native")]
            AdapterInner::Native(a) => {
                let memory = a.memory();
                (memory.device_local, memory.largest_heap)
            }
            AdapterInner::Null(config) => (config.memory_budget, config.memory_budget),
        };
        crate::AdapterMemory {
            device_local,
            largest_heap,
        }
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
        self.features().require(features)?;
        desc.required_limits.check_within(&self.limits)?;
        let backend = match &self.inner {
            #[cfg(feature = "native")]
            AdapterInner::Native(a) => {
                let mut a = (**a).clone();
                if let Some(bytes) = self.memory_limit {
                    a = a.with_memory_limit(bytes);
                }
                if self
                    .hidden
                    .contains(DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL)
                {
                    a = a.without_store_none();
                }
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
            AdapterInner::Null(config) => DeviceBackend::Null(NullDevice::new(
                config.memory_budget,
                self.memory_limit,
                config.latency,
            )),
        };
        Device::new(backend, desc, features)
    }
}
