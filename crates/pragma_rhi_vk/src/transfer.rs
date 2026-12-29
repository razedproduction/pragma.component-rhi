//! Single-owner transfer queue. Each buffer owns one allocation: in memory of the host when the
//! host maps it, otherwise in memory of the device where possible (`staging`).
use super::{Error, TileFeatures};
pub mod cache;
pub(crate) mod compute;
pub mod dispatch;
pub mod graphics;
pub(crate) mod jobs;
mod lifetime;
pub(crate) mod limits;
pub(crate) mod memory;
mod pools;
pub mod present;
pub mod render;
pub mod scan;
pub mod staging;
pub mod texture;
pub mod timestamps;
use ash::vk;
use staging::{BufferMemory, Home, Place};
use std::{
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

const SLOTS: usize = 3;
static NEXT: AtomicU64 = AtomicU64::new(1);

/// A map keyed by the ids of [`next_id`].
type IdMap<T> = KeyMap<u64, T>;
/// For keys of ids, formats and sizes, which the program that would have to wait for a collision makes.
type KeyMap<K, T> = HashMap<K, T, BuildHasherDefault<IdHasher>>;

/// One multiplication for a number instead of SipHash: this process counts the ids up itself, so
/// nobody can choose colliding ones, and the stream looks several up per command.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(u64::from(*byte));
        }
    }

    fn write_u64(&mut self, id: u64) {
        // The table takes its slot from the low bits and its tag from the high ones.
        self.0 = (self.0 ^ id)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(32);
    }

    // What the derived `Hash` of a key calls, which would go byte by byte.
    fn write_u8(&mut self, value: u8) {
        self.write_u64(u64::from(value));
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }

    fn write_i32(&mut self, value: i32) {
        self.write_u32(value.cast_unsigned());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    fn write_isize(&mut self, value: isize) {
        self.write_usize(value.cast_unsigned());
    }
}

#[allow(deprecated)] // Rust 1.88 predates try_update.
fn next_id(ids: &AtomicU64) -> Result<u64, Error> {
    ids.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .map_err(|_| Error::Invalid)
}

impl From<vk::Result> for Error {
    fn from(r: vk::Result) -> Self {
        match r {
            vk::Result::ERROR_DEVICE_LOST => Self::Lost,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => {
                Self::Memory(0)
            }
            vk::Result::ERROR_SURFACE_LOST_KHR => Self::Surface(present::SurfaceFault::Lost),
            vk::Result::ERROR_OUT_OF_DATE_KHR => Self::Surface(present::SurfaceFault::Outdated),
            vk::Result::ERROR_NATIVE_WINDOW_IN_USE_KHR => {
                Self::Surface(present::SurfaceFault::InUse)
            }
            _ => Self::Driver(r.as_raw()),
        }
    }
}

/// A loader without any usable driver refuses instance creation or the list of its devices:
/// there is no adapter here, which is not a driver failure.
pub(super) fn instance_error(r: vk::Result) -> Error {
    match r {
        // Loaders of Vulkan 1.2 and older say the second for the same.
        vk::Result::ERROR_INCOMPATIBLE_DRIVER | vk::Result::ERROR_INITIALIZATION_FAILED => {
            Error::Unavailable
        }
        r => r.into(),
    }
}

struct Runtime {
    instance: ash::Instance,
    _entry: Arc<ash::Entry>,
    surface: Option<ash::khr::surface::Instance>,
    platforms: present::Platforms,
}
impl Drop for Runtime {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let _loader = super::loader_lock();
        // SAFETY: devices retain this runtime through teardown. Entry is still loaded.
        unsafe { self.instance.destroy_instance(None) }
    }
}

/// What outlives a [`Device`] while a surface still holds a swapchain of it: the Vulkan device
/// and its only queue.
struct Core {
    raw: ash::Device,
    swapchain: Option<ash::khr::swapchain::Device>,
    queue: Mutex<present::Queue>,
    /// Swapchains retired so far: tells the device when to look for entries to release.
    retired: AtomicU64,
    _runtime: Arc<Runtime>,
}
impl std::ops::Deref for Core {
    type Target = ash::Device;
    fn deref(&self) -> &ash::Device {
        &self.raw
    }
}
impl Core {
    /// Exclusive access to the queue, for submissions, presentation and waits for it. Never
    /// held while waiting for anything but the queue. The state behind it changes in
    /// single assignments, so a panic elsewhere leaves it usable.
    fn queue(&self) -> MutexGuard<'_, present::Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
impl Drop for Core {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if !self.queue().idle() {
            // A swapchain that may be in use: `Surface` leaks what it needs, too.
            return;
        }
        // Released before the field with the runtime is dropped, which may take it again.
        let _loader = super::loader_lock();
        // SAFETY: the last owner. The device destroyed its objects after draining the queue,
        // every swapchain is gone, and the runtime outlives this call.
        unsafe { self.raw.destroy_device(None) }
    }
}

/// A physical device with one graphics, compute and transfer queue family.
/// ```no_run
/// # fn run()->Result<(),pragma_rhi_vk::Error>{
/// for a in pragma_rhi_vk::Loader::load()?.try_adapters()? { println!("{}",a.name()); }
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct Adapter {
    runtime: Arc<Runtime>,
    physical: vk::PhysicalDevice,
    compression: (bool, bool),
    anisotropy: bool,
    cube_array: bool,
    depth_clamp: bool,
    draw_parameters: bool,
    /// Full 32-bit indices, per-target blending, depth bias clamping.
    full_index: bool,
    independent_blend: bool,
    bias_clamp: bool,
    /// The driver tells what is left of its memory (`VK_EXT_memory_budget`).
    memory_budget: bool,
    /// The extension with a store operation that writes nothing, if there is one.
    store_none: Option<&'static std::ffi::CStr>,
    wave: bool,
    robust: bool,
    /// Texel loads outside an image read zero by themselves (`robustImageAccess`).
    robust_images: bool,
    /// Buffers are checked against the range of the descriptor (`robustBufferAccess2`).
    robust_buffers: bool,
    bits: u32,
    family: u32,
    /// The device extension for swapchains exists.
    swapchain: bool,
    props: vk::PhysicalDeviceProperties,
    memory: vk::PhysicalDeviceMemoryProperties,
    max_alloc: u64,
    /// A lower limit than the leaf's for the device's own heap, if the program set one.
    memory_limit: Option<u64>,
    /// Descriptors one set layout may hold.
    max_set: u32,
    driver_cache: Option<cache::DriverCache>,
}
impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Adapter")
            .field("name", &self.name())
            .field("driver", &self.props.driver_version)
            .finish_non_exhaustive()
    }
}
/// An instance with the surface extensions of every window system the loader offers, if any.
#[allow(unsafe_code)]
pub(super) fn instance(entry: Arc<ash::Entry>) -> Result<present::Instance, Error> {
    let _loader = super::loader_lock();
    let offered = present::instance_extensions(&entry)?;
    instance_with(entry, offered)
}

#[allow(unsafe_code)]
fn instance_with(
    entry: Arc<ash::Entry>,
    (names, platforms): (Vec<&'static std::ffi::CStr>, present::Platforms),
) -> Result<present::Instance, Error> {
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let create = |names: &[&'static std::ffi::CStr]| {
        let names: Vec<_> = names.iter().map(|n| n.as_ptr()).collect();
        let info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&names);
        // SAFETY: borrowed descriptors live through creation, no callbacks. Extension names
        // are static strings the loader just listed (surface and window system only).
        unsafe { entry.create_instance(&info, None) }
    };
    let (instance, presents) = match create(&names) {
        // Offered but refused: presentation is lost, everything else is not.
        Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT) => (create(&[]), false),
        made => (made, !names.is_empty()),
    };
    let instance = instance.map_err(instance_error)?;
    let surface = presents.then(|| ash::khr::surface::Instance::new(&entry, &instance));
    Ok(present::Instance::new(Arc::new(Runtime {
        instance,
        _entry: entry,
        surface,
        platforms,
    })))
}

/// The eligible adapters of an instance.
#[allow(unsafe_code)]
fn enumerate(runtime: &Arc<Runtime>) -> Result<Vec<Adapter>, Error> {
    let _loader = super::loader_lock();
    let i = &runtime.instance;
    let mut out = Vec::new();
    // SAFETY: the runtime pins the instance and its dispatch table throughout enumeration.
    for physical in unsafe { i.enumerate_physical_devices() }.map_err(instance_error)? {
        let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut maintenance);
        // SAFETY: live physical device from this instance, distinct initialized output chains.
        unsafe { i.get_physical_device_properties2(physical, &mut properties) };
        let props = properties.properties;
        if props.api_version < vk::API_VERSION_1_2
            || vk::api_version_variant(props.api_version) != 0
        {
            continue;
        }
        // SAFETY: as above, owned output. Without the list, only what needs an extension is
        // missing.
        let extensions =
            unsafe { i.enumerate_device_extension_properties(physical) }.unwrap_or_default();
        let has = |name| {
            extensions
                .iter()
                .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut draw = vk::PhysicalDeviceShaderDrawParametersFeatures::default();
        let mut images = vk::PhysicalDeviceImageRobustnessFeaturesEXT::default();
        let mut buffers = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut features = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut draw)
            .push_next(&mut timeline);
        if has(ash::ext::image_robustness::NAME) {
            features = features.push_next(&mut images);
        }
        if has(ash::ext::robustness2::NAME) {
            features = features.push_next(&mut buffers);
        }
        // SAFETY: core 1.2 queries and those of listed extensions, unique output chain and live device as above.
        let (families, memory) = unsafe {
            i.get_physical_device_features2(physical, &mut features);
            (
                i.get_physical_device_queue_family_properties(physical),
                i.get_physical_device_memory_properties(physical),
            )
        };
        let flags = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        // Graphics and compute queues implicitly support transfer.
        let compression = (
            features.features.texture_compression_bc != 0,
            features.features.texture_compression_astc_ldr != 0,
        );
        let robust = features.features.robust_buffer_access != 0;
        let anisotropy = features.features.sampler_anisotropy != 0;
        let cube_array = features.features.image_cube_array != 0;
        let depth_clamp = features.features.depth_clamp != 0;
        let full_index = features.features.full_draw_index_uint32 != 0;
        let independent_blend = features.features.independent_blend != 0;
        let bias_clamp = features.features.depth_bias_clamp != 0;
        let swapchain = runtime.surface.is_some() && has(ash::khr::swapchain::NAME);
        if timeline.timeline_semaphore != 0
            && let Some(n) = families
                .iter()
                .position(|q| q.queue_count > 0 && q.queue_flags.contains(flags))
        {
            out.push(Adapter {
                compression,
                anisotropy,
                cube_array,
                depth_clamp,
                draw_parameters: draw.shader_draw_parameters != 0,
                full_index,
                independent_blend,
                bias_clamp,
                memory_budget: has(ash::ext::memory_budget::NAME),
                store_none: [
                    ash::ext::load_store_op_none::NAME,
                    ash::khr::load_store_op_none::NAME,
                ]
                .into_iter()
                .find(|name| has(name)),
                robust,
                robust_images: images.robust_image_access != 0,
                robust_buffers: robust && buffers.robust_buffer_access2 != 0,
                wave: subgroup
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                    && subgroup.supported_operations.contains(
                        vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC,
                    ),
                bits: families.get(n).ok_or(Error::Invalid)?.timestamp_valid_bits,
                runtime: runtime.clone(),
                physical,
                family: n as u32,
                swapchain,
                props,
                memory,
                max_alloc: maintenance.max_memory_allocation_size,
                memory_limit: None,
                max_set: maintenance.max_per_set_descriptors,
                driver_cache: None,
            });
        }
    }
    if out.is_empty() {
        return Err(Error::Unavailable);
    }
    Ok(out)
}

impl Adapter {
    /// Driver-supplied adapter name.
    pub fn name(&self) -> String {
        self.props
            .device_name_as_c_str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    }
    /// PCI vendor, device and Vulkan device type code.
    pub fn identity(&self) -> (u32, u32, i32) {
        (
            self.props.vendor_id,
            self.props.device_id,
            self.props.device_type.as_raw(),
        )
    }
    /// What a device of this adapter accepts: the driver's limits within the leaf's bounds.
    pub fn limits(&self) -> limits::DeviceLimits {
        limits::DeviceLimits::from_vk(&self.props.limits, self.max_alloc, self.max_set)
    }
    /// Nanoseconds per timestamp tick, or `None` when the queue family writes no timestamps.
    pub fn timestamp_period_ns(&self) -> Option<f32> {
        let period = self.props.limits.timestamp_period;
        (self.bits > 0 && period > 0.0).then_some(period)
    }
    /// The cheapest guard for texel loads that is safe on this adapter: what a device of it
    /// accepts, and what [`AdmittedModule::with_guard`](crate::AdmittedModule::with_guard)
    /// should be given for one.
    pub fn image_load_guard(&self) -> crate::ImageLoadGuard {
        if self.robust_images {
            crate::ImageLoadGuard::Device
        } else {
            crate::ImageLoadGuard::Clamp
        }
    }
    /// The cheapest guard for read-only storage buffers that is safe on this adapter, like
    /// [`Self::image_load_guard`].
    pub fn buffer_guard(&self) -> crate::BufferGuard {
        if self.checks_ranges() && !crate::speed::on("buffers-clamped") {
            crate::BufferGuard::Device
        } else {
            crate::BufferGuard::Clamp
        }
    }
    /// Both guards, for [`AdmittedModule::with_guards`](crate::AdmittedModule::with_guards).
    pub fn guards(&self) -> crate::Guards {
        crate::Guards::new(self.image_load_guard(), self.buffer_guard())
    }
    /// The switch measures the weaker feature, which every device has, in place of the other.
    fn checks_ranges(&self) -> bool {
        self.robust_buffers || crate::speed::on("robust-access-1")
    }
    /// Whether the device is made with `robustBufferAccess2`.
    fn takes_robust_buffers(&self) -> bool {
        self.robust_buffers
            && !["robust-access-1", "buffers-clamped", "no-robust-access"]
                .into_iter()
                .any(crate::speed::on)
    }
    /// The block-compressed families this adapter can enable for textures.
    pub fn compression(&self) -> texture::Compression {
        texture::Compression::new(self.compression.0, self.compression.1)
    }
    /// Whether this adapter has arrays of cube maps (`imageCubeArray`), which every device of
    /// it then enables. Without it their views and the pipelines that sample them are
    /// [`Error::Unavailable`].
    pub fn cube_arrays(&self) -> bool {
        self.cube_array
    }
    /// Whether a render pass can leave alone a depth attachment that it only reads
    /// (`VK_EXT_load_store_op_none` or its `KHR` form). Elsewhere it stores what it loaded, which
    /// Vulkan counts as a write.
    #[must_use]
    pub fn read_only_depth_is_unwritten(&self) -> bool {
        self.store_none.is_some()
    }
    /// The adapter as if its driver had no store operation `NONE`.
    #[must_use]
    pub fn without_store_none(mut self) -> Self {
        self.store_none = None;
        self
    }
    /// Whether pipelines of this adapter's devices can clamp depth instead of clipping
    /// (`depthClamp`). Without it a pipeline that asks for it is [`Error::Unavailable`].
    pub fn depth_clamp(&self) -> bool {
        self.depth_clamp
    }
    /// Create an independent headless device.
    pub fn open(&self) -> Result<Device, Error> {
        self.open_with_tiles(TileFeatures::default())
    }
    /// Enable exactly the requested compressed probe formats.
    pub fn open_with_tiles(&self, tiles: TileFeatures) -> Result<Device, Error> {
        self.open_profile(tiles, texture::Compression::default(), false)
    }
    /// Enable the requested probe formats and compressed texture families.
    pub fn open_with_features(
        &self,
        tiles: TileFeatures,
        textures: texture::Compression,
    ) -> Result<Device, Error> {
        self.open_profile(tiles, textures, false)
    }
    #[allow(unsafe_code)]
    fn open_profile(
        &self,
        tiles: TileFeatures,
        textures: texture::Compression,
        draw: bool,
    ) -> Result<Device, Error> {
        if draw && !self.draw_parameters {
            return Err(Error::Unavailable);
        }
        // Registry vertex stages that read the instance index declare it, so a device
        // enables it wherever the adapter has it.
        let mut draw_features = vk::PhysicalDeviceShaderDrawParametersFeatures::default()
            .shader_draw_parameters(self.draw_parameters);
        if tiles.bc1 {
            self.tile_profile(compute::Tile::Bc1)?;
        }
        if tiles.astc_4x4 {
            self.tile_profile(compute::Tile::Astc)?;
        }
        let supported = self.compression();
        if (textures.bc && !supported.bc) || (textures.astc && !supported.astc) {
            return Err(Error::UnsupportedTile);
        }
        let compressed =
            texture::Compression::new(tiles.bc1 || textures.bc, tiles.astc_4x4 || textures.astc);
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(self.family)
            .queue_priorities(&[1.0])];
        let mut timeline =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        let enabled = vk::PhysicalDeviceFeatures::default()
            .texture_compression_bc(compressed.bc)
            .texture_compression_astc_ldr(compressed.astc)
            .sampler_anisotropy(self.anisotropy)
            .image_cube_array(self.cube_array)
            .depth_clamp(self.depth_clamp)
            .full_draw_index_uint32(self.full_index)
            .independent_blend(self.independent_blend)
            .depth_bias_clamp(self.bias_clamp)
            // Defense in depth for the reviewed kernels' own bounds guards (#53).
            .robust_buffer_access(self.robust && !crate::speed::on("no-robust-access"));
        let mut images =
            vk::PhysicalDeviceImageRobustnessFeaturesEXT::default().robust_image_access(true);
        let mut extensions = Vec::with_capacity(5);
        if self.swapchain {
            extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        if self.robust_images {
            extensions.push(ash::ext::image_robustness::NAME.as_ptr());
        }
        let mut buffers =
            vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(true);
        if self.takes_robust_buffers() {
            extensions.push(ash::ext::robustness2::NAME.as_ptr());
        }
        if let Some(name) = self.store_none {
            extensions.push(name.as_ptr());
        }
        if self.memory_budget {
            extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        let mut info = vk::DeviceCreateInfo::default()
            .enabled_extension_names(&extensions)
            .push_next(&mut draw_features)
            .enabled_features(&enabled)
            .queue_create_infos(&queues)
            .push_next(&mut timeline);
        if self.robust_images {
            info = info.push_next(&mut images);
        }
        if self.takes_robust_buffers() {
            info = info.push_next(&mut buffers);
        }
        // Until the functions of the device are loaded; a failure below drops the device.
        let loader = super::loader_lock();
        // SAFETY: negotiated family, queue count, extensions and features. Chain lives through call.
        let raw = unsafe {
            self.runtime
                .instance
                .create_device(self.physical, &info, None)
        }?;
        // SAFETY: queue zero was requested on this family. Device retains exclusive queue access.
        let queue = unsafe { raw.get_device_queue(self.family, 0) };
        let raw = Arc::new(Core {
            swapchain: self
                .swapchain
                .then(|| ash::khr::swapchain::Device::new(&self.runtime.instance, &raw)),
            raw,
            queue: Mutex::new(present::Queue::new(queue)),
            retired: AtomicU64::new(0),
            _runtime: Arc::clone(&self.runtime),
        });
        drop(loader);
        let mut d = Device {
            raw,
            adapter: self.clone(),
            semaphore: vk::Semaphore::null(),
            slots: Vec::with_capacity(SLOTS),
            buffers: IdMap::default(),
            submitted: 0,
            completed: 0,
            accounts: memory::Accounts::new(&self.memory, self.memory_limit),
            lost: false,
            tiles,
            graphics: None,
            cache: cache::Live::none(),
            epoch: next_id(&NEXT)?,
            pending_probe: None,
            scans: Default::default(),
            scan_builds: 0,
            gate: Arc::default(),
            ended: Vec::new(),
            dispatch: Default::default(),
            staging: Default::default(),
        };
        d.dispatch.textures.enable(compressed, self.anisotropy);
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let sem = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: timeline enabled, initial value zero. Device owns all partial results.
        d.semaphore = unsafe { d.raw.create_semaphore(&sem, None) }?;
        d.cache = cache::create(&d.raw, &self.props, self.driver_cache.as_ref())?;
        for _ in 0..SLOTS {
            let info = vk::CommandPoolCreateInfo::default().queue_family_index(self.family);
            // SAFETY: same family as the queue. Register pool before fallible allocation.
            let pool = unsafe { d.raw.create_command_pool(&info, None) }?;
            d.slots.push(Slot {
                pool,
                cmd: vk::CommandBuffer::null(),
                #[cfg(pragma_speed)]
                late: vk::CommandBuffer::null(),
                until: 0,
            });
            #[cfg(test)]
            fault(Fault::Pool)?;
            let alloc = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(if cfg!(pragma_speed) { 2 } else { 1 });
            // SAFETY: exclusive new pool, its primary buffers, freed with it.
            let cmds = unsafe { d.raw.allocate_command_buffers(&alloc) }?;
            d.slots.last_mut().ok_or(Error::Invalid)?.cmd = *cmds.first().ok_or(Error::Invalid)?;
            #[cfg(pragma_speed)]
            {
                d.slots.last_mut().ok_or(Error::Invalid)?.late =
                    *cmds.last().ok_or(Error::Invalid)?;
            }
        }
        Ok(d)
    }
}

struct Slot {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    /// What a stream records from its first use of a swapchain image on, for `late-wait`.
    #[cfg(pragma_speed)]
    late: vk::CommandBuffer,
    until: u64,
}
struct Buffer {
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    bytes: u64,
    /// The heap the bytes are of.
    heap: usize,
    last: u64,
    dead: bool,
    usage: vk::BufferUsageFlags,
    home: staging::Home,
    waiting: staging::Waiting,
    /// Where the memory is mapped, once it is: for the switch `stay-mapped` alone.
    #[cfg(pragma_speed)]
    mapped: std::sync::atomic::AtomicUsize,
}

/// A four-byte aligned copy or zero fill. IDs come from [Device::allocate].
/// ```
/// use pragma_rhi_vk::Transfer;
/// let clear = |id| Transfer::Clear(id,0,16);
/// ```
#[derive(Clone, Copy, Debug)]
pub enum Transfer {
    /// Source, source offset, destination, destination offset, bytes.
    Copy(u64, u64, u64, u64, u64),
    /// Destination, offset, bytes.
    Clear(u64, u64, u64),
}

/// Exclusive queue owner. Submitted indices start at one and increase by one.
/// ```no_run
/// # fn run(a:&pragma_rhi_vk::Adapter)->Result<(),pragma_rhi_vk::Error>{
/// let mut d=a.open()?;
/// let id=d.allocate(16)?;
/// d.submit(&[pragma_rhi_vk::Transfer::Clear(id,0,16)],1)?;
/// d.poll(Some(1))?;
/// d.release(id);
/// # Ok(()) }
/// ```
pub struct Device {
    raw: Arc<Core>,
    adapter: Adapter,
    semaphore: vk::Semaphore,
    slots: Vec<Slot>,
    buffers: IdMap<Buffer>,
    submitted: u64,
    completed: u64,
    /// What buffers and textures take of each heap.
    accounts: memory::Accounts,
    lost: bool,
    tiles: TileFeatures,
    scans: [scan::Slot; 2],
    scan_builds: u32,
    /// Compilations on other threads, and the list they are settled from.
    gate: Arc<jobs::Gate>,
    ended: Vec<(lifetime::Kind, u64)>,
    dispatch: dispatch::State,
    graphics: Option<graphics::Resources>,
    cache: cache::Live,
    epoch: u64,
    pending_probe: Option<compute::Handles>,
    staging: staging::State,
}
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("adapter", &self.adapter)
            .field("submitted", &self.submitted)
            .field("completed", &self.completed)
            .finish_non_exhaustive()
    }
}
// An allocation failure while waiting says nothing about queue progress.
fn retired(status: Result<(), vk::Result>) -> bool {
    matches!(status, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST))
}
impl Drop for Device {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // Surfaces keep what cannot be retired yet, and the Vulkan device with it.
        self.raw.retire_chains();
        // Jobs read the layouts and the pipeline cache that go below.
        self.gate.drain();
        // SAFETY: exclusive teardown only: no job is inside the driver or enters it again. Drain even after simulated loss. Actual loss
        // also ends pending use. Null handles are allowed for partial initialization.
        unsafe {
            // The one requested queue owns every submission. Try that queue
            // once if the global drain fails without establishing loss.
            #[cfg(test)]
            let injected = fault(Fault::DeviceDrain).is_err();
            #[cfg(not(test))]
            let injected = false;
            let queue = self.raw.queue();
            let drained = !injected && retired(self.raw.device_wait_idle());
            let drained = drained || retired(self.raw.queue_wait_idle(queue.raw));
            drop(queue);
            if !drained {
                // Raw ash handles have no destructors. Keep the instance and loader
                // live too if even the final drain cannot prove retirement.
                std::mem::forget(self.graphics.take());
                std::mem::forget(Arc::clone(&self.raw));
                return;
            }
            drop(self.graphics.take());
            if let Some(h) = self.pending_probe.take() {
                h.destroy(&self.raw);
            }

            for slot in &mut self.scans {
                slot.destroy(&self.raw);
            }
            self.dispatch.destroy(&self.raw);
            self.staging.destroy(&self.raw);
            for slot in &self.slots {
                self.raw.destroy_command_pool(slot.pool, None)
            }
            for (_, b) in self.buffers.drain() {
                b.destroy(&self.raw)
            }
            if self.cache.raw != vk::PipelineCache::null() {
                cache::destroy(&self.raw, self.cache.raw);
            }
            self.raw.destroy_semaphore(self.semaphore, None);
        }
    }
}
/// The type of a mapped buffer. With `host_read`, memory the host reads, a `HOST_CACHED` type
/// is preferred: reads of uncached memory are an order of magnitude slower. It may be
/// non-coherent, which every mapping already handles. Without such a type the request
/// permits, or with its heap too small, the choice is that of every other buffer (#63).
fn memory_type(
    memory: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    non_coherent: bool,
    host_read: bool,
) -> Result<u32, Error> {
    if host_read {
        let cached = memory
            .memory_types
            .iter()
            .take(memory.memory_type_count as usize)
            .zip(0u32..32)
            .filter(|(t, _)| {
                t.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_CACHED)
            })
            .fold(0, |bits, (_, i)| bits | 1u32 << i);
        let preferred = vk::MemoryRequirements {
            memory_type_bits: req.memory_type_bits & cached,
            ..req
        };
        if let Ok(index) = select_memory(memory, preferred, non_coherent, true) {
            return Ok(index);
        }
    }
    select_memory(memory, req, non_coherent, true)
}
fn select_memory(
    memory: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    non_coherent: bool,
    host: bool,
) -> Result<u32, Error> {
    use vk::MemoryPropertyFlags as Flags;
    let bits = req.memory_type_bits;
    // V1 enables no protected memory or deviceCoherentMemory feature.
    let excluded = Flags::PROTECTED | Flags::LAZILY_ALLOCATED | Flags::DEVICE_COHERENT_AMD;
    let mut error = Error::MemoryType { bits, non_coherent };
    for (i, t) in memory
        .memory_types
        .iter()
        .take(memory.memory_type_count as usize)
        .enumerate()
    {
        let flags = t.property_flags;
        if bits & 1u32.checked_shl(i as u32).unwrap_or(0) == 0
            || (host && !flags.contains(Flags::HOST_VISIBLE))
            || flags.intersects(excluded)
            || (non_coherent && flags.contains(Flags::HOST_COHERENT))
        {
            continue;
        }
        if t.heap_index < memory.memory_heap_count
            && memory
                .memory_heaps
                .get(t.heap_index as usize)
                .is_some_and(|h| h.size >= req.size)
        {
            return Ok(i as u32);
        }
        // Capacity failure is not a hardware coverage skip.
        error = Error::Memory(req.size);
    }
    Err(error)
}

#[derive(Clone, Copy)]
enum Mapping {
    Initialize,
    Read,
    Write,
}

// Caller has waited for the last GPU use. Invalidate before a partial write
// to preserve neighboring bytes in the same atom. Never publish a read.
fn synchronize<T>(
    mapped: &mut T,
    mode: Mapping,
    invalidate: impl FnOnce(&mut T) -> Result<(), Error>,
    access: impl FnOnce(&mut T),
    flush: impl FnOnce(&mut T) -> Result<(), Error>,
) -> Result<(), Error> {
    if !matches!(mode, Mapping::Initialize) {
        invalidate(mapped)?;
    }
    access(mapped);
    if !matches!(mode, Mapping::Read) {
        flush(mapped)?;
    }
    Ok(())
}

impl Buffer {
    #[allow(unsafe_code)]
    fn destroy(&self, d: &ash::Device) {
        // SAFETY: private owner consumes once after retirement or failed creation, never mapped.
        unsafe {
            d.destroy_buffer(self.raw, None);
            d.free_memory(self.memory, None)
        }
    }
    fn check(&self, offset: u64, size: u64) -> Result<(), Error> {
        if offset.checked_add(size).is_none_or(|end| end > self.size) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    fn mapped_range(&self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    }
    // Map the whole dedicated allocation so both ends satisfy nonCoherentAtomSize.
    #[allow(unsafe_code)]
    fn access(
        &self,
        d: &ash::Device,
        offset: u64,
        size: u64,
        mode: Mapping,
        op: impl FnOnce(&mut [u8]),
    ) -> Result<(), Error> {
        self.check(offset, size)?;
        let ranges = [self.mapped_range()];
        // SAFETY: dedicated host-visible allocation. Caller holds exclusive device
        // access after its last GPU use. No other mapping or outstanding CPU slice.
        let map =
            || unsafe { d.map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        #[cfg(not(pragma_speed))]
        let mut p = map()?;
        #[cfg(pragma_speed)]
        let mut p = match self.mapped.load(std::sync::atomic::Ordering::Relaxed) {
            0 => map()?,
            address => std::ptr::with_exposed_provenance_mut(address),
        };
        #[cfg(pragma_speed)]
        if crate::speed::on("stay-mapped") {
            // Freeing the memory unmaps it.
            self.mapped
                .store(p.expose_provenance(), std::sync::atomic::Ordering::Relaxed);
        }
        let result = synchronize(
            &mut p,
            mode,
            |_| {
                // SAFETY: entire mapped allocation, aligned start and allocation end.
                unsafe { d.invalidate_mapped_memory_ranges(&ranges) }.map_err(Error::from)
            },
            |ptr| {
                // SAFETY: checked range in a buffer of at most isize::MAX bytes (`max_buffer_size`). The only first
                // access is zero initialization (performed before constructing a slice).
                unsafe {
                    if matches!(mode, Mapping::Initialize) {
                        (*ptr).cast::<u8>().write_bytes(0, self.size as usize)
                    }
                    op(std::slice::from_raw_parts_mut(
                        (*ptr).cast::<u8>().add(offset as usize),
                        size as usize,
                    ));
                }
            },
            |_| {
                #[cfg(test)]
                if matches!(mode, Mapping::Write) && fault(Fault::Flush).is_err() {
                    return Err(Error::Flush(-1));
                }
                // SAFETY: CPU borrow ended, flush full mapping before unmapping and queue access.
                unsafe { d.flush_mapped_memory_ranges(&ranges) }.map_err(|e| match mode {
                    Mapping::Write => Error::Flush(e.as_raw()),
                    _ => Error::from(e),
                })
            },
        );
        if !crate::speed::on("stay-mapped") {
            // SAFETY: successful map paired on both success and driver error, no escaped slices.
            unsafe { d.unmap_memory(self.memory) };
        }
        result
    }
}

impl Device {
    /// Whether this epoch has ended.
    pub fn is_lost(&self) -> bool {
        self.lost
    }
    /// See [`Adapter::image_load_guard`].
    pub fn image_load_guard(&self) -> crate::ImageLoadGuard {
        self.adapter.image_load_guard()
    }
    /// See [`Adapter::guards`].
    pub fn guards(&self) -> crate::Guards {
        self.adapter.guards()
    }
    /// End this device epoch for recovery tests.
    pub fn lose(&mut self) {
        self.lost = true;
        // Compilations that have not begun would be for nothing.
        self.gate.close();
    }
    fn run<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, Error>) -> Result<T, Error> {
        if self.lost {
            return Err(Error::Lost);
        }
        let r = f(self);
        if matches!(r, Err(Error::Lost | Error::Flush(_))) {
            self.lose();
        }
        r
    }
    /// Create a zeroed dedicated transfer buffer. IDs are never recycled.
    pub fn allocate(&mut self, size: u64) -> Result<u64, Error> {
        self.allocate_with(size, false, false).map(|(id, _)| id)
    }

    fn allocate_with(
        &mut self,
        size: u64,
        non_coherent: bool,
        storage: bool,
    ) -> Result<(u64, u32), Error> {
        self.allocate_profile(size, non_coherent, storage, false)
    }
    fn allocate_profile(
        &mut self,
        size: u64,
        non_coherent: bool,
        storage: bool,
        graphics: bool,
    ) -> Result<(u64, u32), Error> {
        let mut usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        if storage {
            usage |= vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        if graphics {
            usage |= vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER;
        }
        let place = Place::Mapped {
            non_coherent,
            host_read: false,
        };
        self.allocate_flags(size, usage, place)
    }
    fn allocate_flags(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        place: Place,
    ) -> Result<(u64, u32), Error> {
        self.run(|d| {
            if size == 0 || size > limits::max_buffer_size(d.adapter.max_alloc) {
                return Err(Error::Memory(size));
            }
            d.check_count()?;
            d.buffers.try_reserve(1).map_err(|_| Error::Memory(size))?;
            if matches!(place, Place::Unmapped { .. }) {
                d.wait_room()?;
            }
            let id = next_id(&NEXT)?;
            let (mut b, index) = d.make_buffer(size, usage, place, true)?;
            if b.home.memory == BufferMemory::Device {
                d.stage_zeros(&mut b, id);
            }
            d.accounts.take(b.heap, b.bytes);
            d.buffers.insert(id, b);
            Ok((id, index))
        })
    }
    /// One more allocation stays within the device's count: every buffer and texture has one.
    pub(super) fn check_count(&self) -> Result<(), Error> {
        let limit = self
            .adapter
            .props
            .limits
            .max_memory_allocation_count
            .min(4096);
        if self.allocation_count() >= limit as usize {
            return Err(Error::Limit {
                limit: "live_memory_allocations",
                requested: u64::from(limit).saturating_add(1),
                max: limit.into(),
            });
        }
        Ok(())
    }
    /// A buffer with its own memory, zeroed unless it lives in memory of the device. If it is
    /// `bounded`, the limits of the heaps hold for it. The caller checked size and count and
    /// keeps the accounts.
    #[allow(unsafe_code)]
    fn make_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        place: Place,
        bounded: bool,
    ) -> Result<(Buffer, u32), Error> {
        // Fills work on whole words.
        let whole = size
            .checked_next_multiple_of(4)
            .ok_or(Error::Memory(size))?;
        let info = vk::BufferCreateInfo::default().size(whole).usage(usage);
        // SAFETY: valid nonempty exclusive buffer on this device. All failures below destroy it.
        let raw = unsafe { self.raw.create_buffer(&info, None) }?;
        let mut b = Buffer {
            raw,
            memory: vk::DeviceMemory::null(),
            size,
            bytes: 0,
            heap: 0,
            last: 0,
            dead: false,
            usage,
            home: Home {
                memory: BufferMemory::Host,
                cached: false,
            },
            waiting: Default::default(),
            #[cfg(pragma_speed)]
            mapped: Default::default(),
        };
        let init = (|| {
            // SAFETY: newly created unbound buffer from this device.
            let req = unsafe { self.raw.get_buffer_memory_requirements(raw) };
            let table = &self.adapter.memory;
            let homes = match place {
                Place::Mapped {
                    non_coherent,
                    host_read,
                } => [
                    Some((memory_type(table, req, non_coherent, host_read)?, b.home)),
                    None,
                ],
                Place::Unmapped { host_read } => {
                    staging::homes(table, req, host_read, staging::share())
                }
            };
            if req.size > self.adapter.max_alloc {
                return Err(Error::Memory(size));
            }
            let mut index = None;
            for (n, home) in homes.into_iter().flatten() {
                // The second home is for a driver without memory, not for a full account.
                let heap = memory::heap_of(table, n);
                if bounded {
                    self.accounts.check(heap, req.size)?;
                }
                let alloc = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(n);
                #[cfg(test)]
                if home.memory != BufferMemory::Host && fault(Fault::DeviceMemory).is_err() {
                    continue;
                }
                // SAFETY: checked compatible memory type, allocation size, count and heap.
                match unsafe { self.raw.allocate_memory(&alloc, None) } {
                    Ok(memory) => {
                        (b.memory, b.home, b.heap, index) = (memory, home, heap, Some(n));
                        break;
                    }
                    Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) => {}
                    Err(e) => return Err(e.into()),
                }
            }
            let index = index.ok_or(Error::Memory(size))?;
            b.bytes = req.size;
            // SAFETY: offset zero satisfies alignment, dedicated allocation covers requirements.
            unsafe { self.raw.bind_buffer_memory(raw, b.memory, 0) }?;
            #[cfg(test)]
            fault(Fault::Bound)?;
            if b.home.memory != BufferMemory::Device {
                b.access(&self.raw, 0, size, Mapping::Initialize, |_| {})?;
            }
            Ok::<_, Error>(index)
        })();
        match init {
            Ok(index) => Ok((b, index)),
            Err(e) => {
                b.destroy(&self.raw);
                Err(e)
            }
        }
    }
    fn get(&self, id: u64) -> Result<&Buffer, Error> {
        self.buffers
            .get(&id)
            .filter(|b| !b.dead)
            .ok_or(Error::ForeignOwner)
    }
    /// Invalidate immediately and free after the last submission.
    pub fn release(&mut self, id: u64) {
        // The indirect scratch belongs to the translator.
        if self.dispatch.is_scratch(id) {
            return;
        }
        if let Some(b) = self.buffers.get_mut(&id) {
            b.dead = true
        }
        // Loss can leave the fate of the last attempted submit unknown.
        // Keep its dependencies until device teardown.
        if !self.lost {
            self.retire()
        }
    }
    fn retire(&mut self) {
        self.buffers.retain(|_, b| {
            if !b.dead || b.last > self.completed {
                return true;
            }
            self.accounts.give(b.heap, b.bytes);
            b.destroy(&self.raw);
            false
        })
    }
    fn ready(&mut self, id: u64, offset: u64, size: u64) -> Result<(), Error> {
        let b = self.get(id)?;
        b.check(offset, size)?;
        if b.last > self.completed {
            self.poll(Some(b.last))?;
        }
        Ok(())
    }
    /// Write before the next submission's commands and after everything submitted so far. A
    /// buffer the host cannot reach now takes the bytes through staging: they are copied by
    /// the next submission, without waiting. A buffer in memory of the host waits for its
    /// last use. A write that fails for want of staging memory may have written a prefix, if
    /// it is longer than a staging block (4 MiB).
    pub fn write(&mut self, id: u64, offset: u64, data: &[u8]) -> Result<(), Error> {
        self.run(|d| d.write_inner(id, offset, data))
    }
    /// Read what every write and submission so far leaves in the range; waits for them.
    pub fn read(&mut self, id: u64, offset: u64, size: u64) -> Result<Vec<u8>, Error> {
        self.run(|d| d.read_inner(id, offset, size))
    }
    /// Query completion or wait for an accepted index.
    #[allow(unsafe_code)]
    pub fn poll(&mut self, wait: Option<u64>) -> Result<u64, Error> {
        self.settle_pipelines();
        self.run(|d| {
            if let Some(n) = wait {
                if n > d.submitted {
                    return Err(Error::Invalid);
                }
                if n > d.completed {
                    let sem = [d.semaphore];
                    let values = [n];
                    let info = vk::SemaphoreWaitInfo::default()
                        .semaphores(&sem)
                        .values(&values);
                    // SAFETY: only wait on an accepted signal from this live device. Arrays live through wait.
                    unsafe { d.raw.wait_semaphores(&info, u64::MAX) }?;
                }
            }
            // SAFETY: private timeline, signaled only by this queue.
            d.completed = unsafe { d.raw.get_semaphore_counter_value(d.semaphore) }?;
            d.retire();
            d.retire_objects();
            d.retire_images();
            Ok(d.completed)
        })
    }
    fn range(&self, id: u64, offset: u64, size: u64) -> Result<vk::Buffer, Error> {
        if size == 0 || (offset | size) & 3 != 0 {
            return Err(Error::Invalid);
        }
        let b = self.get(id)?;
        b.check(offset, size)?;
        Ok(b.raw)
    }
    /// Validate every command before recording. Commit last-use indices only on success.
    pub fn submit(&mut self, ops: &[Transfer], index: u64) -> Result<(), Error> {
        self.run(|d| d.execute(ops, index))
    }
    #[allow(unsafe_code)]
    fn execute(&mut self, ops: &[Transfer], index: u64) -> Result<(), Error> {
        if self.submitted.checked_add(1) != Some(index) {
            return Err(Error::Invalid);
        }
        for &op in ops {
            match op {
                Transfer::Copy(a, x, b, y, n) => {
                    if a == b {
                        return Err(Error::Invalid);
                    }
                    self.range(a, x, n)?;
                    self.range(b, y, n)?;
                }
                Transfer::Clear(a, x, n) => {
                    self.range(a, x, n)?;
                }
            }
        }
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
        let cmd = slot.cmd;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: exclusive slot after its timeline signal, reset discards any failed recording.
        // The staged copies go first; `staged_sent` below learns of an accepted submission.
        unsafe {
            self.raw
                .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
            self.raw.begin_command_buffer(cmd, &begin)?;
            self.record_staged(cmd)?;
        }
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let access = vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(access)
            .dst_access_mask(access)];
        for &op in ops {
            // SAFETY: recording outside passes on transfer-capable queue. Whole-memory
            // dependency covers RAW, WAR and WAW including earlier submits. Ranges were
            // checked above, buffers distinct and bound, retained through the signal.
            unsafe {
                self.raw.cmd_pipeline_barrier(
                    cmd,
                    transfer,
                    transfer,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                match op {
                    Transfer::Copy(a, x, b, y, n) => self.raw.cmd_copy_buffer(
                        cmd,
                        self.get(a)?.raw,
                        self.get(b)?.raw,
                        &[vk::BufferCopy {
                            src_offset: x,
                            dst_offset: y,
                            size: n,
                        }],
                    ),
                    Transfer::Clear(a, x, n) => {
                        self.raw.cmd_fill_buffer(cmd, self.get(a)?.raw, x, n, 0)
                    }
                }
            }
        }
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::HOST_WRITE)];
        let values = [index];
        let signals = [self.semaphore];
        let commands = [cmd];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let info = vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        let slot = self.slots.get_mut(at).ok_or(Error::Invalid)?;
        // SAFETY: publish transfer writes before host access. Single exclusive queue,
        // executable primary, matching signal arrays, strictly increasing value.
        unsafe {
            self.raw.cmd_pipeline_barrier(
                cmd,
                transfer,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &host,
                &[],
                &[],
            );
            self.raw.end_command_buffer(cmd)?;
            #[cfg(test)]
            fault(Fault::Submit)?;
            self.raw
                .queue_submit(self.raw.queue().raw, &[info], vk::Fence::null())?;
        }
        slot.until = index;
        self.submitted = index;
        self.staged_sent(index);
        for &op in ops {
            let (a, b) = match op {
                Transfer::Copy(a, _, b, _, _) => (a, b),
                Transfer::Clear(a, _, _) => (a, a),
            };
            for id in [a, b] {
                if let Some(buf) = self.buffers.get_mut(&id) {
                    buf.last = index
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    Pool,
    Bound,
    Flush,
    Submit,
    FirstWait,
    SecondWait,
    DeviceDrain,
    ScanPipeline,
    ScanDelay,
    ScanPoll,
    /// The driver loses the device while it compiles a pipeline.
    Pipeline,
    /// The driver has no device memory left.
    DeviceMemory,
    Staging,
    Lane,
    LaneWait,
    /// The driver has no memory for another descriptor pool.
    Descriptors,
    /// Nor for another set in one.
    DescriptorSet,
    /// The queue of a retired swapchain cannot be drained.
    ChainDrain,
}
#[cfg(test)]
thread_local! { static FAILURE:std::cell::Cell<Option<Fault>>=const{std::cell::Cell::new(None)}; }
#[cfg(test)]
fn fault(site: Fault) -> Result<(), Error> {
    if FAILURE.get() == Some(site) {
        FAILURE.set(None);
        return Err(Error::Memory(0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_selection() -> Result<(), Error> {
        use vk::MemoryPropertyFlags as F;
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            memory_heap_count: 1,
            ..Default::default()
        };
        props.memory_heaps.first_mut().ok_or(Error::Invalid)?.size = 64;
        for (t, flags) in props.memory_types.iter_mut().zip([
            F::HOST_COHERENT,
            F::DEVICE_COHERENT_AMD,
            F::empty(),
            F::empty(),
        ]) {
            t.property_flags = flags | F::HOST_VISIBLE;
        }
        let mut req = vk::MemoryRequirements {
            size: 64,
            memory_type_bits: 0b1011,
            ..Default::default()
        };
        assert_eq!(memory_type(&props, req, false, false)?, 0);
        assert_eq!(memory_type(&props, req, true, false)?, 3);
        req.memory_type_bits = 0b0011;
        assert!(matches!(
            memory_type(&props, req, true, false),
            Err(Error::MemoryType { .. })
        ));
        req.memory_type_bits = 0b0100;
        req.size = 65;
        assert!(matches!(
            memory_type(&props, req, true, false),
            Err(Error::Memory(65))
        ));
        Ok(())
    }

    /// Memory the host reads prefers a cached type; anything that rules one out falls back
    /// to the choice made for every other allocation.
    #[test]
    fn host_read_memory_prefers_cached() -> Result<(), Error> {
        use vk::MemoryPropertyFlags as F;
        let table = |types: &[(F, u32)], cached_heap: u64| {
            let mut props = vk::PhysicalDeviceMemoryProperties {
                memory_type_count: types.len() as u32,
                memory_heap_count: 2,
                ..Default::default()
            };
            for (heap, size) in props.memory_heaps.iter_mut().zip([64, cached_heap]) {
                heap.size = size;
            }
            for (t, (flags, heap)) in props.memory_types.iter_mut().zip(types) {
                t.property_flags = *flags;
                t.heap_index = *heap;
            }
            props
        };
        let mut req = vk::MemoryRequirements {
            size: 64,
            memory_type_bits: 0b11,
            ..Default::default()
        };
        let plain = F::HOST_VISIBLE | F::HOST_COHERENT;
        let cached = plain | F::HOST_CACHED;
        // Present: taken for reads only.
        let present = table(&[(plain, 0), (cached, 1)], 64);
        assert_eq!(memory_type(&present, req, false, true)?, 1);
        assert_eq!(memory_type(&present, req, false, false)?, 0);
        // Absent.
        let absent = table(&[(plain, 0), (plain, 1)], 64);
        assert_eq!(memory_type(&absent, req, false, true)?, 0);
        // Excluded by the type bits.
        req.memory_type_bits = 0b01;
        assert_eq!(memory_type(&present, req, false, true)?, 0);
        req.memory_type_bits = 0b11;
        // Its heap is too small.
        let small = table(&[(plain, 0), (cached, 1)], 63);
        assert_eq!(memory_type(&small, req, false, true)?, 0);
        // Cached but not host visible, and cached of an excluded kind.
        let hidden = table(&[(plain, 0), (F::HOST_CACHED, 1)], 64);
        assert_eq!(memory_type(&hidden, req, false, true)?, 0);
        let protected = table(&[(plain, 0), (cached | F::PROTECTED, 1)], 64);
        assert_eq!(memory_type(&protected, req, false, true)?, 0);
        // The non-coherent probe still gets a non-coherent type, cached when there is one.
        let probe = table(
            &[(F::HOST_VISIBLE, 0), (F::HOST_VISIBLE | F::HOST_CACHED, 1)],
            64,
        );
        assert_eq!(memory_type(&probe, req, true, true)?, 1);
        assert_eq!(memory_type(&probe, req, true, false)?, 0);
        Ok(())
    }

    struct Atom {
        cpu: [u8; 8],
        gpu: [u8; 8],
        trace: Vec<&'static str>,
    }
    impl Atom {
        fn invalidate(&mut self) -> Result<(), Error> {
            self.trace.push("invalidate");
            self.cpu = self.gpu;
            Ok(())
        }
        fn flush(&mut self) -> Result<(), Error> {
            self.trace.push("flush");
            self.gpu = self.cpu;
            Ok(())
        }
    }

    #[test]
    fn visibility_across_partial_writes() -> Result<(), Error> {
        let mut atom = Atom {
            cpu: [1; 8],
            gpu: [2; 8],
            trace: Vec::new(),
        };
        synchronize(
            &mut atom,
            Mapping::Initialize,
            Atom::invalidate,
            |a| a.cpu.fill(0),
            Atom::flush,
        )?;
        assert_eq!(atom.gpu, [0; 8]);
        assert_eq!(atom.trace, ["flush"]);
        atom.trace.clear();
        // GPU has replaced the entire atom since the last CPU mapping.
        atom.gpu = [1, 2, 3, 4, 5, 6, 7, 8];
        synchronize(
            &mut atom,
            Mapping::Write,
            Atom::invalidate,
            |a| {
                a.trace.push("write");
                if let Some(part) = a.cpu.get_mut(3..5) {
                    part.fill(9)
                }
            },
            Atom::flush,
        )?;
        assert_eq!(atom.gpu, [1, 2, 3, 9, 9, 6, 7, 8]);
        assert_eq!(atom.trace, ["invalidate", "write", "flush"]);
        atom.trace.clear();
        atom.gpu.fill(42);
        synchronize(
            &mut atom,
            Mapping::Read,
            Atom::invalidate,
            |a| assert_eq!(a.cpu, [42; 8]),
            Atom::flush,
        )?;
        assert_eq!(atom.trace, ["invalidate"]);
        let failed = synchronize(
            &mut atom,
            Mapping::Write,
            |_| Err(Error::Lost),
            |a| a.cpu.fill(3),
            Atom::flush,
        );
        assert!(matches!(failed, Err(Error::Lost)));
        assert_eq!(atom.cpu, [42; 8]);
        assert_eq!(atom.trace, ["invalidate"]);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan 1.2, reports SKIP when no eligible non-coherent type exists"]
    fn non_coherent_hardware() -> Result<(), Error> {
        use vk::MemoryPropertyFlags as F;
        let mut exercised = false;
        let mut missing = Error::Unavailable;
        for a in crate::Loader::load()?.try_adapters()? {
            let mut d = a.open()?;
            let (src, index) = match d.allocate_with(64, true, false) {
                Err(e @ Error::MemoryType { .. }) => {
                    assert!(d.buffers.is_empty());
                    assert_eq!(d.accounts.total(), 0);
                    eprintln!("SKIP {a:?}: {e}");
                    missing = e;
                    continue;
                }
                r => r?,
            };
            let (dst, other) = d.allocate_with(64, true, false)?;
            for i in [index, other] {
                let ty = a
                    .memory
                    .memory_types
                    .get(i as usize)
                    .ok_or(Error::Invalid)?;
                assert!(ty.property_flags.contains(F::HOST_VISIBLE));
                assert!(!ty.property_flags.contains(F::HOST_COHERENT));
                eprintln!(
                    "{a:?}: allocated type={i} heap={} flags={:#x} HOST_VISIBLE=true HOST_COHERENT=false atom={}",
                    ty.heap_index,
                    ty.property_flags.as_raw(),
                    a.props.limits.non_coherent_atom_size
                );
            }
            d.write(src, 0, &[7; 64])?;
            d.submit(&[Transfer::Copy(src, 0, dst, 0, 64)], 1)?;
            // No intervening host read. Neighbors must survive the full-atom flush.
            d.write(dst, 3, &[9; 2])?;
            d.submit(&[Transfer::Copy(dst, 0, src, 0, 64)], 2)?;
            assert_eq!(
                d.read(src, 0, 64)?,
                [&[7; 3][..], &[9; 2], &[7; 59]].concat()
            );
            eprintln!("VERIFIED non-coherent GPU round trip on {a:?}");
            exercised = true;
        }
        if !exercised && std::env::var_os("PRAGMA_RHI_REQUIRE_NON_COHERENT").is_some() {
            return Err(missing);
        }
        Ok(())
    }

    #[test]
    fn allocation_ids_never_wrap() {
        let ids = AtomicU64::new(u64::MAX - 1);
        assert_eq!(next_id(&ids).ok(), Some(u64::MAX - 1));
        assert!(next_id(&ids).is_err());
        assert_eq!(ids.load(Ordering::Relaxed), u64::MAX);
    }
    #[test]
    fn checked_ranges() {
        let b = Buffer {
            raw: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 64,
            bytes: 64,
            heap: 0,
            last: 0,
            dead: false,
            usage: vk::BufferUsageFlags::empty(),
            home: Home {
                memory: BufferMemory::Host,
                cached: false,
            },
            waiting: Default::default(),
            #[cfg(pragma_speed)]
            mapped: Default::default(),
        };
        // Even a partial access uses whole atoms, including the final short one.
        let range = b.mapped_range();
        assert_eq!(range.offset, 0);
        assert_eq!(range.size, vk::WHOLE_SIZE);
        assert!(b.check(60, 4).is_ok());
        assert!(b.check(60, 5).is_err());
        assert!(b.check(u64::MAX, 1).is_err());
        assert!(matches!(
            Error::from(vk::Result::ERROR_DEVICE_LOST),
            Error::Lost
        ));
    }
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn rollback_and_retirement() -> Result<(), Error> {
        let a = crate::Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?;
        eprintln!("{a:?}");
        FAILURE.set(Some(Fault::Pool));
        assert!(matches!(a.open(), Err(Error::Memory(0))));
        let mut d = a.open()?;
        let mut other = a.open()?;
        FAILURE.set(Some(Fault::Bound));
        assert!(matches!(d.allocate(64), Err(Error::Memory(0))));
        assert_eq!(d.accounts.total(), 0);
        assert!(d.buffers.is_empty());
        assert!(
            d.allocate(limits::max_buffer_size(d.adapter.max_alloc).saturating_add(1))
                .is_err()
        );
        let id = d.allocate(64)?;
        assert!(matches!(other.read(id, 0, 4), Err(Error::ForeignOwner)));
        d.write(id, 0, &[7; 64])?;
        let op = Transfer::Clear(id, 4, 56);
        assert!(d.submit(&[op, Transfer::Clear(id, 64, 4)], 1).is_err());
        assert!(d.submit(&[op], 2).is_err());
        FAILURE.set(Some(Fault::Submit));
        assert!(matches!(d.submit(&[op], 1), Err(Error::Memory(0))));
        assert_eq!(d.submitted, 0);
        assert_eq!(d.get(id)?.last, 0);
        assert_eq!(d.read(id, 0, 64)?, [7; 64]);
        assert!(d.poll(Some(1)).is_err());
        d.submit(&[op], 1)?;
        d.write(id, 8, &[9; 4])?;
        assert_eq!(
            d.read(id, 0, 64)?,
            [&[7; 4][..], &[0; 4], &[9; 4], &[0; 48], &[7; 4]].concat()
        );
        for i in 2..=32 {
            d.submit(&[op], i)?;
        }
        assert_eq!(d.slots.len(), SLOTS);
        d.release(id);
        assert!(d.read(id, 0, 4).is_err());
        assert!(d.accounts.total() > 0);
        d.poll(Some(32))?;
        assert_eq!(d.accounts.total(), 0);
        assert!(matches!(
            d.run::<()>(|_| Err(Error::Lost)),
            Err(Error::Lost)
        ));
        assert!(matches!(d.poll(None), Err(Error::Lost)));
        assert!(!other.is_lost());
        let buffer = other.allocate(16)?;
        FAILURE.set(Some(Fault::Flush));
        assert!(matches!(
            other.write(buffer, 0, &[1; 4]),
            Err(Error::Flush(-1))
        ));
        assert!(matches!(other.allocate(16), Err(Error::Lost)));
        Ok(())
    }
}
