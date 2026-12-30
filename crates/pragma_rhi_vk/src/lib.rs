//! Safe loader boundary. The platform library search environment and Vulkan
//! installation must be trusted. Every GPU operation of the facade, headless or into windows.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
mod admit;
mod registry;
mod slang;
mod transfer;
#[cfg(test)]
#[path = "../../pragma_rhi/tests/common/window.rs"]
mod window;
pub use admit::{AdmittedModule, BufferGuard, Guards, ImageLoadGuard, Rejection, StageModule};
pub use registry::{Access, Interface, ModuleStage, Sampling, Scalar, Slot, TrustedModule};
pub use slang::{GoldenShaders, load_golden};
pub use slang::{ScanKernel, load_integer, load_scan};
pub use transfer::cache::{
    CacheError, CacheLoad, DriverCache, DriverCacheConfig, DriverCacheReport, Reject,
};
pub use transfer::compute::{IntegerKernel, Tile, TileFeatures};
pub use transfer::dispatch::{
    BindingKind, BufferKind, BufferUse, Command, ComputeLimits, GroupEntry, GroupResource,
    INDIRECT_LIMIT, LayoutBinding, MAX_COMMANDS, MAX_GROUPS, MAX_INDIRECT, MAX_OBJECTS,
    MAX_OFFSETS, Stages, SubmitTimes,
};
pub use transfer::jobs::{PipelineBuild, PipelineJob};
pub use transfer::limits::DeviceLimits;
pub use transfer::memory::{AdapterMemory, MemoryBudget};
pub use transfer::present::{
    AlphaKind, Frame, Instance, PresentModeKind, Surface, SurfaceConfig, SurfaceFault,
    SurfaceSupport,
};
pub use transfer::render::{
    AspectOps, BlendComponentSpec, BlendFactor, BlendOp, ColorAttachmentSpec, ColorTargetSpec,
    DepthAttachmentSpec, DepthStateSpec, MAX_COLOR, MAX_INDIRECT_DRAWS, PassSpec,
    RenderPipelineSpec, StencilFaceSpec, StencilOp, Topology, VertexAttributeSpec,
    VertexBufferSpec, VertexFormat,
};
pub use transfer::staging::BufferMemory;
pub use transfer::texture::{
    Address, BufferLayout, Compare, Compression, FormatSupport, ImageKind, ImageUse, MAX_SAMPLERS,
    MAX_VIEWS, SampleKind, SamplerSpec, TexelFormat, TexturePoint, TextureSpec, ViewAspect,
    ViewKind, ViewSpec,
};
pub use transfer::timestamps::{MAX_TIMESTAMP_QUERIES, MAX_TIMESTAMP_SLOTS};
pub use transfer::{Adapter, Device, Transfer};
pub use transfer::{graphics, scan};

/// Native startup and transfer failures.
/// ```
/// use pragma_rhi_vk::{Error, Loader};
/// if let Err(Error::Loader(message)) = Loader::load() {
///     eprintln!("{message}");
/// }
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Missing library or entry point.
    #[error("the Vulkan library is missing, so no Vulkan driver is installed: {0}")]
    Loader(String),
    /// The loader failed its version query.
    #[error("Vulkan version query failed: {0}")]
    Query(i32),
    /// The provider requires Vulkan 1.2.
    #[error("unsupported Vulkan loader version {0:#x}")]
    Version(u32),
    /// An operation belongs to a different runtime.
    #[error("foreign Vulkan owner")]
    ForeignOwner,
    /// A native call failed.
    #[error("Vulkan error {0}")]
    Driver(i32),
    /// Completion could not be established. This epoch is closed.
    #[error("Vulkan queue wait failed ({0}), device epoch closed")]
    QueueWait(i32),
    /// Lost device epoch.
    #[error("Vulkan device lost")]
    Lost,
    /// The GPU did not finish within the device's wait limit, which is this long. The device is
    /// lost from now on. See [`Device::set_wait_limit`].
    #[error("the GPU did not finish within {0:?}, the limit of a wait, so its device is lost")]
    Hung(std::time::Duration),
    /// The driver or the system refused memory.
    #[error("Vulkan allocation failed for {0} bytes")]
    Memory(u64),
    /// An allocation would go over what the device may take of a heap; the driver was not asked.
    /// See [`MemoryBudget::limit`].
    #[error("an allocation of {bytes} bytes goes over the device's limit of {limit} bytes")]
    MemoryLimit {
        /// The size of the allocation.
        bytes: u64,
        /// What the device may allocate of that heap in all.
        limit: u64,
    },
    /// No eligible host-visible type for the buffer's memoryTypeBits.
    #[error(
        "no compatible host-visible type (bits {bits:#010x}, require non-coherent: {non_coherent})"
    )]
    MemoryType {
        /// Mask reported by the driver for this buffer.
        bits: u32,
        /// Whether coherent types were excluded.
        non_coherent: bool,
    },
    /// A host write failed to publish. The device epoch is closed.
    #[error("Vulkan memory flush failed ({0}), device epoch closed")]
    Flush(i32),
    /// Prepare the requested scan variant before submitting.
    #[error("scan variant is not prepared")]
    ScanUnprepared,
    /// Invalid transfer range, sequence or handle.
    #[error("invalid Vulkan transfer")]
    Invalid,
    /// Texture compression or sampled transfer support is absent.
    #[error("unsupported native texture format")]
    UnsupportedTile,
    /// Driver cache persistence failed. The in-memory cache is unaffected.
    #[error("driver cache persistence failed: {0}")]
    Cache(CacheError),
    /// A presentation call failed; the device is intact.
    #[error("surface: {0}")]
    Surface(SurfaceFault),
    /// A pipeline, bind group or dispatch does not match the reviewed interface of its module,
    /// or the layouts and bound resources of its pipeline.
    #[error("native interface mismatch: {0}")]
    Interface(&'static str),
    /// A descriptor or pipeline layout exceeds what the device allows.
    #[error("native layout exceeds the device: {0}")]
    Layout(&'static str),
    /// A pipeline needs more of something the device bounds than it has.
    #[error("native limit `{limit}` exceeded: requested {requested}, the maximum is {max}")]
    Limit {
        /// The name of the limit, in the facade's spelling.
        limit: &'static str,
        /// What the pipeline needs.
        requested: u64,
        /// What the device has.
        max: u64,
    },
    /// A texture, view, sampler or texture copy breaks a rule or a device limit.
    #[error("native texture: {0}")]
    Texture(&'static str),
    /// No suitable native adapter.
    #[error(
        "unavailable: no Vulkan driver, no device with Vulkan 1.2, timeline semaphores and a \
         queue for graphics and compute, or a feature this device lacks"
    )]
    Unavailable,
}

/// A loaded Vulkan 1.2 or newer runtime. No device support is implied.
/// ```
/// if let Ok(loader) = pragma_rhi_vk::Loader::load() {
///     let _ = loader.try_adapters();
/// }
/// ```
///
/// Callers cannot manufacture a loader or extract its dispatch table.
/// ```compile_fail
/// let loader = pragma_rhi_vk::Loader::load()?;
/// let raw = loader.entry;
/// # Ok::<(), pragma_rhi_vk::Error>(())
/// ```
pub struct Loader {
    entry: Arc<ash::Entry>,
}

impl core::fmt::Debug for Loader {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Loader").finish_non_exhaustive()
    }
}

/// Held while the Vulkan loader lists or changes its drivers, layers, instances and devices
/// (DECISIONS.md #89): it is one library with global tables for the whole process, and version
/// 1.4.341 crashed while one thread listed the devices of an instance and another loaded the
/// functions of a device of another instance. Vulkan allows both at once, so this is a
/// precaution against a loader's fault and nothing here rests on it. Calls through the tables
/// of a device do not enter the loader, so no path of a frame takes it.
///
/// Never held while anything is dropped that takes it: the last owner of an instance or of a
/// device.
fn loader_lock() -> MutexGuard<'static, ()> {
    static LOADER: Mutex<()> = Mutex::new(());
    // It guards no data, so a panic leaves nothing half done.
    LOADER.lock().unwrap_or_else(PoisonError::into_inner)
}

fn checked<T>(
    entry: Result<T, Error>,
    query: impl FnOnce(&T) -> Result<Option<u32>, Error>,
) -> Result<Arc<T>, Error> {
    let entry = entry?;
    let version = query(&entry)?.unwrap_or(ash::vk::API_VERSION_1_0);
    if ash::vk::api_version_variant(version) != 0 || version < ash::vk::API_VERSION_1_2 {
        return Err(Error::Version(version));
    }
    Ok(Arc::new(entry))
}

impl Loader {
    /// Load the platform runtime or return a loader, query or version error.
    #[allow(unsafe_code)]
    pub fn load() -> Result<Self, Error> {
        let _loader = loader_lock();
        // SAFETY: ash uses the fixed platform Vulkan library name and ABI.
        // We trust the system search path and library init/fini. Entry owns
        // the library and no symbol escapes it, including on early return.
        let entry = unsafe { ash::Entry::load() }.map_err(|e| Error::Loader(e.to_string()));
        checked(entry, |entry| {
            // SAFETY: the live entry pins the global function during this
            // synchronous query. Ash supplies valid exclusive output storage
            // and handles absent symbols. No instance or queue is involved.
            unsafe { entry.try_enumerate_instance_version() }.map_err(|e| Error::Query(e.as_raw()))
        })
        .map(|entry| Self { entry })
    }

    /// Create an instance that can present wherever the loader offers a window system.
    pub fn instance(&self) -> Result<Instance, Error> {
        transfer::instance(self.entry.clone())
    }

    /// The adapters of a new [`Instance`]; for headless work.
    pub fn try_adapters(&self) -> Result<Vec<Adapter>, Error> {
        self.instance()?.adapters()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn startup_failures() {
        assert!(matches!(
            checked::<()>(Err(Error::Loader("missing".into())), |_| Ok(None)),
            Err(Error::Loader(_))
        ));
        for version in [None, Some(vk::API_VERSION_1_1), Some(u32::MAX)] {
            assert!(matches!(
                checked(Ok(()), |_| Ok(version)),
                Err(Error::Version(_))
            ));
        }
        let entry = Arc::new(());
        assert!(matches!(
            checked(Ok(entry.clone()), |_| Err(Error::Query(-1))),
            Err(Error::Query(-1))
        ));
        assert_eq!(Arc::strong_count(&entry), 1);
    }

    /// Each step that enters the loader waits while another thread is in it.
    #[test]
    #[ignore = "Vulkan hardware"]
    fn steps_that_enter_the_loader_wait_for_each_other() {
        fn waits<T: Send + 'static>(name: &str, step: impl FnOnce() -> T + Send + 'static) -> T {
            let (done, finished) = std::sync::mpsc::channel();
            let held = loader_lock();
            let thread = std::thread::spawn(move || {
                let result = step();
                done.send(()).unwrap();
                result
            });
            let early = finished.recv_timeout(std::time::Duration::from_millis(50));
            drop(held);
            let result = thread.join().unwrap();
            assert!(early.is_err(), "{name} did not wait");
            result
        }
        let loader = waits("load", Loader::load).unwrap();
        let instance = waits("instance", move || loader.instance()).unwrap();
        let (instance, adapters) = waits("adapters", move || {
            let adapters = instance.adapters();
            (instance, adapters)
        });
        let adapter = adapters.unwrap().remove(0);
        let (adapter, device) = waits("open", move || {
            let device = adapter.open();
            (adapter, device)
        });
        let mut device = device.unwrap();
        // The paths of a frame do not enter it.
        let held = loader_lock();
        let id = device.allocate(16).unwrap();
        device.submit(&[Transfer::Clear(id, 0, 16)], 1).unwrap();
        device.poll(Some(1)).unwrap();
        device.memory_budget();
        drop(held);
        waits("drop of a device", move || drop(device));
        drop(instance);
        waits("drop of an instance", move || drop(adapter));
    }

    /// Instances, adapters and devices made and dropped on four threads, while a fifth goes on
    /// using a device. It has never failed without the lock either: it shows that the lock
    /// is not in the way of anything, not what the loader would do without it.
    #[test]
    #[ignore = "Vulkan hardware"]
    fn instances_of_several_threads() {
        const ROUNDS: usize = 12;
        let open = || Loader::load()?.try_adapters()?.remove(0).open();
        let work = |device: &mut Device, index| -> Result<(), Error> {
            let id = device.allocate(256)?;
            device.submit(&[Transfer::Clear(id, 0, 256)], index)?;
            device.poll(Some(index))?;
            device.release(id);
            Ok(())
        };
        let running = std::sync::atomic::AtomicUsize::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    struct Done<'a>(&'a std::sync::atomic::AtomicUsize);
                    impl Drop for Done<'_> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                    let _done = Done(&running);
                    for _ in 0..ROUNDS {
                        work(&mut open().unwrap(), 1).unwrap();
                    }
                });
            }
            let mut device = open().unwrap();
            let mut index = 0;
            while running.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                index += 1;
                work(&mut device, index).unwrap();
            }
        });
    }

    #[test]
    fn a_loader_without_drivers_has_no_adapters() {
        assert!(matches!(
            transfer::instance_error(vk::Result::ERROR_INCOMPATIBLE_DRIVER),
            Error::Unavailable
        ));
        // An older loader has another code for it: 1.2.176 on the GTX 650, with no driver file.
        assert!(matches!(
            transfer::instance_error(vk::Result::ERROR_INITIALIZATION_FAILED),
            Error::Unavailable
        ));
        // Other failures keep their code or type.
        assert!(matches!(
            transfer::instance_error(vk::Result::ERROR_LAYER_NOT_PRESENT),
            Error::Driver(-6)
        ));
        assert!(matches!(
            transfer::instance_error(vk::Result::ERROR_OUT_OF_HOST_MEMORY),
            Error::Memory(0)
        ));
    }
}
