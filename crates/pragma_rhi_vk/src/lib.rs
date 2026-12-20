//! Safe loader boundary. The platform library search environment and Vulkan
//! installation must be trusted. Device operations are unavailable in V0.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::sync::Arc;

/// Native startup failures.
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
    #[error("Vulkan loader unavailable: {0}")]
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
    /// This build cannot enumerate physical devices yet.
    #[error("native Vulkan adapter enumeration unavailable")]
    Unavailable,
}

/// A loaded Vulkan 1.2 or newer runtime. No device support is implied.
/// ```
/// if let Ok(loader) = pragma_rhi_vk::Loader::load() {
///     assert!(loader.try_adapters().is_err());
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

    /// Check enumeration availability. Always returns [`Error::Unavailable`] in V0.
    pub fn try_adapters(&self) -> Result<core::convert::Infallible, Error> {
        enumerate(&self.entry)
    }
}

// An operation pins its original owner. Reject a foreign target before
// dispatch, even if both runtimes came from the same system library.
struct Pending<T>(Arc<T>);

impl<T> Pending<T> {
    fn resolve<'a>(&'a self, target: &Arc<T>) -> Result<&'a T, Error> {
        if Arc::ptr_eq(&self.0, target) {
            Ok(&self.0)
        } else {
            Err(Error::ForeignOwner)
        }
    }
}

fn enumerate<T>(owner: &Arc<T>) -> Result<core::convert::Infallible, Error> {
    let pending = Pending(owner.clone());
    pending.resolve(owner)?;
    Err(Error::Unavailable)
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

    #[test]
    fn independent_owners_and_pending_references() -> Result<(), Error> {
        let open = || checked(Ok(()), |_| Ok(Some(vk::API_VERSION_1_2)));
        let first = open()?;
        let second = open()?;
        let pending = Pending(first.clone());
        assert!(pending.resolve(&first).is_ok());
        assert!(matches!(pending.resolve(&second), Err(Error::ForeignOwner)));
        assert!(matches!(enumerate(&second), Err(Error::Unavailable)));
        let weak = Arc::downgrade(&first);
        drop(first);
        assert!(weak.upgrade().is_some());
        drop(pending);
        assert!(weak.upgrade().is_none());
        Ok(())
    }
}
