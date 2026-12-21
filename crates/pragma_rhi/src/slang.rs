//! Checked Slang startup for the single V2 compute variant.
//! The installation is trusted executable code. The cache is disposable.
use crate::{
    Device, DeviceFeatures, RhiError,
    backend::{DeviceBackend, native_error},
};
use pragma_core::tasks::Executor;
pub use pragma_rhi_vk::{IntegerKernel, Tile};
use std::path::PathBuf;
/// Required pipeline startup failed. An optional caller can select its CPU fallback.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
#[error("integer.slang compute main: {0}")]
pub struct StartupError(String);

/// Compile only on a miss. Pass the extracted distribution root and a
/// per-user cache directory. The second result counts compiler starts.
/// Call on the owner thread during loading.
/// ```no_run
/// # fn start(executor:&pragma_core::tasks::Executor)->Result<(),Box<dyn std::error::Error>>{
/// let (kernel, starts)=pragma_rhi::slang::prepare(executor,"install/slang".into(),"cache".into())?;
/// # Ok(()) }
/// ```
pub fn prepare(
    executor: &Executor,
    install: PathBuf,
    cache: PathBuf,
) -> Result<(IntegerKernel, u32), StartupError> {
    executor
        .unblock(move || pragma_rhi_vk::load_integer(&install, &cache))
        .wait()
        .map_err(|e| StartupError(e.to_string()))?
        .map_err(|e| StartupError(e.to_string()))
}
impl Device {
    /// Validate the storage binding on Null or run the checked tile on
    /// Native. Null returns no shader output. Requires binding zero.
    /// Request [`DeviceFeatures::TILE_BC1`] or [`DeviceFeatures::TILE_ASTC_4X4`]
    /// explicitly for compressed probes, including on Null.
    pub fn integer_tile(
        &mut self,
        k: &IntegerKernel,
        binding: u32,
        input: &[u8; 256],
        tile: Tile,
    ) -> Result<Option<Vec<u8>>, RhiError> {
        if binding != 0 {
            return Err(RhiError::NativeUnsupported("integer storage binding"));
        }
        let required = match tile {
            Tile::Rgba => DeviceFeatures::empty(),
            Tile::Bc1 => DeviceFeatures::TILE_BC1,
            Tile::Astc => DeviceFeatures::TILE_ASTC_4X4,
        };
        if !self.features().contains(required) {
            return Err(RhiError::UnsupportedFeatures(required));
        }
        match &mut self.backend {
            DeviceBackend::Null(d) if d.is_lost() => Err(RhiError::DeviceLost),
            DeviceBackend::Null(_) => Ok(None),
            DeviceBackend::Native(d) => {
                d.integer_tile(k, input, tile)
                    .map(Some)
                    .map_err(|e| match e {
                        pragma_rhi_vk::Error::UnsupportedTile => {
                            RhiError::NativeUnsupported("texture format")
                        }
                        other => native_error(other),
                    })
            }
            #[cfg(feature = "wgpu")]
            DeviceBackend::Wgpu(_) => Err(RhiError::NativeUnsupported("Slang")),
        }
    }
}
