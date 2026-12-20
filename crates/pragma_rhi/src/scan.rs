//! Headless scan and compaction on the owner thread.
//! ```no_run
//! # fn run(d:&mut pragma_rhi::Device, executor:&pragma_rhi::pragma_core::tasks::Executor)->Result<(),pragma_rhi::RhiError>{
//! use pragma_rhi::scan::{Request,Submission};
//! d.prepare_scan(executor,"install/slang".into(),"cache".into(),Request::default())?;
//! // On a later tick:
//! if let Submission::Queued(ticket)=d.submit_scan(Request::default(), &[4,3,7])? {
//!     // Normally keep the ticket for a future tick.
//!     if d.poll_scan(ticket)?.is_none() { d.cancel_scan(ticket)?; }
//! }
//! # Ok(()) }
//! ```
use crate::{
    Device, RhiError,
    backend::{DeviceBackend, native_error},
};
pub use pragma_rhi_vk::scan::{Capabilities, Output, Request, Ticket};
/// Only a native submission can produce shader results.
#[derive(Debug)]
#[must_use]
pub enum Submission {
    /// Null checked the request without executing it.
    Validated,
    /// Load this variant before simulation or use the CPU fallback.
    Unprepared,
    /// Both slots are occupied. Continue on CPU or retry later.
    Busy,
    /// Poll or cancel exactly once on the same device.
    Queued(Ticket),
}
impl Device {
    /// Query the available scan variants. Null advertises validation support only.
    pub fn scan_capabilities(&self) -> Capabilities {
        match &self.backend {
            DeviceBackend::Native(d) => d.scan_capabilities(),
            DeviceBackend::Null(_) => Capabilities {
                atomics: true,
                subgroup: true,
                timestamps: true,
            },
            #[cfg(feature = "wgpu")]
            DeviceBackend::Wgpu(_) => Capabilities::default(),
        }
    }
    /// Prepare one variant in both slots before simulation. Only the subgroup
    /// and timestamp flags matter. Returns compiler starts (zero on cache hits
    /// and Null). A timed preparation covers untimed submissions too.
    pub fn prepare_scan(
        &mut self,
        executor: &pragma_core::tasks::Executor,
        install: std::path::PathBuf,
        cache: std::path::PathBuf,
        req: Request,
    ) -> Result<u32, RhiError> {
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        req.validate(self.scan_capabilities(), 0)
            .map_err(native_error)?;
        match &mut self.backend {
            DeviceBackend::Null(_) => Ok(0),
            DeviceBackend::Native(d) => {
                let (kernel, starts) = executor
                    .unblock(move || pragma_rhi_vk::load_scan(&install, &cache, req.subgroup))
                    .wait()
                    .map_err(|e| RhiError::backend(e.to_string()))?
                    .map_err(|e| RhiError::backend(format!("scan.slang: {e}")))?;
                d.prepare_scan(&kernel, req.timestamps)
                    .map_err(native_error)?;
                Ok(starts)
            }
            #[cfg(feature = "wgpu")]
            DeviceBackend::Wgpu(_) => Err(RhiError::NativeUnsupported("scan")),
        }
    }
    /// Scan pipeline creation attempts on this device. Always zero on Null.
    pub fn scan_pipeline_builds(&self) -> u32 {
        if let DeviceBackend::Native(d) = &self.backend {
            d.scan_pipeline_builds()
        } else {
            0
        }
    }
    /// Scan at most 256 words. Never compiles shaders or creates pipelines.
    pub fn submit_scan(&mut self, req: Request, input: &[u32]) -> Result<Submission, RhiError> {
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        req.validate(self.scan_capabilities(), input.len())
            .map_err(native_error)?;
        match &mut self.backend {
            DeviceBackend::Native(d) => match d.submit_scan(req, input) {
                Err(pragma_rhi_vk::Error::ScanUnprepared) => Ok(Submission::Unprepared),
                other => Ok(other
                    .map_err(native_error)?
                    .map_or(Submission::Busy, Submission::Queued)),
            },
            DeviceBackend::Null(_) => Ok(Submission::Validated),
            #[cfg(feature = "wgpu")]
            DeviceBackend::Wgpu(_) => Err(RhiError::NativeUnsupported("scan")),
        }
    }
    /// Nonblocking, submission-specific poll. A completed ticket becomes stale.
    pub fn poll_scan(&mut self, t: Ticket) -> Result<Option<Output>, RhiError> {
        if let DeviceBackend::Native(d) = &mut self.backend {
            return d.poll_scan(t).map_err(native_error);
        }
        Err(RhiError::NativeUnsupported("scan ticket"))
    }
    /// Cancel a late result without releasing storage still owned by the GPU.
    pub fn cancel_scan(&mut self, t: Ticket) -> Result<(), RhiError> {
        if let DeviceBackend::Native(d) = &mut self.backend {
            return d.cancel_scan(t).map_err(native_error);
        }
        Err(RhiError::NativeUnsupported("scan ticket"))
    }
}
