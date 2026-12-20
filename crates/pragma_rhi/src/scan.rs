//! Headless scan and compaction on the owner thread.
//! ```no_run
//! # fn tick(d:&mut pragma_rhi::Device)->Result<(),pragma_rhi::RhiError>{
//! use pragma_rhi::scan::{Request,Submission};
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
    /// Scan at most 256 words. The first use of a variant builds pipelines.
    /// Warm up outside callbacks and latency-sensitive loops.
    pub fn submit_scan(&mut self, req: Request, input: &[u32]) -> Result<Submission, RhiError> {
        if self.is_lost() {
            return Err(RhiError::DeviceLost);
        }
        req.validate(self.scan_capabilities(), input.len())
            .map_err(native_error)?;
        match &mut self.backend {
            DeviceBackend::Native(d) => Ok(d
                .submit_scan(req, input)
                .map_err(native_error)?
                .map_or(Submission::Busy, Submission::Queued)),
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
