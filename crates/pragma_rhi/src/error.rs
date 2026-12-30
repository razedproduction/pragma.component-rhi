//! The crate's error type.

use pragma_core::graph::GraphError;
use pragma_core::tasks::AsyncError;

use crate::handle::ResourceKind;
use crate::shader::ShaderStage;
use crate::surface::SurfaceError;

/// An error of an RHI operation.
///
/// New variants are added as the API grows (`#[non_exhaustive]`), so match with a `_` arm.
///
/// ```
/// use pragma_rhi::RhiError;
///
/// fn describe(err: &RhiError) -> String {
///     match err {
///         RhiError::DeviceLost => "recreate the device".to_owned(),
///         RhiError::OutOfMemory { bytes, .. } => format!("allocation of {bytes} bytes failed"),
///         _ => err.to_string(),
///     }
/// }
/// # let _ = describe;
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RhiError {
    /// The selected native provider does not implement this operation yet.
    #[error("unsupported native operation: {0}")]
    NativeUnsupported(&'static str),
    /// The native queue wait failed with this Vulkan result. Recreate the device.
    #[error("native queue wait failed ({0}), device epoch closed")]
    NativeQueueWait(i32),
    /// Requested capabilities missing on this adapter.
    #[error("unsupported device features: {0:?}")]
    UnsupportedFeatures(crate::DeviceFeatures),
    /// An allocation failed, in host memory (`try_reserve`) or in device memory.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// // A device that may hold 1 MiB, asked for 2.
    /// let mut device = adapter.with_memory_limit(1 << 20).request_device(&DeviceDescriptor::default())?;
    /// let desc = BufferDescriptor { label: None, size: 2 << 20, usage: BufferUsages::VERTEX };
    /// match device.create_buffer(&desc) {
    ///     // This crate's limit: wait for what was destroyed, destroy more, or raise it.
    ///     Err(RhiError::OutOfMemory { limit: Some(limit), .. }) => assert_eq!(limit, 1 << 20),
    ///     // The driver had no more: take a lower quality level.
    ///     Err(RhiError::OutOfMemory { .. }) => unreachable!(),
    ///     other => { other?; }
    /// }
    /// # Ok::<(), RhiError>(())
    /// ```
    #[error("out of memory while allocating {bytes} bytes{}", over(*.limit))]
    #[non_exhaustive]
    OutOfMemory {
        /// The size of the allocation that failed (`u64::MAX` when the size itself overflowed).
        bytes: u64,
        /// What the device may allocate of the memory in question, if that limit refused the
        /// allocation and the driver was not asked ([`MemoryBudget::limit`] or
        /// [`MemoryBudget::host_limit`]); `None` if the driver or the system had no memory.
        ///
        /// [`MemoryBudget::limit`]: crate::MemoryBudget::limit
        /// [`MemoryBudget::host_limit`]: crate::MemoryBudget::host_limit
        limit: Option<u64>,
    },
    /// The device was lost (driver reset, removal); every handle of it is now unusable and the
    /// engine has to create a new device.
    #[error("the device was lost")]
    DeviceLost,
    /// The GPU did not finish what it was given within [`Device::wait_limit`]: it hangs, and the
    /// driver did not reset it. The device is lost from now on
    /// ([`Device::is_lost`]), and every later call returns [`Self::DeviceLost`]; recover as from
    /// that. What the GPU may still use stays allocated until the process ends.
    ///
    /// [`Device::wait_limit`]: crate::Device::wait_limit
    /// [`Device::is_lost`]: crate::Device::is_lost
    #[error(
        "the GPU did not finish within {limit:?}, the wait limit of the device, which is now lost"
    )]
    #[non_exhaustive]
    GpuHung {
        /// How long the device waited.
        limit: core::time::Duration,
    },
    /// The handle refers to a resource that was destroyed (its slot may have been reused).
    #[error("stale {resource} handle: the resource was destroyed")]
    #[non_exhaustive]
    StaleHandle {
        /// The kind of the resource.
        resource: ResourceKind,
    },
    /// The handle was created by another device.
    #[error("the {resource} handle belongs to another device")]
    #[non_exhaustive]
    ForeignHandle {
        /// The kind of the resource.
        resource: ResourceKind,
    },
    /// A descriptor breaks a rule that does not depend on the device's limits.
    #[error("invalid {resource} descriptor: {reason}")]
    #[non_exhaustive]
    InvalidDescriptor {
        /// The kind of the resource being described.
        resource: ResourceKind,
        /// The rule that was broken.
        reason: &'static str,
    },
    /// A requested value is larger than the device's (or the adapter's) limit allows.
    #[error("limit `{limit}` exceeded: requested {requested}, the maximum is {max}")]
    #[non_exhaustive]
    LimitExceeded {
        /// The name of the limit, usually a field of [`Limits`](crate::Limits).
        limit: &'static str,
        /// The requested value.
        requested: u64,
        /// The largest allowed value.
        max: u64,
    },
    /// A requested alignment is smaller than the adapter's minimum or not a power of two.
    #[error(
        "limit `{limit}` is invalid: requested {requested}, it must be a power of two and at least {min}"
    )]
    #[non_exhaustive]
    LimitBelowMinimum {
        /// The name of the limit, a field of [`Limits`](crate::Limits).
        limit: &'static str,
        /// The requested value.
        requested: u64,
        /// The smallest allowed value.
        min: u64,
    },
    /// The resource cannot be destroyed while other resources depend on it: a texture with
    /// live views, a resource or layout used by a bind group, a bind group layout used by a
    /// pipeline layout, a pipeline layout used by a pipeline.
    #[error("the {resource} is still used by {dependents} other resources")]
    #[non_exhaustive]
    ResourceInUse {
        /// The kind of the resource.
        resource: ResourceKind,
        /// How many resources still depend on it.
        dependents: u32,
    },
    /// A shader module failed to parse or to validate.
    #[error("shader error: {message}")]
    #[non_exhaustive]
    Shader {
        /// What is wrong, as naga reports it.
        message: String,
    },
    /// A SPIR-V module was refused before or during translation, by a named rule: its size or
    /// structure on every provider, or the subset the native provider admits
    /// (`docs/architecture.md`, "Shader admission").
    #[error("shader module refused by rule `{rule}`: {message}")]
    #[non_exhaustive]
    ShaderRejected {
        /// The rule that refused the module, a stable short name such as `module-size`.
        rule: &'static str,
        /// What broke the rule.
        message: String,
    },
    /// A pipeline's shader does not fit the rest of its descriptor: a missing entry point, a
    /// binding missing from the pipeline layout or of another type, a vertex input without an
    /// attribute, a fragment output that does not fit its color target, a workgroup over the
    /// limits.
    #[error("{stage} shader interface mismatch: {message}")]
    #[non_exhaustive]
    ShaderInterface {
        /// The stage whose entry point does not fit.
        stage: ShaderStage,
        /// What does not fit.
        message: String,
    },
    /// A recorded command breaks a rule; the submission was rejected as a whole and nothing of
    /// it reached the backend.
    #[error("{}", command_message(.label.as_deref(), .command, .reason))]
    #[non_exhaustive]
    InvalidCommand {
        /// The label of the command buffer (the frame-graph task that recorded it).
        label: Option<String>,
        /// The command, as named by its encoder or pass method (`draw`, `copy_buffer_to_buffer`).
        command: &'static str,
        /// The rule that was broken.
        reason: String,
    },
    /// Uploads that waited for a submission ([`Device::upload_buffer`] and
    /// [`Device::upload_texture`]) could not be submitted and are gone: they are not tried again,
    /// so that they cannot stand in the way of every later submission. Nothing else is lost, and
    /// the command buffers of the call, if it had any, did not run. Upload the data once more.
    ///
    /// ```
    /// use pragma_rhi::{CommandBuffer, Device, RhiError};
    ///
    /// /// Submits a frame; `true` asks the caller to make its uploads and the frame again.
    /// fn frame(device: &mut Device, commands: &[CommandBuffer]) -> Result<bool, RhiError> {
    ///     match device.submit_ref(commands) {
    ///         Ok(_) => Ok(false),
    ///         Err(RhiError::UploadsDiscarded { uploads, reason, .. }) => {
    ///             eprintln!("{uploads} uploads are lost: {reason}");
    ///             Ok(true)
    ///         }
    ///         Err(error) => Err(error),
    ///     }
    /// }
    /// # let _ = frame;
    /// ```
    ///
    /// [`Device::upload_buffer`]: crate::Device::upload_buffer
    /// [`Device::upload_texture`]: crate::Device::upload_texture
    #[error("{uploads} pending uploads of {bytes} bytes were discarded: {reason}")]
    #[non_exhaustive]
    UploadsDiscarded {
        /// How many uploads are gone.
        uploads: usize,
        /// Their size in the upload belt.
        bytes: u64,
        /// Why they could not be submitted.
        reason: Box<RhiError>,
    },
    /// A surface operation failed — the swapchain is outdated or lost, the window is occluded —
    /// or the surface is not in the state the call needs.
    #[error("surface: {0}")]
    Surface(SurfaceError),
    /// The frame protocol was broken: [`Device::begin_frame`](crate::Device::begin_frame)
    /// twice, [`Device::end_frame`](crate::Device::end_frame) without a frame, a frame count
    /// out of range.
    #[error("frame: {reason}")]
    #[non_exhaustive]
    Frame {
        /// The rule that was broken.
        reason: &'static str,
    },
    /// A task on a pragma.core executor's blocking pool (a pipeline compilation, an
    /// asynchronous upload) did not finish: it was cancelled, it panicked, or the blocking pool
    /// refused it.
    #[error("blocking-pool task failed: {0}")]
    Task(AsyncError),
    /// The frame graph of a [`CommandGraph`](crate::CommandGraph) failed to build or to run:
    /// an unordered access conflict, a cycle, a missing resource, a panicking task.
    #[error("frame graph: {0}")]
    Graph(#[from] GraphError),
    /// The backend rejected an operation that passed `pragma_rhi`'s own validation, or failed
    /// to create a device. The message comes from the backend and is not stable.
    #[error("backend error: {message}")]
    #[non_exhaustive]
    Backend {
        /// The backend's description of the failure.
        message: String,
    },
}

impl From<SurfaceError> for RhiError {
    fn from(error: SurfaceError) -> Self {
        Self::Surface(error)
    }
}

/// The end of the message of [`RhiError::OutOfMemory`].
fn over(limit: Option<u64>) -> String {
    limit.map_or_else(String::new, |limit| {
        format!(": over the device's limit of {limit} bytes")
    })
}

impl RhiError {
    /// The driver or the system refused memory.
    pub(crate) const fn out_of_memory(bytes: u64) -> Self {
        Self::OutOfMemory { bytes, limit: None }
    }

    pub(crate) const fn frame(reason: &'static str) -> Self {
        Self::Frame { reason }
    }

    pub(crate) const fn invalid(resource: ResourceKind, reason: &'static str) -> Self {
        Self::InvalidDescriptor { resource, reason }
    }

    pub(crate) fn limit(
        limit: &'static str,
        requested: impl Into<u64>,
        max: impl Into<u64>,
    ) -> Self {
        Self::LimitExceeded {
            limit,
            requested: requested.into(),
            max: max.into(),
        }
    }

    pub(crate) fn backend(message: impl Into<String>) -> Self {
        Self::Backend {
            message: message.into(),
        }
    }
}

fn command_message(label: Option<&str>, command: &str, reason: &str) -> String {
    match label {
        Some(label) => format!("invalid command `{command}` in `{label}`: {reason}"),
        None => format!("invalid command `{command}`: {reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::RhiError;
    use crate::ResourceKind;

    #[test]
    fn messages_name_the_failure() {
        assert_eq!(
            RhiError::out_of_memory(64).to_string(),
            "out of memory while allocating 64 bytes"
        );
        assert_eq!(RhiError::DeviceLost.to_string(), "the device was lost");
        assert_eq!(
            RhiError::StaleHandle {
                resource: ResourceKind::TextureView
            }
            .to_string(),
            "stale texture view handle: the resource was destroyed"
        );
        assert_eq!(
            RhiError::limit("max_buffer_size", 10_u64, 4_u64).to_string(),
            "limit `max_buffer_size` exceeded: requested 10, the maximum is 4"
        );
    }
}
