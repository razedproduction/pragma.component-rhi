//! Optional device features (DECISIONS.md #32).
//!
//! An adapter reports what it supports ([`Adapter::features`](crate::Adapter::features)); a
//! device enables a subset at creation
//! ([`Adapter::request_device_with_features`](crate::Adapter::request_device_with_features))
//! and validates every descriptor and command against **its** features, not the adapter's, so a
//! program tested without a feature behaves the same on a GPU that has it.

use bitflags::bitflags;

bitflags! {
    /// Optional capabilities a device may enable beyond WebGPU's core.
    ///
    /// The null adapter reports every feature: it validates the commands they add and has no
    /// hardware to lack them.
    ///
    /// ```
    /// use pragma_rhi::{DeviceDescriptor, Features, Instance, InstanceDescriptor};
    ///
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let wanted = Features::TEXTURE_COMPRESSION_BC | Features::TIMESTAMP_QUERY;
    /// let device = adapter.request_device_with_features(
    ///     &DeviceDescriptor::default(),
    ///     wanted & adapter.features(),
    /// )?;
    /// assert!(device.features().contains(Features::TIMESTAMP_QUERY));
    /// # Ok::<(), pragma_rhi::RhiError>(())
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct Features: u32 {
        /// BC1–BC7 compressed texture formats on 2D textures (desktop GPUs).
        const TEXTURE_COMPRESSION_BC = 1 << 0;
        /// ASTC LDR compressed texture formats on 2D textures (mobile and some desktop GPUs).
        const TEXTURE_COMPRESSION_ASTC = 1 << 1;
        /// Timestamp query sets and timestamp writes at the beginning and end of passes.
        const TIMESTAMP_QUERY = 1 << 2;
        /// [`CommandEncoder::write_timestamp`](crate::CommandEncoder::write_timestamp) between
        /// passes. Needs [`TIMESTAMP_QUERY`](Self::TIMESTAMP_QUERY).
        const TIMESTAMP_QUERY_INSIDE_ENCODERS = 1 << 3;
        /// `write_timestamp` inside render and compute passes. Needs
        /// [`TIMESTAMP_QUERY`](Self::TIMESTAMP_QUERY).
        const TIMESTAMP_QUERY_INSIDE_PASSES = 1 << 4;
        /// A non-zero first instance in the arguments of indirect draws.
        const INDIRECT_FIRST_INSTANCE = 1 << 5;
    }
}

impl Features {
    pub(crate) fn to_wgpu(self) -> wgpu::Features {
        let mut out = wgpu::Features::empty();
        for (ours, theirs) in MAP {
            if self.contains(ours) {
                out |= theirs;
            }
        }
        out
    }

    pub(crate) fn from_wgpu(features: wgpu::Features) -> Self {
        let mut out = Self::empty();
        for (ours, theirs) in MAP {
            if features.contains(theirs) {
                out |= ours;
            }
        }
        out
    }
}

const MAP: [(Features, wgpu::Features); 6] = [
    (
        Features::TEXTURE_COMPRESSION_BC,
        wgpu::Features::TEXTURE_COMPRESSION_BC,
    ),
    (
        Features::TEXTURE_COMPRESSION_ASTC,
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    ),
    (Features::TIMESTAMP_QUERY, wgpu::Features::TIMESTAMP_QUERY),
    (
        Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
        wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
    ),
    (
        Features::TIMESTAMP_QUERY_INSIDE_PASSES,
        wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
    ),
    (
        Features::INDIRECT_FIRST_INSTANCE,
        wgpu::Features::INDIRECT_FIRST_INSTANCE,
    ),
];

#[cfg(test)]
mod tests {
    use super::Features;

    #[test]
    fn every_feature_round_trips_through_wgpu() {
        for feature in Features::all().iter() {
            assert_eq!(Features::from_wgpu(feature.to_wgpu()), feature);
        }
        assert_eq!(
            Features::from_wgpu(Features::all().to_wgpu()),
            Features::all()
        );
    }
}
