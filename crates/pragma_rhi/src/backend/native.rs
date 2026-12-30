//! Facade descriptions translated to the native leaf's.

use core::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex, PoisonError};

use pragma_rhi_vk as vk;

use crate::binding::{BindingType, BufferBindingType, SamplerBindingType, TextureSampleType};
use crate::{
    AddressMode, CompareFunction, CompositeAlphaMode, Extent3d, FilterMode, PresentMode, RhiError,
    SamplerInfo, SurfaceCapabilities, SurfaceConfiguration, SurfaceError, TextureAspect,
    TextureDimension, TextureFormat, TextureInfo, TextureUsages, TextureViewDimension,
    TextureViewInfo,
};

/// The native device, with the pipelines nobody refers to any more.
#[derive(Debug)]
pub(crate) struct NativeDevice {
    device: Box<vk::Device>,
    unreferenced: Arc<Mutex<Vec<u64>>>,
    /// Another guard than the device's own, to compare them.
    #[cfg(test)]
    pub(super) guard: Option<vk::Guards>,
}

impl NativeDevice {
    /// What admission leaves to the device (DECISIONS.md #79 and #106).
    pub(super) fn guards(&self) -> vk::Guards {
        #[cfg(test)]
        if let Some(guard) = self.guard {
            return guard;
        }
        self.device.guards()
    }

    pub(crate) fn new(device: vk::Device) -> Self {
        Self {
            device: Box::new(device),
            unreferenced: Arc::default(),
            #[cfg(test)]
            guard: None,
        }
    }

    /// The reference for one creation of the leaf's pipeline `id`.
    pub(super) fn pipeline(&self, id: u64) -> NativePipeline {
        NativePipeline {
            id,
            hold: Arc::new(Hold {
                id,
                unreferenced: Arc::clone(&self.unreferenced),
            }),
        }
    }

    /// What is left to do for a pipeline the leaf has begun.
    pub(super) fn job(&self, (id, job): (u64, Option<vk::PipelineJob>)) -> NativeJob {
        NativeJob {
            job,
            pipeline: self.pipeline(id),
        }
    }

    /// Gives the leaf back the pipelines whose last reference is gone, and lets it learn
    /// which compilations have ended.
    pub(super) fn collect(&mut self) {
        let mut ids = self
            .unreferenced
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for id in ids.drain(..) {
            self.device.release_pipeline(id);
        }
        drop(ids);
        self.device.settle_pipelines();
    }
}

impl Deref for NativeDevice {
    type Target = vk::Device;
    fn deref(&self) -> &vk::Device {
        &self.device
    }
}

impl DerefMut for NativeDevice {
    fn deref_mut(&mut self) -> &mut vk::Device {
        &mut self.device
    }
}

/// A counted reference to a native pipeline: the pipeline table, the
/// pipeline cache and compilations on other threads each hold one (DECISIONS.md #73). The last
/// one to go leaves the id for [`NativeDevice::collect`], because only the device's owner may
/// talk to the leaf.
#[derive(Debug, Clone)]
pub(crate) struct NativePipeline {
    /// Beside the count, so that a draw reads it without following the reference.
    pub(super) id: u64,
    hold: Arc<Hold>,
}

impl NativePipeline {
    /// Whether there is another reference to the same creation.
    pub(super) fn shared(&self) -> bool {
        Arc::strong_count(&self.hold) > 1
    }
}

/// A pipeline on its way to another thread: its job, and a reference that gives it back when
/// nobody takes the result.
pub(crate) struct NativeJob {
    job: Option<vk::PipelineJob>,
    pipeline: NativePipeline,
}

impl NativeJob {
    /// Compiles, unless an equal pipeline exists. Blocks for as long as the driver takes.
    pub(super) fn run(self) -> Result<NativePipeline, RhiError> {
        if let Some(job) = self.job {
            job.run().map_err(super::native_error)?;
        }
        Ok(self.pipeline)
    }

    /// [`Self::run`], except that it leaves the result to an equal job that is compiling: then the
    /// second part is true.
    pub(super) fn run_unless_shared(self) -> Result<(NativePipeline, bool), RhiError> {
        let left = match self.job.map(vk::PipelineJob::run_unless_shared) {
            Some(Some(result)) => {
                result.map_err(super::native_error)?;
                false
            }
            Some(None) => true,
            None => false,
        };
        Ok((self.pipeline, left))
    }

    /// The compilation that equal jobs share, unless it is done.
    pub(super) fn build(&self) -> Option<vk::PipelineBuild> {
        self.job.as_ref().map(vk::PipelineJob::build)
    }
}

#[derive(Debug)]
struct Hold {
    id: u64,
    unreferenced: Arc<Mutex<Vec<u64>>>,
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.unreferenced
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(self.id);
    }
}

/// What both the rules and the device allow.
pub(super) fn format_capabilities(
    has: vk::FormatSupport,
    allowed: crate::FormatCapabilities,
) -> crate::FormatCapabilities {
    use crate::TextureUsages as U;
    let mut usages = U::empty();
    for (usage, on) in [
        (U::COPY_SRC | U::COPY_DST, has.copies),
        (U::TEXTURE_BINDING, has.sampled),
        (U::STORAGE_BINDING, has.storage),
        (U::RENDER_ATTACHMENT, has.attachment),
    ] {
        usages.set(usage, on);
    }
    crate::FormatCapabilities {
        usages: usages & allowed.usages,
        filterable: allowed.filterable && has.filterable,
        blendable: allowed.blendable && has.blendable,
        sample_counts: if has.four_samples {
            allowed.sample_counts
        } else if has.copies {
            &[1]
        } else {
            &[]
        },
    }
}

pub(super) const fn format(format: TextureFormat) -> vk::TexelFormat {
    use TextureFormat as F;
    use vk::TexelFormat as N;
    match format {
        F::R8Unorm => N::R8Unorm,
        F::Rg8Unorm => N::Rg8Unorm,
        F::Rgba8Unorm => N::Rgba8Unorm,
        F::Rgba8UnormSrgb => N::Rgba8UnormSrgb,
        F::Bgra8Unorm => N::Bgra8Unorm,
        F::Bgra8UnormSrgb => N::Bgra8UnormSrgb,
        F::R16Float => N::R16Float,
        F::Rgba16Float => N::Rgba16Float,
        F::R32Float => N::R32Float,
        F::Rg32Float => N::Rg32Float,
        F::Rgba32Float => N::Rgba32Float,
        F::R32Uint => N::R32Uint,
        F::R8Snorm => N::R8Snorm,
        F::R8Uint => N::R8Uint,
        F::R8Sint => N::R8Sint,
        F::Rg8Snorm => N::Rg8Snorm,
        F::Rg8Uint => N::Rg8Uint,
        F::Rg8Sint => N::Rg8Sint,
        F::R16Uint => N::R16Uint,
        F::R16Sint => N::R16Sint,
        F::Rg16Uint => N::Rg16Uint,
        F::Rg16Sint => N::Rg16Sint,
        F::Rg16Float => N::Rg16Float,
        F::R32Sint => N::R32Sint,
        F::Rg32Uint => N::Rg32Uint,
        F::Rg32Sint => N::Rg32Sint,
        F::Depth32Float => N::Depth32Float,
        F::Depth24Plus => N::Depth24Plus,
        F::Depth24PlusStencil8 => N::Depth24PlusStencil8,
        F::Bc1RgbaUnorm => N::Bc1RgbaUnorm,
        F::Bc1RgbaUnormSrgb => N::Bc1RgbaUnormSrgb,
        F::Bc2RgbaUnorm => N::Bc2RgbaUnorm,
        F::Bc2RgbaUnormSrgb => N::Bc2RgbaUnormSrgb,
        F::Bc3RgbaUnorm => N::Bc3RgbaUnorm,
        F::Bc3RgbaUnormSrgb => N::Bc3RgbaUnormSrgb,
        F::Bc4RUnorm => N::Bc4RUnorm,
        F::Bc4RSnorm => N::Bc4RSnorm,
        F::Bc5RgUnorm => N::Bc5RgUnorm,
        F::Bc5RgSnorm => N::Bc5RgSnorm,
        F::Bc6hRgbUfloat => N::Bc6hRgbUfloat,
        F::Bc6hRgbFloat => N::Bc6hRgbFloat,
        F::Bc7RgbaUnorm => N::Bc7RgbaUnorm,
        F::Bc7RgbaUnormSrgb => N::Bc7RgbaUnormSrgb,
        F::Astc4x4Unorm => N::Astc4x4Unorm,
        F::Astc4x4UnormSrgb => N::Astc4x4UnormSrgb,
    }
}

/// The formats of ours a surface may report; `None` for the rest.
const fn format_from_native(format: vk::TexelFormat) -> Option<TextureFormat> {
    use TextureFormat as F;
    use vk::TexelFormat as N;
    match format {
        N::Rgba8Unorm => Some(F::Rgba8Unorm),
        N::Rgba8UnormSrgb => Some(F::Rgba8UnormSrgb),
        N::Bgra8Unorm => Some(F::Bgra8Unorm),
        N::Bgra8UnormSrgb => Some(F::Bgra8UnormSrgb),
        N::Rgba16Float => Some(F::Rgba16Float),
        _ => None,
    }
}

fn image_use(usage: TextureUsages) -> vk::ImageUse {
    let has = |flag| usage.contains(flag);
    vk::ImageUse::new(
        has(TextureUsages::COPY_SRC),
        has(TextureUsages::COPY_DST),
        has(TextureUsages::TEXTURE_BINDING),
        has(TextureUsages::STORAGE_BINDING),
        has(TextureUsages::RENDER_ATTACHMENT),
    )
}

pub(crate) fn surface_capabilities(support: &vk::SurfaceSupport) -> SurfaceCapabilities {
    let mut usages = TextureUsages::empty();
    for (has, flag) in [
        (support.usage.copy_src, TextureUsages::COPY_SRC),
        (support.usage.copy_dst, TextureUsages::COPY_DST),
        (support.usage.sampled, TextureUsages::TEXTURE_BINDING),
        (support.usage.storage, TextureUsages::STORAGE_BINDING),
        (support.usage.attachment, TextureUsages::RENDER_ATTACHMENT),
    ] {
        usages.set(flag, has);
    }
    let mode = |mode: &vk::PresentModeKind| match mode {
        vk::PresentModeKind::Fifo => Some(PresentMode::Fifo),
        vk::PresentModeKind::FifoRelaxed => Some(PresentMode::FifoRelaxed),
        vk::PresentModeKind::Mailbox => Some(PresentMode::Mailbox),
        vk::PresentModeKind::Immediate => Some(PresentMode::Immediate),
        _ => None,
    };
    let alpha = |alpha: &vk::AlphaKind| match alpha {
        vk::AlphaKind::Opaque => Some(CompositeAlphaMode::Opaque),
        vk::AlphaKind::PreMultiplied => Some(CompositeAlphaMode::PreMultiplied),
        vk::AlphaKind::PostMultiplied => Some(CompositeAlphaMode::PostMultiplied),
        vk::AlphaKind::Inherit => Some(CompositeAlphaMode::Inherit),
        _ => None,
    };
    SurfaceCapabilities {
        formats: support
            .formats
            .iter()
            .filter_map(|f| format_from_native(*f))
            .collect(),
        present_modes: support.modes.iter().filter_map(mode).collect(),
        alpha_modes: support.alphas.iter().filter_map(alpha).collect(),
        usages,
        current_size: support.extent.map(|[width, height]| (width, height)),
    }
}

/// A configuration whose `Auto` modes are resolved.
pub(crate) fn surface_config(config: &SurfaceConfiguration) -> vk::SurfaceConfig {
    let mut native = vk::SurfaceConfig::new(
        format(config.format),
        image_use(config.usage),
        [config.width, config.height],
    );
    native.mode = match config.present_mode {
        PresentMode::Fifo | PresentMode::AutoVsync | PresentMode::AutoNoVsync => {
            vk::PresentModeKind::Fifo
        }
        PresentMode::FifoRelaxed => vk::PresentModeKind::FifoRelaxed,
        PresentMode::Immediate => vk::PresentModeKind::Immediate,
        PresentMode::Mailbox => vk::PresentModeKind::Mailbox,
    };
    native.alpha = match config.alpha_mode {
        CompositeAlphaMode::Opaque | CompositeAlphaMode::Auto => vk::AlphaKind::Opaque,
        CompositeAlphaMode::PreMultiplied => vk::AlphaKind::PreMultiplied,
        CompositeAlphaMode::PostMultiplied => vk::AlphaKind::PostMultiplied,
        CompositeAlphaMode::Inherit => vk::AlphaKind::Inherit,
    };
    native.latency = config.desired_maximum_frame_latency;
    native
}

pub(super) fn surface_error(fault: vk::SurfaceFault) -> RhiError {
    use vk::SurfaceFault as F;
    RhiError::Surface(match fault {
        F::Unsupported | F::QueueFamily => SurfaceError::Unsupported,
        F::Occluded => SurfaceError::Occluded,
        F::Outdated => SurfaceError::Outdated,
        F::Lost => SurfaceError::Lost,
        F::Timeout => SurfaceError::Timeout,
        F::OtherDevice => SurfaceError::OtherDevice,
        F::NotConfigured => SurfaceError::NotConfigured,
        F::FrameAcquired => SurfaceError::FrameAcquired,
        F::NoFrame | F::StaleFrame => SurfaceError::NoFrame,
        F::Configuration => SurfaceError::InvalidConfiguration(
            "the surface does not support the size, or the format with these usages",
        ),
        // The window's handles, a window others present to, a driver that never drains.
        other => return RhiError::backend(other.to_string()),
    })
}

pub(super) fn texture(info: &TextureInfo) -> vk::TextureSpec {
    let Extent3d {
        width,
        height,
        depth_or_array_layers,
    } = info.size;
    vk::TextureSpec::new(
        match info.dimension {
            TextureDimension::D1 => vk::ImageKind::D1,
            TextureDimension::D2 => vk::ImageKind::D2,
            TextureDimension::D3 => vk::ImageKind::D3,
        },
        format(info.format),
        [width, height, depth_or_array_layers],
        info.mip_level_count,
        info.sample_count,
        image_use(info.usage),
    )
}

const fn view_kind(dimension: TextureViewDimension) -> vk::ViewKind {
    match dimension {
        TextureViewDimension::D1 => vk::ViewKind::D1,
        TextureViewDimension::D2 => vk::ViewKind::D2,
        TextureViewDimension::D2Array => vk::ViewKind::D2Array,
        TextureViewDimension::Cube => vk::ViewKind::Cube,
        TextureViewDimension::CubeArray => vk::ViewKind::CubeArray,
        TextureViewDimension::D3 => vk::ViewKind::D3,
    }
}

pub(super) fn view(info: &TextureViewInfo) -> vk::ViewSpec {
    vk::ViewSpec::new(
        view_kind(info.dimension),
        match info.aspect {
            TextureAspect::All => vk::ViewAspect::All,
            TextureAspect::DepthOnly => vk::ViewAspect::Depth,
            TextureAspect::StencilOnly => vk::ViewAspect::Stencil,
        },
        [info.base_mip_level, info.mip_level_count],
        [info.base_array_layer, info.array_layer_count],
    )
}

pub(super) fn sampler(info: &SamplerInfo) -> vk::SamplerSpec {
    let linear = |filter| filter == FilterMode::Linear;
    vk::SamplerSpec::new(
        info.address_modes.map(|mode| match mode {
            AddressMode::ClampToEdge => vk::Address::ClampToEdge,
            AddressMode::Repeat => vk::Address::Repeat,
            AddressMode::MirrorRepeat => vk::Address::MirrorRepeat,
        }),
        [
            linear(info.mag_filter),
            linear(info.min_filter),
            linear(info.mipmap_filter),
        ],
        info.lod_clamp,
        info.compare.map(|compare| match compare {
            CompareFunction::Never => vk::Compare::Never,
            CompareFunction::Less => vk::Compare::Less,
            CompareFunction::Equal => vk::Compare::Equal,
            CompareFunction::LessEqual => vk::Compare::LessEqual,
            CompareFunction::Greater => vk::Compare::Greater,
            CompareFunction::NotEqual => vk::Compare::NotEqual,
            CompareFunction::GreaterEqual => vk::Compare::GreaterEqual,
            CompareFunction::Always => vk::Compare::Always,
        }),
        info.anisotropy_clamp,
    )
}

/// What a layout entry holds, and whether it takes a dynamic offset.
pub(super) fn binding(ty: BindingType) -> Result<(vk::BindingKind, bool), RhiError> {
    Ok(match ty {
        BindingType::Buffer {
            ty,
            has_dynamic_offset,
            ..
        } => {
            let kind = match ty {
                BufferBindingType::Uniform => vk::BufferKind::Uniform,
                BufferBindingType::Storage { .. } => vk::BufferKind::Storage,
            };
            (vk::BindingKind::Buffer(kind), has_dynamic_offset)
        }
        BindingType::Sampler(ty) => (
            vk::BindingKind::Sampler {
                comparison: ty == SamplerBindingType::Comparison,
                filtering: ty != SamplerBindingType::NonFiltering,
            },
            false,
        ),
        BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled,
        } => {
            let sample = match sample_type {
                TextureSampleType::Float { filterable: true } => vk::SampleKind::Float,
                TextureSampleType::Float { filterable: false } => vk::SampleKind::UnfilterableFloat,
                TextureSampleType::Depth => vk::SampleKind::Depth,
                TextureSampleType::Uint => vk::SampleKind::Uint,
                TextureSampleType::Sint => vk::SampleKind::Sint,
            };
            // The facade allows only two dimensions here.
            let view = if multisampled {
                vk::ViewKind::D2Multisampled
            } else {
                view_kind(view_dimension)
            };
            (vk::BindingKind::Texture { view, sample }, false)
        }
        BindingType::StorageTexture {
            format: texel,
            view_dimension,
            ..
        } => (
            vk::BindingKind::StorageTexture {
                view: view_kind(view_dimension),
                format: format(texel),
            },
            false,
        ),
    })
}
