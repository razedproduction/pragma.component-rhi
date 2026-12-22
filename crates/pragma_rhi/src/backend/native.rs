//! Facade descriptions translated to the native leaf's.

use pragma_rhi_vk as vk;

use crate::binding::{BindingType, BufferBindingType, SamplerBindingType, TextureSampleType};
use crate::{
    AddressMode, CompareFunction, Extent3d, FilterMode, RhiError, SamplerInfo, TextureAspect,
    TextureDimension, TextureFormat, TextureInfo, TextureUsages, TextureViewDimension,
    TextureViewInfo,
};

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

pub(super) fn texture(info: &TextureInfo) -> vk::TextureSpec {
    let Extent3d {
        width,
        height,
        depth_or_array_layers,
    } = info.size;
    let has = |usage| info.usage.contains(usage);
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
        vk::ImageUse::new(
            has(TextureUsages::COPY_SRC),
            has(TextureUsages::COPY_DST),
            has(TextureUsages::TEXTURE_BINDING),
            has(TextureUsages::STORAGE_BINDING),
            has(TextureUsages::RENDER_ATTACHMENT),
        ),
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
            if multisampled {
                return Err(RhiError::NativeUnsupported("multisampled texture bindings"));
            }
            let sample = match sample_type {
                TextureSampleType::Float { filterable: true } => vk::SampleKind::Float,
                TextureSampleType::Float { filterable: false } => vk::SampleKind::UnfilterableFloat,
                TextureSampleType::Depth => vk::SampleKind::Depth,
                TextureSampleType::Uint => vk::SampleKind::Uint,
                TextureSampleType::Sint => vk::SampleKind::Sint,
            };
            let view = view_kind(view_dimension);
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
