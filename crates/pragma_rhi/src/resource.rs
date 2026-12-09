//! Resource descriptors and their validation.
//!
//! Every descriptor is validated here, against the device's [`Limits`], before it reaches a
//! backend; a broken rule is a typed [`RhiError`], never a backend panic. The rules are the
//! subset of WebGPU's that the supported types can break; anything a backend still rejects is
//! reported as [`RhiError::Backend`].

use bitflags::bitflags;

use crate::{Features, Limits, ResourceKind, RhiError, Texture};

// ---------------------------------------------------------------------------------------------
// Buffers

bitflags! {
    /// How a [`Buffer`](crate::Buffer) may be used.
    ///
    /// ```
    /// use pragma_rhi::BufferUsages;
    ///
    /// let usage = BufferUsages::VERTEX | BufferUsages::COPY_DST;
    /// assert!(usage.contains(BufferUsages::COPY_DST));
    /// assert!(!usage.contains(BufferUsages::MAP_READ));
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct BufferUsages: u16 {
        /// Mappable for reading; may be combined only with `COPY_DST`.
        const MAP_READ = 1 << 0;
        /// Mappable for writing; may be combined only with `COPY_SRC`.
        const MAP_WRITE = 1 << 1;
        /// The source of a copy.
        const COPY_SRC = 1 << 2;
        /// The destination of a copy or a queue write.
        const COPY_DST = 1 << 3;
        /// An index buffer.
        const INDEX = 1 << 4;
        /// A vertex buffer.
        const VERTEX = 1 << 5;
        /// A uniform buffer.
        const UNIFORM = 1 << 6;
        /// A storage buffer.
        const STORAGE = 1 << 7;
        /// The arguments of an indirect draw or dispatch.
        const INDIRECT = 1 << 8;
        /// The destination of [`CommandEncoder::resolve_query_set`](crate::CommandEncoder::resolve_query_set).
        const QUERY_RESOLVE = 1 << 9;
    }
}

/// Describes a [`Buffer`](crate::Buffer).
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let buffer = device.create_buffer(&BufferDescriptor {
///     label: Some("indices"),
///     size: 6 * 4,
///     usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
/// })?;
/// device.write_buffer(buffer, 0, &[0u8; 24])?;
/// // A size above the device's `max_buffer_size` is rejected.
/// let huge = BufferDescriptor { label: None, size: u64::MAX, usage: BufferUsages::STORAGE };
/// assert!(matches!(device.create_buffer(&huge), Err(RhiError::LimitExceeded { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct BufferDescriptor<'a> {
    /// A debug label, passed to the backend (graphics debuggers show it).
    pub label: Option<&'a str>,
    /// The size in bytes; not zero, at most [`Limits::max_buffer_size`].
    pub size: u64,
    /// The allowed usages; not empty.
    pub usage: BufferUsages,
}

/// A live buffer's properties.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let usage = BufferUsages::UNIFORM | BufferUsages::COPY_DST;
/// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 256, usage })?;
/// let info = device.buffer_info(buffer)?;
/// assert_eq!((info.size, info.usage), (256, usage));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BufferInfo {
    /// The size in bytes.
    pub size: u64,
    /// The allowed usages.
    pub usage: BufferUsages,
}

pub(crate) fn validate_buffer(
    desc: &BufferDescriptor<'_>,
    limits: &Limits,
) -> Result<BufferInfo, RhiError> {
    const KIND: ResourceKind = ResourceKind::Buffer;
    if desc.usage.is_empty() {
        return Err(RhiError::invalid(KIND, "usage is empty"));
    }
    if desc.usage.contains(BufferUsages::MAP_READ)
        && !(BufferUsages::MAP_READ | BufferUsages::COPY_DST).contains(desc.usage)
    {
        return Err(RhiError::invalid(
            KIND,
            "MAP_READ may be combined only with COPY_DST",
        ));
    }
    if desc.usage.contains(BufferUsages::MAP_WRITE)
        && !(BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC).contains(desc.usage)
    {
        return Err(RhiError::invalid(
            KIND,
            "MAP_WRITE may be combined only with COPY_SRC",
        ));
    }
    if desc.size == 0 {
        return Err(RhiError::invalid(KIND, "size is zero"));
    }
    if desc.size > limits.max_buffer_size {
        return Err(RhiError::limit(
            "max_buffer_size",
            desc.size,
            limits.max_buffer_size,
        ));
    }
    Ok(BufferInfo {
        size: desc.size,
        usage: desc.usage,
    })
}

// ---------------------------------------------------------------------------------------------
// Textures

/// The size of a texture.
///
/// ```
/// use pragma_rhi::Extent3d;
///
/// let cube_faces = Extent3d { width: 512, height: 512, depth_or_array_layers: 6 };
/// assert_eq!(Extent3d::default().depth_or_array_layers, 1);
/// # let _ = cube_faces;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent3d {
    /// Width in texels.
    pub width: u32,
    /// Height in texels (1 for 1D textures).
    pub height: u32,
    /// Depth of a 3D texture, or the number of array layers of a 1D/2D texture.
    pub depth_or_array_layers: u32,
}

impl Default for Extent3d {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        }
    }
}

/// The dimensionality of a texture.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// // A 32³ volume, e.g. a color-grading lookup table.
/// let lut = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 32, height: 32, depth_or_array_layers: 32 },
///     dimension: TextureDimension::D3,
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
///     ..TextureDescriptor::default()
/// })?;
/// assert_eq!(device.texture_info(lut)?.dimension, TextureDimension::D3);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextureDimension {
    /// One-dimensional.
    D1,
    /// Two-dimensional, possibly an array.
    #[default]
    D2,
    /// Three-dimensional.
    D3,
}

/// A texel format.
///
/// Compressed formats (BC, ASTC) store blocks of texels: [`block_dimensions`](Self::block_dimensions)
/// texels in [`block_size`](Self::block_size) bytes. They need an optional feature
/// ([`required_features`](Self::required_features)), are 2D, sampled and copied only — never
/// attachments or storage textures —, and their copies are whole blocks (DECISIONS #32).
///
/// ```
/// use pragma_rhi::{AstcBlock, AstcChannel, Features, TextureFormat};
///
/// assert_eq!(TextureFormat::Rgba8UnormSrgb.block_size(), 4);
/// assert_eq!(TextureFormat::Bc1RgbaUnorm.block_dimensions(), (4, 4));
/// assert_eq!(TextureFormat::Bc1RgbaUnorm.block_size(), 8);
/// let astc = TextureFormat::astc(AstcBlock::B8x6, AstcChannel::UnormSrgb);
/// assert_eq!(astc, TextureFormat::Astc8x6UnormSrgb);
/// assert!(astc.is_srgb());
/// assert_eq!(astc.block_dimensions(), (8, 6));
/// assert_eq!(astc.required_features(), Features::TEXTURE_COMPRESSION_ASTC);
/// assert!(TextureFormat::Rgba8UnormSrgb.is_srgb());
/// assert!(TextureFormat::Depth24PlusStencil8.has_stencil());
/// assert!(TextureFormat::R32Float.supports_storage());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TextureFormat {
    /// One 8-bit normalized channel.
    R8Unorm,
    /// Two 8-bit normalized channels.
    Rg8Unorm,
    /// Four 8-bit normalized channels.
    #[default]
    Rgba8Unorm,
    /// Four 8-bit normalized channels, sRGB-encoded color.
    Rgba8UnormSrgb,
    /// Four 8-bit normalized channels in BGRA order.
    Bgra8Unorm,
    /// Four 8-bit normalized channels in BGRA order, sRGB-encoded color.
    Bgra8UnormSrgb,
    /// One 16-bit float channel.
    R16Float,
    /// Four 16-bit float channels.
    Rgba16Float,
    /// One 32-bit float channel.
    R32Float,
    /// Two 32-bit float channels.
    Rg32Float,
    /// Four 32-bit float channels.
    Rgba32Float,
    /// One 32-bit unsigned integer channel.
    R32Uint,
    /// 32-bit float depth.
    Depth32Float,
    /// Depth with at least 24 bits of precision.
    Depth24Plus,
    /// Depth with at least 24 bits of precision and 8-bit stencil.
    Depth24PlusStencil8,
    /// BC1 (DXT1): 4×4 blocks of 8 bytes, RGB with 1-bit alpha.
    Bc1RgbaUnorm,
    /// BC1 with sRGB-encoded color.
    Bc1RgbaUnormSrgb,
    /// BC2 (DXT3): 4×4 blocks of 16 bytes, RGB with explicit 4-bit alpha.
    Bc2RgbaUnorm,
    /// BC2 with sRGB-encoded color.
    Bc2RgbaUnormSrgb,
    /// BC3 (DXT5): 4×4 blocks of 16 bytes, RGB with interpolated alpha.
    Bc3RgbaUnorm,
    /// BC3 with sRGB-encoded color.
    Bc3RgbaUnormSrgb,
    /// BC4: 4×4 blocks of 8 bytes, one unsigned normalized channel.
    Bc4RUnorm,
    /// BC4: one signed normalized channel.
    Bc4RSnorm,
    /// BC5: 4×4 blocks of 16 bytes, two unsigned normalized channels (normal maps).
    Bc5RgUnorm,
    /// BC5: two signed normalized channels.
    Bc5RgSnorm,
    /// BC6H: 4×4 blocks of 16 bytes, unsigned HDR float RGB.
    Bc6hRgbUfloat,
    /// BC6H: signed HDR float RGB.
    Bc6hRgbFloat,
    /// BC7: 4×4 blocks of 16 bytes, high-quality RGBA.
    Bc7RgbaUnorm,
    /// BC7 with sRGB-encoded color.
    Bc7RgbaUnormSrgb,
    /// ASTC LDR: 4×4 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc4x4Unorm,
    /// ASTC LDR: 4×4 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc4x4UnormSrgb,
    /// ASTC LDR: 5×4 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc5x4Unorm,
    /// ASTC LDR: 5×4 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc5x4UnormSrgb,
    /// ASTC LDR: 5×5 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc5x5Unorm,
    /// ASTC LDR: 5×5 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc5x5UnormSrgb,
    /// ASTC LDR: 6×5 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc6x5Unorm,
    /// ASTC LDR: 6×5 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc6x5UnormSrgb,
    /// ASTC LDR: 6×6 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc6x6Unorm,
    /// ASTC LDR: 6×6 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc6x6UnormSrgb,
    /// ASTC LDR: 8×5 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc8x5Unorm,
    /// ASTC LDR: 8×5 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc8x5UnormSrgb,
    /// ASTC LDR: 8×6 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc8x6Unorm,
    /// ASTC LDR: 8×6 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc8x6UnormSrgb,
    /// ASTC LDR: 8×8 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc8x8Unorm,
    /// ASTC LDR: 8×8 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc8x8UnormSrgb,
    /// ASTC LDR: 10×5 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc10x5Unorm,
    /// ASTC LDR: 10×5 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc10x5UnormSrgb,
    /// ASTC LDR: 10×6 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc10x6Unorm,
    /// ASTC LDR: 10×6 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc10x6UnormSrgb,
    /// ASTC LDR: 10×8 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc10x8Unorm,
    /// ASTC LDR: 10×8 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc10x8UnormSrgb,
    /// ASTC LDR: 10×10 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc10x10Unorm,
    /// ASTC LDR: 10×10 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc10x10UnormSrgb,
    /// ASTC LDR: 12×10 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc12x10Unorm,
    /// ASTC LDR: 12×10 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc12x10UnormSrgb,
    /// ASTC LDR: 12×12 blocks of 16 bytes, unsigned normalized ([`TextureFormat::astc`]).
    Astc12x12Unorm,
    /// ASTC LDR: 12×12 blocks of 16 bytes, unsigned normalized, sRGB-encoded color ([`TextureFormat::astc`]).
    Astc12x12UnormSrgb,
}

/// The texels an ASTC block covers, width × height.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(missing_docs, reason = "each variant is its block size")]
pub enum AstcBlock {
    B4x4,
    B5x4,
    B5x5,
    B6x5,
    B6x6,
    B8x5,
    B8x6,
    B8x8,
    B10x5,
    B10x6,
    B10x8,
    B10x10,
    B12x10,
    B12x12,
}

impl AstcBlock {
    const fn dimensions(self) -> (u32, u32) {
        match self {
            Self::B4x4 => (4, 4),
            Self::B5x4 => (5, 4),
            Self::B5x5 => (5, 5),
            Self::B6x5 => (6, 5),
            Self::B6x6 => (6, 6),
            Self::B8x5 => (8, 5),
            Self::B8x6 => (8, 6),
            Self::B8x8 => (8, 8),
            Self::B10x5 => (10, 5),
            Self::B10x6 => (10, 6),
            Self::B10x8 => (10, 8),
            Self::B10x10 => (10, 10),
            Self::B12x10 => (12, 10),
            Self::B12x12 => (12, 12),
        }
    }
}

/// How the channels of an ASTC format are decoded. HDR (a separate feature in wgpu) may be
/// added in a later minor release.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AstcChannel {
    /// Unsigned normalized channels.
    Unorm,
    /// Unsigned normalized channels, sRGB-encoded color.
    UnormSrgb,
}

impl TextureFormat {
    /// The ASTC format with the given block size and channel decoding.
    ///
    /// ```
    /// use pragma_rhi::{AstcBlock, AstcChannel, TextureFormat};
    /// let format = TextureFormat::astc(AstcBlock::B6x6, AstcChannel::Unorm);
    /// assert_eq!(format, TextureFormat::Astc6x6Unorm);
    /// assert_eq!(format.block_dimensions(), (6, 6));
    /// ```
    #[must_use]
    pub const fn astc(block: AstcBlock, channel: AstcChannel) -> Self {
        match (block, channel) {
            (AstcBlock::B4x4, AstcChannel::Unorm) => Self::Astc4x4Unorm,
            (AstcBlock::B4x4, AstcChannel::UnormSrgb) => Self::Astc4x4UnormSrgb,
            (AstcBlock::B5x4, AstcChannel::Unorm) => Self::Astc5x4Unorm,
            (AstcBlock::B5x4, AstcChannel::UnormSrgb) => Self::Astc5x4UnormSrgb,
            (AstcBlock::B5x5, AstcChannel::Unorm) => Self::Astc5x5Unorm,
            (AstcBlock::B5x5, AstcChannel::UnormSrgb) => Self::Astc5x5UnormSrgb,
            (AstcBlock::B6x5, AstcChannel::Unorm) => Self::Astc6x5Unorm,
            (AstcBlock::B6x5, AstcChannel::UnormSrgb) => Self::Astc6x5UnormSrgb,
            (AstcBlock::B6x6, AstcChannel::Unorm) => Self::Astc6x6Unorm,
            (AstcBlock::B6x6, AstcChannel::UnormSrgb) => Self::Astc6x6UnormSrgb,
            (AstcBlock::B8x5, AstcChannel::Unorm) => Self::Astc8x5Unorm,
            (AstcBlock::B8x5, AstcChannel::UnormSrgb) => Self::Astc8x5UnormSrgb,
            (AstcBlock::B8x6, AstcChannel::Unorm) => Self::Astc8x6Unorm,
            (AstcBlock::B8x6, AstcChannel::UnormSrgb) => Self::Astc8x6UnormSrgb,
            (AstcBlock::B8x8, AstcChannel::Unorm) => Self::Astc8x8Unorm,
            (AstcBlock::B8x8, AstcChannel::UnormSrgb) => Self::Astc8x8UnormSrgb,
            (AstcBlock::B10x5, AstcChannel::Unorm) => Self::Astc10x5Unorm,
            (AstcBlock::B10x5, AstcChannel::UnormSrgb) => Self::Astc10x5UnormSrgb,
            (AstcBlock::B10x6, AstcChannel::Unorm) => Self::Astc10x6Unorm,
            (AstcBlock::B10x6, AstcChannel::UnormSrgb) => Self::Astc10x6UnormSrgb,
            (AstcBlock::B10x8, AstcChannel::Unorm) => Self::Astc10x8Unorm,
            (AstcBlock::B10x8, AstcChannel::UnormSrgb) => Self::Astc10x8UnormSrgb,
            (AstcBlock::B10x10, AstcChannel::Unorm) => Self::Astc10x10Unorm,
            (AstcBlock::B10x10, AstcChannel::UnormSrgb) => Self::Astc10x10UnormSrgb,
            (AstcBlock::B12x10, AstcChannel::Unorm) => Self::Astc12x10Unorm,
            (AstcBlock::B12x10, AstcChannel::UnormSrgb) => Self::Astc12x10UnormSrgb,
            (AstcBlock::B12x12, AstcChannel::Unorm) => Self::Astc12x12Unorm,
            (AstcBlock::B12x12, AstcChannel::UnormSrgb) => Self::Astc12x12UnormSrgb,
        }
    }

    /// The block size and channel decoding of an ASTC format, or `None` for other formats.
    #[must_use]
    pub const fn astc_parts(self) -> Option<(AstcBlock, AstcChannel)> {
        match self {
            Self::Astc4x4Unorm => Some((AstcBlock::B4x4, AstcChannel::Unorm)),
            Self::Astc4x4UnormSrgb => Some((AstcBlock::B4x4, AstcChannel::UnormSrgb)),
            Self::Astc5x4Unorm => Some((AstcBlock::B5x4, AstcChannel::Unorm)),
            Self::Astc5x4UnormSrgb => Some((AstcBlock::B5x4, AstcChannel::UnormSrgb)),
            Self::Astc5x5Unorm => Some((AstcBlock::B5x5, AstcChannel::Unorm)),
            Self::Astc5x5UnormSrgb => Some((AstcBlock::B5x5, AstcChannel::UnormSrgb)),
            Self::Astc6x5Unorm => Some((AstcBlock::B6x5, AstcChannel::Unorm)),
            Self::Astc6x5UnormSrgb => Some((AstcBlock::B6x5, AstcChannel::UnormSrgb)),
            Self::Astc6x6Unorm => Some((AstcBlock::B6x6, AstcChannel::Unorm)),
            Self::Astc6x6UnormSrgb => Some((AstcBlock::B6x6, AstcChannel::UnormSrgb)),
            Self::Astc8x5Unorm => Some((AstcBlock::B8x5, AstcChannel::Unorm)),
            Self::Astc8x5UnormSrgb => Some((AstcBlock::B8x5, AstcChannel::UnormSrgb)),
            Self::Astc8x6Unorm => Some((AstcBlock::B8x6, AstcChannel::Unorm)),
            Self::Astc8x6UnormSrgb => Some((AstcBlock::B8x6, AstcChannel::UnormSrgb)),
            Self::Astc8x8Unorm => Some((AstcBlock::B8x8, AstcChannel::Unorm)),
            Self::Astc8x8UnormSrgb => Some((AstcBlock::B8x8, AstcChannel::UnormSrgb)),
            Self::Astc10x5Unorm => Some((AstcBlock::B10x5, AstcChannel::Unorm)),
            Self::Astc10x5UnormSrgb => Some((AstcBlock::B10x5, AstcChannel::UnormSrgb)),
            Self::Astc10x6Unorm => Some((AstcBlock::B10x6, AstcChannel::Unorm)),
            Self::Astc10x6UnormSrgb => Some((AstcBlock::B10x6, AstcChannel::UnormSrgb)),
            Self::Astc10x8Unorm => Some((AstcBlock::B10x8, AstcChannel::Unorm)),
            Self::Astc10x8UnormSrgb => Some((AstcBlock::B10x8, AstcChannel::UnormSrgb)),
            Self::Astc10x10Unorm => Some((AstcBlock::B10x10, AstcChannel::Unorm)),
            Self::Astc10x10UnormSrgb => Some((AstcBlock::B10x10, AstcChannel::UnormSrgb)),
            Self::Astc12x10Unorm => Some((AstcBlock::B12x10, AstcChannel::Unorm)),
            Self::Astc12x10UnormSrgb => Some((AstcBlock::B12x10, AstcChannel::UnormSrgb)),
            Self::Astc12x12Unorm => Some((AstcBlock::B12x12, AstcChannel::Unorm)),
            Self::Astc12x12UnormSrgb => Some((AstcBlock::B12x12, AstcChannel::UnormSrgb)),
            _ => None,
        }
    }

    /// Bytes per texel, or per block of a compressed format. For the depth formats whose
    /// layout the backend picks this is an upper estimate, used only for memory accounting.
    #[must_use]
    pub const fn block_size(self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm | Self::R16Float => 2,
            Self::Rgba8Unorm
            | Self::Rgba8UnormSrgb
            | Self::Bgra8Unorm
            | Self::Bgra8UnormSrgb
            | Self::R32Float
            | Self::R32Uint
            | Self::Depth32Float
            | Self::Depth24Plus
            | Self::Depth24PlusStencil8 => 4,
            Self::Rgba16Float
            | Self::Rg32Float
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm => 8,
            Self::Rgba32Float
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb
            | Self::Astc4x4Unorm
            | Self::Astc4x4UnormSrgb
            | Self::Astc5x4Unorm
            | Self::Astc5x4UnormSrgb
            | Self::Astc5x5Unorm
            | Self::Astc5x5UnormSrgb
            | Self::Astc6x5Unorm
            | Self::Astc6x5UnormSrgb
            | Self::Astc6x6Unorm
            | Self::Astc6x6UnormSrgb
            | Self::Astc8x5Unorm
            | Self::Astc8x5UnormSrgb
            | Self::Astc8x6Unorm
            | Self::Astc8x6UnormSrgb
            | Self::Astc8x8Unorm
            | Self::Astc8x8UnormSrgb
            | Self::Astc10x5Unorm
            | Self::Astc10x5UnormSrgb
            | Self::Astc10x6Unorm
            | Self::Astc10x6UnormSrgb
            | Self::Astc10x8Unorm
            | Self::Astc10x8UnormSrgb
            | Self::Astc10x10Unorm
            | Self::Astc10x10UnormSrgb
            | Self::Astc12x10Unorm
            | Self::Astc12x10UnormSrgb
            | Self::Astc12x12Unorm
            | Self::Astc12x12UnormSrgb => 16,
        }
    }

    /// The texels one block covers, width × height: (1, 1) for uncompressed formats.
    #[must_use]
    pub const fn block_dimensions(self) -> (u32, u32) {
        match self.astc_parts() {
            Some((block, _)) => block.dimensions(),
            None if self.is_compressed() => (4, 4),
            None => (1, 1),
        }
    }

    /// Whether the format is block-compressed (BC or ASTC).
    #[must_use]
    pub const fn is_compressed(self) -> bool {
        !self.required_features().is_empty()
    }

    /// The optional features a texture of this format needs: empty for the core formats.
    #[must_use]
    pub const fn required_features(self) -> Features {
        match self {
            Self::Bc1RgbaUnorm
            | Self::Bc1RgbaUnormSrgb
            | Self::Bc2RgbaUnorm
            | Self::Bc2RgbaUnormSrgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaUnormSrgb
            | Self::Bc4RUnorm
            | Self::Bc4RSnorm
            | Self::Bc5RgUnorm
            | Self::Bc5RgSnorm
            | Self::Bc6hRgbUfloat
            | Self::Bc6hRgbFloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaUnormSrgb => Features::TEXTURE_COMPRESSION_BC,
            _ if self.astc_parts().is_some() => Features::TEXTURE_COMPRESSION_ASTC,
            _ => Features::empty(),
        }
    }

    /// Whether the format has a depth aspect.
    #[must_use]
    pub const fn has_depth(self) -> bool {
        matches!(
            self,
            Self::Depth32Float | Self::Depth24Plus | Self::Depth24PlusStencil8
        )
    }

    /// Whether the format has a stencil aspect.
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8)
    }

    /// Whether the color is sRGB-encoded.
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Rgba8UnormSrgb
                | Self::Bgra8UnormSrgb
                | Self::Bc1RgbaUnormSrgb
                | Self::Bc2RgbaUnormSrgb
                | Self::Bc3RgbaUnormSrgb
                | Self::Bc7RgbaUnormSrgb
        ) || matches!(self.astc_parts(), Some((_, AstcChannel::UnormSrgb)))
    }

    /// Whether the format may be used with [`TextureUsages::STORAGE_BINDING`] without optional
    /// features (WebGPU's core set).
    #[must_use]
    pub const fn supports_storage(self) -> bool {
        matches!(
            self,
            Self::Rgba8Unorm
                | Self::Rgba16Float
                | Self::R32Float
                | Self::Rg32Float
                | Self::Rgba32Float
                | Self::R32Uint
        )
    }

    /// Whether the format may be multisampled without optional features.
    #[must_use]
    pub const fn supports_multisampling(self) -> bool {
        !matches!(self, Self::Rg32Float | Self::Rgba32Float) && !self.is_compressed()
    }
}

bitflags! {
    /// How a [`Texture`] may be used.
    ///
    /// ```
    /// use pragma_rhi::TextureUsages;
    ///
    /// // A render target that is later sampled and read back.
    /// let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC;
    /// assert!(usage.contains(TextureUsages::COPY_SRC));
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct TextureUsages: u8 {
        /// The source of a copy.
        const COPY_SRC = 1 << 0;
        /// The destination of a copy or a queue write.
        const COPY_DST = 1 << 1;
        /// Sampled or loaded in a shader.
        const TEXTURE_BINDING = 1 << 2;
        /// Written in a shader as a storage texture.
        const STORAGE_BINDING = 1 << 3;
        /// A color or depth/stencil attachment of a render pass.
        const RENDER_ATTACHMENT = 1 << 4;
    }
}

/// Describes a [`Texture`].
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let target = device.create_texture(&TextureDescriptor {
///     label: Some("msaa color"),
///     size: Extent3d { width: 1280, height: 720, depth_or_array_layers: 1 },
///     sample_count: 4,
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::RENDER_ATTACHMENT,
///     ..TextureDescriptor::default()
/// })?;
/// assert_eq!(device.texture_info(target)?.sample_count, 4);
/// // Multisampled textures have one mip level only.
/// let result = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
///     mip_level_count: 2,
///     sample_count: 4,
///     usage: TextureUsages::RENDER_ATTACHMENT,
///     ..TextureDescriptor::default()
/// });
/// assert!(matches!(result, Err(RhiError::InvalidDescriptor { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextureDescriptor<'a> {
    /// A debug label, passed to the backend.
    pub label: Option<&'a str>,
    /// The size; no dimension may be zero.
    pub size: Extent3d,
    /// The number of mip levels, from 1 to the full chain of `size`.
    pub mip_level_count: u32,
    /// 1, or 4 for a multisampled 2D render attachment.
    pub sample_count: u32,
    /// The dimensionality.
    pub dimension: TextureDimension,
    /// The texel format.
    pub format: TextureFormat,
    /// The allowed usages; not empty.
    pub usage: TextureUsages,
}

impl Default for TextureDescriptor<'_> {
    fn default() -> Self {
        Self {
            label: None,
            size: Extent3d::default(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::default(),
            format: TextureFormat::default(),
            usage: TextureUsages::empty(),
        }
    }
}

/// A live texture's properties.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let texture = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 32, depth_or_array_layers: 1 },
///     usage: TextureUsages::TEXTURE_BINDING,
///     ..TextureDescriptor::default()
/// })?;
/// let info = device.texture_info(texture)?;
/// assert_eq!((info.size.width, info.size.height, info.mip_level_count), (64, 32, 1));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct TextureInfo {
    /// The size.
    pub size: Extent3d,
    /// The number of mip levels.
    pub mip_level_count: u32,
    /// The sample count.
    pub sample_count: u32,
    /// The dimensionality.
    pub dimension: TextureDimension,
    /// The texel format.
    pub format: TextureFormat,
    /// The allowed usages.
    pub usage: TextureUsages,
}

impl TextureInfo {
    /// The number of array layers (1 for a 3D texture).
    const fn array_layers(&self) -> u32 {
        match self.dimension {
            TextureDimension::D3 => 1,
            TextureDimension::D1 | TextureDimension::D2 => self.size.depth_or_array_layers,
        }
    }
}

/// The length of the full mip chain of a texture whose largest side is `side`.
const fn full_mip_chain(side: u32) -> u32 {
    // floor(log2(side)) + 1; `side` is non-zero here.
    u32::BITS.saturating_sub(side.leading_zeros())
}

/// Validates a texture descriptor; returns the texture's properties and its size in bytes.
pub(crate) fn validate_texture(
    desc: &TextureDescriptor<'_>,
    limits: &Limits,
    features: Features,
) -> Result<(TextureInfo, u64), RhiError> {
    const KIND: ResourceKind = ResourceKind::Texture;
    let Extent3d {
        width,
        height,
        depth_or_array_layers: depth,
    } = desc.size;
    if desc.usage.is_empty() {
        return Err(RhiError::invalid(KIND, "usage is empty"));
    }
    if width == 0 || height == 0 || depth == 0 {
        return Err(RhiError::invalid(KIND, "a size dimension is zero"));
    }
    let largest_side = match desc.dimension {
        TextureDimension::D1 => {
            if height != 1 || depth != 1 {
                return Err(RhiError::invalid(
                    KIND,
                    "a 1D texture has a height and depth of 1",
                ));
            }
            check_side(
                "max_texture_dimension_1d",
                width,
                limits.max_texture_dimension_1d,
            )?;
            width
        }
        TextureDimension::D2 => {
            check_side(
                "max_texture_dimension_2d",
                width,
                limits.max_texture_dimension_2d,
            )?;
            check_side(
                "max_texture_dimension_2d",
                height,
                limits.max_texture_dimension_2d,
            )?;
            check_side(
                "max_texture_array_layers",
                depth,
                limits.max_texture_array_layers,
            )?;
            width.max(height)
        }
        TextureDimension::D3 => {
            for side in [width, height, depth] {
                check_side(
                    "max_texture_dimension_3d",
                    side,
                    limits.max_texture_dimension_3d,
                )?;
            }
            width.max(height).max(depth)
        }
    };
    if desc.mip_level_count == 0 {
        return Err(RhiError::invalid(KIND, "mip_level_count is zero"));
    }
    if desc.mip_level_count > full_mip_chain(largest_side) {
        return Err(RhiError::invalid(
            KIND,
            "mip_level_count is longer than the full mip chain of the size",
        ));
    }
    if desc.format.is_compressed() {
        RhiError::needs(
            "a compressed texture format",
            desc.format.required_features(),
            features,
        )?;
        if desc.dimension != TextureDimension::D2 {
            return Err(RhiError::invalid(
                KIND,
                "a compressed format needs a 2D texture",
            ));
        }
        let (block_width, block_height) = desc.format.block_dimensions();
        if !width.is_multiple_of(block_width) || !height.is_multiple_of(block_height) {
            return Err(RhiError::invalid(
                KIND,
                "a compressed texture's size is not a multiple of its block dimensions",
            ));
        }
        if desc
            .usage
            .intersects(TextureUsages::RENDER_ATTACHMENT | TextureUsages::STORAGE_BINDING)
        {
            return Err(RhiError::invalid(
                KIND,
                "a compressed texture cannot be a render attachment or a storage texture",
            ));
        }
    }
    if desc.format.has_depth() && desc.dimension != TextureDimension::D2 {
        return Err(RhiError::invalid(KIND, "a depth format needs a 2D texture"));
    }
    if desc.usage.contains(TextureUsages::RENDER_ATTACHMENT)
        && desc.dimension == TextureDimension::D1
    {
        return Err(RhiError::invalid(
            KIND,
            "a 1D texture cannot be a render attachment",
        ));
    }
    if desc.usage.contains(TextureUsages::STORAGE_BINDING) && !desc.format.supports_storage() {
        return Err(RhiError::invalid(
            KIND,
            "the format does not support STORAGE_BINDING",
        ));
    }
    match desc.sample_count {
        1 => {}
        4 => {
            if desc.dimension != TextureDimension::D2 {
                return Err(RhiError::invalid(KIND, "a multisampled texture is 2D"));
            }
            if desc.mip_level_count != 1 || depth != 1 {
                return Err(RhiError::invalid(
                    KIND,
                    "a multisampled texture has one mip level and one layer",
                ));
            }
            if !desc.usage.contains(TextureUsages::RENDER_ATTACHMENT)
                || desc.usage.contains(TextureUsages::STORAGE_BINDING)
            {
                return Err(RhiError::invalid(
                    KIND,
                    "a multisampled texture is a render attachment and not a storage texture",
                ));
            }
            if !desc.format.supports_multisampling() {
                return Err(RhiError::invalid(
                    KIND,
                    "the format does not support multisampling",
                ));
            }
        }
        _ => return Err(RhiError::invalid(KIND, "sample_count is neither 1 nor 4")),
    }
    let info = TextureInfo {
        size: desc.size,
        mip_level_count: desc.mip_level_count,
        sample_count: desc.sample_count,
        dimension: desc.dimension,
        format: desc.format,
        usage: desc.usage,
    };
    let bytes = texture_bytes(&info).ok_or(RhiError::OutOfMemory { bytes: u64::MAX })?;
    Ok((info, bytes))
}

fn check_side(limit: &'static str, side: u32, max: u32) -> Result<(), RhiError> {
    if side > max {
        Err(RhiError::limit(limit, side, max))
    } else {
        Ok(())
    }
}

/// The size of mip level `mip`: width and height (1 for 1D) halve per level, never below 1;
/// `depth_or_array_layers` is the halved depth of a 3D texture and the layer count otherwise.
pub(crate) fn mip_extent(info: &TextureInfo, mip: u32) -> Extent3d {
    let shrink = |side: u32| side.checked_shr(mip).unwrap_or(0).max(1);
    let size = info.size;
    match info.dimension {
        TextureDimension::D1 => Extent3d {
            width: shrink(size.width),
            height: 1,
            depth_or_array_layers: size.depth_or_array_layers,
        },
        TextureDimension::D2 => Extent3d {
            width: shrink(size.width),
            height: shrink(size.height),
            depth_or_array_layers: size.depth_or_array_layers,
        },
        TextureDimension::D3 => Extent3d {
            width: shrink(size.width),
            height: shrink(size.height),
            depth_or_array_layers: shrink(size.depth_or_array_layers),
        },
    }
}

/// The memory a texture needs: every mip level of every layer of every sample. `None` on overflow.
/// The size of mip level `mip` rounded up to whole blocks of the format: what a copy may
/// cover (WebGPU's physical size). Equal to [`mip_extent`] for uncompressed formats.
pub(crate) fn physical_mip_extent(info: &TextureInfo, mip: u32) -> Extent3d {
    let size = mip_extent(info, mip);
    let (block_width, block_height) = info.format.block_dimensions();
    Extent3d {
        width: size.width.div_ceil(block_width).saturating_mul(block_width),
        height: size
            .height
            .div_ceil(block_height)
            .saturating_mul(block_height),
        depth_or_array_layers: size.depth_or_array_layers,
    }
}

fn texture_bytes(info: &TextureInfo) -> Option<u64> {
    let (block_width, block_height) = info.format.block_dimensions();
    let mut per_layer: u64 = 0;
    for level in 0..info.mip_level_count {
        let shrink = |side: u32| u64::from(side.checked_shr(level).unwrap_or(0).max(1));
        let width = shrink(info.size.width).div_ceil(u64::from(block_width));
        let height = match info.dimension {
            TextureDimension::D1 => 1,
            TextureDimension::D2 | TextureDimension::D3 => {
                shrink(info.size.height).div_ceil(u64::from(block_height))
            }
        };
        let depth = match info.dimension {
            TextureDimension::D3 => shrink(info.size.depth_or_array_layers),
            TextureDimension::D1 | TextureDimension::D2 => 1,
        };
        let level_bytes = width
            .checked_mul(height)?
            .checked_mul(depth)?
            .checked_mul(u64::from(info.format.block_size()))?;
        per_layer = per_layer.checked_add(level_bytes)?;
    }
    per_layer
        .checked_mul(u64::from(info.array_layers()))?
        .checked_mul(u64::from(info.sample_count))
}

// ---------------------------------------------------------------------------------------------
// Texture views

/// How a [`TextureView`](crate::TextureView) interprets its texture.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let faces = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 128, height: 128, depth_or_array_layers: 6 },
///     usage: TextureUsages::TEXTURE_BINDING,
///     ..TextureDescriptor::default()
/// })?;
/// let cube = device.create_texture_view(faces, &TextureViewDescriptor {
///     dimension: Some(TextureViewDimension::Cube),
///     ..TextureViewDescriptor::default()
/// })?;
/// assert_eq!(device.texture_view_info(cube)?.array_layer_count, 6);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TextureViewDimension {
    /// A 1D texture.
    D1,
    /// One layer of a 2D texture.
    D2,
    /// Layers of a 2D texture as an array.
    D2Array,
    /// Six layers of a square 2D texture as a cube.
    Cube,
    /// A multiple of six layers of a square 2D texture as an array of cubes.
    CubeArray,
    /// A 3D texture.
    D3,
}

/// Which aspect of a texture a view covers.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let depth = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
///     format: TextureFormat::Depth24PlusStencil8,
///     usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
///     ..TextureDescriptor::default()
/// })?;
/// let depth_only = device.create_texture_view(depth, &TextureViewDescriptor {
///     aspect: TextureAspect::DepthOnly,
///     ..TextureViewDescriptor::default()
/// })?;
/// assert_eq!(device.texture_view_info(depth_only)?.aspect, TextureAspect::DepthOnly);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum TextureAspect {
    /// Every aspect of the format.
    #[default]
    All,
    /// Only the depth aspect of a depth format.
    DepthOnly,
    /// Only the stencil aspect of a depth/stencil format.
    StencilOnly,
}

/// Describes a [`TextureView`](crate::TextureView). The view has the texture's format.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let texture = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 256, height: 256, depth_or_array_layers: 1 },
///     mip_level_count: 9,
///     usage: TextureUsages::TEXTURE_BINDING,
///     ..TextureDescriptor::default()
/// })?;
/// // Mip levels 2 and 3 only.
/// let view = device.create_texture_view(texture, &TextureViewDescriptor {
///     base_mip_level: 2,
///     mip_level_count: Some(2),
///     ..TextureViewDescriptor::default()
/// })?;
/// let info = device.texture_view_info(view)?;
/// assert_eq!((info.base_mip_level, info.mip_level_count), (2, 2));
/// // Levels past the texture's are rejected.
/// let result = device.create_texture_view(texture, &TextureViewDescriptor {
///     base_mip_level: 9,
///     ..TextureViewDescriptor::default()
/// });
/// assert!(result.is_err());
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct TextureViewDescriptor<'a> {
    /// A debug label, passed to the backend.
    pub label: Option<&'a str>,
    /// The view dimension; `None` picks the texture's own (`D2Array` for a 2D texture with
    /// several layers).
    pub dimension: Option<TextureViewDimension>,
    /// The aspect.
    pub aspect: TextureAspect,
    /// The first mip level.
    pub base_mip_level: u32,
    /// The number of mip levels; `None` takes the rest of the chain.
    pub mip_level_count: Option<u32>,
    /// The first array layer.
    pub base_array_layer: u32,
    /// The number of array layers; `None` takes the rest.
    pub array_layer_count: Option<u32>,
}

/// A live texture view's properties, with every default resolved.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let texture = device.create_texture(&TextureDescriptor {
///     format: TextureFormat::Rgba8UnormSrgb,
///     usage: TextureUsages::TEXTURE_BINDING,
///     ..TextureDescriptor::default()
/// })?;
/// let view = device.create_texture_view(texture, &TextureViewDescriptor::default())?;
/// let info = device.texture_view_info(view)?;
/// assert_eq!((info.texture, info.format), (texture, TextureFormat::Rgba8UnormSrgb));
/// assert_eq!(info.dimension, TextureViewDimension::D2);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct TextureViewInfo {
    /// The viewed texture.
    pub texture: Texture,
    /// The format (the texture's).
    pub format: TextureFormat,
    /// The view dimension.
    pub dimension: TextureViewDimension,
    /// The aspect.
    pub aspect: TextureAspect,
    /// The first mip level.
    pub base_mip_level: u32,
    /// The number of mip levels.
    pub mip_level_count: u32,
    /// The first array layer.
    pub base_array_layer: u32,
    /// The number of array layers.
    pub array_layer_count: u32,
}

pub(crate) fn validate_texture_view(
    texture: Texture,
    tex: &TextureInfo,
    desc: &TextureViewDescriptor<'_>,
) -> Result<TextureViewInfo, RhiError> {
    const KIND: ResourceKind = ResourceKind::TextureView;
    let range = |base: u32, count: Option<u32>, total: u32, what: &'static str| {
        let count = match count {
            Some(count) => count,
            None => total
                .checked_sub(base)
                .ok_or(RhiError::invalid(KIND, what))?,
        };
        match base.checked_add(count) {
            Some(end) if count > 0 && end <= total => Ok(count),
            _ => Err(RhiError::invalid(KIND, what)),
        }
    };
    let mip_level_count = range(
        desc.base_mip_level,
        desc.mip_level_count,
        tex.mip_level_count,
        "the mip range is empty or outside the texture",
    )?;
    let layers = tex.array_layers();
    let array_layer_count = range(
        desc.base_array_layer,
        desc.array_layer_count,
        layers,
        "the layer range is empty or outside the texture",
    )?;
    let dimension = desc.dimension.unwrap_or(match tex.dimension {
        TextureDimension::D1 => TextureViewDimension::D1,
        TextureDimension::D2 if layers == 1 => TextureViewDimension::D2,
        TextureDimension::D2 => TextureViewDimension::D2Array,
        TextureDimension::D3 => TextureViewDimension::D3,
    });
    let square = tex.size.width == tex.size.height;
    let compatible = match (tex.dimension, dimension) {
        (TextureDimension::D1, TextureViewDimension::D1)
        | (TextureDimension::D2, TextureViewDimension::D2) => array_layer_count == 1,
        (TextureDimension::D2, TextureViewDimension::D2Array)
        | (TextureDimension::D3, TextureViewDimension::D3) => true,
        (TextureDimension::D2, TextureViewDimension::Cube) => square && array_layer_count == 6,
        (TextureDimension::D2, TextureViewDimension::CubeArray) => {
            square && array_layer_count % 6 == 0
        }
        _ => false,
    };
    if !compatible {
        return Err(RhiError::invalid(
            KIND,
            "the view dimension does not fit the texture's dimension, size or layer range",
        ));
    }
    if tex.sample_count > 1 && dimension != TextureViewDimension::D2 {
        return Err(RhiError::invalid(
            KIND,
            "a view of a multisampled texture is 2D",
        ));
    }
    match desc.aspect {
        TextureAspect::All => {}
        TextureAspect::DepthOnly if tex.format.has_depth() => {}
        TextureAspect::StencilOnly if tex.format.has_stencil() => {}
        TextureAspect::DepthOnly | TextureAspect::StencilOnly => {
            return Err(RhiError::invalid(
                KIND,
                "the aspect is not part of the texture's format",
            ));
        }
    }
    Ok(TextureViewInfo {
        texture,
        format: tex.format,
        dimension,
        aspect: desc.aspect,
        base_mip_level: desc.base_mip_level,
        mip_level_count,
        base_array_layer: desc.base_array_layer,
        array_layer_count,
    })
}

// ---------------------------------------------------------------------------------------------
// Samplers

/// What a sampler returns outside `[0, 1]` texture coordinates.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let tiling = device.create_sampler(&SamplerDescriptor {
///     address_mode_u: AddressMode::Repeat,
///     address_mode_v: AddressMode::Repeat,
///     ..SamplerDescriptor::default()
/// })?;
/// let info = device.sampler_info(tiling)?;
/// assert_eq!(info.address_modes, [AddressMode::Repeat, AddressMode::Repeat, AddressMode::ClampToEdge]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum AddressMode {
    /// The edge texel.
    #[default]
    ClampToEdge,
    /// The texture repeats.
    Repeat,
    /// The texture repeats, mirrored every other time.
    MirrorRepeat,
}

/// Texel filtering.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let trilinear = device.create_sampler(&SamplerDescriptor {
///     mag_filter: FilterMode::Linear,
///     min_filter: FilterMode::Linear,
///     mipmap_filter: FilterMode::Linear,
///     ..SamplerDescriptor::default()
/// })?;
/// assert_eq!(device.sampler_info(trilinear)?.mipmap_filter, FilterMode::Linear);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FilterMode {
    /// The nearest texel.
    #[default]
    Nearest,
    /// Linear interpolation.
    Linear,
}

/// A comparison for comparison samplers.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// // A shadow-map sampler: `textureSampleCompare` returns 1.0 where the reference is less or equal.
/// let shadow = device.create_sampler(&SamplerDescriptor {
///     compare: Some(CompareFunction::LessEqual),
///     mag_filter: FilterMode::Linear,
///     min_filter: FilterMode::Linear,
///     ..SamplerDescriptor::default()
/// })?;
/// assert_eq!(device.sampler_info(shadow)?.compare, Some(CompareFunction::LessEqual));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareFunction {
    /// Never passes.
    Never,
    /// `new < old`.
    Less,
    /// `new == old`.
    Equal,
    /// `new <= old`.
    LessEqual,
    /// `new > old`.
    Greater,
    /// `new != old`.
    NotEqual,
    /// `new >= old`.
    GreaterEqual,
    /// Always passes.
    Always,
}

/// Describes a [`Sampler`](crate::Sampler).
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let anisotropic = device.create_sampler(&SamplerDescriptor {
///     label: Some("terrain"),
///     mag_filter: FilterMode::Linear,
///     min_filter: FilterMode::Linear,
///     mipmap_filter: FilterMode::Linear,
///     anisotropy_clamp: 16,
///     ..SamplerDescriptor::default()
/// })?;
/// assert_eq!(device.sampler_info(anisotropic)?.anisotropy_clamp, 16);
/// // Anisotropy needs every filter to be linear.
/// let result = device.create_sampler(&SamplerDescriptor { anisotropy_clamp: 16, ..SamplerDescriptor::default() });
/// assert!(matches!(result, Err(RhiError::InvalidDescriptor { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerDescriptor<'a> {
    /// A debug label, passed to the backend.
    pub label: Option<&'a str>,
    /// Addressing along `u`.
    pub address_mode_u: AddressMode,
    /// Addressing along `v`.
    pub address_mode_v: AddressMode,
    /// Addressing along `w`.
    pub address_mode_w: AddressMode,
    /// Filtering when magnified.
    pub mag_filter: FilterMode,
    /// Filtering when minified.
    pub min_filter: FilterMode,
    /// Filtering between mip levels.
    pub mipmap_filter: FilterMode,
    /// The smallest level of detail; finite and at least 0.
    pub lod_min_clamp: f32,
    /// The largest level of detail; finite and at least `lod_min_clamp`.
    pub lod_max_clamp: f32,
    /// `Some` makes a comparison sampler.
    pub compare: Option<CompareFunction>,
    /// 1 to 16; above 1 every filter must be [`FilterMode::Linear`].
    pub anisotropy_clamp: u16,
}

impl Default for SamplerDescriptor<'_> {
    fn default() -> Self {
        Self {
            label: None,
            address_mode_u: AddressMode::default(),
            address_mode_v: AddressMode::default(),
            address_mode_w: AddressMode::default(),
            mag_filter: FilterMode::default(),
            min_filter: FilterMode::default(),
            mipmap_filter: FilterMode::default(),
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
        }
    }
}

/// A live sampler's properties.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let sampler = device.create_sampler(&SamplerDescriptor { lod_max_clamp: 4.0, ..SamplerDescriptor::default() })?;
/// assert_eq!(device.sampler_info(sampler)?.lod_clamp, [0.0, 4.0]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SamplerInfo {
    /// Addressing along `u`, `v`, `w`.
    pub address_modes: [AddressMode; 3],
    /// Filtering when magnified.
    pub mag_filter: FilterMode,
    /// Filtering when minified.
    pub min_filter: FilterMode,
    /// Filtering between mip levels.
    pub mipmap_filter: FilterMode,
    /// The level-of-detail range.
    pub lod_clamp: [f32; 2],
    /// The comparison, for a comparison sampler.
    pub compare: Option<CompareFunction>,
    /// The anisotropy clamp.
    pub anisotropy_clamp: u16,
}

pub(crate) fn validate_sampler(desc: &SamplerDescriptor<'_>) -> Result<SamplerInfo, RhiError> {
    const KIND: ResourceKind = ResourceKind::Sampler;
    let (min, max) = (desc.lod_min_clamp, desc.lod_max_clamp);
    if !min.is_finite() || !max.is_finite() || min < 0.0 || max < min {
        return Err(RhiError::invalid(
            KIND,
            "the LOD clamp is not a finite range starting at 0 or above",
        ));
    }
    if !(1..=16).contains(&desc.anisotropy_clamp) {
        return Err(RhiError::invalid(KIND, "anisotropy_clamp is not in 1..=16"));
    }
    let all_linear = [desc.mag_filter, desc.min_filter, desc.mipmap_filter]
        .iter()
        .all(|filter| *filter == FilterMode::Linear);
    if desc.anisotropy_clamp > 1 && !all_linear {
        return Err(RhiError::invalid(
            KIND,
            "anisotropic filtering needs every filter to be Linear",
        ));
    }
    Ok(SamplerInfo {
        address_modes: [
            desc.address_mode_u,
            desc.address_mode_v,
            desc.address_mode_w,
        ],
        mag_filter: desc.mag_filter,
        min_filter: desc.min_filter,
        mipmap_filter: desc.mipmap_filter,
        lod_clamp: [min, max],
        compare: desc.compare,
        anisotropy_clamp: desc.anisotropy_clamp,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn tex(size: (u32, u32, u32), dimension: TextureDimension) -> TextureDescriptor<'static> {
        TextureDescriptor {
            size: Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: size.2,
            },
            dimension,
            usage: TextureUsages::TEXTURE_BINDING,
            ..TextureDescriptor::default()
        }
    }

    fn reason(err: RhiError) -> &'static str {
        match err {
            RhiError::InvalidDescriptor { reason, .. } => reason,
            other => panic!("expected InvalidDescriptor, got {other:?}"),
        }
    }

    #[test]
    fn buffer_rules() {
        let limits = Limits::default();
        let ok = BufferDescriptor {
            size: 256,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            ..BufferDescriptor::default()
        };
        assert_eq!(validate_buffer(&ok, &limits).unwrap().size, 256);
        let empty = BufferDescriptor {
            usage: BufferUsages::empty(),
            ..ok.clone()
        };
        assert_eq!(
            reason(validate_buffer(&empty, &limits).unwrap_err()),
            "usage is empty"
        );
        let zero = BufferDescriptor {
            size: 0,
            ..ok.clone()
        };
        assert_eq!(
            reason(validate_buffer(&zero, &limits).unwrap_err()),
            "size is zero"
        );
        let mixed = BufferDescriptor {
            usage: BufferUsages::MAP_READ | BufferUsages::VERTEX,
            ..ok.clone()
        };
        assert!(validate_buffer(&mixed, &limits).is_err());
        let huge = BufferDescriptor {
            size: limits.max_buffer_size + 1,
            ..ok
        };
        assert!(matches!(
            validate_buffer(&huge, &limits),
            Err(RhiError::LimitExceeded {
                limit: "max_buffer_size",
                ..
            })
        ));
    }

    #[test]
    fn texture_bytes_cover_the_mip_chain() {
        let limits = Limits::default();
        let desc = TextureDescriptor {
            mip_level_count: 3,
            ..tex((4, 4, 2), TextureDimension::D2)
        };
        // (16 + 4 + 1) texels * 4 bytes * 2 layers.
        assert_eq!(
            validate_texture(&desc, &limits, Features::empty())
                .unwrap()
                .1,
            168
        );
        let volume = tex((4, 4, 4), TextureDimension::D3);
        assert_eq!(
            validate_texture(&volume, &limits, Features::empty())
                .unwrap()
                .1,
            256
        );
    }

    #[test]
    fn texture_rules() {
        let limits = Limits::default();
        let too_many_mips = TextureDescriptor {
            mip_level_count: 4,
            ..tex((4, 4, 1), TextureDimension::D2)
        };
        assert!(validate_texture(&too_many_mips, &limits, Features::empty()).is_err());
        assert!(
            validate_texture(
                &tex((4, 2, 1), TextureDimension::D1),
                &limits,
                Features::empty()
            )
            .is_err()
        );
        assert!(matches!(
            validate_texture(
                &tex((8193, 1, 1), TextureDimension::D2),
                &limits,
                Features::empty()
            ),
            Err(RhiError::LimitExceeded {
                limit: "max_texture_dimension_2d",
                ..
            })
        ));
        let depth_3d = TextureDescriptor {
            format: TextureFormat::Depth32Float,
            ..tex((4, 4, 4), TextureDimension::D3)
        };
        assert!(validate_texture(&depth_3d, &limits, Features::empty()).is_err());
        let srgb_storage = TextureDescriptor {
            format: TextureFormat::Rgba8UnormSrgb,
            usage: TextureUsages::STORAGE_BINDING,
            ..tex((4, 4, 1), TextureDimension::D2)
        };
        assert!(validate_texture(&srgb_storage, &limits, Features::empty()).is_err());
        let msaa = TextureDescriptor {
            sample_count: 4,
            usage: TextureUsages::RENDER_ATTACHMENT,
            ..tex((64, 64, 1), TextureDimension::D2)
        };
        assert_eq!(
            validate_texture(&msaa, &limits, Features::empty())
                .unwrap()
                .1,
            64 * 64 * 4 * 4
        );
        let msaa_sampled_only = TextureDescriptor {
            usage: TextureUsages::TEXTURE_BINDING,
            ..msaa.clone()
        };
        assert!(validate_texture(&msaa_sampled_only, &limits, Features::empty()).is_err());
        let three_samples = TextureDescriptor {
            sample_count: 3,
            ..msaa
        };
        assert!(validate_texture(&three_samples, &limits, Features::empty()).is_err());
    }

    #[test]
    fn view_defaults_and_rules() {
        let limits = Limits::default();
        use crate::handle::Handle as _;
        let handle = Texture::from_raw(crate::handle::RawHandle {
            device: 1,
            index: 0,
            generation: 0,
        });
        let (cube_tex, _) = validate_texture(
            &TextureDescriptor {
                mip_level_count: 2,
                ..tex((8, 8, 6), TextureDimension::D2)
            },
            &limits,
            Features::empty(),
        )
        .unwrap();
        let all =
            validate_texture_view(handle, &cube_tex, &TextureViewDescriptor::default()).unwrap();
        assert_eq!(all.dimension, TextureViewDimension::D2Array);
        assert_eq!((all.mip_level_count, all.array_layer_count), (2, 6));
        let cube = TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            ..TextureViewDescriptor::default()
        };
        assert!(validate_texture_view(handle, &cube_tex, &cube).is_ok());
        let one_layer_cube = TextureViewDescriptor {
            array_layer_count: Some(1),
            ..cube
        };
        assert!(validate_texture_view(handle, &cube_tex, &one_layer_cube).is_err());
        let past_mips = TextureViewDescriptor {
            base_mip_level: 2,
            ..TextureViewDescriptor::default()
        };
        assert!(validate_texture_view(handle, &cube_tex, &past_mips).is_err());
        let overflow = TextureViewDescriptor {
            base_array_layer: u32::MAX,
            array_layer_count: Some(2),
            ..TextureViewDescriptor::default()
        };
        assert!(validate_texture_view(handle, &cube_tex, &overflow).is_err());
        let depth_aspect = TextureViewDescriptor {
            aspect: TextureAspect::DepthOnly,
            ..TextureViewDescriptor::default()
        };
        assert!(validate_texture_view(handle, &cube_tex, &depth_aspect).is_err());
    }

    #[test]
    fn sampler_rules() {
        assert!(validate_sampler(&SamplerDescriptor::default()).is_ok());
        let nan = SamplerDescriptor {
            lod_max_clamp: f32::NAN,
            ..SamplerDescriptor::default()
        };
        assert!(validate_sampler(&nan).is_err());
        let aniso_nearest = SamplerDescriptor {
            anisotropy_clamp: 8,
            ..SamplerDescriptor::default()
        };
        assert!(validate_sampler(&aniso_nearest).is_err());
        let aniso = SamplerDescriptor {
            anisotropy_clamp: 16,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..SamplerDescriptor::default()
        };
        assert!(validate_sampler(&aniso).is_ok());
        let zero = SamplerDescriptor {
            anisotropy_clamp: 0,
            ..SamplerDescriptor::default()
        };
        assert!(validate_sampler(&zero).is_err());
    }
}
