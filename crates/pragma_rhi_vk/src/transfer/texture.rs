//! Native textures, views and samplers with per-subresource image layout tracking
//! (DECISIONS.md #57).
//!
//! Every subresource (one mip of one layer; a 3D mip is one subresource) has the layout the
//! last accepted submission left it in. A stream records against a tentative copy that
//! replaces the committed one only after the queue accepted it, so a rejected or failed
//! submission changes nothing. A subresource in `UNDEFINED` has never been written: it is
//! zeroed before its first use, unless a copy overwrites all of it.
use super::memory::Accounts;
use super::present::{Gates, Queue, Swapped};
use super::staging::Place;
use super::{Adapter, Core, Device, Error, IdMap, NEXT, next_id, select_memory};
use crate::Scalar;
use crate::speed;
use ash::vk;
use std::{ops::Range, sync::atomic::Ordering};

/// Most live texture views per device.
pub const MAX_VIEWS: usize = 16384;
/// Most live samplers per device (the device may allow fewer).
pub const MAX_SAMPLERS: usize = 4000;
/// Bytes of the private zero source of compressed textures.
const ZERO_BYTES: u64 = 65_536;
/// Texels per side of one zeroing tile: 64 by 64 blocks of at most 16 bytes.
const ZERO_SIDE: u32 = 256;

macro_rules! formats {
    ($($name:ident = $vk:ident, $side:literal, $size:literal;)*) => {
        /// A texel format, mirroring the facade's.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[allow(missing_docs)]
        pub enum TexelFormat {
            $($name,)*
        }

        impl TexelFormat {
            /// Width and height of a block in texels.
            pub const fn block_side(self) -> u32 {
                match self {
                    $(Self::$name => $side,)*
                }
            }

            /// Bytes per block in a buffer.
            pub const fn block_size(self) -> u32 {
                match self {
                    $(Self::$name => $size,)*
                }
            }

            /// The preferred Vulkan format.
            pub(super) const fn vk(self) -> vk::Format {
                match self {
                    $(Self::$name => vk::Format::$vk,)*
                }
            }
        }
    };
}

formats! {
    R8Unorm = R8_UNORM, 1, 1;
    Rg8Unorm = R8G8_UNORM, 1, 2;
    Rgba8Unorm = R8G8B8A8_UNORM, 1, 4;
    Rgba8UnormSrgb = R8G8B8A8_SRGB, 1, 4;
    Bgra8Unorm = B8G8R8A8_UNORM, 1, 4;
    Bgra8UnormSrgb = B8G8R8A8_SRGB, 1, 4;
    R16Float = R16_SFLOAT, 1, 2;
    Rgba16Float = R16G16B16A16_SFLOAT, 1, 8;
    R32Float = R32_SFLOAT, 1, 4;
    Rg32Float = R32G32_SFLOAT, 1, 8;
    Rgba32Float = R32G32B32A32_SFLOAT, 1, 16;
    R32Uint = R32_UINT, 1, 4;
    Depth32Float = D32_SFLOAT, 1, 4;
    Depth24Plus = D32_SFLOAT, 1, 4;
    Depth24PlusStencil8 = D32_SFLOAT_S8_UINT, 1, 4;
    Bc1RgbaUnorm = BC1_RGBA_UNORM_BLOCK, 4, 8;
    Bc1RgbaUnormSrgb = BC1_RGBA_SRGB_BLOCK, 4, 8;
    Bc2RgbaUnorm = BC2_UNORM_BLOCK, 4, 16;
    Bc2RgbaUnormSrgb = BC2_SRGB_BLOCK, 4, 16;
    Bc3RgbaUnorm = BC3_UNORM_BLOCK, 4, 16;
    Bc3RgbaUnormSrgb = BC3_SRGB_BLOCK, 4, 16;
    Bc4RUnorm = BC4_UNORM_BLOCK, 4, 8;
    Bc4RSnorm = BC4_SNORM_BLOCK, 4, 8;
    Bc5RgUnorm = BC5_UNORM_BLOCK, 4, 16;
    Bc5RgSnorm = BC5_SNORM_BLOCK, 4, 16;
    Bc6hRgbUfloat = BC6H_UFLOAT_BLOCK, 4, 16;
    Bc6hRgbFloat = BC6H_SFLOAT_BLOCK, 4, 16;
    Bc7RgbaUnorm = BC7_UNORM_BLOCK, 4, 16;
    Bc7RgbaUnormSrgb = BC7_SRGB_BLOCK, 4, 16;
    Astc4x4Unorm = ASTC_4X4_UNORM_BLOCK, 4, 16;
    Astc4x4UnormSrgb = ASTC_4X4_SRGB_BLOCK, 4, 16;
    R8Snorm = R8_SNORM, 1, 1;
    R8Uint = R8_UINT, 1, 1;
    R8Sint = R8_SINT, 1, 1;
    Rg8Snorm = R8G8_SNORM, 1, 2;
    Rg8Uint = R8G8_UINT, 1, 2;
    Rg8Sint = R8G8_SINT, 1, 2;
    R16Uint = R16_UINT, 1, 2;
    R16Sint = R16_SINT, 1, 2;
    Rg16Uint = R16G16_UINT, 1, 4;
    Rg16Sint = R16G16_SINT, 1, 4;
    Rg16Float = R16G16_SFLOAT, 1, 4;
    R32Sint = R32_SINT, 1, 4;
    Rg32Uint = R32G32_UINT, 1, 8;
    Rg32Sint = R32G32_SINT, 1, 8;
}

/// The values a shader reads through a sampled binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleKind {
    /// Filterable floating point.
    Float,
    /// Floating point that must not be filtered.
    UnfilterableFloat,
    /// Depth.
    Depth,
    /// Unsigned integers.
    Uint,
    /// Signed integers.
    Sint,
}

impl TexelFormat {
    pub(super) const fn has_depth(self) -> bool {
        matches!(
            self,
            Self::Depth32Float | Self::Depth24Plus | Self::Depth24PlusStencil8
        )
    }
    pub(super) const fn has_stencil(self) -> bool {
        matches!(self, Self::Depth24PlusStencil8)
    }
    /// What a shader reads and writes in a color format.
    pub(super) const fn scalar(self) -> Scalar {
        match self {
            Self::R8Uint
            | Self::Rg8Uint
            | Self::R16Uint
            | Self::Rg16Uint
            | Self::R32Uint
            | Self::Rg32Uint => Scalar::Uint,
            Self::R8Sint
            | Self::Rg8Sint
            | Self::R16Sint
            | Self::Rg16Sint
            | Self::R32Sint
            | Self::Rg32Sint => Scalar::Sint,
            _ => Scalar::Float,
        }
    }
    /// Whether shaders can name the format as one of a storage image without a further feature.
    const fn storable(self) -> bool {
        matches!(
            self,
            Self::Rgba8Unorm
                | Self::Rgba16Float
                | Self::R32Float
                | Self::Rgba32Float
                | Self::R32Uint
                | Self::R32Sint
        )
    }
    /// Bytes of one channel of an integer format.
    const fn integer_bytes(self) -> u32 {
        match self {
            Self::R8Uint | Self::R8Sint | Self::Rg8Uint | Self::Rg8Sint => 1,
            Self::R16Uint | Self::R16Sint | Self::Rg16Uint | Self::Rg16Sint => 2,
            _ => 4,
        }
    }
    /// A clear value. Integers are cut to a whole number in the range of the format, since
    /// Vulkan leaves open what a larger one stores.
    pub(super) fn clear_color(self, rgba: [f64; 4]) -> vk::ClearColorValue {
        let above = 32u32.saturating_sub(self.integer_bytes().saturating_mul(8));
        match self.scalar() {
            Scalar::Uint => vk::ClearColorValue {
                uint32: rgba.map(|v| (v as u32).min(u32::MAX >> above)),
            },
            Scalar::Sint => vk::ClearColorValue {
                int32: rgba.map(|v| (v as i32).clamp(i32::MIN >> above, i32::MAX >> above)),
            },
            Scalar::Float => vk::ClearColorValue {
                float32: rgba.map(|v| v as f32),
            },
        }
    }
    const fn astc(self) -> bool {
        matches!(self, Self::Astc4x4Unorm | Self::Astc4x4UnormSrgb)
    }
    pub(super) const fn compressed(self) -> bool {
        self.block_side() > 1
    }
    fn aspects(self) -> vk::ImageAspectFlags {
        if self.has_stencil() {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        } else if self.has_depth() {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        }
    }

    /// Whether a view of this format and aspect yields `sample` values.
    pub(super) fn samples_as(self, aspect: ViewAspect, sample: SampleKind) -> bool {
        use SampleKind as S;
        if self.has_depth() {
            let depth =
                aspect == ViewAspect::Depth || (aspect == ViewAspect::All && !self.has_stencil());
            return match sample {
                S::Depth | S::UnfilterableFloat => depth,
                S::Uint => aspect == ViewAspect::Stencil,
                S::Float | S::Sint => false,
            };
        }
        match self.scalar() {
            Scalar::Uint => sample == S::Uint,
            Scalar::Sint => sample == S::Sint,
            _ if matches!(self, Self::R32Float | Self::Rg32Float | Self::Rgba32Float) => {
                sample == S::UnfilterableFloat
            }
            _ => matches!(sample, S::Float | S::UnfilterableFloat),
        }
    }
}

/// What a device does with the 2D textures of a format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[allow(clippy::struct_excessive_bools)]
pub struct FormatSupport {
    /// Textures of it exist, and are copied and zeroed.
    pub copies: bool,
    /// Sampled or loaded by a shader.
    pub sampled: bool,
    /// Sampled with a linear filter.
    pub filterable: bool,
    /// Read and written as a storage image.
    pub storage: bool,
    /// A color or depth attachment.
    pub attachment: bool,
    /// A color attachment that blends.
    pub blendable: bool,
    /// An attachment with four samples.
    pub four_samples: bool,
}

/// The dimensionality of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ImageKind {
    /// One-dimensional.
    D1,
    /// Two-dimensional, possibly with array layers.
    D2,
    /// Three-dimensional.
    D3,
}

/// What a texture may be used for. Every texture can be zeroed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
#[allow(clippy::struct_excessive_bools)]
pub struct ImageUse {
    /// The source of a copy.
    pub copy_src: bool,
    /// The destination of a copy.
    pub copy_dst: bool,
    /// Sampled or loaded by a shader.
    pub sampled: bool,
    /// Read and written as a storage image.
    pub storage: bool,
    /// A color or depth attachment.
    pub attachment: bool,
}

impl ImageUse {
    /// The given usages.
    #[allow(clippy::fn_params_excessive_bools)]
    pub const fn new(
        copy_src: bool,
        copy_dst: bool,
        sampled: bool,
        storage: bool,
        attachment: bool,
    ) -> Self {
        Self {
            copy_src,
            copy_dst,
            sampled,
            storage,
            attachment,
        }
    }
}

/// Describes a texture.
/// ```
/// use pragma_rhi_vk::{ImageKind, ImageUse, TexelFormat, TextureSpec};
/// let usage = ImageUse::new(true, true, false, false, false);
/// let spec = TextureSpec::new(ImageKind::D2, TexelFormat::Rgba8Unorm, [4, 4, 1], 3, 1, usage);
/// assert_eq!(spec.mips, 3);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TextureSpec {
    /// Dimensionality.
    pub kind: ImageKind,
    /// Texel format.
    pub format: TexelFormat,
    /// Width, height and depth (3D) or array layers.
    pub size: [u32; 3],
    /// Mip levels.
    pub mips: u32,
    /// 1 or 4.
    pub samples: u32,
    /// Allowed usages.
    pub usage: ImageUse,
}

impl TextureSpec {
    /// The layout shaders sample the texture in. For a depth attachment it is one that a pass can
    /// also test against, since a descriptor names the layout long before a pass does.
    pub(super) const fn read_layout(&self) -> vk::ImageLayout {
        if self.format.has_depth() && self.usage.attachment {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        }
    }

    /// A texture description.
    pub const fn new(
        kind: ImageKind,
        format: TexelFormat,
        size: [u32; 3],
        mips: u32,
        samples: u32,
        usage: ImageUse,
    ) -> Self {
        Self {
            kind,
            format,
            size,
            mips,
            samples,
            usage,
        }
    }

    const fn layers(&self) -> u32 {
        match self.kind {
            ImageKind::D3 => 1,
            ImageKind::D1 | ImageKind::D2 => self.size[2],
        }
    }

    /// Width, height and depth of a mip in texels.
    fn extent(&self, mip: u32) -> [u32; 3] {
        let shrink = |side: u32| side.checked_shr(mip).unwrap_or(0).max(1);
        let [width, height, depth] = self.size;
        [
            shrink(width),
            if self.kind == ImageKind::D1 {
                1
            } else {
                shrink(height)
            },
            if self.kind == ImageKind::D3 {
                shrink(depth)
            } else {
                1
            },
        ]
    }

    /// The rules Vulkan and the facade share, before the device's own limits.
    fn valid(&self) -> bool {
        let [width, height, depth] = self.size;
        let largest = match self.kind {
            ImageKind::D1 => width,
            ImageKind::D2 => width.max(height),
            ImageKind::D3 => width.max(height).max(depth),
        };
        let shape = width > 0
            && height > 0
            && depth > 0
            && (self.kind != ImageKind::D1 || (height == 1 && depth == 1))
            && self.mips > 0
            && self.mips <= u32::BITS.saturating_sub(largest.leading_zeros());
        let format = self.format;
        let blocks = !format.compressed()
            || (self.kind == ImageKind::D2
                && width.is_multiple_of(format.block_side())
                && height.is_multiple_of(format.block_side())
                && !self.usage.storage
                && !self.usage.attachment);
        let depth_rules =
            !format.has_depth() || (self.kind == ImageKind::D2 && !self.usage.storage);
        let samples = self.samples == 1
            || (self.samples == 4
                && self.kind == ImageKind::D2
                && self.mips == 1
                && depth == 1
                && self.usage.attachment
                && !self.usage.storage
                && !format.compressed());
        shape && blocks && depth_rules && samples
    }
}

/// The dimension a view presents to shaders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum ViewKind {
    D1,
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
    /// Two dimensions and several samples: what a binding holds and a module reads. The view
    /// that is bound there is a [`Self::D2`] one of a multisampled texture.
    D2Multisampled,
}

/// The aspects a view covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ViewAspect {
    /// Every aspect of the format.
    All,
    /// Depth only.
    Depth,
    /// Stencil only.
    Stencil,
}

/// Describes a view of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ViewSpec {
    /// Presented dimension.
    pub kind: ViewKind,
    /// Aspects.
    pub aspect: ViewAspect,
    /// First mip and mip count.
    pub mips: [u32; 2],
    /// First layer and layer count.
    pub layers: [u32; 2],
}

impl ViewSpec {
    /// A view description.
    pub const fn new(kind: ViewKind, aspect: ViewAspect, mips: [u32; 2], layers: [u32; 2]) -> Self {
        Self {
            kind,
            aspect,
            mips,
            layers,
        }
    }
}

/// How coordinates outside [0, 1] are addressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum Address {
    ClampToEdge,
    Repeat,
    MirrorRepeat,
}

/// A depth comparison of a comparison sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[allow(missing_docs)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

/// Describes a sampler.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SamplerSpec {
    /// Addressing of u, v and w.
    pub address: [Address; 3],
    /// Linear magnification, minification and mip filtering.
    pub linear: [bool; 3],
    /// Minimum and maximum level of detail.
    pub lod: [f32; 2],
    /// Comparison of a comparison sampler.
    pub compare: Option<Compare>,
    /// Requested anisotropy, clamped to what the device offers.
    pub anisotropy: u16,
}

impl SamplerSpec {
    /// A sampler description.
    pub const fn new(
        address: [Address; 3],
        linear: [bool; 3],
        lod: [f32; 2],
        compare: Option<Compare>,
        anisotropy: u16,
    ) -> Self {
        Self {
            address,
            linear,
            lod,
            compare,
            anisotropy,
        }
    }
}

/// The optional block-compressed families a device enables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Compression {
    /// BC1 to BC7.
    pub bc: bool,
    /// ASTC low dynamic range.
    pub astc: bool,
}

impl Compression {
    /// The given families.
    pub const fn new(bc: bool, astc: bool) -> Self {
        Self { bc, astc }
    }
}

/// Where rows of a copy lie in a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BufferLayout {
    /// Byte offset of the first block.
    pub offset: u64,
    /// Bytes between block rows.
    pub bytes_per_row: u64,
    /// Block rows between slices.
    pub rows_per_image: u64,
}

impl BufferLayout {
    /// A buffer layout.
    pub const fn new(offset: u64, bytes_per_row: u64, rows_per_image: u64) -> Self {
        Self {
            offset,
            bytes_per_row,
            rows_per_image,
        }
    }
}

/// A position in one mip of a texture: texels in x and y, the layer or depth slice in z.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TexturePoint {
    /// The texture's id.
    pub texture: u64,
    /// Mip level.
    pub mip: u32,
    /// Texel x and y and the first layer or slice.
    pub origin: [u32; 3],
}

impl TexturePoint {
    /// A position in a mip.
    pub const fn new(texture: u64, mip: u32, origin: [u32; 3]) -> Self {
        Self {
            texture,
            mip,
            origin,
        }
    }
}

/// A copy with a texture on at least one side. Sizes are width and height in texels, block
/// aligned, and the number of layers or slices.
#[derive(Clone, Copy, Debug)]
pub(super) enum ImageCopy {
    FromBuffer(u64, BufferLayout, TexturePoint, [u32; 3]),
    ToBuffer(TexturePoint, u64, BufferLayout, [u32; 3]),
    Between(TexturePoint, TexturePoint, [u32; 3]),
}

/// The view a frame of a surface comes with.
const DEFAULT_VIEW: ViewSpec = ViewSpec::new(ViewKind::D2, ViewAspect::All, [0, 1], [0, 1]);

struct Image {
    raw: vk::Image,
    memory: vk::DeviceMemory,
    bytes: u64,
    /// The heap the bytes are of.
    heap: usize,
    spec: TextureSpec,
    format: vk::Format,
    cube: bool,
    /// Its place in a swapchain, which owns the image, and its default view.
    swapped: Option<Swapped>,
    default_view: Option<u64>,
    /// Whether the device filters this format linearly.
    filterable: bool,
    /// Layout of every subresource after the last accepted submission, layer by layer.
    layouts: Vec<vk::ImageLayout>,
    /// The same while a stream is recorded; valid when `stamp` names the stream.
    pending: Vec<vk::ImageLayout>,
    stamp: u64,
    last: u64,
    dead: bool,
}

impl Image {
    fn index(&self, mip: u32, layer: u32) -> Option<usize> {
        let at = u64::from(layer)
            .checked_mul(u64::from(self.spec.mips))?
            .checked_add(u64::from(mip))?;
        usize::try_from(at).ok()
    }
}

pub(super) struct View {
    pub(super) raw: vk::ImageView,
    pub(super) texture: u64,
    pub(super) spec: ViewSpec,
    pub(super) last: u64,
    dead: bool,
}

impl View {
    /// The mips and layers the view covers.
    pub(super) fn ranges(&self) -> (Range<u32>, Range<u32>) {
        let [mip, mips] = self.spec.mips;
        let [layer, layers] = self.spec.layers;
        (
            mip..mip.saturating_add(mips),
            layer..layer.saturating_add(layers),
        )
    }
}

pub(super) struct Sampler {
    pub(super) raw: vk::Sampler,
    pub(super) comparison: bool,
    /// Whether it reads more than the nearest texel.
    pub(super) filtering: bool,
    pub(super) last: u64,
    dead: bool,
}

/// What a render pass needs to know about one view.
pub(super) struct Target {
    pub(super) texture: u64,
    pub(super) image: vk::Image,
    pub(super) format: TexelFormat,
    /// The format the image was created with.
    pub(super) raw_format: vk::Format,
    pub(super) usage: ImageUse,
    pub(super) samples: u32,
    pub(super) kind: ViewKind,
    /// Whether the view covers every aspect of the format.
    pub(super) whole_aspect: bool,
    pub(super) mips: Range<u32>,
    pub(super) layers: Range<u32>,
    /// Width and height of the view's first mip.
    pub(super) extent: [u32; 2],
}

/// Texture state of a device.
#[derive(Default)]
pub(super) struct State {
    images: IdMap<Image>,
    views: IdMap<View>,
    samplers: IdMap<Sampler>,
    enabled: Compression,
    anisotropy: bool,
    /// The private zero source of compressed textures, created with the first of them.
    pub(super) zero: Option<u64>,
    /// Textures the current stream touched; capacity covers every live texture.
    touched: Vec<u64>,
    stream: u64,
    /// Live textures that belong to swapchains.
    swapped: Vec<(u64, Swapped)>,
    /// The device's count of retired swapchains when `swapped` was last checked.
    seen: u64,
    pub(super) gates: Gates,
}

impl State {
    pub(super) fn enable(&mut self, enabled: Compression, anisotropy: bool) {
        self.enabled = enabled;
        self.anisotropy = anisotropy;
    }

    pub(super) fn images(&self) -> usize {
        self.images.len().saturating_sub(self.swapped.len())
    }

    /// A live view.
    pub(super) fn view(&self, id: u64) -> Result<&View, Error> {
        self.views
            .get(&id)
            .filter(|v| !v.dead)
            .ok_or(Error::ForeignOwner)
    }

    pub(super) fn sampler(&self, id: u64) -> Result<&Sampler, Error> {
        self.samplers
            .get(&id)
            .filter(|s| !s.dead)
            .ok_or(Error::ForeignOwner)
    }

    /// The description of a live texture.
    pub(super) fn spec(&self, id: u64) -> Result<&TextureSpec, Error> {
        self.images
            .get(&id)
            .filter(|i| !i.dead)
            .map(|i| &i.spec)
            .ok_or(Error::ForeignOwner)
    }

    pub(super) fn filterable(&self, id: u64) -> Result<bool, Error> {
        self.images
            .get(&id)
            .map(|i| i.filterable)
            .ok_or(Error::ForeignOwner)
    }

    /// The Vulkan format a texture was given.
    fn raw_format(&self, id: u64) -> Result<vk::Format, Error> {
        self.images
            .get(&id)
            .map(|i| i.format)
            .ok_or(Error::ForeignOwner)
    }

    /// A live view as an attachment.
    pub(super) fn target(&self, view: u64) -> Result<Target, Error> {
        let view = self.view(view)?;
        let image = self
            .images
            .get(&view.texture)
            .filter(|i| !i.dead)
            .ok_or(Error::ForeignOwner)?;
        let (mips, layers) = view.ranges();
        let [width, height, _] = image.spec.extent(mips.start);
        Ok(Target {
            texture: view.texture,
            image: image.raw,
            format: image.spec.format,
            raw_format: image.format,
            usage: image.spec.usage,
            samples: image.spec.samples,
            kind: view.spec.kind,
            whole_aspect: view.spec.aspect == ViewAspect::All,
            mips,
            layers,
            extent: [width, height],
        })
    }

    /// The tracked layouts of a texture.
    #[cfg(test)]
    pub(super) fn layouts(&self, id: u64) -> Option<Vec<vk::ImageLayout>> {
        self.images.get(&id).map(|i| i.layouts.clone())
    }

    /// The stream discards a subresource: it reads as never written again.
    pub(super) fn forget(&mut self, id: u64, mip: u32, layer: u32) -> Result<(), Error> {
        let image = self.touch(id)?;
        *image
            .index(mip, layer)
            .and_then(|i| image.pending.get_mut(i))
            .ok_or(Error::Invalid)? = vk::ImageLayout::UNDEFINED;
        Ok(())
    }

    /// Mark a view or sampler of a submitted group used at `index`.
    pub(super) fn used(&mut self, view: Option<u64>, sampler: Option<u64>, index: u64) {
        if let Some(view) = view.and_then(|id| self.views.get_mut(&id)) {
            view.last = index;
            if let Some(image) = self.images.get_mut(&view.texture) {
                image.last = index;
            }
        }
        if let Some(sampler) = sampler.and_then(|id| self.samplers.get_mut(&id)) {
            sampler.last = index;
        }
    }

    /// Start recording a stream: forget the tentative layouts of the previous one.
    pub(super) fn begin(&mut self) {
        self.stream = self.stream.wrapping_add(1);
        self.touched.clear();
        self.gates.images.clear();
    }

    /// The queue accepted the stream as submission `index`: the tentative layouts hold.
    pub(super) fn commit(&mut self, index: u64) {
        for id in self.touched.drain(..) {
            if let Some(image) = self.images.get_mut(&id) {
                image.layouts.copy_from_slice(&image.pending);
                image.last = index;
            }
        }
    }

    fn touch(&mut self, id: u64) -> Result<&mut Image, Error> {
        let stream = self.stream;
        let image = self.images.get_mut(&id).ok_or(Error::ForeignOwner)?;
        if image.dead {
            // Live when the stream was validated: only a surface can end one meanwhile.
            return Err(super::present::SurfaceFault::StaleFrame.into());
        }
        if image.stamp != stream {
            image.pending.copy_from_slice(&image.layouts);
            image.stamp = stream;
            // Never grows past the capacity reserved at creation.
            self.touched.push(id);
            if image.swapped.is_some() {
                self.gates.images.push(id);
            }
        }
        Ok(image)
    }

    /// The semaphores of the stream's submission: the device's timeline, and those of every
    /// acquired image it used. Refused when such an image's frame has ended.
    pub(super) fn gate(
        &mut self,
        queue: &mut Queue,
        timeline: vk::Semaphore,
        index: u64,
    ) -> Result<(), Error> {
        self.gates.open(timeline, index);
        let mut at = 0usize;
        while let Some(id) = self.gates.images.get(at).copied() {
            at = at.saturating_add(1);
            let place = self.swapped(id).ok_or(Error::Invalid)?;
            self.gates.pass(queue, place)?;
        }
        Ok(())
    }

    /// The place of a texture in a swapchain.
    pub(super) fn swapped(&self, id: u64) -> Option<Swapped> {
        self.images.get(&id).and_then(|i| i.swapped)
    }

    /// The texture is a newly acquired image: nobody wrote it.
    pub(super) fn renew(&mut self, id: u64) {
        if let Some(image) = self.images.get_mut(&id) {
            image.layouts.fill(vk::ImageLayout::UNDEFINED);
        }
    }

    /// Release the entries of swapchains that surfaces retired since the last call. A surface
    /// can do that at any time and on any thread, but not while `queue` is locked: until then
    /// every image that is not dead after this call exists.
    pub(super) fn purge(&mut self, core: &Core, queue: &Queue) {
        if self.swapped.is_empty() {
            return;
        }
        let retired = core.retired.load(Ordering::Acquire);
        if std::mem::replace(&mut self.seen, retired) == retired {
            return;
        }
        let mut list = std::mem::take(&mut self.swapped);
        list.retain(|(id, at)| {
            let there = queue.has(*at);
            if !there {
                self.kill(*id);
            }
            there
        });
        self.swapped = list;
    }

    /// Invalidate a texture and its views.
    fn kill(&mut self, id: u64) {
        if let Some(image) = self.images.get_mut(&id) {
            image.dead = true;
            for view in self.views.values_mut().filter(|v| v.texture == id) {
                view.dead = true;
            }
        }
    }

    /// Free released objects whose last submission completed. Returns the freed bytes.
    #[allow(unsafe_code)]
    fn retire(&mut self, r: &ash::Device, completed: u64, accounts: &mut Accounts) {
        let idle = |dead: bool, last: u64| dead && last <= completed;
        // SAFETY: a released object is unreachable and every submission that used it has
        // completed (or the device drained). Each handle was created by this device and is
        // removed from its table as it is destroyed. Views go before their images: a view's
        // last use also marks its image, so an image never retires before its views. An image
        // of a swapchain belongs to the swapchain, which destroys it.
        unsafe {
            self.views.retain(|_, v| {
                let go = idle(v.dead, v.last);
                if go {
                    r.destroy_image_view(v.raw, None);
                }
                !go
            });
            self.samplers.retain(|_, s| {
                let go = idle(s.dead, s.last);
                if go {
                    r.destroy_sampler(s.raw, None);
                }
                !go
            });
            self.images.retain(|_, i| {
                let go = idle(i.dead, i.last);
                if go {
                    accounts.give(i.heap, i.bytes);
                    if i.swapped.is_none() {
                        r.destroy_image(i.raw, None);
                        r.free_memory(i.memory, None);
                    }
                }
                !go
            });
        }
    }

    /// Teardown after the device drained.
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        self.views.values_mut().for_each(|v| v.dead = true);
        self.samplers.values_mut().for_each(|s| s.dead = true);
        self.images.values_mut().for_each(|i| i.dead = true);
        // The accounts go with the device.
        self.retire(r, u64::MAX, &mut Accounts::default());
    }
}

/// Records image work into a command buffer that the translator is recording.
pub(super) struct Recorder<'a> {
    raw: &'a ash::Device,
    cmd: vk::CommandBuffer,
    stages: vk::PipelineStageFlags,
    /// For the switches of `crate::speed` alone.
    waiting: std::cell::RefCell<Waiting>,
}

/// Layout changes that wait to be recorded in one call, and what the next one has to cover.
#[derive(Default)]
struct Waiting {
    from: vk::PipelineStageFlags,
    to: vk::PipelineStageFlags,
    images: Vec<vk::ImageMemoryBarrier<'static>>,
    /// Since the last global dependency there were only passes that write attachments alone.
    passes: bool,
}

impl<'a> Recorder<'a> {
    /// # Safety
    /// `cmd` is a command buffer of `raw` in the recording state, exclusively owned by the
    /// caller for the recorder's life, on a graphics and compute queue family. Every id later
    /// passed to the recorder was validated against this device before recording began, and
    /// `stages` are the stages whose work the stream's dependencies cover.
    #[allow(unsafe_code)]
    pub(super) unsafe fn new(
        raw: &'a ash::Device,
        cmd: vk::CommandBuffer,
        stages: vk::PipelineStageFlags,
    ) -> Self {
        Self {
            raw,
            cmd,
            stages,
            waiting: Default::default(),
        }
    }

    /// Every write and every access the stream's stages can make.
    fn accesses(&self) -> (vk::AccessFlags, vk::AccessFlags) {
        use vk::AccessFlags as A;
        let mut write = A::SHADER_WRITE | A::TRANSFER_WRITE;
        let mut any = write | A::SHADER_READ | A::TRANSFER_READ;
        if self
            .stages
            .contains(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        {
            write |= A::COLOR_ATTACHMENT_WRITE | A::DEPTH_STENCIL_ATTACHMENT_WRITE;
            any |= write
                | A::COLOR_ATTACHMENT_READ
                | A::DEPTH_STENCIL_ATTACHMENT_READ
                | A::VERTEX_ATTRIBUTE_READ
                | A::INDEX_READ;
        }
        (write, any)
    }

    /// A global memory dependency between the stream's commands.
    #[allow(unsafe_code)]
    pub(super) fn sync(&self) {
        use vk::AccessFlags as A;
        let (write, any) = self.accesses();
        if Self::merges() {
            let mut waiting = self.waiting.borrow_mut();
            waiting.passes = false;
            waiting.from |= self.stages;
            waiting.to |= self.stages;
            self.record_waiting(&mut waiting, true);
            return;
        }
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(write)
            .dst_access_mask(any | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ)];
        // SAFETY: recording outside a render pass, per the constructor.
        unsafe {
            self.raw.cmd_pipeline_barrier(
                self.cmd,
                self.stages,
                self.stages,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Whether the layout changes of a command are recorded in one call with its dependency.
    pub(super) fn merges() -> bool {
        speed::on("merged-barriers") || speed::on("typed-barriers")
    }

    /// Whether passes wait for what they read and write in place of everything.
    fn typed() -> bool {
        speed::on("typed-barriers")
    }

    /// The dependency of a command whose layouts are asked for. Without the switches it was
    /// recorded before them.
    pub(super) fn ready(&self) {
        if Self::merges() {
            self.sync();
        }
    }

    /// The dependency of a pass, after its layouts. `stores` says that its shaders write.
    pub(super) fn enter_pass(&self, stores: bool) {
        if Self::typed() && self.waiting.borrow().passes && !stores {
            self.record_waiting(&mut self.waiting.borrow_mut(), false);
        } else {
            self.sync();
        }
        self.waiting.borrow_mut().passes = !stores;
    }

    /// One call for everything that waits, and with `global` for all memory.
    #[allow(unsafe_code)]
    fn record_waiting(&self, waiting: &mut Waiting, global: bool) {
        use vk::AccessFlags as A;
        if !global && waiting.images.is_empty() {
            return;
        }
        let (write, any) = self.accesses();
        let memory = [vk::MemoryBarrier::default()
            .src_access_mask(write)
            .dst_access_mask(any | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ)];
        // SAFETY: as in `sync` and `layout_change`, whose barriers these are; no two of them
        // name the same subresource.
        unsafe {
            self.raw.cmd_pipeline_barrier(
                self.cmd,
                waiting.from,
                waiting.to,
                vk::DependencyFlags::empty(),
                if global { &memory } else { &[] },
                &[],
                &waiting.images,
            );
        }
        waiting.images.clear();
        waiting.from = vk::PipelineStageFlags::empty();
        waiting.to = vk::PipelineStageFlags::empty();
    }

    /// The stages and accesses that use an image in `layout`, for `typed-barriers`: a texture is
    /// taken to be read by fragments alone.
    fn users(&self, layout: vk::ImageLayout) -> (vk::PipelineStageFlags, [vk::AccessFlags; 2]) {
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as P};
        let depth = P::EARLY_FRAGMENT_TESTS | P::LATE_FRAGMENT_TESTS;
        let (color, tests) = (A::COLOR_ATTACHMENT_WRITE, A::DEPTH_STENCIL_ATTACHMENT_WRITE);
        match layout {
            L::COLOR_ATTACHMENT_OPTIMAL => (
                P::COLOR_ATTACHMENT_OUTPUT,
                [color, color | A::COLOR_ATTACHMENT_READ],
            ),
            L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => {
                (depth, [tests, tests | A::DEPTH_STENCIL_ATTACHMENT_READ])
            }
            L::DEPTH_STENCIL_READ_ONLY_OPTIMAL => (
                depth | P::FRAGMENT_SHADER,
                [tests, A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_READ],
            ),
            L::SHADER_READ_ONLY_OPTIMAL => (P::FRAGMENT_SHADER, [A::empty(), A::SHADER_READ]),
            _ => (self.stages, self.accesses().into()),
        }
    }

    /// Keeps a layout change for the next dependency.
    fn wait(
        &self,
        barrier: vk::ImageMemoryBarrier<'static>,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        let mut waiting = self.waiting.borrow_mut();
        let range = barrier.subresource_range;
        let end = |r: vk::ImageSubresourceRange| r.base_array_layer.saturating_add(r.layer_count);
        if waiting.images.iter().any(|b| {
            let other = b.subresource_range;
            b.image == barrier.image
                && other.base_mip_level == range.base_mip_level
                && other.base_array_layer < end(range)
                && range.base_array_layer < end(other)
        }) {
            self.record_waiting(&mut waiting, false);
        }
        let (barrier, from, to) = if Self::typed() {
            let ((from, [before, _]), (to, [_, after])) = (self.users(old), self.users(new));
            let barrier = barrier.src_access_mask(before).dst_access_mask(after);
            (barrier, from, to)
        } else {
            (barrier, self.stages, self.stages)
        };
        waiting.from |= from;
        waiting.to |= to;
        waiting.images.push(barrier);
    }

    /// Whether subresources in `before` need a barrier for their use in `layout`.
    fn moves(before: vk::ImageLayout, layout: vk::ImageLayout) -> bool {
        use vk::ImageLayout as L;
        before != layout
            || (Self::typed()
                && matches!(
                    layout,
                    L::COLOR_ATTACHMENT_OPTIMAL | L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                ))
    }

    #[allow(unsafe_code)]
    fn layout_change(
        &self,
        image: &Image,
        mip: u32,
        layers: Range<u32>,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        let (write, any) = self.accesses();
        let barrier = [vk::ImageMemoryBarrier::default()
            .image(image.raw)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(write)
            .dst_access_mask(any)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: image.spec.format.aspects(),
                base_mip_level: mip,
                level_count: 1,
                base_array_layer: layers.start,
                layer_count: layers.end.saturating_sub(layers.start),
            })];
        if Self::merges() {
            let [barrier] = barrier;
            self.wait(barrier, old, new);
            return;
        }
        // SAFETY: a live image of this device and a subresource range inside it. `old` is the
        // tracked layout. The source and destination stages chain with the global
        // dependencies of the stream, so earlier reads and writes finish first.
        unsafe {
            self.raw.cmd_pipeline_barrier(
                self.cmd,
                self.stages,
                self.stages,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barrier,
            );
        }
    }

    /// Move the subresources to `layout`, one barrier per run of layers with one old layout.
    fn transition(
        &self,
        state: &mut State,
        id: u64,
        mips: Range<u32>,
        layers: Range<u32>,
        layout: vk::ImageLayout,
        overwrites: bool,
    ) -> Result<(), Error> {
        // Contents that a pass replaces need not survive the change of the layout. What is
        // moved for a transfer may keep one of its aspects.
        let forget = overwrites
            && layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL
            && speed::on("clears-forget");
        let from = |old| {
            if forget {
                vk::ImageLayout::UNDEFINED
            } else {
                old
            }
        };
        let image = state.touch(id)?;
        for mip in mips {
            let mut run: Option<(u32, vk::ImageLayout)> = None;
            for layer in layers.clone() {
                let slot = image
                    .index(mip, layer)
                    .and_then(|i| image.pending.get_mut(i))
                    .ok_or(Error::Invalid)?;
                let old = std::mem::replace(slot, layout);
                if let Some((first, before)) = run
                    && before != old
                {
                    if Self::moves(before, layout) {
                        self.layout_change(image, mip, first..layer, from(before), layout);
                    }
                    run = None;
                }
                run.get_or_insert((layer, old));
            }
            if let Some((first, before)) = run
                && Self::moves(before, layout)
            {
                self.layout_change(image, mip, first..layers.end, from(before), layout);
            }
        }
        Ok(())
    }

    /// Zero one subresource that was never written.
    #[allow(unsafe_code)]
    fn clear(
        &self,
        image: &Image,
        zero: Option<vk::Buffer>,
        mip: u32,
        layer: u32,
    ) -> Result<(), Error> {
        self.ready();
        let target = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        let format = image.spec.format;
        let range = vk::ImageSubresourceRange {
            aspect_mask: format.aspects(),
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
        if !format.compressed() {
            // SAFETY: a live image in TRANSFER_DST with TRANSFER_DST usage; the clear
            // matches its aspects and names one subresource inside it.
            unsafe {
                if format.has_depth() {
                    self.raw.cmd_clear_depth_stencil_image(
                        self.cmd,
                        image.raw,
                        target,
                        &vk::ClearDepthStencilValue::default(),
                        &[range],
                    );
                } else {
                    self.raw.cmd_clear_color_image(
                        self.cmd,
                        image.raw,
                        target,
                        &vk::ClearColorValue::default(),
                        &[range],
                    );
                }
            }
            return Ok(());
        }
        // Compressed images cannot be cleared: copy tiles of zero blocks.
        let zero = zero.ok_or(Error::Invalid)?;
        // Refilled before every use: nothing is assumed about its contents.
        // SAFETY: the private zero buffer is live, ZERO_BYTES long and a transfer
        // destination; the dependency below makes the zeros visible to the copies.
        unsafe { self.raw.cmd_fill_buffer(self.cmd, zero, 0, ZERO_BYTES, 0) };
        self.sync();
        let [width, height, _] = image.spec.extent(mip);
        let step = usize::try_from(ZERO_SIDE).map_err(|_| Error::Invalid)?;
        for y in (0..height).step_by(step) {
            for x in (0..width).step_by(step) {
                let region = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: ZERO_SIDE,
                    buffer_image_height: ZERO_SIDE,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: offset_3d([x, y, 0])?,
                    image_extent: vk::Extent3D {
                        width: ZERO_SIDE.min(width.saturating_sub(x)),
                        height: ZERO_SIDE.min(height.saturating_sub(y)),
                        depth: 1,
                    },
                };
                // SAFETY: the zero buffer holds one tile of the largest blocks and was
                // filled above; the region starts at a tile boundary and ends
                // at the tile or the mip edge, as compressed copies require.
                unsafe {
                    self.raw
                        .cmd_copy_buffer_to_image(self.cmd, zero, image.raw, target, &[region]);
                }
            }
        }
        Ok(())
    }

    /// Make the subresources ready for a use in `layout`: zero what was never written unless
    /// the use overwrites all of it, then transition.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &self,
        state: &mut State,
        zero: Option<vk::Buffer>,
        id: u64,
        mips: Range<u32>,
        layers: Range<u32>,
        layout: vk::ImageLayout,
        overwrites: bool,
    ) -> Result<(), Error> {
        let mut zeroed = false;
        if !overwrites {
            for mip in mips.clone() {
                for layer in layers.clone() {
                    let image = state.touch(id)?;
                    let untouched = image
                        .index(mip, layer)
                        .and_then(|i| image.pending.get(i))
                        .is_some_and(|l| *l == vk::ImageLayout::UNDEFINED);
                    if !untouched {
                        continue;
                    }
                    self.transition(
                        state,
                        id,
                        mip..mip.saturating_add(1),
                        layer..layer.saturating_add(1),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        true,
                    )?;
                    let image = state.images.get(&id).ok_or(Error::ForeignOwner)?;
                    self.clear(image, zero, mip, layer)?;
                    zeroed = true;
                }
            }
        }
        if zeroed {
            self.sync();
        }
        self.transition(state, id, mips, layers, layout, overwrites)
    }

    /// Record a validated copy with a texture on one or both sides.
    #[allow(unsafe_code)]
    pub(super) fn copy(
        &self,
        state: &mut State,
        zero: Option<vk::Buffer>,
        copy: &ImageCopy,
        buffer: impl Fn(u64) -> Result<vk::Buffer, Error>,
    ) -> Result<(), Error> {
        use vk::ImageLayout as L;
        let one = |mip: u32| mip..mip.saturating_add(1);
        match *copy {
            ImageCopy::FromBuffer(source, layout, to, size) => {
                let spec = *state.spec(to.texture)?;
                let (region, layers) = buffer_region(&spec, layout, to, size)?;
                let whole = covers(&spec, to, size);
                let target = L::TRANSFER_DST_OPTIMAL;
                self.prepare(state, zero, to.texture, one(to.mip), layers, target, whole)?;
                self.ready();
                let image = state.images.get(&to.texture).ok_or(Error::ForeignOwner)?;
                // SAFETY: validated buffer span and image region; the image is in
                // TRANSFER_DST and both are live on this device.
                unsafe {
                    self.raw.cmd_copy_buffer_to_image(
                        self.cmd,
                        buffer(source)?,
                        image.raw,
                        target,
                        &[region],
                    );
                }
            }
            ImageCopy::ToBuffer(from, target, layout, size) => {
                let spec = *state.spec(from.texture)?;
                let (region, layers) = buffer_region(&spec, layout, from, size)?;
                let source = L::TRANSFER_SRC_OPTIMAL;
                self.prepare(
                    state,
                    zero,
                    from.texture,
                    one(from.mip),
                    layers,
                    source,
                    false,
                )?;
                self.ready();
                let image = state.images.get(&from.texture).ok_or(Error::ForeignOwner)?;
                // SAFETY: as above, with the image in TRANSFER_SRC.
                unsafe {
                    self.raw.cmd_copy_image_to_buffer(
                        self.cmd,
                        image.raw,
                        source,
                        buffer(target)?,
                        &[region],
                    );
                }
            }
            ImageCopy::Between(from, to, size) => {
                let (src, dst) = (*state.spec(from.texture)?, *state.spec(to.texture)?);
                let region = image_region(&src, from, &dst, to, size)?;
                let (source, target) = (L::TRANSFER_SRC_OPTIMAL, L::TRANSFER_DST_OPTIMAL);
                let layers = layer_range(&src, from, size);
                self.prepare(
                    state,
                    zero,
                    from.texture,
                    one(from.mip),
                    layers,
                    source,
                    false,
                )?;
                let layers = layer_range(&dst, to, size);
                let whole = covers(&dst, to, size);
                self.prepare(state, zero, to.texture, one(to.mip), layers, target, whole)?;
                self.ready();
                let first = state.images.get(&from.texture).ok_or(Error::ForeignOwner)?;
                let second = state.images.get(&to.texture).ok_or(Error::ForeignOwner)?;
                // SAFETY: validated regions of two live images of one format, in the transfer
                // layouts, without overlap inside one image.
                unsafe {
                    self.raw.cmd_copy_image(
                        self.cmd,
                        first.raw,
                        source,
                        second.raw,
                        target,
                        &[region],
                    );
                }
            }
        }
        Ok(())
    }
}

fn offset_3d([x, y, z]: [u32; 3]) -> Result<vk::Offset3D, Error> {
    let to = |v: u32| i32::try_from(v).map_err(|_| Error::Invalid);
    Ok(vk::Offset3D {
        x: to(x)?,
        y: to(y)?,
        z: to(z)?,
    })
}

/// The array layers a copy touches (a 3D mip is one subresource).
fn layer_range(spec: &TextureSpec, at: TexturePoint, size: [u32; 3]) -> Range<u32> {
    match spec.kind {
        ImageKind::D3 => 0..1,
        ImageKind::D1 | ImageKind::D2 => at.origin[2]..at.origin[2].saturating_add(size[2]),
    }
}

/// Whether a copy writes every texel of the subresources it touches.
fn covers(spec: &TextureSpec, at: TexturePoint, size: [u32; 3]) -> bool {
    let [width, height, depth] = spec.extent(at.mip);
    at.origin[0] == 0
        && at.origin[1] == 0
        && size[0] >= width
        && size[1] >= height
        && (spec.kind != ImageKind::D3 || (at.origin[2] == 0 && size[2] == depth))
}

const MISFIT: Error = Error::Texture("a copy region outside its mip or not block aligned");
const LAYOUT: Error = Error::Texture("a buffer layout does not fit the copy");

/// Checks that a region is block aligned and inside its mip, whose size is rounded up to
/// whole blocks.
fn check_region(spec: &TextureSpec, at: TexturePoint, size: [u32; 3]) -> Result<(), Error> {
    if at.mip >= spec.mips || size.contains(&0) || spec.samples != 1 {
        return Err(Error::Texture(
            "a copy of a missing mip, an empty size, or a multisampled texture",
        ));
    }
    let side = spec.format.block_side();
    let [width, height, depth] = spec.extent(at.mip);
    let slices = if spec.kind == ImageKind::D3 {
        depth
    } else {
        spec.layers()
    };
    let bounds = [
        width.checked_next_multiple_of(side).ok_or(MISFIT)?,
        height.checked_next_multiple_of(side).ok_or(MISFIT)?,
        slices,
    ];
    let aligned = [at.origin[0], at.origin[1], size[0], size[1]]
        .iter()
        .all(|v| v.is_multiple_of(side));
    let inside = at
        .origin
        .iter()
        .zip(size)
        .zip(bounds)
        .all(|((o, s), b)| o.checked_add(s).is_some_and(|end| end <= b));
    if aligned && inside {
        Ok(())
    } else {
        Err(MISFIT)
    }
}

/// The buffer-image copy of a validated region, and the layers it touches. The extent is
/// cut at the mip's real edge.
fn buffer_region(
    spec: &TextureSpec,
    layout: BufferLayout,
    at: TexturePoint,
    size: [u32; 3],
) -> Result<(vk::BufferImageCopy, Range<u32>), Error> {
    let side = spec.format.block_side();
    let block = u64::from(spec.format.block_size());
    let [width, height, _] = spec.extent(at.mip);
    // A stride that nothing follows is left out (zero means tightly packed): the caller's
    // value may not fit the region, and Vulkan bounds the row length. One that is followed
    // was already bounded by the buffer's size.
    let images = size[2] > 1;
    let rows = size[1].div_ceil(side) > 1;
    let texels = |followed: bool, blocks: u64| {
        if !followed {
            return Ok(0);
        }
        blocks
            .checked_mul(u64::from(side))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(LAYOUT)
    };
    let row_blocks = layout.bytes_per_row.checked_div(block).ok_or(LAYOUT)?;
    let row_length = texels(rows || images, row_blocks)?;
    let image_height = texels(images, layout.rows_per_image)?;
    let volume = spec.kind == ImageKind::D3;
    let layers = layer_range(spec, at, size);
    let region = vk::BufferImageCopy {
        buffer_offset: layout.offset,
        buffer_row_length: row_length,
        buffer_image_height: image_height,
        image_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: at.mip,
            base_array_layer: layers.start,
            layer_count: layers.end.saturating_sub(layers.start),
        },
        image_offset: offset_3d([
            at.origin[0],
            at.origin[1],
            if volume { at.origin[2] } else { 0 },
        ])?,
        image_extent: vk::Extent3D {
            width: size[0].min(width.saturating_sub(at.origin[0])),
            height: size[1].min(height.saturating_sub(at.origin[1])),
            depth: if volume { size[2] } else { 1 },
        },
    };
    Ok((region, layers))
}

/// The image-image copy of validated regions. A compressed mip smaller than its block can
/// only be copied to one that ends at the same place.
fn image_region(
    src: &TextureSpec,
    from: TexturePoint,
    dst: &TextureSpec,
    to: TexturePoint,
    size: [u32; 3],
) -> Result<vk::ImageCopy, Error> {
    let side = src.format.block_side();
    let (a, b) = (src.extent(from.mip), dst.extent(to.mip));
    let cut = |want: u32, ao: u32, ae: u32, bo: u32, be: u32| -> Result<u32, Error> {
        let (left, right) = (ae.saturating_sub(ao), be.saturating_sub(bo));
        let cut = want.min(left).min(right);
        // Vulkan takes whole blocks, or an extent that reaches the edge of both mips.
        if (cut == want && cut.is_multiple_of(side)) || (cut == left && cut == right) {
            Ok(cut)
        } else {
            Err(Error::Texture(
                "a compressed mip smaller than its block cannot be copied to another size",
            ))
        }
    };
    let volume = src.kind == ImageKind::D3;
    let subresource = |mip, layers: Range<u32>| vk::ImageSubresourceLayers {
        aspect_mask: src.format.aspects(),
        mip_level: mip,
        base_array_layer: layers.start,
        layer_count: layers.end.saturating_sub(layers.start),
    };
    let offset = |at: TexturePoint| {
        offset_3d([
            at.origin[0],
            at.origin[1],
            if volume { at.origin[2] } else { 0 },
        ])
    };
    Ok(vk::ImageCopy {
        src_subresource: subresource(from.mip, layer_range(src, from, size)),
        src_offset: offset(from)?,
        dst_subresource: subresource(to.mip, layer_range(dst, to, size)),
        dst_offset: offset(to)?,
        extent: vk::Extent3D {
            width: cut(size[0], from.origin[0], a[0], to.origin[0], b[0])?,
            height: cut(size[1], from.origin[1], a[1], to.origin[1], b[1])?,
            depth: if volume { size[2] } else { 1 },
        },
    })
}

/// Where the last byte a copy reads or writes ends in its buffer.
fn buffer_end(spec: &TextureSpec, layout: BufferLayout, size: [u32; 3]) -> Option<u64> {
    let side = spec.format.block_side();
    let block = u64::from(spec.format.block_size());
    let row = u64::from(size[0].div_ceil(side)).checked_mul(block)?;
    let height = u64::from(size[1].div_ceil(side));
    if !layout.offset.is_multiple_of(block)
        || !layout.bytes_per_row.is_multiple_of(block)
        || layout.bytes_per_row < row
        || layout.rows_per_image < height
    {
        return None;
    }
    u64::from(size[2].checked_sub(1)?)
        .checked_mul(layout.rows_per_image)?
        .checked_add(height.checked_sub(1)?)?
        .checked_mul(layout.bytes_per_row)?
        .checked_add(row)?
        .checked_add(layout.offset)
}

impl Adapter {
    /// What the device does with images of the format.
    #[allow(unsafe_code)]
    pub(super) fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        // SAFETY: a live adapter of this instance and a core format.
        let properties = unsafe {
            self.runtime
                .instance
                .get_physical_device_format_properties(self.physical, format)
        };
        properties.optimal_tiling_features
    }

    /// Whether images of the format can be filtered linearly.
    fn filters(&self, format: vk::Format) -> bool {
        self.format_features(format)
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
    }

    /// The Vulkan format that stands for `format` in such images, and their limits; `None`
    /// where the device has no such images.
    #[allow(unsafe_code)]
    fn image_format(
        &self,
        format: TexelFormat,
        kind: vk::ImageType,
        usage: vk::ImageUsageFlags,
        flags: vk::ImageCreateFlags,
    ) -> Result<Option<(vk::Format, vk::ImageFormatProperties)>, Error> {
        let fallback = format
            .has_stencil()
            .then_some(vk::Format::D24_UNORM_S8_UINT);
        for raw in [Some(format.vk()), fallback].into_iter().flatten() {
            // SAFETY: a live adapter of this instance and core enum values.
            let caps = unsafe {
                self.runtime
                    .instance
                    .get_physical_device_image_format_properties(
                        self.physical,
                        raw,
                        kind,
                        vk::ImageTiling::OPTIMAL,
                        usage,
                        flags,
                    )
            };
            match caps {
                Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => {}
                caps => return Ok(Some((raw, caps?))),
            }
        }
        Ok(None)
    }
}

impl Device {
    /// Validate a copy against the live textures and buffers before recording.
    pub(super) fn check_image_copy(&self, copy: &ImageCopy) -> Result<(), Error> {
        let textures = &self.dispatch.textures;
        match *copy {
            ImageCopy::FromBuffer(buffer, layout, at, size)
            | ImageCopy::ToBuffer(at, buffer, layout, size) => {
                let spec = textures.spec(at.texture)?;
                let used = match copy {
                    ImageCopy::FromBuffer(..) => spec.usage.copy_dst,
                    _ => spec.usage.copy_src,
                };
                if !used {
                    return Err(Error::Texture("the texture lacks the copy usage"));
                }
                check_region(spec, at, size)?;
                if spec.format.has_depth() {
                    return Err(Error::Texture("a depth texture copied through a buffer"));
                }
                let buffer = self.get(buffer)?;
                if buffer_end(spec, layout, size).is_none_or(|end| end > buffer.size) {
                    return Err(LAYOUT);
                }
                buffer_region(spec, layout, at, size).map(|_| ())
            }
            ImageCopy::Between(from, to, size) => {
                let (src, dst) = (textures.spec(from.texture)?, textures.spec(to.texture)?);
                if !src.usage.copy_src
                    || !dst.usage.copy_dst
                    || src.format != dst.format
                    || src.kind != dst.kind
                {
                    return Err(Error::Texture(
                        "textures of different formats or dimensions, or without the copy usage",
                    ));
                }
                // One facade format may be two Vulkan formats.
                if textures.raw_format(from.texture)? != textures.raw_format(to.texture)? {
                    return Err(Error::Texture("depth textures of different layouts"));
                }
                check_region(src, from, size)?;
                check_region(dst, to, size)?;
                if from.texture == to.texture && from.mip == to.mip {
                    let (a, b) = (layer_range(src, from, size), layer_range(dst, to, size));
                    if src.kind == ImageKind::D3 || (a.start < b.end && b.start < a.end) {
                        return Err(Error::Texture("the copy overlaps itself"));
                    }
                }
                image_region(src, from, dst, to, size).map(|_| ())
            }
        }
    }

    /// Whether the feature of a compressed format was asked for.
    const fn enabled(&self, format: TexelFormat) -> bool {
        let enabled = self.dispatch.textures.enabled;
        if format.astc() {
            enabled.astc
        } else {
            !format.compressed() || enabled.bc
        }
    }

    /// What this device does with 2D textures of a format. A format whose feature the device
    /// was opened without can do nothing.
    pub fn format_support(&self, format: TexelFormat) -> Result<FormatSupport, Error> {
        let mut support = FormatSupport::default();
        if !self.enabled(format) {
            return Ok(support);
        }
        // Every texture is a source and a destination of copies: it can be zeroed.
        let copies = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let ask = |usage| {
            self.adapter.image_format(
                format,
                vk::ImageType::TYPE_2D,
                copies | usage,
                vk::ImageCreateFlags::empty(),
            )
        };
        support.copies = ask(vk::ImageUsageFlags::empty())?.is_some();
        if let Some((raw, _)) = ask(vk::ImageUsageFlags::SAMPLED)? {
            support.sampled = true;
            support.filterable = self.adapter.filters(raw);
        }
        support.storage = format.storable() && ask(vk::ImageUsageFlags::STORAGE)?.is_some();
        if format.has_depth() {
            if let Some((_, caps)) = ask(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)? {
                support.attachment = true;
                support.four_samples = caps.sample_counts.contains(vk::SampleCountFlags::TYPE_4);
            }
        } else if let Some((raw, caps)) = ask(vk::ImageUsageFlags::COLOR_ATTACHMENT)? {
            support.attachment = true;
            support.four_samples = caps.sample_counts.contains(vk::SampleCountFlags::TYPE_4);
            support.blendable = self
                .adapter
                .format_features(raw)
                .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND);
        }
        Ok(support)
    }

    /// Create a texture. Its contents read as zero until written. Ids are never recycled.
    #[allow(unsafe_code)]
    pub fn create_texture(&mut self, spec: &TextureSpec) -> Result<u64, Error> {
        const UNSUPPORTED: Error =
            Error::Texture("the device does not support this format, size and usage");
        if !spec.valid() {
            return Err(Error::Texture("an invalid texture description"));
        }
        let spec = *spec;
        let format = spec.format;
        if format.compressed() {
            if !self.enabled(format) {
                return Err(UNSUPPORTED);
            }
            if self.dispatch.textures.zero.is_none() {
                let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
                let (zero, _) =
                    self.allocate_flags(ZERO_BYTES, usage, Place::Unmapped { host_read: false })?;
                self.dispatch.textures.zero = Some(zero);
            }
        }
        self.run(|d| {
            let kind = match spec.kind {
                ImageKind::D1 => vk::ImageType::TYPE_1D,
                ImageKind::D2 => vk::ImageType::TYPE_2D,
                ImageKind::D3 => vk::ImageType::TYPE_3D,
            };
            // Every image can be zeroed, so it is always a transfer destination.
            let mut usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            for (on, flag) in [
                (spec.usage.sampled, vk::ImageUsageFlags::SAMPLED),
                (spec.usage.storage, vk::ImageUsageFlags::STORAGE),
                (
                    spec.usage.attachment,
                    if format.has_depth() {
                        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    } else {
                        vk::ImageUsageFlags::COLOR_ATTACHMENT
                    },
                ),
            ] {
                if on {
                    usage |= flag;
                }
            }
            let [width, height, depth] = spec.size;
            let cube = spec.kind == ImageKind::D2
                && width == height
                && spec.layers() >= 6
                && spec.samples == 1;
            let flags = if cube {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            };
            let samples = if spec.samples == 4 {
                vk::SampleCountFlags::TYPE_4
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            let (raw_format, caps) = d
                .adapter
                .image_format(format, kind, usage, flags)?
                .ok_or(UNSUPPORTED)?;
            let extent = vk::Extent3D {
                width,
                height,
                depth: if spec.kind == ImageKind::D3 { depth } else { 1 },
            };
            if caps.max_extent.width < extent.width
                || caps.max_extent.height < extent.height
                || caps.max_extent.depth < extent.depth
                || caps.max_array_layers < spec.layers()
                || caps.max_mip_levels < spec.mips
                || !caps.sample_counts.contains(samples)
            {
                return Err(UNSUPPORTED);
            }
            let subresources = u64::from(spec.mips)
                .checked_mul(u64::from(spec.layers()))
                .and_then(|n| usize::try_from(n).ok())
                .ok_or(Error::Memory(0))?;
            let mut layouts = Vec::new();
            let mut pending = Vec::new();
            for list in [&mut layouts, &mut pending] {
                list.try_reserve_exact(subresources)
                    .map_err(|_| Error::Memory(0))?;
                list.resize(subresources, vk::ImageLayout::UNDEFINED);
            }
            d.check_count()?;
            let state = &mut d.dispatch.textures;
            state.images.try_reserve(1).map_err(|_| Error::Memory(0))?;
            // A stream touches each live texture at most once.
            let room = state.images.len().saturating_add(1);
            state
                .touched
                .try_reserve(room.saturating_sub(state.touched.len()))
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            let info = vk::ImageCreateInfo::default()
                .flags(flags)
                .image_type(kind)
                .format(raw_format)
                .extent(extent)
                .mip_levels(spec.mips)
                .array_layers(spec.layers())
                .samples(samples)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let accounts = &d.accounts;
            let max = d.adapter.max_alloc;
            let memory = &d.adapter.memory;
            let device = &d.raw;
            // SAFETY: the format, type, usage, flags, extent, mips, layers and samples were
            // queried above. The dedicated allocation matches the image's requirements and is
            // bound at offset zero. Every failure destroys what was created.
            let (raw, allocation, heap, bytes) = unsafe {
                let raw = device.create_image(&info, None)?;
                let bound = (|| {
                    let req = device.get_image_memory_requirements(raw);
                    if req.size > max {
                        return Err(Error::Memory(req.size));
                    }
                    let mut local = 0u32;
                    for (i, ty) in (0u32..).zip(
                        memory
                            .memory_types
                            .iter()
                            .take(usize::try_from(memory.memory_type_count).unwrap_or(0)),
                    ) {
                        if ty
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                        {
                            local |= 1u32.checked_shl(i).unwrap_or(0);
                        }
                    }
                    let preferred = vk::MemoryRequirements {
                        memory_type_bits: req.memory_type_bits & local,
                        ..req
                    };
                    let index = select_memory(memory, preferred, false, false)
                        .or_else(|_| select_memory(memory, req, false, false))?;
                    let heap = super::memory::heap_of(memory, index);
                    accounts.check(heap, req.size)?;
                    let mut only = vk::MemoryDedicatedAllocateInfo::default().image(raw);
                    let mut info = vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(index);
                    if spec.usage.attachment && speed::on("dedicated-targets") {
                        info = info.push_next(&mut only);
                    }
                    let allocation = device.allocate_memory(&info, None)?;
                    if let Err(e) = device.bind_image_memory(raw, allocation, 0) {
                        device.free_memory(allocation, None);
                        return Err(Error::from(e));
                    }
                    Ok((allocation, heap, req.size))
                })();
                match bound {
                    Ok((allocation, heap, bytes)) => (raw, allocation, heap, bytes),
                    Err(e) => {
                        device.destroy_image(raw, None);
                        return Err(e);
                    }
                }
            };
            let filterable = d.adapter.filters(raw_format);
            d.accounts.take(heap, bytes);
            d.dispatch.textures.images.insert(
                id,
                Image {
                    raw,
                    memory: allocation,
                    bytes,
                    heap,
                    spec,
                    format: raw_format,
                    cube,
                    swapped: None,
                    default_view: None,
                    filterable,
                    layouts,
                    pending,
                    stamp: 0,
                    last: 0,
                    dead: false,
                },
            );
            Ok(id)
        })
    }

    /// Invalidate a texture and its views now and free them after their last submission.
    pub fn release_texture(&mut self, id: u64) {
        let state = &mut self.dispatch.textures;
        if state.swapped(id).is_some() {
            // It ends with its swapchain.
            return;
        }
        state.kill(id);
        self.retire_images();
    }

    /// Enter an image of a swapchain and its default view into the table. The swapchain keeps
    /// the image; the entry lasts until [`Self::release_adopted`] or until the device learns
    /// that a surface retired the swapchain. Returns the ids of both.
    pub(super) fn adopt_image(
        &mut self,
        raw: vk::Image,
        spec: &TextureSpec,
        at: Swapped,
    ) -> Result<(u64, u64), Error> {
        let format = spec.format.vk();
        let filterable = self.adapter.filters(format);
        let state = &mut self.dispatch.textures;
        let gone = |_| Error::Memory(0);
        state.images.try_reserve(1).map_err(gone)?;
        state.swapped.try_reserve(1).map_err(gone)?;
        // A stream touches each live texture at most once.
        let room = state.images.len().saturating_add(1);
        state
            .touched
            .try_reserve(room.saturating_sub(state.touched.len()))
            .map_err(gone)?;
        let id = next_id(&NEXT)?;
        state.images.insert(
            id,
            Image {
                raw,
                memory: vk::DeviceMemory::null(),
                bytes: 0,
                heap: 0,
                spec: *spec,
                format,
                cube: false,
                swapped: Some(at),
                default_view: None,
                filterable,
                layouts: vec![vk::ImageLayout::UNDEFINED],
                pending: vec![vk::ImageLayout::UNDEFINED],
                stamp: 0,
                last: 0,
                dead: false,
            },
        );
        state.swapped.push((id, at));
        let view = self.create_texture_view(id, &DEFAULT_VIEW);
        if let Err(e) = view {
            self.release_adopted(id);
            return Err(e);
        }
        let view = view?;
        if let Some(image) = self.dispatch.textures.images.get_mut(&id) {
            image.default_view = Some(view);
        }
        Ok((id, view))
    }

    /// Release the entry of a swapchain's image. The caller retires.
    pub(super) fn release_adopted(&mut self, id: u64) {
        let state = &mut self.dispatch.textures;
        state.swapped.retain(|(i, _)| *i != id);
        state.kill(id);
    }

    /// Create a view of a live texture.
    #[allow(unsafe_code)]
    pub fn create_texture_view(&mut self, texture: u64, spec: &ViewSpec) -> Result<u64, Error> {
        const BAD: Error = Error::Texture("the view does not fit its texture");
        let spec = *spec;
        self.run(|d| {
            let state = &mut d.dispatch.textures;
            let queue = d.raw.queue();
            state.purge(&d.raw, &queue);
            let image = state
                .images
                .get(&texture)
                .filter(|i| !i.dead)
                .ok_or(Error::ForeignOwner)?;
            if let Some(view) = image.default_view
                && spec == DEFAULT_VIEW
            {
                return Ok(view);
            }
            let usage = image.spec.usage;
            if !(usage.sampled || usage.storage || usage.attachment) {
                return Err(Error::Texture("a view of a texture that is only copied"));
            }
            let [mip, mips] = spec.mips;
            let [layer, layers] = spec.layers;
            let inside = |base: u32, count: u32, total: u32| {
                count > 0 && base.checked_add(count).is_some_and(|end| end <= total)
            };
            if !inside(mip, mips, image.spec.mips) || !inside(layer, layers, image.spec.layers()) {
                return Err(BAD);
            }
            if spec.kind == ViewKind::CubeArray && !d.adapter.cube_array {
                return Err(Error::Unavailable);
            }
            let kind = image.spec.kind;
            let fits = match spec.kind {
                ViewKind::D1 => kind == ImageKind::D1 && layers == 1,
                ViewKind::D2 => kind == ImageKind::D2 && layers == 1,
                ViewKind::D2Array => kind == ImageKind::D2 && image.spec.samples == 1,
                ViewKind::Cube => image.cube && layers == 6,
                ViewKind::CubeArray => image.cube && layers.is_multiple_of(6),
                ViewKind::D3 => kind == ImageKind::D3,
                ViewKind::D2Multisampled => false,
            };
            if !fits {
                return Err(BAD);
            }
            let format = image.spec.format;
            let aspect = match spec.aspect {
                ViewAspect::All => format.aspects(),
                ViewAspect::Depth if format.has_depth() => vk::ImageAspectFlags::DEPTH,
                ViewAspect::Stencil if format.has_stencil() => vk::ImageAspectFlags::STENCIL,
                ViewAspect::Depth | ViewAspect::Stencil => return Err(BAD),
            };
            if state.views.len() >= MAX_VIEWS {
                return Err(Error::Memory(0));
            }
            let info = vk::ImageViewCreateInfo::default()
                .image(image.raw)
                .format(image.format)
                .view_type(match spec.kind {
                    ViewKind::D1 => vk::ImageViewType::TYPE_1D,
                    ViewKind::D2 | ViewKind::D2Multisampled => vk::ImageViewType::TYPE_2D,
                    ViewKind::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                    ViewKind::Cube => vk::ImageViewType::CUBE,
                    ViewKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                    ViewKind::D3 => vk::ImageViewType::TYPE_3D,
                })
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: mip,
                    level_count: mips,
                    base_array_layer: layer,
                    layer_count: layers,
                });
            state.views.try_reserve(1).map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            // SAFETY: a live image of this device, which the locked queue keeps if it is a
            // swapchain's; the view type, format, aspect and ranges were checked against it
            // above.
            let raw = unsafe { d.raw.create_image_view(&info, None) }?;
            state.views.insert(
                id,
                View {
                    raw,
                    texture,
                    spec,
                    last: 0,
                    dead: false,
                },
            );
            Ok(id)
        })
    }

    /// Invalidate a view now and free it after its last submission.
    pub fn release_texture_view(&mut self, id: u64) {
        let state = &mut self.dispatch.textures;
        if let Some(view) = state.views.get_mut(&id) {
            let image = state.images.get(&view.texture);
            if image.is_some_and(|i| i.default_view == Some(id)) {
                // The default view of a swapchain's image serves the next frame, too.
                return;
            }
            view.dead = true;
        }
        self.retire_images();
    }

    /// Create a sampler.
    #[allow(unsafe_code)]
    pub fn create_sampler(&mut self, spec: &SamplerSpec) -> Result<u64, Error> {
        let spec = *spec;
        let [min, max] = spec.lod;
        if !(min.is_finite() && max.is_finite() && min >= 0.0 && max >= min) {
            return Err(Error::Texture("an invalid level of detail range"));
        }
        self.run(|d| {
            let limits = d.adapter.props.limits;
            let most = usize::try_from(limits.max_sampler_allocation_count)
                .unwrap_or(usize::MAX)
                .min(MAX_SAMPLERS);
            let state = &mut d.dispatch.textures;
            if state.samplers.len() >= most {
                return Err(Error::Memory(0));
            }
            state
                .samplers
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let filter = |linear| {
                if linear {
                    vk::Filter::LINEAR
                } else {
                    vk::Filter::NEAREST
                }
            };
            let address = spec.address.map(|a| match a {
                Address::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                Address::Repeat => vk::SamplerAddressMode::REPEAT,
                Address::MirrorRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            });
            let [mag, minify, mip] = spec.linear;
            let anisotropy = f32::from(spec.anisotropy).min(limits.max_sampler_anisotropy);
            let mut info = vk::SamplerCreateInfo::default()
                .mag_filter(filter(mag))
                .min_filter(filter(minify))
                .mipmap_mode(if mip {
                    vk::SamplerMipmapMode::LINEAR
                } else {
                    vk::SamplerMipmapMode::NEAREST
                })
                .address_mode_u(address[0])
                .address_mode_v(address[1])
                .address_mode_w(address[2])
                .anisotropy_enable(state.anisotropy && anisotropy > 1.0)
                .max_anisotropy(anisotropy)
                .min_lod(min)
                .max_lod(max);
            if let Some(compare) = spec.compare {
                info = info.compare_enable(true).compare_op(match compare {
                    Compare::Never => vk::CompareOp::NEVER,
                    Compare::Less => vk::CompareOp::LESS,
                    Compare::Equal => vk::CompareOp::EQUAL,
                    Compare::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
                    Compare::Greater => vk::CompareOp::GREATER,
                    Compare::NotEqual => vk::CompareOp::NOT_EQUAL,
                    Compare::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
                    Compare::Always => vk::CompareOp::ALWAYS,
                });
            }
            let id = next_id(&NEXT)?;
            // SAFETY: core filter and address modes, a finite LOD range, and anisotropy only
            // with the feature enabled and within the device limit.
            let raw = unsafe { d.raw.create_sampler(&info, None) }?;
            state.samplers.insert(
                id,
                Sampler {
                    raw,
                    comparison: spec.compare.is_some(),
                    // Anisotropy filters whatever the three modes say.
                    filtering: mag || minify || mip || spec.anisotropy > 1,
                    last: 0,
                    dead: false,
                },
            );
            Ok(id)
        })
    }

    /// Invalidate a sampler now and free it after its last submission.
    pub fn release_sampler(&mut self, id: u64) {
        if let Some(sampler) = self.dispatch.textures.samplers.get_mut(&id) {
            sampler.dead = true;
        }
        self.retire_images();
    }

    /// Free released textures, views and samplers whose submissions completed. A lost device
    /// keeps them until teardown.
    pub(super) fn retire_images(&mut self) {
        if self.lost {
            return;
        }
        self.dispatch.textures.purge(&self.raw, &self.raw.queue());
        // Framebuffers go before the views they hold.
        self.dispatch
            .render
            .retire(&self.raw, &self.dispatch.textures, self.completed);
        self.dispatch
            .textures
            .retire(&self.raw, self.completed, &mut self.accounts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: ImageKind, format: TexelFormat, size: [u32; 3], mips: u32) -> TextureSpec {
        let usage = ImageUse::new(true, true, true, false, false);
        TextureSpec::new(kind, format, size, mips, 1, usage)
    }

    #[test]
    fn descriptions_are_checked_before_the_device() {
        use TexelFormat as F;
        assert!(spec(ImageKind::D2, F::Rgba8Unorm, [8, 4, 3], 4).valid());
        for bad in [
            spec(ImageKind::D2, F::Rgba8Unorm, [8, 4, 3], 5),
            spec(ImageKind::D2, F::Rgba8Unorm, [8, 0, 1], 1),
            spec(ImageKind::D1, F::Rgba8Unorm, [8, 2, 1], 1),
            spec(ImageKind::D3, F::Bc7RgbaUnorm, [8, 8, 8], 1),
            spec(ImageKind::D2, F::Bc7RgbaUnorm, [6, 8, 1], 1),
            spec(ImageKind::D3, F::Depth32Float, [8, 8, 8], 1),
        ] {
            assert!(!bad.valid(), "{bad:?}");
        }
    }

    #[test]
    fn regions_and_layouts_are_checked() -> Result<(), Error> {
        let bc = spec(ImageKind::D2, TexelFormat::Bc7RgbaUnorm, [8, 8, 2], 4);
        let at = |mip, x, y, z| TexturePoint::new(1, mip, [x, y, z]);
        // Mip 2 is 2 by 2 texels, one physical block.
        assert!(check_region(&bc, at(2, 0, 0, 0), [4, 4, 2]).is_ok());
        for (from, size) in [
            (at(2, 0, 0, 0), [8, 4, 1]),
            (at(0, 2, 0, 0), [4, 4, 1]),
            (at(0, 0, 0, 1), [4, 4, 2]),
            (at(4, 0, 0, 0), [4, 4, 1]),
            (at(0, u32::MAX - 3, 0, 0), [4, 4, 1]),
        ] {
            assert!(check_region(&bc, from, size).is_err(), "{from:?} {size:?}");
        }
        let layout = BufferLayout::new(16, 256, 2);
        // Two slices of one block row: one stride of two rows, then one block.
        assert_eq!(buffer_end(&bc, layout, [4, 4, 2]), Some(16 + 512 + 16));
        for (layout, size) in [
            (BufferLayout::new(8, 256, 2), [4, 4, 1]),
            (BufferLayout::new(0, 8, 2), [4, 4, 1]),
            (BufferLayout::new(0, 256, u64::MAX), [4, 4, 2]),
        ] {
            assert_eq!(buffer_end(&bc, layout, size), None, "{layout:?}");
        }
        // The extent is cut at the real edge of a small mip.
        let (region, layers) = buffer_region(&bc, layout, at(2, 0, 0, 0), [4, 4, 2])?;
        assert_eq!(
            (region.image_extent.width, region.image_extent.height),
            (2, 2)
        );
        assert_eq!(
            (region.buffer_row_length, region.buffer_image_height),
            (64, 8)
        );
        assert_eq!(layers, 0..2);
        // A stride nothing follows is left out, however large the caller's value is.
        let wide = BufferLayout::new(0, 0xFFFF_FF00, u64::from(u32::MAX));
        for (size, rows_followed) in [([4, 4, 1], false), ([8, 8, 1], true)] {
            let layout = if rows_followed {
                BufferLayout::new(0, 256, u64::from(u32::MAX))
            } else {
                wide
            };
            let (region, _) = buffer_region(&bc, layout, at(0, 0, 0, 0), size)?;
            assert_eq!(
                (region.buffer_row_length, region.buffer_image_height),
                (if rows_followed { 64 } else { 0 }, 0)
            );
        }
        // Mips of different real sizes with the same blocks cannot copy into each other.
        assert!(image_region(&bc, at(2, 0, 0, 0), &bc, at(2, 0, 0, 1), [4, 4, 1]).is_ok());
        assert!(image_region(&bc, at(3, 0, 0, 0), &bc, at(2, 0, 0, 1), [4, 4, 1]).is_err());
        Ok(())
    }

    /// A failed queue submission leaves every layout as the last accepted one left it, and
    /// the private zero buffer cannot be released by a caller.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn failed_submission_keeps_layouts() -> Result<(), Error> {
        use super::super::{FAILURE, Fault};
        use crate::{Command, Loader};
        let adapter = Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?;
        let compression = adapter.compression();
        let mut d = adapter.open_with_features(Default::default(), compression)?;
        let usage = ImageUse::new(true, true, false, false, false);
        let rgba = TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [4, 4, 1],
            1,
            1,
            usage,
        );
        let (first, second) = (d.create_texture(&rgba)?, d.create_texture(&rgba)?);
        let source = d.allocate(64)?;
        let out = d.allocate(64)?;
        let rows = BufferLayout::new(0, 16, 4);
        let upload = |texture| Command::ToTexture {
            src: source,
            layout: rows,
            dst: TexturePoint::new(texture, 0, [0; 3]),
            size: [4, 4, 1],
        };
        let download = |texture| Command::FromTexture {
            src: TexturePoint::new(texture, 0, [0; 3]),
            dst: out,
            layout: rows,
            size: [4, 4, 1],
        };
        d.write(source, 0, &[7; 64])?;
        d.submit_commands(&[upload(first)], &[], 1)?;
        let layouts = |d: &Device, id| {
            d.dispatch
                .textures
                .images
                .get(&id)
                .map(|i| i.layouts.clone())
        };
        let before = (layouts(&d, first), layouts(&d, second));
        assert!(
            before
                == (
                    Some(vec![vk::ImageLayout::TRANSFER_DST_OPTIMAL]),
                    Some(vec![vk::ImageLayout::UNDEFINED])
                )
        );
        FAILURE.set(Some(Fault::Submit));
        assert!(matches!(
            d.submit_commands(&[download(first), upload(second)], &[], 2),
            Err(Error::Memory(0))
        ));
        assert!((layouts(&d, first), layouts(&d, second)) == before);
        // The untouched texture still reads as zero, the written one as written.
        d.submit_commands(&[download(second)], &[], 2)?;
        assert_eq!(d.read(out, 0, 64)?, [0; 64]);
        d.submit_commands(&[download(first)], &[], 3)?;
        assert_eq!(d.read(out, 0, 64)?, [7; 64]);
        if compression.bc {
            let bc = TextureSpec::new(
                ImageKind::D2,
                TexelFormat::Bc1RgbaUnorm,
                [8, 8, 1],
                1,
                1,
                usage,
            );
            d.create_texture(&bc)?;
            let zero = d.dispatch.textures.zero.ok_or(Error::Invalid)?;
            d.release(zero);
            assert!(d.get(zero).is_ok(), "the zero buffer is private");
        }
        // Released while submitted work may still use it: freed once that work completed.
        let before = d.allocation_count();
        d.submit_commands(&[upload(first)], &[], 4)?;
        d.release_texture(first);
        assert!(matches!(
            d.submit_commands(&[upload(first)], &[], 5),
            Err(Error::ForeignOwner)
        ));
        d.poll(Some(4))?;
        assert_eq!(d.allocation_count(), before.saturating_sub(1));
        Ok(())
    }

    /// One dispatch may sample and write one texture, but not one subresource of it, and a
    /// sampler that filters needs a filterable binding and format.
    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn hazards_and_filtering_are_checked() -> Result<(), Error> {
        use crate::{
            BindingKind, BufferKind, Command, GroupEntry, LayoutBinding, Loader, Stages,
            TrustedModule,
        };
        let adapter = Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?;
        let mut d = adapter.open()?;
        let usage = ImageUse::new(true, true, true, true, false);
        let texture = d.create_texture(&TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [8, 8, 2],
            2,
            1,
            usage,
        ))?;
        let view = |d: &mut Device, mip, layer| {
            let spec = ViewSpec::new(ViewKind::D2, ViewAspect::All, [mip, 1], [layer, 1]);
            d.create_texture_view(texture, &spec)
        };
        let base = view(&mut d, 0, 0)?;
        let other_mip = view(&mut d, 1, 0)?;
        let other_layer = view(&mut d, 0, 1)?;
        let sampler = |d: &mut Device, linear| {
            d.create_sampler(&SamplerSpec::new(
                [Address::ClampToEdge; 3],
                [linear; 3],
                [0.0, 0.0],
                None,
                1,
            ))
        };
        let (nearest, linear) = (sampler(&mut d, false)?, sampler(&mut d, true)?);
        let out = d.allocate_buffer(1024, crate::BufferUse::new(true, false, false))?;
        let stages = Stages::new(true, false, false);
        let layout = |d: &mut Device, sample, filtering| {
            let kinds = [
                BindingKind::Texture {
                    view: ViewKind::D2,
                    sample,
                },
                BindingKind::Sampler {
                    comparison: false,
                    filtering,
                },
                BindingKind::Buffer(BufferKind::Storage),
                // Not used by the module: it makes the dispatch able to write a subresource.
                BindingKind::StorageTexture {
                    view: ViewKind::D2,
                    format: TexelFormat::Rgba8Unorm,
                },
            ];
            let bindings: Vec<_> = (0u32..)
                .zip(kinds)
                .map(|(i, kind)| LayoutBinding::resource(i, kind, stages))
                .collect();
            let set = d.create_set_layout(&bindings)?;
            Ok::<_, Error>((set, d.create_pipeline_layout(&[set])?))
        };
        let group = |d: &mut Device, set, sampler, written| {
            d.create_bind_group(
                set,
                &[
                    GroupEntry::view(0, base),
                    GroupEntry::sampler(1, sampler),
                    GroupEntry::new(2, out, 0, 1024),
                    GroupEntry::view(3, written),
                ],
            )
        };
        let module = TrustedModule::named("texsample").ok_or(Error::Invalid)?;

        let (set, pipeline_layout) = layout(&mut d, SampleKind::Float, true)?;
        let pipeline = d.create_compute_pipeline(pipeline_layout, module)?;
        let mut index = 0;
        for (written, allowed) in [(base, false), (other_mip, true), (other_layer, true)] {
            let bound = group(&mut d, set, linear, written)?;
            let commands = [
                Command::Pipeline(pipeline),
                Command::Group {
                    index: 0,
                    group: bound,
                    first: 0,
                    count: 0,
                },
                Command::Dispatch([1, 1, 1]),
            ];
            let result = d.submit_commands(&commands, &[], index + 1);
            if allowed {
                result?;
                index += 1;
            } else {
                assert!(matches!(result, Err(Error::Interface(_))), "{result:?}");
            }
        }

        // An unfilterable texture with a sampler binding that lets a sampler filter.
        let (_, refused) = layout(&mut d, SampleKind::UnfilterableFloat, true)?;
        assert!(matches!(
            d.create_compute_pipeline(refused, module),
            Err(Error::Interface(_))
        ));
        // A filtering sampler at a binding that forbids filtering.
        let (strict, strict_layout) = layout(&mut d, SampleKind::UnfilterableFloat, false)?;
        d.create_compute_pipeline(strict_layout, module)?;
        assert!(group(&mut d, strict, linear, other_mip).is_err());
        group(&mut d, strict, nearest, other_mip)?;
        // A format the device cannot filter cannot be bound as filterable.
        d.dispatch
            .textures
            .images
            .get_mut(&texture)
            .ok_or(Error::Invalid)?
            .filterable = false;
        assert!(matches!(
            group(&mut d, set, nearest, other_mip),
            Err(Error::Texture(_))
        ));
        group(&mut d, strict, nearest, other_mip)?;
        // A texture that is only copied has no view.
        let copied = d.create_texture(&TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [4, 4, 1],
            1,
            1,
            ImageUse::new(true, true, false, false, false),
        ))?;
        let spec = ViewSpec::new(ViewKind::D2, ViewAspect::All, [0, 1], [0, 1]);
        assert!(matches!(
            d.create_texture_view(copied, &spec),
            Err(Error::Texture(_))
        ));
        Ok(())
    }
}
