//! Command recording: encoders, render and compute passes, command buffers.
//!
//! Recording does not touch a device (DECISIONS.md #15). A [`CommandEncoder`] appends plain
//! commands that name resources by handle; it is `Send`, needs no lock and cannot fail, so any
//! number of encoders can be recorded at once on any threads — as frame-graph tasks
//! ([`CommandGraph`](crate::CommandGraph)) or by hand. Every rule is checked when the finished
//! [`CommandBuffer`]s are submitted ([`Device::submit`](crate::Device::submit)): handles,
//! usages, ranges, alignments, pass attachments, pipeline and bind group compatibility, draw
//! ranges and resource usage conflicts. A submission that breaks a rule is rejected as a whole
//! with a typed error before the backend sees any of it.

use core::ops::Range;

use crate::RhiError;
use crate::{
    BindGroup, Buffer, ComputePipeline, Extent3d, IndexFormat, RenderPipeline, Texture, TextureView,
};

// ---------------------------------------------------------------------------------------------
// Pass descriptors

/// An RGBA color, as a render pass clears a color attachment with it. The channels are in the
/// attachment's linear space; an sRGB attachment encodes them.
///
/// ```
/// use pragma_rhi::Color;
///
/// // Channels are linear floats; an sRGB target encodes them on write.
/// let sky = Color::new(0.1, 0.2, 0.4, 1.0);
/// assert_eq!(Color::BLACK, Color::new(0.0, 0.0, 0.0, 1.0));
/// # let _ = sky;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Color {
    /// Red.
    pub r: f64,
    /// Green.
    pub g: f64,
    /// Blue.
    pub b: f64,
    /// Alpha.
    pub a: f64,
}

impl Color {
    /// All zero.
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);
    /// Opaque black.
    pub const BLACK: Self = Self::new(0.0, 0.0, 0.0, 1.0);
    /// Opaque white.
    pub const WHITE: Self = Self::new(1.0, 1.0, 1.0, 1.0);

    /// A color from its channels.
    #[must_use]
    pub const fn new(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self { r, g, b, a }
    }
}

/// What a render pass does with an attachment when it begins.
///
/// ```
/// use pragma_rhi::{Color, LoadOp, Operations, StoreOp};
///
/// // Keep what an earlier pass drew and store the result.
/// let keep: Operations<Color> = Operations { load: LoadOp::Load, store: StoreOp::Store };
/// assert_eq!(keep, Operations::load());
/// assert_eq!(Operations::clear(Color::WHITE).load, LoadOp::Clear(Color::WHITE));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum LoadOp<V> {
    /// Fills the attachment with a value.
    Clear(V),
    /// Keeps the attachment's contents.
    Load,
}

/// What a render pass does with an attachment when it ends.
///
/// ```
/// use pragma_rhi::{LoadOp, Operations, StoreOp};
///
/// // A depth buffer only needed during the pass: cleared, then discarded.
/// let transient = Operations { load: LoadOp::Clear(1.0_f32), store: StoreOp::Discard };
/// # let _ = transient;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StoreOp {
    /// Keeps what the pass wrote.
    #[default]
    Store,
    /// Discards it: the attachment reads as zero afterwards.
    Discard,
}

/// The load and store operations of one attachment aspect.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let target = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 2, height: 1, depth_or_array_layers: 1 },
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
///     ..TextureDescriptor::default()
/// })?;
/// let view = device.create_texture_view(target, &TextureViewDescriptor::default())?;
/// let mut encoder = CommandEncoder::new(Some("clear"));
/// encoder.begin_render_pass(&RenderPassDescriptor {
///     color_attachments: &[Some(RenderPassColorAttachment {
///         view,
///         resolve_target: None,
///         ops: Operations::clear(Color::new(1.0, 0.0, 0.0, 1.0)),
///     })],
///     ..RenderPassDescriptor::default()
/// });
/// device.submit([encoder.finish()])?;
/// let size = Extent3d { width: 2, height: 1, depth_or_array_layers: 1 };
/// assert_eq!(device.read_texture(TexelCopyTextureInfo::new(target), size)?, [255, 0, 0, 255, 255, 0, 0, 255]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Operations<V> {
    /// At the beginning of the pass.
    pub load: LoadOp<V>,
    /// At the end of the pass.
    pub store: StoreOp,
}

impl<V> Operations<V> {
    /// Clears to `value` and stores.
    pub const fn clear(value: V) -> Self {
        Self {
            load: LoadOp::Clear(value),
            store: StoreOp::Store,
        }
    }

    /// Loads and stores.
    pub const fn load() -> Self {
        Self {
            load: LoadOp::Load,
            store: StoreOp::Store,
        }
    }
}

/// A color attachment of a render pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// // Render at 4x MSAA and resolve into a single-sampled texture.
/// let color = |samples: u32| TextureDescriptor {
///     size: Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
///     sample_count: samples,
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
///     ..TextureDescriptor::default()
/// };
/// let msaa = device.create_texture(&color(4))?;
/// let resolved = device.create_texture(&color(1))?;
/// let msaa_view = device.create_texture_view(msaa, &TextureViewDescriptor::default())?;
/// let resolved_view = device.create_texture_view(resolved, &TextureViewDescriptor::default())?;
/// let mut encoder = CommandEncoder::new(None);
/// encoder.begin_render_pass(&RenderPassDescriptor {
///     color_attachments: &[Some(RenderPassColorAttachment {
///         resolve_target: Some(resolved_view),
///         ..RenderPassColorAttachment::clear(msaa_view, Color::WHITE)
///     })],
///     ..RenderPassDescriptor::default()
/// });
/// device.submit([encoder.finish()])?;
/// let one = Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
/// assert_eq!(device.read_texture(TexelCopyTextureInfo::new(resolved), one)?, [255; 4]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderPassColorAttachment {
    /// A view of one mip level and one layer of a 2D texture with
    /// [`TextureUsages::RENDER_ATTACHMENT`](crate::TextureUsages::RENDER_ATTACHMENT) and a color
    /// format.
    pub view: TextureView,
    /// For a multisampled `view`: a single-sampled view of the same format and size that
    /// receives the resolved samples when the pass ends.
    pub resolve_target: Option<TextureView>,
    /// The operations.
    pub ops: Operations<Color>,
}

impl RenderPassColorAttachment {
    /// An attachment cleared to `color` and stored.
    #[must_use]
    pub const fn clear(view: TextureView, color: Color) -> Self {
        Self {
            view,
            resolve_target: None,
            ops: Operations::clear(color),
        }
    }
}

/// The depth/stencil attachment of a render pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let depth = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
///     format: TextureFormat::Depth32Float,
///     usage: TextureUsages::RENDER_ATTACHMENT,
///     ..TextureDescriptor::default()
/// })?;
/// let depth_view = device.create_texture_view(depth, &TextureViewDescriptor::default())?;
/// let mut encoder = CommandEncoder::new(Some("depth prepass"));
/// encoder.begin_render_pass(&RenderPassDescriptor {
///     label: Some("depth prepass"),
///     color_attachments: &[],
///     depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
///         view: depth_view,
///         depth_ops: Some(Operations::clear(1.0)),
///         stencil_ops: None,
///     }),
/// });
/// device.submit([encoder.finish()])?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderPassDepthStencilAttachment {
    /// A view of one mip level and one layer of a texture with a depth format.
    pub view: TextureView,
    /// The depth operations. A clear value is in `0.0..=1.0`.
    ///
    /// `None`, with `stencil_ops` `None` too, makes the whole attachment read only: the pass tests
    /// against what is there and changes nothing, and its shaders may read the same texture. A
    /// pipeline of such a pass writes neither depth nor stencil.
    pub depth_ops: Option<Operations<f32>>,
    /// The stencil operations; required exactly when the format has stencil, unless the
    /// attachment is read only.
    pub stencil_ops: Option<Operations<u32>>,
}

impl RenderPassDepthStencilAttachment {
    /// An attachment that the pass only reads.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// # let depth = device.create_texture(&TextureDescriptor {
    /// #     size: Extent3d { width: 16, height: 16, depth_or_array_layers: 1 },
    /// #     format: TextureFormat::Depth32Float,
    /// #     usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
    /// #     ..TextureDescriptor::default()
    /// # })?;
    /// # let view = device.create_texture_view(depth, &TextureViewDescriptor::default())?;
    /// // Soft particles: tested against the depth of the scene, which their shader reads as well.
    /// let mut encoder = CommandEncoder::new(Some("particles"));
    /// encoder.begin_render_pass(&RenderPassDescriptor {
    ///     label: Some("particles"),
    ///     color_attachments: &[],
    ///     depth_stencil_attachment: Some(RenderPassDepthStencilAttachment::read_only(view)),
    /// });
    /// device.submit([encoder.finish()])?;
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub const fn read_only(view: TextureView) -> Self {
        Self {
            view,
            depth_ops: None,
            stencil_ops: None,
        }
    }
}

/// Describes a render pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// // A pass needs at least one attachment; an empty one is rejected at submission.
/// let mut encoder = CommandEncoder::new(Some("empty"));
/// encoder.begin_render_pass(&RenderPassDescriptor::default());
/// assert!(matches!(device.submit([encoder.finish()]), Err(RhiError::InvalidCommand { .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RenderPassDescriptor<'a> {
    /// A debug label. No backend uses it in this version.
    pub label: Option<&'a str>,
    /// The color attachments by index (`None` leaves one out); at most
    /// [`Limits::max_color_attachments`](crate::Limits::max_color_attachments).
    pub color_attachments: &'a [Option<RenderPassColorAttachment>],
    /// The depth/stencil attachment, if any. A pass has at least one attachment.
    pub depth_stencil_attachment: Option<RenderPassDepthStencilAttachment>,
}

/// Describes a compute pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let mut encoder = CommandEncoder::new(Some("simulation"));
/// let pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("integrate") });
/// pass.end();
/// device.submit([encoder.finish()])?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ComputePassDescriptor<'a> {
    /// A debug label. No backend uses it in this version.
    pub label: Option<&'a str>,
}

// ---------------------------------------------------------------------------------------------
// Copies

/// A texel position in a mip level: `z` is the array layer of a 1D or 2D texture and the depth
/// slice of a 3D one.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let atlas = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
///     ..TextureDescriptor::default()
/// })?;
/// // Write one 2 x 1 tile at (10, 20).
/// let tile = TexelCopyTextureInfo { origin: Origin3d { x: 10, y: 20, z: 0 }, ..TexelCopyTextureInfo::new(atlas) };
/// let size = Extent3d { width: 2, height: 1, depth_or_array_layers: 1 };
/// device.upload_texture(tile, &[9; 8], TexelCopyBufferLayout::default(), size)?;
/// assert_eq!(device.read_texture(tile, size)?, [9; 8]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Origin3d {
    /// The column.
    pub x: u32,
    /// The row.
    pub y: u32,
    /// The layer or slice.
    pub z: u32,
}

/// How texels are laid out in a buffer for a copy to or from a texture.
///
/// ```
/// use pragma_rhi::{COPY_BYTES_PER_ROW_ALIGNMENT, TexelCopyBufferLayout};
///
/// // Rows of a 100-texel RGBA8 image padded to the copy alignment, for `copy_buffer_to_texture`.
/// let row: u32 = 100 * 4;
/// let padded = row.div_ceil(COPY_BYTES_PER_ROW_ALIGNMENT) * COPY_BYTES_PER_ROW_ALIGNMENT;
/// let layout = TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: None };
/// assert_eq!(layout.bytes_per_row, Some(512));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TexelCopyBufferLayout {
    /// The first byte of the first block, a multiple of the format's block size.
    pub offset: u64,
    /// The bytes from the start of one block row to the next; a multiple of
    /// [`COPY_BYTES_PER_ROW_ALIGNMENT`] and at least a row's bytes. Required when the copy has
    /// more than one row.
    pub bytes_per_row: Option<u32>,
    /// The block rows from the start of one image to the next, at least the copy's
    /// height in blocks. Required when the copy has more than one image.
    pub rows_per_image: Option<u32>,
}

/// A buffer side of a copy to or from a texture.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let size = Extent3d { width: 4, height: 4, depth_or_array_layers: 1 };
/// let texture = device.create_texture(&TextureDescriptor {
///     size,
///     format: TextureFormat::Rgba8Unorm,
///     usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
///     ..TextureDescriptor::default()
/// })?;
/// let readback = device.create_buffer(&BufferDescriptor {
///     label: Some("readback"),
///     size: 4 * 256,
///     usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
/// })?;
/// let mut encoder = CommandEncoder::new(None);
/// encoder.copy_texture_to_buffer(
///     TexelCopyTextureInfo::new(texture),
///     TexelCopyBufferInfo {
///         buffer: readback,
///         layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
///     },
///     size,
/// );
/// device.submit([encoder.finish()])?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelCopyBufferInfo {
    /// The buffer.
    pub buffer: Buffer,
    /// The layout of the texels in it.
    pub layout: TexelCopyBufferLayout,
}

/// A texture side of a copy: a region of one mip level, starting at `origin`.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let texture = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 8, height: 8, depth_or_array_layers: 1 },
///     mip_level_count: 4,
///     usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
///     ..TextureDescriptor::default()
/// })?;
/// // The 1 x 1 mip level 3.
/// let last_mip = TexelCopyTextureInfo { mip_level: 3, ..TexelCopyTextureInfo::new(texture) };
/// let one = Extent3d { width: 1, height: 1, depth_or_array_layers: 1 };
/// device.upload_texture(last_mip, &[1, 2, 3, 4], TexelCopyBufferLayout::default(), one)?;
/// assert_eq!(device.read_texture(last_mip, one)?, [1, 2, 3, 4]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TexelCopyTextureInfo {
    /// The texture; single-sampled. A depth format is copied only between textures.
    pub texture: Texture,
    /// The mip level.
    pub mip_level: u32,
    /// The first texel.
    pub origin: Origin3d,
}

impl TexelCopyTextureInfo {
    /// Mip level 0 from its first texel.
    #[must_use]
    pub const fn new(texture: Texture) -> Self {
        Self {
            texture,
            mip_level: 0,
            origin: Origin3d { x: 0, y: 0, z: 0 },
        }
    }
}

/// The alignment of buffer offsets and sizes in buffer copies, clears, queue writes and reads.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage: BufferUsages::COPY_DST })?;
/// assert_eq!(COPY_BUFFER_ALIGNMENT, 4);
/// // Three bytes are not a multiple of the alignment.
/// assert!(device.write_buffer(buffer, 0, &[1, 2, 3]).is_err());
/// # Ok::<(), RhiError>(())
/// ```
pub const COPY_BUFFER_ALIGNMENT: u64 = 4;

/// The alignment of [`TexelCopyBufferLayout::bytes_per_row`].
///
/// ```
/// use pragma_rhi::{COPY_BYTES_PER_ROW_ALIGNMENT, TexelCopyBufferLayout};
///
/// let layout = TexelCopyBufferLayout { bytes_per_row: Some(COPY_BYTES_PER_ROW_ALIGNMENT), ..Default::default() };
/// assert_eq!(layout.bytes_per_row, Some(256));
/// ```
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

// ---------------------------------------------------------------------------------------------
// Recorded commands (internal)

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Command {
    CopyBufferToBuffer {
        src: Buffer,
        src_offset: u64,
        dst: Buffer,
        dst_offset: u64,
        size: u64,
    },
    ClearBuffer {
        buffer: Buffer,
        offset: u64,
        size: Option<u64>,
    },
    CopyBufferToTexture {
        src: TexelCopyBufferInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    },
    CopyTextureToBuffer {
        src: TexelCopyTextureInfo,
        dst: TexelCopyBufferInfo,
        size: Extent3d,
    },
    CopyTextureToTexture {
        src: TexelCopyTextureInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    },
    /// The next so many commands, all copies and clears, are one copy pass.
    CopyPass(u32),
    RenderPass(RenderPassData),
    ComputePass(ComputePassData),
}

impl Command {
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            Self::CopyBufferToBuffer { .. } => "copy_buffer_to_buffer",
            Self::ClearBuffer { .. } => "clear_buffer",
            Self::CopyBufferToTexture { .. } => "copy_buffer_to_texture",
            Self::CopyTextureToBuffer { .. } => "copy_texture_to_buffer",
            Self::CopyTextureToTexture { .. } => "copy_texture_to_texture",
            Self::CopyPass(_) => "begin_copy_pass",
            Self::RenderPass(_) => "begin_render_pass",
            Self::ComputePass(_) => "begin_compute_pass",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct RenderPassData {
    pub(crate) label: Option<String>,
    pub(crate) colors: Vec<Option<RenderPassColorAttachment>>,
    pub(crate) depth_stencil: Option<RenderPassDepthStencilAttachment>,
    pub(crate) commands: Vec<RenderCommand>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RenderCommand {
    SetPipeline(RenderPipeline),
    SetBindGroup {
        index: u32,
        group: BindGroup,
        offsets: Vec<u32>,
    },
    SetVertexBuffer {
        slot: u32,
        buffer: Buffer,
        offset: u64,
        size: Option<u64>,
    },
    SetIndexBuffer {
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    Draw {
        vertices: Range<u32>,
        instances: Range<u32>,
    },
    DrawIndexed {
        indices: Range<u32>,
        base_vertex: i32,
        instances: Range<u32>,
    },
    SetStencilReference(u32),
    SetBlendConstant(Color),
    DrawIndirect {
        buffer: Buffer,
        offset: u64,
    },
    DrawIndexedIndirect {
        buffer: Buffer,
        offset: u64,
    },
}

impl RenderCommand {
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            Self::SetPipeline(_) => "set_pipeline",
            Self::SetBindGroup { .. } => "set_bind_group",
            Self::SetVertexBuffer { .. } => "set_vertex_buffer",
            Self::SetIndexBuffer { .. } => "set_index_buffer",
            Self::SetViewport { .. } => "set_viewport",
            Self::SetScissorRect { .. } => "set_scissor_rect",
            Self::Draw { .. } => "draw",
            Self::DrawIndexed { .. } => "draw_indexed",
            Self::SetStencilReference(_) => "set_stencil_reference",
            Self::SetBlendConstant(_) => "set_blend_constant",
            Self::DrawIndirect { .. } => "draw_indirect",
            Self::DrawIndexedIndirect { .. } => "draw_indexed_indirect",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct ComputePassData {
    pub(crate) label: Option<String>,
    pub(crate) commands: Vec<ComputeCommand>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ComputeCommand {
    SetPipeline(ComputePipeline),
    SetBindGroup {
        index: u32,
        group: BindGroup,
        offsets: Vec<u32>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: Buffer,
        offset: u64,
    },
}

impl ComputeCommand {
    pub(crate) const fn name(&self) -> &'static str {
        match self {
            Self::SetPipeline(_) => "set_pipeline",
            Self::SetBindGroup { .. } => "set_bind_group",
            Self::Dispatch { .. } => "dispatch_workgroups",
            Self::DispatchIndirect { .. } => "dispatch_workgroups_indirect",
        }
    }
}

/// Appends without aborting on allocation failure: a failed push marks the recording as out of
/// memory, which [`Device::submit`](crate::Device::submit) reports.
fn try_push<T>(list: &mut Vec<T>, value: T, out_of_memory: &mut bool) {
    if list.try_reserve(1).is_ok() {
        list.push(value);
    } else {
        *out_of_memory = true;
    }
}

fn try_copy<T: Clone>(items: &[T], out_of_memory: &mut bool) -> Vec<T> {
    let mut copy = Vec::new();
    if copy.try_reserve_exact(items.len()).is_ok() {
        copy.extend_from_slice(items);
    } else {
        *out_of_memory = true;
    }
    copy
}

// ---------------------------------------------------------------------------------------------
// Encoder

/// Records commands into a [`CommandBuffer`].
///
/// Needs no device: commands name resources by handle and are validated when submitted, so an
/// encoder can be created and filled on any thread. Recording never fails; a rule a command
/// breaks is reported by [`Device::submit`](crate::Device::submit), naming the encoder's label
/// and the command.
///
/// ```
/// use pragma_rhi::{
///     BufferDescriptor, BufferUsages, CommandEncoder, DeviceDescriptor, Instance,
///     InstanceDescriptor, RhiError,
/// };
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// let usage = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
/// let src = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage })?;
/// let dst = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage })?;
/// device.write_buffer(src, 0, &[7; 16])?;
///
/// let mut encoder = CommandEncoder::new(Some("copy"));
/// encoder.copy_buffer_to_buffer(src, 0, dst, 0, 16);
/// device.submit([encoder.finish()])?;
/// assert_eq!(device.read_buffer(dst, 0, 16)?, [7; 16]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Default)]
pub struct CommandEncoder {
    spare_render: Option<RenderPassData>,
    label: Option<String>,
    commands: Vec<Command>,
    out_of_memory: bool,
}

impl CommandEncoder {
    /// A new, empty encoder. The label names the command buffer in errors and debuggers.
    #[must_use]
    pub fn new(label: Option<&str>) -> Self {
        Self {
            spare_render: None,
            label: label.map(str::to_owned),
            commands: Vec::new(),
            out_of_memory: false,
        }
    }

    /// The label.
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn push(&mut self, command: Command) {
        try_push(&mut self.commands, command, &mut self.out_of_memory);
    }

    /// Room for one more command. Commands that own nothing are built only after this check: a
    /// command built first has to be dropped when it fails, which keeps a temporary in the
    /// caller's loop and moves every command through the stack (DECISIONS.md #56).
    #[inline]
    fn reserve(&mut self) -> bool {
        let reserved = self.commands.try_reserve(1).is_ok();
        self.out_of_memory |= !reserved;
        reserved
    }

    /// Copies `size` bytes between two different buffers. The source needs
    /// [`BufferUsages::COPY_SRC`](crate::BufferUsages::COPY_SRC), the destination
    /// [`BufferUsages::COPY_DST`](crate::BufferUsages::COPY_DST); offsets and size are multiples
    /// of [`COPY_BUFFER_ALIGNMENT`].
    pub fn copy_buffer_to_buffer(
        &mut self,
        src: Buffer,
        src_offset: u64,
        dst: Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        if self.reserve() {
            self.commands.push(Command::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            });
        }
    }

    /// Fills a range of a buffer with zeros (`size: None` clears to the end). The buffer needs
    /// [`BufferUsages::COPY_DST`](crate::BufferUsages::COPY_DST); offset and size are multiples
    /// of [`COPY_BUFFER_ALIGNMENT`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let usage = BufferUsages::COPY_DST | BufferUsages::COPY_SRC;
    /// let counters = device.create_buffer(&BufferDescriptor { label: Some("counters"), size: 16, usage })?;
    /// device.write_buffer(counters, 0, &[9; 16])?;
    /// let mut encoder = CommandEncoder::new(Some("reset"));
    /// encoder.clear_buffer(counters, 8, None);
    /// device.submit([encoder.finish()])?;
    /// assert_eq!(device.read_buffer(counters, 0, 16)?, [9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0, 0, 0]);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn clear_buffer(&mut self, buffer: Buffer, offset: u64, size: Option<u64>) {
        if self.reserve() {
            self.commands.push(Command::ClearBuffer {
                buffer,
                offset,
                size,
            });
        }
    }

    /// Copies texels from a buffer with
    /// [`BufferUsages::COPY_SRC`](crate::BufferUsages::COPY_SRC) into a region of a texture with
    /// [`TextureUsages::COPY_DST`](crate::TextureUsages::COPY_DST).
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let size = Extent3d { width: 2, height: 2, depth_or_array_layers: 1 };
    /// let texture = device.create_texture(&TextureDescriptor {
    ///     size,
    ///     format: TextureFormat::R8Unorm,
    ///     usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
    ///     ..TextureDescriptor::default()
    /// })?;
    /// // Two rows of one byte each, at the 256-byte row pitch a buffer copy needs.
    /// let staging = device.create_buffer(&BufferDescriptor { label: None, size: 512, usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST })?;
    /// let mut rows = vec![0u8; 512];
    /// rows[..2].copy_from_slice(&[1, 2]);
    /// rows[256..258].copy_from_slice(&[3, 4]);
    /// device.write_buffer(staging, 0, &rows)?;
    /// let mut encoder = CommandEncoder::new(None);
    /// encoder.copy_buffer_to_texture(
    ///     TexelCopyBufferInfo {
    ///         buffer: staging,
    ///         layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
    ///     },
    ///     TexelCopyTextureInfo::new(texture),
    ///     size,
    /// );
    /// device.submit([encoder.finish()])?;
    /// assert_eq!(device.read_texture(TexelCopyTextureInfo::new(texture), size)?, [1, 2, 3, 4]);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn copy_buffer_to_texture(
        &mut self,
        src: TexelCopyBufferInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    ) {
        if self.reserve() {
            self.commands
                .push(Command::CopyBufferToTexture { src, dst, size });
        }
    }

    /// Copies a region of a texture with
    /// [`TextureUsages::COPY_SRC`](crate::TextureUsages::COPY_SRC) into a buffer with
    /// [`BufferUsages::COPY_DST`](crate::BufferUsages::COPY_DST).
    pub fn copy_texture_to_buffer(
        &mut self,
        src: TexelCopyTextureInfo,
        dst: TexelCopyBufferInfo,
        size: Extent3d,
    ) {
        if self.reserve() {
            self.commands
                .push(Command::CopyTextureToBuffer { src, dst, size });
        }
    }

    /// Copies a region between two textures of the same format; within one texture the
    /// regions must not overlap. This is the only copy of a depth format, and it takes depth and
    /// stencil together.
    pub fn copy_texture_to_texture(
        &mut self,
        src: TexelCopyTextureInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    ) {
        if self.reserve() {
            self.commands
                .push(Command::CopyTextureToTexture { src, dst, size });
        }
    }

    /// Begins a render pass; it ends when the returned [`RenderPass`] is dropped.
    pub fn begin_render_pass(&mut self, desc: &RenderPassDescriptor<'_>) -> RenderPass<'_> {
        let mut data = self.spare_render.take().unwrap_or_default();
        if data.label.as_deref() != desc.label {
            data.label = desc.label.map(str::to_owned);
        }
        data.colors.clear();
        if data
            .colors
            .try_reserve_exact(desc.color_attachments.len())
            .is_ok()
        {
            data.colors.extend_from_slice(desc.color_attachments);
        } else {
            self.out_of_memory = true;
        }
        data.depth_stencil = desc.depth_stencil_attachment;
        data.commands.clear();
        RenderPass {
            data,
            encoder: self,
        }
    }

    /// Reclaims a recording task's storage without retaining any commands.
    pub(crate) fn recycle(buffer: CommandBuffer) -> Self {
        let mut encoder = Self::from_buffer(buffer);
        encoder.out_of_memory = false;
        encoder.spare_render = encoder
            .commands
            .drain(..)
            .find_map(|command| match command {
                Command::RenderPass(pass) => Some(pass),
                _ => None,
            });
        encoder
    }

    /// Begins a compute pass; it ends when the returned [`ComputePass`] is dropped.
    pub fn begin_compute_pass(&mut self, desc: &ComputePassDescriptor<'_>) -> ComputePass<'_> {
        ComputePass {
            data: ComputePassData {
                label: desc.label.map(str::to_owned),
                commands: Vec::new(),
            },
            encoder: self,
        }
    }

    /// Begins a copy pass: copies and clears that are timed as one, beside the render and compute
    /// passes. It ends when the returned [`CopyPass`] is dropped, and is for measuring only.
    pub fn begin_copy_pass(&mut self) -> CopyPass<'_> {
        let header = self.commands.len();
        if self.reserve() {
            self.commands.push(Command::CopyPass(0));
        }
        CopyPass {
            encoder: self,
            header,
        }
    }

    /// Finishes recording.
    ///
    /// ```
    /// use pragma_rhi::CommandEncoder;
    ///
    /// let encoder = CommandEncoder::new(Some("shadows"));
    /// let buffer = encoder.finish();
    /// assert_eq!((buffer.label(), buffer.len()), (Some("shadows"), 0));
    /// ```
    #[must_use]
    pub fn finish(self) -> CommandBuffer {
        CommandBuffer {
            label: self.label,
            commands: self.commands,
            out_of_memory: self.out_of_memory,
        }
    }

    /// Whether the last command found room, forgetting it if not: without this one mark a
    /// lack of memory that is over would refuse the whole buffer.
    pub(crate) fn recorded(&mut self) -> Result<(), RhiError> {
        if core::mem::take(&mut self.out_of_memory) {
            return Err(RhiError::out_of_memory(size_of::<Command>() as u64));
        }
        Ok(())
    }

    /// The number of commands recorded so far.
    pub(crate) fn len(&self) -> usize {
        self.commands.len()
    }

    /// Takes out the copies into `texture` and returns the bytes they would have read.
    pub(crate) fn forget_copies_to(&mut self, texture: Texture) -> u64 {
        let mut bytes = 0_u64;
        self.commands.retain(|command| match command {
            Command::CopyBufferToTexture { src, dst, size } if dst.texture == texture => {
                let rows = u64::from(src.layout.rows_per_image.unwrap_or(1))
                    .saturating_mul(u64::from(size.depth_or_array_layers));
                let row = u64::from(src.layout.bytes_per_row.unwrap_or(0));
                bytes = bytes.saturating_add(rows.saturating_mul(row));
                false
            }
            _ => true,
        });
        bytes
    }

    /// Continues recording a finished buffer (the device's pending uploads after a rejected
    /// submission).
    pub(crate) fn from_buffer(buffer: CommandBuffer) -> Self {
        Self {
            spare_render: None,
            label: buffer.label,
            commands: buffer.commands,
            out_of_memory: buffer.out_of_memory,
        }
    }
}

/// Recorded commands, ready for [`Device::submit`](crate::Device::submit). `Send` and `Sync`;
/// it holds handles, not resources, so it keeps nothing alive.
///
/// ```
/// use pragma_rhi::{Buffer, CommandEncoder};
///
/// // Recording needs no device: an encoder is plain data and `Send`.
/// fn record(buffer: Buffer) -> pragma_rhi::CommandBuffer {
///     let mut encoder = CommandEncoder::new(Some("zero"));
///     encoder.clear_buffer(buffer, 0, None);
///     encoder.finish()
/// }
/// let worker = std::thread::spawn(|| CommandEncoder::new(Some("from a thread")).finish());
/// let buffer = worker.join().unwrap();
/// assert_eq!((buffer.label(), buffer.is_empty()), (Some("from a thread"), true));
/// # let _ = record;
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct CommandBuffer {
    pub(crate) label: Option<String>,
    pub(crate) commands: Vec<Command>,
    pub(crate) out_of_memory: bool,
}

impl CommandBuffer {
    /// The label of the encoder it was recorded with.
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// The number of commands, a render or compute pass counting as one. A copy pass counts as one
    /// beside its copies.
    #[must_use]
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    /// Whether nothing was recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }
}

// ---------------------------------------------------------------------------------------------
// Passes

/// A render pass being recorded; dropping it (or calling [`Self::end`]) ends the pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// # let source = ShaderSource::SpirV(&spirv);
/// # let module = device.create_shader_module(&ShaderModuleDescriptor { label: None, source })?;
/// # let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
/// let target = device.create_texture(&TextureDescriptor {
///     size: Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
///     usage: TextureUsages::RENDER_ATTACHMENT,
///     ..TextureDescriptor::default()
/// })?;
/// let view = device.create_texture_view(target, &TextureViewDescriptor::default())?;
/// let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
///     label: None,
///     layout,
///     vertex: VertexState { module, entry_point: Some("vs"), buffers: &[] },
///     primitive: PrimitiveState::default(),
///     depth_stencil: None,
///     multisample: MultisampleState::default(),
///     fragment: Some(FragmentState { module, entry_point: Some("fs"), targets: &[Some(TextureFormat::Rgba8Unorm.into())] }),
/// })?;
/// let mut encoder = CommandEncoder::new(Some("frame"));
/// {
///     let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
///         color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::BLACK))],
///         ..RenderPassDescriptor::default()
///     });
///     pass.set_pipeline(pipeline);
///     pass.set_viewport(0.0, 0.0, 32.0, 32.0, 0.0, 1.0);
///     pass.set_scissor_rect(0, 0, 32, 32);
///     pass.draw(0..3, 0..1);
/// } // the pass ends here
/// device.submit([encoder.finish()])?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug)]
pub struct RenderPass<'e> {
    encoder: &'e mut CommandEncoder,
    data: RenderPassData,
}

impl RenderPass<'_> {
    fn push(&mut self, command: RenderCommand) {
        try_push(
            &mut self.data.commands,
            command,
            &mut self.encoder.out_of_memory,
        );
    }

    /// Sets the pipeline of the following draws. Its color formats, depth format and sample
    /// count must be the pass's.
    pub fn set_pipeline(&mut self, pipeline: RenderPipeline) {
        self.push(RenderCommand::SetPipeline(pipeline));
    }

    /// Sets bind group `index`, with one offset for every dynamic-offset binding of its layout,
    /// in binding order.
    pub fn set_bind_group(&mut self, index: u32, group: BindGroup, offsets: &[u32]) {
        let offsets = try_copy(offsets, &mut self.encoder.out_of_memory);
        self.push(RenderCommand::SetBindGroup {
            index,
            group,
            offsets,
        });
    }

    /// Binds a range of a buffer with [`BufferUsages::VERTEX`](crate::BufferUsages::VERTEX) to
    /// vertex buffer `slot` (`size: None` takes the rest of the buffer).
    ///
    /// The range may be empty, `Some(0)` or an offset at the end of the buffer, as an empty mesh
    /// has it: draws of nothing are accepted with it, indirect ones draw nothing, and one that
    /// needs a vertex is refused.
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: Buffer, offset: u64, size: Option<u64>) {
        self.push(RenderCommand::SetVertexBuffer {
            slot,
            buffer,
            offset,
            size,
        });
    }

    /// Binds a range of a buffer with [`BufferUsages::INDEX`](crate::BufferUsages::INDEX) as the
    /// index buffer. It may be empty, as in [`Self::set_vertex_buffer`].
    pub fn set_index_buffer(
        &mut self,
        buffer: Buffer,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    ) {
        self.push(RenderCommand::SetIndexBuffer {
            buffer,
            format,
            offset,
            size,
        });
    }

    /// Sets the viewport: finite, a non-negative size, `0 <= min_depth <= max_depth <= 1`.
    pub fn set_viewport(
        &mut self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    ) {
        self.push(RenderCommand::SetViewport {
            x,
            y,
            width,
            height,
            min_depth,
            max_depth,
        });
    }

    /// Sets the scissor rectangle; it lies within the attachments.
    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        self.push(RenderCommand::SetScissorRect {
            x,
            y,
            width,
            height,
        });
    }

    /// Draws `vertices` of `instances`; the bound vertex buffers must hold them.
    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        self.push(RenderCommand::Draw {
            vertices,
            instances,
        });
    }

    /// Draws `indices` of the index buffer, offset by `base_vertex`, of `instances`.
    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        self.push(RenderCommand::DrawIndexed {
            indices,
            base_vertex,
            instances,
        });
    }

    /// Sets the value the stencil test compares with and `Replace` writes, for both faces.
    /// A pass starts with 0.
    pub fn set_stencil_reference(&mut self, reference: u32) {
        self.push(RenderCommand::SetStencilReference(reference));
    }

    /// Sets the color the `Constant` blend factors read; its components are finite. A pass
    /// starts with transparent black.
    pub fn set_blend_constant(&mut self, color: Color) {
        self.push(RenderCommand::SetBlendConstant(color));
    }

    /// Draws with four `u32` words read from `buffer` at `offset`: vertex count, instance
    /// count, first vertex, first instance. The buffer needs
    /// [`BufferUsages::INDIRECT`](crate::BufferUsages::INDIRECT).
    ///
    /// The words are not known when the pass is checked, so they are bounded on the device:
    /// a draw that would read past a bound vertex buffer, or whose first instance is not 0,
    /// draws nothing. The native provider guarantees this (DECISIONS.md #60).
    ///
    /// ```
    /// use pragma_rhi::*;
    ///
    /// let mut device = Instance::new(&InstanceDescriptor::null())
    ///     .adapters()
    ///     .remove(0)
    ///     .request_device(&DeviceDescriptor::default())?;
    /// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
    /// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
    /// // The words of a module with the entry points `vs` and `fs`.
    /// let source = ShaderSource::SpirV(&spirv);
    /// let module = device.create_shader_module(&ShaderModuleDescriptor { label: None, source })?;
    /// let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
    /// let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
    ///     label: None,
    ///     layout,
    ///     vertex: VertexState { module, entry_point: Some("vs"), buffers: &[] },
    ///     primitive: PrimitiveState::default(),
    ///     depth_stencil: None,
    ///     multisample: MultisampleState::default(),
    ///     fragment: Some(FragmentState {
    ///         module,
    ///         entry_point: None,
    ///         targets: &[Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))],
    ///     }),
    /// })?;
    /// let target = device.create_texture(&TextureDescriptor {
    ///     size: Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
    ///     format: TextureFormat::Rgba8Unorm,
    ///     usage: TextureUsages::RENDER_ATTACHMENT,
    ///     ..TextureDescriptor::default()
    /// })?;
    /// let view = device.create_texture_view(target, &TextureViewDescriptor::default())?;
    /// // Vertex count, instance count, first vertex, first instance.
    /// let arguments = device.create_buffer(&BufferDescriptor {
    ///     label: None,
    ///     size: 16,
    ///     usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
    /// })?;
    /// device.write_buffer(arguments, 0, &[3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])?;
    ///
    /// let mut encoder = CommandEncoder::new(None);
    /// {
    ///     let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
    ///         label: None,
    ///         color_attachments: &[Some(RenderPassColorAttachment::clear(
    ///             view,
    ///             Color::new(0.0, 0.0, 0.0, 1.0),
    ///         ))],
    ///         depth_stencil_attachment: None,
    ///     });
    ///     pass.set_pipeline(pipeline);
    ///     pass.set_stencil_reference(1);
    ///     pass.set_blend_constant(Color::new(1.0, 1.0, 1.0, 1.0));
    ///     pass.draw_indirect(arguments, 0);
    /// }
    /// device.submit([encoder.finish()])?;
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn draw_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.push(RenderCommand::DrawIndirect { buffer, offset });
    }

    /// Draws with five words: index count, instance count, first index, base vertex, first
    /// instance; bounded as [`Self::draw_indirect`], with the index range checked against
    /// the index buffer. A base vertex larger in magnitude than the bound vertices also
    /// draws nothing; the values of the indices themselves are covered by the device's
    /// robust buffer access.
    pub fn draw_indexed_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.push(RenderCommand::DrawIndexedIndirect { buffer, offset });
    }

    /// Ends the pass (as dropping it does).
    pub fn end(self) {}
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        let data = core::mem::take(&mut self.data);
        self.encoder.push(Command::RenderPass(data));
    }
}

/// A compute pass being recorded; dropping it (or calling [`Self::end`]) ends the pass.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// # let source = ShaderSource::SpirV(&spirv);
/// # let module = device.create_shader_module(&ShaderModuleDescriptor { label: None, source })?;
/// # let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor::default())?;
/// let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor { label: None, layout, module, entry_point: Some("cs") })?;
/// let mut encoder = CommandEncoder::new(Some("compute"));
/// let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
/// pass.set_pipeline(pipeline);
/// pass.dispatch_workgroups(1024 / 64, 1, 1);
/// pass.end();
/// device.submit([encoder.finish()])?;
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug)]
pub struct ComputePass<'e> {
    encoder: &'e mut CommandEncoder,
    data: ComputePassData,
}

impl ComputePass<'_> {
    fn push(&mut self, command: ComputeCommand) {
        try_push(
            &mut self.data.commands,
            command,
            &mut self.encoder.out_of_memory,
        );
    }

    /// Sets the pipeline of the following dispatches.
    pub fn set_pipeline(&mut self, pipeline: ComputePipeline) {
        self.push(ComputeCommand::SetPipeline(pipeline));
    }

    /// Sets bind group `index`; see [`RenderPass::set_bind_group`].
    pub fn set_bind_group(&mut self, index: u32, group: BindGroup, offsets: &[u32]) {
        let offsets = try_copy(offsets, &mut self.encoder.out_of_memory);
        self.push(ComputeCommand::SetBindGroup {
            index,
            group,
            offsets,
        });
    }

    /// Dispatches `x * y * z` workgroups; each count at most
    /// [`Limits::max_compute_workgroups_per_dimension`](crate::Limits::max_compute_workgroups_per_dimension).
    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.push(ComputeCommand::Dispatch { x, y, z });
    }

    /// Dispatches with the workgroup counts read from `buffer` at `offset`: three `u32`
    /// words (x, y, z). The buffer needs [`BufferUsages::INDIRECT`](crate::BufferUsages::INDIRECT),
    /// `offset` is a multiple of 4 and the three words lie inside it. The buffer may be
    /// written by an earlier dispatch of the same submission, but not by this one
    /// (a writable binding of the buffer in the same dispatch is a usage conflict).
    ///
    /// The counts are produced on the GPU, so they are checked there: when any count is
    /// above [`Limits::max_compute_workgroups_per_dimension`](crate::Limits::max_compute_workgroups_per_dimension)
    /// the whole dispatch does nothing (as if all three were zero); it is never an error and
    /// never reaches the driver. The native provider enforces this with a reviewed kernel
    /// (DECISIONS.md #53); the
    /// null backend runs no dispatches. A submission holds at most 256 indirect dispatches
    /// ([`InvalidCommand`](crate::RhiError::InvalidCommand) otherwise).
    pub fn dispatch_workgroups_indirect(&mut self, buffer: Buffer, offset: u64) {
        self.push(ComputeCommand::DispatchIndirect { buffer, offset });
    }

    /// Ends the pass (as dropping it does).
    pub fn end(self) {}
}

impl Drop for ComputePass<'_> {
    fn drop(&mut self) {
        let data = core::mem::take(&mut self.data);
        self.encoder.push(Command::ComputePass(data));
    }
}

/// Copies and clears that [`Device::enable_pass_timing`](crate::Device::enable_pass_timing) times
/// as one pass, [`PassKind::Copy`](crate::PassKind::Copy); dropping it (or calling [`Self::end`])
/// ends it.
///
/// It changes nothing about the copies: what they do, their rules, their errors and their order are
/// those of the same calls on the [`CommandEncoder`]. Without timing it gives the GPU no command.
/// [`PassTime::Measured`](crate::PassTime::Measured) says what its time contains.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # device.enable_pass_timing(&PassTimingDescriptor::default())?;
/// # let usage = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
/// # let [from, to] = [0; 2].map(|_| device.create_buffer(&BufferDescriptor { label: None, size: 16, usage }).unwrap());
/// let mut encoder = CommandEncoder::new(Some("frame"));
/// let mut copies = encoder.begin_copy_pass();
/// copies.copy_buffer_to_buffer(from, 0, to, 0, 8);
/// copies.clear_buffer(to, 8, None);
/// copies.end();
/// encoder.begin_compute_pass(&ComputePassDescriptor::default()).end();
/// let index = device.submit([encoder.finish()])?;
/// device.wait(index)?;
///
/// let mut report = PassTimes::default();
/// assert!(device.poll_pass_times(&mut report)?);
/// let kinds: Vec<_> = report.passes().iter().map(|pass| (pass.pass, pass.kind)).collect();
/// assert_eq!(kinds, [(0, PassKind::Copy), (1, PassKind::Compute)]);
/// # Ok::<(), RhiError>(())
/// ```
///
/// Passes do not nest: the encoder is borrowed until this one ends.
///
/// ```compile_fail,E0499
/// # use pragma_rhi::*;
/// let mut encoder = CommandEncoder::new(None);
/// let copies = encoder.begin_copy_pass();
/// encoder.begin_compute_pass(&ComputePassDescriptor::default()).end();
/// copies.end();
/// ```
#[derive(Debug)]
pub struct CopyPass<'e> {
    encoder: &'e mut CommandEncoder,
    /// The place of its `Command::CopyPass`.
    header: usize,
}

impl CopyPass<'_> {
    /// Counts what `record` adds. Counting here and not at the end leaves nothing open, whatever
    /// becomes of the pass.
    fn record(&mut self, record: impl FnOnce(&mut CommandEncoder)) {
        let before = self.encoder.commands.len();
        record(self.encoder);
        if self.encoder.commands.len() != before
            && let Some(Command::CopyPass(count)) = self.encoder.commands.get_mut(self.header)
        {
            *count = count.saturating_add(1);
        }
    }

    /// [`CommandEncoder::copy_buffer_to_buffer`] in this pass.
    pub fn copy_buffer_to_buffer(
        &mut self,
        src: Buffer,
        src_offset: u64,
        dst: Buffer,
        dst_offset: u64,
        size: u64,
    ) {
        self.record(|e| e.copy_buffer_to_buffer(src, src_offset, dst, dst_offset, size));
    }

    /// [`CommandEncoder::clear_buffer`] in this pass.
    pub fn clear_buffer(&mut self, buffer: Buffer, offset: u64, size: Option<u64>) {
        self.record(|e| e.clear_buffer(buffer, offset, size));
    }

    /// [`CommandEncoder::copy_buffer_to_texture`] in this pass.
    pub fn copy_buffer_to_texture(
        &mut self,
        src: TexelCopyBufferInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    ) {
        self.record(|e| e.copy_buffer_to_texture(src, dst, size));
    }

    /// [`CommandEncoder::copy_texture_to_buffer`] in this pass.
    pub fn copy_texture_to_buffer(
        &mut self,
        src: TexelCopyTextureInfo,
        dst: TexelCopyBufferInfo,
        size: Extent3d,
    ) {
        self.record(|e| e.copy_texture_to_buffer(src, dst, size));
    }

    /// [`CommandEncoder::copy_texture_to_texture`] in this pass.
    pub fn copy_texture_to_texture(
        &mut self,
        src: TexelCopyTextureInfo,
        dst: TexelCopyTextureInfo,
        size: Extent3d,
    ) {
        self.record(|e| e.copy_texture_to_texture(src, dst, size));
    }

    /// Ends the pass (as dropping it does).
    pub fn end(self) {}
}

#[cfg(test)]
mod tests {
    use super::{Command, CommandEncoder, ComputePassDescriptor, RenderPassDescriptor};

    #[test]
    fn passes_are_pushed_when_they_end() {
        let mut encoder = CommandEncoder::new(Some("frame"));
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder
            .begin_render_pass(&RenderPassDescriptor::default())
            .end();
        let buffer = encoder.finish();
        assert_eq!(buffer.label(), Some("frame"));
        assert_eq!(buffer.len(), 2);
        assert!(matches!(
            buffer.commands.as_slice(),
            [Command::ComputePass(compute), Command::RenderPass(_)] if compute.commands.len() == 1
        ));
    }

    #[test]
    fn buffers_are_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<super::CommandBuffer>();
        check::<CommandEncoder>();
    }
}
