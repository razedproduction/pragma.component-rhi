//! Submission: command validation, queue writes and readback.
//!
//! [`Device::submit`] checks every command of every command buffer against the device's
//! resources and limits before any of them reaches the backend, and resolves handles to
//! backend objects on the way; a broken rule rejects the whole submission. The rules are
//! WebGPU's for the commands this crate records, without which Vulkan's behaviour would be
//! undefined, and both backends apply them alike.

use core::ops::Range;

use crate::backend::{
    Batch, BufRegion, ColorOp, ComputeOp, ComputePassOp, DepthOp, Op, RenderOp, RenderPassOp,
    Subresource, TexRegion,
};
use crate::binding::{BindingType, BufferBindingType, StorageTextureAccess};
use crate::commands::{
    COPY_BUFFER_ALIGNMENT, COPY_BYTES_PER_ROW_ALIGNMENT, Command, ComputeCommand, ComputePassData,
    RenderCommand, RenderPassData,
};
use crate::device::{
    BufferEntry, ComputeEntry, GroupEntry, GroupLayoutEntry, PipelineLayoutEntry, RenderEntry,
    TextureEntry, ViewEntry,
};
use crate::frame::SubmissionIndex;
use crate::handle::Table;
use crate::pipeline::{PipelineMeta, VertexStepMode};
use crate::resource::mip_extent;
use crate::{
    BindGroup, BindGroupLayout, BindingResource, Buffer, BufferUsages, CommandBuffer,
    ComputePipeline, Device, Extent3d, IndexFormat, Limits, LoadOp, PipelineLayout,
    RenderPassColorAttachment, RenderPipeline, RhiError, TexelCopyBufferInfo, TexelCopyTextureInfo,
    Texture, TextureAspect, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDimension,
};

// ---------------------------------------------------------------------------------------------
// Errors

/// Where a rule was broken: a command of a command buffer.
#[derive(Debug, Clone, Copy)]
struct Site<'a> {
    label: Option<&'a str>,
    command: &'static str,
}

impl Site<'_> {
    fn fail(&self, reason: impl Into<String>) -> RhiError {
        RhiError::InvalidCommand {
            label: self.label.map(str::to_owned),
            command: self.command,
            reason: reason.into(),
        }
    }

    const fn at(&self, command: &'static str) -> Self {
        Self {
            label: self.label,
            command,
        }
    }

    fn check(&self, ok: bool, reason: impl FnOnce() -> String) -> Result<(), RhiError> {
        if ok { Ok(()) } else { Err(self.fail(reason())) }
    }
}

const fn aligned(value: u64) -> bool {
    value.is_multiple_of(COPY_BUFFER_ALIGNMENT)
}

/// Whether `offset..offset + size` lies within `0..total`.
fn within(offset: u64, size: u64, total: u64) -> bool {
    offset.checked_add(size).is_some_and(|end| end <= total)
}

fn reversed(range: &Range<u32>) -> bool {
    range.start > range.end
}

// ---------------------------------------------------------------------------------------------
// Usage scopes

/// How a resource is used inside a usage scope (a render pass, or one dispatch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Use {
    /// Any read-only use: vertex, index, uniform, read-only storage, sampled, or a depth
    /// attachment that is only read.
    Read,
    /// A writable storage binding.
    Storage,
    /// A render pass attachment or resolve target.
    Attachment,
}

impl Use {
    /// WebGPU: a resource in a scope is either only read, or used only as writable storage, or
    /// is exactly one attachment.
    const fn compatible(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Read, Self::Read) | (Self::Storage, Self::Storage)
        )
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Storage => "writable storage",
            Self::Attachment => "attachment",
        }
    }
}

const fn overlaps(a: &Range<u32>, b: &Range<u32>) -> bool {
    a.start < b.end && b.start < a.end
}

type TextureUse = (Texture, Range<u32>, Range<u32>, Use);

#[derive(Debug, Default)]
struct Scope {
    buffers: Vec<(Buffer, Use)>,
    textures: smallvec::SmallVec<[TextureUse; 1]>,
}

impl Scope {
    fn buffer(&mut self, site: Site<'_>, buffer: Buffer, usage: Use) -> Result<(), RhiError> {
        for (other, other_use) in &self.buffers {
            if *other != buffer {
                continue;
            }
            if *other_use == usage {
                return Ok(());
            }
            if !usage.compatible(*other_use) {
                return Err(site.fail(format!(
                    "a buffer is used as {} and as {} in one usage scope",
                    other_use.name(),
                    usage.name()
                )));
            }
        }
        self.buffers.push((buffer, usage));
        Ok(())
    }

    fn texture(
        &mut self,
        site: Site<'_>,
        texture: Texture,
        mips: Range<u32>,
        layers: Range<u32>,
        usage: Use,
    ) -> Result<(), RhiError> {
        for (other, other_mips, other_layers, other_use) in &self.textures {
            if *other != texture || !overlaps(other_mips, &mips) || !overlaps(other_layers, &layers)
            {
                continue;
            }
            if *other_use == usage && *other_mips == mips && *other_layers == layers {
                if usage == Use::Attachment {
                    return Err(site.fail("a texture subresource is attached twice"));
                }
                return Ok(());
            }
            if !usage.compatible(*other_use) {
                return Err(site.fail(format!(
                    "a texture subresource is used as {} and as {} in one usage scope",
                    other_use.name(),
                    usage.name()
                )));
            }
        }
        self.textures.push((texture, mips, layers, usage));
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Validation

/// Read access to every table commands refer to: the device's fields one by one, so the
/// backend stays free to be borrowed mutably while validated commands borrow the tables.
struct Ctx<'d> {
    limits: &'d Limits,
    buffers: &'d Table<Buffer, BufferEntry>,
    textures: &'d Table<Texture, TextureEntry>,
    views: &'d Table<TextureView, ViewEntry>,
    bind_group_layouts: &'d Table<BindGroupLayout, GroupLayoutEntry>,
    bind_groups: &'d Table<BindGroup, GroupEntry>,
    pipeline_layouts: &'d Table<PipelineLayout, PipelineLayoutEntry>,
    render_pipelines: &'d Table<RenderPipeline, RenderEntry>,
    compute_pipelines: &'d Table<ComputePipeline, ComputeEntry>,
}

/// A bind group set in a pass.
#[derive(Clone, Copy)]
struct Bound<'d> {
    group: &'d GroupEntry,
}

/// A vertex or index buffer range set in a pass.
#[derive(Clone, Copy)]
struct BufferRange {
    size: u64,
}

impl<'d> Ctx<'d> {
    fn buffer(&self, buffer: Buffer) -> Result<&'d BufferEntry, RhiError> {
        self.buffers.get(buffer)
    }

    fn batch(&self, buffer: &'d CommandBuffer) -> Result<Batch<'d>, RhiError> {
        if buffer.out_of_memory {
            return Err(RhiError::out_of_memory(0));
        }
        let label = buffer.label.as_deref();
        let mut ops = smallvec::SmallVec::<[Op; 1]>::new();
        ops.try_reserve_exact(buffer.commands.len())
            .map_err(|_| RhiError::out_of_memory(buffer.commands.len() as u64))?;
        let mut passes = smallvec::SmallVec::<[RenderPassOp; 1]>::new();
        let (mut indirect, mut commands, mut offsets) = (0usize, 0usize, 0usize);
        let mut timeable = 0usize;
        for command in &buffer.commands {
            let site = Site {
                label,
                command: command.name(),
            };
            let op = self.command(site, command, &mut passes)?;
            match &op {
                Op::ComputePass(pass) => {
                    indirect = indirect.saturating_add(pass.indirect);
                    commands = commands.saturating_add(pass.ops.len());
                    offsets = offsets.saturating_add(pass.offsets);
                    timeable = timeable.saturating_add(1);
                }
                // Those of its commands are counted below, and a copy pass is none itself.
                Op::RenderPass(_) | Op::CopyPass(_) => timeable = timeable.saturating_add(1),
                _ => commands = commands.saturating_add(1),
            }
            ops.push(op);
        }
        let mut indirect_draws = 0usize;
        for pass in &passes {
            indirect_draws = indirect_draws.saturating_add(pass.indirect);
            commands = commands.saturating_add(pass.ops.len()).saturating_add(2);
            offsets = offsets.saturating_add(pass.offsets);
        }
        Ok(Batch {
            ops,
            passes,
            indirect,
            indirect_draws,
            commands,
            offsets,
            timeable,
        })
    }

    fn command(
        &self,
        site: Site<'_>,
        command: &'d Command,
        passes: &mut smallvec::SmallVec<[RenderPassOp<'d>; 1]>,
    ) -> Result<Op<'d>, RhiError> {
        match command {
            Command::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                let (from, to) = (self.buffer(*src)?, self.buffer(*dst)?);
                site.check(src != dst, || {
                    "the source and the destination are the same buffer".to_owned()
                })?;
                site.check(from.info.usage.contains(BufferUsages::COPY_SRC), || {
                    "the source lacks COPY_SRC usage".to_owned()
                })?;
                site.check(to.info.usage.contains(BufferUsages::COPY_DST), || {
                    "the destination lacks COPY_DST usage".to_owned()
                })?;
                site.check(
                    aligned(*src_offset) && aligned(*dst_offset) && aligned(*size),
                    || "offsets and size must be multiples of 4".to_owned(),
                )?;
                site.check(within(*src_offset, *size, from.info.size), || {
                    "the source range is out of bounds".to_owned()
                })?;
                site.check(within(*dst_offset, *size, to.info.size), || {
                    "the destination range is out of bounds".to_owned()
                })?;
                Ok(Op::CopyBufferToBuffer {
                    src: &from.obj,
                    src_offset: *src_offset,
                    dst: &to.obj,
                    dst_offset: *dst_offset,
                    size: *size,
                })
            }
            Command::ClearBuffer {
                buffer,
                offset,
                size,
            } => {
                let entry = self.buffer(*buffer)?;
                site.check(entry.info.usage.contains(BufferUsages::COPY_DST), || {
                    "the buffer lacks COPY_DST usage".to_owned()
                })?;
                let size = match size {
                    Some(size) => *size,
                    None => entry
                        .info
                        .size
                        .checked_sub(*offset)
                        .ok_or_else(|| site.fail("the offset is past the end of the buffer"))?,
                };
                site.check(aligned(*offset) && aligned(size), || {
                    "the offset and size must be multiples of 4".to_owned()
                })?;
                site.check(within(*offset, size, entry.info.size), || {
                    "the range is out of bounds".to_owned()
                })?;
                Ok(Op::ClearBuffer {
                    obj: &entry.obj,
                    offset: *offset,
                    size,
                })
            }
            Command::CopyBufferToTexture { src, dst, size } => {
                let texture = self.texture_region(site, dst, *size, TextureUsages::COPY_DST)?;
                let buffer = self.buffer_region(
                    site,
                    src,
                    texture.info.format,
                    *size,
                    BufferUsages::COPY_SRC,
                )?;
                Ok(Op::CopyBufferToTexture {
                    src: buffer,
                    dst: texture,
                    size: *size,
                })
            }
            Command::CopyTextureToBuffer { src, dst, size } => {
                let texture = self.texture_region(site, src, *size, TextureUsages::COPY_SRC)?;
                let buffer = self.buffer_region(
                    site,
                    dst,
                    texture.info.format,
                    *size,
                    BufferUsages::COPY_DST,
                )?;
                Ok(Op::CopyTextureToBuffer {
                    src: texture,
                    dst: buffer,
                    size: *size,
                })
            }
            Command::CopyTextureToTexture { src, dst, size } => {
                let from = self.texture_region(site, src, *size, TextureUsages::COPY_SRC)?;
                let to = self.texture_region(site, dst, *size, TextureUsages::COPY_DST)?;
                site.check(from.info.format == to.info.format, || {
                    "the textures have different formats".to_owned()
                })?;
                if src.texture == dst.texture && src.mip_level == dst.mip_level {
                    let layers = |origin: u32| {
                        origin..origin.saturating_add(size.depth_or_array_layers.max(1))
                    };
                    let separate = from.info.dimension != TextureDimension::D3
                        && !overlaps(&layers(src.origin.z), &layers(dst.origin.z));
                    site.check(separate, || {
                        "the source and destination subresources overlap".to_owned()
                    })?;
                }
                Ok(Op::CopyTextureToTexture {
                    src: from,
                    dst: to,
                    size: *size,
                })
            }
            Command::CopyPass(count) => Ok(Op::CopyPass(*count)),
            Command::RenderPass(pass) => {
                let pass = self.render_pass(site, pass)?;
                let index = u32::try_from(passes.len())
                    .map_err(|_| RhiError::out_of_memory(passes.len() as u64))?;
                passes
                    .try_reserve(1)
                    .map_err(|_| RhiError::out_of_memory(1))?;
                passes.push(pass);
                Ok(Op::RenderPass(index))
            }
            Command::ComputePass(pass) => self.compute_pass(site, pass).map(Op::ComputePass),
        }
    }

    // -- copies ---------------------------------------------------------------------------

    fn texture_region(
        &self,
        site: Site<'_>,
        copy: &TexelCopyTextureInfo,
        size: Extent3d,
        usage: TextureUsages,
    ) -> Result<TexRegion<'d>, RhiError> {
        let entry = self.textures.get(copy.texture)?;
        let info = &entry.info;
        site.check(info.usage.contains(usage), || {
            format!("the texture lacks {usage:?} usage")
        })?;
        site.check(info.sample_count == 1, || {
            "multisampled textures cannot be copied".to_owned()
        })?;
        site.check(copy.mip_level < info.mip_level_count, || {
            format!(
                "mip level {} is out of range ({} levels)",
                copy.mip_level, info.mip_level_count
            )
        })?;
        let mut level = mip_extent(info, copy.mip_level);
        let side = info.format.block_side();
        site.check(
            [copy.origin.x, copy.origin.y, size.width, size.height]
                .into_iter()
                .all(|v| v.is_multiple_of(side)),
            || "copy is not block aligned".to_owned(),
        )?;
        level.width = level.width.div_ceil(side).saturating_mul(side);
        level.height = level.height.div_ceil(side).saturating_mul(side);
        let fits = |origin: u32, extent: u32, side: u32| {
            origin.checked_add(extent).is_some_and(|end| end <= side)
        };
        site.check(
            fits(copy.origin.x, size.width, level.width)
                && fits(copy.origin.y, size.height, level.height)
                && fits(
                    copy.origin.z,
                    size.depth_or_array_layers,
                    level.depth_or_array_layers,
                ),
            || "the region is out of the mip level's bounds".to_owned(),
        )?;
        Ok(TexRegion {
            obj: &entry.obj,
            info,
            mip: copy.mip_level,
            origin: copy.origin,
        })
    }

    fn buffer_region(
        &self,
        site: Site<'_>,
        copy: &TexelCopyBufferInfo,
        format: TextureFormat,
        size: Extent3d,
        usage: BufferUsages,
    ) -> Result<BufRegion<'d>, RhiError> {
        site.check(!format.has_depth(), || {
            "a depth/stencil texture is copied only to a texture of its format".to_owned()
        })?;
        let entry = self.buffer(copy.buffer)?;
        let layout = copy.layout;
        site.check(entry.info.usage.contains(usage), || {
            format!("the buffer lacks {usage:?} usage")
        })?;
        let block = u64::from(format.block_size());
        site.check(layout.offset.is_multiple_of(block), || {
            format!("the buffer offset is not a multiple of the texel size ({block})")
        })?;
        let row_bytes = u64::from(size.width.div_ceil(format.block_side())).saturating_mul(block);
        let height = u64::from(size.height.div_ceil(format.block_side()));
        let images = u64::from(size.depth_or_array_layers);
        let bytes_per_row = match layout.bytes_per_row {
            Some(bytes) => {
                site.check(bytes.is_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT), || {
                    format!("bytes_per_row is not a multiple of {COPY_BYTES_PER_ROW_ALIGNMENT}")
                })?;
                site.check(u64::from(bytes) >= row_bytes, || {
                    "bytes_per_row is smaller than a row".to_owned()
                })?;
                u64::from(bytes)
            }
            None => {
                site.check(height <= 1 && images <= 1, || {
                    "bytes_per_row is required for more than one row".to_owned()
                })?;
                row_bytes
            }
        };
        let rows_per_image = match layout.rows_per_image {
            Some(rows) => {
                site.check(u64::from(rows) >= height, || {
                    "rows_per_image is smaller than the copy's height".to_owned()
                })?;
                u64::from(rows)
            }
            None => {
                site.check(images <= 1, || {
                    "rows_per_image is required for more than one image".to_owned()
                })?;
                height
            }
        };
        let required = if row_bytes == 0 || height == 0 || images == 0 {
            Some(0)
        } else {
            bytes_per_row
                .checked_mul(rows_per_image)
                .and_then(|image| image.checked_mul(images.saturating_sub(1)))
                .and_then(|full| {
                    bytes_per_row
                        .checked_mul(height.saturating_sub(1))
                        .and_then(|rows| full.checked_add(rows))
                })
                .and_then(|rows| rows.checked_add(row_bytes))
        };
        site.check(
            required.is_some_and(|required| within(layout.offset, required, entry.info.size)),
            || "the copy overruns the buffer".to_owned(),
        )?;
        Ok(BufRegion {
            obj: &entry.obj,
            layout,
            bytes_per_row,
            rows_per_image,
        })
    }

    // -- bind groups ----------------------------------------------------------------------

    /// Checks a `set_bind_group` and adds the group's resources to `scope` (render passes;
    /// compute adds them per dispatch).
    fn bind_group(
        &self,
        site: Site<'_>,
        index: u32,
        group: BindGroup,
        offsets: &'d [u32],
    ) -> Result<Bound<'d>, RhiError> {
        site.check(index < self.limits.max_bind_groups, || {
            format!(
                "group index {index} is not below max_bind_groups ({})",
                self.limits.max_bind_groups
            )
        })?;
        let entry = self.bind_groups.get(group)?;
        let layout = &self.bind_group_layouts.get(entry.info.layout)?.info;
        let limits = &self.limits;
        let mut dynamic = offsets.iter();
        for (bound, slot) in entry.info.entries.iter().zip(&layout.entries) {
            let BindingType::Buffer {
                ty,
                has_dynamic_offset: true,
                ..
            } = slot.ty
            else {
                continue;
            };
            let offset = dynamic.next().ok_or_else(|| {
                site.fail("fewer dynamic offsets than dynamic bindings in the layout")
            })?;
            let alignment = match ty {
                BufferBindingType::Uniform => limits.min_uniform_buffer_offset_alignment,
                BufferBindingType::Storage { .. } => limits.min_storage_buffer_offset_alignment,
            };
            site.check(offset.is_multiple_of(alignment.max(1)), || {
                format!("dynamic offset {offset} is not a multiple of {alignment}")
            })?;
            if let BindingResource::Buffer(binding) = bound.resource {
                let size = binding.size.map_or(0, core::num::NonZeroU64::get);
                let buffer = self.buffer(binding.buffer)?;
                site.check(
                    within(
                        binding.offset.saturating_add(u64::from(*offset)),
                        size,
                        buffer.info.size,
                    ),
                    || {
                        format!(
                            "dynamic offset {offset} moves binding {} out of its buffer",
                            bound.binding
                        )
                    },
                )?;
            }
        }
        site.check(dynamic.next().is_none(), || {
            "more dynamic offsets than dynamic bindings in the layout".to_owned()
        })?;
        Ok(Bound { group: entry })
    }

    /// Adds every resource of a bound group to a usage scope.
    fn scope_group(
        &self,
        site: Site<'_>,
        scope: &mut Scope,
        bound: Bound<'d>,
    ) -> Result<(), RhiError> {
        let layout = &self.bind_group_layouts.get(bound.group.info.layout)?.info;
        for (entry, slot) in bound.group.info.entries.iter().zip(&layout.entries) {
            match (entry.resource, slot.ty) {
                (BindingResource::Buffer(binding), BindingType::Buffer { ty, .. }) => {
                    let usage = match ty {
                        BufferBindingType::Storage { read_only: false } => Use::Storage,
                        BufferBindingType::Uniform | BufferBindingType::Storage { .. } => Use::Read,
                    };
                    scope.buffer(site, binding.buffer, usage)?;
                }
                (BindingResource::TextureView(view), ty) => {
                    let usage = match ty {
                        BindingType::StorageTexture {
                            access: StorageTextureAccess::ReadOnly,
                            ..
                        } => Use::Read,
                        BindingType::StorageTexture { .. } => Use::Storage,
                        _ => Use::Read,
                    };
                    let info = &self.views.get(view)?.info;
                    scope.texture(
                        site,
                        info.texture,
                        info.base_mip_level
                            ..info.base_mip_level.saturating_add(info.mip_level_count),
                        info.base_array_layer
                            ..info.base_array_layer.saturating_add(info.array_layer_count),
                        usage,
                    )?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Checks that the groups a pipeline layout needs are set with fitting layouts, and that
    /// late-sized buffer bindings are large enough.
    fn check_groups(
        &self,
        site: Site<'_>,
        layout: PipelineLayout,
        meta: &PipelineMeta,
        groups: &[Option<Bound<'d>>],
    ) -> Result<(), RhiError> {
        let layout = &self.pipeline_layouts.get(layout)?.info;
        for (index, needed) in layout.bind_group_layouts.iter().enumerate() {
            let bound = groups
                .get(index)
                .copied()
                .flatten()
                .ok_or_else(|| site.fail(format!("bind group {index} is not set")))?;
            if !self.same_layout(bound.group.info.layout, *needed)? {
                return Err(site.fail(format!(
                    "bind group {index} has a layout incompatible with the pipeline's"
                )));
            }
        }
        for late in &meta.late_sizes {
            let size = usize::try_from(late.group)
                .ok()
                .and_then(|group| groups.get(group).copied().flatten())
                .and_then(|bound| {
                    bound
                        .group
                        .info
                        .entries
                        .iter()
                        .find(|entry| entry.binding == late.binding)
                })
                .and_then(|entry| match entry.resource {
                    BindingResource::Buffer(binding) => binding.size,
                    _ => None,
                })
                .map_or(0, core::num::NonZeroU64::get);
            site.check(size >= late.min_size, || {
                format!(
                    "@group({}) @binding({}) is bound to {size} bytes, the shader needs {}",
                    late.group, late.binding, late.min_size
                )
            })?;
        }
        Ok(())
    }

    /// Bind group layouts are compatible when they are the same or have equal entries.
    fn same_layout(&self, a: BindGroupLayout, b: BindGroupLayout) -> Result<bool, RhiError> {
        if a == b {
            return Ok(true);
        }
        let layouts = &self.bind_group_layouts;
        Ok(layouts.get(a)?.info.entries == layouts.get(b)?.info.entries)
    }

    // -- render passes --------------------------------------------------------------------

    /// Resolves an attachment view: one mip level and one layer of a 2D texture.
    fn attachment(
        &self,
        site: Site<'_>,
        view: TextureView,
        depth: bool,
    ) -> Result<(Subresource<'d>, u32, u32), RhiError> {
        let view_entry = self.views.get(view)?;
        let info = &view_entry.info;
        let texture = self.textures.get(info.texture)?;
        site.check(
            texture
                .info
                .usage
                .contains(TextureUsages::RENDER_ATTACHMENT),
            || "an attachment's texture lacks RENDER_ATTACHMENT usage".to_owned(),
        )?;
        site.check(
            info.mip_level_count == 1 && info.array_layer_count == 1,
            || "an attachment view must cover one mip level and one layer".to_owned(),
        )?;
        site.check(
            matches!(
                info.dimension,
                TextureViewDimension::D2 | TextureViewDimension::D2Array
            ),
            || "an attachment view must be 2D".to_owned(),
        )?;
        site.check(info.aspect == TextureAspect::All, || {
            "an attachment view must cover every aspect".to_owned()
        })?;
        site.check(texture.info.format.has_depth() == depth, || {
            if depth {
                "the depth/stencil attachment does not have a depth format".to_owned()
            } else {
                "a color attachment has a depth format".to_owned()
            }
        })?;
        let size = mip_extent(&texture.info, info.base_mip_level);
        Ok((
            Subresource {
                view: &view_entry.obj,
                texture: &texture.obj,
                info: &texture.info,
                mip: info.base_mip_level,
                layer: info.base_array_layer,
            },
            size.width,
            size.height,
        ))
    }

    fn scope_attachment(
        &self,
        site: Site<'_>,
        scope: &mut Scope,
        view: TextureView,
        usage: Use,
    ) -> Result<(), RhiError> {
        let info = &self.views.get(view)?.info;
        scope.texture(
            site,
            info.texture,
            info.base_mip_level..info.base_mip_level.saturating_add(1),
            info.base_array_layer..info.base_array_layer.saturating_add(1),
            usage,
        )
    }

    fn color_attachment(
        &self,
        site: Site<'_>,
        scope: &mut Scope,
        attachment: &RenderPassColorAttachment,
        shape: &mut Option<(u32, u32, u32)>,
    ) -> Result<ColorOp<'d>, RhiError> {
        let (target, width, height) = self.attachment(site, attachment.view, false)?;
        Self::same_shape(site, shape, (width, height, target.info.sample_count))?;
        self.scope_attachment(site, scope, attachment.view, Use::Attachment)?;
        let resolve = match attachment.resolve_target {
            Some(view) => {
                site.check(target.info.sample_count > 1, || {
                    "a resolve target needs a multisampled attachment".to_owned()
                })?;
                let (resolve, resolve_width, resolve_height) =
                    self.attachment(site, view, false)?;
                site.check(resolve.info.sample_count == 1, || {
                    "a resolve target must be single-sampled".to_owned()
                })?;
                site.check(resolve.info.format == target.info.format, || {
                    "a resolve target must have its attachment's format".to_owned()
                })?;
                site.check((resolve_width, resolve_height) == (width, height), || {
                    "a resolve target must have its attachment's size".to_owned()
                })?;
                self.scope_attachment(site, scope, view, Use::Attachment)?;
                Some(resolve)
            }
            None => None,
        };
        Ok(ColorOp {
            target,
            resolve,
            ops: attachment.ops,
        })
    }

    fn same_shape(
        site: Site<'_>,
        shape: &mut Option<(u32, u32, u32)>,
        this: (u32, u32, u32),
    ) -> Result<(), RhiError> {
        match shape {
            Some(first) => site.check(*first == this, || {
                "the attachments differ in size or sample count".to_owned()
            }),
            None => {
                *shape = Some(this);
                Ok(())
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one state machine over the pass's commands; splitting it scatters the state"
    )]
    fn render_pass(
        &self,
        site: Site<'_>,
        pass: &'d RenderPassData,
    ) -> Result<RenderPassOp<'d>, RhiError> {
        let limits = &self.limits;
        site.check(
            pass.colors.len() <= limits.max_color_attachments as usize,
            || {
                format!(
                    "{} color attachments exceed max_color_attachments ({})",
                    pass.colors.len(),
                    limits.max_color_attachments
                )
            },
        )?;
        site.check(
            pass.colors.iter().any(Option::is_some) || pass.depth_stencil.is_some(),
            || "a render pass needs at least one attachment".to_owned(),
        )?;
        let mut scope = Scope::default();
        let mut shape = None;
        let mut colors = smallvec::SmallVec::new();
        let mut formats = smallvec::SmallVec::<[_; 1]>::new();
        for attachment in &pass.colors {
            match attachment {
                Some(attachment) => {
                    let color = self.color_attachment(site, &mut scope, attachment, &mut shape)?;
                    formats.push(Some(color.target.info.format));
                    colors.push(Some(color));
                }
                None => {
                    formats.push(None);
                    colors.push(None);
                }
            }
        }
        while formats.last() == Some(&None) {
            formats.pop();
        }
        let depth = match &pass.depth_stencil {
            Some(attachment) => {
                let (target, width, height) = self.attachment(site, attachment.view, true)?;
                Self::same_shape(site, &mut shape, (width, height, target.info.sample_count))?;
                let format = target.info.format;
                let read_only = attachment.depth_ops.is_none() && attachment.stencil_ops.is_none();
                let usage = if read_only {
                    Use::Read
                } else {
                    Use::Attachment
                };
                self.scope_attachment(site, &mut scope, attachment.view, usage)?;
                if !read_only && attachment.depth_ops.is_none() {
                    return Err(site.fail("a pass that writes stencil needs depth_ops"));
                }
                if let Some(LoadOp::Clear(value)) = attachment.depth_ops.map(|ops| ops.load) {
                    site.check((0.0..=1.0).contains(&value), || {
                        format!("the depth clear value {value} is not in 0..=1")
                    })?;
                }
                site.check(
                    read_only || attachment.stencil_ops.is_some() == format.has_stencil(),
                    || {
                        if format.has_stencil() {
                            "a pass that writes the depth of a stencil format needs stencil_ops"
                                .to_owned()
                        } else {
                            "stencil_ops are given for a format without stencil".to_owned()
                        }
                    },
                )?;
                Some(DepthOp {
                    target,
                    depth: attachment.depth_ops,
                    stencil: attachment.stencil_ops,
                })
            }
            None => None,
        };
        let depth_format = depth.as_ref().map(|depth| depth.target.info.format);
        let read_only = depth
            .as_ref()
            .is_some_and(|depth| depth.depth.is_none() && depth.stencil.is_none());
        let (width, height, samples) = shape.unwrap_or((0, 0, 1));

        let mut pipeline: Option<&'d RenderEntry> = None;
        let mut groups: Vec<Option<Bound<'d>>> = if pass.commands.is_empty() {
            Vec::new()
        } else {
            vec![None; limits.max_bind_groups as usize]
        };
        let mut vertex: Vec<Option<BufferRange>> = if pass.commands.is_empty() {
            Vec::new()
        } else {
            vec![None; limits.max_vertex_buffers as usize]
        };
        let mut index: Option<(IndexFormat, BufferRange)> = None;
        let mut ops = Vec::new();
        let (mut indirect, mut dynamic) = (0usize, 0usize);
        for command in &pass.commands {
            let site = site.at(command.name());
            let op = match command {
                RenderCommand::SetPipeline(handle) => {
                    let entry = self.render_pipelines.get(*handle)?;
                    let mut wanted = entry.info.color_formats.clone();
                    while wanted.last() == Some(&None) {
                        wanted.pop();
                    }
                    site.check(wanted.as_slice() == formats.as_slice(), || {
                        "the pipeline's color formats differ from the pass's attachments".to_owned()
                    })?;
                    site.check(entry.info.depth_stencil_format == depth_format, || {
                        "the pipeline's depth/stencil format differs from the pass's".to_owned()
                    })?;
                    site.check(entry.info.sample_count == samples, || {
                        "the pipeline's sample count differs from the pass's".to_owned()
                    })?;
                    site.check(!(read_only && entry.meta.writes_depth_stencil), || {
                        "the pipeline writes depth or stencil, which the pass only reads".to_owned()
                    })?;
                    pipeline = Some(entry);
                    RenderOp::SetPipeline(&entry.obj)
                }
                RenderCommand::SetBindGroup {
                    index: slot,
                    group,
                    offsets,
                } => {
                    let bound = self.bind_group(site, *slot, *group, offsets)?;
                    self.scope_group(site, &mut scope, bound)?;
                    dynamic = dynamic.saturating_add(offsets.len());
                    if let Some(entry) = groups.get_mut(*slot as usize) {
                        *entry = Some(bound);
                    }
                    RenderOp::SetBindGroup(*slot, &bound.group.obj, offsets)
                }
                RenderCommand::SetVertexBuffer {
                    slot,
                    buffer,
                    offset,
                    size,
                } => {
                    let entry = self.buffer(*buffer)?;
                    site.check(*slot < limits.max_vertex_buffers, || {
                        format!("slot {slot} is not below max_vertex_buffers")
                    })?;
                    site.check(entry.info.usage.contains(BufferUsages::VERTEX), || {
                        "the buffer lacks VERTEX usage".to_owned()
                    })?;
                    let size = Self::range(site, entry, *offset, *size, 4)?;
                    scope.buffer(site, *buffer, Use::Read)?;
                    if let Some(entry) = vertex.get_mut(*slot as usize) {
                        *entry = Some(BufferRange { size });
                    }
                    RenderOp::SetVertexBuffer(*slot, &entry.obj, *offset, size)
                }
                RenderCommand::SetIndexBuffer {
                    buffer,
                    format,
                    offset,
                    size,
                } => {
                    let entry = self.buffer(*buffer)?;
                    site.check(entry.info.usage.contains(BufferUsages::INDEX), || {
                        "the buffer lacks INDEX usage".to_owned()
                    })?;
                    let size = Self::range(site, entry, *offset, *size, index_size(*format))?;
                    scope.buffer(site, *buffer, Use::Read)?;
                    index = Some((*format, BufferRange { size }));
                    RenderOp::SetIndexBuffer(&entry.obj, *format, *offset, size)
                }
                RenderCommand::SetViewport {
                    x,
                    y,
                    width: w,
                    height: h,
                    min_depth,
                    max_depth,
                } => {
                    let values = [*x, *y, *w, *h, *min_depth, *max_depth];
                    let max = limits.max_texture_dimension_2d as f32;
                    let bound = 2.0 * max;
                    site.check(
                        values.iter().all(|value| value.is_finite())
                            && *w >= 0.0
                            && *h >= 0.0
                            && *w <= max
                            && *h <= max
                            && *x >= -bound
                            && *y >= -bound
                            && x + w <= bound - 1.0
                            && y + h <= bound - 1.0,
                        || "the viewport rectangle is invalid".to_owned(),
                    )?;
                    site.check(
                        0.0 <= *min_depth && min_depth <= max_depth && *max_depth <= 1.0,
                        || "the viewport depth range is not within 0 <= min <= max <= 1".to_owned(),
                    )?;
                    RenderOp::SetViewport(values)
                }
                RenderCommand::SetScissorRect {
                    x,
                    y,
                    width: w,
                    height: h,
                } => {
                    let fits = |origin: u32, extent: u32, side: u32| {
                        origin.checked_add(extent).is_some_and(|end| end <= side)
                    };
                    site.check(fits(*x, *w, width) && fits(*y, *h, height), || {
                        "the scissor rectangle is outside the attachments".to_owned()
                    })?;
                    RenderOp::SetScissorRect([*x, *y, *w, *h])
                }
                RenderCommand::Draw {
                    vertices,
                    instances,
                } => {
                    site.check(!reversed(vertices) && !reversed(instances), || {
                        "a range is reversed".to_owned()
                    })?;
                    let entry = self.draw_state(site, pipeline, &groups)?;
                    Self::check_vertices(
                        site,
                        &entry.meta,
                        &vertex,
                        vertices.end,
                        instances.end,
                        true,
                    )?;
                    RenderOp::Draw(vertices.clone(), instances.clone())
                }
                RenderCommand::DrawIndexed {
                    indices,
                    base_vertex,
                    instances,
                } => {
                    site.check(!reversed(indices) && !reversed(instances), || {
                        "a range is reversed".to_owned()
                    })?;
                    let entry = self.draw_state(site, pipeline, &groups)?;
                    let (format, range) =
                        index.ok_or_else(|| site.fail("no index buffer is set"))?;
                    site.check(strip_format_fits(&entry.meta, format), || {
                        STRIP_FORMAT.to_owned()
                    })?;
                    let needed = u64::from(indices.end).saturating_mul(index_size(format));
                    site.check(needed <= range.size, || {
                        format!(
                            "indices up to {} need {needed} bytes, the index buffer range has {}",
                            indices.end, range.size
                        )
                    })?;
                    Self::check_vertices(site, &entry.meta, &vertex, 0, instances.end, false)?;
                    RenderOp::DrawIndexed(indices.clone(), *base_vertex, instances.clone())
                }
                RenderCommand::SetStencilReference(value) => RenderOp::StencilReference(*value),
                RenderCommand::SetBlendConstant(color) => {
                    site.check(
                        [color.r, color.g, color.b, color.a]
                            .iter()
                            .all(|v| v.is_finite()),
                        || "the blend constant is not finite".to_owned(),
                    )?;
                    RenderOp::BlendConstant(*color)
                }
                RenderCommand::DrawIndirect { buffer, offset }
                | RenderCommand::DrawIndexedIndirect { buffer, offset } => {
                    let indexed = matches!(command, RenderCommand::DrawIndexedIndirect { .. });
                    let entry = self.draw_state(site, pipeline, &groups)?;
                    if indexed {
                        let (format, _) =
                            index.ok_or_else(|| site.fail("no index buffer is set"))?;
                        site.check(strip_format_fits(&entry.meta, format), || {
                            STRIP_FORMAT.to_owned()
                        })?;
                    }
                    Self::check_vertices(site, &entry.meta, &vertex, 0, 0, false)?;
                    let target = self.buffer(*buffer)?;
                    site.check(target.info.usage.contains(BufferUsages::INDIRECT), || {
                        "the indirect buffer lacks INDIRECT usage".to_owned()
                    })?;
                    site.check(offset.is_multiple_of(4), || {
                        format!("the indirect offset {offset} is not a multiple of 4")
                    })?;
                    let bytes = if indexed { 20 } else { 16 };
                    site.check(within(*offset, bytes, target.info.size), || {
                        "the indirect arguments are out of bounds".to_owned()
                    })?;
                    scope.buffer(site, *buffer, Use::Read)?;
                    indirect = indirect.saturating_add(1);
                    if indexed {
                        RenderOp::DrawIndexedIndirect(&target.obj, *offset)
                    } else {
                        RenderOp::DrawIndirect(&target.obj, *offset)
                    }
                }
            };
            ops.push(op);
        }
        Ok(RenderPassOp {
            colors,
            depth,
            ops,
            indirect,
            offsets: dynamic,
        })
    }

    /// Resolves a vertex or index buffer range: `size: None` takes the rest of the buffer.
    fn range(
        site: Site<'_>,
        entry: &BufferEntry,
        offset: u64,
        size: Option<u64>,
        alignment: u64,
    ) -> Result<u64, RhiError> {
        site.check(offset.is_multiple_of(alignment), || {
            format!("the offset is not a multiple of {alignment}")
        })?;
        let size = match size {
            Some(size) => size,
            None => entry
                .info
                .size
                .checked_sub(offset)
                .ok_or_else(|| site.fail("the offset is past the end of the buffer"))?,
        };
        site.check(within(offset, size, entry.info.size), || {
            "the range is out of bounds".to_owned()
        })?;
        Ok(size)
    }

    fn draw_state(
        &self,
        site: Site<'_>,
        pipeline: Option<&'d RenderEntry>,
        groups: &[Option<Bound<'d>>],
    ) -> Result<&'d RenderEntry, RhiError> {
        let entry = pipeline.ok_or_else(|| site.fail("no pipeline is set"))?;
        self.check_groups(site, entry.info.layout, &entry.meta, groups)?;
        Ok(entry)
    }

    /// Checks that every vertex buffer slot is set and holds the elements a draw reads:
    /// `vertex_end` vertices (when `per_vertex`) and `instance_end` instances.
    fn check_vertices(
        site: Site<'_>,
        meta: &PipelineMeta,
        vertex: &[Option<BufferRange>],
        vertex_end: u32,
        instance_end: u32,
        per_vertex: bool,
    ) -> Result<(), RhiError> {
        for (slot, layout) in meta.slots.iter().enumerate() {
            let bound = vertex
                .get(slot)
                .copied()
                .flatten()
                .ok_or_else(|| site.fail(format!("vertex buffer {slot} is not set")))?;
            let count = match layout.step {
                VertexStepMode::Vertex if per_vertex => vertex_end,
                VertexStepMode::Vertex => continue,
                VertexStepMode::Instance => instance_end,
            };
            if count == 0 {
                continue;
            }
            let needed = u64::from(count.saturating_sub(1))
                .checked_mul(layout.stride)
                .and_then(|elements| elements.checked_add(layout.last_end));
            site.check(needed.is_some_and(|needed| needed <= bound.size), || {
                format!(
                    "vertex buffer {slot} holds {} bytes, too few for {count} elements",
                    bound.size
                )
            })?;
        }
        Ok(())
    }

    // -- compute passes -------------------------------------------------------------------

    fn compute_pass(
        &self,
        site: Site<'_>,
        pass: &'d ComputePassData,
    ) -> Result<ComputePassOp<'d>, RhiError> {
        let limits = &self.limits;
        let mut pipeline: Option<&'d ComputeEntry> = None;
        let mut groups: Vec<Option<Bound<'d>>> = vec![None; limits.max_bind_groups as usize];
        let mut ops = Vec::new();
        let mut dynamic = 0usize;
        for command in &pass.commands {
            let site = site.at(command.name());
            let op = match command {
                ComputeCommand::SetPipeline(handle) => {
                    let entry = self.compute_pipelines.get(*handle)?;
                    pipeline = Some(entry);
                    ComputeOp::SetPipeline(&entry.obj)
                }
                ComputeCommand::SetBindGroup {
                    index,
                    group,
                    offsets,
                } => {
                    let bound = self.bind_group(site, *index, *group, offsets)?;
                    dynamic = dynamic.saturating_add(offsets.len());
                    if let Some(entry) = groups.get_mut(*index as usize) {
                        *entry = Some(bound);
                    }
                    ComputeOp::SetBindGroup(*index, &bound.group.obj, offsets)
                }
                ComputeCommand::Dispatch { x, y, z } => {
                    let entry = pipeline.ok_or_else(|| site.fail("no pipeline is set"))?;
                    self.check_groups(site, entry.info.layout, &entry.meta, &groups)?;
                    let max = limits.max_compute_workgroups_per_dimension;
                    site.check(*x <= max && *y <= max && *z <= max, || {
                        format!(
                            "the workgroup counts ({x}, {y}, {z}) exceed \
                             max_compute_workgroups_per_dimension ({max})"
                        )
                    })?;
                    // Each dispatch is its own usage scope: the groups its pipeline uses.
                    let used = self
                        .pipeline_layouts
                        .get(entry.info.layout)?
                        .info
                        .bind_group_layouts
                        .len();
                    let mut scope = Scope::default();
                    for bound in groups.iter().take(used).flatten() {
                        self.scope_group(site, &mut scope, *bound)?;
                    }
                    ComputeOp::Dispatch([*x, *y, *z])
                }
                ComputeCommand::DispatchIndirect { buffer, offset } => {
                    let entry = pipeline.ok_or_else(|| site.fail("no pipeline is set"))?;
                    self.check_groups(site, entry.info.layout, &entry.meta, &groups)?;
                    let target = self.buffer(*buffer)?;
                    site.check(target.info.usage.contains(BufferUsages::INDIRECT), || {
                        "the indirect buffer lacks INDIRECT usage".to_owned()
                    })?;
                    site.check(offset.is_multiple_of(4), || {
                        format!("the indirect offset {offset} is not a multiple of 4")
                    })?;
                    site.check(within(*offset, 12, target.info.size), || {
                        "the indirect arguments are out of bounds".to_owned()
                    })?;
                    let used = self
                        .pipeline_layouts
                        .get(entry.info.layout)?
                        .info
                        .bind_group_layouts
                        .len();
                    let mut scope = Scope::default();
                    for bound in groups.iter().take(used).flatten() {
                        self.scope_group(site, &mut scope, *bound)?;
                    }
                    scope.buffer(site, *buffer, Use::Read)?;
                    ComputeOp::DispatchIndirect(&target.obj, *offset)
                }
            };
            ops.push(op);
        }
        let indirect = ops
            .iter()
            .filter(|op| matches!(op, ComputeOp::DispatchIndirect(..)))
            .count();
        Ok(ComputePassOp {
            ops,
            indirect,
            offsets: dynamic,
        })
    }
}

const STRIP_FORMAT: &str =
    "an indexed strip draw needs the pipeline's strip_index_format to be the index format";

/// WebGPU's rule for indexed draws: a strip pipeline names the index format it is drawn with.
fn strip_format_fits(meta: &PipelineMeta, format: IndexFormat) -> bool {
    !meta.strip || meta.strip_index_format == Some(format)
}

const fn index_size(format: IndexFormat) -> u64 {
    match format {
        IndexFormat::Uint16 => 2,
        IndexFormat::Uint32 => 4,
    }
}

// ---------------------------------------------------------------------------------------------
// The device's queue

/// The most commands that one submission may hold, on every backend: every copy and clear, every
/// command of a pass, two for each render pass and two for each pass that is timed. More is
/// [`RhiError::LimitExceeded`] with the limit `commands per submission`; split the work over
/// several submissions. Pending uploads that do not fit beside the commands are submitted ahead
/// of them (DECISIONS.md #112).
///
/// ```
/// use pragma_rhi::MAX_SUBMISSION_COMMANDS;
///
/// // A loader that copies many small ranges: how many submissions it takes.
/// let submissions = 1_000_000_usize.div_ceil(MAX_SUBMISSION_COMMANDS);
/// assert_eq!(submissions, 4);
/// ```
pub const MAX_SUBMISSION_COMMANDS: usize = 1 << 18;
/// The most dynamic offsets that one submission may hold, on every backend. More is
/// [`RhiError::LimitExceeded`] with the limit `dynamic offsets per submission`.
///
/// ```
/// // Every command of a full submission could bring one.
/// assert_eq!(pragma_rhi::MAX_SUBMISSION_OFFSETS, pragma_rhi::MAX_SUBMISSION_COMMANDS);
/// ```
pub const MAX_SUBMISSION_OFFSETS: usize = 1 << 18;
#[cfg(feature = "native")]
const _: () = assert!(
    MAX_SUBMISSION_COMMANDS == pragma_rhi_vk::MAX_COMMANDS
        && MAX_SUBMISSION_OFFSETS == pragma_rhi_vk::MAX_OFFSETS
);

/// Why a submission was refused, and so what becomes of the pending uploads in it.
enum Refused {
    /// The program's commands broke a rule. The uploads are as they were.
    Commands(RhiError),
    /// The uploads broke one themselves.
    Uploads(RhiError),
    /// The backend refused everything together.
    Backend(RhiError),
    /// The commands fit into a submission, but not beside the uploads.
    Crowded,
}

/// The most indirect dispatches one submission may hold (DECISIONS.md #53).
pub(crate) const MAX_INDIRECT_DISPATCHES: usize = 256;
/// The most indirect draws one submission may hold (DECISIONS.md #60).
pub(crate) const MAX_INDIRECT_DRAWS: usize = 256;

/// Whether the batches, the first of them with `uploads`, fit into one submission.
fn check_size(batches: &[Batch<'_>], uploads: bool, timed: usize) -> Result<(), Refused> {
    let sum = |count: fn(&Batch<'_>) -> usize| {
        batches
            .iter()
            .fold(0usize, |sum, batch| sum.saturating_add(count(batch)))
    };
    let commands = sum(|batch| batch.commands).saturating_add(timed);
    if commands > MAX_SUBMISSION_COMMANDS {
        // The belt holds at most a quarter of this, so it is never alone.
        let copies = batches
            .first()
            .filter(|_| uploads)
            .map_or(0, |b| b.commands);
        let own = commands.saturating_sub(copies);
        if own <= MAX_SUBMISSION_COMMANDS {
            return Err(Refused::Crowded);
        }
        let max = MAX_SUBMISSION_COMMANDS as u64;
        return Err(Refused::Commands(RhiError::limit(
            "commands per submission",
            own as u64,
            max,
        )));
    }
    let offsets = sum(|batch| batch.offsets);
    if offsets > MAX_SUBMISSION_OFFSETS {
        let max = MAX_SUBMISSION_OFFSETS as u64;
        return Err(Refused::Commands(RhiError::limit(
            "dynamic offsets per submission",
            offsets as u64,
            max,
        )));
    }
    Ok(())
}

impl Device {
    /// Validates a command buffer against the live tables without submitting it.
    pub(crate) fn check_commands(&self, buffer: &CommandBuffer) -> Result<(), RhiError> {
        let ctx = Ctx {
            limits: &self.limits,
            buffers: &self.buffers,
            textures: &self.textures,
            views: &self.views,
            bind_group_layouts: &self.bind_group_layouts,
            bind_groups: &self.bind_groups,
            pipeline_layouts: &self.pipeline_layouts,
            render_pipelines: &self.render_pipelines,
            compute_pipelines: &self.compute_pipelines,
        };
        ctx.batch(buffer).map(drop)
    }

    /// Validates command buffers and submits them, in order, as one submission, and returns
    /// its fence.
    ///
    /// Every command of every buffer is checked first — handles, usages, ranges, alignments,
    /// attachments, pipeline and bind group compatibility, draw ranges, usage conflicts — and
    /// a broken rule rejects the whole submission before the backend sees any of it. Queue
    /// writes and uploads ([`Self::upload_buffer`]) made before the call take effect before its
    /// commands run, queue writes first.
    ///
    /// # Errors
    ///
    /// [`RhiError::InvalidCommand`] naming the command buffer's label and the command; the
    /// handles' errors ([`RhiError::StaleHandle`] for a resource destroyed after recording);
    /// [`RhiError::OutOfMemory`] for a recording that ran out of memory;
    /// [`RhiError::LimitExceeded`] for more than [`MAX_SUBMISSION_COMMANDS`] commands;
    /// [`RhiError::DeviceLost`]; [`RhiError::Backend`]. A submission rejected with these keeps the
    /// pending uploads for the next one. [`RhiError::UploadsDiscarded`] if the uploads
    /// themselves could not be submitted.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let usage = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
    /// let a = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage })?;
    /// let b = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage })?;
    /// let mut good = CommandEncoder::new(Some("good"));
    /// good.copy_buffer_to_buffer(a, 0, b, 0, 16);
    /// let mut bad = CommandEncoder::new(Some("bad"));
    /// bad.copy_buffer_to_buffer(a, 0, b, 0, 17); // past the end
    /// // One broken command rejects the whole submission; nothing ran.
    /// let error = device.submit([good.finish(), bad.finish()]).unwrap_err();
    /// assert!(matches!(error, RhiError::InvalidCommand { .. }));
    /// assert!(error.to_string().contains("bad"));
    /// assert_eq!(device.last_submission(), None);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn submit(
        &mut self,
        command_buffers: impl IntoIterator<Item = CommandBuffer>,
    ) -> Result<SubmissionIndex, RhiError> {
        self.alive()?;
        let buffers: Vec<CommandBuffer> = command_buffers.into_iter().collect();
        self.submit_buffers(&buffers)
    }

    /// Submits borrowed command buffers with the validation and ordering of [`Self::submit`].
    /// The caller can reuse their storage via [`crate::CommandGraph::record_into`].
    /// Repeated submissions revalidate all handles against the current device state.
    ///
    /// # Errors
    /// The same submission, validation and device errors as [`Self::submit`].
    pub fn submit_ref(&mut self, buffers: &[CommandBuffer]) -> Result<SubmissionIndex, RhiError> {
        self.alive()?;
        self.submit_buffers(buffers)
    }

    fn submit_buffers(&mut self, buffers: &[CommandBuffer]) -> Result<SubmissionIndex, RhiError> {
        self.sweep_frames()?;
        let alone = self.belt.alone();
        if let Some(uploads) = self.belt.take_pending() {
            let refused = if alone && !buffers.is_empty() {
                Refused::Crowded
            } else {
                match self.submit_with(Some(&uploads), buffers) {
                    Ok(index) => return Ok(index),
                    Err(refused) => refused,
                }
            };
            match refused {
                Refused::Commands(err) => {
                    self.belt.restore_pending(uploads, alone);
                    return Err(err);
                }
                Refused::Backend(err) if !buffers.is_empty() => {
                    self.belt.restore_pending(uploads, true);
                    return Err(err);
                }
                Refused::Backend(err) | Refused::Uploads(err) => {
                    return Err(self.discard_uploads(&uploads, err));
                }
                Refused::Crowded => {
                    if let Err(
                        Refused::Commands(err) | Refused::Uploads(err) | Refused::Backend(err),
                    ) = self.submit_with(Some(&uploads), &[])
                    {
                        return Err(self.discard_uploads(&uploads, err));
                    }
                }
            }
        }
        self.submit_with(None, buffers)
            .map_err(|refused| match refused {
                Refused::Commands(err) | Refused::Uploads(err) | Refused::Backend(err) => err,
                Refused::Crowded => RhiError::backend("a submission without uploads is crowded"),
            })
    }

    /// Lets go of uploads that failed on their own; they would refuse every later submission.
    #[cold]
    fn discard_uploads(&mut self, uploads: &CommandBuffer, reason: RhiError) -> RhiError {
        let bytes = self.belt.pending();
        self.belt.discard_pending();
        if self.backend.is_lost() {
            return reason;
        }
        RhiError::UploadsDiscarded {
            uploads: uploads.commands.len(),
            bytes,
            reason: Box::new(reason),
        }
    }

    /// Submits `uploads` (first) and `buffers`.
    fn submit_with(
        &mut self,
        uploads: Option<&CommandBuffer>,
        buffers: &[CommandBuffer],
    ) -> Result<SubmissionIndex, Refused> {
        let index = self.timeline.next_submission().map_err(Refused::Commands)?;
        // Pass timing (DECISIONS.md #47) reads the clock only when enabled.
        let started = self.timing.as_mut().map(crate::timing::Timing::start);
        if let Err(err) = self.submit_timed(uploads, buffers, index, started) {
            let slot = match (started, self.timing.as_mut()) {
                (Some(started), Some(timing)) => timing.abandon(started),
                _ => None,
            };
            if let Some(slot) = slot {
                self.backend.reset_timestamps(slot);
            }
            return Err(err);
        }
        self.submitted(index);
        Ok(SubmissionIndex(index))
    }

    fn submit_timed(
        &mut self,
        uploads: Option<&CommandBuffer>,
        buffers: &[CommandBuffer],
        index: u64,
        started: Option<crate::timing::Started>,
    ) -> Result<(), Refused> {
        let frame = self.open_frame();
        let ctx = Ctx {
            limits: &self.limits,
            buffers: &self.buffers,
            textures: &self.textures,
            views: &self.views,
            bind_group_layouts: &self.bind_group_layouts,
            bind_groups: &self.bind_groups,
            pipeline_layouts: &self.pipeline_layouts,
            render_pipelines: &self.render_pipelines,
            compute_pipelines: &self.compute_pipelines,
        };
        let mut batches = smallvec::SmallVec::<[Batch; 1]>::new();
        batches
            .try_reserve_exact(buffers.len().saturating_add(usize::from(uploads.is_some())))
            .map_err(|_| {
                let bytes = buffers.len() as u64;
                Refused::Commands(RhiError::out_of_memory(bytes))
            })?;
        // No belt state changes until the queue has accepted the entire batch.
        if let Some(uploads) = uploads {
            batches.push(ctx.batch(uploads).map_err(Refused::Uploads)?);
        }
        for buffer in buffers {
            batches.push(ctx.batch(buffer).map_err(Refused::Commands)?);
        }
        // Every provider counts alike, so the native scratch of DECISIONS.md #53 is never
        // the first to refuse a stream.
        let indirect = batches
            .iter()
            .fold(0usize, |sum, batch| sum.saturating_add(batch.indirect));
        if indirect > MAX_INDIRECT_DISPATCHES {
            return Err(Refused::Commands(RhiError::InvalidCommand {
                label: None,
                command: "dispatch_workgroups_indirect",
                reason: format!(
                    "{indirect} indirect dispatches in one submission, at most {MAX_INDIRECT_DISPATCHES}"
                ),
            }));
        }
        let draws = batches.iter().fold(0usize, |sum, batch| {
            sum.saturating_add(batch.indirect_draws)
        });
        if draws > MAX_INDIRECT_DRAWS {
            return Err(Refused::Commands(RhiError::InvalidCommand {
                label: None,
                command: "draw_indirect",
                reason: format!(
                    "{draws} indirect draws in one submission, at most {MAX_INDIRECT_DRAWS}"
                ),
            }));
        }
        let mut probe = match (started, self.timing.as_ref()) {
            (Some(started), Some(timing)) => {
                let first = usize::from(uploads.is_some());
                Some((
                    started,
                    std::time::Instant::now(),
                    timing.probe(&started, first),
                ))
            }
            _ => None,
        };
        // The timestamps around a timed pass are commands too.
        let timed = probe.as_ref().map_or(0, |(_, _, probe)| {
            let passes = batches
                .iter()
                .skip(probe.first)
                .fold(0usize, |sum, batch| sum.saturating_add(batch.timeable));
            probe.commands(passes)
        });
        check_size(&batches, uploads.is_some(), timed)?;
        self.backend
            .execute(&batches, index, probe.as_mut().map(|(_, _, probe)| probe))
            .map_err(Refused::Backend)?;
        if let (Some((started, validated, probe)), Some(timing)) = (probe, self.timing.as_mut()) {
            let executed = std::time::Instant::now();
            let first = usize::from(uploads.is_some());
            timing.finish(
                started, validated, executed, &probe, &batches, first, index, frame,
            );
        }
        if uploads.is_some() {
            self.belt.submit_pending(index);
        }
        drop(batches);
        Ok(())
    }

    /// Settles the timeline after a blocking read: everything submitted has finished.
    fn settle(&mut self) -> Result<(), RhiError> {
        self.timeline.completed = self.backend.poll(Some(self.timeline.submitted))?;
        self.retire()
    }

    /// Writes `data` into a buffer with [`BufferUsages::COPY_DST`]; it takes effect before the
    /// commands of the next submission run. Offset and length are multiples of
    /// [`COPY_BUFFER_ALIGNMENT`].
    ///
    /// # Errors
    ///
    /// [`RhiError::InvalidCommand`] (`write_buffer`) for a missing usage, a misaligned or
    /// out-of-bounds range; the handle's errors; [`RhiError::DeviceLost`];
    /// [`RhiError::Backend`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let uniforms = device.create_buffer(&BufferDescriptor {
    ///     label: Some("camera"),
    ///     size: 64,
    ///     usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    /// })?;
    /// let view_projection = [0u8; 64];
    /// device.write_buffer(uniforms, 0, &view_projection)?;
    /// assert_eq!(device.read_buffer(uniforms, 0, 64)?, view_projection);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn write_buffer(
        &mut self,
        buffer: Buffer,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RhiError> {
        self.alive()?;
        let site = Site {
            label: None,
            command: "write_buffer",
        };
        let entry = self.buffers.get(buffer)?;
        let size = data.len() as u64;
        site.check(entry.info.usage.contains(BufferUsages::COPY_DST), || {
            "the buffer lacks COPY_DST usage".to_owned()
        })?;
        site.check(aligned(offset) && aligned(size), || {
            "the offset and length must be multiples of 4".to_owned()
        })?;
        site.check(within(offset, size, entry.info.size), || {
            "the range is out of bounds".to_owned()
        })?;
        if data.is_empty() {
            return Ok(());
        }
        let obj = entry.obj.clone();
        self.backend.write_buffer(&obj, offset, data)
    }

    /// Submits pending uploads, waits until every submission so far has finished and reads a
    /// range of a buffer with [`BufferUsages::MAP_READ`] or [`BufferUsages::COPY_SRC`]. Offset
    /// and size are multiples of [`COPY_BUFFER_ALIGNMENT`]. Blocks the calling thread; meant
    /// for tests, tools and loading — a frame reads back with [`Self::read_buffer_async`].
    ///
    /// # Errors
    ///
    /// [`RhiError::InvalidCommand`] (`read_buffer`) for a missing usage, a misaligned or
    /// out-of-bounds range; the handle's errors; [`RhiError::DeviceLost`];
    /// [`RhiError::Backend`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let buffer = device.create_buffer(&BufferDescriptor {
    ///     label: None,
    ///     size: 8,
    ///     usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    /// })?;
    /// device.write_buffer(buffer, 0, &[1, 2, 3, 4, 5, 6, 7, 8])?;
    /// assert_eq!(device.read_buffer(buffer, 4, 4)?, [5, 6, 7, 8]);
    /// // Without COPY_SRC or MAP_READ there is nothing to read from.
    /// let hidden = device.create_buffer(&BufferDescriptor { label: None, size: 8, usage: BufferUsages::VERTEX })?;
    /// assert!(matches!(device.read_buffer(hidden, 0, 8), Err(RhiError::InvalidCommand { .. })));
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn read_buffer(
        &mut self,
        buffer: Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, RhiError> {
        self.alive()?;
        self.flush_uploads()?;
        let site = Site {
            label: None,
            command: "read_buffer",
        };
        let entry = self.buffers.get(buffer)?;
        site.check(
            entry
                .info
                .usage
                .intersects(BufferUsages::MAP_READ | BufferUsages::COPY_SRC),
            || "the buffer has neither MAP_READ nor COPY_SRC usage".to_owned(),
        )?;
        site.check(aligned(offset) && aligned(size), || {
            "the offset and size must be multiples of 4".to_owned()
        })?;
        site.check(within(offset, size, entry.info.size), || {
            "the range is out of bounds".to_owned()
        })?;
        let obj = entry.obj.clone();
        let bytes = self.backend.read_buffer(&obj, offset, size)?;
        self.settle()?;
        Ok(bytes)
    }

    /// Submits pending uploads, waits until every submission so far has finished and reads a
    /// region of a texture with [`TextureUsages::COPY_SRC`], returning its texels row after row
    /// with no padding. Copies through a temporary buffer; blocks like [`Self::read_buffer`] —
    /// a frame reads back with [`Self::read_texture_async`].
    ///
    /// # Errors
    ///
    /// [`RhiError::InvalidCommand`] (`copy_texture_to_buffer` in `read_texture`) for a region
    /// the texture cannot be copied from; [`RhiError::LimitExceeded`] when the padded region
    /// is larger than [`Limits::max_buffer_size`](crate::Limits::max_buffer_size); otherwise as
    /// [`Self::read_buffer`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let size = Extent3d { width: 3, height: 2, depth_or_array_layers: 1 };
    /// let texture = device.create_texture(&TextureDescriptor {
    ///     size,
    ///     format: TextureFormat::R8Unorm,
    ///     usage: TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
    ///     ..TextureDescriptor::default()
    /// })?;
    /// device.upload_texture(TexelCopyTextureInfo::new(texture), &[1, 2, 3, 4, 5, 6], TexelCopyBufferLayout::default(), size)?;
    /// // Rows come back without the copy padding.
    /// assert_eq!(device.read_texture(TexelCopyTextureInfo::new(texture), size)?, [1, 2, 3, 4, 5, 6]);
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn read_texture(
        &mut self,
        src: TexelCopyTextureInfo,
        size: Extent3d,
    ) -> Result<Vec<u8>, RhiError> {
        let pending = self.read_texture_async(src, size)?;
        let bytes = self.wait_readback(pending)?;
        self.settle()?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::{Scope, Site, Use};
    use crate::handle::{Handle, RawHandle};
    use crate::{Buffer, RhiError, Texture};

    const SITE: Site<'static> = Site {
        label: Some("pass"),
        command: "draw",
    };

    fn raw(index: u32) -> RawHandle {
        RawHandle {
            device: 1,
            index,
            generation: 0,
        }
    }

    #[test]
    fn buffers_are_read_or_writable_storage_not_both() {
        let mut scope = Scope::default();
        let a = Buffer::from_raw(raw(0));
        let b = Buffer::from_raw(raw(1));
        assert_eq!(scope.buffer(SITE, a, Use::Read), Ok(()));
        assert_eq!(scope.buffer(SITE, a, Use::Read), Ok(()));
        assert_eq!(scope.buffer(SITE, b, Use::Storage), Ok(()));
        assert_eq!(scope.buffer(SITE, b, Use::Storage), Ok(()));
        assert!(matches!(
            scope.buffer(SITE, a, Use::Storage),
            Err(RhiError::InvalidCommand {
                command: "draw",
                ..
            })
        ));
    }

    #[test]
    fn texture_conflicts_need_overlapping_subresources() {
        let mut scope = Scope::default();
        let t = Texture::from_raw(raw(0));
        // Mip 0 as an attachment while mip 1 is sampled: a mip chain generation pattern.
        assert_eq!(scope.texture(SITE, t, 0..1, 0..1, Use::Attachment), Ok(()));
        assert_eq!(scope.texture(SITE, t, 1..2, 0..1, Use::Read), Ok(()));
        assert!(scope.texture(SITE, t, 0..2, 0..1, Use::Read).is_err());
        assert!(
            scope.texture(SITE, t, 0..1, 0..1, Use::Attachment).is_err(),
            "one subresource attached twice"
        );
    }
}
