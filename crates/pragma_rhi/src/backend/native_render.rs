//! Render pipelines and passes translated to the native leaf (DECISIONS.md #60).
use pragma_rhi_vk::{self as vk, Command, Device};

use super::{
    NativeShader, RenderOp, RenderPassOp, ShaderModuleObj, Subresource, native_error, native_id,
    wrong_backend,
};
use crate::pipeline::{RenderKey, StageKey};
use crate::{
    BlendComponent, BlendFactor, BlendOperation, Color, CompareFunction, Face, FrontFace,
    IndexFormat, LoadOp, Operations, PrimitiveTopology, RhiError, StencilFaceState,
    StencilOperation, StoreOp, VertexFormat, VertexStepMode,
};

/// The entry point `key` names in a native shader module object.
pub(super) fn stage(
    obj: &ShaderModuleObj,
    stage: vk::ModuleStage,
    key: &StageKey,
) -> Result<vk::StageModule, RhiError> {
    match obj {
        ShaderModuleObj::Native(NativeShader::Trusted(module)) => Ok((*module).into()),
        // The descriptor's validation found the entry point in the same module.
        ShaderModuleObj::Native(NativeShader::Admitted(module)) => module
            .entry(stage, &key.entry_point)
            .ok_or_else(wrong_backend),
        _ => Err(wrong_backend()),
    }
}

const fn vertex_format(format: VertexFormat) -> vk::VertexFormat {
    macro_rules! same {
        ($($name:ident),*) => {
            match format {
                $(VertexFormat::$name => vk::VertexFormat::$name,)*
            }
        };
    }
    same!(
        Uint8x2, Uint8x4, Sint8x2, Sint8x4, Unorm8x2, Unorm8x4, Snorm8x2, Snorm8x4, Uint16x2,
        Uint16x4, Sint16x2, Sint16x4, Unorm16x2, Unorm16x4, Snorm16x2, Snorm16x4, Float16x2,
        Float16x4, Float32, Float32x2, Float32x3, Float32x4, Uint32, Uint32x2, Uint32x3, Uint32x4,
        Sint32, Sint32x2, Sint32x3, Sint32x4
    )
}

const fn compare(compare: CompareFunction) -> vk::Compare {
    match compare {
        CompareFunction::Never => vk::Compare::Never,
        CompareFunction::Less => vk::Compare::Less,
        CompareFunction::Equal => vk::Compare::Equal,
        CompareFunction::LessEqual => vk::Compare::LessEqual,
        CompareFunction::Greater => vk::Compare::Greater,
        CompareFunction::NotEqual => vk::Compare::NotEqual,
        CompareFunction::GreaterEqual => vk::Compare::GreaterEqual,
        CompareFunction::Always => vk::Compare::Always,
    }
}

const fn stencil_op(op: StencilOperation) -> vk::StencilOp {
    match op {
        StencilOperation::Keep => vk::StencilOp::Keep,
        StencilOperation::Zero => vk::StencilOp::Zero,
        StencilOperation::Replace => vk::StencilOp::Replace,
        StencilOperation::Invert => vk::StencilOp::Invert,
        StencilOperation::IncrementClamp => vk::StencilOp::IncrementClamp,
        StencilOperation::DecrementClamp => vk::StencilOp::DecrementClamp,
        StencilOperation::IncrementWrap => vk::StencilOp::IncrementWrap,
        StencilOperation::DecrementWrap => vk::StencilOp::DecrementWrap,
    }
}

const fn face(face: StencilFaceState) -> vk::StencilFaceSpec {
    vk::StencilFaceSpec {
        compare: compare(face.compare),
        fail: stencil_op(face.fail_op),
        depth_fail: stencil_op(face.depth_fail_op),
        pass: stencil_op(face.pass_op),
    }
}

const fn factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::Zero,
        BlendFactor::One => vk::BlendFactor::One,
        BlendFactor::Src => vk::BlendFactor::Src,
        BlendFactor::OneMinusSrc => vk::BlendFactor::OneMinusSrc,
        BlendFactor::SrcAlpha => vk::BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::OneMinusSrcAlpha,
        BlendFactor::Dst => vk::BlendFactor::Dst,
        BlendFactor::OneMinusDst => vk::BlendFactor::OneMinusDst,
        BlendFactor::DstAlpha => vk::BlendFactor::DstAlpha,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::OneMinusDstAlpha,
        BlendFactor::SrcAlphaSaturated => vk::BlendFactor::SrcAlphaSaturated,
        BlendFactor::Constant => vk::BlendFactor::Constant,
        BlendFactor::OneMinusConstant => vk::BlendFactor::OneMinusConstant,
    }
}

const fn component(component: BlendComponent) -> vk::BlendComponentSpec {
    vk::BlendComponentSpec {
        src: factor(component.src_factor),
        dst: factor(component.dst_factor),
        op: match component.operation {
            BlendOperation::Add => vk::BlendOp::Add,
            BlendOperation::Subtract => vk::BlendOp::Subtract,
            BlendOperation::ReverseSubtract => vk::BlendOp::ReverseSubtract,
            BlendOperation::Min => vk::BlendOp::Min,
            BlendOperation::Max => vk::BlendOp::Max,
        },
    }
}

/// Begins the pipeline of a validated key: all but the compilation.
pub(super) fn pipeline(
    d: &mut vk::Device,
    layout: u64,
    vertex: vk::StageModule,
    fragment: Option<vk::StageModule>,
    key: &RenderKey,
) -> Result<(u64, Option<vk::PipelineJob>), RhiError> {
    let small = |value: u64| {
        u32::try_from(value).map_err(|_| RhiError::NativeUnsupported("vertex layout over 4 GiB"))
    };
    let attributes = key
        .buffers
        .iter()
        .map(|buffer| {
            buffer
                .attributes
                .iter()
                .map(|a| {
                    Ok(vk::VertexAttributeSpec::new(
                        a.shader_location,
                        vertex_format(a.format),
                        small(a.offset)?,
                    ))
                })
                .collect::<Result<Vec<_>, RhiError>>()
        })
        .collect::<Result<Vec<_>, RhiError>>()?;
    let buffers = key
        .buffers
        .iter()
        .zip(&attributes)
        .map(|(buffer, attributes)| {
            Ok(vk::VertexBufferSpec::new(
                small(buffer.array_stride)?,
                buffer.step_mode == VertexStepMode::Instance,
                attributes,
            ))
        })
        .collect::<Result<Vec<_>, RhiError>>()?;
    let targets: Vec<_> = key
        .fragment
        .iter()
        .flat_map(|f| &f.targets)
        .map(|target| {
            target.map(|target| {
                let mut spec = vk::ColorTargetSpec::new(super::native::format(target.format));
                spec.blend = target
                    .blend
                    .map(|blend| (component(blend.color), component(blend.alpha)));
                spec.write_mask = target.write_mask.bits();
                spec
            })
        })
        .collect();
    let mut spec = vk::RenderPipelineSpec::new(layout, vertex);
    spec.fragment = fragment;
    spec.buffers = &buffers;
    spec.targets = &targets;
    let primitive = key.primitive;
    spec.topology = match primitive.topology {
        PrimitiveTopology::TriangleList => vk::Topology::TriangleList,
        PrimitiveTopology::TriangleStrip => vk::Topology::TriangleStrip,
        PrimitiveTopology::LineList => vk::Topology::LineList,
        PrimitiveTopology::LineStrip => vk::Topology::LineStrip,
        PrimitiveTopology::PointList => {
            return Err(RhiError::NativeUnsupported("point list topology"));
        }
    };
    spec.strip_wide = primitive
        .strip_index_format
        .map(|format| format == IndexFormat::Uint32);
    spec.clockwise = primitive.front_face == FrontFace::Cw;
    spec.cull_front = primitive.cull_mode.map(|culled| culled == Face::Front);
    spec.depth = key.depth_stencil.map(|state| {
        let mut depth = vk::DepthStateSpec::new(super::native::format(state.format));
        depth.write = state.depth_write_enabled;
        depth.compare = compare(state.depth_compare);
        depth.front = face(state.stencil.front);
        depth.back = face(state.stencil.back);
        depth.read_mask = state.stencil.read_mask;
        depth.write_mask = state.stencil.write_mask;
        depth.bias_constant = state.bias_constant;
        depth.bias_slope = state.bias_slope_scale;
        depth.bias_clamp = state.bias_clamp;
        depth
    });
    spec.samples = key.multisample.count;
    spec.sample_mask = u32::try_from(key.multisample.mask & u64::from(u32::MAX)).unwrap_or(0);
    spec.depth_clamp = key.options.depth_clamp;
    spec.alpha_to_coverage = key.multisample.alpha_to_coverage_enabled;
    d.begin_render_pipeline(&spec).map_err(native_error)
}

const fn aspect<V: Copy>(ops: Operations<V>) -> vk::AspectOps<V> {
    vk::AspectOps {
        clear: match ops.load {
            LoadOp::Clear(value) => Some(value),
            LoadOp::Load => None,
        },
        store: matches!(ops.store, StoreOp::Store),
    }
}

fn view(target: &Subresource<'_>) -> Result<u64, RhiError> {
    native_id(target.view)
}

const fn rgba(color: Color) -> [f64; 4] {
    [color.r, color.g, color.b, color.a]
}

/// Appends a validated pass to the device's recorded stream.
pub(super) fn record(d: &mut vk::Device, pass: &RenderPassOp<'_>) -> Result<(), RhiError> {
    let mut spec = vk::PassSpec::default();
    if pass.colors.len() > spec.colors.len() {
        return Err(RhiError::NativeUnsupported("over 8 color attachments"));
    }
    for (slot, color) in spec.colors.iter_mut().zip(&pass.colors) {
        let Some(color) = color else {
            continue;
        };
        let mut attachment = vk::ColorAttachmentSpec::new(view(&color.target)?);
        attachment.resolve = color.resolve.as_ref().map(view).transpose()?;
        let ops = aspect(color.ops);
        attachment.clear = ops.clear.map(rgba);
        attachment.store = ops.store;
        *slot = Some(attachment);
    }
    if let Some(depth) = &pass.depth {
        let mut attachment = vk::DepthAttachmentSpec::new(view(&depth.target)?);
        attachment.depth = depth.depth.map(aspect);
        attachment.stencil = depth.stencil.map(aspect);
        spec.depth = Some(attachment);
    }
    d.record_pass(&spec).map_err(native_error)?;
    for op in &pass.ops {
        use vk::Command;
        let command = match op {
            RenderOp::SetBindGroup(index, group, offsets) => {
                d.record_group(*index, native_id(group)?, offsets)
                    .map_err(native_error)?;
                continue;
            }
            RenderOp::SetPipeline(pipeline) => Command::RenderPipeline(pipeline.native()?),
            RenderOp::SetVertexBuffer(slot, buffer, offset, size) => Command::VertexBuffer {
                slot: *slot,
                buffer: native_id(buffer)?,
                offset: *offset,
                size: *size,
            },
            RenderOp::SetIndexBuffer(buffer, format, offset, size) => Command::IndexBuffer {
                buffer: native_id(buffer)?,
                offset: *offset,
                size: *size,
                wide: *format == IndexFormat::Uint32,
            },
            RenderOp::SetViewport(values) => Command::Viewport(*values),
            RenderOp::SetScissorRect(rect) => Command::Scissor(*rect),
            RenderOp::StencilReference(value) => Command::StencilReference(*value),
            RenderOp::BlendConstant(color) => {
                Command::BlendConstant(rgba(*color).map(|v| v as f32))
            }
            RenderOp::Draw(vertices, instances) => Command::Draw {
                vertices: vertices.end.saturating_sub(vertices.start),
                instances: instances.end.saturating_sub(instances.start),
                first_vertex: vertices.start,
                first_instance: instances.start,
            },
            RenderOp::DrawIndexed(indices, base_vertex, instances) => Command::DrawIndexed {
                indices: indices.end.saturating_sub(indices.start),
                instances: instances.end.saturating_sub(instances.start),
                first_index: indices.start,
                base_vertex: *base_vertex,
                first_instance: instances.start,
            },
            RenderOp::DrawIndirect(buffer, offset) => {
                Command::DrawIndirect(native_id(buffer)?, *offset)
            }
            RenderOp::DrawIndexedIndirect(buffer, offset) => {
                Command::DrawIndexedIndirect(native_id(buffer)?, *offset)
            }
        };
        d.record(command).map_err(native_error)?;
    }
    d.record(vk::Command::EndPass).map_err(native_error)
}

/// Places a pair of timestamps around the whole submission, uploads included, and one around
/// each pass of the caller's buffers, while queries last. The first pair is the submission's.
pub(super) struct PassTimer {
    slot: u32,
    /// The position of the caller's first buffer; uploads before it are never timed.
    first: usize,
    next: u32,
    max: u32,
}

impl PassTimer {
    pub(super) const fn new(slot: u32, first: usize, max: u32) -> Self {
        Self {
            slot,
            first,
            next: 0,
            max,
        }
    }

    /// Times everything that is recorded for this submission.
    pub(super) const fn around(&self, d: &mut Device) {
        d.time_stream(self.slot, 0);
    }

    /// The passes timed so far.
    pub(super) const fn timed(&self) -> u32 {
        self.next
    }

    /// Records the first timestamp of a pass of buffer `position` and returns the command
    /// that records the second after it.
    pub(super) fn begin(
        &mut self,
        d: &mut Device,
        position: usize,
    ) -> Result<Option<Command>, RhiError> {
        if position < self.first || self.next >= self.max {
            return Ok(None);
        }
        let query = self.next.saturating_mul(2).saturating_add(2);
        let slot = self.slot;
        d.record(Command::Timestamp { slot, query })
            .map_err(native_error)?;
        self.next = self.next.saturating_add(1);
        Ok(Some(Command::Timestamp {
            slot,
            query: query.saturating_add(1),
        }))
    }
}

/// Fills the times of a finished submission's passes and returns that of all of it; `None`
/// while it runs.
pub(super) fn read_timestamps(
    d: &mut Device,
    slot: usize,
    passes: &mut [crate::PassTiming],
) -> Result<Option<crate::PassTime>, RhiError> {
    let slot = u32::try_from(slot).map_err(|_| RhiError::backend("unknown timestamp slot"))?;
    let period_ns = d
        .timestamp_period_ns()
        .ok_or_else(|| RhiError::backend("the device has no timestamp queries"))?;
    let mut ticks = [0u64; pragma_rhi_vk::MAX_TIMESTAMP_QUERIES as usize];
    let Some(count) = d.read_timestamps(slot, &mut ticks).map_err(native_error)? else {
        return Ok(None);
    };
    let (pairs, _) = ticks.as_chunks::<2>();
    let mut times = pairs
        .iter()
        .take(count / 2)
        .map(|[begin, end]| crate::timing::pass_time(*begin, *end, period_ns));
    let whole = times.next().unwrap_or(crate::PassTime::Missed);
    for (pass, time) in passes.iter_mut().zip(times) {
        pass.time = time;
    }
    d.forget_timestamps(slot);
    Ok(Some(whole))
}
