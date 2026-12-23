//! The seam between the front end and the backends: an enum, not a trait object
//! (DECISIONS.md #10). Every operation matches both variants exhaustively.
//!
//! The front end has already validated every descriptor and every command when a call gets
//! here; commands arrive resolved to backend objects ([`Op`]).

#[cfg(all(test, feature = "native"))]
#[allow(clippy::arithmetic_side_effects)]
mod background;
#[cfg(feature = "wgpu")]
mod convert;
#[cfg(feature = "wgpu")]
mod gpu;
#[cfg(all(test, feature = "native"))]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::print_stdout,
    reason = "a test"
)]
mod guards;
#[cfg(all(test, feature = "native"))]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation
)]
mod mutants;
#[cfg(feature = "native")]
pub(crate) mod native;
#[cfg(feature = "native")]
mod native_render;
mod null;
mod texel;

use core::num::NonZeroU64;
use core::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

#[cfg(all(feature = "wgpu", test))]
pub(crate) use gpu::FailMap;
#[cfg(feature = "wgpu")]
pub(crate) use gpu::{GpuDevice, GpuSurface, map_backend};
pub(crate) use null::NullDevice;

#[cfg(feature = "wgpu")]
use gpu::{GpuBinding, GpuContext};

use crate::binding::BindGroupLayoutEntry;
use crate::pipeline::{ComputeKey, RenderKey};
use crate::{
    Backend, BufferInfo, Color, Extent3d, IndexFormat, Operations, Origin3d, RhiError, SamplerInfo,
    ShaderSource, TexelCopyBufferLayout, TextureInfo, TextureViewInfo,
};
#[cfg(feature = "native")]
use crate::{BufferUsages, ShaderStages};

/// A device of one of the backends.
#[derive(Debug)]
pub(crate) enum DeviceBackend {
    #[cfg(feature = "native")]
    Native(native::NativeDevice),
    #[cfg(feature = "wgpu")]
    Wgpu(GpuDevice),
    Null(NullDevice),
}

/// A backend object of a resource. A table entry always holds the variant of its device's
/// backend, because handles cannot cross devices. Cloning a wgpu object clones a reference.
/// A null buffer or texture carries the id of its memory in the null device.
#[derive(Debug, Clone)]
pub(crate) enum Obj<W, N = ()> {
    #[cfg(feature = "native")]
    Native(u64),
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    Wgpu(W),
    Null(N),
}

/// The id of a null buffer's or texture's memory.
pub(crate) type NullId = u64;

// Keep the same typed dispatch seam without linking wgpu in headless builds.
macro_rules! object {
    ($alias:ident, $raw:ident $(, $null:ty)?) => {
        #[cfg(feature = "wgpu")]
        pub(crate) type $alias = Obj<wgpu::$raw $(, $null)?>;
        #[cfg(not(feature = "wgpu"))]
        pub(crate) type $alias = Obj<core::convert::Infallible $(, $null)?>;
    };
}

object!(BufferObj, Buffer, NullId);
object!(TextureObj, Texture, NullId);
object!(TextureViewObj, TextureView);
object!(SamplerObj, Sampler);
object!(BindGroupLayoutObj, BindGroupLayout);
object!(BindGroupObj, BindGroup);
object!(PipelineLayoutObj, PipelineLayout);

/// A backend pipeline. Cloning it clones a reference on every backend, because the pipeline
/// cache and compilations share it with the handle.
#[derive(Debug, Clone)]
pub(crate) enum PipelineObj<W> {
    #[cfg(feature = "native")]
    Native(native::NativePipeline),
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
    Wgpu(W),
    Null,
}

impl<W> PipelineObj<W> {
    /// Whether something else than this reference keeps a native pipeline. The other backends
    /// have no limit to make room for.
    pub(crate) fn shared(&self) -> bool {
        match self {
            #[cfg(feature = "native")]
            Self::Native(pipeline) => pipeline.shared(),
            Self::Wgpu(_) | Self::Null => true,
        }
    }

    #[cfg(feature = "wgpu")]
    fn wgpu(&self) -> Result<&W, RhiError> {
        match self {
            Self::Wgpu(pipeline) => Ok(pipeline),
            _ => Err(wrong_backend()),
        }
    }

    #[cfg(feature = "native")]
    fn native(&self) -> Result<u64, RhiError> {
        match self {
            Self::Native(pipeline) => Ok(pipeline.id),
            _ => Err(wrong_backend()),
        }
    }
}

#[cfg(feature = "wgpu")]
pub(crate) type RenderPipelineObj = PipelineObj<wgpu::RenderPipeline>;
#[cfg(feature = "wgpu")]
pub(crate) type ComputePipelineObj = PipelineObj<wgpu::ComputePipeline>;
#[cfg(not(feature = "wgpu"))]
pub(crate) type RenderPipelineObj = PipelineObj<core::convert::Infallible>;
#[cfg(not(feature = "wgpu"))]
pub(crate) type ComputePipelineObj = PipelineObj<core::convert::Infallible>;

/// A shader module as its backend keeps it.
#[derive(Debug, Clone)]
pub(crate) enum ShaderModuleObj {
    #[cfg(feature = "native")]
    Native(NativeShader),
    #[cfg(feature = "wgpu")]
    Wgpu(wgpu::ShaderModule),
    Null,
}

/// What the native leaf takes: a reviewed binary, or a module its admission wrote.
#[cfg(feature = "native")]
#[derive(Debug, Clone)]
pub(crate) enum NativeShader {
    Trusted(pragma_rhi_vk::TrustedModule),
    Admitted(pragma_rhi_vk::AdmittedModule),
}

#[cfg(feature = "native")]
fn native_shader(
    source: ShaderSource<'_>,
    module: Option<&naga::Module>,
    guard: pragma_rhi_vk::ImageLoadGuard,
) -> Result<NativeShader, RhiError> {
    let ShaderSource::SpirV(words) = source else {
        return Err(RhiError::UntrustedShader);
    };
    if let Some(trusted) = pragma_rhi_vk::TrustedModule::find(words) {
        return Ok(NativeShader::Trusted(trusted));
    }
    // Only a registry binary has no naga module.
    let module = module.ok_or(RhiError::UntrustedShader)?;
    pragma_rhi_vk::AdmittedModule::with_guard(module, guard)
        .map(NativeShader::Admitted)
        .map_err(|refused| crate::screen::rejected(refused.rule, refused.message))
}

/// How a buffer is mapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapMode {
    Read,
    Write,
}

/// Where an asynchronous buffer mapping stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapState {
    Pending,
    Ready,
    Failed,
}

/// The state of one buffer mapping, shared with wgpu's map callback.
#[derive(Debug, Clone, Default)]
pub(crate) struct MapFlag(Arc<AtomicU8>);

impl MapFlag {
    const PENDING: u8 = 0;
    const READY: u8 = 1;
    const FAILED: u8 = 2;

    pub(crate) fn resolve(&self, ok: bool) {
        let state = if ok { Self::READY } else { Self::FAILED };
        self.0.store(state, Ordering::Release);
    }

    pub(crate) fn reset(&self) {
        self.0.store(Self::PENDING, Ordering::Release);
    }

    pub(crate) fn state(&self) -> MapState {
        match self.0.load(Ordering::Acquire) {
            Self::READY => MapState::Ready,
            Self::FAILED => MapState::Failed,
            _ => MapState::Pending,
        }
    }
}

fn wrong_backend() -> RhiError {
    RhiError::backend("a resource of another backend reached this device")
}

/// The wgpu object of a resource of a wgpu device.
#[cfg(feature = "wgpu")]
fn wgpu_of<W, N>(obj: &Obj<W, N>) -> Result<&W, RhiError> {
    match obj {
        Obj::Wgpu(object) => Ok(object),
        _ => Err(wrong_backend()),
    }
}

/// The memory id of a buffer or texture of a null device.
fn null_of<W>(obj: &Obj<W, NullId>) -> Result<NullId, RhiError> {
    match obj {
        Obj::Null(id) => Ok(*id),
        _ => Err(wrong_backend()),
    }
}

/// A resource bound to a bind group entry, already validated against its layout entry.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) enum BoundObj<'a> {
    Buffer {
        obj: &'a BufferObj,
        offset: u64,
        size: NonZeroU64,
    },
    Sampler(&'a SamplerObj),
    TextureView(&'a TextureViewObj),
}

// ---------------------------------------------------------------------------------------------
// Resolved commands

/// A texture region of a copy: one mip level from `origin`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TexRegion<'a> {
    pub(crate) obj: &'a TextureObj,
    pub(crate) info: &'a TextureInfo,
    pub(crate) mip: u32,
    pub(crate) origin: Origin3d,
}

/// A buffer side of a texture copy: the layout as recorded (for wgpu) and with every default
/// resolved (for the null backend).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BufRegion<'a> {
    pub(crate) obj: &'a BufferObj,
    pub(crate) layout: TexelCopyBufferLayout,
    pub(crate) bytes_per_row: u64,
    pub(crate) rows_per_image: u64,
}

/// One mip level of one layer of a texture, through a view: what an attachment covers.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) struct Subresource<'a> {
    pub(crate) view: &'a TextureViewObj,
    pub(crate) texture: &'a TextureObj,
    pub(crate) info: &'a TextureInfo,
    pub(crate) mip: u32,
    pub(crate) layer: u32,
}

pub(crate) struct ColorOp<'a> {
    pub(crate) target: Subresource<'a>,
    pub(crate) resolve: Option<Subresource<'a>>,
    pub(crate) ops: Operations<Color>,
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) struct DepthOp<'a> {
    pub(crate) target: Subresource<'a>,
    pub(crate) depth: Option<Operations<f32>>,
    pub(crate) stencil: Option<Operations<u32>>,
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) enum RenderOp<'a> {
    SetPipeline(&'a RenderPipelineObj),
    SetBindGroup(u32, &'a BindGroupObj, &'a [u32]),
    /// Slot, buffer, offset, size.
    SetVertexBuffer(u32, &'a BufferObj, u64, u64),
    /// Buffer, format, offset, size.
    SetIndexBuffer(&'a BufferObj, IndexFormat, u64, u64),
    /// x, y, width, height, min depth, max depth.
    SetViewport([f32; 6]),
    /// x, y, width, height.
    SetScissorRect([u32; 4]),
    Draw(Range<u32>, Range<u32>),
    DrawIndexed(Range<u32>, i32, Range<u32>),
    StencilReference(u32),
    BlendConstant(Color),
    /// Buffer, offset of four `u32` words.
    DrawIndirect(&'a BufferObj, u64),
    /// Buffer, offset of five words.
    DrawIndexedIndirect(&'a BufferObj, u64),
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) enum ComputeOp<'a> {
    SetPipeline(&'a ComputePipelineObj),
    SetBindGroup(u32, &'a BindGroupObj, &'a [u32]),
    Dispatch([u32; 3]),
    /// Buffer, offset of three `u32` workgroup counts.
    DispatchIndirect(&'a BufferObj, u64),
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) struct RenderPassOp<'a> {
    pub(crate) label: Option<&'a str>,
    pub(crate) colors: smallvec::SmallVec<[Option<ColorOp<'a>>; 1]>,
    pub(crate) depth: Option<DepthOp<'a>>,
    pub(crate) ops: Vec<RenderOp<'a>>,
    /// How many of `ops` are indirect draws.
    pub(crate) indirect: usize,
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) struct ComputePassOp<'a> {
    pub(crate) label: Option<&'a str>,
    pub(crate) ops: Vec<ComputeOp<'a>>,
    /// How many of `ops` are indirect dispatches.
    pub(crate) indirect: usize,
}

/// A validated command, resolved to backend objects.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) enum Op<'a> {
    CopyBufferToBuffer {
        src: &'a BufferObj,
        src_offset: u64,
        dst: &'a BufferObj,
        dst_offset: u64,
        size: u64,
    },
    ClearBuffer {
        obj: &'a BufferObj,
        offset: u64,
        size: u64,
    },
    CopyBufferToTexture {
        src: BufRegion<'a>,
        dst: TexRegion<'a>,
        size: Extent3d,
    },
    CopyTextureToBuffer {
        src: TexRegion<'a>,
        dst: BufRegion<'a>,
        size: Extent3d,
    },
    CopyTextureToTexture {
        src: TexRegion<'a>,
        dst: TexRegion<'a>,
        size: Extent3d,
    },
    /// The batch's render pass at this index in [`Batch::passes`]. Render passes keep
    /// their inline attachment out of `Op`, so a copy stays small (DECISIONS.md #52).
    RenderPass(u32),
    ComputePass(ComputePassOp<'a>),
}

// A render pass inside `Op` made every copy move several times its size (DECISIONS.md #52).
const _: () = assert!(core::mem::size_of::<Op<'static>>() <= 128);

/// One validated command buffer.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) struct Batch<'a> {
    pub(crate) label: Option<&'a str>,
    pub(crate) ops: smallvec::SmallVec<[Op<'a>; 1]>,
    /// The render passes `Op::RenderPass` indexes; one is stored inline.
    pub(crate) passes: smallvec::SmallVec<[RenderPassOp<'a>; 1]>,
    /// Indirect dispatches in its compute passes, counted while validating.
    pub(crate) indirect: usize,
    /// Indirect draws in its render passes.
    pub(crate) indirect_draws: usize,
}

impl<'a> Batch<'a> {
    /// The render pass an `Op::RenderPass` names.
    pub(crate) fn pass(&self, index: u32) -> Result<&RenderPassOp<'a>, RhiError> {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.passes.get(index))
            .ok_or_else(|| RhiError::backend("a render pass index outside its batch"))
    }
}

// ---------------------------------------------------------------------------------------------
// Pipeline jobs

/// A pipeline compilation detached from the device: `Send + 'static`, so it can run on a
/// blocking-pool thread or inline.
#[allow(
    clippy::large_enum_variant,
    reason = "one job per compilation, moved once; whether it fires depends on the features"
)]
pub(crate) enum RenderJob {
    #[cfg(feature = "wgpu")]
    Wgpu {
        context: GpuContext,
        label: Option<String>,
        layout: wgpu::PipelineLayout,
        vertex: wgpu::ShaderModule,
        fragment: Option<wgpu::ShaderModule>,
        key: RenderKey,
    },
    /// A pipeline that has its place on the native device, and what is left to compile.
    #[cfg(feature = "native")]
    Native(native::NativeJob),
    Null,
}

impl RenderJob {
    pub(crate) fn run(self) -> Result<RenderPipelineObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu {
                context,
                label,
                layout,
                vertex,
                fragment,
                key,
            } => context
                .compile_render(label.as_deref(), &layout, &vertex, fragment.as_ref(), &key)
                .map(PipelineObj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(job) => job.run().map(PipelineObj::Native),
            Self::Null => Ok(PipelineObj::Null),
        }
    }
}

/// See [`RenderJob`].
pub(crate) enum ComputeJob {
    #[cfg(feature = "wgpu")]
    Wgpu {
        context: GpuContext,
        label: Option<String>,
        layout: wgpu::PipelineLayout,
        module: wgpu::ShaderModule,
        key: ComputeKey,
    },
    /// A pipeline that has its place on the native device, and what is left to compile.
    #[cfg(feature = "native")]
    Native(native::NativeJob),
    Null,
}

impl ComputeJob {
    pub(crate) fn run(self) -> Result<ComputePipelineObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu {
                context,
                label,
                layout,
                module,
                key,
            } => context
                .compile_compute(label.as_deref(), &layout, &module, &key)
                .map(PipelineObj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(job) => job.run().map(PipelineObj::Native),
            Self::Null => Ok(PipelineObj::Null),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Device operations

// Null validates the same inputs but ignores labels and GPU-only descriptors.
#[cfg_attr(not(feature = "wgpu"), allow(unused_variables))]
impl DeviceBackend {
    pub(crate) const fn backend(&self) -> Backend {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.backend(),
            #[cfg(feature = "native")]
            Self::Native(_) => Backend::Vulkan,
            Self::Null(_) => Backend::Null,
        }
    }

    pub(crate) fn is_lost(&self) -> bool {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.is_lost(),
            #[cfg(feature = "native")]
            Self::Native(d) => d.is_lost(),
            Self::Null(device) => device.is_lost(),
        }
    }

    pub(crate) fn lose(&mut self) {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.lose(),
            #[cfg(feature = "native")]
            Self::Native(d) => d.lose(),
            Self::Null(device) => device.lose(),
        }
    }

    /// Device memory in use, as far as the backend accounts it (only the null backend does).
    pub(crate) const fn allocated(&self) -> Option<u64> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => None,
            #[cfg(feature = "native")]
            Self::Native(_) => None,
            Self::Null(device) => Some(device.allocated()),
        }
    }

    pub(crate) fn create_buffer(
        &mut self,
        label: Option<&str>,
        info: &BufferInfo,
    ) -> Result<BufferObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.create_buffer(label, info).map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => d
                .allocate_buffer(info.size, {
                    let mut usage = pragma_rhi_vk::BufferUse::new(
                        info.usage.contains(BufferUsages::STORAGE),
                        info.usage.contains(BufferUsages::UNIFORM),
                        info.usage.contains(BufferUsages::INDIRECT),
                    );
                    usage.vertex = info.usage.contains(BufferUsages::VERTEX);
                    usage.index = info.usage.contains(BufferUsages::INDEX);
                    usage.mapped = info
                        .usage
                        .intersects(BufferUsages::MAP_READ | BufferUsages::MAP_WRITE);
                    // What `read_buffer` or a mapping may read on the host; upload memory
                    // keeps the default choice.
                    usage.host_read = info
                        .usage
                        .intersects(BufferUsages::MAP_READ | BufferUsages::COPY_SRC)
                        && !info.usage.contains(BufferUsages::MAP_WRITE);
                    usage
                })
                .map(Obj::Native)
                .map_err(native_error),
            Self::Null(device) => device.allocate(info.size).map(Obj::Null),
        }
    }

    pub(crate) fn destroy_buffer(&mut self, obj: BufferObj, info: &BufferInfo) {
        match (self, obj) {
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(_), Obj::Wgpu(buffer)) => buffer.destroy(),
            #[cfg(feature = "native")]
            (Self::Native(d), Obj::Native(id)) => d.release(id),
            (Self::Null(device), Obj::Null(id)) => device.release(id, info.size),
            #[cfg(any(feature = "wgpu", feature = "native"))]
            _ => {}
        }
    }

    pub(crate) fn create_texture(
        &mut self,
        label: Option<&str>,
        info: &TextureInfo,
        bytes: u64,
    ) -> Result<TextureObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.create_texture(label, info, bytes).map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => d
                .create_texture(&native::texture(info))
                .map(Obj::Native)
                .map_err(native_error),
            Self::Null(device) => device.allocate(bytes).map(Obj::Null),
        }
    }

    /// Releases a bind group's backend object (native groups outlive the call until their
    /// last submission completes; wgpu objects are reference counted).
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn destroy_bind_group(&mut self, obj: BindGroupObj) {
        #[cfg(feature = "native")]
        if let (Self::Native(d), Obj::Native(id)) = (self, obj) {
            d.release_group(id);
        }
    }

    pub(crate) fn destroy_texture(&mut self, obj: TextureObj, bytes: u64) {
        match (self, obj) {
            #[cfg(feature = "wgpu")]
            (Self::Wgpu(_), Obj::Wgpu(texture)) => texture.destroy(),
            #[cfg(feature = "native")]
            (Self::Native(d), Obj::Native(id)) => d.release_texture(id),
            (Self::Null(device), Obj::Null(id)) => device.release(id, bytes),
            #[cfg(any(feature = "wgpu", feature = "native"))]
            _ => {}
        }
    }

    /// Releases a view's backend object; a native view outlives its last submission.
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn destroy_texture_view(&mut self, obj: TextureViewObj) {
        #[cfg(feature = "native")]
        if let (Self::Native(d), Obj::Native(id)) = (self, obj) {
            d.release_texture_view(id);
        }
    }

    /// Releases a sampler's backend object, as [`Self::destroy_texture_view`].
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn destroy_sampler(&mut self, obj: SamplerObj) {
        #[cfg(feature = "native")]
        if let (Self::Native(d), Obj::Native(id)) = (self, obj) {
            d.release_sampler(id);
        }
    }

    pub(crate) fn create_texture_view(
        &mut self,
        label: Option<&str>,
        texture: &TextureObj,
        info: &TextureViewInfo,
    ) -> Result<TextureViewObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device
                .create_texture_view(label, wgpu_of(texture)?, info)
                .map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => d
                .create_texture_view(native_id(texture)?, &native::view(info))
                .map(Obj::Native)
                .map_err(native_error),
            Self::Null(_) => Ok(Obj::Null(())),
        }
    }

    pub(crate) fn create_sampler(
        &mut self,
        label: Option<&str>,
        info: &SamplerInfo,
    ) -> Result<SamplerObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.create_sampler(label, info).map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => d
                .create_sampler(&native::sampler(info))
                .map(Obj::Native)
                .map_err(native_error),
            Self::Null(_) => Ok(Obj::Null(())),
        }
    }

    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn create_shader_module(
        &mut self,
        label: Option<&str>,
        source: ShaderSource<'_>,
        parsed: &crate::shader::ParsedShader,
    ) -> Result<ShaderModuleObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => {
                if parsed.draw_parameters {
                    return Err(crate::screen::rejected(
                        "draw-parameters",
                        "the wgpu provider has no first vertex or instance in a shader; read \
                         SV_VulkanVertexID or SV_VulkanInstanceID",
                    ));
                }
                let module = parsed.module.as_ref().map_err(|why| RhiError::Shader {
                    message: format!("the wgpu provider cannot take this module: {why}"),
                    location: None,
                })?;
                device
                    .create_shader_module(label, module)
                    .map(ShaderModuleObj::Wgpu)
            }
            #[cfg(feature = "native")]
            Self::Native(d) => {
                native_shader(source, parsed.module.as_deref().ok(), d.image_load_guard())
                    .map(ShaderModuleObj::Native)
            }
            Self::Null(_) => Ok(ShaderModuleObj::Null),
        }
    }

    pub(crate) fn create_bind_group_layout(
        &mut self,
        label: Option<&str>,
        entries: &[BindGroupLayoutEntry],
    ) -> Result<BindGroupLayoutObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device
                .create_bind_group_layout(label, entries)
                .map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                let mut bindings = smallvec::SmallVec::<[pragma_rhi_vk::LayoutBinding; 8]>::new();
                for entry in entries {
                    let (kind, dynamic) = native::binding(entry.ty)?;
                    let stages = pragma_rhi_vk::Stages::new(
                        entry.visibility.contains(ShaderStages::COMPUTE),
                        entry.visibility.contains(ShaderStages::VERTEX),
                        entry.visibility.contains(ShaderStages::FRAGMENT),
                    );
                    bindings.try_reserve(1).map_err(|_| RhiError::OutOfMemory {
                        bytes: u64::try_from(core::mem::size_of::<pragma_rhi_vk::LayoutBinding>())
                            .unwrap_or(u64::MAX),
                    })?;
                    bindings.push(match kind {
                        pragma_rhi_vk::BindingKind::Buffer(buffer) => {
                            pragma_rhi_vk::LayoutBinding::new(
                                entry.binding,
                                buffer,
                                dynamic,
                                stages,
                            )
                        }
                        other => {
                            pragma_rhi_vk::LayoutBinding::resource(entry.binding, other, stages)
                        }
                    });
                }
                d.create_set_layout(&bindings)
                    .map(Obj::Native)
                    .map_err(native_error)
            }
            Self::Null(_) => Ok(Obj::Null(())),
        }
    }

    pub(crate) fn create_bind_group(
        &mut self,
        label: Option<&str>,
        layout: &BindGroupLayoutObj,
        entries: &[(u32, BoundObj<'_>)],
    ) -> Result<BindGroupObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => {
                let entries = entries
                    .iter()
                    .map(|(binding, bound)| {
                        let resource = match *bound {
                            BoundObj::Buffer { obj, offset, size } => GpuBinding::Buffer {
                                buffer: wgpu_of(obj)?,
                                offset,
                                size,
                            },
                            BoundObj::Sampler(obj) => GpuBinding::Sampler(wgpu_of(obj)?),
                            BoundObj::TextureView(obj) => GpuBinding::TextureView(wgpu_of(obj)?),
                        };
                        Ok((*binding, resource))
                    })
                    .collect::<Result<Vec<_>, RhiError>>()?;
                device
                    .create_bind_group(label, wgpu_of(layout)?, &entries)
                    .map(Obj::Wgpu)
            }
            #[cfg(feature = "native")]
            Self::Native(d) => {
                let mut list = smallvec::SmallVec::<[pragma_rhi_vk::GroupEntry; 8]>::new();
                for (binding, bound) in entries {
                    list.try_reserve(1).map_err(|_| RhiError::OutOfMemory {
                        bytes: u64::try_from(core::mem::size_of::<pragma_rhi_vk::GroupEntry>())
                            .unwrap_or(u64::MAX),
                    })?;
                    list.push(match *bound {
                        BoundObj::Buffer { obj, offset, size } => pragma_rhi_vk::GroupEntry::new(
                            *binding,
                            native_id(obj)?,
                            offset,
                            size.get(),
                        ),
                        BoundObj::Sampler(obj) => {
                            pragma_rhi_vk::GroupEntry::sampler(*binding, native_id(obj)?)
                        }
                        BoundObj::TextureView(obj) => {
                            pragma_rhi_vk::GroupEntry::view(*binding, native_id(obj)?)
                        }
                    });
                }
                d.create_bind_group(native_id(layout)?, &list)
                    .map(Obj::Native)
                    .map_err(native_error)
            }
            Self::Null(_) => Ok(Obj::Null(())),
        }
    }

    pub(crate) fn create_pipeline_layout(
        &mut self,
        label: Option<&str>,
        groups: &[&BindGroupLayoutObj],
    ) -> Result<PipelineLayoutObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => {
                let groups = groups
                    .iter()
                    .map(|group| wgpu_of(group))
                    .collect::<Result<Vec<_>, RhiError>>()?;
                device.create_pipeline_layout(label, &groups).map(Obj::Wgpu)
            }
            #[cfg(feature = "native")]
            Self::Native(d) => {
                let ids = groups
                    .iter()
                    .map(|group| native_id(group))
                    .collect::<Result<smallvec::SmallVec<[u64; 4]>, RhiError>>()?;
                d.create_pipeline_layout(&ids)
                    .map(Obj::Native)
                    .map_err(native_error)
            }
            Self::Null(_) => Ok(Obj::Null(())),
        }
    }

    /// Releases a bind group layout's backend object. A native one outlives the call until the
    /// bind groups and pipeline layouts made from it are gone.
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn destroy_bind_group_layout(&mut self, obj: BindGroupLayoutObj) {
        #[cfg(feature = "native")]
        if let (Self::Native(d), Obj::Native(id)) = (self, obj) {
            d.release_set_layout(id);
        }
    }

    /// Releases a pipeline layout's backend object. A native one outlives the call until the
    /// pipelines made from it are gone.
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn destroy_pipeline_layout(&mut self, obj: PipelineLayoutObj) {
        #[cfg(feature = "native")]
        if let (Self::Native(d), Obj::Native(id)) = (self, obj) {
            d.release_pipeline_layout(id);
        }
    }

    /// Releases the pipelines whose last reference has been dropped. A native one outlives the
    /// call until its last submission completes; wgpu frees its own.
    pub(crate) fn collect_pipelines(&mut self) {
        #[cfg(feature = "native")]
        if let Self::Native(d) = self {
            d.collect();
        }
    }

    /// Makes a compiled pipeline usable: the native device learns from its jobs only when it
    /// is asked to.
    #[cfg_attr(not(feature = "native"), allow(unused_variables))]
    pub(crate) fn finish_pipeline<W>(&mut self, pipeline: &PipelineObj<W>) -> Result<(), RhiError> {
        #[cfg(feature = "native")]
        if let (Self::Native(d), PipelineObj::Native(pipeline)) = (self, pipeline) {
            return d.finish_pipeline(pipeline.id).map_err(native_error);
        }
        Ok(())
    }

    pub(crate) fn render_job(
        &mut self,
        label: Option<&str>,
        layout: &PipelineLayoutObj,
        vertex: &ShaderModuleObj,
        fragment: Option<&ShaderModuleObj>,
        key: &RenderKey,
    ) -> Result<RenderJob, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => Ok(RenderJob::Wgpu {
                context: device.context().clone(),
                label: label.map(str::to_owned),
                layout: wgpu_of(layout)?.clone(),
                vertex: wgpu_shader(vertex)?.clone(),
                fragment: fragment.map(wgpu_shader).transpose()?.cloned(),
                key: key.clone(),
            }),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                use pragma_rhi_vk::ModuleStage::{Fragment, Vertex};
                let vertex = native_render::stage(vertex, Vertex, &key.vertex)?;
                let fragment = match (fragment, &key.fragment) {
                    (Some(module), Some(key)) => {
                        Some(native_render::stage(module, Fragment, &key.stage)?)
                    }
                    _ => None,
                };
                d.collect();
                native_render::pipeline(d, native_id(layout)?, vertex, fragment, key)
                    .map(|begun| RenderJob::Native(d.job(begun)))
            }
            Self::Null(_) => Ok(RenderJob::Null),
        }
    }

    pub(crate) fn compute_job(
        &mut self,
        label: Option<&str>,
        layout: &PipelineLayoutObj,
        module: &ShaderModuleObj,
        key: &ComputeKey,
    ) -> Result<ComputeJob, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => Ok(ComputeJob::Wgpu {
                context: device.context().clone(),
                label: label.map(str::to_owned),
                layout: wgpu_of(layout)?.clone(),
                module: wgpu_shader(module)?.clone(),
                key: key.clone(),
            }),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                let module =
                    native_render::stage(module, pragma_rhi_vk::ModuleStage::Compute, &key.stage)?;
                d.collect();
                d.begin_compute_pipeline(native_id(layout)?, module)
                    .map(|begun| ComputeJob::Native(d.job(begun)))
                    .map_err(native_error)
            }
            Self::Null(_) => Ok(ComputeJob::Null),
        }
    }

    // -- queue ----------------------------------------------------------------------------

    /// Runs validated command buffers, in order, as our submission `index`.
    /// With a probe, also measures the backend's recording and queue submission and writes
    /// pass timestamps into the probe's slot.
    pub(crate) fn execute(
        &mut self,
        batches: &[Batch<'_>],
        index: u64,
        probe: Option<&mut crate::timing::Probe>,
    ) -> Result<(), RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.execute(batches, index, probe),
            #[cfg(feature = "native")]
            Self::Native(d) => native_execute(d, batches, index, probe),
            Self::Null(device) => device.execute(batches, index),
        }
    }

    /// The last submission the GPU has finished; with `wait`, blocks until submission `wait`
    /// is finished first.
    pub(crate) fn poll(&mut self, wait: Option<u64>) -> Result<u64, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.poll(wait),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                d.collect();
                d.poll(wait).map_err(native_error)
            }
            Self::Null(device) => device.poll(wait),
        }
    }

    /// Blocks until every mapping requested so far has resolved.
    pub(crate) fn wait_for_maps(&self) -> Result<(), RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.wait_for_maps(),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                if d.is_lost() {
                    Err(RhiError::DeviceLost)
                } else {
                    Ok(())
                }
            }
            Self::Null(device) => device.alive(),
        }
    }

    /// Releases a swapchain texture's object: the surface owns a GPU's swapchain images, the
    /// null backend allocated the memory at acquisition.
    pub(crate) fn release_surface_texture(&mut self, obj: TextureObj, bytes: u64) {
        match (self, obj) {
            (Self::Null(device), Obj::Null(id)) => device.release(id, bytes),
            #[cfg(any(feature = "wgpu", feature = "native"))]
            _ => {}
        }
    }

    // -- mapped buffers -------------------------------------------------------------------

    /// A buffer created mapped for writing (`MAP_WRITE | COPY_SRC` staging).
    pub(crate) fn create_mapped_buffer(
        &mut self,
        label: Option<&str>,
        info: &BufferInfo,
    ) -> Result<BufferObj, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.create_mapped_buffer(label, info).map(Obj::Wgpu),
            #[cfg(feature = "native")]
            Self::Native(d) => d.allocate(info.size).map(Obj::Native).map_err(native_error),
            Self::Null(device) => device.allocate(info.size).map(Obj::Null),
        }
    }

    pub(crate) fn write_mapped(
        &mut self,
        obj: &BufferObj,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => GpuDevice::write_mapped(wgpu_of(obj)?, offset, data),
            #[cfg(feature = "native")]
            Self::Native(d) => d.write(native_id(obj)?, offset, data).map_err(native_error),
            Self::Null(device) => device.write(null_of(obj)?, offset, data),
        }
    }

    pub(crate) fn read_mapped(
        &mut self,
        obj: &BufferObj,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(_) => GpuDevice::read_mapped(wgpu_of(obj)?, offset, size),
            #[cfg(feature = "native")]
            Self::Native(d) => d.read(native_id(obj)?, offset, size).map_err(native_error),
            Self::Null(device) => device.read(null_of(obj)?, offset, size),
        }
    }

    pub(crate) fn unmap(&mut self, obj: &BufferObj) {
        #[cfg(feature = "wgpu")]
        if let (Self::Wgpu(_), Obj::Wgpu(buffer)) = (self, obj) {
            buffer.unmap();
        }
    }

    /// Requests a mapping; `flag` resolves in a later poll (at once on the null backend).
    pub(crate) fn map_async(
        &mut self,
        obj: &BufferObj,
        mode: MapMode,
        offset: u64,
        size: u64,
        flag: &MapFlag,
    ) -> Result<(), RhiError> {
        flag.reset();
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.map_async(wgpu_of(obj)?, mode, offset, size, flag),
            #[cfg(feature = "native")]
            Self::Native(_) => {
                native_id(obj)?;
                flag.resolve(true);
                Ok(())
            }
            Self::Null(device) => {
                device.alive()?;
                flag.resolve(true);
                Ok(())
            }
        }
    }

    /// Writes `data` into a buffer before the commands of the next submission run.
    pub(crate) fn write_buffer(
        &mut self,
        obj: &BufferObj,
        offset: u64,
        data: &[u8],
    ) -> Result<(), RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.write_buffer(wgpu_of(obj)?, offset, data),
            #[cfg(feature = "native")]
            Self::Native(d) => d.write(native_id(obj)?, offset, data).map_err(native_error),
            Self::Null(device) => device.write(null_of(obj)?, offset, data),
        }
    }

    /// Waits for every submission so far and reads a validated range of a buffer.
    pub(crate) fn read_buffer(
        &mut self,
        obj: &BufferObj,
        info: &BufferInfo,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.read_buffer(wgpu_of(obj)?, info, offset, size),
            #[cfg(feature = "native")]
            Self::Native(d) => d.read(native_id(obj)?, offset, size).map_err(native_error),
            Self::Null(device) => device.read(null_of(obj)?, offset, size),
        }
    }
}
#[cfg_attr(
    not(any(feature = "wgpu", feature = "native")),
    expect(unused_variables, reason = "the null backend has no timestamp slots")
)]
impl DeviceBackend {
    /// Whether the backend can time passes once the device has the feature (DECISIONS.md #47).
    pub(crate) fn timestamp_support(&self) -> crate::TimestampSupport {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.timestamp_support(),
            #[cfg(feature = "native")]
            Self::Native(d) => match d.timestamp_period_ns() {
                Some(period_ns) => crate::TimestampSupport::Measured { period_ns },
                None => crate::TimestampSupport::Unsupported,
            },
            _ => crate::TimestampSupport::Unsupported,
        }
    }

    /// Creates the query sets and readback buffers of `slots` timed submissions.
    pub(crate) fn enable_timestamps(
        &mut self,
        max_passes: u32,
        slots: u32,
    ) -> Result<(), RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.enable_timestamps(max_passes, slots),
            #[cfg(feature = "native")]
            Self::Native(d) => d
                .enable_timestamps(slots, max_passes.saturating_mul(2))
                .map_err(native_error),
            _ => Err(RhiError::backend("this backend has no timestamps")),
        }
    }

    /// Returns a timestamp slot to idle after a failed submission.
    pub(crate) fn reset_timestamps(&mut self, slot: usize) {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.reset_timestamps(slot),
            #[cfg(feature = "native")]
            Self::Native(d) => d.forget_timestamps(u32::try_from(slot).unwrap_or(u32::MAX)),
            Self::Null(_) => {}
        }
    }

    /// Fills the times of a finished timed submission; `Ok(false)` while its readback is
    /// still mapping.
    pub(crate) fn read_timestamps(
        &mut self,
        slot: usize,
        passes: &mut [crate::PassTiming],
    ) -> Result<bool, RhiError> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.read_timestamps(slot, passes),
            #[cfg(feature = "native")]
            Self::Native(d) => native_render::read_timestamps(d, slot, passes),
            _ => Err(RhiError::backend("this backend has no timestamps")),
        }
    }

    /// The device memory allocator's report, where the backend keeps one.
    pub(crate) fn memory_report(&self) -> Option<crate::MemoryReport> {
        match self {
            #[cfg(feature = "wgpu")]
            Self::Wgpu(device) => device.memory_report(),
            #[cfg(feature = "native")]
            Self::Native(d) => {
                let (bytes, count) = d.memory_use();
                Some(crate::MemoryReport {
                    allocated: bytes,
                    reserved: bytes,
                    allocations: count,
                    blocks: count,
                })
            }
            Self::Null(_) => None,
        }
    }

    pub(crate) fn native(&self) -> bool {
        #[cfg(feature = "native")]
        if matches!(self, Self::Native(_)) {
            return true;
        }
        false
    }
}
#[cfg(feature = "native")]
pub(crate) fn native_error(e: pragma_rhi_vk::Error) -> RhiError {
    use pragma_rhi_vk::Error;
    match e {
        Error::Lost | Error::Flush(_) => RhiError::DeviceLost,
        Error::QueueWait(code) => RhiError::NativeQueueWait(code),
        Error::Memory(bytes) => RhiError::OutOfMemory { bytes },
        Error::Limit {
            limit,
            requested,
            max,
        } => RhiError::limit(limit, requested, max),
        Error::Surface(fault) => native::surface_error(fault),
        other => RhiError::backend(other.to_string()),
    }
}
#[cfg(feature = "wgpu")]
fn wgpu_shader(obj: &ShaderModuleObj) -> Result<&wgpu::ShaderModule, RhiError> {
    if let ShaderModuleObj::Wgpu(module) = obj {
        Ok(module)
    } else {
        Err(wrong_backend())
    }
}
#[cfg(feature = "native")]
fn native_id<W, N>(obj: &Obj<W, N>) -> Result<u64, RhiError> {
    if let Obj::Native(id) = obj {
        Ok(*id)
    } else {
        Err(wrong_backend())
    }
}
#[cfg(feature = "native")]
fn native_execute(
    d: &mut pragma_rhi_vk::Device,
    batches: &[Batch<'_>],
    index: u64,
    mut probe: Option<&mut crate::timing::Probe>,
) -> Result<(), RhiError> {
    let start = probe.is_some().then(std::time::Instant::now);
    let mut timer = probe.as_ref().and_then(|p| {
        let slot = u32::try_from(p.slot?).ok()?;
        d.forget_timestamps(slot);
        Some(native_render::PassTimer::new(slot, p.first, p.max))
    });
    // The device owns the stream's storage, so a steady-state submission allocates nothing.
    d.record_reset();
    let result = native_record(d, batches, timer.as_mut());
    let translated = start.map(|start| start.elapsed());
    if let (Some(probe), Some(timer)) = (probe.as_mut(), timer) {
        probe.timed = timer.timed();
    }
    match result {
        Ok(()) => {
            d.submit_recorded(index).map_err(native_error)?;
            if let Some((probe, translated)) = probe.zip(translated) {
                let times = d.submit_times();
                probe.record = Some(translated.saturating_add(times.record));
                probe.queue = Some(times.queue);
            }
            Ok(())
        }
        Err(e) => {
            d.record_reset();
            Err(e)
        }
    }
}

/// A texture copy's extent, or nothing when it moves nothing.
#[cfg(feature = "native")]
fn copy_size(size: crate::Extent3d) -> Option<[u32; 3]> {
    let size = [size.width, size.height, size.depth_or_array_layers];
    (!size.contains(&0)).then_some(size)
}

#[cfg(feature = "native")]
fn buffer_layout(region: &BufRegion<'_>) -> pragma_rhi_vk::BufferLayout {
    pragma_rhi_vk::BufferLayout::new(
        region.layout.offset,
        region.bytes_per_row,
        region.rows_per_image,
    )
}

#[cfg(feature = "native")]
fn texture_point(region: &TexRegion<'_>) -> Result<pragma_rhi_vk::TexturePoint, RhiError> {
    Ok(pragma_rhi_vk::TexturePoint::new(
        native_id(region.obj)?,
        region.mip,
        [region.origin.x, region.origin.y, region.origin.z],
    ))
}

/// Resolves the validated batches into the device's recorded stream.
#[cfg(feature = "native")]
fn native_record(
    d: &mut pragma_rhi_vk::Device,
    batches: &[Batch<'_>],
    mut timer: Option<&mut native_render::PassTimer>,
) -> Result<(), RhiError> {
    use pragma_rhi_vk::Command;
    let put = |d: &mut pragma_rhi_vk::Device, command| d.record(command);
    for (position, batch, op) in batches
        .iter()
        .enumerate()
        .flat_map(|(position, b)| b.ops.iter().map(move |op| (position, b, op)))
    {
        let timed = match (&mut timer, op) {
            (Some(timer), Op::ComputePass(_) | Op::RenderPass(_)) => timer.begin(d, position)?,
            _ => None,
        };
        match op {
            Op::CopyBufferToBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                if *size != 0 {
                    put(
                        d,
                        Command::Copy(
                            native_id(src)?,
                            *src_offset,
                            native_id(dst)?,
                            *dst_offset,
                            *size,
                        ),
                    )
                    .map_err(native_error)?;
                }
            }
            Op::ClearBuffer { obj, offset, size } => {
                if *size != 0 {
                    put(d, Command::Clear(native_id(obj)?, *offset, *size))
                        .map_err(native_error)?;
                }
            }
            Op::ComputePass(pass) => {
                for op in &pass.ops {
                    match op {
                        ComputeOp::SetPipeline(pipeline) => {
                            put(d, Command::Pipeline(pipeline.native()?))
                        }
                        ComputeOp::SetBindGroup(index, group, offsets) => {
                            d.record_group(*index, native_id(group)?, offsets)
                        }
                        ComputeOp::Dispatch(counts) => put(d, Command::Dispatch(*counts)),
                        ComputeOp::DispatchIndirect(buffer, offset) => {
                            put(d, Command::DispatchIndirect(native_id(buffer)?, *offset))
                        }
                    }
                    .map_err(native_error)?;
                }
            }
            Op::CopyBufferToTexture { src, dst, size } => {
                if let Some(size) = copy_size(*size) {
                    put(
                        d,
                        Command::ToTexture {
                            src: native_id(src.obj)?,
                            layout: buffer_layout(src),
                            dst: texture_point(dst)?,
                            size,
                        },
                    )
                    .map_err(native_error)?;
                }
            }
            Op::CopyTextureToBuffer { src, dst, size } => {
                if let Some(size) = copy_size(*size) {
                    put(
                        d,
                        Command::FromTexture {
                            src: texture_point(src)?,
                            dst: native_id(dst.obj)?,
                            layout: buffer_layout(dst),
                            size,
                        },
                    )
                    .map_err(native_error)?;
                }
            }
            Op::CopyTextureToTexture { src, dst, size } => {
                if let Some(size) = copy_size(*size) {
                    put(
                        d,
                        Command::CopyTexture {
                            src: texture_point(src)?,
                            dst: texture_point(dst)?,
                            size,
                        },
                    )
                    .map_err(native_error)?;
                }
            }
            Op::RenderPass(at) => native_render::record(d, batch.pass(*at)?)?,
        }
        if let Some(end) = timed {
            put(d, end).map_err(native_error)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A render pass inside `Op` grew every copy (DECISIONS.md #52); the const assertion
    /// keeps the bound, this test reports the sizes.
    #[test]
    fn ops_stay_small_and_render_passes_live_beside_them() {
        let op = core::mem::size_of::<Op<'static>>();
        let pass = core::mem::size_of::<RenderPassOp<'static>>();
        let batch = core::mem::size_of::<Batch<'static>>();
        eprintln!("Op {op} B, RenderPassOp {pass} B, Batch {batch} B");
        assert!(op < pass);
    }
}
