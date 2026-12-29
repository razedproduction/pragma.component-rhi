//! Render passes, graphics pipelines of registry stages and draw recording for the command
//! translator (DECISIONS.md #60). The stream is validated as a whole, pass by pass in
//! `Device::plan_pass`, before anything is recorded; cached render passes and framebuffers
//! live until teardown, eviction or the release of a view they use.
use super::dispatch::{Bound, BoundSets, Command, Table};
use super::jobs::{self, Build, Made, PipelineJob};
use super::lifetime::{Kind, Life};
use super::texture::{self, Compare, Recorder, TexelFormat, ViewKind};
use super::{Device, Error, IdMap, KeyMap, NEXT, next_id};
use crate::admit::StageModule;
use crate::registry::{Access, ModuleStage, Scalar};
use ash::vk;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// Most color attachments of one pass.
pub const MAX_COLOR: usize = 8;
/// Most indirect draws in one submission.
pub const MAX_INDIRECT_DRAWS: usize = 256;
/// Most vertex buffer slots of a pipeline.
pub(super) const MAX_SLOTS: usize = 16;
/// Most attributes of a pipeline.
pub(super) const MAX_ATTRIBUTES: usize = 32;
/// Largest stride of a vertex buffer, and the room of attributes that do not advance.
pub(super) const MAX_STRIDE: u32 = 2048;
/// Most cached render passes, and most cached framebuffers.
const MAX_CACHED: usize = 256;
/// Words of one private indirect-draw slot, as `drawclamp` reads it.
const SLOT_WORDS: u64 = 16;
const SLOT_BYTES: u64 = SLOT_WORDS * 4;
const CLAMP_BYTES: u64 = MAX_INDIRECT_DRAWS as u64 * SLOT_BYTES;

macro_rules! vertex_formats {
    ($($name:ident = $vk:ident, $size:literal, $scalar:ident;)*) => {
        /// A vertex attribute format, mirroring the facade's.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        #[allow(missing_docs)]
        pub enum VertexFormat {
            $($name,)*
        }

        impl VertexFormat {
            /// Bytes of one attribute.
            pub const fn size(self) -> u32 {
                match self {
                    $(Self::$name => $size,)*
                }
            }

            const fn vk(self) -> vk::Format {
                match self {
                    $(Self::$name => vk::Format::$vk,)*
                }
            }

            const fn scalar(self) -> Scalar {
                match self {
                    $(Self::$name => Scalar::$scalar,)*
                }
            }
        }
    };
}

vertex_formats! {
    Uint8x2 = R8G8_UINT, 2, Uint;
    Uint8x4 = R8G8B8A8_UINT, 4, Uint;
    Sint8x2 = R8G8_SINT, 2, Sint;
    Sint8x4 = R8G8B8A8_SINT, 4, Sint;
    Unorm8x2 = R8G8_UNORM, 2, Float;
    Unorm8x4 = R8G8B8A8_UNORM, 4, Float;
    Snorm8x2 = R8G8_SNORM, 2, Float;
    Snorm8x4 = R8G8B8A8_SNORM, 4, Float;
    Uint16x2 = R16G16_UINT, 4, Uint;
    Uint16x4 = R16G16B16A16_UINT, 8, Uint;
    Sint16x2 = R16G16_SINT, 4, Sint;
    Sint16x4 = R16G16B16A16_SINT, 8, Sint;
    Unorm16x2 = R16G16_UNORM, 4, Float;
    Unorm16x4 = R16G16B16A16_UNORM, 8, Float;
    Snorm16x2 = R16G16_SNORM, 4, Float;
    Snorm16x4 = R16G16B16A16_SNORM, 8, Float;
    Float16x2 = R16G16_SFLOAT, 4, Float;
    Float16x4 = R16G16B16A16_SFLOAT, 8, Float;
    Float32 = R32_SFLOAT, 4, Float;
    Float32x2 = R32G32_SFLOAT, 8, Float;
    Float32x3 = R32G32B32_SFLOAT, 12, Float;
    Float32x4 = R32G32B32A32_SFLOAT, 16, Float;
    Uint32 = R32_UINT, 4, Uint;
    Uint32x2 = R32G32_UINT, 8, Uint;
    Uint32x3 = R32G32B32_UINT, 12, Uint;
    Uint32x4 = R32G32B32A32_UINT, 16, Uint;
    Sint32 = R32_SINT, 4, Sint;
    Sint32x2 = R32G32_SINT, 8, Sint;
    Sint32x3 = R32G32B32_SINT, 12, Sint;
    Sint32x4 = R32G32B32A32_SINT, 16, Sint;
}

macro_rules! mapped {
    ($(#[$doc:meta])* $name:ident => $vk:ty { $($variant:ident = $value:ident,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[allow(missing_docs)]
        pub enum $name {
            #[default]
            $($variant,)*
        }

        impl $name {
            const fn vk(self) -> $vk {
                match self {
                    $(Self::$variant => <$vk>::$value,)*
                }
            }
        }
    };
}

mapped!(
    /// How vertices form primitives. Points are not offered: a point needs a size the
    /// reviewed stages do not write.
    Topology => vk::PrimitiveTopology {
        TriangleList = TRIANGLE_LIST,
        TriangleStrip = TRIANGLE_STRIP,
        LineList = LINE_LIST,
        LineStrip = LINE_STRIP,
    }
);
const fn compare_op(compare: Compare) -> vk::CompareOp {
    match compare {
        Compare::Never => vk::CompareOp::NEVER,
        Compare::Less => vk::CompareOp::LESS,
        Compare::Equal => vk::CompareOp::EQUAL,
        Compare::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        Compare::Greater => vk::CompareOp::GREATER,
        Compare::NotEqual => vk::CompareOp::NOT_EQUAL,
        Compare::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        Compare::Always => vk::CompareOp::ALWAYS,
    }
}

mapped!(
    /// What a stencil test does to the stored value.
    StencilOp => vk::StencilOp {
        Keep = KEEP,
        Zero = ZERO,
        Replace = REPLACE,
        Invert = INVERT,
        IncrementClamp = INCREMENT_AND_CLAMP,
        DecrementClamp = DECREMENT_AND_CLAMP,
        IncrementWrap = INCREMENT_AND_WRAP,
        DecrementWrap = DECREMENT_AND_WRAP,
    }
);
mapped!(
    /// A blend factor.
    BlendFactor => vk::BlendFactor {
        Zero = ZERO,
        One = ONE,
        Src = SRC_COLOR,
        OneMinusSrc = ONE_MINUS_SRC_COLOR,
        SrcAlpha = SRC_ALPHA,
        OneMinusSrcAlpha = ONE_MINUS_SRC_ALPHA,
        Dst = DST_COLOR,
        OneMinusDst = ONE_MINUS_DST_COLOR,
        DstAlpha = DST_ALPHA,
        OneMinusDstAlpha = ONE_MINUS_DST_ALPHA,
        SrcAlphaSaturated = SRC_ALPHA_SATURATE,
        Constant = CONSTANT_COLOR,
        OneMinusConstant = ONE_MINUS_CONSTANT_COLOR,
    }
);
mapped!(
    /// How source and destination terms combine.
    BlendOp => vk::BlendOp {
        Add = ADD,
        Subtract = SUBTRACT,
        ReverseSubtract = REVERSE_SUBTRACT,
        Min = MIN,
        Max = MAX,
    }
);

/// The blend of the color or the alpha component.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub struct BlendComponentSpec {
    pub src: BlendFactor,
    pub dst: BlendFactor,
    pub op: BlendOp,
}

/// One color target of a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ColorTargetSpec {
    /// The attachment's format.
    pub format: TexelFormat,
    /// Color and alpha blending, or none.
    pub blend: Option<(BlendComponentSpec, BlendComponentSpec)>,
    /// Channels written: red 1, green 2, blue 4, alpha 8.
    pub write_mask: u8,
}

impl ColorTargetSpec {
    /// An opaque target that writes every channel.
    pub const fn new(format: TexelFormat) -> Self {
        Self {
            format,
            blend: None,
            write_mask: 15,
        }
    }
}

/// The stencil operations of one face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub struct StencilFaceSpec {
    pub compare: Compare,
    pub fail: StencilOp,
    pub depth_fail: StencilOp,
    pub pass: StencilOp,
}

impl Default for StencilFaceSpec {
    /// Passes always and keeps the value: no stencil test.
    fn default() -> Self {
        Self {
            compare: Compare::Always,
            fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Keep,
        }
    }
}

/// The depth and stencil state of a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct DepthStateSpec {
    /// The attachment's format.
    pub format: TexelFormat,
    /// Whether passing fragments write depth.
    pub write: bool,
    /// The depth test.
    pub compare: Compare,
    /// Front faces.
    pub front: StencilFaceSpec,
    /// Back faces.
    pub back: StencilFaceSpec,
    /// Stencil bits read.
    pub read_mask: u32,
    /// Stencil bits written.
    pub write_mask: u32,
    /// Constant depth bias in units of the format.
    pub bias_constant: i32,
    /// Slope-scaled depth bias, as `f32` bits.
    pub bias_slope: u32,
    /// Depth bias clamp, as `f32` bits.
    pub bias_clamp: u32,
}

impl DepthStateSpec {
    /// No depth test, no writes, no stencil, no bias.
    pub fn new(format: TexelFormat) -> Self {
        Self {
            format,
            write: false,
            compare: Compare::Always,
            front: StencilFaceSpec::default(),
            back: StencilFaceSpec::default(),
            read_mask: u32::MAX,
            write_mask: u32::MAX,
            bias_constant: 0,
            bias_slope: 0,
            bias_clamp: 0,
        }
    }
    fn uses_stencil(&self) -> bool {
        let idle = StencilFaceSpec::default();
        self.front != idle || self.back != idle
    }
    fn writes_stencil(&self) -> bool {
        let keeps = |f: StencilFaceSpec| {
            [f.fail, f.depth_fail, f.pass]
                .iter()
                .all(|op| *op == StencilOp::Keep)
        };
        self.write_mask != 0 && !(keeps(self.front) && keeps(self.back))
    }
}

/// One vertex attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct VertexAttributeSpec {
    /// The shader location.
    pub location: u32,
    /// Its format.
    pub format: VertexFormat,
    /// Bytes from the start of the element.
    pub offset: u32,
}

impl VertexAttributeSpec {
    /// An attribute.
    pub const fn new(location: u32, format: VertexFormat, offset: u32) -> Self {
        Self {
            location,
            format,
            offset,
        }
    }
}

/// One vertex buffer slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct VertexBufferSpec<'a> {
    /// Bytes between elements.
    pub stride: u32,
    /// Whether an element serves one instance instead of one vertex.
    pub instance: bool,
    /// The attributes of one element.
    pub attributes: &'a [VertexAttributeSpec],
}

impl<'a> VertexBufferSpec<'a> {
    /// A slot.
    pub const fn new(stride: u32, instance: bool, attributes: &'a [VertexAttributeSpec]) -> Self {
        Self {
            stride,
            instance,
            attributes,
        }
    }
}

/// A graphics pipeline of registry or admitted stages.
/// ```
/// use pragma_rhi_vk::{RenderPipelineSpec, TrustedModule};
/// let vertex = TrustedModule::named("particleVS").ok_or("missing")?;
/// let spec = RenderPipelineSpec::new(1, vertex);
/// assert_eq!(spec.samples, 1);
/// # Ok::<(), &str>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RenderPipelineSpec<'a> {
    /// The pipeline layout's id.
    pub layout: u64,
    /// The vertex stage.
    pub vertex: StageModule,
    /// The fragment stage, if color or per-fragment work is needed.
    pub fragment: Option<StageModule>,
    /// Vertex buffer slots.
    pub buffers: &'a [VertexBufferSpec<'a>],
    /// Primitive topology.
    pub topology: Topology,
    /// For strips: `Some(true)` restarts at 32-bit, `Some(false)` at 16-bit indices.
    pub strip_wide: Option<bool>,
    /// Whether clockwise triangles face front.
    pub clockwise: bool,
    /// Cull front (`Some(true)`) or back (`Some(false)`) faces.
    pub cull_front: Option<bool>,
    /// Color targets by location; `None` leaves a gap.
    pub targets: &'a [Option<ColorTargetSpec>],
    /// Depth and stencil state.
    pub depth: Option<DepthStateSpec>,
    /// 1 or 4.
    pub samples: u32,
    /// Samples that may be written.
    pub sample_mask: u32,
    /// Coverage from the first output's alpha.
    pub alpha_to_coverage: bool,
    /// Whether depth outside the viewport's range is clamped instead of clipped.
    pub depth_clamp: bool,
}

impl RenderPipelineSpec<'_> {
    /// A vertex-only pipeline with one sample and no attachments yet.
    pub fn new(layout: u64, vertex: impl Into<StageModule>) -> Self {
        Self {
            layout,
            vertex: vertex.into(),
            fragment: None,
            buffers: &[],
            topology: Topology::TriangleList,
            strip_wide: None,
            clockwise: false,
            cull_front: None,
            targets: &[],
            depth: None,
            samples: 1,
            sample_mask: u32::MAX,
            alpha_to_coverage: false,
            depth_clamp: false,
        }
    }
}

/// A color attachment of a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ColorAttachmentSpec {
    /// The view rendered to.
    pub view: u64,
    /// The single-sample view a multisampled attachment resolves into.
    pub resolve: Option<u64>,
    /// The clear color (linear for sRGB formats), or `None` to load.
    pub clear: Option<[f64; 4]>,
    /// Whether the contents are kept; discarded contents read as zero afterwards.
    pub store: bool,
}

impl ColorAttachmentSpec {
    /// Loads and stores `view`.
    pub const fn new(view: u64) -> Self {
        Self {
            view,
            resolve: None,
            clear: None,
            store: true,
        }
    }
}

/// The load and store of one depth or stencil aspect.
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(missing_docs)]
pub struct AspectOps<V> {
    pub clear: Option<V>,
    pub store: bool,
}

/// The depth and stencil attachment of a pass.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct DepthAttachmentSpec {
    /// The view rendered to.
    pub view: u64,
    /// Depth load and store; `None` leaves depth read-only.
    pub depth: Option<AspectOps<f32>>,
    /// Stencil load and store; `None` leaves stencil read-only.
    pub stencil: Option<AspectOps<u32>>,
}

impl DepthAttachmentSpec {
    /// A read-only attachment.
    pub const fn new(view: u64) -> Self {
        Self {
            view,
            depth: None,
            stencil: None,
        }
    }

    /// Whether the pass changes neither aspect. Its shaders may then read the texture.
    const fn read_only(&self) -> bool {
        self.depth.is_none() && self.stencil.is_none()
    }
}

/// The attachments of one render pass.
/// ```
/// use pragma_rhi_vk::{ColorAttachmentSpec, PassSpec};
/// let mut pass = PassSpec::default();
/// pass.colors[0] = Some(ColorAttachmentSpec::new(1));
/// assert!(pass.depth.is_none());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassSpec {
    /// Color attachments by location.
    pub colors: [Option<ColorAttachmentSpec>; MAX_COLOR],
    /// Depth and stencil.
    pub depth: Option<DepthAttachmentSpec>,
}

/// What a render pipeline's Vulkan object was built from.
#[derive(PartialEq, Eq, Hash)]
struct PipelineKey {
    layout: u64,
    vertex: StageModule,
    fragment: Option<StageModule>,
    buffers: Vec<(u32, bool, Vec<VertexAttributeSpec>)>,
    topology: Topology,
    strip_wide: Option<bool>,
    clockwise: bool,
    cull_front: Option<bool>,
    targets: Vec<Option<ColorTargetSpec>>,
    depth: Option<DepthStateSpec>,
    samples: u32,
    sample_mask: u32,
    alpha_to_coverage: bool,
    depth_clamp: bool,
}

/// The formats and sample count a pipeline and a pass must share.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Signature {
    colors: [Option<vk::Format>; MAX_COLOR],
    depth: Option<vk::Format>,
    samples: u32,
}

struct Pipeline {
    made: Made,
    /// Shared with the table that finds the pipeline.
    key: Arc<PipelineKey>,
    signature: Signature,
    life: Life,
}

/// A color attachment in a render pass object: format, clears, stores, resolves.
type ColorKey = (vk::Format, bool, bool, bool);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PassKey {
    colors: [Option<ColorKey>; MAX_COLOR],
    /// Format, then depth clears and stores, stencil clears and stores, read only.
    depth: Option<(vk::Format, [bool; 5])>,
    samples: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FrameKey {
    /// Color views, resolve views, then the depth view.
    views: [Option<u64>; MAX_COLOR * 2 + 1],
    pass: PassKey,
    extent: [u32; 2],
}

struct Cached<T> {
    raw: T,
    /// The last accepted submission that used it.
    last: u64,
    /// The stream being prepared that needs it.
    stamp: u64,
}

#[derive(Clone, Copy)]
struct IndirectDraw {
    buffer: u64,
    offset: u64,
    /// Vertex limit, index limit, instance limit, indexed.
    limits: [u32; 4],
}

struct PlannedPass {
    spec: PassSpec,
    pass: PassKey,
    frame: FrameKey,
    extent: [u32; 2],
    draws: Range<usize>,
}

/// What validation learned about the stream's passes; reused between streams.
#[derive(Default)]
pub(super) struct Plan {
    passes: Vec<PlannedPass>,
    draws: Vec<IndirectDraw>,
}

impl Plan {
    pub(super) fn draws(&self) -> usize {
        self.draws.len()
    }
    pub(super) fn clear(&mut self) {
        self.passes.clear();
        self.draws.clear();
    }
}

/// The private scratch that bounds indirect draw arguments.
#[derive(Clone, Copy)]
pub(super) struct DrawClamp {
    pub(super) args: u64,
    pub(super) group: u64,
    pub(super) pipeline: u64,
}

/// The device's render state. Nothing in it exists until the first render pipeline or pass.
#[derive(Default)]
pub(super) struct State {
    pipelines: IdMap<Pipeline>,
    pipeline_keys: HashMap<Arc<PipelineKey>, u64>,
    passes: KeyMap<PassKey, Cached<vk::RenderPass>>,
    frames: KeyMap<FrameKey, Cached<vk::Framebuffer>>,
    /// Pass descriptions of the recorded stream.
    pub(super) specs: Vec<PassSpec>,
    pub(super) plan: Plan,
    pub(super) clamp: Option<DrawClamp>,
    stamp: u64,
}

impl State {
    #[cfg(pragma_speed)]
    pub(super) fn pass_spec(&self, at: u32) -> Result<&PassSpec, Error> {
        self.specs.get(at as usize).ok_or(ABSENT)
    }
    /// Live pipelines, the retiring included.
    pub(super) fn pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    pub(super) fn pipeline_life(&mut self, id: u64) -> Option<&mut Life> {
        self.pipelines.get_mut(&id).map(|p| &mut p.life)
    }

    /// Takes a pipeline out of the tables, to be destroyed: the object and its layout.
    /// Every job of it has ended, so an object it made was settled.
    pub(super) fn remove_pipeline(&mut self, id: u64) -> Option<(Option<vk::Pipeline>, u64)> {
        let pipeline = self.pipelines.remove(&id)?;
        // A failed one may have a successor.
        if self.pipeline_keys.get(&pipeline.key) == Some(&id) {
            self.pipeline_keys.remove(&pipeline.key);
        }
        Some((pipeline.made.ready(), pipeline.key.layout))
    }

    pub(super) fn made(&self, id: u64) -> Option<&Made> {
        self.pipelines.get(&id).map(|p| &p.made)
    }

    pub(super) fn made_mut(&mut self, id: u64) -> Option<&mut Made> {
        self.pipelines.get_mut(&id).map(|p| &mut p.made)
    }

    /// Teardown after the device drained.
    #[allow(unsafe_code)]
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        // SAFETY: called once during exclusive teardown after the device drained. Each
        // handle was created by this device and leaves its table as it is destroyed;
        // framebuffers go before the render passes they were made with.
        unsafe {
            for (_, f) in self.frames.drain() {
                r.destroy_framebuffer(f.raw, None);
            }
            for (_, p) in self.passes.drain() {
                r.destroy_render_pass(p.raw, None);
            }
            for (_, mut p) in self.pipelines.drain() {
                // Jobs have left the driver, but the device may not have heard of all.
                p.made.settle();
                r.destroy_pipeline(p.made.ready().unwrap_or_default(), None);
            }
        }
    }

    /// Destroys the framebuffers over released views once their last submission completed.
    /// Runs before those views are destroyed.
    #[allow(unsafe_code)]
    pub(super) fn retire(&mut self, r: &ash::Device, textures: &texture::State, completed: u64) {
        self.frames.retain(|key, frame| {
            let gone = key
                .views
                .iter()
                .flatten()
                .any(|view| textures.view(*view).is_err());
            if !gone || frame.last > completed {
                return true;
            }
            // SAFETY: a view of it was released and every submission that used the
            // framebuffer has completed; it leaves the table here.
            unsafe { r.destroy_framebuffer(frame.raw, None) };
            false
        });
    }

    /// Marks what the accepted submission `index` used.
    pub(super) fn commit(&mut self, textures: &mut texture::State, index: u64) {
        for planned in &self.plan.passes {
            if let Some(p) = self.passes.get_mut(&planned.pass) {
                p.last = index;
            }
            if let Some(f) = self.frames.get_mut(&planned.frame) {
                f.last = index;
            }
            for view in planned.frame.views.iter().flatten() {
                textures.used(Some(*view), None, index);
            }
        }
    }

    /// The buffers the planned indirect draws read.
    pub(super) fn indirect_sources(&self) -> impl Iterator<Item = u64> + '_ {
        self.plan.draws.iter().map(|d| d.buffer)
    }
}

/// The pipeline and buffers bound while a pass is walked.
#[derive(Clone, Copy, Default)]
struct Draws {
    pipeline: Option<u64>,
    vertex: [Option<u64>; MAX_SLOTS],
    index: Option<(u64, bool)>,
    /// What the last checked draw and indexed draw may address, until a command binds
    /// something else: draws that share everything are checked once.
    checked: [Option<Limits>; 2],
}

/// Element counts the bound buffers allow.
#[derive(Clone, Copy)]
struct Limits {
    vertices: u32,
    indices: u32,
    instances: u32,
}

fn past_end(first: u32, count: u32, limit: u32) -> bool {
    u64::from(first).saturating_add(u64::from(count)) > u64::from(limit)
}

fn samples_flag(samples: u32) -> vk::SampleCountFlags {
    if samples == 4 {
        vk::SampleCountFlags::TYPE_4
    } else {
        vk::SampleCountFlags::TYPE_1
    }
}

const ABSENT: Error = Error::Interface("a render command without what it needs");

impl Device {
    /// A graphics pipeline of registry stages. The layout must declare every binding of
    /// both stages, visible to that stage. Equal requests share one id, and every creation
    /// is released on its own with [`Device::release_pipeline`]. The layout may be released
    /// before it.
    pub fn create_render_pipeline(&mut self, spec: &RenderPipelineSpec<'_>) -> Result<u64, Error> {
        let begun = self.begin_render_pipeline(spec)?;
        self.compile_here(begun)
    }

    /// [`Self::create_render_pipeline`] without the compilation; see
    /// [`Self::begin_compute_pipeline`](Device::begin_compute_pipeline).
    pub fn begin_render_pipeline(
        &mut self,
        spec: &RenderPipelineSpec<'_>,
    ) -> Result<(u64, Option<PipelineJob>), Error> {
        self.settle_pipelines();
        self.run(|d| d.enter_render_pipeline(spec))
    }

    /// Appends the start of a pass to the recorded stream; [`Command::EndPass`] closes it.
    pub fn record_pass(&mut self, pass: &PassSpec) -> Result<(), Error> {
        let specs = &mut self.dispatch.render.specs;
        let at = u32::try_from(specs.len())
            .map_err(|_| Error::Interface("too many passes in one stream"))?;
        specs.try_reserve(1).map_err(|_| Error::Memory(0))?;
        specs.push(*pass);
        self.record(Command::BeginPass(at))
    }

    /// The Vulkan format images of `format` are attached with on this device.
    #[allow(unsafe_code)]
    fn attachment_format(&self, format: TexelFormat) -> vk::Format {
        if !format.has_stencil() {
            return format.vk();
        }
        // SAFETY: a live adapter of this instance and a core format.
        let properties = unsafe {
            self.adapter
                .runtime
                .instance
                .get_physical_device_format_properties(self.adapter.physical, format.vk())
        };
        if properties
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            format.vk()
        } else {
            vk::Format::D24_UNORM_S8_UINT
        }
    }

    fn check_stage(
        &self,
        layout: u64,
        module: &StageModule,
        expected: ModuleStage,
    ) -> Result<(), Error> {
        let interface = module.view();
        if interface.stage != expected || interface.push_bytes != 0 {
            return Err(Error::Interface(
                "a module that is not this stage, or needs push constants",
            ));
        }
        self.check_interface(layout, interface, |stages| {
            if expected == ModuleStage::Vertex {
                stages.vertex
            } else {
                stages.fragment
            }
        })
    }

    fn check_vertex_input(&self, spec: &RenderPipelineSpec<'_>) -> Result<(), Error> {
        const BAD: Error =
            Error::Interface("vertex buffers beyond what the device or format allows");
        let limits = self.adapter.props.limits;
        let slots = spec.buffers.len();
        if slots > MAX_SLOTS || slots as u64 > u64::from(limits.max_vertex_input_bindings) {
            return Err(BAD);
        }
        let mut seen = 0usize;
        let mut locations = 0u64;
        for buffer in spec.buffers {
            if !buffer.stride.is_multiple_of(4)
                || buffer.stride > limits.max_vertex_input_binding_stride.min(MAX_STRIDE)
            {
                return Err(BAD);
            }
            let room = if buffer.stride == 0 {
                MAX_STRIDE
            } else {
                buffer.stride
            };
            for a in buffer.attributes {
                seen = seen.saturating_add(1);
                let bit = 1u64.checked_shl(a.location).ok_or(BAD)?;
                if locations & bit != 0
                    || seen > MAX_ATTRIBUTES
                    || a.location >= limits.max_vertex_input_attributes
                    || a.offset > limits.max_vertex_input_attribute_offset
                    || !a.offset.is_multiple_of(a.format.size().min(4))
                    || a.offset
                        .checked_add(a.format.size())
                        .is_none_or(|end| end > room)
                {
                    return Err(BAD);
                }
                locations |= bit;
            }
        }
        for (location, scalar) in spec.vertex.view().inputs {
            let fed = spec
                .buffers
                .iter()
                .flat_map(|b| b.attributes)
                .any(|a| a.location == *location && a.format.scalar() == *scalar);
            if !fed {
                return Err(Error::Interface(
                    "a vertex input without an attribute of its kind",
                ));
            }
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    fn check_targets(&self, spec: &RenderPipelineSpec<'_>) -> Result<Signature, Error> {
        const BAD: Error = Error::Interface("color or depth targets the stages or device refuse");
        if spec.targets.len() > MAX_COLOR || !(spec.samples == 1 || spec.samples == 4) {
            return Err(BAD);
        }
        if color_count(spec.targets) > self.max_color_attachments() {
            return Err(Error::Interface(
                "more color attachments than the device allows",
            ));
        }
        if spec.alpha_to_coverage && spec.samples == 1 {
            return Err(Error::Interface("alpha to coverage needs multisampling"));
        }
        let strip = matches!(spec.topology, Topology::TriangleStrip | Topology::LineStrip);
        if spec.strip_wide.is_some() && !strip {
            return Err(Error::Interface("primitive restart needs a strip topology"));
        }
        let vertex = spec.vertex.view();
        let fragment = spec.fragment.as_ref().map(StageModule::view);
        let outputs = fragment.map_or(&[][..], |v| v.outputs);
        if let Some(fragment) = fragment {
            let written = || vertex.outputs.iter().zip(vertex.output_widths);
            // Without maintenance4 the types of both sides must be equal.
            if fragment
                .inputs
                .iter()
                .zip(fragment.input_widths)
                .any(|input| !written().any(|output| output == input))
            {
                return Err(Error::Interface(
                    "a fragment input the vertex stage does not write with the same type",
                ));
            }
            let limits = self.adapter.props.limits;
            let storage = fragment
                .slots
                .iter()
                .filter(|s| s.access == Access::ReadOnly);
            if outputs
                .iter()
                .any(|(at, _)| *at >= limits.max_fragment_output_attachments)
            {
                return Err(Error::Interface(
                    "a fragment output beyond the device's attachments",
                ));
            }
            let used = outputs.len().saturating_add(storage.count()) as u64;
            let max = u64::from(limits.max_fragment_combined_output_resources);
            if used > max {
                return Err(Error::Limit {
                    limit: "max_fragment_combined_output_resources",
                    requested: used,
                    max,
                });
            }
        }
        let mut signature = Signature {
            colors: [None; MAX_COLOR],
            depth: None,
            samples: spec.samples,
        };
        let mut first = None;
        let mut mixed = false;
        for ((location, target), slot) in (0u32..).zip(spec.targets).zip(&mut signature.colors) {
            let Some(target) = target else {
                continue;
            };
            if target.format.has_depth() || target.format.compressed() || target.write_mask > 15 {
                return Err(BAD);
            }
            let output = outputs.iter().find(|(at, _)| *at == location);
            match output {
                Some((_, scalar)) if *scalar != target.format.scalar() => return Err(BAD),
                None if target.write_mask != 0 => return Err(BAD),
                _ => {}
            }
            let features = self.adapter.format_features(target.format.vk());
            if !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
                || (target.blend.is_some()
                    && !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND))
            {
                return Err(BAD);
            }
            let state = (target.blend, target.write_mask);
            mixed |= *first.get_or_insert(state) != state;
            *slot = Some(target.format.vk());
        }
        if mixed && !self.adapter.independent_blend {
            return Err(BAD);
        }
        if let Some(depth) = spec.depth {
            if !depth.format.has_depth() || (depth.uses_stencil() && !depth.format.has_stencil()) {
                return Err(BAD);
            }
            let clamp = f32::from_bits(depth.bias_clamp);
            if !f32::from_bits(depth.bias_slope).is_finite()
                || !clamp.is_finite()
                || (clamp != 0.0 && !self.adapter.bias_clamp)
            {
                return Err(BAD);
            }
            signature.depth = Some(self.attachment_format(depth.format));
        }
        if signature.depth.is_none() && signature.colors.iter().all(Option::is_none) {
            return Err(Error::Interface("a pipeline without attachments"));
        }
        Ok(signature)
    }

    /// Checks the request and gives it a place in the table.
    fn enter_render_pipeline(
        &mut self,
        spec: &RenderPipelineSpec<'_>,
    ) -> Result<(u64, Option<PipelineJob>), Error> {
        // Vertex and index ranges are bounded against the buffers as far as the CPU sees
        // them; index values are covered only by the device's robust access.
        if !self.adapter.robust || (spec.depth_clamp && !self.adapter.depth_clamp) {
            return Err(Error::Unavailable);
        }
        self.dispatch.check_named_layout(spec.layout)?;
        self.check_stage(spec.layout, &spec.vertex, ModuleStage::Vertex)?;
        if let Some(fragment) = &spec.fragment {
            self.check_stage(spec.layout, fragment, ModuleStage::Fragment)?;
        }
        self.check_vertex_input(spec)?;
        let signature = self.check_targets(spec)?;
        let key = PipelineKey {
            layout: spec.layout,
            vertex: spec.vertex.clone(),
            fragment: spec.fragment.clone(),
            buffers: spec
                .buffers
                .iter()
                .map(|b| (b.stride, b.instance, b.attributes.to_vec()))
                .collect(),
            topology: spec.topology,
            strip_wide: spec.strip_wide,
            clockwise: spec.clockwise,
            cull_front: spec.cull_front,
            targets: spec.targets.to_vec(),
            depth: spec.depth,
            samples: spec.samples,
            sample_mask: spec.sample_mask,
            alpha_to_coverage: spec.alpha_to_coverage,
            depth_clamp: spec.depth_clamp,
        };
        let state = &mut self.dispatch.render;
        if let Some(id) = state.pipeline_keys.get(&key).copied()
            && let Some(pipeline) = state.pipelines.get_mut(&id)
            && !pipeline.made.failed()
        {
            pipeline.life.acquire();
            let job = PipelineJob::of(&self.gate, &pipeline.made, Kind::Render, id);
            if job.is_some() {
                pipeline.life.hold();
            }
            return Ok((id, job));
        }
        self.make_space(Table::Render)?;
        self.dispatch.reserve_retirement()?;
        let state = &mut self.dispatch.render;
        state
            .pipelines
            .try_reserve(1)
            .map_err(|_| Error::Memory(0))?;
        state
            .pipeline_keys
            .try_reserve(1)
            .map_err(|_| Error::Memory(0))?;
        let id = next_id(&NEXT)?;
        let layout = self.dispatch.raw_layout(spec.layout)?;
        let key = Arc::new(key);
        let recipe = Recipe {
            key: Arc::clone(&key),
            signature,
            independent_blend: self.adapter.independent_blend,
        };
        let build = Build::new(
            Arc::clone(&self.raw),
            self.cache.raw,
            layout,
            jobs::Recipe::Render(recipe),
        );
        let made = Made::new(Arc::new(build));
        let job = PipelineJob::of(&self.gate, &made, Kind::Render, id);
        let mut life = Life::new();
        // The job, until it is dropped.
        life.hold();
        self.dispatch.hold_pipeline_layout(spec.layout);
        let state = &mut self.dispatch.render;
        state.pipeline_keys.insert(Arc::clone(&key), id);
        state.pipelines.insert(
            id,
            Pipeline {
                made,
                key,
                signature,
                life,
            },
        );
        Ok((id, job))
    }
    /// Checks one pass and the commands up to its end; returns how many commands it took.
    /// Fills the plan the recording follows.
    pub(super) fn plan_pass(
        &self,
        spec: u32,
        rest: &[Command],
        offsets: &[u32],
        plan: &mut Plan,
    ) -> Result<usize, Error> {
        let spec = *self
            .dispatch
            .render
            .specs
            .get(spec as usize)
            .ok_or(Error::Interface("a pass that was not recorded"))?;
        let targets = self.check_attachments(&spec)?;
        let first_draw = plan.draws.len();
        let mut state = Draws::default();
        let mut bound = Bound::default();
        for (taken, command) in rest.iter().enumerate() {
            if matches!(
                command,
                Command::RenderPipeline(_)
                    | Command::Group { .. }
                    | Command::VertexBuffer { .. }
                    | Command::IndexBuffer { .. }
            ) {
                state.checked = [None; 2];
            }
            match *command {
                Command::EndPass => {
                    plan.passes.try_reserve(1).map_err(|_| Error::Memory(0))?;
                    plan.passes.push(PlannedPass {
                        spec,
                        pass: targets.frame.pass,
                        frame: targets.frame,
                        extent: targets.frame.extent,
                        draws: first_draw..plan.draws.len(),
                    });
                    return Ok(taken.saturating_add(1));
                }
                Command::RenderPipeline(id) => {
                    let pipeline = self
                        .dispatch
                        .render
                        .pipelines
                        .get(&id)
                        .filter(|p| p.life.named() && p.made.ready().is_some())
                        .ok_or(Error::ForeignOwner)?;
                    check_compatible(pipeline, &targets.signature, spec.depth.as_ref())?;
                    state.pipeline = Some(id);
                }
                Command::Group {
                    index,
                    group,
                    first,
                    count,
                } => self
                    .dispatch
                    .bind(&mut bound, index, group, offsets, first, count)?,
                Command::VertexBuffer {
                    slot,
                    buffer,
                    offset,
                    size,
                } => {
                    self.check_fetch(buffer, offset, size, 4, vk::BufferUsageFlags::VERTEX_BUFFER)?;
                    *state
                        .vertex
                        .get_mut(slot as usize)
                        .ok_or(Error::Interface("a vertex buffer slot beyond the limit"))? =
                        Some(size);
                }
                Command::IndexBuffer {
                    buffer,
                    offset,
                    size,
                    wide,
                } => {
                    self.check_fetch(
                        buffer,
                        offset,
                        size,
                        if wide { 4 } else { 2 },
                        vk::BufferUsageFlags::INDEX_BUFFER,
                    )?;
                    state.index = Some((size, wide));
                }
                Command::Viewport(v) => self.check_viewport(v)?,
                Command::Scissor([x, y, width, height]) => {
                    let [w, h] = targets.frame.extent;
                    if past_end(x, width, w) || past_end(y, height, h) {
                        return Err(Error::Interface("a scissor outside the attachments"));
                    }
                }
                Command::StencilReference(_) => {}
                Command::BlendConstant(c) => {
                    if c.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Interface("a blend constant that is not finite"));
                    }
                }
                Command::Draw {
                    vertices,
                    instances,
                    first_vertex,
                    first_instance,
                } => {
                    let limits = self.checked_draw(&mut state, &bound, &targets.attached, false)?;
                    if past_end(first_vertex, vertices, limits.vertices)
                        || past_end(first_instance, instances, limits.instances)
                    {
                        return Err(Error::Interface("a draw past the end of a vertex buffer"));
                    }
                }
                Command::DrawIndexed {
                    indices,
                    instances,
                    first_index,
                    first_instance,
                    ..
                } => {
                    let limits = self.checked_draw(&mut state, &bound, &targets.attached, true)?;
                    if past_end(first_index, indices, limits.indices)
                        || past_end(first_instance, instances, limits.instances)
                    {
                        return Err(Error::Interface("a draw past the end of a buffer"));
                    }
                }
                Command::DrawIndirect(buffer, offset)
                | Command::DrawIndexedIndirect(buffer, offset) => {
                    let indexed = matches!(command, Command::DrawIndexedIndirect(..));
                    let limits =
                        self.checked_draw(&mut state, &bound, &targets.attached, indexed)?;
                    let b = self.get(buffer)?;
                    let size = if indexed { 20 } else { 16 };
                    if !b.usage.contains(vk::BufferUsageFlags::INDIRECT_BUFFER)
                        || offset & 3 != 0
                        || offset.checked_add(size).is_none_or(|end| end > b.size)
                    {
                        return Err(Error::Interface(
                            "indirect draw arguments lack the usage, alignment or size",
                        ));
                    }
                    if plan.draws.len() >= MAX_INDIRECT_DRAWS {
                        return Err(Error::Interface(
                            "too many indirect draws in one submission",
                        ));
                    }
                    plan.draws.try_reserve(1).map_err(|_| Error::Memory(0))?;
                    plan.draws.push(IndirectDraw {
                        buffer,
                        offset,
                        limits: [
                            limits.vertices,
                            limits.indices,
                            limits.instances,
                            u32::from(indexed),
                        ],
                    });
                }
                _ => return Err(Error::Interface("a command that cannot run inside a pass")),
            }
        }
        Err(Error::Interface("a pass without its end"))
    }

    fn check_attachments(&self, spec: &PassSpec) -> Result<Targets, Error> {
        const BAD: Error = Error::Interface("attachments that do not fit one pass");
        let textures = &self.dispatch.textures;
        let mut pass = PassKey {
            colors: [None; MAX_COLOR],
            depth: None,
            samples: 0,
        };
        let mut views = [None; MAX_COLOR * 2 + 1];
        let mut extent = None;
        let mut attached = Attached::default();
        let read_only = spec.depth.is_some_and(|depth| depth.read_only());
        let mut add = |view: u64, depth: bool| -> Result<(vk::Format, u32), Error> {
            let target = textures.target(view)?;
            if !target.usage.attachment
                || !matches!(target.kind, ViewKind::D2 | ViewKind::D2Array)
                || target.mips.len() != 1
                || target.layers.len() != 1
                || target.format.has_depth() != depth
                || (depth && !target.whole_aspect)
                || extent.is_some_and(|e| e != target.extent)
            {
                return Err(BAD);
            }
            extent = Some(target.extent);
            // What is only read is in the layout shaders read it in, and only one attachment of
            // a pass has a depth format.
            if !(depth && read_only) {
                attached.push(target.texture, target.mips.start, target.layers.start)?;
            }
            Ok((target.raw_format, target.samples))
        };
        let same = |samples: &mut u32, n: u32| -> Result<(), Error> {
            if *samples != 0 && *samples != n {
                return Err(BAD);
            }
            *samples = n;
            Ok(())
        };
        let mut colors = [None; MAX_COLOR];
        for (at, color) in spec.colors.iter().enumerate() {
            let Some(color) = color else {
                continue;
            };
            if color.clear.is_some_and(|c| c.iter().any(|v| v.is_nan())) {
                return Err(BAD);
            }
            let (format, samples) = add(color.view, false)?;
            same(&mut pass.samples, samples)?;
            if let Some(resolve) = color.resolve {
                let (other, one) = add(resolve, false)?;
                if samples == 1 || one != 1 || other != format {
                    return Err(BAD);
                }
                *views.get_mut(MAX_COLOR.saturating_add(at)).ok_or(BAD)? = Some(resolve);
            }
            *views.get_mut(at).ok_or(BAD)? = Some(color.view);
            *colors.get_mut(at).ok_or(BAD)? = Some(format);
            *pass.colors.get_mut(at).ok_or(BAD)? = Some((
                format,
                color.clear.is_some(),
                color.store,
                color.resolve.is_some(),
            ));
        }
        let mut depth_format = None;
        if let Some(depth) = spec.depth {
            if depth
                .depth
                .and_then(|d| d.clear)
                .is_some_and(|v| !(0.0..=1.0).contains(&v))
            {
                return Err(BAD);
            }
            let (format, samples) = add(depth.view, true)?;
            same(&mut pass.samples, samples)?;
            let stencil = textures.target(depth.view)?.format.has_stencil();
            if !stencil && depth.stencil.is_some() {
                return Err(BAD);
            }
            // A read-only aspect loads and stores; an absent stencil does neither.
            let [dc, ds] = depth
                .depth
                .map_or([false, true], |d| [d.clear.is_some(), d.store]);
            let [sc, ss] = depth
                .stencil
                .map_or([false, stencil], |s| [s.clear.is_some(), s.store]);
            pass.depth = Some((format, [dc, ds, sc, ss, depth.read_only()]));
            *views.last_mut().ok_or(BAD)? = Some(depth.view);
            depth_format = Some(format);
        }
        let extent = extent.ok_or(Error::Interface("a pass without attachments"))?;
        if color_count(&colors) > self.max_color_attachments() {
            return Err(Error::Interface(
                "more color attachments than the device allows",
            ));
        }
        // The framebuffer and the default viewport both cover the whole attachments.
        let limits = self.adapter.props.limits;
        let [viewport_width, viewport_height] = limits.max_viewport_dimensions;
        let [width, height] = extent;
        if width > limits.max_framebuffer_width.min(viewport_width)
            || height > limits.max_framebuffer_height.min(viewport_height)
        {
            return Err(Error::Interface(
                "attachments larger than the device's framebuffers or viewports",
            ));
        }
        Ok(Targets {
            frame: FrameKey {
                views,
                pass,
                extent,
            },
            signature: Signature {
                colors,
                depth: depth_format,
                samples: pass.samples,
            },
            attached,
        })
    }

    fn max_color_attachments(&self) -> usize {
        usize::try_from(self.adapter.props.limits.max_color_attachments).unwrap_or(usize::MAX)
    }

    fn check_fetch(
        &self,
        buffer: u64,
        offset: u64,
        size: u64,
        alignment: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(), Error> {
        let b = self.get(buffer)?;
        if !b.usage.contains(usage)
            || offset.checked_rem(alignment) != Some(0)
            || size == 0
            || offset.checked_add(size).is_none_or(|end| end > b.size)
        {
            return Err(Error::Interface(
                "a vertex or index range lacks the usage, size or alignment",
            ));
        }
        Ok(())
    }

    fn check_viewport(&self, [x, y, width, height, near, far]: [f32; 6]) -> Result<(), Error> {
        let limits = self.adapter.props.limits;
        let [max_width, max_height] = limits.max_viewport_dimensions;
        let [low, high] = limits.viewport_bounds_range;
        let fits = [x, y, width, height, near, far]
            .iter()
            .all(|v| v.is_finite())
            && width >= 0.0
            && height >= 0.0
            && width <= max_width as f32
            && height <= max_height as f32
            && x >= low
            && y >= low
            && x + width <= high
            && y + height <= high
            && (0.0..=1.0).contains(&near)
            && (0.0..=1.0).contains(&far);
        if fits {
            Ok(())
        } else {
            Err(Error::Interface("a viewport outside the device's bounds"))
        }
    }

    /// [`Self::check_draw`], or its last answer while nothing it reads was bound anew.
    fn checked_draw(
        &self,
        state: &mut Draws,
        bound: &Bound<'_>,
        attached: &Attached,
        indexed: bool,
    ) -> Result<Limits, Error> {
        let at = usize::from(indexed);
        if let Some(limits) = state.checked.get(at).copied().flatten() {
            return Ok(limits);
        }
        let limits = self.check_draw(state, bound, attached, indexed)?;
        if let Some(slot) = state.checked.get_mut(at) {
            *slot = Some(limits);
        }
        Ok(limits)
    }

    /// The bindings of one draw, and how many elements its vertex and index buffers hold.
    fn check_draw(
        &self,
        state: &Draws,
        bound: &Bound<'_>,
        attached: &Attached,
        indexed: bool,
    ) -> Result<Limits, Error> {
        let pipeline = self
            .dispatch
            .render
            .pipelines
            .get(&state.pipeline.ok_or(ABSENT)?)
            .ok_or(Error::ForeignOwner)?;
        let modules = [Some(&pipeline.key.vertex), pipeline.key.fragment.as_ref()];
        let sets = self.check_bindings(
            pipeline.key.layout,
            bound,
            modules.iter().flatten().copied(),
        )?;
        // A subresource the pass renders to cannot also be read by its draws.
        for module in modules.iter().flatten() {
            for slot in module.view().slots {
                if !matches!(slot.access, Access::Sampled | Access::Texture { .. }) {
                    continue;
                }
                let view = self.dispatch.bound_view(sets, bound, slot)?;
                let view = self.dispatch.textures.view(view)?;
                let (mips, layers) = view.ranges();
                if attached.overlaps(view.texture, &mips, &layers) {
                    return Err(Error::Interface(
                        "a subresource is both rendered to and sampled in one pass",
                    ));
                }
            }
        }
        let mut limits = Limits {
            vertices: u32::MAX,
            indices: 0,
            instances: u32::MAX,
        };
        for (at, (stride, instance, attributes)) in pipeline.key.buffers.iter().enumerate() {
            let size = state
                .vertex
                .get(at)
                .copied()
                .flatten()
                .ok_or(Error::Interface(
                    "a vertex buffer of the pipeline is not set",
                ))?;
            let end = attributes
                .iter()
                .map(|a| u64::from(a.offset).saturating_add(u64::from(a.format.size())))
                .max()
                .unwrap_or(0);
            // How many elements lie whole inside the range.
            let count = if size < end {
                0
            } else {
                size.saturating_sub(end)
                    .checked_div(u64::from(*stride))
                    .map_or(u64::MAX, |n| n.saturating_add(1))
            };
            let count = u32::try_from(count).unwrap_or(u32::MAX);
            let limit = if *instance {
                &mut limits.instances
            } else {
                &mut limits.vertices
            };
            *limit = (*limit).min(count);
        }
        if indexed {
            let (size, wide) = state
                .index
                .ok_or(Error::Interface("an indexed draw without an index buffer"))?;
            let strip = matches!(
                pipeline.key.topology,
                Topology::TriangleStrip | Topology::LineStrip
            );
            if strip && pipeline.key.strip_wide != Some(wide) {
                return Err(Error::Interface(
                    "a strip drawn with another index format than the pipeline's",
                ));
            }
            // Index values go unread, and robust access does not cover
            // maxDrawIndexedIndexValue: only the full range makes every 32-bit value valid.
            if wide && !self.adapter.full_index {
                return Err(Error::Interface(
                    "32-bit indices need the device's fullDrawIndexUint32",
                ));
            }
            let count = if wide { size / 4 } else { size / 2 };
            limits.indices = u32::try_from(count).unwrap_or(u32::MAX);
        }
        Ok(limits)
    }

    /// Creates the render passes and framebuffers the plan needs. Returns what it added, to
    /// be discarded if the stream then fails to submit.
    pub(super) fn ensure_targets(&mut self, plan: &Plan) -> Result<Added, Error> {
        self.dispatch.render.stamp = self.dispatch.render.stamp.wrapping_add(1);
        // What the stream already has must not be evicted for what it still lacks.
        let stamp = self.dispatch.render.stamp;
        for planned in &plan.passes {
            if let Some(p) = self.dispatch.render.passes.get_mut(&planned.pass) {
                p.stamp = stamp;
            }
            if let Some(f) = self.dispatch.render.frames.get_mut(&planned.frame) {
                f.stamp = stamp;
            }
        }
        let mut added = Added::default();
        for planned in &plan.passes {
            if let Err(e) = self.ensure_target(planned, &mut added) {
                self.discard_targets(added);
                return Err(e);
            }
        }
        Ok(added)
    }

    #[allow(unsafe_code)]
    fn ensure_target(&mut self, planned: &PlannedPass, added: &mut Added) -> Result<(), Error> {
        let stamp = self.dispatch.render.stamp;
        let pass = match self.dispatch.render.passes.get(&planned.pass) {
            Some(cached) => cached.raw,
            None => {
                self.make_room(false)?;
                added.passes.try_reserve(1).map_err(|_| Error::Memory(0))?;
                self.dispatch
                    .render
                    .passes
                    .try_reserve(1)
                    .map_err(|_| Error::Memory(0))?;
                let raw = create_pass(&self.raw, &planned.pass, self.adapter.store_none.is_some())?;
                self.dispatch.render.passes.insert(
                    planned.pass,
                    Cached {
                        raw,
                        last: 0,
                        stamp,
                    },
                );
                added.passes.push(planned.pass);
                raw
            }
        };
        if self.dispatch.render.frames.contains_key(&planned.frame) {
            return Ok(());
        }
        self.make_room(true)?;
        let queue = self.raw.queue();
        self.dispatch.textures.purge(&self.raw, &queue);
        let mut views = Vec::new();
        views
            .try_reserve_exact(planned.frame.views.len())
            .map_err(|_| Error::Memory(0))?;
        for view in planned.frame.views.iter().flatten() {
            views.push(self.dispatch.textures.view(*view)?.raw);
        }
        added.frames.try_reserve(1).map_err(|_| Error::Memory(0))?;
        self.dispatch
            .render
            .frames
            .try_reserve(1)
            .map_err(|_| Error::Memory(0))?;
        let [width, height] = planned.extent;
        // SAFETY: the render pass is compatible with these live views, listed in its
        // attachment order (colors, resolves, depth), all of one extent. The locked queue
        // keeps the images of swapchains among them.
        let raw = unsafe {
            self.raw.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&views)
                    .width(width)
                    .height(height)
                    .layers(1),
                None,
            )
        }?;
        drop(queue);
        self.dispatch.render.frames.insert(
            planned.frame,
            Cached {
                raw,
                last: 0,
                stamp,
            },
        );
        added.frames.push(planned.frame);
        Ok(())
    }

    /// Evicts the least recently submitted entry of a full cache, waiting for it if it is in
    /// flight. Entries the stream being prepared needs stay.
    #[allow(unsafe_code)]
    fn make_room(&mut self, frames: bool) -> Result<(), Error> {
        const FULL: Error = Error::Interface("too many distinct attachment sets in one submission");
        let render = &self.dispatch.render;
        let stamp = render.stamp;
        if frames {
            if render.frames.len() < MAX_CACHED {
                return Ok(());
            }
            let (key, last) = render
                .frames
                .iter()
                .filter(|(_, f)| f.stamp != stamp)
                .min_by_key(|(_, f)| f.last)
                .map(|(k, f)| (*k, f.last))
                .ok_or(FULL)?;
            if last > self.completed {
                self.poll(Some(last))?;
            }
            if let Some(f) = self.dispatch.render.frames.remove(&key) {
                // SAFETY: its last submission completed and it left the table.
                unsafe { self.raw.destroy_framebuffer(f.raw, None) };
            }
        } else {
            if render.passes.len() < MAX_CACHED {
                return Ok(());
            }
            let (key, last) = render
                .passes
                .iter()
                .filter(|(_, p)| p.stamp != stamp)
                .min_by_key(|(_, p)| p.last)
                .map(|(k, p)| (*k, p.last))
                .ok_or(FULL)?;
            if last > self.completed {
                self.poll(Some(last))?;
            }
            if let Some(p) = self.dispatch.render.passes.remove(&key) {
                // SAFETY: every submission that used it completed; framebuffers do not need
                // the render pass they were made with to stay alive.
                unsafe { self.raw.destroy_render_pass(p.raw, None) };
            }
        }
        Ok(())
    }

    /// Removes what a stream added and then did not submit.
    #[allow(unsafe_code)]
    pub(super) fn discard_targets(&mut self, added: Added) {
        for key in added.frames {
            if let Some(f) = self.dispatch.render.frames.remove(&key) {
                // SAFETY: created for a stream that was never submitted.
                unsafe { self.raw.destroy_framebuffer(f.raw, None) };
            }
        }
        for key in added.passes {
            if let Some(p) = self.dispatch.render.passes.remove(&key) {
                // SAFETY: as above, so no pending submission refers to it.
                unsafe { self.raw.destroy_render_pass(p.raw, None) };
            }
        }
    }

    /// The private scratch that bounds indirect draw arguments, made at the first one.
    pub(super) fn ensure_draw_clamp(&mut self) -> Result<DrawClamp, Error> {
        if let Some(clamp) = self.dispatch.render.clamp {
            return Ok(clamp);
        }
        let (args, group, pipeline) = self.make_clamp("drawclamp", CLAMP_BYTES)?;
        let clamp = DrawClamp {
            args,
            group,
            pipeline,
        };
        self.dispatch.render.clamp = Some(clamp);
        Ok(clamp)
    }
}

const fn depth_layout(read_only: bool) -> vk::ImageLayout {
    if read_only {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    }
}

/// One subpass over the attachments of `key`. The stream's own barriers order it, so it
/// declares no dependencies and moves no layouts.
///
/// Shaders may read a read-only depth attachment while the pass goes on, and a store operation
/// counts as a write even there. `store_none` says that the device has the one that does not
/// (`VK_EXT_load_store_op_none`). Without it the values are stored as they were loaded, which
/// Vulkan calls free of races for a fragment that reads the texel of its own pixel.
#[allow(unsafe_code)]
fn create_pass(r: &ash::Device, key: &PassKey, store_none: bool) -> Result<vk::RenderPass, Error> {
    use vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store, ImageLayout as Layout};
    let load = |clear| if clear { Load::CLEAR } else { Load::LOAD };
    let store = |keep| if keep { Store::STORE } else { Store::DONT_CARE };
    let color = Layout::COLOR_ATTACHMENT_OPTIMAL;
    let unused = vk::AttachmentReference::default()
        .attachment(vk::ATTACHMENT_UNUSED)
        .layout(color);
    let mut attachments = Vec::new();
    let mut colors = [unused; MAX_COLOR];
    let mut resolves = [unused; MAX_COLOR];
    let samples = samples_flag(key.samples);
    let plain = |format, samples, layout| {
        vk::AttachmentDescription::default()
            .format(format)
            .samples(samples)
            .load_op(Load::DONT_CARE)
            .store_op(Store::STORE)
            .stencil_load_op(Load::DONT_CARE)
            .stencil_store_op(Store::DONT_CARE)
            .initial_layout(layout)
            .final_layout(layout)
    };
    let next = |list: &Vec<vk::AttachmentDescription>| {
        u32::try_from(list.len()).map_err(|_| Error::Invalid)
    };
    for (slot, reference) in key.colors.iter().zip(&mut colors) {
        if let Some((format, clear, keep, _)) = slot {
            *reference = unused.attachment(next(&attachments)?);
            attachments.push(
                plain(*format, samples, color)
                    .load_op(load(*clear))
                    .store_op(store(*keep)),
            );
        }
    }
    for (slot, reference) in key.colors.iter().zip(&mut resolves) {
        if let Some((format, _, _, true)) = slot {
            *reference = unused.attachment(next(&attachments)?);
            attachments.push(plain(*format, vk::SampleCountFlags::TYPE_1, color));
        }
    }
    let mut depth = None;
    if let Some((
        format,
        [
            depth_clear,
            depth_store,
            stencil_clear,
            stencil_store,
            read_only,
        ],
    )) = key.depth
    {
        let depth_layout = depth_layout(read_only);
        let store = |keep| {
            if read_only && store_none {
                Store::NONE
            } else {
                store(keep)
            }
        };
        depth = Some(
            vk::AttachmentReference::default()
                .attachment(next(&attachments)?)
                .layout(depth_layout),
        );
        attachments.push(
            plain(format, samples, depth_layout)
                .load_op(load(depth_clear))
                .store_op(store(depth_store))
                .stencil_load_op(load(stencil_clear))
                .stencil_store_op(store(stencil_store)),
        );
    }
    let used = color_count(&key.colors);
    let mut subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(colors.get(..used).ok_or(Error::Invalid)?);
    if key.colors.iter().flatten().any(|c| c.3) {
        subpass = subpass.resolve_attachments(resolves.get(..used).ok_or(Error::Invalid)?);
    }
    if let Some(depth) = &depth {
        subpass = subpass.depth_stencil_attachment(depth);
    }
    let subpasses = [subpass];
    // SAFETY: formats and sample counts come from live images or from targets checked
    // against the device; references index the attachment array; all borrowed arrays
    // live through the call.
    Ok(unsafe {
        r.create_render_pass(
            &vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpasses),
            None,
        )
    }?)
}

/// What compiles a render pipeline on any thread: everything its checked request said.
pub(super) struct Recipe {
    key: Arc<PipelineKey>,
    signature: Signature,
    independent_blend: bool,
}

impl Recipe {
    /// Runs on any thread, inside the gate.
    #[allow(unsafe_code)]
    pub(super) fn compile(
        &self,
        r: &ash::Device,
        cache: vk::PipelineCache,
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline, Error> {
        let spec = &*self.key;
        let bindings: Vec<_> = (0u32..)
            .zip(&spec.buffers)
            .map(|(binding, (stride, instance, _))| {
                vk::VertexInputBindingDescription::default()
                    .binding(binding)
                    .stride(*stride)
                    .input_rate(if *instance {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    })
            })
            .collect();
        let attributes: Vec<_> = (0u32..)
            .zip(&spec.buffers)
            .flat_map(|(binding, (_, _, attributes))| {
                attributes.iter().map(move |a| {
                    vk::VertexInputAttributeDescription::default()
                        .binding(binding)
                        .location(a.location)
                        .format(a.format.vk())
                        .offset(a.offset)
                })
            })
            .collect();
        let vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(spec.topology.vk())
            .primitive_restart_enable(spec.strip_wide.is_some());
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .line_width(1.0)
            .depth_clamp_enable(spec.depth_clamp)
            .front_face(if spec.clockwise {
                vk::FrontFace::CLOCKWISE
            } else {
                vk::FrontFace::COUNTER_CLOCKWISE
            })
            .cull_mode(match spec.cull_front {
                None => vk::CullModeFlags::NONE,
                Some(true) => vk::CullModeFlags::FRONT,
                Some(false) => vk::CullModeFlags::BACK,
            });
        let biased =
            |d: &DepthStateSpec| d.bias_constant != 0 || f32::from_bits(d.bias_slope) != 0.0;
        if let Some(d) = spec.depth.filter(biased) {
            raster = raster
                .depth_bias_enable(true)
                .depth_bias_constant_factor(d.bias_constant as f32)
                .depth_bias_slope_factor(f32::from_bits(d.bias_slope))
                .depth_bias_clamp(f32::from_bits(d.bias_clamp));
        }
        let mask = [spec.sample_mask];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(samples_flag(spec.samples))
            .sample_mask(&mask)
            .alpha_to_coverage_enable(spec.alpha_to_coverage);
        let mut test = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(d) = spec.depth {
            let face = |f: StencilFaceSpec| {
                vk::StencilOpState::default()
                    .compare_op(compare_op(f.compare))
                    .fail_op(f.fail.vk())
                    .depth_fail_op(f.depth_fail.vk())
                    .pass_op(f.pass.vk())
                    .compare_mask(d.read_mask)
                    .write_mask(d.write_mask)
            };
            test = test
                .depth_test_enable(d.write || d.compare != Compare::Always)
                .depth_write_enable(d.write)
                .depth_compare_op(compare_op(d.compare))
                .stencil_test_enable(d.uses_stencil())
                .front(face(d.front))
                .back(face(d.back));
        }
        // One state per color attachment of the subpass, which `create_pass` counts alike.
        let targets = spec
            .targets
            .get(..color_count(&spec.targets))
            .ok_or(Error::Invalid)?;
        let mut blend: Vec<_> = targets
            .iter()
            .map(|target| target.map_or_else(Default::default, blend_state))
            .collect();
        // Without independent blending every state must be equal, gaps included.
        if !self.independent_blend
            && let Some(at) = targets.iter().position(Option::is_some)
            && let Some(first) = blend.get(at).copied()
        {
            blend.iter_mut().for_each(|b| *b = first);
        }
        let blending = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::BLEND_CONSTANTS,
        ]);
        let words = [
            Some(spec.vertex.code()),
            spec.fragment.as_ref().map(StageModule::code),
        ];
        let names = [
            spec.vertex.name(),
            spec.fragment.as_ref().map_or(c"main", StageModule::name),
        ];
        let pass = create_pass(r, &compatible_key(&self.signature), false)?;
        let mut modules = [vk::ShaderModule::null(); 2];
        // SAFETY: the words are reviewed registry binaries, or were written by the admission
        // from validated modules with their bounds checks (never the caller's); their stage,
        // capabilities, bindings, inputs and outputs were checked against this layout, the vertex buffers
        // and the targets; the layout is live, because the table entry keeps it while a job may run
        // and the device's teardown waits for jobs inside the driver; the compatible render
        // pass is this function's; the driver synchronizes the cache itself. Every borrowed
        // array lives through the calls, and the temporary shader modules (null when unused)
        // and the pass are destroyed once the pipeline exists or failed.
        unsafe {
            let made = (|| -> Result<vk::Pipeline, Error> {
                for (slot, words) in modules.iter_mut().zip(&words) {
                    if let Some(words) = words {
                        *slot = r.create_shader_module(
                            &vk::ShaderModuleCreateInfo::default().code(words),
                            None,
                        )?;
                    }
                }
                let [vs, fs] = modules;
                let [vertex_name, fragment_name] = names;
                let stage = |module, kind, name| {
                    vk::PipelineShaderStageCreateInfo::default()
                        .module(module)
                        .stage(kind)
                        .name(name)
                };
                let both = [
                    stage(vs, vk::ShaderStageFlags::VERTEX, vertex_name),
                    stage(fs, vk::ShaderStageFlags::FRAGMENT, fragment_name),
                ];
                let stages = both
                    .get(..if spec.fragment.is_some() { 2 } else { 1 })
                    .ok_or(Error::Invalid)?;
                let info = vk::GraphicsPipelineCreateInfo::default()
                    .layout(layout)
                    .render_pass(pass)
                    .stages(stages)
                    .vertex_input_state(&vertex)
                    .input_assembly_state(&assembly)
                    .viewport_state(&viewport)
                    .rasterization_state(&raster)
                    .multisample_state(&multisample)
                    .depth_stencil_state(&test)
                    .color_blend_state(&blending)
                    .dynamic_state(&dynamic);
                match r.create_graphics_pipelines(cache, &[info], None) {
                    Ok(list) => list
                        .first()
                        .copied()
                        .ok_or(Error::Interface("the driver returned no pipeline")),
                    Err((partial, e)) => {
                        for p in partial {
                            r.destroy_pipeline(p, None);
                        }
                        Err(Error::from(e))
                    }
                }
            })();
            for module in modules {
                r.destroy_shader_module(module, None);
            }
            r.destroy_render_pass(pass, None);
            made
        }
    }
}

fn blend_state(target: ColorTargetSpec) -> vk::PipelineColorBlendAttachmentState {
    let state = vk::PipelineColorBlendAttachmentState::default().color_write_mask(
        vk::ColorComponentFlags::from_raw(u32::from(target.write_mask)),
    );
    let Some((color, alpha)) = target.blend else {
        return state;
    };
    // In the alpha equation a constant factor reads the constant's alpha.
    let of_alpha = |f: BlendFactor| match f {
        BlendFactor::Constant => vk::BlendFactor::CONSTANT_ALPHA,
        BlendFactor::OneMinusConstant => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        other => other.vk(),
    };
    state
        .blend_enable(true)
        .src_color_blend_factor(color.src.vk())
        .dst_color_blend_factor(color.dst.vk())
        .color_blend_op(color.op.vk())
        .src_alpha_blend_factor(of_alpha(alpha.src))
        .dst_alpha_blend_factor(of_alpha(alpha.dst))
        .alpha_blend_op(alpha.op.vk())
}

fn check_compatible(
    pipeline: &Pipeline,
    pass: &Signature,
    attachment: Option<&DepthAttachmentSpec>,
) -> Result<(), Error> {
    if pipeline.signature != *pass {
        return Err(Error::Interface(
            "a pipeline whose targets differ from the pass's",
        ));
    }
    if let (Some(state), Some(attachment)) = (pipeline.key.depth, attachment) {
        let writes_read_only = (state.write && attachment.depth.is_none())
            || (state.format.has_stencil()
                && state.writes_stencil()
                && attachment.stencil.is_none());
        if writes_read_only {
            return Err(Error::Interface(
                "a pipeline writes an aspect the pass leaves read-only",
            ));
        }
    }
    Ok(())
}

/// What a checked pass renders to.
struct Targets {
    frame: FrameKey,
    signature: Signature,
    attached: Attached,
}

/// The subresources a pass renders to.
#[derive(Default)]
struct Attached {
    list: [(u64, u32, u32); MAX_COLOR * 2 + 1],
    len: usize,
}

impl Attached {
    fn push(&mut self, texture: u64, mip: u32, layer: u32) -> Result<(), Error> {
        let item = (texture, mip, layer);
        if self.list.iter().take(self.len).any(|a| *a == item) {
            return Err(Error::Interface("one subresource attached twice"));
        }
        *self
            .list
            .get_mut(self.len)
            .ok_or(Error::Interface("too many attachments"))? = item;
        self.len = self.len.saturating_add(1);
        Ok(())
    }

    fn overlaps(&self, texture: u64, mips: &Range<u32>, layers: &Range<u32>) -> bool {
        self.list
            .iter()
            .take(self.len)
            .any(|(t, mip, layer)| *t == texture && mips.contains(mip) && layers.contains(layer))
    }
}

/// Cache entries one stream added.
#[derive(Default)]
pub(super) struct Added {
    passes: Vec<PassKey>,
    frames: Vec<FrameKey>,
}

/// The color attachments of a subpass over `slots`: up to the last one used.
fn color_count<T>(slots: &[Option<T>]) -> usize {
    slots
        .iter()
        .rposition(Option::is_some)
        .map_or(0, |at| at.saturating_add(1))
}

fn compatible_key(signature: &Signature) -> PassKey {
    PassKey {
        colors: signature
            .colors
            .map(|f| f.map(|format| (format, false, true, false))),
        depth: signature
            .depth
            .map(|format| (format, [false, true, false, true, false])),
        samples: signature.samples,
    }
}

/// Everything the recording of one pass reads.
pub(super) struct PassRecording<'a> {
    pub(super) cmd: vk::CommandBuffer,
    /// The commands after the pass's begin.
    pub(super) commands: &'a [Command],
    pub(super) offsets: &'a [u32],
    pub(super) plan: &'a Plan,
    /// Which planned pass this is.
    pub(super) index: usize,
    pub(super) clamp: Option<DrawClamp>,
}

impl Device {
    /// Records one planned pass: the bounded copies of its indirect arguments, the layouts
    /// its draws and attachments need, the pass itself and what discarding leaves behind.
    ///
    /// # Safety
    /// `work.cmd` is the recording command buffer of `recorder`, outside a render pass,
    /// `work.commands` were validated into `work.plan`, and the plan's targets exist.
    #[allow(unsafe_code)]
    pub(super) unsafe fn record_render_pass(
        &self,
        recorder: &Recorder<'_>,
        textures: &mut texture::State,
        zero: Option<vk::Buffer>,
        work: &PassRecording<'_>,
    ) -> Result<(), Error> {
        let planned = work.plan.passes.get(work.index).ok_or(ABSENT)?;
        if !planned.draws.is_empty() {
            let clamp = work.clamp.ok_or(ABSENT)?;
            recorder.ready();
            // SAFETY: as the function's contract; the draws were validated.
            unsafe { self.record_draw_clamp(recorder, work, planned, clamp)? };
        }
        // Layouts first: a render pass cannot move them.
        let stores = self.prepare_sampled(recorder, textures, zero, work)?;
        let mut clears = [vk::ClearValue::default(); MAX_COLOR * 2 + 1];
        let count =
            Self::prepare_attachments(recorder, textures, zero, &planned.spec, &mut clears)?;
        recorder.enter_pass(stores);
        let render = &self.dispatch.render;
        let render_pass = render.passes.get(&planned.pass).ok_or(ABSENT)?;
        let frame = render.frames.get(&planned.frame).ok_or(ABSENT)?;
        let [width, height] = planned.extent;
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        let raw = &self.raw;
        let cmd = work.cmd;
        // SAFETY: the pass and framebuffer were ensured for these views, whose images are now
        // in the attachment layouts; one clear value per attachment in attachment order. The
        // dynamic state covers everything the pipelines declare dynamic.
        unsafe {
            raw.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass.raw)
                    .framebuffer(frame.raw)
                    .render_area(area)
                    .clear_values(clears.get(..count).ok_or(ABSENT)?),
                vk::SubpassContents::INLINE,
            );
            raw.cmd_set_viewport(
                cmd,
                0,
                &[flipped([0.0, 0.0, width as f32, height as f32, 0.0, 1.0])],
            );
            raw.cmd_set_scissor(cmd, 0, &[area]);
            raw.cmd_set_stencil_reference(cmd, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
            raw.cmd_set_blend_constants(cmd, &[0.0; 4]);
            self.record_draws(work, planned)?;
            raw.cmd_end_render_pass(cmd);
        }
        self.discard_attachments(recorder, textures, cmd, &planned.spec)
    }

    /// Moves every texture the pass's draws read into its layout. Says whether they may write
    /// to memory of their own.
    fn prepare_sampled(
        &self,
        recorder: &Recorder<'_>,
        textures: &mut texture::State,
        zero: Option<vk::Buffer>,
        work: &PassRecording<'_>,
    ) -> Result<bool, Error> {
        let mut stores = false;
        let mut bound = Bound::default();
        let mut pipeline = None;
        // Nothing in a pass moves a layout back, so a draw with the bindings of the last one
        // needs nothing.
        let mut changed = true;
        for command in work.commands {
            if matches!(command, Command::RenderPipeline(_) | Command::Group { .. }) {
                changed = true;
            }
            match *command {
                Command::EndPass => break,
                Command::RenderPipeline(id) => pipeline = Some(id),
                Command::Group {
                    index,
                    group,
                    first,
                    count,
                } => self
                    .dispatch
                    .bind(&mut bound, index, group, work.offsets, first, count)?,
                Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect(..)
                | Command::DrawIndexedIndirect(..)
                    if std::mem::take(&mut changed) =>
                {
                    let pipeline = self
                        .dispatch
                        .render
                        .pipelines
                        .get(&pipeline.ok_or(ABSENT)?)
                        .ok_or(Error::ForeignOwner)?;
                    let modules = [Some(&pipeline.key.vertex), pipeline.key.fragment.as_ref()];
                    for module in modules.iter().flatten() {
                        for slot in module.view().slots {
                            stores |= matches!(
                                slot.access,
                                Access::ReadWrite
                                    | Access::StorageImage
                                    | Access::StorageTexture { .. }
                            );
                            if !matches!(slot.access, Access::Sampled | Access::Texture { .. }) {
                                continue;
                            }
                            let view = self.dispatch.bound_view(usize::MAX, &bound, slot)?;
                            // The tracked layouts left the device for this recording.
                            let view = textures.view(view)?;
                            let (texture, (mips, layers)) = (view.texture, view.ranges());
                            let layout = textures.spec(texture)?.read_layout();
                            recorder
                                .prepare(textures, zero, texture, mips, layers, layout, false)?;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(stores)
    }

    /// Moves the attachments into their layouts, zeroing what is loaded and was never
    /// written, and fills one clear value per attachment in the render pass's order.
    fn prepare_attachments(
        recorder: &Recorder<'_>,
        textures: &mut texture::State,
        zero: Option<vk::Buffer>,
        spec: &PassSpec,
        clears: &mut [vk::ClearValue; MAX_COLOR * 2 + 1],
    ) -> Result<usize, Error> {
        let mut at = 0usize;
        let mut push = |value| -> Result<(), Error> {
            *clears.get_mut(at).ok_or(ABSENT)? = value;
            at = at.saturating_add(1);
            Ok(())
        };
        let stencil = match spec.depth {
            Some(depth) => textures.target(depth.view)?.format.has_stencil(),
            None => false,
        };
        let mut attach = |view: u64, overwrites: bool| -> Result<TexelFormat, Error> {
            let target = textures.target(view)?;
            let layout = if target.format.has_depth() {
                depth_layout(spec.depth.is_some_and(|depth| depth.read_only()))
            } else {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            };
            recorder.prepare(
                textures,
                zero,
                target.texture,
                target.mips,
                target.layers,
                layout,
                overwrites,
            )?;
            Ok(target.format)
        };
        for color in spec.colors.iter().flatten() {
            let format = attach(color.view, color.clear.is_some())?;
            push(vk::ClearValue {
                color: format.clear_color(color.clear.unwrap_or_default()),
            })?;
        }
        for resolve in spec.colors.iter().flatten().filter_map(|c| c.resolve) {
            attach(resolve, true)?;
            push(vk::ClearValue::default())?;
        }
        if let Some(depth) = spec.depth {
            let cleared = depth.depth.is_some_and(|d| d.clear.is_some())
                && (!stencil || depth.stencil.is_some_and(|s| s.clear.is_some()));
            attach(depth.view, cleared)?;
            push(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.depth.and_then(|d| d.clear).unwrap_or(0.0),
                    stencil: depth.stencil.and_then(|s| s.clear).unwrap_or(0),
                },
            })?;
        }
        Ok(at)
    }

    /// # Safety
    /// As [`Device::record_render_pass`], before the pass begins.
    #[allow(unsafe_code)]
    unsafe fn record_draw_clamp(
        &self,
        recorder: &Recorder<'_>,
        work: &PassRecording<'_>,
        planned: &PlannedPass,
        clamp: DrawClamp,
    ) -> Result<(), Error> {
        let raw = &self.raw;
        let cmd = work.cmd;
        let scratch = self.get(clamp.args)?.raw;
        let draws = work.plan.draws.get(planned.draws.clone()).ok_or(ABSENT)?;
        for (slot, draw) in (planned.draws.start as u64..).zip(draws) {
            let at = slot.checked_mul(SLOT_BYTES).ok_or(ABSENT)?;
            let size = if draw.limits[3] == 0 { 16 } else { 20 };
            let limits = draw.limits.map(u32::to_le_bytes);
            // SAFETY: the source range was validated with its INDIRECT usage; the slot lies
            // inside the scratch buffer (at most MAX_INDIRECT_DRAWS slots per submission) and
            // both destinations are 4-byte aligned and do not overlap.
            unsafe {
                raw.cmd_copy_buffer(
                    cmd,
                    self.get(draw.buffer)?.raw,
                    scratch,
                    &[vk::BufferCopy {
                        src_offset: draw.offset,
                        dst_offset: at,
                        size,
                    }],
                );
                raw.cmd_update_buffer(cmd, scratch, at.saturating_add(32), limits.as_flattened());
            }
        }
        recorder.sync();
        let (pipeline, layout, set) = self.dispatch.clamp_binding(clamp.pipeline, clamp.group)?;
        let groups = u32::try_from(planned.draws.end.div_ceil(64)).map_err(|_| ABSENT)?;
        // SAFETY: the reviewed kernel with the group over its own scratch buffer; each thread
        // stays inside one slot, and re-reading an earlier slot leaves it as it was.
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            raw.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set],
                &[],
            );
            raw.cmd_dispatch(cmd, groups, 1, 1);
        }
        recorder.sync();
        Ok(())
    }

    /// # Safety
    /// `work.cmd` is inside the render pass of `planned`, whose commands were validated.
    #[allow(unsafe_code)]
    unsafe fn record_draws(
        &self,
        work: &PassRecording<'_>,
        planned: &PlannedPass,
    ) -> Result<(), Error> {
        let raw = &self.raw;
        let cmd = work.cmd;
        let mut bound = Bound::default();
        let mut sets = BoundSets::default();
        let mut layout = None;
        let mut slot = planned.draws.start as u64;
        // Vulkan wants a positive viewport width: an empty viewport draws nothing.
        let mut empty = false;
        for command in work.commands {
            if matches!(
                command,
                Command::Draw { .. }
                    | Command::DrawIndexed { .. }
                    | Command::DrawIndirect(..)
                    | Command::DrawIndexedIndirect(..)
            ) {
                // SAFETY: the groups match this pipeline's layout, checked for this draw or
                // for an earlier one with the same bindings. Only this function binds
                // graphics sets in the pass, all through `sets`.
                unsafe {
                    self.dispatch
                        .bind_sets(raw, cmd, &mut sets, layout.ok_or(ABSENT)?, &bound)?;
                }
            }
            // SAFETY: every id, range and count was validated against this device and the
            // bound buffers; indirect arguments are read only from the clamped scratch.
            unsafe {
                match *command {
                    Command::EndPass => return Ok(()),
                    Command::RenderPipeline(id) => {
                        let p = self
                            .dispatch
                            .render
                            .pipelines
                            .get(&id)
                            .ok_or(Error::ForeignOwner)?;
                        let pipeline = p.made.ready().ok_or(Error::ForeignOwner)?;
                        raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
                        layout = Some(p.key.layout);
                    }
                    Command::Group {
                        index,
                        group,
                        first,
                        count,
                    } => {
                        self.dispatch
                            .bind(&mut bound, index, group, work.offsets, first, count)?
                    }
                    Command::VertexBuffer {
                        slot,
                        buffer,
                        offset,
                        ..
                    } => {
                        raw.cmd_bind_vertex_buffers(cmd, slot, &[self.get(buffer)?.raw], &[offset])
                    }
                    Command::IndexBuffer {
                        buffer,
                        offset,
                        wide,
                        ..
                    } => raw.cmd_bind_index_buffer(
                        cmd,
                        self.get(buffer)?.raw,
                        offset,
                        if wide {
                            vk::IndexType::UINT32
                        } else {
                            vk::IndexType::UINT16
                        },
                    ),
                    Command::Viewport(v) => {
                        let [_, _, width, height, ..] = v;
                        empty = width <= 0.0 || height <= 0.0;
                        if !empty {
                            raw.cmd_set_viewport(cmd, 0, &[flipped(v)]);
                        }
                    }
                    Command::Scissor([x, y, width, height]) => raw.cmd_set_scissor(
                        cmd,
                        0,
                        &[vk::Rect2D {
                            offset: vk::Offset2D {
                                x: i32::try_from(x).map_err(|_| ABSENT)?,
                                y: i32::try_from(y).map_err(|_| ABSENT)?,
                            },
                            extent: vk::Extent2D { width, height },
                        }],
                    ),
                    Command::StencilReference(value) => raw.cmd_set_stencil_reference(
                        cmd,
                        vk::StencilFaceFlags::FRONT_AND_BACK,
                        value,
                    ),
                    Command::BlendConstant(c) => raw.cmd_set_blend_constants(cmd, &c),
                    Command::Draw {
                        vertices,
                        instances,
                        first_vertex,
                        first_instance,
                    } if !empty => {
                        raw.cmd_draw(cmd, vertices, instances, first_vertex, first_instance);
                    }
                    Command::DrawIndexed {
                        indices,
                        instances,
                        first_index,
                        base_vertex,
                        first_instance,
                    } if !empty => raw.cmd_draw_indexed(
                        cmd,
                        indices,
                        instances,
                        first_index,
                        base_vertex,
                        first_instance,
                    ),
                    Command::DrawIndirect(..) | Command::DrawIndexedIndirect(..) => {
                        let at = slot.checked_mul(SLOT_BYTES).ok_or(ABSENT)?;
                        slot = slot.saturating_add(1);
                        if !empty {
                            let scratch = self.get(work.clamp.ok_or(ABSENT)?.args)?.raw;
                            if matches!(command, Command::DrawIndirect(..)) {
                                raw.cmd_draw_indirect(cmd, scratch, at, 1, 16);
                            } else {
                                raw.cmd_draw_indexed_indirect(cmd, scratch, at, 1, 20);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Err(Error::Interface("a pass without its end"))
    }

    /// Discarded contents read as zero afterwards, like the reference.
    #[allow(unsafe_code)]
    fn discard_attachments(
        &self,
        recorder: &Recorder<'_>,
        textures: &mut texture::State,
        cmd: vk::CommandBuffer,
        spec: &PassSpec,
    ) -> Result<(), Error> {
        for color in spec.colors.iter().flatten().filter(|c| !c.store) {
            let target = textures.target(color.view)?;
            textures.forget(target.texture, target.mips.start, target.layers.start)?;
        }
        let Some(depth) = spec.depth else {
            return Ok(());
        };
        let target = textures.target(depth.view)?;
        let stencil = target.format.has_stencil();
        let drop_depth = depth.depth.is_some_and(|d| !d.store);
        let drop_stencil = stencil && depth.stencil.is_some_and(|s| !s.store);
        if drop_depth && (drop_stencil || !stencil) {
            return textures.forget(target.texture, target.mips.start, target.layers.start);
        }
        let mut aspects = vk::ImageAspectFlags::empty();
        if drop_depth {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if drop_stencil {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        if aspects.is_empty() {
            return Ok(());
        }
        // One aspect stays: zero the other.
        let layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        recorder.sync();
        recorder.prepare(
            textures,
            None,
            target.texture,
            target.mips.clone(),
            target.layers.clone(),
            layout,
            true,
        )?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: aspects,
            base_mip_level: target.mips.start,
            level_count: 1,
            base_array_layer: target.layers.start,
            layer_count: 1,
        };
        recorder.ready();
        // SAFETY: a live depth image in TRANSFER_DST with TRANSFER_DST usage; the range names
        // aspects and a subresource it has.
        unsafe {
            self.raw.cmd_clear_depth_stencil_image(
                cmd,
                target.image,
                layout,
                &vk::ClearDepthStencilValue::default(),
                &[range],
            );
        }
        Ok(())
    }
}

/// WebGPU's viewport in Vulkan: +Y up through a negative height.
fn flipped([x, y, width, height, near, far]: [f32; 6]) -> vk::Viewport {
    vk::Viewport {
        x,
        y: y + height,
        width,
        height: -height,
        min_depth: near,
        max_depth: far,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Loader;
    use crate::transfer::{FAILURE, Fault, texture::*};

    fn device() -> Result<Device, Error> {
        Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?
            .open()
    }

    fn target(d: &mut Device) -> Result<u64, Error> {
        d.create_texture(&TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [4, 4, 1],
            1,
            1,
            ImageUse::new(true, false, false, false, true),
        ))
    }

    fn view(d: &mut Device, texture: u64) -> Result<u64, Error> {
        d.create_texture_view(
            texture,
            &ViewSpec::new(ViewKind::D2, ViewAspect::All, [0, 1], [0, 1]),
        )
    }

    /// On a device without `imageCubeArray` neither a pipeline nor a view with an array of cubes
    /// reaches the driver (DECISIONS.md #87).
    #[test]
    #[ignore = "Vulkan hardware"]
    fn arrays_of_cubes_need_the_feature() -> Result<(), Error> {
        use crate::{AdmittedModule, BindingKind, LayoutBinding, SampleKind, Stages};
        let source = "@group(0) @binding(0) var t: texture_cube_array<f32>;
             @group(0) @binding(1) var<storage, read_write> o: vec2u;
             @compute @workgroup_size(1) fn main() { o = textureDimensions(t); }";
        let source = naga::front::wgsl::parse_str(source).map_err(|_| Error::Invalid)?;
        let module = AdmittedModule::new(&source).map_err(|_| Error::Invalid)?;
        let stage = module
            .entry(ModuleStage::Compute, "main")
            .ok_or(Error::Invalid)?;
        let mut d = device()?;
        let compute = Stages::new(true, false, false);
        let set = d.create_set_layout(&[
            LayoutBinding::resource(
                0,
                BindingKind::Texture {
                    view: ViewKind::CubeArray,
                    sample: SampleKind::Float,
                },
                compute,
            ),
            LayoutBinding::new(1, crate::BufferKind::Storage, false, compute),
        ])?;
        let layout = d.create_pipeline_layout(&[set])?;
        let texture = d.create_texture(&TextureSpec::new(
            ImageKind::D2,
            TexelFormat::Rgba8Unorm,
            [4, 4, 12],
            1,
            1,
            ImageUse::new(true, false, false, false, true),
        ))?;
        let view = ViewSpec::new(ViewKind::CubeArray, ViewAspect::All, [0, 1], [0, 12]);
        let has = d.adapter.cube_arrays();
        for offered in [false, has] {
            d.adapter.cube_array = offered;
            assert_eq!(d.adapter.cube_arrays(), offered);
            let pipeline = d.create_compute_pipeline(layout, stage.clone());
            let view = d.create_texture_view(texture, &view);
            if offered {
                pipeline?;
                view?;
            } else {
                assert!(matches!(pipeline, Err(Error::Unavailable)));
                assert!(matches!(view, Err(Error::Unavailable)));
            }
        }
        Ok(())
    }

    /// A read past the bound range of a read-only buffer gives zero or a word of the range where the
    /// device checks, and the last element where the shader does: never the neighbour's range of the buffer
    /// (DECISIONS.md #106).
    #[test]
    #[ignore = "Vulkan hardware"]
    fn no_guard_reads_another_range_of_a_buffer() -> Result<(), Error> {
        use crate::{
            AdmittedModule, BufferGuard, BufferKind, BufferUse, GroupEntry, Guards, LayoutBinding,
            Stages,
        };
        // The indices come from a buffer, so that no compiler knows them.
        let source = "struct Wide { a: vec4u, b: array<u32, 4> }
             @group(0) @binding(0) var<storage, read> range: array<u32>;
             @group(0) @binding(1) var<storage, read> wide: array<Wide>;
             @group(0) @binding(2) var<storage, read_write> o: array<vec4u, 8>;
             @compute @workgroup_size(8) fn main(@builtin(local_invocation_index) n: u32) {
                 let i = o[n].x;
                 o[n] = vec4u(range[i], wide[i].a.y, wide[i].b[i], wide[0].b[i]);
             }";
        let source = naga::front::wgsl::parse_str(source).map_err(|_| Error::Invalid)?;
        let mut d = device()?;
        println!("the device's own guard: {:?}", d.guards());
        let entries = [0, 1, 2].map(|binding| {
            let stages = Stages::new(true, false, false);
            LayoutBinding::new(binding, BufferKind::Storage, false, stages)
        });
        let set = d.create_set_layout(&entries)?;
        let layout = d.create_pipeline_layout(&[set])?;
        let loads = d.image_load_guard();
        let kernel = |d: &mut Device, buffers| {
            let module = AdmittedModule::with_guards(&source, Guards::new(loads, buffers));
            let module = module.map_err(|_| Error::Invalid)?;
            let stage = module.entry(ModuleStage::Compute, "main");
            d.create_compute_pipeline(layout, stage.ok_or(Error::Invalid)?)
        };
        // Code that leaves the check to the device is refused where that does not check.
        let checks = std::mem::replace(&mut d.adapter.robust_buffers, false);
        assert_eq!(d.guards().buffers, BufferGuard::Clamp);
        let refused = kernel(&mut d, BufferGuard::Device);
        assert!(matches!(refused, Err(Error::Unavailable)));
        d.adapter.robust_buffers = checks;

        // 256 bytes that are bound, in the middle of a buffer full of another's.
        const NEIGHBOUR: u32 = 0xdead_beef;
        let words: Vec<u32> = (0..64 * 3)
            .map(|n| match n {
                64..128 => n - 64 + 1000,
                _ => NEIGHBOUR,
            })
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let shared = d.allocate_buffer(768, BufferUse::new(true, false, false))?;
        d.write(shared, 0, &bytes)?;
        let probes = [0, 1, 3, 7, 8, 64, 1 << 30, u32::MAX];
        let mut next = 1;
        for guard in [BufferGuard::Clamp, BufferGuard::Device] {
            if guard == BufferGuard::Device && !checks {
                continue;
            }
            let kernel = kernel(&mut d, guard)?;
            let out = d.allocate_buffer(128, BufferUse::new(true, false, false))?;
            let input: Vec<u8> = probes
                .iter()
                .flat_map(|i| [*i, 0, 0, 0])
                .flat_map(u32::to_le_bytes)
                .collect();
            d.write(out, 0, &input)?;
            let group = d.create_bind_group(
                set,
                &[
                    GroupEntry::new(0, shared, 256, 256),
                    GroupEntry::new(1, shared, 256, 256),
                    GroupEntry::new(2, out, 0, 128),
                ],
            )?;
            d.record(Command::Pipeline(kernel))?;
            d.record_group(0, group, &[])?;
            d.record(Command::Dispatch([1, 1, 1]))?;
            d.submit_recorded(next)?;
            next += 1;
            let found = d.read(out, 0, 128)?;
            let found: Vec<u32> = found
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            for (index, found) in probes.iter().zip(found.as_chunks::<4>().0) {
                // Elements of one word, and of eight.
                let at = |word: u32| 1000 + word;
                let (one, wide, inner) = ((*index).min(63), (*index).min(7), (*index).min(3));
                let expected = [
                    (64, at(one)),
                    (8, at(wide * 8 + 1)),
                    // Within an element the shader clamps, whoever checks the element.
                    (8, at(wide * 8 + 4 + inner)),
                    (u32::MAX, at(4 + inner)),
                ];
                for (found, (length, clamped)) in found.iter().zip(expected) {
                    // An address may wrap at 2^32 before the device checks it, which lavapipe's
                    // does: then another word of the range is read.
                    let bare = guard == BufferGuard::Device && *index >= length;
                    let right = match length {
                        u32::MAX => *found == clamped,
                        _ if bare => *found == 0 || (1000..1064).contains(found),
                        _ => *found == clamped,
                    };
                    assert!(right, "{guard:?} at {index}: {found}, not {clamped}");
                }
            }
        }
        Ok(())
    }

    /// Conversions that a clamp or an integer proves to fit have no guard of their own, and are
    /// defined for every float (DECISIONS.md #108).
    #[test]
    #[ignore = "Vulkan hardware"]
    fn proven_conversions_are_defined_for_every_float() -> Result<(), Error> {
        use crate::{
            AdmittedModule, BufferKind, BufferUse, GroupEntry, Guards, LayoutBinding, Stages,
        };
        let source = "@group(0) @binding(0) var<storage, read_write> o: array<vec4u, 16>;
             @compute @workgroup_size(16) fn main(@builtin(local_invocation_index) n: u32) {
                 let bits = o[n].x;
                 let v = bitcast<f32>(bits);
                 let two = vec2<i32>(clamp(vec2(v, -v), vec2(-5.0), vec2(6.0)) - 0.5);
                 o[n] = vec4u(
                     u32(round(saturate(v) * 65535.0)),
                     bitcast<u32>(two.x * 256 + two.y),
                     u32(min(max(v, 3.0), 9.0) * f32(bits & 255u)),
                     bitcast<u32>(i32(max(v, 1.0))),
                 );
             }";
        let source = naga::front::wgsl::parse_str(source).map_err(|_| Error::Invalid)?;
        let mut d = device()?;
        let stages = Stages::new(true, false, false);
        let entry = LayoutBinding::new(0, BufferKind::Storage, false, stages);
        let set = d.create_set_layout(&[entry])?;
        let layout = d.create_pipeline_layout(&[set])?;
        let guards = Guards::new(d.image_load_guard(), d.guards().buffers);
        let module = AdmittedModule::with_guards(&source, guards).map_err(|_| Error::Invalid)?;
        let stage = module.entry(ModuleStage::Compute, "main");
        let kernel = d.create_compute_pipeline(layout, stage.ok_or(Error::Invalid)?)?;
        let floats = [
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            2_147_483_648.0,
            2_147_483_520.0,
            5.75,
            -4.25,
            1.0,
            0.25,
            0.0,
            -0.0,
            1e-39,
        ];
        let input: Vec<u8> = floats
            .iter()
            .flat_map(|v| [v.to_bits(), 0, 0, 0])
            .flat_map(u32::to_le_bytes)
            .collect();
        let out = d.allocate_buffer(256, BufferUse::new(true, false, false))?;
        d.write(out, 0, &input)?;
        let group = d.create_bind_group(set, &[GroupEntry::new(0, out, 0, 256)])?;
        d.record(Command::Pipeline(kernel))?;
        d.record_group(0, group, &[])?;
        d.record(Command::Dispatch([1, 1, 1]))?;
        d.submit_recorded(1)?;
        let found = d.read(out, 0, 256)?;
        for (v, found) in floats.into_iter().zip(found.as_chunks::<16>().0) {
            let found: Vec<u32> = found
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            // Rust's `max` and `min` give the other operand for a NaN, and its `as` saturates.
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::manual_clamp,
                reason = "`clamp` keeps a NaN"
            )]
            let expected = {
                let two = [v, -v].map(|v| (v.max(-5.0).min(6.0) - 0.5) as i32);
                let low = (v.to_bits() & 255) as f32;
                [
                    (v.max(0.0).min(1.0) * 65535.0).round() as u32,
                    (two[0] * 256 + two[1]).cast_unsigned(),
                    (v.max(3.0).min(9.0) * low) as u32,
                    (v.max(1.0) as i32).cast_unsigned(),
                ]
            };
            // What is left of the guards gives the largest float that fits.
            let largest = found[3] == 2_147_483_520 && v >= 2_147_483_520.0;
            assert_eq!(found[..3], expected[..3], "{v}");
            assert!(largest || found[3] == expected[3], "{v}: {}", found[3]);
        }
        Ok(())
    }

    /// The binding must hold one element of a runtime array, so that there is one to clamp to;
    /// workgroup memory starts at zero; and without robust access nothing is admitted.
    #[test]
    #[ignore = "Vulkan hardware"]
    fn admitted_modules_need_robust_access_and_one_element() -> Result<(), Error> {
        use crate::{
            AdmittedModule, BufferKind, BufferUse, GroupEntry, ImageLoadGuard, LayoutBinding,
            Stages,
        };
        let source = "struct P { head: vec4u, tail: array<vec4u> }
             @group(0) @binding(0) var<storage, read_write> p: P;
             var<workgroup> w: array<u32, 64>;
             @compute @workgroup_size(1) fn main() {
                 p.head = vec4u(arrayLength(&p.tail), w[p.head.x], 7u, 8u);
                 p.tail[p.head.x + 100u] = vec4u(9u);
             }";
        let source = naga::front::wgsl::parse_str(source).map_err(|_| Error::Invalid)?;
        let module = AdmittedModule::new(&source).map_err(|_| Error::Invalid)?;
        let stage = module
            .entry(ModuleStage::Compute, "main")
            .ok_or(Error::Invalid)?;
        let mut d = device()?;
        let set = d.create_set_layout(&[LayoutBinding::new(
            0,
            BufferKind::Storage,
            false,
            Stages::new(true, false, false),
        )])?;
        let layout = d.create_pipeline_layout(&[set])?;
        assert!(d.adapter.robust);
        d.adapter.robust = false;
        let refused = d.create_compute_pipeline(layout, stage.clone());
        assert!(matches!(refused, Err(Error::Unavailable)));
        d.adapter.robust = true;
        // Nor is code that leaves texel loads to a device which does not check them.
        let bare = AdmittedModule::with_guard(&source, ImageLoadGuard::Device);
        let bare = bare.map_err(|_| Error::Invalid)?;
        let bare = bare.entry(ModuleStage::Compute, "main");
        let bare = bare.ok_or(Error::Invalid)?;
        let checks = std::mem::replace(&mut d.adapter.robust_images, false);
        assert_eq!(d.image_load_guard(), ImageLoadGuard::Clamp);
        let refused = d.create_compute_pipeline(layout, bare.clone());
        assert!(matches!(refused, Err(Error::Unavailable)));
        d.adapter.robust_images = checks;
        let made = d.create_compute_pipeline(layout, bare);
        assert_eq!(made.is_ok(), d.image_load_guard() == ImageLoadGuard::Device);
        let kernel = d.create_compute_pipeline(layout, stage)?;
        // Only the fixed part, four bytes short of an element, one element, and one and a
        // half: the array's length is what fits, and never zero.
        let mut next = 1;
        for (size, length) in [(16, None), (28, None), (32, Some(1)), (40, Some(1))] {
            let storage = d.allocate_buffer(64, BufferUse::new(true, false, false))?;
            d.write(storage, 0, &[0xcd; 64])?;
            let group = d.create_bind_group(set, &[GroupEntry::new(0, storage, 0, size)])?;
            d.record(Command::Pipeline(kernel))?;
            d.record_group(0, group, &[])?;
            d.record(Command::Dispatch([1, 1, 1]))?;
            let done = d.submit_recorded(next);
            next += u64::from(done.is_ok());
            assert_eq!(done.is_ok(), length.is_some(), "{size}: {done:?}");
            let Some(length) = length else { continue };
            let bytes = d.read(storage, 0, 64)?;
            let found: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let old = 0xcdcd_cdcd;
            assert_eq!(
                found,
                [[length, 0, 7, 8], [9; 4], [old; 4], [old; 4]].concat()
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn compute_work_creates_no_graphics_objects() -> Result<(), Error> {
        use crate::{BufferKind, BufferUse, GroupEntry, LayoutBinding, Stages, TrustedModule};
        let mut d = device()?;
        let storage = d.allocate_buffer(16, BufferUse::new(true, false, false))?;
        let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
        let stages = Stages::new(true, false, false);
        let set = d.create_set_layout(&[
            LayoutBinding::new(0, BufferKind::Storage, false, stages),
            LayoutBinding::new(1, BufferKind::Uniform, false, stages),
        ])?;
        let layout = d.create_pipeline_layout(&[set])?;
        let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
        let kernel = d.create_compute_pipeline(layout, module)?;
        let group = d.create_bind_group(
            set,
            &[
                GroupEntry::new(0, storage, 0, 16),
                GroupEntry::new(1, params, 0, 16),
            ],
        )?;
        d.record(Command::Pipeline(kernel))?;
        d.record_group(0, group, &[])?;
        d.record(Command::Dispatch([1, 1, 1]))?;
        d.submit_recorded(1)?;
        let render = &d.dispatch.render;
        assert!(render.pipelines.is_empty() && render.passes.is_empty());
        assert!(render.frames.is_empty() && render.clamp.is_none());
        Ok(())
    }

    /// The particle vertex stage and a pipeline of it over `targets`.
    fn particle_spec(d: &mut Device) -> Result<(u64, u64), Error> {
        use crate::{BufferKind, LayoutBinding, Stages};
        let set = d.create_set_layout(&[LayoutBinding::new(
            0,
            BufferKind::Storage,
            false,
            Stages::new(false, true, false),
        )])?;
        Ok((set, d.create_pipeline_layout(&[set])?))
    }

    fn particle_pipeline(
        d: &mut Device,
        layout: u64,
        change: impl FnOnce(&mut RenderPipelineSpec<'_>),
    ) -> Result<u64, Error> {
        use crate::TrustedModule;
        let module = |name| TrustedModule::named(name).ok_or(Error::Invalid);
        let targets = [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm))];
        let mut spec = RenderPipelineSpec::new(layout, module("particleVS")?);
        spec.fragment = Some(module("particlePS")?.into());
        spec.targets = &targets;
        change(&mut spec);
        d.create_render_pipeline(&spec)
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn the_draw_scratch_cannot_be_released() -> Result<(), Error> {
        use crate::{BufferUse, GroupEntry};
        let mut d = device()?;
        let (set, layout) = particle_spec(&mut d)?;
        let pipeline = particle_pipeline(&mut d, layout, |_| {})?;
        let particles = d.allocate_buffer(16, BufferUse::new(true, false, false))?;
        let args = d.allocate_buffer(16, BufferUse::new(false, false, true))?;
        let group = d.create_bind_group(set, &[GroupEntry::new(0, particles, 0, 16)])?;
        let texture = target(&mut d)?;
        let view = view(&mut d, texture)?;
        let draw = |d: &mut Device, index| {
            let mut color = ColorAttachmentSpec::new(view);
            color.clear = Some([0.0; 4]);
            let mut pass = PassSpec::default();
            pass.colors[0] = Some(color);
            d.record_pass(&pass)?;
            d.record(Command::RenderPipeline(pipeline))?;
            d.record_group(0, group, &[])?;
            d.record(Command::DrawIndirect(args, 0))?;
            d.record(Command::EndPass)?;
            d.submit_recorded(index)
        };
        draw(&mut d, 1)?;
        let clamp = d.dispatch.render.clamp.ok_or(Error::Invalid)?;
        d.release(clamp.args);
        d.release_group(clamp.group);
        draw(&mut d, 2)
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn states_the_device_would_refuse_are_typed_errors() -> Result<(), Error> {
        let mut d = device()?;
        let (_, layout) = particle_spec(&mut d)?;
        let refused = |r: Result<u64, Error>| matches!(r, Err(Error::Interface(_)));
        assert!(refused(particle_pipeline(&mut d, layout, |s| {
            s.strip_wide = Some(false);
        })));
        assert!(refused(particle_pipeline(&mut d, layout, |s| {
            s.alpha_to_coverage = true;
        })));
        // A device with the guaranteed minimum of color attachments and small framebuffers.
        d.adapter.props.limits.max_color_attachments = 4;
        const FIVE: [Option<ColorTargetSpec>; 5] =
            [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm)); 5];
        assert!(refused(particle_pipeline(&mut d, layout, |s| {
            s.targets = &FIVE;
        })));
        let mut views = Vec::new();
        for _ in 0..5 {
            let texture = target(&mut d)?;
            views.push(view(&mut d, texture)?);
        }
        let pass_is_refused = |d: &mut Device, count: usize| -> Result<bool, Error> {
            let mut pass = PassSpec::default();
            for (slot, view) in pass.colors.iter_mut().zip(&views).take(count) {
                *slot = Some(ColorAttachmentSpec::new(*view));
            }
            d.record_pass(&pass)?;
            d.record(Command::EndPass)?;
            let next = d.submitted.saturating_add(1);
            Ok(matches!(d.submit_recorded(next), Err(Error::Interface(_))))
        };
        assert!(pass_is_refused(&mut d, 5)?);
        assert!(!pass_is_refused(&mut d, 4)?);
        let limits = d.adapter.props.limits;
        d.adapter.props.limits.max_framebuffer_width = 2;
        assert!(pass_is_refused(&mut d, 1)?);
        d.adapter.props.limits = limits;
        d.adapter.props.limits.max_framebuffer_height = 2;
        assert!(pass_is_refused(&mut d, 1)?);
        d.adapter.props.limits = limits;
        d.adapter.props.limits.max_viewport_dimensions = [2, 2];
        assert!(pass_is_refused(&mut d, 1)?);
        d.adapter.props.limits = limits;
        assert!(!pass_is_refused(&mut d, 1)?);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_device_without_full_indices_refuses_32_bit_indexed_draws() -> Result<(), Error> {
        use crate::{BufferUse, GroupEntry};
        let mut d = device()?;
        let (set, layout) = particle_spec(&mut d)?;
        let pipeline = particle_pipeline(&mut d, layout, |_| {})?;
        let particles = d.allocate_buffer(16, BufferUse::new(true, false, false))?;
        let args = d.allocate_buffer(20, BufferUse::new(false, false, true))?;
        let usage = BufferUse {
            index: true,
            ..BufferUse::default()
        };
        let index = d.allocate_buffer(16, usage)?;
        let group = d.create_bind_group(set, &[GroupEntry::new(0, particles, 0, 16)])?;
        let texture = target(&mut d)?;
        let view = view(&mut d, texture)?;
        d.adapter.full_index = false;
        for (wide, indirect) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut color = ColorAttachmentSpec::new(view);
            color.clear = Some([0.0; 4]);
            let mut pass = PassSpec::default();
            pass.colors[0] = Some(color);
            d.record_pass(&pass)?;
            d.record(Command::RenderPipeline(pipeline))?;
            d.record_group(0, group, &[])?;
            d.record(Command::IndexBuffer {
                buffer: index,
                offset: 0,
                size: 12,
                wide,
            })?;
            d.record(if indirect {
                Command::DrawIndexedIndirect(args, 0)
            } else {
                Command::DrawIndexed {
                    indices: 3,
                    instances: 1,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                }
            })?;
            d.record(Command::EndPass)?;
            let next = d.submitted.saturating_add(1);
            let got = d.submit_recorded(next);
            assert_eq!(
                matches!(got, Err(Error::Interface(_))),
                wide,
                "wide={wide} indirect={indirect}: {got:?}"
            );
            if !wide {
                got?;
            }
        }
        Ok(())
    }

    fn clear(d: &mut Device, view: u64) -> Result<(), Error> {
        let mut color = ColorAttachmentSpec::new(view);
        color.clear = Some([1.0; 4]);
        let mut pass = PassSpec::default();
        pass.colors[0] = Some(color);
        d.record_pass(&pass)?;
        d.record(Command::EndPass)
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_failed_submission_leaves_layouts_and_caches_unchanged() -> Result<(), Error> {
        let mut d = device()?;
        let texture = target(&mut d)?;
        let view = view(&mut d, texture)?;
        let state = |d: &Device| {
            (
                d.dispatch.textures.layouts(texture),
                d.dispatch.render.passes.len(),
                d.dispatch.render.frames.len(),
            )
        };
        let before = state(&d);
        clear(&mut d, view)?;
        FAILURE.set(Some(Fault::Submit));
        assert!(matches!(d.submit_recorded(1), Err(Error::Memory(0))));
        assert!(state(&d) == before);
        clear(&mut d, view)?;
        d.submit_recorded(1)?;
        assert!(state(&d) != before);
        d.poll(Some(1))?;
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn the_framebuffer_cache_is_bounded() -> Result<(), Error> {
        let mut d = device()?;
        let texture = target(&mut d)?;
        let mut views = Vec::new();
        for _ in 0..=MAX_CACHED {
            views.push(view(&mut d, texture)?);
        }
        // One submission cannot need more than the cache holds.
        for view in &views {
            clear(&mut d, *view)?;
        }
        assert!(matches!(d.submit_recorded(1), Err(Error::Interface(_))));
        assert_eq!(d.dispatch.render.frames.len(), 0);
        // One at a time the oldest makes room, waiting for it if it is in flight.
        for (index, view) in (1..).zip(&views) {
            clear(&mut d, *view)?;
            d.submit_recorded(index)?;
        }
        assert_eq!(d.dispatch.render.frames.len(), MAX_CACHED);
        d.poll(Some(views.len() as u64))?;
        Ok(())
    }
}
