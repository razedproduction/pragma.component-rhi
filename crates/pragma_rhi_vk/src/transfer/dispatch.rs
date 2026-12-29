//! Native compute translator (DECISIONS.md #53): descriptor layouts, pipeline layouts,
//! compute pipelines of registry modules, bind groups over buffers, textures and samplers,
//! and the command stream of buffer and texture copies, clears and (indirect) dispatches
//! that the facade submits. Image layouts are tracked by the texture module (#57).
//!
//! Layouts and pipelines are structural: equal requests share one object. They and the bind
//! groups live until their last handle, user and submission are gone (#72). Every object is
//! named by an id that is never reused, so a foreign or destroyed id is rejected here even
//! without the facade.
use super::jobs::{Build, Made, PipelineJob, Recipe};
use super::lifetime::{Kind, Life, Retiring, Turn};
use super::pools;
use super::render::{self, PassRecording};
use super::staging::Place;
use super::texture::{
    self, BufferLayout, ImageCopy, Recorder, SampleKind, TexelFormat, TexturePoint, ViewKind,
};
use super::timestamps;
use super::{Device, Error, IdMap, NEXT, next_id};
use crate::admit::StageModule;
use crate::registry::{Access, ModuleStage, Slot, View};
use ash::vk;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Most live descriptor set layouts, pipeline layouts, compute pipelines and render pipelines
/// per device, each counted alone (DECISIONS.md #72).
pub const MAX_OBJECTS: usize = 8192;
/// Most live bind groups per device.
pub const MAX_GROUPS: usize = 16_384;
/// Most descriptor sets in a pipeline layout (the device may allow fewer).
pub const MAX_SETS: usize = 8;
/// Most commands recorded for one submission.
pub const MAX_COMMANDS: usize = 1 << 18;
/// Most dynamic offsets recorded for one submission.
pub const MAX_OFFSETS: usize = 1 << 18;
/// Most indirect dispatches in one submission: each owns a clamped copy of its arguments.
pub const MAX_INDIRECT: usize = 256;
/// Indirect counts above this in any dimension dispatch nothing: the Vulkan-guaranteed
/// minimum of `maxComputeWorkGroupCount`, equal to the facade's limit.
pub const INDIRECT_LIMIT: u32 = 65_535;
/// Most bindings in one descriptor set layout (the device may allow fewer).
pub const MAX_BINDINGS: usize = 1000;

/// What a buffer binding holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BufferKind {
    /// A uniform buffer.
    Uniform,
    /// A storage buffer.
    Storage,
}

/// The shader stages that see a binding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Stages {
    /// The compute stage.
    pub compute: bool,
    /// The vertex stage.
    pub vertex: bool,
    /// The fragment stage.
    pub fragment: bool,
}

impl Stages {
    /// The given stages.
    pub const fn new(compute: bool, vertex: bool, fragment: bool) -> Self {
        Self {
            compute,
            vertex,
            fragment,
        }
    }
    fn flags(self) -> vk::ShaderStageFlags {
        let mut flags = vk::ShaderStageFlags::empty();
        if self.compute {
            flags |= vk::ShaderStageFlags::COMPUTE;
        }
        if self.vertex {
            flags |= vk::ShaderStageFlags::VERTEX;
        }
        if self.fragment {
            flags |= vk::ShaderStageFlags::FRAGMENT;
        }
        flags
    }
}

/// What a binding holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BindingKind {
    /// A buffer range.
    Buffer(BufferKind),
    /// A sampled texture view.
    Texture {
        /// The dimension the shader declares.
        view: ViewKind,
        /// The values it reads.
        sample: SampleKind,
    },
    /// A storage texture view of one mip, read and written.
    StorageTexture {
        /// The dimension the shader declares.
        view: ViewKind,
        /// The texel format the shader declares.
        format: TexelFormat,
    },
    /// A sampler.
    Sampler {
        /// Whether it compares depth.
        comparison: bool,
        /// Whether a sampler that filters may be bound.
        filtering: bool,
    },
}

impl BindingKind {
    /// Index of the descriptor class in the limit counters.
    const fn class(self) -> usize {
        match self {
            Self::Buffer(BufferKind::Uniform) => 0,
            Self::Buffer(BufferKind::Storage) => 1,
            Self::Texture { .. } => 2,
            Self::Sampler { .. } => 3,
            Self::StorageTexture { .. } => 4,
        }
    }
}

/// One binding of a descriptor set layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LayoutBinding {
    /// The binding number.
    pub binding: u32,
    /// What it holds.
    pub kind: BindingKind,
    /// Whether the offset is given with the group at dispatch time.
    pub dynamic: bool,
    /// The stages that see it.
    pub stages: Stages,
}

impl LayoutBinding {
    /// A buffer binding.
    pub const fn new(binding: u32, kind: BufferKind, dynamic: bool, stages: Stages) -> Self {
        Self {
            binding,
            kind: BindingKind::Buffer(kind),
            dynamic,
            stages,
        }
    }
    /// A binding of any kind, without a dynamic offset.
    pub const fn resource(binding: u32, kind: BindingKind, stages: Stages) -> Self {
        Self {
            binding,
            kind,
            dynamic: false,
            stages,
        }
    }
    fn descriptor(self) -> vk::DescriptorType {
        use BindingKind as K;
        match (self.kind, self.dynamic) {
            (K::Buffer(BufferKind::Uniform), false) => vk::DescriptorType::UNIFORM_BUFFER,
            (K::Buffer(BufferKind::Uniform), true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            (K::Buffer(BufferKind::Storage), false) => vk::DescriptorType::STORAGE_BUFFER,
            (K::Buffer(BufferKind::Storage), true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            (K::Texture { .. }, _) => vk::DescriptorType::SAMPLED_IMAGE,
            (K::StorageTexture { .. }, _) => vk::DescriptorType::STORAGE_IMAGE,
            (K::Sampler { .. }, _) => vk::DescriptorType::SAMPLER,
        }
    }
}

/// How a buffer may be used by shaders and indirect commands, besides transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct BufferUse {
    /// Bindable as a storage buffer.
    pub storage: bool,
    /// Bindable as a uniform buffer.
    pub uniform: bool,
    /// Holds indirect dispatch or draw arguments.
    pub indirect: bool,
    /// Bindable as a vertex buffer.
    pub vertex: bool,
    /// Bindable as an index buffer.
    pub index: bool,
    /// The host reads the buffer: where it can map the buffer's memory it prefers a cached
    /// type when the adapter has one.
    pub host_read: bool,
    /// The host maps the buffer: it stays in memory of the host. Every other buffer goes to
    /// memory of the device, and `write` and `read` stage where they must.
    pub mapped: bool,
}

impl BufferUse {
    /// The given usages.
    pub const fn new(storage: bool, uniform: bool, indirect: bool) -> Self {
        Self {
            storage,
            uniform,
            indirect,
            vertex: false,
            index: false,
            host_read: false,
            mapped: false,
        }
    }
}

/// What a bind group binds at one binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum GroupResource {
    /// A range of a buffer.
    Buffer {
        /// The buffer's id.
        buffer: u64,
        /// Start of the range; with a dynamic binding, the base the dynamic offset is added to.
        offset: u64,
        /// Length of the range, not zero.
        size: u64,
    },
    /// A texture view's id.
    View(u64),
    /// A sampler's id.
    Sampler(u64),
}

/// One resource of a bind group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GroupEntry {
    /// The binding number.
    pub binding: u32,
    /// What is bound there.
    pub resource: GroupResource,
}

impl GroupEntry {
    /// A buffer range at a binding.
    pub const fn new(binding: u32, buffer: u64, offset: u64, size: u64) -> Self {
        Self {
            binding,
            resource: GroupResource::Buffer {
                buffer,
                offset,
                size,
            },
        }
    }
    /// A texture view at a binding.
    pub const fn view(binding: u32, view: u64) -> Self {
        Self {
            binding,
            resource: GroupResource::View(view),
        }
    }
    /// A sampler at a binding.
    pub const fn sampler(binding: u32, sampler: u64) -> Self {
        Self {
            binding,
            resource: GroupResource::Sampler(sampler),
        }
    }
}

/// One queue command. Ids come from the device that submits them; the dynamic offsets of a
/// group command are a range of the offsets table passed with the stream.
/// ```
/// use pragma_rhi_vk::Command;
/// let commands = [Command::Clear(1, 0, 16), Command::Dispatch([1, 1, 1])];
/// assert_eq!(commands.len(), 2);
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Command {
    /// Source, source offset, destination, destination offset, bytes.
    Copy(u64, u64, u64, u64, u64),
    /// Destination, offset, bytes.
    Clear(u64, u64, u64),
    /// Binds a compute pipeline.
    Pipeline(u64),
    /// Binds a group at a set index with dynamic offsets `offsets[first..first + count]`, in
    /// binding order.
    Group {
        /// Set index.
        index: u32,
        /// The group's id.
        group: u64,
        /// First offset in the offsets table of the stream.
        first: u32,
        /// One offset per dynamic binding of the group's layout.
        count: u32,
    },
    /// Dispatches workgroups.
    Dispatch([u32; 3]),
    /// Dispatches with counts read from a buffer: id and offset of three words. The words
    /// are copied and any count above [`INDIRECT_LIMIT`] turns the whole dispatch into
    /// (0, 0, 0) on the device before it runs (DECISIONS.md #53).
    DispatchIndirect(u64, u64),
    /// Copies buffer rows into a texture. Width and height are block aligned texels, the
    /// third size is layers or depth slices.
    ToTexture {
        /// Source buffer.
        src: u64,
        /// Where its rows lie.
        layout: BufferLayout,
        /// Destination.
        dst: TexturePoint,
        /// Width, height, layers or slices.
        size: [u32; 3],
    },
    /// Copies a texture region into buffer rows.
    FromTexture {
        /// Source.
        src: TexturePoint,
        /// Destination buffer.
        dst: u64,
        /// Where its rows lie.
        layout: BufferLayout,
        /// Width, height, layers or slices.
        size: [u32; 3],
    },
    /// Copies between textures of one format and dimensionality.
    CopyTexture {
        /// Source.
        src: TexturePoint,
        /// Destination.
        dst: TexturePoint,
        /// Width, height, layers or slices.
        size: [u32; 3],
    },
    /// Starts the pass [`Device::record_pass`] described; made by that method.
    BeginPass(u32),
    /// Ends the pass.
    EndPass,
    /// Writes query `query` of timestamp slot `slot`, outside a pass. An even query goes
    /// ahead of the work it times, the odd one after it.
    Timestamp {
        /// The slot, below the count given to [`Device::enable_timestamps`].
        slot: u32,
        /// The query, below the count given there; written once per stream.
        query: u32,
    },
    /// Binds a render pipeline. This and the following commands run inside a pass.
    RenderPipeline(u64),
    /// Binds a range of a buffer to a vertex slot.
    VertexBuffer {
        /// The slot.
        slot: u32,
        /// The buffer's id.
        buffer: u64,
        /// Start of the range, a multiple of 4.
        offset: u64,
        /// Length of the range.
        size: u64,
    },
    /// Binds the index buffer.
    IndexBuffer {
        /// The buffer's id.
        buffer: u64,
        /// Start of the range, a multiple of the index size.
        offset: u64,
        /// Length of the range.
        size: u64,
        /// 32-bit indices instead of 16-bit.
        wide: bool,
    },
    /// x, y, width, height, near, far with +Y up, as WebGPU's viewport.
    Viewport([f32; 6]),
    /// x, y, width, height from the top left, inside the attachments.
    Scissor([u32; 4]),
    /// The stencil reference of both faces.
    StencilReference(u32),
    /// The blend constant.
    BlendConstant([f32; 4]),
    /// A draw. Every vertex and instance must lie inside the bound buffers.
    Draw {
        /// Vertices per instance.
        vertices: u32,
        /// Instances.
        instances: u32,
        /// First vertex.
        first_vertex: u32,
        /// First instance.
        first_instance: u32,
    },
    /// An indexed draw. Index ranges are checked; index values are covered by the device's
    /// robust buffer access.
    DrawIndexed {
        /// Indices per instance.
        indices: u32,
        /// Instances.
        instances: u32,
        /// First index.
        first_index: u32,
        /// Added to every index.
        base_vertex: i32,
        /// First instance.
        first_instance: u32,
    },
    /// A draw with four words read from a buffer: id and offset. Arguments that would leave
    /// a bound buffer, or a first instance other than 0, draw nothing (DECISIONS.md #60).
    DrawIndirect(u64, u64),
    /// The indexed form, five words.
    DrawIndexedIndirect(u64, u64),
}

/// The bind groups set while a stream is walked: group id and dynamic offsets per set.
pub(super) type Bound<'a> = [Option<(u64, &'a [u32])>; MAX_SETS];

/// The graphics sets a command buffer has bound, and the pipeline layout they were bound with.
#[derive(Default)]
pub(super) struct BoundSets<'a> {
    layout: Option<u64>,
    sets: Bound<'a>,
}

impl Command {
    /// The texture copy of the command, if it is one.
    fn image_copy(&self) -> Option<ImageCopy> {
        match *self {
            Self::ToTexture {
                src,
                layout,
                dst,
                size,
            } => Some(ImageCopy::FromBuffer(src, layout, dst, size)),
            Self::FromTexture {
                src,
                dst,
                layout,
                size,
            } => Some(ImageCopy::ToBuffer(src, dst, layout, size)),
            Self::CopyTexture { src, dst, size } => Some(ImageCopy::Between(src, dst, size)),
            _ => None,
        }
    }
}

/// What the device allows layouts to declare, from `VkPhysicalDeviceLimits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ComputeLimits {
    /// Descriptor sets in a pipeline layout.
    pub bound_sets: u32,
    /// Uniform buffers visible to one stage, dynamic included.
    pub stage_uniform: u32,
    /// Storage buffers visible to one stage, dynamic included.
    pub stage_storage: u32,
    /// Resources of every kind visible to one stage.
    pub stage_resources: u32,
    /// Uniform buffers in a pipeline layout, dynamic included.
    pub layout_uniform: u32,
    /// Dynamic uniform buffers in a pipeline layout.
    pub layout_uniform_dynamic: u32,
    /// Storage buffers in a pipeline layout, dynamic included.
    pub layout_storage: u32,
    /// Dynamic storage buffers in a pipeline layout.
    pub layout_storage_dynamic: u32,
    /// Sampled images visible to one stage.
    pub stage_sampled: u32,
    /// Samplers visible to one stage.
    pub stage_samplers: u32,
    /// Storage images visible to one stage.
    pub stage_storage_images: u32,
    /// Sampled images in a pipeline layout.
    pub layout_sampled: u32,
    /// Samplers in a pipeline layout.
    pub layout_samplers: u32,
    /// Storage images in a pipeline layout.
    pub layout_storage_images: u32,
}

impl ComputeLimits {
    pub(super) fn from_vk(l: &vk::PhysicalDeviceLimits) -> Self {
        Self {
            bound_sets: l.max_bound_descriptor_sets,
            stage_uniform: l.max_per_stage_descriptor_uniform_buffers,
            stage_storage: l.max_per_stage_descriptor_storage_buffers,
            stage_resources: l.max_per_stage_resources,
            layout_uniform: l.max_descriptor_set_uniform_buffers,
            layout_uniform_dynamic: l.max_descriptor_set_uniform_buffers_dynamic,
            layout_storage: l.max_descriptor_set_storage_buffers,
            layout_storage_dynamic: l.max_descriptor_set_storage_buffers_dynamic,
            stage_sampled: l.max_per_stage_descriptor_sampled_images,
            stage_samplers: l.max_per_stage_descriptor_samplers,
            stage_storage_images: l.max_per_stage_descriptor_storage_images,
            layout_sampled: l.max_descriptor_set_sampled_images,
            layout_samplers: l.max_descriptor_set_samplers,
            layout_storage_images: l.max_descriptor_set_storage_images,
        }
    }

    /// Checks the descriptor sets of one pipeline layout (or one set layout alone, as a
    /// lower bound) against the device before Vulkan sees them.
    pub fn check(&self, sets: &[&[LayoutBinding]]) -> Result<(), Error> {
        let most_sets = usize::try_from(self.bound_sets)
            .unwrap_or(usize::MAX)
            .min(MAX_SETS);
        if sets.len() > most_sets {
            return Err(Error::Layout("more descriptor sets than the device binds"));
        }
        // Descriptor classes: uniform, storage, sampled image, sampler, storage image.
        let mut total = [0u64; 5];
        let mut dynamic = [0u64; 5];
        // Per stage: compute, vertex, fragment.
        let mut stage = [[0u64; 5]; 3];
        for binding in sets.iter().flat_map(|set| set.iter()) {
            let class = binding.kind.class();
            let add = |counts: &mut [u64; 5], n: u64| {
                if let Some(count) = counts.get_mut(class) {
                    *count = count.saturating_add(n);
                }
            };
            add(&mut total, 1);
            add(&mut dynamic, u64::from(binding.dynamic));
            let seen = [
                binding.stages.compute,
                binding.stages.vertex,
                binding.stages.fragment,
            ];
            for (counts, on) in stage.iter_mut().zip(seen) {
                add(counts, u64::from(on));
            }
        }
        let over = |counts: [u64; 5], limits: [u32; 5]| {
            counts
                .iter()
                .zip(limits)
                .any(|(n, max)| *n > u64::from(max))
        };
        let layout = [
            self.layout_uniform,
            self.layout_storage,
            self.layout_sampled,
            self.layout_samplers,
            self.layout_storage_images,
        ];
        let [uniform_dynamic, storage_dynamic, ..] = dynamic;
        if over(total, layout)
            || uniform_dynamic > u64::from(self.layout_uniform_dynamic)
            || storage_dynamic > u64::from(self.layout_storage_dynamic)
        {
            return Err(Error::Layout(
                "more descriptors than the device allows in a layout",
            ));
        }
        let per_stage = [
            self.stage_uniform,
            self.stage_storage,
            self.stage_sampled,
            self.stage_samplers,
            self.stage_storage_images,
        ];
        for counts in stage {
            // Samplers are not resources in `maxPerStageResources`.
            let [u, s, t, _, i] = counts;
            let resources = u.saturating_add(s).saturating_add(t).saturating_add(i);
            if over(counts, per_stage) || resources > u64::from(self.stage_resources) {
                return Err(Error::Layout(
                    "more descriptors than the device allows per stage",
                ));
            }
        }
        Ok(())
    }
}

struct SetLayout {
    raw: vk::DescriptorSetLayout,
    /// By binding number; shared with the key that finds the layout.
    bindings: Arc<[LayoutBinding]>,
    dynamic: usize,
    life: Life,
}

impl SetLayout {
    /// The descriptors of one set by type.
    fn descriptors(&self) -> impl Iterator<Item = (vk::DescriptorType, u32)> + '_ {
        DESCRIPTOR_TYPES.into_iter().map(|ty| {
            let of_type = self.bindings.iter().filter(|b| b.descriptor() == ty);
            (ty, u32::try_from(of_type.count()).unwrap_or(u32::MAX))
        })
    }
}

struct PipelineLayout {
    raw: vk::PipelineLayout,
    sets: Arc<[u64]>,
    life: Life,
}

struct Pipeline {
    made: Made,
    layout: u64,
    module: StageModule,
    life: Life,
}

struct Group {
    /// The block of [`pools::Pools`] its set belongs to.
    block: u64,
    set: vk::DescriptorSet,
    layout: u64,
    /// One for each binding of the layout, in its order: by binding number.
    entries: Vec<GroupEntry>,
    life: Life,
}

impl Group {
    /// The entry at `binding`.
    fn entry(&self, binding: u32) -> Option<&GroupEntry> {
        self.entries
            .binary_search_by_key(&binding, |e| e.binding)
            .ok()
            .and_then(|at| self.entries.get(at))
    }
}

/// Bytes of the private indirect scratch: MAX_INDIRECT triples of three words.
const SCRATCH_BYTES: u64 = 3072;

/// The CPU time of an accepted stream; see [`Device::submit_times`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SubmitTimes {
    /// Recording the checked stream into a command buffer.
    pub record: Duration,
    /// The call that hands the command buffer to the queue.
    pub queue: Duration,
}

/// The device's compute translator state.
#[derive(Default)]
pub(super) struct State {
    set_layouts: IdMap<SetLayout>,
    set_keys: HashMap<Arc<[LayoutBinding]>, u64>,
    pipeline_layouts: IdMap<PipelineLayout>,
    layout_keys: HashMap<Arc<[u64]>, u64>,
    pipelines: IdMap<Pipeline>,
    pipeline_keys: HashMap<(u64, StageModule), u64>,
    groups: IdMap<Group>,
    /// The descriptor sets of groups.
    pools: pools::Pools,
    /// Unused pipelines and groups by the submission they wait for.
    retiring: Retiring,
    /// The scratch of indirect dispatches, created at the first one.
    clamp: Option<Clamp>,
    /// Recorded stream (reused, bounded by MAX_COMMANDS and MAX_OFFSETS).
    commands: Vec<Command>,
    offsets: Vec<u32>,
    /// Textures, views, samplers and their tracked layouts.
    pub(super) textures: texture::State,
    /// Render pipelines, passes and framebuffers.
    pub(super) render: render::State,
    /// Timestamp query pools.
    pub(super) timing: timestamps::State,
    times: SubmitTimes,
}

/// What clamping indirect arguments owns: a private buffer of MAX_INDIRECT triples, a group
/// over it and the reviewed `clampargs` pipeline.
#[derive(Clone, Copy)]
struct Clamp {
    args: u64,
    group: u64,
    pipeline: u64,
}

/// The tables with a live limit.
#[derive(Clone, Copy, Debug)]
pub(super) enum Table {
    SetLayouts,
    PipelineLayouts,
    Compute,
    Render,
    Groups,
}

impl Table {
    /// The limit's name and value.
    const fn limit(self) -> (&'static str, usize) {
        match self {
            Self::SetLayouts => ("live_bind_group_layouts", MAX_OBJECTS),
            Self::PipelineLayouts => ("live_pipeline_layouts", MAX_OBJECTS),
            Self::Compute => ("live_compute_pipelines", MAX_OBJECTS),
            Self::Render => ("live_render_pipelines", MAX_OBJECTS),
            Self::Groups => ("live_bind_groups", MAX_GROUPS),
        }
    }

    /// The retiring objects whose end frees a place in the table.
    const fn freed_by(self) -> &'static [Kind] {
        match self {
            Self::SetLayouts => &[Kind::Group, Kind::Compute, Kind::Render],
            Self::PipelineLayouts => &[Kind::Compute, Kind::Render],
            Self::Compute => &[Kind::Compute],
            Self::Render => &[Kind::Render],
            Self::Groups => &[Kind::Group],
        }
    }
}

/// A Vulkan object nothing needs any more.
enum Idle {
    SetLayout(vk::DescriptorSetLayout),
    PipelineLayout(vk::PipelineLayout),
    Pipeline(vk::Pipeline),
    /// A pool whose sets no group has.
    Pool(vk::DescriptorPool),
}

impl Idle {
    #[allow(unsafe_code)]
    fn destroy(self, r: &ash::Device) {
        // SAFETY: made only by `State`'s `free_*` methods, from an object of this device that
        // just left its table, so it is destroyed once. It had no handle and no user, and every
        // submission that names it, or for a layout its last user, has completed.
        unsafe {
            match self {
                Self::SetLayout(raw) => r.destroy_descriptor_set_layout(raw, None),
                Self::PipelineLayout(raw) => r.destroy_pipeline_layout(raw, None),
                Self::Pipeline(raw) => r.destroy_pipeline(raw, None),
                Self::Pool(raw) => r.destroy_descriptor_pool(raw, None),
            }
        }
    }
}

/// Lifetimes (DECISIONS.md #72).
impl State {
    /// Live objects of a table, the retiring included.
    fn len(&self, table: Table) -> usize {
        match table {
            Table::SetLayouts => self.set_layouts.len(),
            Table::PipelineLayouts => self.pipeline_layouts.len(),
            Table::Compute => self.pipelines.len(),
            Table::Render => self.render.pipeline_count(),
            Table::Groups => self.groups.len(),
        }
    }

    /// Room in the queue for one more pipeline or group than there are.
    pub(super) fn reserve_retirement(&mut self) -> Result<(), Error> {
        let queued = [Table::Compute, Table::Render, Table::Groups]
            .into_iter()
            .fold(1usize, |n, table| n.saturating_add(self.len(table)));
        self.retiring.reserve(queued)
    }

    /// The life of a pipeline or group.
    fn life(&mut self, kind: Kind, id: u64) -> Option<&mut Life> {
        match kind {
            Kind::Group => self.groups.get_mut(&id).map(|g| &mut g.life),
            Kind::Compute => self.pipelines.get_mut(&id).map(|p| &mut p.life),
            Kind::Render => self.render.pipeline_life(id),
        }
    }

    /// Gives back a handle of a pipeline or group. Nothing happens to a stale id.
    fn release(&mut self, kind: Kind, id: u64) {
        let Some(life) = self.life(kind, id) else {
            return;
        };
        life.release();
        if life.enqueue() {
            let last = life.last;
            self.retiring.push(last, kind, id);
        }
    }

    /// A job no longer needs the pipeline it compiled.
    fn job_ended(&mut self, kind: Kind, id: u64) {
        if let Some(life) = self.life(kind, id) {
            life.let_go();
            if life.enqueue() {
                let last = life.last;
                self.retiring.push(last, kind, id);
            }
        }
    }

    /// Destroys the unused pipelines and groups whose submissions are among those up to
    /// `completed`, and the layouts only they used.
    fn retire(&mut self, r: &ash::Device, completed: u64) {
        while let Some((kind, id)) = self.retiring.due(completed) {
            match self.life(kind, id).map(|life| life.turn(completed)) {
                Some(Turn::Free) => match kind {
                    Kind::Group => {
                        if let Some(group) = self.groups.remove(&id) {
                            if let Some(pool) = self.pools.give(group.block, group.set) {
                                Idle::Pool(pool).destroy(r);
                            }
                            self.leave_set_layout(r, group.layout);
                        }
                    }
                    Kind::Compute => {
                        if let Some(pipeline) = self.pipelines.remove(&id) {
                            // A failed one may have a successor.
                            let key = (pipeline.layout, pipeline.module);
                            if self.pipeline_keys.get(&key) == Some(&id) {
                                self.pipeline_keys.remove(&key);
                            }
                            // Every job of it has ended, so what it made was settled.
                            if let Some(raw) = pipeline.made.ready() {
                                Idle::Pipeline(raw).destroy(r);
                            }
                            self.leave_pipeline_layout(r, pipeline.layout);
                        }
                    }
                    Kind::Render => {
                        if let Some((raw, layout)) = self.render.remove_pipeline(id) {
                            if let Some(raw) = raw {
                                Idle::Pipeline(raw).destroy(r);
                            }
                            self.leave_pipeline_layout(r, layout);
                        }
                    }
                },
                // The place it came from is still reserved.
                Some(Turn::Wait(last)) => self.retiring.push(last, kind, id),
                Some(Turn::Keep) | None => {}
            }
        }
    }

    /// A pipeline over the layout is gone.
    fn leave_pipeline_layout(&mut self, r: &ash::Device, id: u64) {
        if let Some(layout) = self.pipeline_layouts.get_mut(&id) {
            layout.life.let_go();
        }
        self.free_pipeline_layout(r, id);
    }

    /// A pipeline layout or bind group over the set layout is gone.
    fn leave_set_layout(&mut self, r: &ash::Device, id: u64) {
        if let Some(layout) = self.set_layouts.get_mut(&id) {
            layout.life.let_go();
        }
        self.free_set_layout(r, id);
    }

    /// Destroys the layout if nothing needs it. Its users stay until their submissions have
    /// completed, so none is left that names it.
    fn free_pipeline_layout(&mut self, r: &ash::Device, id: u64) {
        if !self
            .pipeline_layouts
            .get(&id)
            .is_some_and(|l| l.life.unused())
        {
            return;
        }
        if let Some(layout) = self.pipeline_layouts.remove(&id) {
            self.layout_keys.remove(&layout.sets);
            Idle::PipelineLayout(layout.raw).destroy(r);
            for set in layout.sets.iter() {
                self.leave_set_layout(r, *set);
            }
        }
    }

    /// The same for a set layout.
    fn free_set_layout(&mut self, r: &ash::Device, id: u64) {
        if !self.set_layouts.get(&id).is_some_and(|l| l.life.unused()) {
            return;
        }
        if let Some(layout) = self.set_layouts.remove(&id) {
            self.set_keys.remove(&layout.bindings);
            // Without groups all its sets are free.
            while let Some(pool) = self.pools.strip(id) {
                Idle::Pool(pool).destroy(r);
            }
            Idle::SetLayout(layout.raw).destroy(r);
        }
    }

    /// A set layout the caller holds a handle to.
    fn named_set_layout(layouts: &IdMap<SetLayout>, id: u64) -> Result<&SetLayout, Error> {
        layouts
            .get(&id)
            .filter(|l| l.life.named())
            .ok_or(Error::ForeignOwner)
    }

    /// Refuses a pipeline layout the caller holds no handle to.
    pub(super) fn check_named_layout(&self, id: u64) -> Result<(), Error> {
        self.pipeline_layouts
            .get(&id)
            .filter(|l| l.life.named())
            .map(|_| ())
            .ok_or(Error::ForeignOwner)
    }

    /// One more pipeline is made over the layout.
    pub(super) fn hold_pipeline_layout(&mut self, id: u64) {
        if let Some(layout) = self.pipeline_layouts.get_mut(&id) {
            layout.life.hold();
        }
    }

    fn hold_set_layout(&mut self, id: u64) {
        if let Some(layout) = self.set_layouts.get_mut(&id) {
            layout.life.hold();
        }
    }

    /// Marks a private group as used by submission `index`.
    fn used_group(&mut self, id: u64, index: u64) {
        if let Some(group) = self.groups.get_mut(&id) {
            group.life.last = index;
        }
    }
}

#[cfg(test)]
impl State {
    /// Objects per table: set layouts, pipeline layouts, compute and render pipelines, groups.
    pub(super) fn live(&self) -> [usize; 5] {
        [
            Table::SetLayouts,
            Table::PipelineLayouts,
            Table::Compute,
            Table::Render,
            Table::Groups,
        ]
        .map(|table| self.len(table))
    }

    /// Descriptor pools, and the sets in them no group has.
    pub(super) fn pools(&self) -> (usize, usize) {
        self.pools.count()
    }

    /// The descriptor set of a group.
    pub(super) fn set_of(&self, group: u64) -> Option<vk::DescriptorSet> {
        self.groups.get(&group).map(|g| g.set)
    }

    pub(super) fn group_ids(&self) -> impl Iterator<Item = u64> + '_ {
        self.groups.keys().copied()
    }
}

impl State {
    /// Whether the id is a private buffer of the translator, which `release` must not free.
    pub(super) fn is_scratch(&self, id: u64) -> bool {
        self.clamp.is_some_and(|c| c.args == id)
            || self.render.clamp.is_some_and(|c| c.args == id)
            || self.textures.zero == Some(id)
    }

    pub(super) fn raw_layout(&self, id: u64) -> Result<vk::PipelineLayout, Error> {
        self.pipeline_layouts
            .get(&id)
            .map(|l| l.raw)
            .ok_or(Error::ForeignOwner)
    }

    /// The Vulkan objects of a private kernel and its group.
    pub(super) fn clamp_binding(
        &self,
        pipeline: u64,
        group: u64,
    ) -> Result<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSet), Error> {
        let pipeline = self.pipelines.get(&pipeline).ok_or(Error::ForeignOwner)?;
        let group = self.groups.get(&group).ok_or(Error::ForeignOwner)?;
        let raw = pipeline.made.ready().ok_or(Error::ForeignOwner)?;
        Ok((raw, self.raw_layout(pipeline.layout)?, group.set))
    }

    /// Records a group command into the bound sets.
    pub(super) fn bind<'a>(
        &self,
        bound: &mut Bound<'a>,
        index: u32,
        group: u64,
        offsets: &'a [u32],
        first: u32,
        count: u32,
    ) -> Result<(), Error> {
        let slot = usize::try_from(index)
            .ok()
            .and_then(|i| bound.get_mut(i))
            .ok_or(Error::Interface("a group set index beyond the layout"))?;
        self.groups
            .get(&group)
            .filter(|g| g.life.named())
            .ok_or(Error::ForeignOwner)?;
        *slot = Some((group, slice_of(offsets, first, count)?));
        Ok(())
    }

    /// The view bound where a module's slot reads.
    pub(super) fn bound_view(
        &self,
        sets: usize,
        bound: &Bound<'_>,
        slot: &Slot,
    ) -> Result<u64, Error> {
        usize::try_from(slot.set)
            .ok()
            .filter(|i| *i < sets)
            .and_then(|i| bound.get(i).copied().flatten())
            .and_then(|(id, _)| self.groups.get(&id))
            .and_then(|g| g.entry(slot.binding))
            .and_then(|e| match e.resource {
                GroupResource::View(view) => Some(view),
                _ => None,
            })
            .ok_or(Error::Interface("a module's texture is not bound"))
    }

    /// Binds the sets of `layout` from `bound` for graphics, leaving out those that `current`
    /// already holds. Vulkan keeps a bound set while later sets are bound with the same
    /// pipeline layout; another layout starts over.
    ///
    /// # Safety
    /// `cmd` is recording and `bound` was checked against `layout` for this draw. Every
    /// graphics set of `cmd` since `current` was empty was bound by this method with it.
    #[allow(unsafe_code)]
    pub(super) unsafe fn bind_sets<'a>(
        &self,
        raw: &ash::Device,
        cmd: vk::CommandBuffer,
        current: &mut BoundSets<'a>,
        layout: u64,
        bound: &Bound<'a>,
    ) -> Result<(), Error> {
        if current.layout != Some(layout) {
            *current = BoundSets {
                layout: Some(layout),
                sets: Bound::default(),
            };
        } else if current.sets == *bound {
            return Ok(());
        }
        let layout = self
            .pipeline_layouts
            .get(&layout)
            .ok_or(Error::ForeignOwner)?;
        for ((wanted, has), set_index) in bound
            .iter()
            .zip(&mut current.sets)
            .take(layout.sets.len())
            .zip(0u32..)
        {
            let (id, offsets) =
                wanted.ok_or(Error::Interface("a bind group of the pipeline is not set"))?;
            if *has == *wanted {
                continue;
            }
            let group = self.groups.get(&id).ok_or(Error::ForeignOwner)?;
            // SAFETY: per the contract: the set matches the layout at this index and has one
            // offset per dynamic binding.
            unsafe {
                raw.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    layout.raw,
                    set_index,
                    &[group.set],
                    offsets,
                );
            }
            *has = *wanted;
        }
        Ok(())
    }
}

impl State {
    #[allow(unsafe_code)]
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        // SAFETY: called once during exclusive teardown after the device drained, so no
        // submission uses these handles. Each handle was created by this device and is
        // removed from its table here, so it is destroyed exactly once.
        unsafe {
            for pool in self.pools.drain() {
                r.destroy_descriptor_pool(pool, None);
            }
            for (_, mut pipeline) in self.pipelines.drain() {
                // Jobs have left the driver, but the device may not have heard of all.
                pipeline.made.settle();
                r.destroy_pipeline(pipeline.made.ready().unwrap_or_default(), None);
            }
            for (_, layout) in self.pipeline_layouts.drain() {
                r.destroy_pipeline_layout(layout.raw, None);
            }
            for (_, layout) in self.set_layouts.drain() {
                r.destroy_descriptor_set_layout(layout.raw, None);
            }
        }
        self.render.destroy(r);
        self.textures.destroy(r);
        self.timing.destroy(r);
        self.groups.clear();
        self.set_keys.clear();
        self.layout_keys.clear();
        self.pipeline_keys.clear();
    }
}

fn aligned(offset: u64, alignment: u64) -> bool {
    alignment == 0 || offset.checked_rem(alignment) == Some(0)
}

impl Device {
    /// Create a zeroed buffer that shaders and indirect commands may use. Ids are never
    /// recycled; destroying it waits for its last submission.
    pub fn allocate_buffer(&mut self, size: u64, usage: BufferUse) -> Result<u64, Error> {
        let mut flags = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        if usage.storage {
            flags |= vk::BufferUsageFlags::STORAGE_BUFFER;
        }
        if usage.uniform {
            flags |= vk::BufferUsageFlags::UNIFORM_BUFFER;
        }
        if usage.indirect {
            flags |= vk::BufferUsageFlags::INDIRECT_BUFFER;
        }
        if usage.vertex {
            flags |= vk::BufferUsageFlags::VERTEX_BUFFER;
        }
        if usage.index {
            flags |= vk::BufferUsageFlags::INDEX_BUFFER;
        }
        let host_read = usage.host_read;
        let place = if usage.mapped {
            Place::Mapped {
                non_coherent: false,
                host_read,
            }
        } else {
            Place::Unmapped { host_read }
        };
        self.allocate_flags(size, flags, place).map(|(id, _)| id)
    }

    /// Makes sure `table` takes one more object. A full table first gives up what completed
    /// submissions have left unused, then waits for the oldest submission that keeps an unused
    /// object. If all of them are in use, it is a [`Error::Limit`]. Not under the queue's lock:
    /// waiting takes it.
    pub(super) fn make_space(&mut self, table: Table) -> Result<(), Error> {
        let (limit, max) = table.limit();
        if self.dispatch.len(table) < max {
            return Ok(());
        }
        self.poll(None)?;
        while self.dispatch.len(table) >= max {
            let Some(last) = self.dispatch.retiring.oldest(table.freed_by()) else {
                return Err(Error::Limit {
                    limit,
                    requested: (max as u64).saturating_add(1),
                    max: max as u64,
                });
            };
            self.poll(Some(last))?;
        }
        Ok(())
    }

    /// A descriptor set layout. Equal layouts share one id, and every creation is released on
    /// its own with [`Device::release_set_layout`]. Bindings must be unique; there may be none,
    /// which leaves a gap between the sets of a pipeline layout.
    #[allow(unsafe_code)]
    pub fn create_set_layout(&mut self, bindings: &[LayoutBinding]) -> Result<u64, Error> {
        self.run(|d| {
            let most = usize::try_from(d.adapter.max_set)
                .unwrap_or(usize::MAX)
                .min(MAX_BINDINGS);
            if bindings.len() > most {
                return Err(Error::Layout(
                    "a set layout has at most 1000 bindings, within what the device takes",
                ));
            }
            let mut key = Vec::new();
            key.try_reserve_exact(bindings.len())
                .map_err(|_| Error::Memory(0))?;
            key.extend_from_slice(bindings);
            key.sort_by_key(|b| b.binding);
            if key.windows(2).any(|w| {
                w.first()
                    .zip(w.get(1))
                    .is_some_and(|(a, b)| a.binding == b.binding)
            }) || key
                .iter()
                .any(|b| !b.stages.compute && !b.stages.vertex && !b.stages.fragment)
            {
                return Err(Error::Layout(
                    "duplicate binding numbers or a binding without stage",
                ));
            }
            if key
                .iter()
                .any(|b| b.dynamic && !matches!(b.kind, BindingKind::Buffer(_)))
            {
                return Err(Error::Layout("only buffers take dynamic offsets"));
            }
            ComputeLimits::from_vk(&d.adapter.props.limits).check(&[&key])?;
            if let Some(id) = d.dispatch.set_keys.get(key.as_slice()).copied()
                && let Some(layout) = d.dispatch.set_layouts.get_mut(&id)
            {
                layout.life.acquire();
                return Ok(id);
            }
            d.make_space(Table::SetLayouts)?;
            d.dispatch
                .set_layouts
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            d.dispatch
                .set_keys
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            let raw_bindings: Vec<_> = key
                .iter()
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b.binding)
                        .descriptor_type(b.descriptor())
                        .descriptor_count(1)
                        .stage_flags(b.stages.flags())
                })
                .collect();
            // SAFETY: valid distinct bindings with one descriptor each; the borrowed array
            // lives through the call and the layout is owned by this device.
            let raw = unsafe {
                d.raw.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&raw_bindings),
                    None,
                )
            }?;
            let dynamic = key.iter().filter(|b| b.dynamic).count();
            let bindings: Arc<[LayoutBinding]> = key.into();
            d.dispatch.set_keys.insert(Arc::clone(&bindings), id);
            d.dispatch.set_layouts.insert(
                id,
                SetLayout {
                    raw,
                    bindings,
                    dynamic,
                    life: Life::new(),
                },
            );
            Ok(id)
        })
    }

    /// A pipeline layout over descriptor set layouts, in set order. Equal layouts share an id,
    /// and every creation is released on its own with [`Device::release_pipeline_layout`]. The
    /// set layouts may be released before it.
    #[allow(unsafe_code)]
    pub fn create_pipeline_layout(&mut self, sets: &[u64]) -> Result<u64, Error> {
        self.run(|d| {
            let limits = ComputeLimits::from_vk(&d.adapter.props.limits);
            let mut raw_sets = Vec::new();
            raw_sets
                .try_reserve_exact(sets.len())
                .map_err(|_| Error::Memory(0))?;
            for set in sets {
                raw_sets.push(State::named_set_layout(&d.dispatch.set_layouts, *set)?.raw);
            }
            let mut tables = Vec::new();
            tables
                .try_reserve_exact(sets.len())
                .map_err(|_| Error::Memory(0))?;
            for set in sets {
                tables.push(&*State::named_set_layout(&d.dispatch.set_layouts, *set)?.bindings);
            }
            limits.check(&tables)?;
            if let Some(id) = d.dispatch.layout_keys.get(sets).copied()
                && let Some(layout) = d.dispatch.pipeline_layouts.get_mut(&id)
            {
                layout.life.acquire();
                return Ok(id);
            }
            d.make_space(Table::PipelineLayouts)?;
            d.dispatch
                .pipeline_layouts
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            d.dispatch
                .layout_keys
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            // SAFETY: the set layouts were just looked up in this device's live table and
            // outlive the pipeline layout; the borrowed array lives through the call.
            let raw = unsafe {
                d.raw.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&raw_sets),
                    None,
                )
            }?;
            let sets: Arc<[u64]> = sets.into();
            for set in sets.iter() {
                d.dispatch.hold_set_layout(*set);
            }
            d.dispatch.layout_keys.insert(Arc::clone(&sets), id);
            d.dispatch.pipeline_layouts.insert(
                id,
                PipelineLayout {
                    raw,
                    sets,
                    life: Life::new(),
                },
            );
            Ok(id)
        })
    }

    /// The layout must declare every binding of the module, of a matching kind and visible
    /// to the module's stage.
    pub(super) fn check_interface(
        &self,
        layout: u64,
        interface: View<'_>,
        visible: impl Fn(Stages) -> bool,
    ) -> Result<(), Error> {
        // Admitted code clamps every index to its array. A buffer range that is not a whole
        // number of elements, or shorter than the array declares, is left to robust access.
        if interface.admitted && !self.adapter.robust {
            return Err(Error::Unavailable);
        }
        if (interface.draw_parameters && !self.adapter.draw_parameters)
            || (interface.robust_images && !self.adapter.robust_images)
            || (interface.robust_buffers && !self.adapter.checks_ranges())
            || (interface.cube_arrays && !self.adapter.cube_array)
        {
            return Err(Error::Unavailable);
        }
        let pipeline_layout = self
            .dispatch
            .pipeline_layouts
            .get(&layout)
            .ok_or(Error::ForeignOwner)?;
        let find = |(set, binding): (u32, u32)| {
            usize::try_from(set)
                .ok()
                .and_then(|i| pipeline_layout.sets.get(i))
                .and_then(|id| self.dispatch.set_layouts.get(id))
                .ok_or(Error::Interface("the layout lacks a set of the module"))?
                .bindings
                .iter()
                .find(|b| b.binding == binding)
                .ok_or(Error::Interface("the layout lacks a binding of the module"))
        };
        for slot in interface.slots {
            let binding = find((slot.set, slot.binding))?;
            let fits = match slot.access {
                Access::Uniform => binding.kind == BindingKind::Buffer(BufferKind::Uniform),
                Access::ReadOnly | Access::ReadWrite => {
                    binding.kind == BindingKind::Buffer(BufferKind::Storage)
                }
                Access::Sampled => matches!(
                    binding.kind,
                    BindingKind::Texture {
                        view: ViewKind::D2,
                        sample: SampleKind::Float | SampleKind::UnfilterableFloat,
                    }
                ),
                Access::Sampler => matches!(
                    binding.kind,
                    BindingKind::Sampler {
                        comparison: false,
                        ..
                    }
                ),
                Access::StorageImage => {
                    binding.kind
                        == BindingKind::StorageTexture {
                            view: ViewKind::D2,
                            format: TexelFormat::Rgba8Unorm,
                        }
                }
                Access::Texture { view, sample } => match binding.kind {
                    BindingKind::Texture {
                        view: bound,
                        sample: kind,
                    } => {
                        bound == view
                            && (kind == sample
                                || (sample == SampleKind::Float
                                    && kind == SampleKind::UnfilterableFloat))
                    }
                    _ => false,
                },
                Access::ComparisonSampler => matches!(
                    binding.kind,
                    BindingKind::Sampler {
                        comparison: true,
                        ..
                    }
                ),
                Access::StorageTexture { view, format } => {
                    binding.kind == BindingKind::StorageTexture { view, format }
                }
            };
            if !fits || !visible(binding.stages) {
                return Err(Error::Interface(
                    "a binding's kind or stage differs from the module's",
                ));
            }
        }
        for (texture, sampler) in interface.samplings {
            let filterable = matches!(
                find(*texture)?.kind,
                BindingKind::Texture {
                    sample: SampleKind::Float,
                    ..
                }
            );
            let filters = matches!(
                find(*sampler)?.kind,
                BindingKind::Sampler {
                    filtering: true,
                    comparison: false,
                }
            );
            if filters && !filterable {
                return Err(Error::Interface(
                    "an unfilterable texture is paired with a filtering sampler",
                ));
            }
        }
        Ok(())
    }

    /// A compute pipeline of a registry or admitted module. The layout must declare, in the
    /// compute stage, every binding of the module's interface with the matching kind.
    /// Equal requests share one id, and every creation is released on its own with
    /// [`Device::release_pipeline`]. The layout may be released before it.
    pub fn create_compute_pipeline(
        &mut self,
        layout: u64,
        module: impl Into<StageModule>,
    ) -> Result<u64, Error> {
        let begun = self.begin_compute_pipeline(layout, module)?;
        self.compile_here(begun)
    }

    /// Runs the job of a begun pipeline, if there is one, on this thread.
    pub(super) fn compile_here(
        &mut self,
        (id, job): (u64, Option<PipelineJob>),
    ) -> Result<u64, Error> {
        // What became of it, the entry tells.
        let _ = job.map(PipelineJob::run);
        self.finish_pipeline(id).inspect_err(|_| {
            self.release_pipeline(id);
        })?;
        Ok(id)
    }

    /// [`Self::create_compute_pipeline`] without the compilation: checks the request, gives
    /// the pipeline its id and, unless an equal pipeline exists, a job that compiles it on
    /// any thread. The pipeline can be used once [`Self::finish_pipeline`] accepted it. It
    /// counts as live from now on, also while it compiles; giving its id back is safe at any
    /// time.
    pub fn begin_compute_pipeline(
        &mut self,
        layout: u64,
        module: impl Into<StageModule>,
    ) -> Result<(u64, Option<PipelineJob>), Error> {
        let module = module.into();
        self.settle_pipelines();
        self.run(|d| {
            let interface = module.view();
            // A graphics stage given to the driver as a compute kernel is undefined
            // behaviour.
            if interface.stage != ModuleStage::Compute || interface.push_bytes != 0 {
                return Err(Error::Interface("not a compute module"));
            }
            let limits = d.adapter.props.limits;
            let [x, y, z] = interface.workgroup;
            let invocations = x.checked_mul(y).and_then(|n| n.checked_mul(z));
            if invocations.is_none_or(|n| n > limits.max_compute_work_group_invocations)
                || x > limits.max_compute_work_group_size[0]
                || y > limits.max_compute_work_group_size[1]
                || z > limits.max_compute_work_group_size[2]
            {
                return Err(Error::Unavailable);
            }
            if interface.shared > limits.max_compute_shared_memory_size {
                return Err(Error::Limit {
                    limit: "max_compute_workgroup_storage_size",
                    requested: interface.shared.into(),
                    max: limits.max_compute_shared_memory_size.into(),
                });
            }
            d.dispatch.check_named_layout(layout)?;
            d.check_interface(layout, interface, |stages| stages.compute)?;
            let key = (layout, module);
            if let Some(id) = d.dispatch.pipeline_keys.get(&key).copied()
                && let Some(pipeline) = d.dispatch.pipelines.get_mut(&id)
                && !pipeline.made.failed()
            {
                pipeline.life.acquire();
                let job = PipelineJob::of(&d.gate, &pipeline.made, Kind::Compute, id);
                if job.is_some() {
                    pipeline.life.hold();
                }
                return Ok((id, job));
            }
            d.make_space(Table::Compute)?;
            d.dispatch.reserve_retirement()?;
            d.dispatch
                .pipelines
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            d.dispatch
                .pipeline_keys
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            let raw = d.dispatch.raw_layout(layout)?;
            let recipe = Recipe::Compute(key.1.clone());
            let build = Build::new(Arc::clone(&d.raw), d.cache.raw, raw, recipe);
            let made = Made::new(Arc::new(build));
            let job = PipelineJob::of(&d.gate, &made, Kind::Compute, id);
            let module = key.1.clone();
            let mut life = Life::new();
            // The job, until it is dropped.
            life.hold();
            d.dispatch.hold_pipeline_layout(layout);
            d.dispatch.pipeline_keys.insert(key, id);
            d.dispatch.pipelines.insert(
                id,
                Pipeline {
                    made,
                    layout,
                    module,
                    life,
                },
            );
            Ok((id, job))
        })
    }

    /// Whether a begun pipeline can be used now, or why its compilation failed. A failed one
    /// keeps its id until it is released, and an equal request compiles again.
    pub fn finish_pipeline(&mut self, id: u64) -> Result<(), Error> {
        self.settle_pipelines();
        self.run(|d| {
            let made = match d.dispatch.pipelines.get(&id) {
                Some(pipeline) => Some(&pipeline.made),
                None => d.dispatch.render.made(id),
            };
            made.ok_or(Error::ForeignOwner)?.check()
        })
    }

    /// Learns which jobs have ended since the last time: their pipelines become usable, or
    /// go if nobody wants them any more, and the device is lost if one of them found out.
    pub fn settle_pipelines(&mut self) {
        let mut ended = std::mem::take(&mut self.ended);
        self.gate.take_ended(&mut ended);
        for (kind, id) in ended.drain(..) {
            let made = match kind {
                Kind::Compute => self.dispatch.pipelines.get_mut(&id).map(|p| &mut p.made),
                Kind::Render => self.dispatch.render.made_mut(id),
                Kind::Group => None,
            };
            if let Some(made) = made {
                made.settle();
                if made.lost() {
                    self.lose();
                }
            }
            self.dispatch.job_ended(kind, id);
        }
        self.ended = ended;
    }

    /// How many compilations have entered the driver so far, the private kernels included.
    pub fn pipeline_builds(&self) -> u64 {
        self.gate.builds()
    }

    /// A bind group: one resource for every binding of `layout`. Buffers must have the
    /// matching usage, and their ranges fit the buffer, the device limits and its offset
    /// alignment. Views must have the binding's dimension, sample values or format, and
    /// samplers its comparison.
    #[allow(unsafe_code)]
    pub fn create_bind_group(&mut self, layout: u64, entries: &[GroupEntry]) -> Result<u64, Error> {
        self.run(|d| {
            d.make_space(Table::Groups)?;
            d.dispatch.reserve_retirement()?;
            d.dispatch
                .groups
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            // Held until the set is written: a surface may be ending a frame it names.
            let queue = d.raw.queue();
            d.dispatch.textures.purge(&d.raw, &queue);
            let set_layout = State::named_set_layout(&d.dispatch.set_layouts, layout)?;
            if entries.len() != set_layout.bindings.len() {
                return Err(Error::Interface("one entry per binding of the layout"));
            }
            let mut infos = Vec::new();
            infos
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::Memory(0))?;
            let mut stored = Vec::new();
            stored
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::Memory(0))?;
            for binding in set_layout.bindings.iter() {
                let entry = entries
                    .iter()
                    .find(|e| e.binding == binding.binding)
                    .ok_or(Error::Interface("an entry names no binding of the layout"))?;
                infos.push(d.descriptor(*binding, entry.resource)?);
                stored.push(*entry);
            }
            let id = next_id(&NEXT)?;
            let pools = &mut d.dispatch.pools;
            if pools.exhausted(layout) {
                pools.reserve(layout)?;
                let size = pools.next_size(layout);
                let mut ready = Vec::new();
                ready
                    .try_reserve_exact(size)
                    .map_err(|_| Error::Memory(0))?;
                let block = next_id(&NEXT)?;
                let pool = pools::create(&d.raw, set_layout.descriptors(), size)?;
                if let Some(old) = pools.add(layout, block, pool, size, ready) {
                    Idle::Pool(old).destroy(&d.raw);
                }
            }
            // SAFETY: the set layout is live, and a pool with an unmade set has room for one more
            // set of it. The set is new or came back from a group whose last submission
            // completed, so no pending command buffer uses it. Each write names a binding of
            // the layout with a buffer range checked above against usage, size, limits and
            // alignment, or a live view or sampler checked against the binding. Nothing fails
            // once the set is taken.
            let (block, set) = unsafe {
                if let Some(pool) = pools.unmade(layout) {
                    #[cfg(test)]
                    super::fault(super::Fault::DescriptorSet)?;
                    let layouts = [set_layout.raw];
                    let made = d.raw.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(pool)
                            .set_layouts(&layouts),
                    )?;
                    for set in made {
                        pools.made(layout, set);
                    }
                }
                let (block, set) = pools
                    .take(layout)
                    .ok_or(Error::Interface("the driver allocated no descriptor set"))?;
                let writes: Vec<_> = set_layout
                    .bindings
                    .iter()
                    .zip(&infos)
                    .map(|(binding, info)| {
                        let write = vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding.binding)
                            .descriptor_type(binding.descriptor());
                        match info {
                            Descriptor::Buffer(info) => {
                                write.buffer_info(core::slice::from_ref(info))
                            }
                            Descriptor::Image(info) => {
                                write.image_info(core::slice::from_ref(info))
                            }
                        }
                    })
                    .collect();
                d.raw.update_descriptor_sets(&writes, &[]);
                (block, set)
            };
            d.dispatch.hold_set_layout(layout);
            d.dispatch.groups.insert(
                id,
                Group {
                    block,
                    set,
                    layout,
                    entries: stored,
                    life: Life::new(),
                },
            );
            Ok(id)
        })
    }

    /// Checks one resource of a bind group against its binding.
    fn descriptor(
        &self,
        binding: LayoutBinding,
        resource: GroupResource,
    ) -> Result<Descriptor, Error> {
        const MISMATCH: Error = Error::Interface("an entry's resource differs from its binding");
        let textures = &self.dispatch.textures;
        let image = |view, layout| {
            Descriptor::Image(
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(layout),
            )
        };
        match (binding.kind, resource) {
            (
                BindingKind::Buffer(kind),
                GroupResource::Buffer {
                    buffer,
                    offset,
                    size,
                },
            ) => {
                let limits = self.adapter.props.limits;
                let buffer = self.get(buffer)?;
                let (needed, range, alignment) = match kind {
                    BufferKind::Uniform => (
                        vk::BufferUsageFlags::UNIFORM_BUFFER,
                        u64::from(limits.max_uniform_buffer_range),
                        limits.min_uniform_buffer_offset_alignment,
                    ),
                    BufferKind::Storage => (
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        u64::from(limits.max_storage_buffer_range),
                        limits.min_storage_buffer_offset_alignment,
                    ),
                };
                if !buffer.usage.contains(needed)
                    || size == 0
                    || size > range
                    || size & 3 != 0
                    || !aligned(offset, alignment)
                    || offset.checked_add(size).is_none_or(|end| end > buffer.size)
                {
                    return Err(Error::Interface(
                        "a group range lacks the usage, size or alignment its binding needs",
                    ));
                }
                Ok(Descriptor::Buffer(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer.raw)
                        .offset(offset)
                        .range(size),
                ))
            }
            (BindingKind::Texture { view, sample }, GroupResource::View(id)) => {
                let bound = textures.view(id)?;
                let spec = textures.spec(bound.texture)?;
                let kind = match (bound.spec.kind, spec.samples) {
                    (kind, 1) => kind,
                    (ViewKind::D2, _) => ViewKind::D2Multisampled,
                    _ => return Err(MISMATCH),
                };
                if !spec.usage.sampled
                    || kind != view
                    || !spec.format.samples_as(bound.spec.aspect, sample)
                {
                    return Err(MISMATCH);
                }
                if sample == SampleKind::Float && !textures.filterable(bound.texture)? {
                    return Err(Error::Texture("the device cannot filter this format"));
                }
                Ok(image(bound.raw, spec.read_layout()))
            }
            (BindingKind::StorageTexture { view, format }, GroupResource::View(id)) => {
                let bound = textures.view(id)?;
                let spec = textures.spec(bound.texture)?;
                if !spec.usage.storage
                    || spec.format != format
                    || bound.spec.kind != view
                    || bound.spec.mips[1] != 1
                {
                    return Err(MISMATCH);
                }
                Ok(image(bound.raw, vk::ImageLayout::GENERAL))
            }
            (
                BindingKind::Sampler {
                    comparison,
                    filtering,
                },
                GroupResource::Sampler(id),
            ) => {
                let sampler = textures.sampler(id)?;
                if sampler.comparison != comparison || (sampler.filtering && !filtering) {
                    return Err(MISMATCH);
                }
                Ok(Descriptor::Image(
                    vk::DescriptorImageInfo::default().sampler(sampler.raw),
                ))
            }
            _ => Err(MISMATCH),
        }
    }

    /// Invalidate a bind group now and free it after its last submission.
    pub fn release_group(&mut self, id: u64) {
        self.dispatch.release(Kind::Group, id);
        self.retire_objects();
    }

    /// Give back one creation of a compute or render pipeline. With the last one the id is
    /// refused, also in a stream that is recorded but not submitted, until an equal pipeline
    /// is created; the pipeline is destroyed after its last submission.
    pub fn release_pipeline(&mut self, id: u64) {
        // Ids are unique among all objects, so only one table can know this one.
        self.dispatch.release(Kind::Compute, id);
        self.dispatch.release(Kind::Render, id);
        self.settle_pipelines();
        self.retire_objects();
    }

    /// Give back one creation of a pipeline layout. With the last one the id is refused, but
    /// the layout stays until the pipelines made from it are gone.
    pub fn release_pipeline_layout(&mut self, id: u64) {
        if let Some(layout) = self.dispatch.pipeline_layouts.get_mut(&id) {
            layout.life.release();
        }
        if !self.lost {
            self.dispatch.free_pipeline_layout(&self.raw, id);
        }
    }

    /// Give back one creation of a descriptor set layout. With the last one the id is refused,
    /// but the layout stays until the pipeline layouts and bind groups made from it are gone.
    pub fn release_set_layout(&mut self, id: u64) {
        if let Some(layout) = self.dispatch.set_layouts.get_mut(&id) {
            layout.life.release();
        }
        if !self.lost {
            self.dispatch.free_set_layout(&self.raw, id);
        }
    }

    /// Destroys the unused pipelines and groups that no running submission names. After a loss
    /// the fate of the last submission may be unknown, so everything waits for the teardown.
    pub(super) fn retire_objects(&mut self) {
        if !self.lost {
            self.dispatch.retire(&self.raw, self.completed);
        }
    }

    /// Checks one dispatch against the bound pipeline, groups and their dynamic offsets.
    fn check_dispatch(
        &self,
        pipeline: Option<u64>,
        bound: &[Option<(u64, &[u32])>; MAX_SETS],
    ) -> Result<&Pipeline, Error> {
        let state = &self.dispatch;
        let pipeline = state
            .pipelines
            .get(&pipeline.ok_or(Error::Interface("a dispatch without a pipeline"))?)
            .ok_or(Error::ForeignOwner)?;
        self.check_bindings(pipeline.layout, bound, core::iter::once(&pipeline.module))?;
        Ok(pipeline)
    }

    /// Checks the bound groups and dynamic offsets against a pipeline layout and the modules
    /// that read them; returns how many sets the layout has.
    pub(super) fn check_bindings<'m>(
        &self,
        layout: u64,
        bound: &Bound<'_>,
        modules: impl Iterator<Item = &'m StageModule>,
    ) -> Result<usize, Error> {
        let state = &self.dispatch;
        let layout = state
            .pipeline_layouts
            .get(&layout)
            .ok_or(Error::ForeignOwner)?;
        let limits = self.adapter.props.limits;
        for (index, set) in layout.sets.iter().enumerate() {
            let (id, offsets) = bound
                .get(index)
                .copied()
                .flatten()
                .ok_or(Error::Interface("a bind group of the pipeline is not set"))?;
            let group = state
                .groups
                .get(&id)
                .filter(|g| g.life.named())
                .ok_or(Error::ForeignOwner)?;
            let set_layout = state.set_layouts.get(set).ok_or(Error::ForeignOwner)?;
            if group.layout != *set {
                return Err(Error::Interface(
                    "a bind group's layout differs from the pipeline's",
                ));
            }
            if offsets.len() != set_layout.dynamic {
                return Err(Error::Interface("wrong number of dynamic offsets"));
            }
            let mut next = offsets.iter();
            if group.entries.len() != set_layout.bindings.len() {
                return Err(Error::Interface("a group lacks an entry of its layout"));
            }
            for (binding, entry) in set_layout.bindings.iter().zip(&group.entries) {
                let extra = if binding.dynamic {
                    u64::from(
                        *next
                            .next()
                            .ok_or(Error::Interface("wrong number of dynamic offsets"))?,
                    )
                } else {
                    0
                };
                match entry.resource {
                    GroupResource::Buffer {
                        buffer,
                        offset,
                        size,
                    } => {
                        let alignment = match binding.kind {
                            BindingKind::Buffer(BufferKind::Uniform) => {
                                limits.min_uniform_buffer_offset_alignment
                            }
                            _ => limits.min_storage_buffer_offset_alignment,
                        };
                        const LEAVES: Error =
                            Error::Interface("a dynamic offset leaves its buffer");
                        let start = offset.checked_add(extra).ok_or(LEAVES)?;
                        let end = start.checked_add(size).ok_or(LEAVES)?;
                        if !aligned(extra, alignment) || end > self.get(buffer)?.size {
                            return Err(LEAVES);
                        }
                    }
                    GroupResource::View(view) => {
                        state.textures.view(view)?;
                    }
                    GroupResource::Sampler(sampler) => {
                        state.textures.sampler(sampler)?;
                    }
                }
            }
        }
        self.check_hazards(layout.sets.len(), bound)?;
        // Each binding the module reads must cover what its declared type needs.
        for slot in modules.flat_map(|m| m.view().slots) {
            let size = usize::try_from(slot.set)
                .ok()
                .and_then(|i| bound.get(i).copied().flatten())
                .and_then(|(id, _)| state.groups.get(&id))
                .and_then(|g| g.entry(slot.binding))
                .map_or(0, |e| match e.resource {
                    GroupResource::Buffer { size, .. } => size,
                    GroupResource::View(_) | GroupResource::Sampler(_) => 0,
                });
            if size < slot.min_size {
                return Err(Error::Interface(
                    "a bound range is smaller than the module needs",
                ));
            }
        }
        Ok(layout.sets.len())
    }

    /// The texture views one dispatch sees in the first `sets` bound groups, and whether each
    /// is written as storage.
    fn bound_views<'a>(
        &'a self,
        sets: usize,
        bound: &'a [Option<(u64, &[u32])>; MAX_SETS],
    ) -> impl Iterator<Item = (u64, bool)> + 'a {
        bound
            .iter()
            .take(sets)
            .flatten()
            .filter_map(|(id, _)| self.dispatch.groups.get(id))
            .flat_map(|group| {
                let bindings = self
                    .dispatch
                    .set_layouts
                    .get(&group.layout)
                    .map_or(&[][..], |l| &*l.bindings);
                group
                    .entries
                    .iter()
                    .zip(bindings)
                    .filter_map(|(entry, binding)| {
                        let GroupResource::View(view) = entry.resource else {
                            return None;
                        };
                        let storage = matches!(binding.kind, BindingKind::StorageTexture { .. });
                        Some((view, storage))
                    })
            })
    }

    /// One subresource cannot be sampled and written as storage by the same dispatch: it
    /// can only be in one layout.
    fn check_hazards(
        &self,
        sets: usize,
        bound: &[Option<(u64, &[u32])>; MAX_SETS],
    ) -> Result<(), Error> {
        let textures = &self.dispatch.textures;
        let overlap = |a: &core::ops::Range<u32>, b: &core::ops::Range<u32>| {
            a.start < b.end && b.start < a.end
        };
        for (first, storage) in self.bound_views(sets, bound) {
            if !storage {
                continue;
            }
            let first = textures.view(first)?;
            let (mips, layers) = first.ranges();
            for (second, other) in self.bound_views(sets, bound) {
                let second = textures.view(second)?;
                let (other_mips, other_layers) = second.ranges();
                if other != storage
                    && first.texture == second.texture
                    && overlap(&mips, &other_mips)
                    && overlap(&layers, &other_layers)
                {
                    return Err(Error::Interface(
                        "a subresource is both sampled and written by one dispatch",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validate the whole stream, then record and submit it as timeline value `index`.
    /// A rejected stream changes nothing. Barriers are global between commands (#37, #53).
    /// `offsets` is the table the group commands index.
    pub fn submit_commands(
        &mut self,
        commands: &[Command],
        offsets: &[u32],
        index: u64,
    ) -> Result<(), Error> {
        self.run(|d| d.execute_commands(commands, offsets, index))
    }

    /// Forget the recorded stream, keeping its storage.
    pub fn record_reset(&mut self) {
        self.dispatch.commands.clear();
        self.dispatch.offsets.clear();
        self.dispatch.render.specs.clear();
    }

    /// Append a command to the device's recorded stream (bounded by [`MAX_COMMANDS`]). The
    /// storage is reused by every stream, so steady-state recording allocates nothing.
    pub fn record(&mut self, command: Command) -> Result<(), Error> {
        let list = &mut self.dispatch.commands;
        if list.len() >= MAX_COMMANDS {
            return Err(Error::Interface("too many commands in one stream"));
        }
        list.try_reserve(1).map_err(|_| Error::Memory(0))?;
        list.push(command);
        Ok(())
    }

    /// Append a group command with its dynamic offsets to the recorded stream.
    pub fn record_group(&mut self, index: u32, group: u64, offsets: &[u32]) -> Result<(), Error> {
        const TOO_MANY: Error = Error::Interface("too many dynamic offsets in one stream");
        let table = &mut self.dispatch.offsets;
        let first = u32::try_from(table.len()).map_err(|_| TOO_MANY)?;
        let count = u32::try_from(offsets.len()).map_err(|_| TOO_MANY)?;
        if table.len().saturating_add(offsets.len()) > MAX_OFFSETS {
            return Err(TOO_MANY);
        }
        table
            .try_reserve(offsets.len())
            .map_err(|_| Error::Memory(0))?;
        table.extend_from_slice(offsets);
        self.record(Command::Group {
            index,
            group,
            first,
            count,
        })
    }

    /// Submit the recorded stream as timeline value `index` and clear it, whatever the
    /// outcome.
    pub fn submit_recorded(&mut self, index: u64) -> Result<(), Error> {
        let commands = std::mem::take(&mut self.dispatch.commands);
        let offsets = std::mem::take(&mut self.dispatch.offsets);
        let result = self.run(|d| d.execute_commands(&commands, &offsets, index));
        self.dispatch.commands = commands;
        self.dispatch.offsets = offsets;
        self.record_reset();
        result
    }

    /// The CPU time the last accepted stream took.
    pub const fn submit_times(&self) -> SubmitTimes {
        self.dispatch.times
    }

    /// What the device allows layouts to declare.
    pub fn compute_limits(&self) -> ComputeLimits {
        ComputeLimits::from_vk(&self.adapter.props.limits)
    }

    /// Validates the stream, fills the plan of its passes and returns how many indirect
    /// dispatches it holds.
    fn validate_commands(
        &self,
        commands: &[Command],
        offsets: &[u32],
        plan: &mut render::Plan,
        written: &mut timestamps::Written,
    ) -> Result<usize, Error> {
        if commands.len() > MAX_COMMANDS || offsets.len() > MAX_OFFSETS {
            return Err(Error::Interface("the stream is too long"));
        }
        let limits = self.adapter.props.limits;
        let mut pipeline = None;
        let mut bound = Bound::default();
        let mut indirect = 0usize;
        let mut at = 0usize;
        while let Some(command) = commands.get(at) {
            at = at.saturating_add(1);
            match *command {
                Command::Copy(a, x, b, y, n) => {
                    if a == b {
                        return Err(Error::Interface("a copy inside one buffer"));
                    }
                    self.range(a, x, n)?;
                    self.range(b, y, n)?;
                }
                Command::Clear(a, x, n) => {
                    self.range(a, x, n)?;
                }
                Command::ToTexture { .. }
                | Command::FromTexture { .. }
                | Command::CopyTexture { .. } => {
                    if let Some(copy) = command.image_copy() {
                        self.check_image_copy(&copy)?;
                    }
                }
                Command::Timestamp { slot, query } => {
                    self.dispatch.timing.check(written, slot, query)?;
                }
                Command::Pipeline(id) => {
                    self.dispatch
                        .pipelines
                        .get(&id)
                        .filter(|p| p.life.named() && p.made.ready().is_some())
                        .ok_or(Error::ForeignOwner)?;
                    pipeline = Some(id);
                }
                Command::Group {
                    index,
                    group,
                    first,
                    count,
                } => self
                    .dispatch
                    .bind(&mut bound, index, group, offsets, first, count)?,
                Command::BeginPass(spec) => {
                    let rest = commands.get(at..).unwrap_or_default();
                    at = at.saturating_add(self.plan_pass(spec, rest, offsets, plan)?);
                    // Passes and compute passes each start with nothing bound.
                    pipeline = None;
                    bound = Bound::default();
                }
                Command::EndPass
                | Command::RenderPipeline(_)
                | Command::VertexBuffer { .. }
                | Command::IndexBuffer { .. }
                | Command::Viewport(_)
                | Command::Scissor(_)
                | Command::StencilReference(_)
                | Command::BlendConstant(_)
                | Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect(..)
                | Command::DrawIndexedIndirect(..) => {
                    return Err(Error::Interface("a render command outside a pass"));
                }
                Command::Dispatch(counts) => {
                    self.check_dispatch(pipeline, &bound)?;
                    if counts
                        .iter()
                        .zip(limits.max_compute_work_group_count)
                        .any(|(n, max)| *n > max)
                    {
                        return Err(Error::Interface("workgroup counts exceed the device limit"));
                    }
                }
                Command::DispatchIndirect(buffer, offset) => {
                    self.check_dispatch(pipeline, &bound)?;
                    let b = self.get(buffer)?;
                    if !b.usage.contains(vk::BufferUsageFlags::INDIRECT_BUFFER)
                        || offset & 3 != 0
                        || offset.checked_add(12).is_none_or(|end| end > b.size)
                    {
                        return Err(Error::Interface(
                            "indirect arguments need the INDIRECT usage, 4-byte alignment and 12 bytes",
                        ));
                    }
                    indirect = indirect.saturating_add(1);
                    if indirect > MAX_INDIRECT {
                        return Err(Error::Interface(
                            "too many indirect dispatches in one submission",
                        ));
                    }
                }
            }
        }
        Ok(indirect)
    }

    /// A private storage and indirect buffer of `bytes` with the reviewed kernel `name` and
    /// its group over it: buffer, group, pipeline.
    pub(super) fn make_clamp(&mut self, name: &str, bytes: u64) -> Result<(u64, u64, u64), Error> {
        let module = crate::TrustedModule::named(name)
            .ok_or(Error::Interface("a clamp kernel is not registered"))?;
        // The handles taken here are given back: the pipeline keeps the layouts and the
        // translator the pipeline and the group, whatever a caller with an equal object does.
        let set = self.create_set_layout(&[LayoutBinding::new(
            0,
            BufferKind::Storage,
            false,
            Stages::new(true, false, false),
        )])?;
        let made = self.create_pipeline_layout(&[set]).and_then(|layout| {
            let pipeline = self.create_compute_pipeline(layout, module);
            self.release_pipeline_layout(layout);
            let pipeline = pipeline?;
            let made = self.make_scratch(set, bytes);
            if made.is_ok()
                && let Some(p) = self.dispatch.pipelines.get_mut(&pipeline)
            {
                p.life.hold();
            }
            self.release_pipeline(pipeline);
            made.map(|(args, group)| (args, group, pipeline))
        });
        self.release_set_layout(set);
        made
    }

    /// The buffer of [`Self::make_clamp`] and a group over it that has no handle.
    fn make_scratch(&mut self, set: u64, bytes: u64) -> Result<(u64, u64), Error> {
        let args = self.allocate_buffer(bytes, BufferUse::new(true, false, true))?;
        match self.create_bind_group(set, &[GroupEntry::new(0, args, 0, bytes)]) {
            Ok(id) => {
                if let Some(group) = self.dispatch.groups.get_mut(&id) {
                    group.life.hold();
                }
                self.release_group(id);
                Ok((args, id))
            }
            Err(e) => {
                self.release(args);
                Err(e)
            }
        }
    }

    /// The private scratch that bounds indirect arguments: created at the first indirect
    /// dispatch from the reviewed `clampargs` module. Nothing the caller names reaches it
    /// except through the copy the translator itself records.
    fn ensure_clamp(&mut self) -> Result<Clamp, Error> {
        if let Some(clamp) = self.dispatch.clamp {
            return Ok(clamp);
        }
        let (args, group, pipeline) = self.make_clamp("clampargs", SCRATCH_BYTES)?;
        let clamp = Clamp {
            args,
            group,
            pipeline,
        };
        self.dispatch.clamp = Some(clamp);
        Ok(clamp)
    }

    /// Whether a command writes an image of a window.
    #[cfg(pragma_speed)]
    fn shows(&self, textures: &texture::State, command: &Command) -> Result<bool, Error> {
        Ok(match command {
            Command::BeginPass(spec) => {
                let spec = self.dispatch.render.pass_spec(*spec)?;
                let mut shows = false;
                for color in spec.colors.iter().flatten() {
                    for view in [Some(color.view), color.resolve].into_iter().flatten() {
                        shows |= textures.swapped(textures.target(view)?.texture).is_some();
                    }
                }
                shows
            }
            Command::ToTexture { .. }
            | Command::FromTexture { .. }
            | Command::CopyTexture { .. } => match command.image_copy() {
                Some(ImageCopy::FromBuffer(_, _, at, _) | ImageCopy::ToBuffer(at, ..)) => {
                    textures.swapped(at.texture).is_some()
                }
                Some(ImageCopy::Between(from, to, _)) => {
                    textures.swapped(from.texture).is_some()
                        || textures.swapped(to.texture).is_some()
                }
                None => false,
            },
            _ => false,
        })
    }

    #[allow(unsafe_code)]
    fn execute_commands(
        &mut self,
        commands: &[Command],
        offsets: &[u32],
        index: u64,
    ) -> Result<(), Error> {
        if self.submitted.checked_add(1) != Some(index) {
            return Err(Error::Interface("submission indices must be consecutive"));
        }
        // The plan's storage is reused, so steady-state streams allocate nothing for it.
        let mut plan = std::mem::take(&mut self.dispatch.render.plan);
        plan.clear();
        let result = self.run_stream(commands, offsets, index, &mut plan);
        self.dispatch.render.plan = plan;
        result
    }

    #[allow(unsafe_code)]
    fn run_stream(
        &mut self,
        commands: &[Command],
        offsets: &[u32],
        index: u64,
        plan: &mut render::Plan,
    ) -> Result<(), Error> {
        self.dispatch.textures.purge(&self.raw, &self.raw.queue());
        let mut written = timestamps::Written::default();
        let indirect = self.validate_commands(commands, offsets, plan, &mut written)?;
        let draw_clamp = if plan.draws() > 0 {
            Some(self.ensure_draw_clamp()?)
        } else {
            None
        };
        let clamp = if indirect > 0 {
            Some(self.ensure_clamp()?)
        } else {
            None
        };
        let at = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.until)
            .map(|(i, _)| i)
            .ok_or(Error::Interface("no command pool slot"))?;
        let until = self
            .slots
            .get(at)
            .ok_or(Error::Interface("no command pool slot"))?
            .until;
        let until = until.max(self.dispatch.timing.busy_until(commands));
        if until > self.completed {
            self.poll(Some(until))?;
        }
        let added = self.ensure_targets(plan)?;
        let slot = self
            .slots
            .get(at)
            .ok_or(Error::Interface("no command pool slot"))?;
        let cmd = slot.cmd;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        use vk::PipelineStageFlags as P;
        let stages = P::COMPUTE_SHADER
            | P::TRANSFER
            | P::DRAW_INDIRECT
            | P::VERTEX_INPUT
            | P::VERTEX_SHADER
            | P::FRAGMENT_SHADER
            | P::EARLY_FRAGMENT_TESTS
            | P::LATE_FRAGMENT_TESTS
            | P::COLOR_ATTACHMENT_OUTPUT;
        use vk::AccessFlags as A;
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_access_mask(A::HOST_READ | A::HOST_WRITE)];
        // The tracked layouts leave the device while the stream is recorded against them,
        // and come back whatever happens; only an accepted submission changes them.
        let mut textures = std::mem::take(&mut self.dispatch.textures);
        textures.begin();
        let record = |textures: &mut texture::State| -> Result<SubmitTimes, Error> {
            let start = Instant::now();
            // Held until the swapchains know of the submission: a surface on another thread
            // may be retiring one of them.
            let mut queue = self.raw.queue();
            textures.purge(&self.raw, &queue);
            let zero = match textures.zero {
                Some(id) => Some(self.get(id)?.raw),
                None => None,
            };
            let mut pipeline = None;
            let mut bound: [Option<(u64, &[u32])>; MAX_SETS] = [None; MAX_SETS];
            let mut used = 0u64;
            // SAFETY: the stream was validated above: every id names a live buffer, group or
            // pipeline of this device, ranges and counts are within bounds and limits, and the
            // groups match the pipeline layout with the right number of dynamic offsets. The slot's
            // pool was drained (timeline wait above), so reset and recording are exclusive; a
            // command buffer left recording by an earlier failed attempt is reset with its pool
            // here. The recorder writes to the same command buffer, for ids that were validated,
            // with the stages its dependencies cover. A global dependency orders every command
            // after all earlier writes, and the queue is exclusive. Buffers, groups and pipelines
            // are pinned until the timeline value `index` below completes, by their last-use
            // indices.
            //
            // Indirect dispatch: Vulkan requires each count to be at most maxComputeWorkGroupCount
            // (VUID-VkDispatchIndirectCommand-x-00417..00419) and robustBufferAccess does not cover
            // dispatch arguments. The caller's words are never read by `vkCmdDispatchIndirect`.
            // They are copied into a private slot of the scratch buffer (at most MAX_INDIRECT per
            // submission, checked above), the reviewed `clampargs` kernel replaces any triple with
            // a count above 65535 (<= the guaranteed minimum limit) by (0, 0, 0), and only that
            // slot is dispatched, with a global dependency after the copy and after the kernel.
            // The slot is rewritten before every use, so no earlier content matters.
            //
            // Timestamps: each query was checked (enabled slot, in range, written once), the
            // pools the stream writes are idle (waited above) and each written slot is reset
            // here, ahead of the first pass, before its queries are written outside a pass.
            //
            // Swapchain images: the locked queue keeps those that `purge` found, and `touch`
            // refuses the others before they are recorded. `gate` refuses one that is not acquired now, and otherwise adds
            // its pending semaphore, waited for at a stage every barrier starts from, and a
            // semaphore of the image that is free to be signaled.
            //
            // Staged writes are copied first; `staged_sent` below learns of an accepted stream.
            unsafe {
                self.raw
                    .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
                self.raw.begin_command_buffer(cmd, &begin)?;
                self.record_staged(cmd)?;
                self.dispatch.timing.reset(&self.raw, cmd, &written);
                #[cfg(pragma_speed)]
                let (mut cmd, mut split) = (cmd, false);
                #[cfg(pragma_speed)]
                let mut recorder = Recorder::new(&self.raw, cmd, stages);
                #[cfg(not(pragma_speed))]
                let recorder = Recorder::new(&self.raw, cmd, stages);
                let mut at = 0usize;
                let mut pass = 0usize;
                while let Some(command) = commands.get(at) {
                    at = at.saturating_add(1);
                    let moves = !matches!(
                        command,
                        Command::Pipeline(_) | Command::Group { .. } | Command::Timestamp { .. }
                    );
                    // What comes before the image of a window goes ahead without waiting for it.
                    #[cfg(pragma_speed)]
                    if crate::speed::on("late-wait")
                        && !split
                        && at > 1
                        && textures.gates.images.is_empty()
                        && self.shows(textures, command)?
                    {
                        self.raw.end_command_buffer(cmd)?;
                        cmd = slot.late;
                        self.raw.begin_command_buffer(cmd, &begin)?;
                        recorder = Recorder::new(&self.raw, cmd, stages);
                        split = true;
                    }
                    // With the switch these have their dependency after their layouts.
                    let later = Recorder::merges()
                        && matches!(
                            command,
                            Command::Dispatch(_)
                                | Command::BeginPass(_)
                                | Command::ToTexture { .. }
                                | Command::FromTexture { .. }
                                | Command::CopyTexture { .. }
                        );
                    if moves && !later {
                        recorder.sync();
                    }
                    match *command {
                        Command::Copy(a, x, b, y, n) => self.raw.cmd_copy_buffer(
                            cmd,
                            self.get(a)?.raw,
                            self.get(b)?.raw,
                            &[vk::BufferCopy {
                                src_offset: x,
                                dst_offset: y,
                                size: n,
                            }],
                        ),
                        Command::Clear(a, x, n) => {
                            self.raw.cmd_fill_buffer(cmd, self.get(a)?.raw, x, n, 0)
                        }
                        Command::Timestamp { slot, query } => {
                            self.dispatch.timing.write(&self.raw, cmd, slot, query)
                        }
                        Command::Pipeline(id) => {
                            let p = self
                                .dispatch
                                .pipelines
                                .get(&id)
                                .ok_or(Error::ForeignOwner)?;
                            let raw = p.made.ready().ok_or(Error::ForeignOwner)?;
                            self.raw
                                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, raw);
                            pipeline = Some(id);
                        }
                        Command::Group {
                            index,
                            group,
                            first,
                            count,
                        } => {
                            let slot = usize::try_from(index)
                                .ok()
                                .and_then(|i| bound.get_mut(i))
                                .ok_or(Error::Interface(
                                "a group set index beyond the layout",
                            ))?;
                            *slot = Some((group, slice_of(offsets, first, count)?));
                        }
                        Command::Dispatch(_) | Command::DispatchIndirect(..) => {
                            let p = self
                                .dispatch
                                .pipelines
                                .get(&pipeline.ok_or(Error::Interface("no pipeline is set"))?)
                                .ok_or(Error::ForeignOwner)?;
                            let layout = self
                                .dispatch
                                .pipeline_layouts
                                .get(&p.layout)
                                .ok_or(Error::ForeignOwner)?;
                            for (view, storage) in self.bound_views(layout.sets.len(), &bound) {
                                let view = textures.view(view)?;
                                let (texture, (mips, layers)) = (view.texture, view.ranges());
                                let target = if storage {
                                    vk::ImageLayout::GENERAL
                                } else {
                                    textures.spec(texture)?.read_layout()
                                };
                                recorder.prepare(
                                    textures, zero, texture, mips, layers, target, false,
                                )?;
                            }
                            recorder.ready();
                            let mut args = None;
                            if let (Command::DispatchIndirect(buffer, offset), Some(clamp)) =
                                (*command, clamp)
                            {
                                let at = used.checked_mul(12).ok_or(Error::Interface(
                                    "too many indirect dispatches in one submission",
                                ))?;
                                let scratch = self.get(clamp.args)?.raw;
                                self.raw.cmd_copy_buffer(
                                    cmd,
                                    self.get(buffer)?.raw,
                                    scratch,
                                    &[vk::BufferCopy {
                                        src_offset: offset,
                                        dst_offset: at,
                                        size: 12,
                                    }],
                                );
                                recorder.sync();
                                let clamp_pipeline = self
                                    .dispatch
                                    .pipelines
                                    .get(&clamp.pipeline)
                                    .ok_or(Error::ForeignOwner)?;
                                let clamp_layout = self
                                    .dispatch
                                    .pipeline_layouts
                                    .get(&clamp_pipeline.layout)
                                    .ok_or(Error::ForeignOwner)?;
                                let clamp_group = self
                                    .dispatch
                                    .groups
                                    .get(&clamp.group)
                                    .ok_or(Error::ForeignOwner)?;
                                self.raw.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    clamp_pipeline.made.ready().ok_or(Error::ForeignOwner)?,
                                );
                                self.raw.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    clamp_layout.raw,
                                    0,
                                    &[clamp_group.set],
                                    &[],
                                );
                                // One thread per triple, 64 per group, up to this slot.
                                let groups = u32::try_from(used / 64)
                                    .ok()
                                    .and_then(|g| g.checked_add(1))
                                    .ok_or(Error::Interface(
                                        "too many indirect dispatches in one submission",
                                    ))?;
                                self.raw.cmd_dispatch(cmd, groups, 1, 1);
                                recorder.sync();
                                // The user's pipeline replaces the clamp's; its sets follow.
                                self.raw.cmd_bind_pipeline(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    p.made.ready().ok_or(Error::ForeignOwner)?,
                                );
                                args = Some((scratch, at));
                                used = used.saturating_add(1);
                            }
                            for set_index in 0..layout.sets.len() {
                                let (id, offsets) = bound.get(set_index).copied().flatten().ok_or(
                                    Error::Interface("a bind group of the pipeline is not set"),
                                )?;
                                let group =
                                    self.dispatch.groups.get(&id).ok_or(Error::ForeignOwner)?;
                                self.raw.cmd_bind_descriptor_sets(
                                    cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    layout.raw,
                                    u32::try_from(set_index)
                                        .map_err(|_| Error::Interface("set index"))?,
                                    &[group.set],
                                    offsets,
                                );
                            }
                            match (*command, args) {
                                (Command::Dispatch([x, y, z]), _) => {
                                    self.raw.cmd_dispatch(cmd, x, y, z)
                                }
                                (Command::DispatchIndirect(..), Some((scratch, at))) => {
                                    self.raw.cmd_dispatch_indirect(cmd, scratch, at)
                                }
                                _ => return Err(Error::Interface("indirect scratch missing")),
                            }
                        }
                        Command::ToTexture { .. }
                        | Command::FromTexture { .. }
                        | Command::CopyTexture { .. } => {
                            if let Some(copy) = command.image_copy() {
                                recorder.copy(textures, zero, &copy, |id| Ok(self.get(id)?.raw))?;
                            }
                        }
                        Command::BeginPass(_) => {
                            let rest = commands.get(at..).unwrap_or_default();
                            let work = PassRecording {
                                cmd,
                                commands: rest,
                                offsets,
                                plan,
                                index: pass,
                                clamp: draw_clamp,
                            };
                            self.record_render_pass(&recorder, textures, zero, &work)?;
                            pass = pass.saturating_add(1);
                            let length = rest
                                .iter()
                                .position(|c| matches!(c, Command::EndPass))
                                .ok_or(Error::Interface("a pass without its end"))?;
                            at = at.saturating_add(length).saturating_add(1);
                            pipeline = None;
                            bound = Bound::default();
                        }
                        // Validated to lie inside a pass, which records them.
                        _ => return Err(Error::Interface("a render command outside a pass")),
                    }
                }
                // Each stream leaves the acquired images it used as presentation wants them.
                let mut frame = 0usize;
                while let Some(id) = textures.gates.images.get(frame).copied() {
                    frame = frame.saturating_add(1);
                    let present = vk::ImageLayout::PRESENT_SRC_KHR;
                    recorder.prepare(textures, zero, id, 0..1, 0..1, present, false)?;
                }
                recorder.ready();
                self.raw.cmd_pipeline_barrier(
                    cmd,
                    stages,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host,
                    &[],
                    &[],
                );
                self.raw.end_command_buffer(cmd)?;
                #[cfg(test)]
                super::fault(super::Fault::Submit)?;
                let buffers = [cmd];
                textures.gate(&mut queue, self.semaphore, index)?;
                let gates = &textures.gates;
                let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&gates.wait_values)
                    .signal_semaphore_values(&gates.signal_values);
                let info = vk::SubmitInfo::default()
                    .command_buffers(&buffers)
                    .wait_semaphores(&gates.waits)
                    .wait_dst_stage_mask(&gates.stages)
                    .signal_semaphores(&gates.signals)
                    .push_next(&mut timeline);
                let recorded = Instant::now();
                #[cfg(pragma_speed)]
                let early = [slot.cmd];
                #[cfg(pragma_speed)]
                let infos = [vk::SubmitInfo::default().command_buffers(&early), info];
                #[cfg(pragma_speed)]
                let infos = infos.get(usize::from(!split)..).unwrap_or_default();
                #[cfg(not(pragma_speed))]
                let infos = &[info];
                self.raw.queue_submit(queue.raw, infos, vk::Fence::null())?;
                let times = SubmitTimes {
                    record: recorded.saturating_duration_since(start),
                    queue: recorded.elapsed(),
                };
                textures.gates.passed(&mut queue, index);
                Ok(times)
            }
        };
        let recorded = record(&mut textures);
        if let Ok(times) = recorded {
            textures.commit(index);
            self.dispatch.times = times;
        }
        self.dispatch.textures = textures;
        if let Err(e) = recorded {
            self.discard_targets(added);
            return Err(e);
        }
        // `plan` left the render state: give it back for the bookkeeping.
        std::mem::swap(&mut self.dispatch.render.plan, plan);
        self.dispatch
            .render
            .commit(&mut self.dispatch.textures, index);
        for source in self.dispatch.render.indirect_sources() {
            if let Some(b) = self.buffers.get_mut(&source) {
                b.last = index;
            }
        }
        std::mem::swap(&mut self.dispatch.render.plan, plan);
        if let Some(clamp) = draw_clamp {
            self.dispatch.used_group(clamp.group, index);
            if let Some(b) = self.buffers.get_mut(&clamp.args) {
                b.last = index;
            }
        }
        if let Some(slot) = self.slots.get_mut(at) {
            slot.until = index;
        }
        self.submitted = index;
        self.staged_sent(index);
        self.dispatch.timing.submitted(&written, index);
        if let Some(clamp) = clamp {
            self.dispatch.used_group(clamp.group, index);
            if let Some(b) = self.buffers.get_mut(&clamp.args) {
                b.last = index;
            }
        }
        for command in commands {
            let mut touched = [None; 2];
            match *command {
                Command::Pipeline(id) => {
                    if let Some(p) = self.dispatch.pipelines.get_mut(&id) {
                        p.life.last = index;
                    }
                }
                Command::RenderPipeline(id) => {
                    if let Some(life) = self.dispatch.render.pipeline_life(id) {
                        life.last = index;
                    }
                }
                Command::Copy(a, _, b, _, _) => touched = [Some(a), Some(b)],
                Command::Clear(a, _, _) | Command::DispatchIndirect(a, _) => touched[0] = Some(a),
                Command::ToTexture { src, .. } => touched[0] = Some(src),
                Command::VertexBuffer { buffer, .. } | Command::IndexBuffer { buffer, .. } => {
                    touched[0] = Some(buffer);
                }
                Command::FromTexture { dst, .. } => touched[0] = Some(dst),
                Command::Group { group, .. } => {
                    // Its resources were marked when the stream first named it.
                    if let Some(g) = self.dispatch.groups.get_mut(&group)
                        && std::mem::replace(&mut g.life.last, index) != index
                    {
                        for entry in &g.entries {
                            match entry.resource {
                                GroupResource::Buffer { buffer, .. } => {
                                    if let Some(b) = self.buffers.get_mut(&buffer) {
                                        b.last = index;
                                    }
                                }
                                GroupResource::View(view) => {
                                    self.dispatch.textures.used(Some(view), None, index);
                                }
                                GroupResource::Sampler(sampler) => {
                                    self.dispatch.textures.used(None, Some(sampler), index);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            for id in touched.into_iter().flatten() {
                if let Some(b) = self.buffers.get_mut(&id) {
                    b.last = index;
                }
            }
        }
        Ok(())
    }
}

/// Compiles an admitted or reviewed kernel. Runs on any thread, inside the gate.
#[allow(unsafe_code)]
pub(super) fn compile(
    r: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    module: &StageModule,
) -> Result<vk::Pipeline, Error> {
    let words = module.code();
    // SAFETY: the words are a reviewed binary of the registry or were written by the
    // admission from a validated module with its bounds checks (never the caller's);
    // they declare the named entry point and only capabilities this device enabled.
    // The layout fits the module's interface and is live: the table entry keeps it while a
    // job may run, and the device's teardown waits for jobs inside the driver. The driver
    // synchronizes the cache itself.
    // The temporary shader module is destroyed once the pipeline exists or failed.
    unsafe {
        let shader =
            r.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
        let info = vk::ComputePipelineCreateInfo::default()
            .layout(layout)
            .stage(
                vk::PipelineShaderStageCreateInfo::default()
                    .module(shader)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .name(module.name()),
            );
        let made = r.create_compute_pipelines(cache, &[info], None);
        r.destroy_shader_module(shader, None);
        match made {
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
    }
}

/// The descriptor types a bind group's pool may need.
const DESCRIPTOR_TYPES: [vk::DescriptorType; 7] = [
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::SAMPLER,
];

enum Descriptor {
    Buffer(vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
}

/// The offsets a group command names, inside the stream's table.
fn slice_of(offsets: &[u32], first: u32, count: u32) -> Result<&[u32], Error> {
    let start = usize::try_from(first).ok();
    let len = usize::try_from(count).ok();
    start
        .zip(len)
        .and_then(|(start, len)| Some(start..start.checked_add(len)?))
        .and_then(|range| offsets.get(range))
        .ok_or(Error::Interface("group offsets outside the stream's table"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> ComputeLimits {
        ComputeLimits {
            bound_sets: 4,
            stage_uniform: 12,
            stage_storage: 8,
            stage_resources: 16,
            layout_uniform: 36,
            layout_uniform_dynamic: 8,
            layout_storage: 24,
            layout_storage_dynamic: 4,
            stage_sampled: 16,
            stage_samplers: 16,
            stage_storage_images: 4,
            layout_sampled: 96,
            layout_samplers: 96,
            layout_storage_images: 24,
        }
    }

    fn many(kind: BufferKind, dynamic: bool, n: u32, stages: Stages) -> Vec<LayoutBinding> {
        (0..n)
            .map(|i| LayoutBinding::new(i, kind, dynamic, stages))
            .collect()
    }

    const COMPUTE: Stages = Stages::new(true, false, false);

    #[test]
    fn the_scratch_holds_every_indirect_slot() {
        assert_eq!(SCRATCH_BYTES, 12 * MAX_INDIRECT as u64);
    }

    #[test]
    fn layouts_at_and_over_each_limit() {
        let l = limits();
        let one = |b: &[LayoutBinding]| l.check(&[b]);
        // Per stage storage buffers: 8 pass, 9 fail.
        assert!(one(&many(BufferKind::Storage, false, 8, COMPUTE)).is_ok());
        assert!(matches!(
            one(&many(BufferKind::Storage, false, 9, COMPUTE)),
            Err(Error::Layout(_))
        ));
        // Per stage uniform buffers: 12 pass, 13 fail.
        assert!(one(&many(BufferKind::Uniform, false, 12, COMPUTE)).is_ok());
        assert!(one(&many(BufferKind::Uniform, false, 13, COMPUTE)).is_err());
        // Per stage resources: 8 storage + 8 uniform = 16 pass, one more fails.
        let mut mixed = many(BufferKind::Storage, false, 8, COMPUTE);
        mixed.extend((8..16).map(|i| LayoutBinding::new(i, BufferKind::Uniform, false, COMPUTE)));
        assert!(one(&mixed).is_ok());
        mixed.push(LayoutBinding::new(16, BufferKind::Uniform, false, COMPUTE));
        assert!(one(&mixed).is_err());
        // Dynamic buffers: 4 storage pass, 5 fail; they also count as storage buffers.
        assert!(one(&many(BufferKind::Storage, true, 4, COMPUTE)).is_ok());
        assert!(one(&many(BufferKind::Storage, true, 5, COMPUTE)).is_err());
        assert!(one(&many(BufferKind::Uniform, true, 8, COMPUTE)).is_ok());
        assert!(one(&many(BufferKind::Uniform, true, 9, COMPUTE)).is_err());
    }

    #[test]
    fn pipeline_layouts_sum_their_sets_and_count_them() {
        let l = limits();
        let a = many(BufferKind::Storage, false, 4, COMPUTE);
        let b = many(BufferKind::Storage, false, 4, COMPUTE);
        let c = many(BufferKind::Storage, false, 1, COMPUTE);
        // Each set is fine; together they pass at 8 and fail at 9 per stage.
        assert!(l.check(&[&a, &b]).is_ok());
        assert!(l.check(&[&a, &b, &c]).is_err());
        // Different stages do not add up.
        let v = many(
            BufferKind::Storage,
            false,
            8,
            Stages::new(false, true, false),
        );
        assert!(l.check(&[&b, &v]).is_ok());
        // Sets: 4 pass, 5 fail even when empty of cost.
        let none: &[LayoutBinding] = &[];
        assert!(l.check(&[none; 4]).is_ok());
        assert!(matches!(l.check(&[none; 5]), Err(Error::Layout(_))));
        // The crate's own cap applies when the device allows more.
        let wide = ComputeLimits {
            bound_sets: 64,
            ..l
        };
        assert!(wide.check(&[none; MAX_SETS]).is_ok());
        assert!(wide.check(&[none; MAX_SETS + 1]).is_err());
    }

    #[test]
    fn group_offsets_stay_inside_the_table() {
        let table = [1, 2, 3, 4];
        assert_eq!(slice_of(&table, 1, 2).ok(), Some(&table[1..3]));
        assert_eq!(slice_of(&table, 4, 0).ok(), Some(&table[4..]));
        assert!(slice_of(&table, 3, 2).is_err());
        assert!(slice_of(&table, u32::MAX, 2).is_err());
        assert!(slice_of(&table, 2, u32::MAX).is_err());
    }
}
