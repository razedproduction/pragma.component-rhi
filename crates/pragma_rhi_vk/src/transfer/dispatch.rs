//! Native compute translator (DECISIONS.md #53): descriptor layouts, pipeline layouts,
//! compute pipelines of registry modules, bind groups over buffers, and the command stream
//! of copies, clears and (indirect) dispatches that the facade submits.
//!
//! Layouts and pipelines are structural and live as long as the device; bind groups are
//! per-instance and retire after their last submission. Every object is named by an id that
//! is never reused, so a foreign or destroyed id is rejected here even without the facade.
use super::{Device, Error, NEXT, next_id};
use crate::registry::{Access, TrustedModule};
use ash::vk;
use std::collections::HashMap;

/// Most distinct descriptor set layouts, pipeline layouts and pipelines per device.
pub const MAX_OBJECTS: usize = 256;
/// Most live bind groups per device.
pub const MAX_GROUPS: usize = 4096;
/// Most descriptor sets in a pipeline layout.
pub const MAX_SETS: usize = 8;
/// Most bindings in one descriptor set layout.
pub const MAX_BINDINGS: usize = 32;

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

/// One binding of a descriptor set layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct LayoutBinding {
    /// The binding number.
    pub binding: u32,
    /// Uniform or storage buffer.
    pub kind: BufferKind,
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
            kind,
            dynamic,
            stages,
        }
    }
    fn descriptor(self) -> vk::DescriptorType {
        match (self.kind, self.dynamic) {
            (BufferKind::Uniform, false) => vk::DescriptorType::UNIFORM_BUFFER,
            (BufferKind::Uniform, true) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            (BufferKind::Storage, false) => vk::DescriptorType::STORAGE_BUFFER,
            (BufferKind::Storage, true) => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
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
    /// Holds indirect dispatch arguments.
    pub indirect: bool,
}

impl BufferUse {
    /// The given usages.
    pub const fn new(storage: bool, uniform: bool, indirect: bool) -> Self {
        Self {
            storage,
            uniform,
            indirect,
        }
    }
}

/// One resource of a bind group: a range of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GroupEntry {
    /// The binding number.
    pub binding: u32,
    /// The buffer's id.
    pub buffer: u64,
    /// Start of the range; with a dynamic binding, the base the dynamic offset is added to.
    pub offset: u64,
    /// Length of the range, not zero.
    pub size: u64,
}

impl GroupEntry {
    /// A buffer range at a binding.
    pub const fn new(binding: u32, buffer: u64, offset: u64, size: u64) -> Self {
        Self {
            binding,
            buffer,
            offset,
            size,
        }
    }
}

/// One queue command. Ids come from the device that submits them.
/// ```
/// use pragma_rhi_vk::Command;
/// let commands = [Command::Clear(1, 0, 16), Command::Dispatch([1, 1, 1])];
/// assert_eq!(commands.len(), 2);
/// ```
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum Command<'a> {
    /// Source, source offset, destination, destination offset, bytes.
    Copy(u64, u64, u64, u64, u64),
    /// Destination, offset, bytes.
    Clear(u64, u64, u64),
    /// Binds a compute pipeline.
    Pipeline(u64),
    /// Binds a group at a set index with its dynamic offsets, in binding order.
    Group {
        /// Set index.
        index: u32,
        /// The group's id.
        group: u64,
        /// One offset per dynamic binding of the group's layout.
        offsets: &'a [u32],
    },
    /// Dispatches workgroups.
    Dispatch([u32; 3]),
    /// Dispatches with counts read from a buffer: id and offset of three words.
    DispatchIndirect(u64, u64),
}

struct SetLayout {
    raw: vk::DescriptorSetLayout,
    bindings: Vec<LayoutBinding>,
    dynamic: usize,
}

struct PipelineLayout {
    raw: vk::PipelineLayout,
    sets: Vec<u64>,
}

struct Pipeline {
    raw: vk::Pipeline,
    layout: u64,
    module: TrustedModule,
}

struct Group {
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: u64,
    entries: Vec<GroupEntry>,
    last: u64,
    dead: bool,
}

/// The device's compute translator state.
#[derive(Default)]
pub(super) struct State {
    set_layouts: HashMap<u64, SetLayout>,
    set_keys: HashMap<Vec<LayoutBinding>, u64>,
    pipeline_layouts: HashMap<u64, PipelineLayout>,
    layout_keys: HashMap<Vec<u64>, u64>,
    pipelines: HashMap<u64, Pipeline>,
    pipeline_keys: HashMap<(u64, u8), u64>,
    groups: HashMap<u64, Group>,
}

impl State {
    #[allow(unsafe_code)]
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        // SAFETY: called once during exclusive teardown after the device drained, so no
        // submission uses these handles. Each handle was created by this device and is
        // removed from its table here, so it is destroyed exactly once.
        unsafe {
            for (_, group) in self.groups.drain() {
                r.destroy_descriptor_pool(group.pool, None);
            }
            for (_, pipeline) in self.pipelines.drain() {
                r.destroy_pipeline(pipeline.raw, None);
            }
            for (_, layout) in self.pipeline_layouts.drain() {
                r.destroy_pipeline_layout(layout.raw, None);
            }
            for (_, layout) in self.set_layouts.drain() {
                r.destroy_descriptor_set_layout(layout.raw, None);
            }
        }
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
        self.allocate_flags(size, false, flags).map(|(id, _)| id)
    }

    /// A descriptor set layout of buffer bindings. Equal layouts share one id. Bindings must
    /// be unique and not empty.
    #[allow(unsafe_code)]
    pub fn create_set_layout(&mut self, bindings: &[LayoutBinding]) -> Result<u64, Error> {
        self.run(|d| {
            if bindings.is_empty() || bindings.len() > MAX_BINDINGS {
                return Err(Error::Invalid);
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
                return Err(Error::Invalid);
            }
            if let Some(id) = d.dispatch.set_keys.get(&key) {
                return Ok(*id);
            }
            if d.dispatch.set_layouts.len() >= MAX_OBJECTS {
                return Err(Error::Memory(0));
            }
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
            d.dispatch.set_keys.insert(key.clone(), id);
            d.dispatch.set_layouts.insert(
                id,
                SetLayout {
                    raw,
                    bindings: key,
                    dynamic,
                },
            );
            Ok(id)
        })
    }

    /// A pipeline layout over descriptor set layouts, in set order. Equal layouts share an id.
    #[allow(unsafe_code)]
    pub fn create_pipeline_layout(&mut self, sets: &[u64]) -> Result<u64, Error> {
        self.run(|d| {
            if sets.len() > MAX_SETS {
                return Err(Error::Invalid);
            }
            let mut raw_sets = Vec::new();
            raw_sets
                .try_reserve_exact(sets.len())
                .map_err(|_| Error::Memory(0))?;
            for set in sets {
                raw_sets.push(
                    d.dispatch
                        .set_layouts
                        .get(set)
                        .ok_or(Error::ForeignOwner)?
                        .raw,
                );
            }
            if let Some(id) = d.dispatch.layout_keys.get(sets) {
                return Ok(*id);
            }
            if d.dispatch.pipeline_layouts.len() >= MAX_OBJECTS {
                return Err(Error::Memory(0));
            }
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
            d.dispatch.layout_keys.insert(sets.to_vec(), id);
            d.dispatch.pipeline_layouts.insert(
                id,
                PipelineLayout {
                    raw,
                    sets: sets.to_vec(),
                },
            );
            Ok(id)
        })
    }

    /// A compute pipeline of a registry module. The layout must declare, in the compute
    /// stage, every binding of the module's reviewed interface with the matching buffer
    /// kind. Equal requests share one id.
    #[allow(unsafe_code)]
    pub fn create_compute_pipeline(
        &mut self,
        layout: u64,
        module: TrustedModule,
    ) -> Result<u64, Error> {
        self.run(|d| {
            let interface = module.interface();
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
            let pipeline_layout = d
                .dispatch
                .pipeline_layouts
                .get(&layout)
                .ok_or(Error::ForeignOwner)?;
            for slot in interface.slots {
                let set = usize::try_from(slot.set)
                    .ok()
                    .and_then(|i| pipeline_layout.sets.get(i))
                    .and_then(|id| d.dispatch.set_layouts.get(id))
                    .ok_or(Error::Interface("the layout lacks a set of the module"))?;
                let binding = set
                    .bindings
                    .iter()
                    .find(|b| b.binding == slot.binding)
                    .ok_or(Error::Interface("the layout lacks a binding of the module"))?;
                let kind = match slot.access {
                    Access::Uniform => BufferKind::Uniform,
                    Access::ReadOnly | Access::ReadWrite => BufferKind::Storage,
                };
                if binding.kind != kind || !binding.stages.compute {
                    return Err(Error::Interface(
                        "a binding's buffer kind or stage differs from the module's",
                    ));
                }
            }
            let key = (layout, module.index());
            if let Some(id) = d.dispatch.pipeline_keys.get(&key) {
                return Ok(*id);
            }
            if d.dispatch.pipelines.len() >= MAX_OBJECTS {
                return Err(Error::Memory(0));
            }
            d.dispatch
                .pipelines
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            d.dispatch
                .pipeline_keys
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            let words = module.words();
            let layout_raw = pipeline_layout.raw;
            // SAFETY: the words are the reviewed binary of the registry (never the caller's),
            // the layout is live in this device's table, and the entry point is `main`.
            // The temporary shader module is destroyed once the pipeline exists or failed.
            let raw = unsafe {
                let shader = d.raw.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&words),
                    None,
                )?;
                let info = vk::ComputePipelineCreateInfo::default()
                    .layout(layout_raw)
                    .stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .module(shader)
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .name(c"main"),
                    );
                let made = d.raw.create_compute_pipelines(d.cache.raw, &[info], None);
                d.raw.destroy_shader_module(shader, None);
                match made {
                    Ok(list) => *list.first().ok_or(Error::Invalid)?,
                    Err((partial, e)) => {
                        for p in partial {
                            d.raw.destroy_pipeline(p, None);
                        }
                        return Err(Error::from(e));
                    }
                }
            };
            d.dispatch.pipeline_keys.insert(key, id);
            d.dispatch.pipelines.insert(
                id,
                Pipeline {
                    raw,
                    layout,
                    module,
                },
            );
            Ok(id)
        })
    }

    /// A bind group: one buffer range for every binding of `layout`. The buffers must have
    /// the matching usage, and the ranges fit the buffer, the device limits and its offset
    /// alignment.
    #[allow(unsafe_code)]
    pub fn create_bind_group(&mut self, layout: u64, entries: &[GroupEntry]) -> Result<u64, Error> {
        self.run(|d| {
            let set_layout = d
                .dispatch
                .set_layouts
                .get(&layout)
                .ok_or(Error::ForeignOwner)?;
            if entries.len() != set_layout.bindings.len() || d.dispatch.groups.len() >= MAX_GROUPS {
                return Err(Error::Invalid);
            }
            let limits = d.adapter.props.limits;
            let mut sizes: [u32; 4] = [0; 4];
            let mut infos = Vec::new();
            infos
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::Memory(0))?;
            let mut stored = Vec::new();
            stored
                .try_reserve_exact(entries.len())
                .map_err(|_| Error::Memory(0))?;
            for binding in &set_layout.bindings {
                let entry = entries
                    .iter()
                    .find(|e| e.binding == binding.binding)
                    .ok_or(Error::Invalid)?;
                let buffer = d.get(entry.buffer)?;
                let (needed, range, alignment) = match binding.kind {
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
                    || entry.size == 0
                    || entry.size > range
                    || entry.size & 3 != 0
                    || !aligned(entry.offset, alignment)
                    || entry
                        .offset
                        .checked_add(entry.size)
                        .is_none_or(|end| end > buffer.size)
                {
                    return Err(Error::Invalid);
                }
                let slot = match (binding.kind, binding.dynamic) {
                    (BufferKind::Uniform, false) => 0,
                    (BufferKind::Uniform, true) => 1,
                    (BufferKind::Storage, false) => 2,
                    (BufferKind::Storage, true) => 3,
                };
                if let Some(n) = sizes.get_mut(slot) {
                    *n = n.saturating_add(1);
                }
                infos.push(
                    vk::DescriptorBufferInfo::default()
                        .buffer(buffer.raw)
                        .offset(entry.offset)
                        .range(entry.size),
                );
                stored.push(*entry);
            }
            let pool_sizes: Vec<_> = [
                vk::DescriptorType::UNIFORM_BUFFER,
                vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
            ]
            .into_iter()
            .zip(sizes)
            .filter(|(_, n)| *n > 0)
            .map(|(ty, n)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n))
            .collect();
            let layout_raw = set_layout.raw;
            d.dispatch
                .groups
                .try_reserve(1)
                .map_err(|_| Error::Memory(0))?;
            let id = next_id(&NEXT)?;
            // SAFETY: a private one-set pool sized exactly for the layout's descriptors; the
            // set layout is live; each write names a binding of the layout with a buffer
            // range checked above against usage, size, limits and alignment. The pool is
            // destroyed on any failure before the group is registered.
            let (pool, set) = unsafe {
                let pool = d.raw.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )?;
                let layouts = [layout_raw];
                let set = match d.raw.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                ) {
                    Ok(sets) => sets.first().copied(),
                    Err(e) => {
                        d.raw.destroy_descriptor_pool(pool, None);
                        return Err(Error::from(e));
                    }
                };
                let Some(set) = set else {
                    d.raw.destroy_descriptor_pool(pool, None);
                    return Err(Error::Invalid);
                };
                let writes: Vec<_> = set_layout
                    .bindings
                    .iter()
                    .zip(&infos)
                    .map(|(binding, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(binding.binding)
                            .descriptor_type(binding.descriptor())
                            .buffer_info(core::slice::from_ref(info))
                    })
                    .collect();
                d.raw.update_descriptor_sets(&writes, &[]);
                (pool, set)
            };
            d.dispatch.groups.insert(
                id,
                Group {
                    pool,
                    set,
                    layout,
                    entries: stored,
                    last: 0,
                    dead: false,
                },
            );
            Ok(id)
        })
    }

    /// Invalidate a bind group now and free it after its last submission.
    pub fn release_group(&mut self, id: u64) {
        if let Some(group) = self.dispatch.groups.get_mut(&id) {
            group.dead = true;
        }
        if !self.lost {
            self.retire_groups();
        }
    }

    #[allow(unsafe_code)]
    pub(super) fn retire_groups(&mut self) {
        let completed = self.completed;
        let raw = &self.raw;
        self.dispatch.groups.retain(|_, group| {
            if !group.dead || group.last > completed {
                return true;
            }
            // SAFETY: released and every submission that used the set has completed, so the
            // pool and its set are idle; removed from the table here, destroyed once.
            unsafe { raw.destroy_descriptor_pool(group.pool, None) };
            false
        });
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
            .get(&pipeline.ok_or(Error::Invalid)?)
            .ok_or(Error::ForeignOwner)?;
        let layout = state
            .pipeline_layouts
            .get(&pipeline.layout)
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
                .filter(|g| !g.dead)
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
            for binding in &set_layout.bindings {
                let entry = group
                    .entries
                    .iter()
                    .find(|e| e.binding == binding.binding)
                    .ok_or(Error::Invalid)?;
                let extra = if binding.dynamic {
                    u64::from(*next.next().ok_or(Error::Invalid)?)
                } else {
                    0
                };
                let alignment = match binding.kind {
                    BufferKind::Uniform => limits.min_uniform_buffer_offset_alignment,
                    BufferKind::Storage => limits.min_storage_buffer_offset_alignment,
                };
                let start = entry.offset.checked_add(extra).ok_or(Error::Invalid)?;
                let end = start.checked_add(entry.size).ok_or(Error::Invalid)?;
                if !aligned(extra, alignment) || end > self.get(entry.buffer)?.size {
                    return Err(Error::Interface("a dynamic offset leaves its buffer"));
                }
            }
        }
        // Each binding the module reads must cover what its declared type needs.
        for slot in pipeline.module.interface().slots {
            let size = usize::try_from(slot.set)
                .ok()
                .and_then(|i| bound.get(i).copied().flatten())
                .and_then(|(id, _)| state.groups.get(&id))
                .and_then(|g| g.entries.iter().find(|e| e.binding == slot.binding))
                .map_or(0, |e| e.size);
            if size < slot.min_size {
                return Err(Error::Interface(
                    "a bound range is smaller than the module needs",
                ));
            }
        }
        Ok(pipeline)
    }

    /// Validate the whole stream, then record and submit it as timeline value `index`.
    /// A rejected stream changes nothing. Barriers are global between commands (#37, #53).
    pub fn submit_commands(&mut self, commands: &[Command<'_>], index: u64) -> Result<(), Error> {
        self.run(|d| d.execute_commands(commands, index))
    }

    fn validate_commands(&self, commands: &[Command<'_>]) -> Result<(), Error> {
        let limits = self.adapter.props.limits;
        let mut pipeline = None;
        let mut bound: [Option<(u64, &[u32])>; MAX_SETS] = [None; MAX_SETS];
        for command in commands {
            match *command {
                Command::Copy(a, x, b, y, n) => {
                    if a == b {
                        return Err(Error::Invalid);
                    }
                    self.range(a, x, n)?;
                    self.range(b, y, n)?;
                }
                Command::Clear(a, x, n) => {
                    self.range(a, x, n)?;
                }
                Command::Pipeline(id) => {
                    self.dispatch
                        .pipelines
                        .get(&id)
                        .ok_or(Error::ForeignOwner)?;
                    pipeline = Some(id);
                }
                Command::Group {
                    index,
                    group,
                    offsets,
                } => {
                    let slot = usize::try_from(index)
                        .ok()
                        .and_then(|i| bound.get_mut(i))
                        .ok_or(Error::Invalid)?;
                    self.dispatch
                        .groups
                        .get(&group)
                        .filter(|g| !g.dead)
                        .ok_or(Error::ForeignOwner)?;
                    *slot = Some((group, offsets));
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
                        return Err(Error::Invalid);
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(unsafe_code)]
    fn execute_commands(&mut self, commands: &[Command<'_>], index: u64) -> Result<(), Error> {
        if self.submitted.checked_add(1) != Some(index) {
            return Err(Error::Invalid);
        }
        self.validate_commands(commands)?;
        let at = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.until)
            .map(|(i, _)| i)
            .ok_or(Error::Invalid)?;
        let until = self.slots.get(at).ok_or(Error::Invalid)?.until;
        if until > self.completed {
            self.poll(Some(until))?;
        }
        let slot = self.slots.get(at).ok_or(Error::Invalid)?;
        let cmd = slot.cmd;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::DRAW_INDIRECT;
        use vk::AccessFlags as A;
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_access_mask(
                A::SHADER_READ
                    | A::SHADER_WRITE
                    | A::UNIFORM_READ
                    | A::TRANSFER_READ
                    | A::TRANSFER_WRITE
                    | A::INDIRECT_COMMAND_READ,
            )];
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_access_mask(A::HOST_READ | A::HOST_WRITE)];
        let mut pipeline = None;
        let mut bound: [Option<(u64, &[u32])>; MAX_SETS] = [None; MAX_SETS];
        // SAFETY: the stream was validated above: every id names a live buffer, group or
        // pipeline of this device, ranges and counts are within bounds and limits, and the
        // groups match the pipeline layout with the right number of dynamic offsets. The
        // slot's pool was drained (timeline wait above), so reset and recording are
        // exclusive. A global dependency orders every command after all earlier writes, and
        // the queue is exclusive. Buffers, groups and pipelines are pinned until the
        // timeline value `index` below completes, by their last-use indices.
        unsafe {
            self.raw
                .reset_command_pool(slot.pool, vk::CommandPoolResetFlags::empty())?;
            self.raw.begin_command_buffer(cmd, &begin)?;
            for command in commands {
                let moves = !matches!(command, Command::Pipeline(_) | Command::Group { .. });
                if moves {
                    self.raw.cmd_pipeline_barrier(
                        cmd,
                        stages,
                        stages,
                        vk::DependencyFlags::empty(),
                        &barrier,
                        &[],
                        &[],
                    );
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
                    Command::Pipeline(id) => {
                        let p = self.dispatch.pipelines.get(&id).ok_or(Error::Invalid)?;
                        self.raw
                            .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p.raw);
                        pipeline = Some(id);
                    }
                    Command::Group {
                        index,
                        group,
                        offsets,
                    } => {
                        let slot = usize::try_from(index)
                            .ok()
                            .and_then(|i| bound.get_mut(i))
                            .ok_or(Error::Invalid)?;
                        *slot = Some((group, offsets));
                    }
                    Command::Dispatch(_) | Command::DispatchIndirect(..) => {
                        let p = self
                            .dispatch
                            .pipelines
                            .get(&pipeline.ok_or(Error::Invalid)?)
                            .ok_or(Error::Invalid)?;
                        let layout = self
                            .dispatch
                            .pipeline_layouts
                            .get(&p.layout)
                            .ok_or(Error::Invalid)?;
                        for set_index in 0..layout.sets.len() {
                            let (id, offsets) = bound
                                .get(set_index)
                                .copied()
                                .flatten()
                                .ok_or(Error::Invalid)?;
                            let group = self.dispatch.groups.get(&id).ok_or(Error::Invalid)?;
                            self.raw.cmd_bind_descriptor_sets(
                                cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                layout.raw,
                                set_index as u32,
                                &[group.set],
                                offsets,
                            );
                        }
                        match *command {
                            Command::Dispatch([x, y, z]) => self.raw.cmd_dispatch(cmd, x, y, z),
                            Command::DispatchIndirect(buffer, offset) => self
                                .raw
                                .cmd_dispatch_indirect(cmd, self.get(buffer)?.raw, offset),
                            _ => {}
                        }
                    }
                }
            }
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
            let values = [index];
            let signals = [self.semaphore];
            let buffers = [cmd];
            let mut timeline =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            let info = vk::SubmitInfo::default()
                .command_buffers(&buffers)
                .signal_semaphores(&signals)
                .push_next(&mut timeline);
            self.raw
                .queue_submit(self.queue, &[info], vk::Fence::null())?;
        }
        if let Some(slot) = self.slots.get_mut(at) {
            slot.until = index;
        }
        self.submitted = index;
        for command in commands {
            let mut touched = [None; 2];
            match *command {
                Command::Copy(a, _, b, _, _) => touched = [Some(a), Some(b)],
                Command::Clear(a, _, _) | Command::DispatchIndirect(a, _) => touched[0] = Some(a),
                Command::Group { group, .. } => {
                    if let Some(g) = self.dispatch.groups.get_mut(&group) {
                        g.last = index;
                        for entry in &g.entries {
                            if let Some(b) = self.buffers.get_mut(&entry.buffer) {
                                b.last = index;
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
