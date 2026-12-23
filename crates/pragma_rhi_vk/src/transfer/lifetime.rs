//! Lifetimes of descriptor set layouts, pipeline layouts, pipelines and bind groups
//! (DECISIONS.md #72).
//!
//! Every successful creation gives the caller one handle, also when an equal object already
//! exists and its id is returned again. An object also counts its users: the pipelines of a
//! pipeline layout, the pipeline layouts and bind groups of a set layout, and the translator
//! itself for its private kernels. It is destroyed when nobody holds a handle, nobody uses it
//! and every submission that names it has completed. Layouts are only named by a submission
//! through their users, so they go with the last of those.
//!
//! Pipelines and groups without a handle wait in one queue ordered by their last submission,
//! next to the retirement of buffers and textures: releasing costs the queue, not a walk over
//! what is alive.
use super::Error;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Who still needs an object.
#[derive(Debug)]
pub(super) struct Life {
    /// Creations the caller has not released.
    handles: u64,
    /// Objects of the translator that need it.
    users: u64,
    /// The last accepted submission that names it.
    pub(super) last: u64,
    /// Whether the retirement queue holds an entry for it.
    queued: bool,
}

/// What is to be done with an object whose turn in the queue has come.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Turn {
    /// It was created again meanwhile.
    Keep,
    /// A later submission than the queue knew of names it.
    Wait(u64),
    /// Nothing needs it.
    Free,
}

impl Life {
    /// A new object with one handle.
    pub(super) const fn new() -> Self {
        Self {
            handles: 1,
            users: 0,
            last: 0,
            queued: false,
        }
    }

    /// One more handle to the same object.
    pub(super) fn acquire(&mut self) {
        self.handles = self.handles.saturating_add(1);
    }

    /// Gives one handle back; one too many changes nothing.
    pub(super) fn release(&mut self) {
        self.handles = self.handles.saturating_sub(1);
    }

    /// One more object needs this one.
    pub(super) fn hold(&mut self) {
        self.users = self.users.saturating_add(1);
    }

    /// An object that needed this one is gone.
    pub(super) fn let_go(&mut self) {
        self.users = self.users.saturating_sub(1);
    }

    /// Whether the caller may still name it.
    pub(super) const fn named(&self) -> bool {
        self.handles > 0
    }

    /// Whether nobody holds or uses it. Submissions may still be running.
    pub(super) const fn unused(&self) -> bool {
        self.handles == 0 && self.users == 0
    }

    /// Whether it is to be queued now: unused, and not queued yet.
    pub(super) fn enqueue(&mut self) -> bool {
        self.unused() && !std::mem::replace(&mut self.queued, true)
    }

    /// Its entry left the queue: what now, with the submissions up to `completed` done?
    pub(super) fn turn(&mut self, completed: u64) -> Turn {
        if !self.unused() {
            self.queued = false;
            Turn::Keep
        } else if self.last > completed {
            Turn::Wait(self.last)
        } else {
            Turn::Free
        }
    }
}

/// The objects that wait for submissions themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Kind {
    Group,
    Compute,
    Render,
}

/// Unused objects by the submission they wait for, the oldest first.
#[derive(Default)]
pub(super) struct Retiring(BinaryHeap<Reverse<(u64, Kind, u64)>>);

impl Retiring {
    /// Room for an entry of each of `objects` live objects, so that releasing one never
    /// allocates.
    pub(super) fn reserve(&mut self, objects: usize) -> Result<(), Error> {
        self.0
            .try_reserve(objects.saturating_sub(self.0.len()))
            .map_err(|_| Error::Memory(0))
    }

    pub(super) fn push(&mut self, last: u64, kind: Kind, id: u64) {
        self.0.push(Reverse((last, kind, id)));
    }

    /// Takes the next object whose submission is among those up to `completed`.
    pub(super) fn due(&mut self, completed: u64) -> Option<(Kind, u64)> {
        let Reverse((last, _, _)) = self.0.peek()?;
        if *last > completed {
            return None;
        }
        self.0.pop().map(|Reverse((_, kind, id))| (kind, id))
    }

    /// The first submission an object of one of `kinds` waits for. Walks the queue: only for
    /// a full table, which is about to wait anyway.
    pub(super) fn oldest(&self, kinds: &[Kind]) -> Option<u64> {
        self.0
            .iter()
            .filter(|Reverse((_, kind, _))| kinds.contains(kind))
            .map(|Reverse((last, _, _))| *last)
            .min()
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::{MAX_GROUPS, MAX_OBJECTS};
    use super::super::pools::MAX_SPARE;
    use super::super::render::{ColorTargetSpec, DepthStateSpec, RenderPipelineSpec};
    use super::super::texture::TexelFormat;
    use super::*;
    use crate::transfer::{Device, FAILURE, Fault};
    use crate::{
        BufferKind, BufferUse, Command, GroupEntry, LayoutBinding, Loader, Stages, TrustedModule,
    };

    type T = Result<(), Error>;

    #[test]
    fn an_object_is_unused_once_handles_and_users_are_gone() {
        let mut life = Life::new();
        life.acquire();
        life.hold();
        life.release();
        assert!(life.named() && !life.enqueue());
        life.release();
        assert!(!life.named() && !life.unused() && !life.enqueue());
        // One release too many does not reach the user's share.
        life.release();
        assert!(!life.unused());
        life.let_go();
        assert!(life.enqueue(), "queued once");
        assert!(!life.enqueue(), "and only once");
        life.last = 5;
        assert_eq!(life.turn(4), Turn::Wait(5));
        life.acquire();
        assert_eq!(life.turn(5), Turn::Keep);
        life.release();
        assert!(life.enqueue(), "a revived object is queued again");
        assert_eq!(life.turn(5), Turn::Free);
    }

    #[test]
    fn the_queue_gives_the_oldest_submission_first() -> T {
        let mut queue = Retiring::default();
        queue.reserve(3)?;
        queue.push(7, Kind::Group, 1);
        queue.push(3, Kind::Render, 2);
        queue.push(5, Kind::Group, 3);
        assert_eq!(queue.oldest(&[Kind::Group]), Some(5));
        assert_eq!(queue.oldest(&[Kind::Compute]), None);
        assert_eq!(queue.due(2), None);
        assert_eq!(queue.due(5), Some((Kind::Render, 2)));
        assert_eq!(queue.due(5), Some((Kind::Group, 3)));
        assert_eq!(queue.due(5), None);
        assert_eq!(queue.due(7), Some((Kind::Group, 1)));
        Ok(())
    }

    fn device() -> Result<Device, Error> {
        Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?
            .open()
    }

    /// Live set layouts, pipeline layouts, compute pipelines, render pipelines and groups.
    fn live(d: &Device) -> [usize; 5] {
        d.dispatch.live()
    }

    /// The bindings of the `particle` kernel and five more whose stages spell `n` in base 7.
    fn bindings(n: usize) -> Vec<LayoutBinding> {
        let compute = Stages::new(true, false, false);
        let mut all = vec![
            LayoutBinding::new(0, BufferKind::Storage, false, compute),
            LayoutBinding::new(1, BufferKind::Uniform, false, compute),
        ];
        let mut rest = n;
        for binding in 2..7 {
            let bits = (rest % 7).saturating_add(1);
            rest /= 7;
            let stages = Stages::new(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
            all.push(LayoutBinding::new(
                binding,
                BufferKind::Uniform,
                false,
                stages,
            ));
        }
        all
    }

    /// The `n`th set layout, its pipeline layout and a kernel over it.
    fn kernel(d: &mut Device, n: usize) -> Result<[u64; 3], Error> {
        let set = d.create_set_layout(&bindings(n))?;
        let layout = d.create_pipeline_layout(&[set])?;
        let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
        Ok([set, layout, d.create_compute_pipeline(layout, module)?])
    }

    fn release(d: &mut Device, [set, layout, pipeline]: [u64; 3]) {
        d.release_set_layout(set);
        d.release_pipeline_layout(layout);
        d.release_pipeline(pipeline);
    }

    struct Buffers {
        particles: u64,
        params: u64,
    }

    fn buffers(d: &mut Device) -> Result<Buffers, Error> {
        Ok(Buffers {
            particles: d.allocate_buffer(64, BufferUse::new(true, false, false))?,
            params: d.allocate_buffer(256, BufferUse::new(false, true, false))?,
        })
    }

    fn group(d: &mut Device, set: u64, b: &Buffers) -> Result<u64, Error> {
        let mut entries = vec![GroupEntry::new(0, b.particles, 0, 64)];
        entries.extend((1..7).map(|n| GroupEntry::new(n, b.params, 0, 16)));
        d.create_bind_group(set, &entries)
    }

    fn dispatch(d: &mut Device, pipeline: u64, group: u64) -> Result<u64, Error> {
        d.record(Command::Pipeline(pipeline))?;
        d.record_group(0, group, &[])?;
        d.record(Command::Dispatch([1, 1, 1]))?;
        let next = d.submitted.saturating_add(1);
        d.submit_recorded(next)?;
        Ok(next)
    }

    /// A pipeline of the particle draw that differs from others by its depth bias.
    fn draw(d: &mut Device, layout: u64, n: usize) -> Result<u64, Error> {
        let module = |name| TrustedModule::named(name).ok_or(Error::Invalid);
        let targets = [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm))];
        let mut depth = DepthStateSpec::new(TexelFormat::Depth32Float);
        depth.bias_constant = i32::try_from(n).map_err(|_| Error::Invalid)?;
        let mut spec = RenderPipelineSpec::new(layout, module("particleVS")?);
        spec.fragment = Some(module("particlePS")?.into());
        spec.targets = &targets;
        spec.depth = Some(depth);
        d.create_render_pipeline(&spec)
    }

    fn draw_layout(d: &mut Device) -> Result<[u64; 2], Error> {
        let vertex = Stages::new(false, true, false);
        let set =
            d.create_set_layout(&[LayoutBinding::new(0, BufferKind::Storage, false, vertex)])?;
        Ok([set, d.create_pipeline_layout(&[set])?])
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn more_objects_than_the_limit_come_and_go() -> T {
        let mut d = device()?;
        for n in 0..MAX_OBJECTS + 100 {
            let made = kernel(&mut d, n)?;
            release(&mut d, made);
            assert_eq!(live(&d), [0; 5], "{n}");
        }
        let [set, layout] = draw_layout(&mut d)?;
        for n in 0..MAX_OBJECTS + 100 {
            let pipeline = draw(&mut d, layout, n)?;
            assert_eq!(live(&d), [1, 1, 0, 1, 0]);
            d.release_pipeline(pipeline);
        }
        d.release_set_layout(set);
        d.release_pipeline_layout(layout);
        assert_eq!(live(&d), [0; 5]);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn what_a_submission_uses_stays_until_it_completes() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        let used = dispatch(&mut d, made[2], bound)?;
        release(&mut d, made);
        d.release_group(bound);
        // Completion is only learned by polling, so all of it still waits.
        assert_eq!(live(&d), [1, 1, 1, 0, 1]);
        // None of it can be named again.
        assert!(d.create_pipeline_layout(&[made[0]]).is_err());
        assert!(group(&mut d, made[0], &b).is_err());
        assert!(dispatch(&mut d, made[2], bound).is_err());
        d.poll(Some(used))?;
        assert_eq!(live(&d), [0; 5]);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn users_keep_a_layout_without_a_handle() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        d.release_set_layout(made[0]);
        d.release_pipeline_layout(made[1]);
        assert_eq!(live(&d), [1, 1, 1, 0, 1]);
        dispatch(&mut d, made[2], bound)?;
        // An equal layout is the same object while anything uses it, so what is made from it
        // now fits what was made from it before.
        let set = d.create_set_layout(&bindings(1))?;
        assert_eq!(set, made[0]);
        let other = group(&mut d, set, &b)?;
        let last = dispatch(&mut d, made[2], other)?;
        d.release_set_layout(set);
        d.release_pipeline(made[2]);
        d.release_group(other);
        d.poll(Some(last))?;
        assert_eq!(live(&d), [1, 0, 0, 0, 1], "the group holds its layout");
        d.release_group(bound);
        assert_eq!(live(&d), [0; 5]);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn equal_objects_live_until_every_handle_is_released() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        assert_eq!(kernel(&mut d, 1)?, made);
        let bound = group(&mut d, made[0], &b)?;
        release(&mut d, made);
        dispatch(&mut d, made[2], bound)?;
        assert_eq!(kernel(&mut d, 1)?, made);
        release(&mut d, made);
        release(&mut d, made);
        // Released in flight and created again: the same object, with one handle.
        assert_eq!(kernel(&mut d, 1)?, made);
        let last = dispatch(&mut d, made[2], bound)?;
        d.poll(Some(last))?;
        assert_eq!(live(&d), [1, 1, 1, 0, 1]);
        dispatch(&mut d, made[2], bound)?;
        release(&mut d, made);
        // One release too many is ignored.
        release(&mut d, made);
        let [set, layout] = draw_layout(&mut d)?;
        let first = draw(&mut d, layout, 1)?;
        assert_eq!(draw(&mut d, layout, 1)?, first);
        assert_ne!(draw(&mut d, layout, 2)?, first);
        d.release_pipeline(first);
        assert_eq!(live(&d)[3], 2);
        d.release_pipeline(first);
        assert_eq!(live(&d)[3], 1);
        d.release_set_layout(set);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn recorded_commands_do_not_keep_a_released_pipeline() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        d.record(Command::Pipeline(made[2]))?;
        d.record_group(0, bound, &[])?;
        d.record(Command::Dispatch([1, 1, 1]))?;
        d.release_pipeline(made[2]);
        assert_eq!(live(&d)[2], 0);
        assert!(matches!(d.submit_recorded(1), Err(Error::ForeignOwner)));
        // A stream the queue did not take pins nothing.
        let again = kernel(&mut d, 1)?;
        FAILURE.set(Some(Fault::Submit));
        assert!(dispatch(&mut d, again[2], bound).is_err());
        d.release_pipeline(again[2]);
        assert_eq!(live(&d)[2], 0);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_full_table_is_a_typed_error_until_something_is_released() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let mut made = Vec::new();
        for n in 0..MAX_OBJECTS {
            made.push(kernel(&mut d, n)?);
        }
        let limit = |r: Result<u64, Error>| match r {
            Err(Error::Limit { limit, max, .. }) => Some((limit, max as usize)),
            _ => None,
        };
        let set = d.create_set_layout(&bindings(MAX_OBJECTS));
        assert_eq!(limit(set), Some(("live_bind_group_layouts", MAX_OBJECTS)));
        let layout = d.create_pipeline_layout(&[made[0][0], made[1][0]]);
        assert_eq!(limit(layout), Some(("live_pipeline_layouts", MAX_OBJECTS)));
        let module = TrustedModule::named("clampargs").ok_or(Error::Invalid)?;
        // `clampargs` fits the same layout, so only the table refuses it.
        let pipeline = d.create_compute_pipeline(made[0][1], module);
        assert_eq!(
            limit(pipeline),
            Some(("live_compute_pipelines", MAX_OBJECTS))
        );
        // What exists is still found, and a freed place is enough.
        assert_eq!(kernel(&mut d, 7)?, made[7]);
        release(&mut d, made[7]);
        let bound = group(&mut d, made[3][0], &b)?;
        dispatch(&mut d, made[3][2], bound)?;
        d.release_group(bound);
        release(&mut d, made[3]);
        // The last use may still run: the creation waits for it.
        let fresh = kernel(&mut d, MAX_OBJECTS)?;
        assert_ne!(fresh, made[3]);
        assert_eq!(live(&d)[..3], [MAX_OBJECTS; 3]);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn full_render_pipelines_and_groups_recover() -> T {
        let mut d = device()?;
        let [set, layout] = draw_layout(&mut d)?;
        let mut pipelines = Vec::new();
        for n in 0..MAX_OBJECTS {
            pipelines.push(draw(&mut d, layout, n)?);
        }
        let full = draw(&mut d, layout, MAX_OBJECTS);
        assert!(
            matches!(
                full,
                Err(Error::Limit {
                    limit: "live_render_pipelines",
                    ..
                })
            ),
            "{full:?}"
        );
        d.release_pipeline(pipelines[9]);
        draw(&mut d, layout, MAX_OBJECTS)?;
        let b = buffers(&mut d)?;
        let entry = [GroupEntry::new(0, b.particles, 0, 64)];
        let mut groups = Vec::new();
        for _ in 0..MAX_GROUPS {
            groups.push(d.create_bind_group(set, &entry)?);
        }
        let full = d.create_bind_group(set, &entry);
        assert!(
            matches!(
                full,
                Err(Error::Limit {
                    limit: "live_bind_groups",
                    ..
                })
            ),
            "{full:?}"
        );
        d.release_group(groups[9]);
        groups[9] = d.create_bind_group(set, &entry)?;
        let (pools, _) = d.dispatch.pools();
        assert!(pools <= MAX_GROUPS / 128 + 8, "{pools}");
        // A burst of releases gives the memory back, and the table fills again.
        for group in groups.drain(..) {
            d.release_group(group);
        }
        let (pools, free) = d.dispatch.pools();
        assert!(pools <= MAX_SPARE && free <= pools * 128, "{pools} {free}");
        for _ in 0..MAX_GROUPS {
            d.create_bind_group(set, &entry)?;
        }
        assert_eq!(live(&d)[4], MAX_GROUPS);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn groups_of_a_layout_share_pools() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let set = d.create_set_layout(&bindings(1))?;
        let mut groups = Vec::new();
        let mut sets = std::collections::HashSet::new();
        for _ in 0..1000 {
            let made = group(&mut d, set, &b)?;
            assert!(sets.insert(d.dispatch.set_of(made)), "two groups, one set");
            groups.push(made);
        }
        // 4, 4, 8, 16, 32, 64 and seven of 128.
        assert_eq!(d.dispatch.pools(), (13, 24));
        for made in groups {
            d.release_group(made);
        }
        d.release_set_layout(set);
        assert_eq!(live(&d), [0; 5]);
        assert_eq!(d.dispatch.pools(), (0, 0), "blocks go before their layout");
        // The gap between sets of a pipeline layout has sets too.
        let set = d.create_set_layout(&[])?;
        let first = d.create_bind_group(set, &[])?;
        let second = d.create_bind_group(set, &[])?;
        assert_ne!(d.dispatch.set_of(first), d.dispatch.set_of(second));
        assert_eq!(d.dispatch.pools(), (1, 2));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn many_layouts_with_one_group_stay_small() -> T {
        const LAYOUTS: usize = 500;
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let mut made = Vec::new();
        for n in 0..LAYOUTS {
            let set = d.create_set_layout(&bindings(n))?;
            made.push((set, group(&mut d, set, &b)?));
        }
        assert_eq!(d.dispatch.pools(), (LAYOUTS, LAYOUTS * 3));
        // Layouts whose groups are gone keep a bounded number of pools among them.
        for (_, group) in &made {
            d.release_group(*group);
        }
        assert_eq!(d.dispatch.pools(), (MAX_SPARE, MAX_SPARE * 4));
        for (set, _) in &made {
            d.release_set_layout(*set);
        }
        assert_eq!(live(&d), [0; 5]);
        assert_eq!(d.dispatch.pools(), (0, 0));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_set_is_written_again_only_after_its_submission() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        let set = d.dispatch.set_of(bound);
        let used = dispatch(&mut d, made[2], bound)?;
        d.release_group(bound);
        // Completion is only learned by polling: until then every new group gets another set,
        // also beyond the first block.
        let mut others = Vec::new();
        for _ in 0..9 {
            let other = group(&mut d, made[0], &b)?;
            assert_ne!(d.dispatch.set_of(other), set);
            others.push(other);
        }
        d.poll(Some(used))?;
        // Now it is free, and used while the others are.
        let mut last = 0;
        let mut reused = false;
        let (_, free) = d.dispatch.pools();
        for _ in 0..free {
            let next = group(&mut d, made[0], &b)?;
            reused |= d.dispatch.set_of(next) == set;
            last = dispatch(&mut d, made[2], next)?;
        }
        assert!(reused);
        d.poll(Some(last))?;
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn the_edge_of_a_block_makes_no_pools() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let set = d.create_set_layout(&bindings(1))?;
        for _ in 0..4 {
            group(&mut d, set, &b)?;
        }
        let fifth = group(&mut d, set, &b)?;
        let known = d.dispatch.set_of(fifth);
        d.release_group(fifth);
        assert_eq!(d.dispatch.pools(), (2, 4));
        // A set of the same pool each time: no pool is made while one is spare.
        FAILURE.set(Some(Fault::Descriptors));
        for _ in 0..100 {
            let again = group(&mut d, set, &b)?;
            assert_eq!(d.dispatch.set_of(again), known);
            d.release_group(again);
        }
        assert!(FAILURE.take().is_some());
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn failed_groups_leave_a_bounded_number_of_pools() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        for n in 0..MAX_SPARE + 20 {
            let set = d.create_set_layout(&bindings(n))?;
            FAILURE.set(Some(Fault::DescriptorSet));
            assert!(group(&mut d, set, &b).is_err());
        }
        assert_eq!(d.dispatch.pools(), (MAX_SPARE, MAX_SPARE * 4));
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_failed_group_costs_no_set() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let set = d.create_set_layout(&bindings(1))?;
        FAILURE.set(Some(Fault::Descriptors));
        assert!(group(&mut d, set, &b).is_err());
        assert_eq!(d.dispatch.pools(), (0, 0));
        let mut held = vec![group(&mut d, set, &b)?];
        assert_eq!(d.dispatch.pools(), (1, 3));
        let wrong = Buffers {
            particles: b.params,
            params: b.particles,
        };
        for _ in 0..10 {
            assert!(group(&mut d, set, &wrong).is_err());
            assert!(d.create_bind_group(set, &[]).is_err());
        }
        FAILURE.set(Some(Fault::DescriptorSet));
        assert!(group(&mut d, set, &b).is_err());
        assert_eq!(d.dispatch.pools(), (1, 3));
        for _ in 0..3 {
            held.push(group(&mut d, set, &b)?);
        }
        FAILURE.set(Some(Fault::Descriptors));
        assert!(group(&mut d, set, &b).is_err());
        assert_eq!(d.dispatch.pools(), (1, 0));
        group(&mut d, set, &b)?;
        assert_eq!(d.dispatch.pools(), (2, 3));
        assert_eq!(live(&d)[4], 5);
        Ok(())
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_lost_device_frees_nothing_before_its_teardown() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        dispatch(&mut d, made[2], bound)?;
        let spare = kernel(&mut d, 2)?;
        d.lose();
        release(&mut d, made);
        release(&mut d, spare);
        let pools = d.dispatch.pools();
        d.release_group(bound);
        assert_eq!(live(&d), [2, 2, 2, 0, 1]);
        assert!(group(&mut d, made[0], &b).is_err());
        assert_eq!(d.dispatch.pools(), pools, "no set came back");
        assert!(matches!(kernel(&mut d, 1), Err(Error::Lost)));
        Ok(())
    }

    /// The private kernels share structure with what a caller may create and release.
    #[test]
    #[ignore = "Vulkan hardware"]
    fn the_private_kernels_survive_any_release() -> T {
        let mut d = device()?;
        let b = buffers(&mut d)?;
        let args = d.allocate_buffer(16, BufferUse::new(false, false, true))?;
        let made = kernel(&mut d, 1)?;
        let bound = group(&mut d, made[0], &b)?;
        let indirect = |d: &mut Device| -> Result<(), Error> {
            d.record(Command::Pipeline(made[2]))?;
            d.record_group(0, bound, &[])?;
            d.record(Command::DispatchIndirect(args, 0))?;
            let next = d.submitted.saturating_add(1);
            d.submit_recorded(next)?;
            d.poll(Some(next)).map(|_| ())
        };
        indirect(&mut d)?;
        let before = live(&d);
        let compute = Stages::new(true, false, false);
        let set =
            d.create_set_layout(&[LayoutBinding::new(0, BufferKind::Storage, false, compute)])?;
        let layout = d.create_pipeline_layout(&[set])?;
        let module = TrustedModule::named("clampargs").ok_or(Error::Invalid)?;
        let pipeline = d.create_compute_pipeline(layout, module)?;
        assert_eq!(live(&d), before, "the caller got the private objects");
        for _ in 0..3 {
            release(&mut d, [set, layout, pipeline]);
        }
        let ids: Vec<u64> = d.dispatch.group_ids().collect();
        for id in ids.into_iter().filter(|id| *id != bound) {
            d.release_group(id);
        }
        assert_eq!(live(&d), before);
        indirect(&mut d)
    }
}
