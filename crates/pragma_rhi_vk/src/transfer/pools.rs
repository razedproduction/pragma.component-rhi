//! Descriptor sets of bind groups, in pools that groups of one layout share (DECISIONS.md #76).
//!
//! A block is one `VkDescriptorPool` with room for a number of sets of one set layout. So
//! nothing fragments. A set is allocated when a group first needs it; one a group gave back is
//! written again for the next group of that layout, without a call to allocate or free. The
//! first block of a layout has [`FIRST`] sets; each further one doubles what the layout has, up
//! to [`MOST`].
//!
//! A block without groups becomes a spare. The device keeps the last [`MAX_SPARE`] of them and
//! gives up older ones, so groups that come and go at the edge of a block make no pools. All
//! blocks of a layout go before it does.
//!
//! Whether a set may be written again is for the caller to know: it gives a set back only once
//! every submission that names its group has completed.
use super::{Error, IdMap, vk};
use std::collections::VecDeque;

/// Sets in a layout's first block. Room for a few costs much less than another pool.
const FIRST: usize = 4;
/// Most sets in a block.
const MOST: usize = 128;
/// Blocks without groups that stay, over all layouts.
pub(super) const MAX_SPARE: usize = 32;

struct Block {
    pool: vk::DescriptorPool,
    layout: u64,
    size: usize,
    /// Allocated sets no group has. Has room for `size`.
    ready: Vec<vk::DescriptorSet>,
    /// Sets the pool still has room for.
    unmade: usize,
    /// Where `Shelf::open` lists it; nowhere while no set is free.
    place: Option<usize>,
}

impl Block {
    /// Sets no group has.
    fn free(&self) -> usize {
        self.ready.len().saturating_add(self.unmade)
    }
}

/// The blocks of one layout.
#[derive(Default)]
struct Shelf {
    /// The blocks with a free set.
    open: Vec<u64>,
    blocks: usize,
    sets: usize,
}

/// The blocks of all layouts, by an id of their own.
#[derive(Default)]
pub(super) struct Pools {
    blocks: IdMap<Block>,
    shelves: IdMap<Shelf>,
    /// Blocks without groups, the longest unused first.
    spare: VecDeque<u64>,
}

impl Pools {
    /// Whether a group of the layout needs a new block.
    pub(super) fn exhausted(&self, layout: u64) -> bool {
        self.shelves
            .get(&layout)
            .is_none_or(|shelf| shelf.open.is_empty())
    }

    /// Sets for the layout's next block.
    pub(super) fn next_size(&self, layout: u64) -> usize {
        self.shelves
            .get(&layout)
            .map_or(FIRST, |shelf| shelf.sets.clamp(FIRST, MOST))
    }

    /// Room for one more block of the layout, so that neither [`Self::add`] nor giving a set
    /// back allocates.
    pub(super) fn reserve(&mut self, layout: u64) -> Result<(), Error> {
        let full = |_| Error::Memory(0);
        self.blocks.try_reserve(1).map_err(full)?;
        self.shelves.try_reserve(1).map_err(full)?;
        let most = MAX_SPARE.saturating_add(1);
        self.spare
            .try_reserve(most.saturating_sub(self.spare.len()))
            .map_err(full)?;
        let shelf = self.shelves.entry(layout).or_default();
        let wanted = shelf.blocks.saturating_add(1);
        shelf
            .open
            .try_reserve(wanted.saturating_sub(shelf.open.len()))
            .map_err(full)
    }

    /// Takes over a new pool with room for `size` sets. `ready` is empty and has that capacity,
    /// and `id` is new. Returns a pool to destroy when a spare block has to make way.
    pub(super) fn add(
        &mut self,
        layout: u64,
        id: u64,
        pool: vk::DescriptorPool,
        size: usize,
        ready: Vec<vk::DescriptorSet>,
    ) -> Option<vk::DescriptorPool> {
        let shelf = self.shelves.entry(layout).or_default();
        shelf.blocks = shelf.blocks.saturating_add(1);
        shelf.sets = shelf.sets.saturating_add(size);
        let place = Some(shelf.open.len());
        shelf.open.push(id);
        self.spare.push_back(id);
        self.blocks.insert(
            id,
            Block {
                pool,
                layout,
                size,
                ready,
                unmade: size,
                place,
            },
        );
        self.trim()
    }

    /// The pool that has to give a new set before [`Self::take`]; None if one is ready.
    pub(super) fn unmade(&self, layout: u64) -> Option<vk::DescriptorPool> {
        let id = self.shelves.get(&layout)?.open.last()?;
        let block = self.blocks.get(id)?;
        (block.ready.is_empty() && block.unmade > 0).then_some(block.pool)
    }

    /// The set the pool of [`Self::unmade`] gave.
    pub(super) fn made(&mut self, layout: u64, set: vk::DescriptorSet) {
        if let Some(id) = self.shelves.get(&layout).and_then(|s| s.open.last())
            && let Some(block) = self.blocks.get_mut(id)
        {
            block.unmade = block.unmade.saturating_sub(1);
            block.ready.push(set);
        }
    }

    /// A ready set of the layout with its block.
    pub(super) fn take(&mut self, layout: u64) -> Option<(u64, vk::DescriptorSet)> {
        let shelf = self.shelves.get_mut(&layout)?;
        let id = *shelf.open.last()?;
        let block = self.blocks.get_mut(&id)?;
        let full = block.free() == block.size;
        let set = block.ready.pop()?;
        if full {
            self.spare.retain(|spare| *spare != id);
        }
        if block.free() == 0 {
            shelf.open.pop();
            block.place = None;
        }
        Some((id, set))
    }

    /// Gives a set back to its block. Returns a pool to destroy when that leaves one spare
    /// block too many.
    pub(super) fn give(&mut self, id: u64, set: vk::DescriptorSet) -> Option<vk::DescriptorPool> {
        let block = self.blocks.get_mut(&id)?;
        block.ready.push(set);
        if block.place.is_none()
            && let Some(shelf) = self.shelves.get_mut(&block.layout)
        {
            block.place = Some(shelf.open.len());
            shelf.open.push(id);
        }
        if block.free() < block.size {
            return None;
        }
        self.spare.push_back(id);
        self.trim()
    }

    /// Takes the longest unused spare out if there is one too many.
    fn trim(&mut self) -> Option<vk::DescriptorPool> {
        if self.spare.len() <= MAX_SPARE {
            return None;
        }
        let oldest = self.spare.pop_front()?;
        self.remove(oldest)
    }

    /// Takes a pool of a layout without groups out, to be destroyed. None once there is no
    /// more, and then the layout is forgotten.
    pub(super) fn strip(&mut self, layout: u64) -> Option<vk::DescriptorPool> {
        let last = self
            .shelves
            .get(&layout)
            .and_then(|shelf| shelf.open.last().copied());
        let Some(id) = last else {
            self.shelves.remove(&layout);
            return None;
        };
        self.spare.retain(|spare| *spare != id);
        self.remove(id)
    }

    /// Takes a block without groups out of its shelf; it is no spare any more.
    fn remove(&mut self, id: u64) -> Option<vk::DescriptorPool> {
        let block = self.blocks.remove(&id)?;
        if let Some(shelf) = self.shelves.get_mut(&block.layout) {
            shelf.blocks = shelf.blocks.saturating_sub(1);
            shelf.sets = shelf.sets.saturating_sub(block.size);
            if let Some(place) = block.place.filter(|place| *place < shelf.open.len()) {
                shelf.open.swap_remove(place);
                // The last one moved here.
                if let Some(moved) = shelf.open.get(place)
                    && let Some(moved) = self.blocks.get_mut(moved)
                {
                    moved.place = Some(place);
                }
            }
        }
        Some(block.pool)
    }

    /// Every pool, for the teardown.
    pub(super) fn drain(&mut self) -> impl Iterator<Item = vk::DescriptorPool> + '_ {
        self.shelves.clear();
        self.spare.clear();
        self.blocks.drain().map(|(_, block)| block.pool)
    }

    /// Pools, and the sets in them no group has.
    #[cfg(test)]
    pub(super) fn count(&self) -> (usize, usize) {
        let free = self.blocks.values().map(Block::free).sum();
        (self.blocks.len(), free)
    }
}

/// A pool for `sets` sets of one layout, each with the descriptors `per_set`. Those sets always
/// fit it, whatever the order: nothing else is allocated from it and none is freed.
#[allow(unsafe_code)]
pub(super) fn create(
    r: &ash::Device,
    per_set: impl Iterator<Item = (vk::DescriptorType, u32)>,
    sets: usize,
) -> Result<vk::DescriptorPool, Error> {
    let count = u32::try_from(sets).map_err(|_| Error::Invalid)?;
    let size = |(ty, n): (vk::DescriptorType, u32)| {
        vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(n.saturating_mul(count))
    };
    let mut sizes: Vec<_> = per_set.filter(|(_, n)| *n > 0).map(size).collect();
    if sizes.is_empty() {
        // Sets without bindings take nothing from their pool, but Vulkan 1.2 as first
        // published wants a pool to have a size.
        sizes.push(size((vk::DescriptorType::UNIFORM_BUFFER, 1)));
    }
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(count)
        .pool_sizes(&sizes);
    #[cfg(test)]
    super::fault(super::Fault::Descriptors)?;
    // SAFETY: a live device; the sizes are core types with nonzero counts and live through the
    // call, and `count` is not zero.
    Ok(unsafe { r.create_descriptor_pool(&info, None) }?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    type T = Result<(), Error>;

    /// Adds the layout's next block, with made-up handles.
    fn grow(p: &mut Pools, layout: u64, id: u64) -> Result<usize, Error> {
        let size = p.next_size(layout);
        p.reserve(layout)?;
        let ready = Vec::with_capacity(size);
        p.add(layout, id, vk::DescriptorPool::from_raw(id), size, ready);
        Ok(size)
    }

    fn take(p: &mut Pools, layout: u64) -> Result<(u64, vk::DescriptorSet), Error> {
        if let Some(pool) = p.unmade(layout) {
            let n = p.blocks.get(&pool.as_raw()).map_or(0, |b| b.unmade);
            p.made(
                layout,
                vk::DescriptorSet::from_raw((pool.as_raw() << 16) | n as u64),
            );
        }
        p.take(layout).ok_or(Error::Invalid)
    }

    #[test]
    fn blocks_double_up_to_a_bound() -> T {
        let mut p = Pools::default();
        let mut sizes = Vec::new();
        for id in 1..=9 {
            assert!(p.exhausted(7));
            sizes.push(grow(&mut p, 7, id)?);
            while take(&mut p, 7).is_ok() {}
        }
        assert_eq!(sizes, [4, 4, 8, 16, 32, 64, 128, 128, 128]);
        assert!(p.spare.is_empty());
        // Another layout starts small again.
        assert_eq!(p.next_size(8), 4);
        Ok(())
    }

    #[test]
    fn a_set_comes_back_to_its_own_layout() -> T {
        let mut p = Pools::default();
        grow(&mut p, 1, 10)?;
        grow(&mut p, 2, 20)?;
        let (block, set) = take(&mut p, 1)?;
        assert_eq!(block, 10);
        while take(&mut p, 1).is_ok() {}
        assert!(p.exhausted(1) && !p.exhausted(2));
        assert_eq!(p.give(block, set), None);
        assert_eq!(p.take(1), Some((block, set)));
        assert_eq!(p.take(1), None);
        assert_eq!(p.count(), (2, 4));
        Ok(())
    }

    #[test]
    fn the_longest_unused_spare_goes_first() -> T {
        let mut p = Pools::default();
        let mut taken = Vec::new();
        for id in 1..=MAX_SPARE as u64 + 2 {
            grow(&mut p, id, id)?;
            taken.push(take(&mut p, id)?);
        }
        let mut gone = Vec::new();
        for (block, set) in taken {
            gone.extend(p.give(block, set));
        }
        assert_eq!(gone, [1, 2].map(vk::DescriptorPool::from_raw));
        assert_eq!(p.count(), (MAX_SPARE, MAX_SPARE * 4));
        // One in use again is no spare.
        let (block, set) = take(&mut p, 3)?;
        assert_eq!(p.spare.len(), MAX_SPARE - 1);
        assert_eq!(p.give(block, set), None);
        assert_eq!(p.spare.back(), Some(&3));
        // Emptied layouts leave nothing behind.
        for layout in 1..=MAX_SPARE as u64 + 2 {
            while p.strip(layout).is_some() {}
        }
        assert_eq!(p.count(), (0, 0));
        assert!(p.shelves.is_empty() && p.spare.is_empty());
        Ok(())
    }

    /// Every order of taking and giving keeps the lists in step with each other.
    #[test]
    fn the_lists_agree_after_any_history() -> T {
        let mut p = Pools::default();
        let mut held: Vec<(u64, vk::DescriptorSet)> = Vec::new();
        let mut random = 1u32;
        let mut pools = std::collections::HashSet::new();
        // Miri is a few hundred times slower: there one time of growing and shrinking.
        for id in 1..if cfg!(miri) { 1000 } else { 4000u64 } {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let layout = u64::from(random >> 8) % 3;
            // Grows for a while, then shrinks.
            if (random >> 16) % 8 < if id % 1000 < 600 { 6 } else { 1 } {
                if p.exhausted(layout) {
                    grow(&mut p, layout, id)?;
                    pools.insert(id);
                }
                held.push(take(&mut p, layout)?);
            } else if !held.is_empty() {
                let at = random as usize % held.len();
                let (block, set) = held.swap_remove(at);
                if let Some(pool) = p.give(block, set) {
                    assert!(pools.remove(&pool.as_raw()), "destroyed once");
                    assert!(held.iter().all(|(b, _)| *b != pool.as_raw()), "in use");
                }
            }
            let free = p.count().1;
            let sets: usize = p.shelves.values().map(|s| s.sets).sum();
            assert_eq!(sets, free + held.len());
            assert_eq!(p.blocks.len(), pools.len());
            for (id, block) in &p.blocks {
                let open = p.shelves.get(&block.layout).map(|s| &s.open);
                let listed = block.place.and_then(|at| open?.get(at));
                assert_eq!(listed, (block.free() > 0).then_some(id));
                assert_eq!(p.spare.contains(id), block.free() == block.size);
            }
        }
        let mut distinct: Vec<_> = held.iter().map(|(_, set)| set.as_raw()).collect();
        distinct.sort_unstable();
        distinct.dedup();
        assert_eq!(distinct.len(), held.len());
        Ok(())
    }
}
