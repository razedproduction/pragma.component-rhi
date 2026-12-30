//! Usage scopes: which resource is used how in one render pass or one dispatch, and that no
//! two uses exclude each other (DECISIONS.md #118).
//!
//! A few resources are compared one by one. From [`LINEAR`] on an index finds the earlier uses
//! of a resource, so that validation grows with the scene and not with its square. The storage
//! belongs to the device and is used again, so a steady frame allocates nothing.
use core::ops::Range;

use super::Site;
use crate::handle::{Handle, RawHandle};
use crate::{Buffer, RhiError, Texture};

/// Up to so many uses are looked through one by one: that is as fast as the index.
const LINEAR: usize = 16;
/// The end of a chain.
const NONE: u32 = u32::MAX;

/// How a resource is used inside a usage scope (a render pass, or one dispatch).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Use {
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

pub(super) const fn overlaps(a: &Range<u32>, b: &Range<u32>) -> bool {
    a.start < b.end && b.start < a.end
}

#[derive(Debug)]
struct Entry<T> {
    resource: RawHandle,
    /// The use of the same resource before this one, once there is an index.
    earlier: u32,
    usage: T,
}

/// A place of the index: the latest use of one resource. Empty unless `round` is the current one.
#[derive(Debug, Clone, Copy, Default)]
struct Place {
    round: u32,
    latest: u32,
}

/// The uses of one kind of resource in a scope.
#[derive(Debug)]
struct Uses<T> {
    entries: Vec<Entry<T>>,
    /// An open hash table in the first `mask + 1` places, a power of two. A new scope starts a
    /// new round instead of clearing it.
    places: Vec<Place>,
    mask: usize,
    round: u32,
}

impl<T> Default for Uses<T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            places: Vec::new(),
            mask: 0,
            round: 0,
        }
    }
}

impl<T> Uses<T> {
    /// The first answer that `check` gives for an earlier use of the resource.
    fn find<R>(&self, resource: RawHandle, mut check: impl FnMut(&T) -> Option<R>) -> Option<R> {
        if self.entries.len() <= LINEAR {
            return self
                .entries
                .iter()
                .filter(|entry| entry.resource == resource)
                .find_map(|entry| check(&entry.usage));
        }
        let mut at = self.place(resource).1;
        while let Some(entry) = self.entries.get(at as usize) {
            if let Some(answer) = check(&entry.usage) {
                return Some(answer);
            }
            at = entry.earlier;
        }
        None
    }

    /// Where the resource is in the index, or the free place for it, and its latest use.
    fn place(&self, resource: RawHandle) -> (usize, u32) {
        let hash = u64::from(resource.index ^ resource.generation.rotate_left(16))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut at = (hash >> 32) as usize & self.mask;
        // At most half of the places are taken, so the search ends.
        while let Some(place) = self.places.get(at).filter(|p| p.round == self.round) {
            let same = |entry: &Entry<T>| entry.resource == resource;
            if self.entries.get(place.latest as usize).is_some_and(same) {
                return (at, place.latest);
            }
            at = at.wrapping_add(1) & self.mask;
        }
        (at, NONE)
    }

    fn push(&mut self, resource: RawHandle, usage: T) -> Result<(), RhiError> {
        let at = self.entries.len();
        let bytes = at.saturating_mul(size_of::<Entry<T>>()) as u64;
        let memory = |_| RhiError::out_of_memory(bytes);
        self.entries.try_reserve(1).map_err(memory)?;
        self.entries.push(Entry {
            resource,
            earlier: NONE,
            usage,
        });
        if at < LINEAR {
            return Ok(());
        }
        if at == LINEAR || at.saturating_mul(2) > self.mask {
            // Room for as many again, so that a growing scope builds its index a few times only.
            let count = at.saturating_mul(4).next_power_of_two();
            let more = count.saturating_sub(self.places.len());
            self.places.try_reserve_exact(more).map_err(memory)?;
            if more > 0 {
                self.places.resize(count, Place::default());
            }
            self.mask = count.saturating_sub(1);
            self.round = self.round.wrapping_add(1);
            if self.round == 0 {
                self.places.fill(Place::default());
                self.round = 1;
            }
            (0..=at).for_each(|at| self.link(at));
        } else {
            self.link(at);
        }
        Ok(())
    }

    /// Makes an entry the latest use of its resource.
    fn link(&mut self, at: usize) {
        let Some(resource) = self.entries.get(at).map(|entry| entry.resource) else {
            return;
        };
        let (place, earlier) = self.place(resource);
        if let Some(entry) = self.entries.get_mut(at) {
            entry.earlier = earlier;
        }
        if let Some(place) = self.places.get_mut(place) {
            *place = Place {
                round: self.round,
                latest: u32::try_from(at).unwrap_or(NONE),
            };
        }
    }
}

type TextureUse = (Range<u32>, Range<u32>, Use);

/// The storage of a usage scope.
#[derive(Debug, Default)]
pub(crate) struct Scope {
    buffers: Uses<Use>,
    textures: Uses<TextureUse>,
}

impl Scope {
    /// Forgets every use, and keeps the storage.
    pub(super) fn clear(&mut self) {
        self.buffers.entries.clear();
        self.textures.entries.clear();
    }

    pub(super) fn buffer(
        &mut self,
        site: Site<'_>,
        buffer: Buffer,
        usage: Use,
    ) -> Result<(), RhiError> {
        let known = self.buffers.find(buffer.raw(), |other| {
            Some(if *other == usage {
                Ok(())
            } else {
                Err(site.fail(format!(
                    "a buffer is used as {} and as {} in one usage scope",
                    other.name(),
                    usage.name()
                )))
            })
        });
        known.unwrap_or_else(|| self.buffers.push(buffer.raw(), usage))
    }

    pub(super) fn texture(
        &mut self,
        site: Site<'_>,
        texture: Texture,
        mips: Range<u32>,
        layers: Range<u32>,
        usage: Use,
    ) -> Result<(), RhiError> {
        let known = self.textures.find(texture.raw(), |other| {
            let (other_mips, other_layers, other_use) = other;
            if !overlaps(other_mips, &mips) || !overlaps(other_layers, &layers) {
                return None;
            }
            if *other_use == usage && *other_mips == mips && *other_layers == layers {
                return Some(if usage == Use::Attachment {
                    Err(site.fail("a texture subresource is attached twice"))
                } else {
                    Ok(())
                });
            }
            (!usage.compatible(*other_use)).then(|| {
                Err(site.fail(format!(
                    "a texture subresource is used as {} and as {} in one usage scope",
                    other_use.name(),
                    usage.name()
                )))
            })
        });
        known.unwrap_or_else(|| self.textures.push(texture.raw(), (mips, layers, usage)))
    }
}

#[cfg(test)]
mod tests;
