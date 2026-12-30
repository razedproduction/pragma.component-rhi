#![allow(clippy::arithmetic_side_effects)]
use super::*;
use proptest::prelude::*;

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

/// What the scope did before it had an index: every use against every other.
#[derive(Default)]
struct Plain {
    buffers: Vec<(Buffer, Use)>,
    textures: Vec<(Texture, TextureUse)>,
}

impl Plain {
    fn buffer(&mut self, buffer: Buffer, usage: Use) -> bool {
        let mut same = self.buffers.iter().filter(|(other, _)| *other == buffer);
        let fits = same.all(|(_, other)| other.compatible(usage));
        if fits {
            self.buffers.push((buffer, usage));
        }
        fits
    }

    fn texture(&mut self, texture: Texture, new: &TextureUse) -> bool {
        let (mips, layers, usage) = new;
        let fits = self.textures.iter().all(|(other, (m, l, u))| {
            *other != texture || !overlaps(m, mips) || !overlaps(l, layers) || u.compatible(*usage)
        });
        if fits {
            self.textures.push((texture, new.clone()));
        }
        fits
    }
}

fn uses() -> impl Strategy<Value = Use> {
    prop_oneof![
        8 => Just(Use::Read),
        2 => Just(Use::Storage),
        1 => Just(Use::Attachment),
    ]
}

proptest! {
    /// Scopes of every size, one after the other in the same storage, decide as the plain
    /// comparison does. A refused use leaves no trace.
    #[test]
    fn an_index_decides_as_a_comparison_of_all(
        scopes in prop::collection::vec(
            (1u32..200, prop::collection::vec(
                (any::<u32>(), uses(), 0u32..4, 1u32..3, 0u32..6, 1u32..4), 0..300)),
            1..5),
    ) {
        let mut scope = Scope::default();
        for (resources, steps) in scopes {
            scope.clear();
            let mut plain = Plain::default();
            for (pick, usage, mip, mips, layer, layers) in steps {
                // Handles that share low bits, and generations of one slot.
                let handle = RawHandle {
                    device: 1,
                    index: (pick % resources) << 6,
                    generation: (pick >> 16) % 2,
                };
                let buffer = Buffer::from_raw(handle);
                if usage != Use::Attachment {
                    prop_assert_eq!(
                        scope.buffer(SITE, buffer, usage).is_ok(),
                        plain.buffer(buffer, usage)
                    );
                }
                let texture = Texture::from_raw(handle);
                let new = (mip..mip + mips, layer..layer + layers, usage);
                let fits = plain.texture(texture, &new);
                let (mips, layers, usage) = new;
                prop_assert_eq!(scope.texture(SITE, texture, mips, layers, usage).is_ok(), fits);
            }
        }
    }
}

#[test]
fn a_new_round_starts_when_the_count_wraps() {
    let mut scope = Scope::default();
    for round in [u32::MAX - 1, u32::MAX, 0, 1] {
        scope.clear();
        scope.buffers.round = round;
        for index in 0..100 {
            let buffer = Buffer::from_raw(raw(index));
            assert_eq!(scope.buffer(SITE, buffer, Use::Read), Ok(()));
            assert!(scope.buffer(SITE, buffer, Use::Storage).is_err());
        }
    }
}
