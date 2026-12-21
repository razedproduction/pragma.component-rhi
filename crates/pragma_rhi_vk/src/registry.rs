//! The trusted compute module registry (DECISIONS.md #53). It generalises the single
//! reviewed pair of #39 to a fixed table: a module is admitted only when its SPIR-V words are
//! byte for byte one of the reviewed binaries below, and Vulkan then receives the embedded
//! words, never the caller's. Each entry carries its reviewed host interface, which the
//! pipeline and dispatch checks use instead of trusting the caller's layout.
//!
//! Changing a binary, its reflection or its interface requires another disassembly and bounds
//! review (docs/architecture.md, "V5a trusted modules").

/// How a module accesses one buffer binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Access {
    /// A uniform block, read only.
    Uniform,
    /// A storage buffer the module only reads.
    ReadOnly,
    /// A storage buffer the module reads and writes.
    ReadWrite,
}

/// One buffer binding of a trusted module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Slot {
    /// Descriptor set.
    pub set: u32,
    /// Binding in the set.
    pub binding: u32,
    /// How the module accesses it.
    pub access: Access,
    /// The smallest range the module's declared type needs, in bytes.
    pub min_size: u64,
}

/// The reviewed host interface of a trusted module's `main` compute entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Interface {
    /// Local workgroup size.
    pub workgroup: [u32; 3],
    /// Every binding the entry point uses, sorted by set and binding.
    pub slots: &'static [Slot],
}

struct Entry {
    name: &'static str,
    code: &'static [u8],
    reflection: &'static str,
    interface: Interface,
}

const fn slot(binding: u32, access: Access, min_size: u64) -> Slot {
    Slot {
        set: 0,
        binding,
        access,
        min_size,
    }
}

macro_rules! entry {
    ($name:literal, $workgroup:expr, $slots:expr) => {
        Entry {
            name: $name,
            code: include_bytes!(concat!("../shaders/", $name, ".spv")),
            reflection: include_str!(concat!("../shaders/", $name, ".json")),
            interface: Interface {
                workgroup: $workgroup,
                slots: $slots,
            },
        }
    };
}

use Access::{ReadOnly, ReadWrite, Uniform};
const TABLE: [Entry; 5] = [
    entry!("integer", [8, 1, 1], &[slot(0, ReadWrite, 4)]),
    entry!(
        "reduce",
        [256, 1, 1],
        &[
            slot(0, ReadOnly, 4),
            slot(1, ReadWrite, 4),
            slot(2, Uniform, 16)
        ]
    ),
    entry!(
        "scanblock",
        [256, 1, 1],
        &[
            slot(0, ReadWrite, 4),
            slot(1, ReadWrite, 4),
            slot(2, Uniform, 16)
        ]
    ),
    entry!(
        "scanadd",
        [256, 1, 1],
        &[
            slot(0, ReadWrite, 4),
            slot(1, ReadOnly, 4),
            slot(2, Uniform, 16)
        ]
    ),
    entry!(
        "particle",
        [64, 1, 1],
        &[slot(0, ReadWrite, 16), slot(1, Uniform, 16)]
    ),
];

/// Proof that a module is one of the reviewed binaries. Holds no caller bytes.
/// ```
/// let reduce = pragma_rhi_vk::TrustedModule::named("reduce").ok_or("missing")?;
/// assert_eq!(pragma_rhi_vk::TrustedModule::find(&reduce.words()), Some(reduce));
/// assert_eq!(pragma_rhi_vk::TrustedModule::find(&[0x0723_0203]), None);
/// # Ok::<(), &str>(())
/// ```
/// ```compile_fail
/// let forged = pragma_rhi_vk::TrustedModule(0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TrustedModule(u8);

impl TrustedModule {
    fn entry(self) -> &'static Entry {
        // The index only comes from `find`, `named` or `all`, which yield positions in TABLE.
        let [first, ..] = &TABLE;
        TABLE.get(usize::from(self.0)).unwrap_or(first)
    }

    fn at(index: usize) -> Option<Self> {
        u8::try_from(index).ok().map(Self)
    }

    /// The registered module whose binary equals these words exactly, if any.
    pub fn find(words: &[u32]) -> Option<Self> {
        TABLE
            .iter()
            .position(|entry| {
                entry.code.len() == words.len().saturating_mul(4)
                    && entry
                        .code
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(words)
                        .all(|(bytes, word)| u32::from_le_bytes(*bytes) == *word)
            })
            .and_then(Self::at)
    }

    /// The registered module of this name: `integer`, `reduce`, `scanblock`, `scanadd` or
    /// `particle`.
    pub fn named(name: &str) -> Option<Self> {
        TABLE
            .iter()
            .position(|entry| entry.name == name)
            .and_then(Self::at)
    }

    /// The position in the registry table, stable within one build.
    pub fn index(self) -> u8 {
        self.0
    }

    /// The module at this table position.
    pub fn from_index(index: u8) -> Option<Self> {
        (usize::from(index) < TABLE.len()).then_some(Self(index))
    }

    /// Every registered module, in table order.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..TABLE.len()).filter_map(Self::at)
    }

    /// The module's file stem in `pragma_rhi_vk/shaders`.
    pub fn name(self) -> &'static str {
        self.entry().name
    }

    /// The reviewed host interface.
    pub fn interface(self) -> Interface {
        self.entry().interface
    }

    /// The reviewed SPIR-V words, for passing the module to a front end.
    pub fn words(self) -> Vec<u32> {
        self.entry()
            .code
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    }

    /// The reviewed Slang reflection JSON.
    pub fn reflection(self) -> &'static str {
        self.entry().reflection
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_binaries_only() {
        for module in TrustedModule::all() {
            let words = module.words();
            assert_eq!(TrustedModule::find(&words), Some(module));
            assert_eq!(TrustedModule::named(module.name()), Some(module));
            for i in 0..words.len() {
                let mut changed = words.clone();
                if let Some(word) = changed.get_mut(i) {
                    *word ^= 1 << (i % 32);
                }
                assert_eq!(
                    TrustedModule::find(&changed),
                    None,
                    "{} word {i}",
                    module.name()
                );
            }
            let mut longer = words.clone();
            longer.push(0);
            assert_eq!(TrustedModule::find(&longer), None);
            assert_eq!(
                TrustedModule::find(words.split_last().map_or(&[][..], |w| w.1)),
                None
            );
        }
        assert_eq!(TrustedModule::named("scan0"), None);
        assert_eq!(TrustedModule::all().count(), TABLE.len());
    }

    /// The table repeats what the reviewed reflection says: bindings, kinds and workgroup.
    #[test]
    fn interfaces_match_reflection() {
        for module in TrustedModule::all() {
            let json: String = module
                .reflection()
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect();
            let interface = module.interface();
            let [x, y, z] = interface.workgroup;
            assert!(json.contains(&format!("\"threadGroupSize\":[{x},{y},{z}]")));
            for slot in interface.slots {
                let used = format!(
                    "\"binding\":{{\"kind\":\"descriptorTableSlot\",\"index\":{},\"used\":1}}",
                    slot.binding
                );
                assert!(json.contains(&used), "{} {}", module.name(), slot.binding);
                let shape = match slot.access {
                    Access::Uniform => "\"kind\":\"constantBuffer\"",
                    Access::ReadOnly => "\"baseShape\":\"structuredBuffer\"",
                    Access::ReadWrite => "\"access\":\"readWrite\"",
                };
                assert!(json.contains(shape), "{} {shape}", module.name());
            }
            let used = json.matches("\"used\":1").count();
            assert_eq!(used, interface.slots.len(), "{}", module.name());
            assert!(!json.contains("\"space\""), "set 0 only");
        }
    }
}
