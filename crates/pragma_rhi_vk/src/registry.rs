//! The trusted compute module registry (DECISIONS.md #53). It generalises the single
//! reviewed pair of #39 to a fixed table: a module is admitted only when its SPIR-V words are
//! byte for byte one of the reviewed binaries below, and Vulkan then receives the embedded
//! words, never the caller's. Each entry carries its reviewed host interface, which the
//! pipeline and dispatch checks use instead of trusting the caller's layout.
//!
//! Changing a binary, its reflection or its interface requires another disassembly and bounds
//! review (docs/architecture.md, "V5a trusted modules").

/// How a module accesses one binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Access {
    /// A uniform block, read only.
    Uniform,
    /// A storage buffer the module only reads.
    ReadOnly,
    /// A storage buffer the module reads and writes.
    ReadWrite,
    /// A sampled two-dimensional view of floating point values.
    Sampled,
    /// A sampler that does not compare.
    Sampler,
    /// A two-dimensional `rgba8` storage image the module only writes.
    StorageImage,
}

/// One binding of a trusted module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Slot {
    /// Descriptor set.
    pub set: u32,
    /// Binding in the set.
    pub binding: u32,
    /// How the module accesses it.
    pub access: Access,
    /// The smallest buffer range the module's declared type needs, in bytes; zero for
    /// images and samplers.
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

use Access::{ReadOnly, ReadWrite, Sampled, Sampler, StorageImage, Uniform};
const TABLE: [Entry; 8] = [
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
    // Used by the translator itself to bound indirect dispatch arguments.
    entry!("clampargs", [64, 1, 1], &[slot(0, ReadWrite, 4)]),
    entry!(
        "texsample",
        [8, 8, 1],
        &[
            slot(0, Sampled, 0),
            slot(1, Sampler, 0),
            slot(2, ReadWrite, 4)
        ]
    ),
    entry!(
        "texstore",
        [8, 8, 1],
        &[slot(0, ReadOnly, 4), slot(1, StorageImage, 0)]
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

    /// The registered module of this name: `integer`, `reduce`, `scanblock`, `scanadd`,
    /// `particle`, `clampargs`, `texsample` or `texstore`.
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
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]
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

    /// A minimal JSON value, enough to read the reviewed reflection structurally.
    #[derive(Debug, Clone, PartialEq)]
    enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Self::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }
        fn arr(&self) -> &[Json] {
            match self {
                Self::Arr(items) => items,
                _ => &[],
            }
        }
        fn str(&self) -> Option<&str> {
            match self {
                Self::Str(s) => Some(s),
                _ => None,
            }
        }
        fn num(&self) -> Option<u64> {
            match self {
                Self::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
                _ => None,
            }
        }
        fn path(&self, keys: &[&str]) -> Option<&Json> {
            keys.iter().try_fold(self, |at, key| at.get(key))
        }
    }

    struct Parser<'a>(&'a [u8], usize);

    impl Parser<'_> {
        fn ws(&mut self) {
            while self.0.get(self.1).is_some_and(u8::is_ascii_whitespace) {
                self.1 += 1;
            }
        }
        fn eat(&mut self, byte: u8) -> bool {
            self.ws();
            let hit = self.0.get(self.1) == Some(&byte);
            self.1 += usize::from(hit);
            hit
        }
        fn string(&mut self) -> String {
            assert!(self.eat(b'"'), "string at {}", self.1);
            let start = self.1;
            while self.0[self.1] != b'"' {
                assert_ne!(self.0[self.1], b'\\', "escapes are not used by reflection");
                self.1 += 1;
            }
            self.1 += 1;
            String::from_utf8(self.0[start..self.1 - 1].to_vec()).expect("utf8")
        }
        fn value(&mut self) -> Json {
            self.ws();
            match self.0[self.1] {
                b'{' => {
                    self.1 += 1;
                    let mut fields = Vec::new();
                    while !self.eat(b'}') {
                        let key = self.string();
                        assert!(self.eat(b':'));
                        fields.push((key, self.value()));
                        self.eat(b',');
                    }
                    Json::Obj(fields)
                }
                b'[' => {
                    self.1 += 1;
                    let mut items = Vec::new();
                    while !self.eat(b']') {
                        items.push(self.value());
                        self.eat(b',');
                    }
                    Json::Arr(items)
                }
                b'"' => Json::Str(self.string()),
                b't' | b'f' | b'n' => {
                    let rest = &self.0[self.1..];
                    for (word, value) in [
                        ("true", Json::Bool(true)),
                        ("false", Json::Bool(false)),
                        ("null", Json::Null),
                    ] {
                        if rest.starts_with(word.as_bytes()) {
                            self.1 += word.len();
                            return value;
                        }
                    }
                    panic!("literal at {}", self.1)
                }
                _ => {
                    let start = self.1;
                    while self.0.get(self.1).is_some_and(|b| {
                        b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')
                    }) {
                        self.1 += 1;
                    }
                    let text = std::str::from_utf8(&self.0[start..self.1]).expect("utf8");
                    Json::Num(text.parse().expect("number"))
                }
            }
        }
    }

    fn parse(text: &str) -> Json {
        let mut parser = Parser(text.as_bytes(), 0);
        let value = parser.value();
        parser.ws();
        assert_eq!(parser.1, text.len(), "trailing bytes");
        value
    }

    /// The interface the reviewed reflection declares: workgroup size and, per used binding,
    /// its kind, access and the smallest range its declared type needs.
    fn from_reflection(module: TrustedModule) -> ([u32; 3], Vec<Slot>) {
        let json = parse(module.reflection());
        assert_eq!(json.get("version").and_then(Json::str), Some("1.1"));
        let entries = json.get("entryPoints").map_or(&[][..], Json::arr);
        assert_eq!(entries.len(), 1, "{}", module.name());
        let entry = &entries[0];
        assert_eq!(entry.get("name").and_then(Json::str), Some("main"));
        assert_eq!(entry.get("stage").and_then(Json::str), Some("compute"));
        let size: Vec<u32> = entry
            .get("threadGroupSize")
            .map_or(&[][..], Json::arr)
            .iter()
            .map(|n| u32::try_from(n.num().expect("size")).expect("small"))
            .collect();
        let workgroup = [size[0], size[1], size[2]];
        let used: Vec<u64> = entry
            .get("bindings")
            .map_or(&[][..], Json::arr)
            .iter()
            .filter(|b| b.path(&["binding", "used"]).and_then(Json::num) == Some(1))
            .map(|b| {
                b.path(&["binding", "index"])
                    .and_then(Json::num)
                    .expect("index")
            })
            .collect();
        let mut slots = Vec::new();
        for parameter in json.get("parameters").map_or(&[][..], Json::arr) {
            let binding = parameter
                .path(&["binding", "index"])
                .and_then(Json::num)
                .expect("index");
            assert_eq!(
                parameter.path(&["binding", "kind"]).and_then(Json::str),
                Some("descriptorTableSlot")
            );
            if !used.contains(&binding) {
                continue;
            }
            let ty = parameter.get("type").expect("type");
            let (access, min_size) = match ty.get("kind").and_then(Json::str) {
                Some("constantBuffer") => {
                    let fields = ty
                        .path(&["elementType", "fields"])
                        .map_or(&[][..], Json::arr);
                    let end = fields
                        .iter()
                        .map(|f| {
                            let at = f.get("binding").expect("field binding");
                            at.get("offset").and_then(Json::num).expect("offset")
                                + at.get("size").and_then(Json::num).expect("size")
                        })
                        .max()
                        .expect("fields");
                    (Access::Uniform, end)
                }
                Some("samplerState") => (Access::Sampler, 0),
                Some("resource")
                    if ty.get("baseShape").and_then(Json::str) == Some("texture2D") =>
                {
                    assert_eq!(ty.get("array"), None);
                    match ty.get("access").and_then(Json::str) {
                        None => (Access::Sampled, 0),
                        Some("write") => (Access::StorageImage, 0),
                        other => panic!("texture {other:?}"),
                    }
                }
                Some("resource") => {
                    assert_eq!(
                        ty.get("baseShape").and_then(Json::str),
                        Some("structuredBuffer")
                    );
                    let access = match ty.get("access").and_then(Json::str) {
                        None => Access::ReadOnly,
                        Some("readWrite") => Access::ReadWrite,
                        other => panic!("access {other:?}"),
                    };
                    let stride = ty
                        .path(&["resultType", "sizes"])
                        .map_or(&[][..], Json::arr)
                        .iter()
                        .find(|s| s.get("kind").and_then(Json::str) == Some("uniform"))
                        .and_then(|s| s.get("value").and_then(Json::num))
                        .expect("element size");
                    (access, stride)
                }
                other => panic!("kind {other:?}"),
            };
            slots.push(Slot {
                set: 0,
                binding: u32::try_from(binding).expect("small"),
                access,
                min_size,
            });
        }
        assert_eq!(slots.len(), used.len(), "{} used bindings", module.name());
        slots.sort_by_key(|s| (s.set, s.binding));
        (workgroup, slots)
    }

    /// The interface the reviewed SPIR-V itself declares: its decorations and types.
    fn from_spirv(module: TrustedModule) -> ([u32; 3], Vec<Slot>) {
        use std::collections::HashMap;
        let words = module.words();
        let mut decorations: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut members: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
        let mut pointers = HashMap::new();
        let mut structs = HashMap::new();
        let mut arrays = HashMap::new();
        let mut images = HashMap::new();
        let mut samplers = Vec::new();
        let mut scalars = HashMap::new();
        let mut variables = Vec::new();
        let mut entries = Vec::new();
        let mut local = None;
        let mut at = 5;
        while at < words.len() {
            let head = words[at];
            let (count, op) = ((head >> 16) as usize, head & 0xffff);
            let w = &words[at..at + count];
            match op {
                71 => {
                    decorations.insert((w[1], w[2]), w[3..].to_vec());
                }
                72 => {
                    members.insert((w[1], w[2], w[3]), w[4..].to_vec());
                }
                32 => {
                    pointers.insert(w[1], (w[2], w[3]));
                }
                // Image: dimension, arrayed, multisampled, sampled, format.
                25 => {
                    images.insert(w[1], [w[3], w[5], w[6], w[7], w[8]]);
                }
                26 => samplers.push(w[1]),
                30 => {
                    structs.insert(w[1], w[2..].to_vec());
                }
                29 => {
                    arrays.insert(w[1], w[2]);
                }
                21 | 22 => {
                    scalars.insert(w[1], w[2]);
                }
                59 => variables.push((w[1], w[2], w[3])),
                15 => entries.push((w[1], w[2])),
                16 if w[2] == 17 => local = Some([w[3], w[4], w[5]]),
                _ => {}
            }
            at += count;
        }
        assert_eq!(entries, [(5, entries[0].1)], "one GLCompute entry point");
        let mut slots = Vec::new();
        for (ty, id, class) in variables {
            let Some(set) = decorations.get(&(id, 34)) else {
                continue;
            };
            let binding = decorations[&(id, 33)][0];
            let (pointer_class, pointee) = pointers[&ty];
            assert_eq!(pointer_class, class);
            if class == 0 {
                let access = match images.get(&pointee) {
                    None => {
                        assert!(samplers.contains(&pointee), "a sampler or an image");
                        Access::Sampler
                    }
                    // Two-dimensional, sampled.
                    Some([1, 0, 0, 1, _]) => Access::Sampled,
                    // Two-dimensional storage image of format Rgba8, never read.
                    Some([1, 0, 0, 2, 4]) => {
                        assert!(decorations.contains_key(&(id, 25)), "NonReadable");
                        Access::StorageImage
                    }
                    other => panic!("image {other:?}"),
                };
                slots.push(Slot {
                    set: set[0],
                    binding,
                    access,
                    min_size: 0,
                });
                continue;
            }
            let fields = &structs[&pointee];
            assert!(decorations.contains_key(&(pointee, 2)), "Block");
            let (access, min_size) = match class {
                2 => {
                    let mut end = 0;
                    for (index, field) in fields.iter().enumerate() {
                        assert_eq!(scalars[field], 32, "32-bit scalar members only");
                        let offset = members[&(pointee, index as u32, 35)][0];
                        end = end.max(u64::from(offset) + 4);
                    }
                    (Access::Uniform, end)
                }
                12 => {
                    assert_eq!(fields.len(), 1, "one runtime array");
                    let array = fields[0];
                    assert!(arrays.contains_key(&array), "runtime array");
                    let stride = u64::from(decorations[&(array, 6)][0]);
                    let read_only = members.contains_key(&(pointee, 0, 24))
                        || decorations.contains_key(&(id, 24));
                    (
                        if read_only {
                            Access::ReadOnly
                        } else {
                            Access::ReadWrite
                        },
                        stride,
                    )
                }
                other => panic!("storage class {other}"),
            };
            slots.push(Slot {
                set: set[0],
                binding,
                access,
                min_size,
            });
        }
        slots.sort_by_key(|s| (s.set, s.binding));
        (local.expect("LocalSize"), slots)
    }

    /// The table, the reviewed reflection and the reviewed binary all declare one interface:
    /// workgroup size and, per binding, set, binding, access and minimum range.
    #[test]
    fn interfaces_match_reflection_and_spirv() {
        for module in TrustedModule::all() {
            let interface = module.interface();
            let (workgroup, slots) = from_reflection(module);
            assert_eq!(
                workgroup,
                interface.workgroup,
                "{} reflection",
                module.name()
            );
            assert_eq!(slots, interface.slots, "{} reflection", module.name());
            let (workgroup, slots) = from_spirv(module);
            assert_eq!(workgroup, interface.workgroup, "{} spirv", module.name());
            assert_eq!(slots, interface.slots, "{} spirv", module.name());
        }
    }
}
