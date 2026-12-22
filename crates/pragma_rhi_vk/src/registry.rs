//! The trusted module registry (DECISIONS.md #53, graphics stages #59). It generalises the single
//! reviewed pair of #39 to a fixed table: a module is admitted only when its SPIR-V words are
//! byte for byte one of the reviewed binaries below, and Vulkan then receives the embedded
//! words, never the caller's. Each entry carries its reviewed host interface, which the
//! pipeline and dispatch checks use instead of trusting the caller's layout.
//!
//! Changing a binary, its reflection or its interface requires another disassembly and bounds
//! review (docs/architecture.md, "V5a trusted modules").

use crate::{SampleKind, TexelFormat, ViewKind};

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
    /// A sampled view of an admitted module.
    Texture {
        /// The view's dimension.
        view: ViewKind,
        /// What it reads; [`SampleKind::Float`] also takes an unfilterable binding.
        sample: SampleKind,
    },
    /// A sampler that compares.
    ComparisonSampler,
    /// A storage view of an admitted module.
    StorageTexture {
        /// The view's dimension.
        view: ViewKind,
        /// The texel format.
        format: TexelFormat,
    },
}

/// What pipelines and draws are checked against, for registry and admitted modules alike.
#[derive(Clone, Copy, Debug)]
pub(crate) struct View<'a> {
    pub(crate) stage: ModuleStage,
    pub(crate) workgroup: [u32; 3],
    pub(crate) slots: &'a [Slot],
    pub(crate) samplings: &'a [Sampling],
    pub(crate) inputs: &'a [(u32, Scalar)],
    pub(crate) outputs: &'a [(u32, Scalar)],
    /// Components of each input and output; for a registry module, of its varyings only.
    pub(crate) input_widths: &'a [u8],
    pub(crate) output_widths: &'a [u8],
    pub(crate) push_bytes: u32,
    /// Bytes of workgroup memory; zero for registry modules, reviewed to be within limits.
    pub(crate) shared: u32,
    pub(crate) draw_parameters: bool,
    pub(crate) cube_array: bool,
    /// Whether the module is an application's.
    pub(crate) admitted: bool,
}

impl View<'_> {
    /// Fits no pipeline.
    pub(crate) const NONE: View<'static> = View {
        stage: ModuleStage::Compute,
        workgroup: [u32::MAX; 3],
        slots: &[],
        samplings: &[],
        inputs: &[],
        outputs: &[],
        input_widths: &[],
        output_widths: &[],
        push_bytes: u32::MAX,
        shared: u32::MAX,
        draw_parameters: false,
        cube_array: false,
        admitted: true,
    };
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

/// The pipeline stage of a trusted module's `main` entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModuleStage {
    /// A compute kernel.
    Compute,
    /// A vertex stage.
    Vertex,
    /// A fragment stage.
    Fragment,
}

/// The scalar a vertex attribute, varying or color output is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Scalar {
    /// 32-bit float.
    Float,
    /// 32-bit signed integer.
    Sint,
    /// 32-bit unsigned integer.
    Uint,
}

/// A texture and a sampler the module uses together, each as `(set, binding)`.
pub type Sampling = ((u32, u32), (u32, u32));

/// The reviewed host interface of a trusted module's `main` entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Interface {
    /// The stage.
    pub stage: ModuleStage,
    /// Local workgroup size; zeros for a graphics stage.
    pub workgroup: [u32; 3],
    /// Every binding the entry point uses, sorted by set and binding.
    pub slots: &'static [Slot],
    /// Every texture and sampler used together, sorted.
    pub samplings: &'static [Sampling],
    /// `location` inputs (a vertex stage's are its attributes), sorted by location.
    pub inputs: &'static [(u32, Scalar)],
    /// `location` outputs (a fragment stage's are color targets), sorted by location.
    pub outputs: &'static [(u32, Scalar)],
    /// Bytes of push constants the stage reads; zero for every module but `colorVS`, which
    /// only the closed golden profile can run.
    pub push_bytes: u32,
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

const fn compute(workgroup: [u32; 3], slots: &'static [Slot]) -> Interface {
    Interface {
        stage: ModuleStage::Compute,
        workgroup,
        slots,
        samplings: &[],
        inputs: &[],
        outputs: &[],
        push_bytes: 0,
    }
}

const fn stage(
    stage: ModuleStage,
    slots: &'static [Slot],
    inputs: &'static [(u32, Scalar)],
    outputs: &'static [(u32, Scalar)],
) -> Interface {
    Interface {
        stage,
        workgroup: [0; 3],
        slots,
        samplings: &[],
        inputs,
        outputs,
        push_bytes: 0,
    }
}

const fn sampling(workgroup: [u32; 3], slots: &'static [Slot]) -> Interface {
    Interface {
        samplings: &[((0, 0), (0, 1))],
        ..compute(workgroup, slots)
    }
}

macro_rules! entry {
    ($name:literal, $interface:expr) => {
        Entry {
            name: $name,
            code: include_bytes!(concat!("../shaders/", $name, ".spv")),
            reflection: include_str!(concat!("../shaders/", $name, ".json")),
            interface: $interface,
        }
    };
}

use Access::{ReadOnly, ReadWrite, Sampled, Sampler, StorageImage, Uniform};
use ModuleStage::{Fragment, Vertex};
const PAIR: &[(u32, Scalar)] = &[(0, Scalar::Float), (1, Scalar::Float)];
const COLOR: &[(u32, Scalar)] = &[(0, Scalar::Float)];
const TARGET: &[(u32, Scalar)] = &[(0, Scalar::Float)];
const QUAD_VARYINGS: &[(u32, Scalar)] = &[(0, Scalar::Float), (1, Scalar::Uint)];
const COLOR_VS: Interface = Interface {
    push_bytes: 80,
    ..stage(ModuleStage::Vertex, &[], PAIR, COLOR)
};
const QUAD_PS: Interface = Interface {
    samplings: &[((0, 0), (0, 1)), ((0, 0), (0, 2))],
    ..stage(
        ModuleStage::Fragment,
        &[
            slot(0, Sampled, 0),
            slot(1, Sampler, 0),
            slot(2, Sampler, 0),
        ],
        QUAD_VARYINGS,
        TARGET,
    )
};
const TABLE: [Entry; 17] = [
    entry!("integer", compute([8, 1, 1], &[slot(0, ReadWrite, 4)])),
    entry!(
        "reduce",
        compute(
            [256, 1, 1],
            &[
                slot(0, ReadOnly, 4),
                slot(1, ReadWrite, 4),
                slot(2, Uniform, 16)
            ]
        )
    ),
    entry!(
        "scanblock",
        compute(
            [256, 1, 1],
            &[
                slot(0, ReadWrite, 4),
                slot(1, ReadWrite, 4),
                slot(2, Uniform, 16)
            ]
        )
    ),
    entry!(
        "scanadd",
        compute(
            [256, 1, 1],
            &[
                slot(0, ReadWrite, 4),
                slot(1, ReadOnly, 4),
                slot(2, Uniform, 16)
            ]
        )
    ),
    entry!(
        "particle",
        compute([64, 1, 1], &[slot(0, ReadWrite, 16), slot(1, Uniform, 16)])
    ),
    // Used by the translator itself to bound indirect dispatch arguments.
    entry!("clampargs", compute([64, 1, 1], &[slot(0, ReadWrite, 4)])),
    entry!(
        "texsample",
        sampling(
            [8, 8, 1],
            &[
                slot(0, Sampled, 0),
                slot(1, Sampler, 0),
                slot(2, ReadWrite, 4)
            ]
        )
    ),
    entry!(
        "texstore",
        compute([8, 8, 1], &[slot(0, ReadOnly, 4), slot(1, StorageImage, 0)])
    ),
    entry!("drawclamp", compute([64, 1, 1], &[slot(0, ReadWrite, 4)])),
    entry!("colorVS", COLOR_VS),
    entry!("colorPS", stage(Fragment, &[], COLOR, TARGET)),
    entry!("quadVS", stage(Vertex, &[], PAIR, QUAD_VARYINGS)),
    entry!("quadPS", QUAD_PS),
    entry!(
        "gradient",
        compute(
            [8, 8, 1],
            &[slot(3, StorageImage, 0), slot(4, ReadWrite, 4)]
        )
    ),
    entry!(
        "colorUniformVS",
        stage(Vertex, &[slot(0, Uniform, 80)], PAIR, COLOR)
    ),
    entry!(
        "particleVS",
        stage(Vertex, &[slot(0, ReadOnly, 16)], &[], COLOR)
    ),
    entry!("particlePS", stage(Fragment, &[], COLOR, TARGET)),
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

    /// The registered module of this name: the kernels `integer`, `reduce`, `scanblock`,
    /// `scanadd`, `particle`, `clampargs`, `drawclamp`, `texsample`, `texstore` and
    /// `gradient`, and the stages `colorVS`, `colorPS`, `quadVS`, `quadPS`,
    /// `colorUniformVS`, `particleVS` and `particlePS`.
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

    pub(crate) fn view(self) -> View<'static> {
        let interface = self.interface();
        // The reviewed varyings are a color, or a texture coordinate and an instance.
        let widths = |list: &[(u32, Scalar)]| -> &'static [u8] {
            if list == QUAD_VARYINGS {
                &[2, 1]
            } else {
                &[4, 4]
            }
        };
        View {
            stage: interface.stage,
            workgroup: interface.workgroup,
            slots: interface.slots,
            samplings: interface.samplings,
            inputs: interface.inputs,
            outputs: interface.outputs,
            input_widths: widths(interface.inputs),
            output_widths: widths(interface.outputs),
            push_bytes: interface.push_bytes,
            shared: 0,
            draw_parameters: matches!(self.name(), "quadVS"),
            cube_array: false,
            admitted: false,
        }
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
    /// What one reviewed artifact declares about a module.
    #[derive(Debug, PartialEq)]
    struct Read {
        stage: ModuleStage,
        workgroup: [u32; 3],
        slots: Vec<Slot>,
        inputs: Vec<(u32, Scalar)>,
        outputs: Vec<(u32, Scalar)>,
        push_bytes: u32,
    }

    /// The end of a constant buffer's last field, in bytes.
    fn block_end(ty: &Json) -> u32 {
        ty.path(&["elementType", "fields"])
            .map_or(&[][..], Json::arr)
            .iter()
            .map(|f| {
                let at = f.get("binding").expect("field binding");
                let end = at.get("offset").and_then(Json::num).expect("offset")
                    + at.get("size").and_then(Json::num).expect("size");
                u32::try_from(end).expect("small")
            })
            .max()
            .expect("fields")
    }

    /// The `@location`s of one reflected parameter or result.
    fn varyings(value: &Json, kind: &str, out: &mut Vec<(u32, Scalar)>) {
        let ty = value.get("type").expect("type");
        if let Some(fields) = ty.get("fields") {
            for field in fields.arr() {
                varyings(field, kind, out);
            }
            return;
        }
        if value.path(&["binding", "kind"]).and_then(Json::str) != Some(kind) {
            return;
        }
        let location = value
            .path(&["binding", "index"])
            .and_then(Json::num)
            .expect("index");
        let scalar = ty
            .get("scalarType")
            .or_else(|| ty.path(&["elementType", "scalarType"]))
            .and_then(Json::str);
        let scalar = match scalar {
            Some("float32") => Scalar::Float,
            Some("uint32") => Scalar::Uint,
            Some("int32") => Scalar::Sint,
            other => panic!("scalar {other:?}"),
        };
        out.push((u32::try_from(location).expect("small"), scalar));
    }

    fn from_reflection(module: TrustedModule) -> Read {
        let json = parse(module.reflection());
        assert_eq!(json.get("version").and_then(Json::str), Some("1.1"));
        let entries = json.get("entryPoints").map_or(&[][..], Json::arr);
        assert_eq!(entries.len(), 1, "{}", module.name());
        let entry = &entries[0];
        let stage = match entry.get("stage").and_then(Json::str) {
            Some("compute") => ModuleStage::Compute,
            Some("vertex") => ModuleStage::Vertex,
            Some("fragment") => ModuleStage::Fragment,
            other => panic!("stage {other:?}"),
        };
        let size: Vec<u32> = entry
            .get("threadGroupSize")
            .map_or(&[][..], Json::arr)
            .iter()
            .map(|n| u32::try_from(n.num().expect("size")).expect("small"))
            .collect();
        let workgroup = match size.as_slice() {
            [x, y, z] => [*x, *y, *z],
            [] => [0; 3],
            other => panic!("size {other:?}"),
        };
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
        let mut push_bytes = 0;
        for parameter in json.get("parameters").map_or(&[][..], Json::arr) {
            let binding = parameter
                .path(&["binding", "index"])
                .and_then(Json::num)
                .expect("index");
            if parameter.path(&["binding", "kind"]).and_then(Json::str)
                == Some("pushConstantBuffer")
            {
                // The global block counts only for a stage whose SPIR-V declares it.
                if stage == ModuleStage::Vertex {
                    push_bytes = block_end(parameter.get("type").expect("type"));
                }
                continue;
            }
            assert_eq!(
                parameter.path(&["binding", "kind"]).and_then(Json::str),
                Some("descriptorTableSlot")
            );
            if !used.contains(&binding) {
                continue;
            }
            let ty = parameter.get("type").expect("type");
            let (access, min_size) = match ty.get("kind").and_then(Json::str) {
                Some("constantBuffer") => (Access::Uniform, u64::from(block_end(ty))),
                Some("samplerState") => (Access::Sampler, 0),
                Some("resource")
                    if ty.get("baseShape").and_then(Json::str) == Some("texture2D") =>
                {
                    assert_eq!(ty.get("array"), None);
                    match ty.get("access").and_then(Json::str) {
                        None => (Access::Sampled, 0),
                        // gradient declares readWrite and only writes; the SPIR-V
                        // check proves it never reads.
                        Some("write" | "readWrite") => (Access::StorageImage, 0),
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
        let mut inputs = Vec::new();
        for parameter in entry.get("parameters").map_or(&[][..], Json::arr) {
            varyings(parameter, "varyingInput", &mut inputs);
        }
        let mut outputs = Vec::new();
        if let Some(result) = entry.get("result") {
            varyings(result, "varyingOutput", &mut outputs);
        }
        inputs.sort_by_key(|(location, _)| *location);
        outputs.sort_by_key(|(location, _)| *location);
        Read {
            stage,
            workgroup,
            slots,
            inputs,
            outputs,
            push_bytes,
        }
    }

    /// The interface the reviewed SPIR-V itself declares: its decorations and types.
    fn from_spirv(module: TrustedModule) -> (Read, Vec<Sampling>) {
        use std::collections::HashMap;
        let words = module.words();
        let mut decorations: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        let mut members: HashMap<(u32, u32, u32), Vec<u32>> = HashMap::new();
        let mut pointers = HashMap::new();
        let mut structs = HashMap::new();
        let mut arrays = HashMap::new();
        let mut images = HashMap::new();
        let mut samplers = Vec::new();
        // Type id to the scalar it is made of and its component count.
        let mut scalars: HashMap<u32, (Scalar, u32)> = HashMap::new();
        let mut matrices = HashMap::new();
        let mut variables = Vec::new();
        let mut entries = Vec::new();
        let mut loads = HashMap::new();
        let mut sampled = Vec::new();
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
                21 => {
                    assert_eq!(w[2], 32, "32-bit integers only");
                    let kind = if w[3] == 0 {
                        Scalar::Uint
                    } else {
                        Scalar::Sint
                    };
                    scalars.insert(w[1], (kind, 1));
                }
                22 => {
                    assert_eq!(w[2], 32, "32-bit floats only");
                    scalars.insert(w[1], (Scalar::Float, 1));
                }
                23 => {
                    let (kind, _) = scalars[&w[2]];
                    scalars.insert(w[1], (kind, w[3]));
                }
                24 => {
                    matrices.insert(w[1], w[3]);
                }
                59 => variables.push((w[1], w[2], w[3])),
                15 => entries.push((w[1], w[2])),
                16 if w[2] == 17 => local = Some([w[3], w[4], w[5]]),
                61 => {
                    loads.insert(w[2], w[3]);
                }
                86 => sampled.push((w[3], w[4])),
                98 => panic!("{} reads a storage image", module.name()),
                _ => {}
            }
            at += count;
        }
        let [(model, _)] = entries.as_slice() else {
            panic!("one entry point");
        };
        let stage = match model {
            0 => ModuleStage::Vertex,
            4 => ModuleStage::Fragment,
            5 => ModuleStage::Compute,
            other => panic!("execution model {other}"),
        };
        let block = |pointee: u32| {
            assert!(decorations.contains_key(&(pointee, 2)), "Block");
            let mut end = 0;
            for (index, field) in structs[&pointee].iter().enumerate() {
                let index = index as u32;
                let offset = members[&(pointee, index, 35)][0];
                let size = match matrices.get(field) {
                    // MatrixStride times the column count.
                    Some(columns) => members[&(pointee, index, 7)][0] * columns,
                    None => 4 * scalars[field].1,
                };
                end = end.max(offset + size);
            }
            end
        };
        let mut slots = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut push_bytes = 0;
        let mut bound = HashMap::new();
        for (ty, id, class) in variables {
            let (pointer_class, pointee) = pointers[&ty];
            assert_eq!(pointer_class, class);
            if class == 1 || class == 3 {
                if let Some(location) = decorations.get(&(id, 30)) {
                    let list = if class == 1 {
                        &mut inputs
                    } else {
                        &mut outputs
                    };
                    list.push((location[0], scalars[&pointee].0));
                }
                continue;
            }
            if class == 9 {
                push_bytes = block(pointee);
                continue;
            }
            let Some(set) = decorations.get(&(id, 34)) else {
                continue;
            };
            let binding = decorations[&(id, 33)][0];
            bound.insert(id, (set[0], binding));
            let (access, min_size) = if class == 0 {
                let access = match images.get(&pointee) {
                    None => {
                        assert!(samplers.contains(&pointee), "a sampler or an image");
                        Access::Sampler
                    }
                    // Two-dimensional, sampled.
                    Some([1, 0, 0, 1, _]) => Access::Sampled,
                    // Two-dimensional storage image of format Rgba8, never read (no
                    // OpImageRead anywhere in the module).
                    Some([1, 0, 0, 2, 4]) => Access::StorageImage,
                    other => panic!("image {other:?}"),
                };
                (access, 0)
            } else {
                match class {
                    2 => (Access::Uniform, u64::from(block(pointee))),
                    12 => {
                        let fields = &structs[&pointee];
                        assert!(decorations.contains_key(&(pointee, 2)), "Block");
                        assert_eq!(fields.len(), 1, "one runtime array");
                        let array = fields[0];
                        assert!(arrays.contains_key(&array), "runtime array");
                        let stride = u64::from(decorations[&(array, 6)][0]);
                        let read_only = members.contains_key(&(pointee, 0, 24))
                            || decorations.contains_key(&(id, 24));
                        // Without vertexPipelineStoresAndAtomics a vertex stage may only
                        // read storage.
                        assert!(stage != ModuleStage::Vertex || read_only, "NonWritable");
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
                }
            };
            slots.push(Slot {
                set: set[0],
                binding,
                access,
                min_size,
            });
        }
        slots.sort_by_key(|s| (s.set, s.binding));
        inputs.sort_by_key(|(location, _)| *location);
        outputs.sort_by_key(|(location, _)| *location);
        let mut samplings: Vec<_> = sampled
            .iter()
            .map(|(image, sampler)| (bound[&loads[image]], bound[&loads[sampler]]))
            .collect();
        samplings.sort_unstable();
        samplings.dedup();
        let workgroup = local.unwrap_or([0; 3]);
        let read = Read {
            stage,
            workgroup,
            slots,
            inputs,
            outputs,
            push_bytes,
        };
        (read, samplings)
    }

    /// The table, the reviewed reflection and the reviewed binary all declare one interface:
    /// stage, workgroup size, locations, push constants and, per binding, set, binding,
    /// access and minimum range. Texture and sampler pairs come from the binary alone.
    #[test]
    fn interfaces_match_reflection_and_spirv() {
        for module in TrustedModule::all() {
            let interface = module.interface();
            let expected = Read {
                stage: interface.stage,
                workgroup: interface.workgroup,
                slots: interface.slots.to_vec(),
                inputs: interface.inputs.to_vec(),
                outputs: interface.outputs.to_vec(),
                push_bytes: interface.push_bytes,
            };
            let name = module.name();
            assert_eq!(from_reflection(module), expected, "{name} reflection");
            let (read, samplings) = from_spirv(module);
            assert_eq!(read, expected, "{name} spirv");
            assert_eq!(samplings, interface.samplings, "{name} spirv");
        }
    }
}
