//! Checks over the words of a SPIR-V module before naga reads them (DECISIONS.md #64).
//!
//! naga's SPIR-V front end panics on some malformed modules. This screen bounds the size and
//! the structure of what naga sees, on every provider, before anything is allocated for it.
//! [`translated`] gives it the stack it needs and turns a panic that still happens into an error.
//! Neither is what makes the
//! native provider sound: that is the leaf's admission, which never trusts these words.

use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::RhiError;

/// The largest module, in words (1 MiB).
pub(crate) const MAX_WORDS: usize = 262_144;
/// The largest id bound.
pub(crate) const MAX_BOUND: u32 = 65_536;
/// The deepest nesting of structured selections and loops.
pub(crate) const MAX_NESTING: usize = 128;
/// The deepest nesting of types.
pub(crate) const MAX_TYPE_DEPTH: u8 = 32;
/// The most functions.
pub(crate) const MAX_FUNCTIONS: usize = 4_096;
/// The most entry points.
pub(crate) const MAX_ENTRY_POINTS: usize = 64;
/// The largest element count of one sized array.
pub(crate) const MAX_ARRAY: u32 = 1 << 24;

const MAGIC: u32 = 0x0723_0203;

mod op {
    pub(super) const ENTRY_POINT: u16 = 15;
    pub(super) const TYPE_VOID: u16 = 19;
    pub(super) const TYPE_VECTOR: u16 = 23;
    pub(super) const TYPE_FORWARD_POINTER: u16 = 39;
    pub(super) const TYPE_ARRAY: u16 = 28;
    pub(super) const TYPE_STRUCT: u16 = 30;
    pub(super) const TYPE_POINTER: u16 = 32;
    pub(super) const TYPE_FUNCTION: u16 = 33;
    pub(super) const CONSTANT: u16 = 43;
    pub(super) const FUNCTION: u16 = 54;
    pub(super) const LOOP_MERGE: u16 = 246;
    pub(super) const SELECTION_MERGE: u16 = 247;
    pub(super) const LABEL: u16 = 248;
    pub(super) const BRANCH: u16 = 249;
    pub(super) const BRANCH_CONDITIONAL: u16 = 250;
    pub(super) const SWITCH: u16 = 251;
}

/// A module refused by `rule`.
pub(crate) fn rejected(rule: &'static str, message: impl Into<String>) -> RhiError {
    RhiError::ShaderRejected {
        rule,
        message: message.into(),
    }
}

/// The instructions of a module whose lengths [`structure`] accepted: opcode and operands.
pub(crate) fn instructions(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
    let mut rest = words.get(5..).unwrap_or(&[]);
    core::iter::from_fn(move || {
        let (length, opcode) = split(*rest.first()?);
        let (instruction, tail) = rest.split_at_checked(length)?;
        rest = tail;
        Some((opcode, instruction.get(1..)?))
    })
}

#[allow(clippy::cast_possible_truncation)]
const fn split(word: u32) -> (usize, u16) {
    ((word >> 16) as usize, word as u16)
}

/// Bounds the module's size and structure. Reads each word a bounded number of times.
pub(crate) fn structure(words: &[u32]) -> Result<(), RhiError> {
    if words.len() > MAX_WORDS {
        return Err(rejected(
            "module-size",
            format!("{} words, at most {MAX_WORDS}", words.len()),
        ));
    }
    let &[magic, version, _, bound, schema, ref body @ ..] = words else {
        return Err(rejected("header", "the module is shorter than its header"));
    };
    if magic != MAGIC || schema != 0 || version & 0xff00_00ff != 0 {
        return Err(rejected("header", "not a little-endian SPIR-V header"));
    }
    if bound == 0 || bound > MAX_BOUND {
        return Err(rejected(
            "id-bound",
            format!("the id bound is {bound}, at most {MAX_BOUND}"),
        ));
    }
    let mut rest = body;
    while let Some(first) = rest.first() {
        let (length, opcode) = split(*first);
        rest = match rest.split_at_checked(length) {
            Some((_, tail)) if length > 0 => tail,
            _ => {
                return Err(rejected(
                    "instruction-length",
                    format!("instruction {opcode} does not fit the module"),
                ));
            }
        };
    }
    // The bound is at most MAX_BOUND here, so both tables are small.
    let size = usize::try_from(bound).map_err(|_| rejected("id-bound", "too large"))?;
    let mut depths = vec![0u8; size];
    let mut constants = vec![0u32; size];
    let at = |id: u32| usize::try_from(id).ok();
    let (mut functions, mut entry_points) = (0usize, 0usize);
    let mut nesting = Nesting::new(size);
    for (opcode, operands) in instructions(words) {
        match (opcode, operands) {
            (op::TYPE_VECTOR, operands) if !matches!(operands, [_, _, 2..=4]) => {
                return Err(rejected("vector-size", "a vector has 2 to 4 components"));
            }
            (op::ENTRY_POINT, _) => {
                entry_points = entry_points.saturating_add(1);
                if entry_points > MAX_ENTRY_POINTS {
                    return Err(rejected(
                        "entry-points",
                        format!("more than {MAX_ENTRY_POINTS} entry points"),
                    ));
                }
            }
            (op::CONSTANT, &[_, id, low, ..]) => {
                if let Some(slot) = at(id).and_then(|i| constants.get_mut(i)) {
                    *slot = low;
                }
            }
            (op::TYPE_VOID..=op::TYPE_FORWARD_POINTER, &[id, ref parts @ ..]) => {
                if opcode == op::TYPE_ARRAY
                    && let Some(length) = parts.get(1).and_then(|id| constants.get(at(*id)?))
                    && *length > MAX_ARRAY
                {
                    return Err(rejected(
                        "array-size",
                        format!("an array of {length} elements, at most {MAX_ARRAY}"),
                    ));
                }
                // Only these operands are types; a pointer's first is its storage class.
                let inner = match opcode {
                    op::TYPE_STRUCT | op::TYPE_FUNCTION => parts,
                    op::TYPE_POINTER => parts.get(1..).unwrap_or(&[]),
                    op::TYPE_VOID..=op::TYPE_ARRAY | 29 => parts.get(..1).unwrap_or(&[]),
                    _ => &[],
                };
                let depth = inner
                    .iter()
                    .filter_map(|id| depths.get(at(*id)?))
                    .max()
                    .map_or(1, |d| d.saturating_add(1));
                if depth > MAX_TYPE_DEPTH {
                    return Err(rejected(
                        "type-nesting",
                        format!("types nested deeper than {MAX_TYPE_DEPTH}"),
                    ));
                }
                if let Some(slot) = at(id).and_then(|i| depths.get_mut(i)) {
                    *slot = depth;
                }
            }
            (op::FUNCTION, _) => {
                functions = functions.saturating_add(1);
                if functions > MAX_FUNCTIONS {
                    return Err(rejected(
                        "functions",
                        format!("more than {MAX_FUNCTIONS} functions"),
                    ));
                }
                nesting.begin();
            }
            (op::LOOP_MERGE..=op::SWITCH, _) if nesting.read(opcode, operands) > MAX_NESTING => {
                return Err(rejected(
                    "control-flow-nesting",
                    format!("control flow nested deeper than {MAX_NESTING}"),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

/// How deep naga nests the blocks of a function.
///
/// Its reader gives each branch of a condition or a `switch`, and each body of a loop, a block of
/// its own inside the one it is in, with or without a merge instruction and wherever the file has
/// the target. It and all that walk the result call themselves once for each level. Only a merge
/// block goes on where its header stood. This follows the same steps (`next_block` of naga 30.0.1)
/// without the calls.
struct Nesting {
    labels: Vec<Label>,
    /// The labels that this function named, to clear only those.
    named: Vec<u32>,
    now: u32,
}

/// What is known of a label.
#[derive(Clone, Copy, Default)]
struct Label {
    /// The depth its block adds to, once something named it.
    depth: Option<u32>,
    /// Whether a construct ends or goes on there: a branch to it then leaves the depth alone.
    merges: bool,
}

impl Nesting {
    fn new(bound: usize) -> Self {
        Self {
            labels: vec![Label::default(); bound],
            named: Vec::new(),
            now: 0,
        }
    }

    fn begin(&mut self) {
        for label in core::mem::take(&mut self.named) {
            if let Some(slot) = self.slot(label) {
                *slot = Label::default();
            }
        }
        self.now = 0;
    }

    fn slot(&mut self, label: u32) -> Option<&mut Label> {
        self.labels.get_mut(usize::try_from(label).ok()?)
    }

    /// The label goes on at `depth`, unless something said otherwise before. Returns where it does.
    fn name(&mut self, label: u32, depth: u32, merges: bool) -> u32 {
        // naga knows no label past the bound either, and fails.
        let Some(slot) = self.slot(label) else {
            return depth;
        };
        let new = slot.depth.is_none();
        slot.merges |= merges;
        let depth = *slot.depth.get_or_insert(depth);
        if new {
            self.named.push(label);
        }
        depth
    }

    /// Follows an instruction that begins or ends a block, and returns the depth it leads to.
    fn read(&mut self, opcode: u16, operands: &[u32]) -> usize {
        let inner = self.now.saturating_add(1);
        let mut deepest = inner;
        match (opcode, operands) {
            (op::LABEL, &[label, ..]) => {
                self.now = self.name(label, 0, false);
                deepest = self.now;
            }
            (op::SELECTION_MERGE, &[merge, ..]) => {
                self.name(merge, self.now, true);
                deepest = self.now;
            }
            (op::LOOP_MERGE, &[merge, next, ..]) => {
                self.name(merge, self.now, true);
                self.name(next, inner, true);
                self.now = inner;
            }
            (op::BRANCH, &[target, ..]) => {
                self.name(target, self.now, false);
                deepest = self.now;
            }
            (op::BRANCH_CONDITIONAL, &[_, yes, no, ..]) => {
                for target in [yes, no] {
                    self.name(target, inner, false);
                    // Here alone the last one to name a label is right.
                    if let Some(slot) = self.slot(target).filter(|slot| !slot.merges) {
                        slot.depth = Some(inner);
                    }
                }
            }
            (op::SWITCH, &[_, ref targets @ ..]) => {
                // The default, then a literal before each of the others.
                for target in targets.iter().step_by(2) {
                    self.name(*target, inner, false);
                }
            }
            _ => {}
        }
        usize::try_from(deepest).unwrap_or(usize::MAX)
    }
}

/// How deep naga nests the blocks of words that passed [`structure`].
fn depth(words: &[u32]) -> usize {
    let bound = words.get(3).copied().unwrap_or(0).min(MAX_BOUND);
    let mut nesting = Nesting::new(usize::try_from(bound).unwrap_or(0));
    let mut deepest = 0;
    for (opcode, operands) in instructions(words) {
        match opcode {
            op::FUNCTION => nesting.begin(),
            op::LOOP_MERGE..=op::SWITCH => deepest = deepest.max(nesting.read(opcode, operands)),
            _ => {}
        }
    }
    deepest
}

/// Up to here the stack of the caller is enough: naga takes up to 40 KB of it for each level in a
/// debug build, and 1.5 KB in a release build.
const SHALLOW: usize = 8;
/// The stack for all others, which holds [`MAX_NESTING`] levels in a debug build. Only what is
/// used of it takes memory.
const STACK: usize = 8 << 20;

/// Runs a translator call over `words`, which passed [`structure`], as [`contained`] does: here, or
/// on a stack that holds as many calls as the module nests blocks (DECISIONS.md #114).
pub(crate) fn translated<T: Send>(
    words: &[u32],
    work: impl FnOnce() -> Result<T, RhiError> + Send,
) -> Result<T, RhiError> {
    if depth(words) <= SHALLOW {
        return contained(work);
    }
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name("pragma shader".to_owned())
            .stack_size(STACK)
            .spawn_scoped(scope, || contained(work));
        match thread.map(std::thread::ScopedJoinHandle::join) {
            Ok(Ok(result)) => result,
            // `contained` lets no panic out.
            Ok(Err(_)) => Err(rejected(
                "translator-panic",
                "the shader translator panicked",
            )),
            Err(err) => Err(RhiError::Shader {
                message: format!("no thread to read a deeply nested module: {err}"),
            }),
        }
    })
}

/// The opcode of `OpCapability` and the capability behind `BaseInstance` and `BaseVertex`,
/// which naga reads as built-ins but refuses to see declared.
const DRAW_PARAMETERS: [u32; 2] = [(2 << 16) | 17, 4427];

/// The words without a declaration of the `DrawParameters` capability, if there was one.
pub(crate) fn without_draw_parameters(words: &[u32]) -> Option<Vec<u32>> {
    // Capabilities come first in a module, so the search ends at the first other instruction.
    let mut at = 5usize;
    loop {
        let end = at.checked_add(2)?;
        let instruction = words.get(at..end)?;
        if instruction == DRAW_PARAMETERS {
            let mut rest = words.get(..at)?.to_vec();
            rest.extend_from_slice(words.get(end..)?);
            return Some(rest);
        }
        if instruction.first() != DRAW_PARAMETERS.first() {
            return None;
        }
        at = end;
    }
}

/// A module written again from the instructions of another, with room for new ids.
struct Rewrite {
    out: Vec<u32>,
    bound: u32,
}

impl Rewrite {
    fn of(words: &[u32]) -> Option<Self> {
        let mut out = words.get(..5)?.to_vec();
        out.reserve(words.len());
        let bound = *words.get(3)?;
        Some(Self { out, bound })
    }

    fn fresh(&mut self) -> Option<u32> {
        let id = self.bound;
        self.bound = id.checked_add(1)?;
        Some(id)
    }

    fn push(&mut self, opcode: u16, operands: &[u32]) {
        // Below 2^16 words, as the instruction was that it came from.
        let length = u32::try_from(operands.len()).unwrap_or(0).saturating_add(1);
        self.out.push((length << 16) | u32::from(opcode));
        self.out.extend_from_slice(operands);
    }

    fn finish(mut self) -> Option<Vec<u32>> {
        *self.out.get_mut(3)? = self.bound;
        Some(self.out)
    }
}

/// The words with each comparison of floats that says otherwise for a NaN than naga's reader takes
/// it to, put together from those it reads right; `None` if there is none (DECISIONS.md #107).
///
/// naga has one of each kind: `!=` is true for a NaN, all others are false. So an unordered
/// comparison is the negation of the opposite ordered one, and `OpFOrdNotEqual` is "less or greater",
/// `OpFUnordEqual` neither of them.
/// `OpFUnordNotEqual` stays. Takes words that passed [`structure`].
pub(crate) fn ordered_comparisons(words: &[u32]) -> Option<Vec<u32>> {
    const LOGICAL_EQUAL: u16 = 164;
    const LOGICAL_NOT_EQUAL: u16 = 165;
    const LOGICAL_NOT: u16 = 168;
    const LESS: u16 = 184;
    const GREATER: u16 = 186;
    const LESS_EQUAL: u16 = 188;
    const GREATER_EQUAL: u16 = 190;
    const UNORDERED_EQUAL: u16 = 181;
    const ORDERED_NOT_EQUAL: u16 = 182;
    let opposite = |opcode| match opcode {
        185 => Some(GREATER_EQUAL),
        187 => Some(LESS_EQUAL),
        189 => Some(GREATER),
        191 => Some(LESS),
        _ => None,
    };
    let differs = |opcode| {
        matches!(opcode, UNORDERED_EQUAL | ORDERED_NOT_EQUAL) || opposite(opcode).is_some()
    };
    if !instructions(words).any(|(opcode, _)| differs(opcode)) {
        return None;
    }
    let mut out = Rewrite::of(words)?;
    for (opcode, operands) in instructions(words) {
        let &[ty, id, a, b] = operands else {
            out.push(opcode, operands);
            continue;
        };
        if let Some(opposite) = opposite(opcode) {
            let ordered = out.fresh()?;
            out.push(opposite, &[ty, ordered, a, b]);
            out.push(LOGICAL_NOT, &[ty, id, ordered]);
        } else if matches!(opcode, UNORDERED_EQUAL | ORDERED_NOT_EQUAL) {
            let (less, greater) = (out.fresh()?, out.fresh()?);
            out.push(LESS, &[ty, less, a, b]);
            out.push(GREATER, &[ty, greater, a, b]);
            // Never both. naga takes no `OpLogicalOr` of vectors.
            let both = if opcode == ORDERED_NOT_EQUAL {
                LOGICAL_NOT_EQUAL
            } else {
                LOGICAL_EQUAL
            };
            out.push(both, &[ty, id, less, greater]);
        } else {
            out.push(opcode, operands);
        }
    }
    out.finish()
}

/// The words with what naga's reader (30.0.1) does wrong with loads of texels put right; `None` if
/// there is nothing (DECISIONS.md #111). Takes words that passed [`structure`].
///
/// It drops the constant offset of an `OpImageFetch` with a line in the log: here it is added to
/// the coordinate. And it panics at a texel of an array of textures where the module never names
/// the type of two integers: here it is declared.
pub(crate) fn texel_loads(words: &[u32]) -> Result<Option<Vec<u32>>, RhiError> {
    const VECTOR: u16 = 23;
    const SHUFFLE: u16 = 79;
    const CONSTRUCT: u16 = 80;
    const EXTRACT: u16 = 81;
    const FETCH: u16 = 95;
    const ADD: u16 = 128;
    const OFFSET: u32 = 8;
    // What a type of integers holds, of which type and how many; the types with a vector of two; and
    // the type of each coordinate and offset. Maps, as a module may declare a type 60,000 times.
    let mut shapes: HashMap<u32, (u32, u32)> = HashMap::new();
    let (mut paired, mut types) = (HashSet::new(), HashMap::new());
    // Fetches, and storage textures read and written.
    if !instructions(words).any(|(opcode, _)| matches!(opcode, FETCH | 98 | 99)) {
        return Ok(None);
    }
    for (opcode, operands) in instructions(words) {
        match (opcode, operands) {
            (21, &[id, 32, _]) => {
                shapes.insert(id, (id, 1));
            }
            (VECTOR, &[id, of, count]) if shapes.get(&of) == Some(&(of, 1)) => {
                shapes.insert(id, (of, count));
                if count == 2 {
                    paired.insert(of);
                }
            }
            (FETCH, &[_, _, _, at, mask, ref rest @ ..]) if mask & OFFSET != 0 => {
                let offset = rest.get((mask & 7).count_ones() as usize);
                types.extend(offset.map(|offset| (*offset, 0)));
                types.insert(at, 0);
            }
            _ => {}
        }
    }
    let lacks_pair = |id: u32| {
        let shape = shapes.get(&id);
        shape.is_some_and(|(of, count)| *count == 3 && !paired.contains(of))
    };
    if types.is_empty() && !shapes.keys().any(|id| lacks_pair(*id)) {
        return Ok(None);
    }
    if !types.is_empty() {
        for (opcode, operands) in instructions(words) {
            // Constants and what functions compute, which begin with a type and an id; not a store
            // or a decoration, which begin otherwise.
            if let (43.., false, &[ty, id, ..]) = (opcode, matches!(opcode, 62 | 71..=75), operands)
                && shapes.contains_key(&ty)
                && let Some(slot) = types.get_mut(&id)
            {
                *slot = ty;
            }
        }
    }
    let type_of = |id: u32| types.get(&id).copied().filter(|ty| *ty != 0);
    let full = || rejected("id-bound", "too large");
    let mut out = Rewrite::of(words).ok_or_else(full)?;
    let mut declared = HashSet::new();
    for (opcode, operands) in instructions(words) {
        match (opcode, operands) {
            (VECTOR, &[id, of, _]) => {
                out.push(opcode, operands);
                if lacks_pair(id) && declared.insert(of) {
                    let pair = out.fresh().ok_or_else(full)?;
                    out.push(VECTOR, &[pair, of, 2]);
                }
            }
            (FETCH, &[ty, id, image, at, mask, ref rest @ ..]) if mask & OFFSET != 0 => {
                let place = (mask & 7).count_ones() as usize;
                let (before, after) = rest.split_at_checked(place).unwrap_or((rest, &[]));
                let refuse = || rejected("texel-offset", "an offset unlike its coordinate");
                let [offset, after @ ..] = after else {
                    return Err(refuse());
                };
                let (of_at, of_offset) = type_of(at).zip(type_of(*offset)).ok_or_else(refuse)?;
                let sum = out.fresh().ok_or_else(full)?;
                let at = if of_at == of_offset {
                    out.push(ADD, &[of_at, sum, at, *offset]);
                    sum
                } else {
                    // The last component is the layer, which has no offset.
                    let shape = |ty: u32| shapes.get(&ty).copied().unwrap_or((ty, 1));
                    let ((number, count), (other, fewer)) = (shape(of_at), shape(of_offset));
                    if number != other || fewer.checked_add(1) != Some(count) {
                        return Err(refuse());
                    }
                    let flat = out.fresh().ok_or_else(full)?;
                    let layer = out.fresh().ok_or_else(full)?;
                    let whole = out.fresh().ok_or_else(full)?;
                    if fewer == 1 {
                        out.push(EXTRACT, &[number, flat, at, 0]);
                    } else {
                        let kept: Vec<u32> = (0..fewer).collect();
                        out.push(SHUFFLE, &[&[of_offset, flat, at, at], &kept[..]].concat());
                    }
                    out.push(ADD, &[of_offset, sum, flat, *offset]);
                    out.push(EXTRACT, &[number, layer, at, fewer]);
                    out.push(CONSTRUCT, &[of_at, whole, sum, layer]);
                    whole
                };
                let mask = mask & !OFFSET;
                out.push(FETCH, &[&[ty, id, image, at, mask], before, after].concat());
            }
            _ => out.push(opcode, operands),
        }
    }
    out.finish().map(Some).ok_or_else(full)
}

/// The words with each texture that is both read and compared with declared as a depth texture;
/// `None` if there is none (DECISIONS.md #110). Takes words that passed [`structure`].
///
/// SPIR-V has one kind of image for both, and Vulkan ignores what it says of depth. naga has two,
/// and its reader makes an image a depth texture only after it has read the functions, if they
/// compare with it: a read before that keeps the type of the other kind, and two ways of sampling
/// are an error. Declared as depth from the start, both are read as they should be. The type is
/// for the variable alone, as textures of colors share the old one.
///
/// Vulkan reads a depth as `(d, 0, 0, 1)` and naga's reader as `(d, d, d, d)`, so each read is put
/// together again. What naga cannot say of a depth texture is refused: a bias, a level that may lie
/// between two, a gathered component without a depth, and a comparison in another level than 0,
/// which its reader takes for level 0.
pub(crate) fn depth_reads(words: &[u32]) -> Result<Option<Vec<u32>>, RhiError> {
    const IMAGE: u16 = 25;
    const VARIABLE: u16 = 59;
    const LOAD: u16 = 61;
    const CONSTRUCT: u16 = 80;
    const EXTRACT: u16 = 81;
    const GATHER: u16 = 96;
    let reads = |opcode| matches!(opcode, 87 | 88 | 91 | 92 | 95 | GATHER);
    let compares = |opcode| matches!(opcode, 89 | 90 | 93 | 94 | 97);
    let any = |found: &dyn Fn(u16) -> bool| instructions(words).any(|(opcode, _)| found(opcode));
    if !any(&compares) || !any(&reads) {
        return Ok(None);
    }

    /// What is known of an id.
    #[derive(Clone, Copy, Default)]
    struct Id {
        /// The variable that an image, or a sampled image, was loaded from.
        root: u32,
        /// Of a variable: whether it is read, and compared with.
        read: bool,
        compared: bool,
        /// A number that is whole, and one that is 0.
        whole: bool,
        zero: bool,
    }
    let bound = words.get(3).copied().unwrap_or(0).min(MAX_BOUND);
    let mut ids = vec![Id::default(); usize::try_from(bound).unwrap_or(0)];
    let at = |id: u32| usize::try_from(id).unwrap_or(usize::MAX);
    let get = |ids: &[Id], id: u32| ids.get(at(id)).copied().unwrap_or_default();
    // Types of images by their id, those that point to one, and the floats of 32 bits.
    let (mut images, mut pointers) = (HashMap::new(), HashMap::new());
    let mut floats = HashSet::new();
    for (opcode, operands) in instructions(words) {
        let (id, known) = match (opcode, operands) {
            (22, &[id, 32, ..]) => {
                floats.insert(id);
                continue;
            }
            // Not multisampled, and made to be sampled.
            (IMAGE, &[id, float, _, _, _, 0, 1, ..]) if floats.contains(&float) => {
                images.insert(id, operands);
                continue;
            }
            (op::TYPE_POINTER, &[id, _, to]) if images.contains_key(&to) => {
                pointers.insert(id, to);
                continue;
            }
            (VARIABLE, &[ty, id, ..]) if pointers.contains_key(&ty) => {
                let root = id;
                (
                    id,
                    Id {
                        root,
                        ..Id::default()
                    },
                )
            }
            (LOAD | 83 | 86 | 100, &[_, id, from, ..]) => (id, get(&ids, from)),
            (op::CONSTANT, &[ty, id, value]) => {
                let whole = floats.contains(&ty) && f32::from_bits(value).fract() == 0.0;
                let zero = value << 1 == 0;
                (
                    id,
                    Id {
                        whole,
                        zero,
                        ..Id::default()
                    },
                )
            }
            (46, &[_, id]) => {
                let (whole, zero) = (true, true);
                (
                    id,
                    Id {
                        whole,
                        zero,
                        ..Id::default()
                    },
                )
            }
            // From an integer, or rounded.
            (111 | 112, &[_, id, _]) | (12, &[_, id, _, 1..=3 | 8 | 9, _]) => (
                id,
                Id {
                    whole: true,
                    ..Id::default()
                },
            ),
            (_, &[_, _, image, ..]) if reads(opcode) || compares(opcode) => {
                let root = get(&ids, image).root;
                // 0 is an image from elsewhere, such as an argument: naga reads those as before.
                if root != 0
                    && let Some(variable) = ids.get_mut(at(root))
                {
                    variable.read |= reads(opcode);
                    variable.compared |= compares(opcode);
                }
                continue;
            }
            _ => continue,
        };
        if let Some(slot) = ids.get_mut(at(id)) {
            // A load takes over what it was loaded from, but is no variable itself.
            *slot = known;
        }
    }
    let both = |id: u32| {
        let variable = get(&ids, get(&ids, id).root);
        variable.read && variable.compared
    };
    if !(0..bound).any(both) {
        return Ok(None);
    }

    let refuse = |what: &str| {
        let message = format!("{what} of a texture that the shader also compares with");
        Err(rejected("depth-texture", message))
    };
    // Only more than 2^32 ids, or a module without a header, which `structure` refused.
    let full = || rejected("id-bound", "too large");
    let mut out = Rewrite::of(words).ok_or_else(full)?;
    let mut declared = HashMap::new();
    // The type of a float, 0 and 1.
    let mut numbers = None;
    for (opcode, operands) in instructions(words) {
        match (opcode, operands) {
            (VARIABLE, &[ty, id, ref rest @ ..]) if both(id) => {
                let image = pointers.get(&ty).and_then(|to| images.get(to)).copied();
                let Some(&[_, float, dim, _, ref shape @ ..]) = image else {
                    out.push(opcode, operands);
                    continue;
                };
                let pointer = if let Some(pointer) = declared.get(&ty).copied() {
                    pointer
                } else {
                    let new = out.fresh().ok_or_else(full)?;
                    let pointer = out.fresh().ok_or_else(full)?;
                    out.push(IMAGE, &[&[new, float, dim, 1], shape].concat());
                    // `UniformConstant`, the only class of an image.
                    out.push(op::TYPE_POINTER, &[pointer, 0, new]);
                    declared.insert(ty, pointer);
                    pointer
                };
                if numbers.is_none() {
                    let zero = out.fresh().ok_or_else(full)?;
                    let one = out.fresh().ok_or_else(full)?;
                    out.push(op::CONSTANT, &[float, zero, 0]);
                    out.push(op::CONSTANT, &[float, one, 1.0_f32.to_bits()]);
                    numbers = Some((float, zero, one));
                }
                out.push(opcode, &[&[pointer, id], rest].concat());
            }
            (_, &[ty, id, image, ref rest @ ..])
                if (reads(opcode) || compares(opcode)) && both(image) =>
            {
                // The coordinate, then the reference or the component, then the mask of what follows.
                let before = if compares(opcode) || opcode == GATHER {
                    2
                } else {
                    1
                };
                let (mask, first) = match rest.get(before..) {
                    Some(&[mask, first, ..]) => (mask, get(&ids, first)),
                    _ => (0, Id::default()),
                };
                if compares(opcode) {
                    if mask & 1 != 0 || mask & 2 != 0 && !first.zero || mask & 4 != 0 {
                        return refuse("a comparison outside level 0");
                    }
                    out.push(opcode, operands);
                    continue;
                }
                if opcode == GATHER {
                    if !rest
                        .get(1)
                        .is_some_and(|component| get(&ids, *component).zero)
                    {
                        return refuse("a gathered component other than the first");
                    }
                    out.push(opcode, operands);
                    continue;
                }
                // The level of a fetch is an integer.
                if opcode != 95 && (mask & 1 != 0 || mask & 2 != 0 && !first.whole) {
                    return refuse("a biased level, or one that may lie between two,");
                }
                let Some((float, zero, one)) = numbers else {
                    out.push(opcode, operands);
                    continue;
                };
                let read = out.fresh().ok_or_else(full)?;
                let depth = out.fresh().ok_or_else(full)?;
                out.push(opcode, &[&[ty, read, image], rest].concat());
                out.push(EXTRACT, &[float, depth, read, 0]);
                out.push(CONSTRUCT, &[ty, id, depth, zero, zero, one]);
            }
            _ => out.push(opcode, operands),
        }
    }
    out.finish().map(Some).ok_or_else(full)
}

/// What the native provider's subset refuses by a glance at the words of a module that passed
/// [`structure`]. The leaf's own checks decide; these name the rule before naga fails with a
/// message about something else, or reads the construct as another one.
#[cfg(feature = "native")]
pub(crate) fn native_subset(words: &[u32]) -> Result<(), RhiError> {
    let bound = words.get(3).copied().unwrap_or(0).min(MAX_BOUND);
    let size = usize::try_from(bound).unwrap_or(0);
    let at = |id: u32| usize::try_from(id).ok();
    // The images and samplers among the types, and the constants that are the subgroup scope.
    let mut handles = vec![false; size];
    let mut subgroup = vec![false; size];
    let is = |set: &[bool], id: u32| at(id).and_then(|i| set.get(i)).copied() == Some(true);
    for (opcode, operands) in instructions(words) {
        let refusal = match (opcode, operands) {
            (17, &[value, ..]) => {
                capability(value).map(|rule| (rule, format!("SPIR-V capability {value}")))
            }
            (25..=27, &[id, ..]) => {
                if let Some(slot) = at(id).and_then(|i| handles.get_mut(i)) {
                    *slot = true;
                }
                None
            }
            (28 | 29, &[_, element, ..]) if is(&handles, element) => {
                Some(("descriptor-array", "an array of descriptors".to_owned()))
            }
            (43, &[_, id, 3]) => {
                if let Some(slot) = at(id).and_then(|i| subgroup.get_mut(i)) {
                    *slot = true;
                }
                None
            }
            (48..=52, _) => Some((
                "specialization-constant",
                "specialization constants".to_owned(),
            )),
            (59, &[_, _, 9, ..]) => Some(("push-constants", "push constants".to_owned())),
            (60, _) => Some(("image-atomic", "an atomic operation on a texel".to_owned())),
            // The scopes of a control and of a memory barrier. naga would widen the first to
            // the workgroup, which must not run in control flow that is not uniform there.
            (224, &[execution, memory, ..])
                if is(&subgroup, execution) || is(&subgroup, memory) =>
            {
                Some(("subgroup", "a subgroup barrier".to_owned()))
            }
            (225, &[memory, ..]) if is(&subgroup, memory) => {
                Some(("subgroup", "a subgroup barrier".to_owned()))
            }
            // naga would run on into the code after it.
            (255, _) => Some(("unreachable", "OpUnreachable".to_owned())),
            _ => None,
        };
        if let Some((rule, message)) = refusal {
            return Err(rejected(rule, message));
        }
    }
    Ok(())
}

/// Refuses a branch that leaves a loop from inside a `switch`. naga reads it as a `break` of
/// the `switch`, so the loop would run on. Slang writes such a branch for a `continue`: it
/// wraps the loop's body, with the test that ends the loop, in a `switch` of one case.
///
/// Like naga, this reads the blocks in the order of the file, where a construct's header comes
/// before its blocks.
///
/// This is no question of what a provider supports: naga reads every module that is not in the
/// registry, so Null refuses it as well (DECISIONS.md #101).
pub(crate) fn loop_exits(words: &[u32]) -> Result<(), RhiError> {
    /// What branching to a label means.
    #[derive(Clone, Copy, PartialEq)]
    enum Role {
        /// Going on to a block.
        Block,
        /// The end of a selection, or the next turn of a loop.
        Join,
        /// Leaving a loop or a `switch`.
        Exit,
    }
    let bound = words.get(3).copied().unwrap_or(0).min(MAX_BOUND);
    // A label's role, and the exit of the innermost loop or `switch` around it, or 0.
    let mut labels = vec![(Role::Block, 0u32); usize::try_from(bound).unwrap_or(0)];
    let at = |id: u32| usize::try_from(id).unwrap_or(usize::MAX);
    let (mut scope, mut selection) = (0, 0);
    for (opcode, operands) in instructions(words) {
        let (inner, targets) = match (opcode, operands) {
            (op::LABEL, &[label, ..]) => {
                scope = labels.get(at(label)).map_or(0, |l| l.1);
                continue;
            }
            (op::SELECTION_MERGE, &[merge, ..]) => {
                if let Some(label) = labels.get_mut(at(merge)) {
                    *label = (Role::Join, scope);
                }
                selection = merge;
                continue;
            }
            (op::LOOP_MERGE, &[merge, next, ..]) => {
                for (id, value) in [(merge, (Role::Exit, scope)), (next, (Role::Join, merge))] {
                    if let Some(label) = labels.get_mut(at(id)) {
                        *label = value;
                    }
                }
                scope = merge;
                continue;
            }
            (249, [target, ..]) => (scope, core::slice::from_ref(target)),
            (250, &[_, ref targets @ ..]) => (scope, targets.get(..2).unwrap_or(targets)),
            (251, &[_, ref targets @ ..]) => {
                if let Some(label) = labels.get_mut(at(selection)) {
                    label.0 = Role::Exit;
                }
                (selection, targets)
            }
            _ => continue,
        };
        // The default target of a `switch`, then a literal before each of the others.
        let step = if opcode == 251 { 2 } else { 1 };
        for target in targets.iter().step_by(step) {
            match labels.get_mut(at(*target)) {
                Some((Role::Exit, _)) if *target != inner => {
                    return Err(rejected(
                        "loop-exit",
                        "a loop is left from inside a `switch`, which Slang also writes for a \
                         `continue`; put the rest of the loop's body in an `if` instead",
                    ));
                }
                Some((Role::Block, around)) => *around = inner,
                _ => {}
            }
        }
    }
    Ok(())
}

/// The rule that refuses a capability, if it is outside the subset.
#[cfg(feature = "native")]
const fn capability(value: u32) -> Option<&'static str> {
    Some(match value {
        // Matrix, Shader, SampledCubeArray, ImageQuery, DerivativeControl, DrawParameters.
        0 | 1 | 45 | 50 | 51 | 4427 => return None,
        5 => "linkage",
        // Float16, Float64, Int64, Int64Atomics, Int16, Int8, and 16 and 8 bit storage.
        9..=12 | 22 | 39 | 4433..=4436 | 4448..=4450 => "scalar-width",
        // The GroupNonUniform family, SubgroupDispatch, SubgroupBallot, SubgroupVote.
        58 | 61..=68 | 4423 | 4431 | 5297 => "subgroup",
        // The dynamic, runtime-sized and non-uniform indexing of descriptors.
        28..=31 | 5301..=5312 => "descriptor-array",
        55 | 56 => "formatless-storage-image",
        // Addresses, the variable and the physical pointers.
        4 | 4441 | 4442 | 5347 => "pointer",
        _ => "capability",
    })
}

/// Runs a translator call and turns its panic into an error. The panic hook still runs first,
/// so the default hook prints the panic to stderr; a library must not replace the hook, which
/// is global to the process. With `panic = "abort"` a panic still ends the process.
pub(crate) fn contained<T>(work: impl FnOnce() -> Result<T, RhiError>) -> Result<T, RhiError> {
    // Unwind safety: callers borrow only the immutable source. Everything a panicking call
    // built is dropped with it, and only a returned value leaves the closure.
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|_| {
        Err(rejected(
            "translator-panic",
            "the shader translator panicked on this module",
        ))
    })
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    fn module(bound: u32, body: &[&[u32]]) -> Vec<u32> {
        let mut words = vec![MAGIC, 0x0001_0500, 0, bound, 0];
        for instruction in body {
            words.push(((instruction.len() as u32) << 16) | instruction[0]);
            words.extend(&instruction[1..]);
        }
        words
    }

    fn rule(words: &[u32]) -> &'static str {
        match structure(words) {
            Err(RhiError::ShaderRejected { rule, .. }) => rule,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn header_and_lengths() {
        assert_eq!(structure(&module(1, &[])), Ok(()));
        for n in 0..5 {
            assert_eq!(rule(&module(1, &[])[..n]), "header");
        }
        assert_eq!(rule(&[MAGIC.swap_bytes(), 0x0001_0500, 0, 1, 0]), "header");
        assert_eq!(rule(&[MAGIC, 0x0001_0500, 0, 1, 1]), "header");
        assert_eq!(rule(&module(0, &[])), "id-bound");
        assert_eq!(structure(&module(MAX_BOUND, &[])), Ok(()));
        assert_eq!(rule(&module(MAX_BOUND + 1, &[])), "id-bound");
        let mut zero = module(1, &[]);
        zero.push(0);
        assert_eq!(rule(&zero), "instruction-length");
        let mut long = module(1, &[]);
        long.push(2 << 16);
        assert_eq!(rule(&long), "instruction-length");
    }

    #[test]
    fn sizes_and_counts() {
        let mut large = module(1, &[]);
        large.resize(MAX_WORDS, 1 << 16);
        assert_eq!(structure(&large), Ok(()));
        large.push(1 << 16);
        assert_eq!(rule(&large), "module-size");
        let function: &[u32] = &[54, 1, 2, 0, 3];
        assert_eq!(
            structure(&module(9, &vec![function; MAX_FUNCTIONS])),
            Ok(())
        );
        assert_eq!(
            rule(&module(9, &vec![function; MAX_FUNCTIONS + 1])),
            "functions"
        );
        let entry: &[u32] = &[15, 5, 4, 0];
        assert_eq!(
            structure(&module(9, &vec![entry; MAX_ENTRY_POINTS])),
            Ok(())
        );
        assert_eq!(
            rule(&module(9, &vec![entry; MAX_ENTRY_POINTS + 1])),
            "entry-points"
        );
        let array = |n| module(9, &[&[43, 1, 2, n], &[28, 3, 1, 2]]);
        assert_eq!(structure(&array(MAX_ARRAY)), Ok(()));
        assert_eq!(rule(&array(MAX_ARRAY + 1)), "array-size");
    }

    #[test]
    fn nesting() {
        let types = |n: u32| {
            let list: Vec<[u32; 3]> = (1..=n).map(|i| [30, i, i - 1]).collect();
            module(99, &list.iter().map(|i| &i[..]).collect::<Vec<_>>())
        };
        assert_eq!(structure(&types(u32::from(MAX_TYPE_DEPTH) - 1)), Ok(()));
        assert_eq!(rule(&types(u32::from(MAX_TYPE_DEPTH) + 1)), "type-nesting");
        let nested = |n: usize| {
            let list: Vec<[u32; 3]> = (0..n).map(|i| [246, i as u32 + 1, 0]).collect();
            module(999, &list.iter().map(|i| &i[..]).collect::<Vec<_>>())
        };
        assert_eq!(structure(&nested(MAX_NESTING)), Ok(()));
        assert_eq!(rule(&nested(MAX_NESTING + 1)), "control-flow-nesting");
        // One construct after another is not nesting.
        let mut flat: Vec<&[u32]> = Vec::new();
        for _ in 0..1000 {
            flat.extend([&[247, 7, 0][..], &[248, 7][..]]);
        }
        assert_eq!(structure(&module(9, &flat)), Ok(()));
    }

    #[test]
    fn vectors_have_two_to_four_components() {
        let of = |count| module(9, &[&[21, 1, 32, 1], &[23, 2, 1, count]]);
        for count in 2..=4 {
            assert_eq!(structure(&of(count)), Ok(()));
        }
        for count in [0, 1, 5, u32::MAX - 1, u32::MAX] {
            assert_eq!(rule(&of(count)), "vector-size", "{count}");
        }
        // One without its count, which naga would read from the next instruction.
        assert_eq!(rule(&module(9, &[&[23, 2, 1]])), "vector-size");
        // A fetch that would list 2^32 components to add its offset to.
        let fetch: &[&[u32]] = &[
            &[21, 1, 32, 1],
            &[23, 2, 1, u32::MAX],
            &[23, 3, 1, u32::MAX - 1],
            &[44, 2, 4, 9],
            &[44, 3, 5, 9],
            &[95, 6, 7, 8, 4, 8, 5],
        ];
        let words = module(20, fetch);
        let result = crate::shader::parse(crate::ShaderSource::SpirV(&words), false);
        assert!(matches!(
            result.err(),
            Some(RhiError::ShaderRejected {
                rule: "vector-size",
                ..
            })
        ));
    }

    /// A compute shader of `depth` selections, each in the first branch of the one around it.
    fn selections(depth: u32, merge: bool, merge_first: bool) -> Vec<u32> {
        let (void, function, bool, yes, main) = (1, 2, 3, 4, 5);
        let mut body: Vec<Vec<u32>> = vec![
            vec![17, 1],
            vec![14, 0, 1],
            vec![15, 5, main, u32::from_le_bytes(*b"main"), 0],
            vec![16, main, 17, 1, 1, 1],
            vec![19, void],
            vec![33, function, void],
            vec![20, bool],
            vec![41, bool, yes],
            vec![54, void, main, 0, function],
            vec![248, 6],
        ];
        let mut ends = Vec::new();
        for n in 0..depth {
            let (inner, end) = (7 + 2 * n, 8 + 2 * n);
            if merge {
                body.push(vec![247, end, 0]);
            }
            body.push(vec![250, yes, inner, end]);
            let end = [vec![248, end], vec![253]];
            if merge_first {
                body.extend(end);
            } else {
                ends.push(end);
            }
            body.push(vec![248, inner]);
        }
        body.push(vec![253]);
        body.extend(ends.into_iter().rev().flatten());
        body.push(vec![56]);
        let body: Vec<&[u32]> = body.iter().map(Vec::as_slice).collect();
        module(7 + 2 * depth, &body)
    }

    /// Reads and, as the native provider would, admits a module on the stack of a small thread.
    fn read_on_a_small_stack(words: Vec<u32>) -> Result<(), RhiError> {
        let read = move || {
            let parsed = crate::shader::parse(crate::ShaderSource::SpirV(&words), false)?;
            #[cfg(feature = "native")]
            pragma_rhi_vk::AdmittedModule::new(parsed.module.as_ref().unwrap()).unwrap();
            drop(parsed);
            Ok(())
        };
        let thread = std::thread::Builder::new().stack_size(1 << 20);
        thread.spawn(read).unwrap().join().unwrap()
    }

    #[test]
    fn nesting_is_counted_where_the_translator_nests() {
        let most = u32::try_from(MAX_NESTING).unwrap();
        for (merge, first) in [(true, false), (true, true), (false, true), (false, false)] {
            let at = |depth| read_on_a_small_stack(selections(depth, merge, first));
            assert_eq!(at(most), Ok(()), "{merge} {first}");
            for depth in [most + 1, 20_000] {
                assert!(
                    matches!(
                        at(depth),
                        Err(RhiError::ShaderRejected {
                            rule: "control-flow-nesting",
                            ..
                        })
                    ),
                    "{merge} {first} {depth}"
                );
            }
        }
    }

    #[test]
    fn draw_parameters_are_found_among_the_capabilities() {
        let with = module(9, &[&[17, 1], &[17, 4427], &[17, 50], &[14, 0, 1]]);
        let without = module(9, &[&[17, 1], &[17, 50], &[14, 0, 1]]);
        assert_eq!(without_draw_parameters(&with), Some(without.clone()));
        assert_eq!(without_draw_parameters(&without), None);
        assert_eq!(without_draw_parameters(&module(1, &[])), None);
    }

    #[test]
    fn textures_read_and_compared_become_depth_textures() {
        // float, int, an image of depth "unknown", its pointer, two variables, constants 0, 0.5.
        let types: &[&[u32]] = &[
            &[22, 1, 32],
            &[21, 2, 32, 1],
            &[25, 3, 1, 1, 2, 0, 0, 1, 0],
            &[32, 4, 0, 3],
            &[59, 4, 5, 0],
            &[59, 4, 6, 0],
            &[43, 1, 7, 0],
            &[43, 1, 8, 0x3f00_0000],
            &[43, 2, 9, 0],
        ];
        let load = |variable| [61u32, 3, variable + 5, variable];
        let (map, other) = (load(5), load(6));
        let compare: &[u32] = &[90, 1, 20, 10, 30, 31, 2, 7];
        let with =
            |more: &[&[u32]]| depth_reads(&module(40, &[types, &[&map, &other], more].concat()));
        // Only compared with, only read, or each another texture: nothing to do.
        assert_eq!(with(&[compare]), Ok(None));
        assert_eq!(with(&[&[95, 12, 21, 10, 30]]), Ok(None));
        assert_eq!(with(&[compare, &[95, 12, 21, 11, 30]]), Ok(None));
        assert_eq!(depth_reads(&[]), Ok(None));

        // Images that come from no variable, one compared with and one read with a bias.
        let unknown: &[u32] = &[90, 1, 22, 35, 30, 31, 2, 7];
        assert_eq!(with(&[unknown, &[87, 12, 21, 36, 30, 1, 7]]), Ok(None));

        // The other variable keeps its type, and both stay where they were.
        let words = with(&[compare, &[95, 12, 21, 10, 30]]).unwrap().unwrap();
        let expected = module(
            46,
            &[
                &types[..4],
                &[
                    &[25, 40, 1, 1, 1, 0, 0, 1, 0],
                    &[32, 41, 0, 40],
                    &[43, 1, 42, 0],
                    &[43, 1, 43, 0x3f80_0000],
                    &[59, 41, 5, 0],
                ],
                &types[5..],
                &[
                    &map,
                    &other,
                    compare,
                    &[95, 12, 44, 10, 30],
                    &[81, 1, 45, 44, 0],
                    &[80, 12, 21, 45, 42, 42, 43],
                ],
            ]
            .concat(),
        );
        assert_eq!(words, expected);

        let says = |more: &[u32]| match with(&[compare, more]) {
            Ok(found) => found.is_some(),
            Err(RhiError::ShaderRejected { rule, .. }) => {
                assert_eq!(rule, "depth-texture");
                false
            }
            Err(other) => panic!("{other}"),
        };
        // A level that is whole, one between two, one nobody knows, and a bias.
        assert!(says(&[88, 12, 21, 10, 30, 2, 7]));
        assert!(!says(&[88, 12, 21, 10, 30, 2, 8]));
        assert!(!says(&[88, 12, 21, 10, 30, 2, 39]));
        assert!(!says(&[87, 12, 21, 10, 30, 1, 7]));
        // Gathering the depth, and what is not there; comparing in level 0 and in another.
        assert!(says(&[96, 12, 21, 10, 30, 9]));
        assert!(!says(&[96, 12, 21, 10, 30, 39]));
        assert!(!says(&[96, 12, 21, 10, 30]));
        assert!(says(&[95, 12, 21, 10, 30]));
        let far: &[u32] = &[90, 1, 22, 10, 30, 31, 2, 8];
        assert!(with(&[far, &[95, 12, 21, 10, 30]]).is_err());
    }

    #[test]
    fn many_types_take_no_time() {
        let mut list: Vec<Vec<u32>> = vec![vec![21, 1, 32, 1], vec![22, 2, 32]];
        for id in 3..20_000 {
            list.push(vec![23, id, 1, 3]);
            list.push(vec![22, id + 20_000, 32]);
        }
        list.push(vec![95, 2, 50_000, 50_001, 50_002]);
        list.push(vec![90, 2, 50_003, 50_001, 50_002, 50_004]);
        let list: Vec<&[u32]> = list.iter().map(Vec::as_slice).collect();
        let words = module(60_000, &list);
        let start = std::time::Instant::now();
        assert!(texel_loads(&words).unwrap().is_some());
        assert_eq!(depth_reads(&words), Ok(None));
        assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
    }

    #[test]
    fn loads_keep_their_offset() {
        // int, vectors of 3 and 2, uint and its vector of 2; an offset of each.
        let types: &[&[u32]] = &[
            &[21, 1, 32, 1],
            &[23, 2, 1, 3],
            &[23, 3, 1, 2],
            &[21, 4, 32, 0],
            &[23, 5, 4, 2],
        ];
        let values: &[&[u32]] = &[&[44, 3, 10, 8, 9], &[44, 5, 11, 8, 9]];
        let with = |more: &[&[u32]]| texel_loads(&module(30, &[types, values, more].concat()));
        let (flat, deep): (&[u32], &[u32]) = (&[80, 3, 12, 8, 9], &[80, 2, 13, 8, 9, 7]);
        let plain: &[u32] = &[95, 6, 20, 14, 12, 2, 7];
        assert_eq!(with(&[flat, plain]), Ok(None));
        assert_eq!(texel_loads(&[]), Ok(None));

        let result =
            |bound, more: &[&[u32]]| Ok(Some(module(bound, &[types, values, more].concat())));
        assert_eq!(
            with(&[flat, &[95, 6, 20, 14, 12, 10, 7, 10]]),
            result(
                31,
                &[
                    flat,
                    &[128, 3, 30, 12, 10],
                    plain[..4]
                        .iter()
                        .chain(&[30, 2, 7])
                        .copied()
                        .collect::<Vec<_>>()
                        .as_slice()
                ]
            )
        );
        // The layer stays.
        assert_eq!(
            with(&[deep, &[95, 6, 20, 14, 13, 8, 10]]),
            result(
                34,
                &[
                    deep,
                    &[79, 3, 31, 13, 13, 0, 1],
                    &[128, 3, 30, 31, 10],
                    &[81, 1, 32, 13, 2],
                    &[80, 2, 33, 30, 32],
                    &[95, 6, 20, 14, 33, 0],
                ]
            )
        );
        // An offset of another kind, or of no known type.
        for fetch in [
            [95, 6, 20, 14, 12, 8, 11].as_slice(),
            &[95, 6, 20, 14, 12, 8, 29],
        ] {
            assert!(matches!(
                with(&[flat, fetch]),
                Err(RhiError::ShaderRejected {
                    rule: "texel-offset",
                    ..
                })
            ));
        }
        // A pair of integers that naga misses, once.
        let one: &[&[u32]] = &[types[0], types[1], &[95, 6, 20, 14, 13]];
        let two: &[&[u32]] = &[types[0], types[1], &[23, 30, 1, 2], &[95, 6, 20, 14, 13]];
        assert_eq!(texel_loads(&module(30, one)), Ok(Some(module(31, two))));
        assert_eq!(texel_loads(&module(30, &one[..2])), Ok(None));
    }

    #[test]
    fn comparisons_naga_reads_as_another_are_put_together() {
        // What naga reads right costs nothing.
        for opcode in [180, 183, 184, 186, 188, 190] {
            let words = module(9, &[&[opcode, 1, 2, 3, 4]]);
            assert_eq!(ordered_comparisons(&words), None);
        }
        assert_eq!(ordered_comparisons(&[]), None);
        for (unordered, opposite) in [(185, 190), (187, 188), (189, 186), (191, 184)] {
            assert_eq!(
                ordered_comparisons(&module(9, &[&[unordered, 1, 2, 3, 4], &[253]])),
                Some(module(
                    10,
                    &[&[opposite, 1, 9, 3, 4], &[168, 1, 2, 9], &[253]]
                ))
            );
        }
        assert_eq!(
            ordered_comparisons(&module(9, &[&[182, 1, 2, 3, 4], &[181, 1, 5, 3, 4]])),
            Some(module(
                13,
                &[
                    &[184, 1, 9, 3, 4],
                    &[186, 1, 10, 3, 4],
                    &[165, 1, 2, 9, 10],
                    &[184, 1, 11, 3, 4],
                    &[186, 1, 12, 3, 4],
                    &[164, 1, 5, 11, 12],
                ]
            ))
        );
    }

    #[cfg(feature = "native")]
    #[test]
    fn the_native_subset_names_its_rule() {
        let rule = |body: &[&[u32]]| match native_subset(&module(9, body)) {
            Err(RhiError::ShaderRejected { rule, .. }) => rule,
            _ => "accepted",
        };
        assert_eq!(rule(&[&[17, 1], &[17, 4427]]), "accepted");
        // SampledCubeArray.
        assert_eq!(rule(&[&[17, 1], &[17, 45]]), "accepted");
        // Geometry, ImageCubeArray, Sampled1D, Image1D, SampleRateShading and one nobody assigned.
        for value in [2, 34, 43, 44, 35, u32::MAX] {
            assert_eq!(rule(&[&[17, value]]), "capability", "{value}");
        }
        for (rules, values) in [
            ("linkage", &[5][..]),
            ("scalar-width", &[9, 10, 11, 12, 22, 39, 4433, 4448]),
            ("subgroup", &[61, 63, 68, 4423, 4431]),
            ("descriptor-array", &[28, 31, 5301, 5302, 5307]),
            ("formatless-storage-image", &[55, 56]),
            ("pointer", &[4, 4441, 4442, 5347]),
        ] {
            for value in values {
                assert_eq!(rule(&[&[17, *value]]), rules, "{value}");
            }
        }
        // An array of images, samplers or sampled images, and one of numbers.
        for handle in 25..=27 {
            assert_eq!(rule(&[&[handle, 1], &[28, 2, 1, 3]]), "descriptor-array");
            assert_eq!(rule(&[&[handle, 1], &[29, 2, 1]]), "descriptor-array");
        }
        assert_eq!(rule(&[&[21, 1, 32, 0], &[28, 2, 1, 3]]), "accepted");
        let (subgroup, workgroup): (&[u32], &[u32]) = (&[43, 1, 2, 3], &[43, 1, 4, 2]);
        assert_eq!(rule(&[subgroup, workgroup, &[224, 2, 4, 4]]), "subgroup");
        assert_eq!(rule(&[subgroup, workgroup, &[224, 4, 2, 4]]), "subgroup");
        assert_eq!(rule(&[subgroup, workgroup, &[225, 2, 4]]), "subgroup");
        assert_eq!(rule(&[subgroup, workgroup, &[224, 4, 4, 4]]), "accepted");
        assert_eq!(rule(&[&[60, 1, 2, 3, 4, 5]]), "image-atomic");
        assert_eq!(rule(&[&[255]]), "unreachable");
        assert_eq!(rule(&[&[48, 1, 2]]), "specialization-constant");
        assert_eq!(rule(&[&[50, 1, 2, 3]]), "specialization-constant");
        assert_eq!(rule(&[&[52, 1, 2, 128, 3]]), "specialization-constant");
        assert_eq!(rule(&[&[59, 1, 2, 9]]), "push-constants");
    }

    #[test]
    fn a_loop_is_left_only_from_its_own_body() {
        let rule = |body: &[&[u32]]| match loop_exits(&module(20, body)) {
            Err(RhiError::ShaderRejected { rule, .. }) => rule,
            _ => "accepted",
        };
        // A loop 2 with exit 9 and next turn 8, around a `switch` 3 with exit 7 and case 4.
        let around = |case: &[&[u32]]| {
            let mut body: Vec<&[u32]> = vec![
                &[248, 1],
                &[249, 2],
                &[248, 2],
                &[246, 9, 8, 0],
                &[249, 3],
                &[248, 3],
                &[247, 7, 0],
                &[251, 15, 7, 0, 4],
                &[248, 4],
            ];
            body.extend(case);
            body.extend([
                &[248, 7][..],
                // The body leaves the loop itself, through an `if`.
                &[247, 10, 0],
                &[250, 15, 10, 9],
                &[248, 10],
                &[249, 8],
                &[248, 8],
                &[250, 15, 9, 2],
                &[248, 9],
                &[253],
            ]);
            rule(&body)
        };
        assert_eq!(around(&[&[249, 7]]), "accepted");
        assert_eq!(around(&[&[249, 8]]), "accepted");
        assert_eq!(around(&[&[249, 9]]), "loop-exit");
        assert_eq!(around(&[&[250, 15, 7, 9]]), "loop-exit");
        // Through a block of the case, and through an `if` in it.
        assert_eq!(around(&[&[249, 5], &[248, 5], &[249, 9]]), "loop-exit");
        let branch: &[&[u32]] = &[&[247, 6, 0], &[250, 15, 5, 6], &[248, 5]];
        let end: &[&[u32]] = &[&[248, 6], &[249, 7]];
        assert_eq!(around(&[branch, &[&[249, 9]], end].concat()), "loop-exit");
        assert_eq!(around(&[branch, &[&[249, 7]], end].concat()), "accepted");
        // A loop inside the case has its own exit.
        let nested: &[&[u32]] = &[&[249, 11], &[248, 11], &[246, 13, 12, 0]];
        let end: &[&[u32]] = &[&[248, 12], &[249, 11], &[248, 13], &[249, 7]];
        let inner = |t| around(&[nested, &[&[250, 15, 12, t]], end].concat());
        assert_eq!(inner(13), "accepted");
        assert_eq!(inner(7), "loop-exit");
        // A `switch` whose case is the exit of the loop around it.
        let cases: &[&[u32]] = &[&[247, 6, 0], &[251, 15, 6, 0, 9], &[248, 6], &[249, 7]];
        assert_eq!(around(cases), "loop-exit");
    }

    #[test]
    fn a_panic_becomes_an_error() {
        let result: Result<(), _> = contained(|| panic!("expected by this test"));
        assert!(matches!(
            result,
            Err(RhiError::ShaderRejected {
                rule: "translator-panic",
                ..
            })
        ));
    }
}
