//! Checks over the words of a SPIR-V module before naga reads them (DECISIONS.md #64).
//!
//! naga's SPIR-V front end panics on some malformed modules. This screen bounds the size and
//! the structure of what naga sees, on every provider, before anything is allocated for it.
//! [`contained`] turns a panic that still happens into an error. Neither is what makes the
//! native provider sound: that is the leaf's admission, which never trusts these words.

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
    pub(super) const TYPE_FORWARD_POINTER: u16 = 39;
    pub(super) const TYPE_ARRAY: u16 = 28;
    pub(super) const TYPE_STRUCT: u16 = 30;
    pub(super) const TYPE_POINTER: u16 = 32;
    pub(super) const TYPE_FUNCTION: u16 = 33;
    pub(super) const CONSTANT: u16 = 43;
    pub(super) const FUNCTION: u16 = 54;
    pub(super) const FUNCTION_END: u16 = 56;
    pub(super) const LOOP_MERGE: u16 = 246;
    pub(super) const SELECTION_MERGE: u16 = 247;
    pub(super) const LABEL: u16 = 248;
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
    let mut merges: Vec<u32> = Vec::new();
    for (opcode, operands) in instructions(words) {
        match (opcode, operands) {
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
                merges.clear();
            }
            (op::FUNCTION_END, _) => merges.clear(),
            (op::LOOP_MERGE | op::SELECTION_MERGE, &[merge, ..]) => {
                merges.push(merge);
                if merges.len() > MAX_NESTING {
                    return Err(rejected(
                        "control-flow-nesting",
                        format!("control flow nested deeper than {MAX_NESTING}"),
                    ));
                }
            }
            (op::LABEL, &[label, ..]) => {
                // The merge block ends its construct and everything still open inside it.
                if let Some(open) = merges.iter().rposition(|m| *m == label) {
                    merges.truncate(open);
                }
            }
            _ => {}
        }
    }
    Ok(())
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
    let mut out = words.get(..5)?.to_vec();
    out.reserve(words.len());
    let mut bound = *words.get(3)?;
    let mut fresh = || {
        let id = bound;
        bound = bound.checked_add(1)?;
        Some(id)
    };
    let mut push = |opcode: u16, operands: &[u32]| {
        // Below 2^16 words, as the instruction was that it came from.
        let length = u32::try_from(operands.len()).unwrap_or(0).saturating_add(1);
        out.push((length << 16) | u32::from(opcode));
        out.extend_from_slice(operands);
    };
    for (opcode, operands) in instructions(words) {
        let &[ty, id, a, b] = operands else {
            push(opcode, operands);
            continue;
        };
        if let Some(opposite) = opposite(opcode) {
            let ordered = fresh()?;
            push(opposite, &[ty, ordered, a, b]);
            push(LOGICAL_NOT, &[ty, id, ordered]);
        } else if matches!(opcode, UNORDERED_EQUAL | ORDERED_NOT_EQUAL) {
            let (less, greater) = (fresh()?, fresh()?);
            push(LESS, &[ty, less, a, b]);
            push(GREATER, &[ty, greater, a, b]);
            // Never both. naga takes no `OpLogicalOr` of vectors.
            let both = if opcode == ORDERED_NOT_EQUAL {
                LOGICAL_NOT_EQUAL
            } else {
                LOGICAL_EQUAL
            };
            push(both, &[ty, id, less, greater]);
        } else {
            push(opcode, operands);
        }
    }
    *out.get_mut(3)? = bound;
    Some(out)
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
            let list: Vec<[u32; 3]> = (0..n).map(|i| [247, i as u32 + 1, 0]).collect();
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
    fn draw_parameters_are_found_among_the_capabilities() {
        let with = module(9, &[&[17, 1], &[17, 4427], &[17, 50], &[14, 0, 1]]);
        let without = module(9, &[&[17, 1], &[17, 50], &[14, 0, 1]]);
        assert_eq!(without_draw_parameters(&with), Some(without.clone()));
        assert_eq!(without_draw_parameters(&without), None);
        assert_eq!(without_draw_parameters(&module(1, &[])), None);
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
