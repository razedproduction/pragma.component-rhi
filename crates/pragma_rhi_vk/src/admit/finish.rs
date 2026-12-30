//! Corrections and a last check of the words naga wrote.
//!
//! Only what naga's module cannot express is done here (naga 30.0.1; `naga` is pinned exactly
//! because of this file, and `naga_still_needs_the_corrections` fails when it changes):
//!
//! - naga writes the `BaseInstance` and `BaseVertex` built-ins without their capability;
//! - naga gives every array and structure an explicit layout, which Vulkan forbids in
//!   workgroup memory (VUID-StandaloneSpirv-None-10684).

use super::{Rejection, refuse};

mod op {
    pub(super) const EXTENSION: u16 = 10;
    pub(super) const CAPABILITY: u16 = 17;
    pub(super) const TYPE_VECTOR: u16 = 23;
    pub(super) const TYPE_MATRIX: u16 = 24;
    pub(super) const TYPE_ARRAY: u16 = 28;
    pub(super) const TYPE_STRUCT: u16 = 30;
    pub(super) const TYPE_POINTER: u16 = 32;
    pub(super) const VARIABLE: u16 = 59;
    pub(super) const DECORATE: u16 = 71;
    pub(super) const MEMBER_DECORATE: u16 = 72;
    pub(super) const LABEL: u16 = 248;
    pub(super) const BRANCH: u16 = 249;
    pub(super) const BRANCH_CONDITIONAL: u16 = 250;
    pub(super) const SWITCH: u16 = 251;
    pub(super) const UNREACHABLE: u16 = 255;
}

mod capability {
    pub(super) const MATRIX: u32 = 0;
    pub(super) const SHADER: u32 = 1;
    pub(super) const SAMPLED_CUBE_ARRAY: u32 = 45;
    pub(super) const IMAGE_QUERY: u32 = 50;
    pub(super) const DERIVATIVE_CONTROL: u32 = 51;
    pub(super) const DRAW_PARAMETERS: u32 = 4427;
}

mod decoration {
    pub(super) const ROW_MAJOR: u32 = 4;
    pub(super) const COL_MAJOR: u32 = 5;
    pub(super) const ARRAY_STRIDE: u32 = 6;
    pub(super) const MATRIX_STRIDE: u32 = 7;
    pub(super) const BUILTIN: u32 = 11;
    pub(super) const OFFSET: u32 = 35;
}

const BASE_VERTEX: u32 = 4424;
const BASE_INSTANCE: u32 = 4425;
const WORKGROUP: u32 = 4;
/// Uniform, push constant and storage buffer variables: the ones with an explicit layout.
const LAID_OUT: [u32; 3] = [2, 9, 12];

pub(super) struct Emitted {
    pub(super) words: Vec<u32>,
    pub(super) draw_parameters: bool,
    pub(super) cube_arrays: bool,
}

/// Opcode, operands and the whole instruction, as naga framed them.
pub(super) fn instructions(words: &[u32]) -> impl Iterator<Item = (u16, &[u32], &[u32])> {
    let mut rest = words.get(5..).unwrap_or(&[]);
    core::iter::from_fn(move || {
        let first = *rest.first()?;
        let length = usize::try_from(first >> 16).ok().filter(|n| *n > 0)?;
        let (instruction, tail) = rest.split_at_checked(length)?;
        rest = tail;
        Some((
            u16::try_from(first & 0xffff).ok()?,
            instruction.get(1..)?,
            instruction,
        ))
    })
}

pub(super) fn finish(words: &[u32]) -> Result<Emitted, Rejection> {
    let (Some(header), Some(bound)) = (words.get(..5), words.get(3)) else {
        return refuse("translation", "no header");
    };
    let bound = usize::try_from(*bound).unwrap_or(usize::MAX);
    // naga numbers ids densely, so the bound cannot exceed the words that define them.
    if bound > words.len() {
        return refuse("translation", "an id bound beyond the module");
    }
    let covered = instructions(words).fold(5usize, |n, i| n.saturating_add(i.2.len()));
    if covered != words.len() {
        return refuse("translation", "instructions do not fill the module");
    }
    let mut draw_parameters = false;
    let mut cube_arrays = false;
    let mut types: Vec<&[u32]> = vec![&[]; bound];
    let mut workgroup = vec![false; bound];
    let mut laid_out = vec![false; bound];
    let mut unreachable = Vec::new();
    let mut targets = vec![false; bound];
    let mut label = 0;
    let index = |id: u32| usize::try_from(id).unwrap_or(usize::MAX);
    let mut target = |id: &u32| {
        if let Some(slot) = targets.get_mut(index(*id)) {
            *slot = true;
        }
    };
    for (opcode, operands, _) in instructions(words) {
        match (opcode, operands) {
            (op::CAPABILITY, &[value]) => match value {
                capability::MATRIX
                | capability::SHADER
                | capability::IMAGE_QUERY
                | capability::DERIVATIVE_CONTROL => {}
                capability::SAMPLED_CUBE_ARRAY => cube_arrays = true,
                other => return refuse("capability", format!("SPIR-V capability {other}")),
            },
            (op::EXTENSION, _) => return refuse("extension", "a SPIR-V extension"),
            (op::DECORATE, &[_, decoration::BUILTIN, BASE_VERTEX | BASE_INSTANCE])
            | (op::MEMBER_DECORATE, &[_, _, decoration::BUILTIN, BASE_VERTEX | BASE_INSTANCE]) => {
                draw_parameters = true;
            }
            (
                op::TYPE_VECTOR..=op::TYPE_MATRIX
                | op::TYPE_ARRAY..=op::TYPE_STRUCT
                | op::TYPE_POINTER,
                &[id, ref parts @ ..],
            ) => {
                // The operands that are types: every member, or the one element or pointee.
                let parts = match opcode {
                    op::TYPE_STRUCT => parts,
                    op::TYPE_POINTER => parts.get(1..).unwrap_or(&[]),
                    _ => parts.get(..1).unwrap_or(&[]),
                };
                if let Some(slot) = types.get_mut(index(id)) {
                    *slot = parts;
                }
            }
            (op::VARIABLE, &[pointer, _, class, ..]) => {
                if class == WORKGROUP {
                    mark(&types, pointer, &mut workgroup);
                } else if LAID_OUT.contains(&class) {
                    mark(&types, pointer, &mut laid_out);
                }
            }
            (op::LABEL, &[id]) => label = id,
            (op::BRANCH, &[to]) => target(&to),
            (op::BRANCH_CONDITIONAL, &[_, yes, no, ..]) => {
                target(&yes);
                target(&no);
            }
            (op::SWITCH, &[_, default, ref cases @ ..]) => {
                target(&default);
                cases.iter().skip(1).step_by(2).for_each(&mut target);
            }
            (op::UNREACHABLE, _) => unreachable.push(label),
            _ => {}
        }
    }
    // naga ends the block after a selection whose arms all return this way. Executing it is
    // undefined behaviour, so no branch may lead to such a block.
    if unreachable
        .iter()
        .any(|id| targets.get(index(*id)).copied().unwrap_or(true))
    {
        return refuse("unreachable", "a branch leads to an unreachable block");
    }
    let is = |set: &[bool], id: u32| set.get(index(id)).copied().unwrap_or(false);
    let mut out = Vec::with_capacity(words.len().saturating_add(2));
    out.extend_from_slice(header);
    if draw_parameters {
        out.extend([
            (2 << 16) | u32::from(op::CAPABILITY),
            capability::DRAW_PARAMETERS,
        ]);
    }
    for (opcode, operands, whole) in instructions(words) {
        let layout = match (opcode, operands) {
            (op::DECORATE, &[id, decoration::ARRAY_STRIDE, ..]) => Some(id),
            (
                op::MEMBER_DECORATE,
                &[
                    id,
                    _,
                    decoration::OFFSET
                    | decoration::MATRIX_STRIDE
                    | decoration::ROW_MAJOR
                    | decoration::COL_MAJOR,
                    ..,
                ],
            ) => Some(id),
            _ => None,
        };
        if let Some(id) = layout.filter(|id| is(&workgroup, *id)) {
            if is(&laid_out, id) {
                return refuse(
                    "workgroup-layout",
                    "a structure, a nested array or an array that is copied whole is used both \
                     in a buffer and in workgroup memory; declare one for each, and copy an \
                     array by its elements",
                );
            }
            continue;
        }
        out.extend_from_slice(whole);
    }
    Ok(Emitted {
        words: out,
        draw_parameters,
        cube_arrays,
    })
}

/// Marks a type and everything it is made of. A type refers to earlier ones only, and a marked
/// one is not visited again.
fn mark(types: &[&[u32]], root: u32, marks: &mut [bool]) {
    let mut pending = vec![root];
    while let Some(id) = pending.pop() {
        let Ok(at) = usize::try_from(id) else {
            continue;
        };
        match marks.get_mut(at) {
            Some(seen) if !*seen => *seen = true,
            _ => continue,
        }
        pending.extend(types.get(at).copied().unwrap_or(&[]));
    }
}
