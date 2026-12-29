//! Single differences between the SPIR-V of Slang and ours, to find what changes a picture or a time
//! (`docs/speed.md`, "Pictures"). Only in a build with `--cfg pragma_speed`.

use std::collections::{HashMap, HashSet};

use crate::registry::ModuleStage;
use crate::speed;

const EXT_INST: u32 = 12;
const TYPE_MATRIX: u32 = 24;
const TYPE_POINTER: u32 = 32;
const LOAD: u32 = 61;
const MEMBER_DECORATE: u32 = 72;
const COPY_OBJECT: u32 = 83;
const TRANSPOSE: u32 = 84;
const VECTOR_TIMES_MATRIX: u32 = 144;
const MATRIX_TIMES_VECTOR: u32 = 145;
const ROW_MAJOR: u32 = 4;
const COL_MAJOR: u32 = 5;
/// Uniform and storage buffers.
const BUFFERS: [u32; 2] = [2, 12];

/// GLSL.std.450: the plain ones leave the result for a NaN open, the others take the number.
const PLAIN_TO_NUMBER: [(u32, u32); 3] = [(37, 79), (40, 80), (43, 81)];
const ROUND: u32 = 1;
const ROUND_EVEN: u32 = 2;

/// Our words, one step closer to Slang's.
pub(super) fn ours(words: &mut [u32]) {
    if speed::on("n-minmax") {
        rename(words, &PLAIN_TO_NUMBER);
    }
    if speed::on("plain-round") {
        rename(words, &[(ROUND_EVEN, ROUND)]);
    }
    if speed::on("rows-kept") {
        keep_rows(words);
    }
    if speed::on("times-columns") {
        times_columns(words);
    }
}

/// Whether an entry point of `stage` is taken from Slang's words, alone in its module.
pub(super) fn wants_raw(stage: ModuleStage) -> bool {
    speed::on("raw-split")
        || speed::on(match stage {
            ModuleStage::Vertex => "raw-vertex",
            ModuleStage::Fragment => "raw-fragment",
            ModuleStage::Compute => "raw-compute",
        })
}

/// Slang's words, with one entry point, and one step closer to ours.
pub(super) fn raw(words: &[u32], stage: ModuleStage, name: &std::ffi::CStr) -> Vec<u32> {
    let mut words = alone(words, stage, name);
    // Slang writes SPIR-V 1.5, naga 1.4; what 1.5 adds is optional.
    if speed::on("raw-version")
        && let Some(version) = words.get_mut(1)
    {
        *version = 0x0001_0400;
    }
    if speed::on("raw-f-minmax") {
        rename(
            &mut words,
            &PLAIN_TO_NUMBER.map(|(plain, number)| (number, plain)),
        );
    }
    if speed::on("raw-round-even") {
        rename(&mut words, &[(ROUND, ROUND_EVEN)]);
    }
    words
}

/// Calls `f` with the opcode and the operands of each instruction.
fn each(words: &mut [u32], mut f: impl FnMut(&mut u32, &mut [u32])) {
    let mut rest = words.get_mut(5..).unwrap_or_default();
    while let Some(first) = rest.first() {
        let length = (first >> 16).max(1) as usize;
        let Some((whole, tail)) = rest.split_at_mut_checked(length) else {
            return;
        };
        rest = tail;
        let Some((head, operands)) = whole.split_first_mut() else {
            return;
        };
        let mut opcode = *head & 0xffff;
        f(&mut opcode, operands);
        *head = (*head & 0xffff_0000) | opcode;
    }
}

/// Other extended instructions with the same operands.
fn rename(words: &mut [u32], names: &[(u32, u32)]) {
    each(words, |opcode, operands| {
        if let (EXT_INST, [_, _, _, name, ..]) = (*opcode, operands)
            && let Some((_, new)) = names.iter().find(|(old, _)| old == name)
        {
            *name = *new;
        }
    });
}

/// Matrices in buffers stay in rows, as Slang declares them. naga declares columns, which is the
/// transposed matrix, and transposes each after its load. For square ones that is one bit of
/// the declaration. A module in which it is more is left as it is.
fn keep_rows(words: &mut [u32]) {
    let mut matrices = HashSet::new();
    let mut pointers = HashMap::new();
    let mut types = HashMap::new();
    let mut loads = HashSet::new();
    let mut transposed = HashSet::new();
    let mut whole = true;
    each(words, |opcode, operands| match (*opcode, &*operands) {
        (TYPE_MATRIX, [id, ..]) => {
            matrices.insert(*id);
        }
        (TYPE_POINTER, [id, class, _]) => {
            pointers.insert(*id, *class);
        }
        (LOAD, [ty, id, pointer, ..]) if matrices.contains(ty) => {
            let class = types.get(pointer).and_then(|p| pointers.get(p));
            if class.is_some_and(|c| BUFFERS.contains(c)) {
                loads.insert(*id);
            }
            types.insert(*id, *ty);
        }
        (TRANSPOSE, [ty, _, from]) if loads.contains(from) => {
            // Only of a square matrix is the type the same.
            whole &= types.get(from) == Some(ty);
            transposed.insert(*from);
        }
        // Access chains and variables: what a load reads from.
        (59 | 65 | 66, [ty, id, ..]) => {
            types.insert(*id, *ty);
        }
        _ => {}
    });
    if !whole || loads != transposed {
        eprintln!("rows-kept: a module left as it is");
        return;
    }
    each(words, |opcode, operands| match (*opcode, operands) {
        (TRANSPOSE, [_, _, from]) if loads.contains(from) => *opcode = COPY_OBJECT,
        (MEMBER_DECORATE, [_, _, major @ COL_MAJOR]) => *major = ROW_MAJOR,
        _ => {}
    });
}

/// `v * transpose(m)` as `m * v`, and `transpose(m) * v` as `v * m`: the same sums, which a driver
/// may add up in another order.
fn times_columns(words: &mut [u32]) {
    let mut from = HashMap::new();
    each(words, |opcode, operands| match (*opcode, operands) {
        (TRANSPOSE, [_, id, matrix]) => {
            from.insert(*id, *matrix);
        }
        (VECTOR_TIMES_MATRIX, [_, _, vector, matrix]) => {
            if let Some(columns) = from.get(matrix) {
                (*vector, *matrix) = (*columns, *vector);
                *opcode = MATRIX_TIMES_VECTOR;
            }
        }
        (MATRIX_TIMES_VECTOR, [_, _, matrix, vector]) => {
            if let Some(columns) = from.get(matrix) {
                (*matrix, *vector) = (*vector, *columns);
                *opcode = VECTOR_TIMES_MATRIX;
            }
        }
        _ => {}
    });
}

/// A module with one of its entry points: the declarations of the others left out, and nothing
/// else touched. Their functions stay, called by nobody.
fn alone(words: &[u32], stage: ModuleStage, name: &std::ffi::CStr) -> Vec<u32> {
    let model = match stage {
        ModuleStage::Vertex => 0,
        ModuleStage::Fragment => 4,
        ModuleStage::Compute => 5,
    };
    let mut wanted = name.to_bytes_with_nul().to_vec();
    wanted.resize(wanted.len().next_multiple_of(4), 0);
    let wanted: Vec<u32> = wanted
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let (header, mut rest) = words.split_at_checked(5).unwrap_or((words, &[]));
    let mut out = header.to_vec();
    let mut dropped = Vec::new();
    while let Some(first) = rest.first() {
        let length = (first >> 16).max(1) as usize;
        let Some((whole, tail)) = rest.split_at_checked(length) else {
            break;
        };
        rest = tail;
        let keep = match (first & 0xffff, whole) {
            // OpEntryPoint: model, function, name, interface.
            (15, [_, its, function, text @ ..]) => {
                let keep = *its == model && text.starts_with(&wanted);
                if !keep {
                    dropped.push(*function);
                }
                keep
            }
            // OpExecutionMode and OpExecutionModeId, which come after all entry points.
            (16 | 331, [_, function, ..]) => !dropped.contains(function),
            _ => true,
        };
        if keep {
            out.extend_from_slice(whole);
        }
    }
    out
}
