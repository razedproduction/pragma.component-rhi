//! How deep a module nests, found without calls that nest as deep.
//!
//! naga's validator and writer and the rewrite call themselves once for each block inside a block,
//! so a module from anywhere has to be measured before they see it (DECISIONS.md #114).

use naga::{Block, Module, Statement, TypeInner};

use super::{MAX_NESTING, MAX_TYPE_NESTING, Rejection, refuse};

/// Up to here the stack of the caller is enough: a level takes 40 KB of it in a debug build and
/// 1.5 KB in a release build.
const SHALLOW: usize = 8;
/// The stack for all others, which holds [`MAX_NESTING`] levels in a debug build. Only what is
/// used of it takes memory.
const STACK: usize = 8 << 20;

/// The depth of the deepest block of a module, if it and the types are within the limits.
pub(super) fn measure(module: &Module) -> Result<usize, Rejection> {
    let mut types: Vec<usize> = Vec::with_capacity(module.types.len());
    for (_, ty) in module.types.iter() {
        // A type refers to earlier ones; what does not is refused by the validator.
        let of = |ty: naga::Handle<naga::Type>| types.get(ty.index()).copied().unwrap_or(0);
        let inner = match &ty.inner {
            TypeInner::Array { base, .. }
            | TypeInner::BindingArray { base, .. }
            | TypeInner::Pointer { base, .. } => of(*base),
            TypeInner::Struct { members, .. } => members
                .iter()
                .map(|member| of(member.ty))
                .max()
                .unwrap_or(0),
            _ => 0,
        };
        let depth = inner.saturating_add(1);
        if depth > MAX_TYPE_NESTING {
            let message = format!("types nested deeper than {MAX_TYPE_NESTING}");
            return refuse("type-nesting", message);
        }
        types.push(depth);
    }
    let mut deepest = 0;
    let mut pending: Vec<(&Block, usize)> = module
        .functions
        .iter()
        .map(|(_, function)| function)
        .chain(module.entry_points.iter().map(|entry| &entry.function))
        .map(|function| (&function.body, 0))
        .collect();
    while let Some((block, depth)) = pending.pop() {
        if depth > MAX_NESTING {
            let message = format!("control flow nested deeper than {MAX_NESTING}");
            return refuse("control-flow-nesting", message);
        }
        deepest = deepest.max(depth);
        let inner = depth.saturating_add(1);
        for statement in block.iter() {
            match statement {
                Statement::Block(block) => pending.push((block, inner)),
                Statement::If { accept, reject, .. } => {
                    pending.extend([(accept, inner), (reject, inner)]);
                }
                Statement::Switch { cases, .. } => {
                    pending.extend(cases.iter().map(|case| (&case.body, inner)));
                }
                Statement::Loop {
                    body, continuing, ..
                } => pending.extend([(body, inner), (continuing, inner)]),
                _ => {}
            }
        }
    }
    Ok(deepest)
}

/// Runs `work`, which nests `depth` calls: here, or on a stack that holds them.
pub(super) fn with_stack<T: Send>(
    depth: usize,
    work: impl FnOnce() -> Result<T, Rejection> + Send,
) -> Result<T, Rejection> {
    if depth <= SHALLOW {
        return work();
    }
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new()
            .name("pragma shader".to_owned())
            .stack_size(STACK)
            .spawn_scoped(scope, work);
        match thread.map(std::thread::ScopedJoinHandle::join) {
            Ok(Ok(result)) => result,
            // `work` contains its panics.
            Ok(Err(_)) => refuse("translator-panic", "the shader translator panicked"),
            Err(err) => refuse("translation", format!("no thread for a deep module: {err}")),
        }
    })
}
