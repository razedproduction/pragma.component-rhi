//! Our SPIR-V in the form Slang writes, one difference at a time: the meaning stays, but for the
//! switches that say otherwise. Only in a build with `--cfg pragma_speed` (`docs/speed.md`, "Form").

#![expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "words this crate wrote, in a build for measurements alone"
)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::registry::ModuleStage;
use crate::speed;

const UNDEF: u32 = 1;
const EXT_INST: u32 = 12;
const ENTRY_POINT: u32 = 15;
const TYPE_POINTER: u32 = 32;
const CONSTANT: u32 = 43;
const FUNCTION: u32 = 54;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const ACCESS_CHAIN: u32 = 65;
const EXTRACT: u32 = 81;
const COPY_OBJECT: u32 = 83;
const TRANSPOSE: u32 = 84;
const F_TO_U: u32 = 109;
const F_TO_S: u32 = 110;
const BITCAST: u32 = 124;
const SELECT: u32 = 169;
const PHI: u32 = 245;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const RETURN: u32 = 253;

const UNIFORM: u32 = 2;
const PRIVATE: u32 = 6;
const IN_FUNCTION: u32 = 7;

/// GLSL.std.450.
const S_MIN: u32 = 39;
const S_MAX: u32 = 42;
const F_CLAMP: u32 = 43;
const S_CLAMP: u32 = 45;
const N_CLAMP: u32 = 81;

#[derive(Clone)]
struct Inst {
    op: u32,
    args: Vec<u32>,
}

fn inst(op: u32, args: impl Into<Vec<u32>>) -> Inst {
    Inst {
        op,
        args: args.into(),
    }
}

struct Module {
    header: Vec<u32>,
    insts: Vec<Inst>,
}

impl Module {
    fn parse(words: &[u32]) -> Self {
        let (header, mut rest) = words.split_at(5);
        let mut insts = Vec::new();
        while let Some(first) = rest.first() {
            let (whole, tail) = rest.split_at((first >> 16).max(1) as usize);
            insts.push(inst(first & 0xffff, &whole[1..]));
            rest = tail;
        }
        Self {
            header: header.to_vec(),
            insts,
        }
    }

    fn words(self) -> Vec<u32> {
        let mut words = self.header;
        for Inst { op, args } in self.insts {
            words.push(((args.len() as u32 + 1) << 16) | op);
            words.extend(args);
        }
        words
    }

    fn id(&mut self) -> u32 {
        self.header[3] += 1;
        self.header[3] - 1
    }

    fn first_function(&self) -> usize {
        let found = self.insts.iter().position(|i| i.op == FUNCTION);
        found.unwrap_or(self.insts.len())
    }

    /// An instruction before the functions whose arguments but for the result `at` are `args`.
    fn global(&mut self, op: u32, at: usize, args: &[u32]) -> u32 {
        let without = |i: &Inst| {
            let mut args = i.args.clone();
            let id = args.remove(at);
            (args, id)
        };
        let end = self.first_function();
        for i in self.insts[..end].iter().filter(|i| i.op == op) {
            let (found, id) = without(i);
            if found == args {
                return id;
            }
        }
        let id = self.id();
        let mut args = args.to_vec();
        args.insert(at, id);
        self.insts.insert(end, inst(op, args));
        id
    }

    /// Where each id whose instruction has a type is made.
    fn made(&self) -> HashMap<u32, Inst> {
        let typed = |i: &&Inst| {
            matches!(i.op, 1 | EXT_INST | CONSTANT..=52 | FUNCTION_CALL..=LOAD | ACCESS_CHAIN | 77..=TRANSPOSE | 100..=215 | PHI)
                && i.args.len() > 1
        };
        self.insts
            .iter()
            .filter(typed)
            .map(|i| (i.args[1], i.clone()))
            .collect()
    }
}

/// Applies each switch that is on.
pub(super) fn apply(words: &mut Vec<u32>) {
    let mut module = Module::parse(words);
    if speed::on("n-clamp") || speed::on("no-convert-clamp") {
        conversions(&mut module, speed::on("no-convert-clamp"));
    }
    if speed::on("s-clamp") {
        integer_clamps(&mut module);
    }
    if speed::on("plain-switch") {
        plain_switch(&mut module);
    }
    if speed::on("matrix-rows") {
        matrix_rows(&mut module);
    }
    if speed::on("one-function") {
        one_function(&mut module);
    }
    if speed::on("phis") {
        phis(&mut module);
    }
    *words = module.words();
}

/// What stands before a float becomes an integer. Ours tests for a NaN, then clamps with `FClamp`.
/// With `off` nothing is left of it: undefined for a value the integer lacks. Otherwise one
/// `NClamp` does both: a NaN gives the least integer, where ours gives zero.
fn conversions(module: &mut Module, off: bool) {
    let made = module.made();
    let mut clamps = HashMap::new();
    for i in &mut module.insts {
        if !matches!(i.op, F_TO_S | F_TO_U) {
            continue;
        }
        let Some(clamp) = made
            .get(&i.args[2])
            .filter(|c| c.op == EXT_INST && c.args[3] == F_CLAMP)
        else {
            continue;
        };
        let tested = made.get(&clamp.args[4]);
        let bare = match tested {
            // select(bits > infinity, 0, value)
            Some(select)
                if select.op == SELECT
                    && made.get(&select.args[2]).is_some_and(|c| c.op == 172) =>
            {
                select.args[4]
            }
            _ => clamp.args[4],
        };
        if off {
            i.args[2] = bare;
        } else {
            clamps.insert(clamp.args[1], bare);
        }
    }
    for i in &mut module.insts {
        if i.op == EXT_INST
            && let Some(bare) = clamps.get(&i.args[1])
        {
            i.args[3] = N_CLAMP;
            i.args[4] = *bare;
        }
    }
}

/// `min(max(x, low), high)` of signed integers as one `SClamp`, undefined if `low > high`.
fn integer_clamps(module: &mut Module) {
    let made = module.made();
    for i in &mut module.insts {
        if i.op == EXT_INST
            && i.args[3] == S_MIN
            && let Some(max) = made.get(&i.args[4])
            && max.op == EXT_INST
            && max.args[3] == S_MAX
        {
            i.args = vec![
                i.args[0],
                i.args[1],
                i.args[2],
                S_CLAMP,
                max.args[4],
                max.args[5],
                i.args[5],
            ];
        }
    }
}

/// A switch over a constant that is cast first gets the constant.
fn plain_switch(module: &mut Module) {
    let made = module.made();
    for i in &mut module.insts {
        if i.op == SWITCH
            && let Some(cast) = made.get(&i.args[0]).filter(|c| c.op == BITCAST)
            && made.get(&cast.args[2]).is_some_and(|c| c.op == CONSTANT)
        {
            i.args[0] = cast.args[2];
        }
    }
}

/// Of a matrix in a uniform buffer only the numbers that are read are loaded, where ours loads and
/// transposes all of it. A column of the transposed one is a number of each column in memory.
fn matrix_rows(module: &mut Module) {
    let made = module.made();
    let of_type = |op: u32, id: u32| {
        let found = module.insts.iter().find(|i| i.op == op && i.args[0] == id);
        found.map(|i| i.args.clone())
    };
    let mut wanted = Vec::new();
    for i in module.insts.iter().filter(|i| i.op == EXTRACT) {
        let load = made
            .get(&i.args[2])
            .filter(|t| t.op == TRANSPOSE)
            .and_then(|t| made.get(&t.args[2]))
            .filter(|l| l.op == LOAD);
        let Some(load) = load else { continue };
        let uniform = made
            .get(&load.args[2])
            .and_then(|p| of_type(TYPE_POINTER, p.args[0]))
            .is_some_and(|p| p[1] == UNIFORM);
        // A matrix: a column and how many. A vector: a number and how many.
        let matrix = of_type(24, load.args[0]);
        let number = matrix.as_ref().and_then(|m| of_type(23, m[1]));
        if let (true, Some(matrix), Some(number)) = (uniform, matrix, number) {
            wanted.push((i.clone(), load.args[2], matrix[2], number[1]));
        }
    }
    let index = module.insts.iter().find(|i| i.op == 21 && i.args[2] == 0);
    let Some(index) = index.map(|i| i.args[0]) else {
        return;
    };
    for (i, pointer, columns, number) in wanted {
        let ty = module.global(TYPE_POINTER, 0, &[UNIFORM, number]);
        let row = module.global(CONSTANT, 1, &[index, i.args[3]]);
        let one = i.args.get(4).copied();
        let read = one.map_or(0..columns, |one| one..one + 1);
        let mut new = Vec::new();
        let mut parts = vec![i.args[0], i.args[1]];
        for column in read {
            let column = module.global(CONSTANT, 1, &[index, column]);
            let chain = module.id();
            new.push(inst(ACCESS_CHAIN, [ty, chain, pointer, column, row]));
            let loaded = if one.is_some() {
                i.args[1]
            } else {
                module.id()
            };
            new.push(inst(LOAD, [number, loaded, chain]));
            parts.push(loaded);
        }
        if one.is_none() {
            new.push(inst(80, parts));
        }
        let same = |o: &Inst| o.op == EXTRACT && o.args[1] == i.args[1];
        if let Some(at) = module.insts.iter().position(same) {
            module.insts.splice(at..=at, new);
        }
    }
    sweep(module);
}

/// Removes loads and transposed matrices nothing reads.
fn sweep(module: &mut Module) {
    loop {
        let mut read = HashSet::new();
        for i in &module.insts {
            let skip = if matches!(i.op, LOAD | TRANSPOSE) {
                2
            } else {
                0
            };
            read.extend(i.args[skip..].iter().copied());
        }
        let before = module.insts.len();
        module
            .insts
            .retain(|i| !matches!(i.op, LOAD | TRANSPOSE) || read.contains(&i.args[1]));
        if module.insts.len() == before {
            return;
        }
    }
}

/// The body of `main`, which the entry point calls once, goes where the call is.
fn one_function(module: &mut Module) {
    let functions = functions(&module.insts);
    let Some(entry) = module.insts.iter().find(|i| i.op == ENTRY_POINT) else {
        return;
    };
    let entry = entry.args[1];
    let find = |id| {
        functions
            .iter()
            .find(|f| module.insts[f.0].args[1] == id)
            .copied()
    };
    let Some(outer) = find(entry) else { return };
    let calls: Vec<usize> = (outer.0..outer.1)
        .filter(|i| module.insts[*i].op == FUNCTION_CALL && module.insts[*i].args.len() == 3)
        .collect();
    let [call] = calls[..] else { return };
    let Some(inner) = find(module.insts[call].args[2]) else {
        return;
    };
    let body = module.insts[inner.0 + 1..inner.1].to_vec();
    let returns = body.iter().filter(|i| i.op == RETURN).count();
    if returns != 1 || body.last().is_none_or(|i| i.op != RETURN) || body[0].op != LABEL {
        eprintln!("one-function: a module left as it is");
        return;
    }
    let first = body[0].args[0];
    // The block the call is in; the phis of what follows it are none of its own.
    let before = module.insts[outer.0..call].iter();
    let Some(label) = before.rev().find(|i| i.op == LABEL).map(|i| i.args[0]) else {
        return;
    };
    let mut variables = Vec::new();
    let mut rest = Vec::new();
    for mut i in body[1..body.len() - 1].iter().cloned() {
        if i.op == PHI {
            i.args[2..]
                .iter_mut()
                .filter(|a| **a == first)
                .for_each(|a| *a = label);
        }
        if i.op == VARIABLE {
            variables.push(i);
        } else {
            rest.push(i);
        }
    }
    let mut new = module.insts[outer.0..outer.0 + 2].to_vec();
    new.extend(variables);
    new.extend_from_slice(&module.insts[outer.0 + 2..call]);
    new.extend(rest);
    new.extend_from_slice(&module.insts[call + 1..=outer.1]);
    module.insts.splice(outer.0..=outer.1, new);
    module.insts.drain(inner.0..=inner.1);
}

/// The first and the last instruction of each function.
fn functions(insts: &[Inst]) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    let mut start = 0;
    for (at, i) in insts.iter().enumerate() {
        match i.op {
            FUNCTION => start = at,
            FUNCTION_END => found.push((start, at)),
            _ => {}
        }
    }
    found
}

struct BlockOf {
    first: usize,
    last: usize,
    to: Vec<usize>,
    from: Vec<usize>,
}

/// Variables that are only loaded and stored whole become values, joined by `OpPhi`.
fn phis(module: &mut Module) {
    let end = module.first_function();
    let pointee: HashMap<u32, u32> = module.insts[..end]
        .iter()
        .filter(|i| i.op == TYPE_POINTER)
        .map(|i| (i.args[0], i.args[2]))
        .collect();
    let ranges = functions(&module.insts);
    for number in 0..ranges.len() {
        let (start, stop) = functions(&module.insts)[number];
        // Each variable: its type, and its first value if it has one.
        let mut vars: BTreeMap<u32, (u32, Option<u32>)> = module
            .insts
            .iter()
            .enumerate()
            .filter(|(at, i)| {
                i.op == VARIABLE
                    && (i.args[2] == PRIVATE
                        || i.args[2] == IN_FUNCTION && (start..stop).contains(at))
            })
            .map(|(_, i)| (i.args[1], (pointee[&i.args[0]], i.args.get(3).copied())))
            .collect();
        for (at, i) in module.insts.iter().enumerate() {
            let here = (start..stop).contains(&at);
            let skip = match i.op {
                LOAD if here => vec![2],
                STORE if here => vec![0],
                VARIABLE => vec![1],
                ENTRY_POINT => continue,
                // Numbers, not ids.
                CONSTANT | EXTRACT => (3..i.args.len()).collect(),
                71 | 72 => continue,
                _ => vec![],
            };
            for (n, word) in i.args.iter().enumerate() {
                if !skip.contains(&n) {
                    vars.remove(word);
                }
            }
        }
        if !vars.is_empty() {
            promote(module, (start, stop), &vars);
        }
    }
}

#[expect(clippy::too_many_lines, reason = "one algorithm")]
fn promote(
    module: &mut Module,
    (start, stop): (usize, usize),
    vars: &BTreeMap<u32, (u32, Option<u32>)>,
) {
    let mut blocks: Vec<BlockOf> = Vec::new();
    let mut names = HashMap::new();
    for at in start..stop {
        let i = &module.insts[at];
        if i.op == LABEL {
            names.insert(i.args[0], blocks.len());
            blocks.push(BlockOf {
                first: at,
                last: at,
                to: vec![],
                from: vec![],
            });
        } else if let Some(block) = blocks.last_mut() {
            block.last = at;
        }
    }
    for b in 0..blocks.len() {
        let i = &module.insts[blocks[b].last];
        let to: BTreeSet<u32> = match i.op {
            BRANCH => i.args[..1].iter().copied().collect(),
            BRANCH_CONDITIONAL => i.args[1..3].iter().copied().collect(),
            SWITCH => i.args[1..].iter().copied().step_by(2).collect(),
            _ => BTreeSet::new(),
        };
        for name in to {
            blocks[b].to.push(names[&name]);
            blocks[names[&name]].from.push(b);
        }
    }
    // Reverse postorder, then the immediate dominators (Cooper, Harvey, Kennedy).
    let mut order = Vec::new();
    let mut seen = vec![false; blocks.len()];
    let mut stack = vec![(0, 0)];
    seen[0] = true;
    while let Some((b, next)) = stack.pop() {
        if let Some(to) = blocks[b].to.get(next).copied() {
            stack.push((b, next + 1));
            if !seen[to] {
                seen[to] = true;
                stack.push((to, 0));
            }
        } else {
            order.push(b);
        }
    }
    order.reverse();
    let mut rank = vec![usize::MAX; blocks.len()];
    for (n, b) in order.iter().enumerate() {
        rank[*b] = n;
    }
    let mut dominator = vec![usize::MAX; blocks.len()];
    dominator[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new = usize::MAX;
            for &p in blocks[b]
                .from
                .iter()
                .filter(|p| dominator[**p] != usize::MAX)
            {
                if new == usize::MAX {
                    new = p;
                }
                let mut other = p;
                while new != other {
                    if rank[new] > rank[other] {
                        new = dominator[new];
                    } else {
                        other = dominator[other];
                    }
                }
            }
            if dominator[b] != new {
                dominator[b] = new;
                changed = true;
            }
        }
    }
    let mut frontier = vec![BTreeSet::new(); blocks.len()];
    for &b in &order {
        for &p in blocks[b].from.iter().filter(|p| seen[**p]) {
            let mut runner = p;
            while runner != dominator[b] || (b == 0 && runner != 0) {
                frontier[runner].insert(b);
                runner = dominator[runner];
            }
        }
    }
    // Where each variable is joined: where two stores meet and it is read later.
    let mut joined: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); blocks.len()];
    for &var in vars.keys() {
        let mut stores = BTreeSet::from([0]);
        let mut live = vec![false; blocks.len()];
        let mut pending = Vec::new();
        let mut kills = vec![false; blocks.len()];
        for &b in &order {
            for i in &module.insts[blocks[b].first..=blocks[b].last] {
                if i.op == STORE && i.args[0] == var {
                    stores.insert(b);
                    kills[b] = true;
                } else if i.op == LOAD && i.args[2] == var && !kills[b] && !live[b] {
                    live[b] = true;
                    pending.push(b);
                }
            }
        }
        while let Some(b) = pending.pop() {
            for &p in &blocks[b].from {
                if !kills[p] && !live[p] {
                    live[p] = true;
                    pending.push(p);
                }
            }
        }
        let mut work: Vec<usize> = stores.into_iter().collect();
        while let Some(b) = work.pop() {
            for &j in &frontier[b] {
                if live[j] && !joined[j].contains_key(&var) {
                    joined[j].insert(var, module.id());
                    work.push(j);
                }
            }
        }
    }
    let mut undefined = BTreeMap::new();
    let mut start_values = BTreeMap::new();
    for (&var, &(ty, first)) in vars {
        let none = match undefined.get(&ty) {
            Some(id) => *id,
            None => {
                let id = module.id();
                undefined.insert(ty, id);
                id
            }
        };
        start_values.insert(var, first.unwrap_or(none));
    }
    let nothing: BTreeMap<u32, u32> = vars
        .iter()
        .map(|(var, (ty, _))| (*var, undefined[ty]))
        .collect();
    let mut ends: Vec<BTreeMap<u32, u32>> = vec![nothing.clone(); blocks.len()];
    let unreached = (0..blocks.len()).filter(|b| !seen[*b]);
    for b in order.iter().copied().chain(unreached).collect::<Vec<_>>() {
        let mut now = match (b, seen[b]) {
            (0, _) => start_values.clone(),
            (_, true) => ends[dominator[b]].clone(),
            _ => nothing.clone(),
        };
        now.extend(joined[b].iter().map(|(var, id)| (*var, *id)));
        for i in &mut module.insts[blocks[b].first..=blocks[b].last] {
            match i.op {
                STORE if vars.contains_key(&i.args[0]) => {
                    now.insert(i.args[0], i.args[1]);
                    *i = inst(0, []);
                }
                LOAD if vars.contains_key(&i.args[2]) => {
                    *i = inst(COPY_OBJECT, [i.args[0], i.args[1], now[&i.args[2]]]);
                }
                _ => {}
            }
        }
        ends[b] = now;
    }
    let labels: Vec<u32> = blocks
        .iter()
        .map(|b| module.insts[b.first].args[0])
        .collect();
    for b in (0..blocks.len()).rev() {
        let new: Vec<Inst> = joined[b]
            .iter()
            .map(|(var, id)| {
                let mut args = vec![vars[var].0, *id];
                for &p in &blocks[b].from {
                    args.extend([ends[p][var], labels[p]]);
                }
                inst(PHI, args)
            })
            .collect();
        let at = blocks[b].first + 1;
        module.insts.splice(at..at, new);
    }
    let first = module.first_function();
    module.insts.splice(
        first..first,
        undefined.iter().map(|(ty, id)| inst(UNDEF, [*ty, *id])),
    );
    module
        .insts
        .retain(|i| i.op != 0 && !(i.op == VARIABLE && vars.contains_key(&i.args[1])));
    for i in &mut module.insts {
        if i.op == ENTRY_POINT {
            // The words of the name end with the first that has a zero byte.
            let name = i.args[2..].iter().position(|w| w >> 24 == 0).unwrap_or(0) + 3;
            let mut n = 0;
            i.args.retain(|a| {
                n += 1;
                n <= name || !vars.contains_key(a)
            });
        }
    }
}

/// A module with one of its entry points: the declarations of the others left out, and nothing
/// else touched. Their functions stay, called by nobody.
pub(super) fn alone(words: &[u32], stage: ModuleStage, name: &std::ffi::CStr) -> Vec<u32> {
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
