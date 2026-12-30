//! Which loops end by themselves, so that they need no counter (DECISIONS.md #105).
//!
//! A loop is proven by one variable `i` and one test, as every `for` over integers has them:
//!
//! - `i` is a 32-bit integer in function memory, and the only thing in the loop that writes it
//!   is one store in the outermost block of its continuing part, of `i + 1` or `i - 1`, where
//!   `i` was read in the same turn. So every turn that does not leave the loop moves it by one;
//! - the outermost block of the body leaves the loop unless `i` compares with a bound in the
//!   direction it moves to, and no `continue` can come before that;
//! - the bound has one value as long as the loop runs;
//! - `i` cannot step over the bound by wrapping around. With `<` and `>` it cannot; with `<=`
//!   and `>=` the bound must be known not to be the last integer; with `!=` a wrap is harmless.
//!
//! Then the loop ends within 2^32 turns, whatever the values are. Everything else is not proven.

use naga::{
    AddressSpace, BinaryOperator as Op, Block, Expression, Function, Handle, Literal,
    LocalVariable, MathFunction, Module, ScalarKind, Statement, TypeInner, UnaryOperator,
};

type Expr = Handle<Expression>;
type Local = Handle<LocalVariable>;

/// The most steps one search through operands takes.
const BUDGET: u32 = 256;

/// The direction a counter moves in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Step {
    Up,
    Down,
}

struct Loop<'a> {
    module: &'a Module,
    function: &'a Function,
    /// Expressions evaluated in the loop, by index. Any other has one value for all turns.
    inside: Vec<bool>,
    /// Local variables that something in the loop may write, once for each place.
    written: Vec<Local>,
}

/// Whether the loop with this body and continuing part provably ends.
pub(super) fn ends(module: &Module, function: &Function, body: &Block, continuing: &Block) -> bool {
    let mut this = Loop {
        module,
        function,
        inside: vec![false; function.expressions.len()],
        written: Vec::new(),
    };
    this.scan(body);
    this.scan(continuing);
    // In order, up to the first statement that may go to the next turn without the tests after
    // it. A nested block is a part of the list.
    let mut pending: Vec<&Statement> = body.iter().rev().collect();
    while let Some(statement) = pending.pop() {
        match statement {
            Statement::Block(block) => pending.extend(block.iter().rev()),
            Statement::If {
                condition, reject, ..
            } if leaves(reject) && this.bounds(*condition, true, continuing) => return true,
            Statement::If {
                condition, accept, ..
            } if leaves(accept) && this.bounds(*condition, false, continuing) => return true,
            other if super::rewrite::continues(other) => return false,
            _ => {}
        }
    }
    false
}

/// Whether a block that belongs to a loop leaves it for certain.
fn leaves(block: &Block) -> bool {
    let mut last = block.last();
    while let Some(Statement::Block(inner)) = last {
        last = inner.last();
    }
    matches!(last, Some(Statement::Break | Statement::Return { .. }))
        && !block.iter().any(super::rewrite::continues)
}

impl Loop<'_> {
    fn scan(&mut self, block: &Block) {
        let mut pending = vec![block];
        while let Some(block) = pending.pop() {
            for statement in block.iter() {
                match statement {
                    Statement::Emit(range) => range.clone().for_each(|e| self.mark(e)),
                    Statement::Block(inner) => pending.push(inner),
                    Statement::If { accept, reject, .. } => pending.extend([accept, reject]),
                    Statement::Switch { cases, .. } => {
                        pending.extend(cases.iter().map(|case| &case.body));
                    }
                    Statement::Loop {
                        body, continuing, ..
                    } => pending.extend([body, continuing]),
                    Statement::Store { pointer, .. } => self.write(*pointer),
                    Statement::Call {
                        arguments, result, ..
                    } => {
                        // A pointer among them may be written through.
                        arguments.iter().for_each(|a| self.write(*a));
                        result.iter().for_each(|r| self.mark(*r));
                    }
                    Statement::Atomic {
                        pointer, result, ..
                    } => {
                        self.write(*pointer);
                        result.iter().for_each(|r| self.mark(*r));
                    }
                    _ => {}
                }
            }
        }
    }

    fn mark(&mut self, expr: Expr) {
        if let Some(inside) = self.inside.get_mut(expr.index()) {
            *inside = true;
        }
    }

    fn write(&mut self, pointer: Expr) {
        if let Some(Expression::LocalVariable(local)) = self.root(pointer) {
            self.written.push(*local);
        }
    }

    fn get(&self, expr: Expr) -> Option<&Expression> {
        self.function.expressions.try_get(expr).ok()
    }

    fn is_inside(&self, expr: Expr) -> bool {
        // An expression that does not exist is no constant.
        self.inside.get(expr.index()).copied().unwrap_or(true)
    }

    /// The variable a pointer leads into.
    fn root(&self, pointer: Expr) -> Option<&Expression> {
        let mut at = self.get(pointer)?;
        // Operands come before what uses them, so this ends.
        while let Expression::Access { base, .. } | Expression::AccessIndex { base, .. } = at {
            at = self.get(*base)?;
        }
        Some(at)
    }

    /// Whether every turn has to end in a `condition` that is `stay` for less than 2^32 turns.
    fn bounds(&self, condition: Expr, stay: bool, continuing: &Block) -> bool {
        let mut budget = BUDGET;
        let mut pending = vec![(condition, stay)];
        while let Some((condition, stay)) = pending.pop() {
            budget = match budget.checked_sub(1) {
                Some(left) => left,
                None => return false,
            };
            match self.get(condition) {
                Some(Expression::Unary {
                    op: UnaryOperator::LogicalNot,
                    expr,
                }) => pending.push((*expr, !stay)),
                Some(Expression::Binary { op, left, right }) => match (op, stay) {
                    // To stay needs both, so either is enough to leave.
                    (Op::LogicalAnd | Op::And, true) | (Op::LogicalOr | Op::InclusiveOr, false) => {
                        pending.extend([(*left, stay), (*right, stay)]);
                    }
                    _ => {
                        let op = if stay { Some(*op) } else { opposite(*op) };
                        if op.is_some_and(|op| {
                            self.compares(op, *left, *right, continuing)
                                || mirrored(op)
                                    .is_some_and(|op| self.compares(op, *right, *left, continuing))
                        }) {
                            return true;
                        }
                    }
                },
                _ => {}
            }
        }
        false
    }

    /// Whether `counter op bound` is false after less than 2^32 turns.
    fn compares(&self, op: Op, counter: Expr, bound: Expr, continuing: &Block) -> bool {
        let Some(local) = self.counter(counter) else {
            return false;
        };
        let Some(step) = self.step(local, continuing) else {
            return false;
        };
        let fits = match (op, step) {
            (Op::Less, Step::Up) | (Op::Greater, Step::Down) | (Op::NotEqual, _) => true,
            (Op::LessEqual, Step::Up) | (Op::GreaterEqual, Step::Down) => {
                self.is_not_last(bound, step)
            }
            _ => false,
        };
        fits && self.is_fixed(bound)
    }

    /// The variable whose value in this turn `expr` is.
    fn counter(&self, expr: Expr) -> Option<Local> {
        let Expression::Load { pointer } = self.get(expr)? else {
            return None;
        };
        let Expression::LocalVariable(local) = self.get(*pointer)? else {
            return None;
        };
        let ty = self.function.local_variables.try_get(*local).ok()?.ty;
        let integer = matches!(
            self.module.types.get_handle(ty).ok()?.inner,
            TypeInner::Scalar(naga::Scalar {
                kind: ScalarKind::Sint | ScalarKind::Uint,
                width: 4,
            })
        );
        // A value read before the loop is not that of this turn.
        (integer && self.is_inside(expr)).then_some(*local)
    }

    /// How each turn that stays in the loop moves `local`, if it does in the one way allowed.
    fn step(&self, local: Local, continuing: &Block) -> Option<Step> {
        if self.written.iter().filter(|w| **w == local).count() != 1 {
            return None;
        }
        let mut pending: Vec<&Statement> = continuing.iter().collect();
        while let Some(statement) = pending.pop() {
            let (pointer, value) = match statement {
                Statement::Block(block) => {
                    pending.extend(block.iter());
                    continue;
                }
                Statement::Store { pointer, value } => (*pointer, *value),
                _ => continue,
            };
            if !matches!(self.get(pointer), Some(Expression::LocalVariable(l)) if *l == local) {
                continue;
            }
            let Expression::Binary { op, left, right } = self.get(value)? else {
                return None;
            };
            let (base, amount) = match op {
                Op::Add if self.constant(*left).is_some() => (*right, self.constant(*left)?),
                Op::Add => (*left, self.constant(*right)?),
                // In 33 bits and more, so nothing is lost.
                Op::Subtract => (*left, self.constant(*right)?.checked_neg()?),
                _ => return None,
            };
            if self.counter(base) != Some(local) {
                return None;
            }
            return match amount {
                1 => Some(Step::Up),
                -1 => Some(Step::Down),
                _ => None,
            };
        }
        None
    }

    /// The value of an integer constant.
    fn constant(&self, expr: Expr) -> Option<i64> {
        let mut expr = self.get(expr)?;
        let mut budget = BUDGET;
        loop {
            budget = budget.checked_sub(1)?;
            match expr {
                Expression::Literal(Literal::I32(value)) => return Some(i64::from(*value)),
                Expression::Literal(Literal::U32(value)) => return Some(i64::from(*value)),
                Expression::Constant(constant) => {
                    let constant = self.module.constants.try_get(*constant).ok()?;
                    expr = self.module.global_expressions.try_get(constant.init).ok()?;
                }
                _ => return None,
            }
        }
    }

    /// Whether `bound` is not the last integer in the direction of `step`, for certain.
    fn is_not_last(&self, bound: Expr, step: Step) -> bool {
        // The last ones of both signs, whichever the type is.
        let inner = |value: i64| match step {
            Step::Up => value != i64::from(i32::MAX) && value != i64::from(u32::MAX),
            Step::Down => value != i64::from(i32::MIN) && value != 0,
        };
        if let Some(value) = self.constant(bound) {
            return inner(value);
        }
        // A bound that is the smaller of something and a constant, or the larger.
        let limit = match (self.get(bound), step) {
            (
                Some(Expression::Math {
                    fun: MathFunction::Min,
                    arg,
                    arg1: Some(other),
                    ..
                }),
                Step::Up,
            )
            | (
                Some(Expression::Math {
                    fun: MathFunction::Max,
                    arg,
                    arg1: Some(other),
                    ..
                }),
                Step::Down,
            ) => self.constant(*arg).or_else(|| self.constant(*other)),
            _ => None,
        };
        limit.is_some_and(inner)
    }

    /// Whether `expr` has one value in all turns.
    fn is_fixed(&self, expr: Expr) -> bool {
        let mut budget = BUDGET;
        let mut pending = vec![expr];
        while let Some(expr) = pending.pop() {
            budget = match budget.checked_sub(1) {
                Some(left) => left,
                None => return false,
            };
            if !self.is_inside(expr) {
                continue;
            }
            match self.get(expr) {
                Some(Expression::Load { pointer }) => {
                    match self.root(*pointer) {
                        Some(Expression::LocalVariable(local)) if !self.written.contains(local) => {
                        }
                        // Nothing writes a uniform buffer while a shader can read it.
                        Some(Expression::GlobalVariable(global))
                            if self
                                .module
                                .global_variables
                                .try_get(*global)
                                .is_ok_and(|v| v.space == AddressSpace::Uniform) => {}
                        _ => return false,
                    }
                    pending.push(*pointer);
                }
                Some(Expression::Access { base, index }) => pending.extend([*base, *index]),
                Some(
                    Expression::AccessIndex { base: expr, .. }
                    | Expression::Swizzle { vector: expr, .. }
                    | Expression::Splat { value: expr, .. }
                    | Expression::Unary { expr, .. }
                    | Expression::As { expr, .. },
                ) => pending.push(*expr),
                Some(Expression::Compose { components, .. }) => pending.extend(components),
                Some(Expression::Binary { left, right, .. }) => pending.extend([*left, *right]),
                Some(Expression::Select {
                    condition,
                    accept,
                    reject,
                }) => pending.extend([*condition, *accept, *reject]),
                Some(Expression::Math {
                    arg,
                    arg1,
                    arg2,
                    arg3,
                    ..
                }) => {
                    pending.push(*arg);
                    pending.extend([arg1, arg2, arg3].into_iter().flatten());
                }
                _ => return false,
            }
        }
        true
    }
}

/// The comparison that is true where `op` is false, for integers.
const fn opposite(op: Op) -> Option<Op> {
    Some(match op {
        Op::Less => Op::GreaterEqual,
        Op::LessEqual => Op::Greater,
        Op::Greater => Op::LessEqual,
        Op::GreaterEqual => Op::Less,
        Op::Equal => Op::NotEqual,
        Op::NotEqual => Op::Equal,
        _ => return None,
    })
}

/// The comparison with its sides exchanged.
const fn mirrored(op: Op) -> Option<Op> {
    Some(match op {
        Op::Less => Op::Greater,
        Op::LessEqual => Op::GreaterEqual,
        Op::Greater => Op::Less,
        Op::GreaterEqual => Op::LessEqual,
        Op::Equal | Op::NotEqual => op,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]
    use super::*;

    /// Whether the first loop of `body` ends. `i` and `n` are integers, `u`, `s` and `w` have
    /// the bounds of a uniform, a read-only and a writable buffer.
    fn proven(body: &str) -> bool {
        let source = format!(
            "struct U {{ n: u32, all: array<vec4u, 4> }}
             @group(0) @binding(0) var<uniform> u: U;
             @group(0) @binding(1) var<storage, read> s: array<u32>;
             @group(0) @binding(2) var<storage, read_write> w: array<u32>;
             var<private> p: u32;
             fn poke(at: ptr<function, u32>) {{ *at = 0u; }}
             fn give() -> u32 {{ return w[0]; }}
             @compute @workgroup_size(1) fn main(@builtin(local_invocation_index) id: u32) {{
                 var i = w[1]; var n = w[2]; var k = i32(w[3]); var f = 0.0;
                 {body}
             }}"
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        super::super::AdmittedModule::new(&module).unwrap_or_else(|e| panic!("{body}: {e}"));
        let function = &module.entry_points.first().unwrap().function;
        let mut pending = vec![&function.body];
        while let Some(block) = pending.pop() {
            for statement in block.iter() {
                match statement {
                    Statement::Loop {
                        body, continuing, ..
                    } => return ends(&module, function, body, continuing),
                    Statement::Block(inner) => pending.push(inner),
                    _ => {}
                }
            }
        }
        panic!("no loop in {body}")
    }

    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
    fn loops_that_count_end() {
        for body in [
            "for (; i < 4u; i++) { w[i] = 1u; }",
            "for (; i < n; i++) { w[i] = 1u; }",
            "for (; i < u.n; i++) { w[i] = 1u; }",
            "for (; i < u.all[id].y; i++) { w[i] = 1u; }",
            "for (; k < i32(n) * 2; k++) { w[0] += 1u; }",
            "for (; n > i; i++) { w[i] = 1u; }",
            "for (; i > n; i--) { w[i] = 1u; }",
            "for (; k > -3; k += -1) { w[0] += 1u; }",
            "for (; i <= 7u; i++) { w[i] = 1u; }",
            "for (; i <= min(n, 7u); i++) { w[i] = 1u; }",
            "for (; i >= 1u; i--) { w[i] = 1u; }",
            "for (; i != n; i++) { w[i] = 1u; }",
            "for (; !(i >= n); i++) { w[i] = 1u; }",
            "for (; (i < n) & (f < 1.0); i++) { f += 0.1; }",
            "loop { if (i >= n) | (f > 1.0) { break; } continuing { i = 1u + i; } }",
            "loop { if i >= n { return; } if w[0] == 1u { continue; } w[0] = 1u; continuing { i++; } }",
            "loop { w[0] = 1u; if w[2] == 0u { break; } if i >= n { break; } continuing { i++; } }",
            "for (; i < n; i++) { for (var j = 0u; j < 2u; j++) { w[j] = i; } }",
        ] {
            assert!(proven(body), "{body}");
        }
    }

    /// Each breaks one condition of the proof.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
    fn what_may_not_end_is_counted() {
        for (body, broken) in [
            // The counter.
            ("for (; i < 4u; ) { w[0] = 1u; }", "nothing moves it"),
            (
                "for (; i < 4u; i += n) { w[0] = 1u; }",
                "the step is no constant",
            ),
            ("for (; i < 4u; i += 0u) { w[0] = 1u; }", "the step is zero"),
            (
                "for (; i < n; i += 2u) { w[0] = 1u; }",
                "it steps over the end",
            ),
            ("for (; i < 4u; i *= 2u) { w[0] = 1u; }", "it is not a sum"),
            (
                "for (; i < 4u; i = 1u * i) { w[0] = 1u; }",
                "it is not a sum",
            ),
            (
                "for (; i < 4u; i = n + 1u) { w[0] = 1u; }",
                "another variable moves",
            ),
            (
                "for (; i < 4u; i = 1u - i) { w[0] = 1u; }",
                "it is subtracted",
            ),
            (
                "for (; i < 4u; i++) { if n == 1u { i = 0u; } }",
                "a second store",
            ),
            (
                "for (; i < 4u; i++) { poke(&i); }",
                "a function may write it",
            ),
            (
                "for (; i < 4u; i++) { for (var j = 0u; j < 2u; j++) { i = 0u; } }",
                "a loop in it writes it",
            ),
            (
                "loop { if i >= 4u { break; } continuing { if n == 1u { i++; } } }",
                "not every turn moves it",
            ),
            (
                "loop { if i >= 4u { break; } if n == 1u { i++; } }",
                "the body moves it, not every turn",
            ),
            (
                "let old = i; loop { if i >= 4u { break; } continuing { i = old + 1u; } }",
                "the value it moves from is old",
            ),
            ("for (; f < 4.0; f += 1.0) { w[0] = 1u; }", "it is a float"),
            (
                "for (; p < 4u; p++) { poke(&i); w[0] = 1u; }",
                "it is not a local",
            ),
            // The test.
            ("loop { w[0] = 1u; continuing { i++; } }", "there is none"),
            (
                "let old = i; loop { if old >= 4u { break; } continuing { i++; } }",
                "it reads an old value",
            ),
            (
                "loop { if i >= 4u { w[0] = 1u; } continuing { i++; } }",
                "it does not leave",
            ),
            (
                "loop { if i >= 4u { if n == 1u { break; } } continuing { i++; } }",
                "it leaves only sometimes",
            ),
            (
                "loop { if i >= 4u { if n == 1u { continue; } break; } continuing { i++; } }",
                "it may go on instead",
            ),
            (
                "loop { if n == 1u { continue; } if i >= 4u { break; } continuing { i++; } }",
                "a turn may pass it by",
            ),
            (
                "loop { if n == 1u { if i >= 4u { break; } } continuing { i++; } }",
                "not every turn makes it",
            ),
            (
                "loop { switch n { case 1u: { if i >= 4u { break; } } default: {} } continuing { i++; } }",
                "it leaves a switch",
            ),
            (
                "for (; (i < 4u) | (f < 1.0); i++) { w[0] = 1u; }",
                "either goes on",
            ),
            ("for (; i == 4u; i++) { w[0] = 1u; }", "it is no bound"),
            ("for (; i > 4u; i++) { w[0] = 1u; }", "it moves away"),
            ("for (; i < 4u; i--) { w[0] = 1u; }", "it moves away"),
            // The bound.
            (
                "for (; i <= n; i++) { w[0] = 1u; }",
                "it may be the last integer",
            ),
            (
                "for (; i <= 4294967295u; i++) { w[0] = 1u; }",
                "it is the last",
            ),
            (
                "for (; k <= 2147483647; k++) { w[0] = 1u; }",
                "it is the last",
            ),
            ("for (; i >= 0u; i--) { w[0] = 1u; }", "it is the last"),
            (
                "for (; i <= max(n, 4u); i++) { w[0] = 1u; }",
                "it may be the last integer",
            ),
            ("for (; i < n; i++) { n++; }", "the loop writes it"),
            (
                "for (; i < n; i++) { poke(&n); }",
                "a function may write it",
            ),
            ("for (; i < i + 1u; i++) { w[0] = 1u; }", "it moves along"),
            (
                "for (; i < w[0]; i++) { w[0] += 1u; }",
                "a buffer that changes",
            ),
            (
                "for (; i < u.all[w[0]].x; i++) { w[0] += 1u; }",
                "an index that changes",
            ),
            ("for (; i < p; i++) { p++; }", "a global that changes"),
            (
                "for (; i < give(); i++) { w[0] += 1u; }",
                "a function gives it",
            ),
        ] {
            assert!(!proven(body), "{broken}: {body}");
        }
    }
}
