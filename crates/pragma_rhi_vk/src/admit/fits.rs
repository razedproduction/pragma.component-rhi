//! Which floats fit into the integer they become, so that they need no guard (DECISIONS.md #108).
//!
//! `OpConvertFToS` and `OpConvertFToU` are undefined for a NaN and for a value the integer lacks.
//! So [`super::rewrite`] tests for the NaN and naga clamps, with every conversion. Here, in the
//! words naga wrote, each part goes that provably does nothing. A proof is an interval for each
//! component and, apart from it, whether the component may be a NaN. What is not listed in
//! [`Proof::evaluate`] has none and keeps its guard.
//!
//! - A result is rounded outwards: Vulkan lets a device round a sum or a product either way.
//! - What is close to the largest float counts as infinite, and what is close to the ends of the
//!   integer as outside, since a device may also sum in another order.
//! - `FClamp`, `FMin` and `FMax` are undefined for a NaN. Where a proof leans on one that may get a
//!   NaN, it becomes `NClamp`, `NMin` or `NMax`, which take the other operand. That is one of the
//!   results it could have before.
//! - A variable has a range only if the whole module stores into it at most once and nothing but
//!   loads sees it otherwise: what a load finds is its first value or that one. No order of the two
//!   has to be known.

use std::collections::HashSet;

use crate::speed;

mod op {
    pub(super) const EXT_INST: u16 = 12;
    pub(super) const TYPE_INT: u16 = 21;
    pub(super) const TYPE_FLOAT: u16 = 22;
    pub(super) const TYPE_VECTOR: u16 = 23;
    pub(super) const CONSTANT: u16 = 43;
    pub(super) const CONSTANT_COMPOSITE: u16 = 44;
    pub(super) const CONSTANT_NULL: u16 = 46;
    pub(super) const FUNCTION: u16 = 54;
    pub(super) const VARIABLE: u16 = 59;
    pub(super) const LOAD: u16 = 61;
    pub(super) const STORE: u16 = 62;
    pub(super) const DECORATE: u16 = 71;
    pub(super) const VECTOR_SHUFFLE: u16 = 79;
    pub(super) const COMPOSITE_CONSTRUCT: u16 = 80;
    pub(super) const COMPOSITE_EXTRACT: u16 = 81;
    pub(super) const F_TO_U: u16 = 109;
    pub(super) const F_TO_S: u16 = 110;
    pub(super) const S_TO_F: u16 = 111;
    pub(super) const U_TO_F: u16 = 112;
    pub(super) const BITCAST: u16 = 124;
    pub(super) const F_NEGATE: u16 = 127;
    pub(super) const F_ADD: u16 = 129;
    pub(super) const F_SUB: u16 = 131;
    pub(super) const F_MUL: u16 = 133;
    pub(super) const VECTOR_TIMES_SCALAR: u16 = 142;
    pub(super) const SELECT: u16 = 169;
    pub(super) const U_GREATER_THAN: u16 = 172;
    pub(super) const BITWISE_AND: u16 = 199;
    pub(super) const SWITCH: u16 = 251;
}

/// GLSL.std.450.
mod glsl {
    pub(super) const ROUND: u32 = 1;
    pub(super) const ROUND_EVEN: u32 = 2;
    pub(super) const TRUNC: u32 = 3;
    pub(super) const F_ABS: u32 = 4;
    pub(super) const FLOOR: u32 = 8;
    pub(super) const CEIL: u32 = 9;
    pub(super) const F_MIN: u32 = 37;
    pub(super) const F_MAX: u32 = 40;
    pub(super) const F_CLAMP: u32 = 43;
    pub(super) const N_MIN: u32 = 79;
    pub(super) const N_MAX: u32 = 80;
    pub(super) const N_CLAMP: u32 = 81;
}

const FRAG_COORD: u32 = 15;
const INPUT: u32 = 1;
const PRIVATE: u32 = 6;
const IN_FUNCTION: u32 = 7;

/// Operands behind operands that one proof follows.
const DEPTH: u32 = 64;

/// Beyond this a value counts as infinite: 2^100.
const HUGE: f64 = 1.267_650_600_228_229_4e30;

/// Where a fragment is, in x and y. No device has an attachment of 2^24 texels a side. A helper
/// invocation next to the left or upper edge is less than one texel outside, and Vulkan puts no sample
/// closer than a sixteenth to the end of a texel.
const FRAGMENT: Range = Range {
    low: -0.9375,
    high: 16_777_216.0,
    nan: false,
};

/// What a number may be: a value from `low` to `high`, both included and perhaps infinite, or a
/// NaN if `nan`. For integers of 32 bits as well, which are exact here.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Range {
    low: f64,
    high: f64,
    nan: bool,
}

impl Range {
    const ANY: Self = Self {
        low: f64::NEG_INFINITY,
        high: f64::INFINITY,
        nan: true,
    };

    const fn exact(value: f64) -> Self {
        if value.is_nan() {
            return Self::ANY;
        }
        Self {
            low: value,
            high: value,
            nan: false,
        }
    }

    /// The floats a device may give for a result between two numbers.
    fn rounded(low: f64, high: f64, nan: bool) -> Self {
        if low.is_nan() || high.is_nan() {
            return Self::ANY;
        }
        Self {
            low: least(low),
            high: -least(-high),
            nan,
        }
    }

    fn hull(self, other: Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
            nan: self.nan || other.nan,
        }
    }

    fn negated(self) -> Self {
        Self {
            low: -self.high,
            high: -self.low,
            nan: self.nan,
        }
    }

    const fn infinite(self) -> bool {
        self.low == f64::NEG_INFINITY || self.high == f64::INFINITY
    }

    const fn has_zero(self) -> bool {
        self.low <= 0.0 && self.high >= 0.0
    }

    fn plus(self, other: Self) -> Self {
        let opposite = (self.low == f64::NEG_INFINITY && other.high == f64::INFINITY)
            || (self.high == f64::INFINITY && other.low == f64::NEG_INFINITY);
        Self::rounded(
            -sum(-self.low, -other.low),
            sum(self.high, other.high),
            self.nan || other.nan || opposite,
        )
    }

    fn times(self, other: Self) -> Self {
        let undefined =
            (self.infinite() && other.has_zero()) || (other.infinite() && self.has_zero());
        // The product of two floats is exact in 64 bits. Zero times infinity is a NaN, which is told
        // apart; next to it are products of any size.
        let products = [
            (self.low, other.low),
            (self.low, other.high),
            (self.high, other.low),
            (self.high, other.high),
        ]
        .map(|(a, b)| if a == 0.0 || b == 0.0 { 0.0 } else { a * b });
        Self::rounded(
            products.into_iter().fold(f64::INFINITY, f64::min),
            products.into_iter().fold(f64::NEG_INFINITY, f64::max),
            self.nan || other.nan || undefined,
        )
    }

    /// A function that is monotone, maps floats to floats and keeps infinities and NaN.
    fn step(self, f: impl Fn(f64) -> f64) -> Self {
        Self {
            low: f(self.low),
            high: f(self.high),
            nan: self.nan,
        }
    }

    fn abs(self) -> Self {
        let high = self.high.max(-self.low);
        Self {
            low: self.low.max(-self.high).max(0.0),
            high,
            nan: self.nan,
        }
    }

    /// `NMin`, and `FMin` where neither is a NaN.
    fn min(self, other: Self) -> Self {
        let mut out = Self {
            low: self.low.min(other.low),
            high: self.high.min(other.high),
            nan: self.nan && other.nan,
        };
        // The one that is no NaN is the result.
        for (nan, kept) in [(self.nan, other), (other.nan, self)] {
            if nan {
                out.low = out.low.min(kept.low);
                out.high = out.high.max(kept.high);
            }
        }
        out
    }

    fn max(self, other: Self) -> Self {
        self.negated().min(other.negated()).negated()
    }

    /// `NClamp`, and `FClamp` where none is a NaN. Undefined if the least may be more than the most.
    fn clamp(self, least: Self, most: Self) -> Self {
        if least.nan || most.nan || least.high > most.low {
            return Self::ANY;
        }
        let mut out = Self {
            low: self.low.max(least.low).min(most.low),
            high: self.high.max(least.high).min(most.high),
            nan: false,
        };
        if self.nan {
            out = out.hull(least);
        }
        out
    }

    /// Whether each value, a NaN aside, is one the integer has, with a part in 2^10 to spare. What is
    /// between -1 and 0 becomes zero.
    fn fits(self, signed: bool) -> bool {
        const SPARE: f64 = 0.999_023_437_5;
        let (least, most) = if signed {
            (-2_147_483_648.0 * SPARE, 2_147_483_648.0 * SPARE)
        } else {
            (-0.96875, 4_294_967_296.0 * SPARE)
        };
        self.low >= least && self.high <= most
    }
}

/// The least float a device may give for a result that is not below `low`.
fn least(low: f64) -> f64 {
    let low = down(low.min(HUGE));
    if low < -HUGE {
        f64::NEG_INFINITY
    } else if low > 0.0 && low < f64::from(f32::MIN_POSITIVE) {
        // It may be flushed to zero.
        0.0
    } else {
        low
    }
}

/// The largest float that is not above `value`.
fn down(value: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "corrected in the next line"
    )]
    let near = value as f32;
    f64::from(if f64::from(near) > value {
        near.next_down()
    } else {
        near
    })
}

/// A number that is not below the sum.
fn sum(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum - a == b && sum - b == a || sum.is_infinite() {
        sum
    } else {
        sum.next_up()
    }
}

/// The ranges of a scalar, or of the components of a vector.
#[derive(Clone, Copy)]
struct Value {
    parts: [Range; 4],
}

impl Value {
    const ANY: Self = Self::splat(Range::ANY);

    const fn splat(range: Range) -> Self {
        Self { parts: [range; 4] }
    }

    fn map(self, f: impl FnMut(Range) -> Range) -> Self {
        Self {
            parts: self.parts.map(f),
        }
    }

    fn zip(self, other: Self, f: impl Fn(Range, Range) -> Range) -> Self {
        let mut out = self;
        for (part, other) in out.parts.iter_mut().zip(other.parts) {
            *part = f(*part, other);
        }
        out
    }

    fn part(self, index: u32) -> Range {
        let index = usize::try_from(index).unwrap_or(usize::MAX);
        self.parts.get(index).copied().unwrap_or(Range::ANY)
    }

    fn collect(parts: impl IntoIterator<Item = Range>) -> Self {
        let mut out = Self::ANY;
        for (to, from) in out.parts.iter_mut().zip(parts) {
            *to = from;
        }
        out
    }
}

#[derive(Clone, Copy)]
enum Type {
    Float,
    Int {
        signed: bool,
    },
    /// The type of a component and how many.
    Vector(u32, u32),
}

/// What the module does with a variable.
#[derive(Clone, Copy, Default)]
struct Variable {
    stored: Option<u32>,
    /// Stored twice, or seen by something else than a load.
    unknown: bool,
}

struct Proof<'a> {
    /// The instruction that makes each id, by id.
    made: Vec<Option<(u16, &'a [u32])>>,
    types: Vec<Option<Type>>,
    variables: Vec<Variable>,
    fragment: Option<u32>,
    known: Vec<Option<Value>>,
    /// `FClamp`, `FMin` and `FMax` whose range holds only for the kind that is defined for a NaN.
    assumed: HashSet<u32>,
}

const fn index(id: u32) -> usize {
    // No target of this crate has a smaller one.
    id as usize
}

fn instructions(words: &[u32]) -> impl Iterator<Item = (u16, &[u32])> {
    let mut rest = words.get(5..).unwrap_or(&[]);
    core::iter::from_fn(move || {
        let first = *rest.first()?;
        let (instruction, tail) = rest.split_at_checked(index(first >> 16))?;
        rest = tail;
        #[expect(clippy::cast_possible_truncation, reason = "the lower half")]
        Some((first as u16, instruction.get(1..)?))
    })
}

/// The operands of an instruction in a function that are ids for certain, or may be.
fn ids(opcode: u16, operands: &[u32]) -> &[u32] {
    let part = match opcode {
        op::EXT_INST => operands.get(4..),
        op::LOAD | op::COMPOSITE_EXTRACT => operands.get(2..3),
        op::VECTOR_SHUFFLE => operands.get(2..4),
        op::SWITCH => operands.get(..1),
        // What it declares is no use.
        op::VARIABLE => operands.get(3..),
        _ => Some(operands),
    };
    part.unwrap_or(&[])
}

/// Whether the second operand is the id of a result, after its type.
const fn makes(opcode: u16) -> bool {
    matches!(opcode, op::EXT_INST | op::CONSTANT..=op::CONSTANT_NULL | op::VARIABLE | op::LOAD
        | op::VECTOR_SHUFFLE..=op::COMPOSITE_EXTRACT | op::F_TO_U..=op::U_TO_F
        | op::BITCAST..=op::VECTOR_TIMES_SCALAR | op::SELECT | op::U_GREATER_THAN | op::BITWISE_AND)
}

impl<'a> Proof<'a> {
    fn new(words: &'a [u32]) -> Self {
        // `finish` refuses a bound beyond the length of the module.
        let bound = words.get(3).map_or(0, |b| index(*b)).min(words.len());
        let mut this = Self {
            made: vec![None; bound],
            types: vec![None; bound],
            variables: vec![Variable::default(); bound],
            fragment: None,
            known: vec![None; bound],
            assumed: HashSet::new(),
        };
        let mut body = false;
        for (opcode, operands) in instructions(words) {
            body |= opcode == op::FUNCTION;
            let ty = match (opcode, operands) {
                (op::TYPE_FLOAT, &[id, 32]) => Some((id, Type::Float)),
                (op::TYPE_INT, &[id, 32, signed]) => Some((
                    id,
                    Type::Int {
                        signed: signed != 0,
                    },
                )),
                (op::TYPE_VECTOR, &[id, part, count]) => Some((id, Type::Vector(part, count))),
                (op::DECORATE, &[id, 11, FRAG_COORD]) => {
                    this.fragment = Some(id);
                    None
                }
                _ => None,
            };
            if let Some((id, ty)) = ty
                && let Some(slot) = this.types.get_mut(index(id))
            {
                *slot = Some(ty);
            }
            if makes(opcode)
                && let Some(slot) = operands.get(1).and_then(|id| this.made.get_mut(index(*id)))
            {
                *slot = Some((opcode, operands));
            }
            if !body || opcode == op::LOAD {
                continue;
            }
            // Any id that is not that of a variable is marked for nothing.
            if let (op::STORE, &[pointer, value, ..]) = (opcode, operands) {
                if let Some(variable) = this.variables.get_mut(index(pointer)) {
                    variable.unknown |= variable.stored.replace(value).is_some();
                }
                continue;
            }
            for id in ids(opcode, operands) {
                if let Some(variable) = this.variables.get_mut(index(*id)) {
                    variable.unknown = true;
                }
            }
        }
        this
    }

    fn made(&self, id: u32) -> Option<(u16, &'a [u32])> {
        *self.made.get(index(id))?
    }

    fn ty(&self, id: u32) -> Option<Type> {
        *self.types.get(index(id))?
    }

    /// How many components a value has.
    fn width(&self, id: u32) -> Option<u32> {
        match self.ty(*self.made(id)?.1.first()?)? {
            Type::Vector(_, count) => Some(count),
            _ => Some(1),
        }
    }

    /// All integers of a type.
    fn whole(&self, ty: u32) -> Range {
        let scalar = match self.ty(ty) {
            Some(Type::Vector(part, _)) => self.ty(part),
            other => other,
        };
        let (low, high) = match scalar {
            Some(Type::Int { signed: true }) => (i32::MIN.into(), i32::MAX.into()),
            Some(Type::Int { signed: false }) => (0.0, u32::MAX.into()),
            _ => return Range::ANY,
        };
        Range {
            low,
            high,
            nan: false,
        }
    }

    fn value(&mut self, id: u32, depth: u32) -> Value {
        let Some(slot) = self.known.get_mut(index(id)) else {
            return Value::ANY;
        };
        if let Some(value) = slot {
            return *value;
        }
        // What leads back here, through a variable, finds nothing known.
        *slot = Some(Value::ANY);
        let value = depth
            .checked_sub(1)
            .and_then(|depth| self.evaluate(id, depth))
            .unwrap_or(Value::ANY);
        if let Some(slot) = self.known.get_mut(index(id)) {
            *slot = Some(value);
        }
        value
    }

    /// `None` if nothing is known. The operands of a vector are vectors, those of a scalar scalars,
    /// unless it says otherwise.
    fn evaluate(&mut self, id: u32, depth: u32) -> Option<Value> {
        let (opcode, operands) = self.made(id)?;
        let (&ty, rest) = (operands.first()?, operands.get(2..)?);
        // Neither a structure, nor a matrix, nor a boolean.
        let kind = self.ty(ty)?;
        Some(match (opcode, rest) {
            (op::CONSTANT, &[bits]) => Value::splat(match kind {
                Type::Float => {
                    let value = f32::from_bits(bits).into();
                    // It may be flushed to zero.
                    Range::rounded(value, value, value.is_nan())
                }
                Type::Int { signed: true } => Range::exact(bits.cast_signed().into()),
                Type::Int { signed: false } => Range::exact(bits.into()),
                Type::Vector(..) => return None,
            }),
            (op::CONSTANT_NULL, []) => Value::splat(Range::exact(0.0)),
            (op::CONSTANT_COMPOSITE | op::COMPOSITE_CONSTRUCT, parts) => {
                let mut all = Vec::with_capacity(4);
                for part in parts.iter().take(4) {
                    let width = self.width(*part)?;
                    let value = self.value(*part, depth);
                    all.extend((0..width).map(|i| value.part(i)));
                }
                Value::collect(all)
            }
            (op::LOAD, &[pointer, ..]) => self.load(pointer, depth)?,
            // A vector's one index. A matrix or a structure has no value.
            (op::COMPOSITE_EXTRACT, &[from, at]) => Value::splat(self.value(from, depth).part(at)),
            (op::VECTOR_SHUFFLE, &[a, b, ref picks @ ..]) => {
                let width = self.width(a)?;
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                Value::collect(picks.iter().map(|&i| match i.checked_sub(width) {
                    None => a.part(i),
                    Some(i) => b.part(i),
                }))
            }
            (op::S_TO_F | op::U_TO_F, &[from]) => {
                let whole = self.whole(*self.made(from)?.1.first()?);
                // The instruction says how to read the integer, whatever its type.
                if (whole.low < 0.0) != (opcode == op::S_TO_F) {
                    return None;
                }
                self.value(from, depth).map(|r| {
                    let r = if r.nan { whole } else { r };
                    Range::rounded(r.low, r.high, r.nan)
                })
            }
            (op::BITWISE_AND, &[a, b]) => {
                let whole = self.whole(ty);
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                // With a number that is not negative the result is none either, and not larger. The
                // two need not have one sign: from 2^31 on an unsigned one is no such number here.
                a.zip(b, |a, b| {
                    let limit = [a, b]
                        .into_iter()
                        .filter(|r| r.low >= 0.0)
                        .fold(f64::INFINITY, |least, r| least.min(r.high));
                    if limit > whole.high {
                        return whole;
                    }
                    Range {
                        low: 0.0,
                        high: limit,
                        nan: false,
                    }
                })
            }
            (op::F_NEGATE, &[a]) => self.value(a, depth).map(Range::negated),
            (op::F_ADD, &[a, b]) => {
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                a.zip(b, Range::plus)
            }
            (op::F_SUB, &[a, b]) => {
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                a.zip(b, |a, b| a.plus(b.negated()))
            }
            // The scalar of the second has its range in each part.
            (op::F_MUL | op::VECTOR_TIMES_SCALAR, &[a, b]) => {
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                a.zip(b, Range::times)
            }
            (op::SELECT, &[_, a, b]) => {
                let (a, b) = (self.value(a, depth), self.value(b, depth));
                a.zip(b, Range::hull)
            }
            (op::EXT_INST, &[_, function, ref arguments @ ..]) => {
                self.function(id, function, arguments, depth)?
            }
            // An integer of any other origin is one of its type.
            _ => {
                let whole = self.whole(ty);
                if whole.nan {
                    return None;
                }
                Value::splat(whole)
            }
        })
    }

    fn function(&mut self, id: u32, function: u32, operands: &[u32], depth: u32) -> Option<Value> {
        let mut values = operands.iter().map(|o| self.value(*o, depth));
        let (a, b, c) = (values.next()?, values.next(), values.next());
        drop(values);
        let nan = |values: &[Value]| {
            let width = self.width(id).unwrap_or(4);
            (0..width).any(|i| values.iter().any(|v| v.part(i).nan))
        };
        let (value, defined) = match (function, b, c) {
            // Each device may round a half its own way.
            (glsl::ROUND, None, _) => (
                a.map(|r| Range {
                    low: r.low.floor(),
                    high: r.high.ceil(),
                    nan: r.nan,
                }),
                true,
            ),
            (glsl::ROUND_EVEN, None, _) => (a.map(|r| r.step(f64::round_ties_even)), true),
            (glsl::TRUNC, None, _) => (a.map(|r| r.step(f64::trunc)), true),
            (glsl::FLOOR, None, _) => (a.map(|r| r.step(f64::floor)), true),
            (glsl::CEIL, None, _) => (a.map(|r| r.step(f64::ceil)), true),
            (glsl::F_ABS, None, _) => (a.map(Range::abs), true),
            (glsl::F_MIN | glsl::N_MIN, Some(b), None) => (
                a.zip(b, Range::min),
                function == glsl::N_MIN || !nan(&[a, b]),
            ),
            (glsl::F_MAX | glsl::N_MAX, Some(b), None) => (
                a.zip(b, Range::max),
                function == glsl::N_MAX || !nan(&[a, b]),
            ),
            (glsl::F_CLAMP | glsl::N_CLAMP, Some(b), Some(c)) => {
                let mut value = a;
                for ((part, least), most) in value.parts.iter_mut().zip(b.parts).zip(c.parts) {
                    *part = part.clamp(least, most);
                }
                (value, function == glsl::N_CLAMP || !nan(&[a, b, c]))
            }
            _ => return None,
        };
        if !defined {
            if speed::on("proofs-without-nclamp") {
                return None;
            }
            self.assumed.insert(id);
        }
        Some(value)
    }

    fn load(&mut self, pointer: u32, depth: u32) -> Option<Value> {
        let (op::VARIABLE, &[_, _, class, ref first @ ..]) = self.made(pointer)? else {
            return None;
        };
        if class == INPUT && self.fragment == Some(pointer) {
            return Some(Value::collect([FRAGMENT, FRAGMENT]));
        }
        let variable = *self.variables.get(index(pointer))?;
        if !matches!(class, PRIVATE | IN_FUNCTION) || variable.unknown {
            return None;
        }
        // Without a first value a load may find anything.
        let first = self.value(*first.first()?, depth);
        Some(match variable.stored {
            Some(stored) => {
                let stored = self.value(stored, depth);
                first.zip(stored, Range::hull)
            }
            None => first,
        })
    }

    /// The marked functions that the range of `id` leans on, and perhaps more. What was `seen` for
    /// another range is not looked at again.
    fn leans_on(&self, id: u32, seen: &mut HashSet<u32>, out: &mut HashSet<u32>) {
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if self.assumed.contains(&id) {
                out.insert(id);
            }
            if let Some((opcode, operands)) = self.made(id) {
                pending.extend(ids(opcode, operands));
            }
            if let Some(stored) = self.variables.get(index(id)).and_then(|v| v.stored) {
                pending.push(stored);
            }
        }
    }
}

/// The parts of the guard in front of a conversion.
struct Guard {
    clamp: u32,
    /// The value, or what the test for a NaN gives, whose words are listed.
    clamped: u32,
    bare: u32,
    test: Vec<u32>,
}

fn guard(proof: &Proof<'_>, operand: u32) -> Option<Guard> {
    // The outermost clamp is always the one naga puts in front.
    let (op::EXT_INST, &[_, clamp, _, glsl::F_CLAMP, clamped, _, _]) = proof.made(operand)? else {
        return None;
    };
    let test = || {
        let (op::SELECT, &[_, select, condition, _, value]) = proof.made(clamped)? else {
            return None;
        };
        let (op::U_GREATER_THAN, &[_, _, magnitude, _]) = proof.made(condition)? else {
            return None;
        };
        let (op::BITWISE_AND, &[_, _, bits, _]) = proof.made(magnitude)? else {
            return None;
        };
        let (op::BITCAST, &[_, _, of]) = proof.made(bits)? else {
            return None;
        };
        (of == value).then(|| (value, vec![select, condition, magnitude, bits]))
    };
    let (bare, test) = test().unwrap_or((clamped, Vec::new()));
    Some(Guard {
        clamp,
        clamped,
        bare,
        test,
    })
}

/// Takes the guards away that provably do nothing.
pub(super) fn apply(words: &mut Vec<u32>) {
    if speed::on("every-conversion-guarded") {
        return;
    }
    let mut proof = Proof::new(words);
    // What a conversion or a clamp gets as its operand, by the id of its result.
    let mut operands: Vec<(u32, u32)> = Vec::new();
    let (mut seen, mut defined) = (HashSet::new(), HashSet::new());
    let mut idle = Vec::new();
    for (opcode, args) in instructions(words) {
        let (op::F_TO_U | op::F_TO_S, &[_, result, operand]) = (opcode, args) else {
            continue;
        };
        let Some(guard) = guard(&proof, operand) else {
            continue;
        };
        let Some(width) = proof.width(guard.bare) else {
            continue;
        };
        let value = proof.value(guard.bare, DEPTH);
        let all = |f: &dyn Fn(Range) -> bool| (0..width).all(|i| f(value.part(i)));
        let fits = all(&|r| r.fits(opcode == op::F_TO_S));
        let number = all(&|r| !r.nan);
        match (fits, number) {
            (false, false) => continue,
            (true, true) => {
                operands.push((result, guard.bare));
                idle.push(guard.clamp);
                idle.extend(guard.test);
            }
            // The test gives zero, which fits.
            (true, false) => {
                operands.push((result, guard.clamped));
                idle.push(guard.clamp);
            }
            (false, true) => {
                operands.push((guard.clamp, guard.bare));
                idle.extend(guard.test);
            }
        }
        proof.leans_on(guard.bare, &mut seen, &mut defined);
    }
    if operands.is_empty() {
        return;
    }
    rebuild(words, &operands, &defined, &idle);
}

fn rebuild(words: &mut Vec<u32>, operands: &[(u32, u32)], defined: &HashSet<u32>, idle: &[u32]) {
    let new: std::collections::HashMap<u32, u32> = operands.iter().copied().collect();
    let mut at = 5usize;
    let mut uses = std::collections::HashMap::new();
    let mut body = false;
    while let Some(first) = words.get(at).copied() {
        let length = index(first >> 16).max(1);
        #[expect(clippy::cast_possible_truncation, reason = "the lower half")]
        let opcode = first as u16;
        let end = at.saturating_add(length);
        let Some(args) = words.get_mut(at.saturating_add(1)..end) else {
            return;
        };
        match (opcode, &mut *args) {
            (op::F_TO_U | op::F_TO_S, [_, result, operand]) => {
                if let Some(id) = new.get(result) {
                    *operand = *id;
                }
            }
            (op::EXT_INST, [_, result, _, function, operand, ..]) => {
                if let Some(id) = new.get(result) {
                    *operand = *id;
                }
                if defined.contains(result) {
                    *function = match *function {
                        glsl::F_MIN => glsl::N_MIN,
                        glsl::F_MAX => glsl::N_MAX,
                        glsl::F_CLAMP => glsl::N_CLAMP,
                        other => other,
                    };
                }
            }
            _ => {}
        }
        body |= opcode == op::FUNCTION;
        if body {
            let own = args.get(1).copied().filter(|_| makes(opcode));
            for id in ids(opcode, args) {
                if Some(*id) != own {
                    let count: &mut u32 = uses.entry(*id).or_default();
                    *count = count.saturating_add(1);
                }
            }
        }
        at = end;
    }
    // What is left of the guards goes, from the last word of each to its first, if nothing reads it.
    let mut gone = HashSet::new();
    let proof = Proof::new(words);
    for id in idle {
        if uses.get(id).copied().unwrap_or(0) > 0 {
            continue;
        }
        gone.insert(*id);
        if let Some((opcode, args)) = proof.made(*id) {
            for operand in ids(opcode, args).iter().filter(|o| *o != id) {
                if let Some(count) = uses.get_mut(operand) {
                    *count = count.saturating_sub(1);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(words.len());
    out.extend(words.iter().take(5));
    let mut rest = words.get(5..).unwrap_or(&[]);
    while let Some(first) = rest.first() {
        let Some((instruction, tail)) = rest.split_at_checked(index(first >> 16).max(1)) else {
            return;
        };
        rest = tail;
        #[expect(clippy::cast_possible_truncation, reason = "the lower half")]
        let opcode = *first as u16;
        let result = instruction.get(2).filter(|_| makes(opcode));
        if !result.is_some_and(|id| gone.contains(id)) {
            out.extend_from_slice(instruction);
        }
    }
    *words = out;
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
    use crate::{AdmittedModule, BufferGuard, Guards, ImageLoadGuard};

    /// What is left of the guards in front of the conversions of a WGSL fragment shader: how many
    /// clamps, how many tests for a NaN.
    fn left(body: &str) -> (usize, usize) {
        let source = format!(
            "struct U {{ f: vec4<f32>, u: vec4<u32>, i: vec4<i32> }}
             @group(0) @binding(0) var<uniform> u: U;
             @group(0) @binding(1) var t: texture_2d<f32>;
             var<private> once: f32;
             var<private> twice: f32;
             fn pick(v: f32) -> f32 {{ return v; }}
             fn poke(p: ptr<function, f32>) {{ *p = 1e20; }}
             @fragment fn main(@builtin(position) at: vec4<f32>, @location(0) v: vec4<f32>)
                 -> @location(0) vec4<f32> {{
                 {body}
                 return vec4<f32>(out);
             }}"
        );
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let guards = Guards::new(ImageLoadGuard::Zero, BufferGuard::Clamp);
        let admitted = AdmittedModule::with_guards(&module, guards).unwrap();
        let words = admitted.modules().next().unwrap();
        let proof = Proof::new(words);
        let mut left = (0, 0);
        let mut conversions = 0;
        for (opcode, args) in instructions(words) {
            if matches!(opcode, op::F_TO_S | op::F_TO_U) {
                conversions += 1;
                let clamped = guard(&proof, args[2]);
                left.0 += usize::from(clamped.is_some());
                let tested = clamped.map_or(args[2], |g| g.clamped);
                let is_test = matches!(proof.made(tested), Some((op::SELECT, a))
                    if matches!(proof.made(a[2]), Some((op::U_GREATER_THAN, _))));
                left.1 += usize::from(is_test);
            }
        }
        assert!(conversions > 0, "{body}");
        left
    }

    /// Each rule with a proof that holds, and one that fails for one step more.
    #[test]
    fn each_rule_holds_and_breaks() {
        const NONE: (usize, usize) = (0, 0);
        const BOTH: (usize, usize) = (1, 1);
        const CLAMP: (usize, usize) = (1, 0);
        const TEST: (usize, usize) = (0, 1);
        let u = |e: &str| left(&format!("let out = f32(u32({e}));"));
        let i = |e: &str| left(&format!("let out = f32(i32({e}));"));
        // Where the fragment is, and what WebGPU calls its depth and 1 / w.
        assert_eq!(u("at.x"), NONE);
        assert_eq!(i("at.y"), NONE);
        assert_eq!(u("at.z"), BOTH);
        assert_eq!(i("at.w"), BOTH);
        assert_eq!(i("v.x"), BOTH);
        assert_eq!(left("let p = vec2<i32>(at.xy); let out = f32(p.x);"), NONE);
        assert_eq!(left("let p = vec2<i32>(at.yz); let out = f32(p.x);"), BOTH);
        assert_eq!(
            left("let p = vec2<u32>(at.xyz.yx); let out = f32(p.x);"),
            NONE
        );
        assert_eq!(
            left("let p = vec2<i32>(vec2(at.x, v.x)); let out = f32(p.x);"),
            BOTH
        );
        assert_eq!(
            left("let p = vec2<i32>(vec2(at.x, 7.0)); let out = f32(p.x);"),
            NONE
        );
        // Sums, differences, products; the sign; the end of each integer.
        assert_eq!(u("at.x + 1.0"), NONE);
        assert_eq!(u("at.x - 1.0"), CLAMP);
        assert_eq!(i("at.x - 1.0"), NONE);
        assert_eq!(i("-at.x"), NONE);
        assert_eq!(u("-at.x"), CLAMP);
        assert_eq!(i("at.x * 127.0"), NONE);
        assert_eq!(i("at.x * 128.0"), CLAMP);
        assert_eq!(u("abs(at.x) * 255.0"), NONE);
        assert_eq!(u("abs(at.x) * 256.0"), CLAMP);
        assert_eq!(
            left("let p = vec2<i32>(at.xy * 127.0); let out = f32(p.x);"),
            NONE
        );
        assert_eq!(
            left("let p = vec2<i32>(at.xy * 128.0); let out = f32(p.x);"),
            CLAMP
        );
        // Zero times infinity, and one infinity less another.
        assert_eq!(i("at.x * 1e30 * 1e30"), CLAMP);
        assert_eq!(i("at.x * 1e30 * 1e30 * 0.0"), TEST);
        assert_eq!(i("at.x * 1e30 * 1e30 - at.y * 1e30 * 1e30"), BOTH);
        assert_eq!(i("at.x * 1e30 * 1e30 + 1.0"), CLAMP);
        // Whole numbers.
        for f in ["floor", "ceil", "trunc", "round", "abs"] {
            assert_eq!(i(&format!("{f}(at.x)")), NONE, "{f}");
            assert_eq!(i(&format!("{f}(v.x)")), BOTH, "{f}");
        }
        assert_eq!(u("floor(at.x)"), CLAMP);
        assert_eq!(u("trunc(at.x)"), NONE);
        assert_eq!(u("abs(at.x - 9.0)"), NONE);
        // A clamp proves something of what may be a NaN, unless its own ends are not known.
        assert_eq!(u("round(saturate(v.x) * 16777215.0)"), NONE);
        assert_eq!(u("saturate(v.x) * 4290772991.0"), NONE);
        assert_eq!(u("saturate(v.x) * 4294967296.0"), CLAMP);
        assert_eq!(i("clamp(v.x, -5.0, 5.0)"), NONE);
        assert_eq!(u("clamp(v.x, -5.0, 5.0)"), CLAMP);
        assert_eq!(i("clamp(v.x, 0.0, u.f.x)"), BOTH);
        assert_eq!(i("clamp(v.x, u.f.x, 5.0)"), BOTH);
        assert_eq!(i("max(v.x, 0.0)"), CLAMP);
        assert_eq!(i("min(max(v.x, 0.0), 9.0)"), NONE);
        assert_eq!(i("min(max(v.x, 0.0), u.f.x)"), CLAMP);
        assert_eq!(i("min(v.x, u.f.x)"), BOTH);
        // From integers.
        assert_eq!(i("f32(u.i.x)"), CLAMP);
        assert_eq!(u("f32(u.u.x)"), CLAMP);
        assert_eq!(u("f32(u.u.x & 255u) * 9.0"), NONE);
        assert_eq!(i("f32(u.i.x & 255)"), NONE);
        assert_eq!(u("f32(u.i.x & -2)"), CLAMP);
        assert_eq!(i("f32(u.u.x)"), CLAMP);
        // Either of two.
        assert_eq!(i("select(at.x, 4.0, v.x > 1.0)"), NONE);
        assert_eq!(i("select(at.x, v.y, v.x > 1.0)"), BOTH);
        // What the shader reads, is told or computes in a way not listed.
        assert_eq!(i("u.f.x"), BOTH);
        assert_eq!(i("textureLoad(t, vec2(0), 0).x"), BOTH);
        assert_eq!(i("at.x / 2.0"), BOTH);
        assert_eq!(i("sqrt(at.x)"), BOTH);
        assert_eq!(i("pick(at.x)"), BOTH);
    }

    #[test]
    fn a_variable_counts_if_it_is_stored_once() {
        const NONE: (usize, usize) = (0, 0);
        const BOTH: (usize, usize) = (1, 1);
        let end = "let out = f32(i32(once));";
        assert_eq!(left(&format!("once = at.x; {end}")), NONE);
        // Before the store there is the first value.
        assert_eq!(
            left("let n = i32(once); once = at.x; let out = f32(n);"),
            NONE
        );
        assert_eq!(left(&format!("once = at.x; once = v.x; {end}")), BOTH);
        assert_eq!(left(&format!("once = v.x; {end}")), BOTH);
        assert_eq!(
            left(&format!("if v.x > 1.0 {{ once = at.x; }} {end}")),
            NONE
        );
        // Two stores are too many, even of what fits.
        assert_eq!(
            left("twice = 1.0; twice = 2.0; let out = f32(i32(twice));"),
            BOTH
        );
        // It leads back to itself.
        let grows = "for (var n = 0; n < 9; n++) { once = once * 9.0 + 1.0; }";
        assert_eq!(left(&format!("{grows} {end}")), BOTH);
        // Seen by a function, or in parts.
        assert_eq!(left("var a = 1.0; poke(&a); let out = f32(i32(a));"), BOTH);
        assert_eq!(
            left("var a = vec2(1.0); a.x = v.x; let out = f32(i32(a.x));"),
            BOTH
        );
    }

    #[test]
    fn ranges_end_where_the_integers_do() {
        let to = |low, high| Range {
            low,
            high,
            nan: false,
        };
        assert!(to(-0.96875, 1.0).fits(false));
        assert!(!to(-1.0, 1.0).fits(false));
        assert!(to(0.0, 4_290_772_992.0).fits(false));
        assert!(!to(0.0, 4_290_773_248.0).fits(false));
        assert!(to(-2_145_386_496.0, 2_145_386_496.0).fits(true));
        assert!(!to(0.0, 2_145_386_624.0).fits(true));
        assert!(!to(-2_145_386_624.0, 0.0).fits(true));
        assert!(!to(0.0, f64::INFINITY).fits(true));
        // 2^24 + 1 is no float: it is 2^24 or 2^24 + 2.
        let above = to(16_777_216.0, 16_777_216.0).plus(Range::exact(1.0));
        assert_eq!((above.low, above.high), (16_777_216.0, 16_777_218.0));
        // The largest integers become the powers of two after them.
        let all = Range::rounded(-2_147_483_648.0, 2_147_483_647.0, false);
        assert_eq!((all.low, all.high), (-2_147_483_648.0, 2_147_483_648.0));
        assert_eq!(
            Range::exact(4_294_967_295.0).times(Range::exact(1.0)).high,
            4_294_967_296.0
        );
        // A product that fits a float is exact.
        let exact = to(0.0, 1.0).times(Range::exact(16_777_215.0));
        assert_eq!((exact.low, exact.high), (0.0, 16_777_215.0));
        // A sum that 64 bits do not hold either.
        assert!(sum(1.0, 1e-30) > 1.0);
        assert_eq!(sum(1.0, 2.0), 3.0);
        // What is too small may be zero.
        assert_eq!(Range::rounded(1e-39, 1.0, false).low, 0.0);
        assert_eq!(Range::rounded(-1.0, -1e-39, false).high, 0.0);
    }

    /// xorshift64*.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() >> 33) as usize % n
        }
        fn float(&mut self) -> f32 {
            const SOME: [f32; 18] = [
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                -0.5,
                1.5,
                2.5,
                255.0,
                16_777_215.0,
                16_777_216.0,
                2_147_483_648.0,
                4_294_967_296.0,
                1e30,
                f32::MAX,
                f32::INFINITY,
                f32::NAN,
                1e-39,
            ];
            match self.below(4) {
                0 => f32::from_bits(self.next() as u32),
                1 => (self.next() as u32 as f32) / 4096.0 - 500_000.0,
                _ => SOME[self.below(SOME.len())] * if self.below(2) == 0 { 1.0 } else { -1.0 },
            }
        }
        /// One of the results a device may give for a number.
        fn round(&mut self, exact: f64) -> f32 {
            if exact.is_nan() || exact.is_infinite() {
                return exact as f32;
            }
            let near = exact as f32;
            let other = if f64::from(near) > exact {
                near.next_down()
            } else if f64::from(near) < exact {
                near.next_up()
            } else {
                near
            };
            let picked = if self.below(2) == 0 { near } else { other };
            if picked.is_subnormal() && self.below(2) == 0 {
                0.0
            } else {
                picked
            }
        }
    }

    const FLOAT: u32 = 1;
    const UINT: u32 = 2;
    const SINT: u32 = 3;
    const BOOL: u32 = 4;
    /// Neither made by an instruction the proof knows nor given a value here.
    const UNKNOWN: u16 = 1;

    /// Random functions of random numbers, on the CPU: each value must lie in the range claimed for it.
    #[test]
    fn values_lie_in_the_range_claimed() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let (mut claims, mut fitting) = (0u32, 0u32);
        for _ in 0..3000 {
            let mut words = vec![0x0723_0203, 0x0001_0400, 0, 0, 0];
            let mut put = |opcode: u16, args: &[u32]| {
                words.push(((args.len() as u32 + 1) << 16) | u32::from(opcode));
                words.extend(args);
            };
            put(op::TYPE_FLOAT, &[FLOAT, 32]);
            put(op::TYPE_INT, &[UINT, 32, 0]);
            put(op::TYPE_INT, &[SINT, 32, 1]);
            put(20, &[BOOL]);
            // Opcode and operands after the type and the result; the type is one of floats or integers.
            let mut made: Vec<(u32, u16, Vec<u32>)> = Vec::new();
            for at in 0..30usize {
                let id = 10 + at as u32;
                let of = |random: &mut Random, float: bool, made: &[(u32, u16, Vec<u32>)]| {
                    let fit: Vec<u32> = (0..made.len())
                        .filter(|i| (made[*i].0 == FLOAT) == float)
                        .map(|i| 10 + i as u32)
                        .collect();
                    fit[random.below(fit.len())]
                };
                let next = if at < 8 {
                    match at {
                        0..4 => (FLOAT, op::CONSTANT, vec![random.float().to_bits()]),
                        4 | 5 => (FLOAT, UNKNOWN, vec![]),
                        6 => (
                            UINT,
                            op::CONSTANT,
                            vec![random.next() as u32 >> random.below(32)],
                        ),
                        _ => (SINT, op::CONSTANT, vec![random.next() as u32]),
                    }
                } else {
                    let [a, b, c] = [(); 3].map(|()| of(&mut random, true, &made));
                    let [i, j] = [(); 2].map(|()| of(&mut random, false, &made));
                    let ty = made[i as usize - 10].0;
                    match random.below(15) {
                        0 | 1 => (FLOAT, op::F_ADD, vec![a, b]),
                        2 => (FLOAT, op::F_SUB, vec![a, b]),
                        3 | 4 => (FLOAT, op::F_MUL, vec![a, b]),
                        5 => (FLOAT, op::F_NEGATE, vec![a]),
                        6 => (FLOAT, op::SELECT, vec![a, b, c]),
                        7 => (ty, op::BITWISE_AND, vec![i, j]),
                        8 => {
                            let opcode = if ty == SINT { op::S_TO_F } else { op::U_TO_F };
                            (FLOAT, opcode, vec![i])
                        }
                        9 | 10 => (FLOAT, op::EXT_INST, vec![0, glsl::F_CLAMP, a, b, c]),
                        11 => (FLOAT, op::EXT_INST, vec![0, glsl::F_MIN, a, b]),
                        12 => (FLOAT, op::EXT_INST, vec![0, glsl::F_MAX, a, b]),
                        _ => {
                            let one = [
                                glsl::ROUND,
                                glsl::ROUND_EVEN,
                                glsl::TRUNC,
                                glsl::FLOOR,
                                glsl::CEIL,
                                glsl::F_ABS,
                            ][random.below(6)];
                            (FLOAT, op::EXT_INST, vec![0, one, a])
                        }
                    }
                };
                let mut args = vec![next.0, id];
                args.extend(&next.2);
                put(next.1, &args);
                made.push(next);
            }
            words[3] = 10 + made.len() as u32;
            let mut proof = Proof::new(&words);
            let ranges: Vec<Range> = (0..made.len())
                .map(|i| proof.value(10 + i as u32, DEPTH).part(0))
                .collect();
            for _ in 0..20 {
                let mut values: Vec<f64> = Vec::new();
                for (i, (ty, opcode, args)) in made.iter().enumerate() {
                    let get = |n: usize| values[args[n] as usize - 10];
                    let float = |n: usize| get(n) as f32;
                    let value: f64 = match *opcode {
                        op::CONSTANT if *ty == FLOAT => f32::from_bits(args[0]).into(),
                        op::CONSTANT if *ty == SINT => args[0].cast_signed().into(),
                        op::CONSTANT => args[0].into(),
                        UNKNOWN => random.float().into(),
                        op::F_ADD => random.round(get(0) + get(1)).into(),
                        op::F_SUB => random.round(get(0) - get(1)).into(),
                        op::F_MUL => random.round(get(0) * get(1)).into(),
                        op::F_NEGATE => -get(0),
                        op::SELECT => get(1 + random.below(2)),
                        op::S_TO_F | op::U_TO_F => random.round(get(0)).into(),
                        op::BITWISE_AND => {
                            let both = get(0) as i64 as u32 & get(1) as i64 as u32;
                            if *ty == SINT {
                                both.cast_signed().into()
                            } else {
                                both.into()
                            }
                        }
                        _ => {
                            let read = 2..args.len();
                            let nan = read.clone().any(|n| get(n).is_nan());
                            let kept = proof.assumed.contains(&(10 + i as u32));
                            match args[1] {
                                // Undefined, unless the proof has it replaced.
                                glsl::F_CLAMP | glsl::F_MIN | glsl::F_MAX if nan && !kept => {
                                    random.float().into()
                                }
                                // Rust's `min` and `max` are `NMin` and `NMax`.
                                glsl::F_CLAMP if get(3) > get(4) => random.float().into(),
                                glsl::F_CLAMP => float(2).max(float(3)).min(float(4)).into(),
                                glsl::F_MIN => float(2).min(float(3)).into(),
                                glsl::F_MAX => float(2).max(float(3)).into(),
                                glsl::ROUND if random.below(2) == 0 => get(2).round(),
                                glsl::ROUND | glsl::ROUND_EVEN => get(2).round_ties_even(),
                                glsl::TRUNC => get(2).trunc(),
                                glsl::FLOOR => get(2).floor(),
                                glsl::CEIL => get(2).ceil(),
                                _ => get(2).abs(),
                            }
                        }
                    };
                    let range = ranges[i];
                    let holds = if value.is_nan() {
                        range.nan
                    } else {
                        range.low <= value && value <= range.high
                    };
                    assert!(holds, "{value} of {range:?}: {i} of {made:?}, {values:?}");
                    claims += u32::from(!range.nan && !range.infinite());
                    fitting += u32::from(!range.nan && range.fits(true));
                    values.push(value);
                }
            }
        }
        // The proofs say something.
        assert!(claims > 500_000 && fitting > 300_000, "{claims} {fitting}");
    }
}
