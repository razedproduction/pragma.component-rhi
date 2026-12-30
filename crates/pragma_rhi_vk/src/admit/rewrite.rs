//! The subset, and the rewrite that leaves no expression with an undefined result.
//!
//! Both are one walk: every type, expression and statement is matched against what is allowed,
//! and anything else is refused, so a construct a later naga adds is outside the subset until
//! someone lists it here.
//!
//! The rewrite adds what naga's writer leaves open:
//!
//! - a shift by the operand's width or more is poison in SPIR-V: the count is masked to 5 bits,
//!   as WGSL defines it;
//! - `OpConvertFToS` and `OpConvertFToU` of a value out of range is undefined behaviour: naga
//!   clamps with `FClamp`, whose result for a NaN is undefined, so a NaN becomes zero first.
//!   The test for it reads the bits, because `x != x` may be folded away;
//! - where the device checks texel loads itself ([`ImageLoadGuard::Device`]), it does not vouch
//!   for the mip level, whose texels are poison if it does not exist: such a load goes to a
//!   coordinate outside level zero instead, which reads zero. The sample of a multisampled
//!   texture gets the same check, because the feature speaks of the dimensions of the view
//!   alone. A level or a sample that is constant zero always exists and costs nothing.
//!
//! It also corrects what naga's validator lets through and its writer gets wrong
//! (found by `mutants.rs` of the facade):
//!
//! - a `switch` whose cases fall through after an empty case would run the wrong case: the
//!   empty case gets a body;
//! - a barrier over no memory becomes one over workgroup memory, which is stronger;
//! - a vector composed of a named constant vector is composed of its components;
//! - a texel load that naga clamps gets signed coordinates of the same bits, because naga
//!   subtracts a signed one from the size, whatever the coordinates are;
//! - an array whose elements overlap, a constant vector that would need the same decomposition,
//!   and a loop whose continuing block reads a value that a `continue` skipped, or discards,
//!   are refused;
//! - `a != b` of floats, which is true for a NaN, becomes `!(a == b)`: naga writes the
//!   ordered comparison, which is false for one (DECISIONS.md #107).
//!
//! A loop that [`loops`] does not prove to end gets a counter that ends it.
//!
//! An array in workgroup memory also gets a type of its own, so that [`super::finish`] can
//! drop the layout decorations Vulkan refuses there.

use std::collections::BTreeMap;

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal,
    LocalVariable, Module, Range, ScalarKind, Span, Statement, SwitchCase, Type, TypeInner,
    UnaryOperator, VectorSize,
};

use super::{
    BufferGuard, Guards, ImageLoadGuard, MAX_EXPANDED, MAX_VARIABLE, MAX_VARIABLES, Rejection,
    loops, refuse,
};

const INTERNAL: &str = "the module refers to something it does not contain";

/// The rules that need no validated module; run before validation, because naga's own words
/// for the same defects do not name a rule.
pub(super) fn subset(module: &Module) -> Result<(), Rejection> {
    if !module.overrides.is_empty() {
        return refuse("specialization-constant", "specialization constants");
    }
    for (_, ty) in module.types.iter() {
        check_type(&ty.inner)?;
        check_layout(module, &ty.inner)?;
    }
    for (_, expr) in module.global_expressions.iter() {
        match expr {
            Expression::Compose { ty, components }
                if module
                    .types
                    .get_handle(*ty)
                    .is_ok_and(|ty| matches!(ty.inner, TypeInner::Vector { .. }))
                    && components.iter().any(|c| is_constant_vector(module, *c)) =>
            {
                return refuse(
                    "constant-expression",
                    "a constant vector made of another named constant vector",
                );
            }
            Expression::Literal(literal) => check_literal(*literal)?,
            Expression::Constant(_)
            | Expression::ZeroValue(_)
            | Expression::Compose { .. }
            | Expression::Splat { .. } => {}
            _ => return refuse("constant-expression", "a constant that is computed"),
        }
    }
    for (_, var) in module.global_variables.iter() {
        match var.space {
            AddressSpace::Uniform
            | AddressSpace::Storage { .. }
            | AddressSpace::Handle
            | AddressSpace::WorkGroup
            | AddressSpace::Private => {}
            AddressSpace::Immediate => return refuse("push-constants", "push constants"),
            _ => return refuse("address-space", format!("{:?} memory", var.space)),
        }
    }
    for entry in &module.entry_points {
        check_depth_mode(module, entry)?;
    }
    Ok(())
}

/// A promise about the depth a fragment stage writes needs a depth that it writes
/// (VUID-StandaloneSpirv-DepthLess and its kind). The other modes are outside the subset.
fn check_depth_mode(module: &Module, entry: &naga::EntryPoint) -> Result<(), Rejection> {
    use naga::{BuiltIn, ConservativeDepth as Depth, EarlyDepthTest as Mode};
    let written = match entry.early_depth_test {
        None => return Ok(()),
        Some(Mode::Allow {
            conservative: Depth::LessEqual | Depth::GreaterEqual,
        }) => {
            let is_depth = |binding: &Option<naga::Binding>| {
                matches!(binding, Some(naga::Binding::BuiltIn(BuiltIn::FragDepth)))
            };
            entry.function.result.as_ref().is_some_and(|result| {
                is_depth(&result.binding)
                    || module.types.get_handle(result.ty).is_ok_and(|ty| {
                        matches!(&ty.inner, TypeInner::Struct { members, .. }
                            if members.iter().any(|member| is_depth(&member.binding)))
                    })
            })
        }
        Some(_) => false,
    };
    if written {
        return Ok(());
    }
    refuse(
        "depth-mode",
        "early fragment tests, an unchanged depth, or a bound on a depth that is not written",
    )
}

pub(super) fn rewrite(
    module: &Module,
    info: &naga::valid::ModuleInfo,
    guards: Guards,
) -> Result<Module, Rejection> {
    check_expansion(module)?;
    let mut memory = 0u32;
    let mut out = module.clone();
    out.functions = Arena::new();
    for (_, var) in module.global_variables.iter() {
        if var.space == AddressSpace::Private {
            add_variable(module, var.ty, &mut memory)?;
        }
    }
    // The workgroup arrays that keep their type, by the index of the variable.
    let mut whole = vec![false; module.global_variables.len()];
    // Appended where the module has none, so the handles it knows keep their meaning.
    let counter = out.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(naga::Scalar::U32),
        },
        Span::UNDEFINED,
    );
    for (handle, function) in module.functions.iter() {
        let new = Rewriter::new(
            module,
            function,
            &info[handle],
            guards,
            counter,
            &mut memory,
        )?
        .run(&mut whole)?;
        out.functions.append(new, Span::UNDEFINED);
    }
    for (index, entry) in out.entry_points.iter_mut().enumerate() {
        entry.function = Rewriter::new(
            module,
            &entry.function,
            info.get_entry_point(index),
            guards,
            counter,
            &mut memory,
        )?
        .run(&mut whole)?;
    }
    separate_workgroup_arrays(&mut out, &whole);
    Ok(out)
}

/// Bounds what a driver compiles, which inlines every call: a chain of functions that each
/// call the previous one twice doubles with every link.
fn check_expansion(module: &Module) -> Result<(), Rejection> {
    // Validation proved that a function calls only earlier ones.
    let mut costs: Vec<usize> = Vec::with_capacity(module.functions.len());
    let mut total = 0usize;
    for function in module
        .functions
        .iter()
        .map(|(_, f)| f)
        .chain(module.entry_points.iter().map(|e| &e.function))
    {
        let mut cost = function.expressions.len();
        let mut pending = vec![&function.body];
        while let Some(block) = pending.pop() {
            cost = cost.saturating_add(block.len());
            for statement in block.iter() {
                match statement {
                    Statement::Block(inner) => pending.push(inner),
                    Statement::If { accept, reject, .. } => pending.extend([accept, reject]),
                    Statement::Switch { cases, .. } => {
                        pending.extend(cases.iter().map(|case| &case.body));
                    }
                    Statement::Loop {
                        body, continuing, ..
                    } => pending.extend([body, continuing]),
                    Statement::Call { function, .. } => {
                        let callee = costs.get(function.index()).copied().unwrap_or(usize::MAX);
                        cost = cost.saturating_add(callee);
                    }
                    _ => {}
                }
            }
        }
        costs.push(cost);
        total = total.max(cost);
    }
    if total > MAX_EXPANDED {
        return refuse(
            "expanded-size",
            format!("a function of {total} operations with its calls, at most {MAX_EXPANDED}"),
        );
    }
    Ok(())
}

/// Gives every workgroup array a type no buffer shares: a name makes a naga type distinct.
/// Those that a shader copies whole or passes on keep theirs: the other side has it, too.
fn separate_workgroup_arrays(module: &mut Module, whole: &[bool]) {
    let mut number = 0u32;
    for (handle, var) in module.global_variables.iter_mut() {
        let whole = whole.get(handle.index()).copied().unwrap_or(true);
        if var.space != AddressSpace::WorkGroup || whole {
            continue;
        }
        let Ok(ty) = module.types.get_handle(var.ty) else {
            continue;
        };
        if matches!(ty.inner, TypeInner::Array { .. }) {
            let inner = ty.inner.clone();
            number = number.saturating_add(1);
            var.ty = module.types.insert(
                Type {
                    name: Some(format!("pragma workgroup {number}")),
                    inner,
                },
                Span::UNDEFINED,
            );
        }
    }
}

/// Counts the variables that naga's writer adds. SPIR-V has no index computed at run time into
/// a value, so an array or a matrix with one goes to a variable of its own first, once for each
/// value and function; what is then taken from it is read through that variable.
fn add_spilled(
    module: &Module,
    function: &Function,
    info: &naga::valid::FunctionInfo,
    total: &mut u32,
) -> Result<(), Rejection> {
    let known = |index: Expr| match function.expressions.try_get(index) {
        Ok(Expression::Literal(Literal::I32(index))) => *index >= 0,
        Ok(Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_)) => true,
        _ => false,
    };
    // Whether a value has a variable, and whether it is read from one.
    let mut spilled = vec![false; function.expressions.len()];
    let mut behind = vec![false; function.expressions.len()];
    for (handle, expr) in function.expressions.iter() {
        let (base, index) = match *expr {
            Expression::Access { base, index } => (base, Some(index)),
            Expression::AccessIndex { base, .. } => (base, None),
            _ => continue,
        };
        let ty = info[base].ty.inner_with(&module.types);
        if matches!(
            ty,
            TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. }
        ) {
            continue;
        }
        let mut through = behind.get(base.index()).copied().unwrap_or(false);
        if !through
            && matches!(ty, TypeInner::Array { .. } | TypeInner::Matrix { .. })
            && index.is_some_and(|index| !known(index))
        {
            through = true;
            if let Some(spilled @ false) = spilled.get_mut(base.index()) {
                *spilled = true;
                add_size(ty.try_size(module.to_ctx()), total)?;
            }
        }
        if let Some(behind) = behind.get_mut(handle.index()) {
            *behind = through;
        }
    }
    Ok(())
}

fn add_variable(module: &Module, ty: Handle<Type>, total: &mut u32) -> Result<(), Rejection> {
    let ty = module.types.get_handle(ty).ok();
    add_size(ty.and_then(|ty| ty.inner.try_size(module.to_ctx())), total)
}

fn add_size(size: Option<u32>, total: &mut u32) -> Result<(), Rejection> {
    let size = size.unwrap_or(u32::MAX);
    *total = total.saturating_add(size);
    if size > MAX_VARIABLE || *total > MAX_VARIABLES {
        return refuse(
            "variable-size",
            format!(
                "a variable, or a value indexed at run time, of {size} bytes, {total} in all; at \
                 most {MAX_VARIABLE} and {MAX_VARIABLES}"
            ),
        );
    }
    Ok(())
}

fn check_scalar(scalar: naga::Scalar) -> Result<(), Rejection> {
    match (scalar.kind, scalar.width) {
        (ScalarKind::Bool, _) | (ScalarKind::Sint | ScalarKind::Uint | ScalarKind::Float, 4) => {
            Ok(())
        }
        _ => refuse(
            "scalar-width",
            format!("{:?} of {} bytes", scalar.kind, scalar.width),
        ),
    }
}

fn check_type(ty: &TypeInner) -> Result<(), Rejection> {
    match ty {
        TypeInner::Scalar(scalar)
        | TypeInner::Vector { scalar, .. }
        | TypeInner::Matrix { scalar, .. }
        | TypeInner::Atomic(scalar)
        | TypeInner::ValuePointer { scalar, .. } => check_scalar(*scalar),
        TypeInner::Array {
            size: ArraySize::Constant(_) | ArraySize::Dynamic,
            ..
        }
        | TypeInner::Pointer { .. }
        | TypeInner::Struct { .. }
        | TypeInner::Sampler { .. } => Ok(()),
        TypeInner::Image {
            dim: naga::ImageDimension::D1,
            ..
        }
        | TypeInner::Image {
            dim: naga::ImageDimension::D3,
            arrayed: true,
            ..
        }
        | TypeInner::Image {
            dim: naga::ImageDimension::Cube,
            arrayed: true,
            class: naga::ImageClass::Storage { .. },
        } => refuse(
            "texture-dimension",
            "a one-dimensional texture, an array of 3D textures, or a storage array of cubes",
        ),
        TypeInner::Image { class, .. } => match class {
            naga::ImageClass::Sampled { multi: true, .. }
            | naga::ImageClass::Depth { multi: true }
                if !matches!(
                    ty,
                    TypeInner::Image {
                        dim: naga::ImageDimension::D2,
                        arrayed: false,
                        ..
                    }
                ) =>
            {
                refuse(
                    "multisampled-texture",
                    "a multisampled texture that is not one 2D texture",
                )
            }
            naga::ImageClass::External => refuse("type", "an external texture"),
            _ => Ok(()),
        },
        TypeInner::BindingArray { .. } => refuse("descriptor-array", "an array of descriptors"),
        other => refuse("type", format!("{other:?}")),
    }
}

/// Whether a global expression is a vector that naga's writer cannot take apart.
fn is_constant_vector(module: &Module, expr: Handle<Expression>) -> bool {
    let ty = match module.global_expressions.try_get(expr) {
        Ok(Expression::ZeroValue(ty)) => *ty,
        Ok(Expression::Constant(constant)) => match module.constants.try_get(*constant) {
            Ok(constant) => constant.ty,
            Err(_) => return false,
        },
        _ => return false,
    };
    module
        .types
        .get_handle(ty)
        .is_ok_and(|ty| matches!(ty.inner, TypeInner::Vector { .. }))
}

/// Whether an integer is zero for certain: a literal, or a part of constants put together, as
/// Slang writes `Load(int3(at, 0))`.
fn is_zero(module: &Module, function: &Function, expr: Handle<Expression>) -> bool {
    // An expression refers to earlier ones, so the walk ends; it follows one operand at a time.
    let (mut global, mut at) = (false, expr);
    // The component looked for, once a vector was entered.
    let mut wanted = None;
    loop {
        let arena = if global {
            &module.global_expressions
        } else {
            &function.expressions
        };
        let Ok(expr) = arena.try_get(at) else {
            return false;
        };
        match expr {
            Expression::Literal(Literal::I32(0) | Literal::U32(0)) => return wanted.is_none(),
            // Any part of a zero is one. Its type was validated.
            Expression::ZeroValue(_) => return true,
            Expression::Constant(constant) => match module.constants.try_get(*constant) {
                Ok(constant) => (global, at) = (true, constant.init),
                Err(_) => return false,
            },
            Expression::As {
                expr,
                kind: ScalarKind::Sint | ScalarKind::Uint,
                convert: None | Some(4),
            } => at = *expr,
            Expression::AccessIndex { base, index } if wanted.is_none() => {
                (at, wanted) = (*base, Some(*index));
            }
            Expression::Splat { value, .. } if wanted.is_some() => (at, wanted) = (*value, None),
            Expression::Compose { ty, components } => {
                let Some(mut index) = wanted else {
                    return false;
                };
                let size = module.types.get_handle(*ty).ok();
                let Some(size) = size.and_then(|ty| vector_size(&ty.inner)) else {
                    return false;
                };
                // A vector may be made of shorter ones. Then only its last component is found,
                // which is where Slang puts the level.
                if components.len() != size as usize {
                    if index.saturating_add(1) != size as u32 {
                        return false;
                    }
                    let last = components.len().saturating_sub(1);
                    index = u32::try_from(last).unwrap_or(u32::MAX);
                }
                let Some(component) = components.get(index as usize) else {
                    return false;
                };
                (at, wanted) = (*component, None);
            }
            _ => return false,
        }
    }
}

/// Elements and members may not overlap or leave their array or structure. naga checks neither
/// an array's stride against its element nor the sum of an offset and a size for overflow. A
/// type out of range is left to its validator.
fn check_layout(module: &Module, ty: &TypeInner) -> Result<(), Rejection> {
    let size = |ty: Handle<Type>| {
        module
            .types
            .get_handle(ty)
            .map_or(Some(0), |ty| ty.inner.try_size(module.to_ctx()))
    };
    let fits = match ty {
        TypeInner::Array { base, stride, .. } => size(*base).is_some_and(|size| size <= *stride),
        TypeInner::Struct { members, span } => members.iter().all(|member| {
            size(member.ty)
                .and_then(|size| member.offset.checked_add(size))
                .is_some_and(|end| end <= *span)
        }),
        _ => true,
    };
    if !fits {
        return refuse(
            "type-layout",
            "an array's elements overlap, or a member leaves its structure",
        );
    }
    Ok(())
}

fn check_literal(literal: Literal) -> Result<(), Rejection> {
    match literal {
        Literal::F32(_) | Literal::U32(_) | Literal::I32(_) | Literal::Bool(_) => Ok(()),
        _ => refuse("scalar-width", format!("{literal:?}")),
    }
}

/// Where an old expression's replacement starts (what was inserted for it included) and is.
#[derive(Clone, Copy)]
struct Place {
    first: Handle<Expression>,
    at: Handle<Expression>,
}

struct Rewriter<'a> {
    module: &'a Module,
    old: &'a Function,
    info: &'a naga::valid::FunctionInfo,
    new: Arena<Expression>,
    places: Vec<Place>,
    /// The operands of each old expression, and those read since the last one was finished.
    operands: Vec<Vec<Handle<Expression>>>,
    read: Vec<Handle<Expression>>,
    /// Old expressions a `continue` may have skipped, by index; empty until there is one.
    skipped: Vec<bool>,
    shift_mask: Handle<Expression>,
    magnitude: Handle<Expression>,
    infinity: Handle<Expression>,
    zero: Handle<Expression>,
    guards: Guards,
    /// For loads whose level or sample the shader has to check, if there are any.
    levels: Option<LevelLiterals>,
    /// The type of a loop's counter, and the counters: variables the function gets.
    counter: Handle<Type>,
    locals: Arena<LocalVariable>,
    /// The numbers that clamps of buffer indices need. A literal may not be a part of what a
    /// statement evaluates, so all stand before the first expression.
    numbers: BTreeMap<u32, Expr>,
}

/// Level zero and a coordinate no image has, signed and unsigned.
struct LevelLiterals {
    zero: [Handle<Expression>; 2],
    outside: [Handle<Expression>; 2],
}

type Expr = Handle<Expression>;

impl<'a> Rewriter<'a> {
    fn new(
        module: &'a Module,
        old: &'a Function,
        info: &'a naga::valid::FunctionInfo,
        guards: Guards,
        counter: Handle<Type>,
        memory: &mut u32,
    ) -> Result<Self, Rejection> {
        for (_, var) in old.local_variables.iter() {
            add_variable(module, var.ty, memory)?;
        }
        add_spilled(module, old, info, memory)?;
        let mut new = Arena::new();
        let mut literal = |l| new.append(Expression::Literal(l), Span::UNDEFINED);
        let (shift_mask, magnitude, infinity, zero) = (
            literal(Literal::U32(31)),
            literal(Literal::U32(0x7fff_ffff)),
            literal(Literal::U32(0x7f80_0000)),
            literal(Literal::F32(0.0)),
        );
        let unknown = |(_, e): (_, &Expression)| {
            matches!(e, Expression::ImageLoad { level: Some(index), .. }
                | Expression::ImageLoad { sample: Some(index), .. }
                if !is_zero(module, old, *index))
        };
        let levels = (guards.loads == ImageLoadGuard::Device
            && old.expressions.iter().any(unknown))
        .then(|| LevelLiterals {
            zero: [literal(Literal::I32(0)), literal(Literal::U32(0))],
            outside: [
                literal(Literal::I32(i32::MAX)),
                literal(Literal::U32(i32::MAX.unsigned_abs())),
            ],
        });
        Ok(Self {
            module,
            old,
            info,
            new,
            places: Vec::with_capacity(old.expressions.len()),
            operands: Vec::with_capacity(old.expressions.len()),
            read: Vec::new(),
            skipped: Vec::new(),
            shift_mask,
            magnitude,
            infinity,
            zero,
            guards,
            levels,
            counter,
            locals: old.local_variables.clone(),
            numbers: BTreeMap::new(),
        })
    }

    fn run(mut self, whole: &mut [bool]) -> Result<Function, Rejection> {
        self.add_numbers();
        for (_, expr) in self.old.expressions.iter() {
            let before = self.new.len();
            let expr = self.expression(expr, whole)?;
            let at = self.add(expr);
            let first = self
                .new
                .range_from(before)
                .first_and_last()
                .map_or(at, |(first, _)| first);
            self.places.push(Place { first, at });
            self.operands.push(core::mem::take(&mut self.read));
        }
        let mut locals = core::mem::take(&mut self.locals);
        for (_, var) in locals.iter_mut() {
            var.init = self.option(var.init)?;
        }
        self.locals = locals;
        let body = self.block(&self.old.body, whole)?;
        Ok(Function {
            name: self.old.name.clone(),
            arguments: self.old.arguments.clone(),
            result: self.old.result.clone(),
            local_variables: self.locals,
            expressions: self.new,
            named_expressions: Default::default(),
            body,
            diagnostic_filter_leaf: self.old.diagnostic_filter_leaf,
        })
    }

    fn add(&mut self, expr: Expression) -> Expr {
        self.new.append(expr, Span::UNDEFINED)
    }

    fn place(&self, old: Expr) -> Result<Place, Rejection> {
        self.places
            .get(old.index())
            .copied()
            .map_or_else(|| refuse("validation", INTERNAL), Ok)
    }

    /// The replacement of an operand of what is being rewritten.
    fn at(&mut self, old: Expr) -> Result<Expr, Rejection> {
        self.check_skipped(old)?;
        self.read.push(old);
        Ok(self.place(old)?.at)
    }

    fn check_skipped(&self, old: Expr) -> Result<(), Rejection> {
        if self.skipped.get(old.index()).copied().unwrap_or(false) {
            return refuse(
                "loop-scope",
                "the end of a loop's body reads a value that a `continue` before it skipped",
            );
        }
        Ok(())
    }

    /// Marks the expressions of a loop's body that some path to its continuing block skips.
    /// naga's validator lets that block read all of them. Those of nested blocks it does not.
    fn mark_skipped(&mut self, body: &Block) {
        let mut statements = body.iter();
        if !statements.any(continues) {
            return;
        }
        self.skipped.resize(self.old.expressions.len(), false);
        for statement in statements {
            let mut mark = |old: Expr| {
                if let Some(skipped) = self.skipped.get_mut(old.index()) {
                    *skipped = true;
                }
            };
            match statement {
                Statement::Emit(range) => range.clone().for_each(mark),
                Statement::Call {
                    result: Some(result),
                    ..
                }
                | Statement::Atomic {
                    result: Some(result),
                    ..
                } => mark(*result),
                _ => {}
            }
        }
    }

    fn option(&mut self, old: Option<Expr>) -> Result<Option<Expr>, Rejection> {
        old.map(|e| self.at(e)).transpose()
    }

    fn list(&mut self, old: &[Expr]) -> Result<Vec<Expr>, Rejection> {
        old.iter().map(|e| self.at(*e)).collect()
    }

    fn type_of(&self, old: Expr) -> &TypeInner {
        self.info[old].ty.inner_with(&self.module.types)
    }

    fn splat(&mut self, value: Expr, size: Option<VectorSize>) -> Expr {
        match size {
            Some(size) => self.add(Expression::Splat { size, value }),
            None => value,
        }
    }

    fn binary(&mut self, op: BinaryOperator, left: Expr, right: Expr) -> Expr {
        self.add(Expression::Binary { op, left, right })
    }

    /// `value`, with every NaN component replaced by zero.
    fn without_nan(&mut self, value: Expr, size: Option<VectorSize>) -> Expr {
        let bits = self.add(Expression::As {
            expr: value,
            kind: ScalarKind::Uint,
            convert: None,
        });
        let mask = self.splat(self.magnitude, size);
        let magnitude = self.binary(BinaryOperator::And, bits, mask);
        let infinity = self.splat(self.infinity, size);
        let condition = self.binary(BinaryOperator::Greater, magnitude, infinity);
        let accept = self.splat(self.zero, size);
        self.add(Expression::Select {
            condition,
            accept,
            reject: value,
        })
    }

    /// The same bits as a signed integer.
    fn signed(&mut self, old: Expr, new: Expr) -> Expr {
        if self.type_of(old).scalar_kind() == Some(ScalarKind::Sint) {
            return new;
        }
        self.add(Expression::As {
            expr: new,
            kind: ScalarKind::Sint,
            convert: None,
        })
    }

    /// The same bits as an unsigned integer.
    fn unsigned(&mut self, expr: Expr) -> Expr {
        self.add(Expression::As {
            expr,
            kind: ScalarKind::Uint,
            convert: None,
        })
    }

    /// The number of elements behind a pointer into a buffer, if an index has to be clamped
    /// here: naga's writer clamps none where the device checks some. What the device checks is
    /// the range of the descriptor, so not the end of an array of fixed length, nor of a vector
    /// or a matrix; and an atomic outside of the range returns poison, so nothing writable.
    fn unguarded(&self, base: Expr) -> Option<ArraySize> {
        if self.guards.buffers != BufferGuard::Device {
            return None;
        }
        let fixed = |n: u32| core::num::NonZeroU32::new(n).map(ArraySize::Constant);
        let (space, length) = match *self.type_of(base) {
            TypeInner::Pointer { base, space } => {
                let length = match self.module.types.get_handle(base).ok()?.inner {
                    TypeInner::Array { size, .. } => Some(size),
                    TypeInner::Vector { size, .. } => fixed(size as u32),
                    TypeInner::Matrix { columns, .. } => fixed(columns as u32),
                    _ => None,
                };
                (space, length?)
            }
            TypeInner::ValuePointer {
                size: Some(size),
                space,
                ..
            } => (space, fixed(size as u32)?),
            _ => return None,
        };
        let read_only = AddressSpace::Storage {
            access: naga::StorageAccess::LOAD,
        };
        match (space, length) {
            (space, ArraySize::Dynamic) if space == read_only => None,
            (AddressSpace::Storage { .. } | AddressSpace::Uniform, length) => Some(length),
            _ => None,
        }
    }

    /// `index` or the last one. No array is empty: a bound range holds an element.
    fn within(&mut self, base: Expr, index: Expr, length: ArraySize) -> Result<Expr, Rejection> {
        let last = match length {
            ArraySize::Constant(length) => self.number(length.get().saturating_sub(1))?,
            _ => {
                let length = self.add(Expression::ArrayLength(base));
                let one = self.number(1)?;
                self.binary(BinaryOperator::Subtract, length, one)
            }
        };
        Ok(self.add(Expression::Math {
            fun: naga::MathFunction::Min,
            arg: index,
            arg1: Some(last),
            arg2: None,
            arg3: None,
        }))
    }

    /// Adds every number [`Self::within`] and its callers will ask for.
    fn add_numbers(&mut self) {
        for (_, expr) in self.old.expressions.iter() {
            let (base, index) = match *expr {
                Expression::Access { base, .. } => (base, None),
                Expression::AccessIndex { base, index } => (base, Some(index)),
                _ => continue,
            };
            let numbers = match (self.unguarded(base), index) {
                (Some(ArraySize::Constant(length)), None) => {
                    [Some(length.get().saturating_sub(1)), None]
                }
                (Some(ArraySize::Dynamic), index) => [Some(1), index],
                _ => continue,
            };
            for number in numbers.into_iter().flatten() {
                if !self.numbers.contains_key(&number) {
                    let literal = self.add(Expression::Literal(Literal::U32(number)));
                    self.numbers.insert(number, literal);
                }
            }
        }
    }

    fn number(&self, number: u32) -> Result<Expr, Rejection> {
        let found = self.numbers.get(&number).copied();
        found.map_or_else(|| refuse("validation", INTERNAL), Ok)
    }

    /// The coordinate and the level or sample of a load where the device checks the coordinate
    /// alone: an index the image lacks becomes a coordinate outside it and index zero. `count`
    /// asks how many there are.
    fn existing(
        &mut self,
        image: Expr,
        count: naga::ImageQuery,
        old_coordinate: Expr,
        coordinate: Expr,
        old_level: Expr,
        level: Expr,
    ) -> (Expr, Expr) {
        let Some(LevelLiterals {
            zero: [zero_signed, zero_unsigned],
            outside: [outside_signed, outside_unsigned],
        }) = self.levels
        else {
            return (coordinate, level);
        };
        let signed = |ty: &TypeInner| ty.scalar_kind() == Some(ScalarKind::Sint);
        let (bits, zero) = if signed(self.type_of(old_level)) {
            // A negative level is a large unsigned one.
            let bits = self.add(Expression::As {
                expr: level,
                kind: ScalarKind::Uint,
                convert: None,
            });
            (bits, zero_signed)
        } else {
            (level, zero_unsigned)
        };
        let ty = self.type_of(old_coordinate);
        let (size, outside) = (
            vector_size(ty),
            if signed(ty) {
                outside_signed
            } else {
                outside_unsigned
            },
        );
        let levels = self.add(Expression::ImageQuery {
            image,
            query: count,
        });
        let exists = self.binary(BinaryOperator::Less, bits, levels);
        let outside = self.splat(outside, size);
        let every = self.splat(exists, size);
        let coordinate = self.add(Expression::Select {
            condition: every,
            accept: coordinate,
            reject: outside,
        });
        let level = self.add(Expression::Select {
            condition: exists,
            accept: level,
            reject: zero,
        });
        (coordinate, level)
    }

    /// Whether every component of a constant offset is within what Vulkan guarantees.
    fn small_offset(&self, offset: Expr) -> bool {
        // An expression refers to earlier ones, so the walk is finite; the budget keeps a
        // chain of composites from repeating its parts.
        let mut budget = 64u32;
        let mut pending = vec![(false, offset)];
        while let Some((global, handle)) = pending.pop() {
            let Some(left) = budget.checked_sub(1) else {
                return false;
            };
            budget = left;
            let arena = if global {
                &self.module.global_expressions
            } else {
                &self.old.expressions
            };
            match arena.try_get(handle) {
                Ok(Expression::Literal(Literal::I32(-8..=7)) | Expression::ZeroValue(_)) => {}
                Ok(Expression::Constant(constant)) => {
                    match self.module.constants.try_get(*constant) {
                        Ok(constant) => pending.push((true, constant.init)),
                        Err(_) => return false,
                    }
                }
                Ok(Expression::Splat { value, .. }) => pending.push((global, *value)),
                Ok(Expression::Compose { components, .. }) => {
                    pending.extend(components.iter().map(|c| (global, *c)));
                }
                _ => return false,
            }
        }
        true
    }

    /// Notes a workgroup variable that is used whole. One behind an index is a part of its type,
    /// which stays; one behind an argument was noted where it was passed.
    fn keep_type(&self, pointer: Expr, whole: &mut [bool]) {
        if let Ok(Expression::GlobalVariable(var)) = self.old.expressions.try_get(pointer)
            && let Some(whole) = whole.get_mut(var.index())
        {
            *whole = true;
        }
    }

    fn expression(
        &mut self,
        expr: &Expression,
        whole: &mut [bool],
    ) -> Result<Expression, Rejection> {
        use Expression as E;
        Ok(match *expr {
            E::Literal(literal) => {
                check_literal(literal)?;
                E::Literal(literal)
            }
            E::Constant(_)
            | E::ZeroValue(_)
            | E::FunctionArgument(_)
            | E::GlobalVariable(_)
            | E::LocalVariable(_)
            | E::CallResult(_)
            | E::AtomicResult { .. } => expr.clone(),
            E::Compose { ty, ref components } => {
                let vector = self
                    .module
                    .types
                    .get_handle(ty)
                    .is_ok_and(|ty| matches!(ty.inner, TypeInner::Vector { .. }));
                let mut parts = Vec::with_capacity(components.len());
                for component in components {
                    let base = self.at(*component)?;
                    let whole = matches!(
                        self.old.expressions.try_get(*component),
                        Ok(E::Constant(_) | E::ZeroValue(_))
                    );
                    match vector_size(self.type_of(*component)) {
                        // naga would write a constant whose components are not scalars.
                        Some(size) if vector && whole => {
                            for index in 0..size as u32 {
                                parts.push(self.add(E::AccessIndex { base, index }));
                            }
                        }
                        _ => parts.push(base),
                    }
                }
                E::Compose {
                    ty,
                    components: parts,
                }
            }
            E::Access { base, index } => {
                let length = self.unguarded(base);
                let (base, new) = (self.at(base)?, self.at(index)?);
                E::Access {
                    base,
                    index: match length {
                        Some(length) => {
                            // A negative index is a large unsigned one.
                            let sint = self.type_of(index).scalar_kind() == Some(ScalarKind::Sint);
                            let new = if sint { self.unsigned(new) } else { new };
                            self.within(base, new, length)?
                        }
                        None => new,
                    },
                }
            }
            E::AccessIndex { base, index } => {
                let length = self.unguarded(base);
                let base = self.at(base)?;
                match length {
                    // The validator checked it against every fixed length.
                    Some(length @ ArraySize::Dynamic) => {
                        let index = self.number(index)?;
                        E::Access {
                            base,
                            index: self.within(base, index, length)?,
                        }
                    }
                    _ => E::AccessIndex { base, index },
                }
            }
            E::Splat { size, value } => E::Splat {
                size,
                value: self.at(value)?,
            },
            E::Swizzle {
                size,
                vector,
                pattern,
            } => E::Swizzle {
                size,
                vector: self.at(vector)?,
                pattern,
            },
            E::Load { pointer } => {
                self.keep_type(pointer, whole);
                E::Load {
                    pointer: self.at(pointer)?,
                }
            }
            E::ImageSample {
                image,
                sampler,
                gather,
                coordinate,
                array_index,
                offset,
                level,
                depth_ref,
                clamp_to_edge: false,
            } => {
                use naga::SampleLevel as L;
                if let Some(offset) = offset
                    && !self.small_offset(offset)
                {
                    return refuse(
                        "texel-offset",
                        "a texel offset outside -8..=7, the range every device has",
                    );
                }
                E::ImageSample {
                    image: self.at(image)?,
                    sampler: self.at(sampler)?,
                    gather,
                    coordinate: self.at(coordinate)?,
                    array_index: self.option(array_index)?,
                    offset: self.option(offset)?,
                    level: match level {
                        L::Auto => L::Auto,
                        L::Zero => L::Zero,
                        L::Exact(e) => L::Exact(self.at(e)?),
                        L::Bias(e) => L::Bias(self.at(e)?),
                        L::Gradient { x, y } => L::Gradient {
                            x: self.at(x)?,
                            y: self.at(y)?,
                        },
                    },
                    depth_ref: self.option(depth_ref)?,
                    clamp_to_edge: false,
                }
            }
            E::ImageLoad {
                image,
                coordinate,
                array_index,
                sample,
                level,
            } => {
                let new_image = self.at(image)?;
                let mut new_coordinate = self.at(coordinate)?;
                let array_index = self.option(array_index)?;
                let mut new_level = self.option(level)?;
                if let (Some(old), Some(new)) = (level, new_level)
                    && !is_zero(self.module, self.old, old)
                {
                    let count = naga::ImageQuery::NumLevels;
                    let (at, level) =
                        self.existing(new_image, count, coordinate, new_coordinate, old, new);
                    new_coordinate = at;
                    new_level = Some(level);
                }
                // An image has levels or samples, never both.
                let mut new_sample = self.option(sample)?;
                if let (Some(old), Some(new)) = (sample, new_sample)
                    && !is_zero(self.module, self.old, old)
                {
                    let count = naga::ImageQuery::NumSamples;
                    let (at, sample) =
                        self.existing(new_image, count, coordinate, new_coordinate, old, new);
                    new_coordinate = at;
                    new_sample = Some(sample);
                }
                if self.guards.loads == ImageLoadGuard::Clamp {
                    new_coordinate = self.signed(coordinate, new_coordinate);
                    if let (Some(old), Some(new)) = (level, new_level) {
                        new_level = Some(self.signed(old, new));
                    }
                    if let (Some(old), Some(new)) = (sample, new_sample) {
                        new_sample = Some(self.signed(old, new));
                    }
                }
                E::ImageLoad {
                    image: new_image,
                    coordinate: new_coordinate,
                    array_index,
                    sample: new_sample,
                    level: new_level,
                }
            }
            // naga would ask for the size of a level, which these do not have.
            E::ImageQuery {
                image,
                query: naga::ImageQuery::NumLayers,
            } if !matches!(
                self.type_of(image),
                TypeInner::Image {
                    class: naga::ImageClass::Sampled { multi: false, .. }
                        | naga::ImageClass::Depth { multi: false },
                    ..
                }
            ) =>
            {
                return refuse(
                    "image-query",
                    "the number of layers of a storage or multisampled texture",
                );
            }
            E::ImageQuery { image, query } => E::ImageQuery {
                image: self.at(image)?,
                query: match query {
                    naga::ImageQuery::Size { level } => naga::ImageQuery::Size {
                        level: self.option(level)?,
                    },
                    other => other,
                },
            },
            E::Unary { op, expr } => E::Unary {
                op,
                expr: self.at(expr)?,
            },
            E::Binary { op, left, right } => {
                let (value, mut count) = (self.at(left)?, self.at(right)?);
                if matches!(op, BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight) {
                    let size = vector_size(self.type_of(right));
                    let mask = self.splat(self.shift_mask, size);
                    count = self.binary(BinaryOperator::And, count, mask);
                }
                let float = self.type_of(left).scalar_kind() == Some(ScalarKind::Float);
                if op == BinaryOperator::NotEqual && float {
                    return Ok(E::Unary {
                        op: UnaryOperator::LogicalNot,
                        expr: self.binary(BinaryOperator::Equal, value, count),
                    });
                }
                E::Binary {
                    op,
                    left: value,
                    right: count,
                }
            }
            E::Select {
                condition,
                accept,
                reject,
            } => E::Select {
                condition: self.at(condition)?,
                accept: self.at(accept)?,
                reject: self.at(reject)?,
            },
            E::Derivative { axis, ctrl, expr } => E::Derivative {
                axis,
                ctrl,
                expr: self.at(expr)?,
            },
            E::Relational { fun, argument } => E::Relational {
                fun,
                argument: self.at(argument)?,
            },
            E::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => E::Math {
                fun,
                arg: self.at(arg)?,
                arg1: self.option(arg1)?,
                arg2: self.option(arg2)?,
                arg3: self.option(arg3)?,
            },
            E::As {
                expr,
                kind,
                convert,
            } => {
                let mut value = self.at(expr)?;
                let from = self.type_of(expr);
                let float = from.scalar_kind() == Some(ScalarKind::Float);
                let size = vector_size(from);
                if float && convert.is_some() && matches!(kind, ScalarKind::Sint | ScalarKind::Uint)
                {
                    value = self.without_nan(value, size);
                }
                E::As {
                    expr: value,
                    kind,
                    convert,
                }
            }
            E::ArrayLength(pointer) => E::ArrayLength(self.at(pointer)?),
            ref other => {
                let text = format!("{other:?}");
                let name = text.split([' ', '(']).next().unwrap_or_default();
                return refuse("instruction", format!("the {name} operation"));
            }
        })
    }

    fn block(&mut self, block: &Block, whole: &mut [bool]) -> Result<Block, Rejection> {
        let mut out = Block::with_capacity(block.len());
        for statement in block.iter() {
            out.push(self.statement(statement, whole)?, Span::UNDEFINED);
        }
        Ok(out)
    }

    /// What a loop that may not end does first in every turn: it leaves after 2^64 of them. Two
    /// variables, since there are no integers of 64 bits; downwards from the largest, because a
    /// driver hung on the other direction (gfx-rs/wgpu#7319). An endless loop is no valid
    /// SPIR-V, and a compiler that assumes there is none may drop the checks before it.
    fn count(&mut self) -> Block {
        let max = self.add(Expression::Literal(Literal::U32(u32::MAX)));
        let [zero, one] = [0, 1].map(|n| self.add(Expression::Literal(Literal::U32(n))));
        let [high, low] = [(), ()].map(|()| {
            let var = LocalVariable {
                name: None,
                ty: self.counter,
                init: Some(max),
            };
            let var = self.locals.append(var, Span::UNDEFINED);
            self.add(Expression::LocalVariable(var))
        });
        let before = self.new.len();
        let [high_now, low_now] = [high, low].map(|pointer| self.add(Expression::Load { pointer }));
        let high_done = self.binary(BinaryOperator::Equal, high_now, zero);
        let low_done = self.binary(BinaryOperator::Equal, low_now, zero);
        let done = self.binary(BinaryOperator::LogicalAnd, high_done, low_done);
        let borrow = self.add(Expression::Select {
            condition: low_done,
            accept: one,
            reject: zero,
        });
        let high_next = self.binary(BinaryOperator::Subtract, high_now, borrow);
        let low_next = self.binary(BinaryOperator::Subtract, low_now, one);
        Block::from_vec(vec![
            Statement::Emit(self.new.range_from(before)),
            Statement::If {
                condition: done,
                accept: Block::from_vec(vec![Statement::Break]),
                reject: Block::new(),
            },
            Statement::Store {
                pointer: high,
                value: high_next,
            },
            Statement::Store {
                pointer: low,
                value: low_next,
            },
        ])
    }

    fn statement(
        &mut self,
        statement: &Statement,
        whole: &mut [bool],
    ) -> Result<Statement, Rejection> {
        use Statement as S;
        // What a statement reads is checked as it is read; only an expression keeps the list.
        self.read.clear();
        Ok(match *statement {
            S::Emit(ref range) => match range.first_and_last() {
                Some((first, last)) => {
                    if !self.skipped.is_empty() {
                        for old in range.clone() {
                            for operand in self.operands.get(old.index()).into_iter().flatten() {
                                self.check_skipped(*operand)?;
                            }
                        }
                    }
                    // What was inserted for an expression sits right before it.
                    S::Emit(Range::new_from_bounds(
                        self.place(first)?.first,
                        self.place(last)?.at,
                    ))
                }
                None => S::Block(Block::new()),
            },
            S::Block(ref block) => S::Block(self.block(block, whole)?),
            S::If {
                condition,
                ref accept,
                ref reject,
            } => S::If {
                condition: self.at(condition)?,
                accept: self.block(accept, whole)?,
                reject: self.block(reject, whole)?,
            },
            S::Switch {
                selector,
                ref cases,
            } => {
                let selector = self.at(selector)?;
                // naga's writer counts only the cases it writes a block for when it looks up
                // the one a case falls into, and it writes none for an empty case. So where a
                // case with a body falls through, every case gets a body.
                let falls = |case: &SwitchCase| case.fall_through && !case.body.is_empty();
                let fill = cases.iter().any(falls);
                let mut new = Vec::with_capacity(cases.len());
                for case in cases {
                    let mut body = self.block(&case.body, whole)?;
                    if fill && body.is_empty() {
                        body.push(S::Block(Block::new()), Span::UNDEFINED);
                    }
                    new.push(SwitchCase {
                        value: case.value,
                        body,
                        fall_through: case.fall_through,
                    });
                }
                S::Switch {
                    selector,
                    cases: new,
                }
            }
            S::Loop {
                ref body,
                ref continuing,
                break_if,
            } => {
                if continuing.iter().any(kills) {
                    return refuse(
                        "loop-end",
                        "a discard in the part of a loop that leads back to its start",
                    );
                }
                let mut new = self.block(body, whole)?;
                self.mark_skipped(body);
                if !loops::ends(self.module, self.old, body, continuing) {
                    let mut all = self.count();
                    all.append(&mut new);
                    new = all;
                }
                S::Loop {
                    body: new,
                    continuing: self.block(continuing, whole)?,
                    break_if: self.option(break_if)?,
                }
            }
            S::Break => S::Break,
            S::Continue => S::Continue,
            S::Return { value } => S::Return {
                value: self.option(value)?,
            },
            S::Kill => S::Kill,
            S::ControlBarrier(barrier) => S::ControlBarrier(check_barrier(barrier)?),
            S::MemoryBarrier(barrier) => S::MemoryBarrier(check_barrier(barrier)?),
            S::Store { pointer, value } => {
                self.keep_type(pointer, whole);
                S::Store {
                    pointer: self.at(pointer)?,
                    value: self.at(value)?,
                }
            }
            S::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => S::ImageStore {
                image: self.at(image)?,
                coordinate: self.at(coordinate)?,
                array_index: self.option(array_index)?,
                value: self.at(value)?,
            },
            S::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                use naga::AtomicFunction as A;
                S::Atomic {
                    pointer: self.at(pointer)?,
                    fun: match fun {
                        A::Exchange { compare } => A::Exchange {
                            compare: self.option(compare)?,
                        },
                        other => other,
                    },
                    value: self.at(value)?,
                    result: self.option(result)?,
                }
            }
            S::Call {
                function,
                ref arguments,
                result,
            } => {
                for argument in arguments {
                    self.keep_type(*argument, whole);
                    // SPIR-V takes only whole variables as pointer arguments.
                    let pointer = matches!(
                        self.type_of(*argument),
                        TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. }
                    );
                    let variable = matches!(
                        self.old.expressions.try_get(*argument),
                        Ok(Expression::LocalVariable(_)
                            | Expression::GlobalVariable(_)
                            | Expression::FunctionArgument(_))
                    );
                    if pointer && !variable {
                        return refuse("pointer-argument", "a pointer into a variable is passed");
                    }
                }
                S::Call {
                    function,
                    arguments: self.list(arguments)?,
                    result: self.option(result)?,
                }
            }
            ref other => {
                let text = format!("{other:?}");
                let name = text.split([' ', '(']).next().unwrap_or_default();
                return refuse("instruction", format!("the {name} statement"));
            }
        })
    }
}

fn check_barrier(barrier: naga::Barrier) -> Result<naga::Barrier, Rejection> {
    if barrier.contains(naga::Barrier::SUB_GROUP) {
        return refuse("subgroup", "a subgroup barrier");
    }
    // naga writes acquire-release semantics always, which SPIR-V refuses over no memory.
    Ok(if barrier.is_empty() {
        naga::Barrier::WORK_GROUP
    } else {
        barrier
    })
}

/// Whether a statement may discard the fragment. In a continuing block SPIR-V forbids it: the
/// branch back must be reached from everywhere in that block.
fn kills(statement: &Statement) -> bool {
    let mut pending = vec![statement];
    while let Some(statement) = pending.pop() {
        match statement {
            Statement::Kill => return true,
            Statement::Block(block) => pending.extend(block.iter()),
            Statement::If { accept, reject, .. } => {
                pending.extend(accept.iter().chain(reject.iter()));
            }
            Statement::Switch { cases, .. } => {
                pending.extend(cases.iter().flat_map(|case| case.body.iter()));
            }
            Statement::Loop {
                body, continuing, ..
            } => pending.extend(body.iter().chain(continuing.iter())),
            _ => {}
        }
    }
    false
}

/// Whether a statement may continue the loop it is directly in.
pub(super) fn continues(statement: &Statement) -> bool {
    let mut pending = vec![statement];
    while let Some(statement) = pending.pop() {
        match statement {
            Statement::Continue => return true,
            Statement::Block(block) => pending.extend(block.iter()),
            Statement::If { accept, reject, .. } => {
                pending.extend(accept.iter().chain(reject.iter()));
            }
            Statement::Switch { cases, .. } => {
                pending.extend(cases.iter().flat_map(|case| case.body.iter()));
            }
            // A `continue` in a nested loop is that loop's.
            _ => {}
        }
    }
    false
}

const fn vector_size(ty: &TypeInner) -> Option<VectorSize> {
    match ty {
        TypeInner::Vector { size, .. } => Some(*size),
        _ => None,
    }
}
