#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]
use super::*;
use crate::registry::Access;
use crate::{SampleKind, TexelFormat, ViewKind};

fn wgsl(source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)))
}

fn admit(source: &str) -> AdmittedModule {
    admit_module(&wgsl(source))
}

/// Admits a module; with `PRAGMA_SPIRV_VAL` set, what was written must satisfy that validator.
fn admit_module(module: &naga::Module) -> AdmittedModule {
    for guard in [ImageLoadGuard::Device, ImageLoadGuard::Zero] {
        admit_guarded(module, guard);
    }
    admit_with(
        module,
        Guards::new(ImageLoadGuard::Clamp, BufferGuard::Device),
    );
    admit_guarded(module, ImageLoadGuard::Clamp)
}

fn admit_guarded(module: &naga::Module, guard: ImageLoadGuard) -> AdmittedModule {
    admit_with(module, Guards::new(guard, BufferGuard::Clamp))
}

fn admit_with(module: &naga::Module, guards: Guards) -> AdmittedModule {
    let admitted = AdmittedModule::with_guards(module, guards).unwrap_or_else(|e| panic!("{e}"));
    if let Some(validator) = std::env::var_os("PRAGMA_SPIRV_VAL") {
        for words in admitted.modules() {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let name = format!(
                "pragma-admit-{}-{:?}.spv",
                std::process::id(),
                std::thread::current().id()
            );
            let path = std::env::temp_dir().join(name);
            std::fs::write(&path, bytes).unwrap();
            let output = std::process::Command::new(&validator)
                .args(["--target-env", "vulkan1.2"])
                .arg(&path)
                .output()
                .unwrap();
            std::fs::remove_file(&path).unwrap();
            let text = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{text}");
        }
    }
    admitted
}

/// The module of the first entry point.
fn words(module: &AdmittedModule) -> &[u32] {
    module.modules().next().unwrap()
}

fn compute(globals: &str, body: &str) -> String {
    format!("{globals}\n@compute @workgroup_size(1) fn main() {{ {body} }}")
}

fn spirv(bytes: &[u8]) -> naga::Module {
    naga::front::spv::parse_u8_slice(
        bytes,
        &naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        },
    )
    .unwrap()
}

/// One case per rule that a WGSL source can break; the others are in
/// `hand_built_modules_are_refused`.
#[test]
fn each_rule_refuses() {
    let output = "@group(0) @binding(0) var<storage, read_write> o: array<u32>;";
    let deep: String = (1..24)
        .map(|i| format!("fn f{i}() {{ f{0}(); f{0}(); }}\n", i - 1))
        .collect();
    let cases: &[(&str, String)] = &[
        ("no-entry-point", "fn f() {}".into()),
        (
            "validation",
            "@group(0) @binding(0) var<uniform> u: array<f32, 4>;".into(),
        ),
        (
            "specialization-constant",
            compute("override n: u32 = 1u;", ""),
        ),
        (
            "push-constants",
            compute("var<immediate> p: u32;", "let x = p;"),
        ),
        ("scalar-width", compute("var<private> d: f64;", "")),
        ("validation", compute("", "let x = 2.0lf;")),
        (
            "descriptor-array",
            compute(
                "enable wgpu_binding_array;
                 @group(0) @binding(0) var t: binding_array<texture_2d<f32>, 4>;",
                "",
            ),
        ),
        (
            "variable-size",
            compute("", "var a: array<u32, 16385>; a[0] = 1u;"),
        ),
        ("variable-size", {
            let many: String = (0..17)
                .map(|i| format!("var<private> v{i}: array<u32, 16384>;"))
                .collect();
            compute(&many, "")
        }),
        (
            "expanded-size",
            compute(&format!("fn f0() {{}}\n{deep}"), "f23();"),
        ),
        (
            "texel-offset",
            "@group(0) @binding(0) var t: texture_2d<f32>;
             @group(0) @binding(1) var s: sampler;
             @fragment fn main() -> @location(0) vec4f {
                 return textureSampleLevel(t, s, vec2f(), 0.0, vec2i(0, 8));
             }"
            .into(),
        ),
        (
            "instruction",
            compute(
                "var<workgroup> w: u32;",
                "let x = workgroupUniformLoad(&w);",
            ),
        ),
        (
            "graphics-storage",
            format!("{output} @fragment fn main() {{ o[0] = 1u; }}"),
        ),
        (
            "graphics-storage",
            "@group(0) @binding(0) var t: texture_storage_2d<rgba8unorm, write>;
             @fragment fn main() { textureStore(t, vec2i(), vec4f()); }"
                .into(),
        ),
        (
            "storage-texture-format",
            compute(
                "@group(0) @binding(0) var t: texture_storage_2d<rg32float, write>;",
                "textureStore(t, vec2i(), vec4f());",
            ),
        ),
        (
            "varying-location",
            "struct Out { @builtin(position) p: vec4f, @location(15) v: f32 }
             @vertex fn main() -> Out { return Out(); }"
                .into(),
        ),
        (
            "builtin",
            "@fragment fn main(@builtin(sample_mask) i: u32) -> @location(0) vec4f {
                 return vec4f(f32(i));
             }"
            .into(),
        ),
        // Interpolation at each sample needs SampleRateShading.
        (
            "validation",
            "@fragment fn main(@location(0) @interpolate(perspective, sample) v: vec4f)
                 -> @location(0) vec4f { return v; }"
                .into(),
        ),
        (
            "texture-dimension",
            compute(
                "@group(0) @binding(0) var t: texture_storage_1d<rgba8unorm, write>;",
                "textureStore(t, 0, vec4f());",
            ),
        ),
        (
            "graphics-workgroup",
            "var<workgroup> w: u32; @fragment fn main() { w = 1u; }".into(),
        ),
        (
            "pointer-argument",
            compute(
                "fn f(p: ptr<function, u32>) { *p = 1u; }",
                "var a: array<u32, 2>; f(&a[1]);",
            ),
        ),
        // The value is computed after a `continue`, and read where that `continue` leads.
        (
            "loop-scope",
            compute(
                output,
                "loop {
                     if o[0] == 1u { continue; }
                     let x = o[1] + 1u;
                     continuing { o[2] = x + 1u; break if o[3] > 3u; }
                 }",
            ),
        ),
        (
            "loop-scope",
            compute(
                output,
                "loop {
                     switch o[0] { case 1u: { continue; } default: {} }
                     let x = o[1] > 1u;
                     continuing { break if x; }
                 }",
            ),
        ),
        (
            "loop-end",
            "@fragment fn main(@location(0) x: f32) {
                 loop { continuing { if x > 1.0 { discard; } break if x > 0.5; } }
             }"
            .into(),
        ),
        (
            "loop-end",
            "@fragment fn main(@location(0) x: f32) { loop { continuing { discard; } } }".into(),
        ),
        (
            "workgroup-layout",
            compute(
                "struct S { a: u32, b: vec4u }
                 @group(0) @binding(0) var<storage, read_write> o: S;
                 var<workgroup> w: S;",
                "o = w;",
            ),
        ),
    ];
    let wrong: Vec<_> = cases
        .iter()
        .map(|(expected, source)| {
            let found = AdmittedModule::new(&wgsl(source)).map_or_else(|e| e.rule, |_| "admitted");
            (*expected, found, source)
        })
        .filter(|(expected, found, _)| expected != found)
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Rules no WGSL source can break, on a module built or changed by hand.
#[test]
fn hand_built_modules_are_refused() {
    let mut module = wgsl("@compute @workgroup_size(1) fn main() {}");
    module.entry_points[0].name = "a\0b".into();
    assert_eq!(
        AdmittedModule::new(&module).unwrap_err().rule,
        "entry-point-name"
    );

    let global = |module: &mut naga::Module, space, inner| {
        let ty = module
            .types
            .insert(naga::Type { name: None, inner }, naga::Span::UNDEFINED);
        module.global_variables.append(
            naga::GlobalVariable {
                name: None,
                space,
                binding: None,
                ty,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
    };
    let base = wgsl("@compute @workgroup_size(1) fn main() {}");
    let refused = |module: &naga::Module| AdmittedModule::new(module).unwrap_err().rule;
    let mut module = base.clone();
    global(
        &mut module,
        naga::AddressSpace::Handle,
        naga::TypeInner::Scalar(naga::Scalar::U32),
    );
    assert_eq!(refused(&module), "validation");
    let mut module = base.clone();
    module.entry_points[0].stage = naga::ShaderStage::Mesh;
    assert_eq!(refused(&module), "validation");
    for flags in [naga::Barrier::SUB_GROUP, naga::Barrier::all()] {
        let mut statement = naga::Block::new();
        statement.push(
            naga::Statement::ControlBarrier(flags),
            naga::Span::UNDEFINED,
        );
        let mut module = base.clone();
        module.entry_points[0].function.body = statement;
        // naga's validator, which was not given the subgroup capability, is first.
        assert_eq!(refused(&module), "validation");
    }
    let mut module = base.clone();
    global(
        &mut module,
        naga::AddressSpace::TaskPayload,
        naga::TypeInner::Scalar(naga::Scalar::U32),
    );
    assert_eq!(refused(&module), "address-space");
    let mut module = base.clone();
    global(
        &mut module,
        naga::AddressSpace::Handle,
        naga::TypeInner::AccelerationStructure {
            vertex_return: false,
        },
    );
    assert_eq!(refused(&module), "type");
    // What stays refused around arrays of cubes (DECISIONS.md #87).
    let (cube, solid) = (naga::ImageDimension::Cube, naga::ImageDimension::D3);
    let flat = naga::ImageDimension::D2;
    let sampled = |multi| naga::ImageClass::Sampled {
        kind: naga::ScalarKind::Float,
        multi,
    };
    let stored = naga::ImageClass::Storage {
        format: naga::StorageFormat::Rgba8Unorm,
        access: naga::StorageAccess::STORE,
    };
    for (dim, class, rule) in [
        (cube, stored, "texture-dimension"),
        (cube, sampled(true), "multisampled-texture"),
        // One 2D texture of several samples is admitted, an array is not (#95).
        (flat, sampled(true), "multisampled-texture"),
        (
            flat,
            naga::ImageClass::Depth { multi: true },
            "multisampled-texture",
        ),
        (
            cube,
            naga::ImageClass::Depth { multi: true },
            "multisampled-texture",
        ),
        (solid, sampled(false), "texture-dimension"),
        (solid, stored, "texture-dimension"),
        (
            naga::ImageDimension::D1,
            sampled(false),
            "texture-dimension",
        ),
    ] {
        let mut module = base.clone();
        let inner = naga::TypeInner::Image {
            dim,
            arrayed: true,
            class,
        };
        global(&mut module, naga::AddressSpace::Handle, inner);
        assert_eq!(refused(&module), rule, "{dim:?} {class:?}");
    }
    // Elements closer to each other than their size, and an offset whose end overflows.
    let source = "struct S { a: vec4u, b: u32 }
         @group(0) @binding(0) var<storage, read_write> o: array<S>;
         @compute @workgroup_size(1) fn main() { o[1].b = 1u; }";
    for change in [
        |inner: &mut naga::TypeInner| {
            if let naga::TypeInner::Array { stride, .. } = inner {
                *stride = 16;
            }
        },
        |inner: &mut naga::TypeInner| {
            if let naga::TypeInner::Struct { members, .. } = inner {
                members[1].offset = u32::MAX - 3;
            }
        },
    ] {
        let mut module = wgsl(source);
        for (handle, ty) in module.types.clone().iter() {
            let mut ty = ty.clone();
            let before = ty.clone();
            change(&mut ty.inner);
            if ty != before {
                module.types.replace(handle, ty);
            }
        }
        assert_eq!(refused(&module), "type-layout");
    }
    // `vec4(C, 1.0)` where `C` is a named constant vector.
    let mut module = vector_of_constants();
    let vec4 = module.types.insert(
        naga::Type {
            name: None,
            inner: naga::TypeInner::Vector {
                size: naga::VectorSize::Quad,
                scalar: naga::Scalar::F32,
            },
        },
        naga::Span::UNDEFINED,
    );
    let (named, _) = module.constants.iter().next().unwrap();
    let whole = module
        .global_expressions
        .append(naga::Expression::Constant(named), naga::Span::UNDEFINED);
    let one = module.global_expressions.append(
        naga::Expression::Literal(naga::Literal::F32(1.0)),
        naga::Span::UNDEFINED,
    );
    module.global_expressions.append(
        naga::Expression::Compose {
            ty: vec4,
            components: vec![whole, one],
        },
        naga::Span::UNDEFINED,
    );
    assert_eq!(refused(&module), "constant-expression");
    let mut module = base;
    let expressions = &mut module.global_expressions;
    let one = expressions.append(
        naga::Expression::Literal(naga::Literal::I32(1)),
        naga::Span::UNDEFINED,
    );
    expressions.append(
        naga::Expression::Unary {
            op: naga::UnaryOperator::Negate,
            expr: one,
        },
        naga::Span::UNDEFINED,
    );
    assert_eq!(refused(&module), "constant-expression");

    // Handles of another module: the validator reports them.
    let mut module = wgsl("@compute @workgroup_size(1) fn main() { var a = 1u; a += 2u; }");
    let other = wgsl("@compute @workgroup_size(1) fn main() {}");
    module.entry_points[0].function.expressions =
        other.entry_points[0].function.expressions.clone();
    assert_eq!(AdmittedModule::new(&module).unwrap_err().rule, "validation");
}

/// A shader that builds a vector from a named constant vector.
fn vector_of_constants() -> naga::Module {
    let source = compute(
        "@group(0) @binding(0) var<storage, read_write> o: vec4f;
         const c = vec3f(1.0, 2.0, 3.0);",
        "o = vec4f(4.0, 5.0, 6.0, 7.0);",
    );
    let mut module = wgsl(&source);
    let (named, _) = module.constants.iter().next().unwrap();
    let function = &mut module.entry_points[0].function;
    // The front end folded it all; name the constant again.
    let old = core::mem::take(&mut function.expressions);
    let mut moved = Vec::new();
    for (_, expression) in old.iter() {
        let expression = match expression {
            naga::Expression::Compose { ty, .. } => {
                let whole = function
                    .expressions
                    .append(naga::Expression::Constant(named), naga::Span::UNDEFINED);
                let one = function.expressions.append(
                    naga::Expression::Literal(naga::Literal::F32(9.0)),
                    naga::Span::UNDEFINED,
                );
                naga::Expression::Compose {
                    ty: *ty,
                    components: vec![whole, one],
                }
            }
            other => other.clone(),
        };
        moved.push(
            function
                .expressions
                .append(expression, naga::Span::UNDEFINED),
        );
    }
    let place = |old: &naga::Handle<naga::Expression>| moved[old.index()];
    let mut body = naga::Block::new();
    for statement in function.body.iter() {
        body.push(
            match statement {
                naga::Statement::Emit(range) => {
                    let (first, last) = range.first_and_last().unwrap();
                    naga::Statement::Emit(naga::Range::new_from_bounds(place(&first), place(&last)))
                }
                naga::Statement::Store { pointer, value } => naga::Statement::Store {
                    pointer: place(pointer),
                    value: place(value),
                },
                other => other.clone(),
            },
            naga::Span::UNDEFINED,
        );
    }
    function.body = body;
    module
}

/// What naga's writer would turn into invalid SPIR-V. `PRAGMA_SPIRV_VAL` checks the result.
#[test]
fn the_writer_is_given_what_it_can_write() {
    let module = admit_module(&vector_of_constants());
    // No constant composite of a constant composite: the vector is composed at run time.
    let construct = words(&module).contains(&((7 << 16) | 80));
    assert!(construct, "no OpCompositeConstruct of four scalars");

    for statement in [
        naga::Statement::ControlBarrier(naga::Barrier::empty()),
        naga::Statement::MemoryBarrier(naga::Barrier::empty()),
    ] {
        let mut module = wgsl("@compute @workgroup_size(1) fn main() {}");
        let mut body = naga::Block::new();
        body.push(statement, naga::Span::UNDEFINED);
        module.entry_points[0].function.body = body;
        let module = admit_module(&module);
        // The constant for acquire-release semantics over workgroup memory.
        let semantics = words(&module)
            .windows(4)
            .any(|w| w[0] == ((4 << 16) | 43) && w[3] == 0x108);
        assert!(semantics);
    }

    // An empty case before one that falls through: each leads to the next.
    let mut module = wgsl(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;",
        "switch o[0] {
             case 0u: {} case 1u: { o[1] = 1u; } case 2u: { o[2] = 2u; } default: {}
         }",
    ));
    for statement in module.entry_points[0].function.body.iter_mut() {
        if let naga::Statement::Switch { cases, .. } = statement {
            for case in &mut cases[..2] {
                // WGSL ends every case with a `break`.
                let end = case.body.len() - 1;
                case.body.cull(end..);
                case.fall_through = true;
            }
        }
    }
    let module = admit_module(&module);
    let written = words(&module);
    let [zero, one, two] = written
        .windows(9)
        .find(|w| w[0] == ((9 << 16) | 251))
        .map(|w| [w[4], w[6], w[8]])
        .unwrap();
    let branches = |to| {
        written
            .windows(2)
            .filter(|w| **w == [(2 << 16) | 249, to])
            .count()
    };
    assert_eq!([zero, one, two].map(branches), [0, 1, 1]);

    // Local and private memory of the types a buffer lays out, which only SPIR-V 1.4 allows.
    let module = admit(&compute(
        "struct S { a: u32, b: array<vec4u, 2>, m: mat3x3f }
         @group(0) @binding(0) var<storage, read_write> o: array<S>;
         var<private> p: S;
         var<private> q: array<S, 3>;",
        "var s = o[3]; var a: array<vec4u, 2> = s.b; a[o[0].a] = vec4u(1u); s.b = a;
         p = s; q[o[1].a] = p; o[1] = q[o[2].a];",
    ));
    assert_eq!(words(&module)[1], 0x0001_0400);

    // A `continue` that skips nothing the end of the body reads.
    admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;",
        "loop {
             let x = o[1] + 1u;
             if o[0] == 1u { continue; }
             loop { if o[4] == 1u { continue; } let y = o[5]; continuing { break if o[6] == 1u; } }
             o[7] = x;
             continuing { o[2] = x; break if x > 3u; }
         }",
    ));
}

/// Every rule named in the sources has a test here.
#[test]
fn every_rule_has_a_case() {
    let sources = [
        include_str!("../admit.rs"),
        include_str!("depth.rs"),
        include_str!("finish.rs"),
        include_str!("interface.rs"),
        include_str!("rewrite.rs"),
    ];
    let tests = include_str!("tests.rs");
    // Unreachable behind naga's validator, which would have to change first; and a panic or a
    // failure of naga's writer, for which no input is known.
    let unreachable = [
        "stage",
        "stage-io",
        "binding",
        "subgroup",
        "translator-panic",
    ];
    let mut missing = Vec::new();
    for source in sources {
        for call in source.split("refuse(").skip(1) {
            let Some(rule) = call.trim_start().strip_prefix('"') else {
                continue;
            };
            let (rule, _) = rule.split_once('"').unwrap();
            if !unreachable.contains(&rule) && !tests.contains(&format!("\"{rule}\"")) {
                missing.push(rule);
            }
        }
    }
    assert!(missing.is_empty(), "{missing:?}");
}

/// naga writes a value that is indexed at run time to a variable of its own.
#[test]
fn values_that_are_spilled_count_as_variables() {
    let with = |declared: &str, body: &str| {
        let source = compute(
            &format!(
                "struct S {{ big: array<u32, 16777216>, page: array<u32, 16384>, at: u32 }}
                 @group(0) @binding(0) var<storage, read> s: S;
                 @group(0) @binding(1) var<storage, read_write> o: array<u32>;
                 {declared}"
            ),
            body,
        );
        AdmittedModule::new(&wgsl(&source)).map(|admitted| {
            let spilled = |i: &(u16, &[u32], &[u32])| i.0 == 59 && i.1[2] == 7;
            let words = words(&admitted).to_vec();
            finish::instructions(&words).filter(spilled).count()
        })
    };
    let refused = |declared: &str, body: &str| with(declared, body).map_err(|refused| refused.rule);
    let rule = Err("variable-size");
    assert_eq!(refused("", "let a = s.big; o[0] = a[s.at];"), rule);
    // Out of a structure that is a value as well, and an argument.
    assert_eq!(refused("", "let a = s; o[0] = a.big[s.at];"), rule);
    let take = "fn take(a: array<u32, 16777216>, at: u32) -> u32 { return a[at]; }";
    assert_eq!(refused(take, "o[0] = take(s.big, s.at);"), rule);
    // Each fits, all of them do not.
    let many: String = (0..17)
        .map(|i| format!("let a{i} = s.page; o[{i}] = a{i}[s.at];"))
        .collect();
    assert_eq!(refused("", &many), rule);

    // One variable for a value, however often it is indexed; none for a constant index, a part of
    // one that is spilled already, or an index behind a pointer.
    assert_eq!(refused("", "let a = s.page; o[0] = a[s.at];"), Ok(1));
    let often: String = (0..40)
        .map(|i| format!("o[{i}] = a[s.at + {i}u];"))
        .collect();
    assert_eq!(refused("", &format!("let a = s.page; {often}")), Ok(1));
    assert_eq!(
        refused("const N = 3u;", "let a = s.big; o[0] = a[7]; o[1] = a[N];"),
        Ok(0)
    );
    assert_eq!(refused("", "o[0] = s.big[s.at];"), Ok(0));
    let rows = "@group(0) @binding(2) var<storage, read> t: array<array<u32, 128>, 128>;";
    assert_eq!(
        refused(rows, "let a = t; o[0] = a[s.at][s.at + 1u] + a[s.at][3];"),
        Ok(1)
    );
}

/// Only the array that is copied whole keeps the type that a buffer may share.
#[test]
fn a_whole_copy_leaves_other_workgroup_arrays_alone() {
    let both = |body: &str| {
        let source = compute(
            "@group(0) @binding(0) var<storage, read_write> o: array<u32, 64>;
             var<workgroup> copied: array<u32, 32>;
             var<workgroup> other: array<u32, 64>;
             fn sum(a: ptr<function, array<u32, 32>>) -> u32 { return (*a)[1]; }",
            body,
        );
        AdmittedModule::new(&wgsl(&source))
    };
    let body = "other[1] = 2u; var mine = copied; copied = mine; o[0] = other[1] + sum(&mine);";
    let refused = both(body).map_err(|refused| refused.to_string());
    assert!(refused.is_ok(), "{refused:?}");
    admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32, 64>;
         var<workgroup> copied: array<u32, 32>;
         var<workgroup> other: array<u32, 64>;",
        "var mine = copied; other[1] = mine[2]; o[0] = other[1];",
    ));
    // This one really is both, and the message says what to do.
    let refused = both("other[0] = 1u; o = other;").unwrap_err();
    assert_eq!(refused.rule, "workgroup-layout");
    assert!(refused.message.contains("copied whole"), "{refused}");
}

/// A compute shader of `depth` blocks, each in the one before, of every kind in turn.
fn nested_blocks(depth: usize) -> naga::Module {
    let mut module = wgsl(&compute("", "let on = true;"));
    let function = &mut module.entry_points[0].function;
    let literal = |l| naga::Expression::Literal(l);
    let on = function
        .expressions
        .append(literal(naga::Literal::Bool(true)), naga::Span::UNDEFINED);
    let one = function
        .expressions
        .append(literal(naga::Literal::I32(1)), naga::Span::UNDEFINED);
    let mut block = naga::Block::new();
    for level in 0..depth {
        let inner = core::mem::take(&mut block);
        block = naga::Block::from_vec(vec![match level % 4 {
            0 => naga::Statement::Block(inner),
            1 => naga::Statement::If {
                condition: on,
                accept: naga::Block::new(),
                reject: inner,
            },
            2 => naga::Statement::Loop {
                body: inner,
                continuing: naga::Block::new(),
                break_if: Some(on),
            },
            _ => naga::Statement::Switch {
                selector: one,
                cases: vec![naga::SwitchCase {
                    value: naga::SwitchValue::Default,
                    body: inner,
                    fall_through: false,
                }],
            },
        }]);
    }
    function.body = block;
    module
}

/// The rule that refuses a module, asked on a stack of 1 MiB. `make` and the drop of the module
/// get a large one: they nest as deep as the module, whatever this crate does.
fn rule_on_a_small_stack(
    make: impl FnOnce() -> naga::Module + Send + 'static,
) -> Option<&'static str> {
    let spawn = |size| std::thread::Builder::new().stack_size(size);
    let whole = move || {
        let module = make();
        std::thread::scope(|scope| {
            let admit = || {
                AdmittedModule::new(&module)
                    .err()
                    .map(|refused| refused.rule)
            };
            spawn(1 << 20)
                .spawn_scoped(scope, admit)
                .unwrap()
                .join()
                .unwrap()
        })
    };
    spawn(256 << 20).spawn(whole).unwrap().join().unwrap()
}

#[test]
#[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
fn blocks_nest_as_deep_as_the_limit() {
    assert_eq!(rule_on_a_small_stack(|| nested_blocks(MAX_NESTING)), None);
    for depth in [MAX_NESTING + 1, 10_000] {
        let refused = rule_on_a_small_stack(move || nested_blocks(depth));
        assert_eq!(refused, Some("control-flow-nesting"), "{depth}");
    }
}

#[test]
#[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
fn types_nest_as_deep_as_the_limit() {
    let nested = move |depth: usize| {
        let mut module = wgsl(&compute("", "let on = true;"));
        let scalar = naga::TypeInner::Scalar(naga::Scalar::U32);
        let mut add = |inner| {
            let ty = naga::Type { name: None, inner };
            module.types.insert(ty, naga::Span::UNDEFINED)
        };
        let mut base = add(scalar);
        for _ in 1..depth {
            let size = naga::ArraySize::Constant(1.try_into().unwrap());
            base = add(naga::TypeInner::Array {
                base,
                size,
                stride: 4,
            });
        }
        module.global_variables.append(
            naga::GlobalVariable {
                name: None,
                space: naga::AddressSpace::Private,
                binding: None,
                ty: base,
                init: None,
                memory_decorations: naga::MemoryDecorations::empty(),
            },
            naga::Span::UNDEFINED,
        );
        module
    };
    assert_eq!(
        rule_on_a_small_stack(move || nested(MAX_TYPE_NESTING)),
        None
    );
    for depth in [MAX_TYPE_NESTING + 1, 10_000] {
        assert_eq!(
            rule_on_a_small_stack(move || nested(depth)),
            Some("type-nesting")
        );
    }
}

#[test]
fn a_bad_word_stream_is_refused() {
    let good = words(&admit("@compute @workgroup_size(1) fn main() {}")).to_vec();
    let refused = |words: &[u32]| finish::finish(words).map(|_| ()).unwrap_err().rule;
    assert_eq!(refused(&[]), "translation");
    let mut with = good.clone();
    with.push(2 << 16);
    assert_eq!(refused(&with), "translation");
    let mut with = good.clone();
    with.splice(5..5, [(2 << 16) | 17, 5]);
    assert_eq!(refused(&with), "capability");
    let mut with = good.clone();
    with.splice(5..5, [(2 << 16) | 10, 0]);
    assert_eq!(refused(&with), "extension");
    // A branch to a block that ends in OpUnreachable.
    let mut with = good;
    with.extend([(2 << 16) | 249, 1, (2 << 16) | 248, 1, (1 << 16) | 255]);
    assert_eq!(refused(&with), "unreachable");
}

#[test]
fn an_unreached_block_is_admitted() {
    let module = admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32>;
         fn f(x: u32) -> u32 { if x > 1u { return 1u; } else { return 2u; } }",
        "o[0] = f(o[1]);",
    ));
    assert!(!words(&module).is_empty());
}

#[test]
fn the_interface_is_reflected() {
    let module = admit(
        "struct P { a: vec4f, tail: array<vec4u> }
         @group(1) @binding(2) var<storage, read_write> p: P;
         @group(0) @binding(0) var d: texture_depth_2d;
         @group(0) @binding(1) var c: sampler_comparison;
         @group(0) @binding(2) var cube: texture_cube<f32>;
         @group(0) @binding(3) var s: sampler;
         @group(0) @binding(4) var i: texture_storage_2d_array<r32uint, write>;
         @group(3) @binding(9) var<uniform> unused: vec4f;
         var<workgroup> w: array<u32, 5>;
         @compute @workgroup_size(4, 2, 1) fn go() {
             w[p.tail[0].x] = 1u;
             p.a.x = textureSampleCompareLevel(d, c, vec2f(), 0.5)
                 + textureSampleLevel(cube, s, vec3f(), 0.0).x;
             textureStore(i, vec2i(), 0, vec4u());
         }",
    );
    assert!(module.entry(ModuleStage::Compute, "main").is_none());
    assert!(module.entry(ModuleStage::Vertex, "go").is_none());
    let stage = module.entry(ModuleStage::Compute, "go").unwrap();
    let view = stage.view();
    assert_eq!(view.workgroup, [4, 2, 1]);
    assert_eq!(view.shared, 32);
    assert!(view.admitted && !view.draw_parameters);
    let slots: Vec<_> = view
        .slots
        .iter()
        .map(|s| (s.set, s.binding, s.access, s.min_size))
        .collect();
    let texture = |view, sample| Access::Texture { view, sample };
    assert_eq!(
        slots,
        [
            (0, 0, texture(ViewKind::D2, SampleKind::Depth), 0),
            (0, 1, Access::ComparisonSampler, 0),
            (0, 2, texture(ViewKind::Cube, SampleKind::Float), 0),
            (0, 3, Access::Sampler, 0),
            (
                0,
                4,
                Access::StorageTexture {
                    view: ViewKind::D2Array,
                    format: TexelFormat::R32Uint
                },
                0
            ),
            // One element of the runtime array is required, not only the fixed part.
            (1, 2, Access::ReadWrite, 32),
        ]
    );
    assert_eq!(view.samplings, [((0, 0), (0, 1)), ((0, 2), (0, 3))]);
}

/// Every way to sample an array of cubes is admitted (DECISIONS.md #87), and only a module that
/// has one needs the device feature. naga writes every type for every stage of a module.
#[test]
fn arrays_of_cubes_are_sampled() {
    let globals = "@group(0) @binding(0) var t: texture_cube_array<f32>;
         @group(0) @binding(1) var s: sampler;
         @group(0) @binding(2) var d: texture_depth_cube_array;
         @group(0) @binding(3) var c: sampler_comparison;";
    let source = format!(
        "{globals}
         @group(0) @binding(5) var<storage, read_write> o: array<vec4f>;
         @fragment fn pixel(@location(0) at: vec3f, @location(1) @interpolate(flat) i: u32)
             -> @location(0) vec4f {{
             return textureSample(t, s, at, i) + textureSampleBias(t, s, at, i, 1.0)
                 + textureSampleCompare(d, c, at, i, 0.5);
         }}
         @compute @workgroup_size(1) fn kernel(@builtin(global_invocation_id) id: vec3u) {{
             let at = vec3f(id);
             o[0] = textureSampleLevel(t, s, at, id.x, 1.5)
                 + textureSampleGrad(t, s, at, id.x, at, at)
                 + textureGather(1, t, s, at, id.x)
                 + textureSampleCompareLevel(d, c, at, id.x, 0.5);
             o[1] = vec4f(vec4u(textureDimensions(t, 1), textureNumLayers(t), textureNumLevels(t)));
         }}"
    );
    let module = admit(&source);
    for (stage, name) in [
        (ModuleStage::Fragment, "pixel"),
        (ModuleStage::Compute, "kernel"),
    ] {
        let stage = module.entry(stage, name).unwrap();
        assert!(stage.view().cube_arrays, "{name}");
        assert_eq!(
            stage
                .code()
                .windows(2)
                .filter(|w| **w == [(2 << 16) | 17, 45])
                .count(),
            1
        );
        let texture = |sample| Access::Texture {
            view: ViewKind::CubeArray,
            sample,
        };
        let found: Vec<_> = stage.view().slots.iter().map(|s| s.access).collect();
        assert_eq!(found[0], texture(SampleKind::Float));
        assert_eq!(found[2], texture(SampleKind::Depth));
    }
    let single = admit(
        "@group(0) @binding(0) var t: texture_cube<f32>;
         @group(0) @binding(1) var s: sampler;
         @fragment fn main(@location(0) at: vec3f) -> @location(0) vec4f {
             return textureSample(t, s, at);
         }",
    );
    let single = single.entry(ModuleStage::Fragment, "main").unwrap();
    assert!(!single.view().cube_arrays);
}

/// The corrections of `finish` and the guards of `rewrite` exist because naga's writer leaves
/// these open. When this fails after an upgrade, review what the new writer emits, then the
/// corrections (DECISIONS.md #64).
#[test]
fn naga_still_needs_the_corrections() {
    let raw = |source: &str| {
        let module = wgsl(source);
        emit(
            &module,
            &validate(&module).unwrap(),
            &module.entry_points[0],
            Guards::default(),
        )
        .unwrap()
    };
    let has = |words: &[u32], instruction: &[u32]| {
        words.windows(instruction.len()).any(|w| w == instruction)
    };
    let draw = [(2 << 16) | 17, 4427];
    // SPIR-V's BaseInstance is only reachable through the SPIR-V front end's built-ins.
    let mut module = wgsl(
        "@vertex fn main(@builtin(instance_index) i: u32) -> @builtin(position) vec4f {
             return vec4f(f32(i));
         }",
    );
    module.entry_points[0].function.arguments[0].binding =
        Some(naga::Binding::BuiltIn(naga::BuiltIn::BaseInstance));
    let written = emit(
        &module,
        &validate(&module).unwrap(),
        &module.entry_points[0],
        Guards::default(),
    )
    .unwrap();
    assert!(
        !has(&written, &draw),
        "naga now declares DrawParameters itself"
    );
    let admitted = admit_module(&module);
    assert!(has(words(&admitted), &draw));
    assert!(
        admitted
            .entry(ModuleStage::Vertex, "main")
            .unwrap()
            .view()
            .draw_parameters
    );

    let source = compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<u32, 4>;
         var<workgroup> w: array<u32, 4>;",
        "o[0] = w[o[1]] << o[2];",
    );
    // Whether an array that a workgroup pointer leads to has an ArrayStride.
    let decorated = |words: &[u32]| {
        words
            .windows(4)
            .filter(|w| w[0] == ((4 << 16) | 32) && w[2] == 4)
            .any(|pointer| has(words, &[(4 << 16) | 71, pointer[3], 6]))
    };
    assert!(
        decorated(&raw(&source)),
        "naga no longer lays out workgroup arrays"
    );
    assert!(!decorated(words(&admit(&source))));

    // OpShiftLeftLogical whose count is no OpBitwiseAnd.
    let masked = |words: &[u32]| {
        let count = words
            .windows(5)
            .find(|w| w[0] == ((5 << 16) | 196))
            .unwrap()[4];
        words
            .windows(5)
            .any(|w| w[0] == ((5 << 16) | 199) && w[2] == count)
    };
    assert!(!masked(&raw(&source)), "naga now masks shift counts");
    assert!(masked(words(&admit(&source))));
}

/// The exact shape of one module that needs every guard, so that any change of the writer is
/// seen: buffer and array indices, division, float to integer, a shift, a loop, a texel load
/// and workgroup memory.
#[test]
fn the_writer_output_is_known() {
    let module = wgsl(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>;
         @group(0) @binding(1) var<storage, read> f: array<f32>;
         @group(0) @binding(2) var t: texture_2d<f32>;
         var<workgroup> w: array<i32, 4>;",
        "for (var i = 0; i < o[3]; i++) { w[i] = i32(textureLoad(t, vec2i(i), i).x); }
         o[1] = i32(f[2]) / o[0] << u32(w[o[2]]);",
    ));
    // FNV-1a over the words.
    let known = |guard| {
        let module = admit_guarded(&module, guard);
        let hash = words(&module)
            .iter()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, w| {
                (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3)
            });
        (words(&module).len(), hash)
    };
    assert_eq!(
        [
            ImageLoadGuard::Zero,
            ImageLoadGuard::Clamp,
            ImageLoadGuard::Device
        ]
        .map(known),
        [
            (870, 13_848_172_963_011_595_975),
            (850, 15_021_954_601_176_410_359),
            (855, 1_608_994_373_227_554_512)
        ],
        "the SPIR-V writer changed"
    );
}

/// The registry's own binaries that naga can read are inside the subset.
#[test]
fn registry_modules_are_in_the_subset() {
    for bytes in [
        &include_bytes!("../../shaders/reduce.spv")[..],
        include_bytes!("../../shaders/scanblock.spv"),
        include_bytes!("../../shaders/particle.spv"),
        include_bytes!("../../shaders/texsample.spv"),
        include_bytes!("../../shaders/texstore.spv"),
        include_bytes!("../../shaders/quadPS.spv"),
        include_bytes!("../../shaders/particleVS.spv"),
    ] {
        admit_module(&spirv(bytes));
    }
}

#[test]
fn stages_compare_by_content() {
    let source = "@compute @workgroup_size(1) fn a() {} @compute @workgroup_size(2) fn b() {}";
    let (first, second) = (admit(source), admit(source));
    let entry = |m: &AdmittedModule, name| m.entry(ModuleStage::Compute, name).unwrap();
    assert_eq!(entry(&first, "a"), entry(&second, "a"));
    assert_ne!(entry(&first, "a"), entry(&first, "b"));
    assert_eq!(entry(&first, "b").name(), c"b");
}

/// How often each instruction occurs in what is written for a load with these arguments.
fn load(guard: ImageLoadGuard, texture: &str, arguments: &str) -> impl Fn(u32) -> usize + use<> {
    let source = compute(
        &format!(
            "@group(0) @binding(0) var<storage, read_write> o: vec4f;
             @group(0) @binding(1) var<storage, read> at: vec4i;
             @group(0) @binding(2) var t: {texture};"
        ),
        &format!("o = vec4f(textureLoad(t, {arguments}));"),
    );
    let module = admit_guarded(&wgsl(&source), guard);
    let words = words(&module).to_vec();
    move |wanted| {
        let mut found = 0;
        let mut at = 5;
        while let Some(word) = words.get(at) {
            found += usize::from(word & 0xffff == wanted);
            at += (word >> 16) as usize;
        }
        found
    }
}

const FETCH: u32 = 95;
const QUERY_SIZE: u32 = 103;
const QUERY_SIZE_ONLY: u32 = 104;
const QUERY_LEVELS: u32 = 106;
const QUERY_SAMPLES: u32 = 107;
const SELECT: u32 = 169;
const SELECTION: u32 = 247;

/// What the guards cost in instructions (DECISIONS.md #79): the loads of a fragment shader are
/// many, and nearly all of them name level zero.
#[test]
fn a_device_that_checks_loads_gets_them_bare() {
    use ImageLoadGuard as G;
    for level in [
        "0",
        "0u",
        "vec3i(at.xy, 0).z",
        "i32(0u)",
        "array<i32, 2>(4, 0)[1]",
    ] {
        let count = load(G::Device, "texture_2d<f32>", &format!("at.xy, {level}"));
        let guards = [QUERY_SIZE, QUERY_LEVELS, SELECT, SELECTION].map(&count);
        assert_eq!((count(FETCH), guards), (1, [0; 4]), "{level}");
    }
    let count = load(G::Device, "texture_2d_array<f32>", "at.xy, at.z, 0");
    assert_eq!((count(FETCH), count(QUERY_SIZE), count(SELECT)), (1, 0, 0));
    // The device does not vouch for a level (Vulkan, "Integer Texel Coordinate Operations").
    for level in ["at.z", "u32(at.z)", "1"] {
        let count = load(G::Device, "texture_2d<f32>", &format!("at.xy, {level}"));
        let guards = [QUERY_SIZE, QUERY_LEVELS, SELECT, SELECTION].map(&count);
        assert_eq!((count(FETCH), guards), (1, [0, 1, 2, 0]), "{level}");
    }
    let count = load(G::Clamp, "texture_2d<f32>", "at.xy, 0");
    assert_eq!(
        (count(QUERY_SIZE), count(QUERY_LEVELS), count(SELECTION)),
        (1, 1, 0)
    );
    let count = load(G::Zero, "texture_2d<f32>", "at.xy, 0");
    assert_eq!(
        (count(QUERY_SIZE), count(QUERY_LEVELS), count(SELECTION)),
        (1, 1, 1)
    );
}

/// A sample is checked as a level is: Vulkan's promise names the dimensions of a view alone.
#[test]
fn samples_are_checked_by_every_guard() {
    use ImageLoadGuard as G;
    let texture = "texture_multisampled_2d<f32>";
    let count = |guard, arguments| {
        let count = load(guard, texture, arguments);
        [QUERY_SIZE_ONLY, QUERY_SAMPLES, SELECT, SELECTION].map(count)
    };
    assert_eq!(count(G::Device, "at.xy, 0"), [0; 4]);
    assert_eq!(count(G::Device, "at.xy, at.z"), [0, 1, 2, 0]);
    assert_eq!(count(G::Device, "at.xy, u32(at.z)"), [0, 1, 2, 0]);
    assert_eq!(count(G::Clamp, "at.xy, at.z"), [1, 1, 0, 0]);
    assert_eq!(count(G::Zero, "at.xy, at.z"), [1, 1, 0, 1]);
}

/// What a module says of a multisampled texture, and a query of the samples.
#[test]
fn multisampled_textures_have_an_interface_of_their_own() {
    let module = admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: vec4u;
         @group(0) @binding(1) var t: texture_multisampled_2d<f32>;
         @group(0) @binding(2) var d: texture_depth_multisampled_2d;",
        "o = vec4u(textureDimensions(t), textureNumSamples(t), textureNumSamples(d));",
    ));
    let entry = module.entry(ModuleStage::Compute, "main").unwrap();
    let found: Vec<_> = entry.view().slots.iter().map(|s| s.access).collect();
    let texture = |sample| Access::Texture {
        view: ViewKind::D2Multisampled,
        sample,
    };
    assert_eq!(
        found[1..],
        [texture(SampleKind::Float), texture(SampleKind::Depth)]
    );
}

/// naga writes the query of a level for these, which is invalid SPIR-V.
#[test]
fn layers_of_a_storage_array_are_refused() {
    let count = |texture: &str| {
        let source = compute(
            &format!(
                "@group(0) @binding(0) var<storage, read_write> o: u32;
                 @group(0) @binding(1) var t: {texture};"
            ),
            "o = textureNumLayers(t);",
        );
        AdmittedModule::new(&wgsl(&source)).map_err(|e| e.rule)
    };
    assert!(count("texture_2d_array<f32>").is_ok());
    assert!(count("texture_depth_2d_array").is_ok());
    assert_eq!(
        count("texture_storage_2d_array<r32uint, write>").err(),
        Some("image-query")
    );
}

/// A bound on the depth goes with a depth that is written, alone or in a structure (#96).
#[test]
fn a_bound_on_depth_needs_a_depth() {
    use naga::{ConservativeDepth as Depth, EarlyDepthTest as Mode};
    let alone = "@fragment fn main() -> @builtin(frag_depth) f32 { return 0.5; }";
    let beside = "struct Out { @location(0) c: vec4f, @builtin(frag_depth) d: f32 }
         @fragment fn main() -> Out { return Out(vec4f(), 0.5); }";
    let without = "@fragment fn main() -> @location(0) vec4f { return vec4f(); }";
    let refused = |module: &naga::Module| AdmittedModule::new(module).unwrap_err().rule;
    let with = |source, mode| {
        let mut module = wgsl(source);
        module.entry_points[0].early_depth_test = Some(mode);
        module
    };
    for (conservative, mode) in [(Depth::LessEqual, 15), (Depth::GreaterEqual, 14)] {
        let bound = Mode::Allow { conservative };
        for source in [alone, beside] {
            let module = admit_module(&with(source, bound));
            // `OpExecutionMode` of the one entry point.
            let modes = words(&module)
                .windows(3)
                .filter(|w| w[0] == (3 << 16) | 16)
                .map(|w| w[2]);
            assert!(modes.clone().any(|m| m == mode));
            assert!(modes.clone().any(|m| m == 12), "DepthReplacing");
        }
        assert_eq!(refused(&with(without, bound)), "depth-mode");
    }
    let unchanged = Mode::Allow {
        conservative: Depth::Unchanged,
    };
    for source in [alone, without] {
        assert_eq!(refused(&with(source, unchanged)), "depth-mode");
        assert_eq!(refused(&with(source, Mode::Force)), "depth-mode");
    }
}

/// Halves in a word need no 16-bit type and no capability (#97).
#[test]
fn halves_are_unpacked() {
    let module = admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: vec4f;
         @group(0) @binding(1) var<storage, read> w: u32;",
        "let two = unpack2x16float(w);
         o = vec4f(two, bitcast<f32>(pack2x16float(two)), quantizeToF16(two.x));",
    ));
    let capabilities = words(&module)
        .windows(2)
        .filter(|w| w[0] == (2 << 16) | 17)
        .count();
    assert_eq!(capabilities, 1, "`Shader` alone");
}

/// naga clamps with a signed one whatever the coordinates are, which is invalid SPIR-V for
/// unsigned ones, so it gets signed ones.
#[test]
fn clamped_coordinates_are_signed() {
    const BITCAST: u32 = 124;
    let clamp = |arguments| load(ImageLoadGuard::Clamp, "texture_2d<f32>", arguments)(BITCAST);
    assert_eq!(clamp("at.xy, 0"), 0);
    // The shader's own conversion to unsigned, and the one back.
    assert_eq!(clamp("vec2u(at.xy), 0"), 2);
}

/// Every texture a load is admitted for, with a level nobody can vouch for.
#[test]
fn guarded_loads_of_every_dimension_are_valid() {
    for guard in [
        ImageLoadGuard::Device,
        ImageLoadGuard::Clamp,
        ImageLoadGuard::Zero,
    ] {
        for (texture, arguments) in [
            ("texture_2d<f32>", "vec2u(at.xy), at.z"),
            ("texture_2d<u32>", "at.xy, u32(at.z)"),
            ("texture_2d_array<i32>", "at.xy, at.z, at.w"),
            ("texture_2d_array<f32>", "at.xy, u32(at.z), u32(at.w)"),
            ("texture_3d<f32>", "at.xyz, at.w"),
            ("texture_3d<f32>", "vec3u(at.xyz), at.w"),
            ("texture_depth_2d", "at.xy, at.z"),
            ("texture_depth_2d_array", "vec2u(at.xy), at.z, at.w"),
        ] {
            assert_eq!(load(guard, texture, arguments)(FETCH), 1, "{texture}");
        }
    }
}

/// Apart from the test above so that Miri runs both at once.
#[test]
fn guarded_loads_of_samples_are_valid() {
    for guard in [
        ImageLoadGuard::Device,
        ImageLoadGuard::Clamp,
        ImageLoadGuard::Zero,
    ] {
        for (texture, arguments) in [
            ("texture_multisampled_2d<f32>", "at.xy, at.z"),
            ("texture_multisampled_2d<f32>", "vec2u(at.xy), u32(at.z)"),
            ("texture_multisampled_2d<u32>", "at.xy, u32(at.z)"),
            ("texture_multisampled_2d<i32>", "vec2u(at.xy), at.z"),
            ("texture_depth_multisampled_2d", "at.xy, at.z"),
        ] {
            assert_eq!(load(guard, texture, arguments)(FETCH), 1, "{texture}");
        }
    }
}

/// Where the device checks ranges, only an index into a runtime-sized array of a read-only
/// storage buffer goes bare. The device does not see the end of anything else (DECISIONS.md #106).
#[test]
#[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
fn a_device_that_checks_ranges_gets_bare_arrays() {
    let globals = "struct S { v: vec4u, m: mat4x4f, a: array<vec4u, 4> }
         struct T { head: u32, tail: array<S> }
         @group(0) @binding(0) var<storage, read> r: array<u32>;
         @group(0) @binding(1) var<storage, read> t: T;
         @group(0) @binding(2) var<storage, read_write> w: array<u32>;
         @group(0) @binding(3) var<uniform> u: S;
         @group(0) @binding(4) var<storage, read_write> o: array<atomic<u32>>;
         var<workgroup> g: array<u32, 4>;";
    // `UMin` of GLSL.std.450, and `OpArrayLength`.
    let count = |body: &str, buffers| {
        let module = wgsl(&compute(globals, &format!("var i = w[0]; {body}")));
        let module = admit_with(&module, Guards::new(ImageLoadGuard::Clamp, buffers));
        let words = words(&module);
        let clamps = words
            .windows(5)
            .filter(|w| w[0] == ((7 << 16) | 12) && w[4] == 38);
        let lengths = words.iter().filter(|w| **w == ((5 << 16) | 68));
        (clamps.count(), lengths.count())
    };
    // The first and the last access to `w` are in every line: both constants.
    let base = count("w[0] = 1u;", BufferGuard::Device);
    assert_eq!(base, count("w[0] = 1u;", BufferGuard::Clamp));
    for (body, clamped, bare) in [
        ("w[0] = r[i];", (1, 1), (0, 0)),
        ("w[0] = r[7];", (1, 1), (0, 0)),
        ("w[0] = t.tail[i].v.x;", (1, 1), (0, 0)),
        // What lies inside of an element is clamped, the element is not.
        ("w[0] = t.tail[i].v[i];", (2, 1), (1, 0)),
        ("w[0] = t.tail[i].a[i].x;", (2, 1), (1, 0)),
        ("w[0] = u32(t.tail[i].m[i].x);", (2, 1), (1, 0)),
        ("w[0] = u32(t.tail[i].m[1][i]);", (2, 1), (1, 0)),
        // Nothing else changes.
        ("w[0] = u.a[i].x;", (1, 0), (1, 0)),
        ("w[0] = u.v[i];", (1, 0), (1, 0)),
        ("w[0] = w[i];", (1, 1), (1, 1)),
        ("w[0] = w[i32(i)];", (1, 1), (1, 1)),
        ("w[i] = 1u; w[0] = 1u;", (1, 1), (1, 1)),
        ("w[0] = atomicAdd(&o[i], 1u);", (1, 1), (1, 1)),
        ("w[0] = g[i];", (1, 0), (1, 0)),
    ] {
        let plus = |n: (usize, usize)| (base.0 + n.0, base.1 + n.1);
        assert_eq!(count(body, BufferGuard::Clamp), plus(clamped), "{body}");
        assert_eq!(count(body, BufferGuard::Device), plus(bare), "{body}");
    }
}
