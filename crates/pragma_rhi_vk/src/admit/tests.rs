#![allow(clippy::unwrap_used, clippy::panic, clippy::indexing_slicing)]
use super::*;
use crate::registry::Access;
use crate::{SampleKind, TexelFormat, ViewKind};

fn wgsl(source: &str) -> naga::Module {
    naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)))
}

fn admit(source: &str) -> AdmittedModule {
    AdmittedModule::new(&wgsl(source)).unwrap_or_else(|e| panic!("{e}"))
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

/// One case per rule of the subset. `translator-panic` and `translation` have none: no input
/// that reaches them is known.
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
            "multisampled-texture",
            compute(
                "@group(0) @binding(0) var t: texture_multisampled_2d<f32>;",
                "let x = textureNumSamples(t);",
            ),
        ),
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
        (
            "capability",
            compute(
                "@group(0) @binding(0) var t: texture_storage_1d<rgba8unorm, write>;",
                "textureStore(t, 0, vec4f());",
            ),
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
         @group(0) @binding(2) var cube: texture_cube_array<f32>;
         @group(0) @binding(3) var s: sampler;
         @group(0) @binding(4) var i: texture_storage_2d_array<r32uint, write>;
         @group(3) @binding(9) var<uniform> unused: vec4f;
         var<workgroup> w: array<u32, 5>;
         @compute @workgroup_size(4, 2, 1) fn go() {
             w[p.tail[0].x] = 1u;
             p.a.x = textureSampleCompareLevel(d, c, vec2f(), 0.5)
                 + textureSampleLevel(cube, s, vec3f(), 0, 0.0).x;
             textureStore(i, vec2i(), 0, vec4u());
         }",
    );
    assert!(module.entry(ModuleStage::Compute, "main").is_none());
    assert!(module.entry(ModuleStage::Vertex, "go").is_none());
    let stage = module.entry(ModuleStage::Compute, "go").unwrap();
    let view = stage.view();
    assert_eq!(view.workgroup, [4, 2, 1]);
    assert_eq!(view.shared, 32);
    assert!(view.cube_array && view.admitted && !view.draw_parameters);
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
            (0, 2, texture(ViewKind::CubeArray, SampleKind::Float), 0),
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
    )
    .unwrap();
    assert!(
        !has(&written, &draw),
        "naga now declares DrawParameters itself"
    );
    let admitted = AdmittedModule::new(&module).unwrap();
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

/// The exact shape of one small module, so that any change of the writer is seen.
#[test]
fn the_writer_output_is_known() {
    let module = admit(&compute(
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>;
         @group(0) @binding(1) var<storage, read> f: array<f32>;",
        "o[1] = i32(f[2]) / o[0] << 3u;",
    ));
    // FNV-1a over the words.
    let hash = words(&module)
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, w| {
            (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3)
        });
    assert_eq!(
        (words(&module).len(), hash),
        (395, 13_092_476_466_789_014_391),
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
        AdmittedModule::new(&spirv(bytes)).unwrap();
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
