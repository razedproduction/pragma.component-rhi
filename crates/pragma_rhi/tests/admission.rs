//! Application shaders on the native provider (DECISIONS.md #64): what is refused and by
//! which rule, the operations SPIR-V leaves undefined, and shaders reduced from the renderer
//! drawn on native. The programs that need a device are ignored by default.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

const FORWARD: &[u8] = include_bytes!("shaders/forward.spv");
const OUTLINE: &[u8] = include_bytes!("shaders/outline.spv");
const MASK: &[u8] = include_bytes!("shaders/mask.spv");
const EDGE: &[u8] = include_bytes!("shaders/edge.spv");
const NAN: &[u8] = include_bytes!("shaders/nan.spv");
const MEMORY: &[u8] = include_bytes!("shaders/memory.spv");
/// A construct of `refused.slang` or a texture kind of `kinds.slang`, one entry point each.
macro_rules! shaders {
    ($directory:literal: $($name:literal $value:expr),+ $(,)?) => {
        [$(($name, include_bytes!(concat!("shaders/", $directory, "/", $name, ".spv")) as &[u8], $value)),+]
    };
}

const QUAD_VS: &[u8] = include_bytes!("../../pragma_rhi_vk/shaders/quadVS.spv");

fn device(provider: Provider) -> Result<Device> {
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends: if provider == Provider::Null {
                Backends::NULL
            } else {
                Backends::VULKAN
            },
            ..Default::default()
        },
        provider,
    )?;
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    eprintln!("{provider:?}: {:?}", adapter.info());
    Ok(adapter.request_device(&DeviceDescriptor::default())?)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn le(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn spirv(d: &mut Device, words: &[u32]) -> std::result::Result<ShaderModule, RhiError> {
    d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })
}

fn module(d: &mut Device, bytes: &[u8]) -> Result<ShaderModule> {
    Ok(spirv(d, &words(bytes))?)
}

fn buffer(d: &mut Device, usage: BufferUsages, data: &[u8]) -> Result<Buffer> {
    let id = d.create_buffer(&BufferDescriptor {
        label: None,
        size: data.len() as u64,
        usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    })?;
    d.write_buffer(id, 0, data)?;
    Ok(id)
}

const fn storage(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

const UNIFORM: BindingType = BindingType::Buffer {
    ty: BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};

const fn texture(sample_type: TextureSampleType) -> BindingType {
    BindingType::Texture {
        sample_type,
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    }
}

const fn whole(buffer: Buffer) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: None,
    })
}

/// A layout and a group over it with the bindings numbered from zero.
fn group(
    d: &mut Device,
    visibility: ShaderStages,
    list: &[(BindingType, BindingResource)],
) -> Result<(BindGroupLayout, BindGroup)> {
    let entries: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(binding, (ty, _))| BindGroupLayoutEntry {
            binding: binding as u32,
            visibility,
            ty: *ty,
        })
        .collect();
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?;
    let entries: Vec<_> = list
        .iter()
        .enumerate()
        .map(|(binding, (_, resource))| BindGroupEntry {
            binding: binding as u32,
            resource: *resource,
        })
        .collect();
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?;
    Ok((layout, group))
}

fn compute(
    d: &mut Device,
    module: ShaderModule,
    entry: &str,
    layout: BindGroupLayout,
) -> Result<ComputePipeline> {
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    Ok(d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: Some(entry),
    })?)
}

fn dispatch(
    d: &mut Device,
    pipeline: ComputePipeline,
    group: BindGroup,
    size: [u32; 3],
) -> std::result::Result<(), RhiError> {
    let mut e = CommandEncoder::new(None);
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size[0], size[1], size[2]);
    }
    d.submit([e.finish()]).map(|_| ())
}

fn rule(result: std::result::Result<ShaderModule, RhiError>) -> String {
    match result {
        Ok(_) => "accepted".into(),
        Err(RhiError::ShaderRejected { rule, .. }) => rule.into(),
        Err(other) => format!("{other:?}"),
    }
}

/// A module with one more instruction after its capabilities.
fn with_capability(bytes: &[u8], capability: u32) -> Vec<u32> {
    let mut words = words(bytes);
    words.splice(5..5, [(2 << 16) | 17, capability]);
    words
}

/// The structure rules hold on Null, which has no subset: first vertex and instance included.
/// So does the rule for a loop that naga would read as endless.
#[test]
fn null_refuses_structure_and_keeps_the_rest() -> Result {
    let mut d = device(Provider::Null)?;
    let good = words(FORWARD);
    assert_eq!(rule(spirv(&mut d, &good[..4])), "header");
    let mut long = good.clone();
    long.push(2 << 16);
    assert_eq!(rule(spirv(&mut d, &long)), "instruction-length");
    assert_ne!(rule(spirv(&mut d, &good[..good.len() / 2])), "accepted");
    let mut wide = good;
    wide[3] = 65_537;
    assert_eq!(rule(spirv(&mut d, &wide)), "id-bound");
    let endless = include_bytes!("shaders/refused/loop_exit.spv");
    assert_eq!(rule(spirv(&mut d, &words(endless))), "loop-exit");
    for bytes in [FORWARD, OUTLINE, MASK, EDGE, MEMORY, QUAD_VS] {
        module(&mut d, bytes)?;
    }
    Ok(())
}

/// A module cut anywhere is refused with an error. Only a cut before the first entry point
/// leaves a module, an empty one, which the native provider refuses too.
fn refuses_cuts(provider: Provider) -> Result {
    let mut d = device(provider)?;
    for bytes in [FORWARD, OUTLINE, MASK, EDGE] {
        let all = words(bytes);
        for part in 0..48 {
            // A prime step, so that the cuts fall inside instructions and between them.
            let length = (part * all.len() / 48 + part * 7) % all.len();
            if let Ok(rest) = spirv(&mut d, &all[..length]) {
                assert_eq!(provider, Provider::Null, "{length}");
                assert!(d.shader_module_info(rest)?.entry_points.is_empty());
            }
        }
        assert_ne!(rule(spirv(&mut d, &all[..all.len() - 1])), "accepted");
        assert_eq!(rule(spirv(&mut d, &all)), "accepted");
    }
    Ok(())
}

#[test]
fn null_refuses_cut_modules() -> Result {
    refuses_cuts(Provider::Null)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_refuses_cut_modules() -> Result {
    refuses_cuts(Provider::Native)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_names_the_rule() -> Result {
    let mut d = device(Provider::Native)?;
    for bytes in [FORWARD, OUTLINE, MASK, EDGE, MEMORY, QUAD_VS] {
        module(&mut d, bytes)?;
    }
    // Geometry, linkage and variable pointers.
    for (capability, expected) in [(2, "capability"), (5, "linkage"), (4442, "pointer")] {
        let words = with_capability(MASK, capability);
        assert_eq!(rule(spirv(&mut d, &words)), expected);
    }
    let cases = shaders!("refused":
        "push_constant" "push-constants",
        "specialization" "specialization-constant",
        "int64" "scalar-width",
        "int16" "scalar-width",
        "float16" "scalar-width",
        "float64" "scalar-width",
        "subgroup" "subgroup",
        "descriptor_array" "descriptor-array",
        "unbounded_array" "descriptor-array",
        "physical_pointer" "pointer",
        "formatless_image" "formatless-storage-image",
        "multisampled" "multisampled-texture",
        "early_tests" "depth-mode",
        "one_dimensional" "capability",
        "storage_cube_array" "capability",
        "image_atomic" "image-atomic",
        "vertex_write" "graphics-storage",
        "loop_exit" "loop-exit",
        "draw_parameters" "accepted",
    );
    for (name, bytes, expected) in cases {
        assert_eq!(rule(spirv(&mut d, &words(bytes))), expected, "{name}");
    }
    Ok(())
}

/// A pipeline outlives its module, and a refused module leaves the device working.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_pipelines_outlive_their_module() -> Result {
    let mut d = device(Provider::Native)?;
    let shader = module(&mut d, EDGE)?;
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&[1, 2, 0, 0]))?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &[0; 64])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    d.destroy_shader_module(shader)?;
    assert_ne!(rule(spirv(&mut d, &[0; 8])), "accepted");
    dispatch(&mut d, pipeline, bound, [1, 1, 1])?;
    assert_eq!(words(&d.read_buffer(output, 0, 4)?), [1 << 2]);
    Ok(())
}

const RESULTS: usize = 16;

/// What `edge.slang` must compute: shift counts taken modulo 32, `x / 0 = x`, `x % 0 = 0`,
/// `MIN / -1 = MIN`, conversions clamped to the largest float in range with NaN as zero, and
/// indices clamped to the last element. The last result also reads a read-only buffer outside of
/// its range, where a device that checks by itself gives something else: see [`stays_in_range`].
fn oracle(rows: &[[u32; 4]], at: usize) -> [u32; RESULTS] {
    let [a, b, f, index] = rows[at];
    let f = f32::from_bits(f);
    let (x, y) = (a as i32, b as i32);
    let signed = |f: f32| (f.clamp(-2_147_483_648.0, 2_147_483_520.0)) as i32 as u32;
    let last = index.min(3);
    [
        a.wrapping_shl(b),
        a.wrapping_shr(b),
        x.wrapping_shr(b) as u32,
        a.checked_div(b).unwrap_or(a),
        a.checked_rem(b).unwrap_or(0),
        x.checked_div(y).unwrap_or(x) as u32,
        x.checked_rem(y).unwrap_or(0) as u32,
        signed(f),
        f.clamp(0.0, 4_294_967_040.0) as u32,
        signed(f),
        1,
        signed(-f),
        a.wrapping_shl(b).wrapping_add(2),
        104,
        204,
        (last + 1) ^ rows[(index as usize).min(rows.len() - 1)][0],
    ]
}

/// What `nan.slang` must compute: a comparison with a NaN is false, `!=` is true. With `exchanged`
/// each is the other kind of SPIR-V, whose result differs for a NaN alone.
fn comparisons(a: f32, b: f32, exchanged: bool) -> u32 {
    let nan = (a.is_nan() || b.is_nan()) && exchanged;
    let differ = (a != b) != nan;
    let ordered = [a < b, a > b, a <= b, a >= b].map(|on| on != nan);
    [differ, (a == b) != nan]
        .into_iter()
        .chain(ordered)
        .chain(ordered.map(|on| !on))
        .chain([differ, false, differ, differ])
        .enumerate()
        .fold(u32::from(differ) << 19, |bits, (n, on)| {
            bits | u32::from(on) << n
        })
}

/// Every comparison of floats in SPIR-V as its other kind: ordered or not (opcodes 180 to 191).
fn exchange(code: &[u8]) -> Vec<u8> {
    let mut code = code.to_vec();
    let mut at = 20;
    while at < code.len() {
        if (180..=191).contains(&code[at]) && code[at + 1] == 0 {
            code[at] ^= 1;
        }
        at += 4 * usize::from(u16::from_le_bytes([code[at + 2], code[at + 3]]));
    }
    code
}

/// DECISIONS.md #107: naga reads and writes every comparison of floats as an ordered one.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_compares_with_a_nan() -> Result {
    let mut d = device(Provider::Native)?;
    let reals = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7f80_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        -1.5,
        -0.0,
        0.0,
        1.0,
    ];
    let rows: Vec<[f32; 2]> = reals.iter().flat_map(|a| reals.map(|b| [*a, b])).collect();
    let bits: Vec<u32> = rows.as_flattened().iter().map(|f| f.to_bits()).collect();
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&bits))?;
    let size = rows.len() * 4;
    let output = buffer(&mut d, BufferUsages::STORAGE, &vec![0xcd; size])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    for (code, exchanged) in [(NAN.to_vec(), false), (exchange(NAN), true)] {
        let shader = module(&mut d, &code)?;
        let pipeline = compute(&mut d, shader, "nan", layout)?;
        dispatch(&mut d, pipeline, bound, [rows.len() as u32, 1, 1])?;
        let got = words(&d.read_buffer(output, 0, size as u64)?);
        let wrong: Vec<String> = rows
            .iter()
            .zip(&got)
            .filter_map(|([a, b], found)| {
                let expected = comparisons(*a, *b, exchanged);
                (*found != expected).then(|| format!("{a} {b}: {found:#x}, not {expected:#x}"))
            })
            .collect();
        assert!(
            wrong.is_empty(),
            "{exchanged}, {} wrong: {wrong:#?}",
            wrong.len()
        );
    }
    Ok(())
}

/// Whether the last result is right for an index outside of the buffer: zero or a value of the
/// bound range was read (DECISIONS.md #106).
fn stays_in_range(rows: &[[u32; 4]], at: usize, found: u32) -> bool {
    let index = rows[at][3];
    let read = found ^ (index.min(3) + 1);
    index as usize >= rows.len() && (read == 0 || rows.iter().any(|row| row[0] == read))
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_defines_the_undefined() -> Result {
    let mut d = device(Provider::Native)?;
    let integers = [
        0,
        1,
        7,
        31,
        32,
        33,
        63,
        64,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        u32::MAX - 1,
        u32::MAX,
    ];
    let reals = [
        f32::NAN.to_bits(),
        0xffc0_0001,
        0x7f80_0001,
        0xff80_0001,
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
        f32::MAX.to_bits(),
        f32::MIN.to_bits(),
        2_147_483_648.0f32.to_bits(),
        (-2_147_483_648.0f32).to_bits(),
        2_147_483_520.0f32.to_bits(),
        4_294_967_296.0f32.to_bits(),
        4_294_967_040.0f32.to_bits(),
        (-1.5f32).to_bits(),
        (-0.0f32).to_bits(),
        1.99f32.to_bits(),
        1e-40f32.to_bits(),
    ];
    let mut rows = Vec::new();
    for a in integers {
        for b in integers {
            let n = rows.len();
            rows.push([
                a,
                b,
                reals[n % reals.len()],
                integers[(n / 3) % integers.len()],
            ]);
        }
    }
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(rows.as_flattened()))?;
    let size = rows.len() * RESULTS * 4;
    let output = buffer(&mut d, BufferUsages::STORAGE, &vec![0xcd; size])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    let shader = module(&mut d, EDGE)?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    dispatch(&mut d, pipeline, bound, [rows.len() as u32, 1, 1])?;
    let got = words(&d.read_buffer(output, 0, size as u64)?);
    let mut wrong = Vec::new();
    for (at, row) in rows.iter().enumerate() {
        for (n, expected) in oracle(&rows, at).into_iter().enumerate() {
            let found = got[at * RESULTS + n];
            let last = n + 1 == RESULTS;
            if found != expected && !(last && stays_in_range(&rows, at, found)) {
                wrong.push(format!(
                    "result {n} of {row:x?}: {found:#x}, not {expected:#x}"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong: {:#?}",
        wrong.len(),
        &wrong[..wrong.len().min(12)]
    );
    Ok(())
}

/// Words of an `Item` of `memory.slang`.
const ITEM: usize = 28;

/// What `memory.slang` must compute.
fn remembered(item: &[u32]) -> Vec<u32> {
    let mut out = item.to_vec();
    let primes = [2, 3, 5, 7, 11];
    let key = item[0];
    let mut sorted = [item[4], item[5], item[6], item[7]];
    sorted.sort_unstable();
    let class = match key % 4 {
        0 => primes[key as usize % 5],
        1 => primes
            .iter()
            .position(|p| *p > key)
            .map_or(100, |i| i as u32),
        2 => sorted[2] + primes[2],
        _ => key,
    };
    out[4..8].copy_from_slice(&[sorted[0], sorted[1] + 3, sorted[2] + 5, class]);
    for (n, by) in [2, 3, 4].into_iter().enumerate() {
        out[8 + n * 4] *= by;
        out[9 + n * 4] *= by;
        out[10 + n * 4] += by;
    }
    for (n, add) in [1.0, 4.0, 9.0].into_iter().enumerate() {
        out[24 + n] = (f32::from_bits(item[20 + n]) + add).to_bits();
    }
    out
}

/// Structures and arrays keep their values in local, static and workgroup memory, whose types
/// must not share a layout with the buffer they came from.
fn keeps_memory(provider: Provider) -> Result {
    let mut d = device(provider)?;
    let mut items = Vec::new();
    for key in 0..40u32 {
        let mut item = [0u32; ITEM];
        for (n, word) in item.iter_mut().enumerate().take(19) {
            *word = (key * 37 + n as u32 * 53) % 101;
        }
        item[0] = key;
        for n in 0..3 {
            item[20 + n] = ((key + n as u32) as f32).to_bits();
        }
        // The padding of each part.
        (item[1], item[2], item[3], item[11], item[15]) = (0, 0, 0, 0, 0);
        items.extend(item);
    }
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&items))?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &vec![0; items.len() * 4])?;
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[
            (storage(true), whole(input)),
            (storage(false), whole(output)),
        ],
    )?;
    let shader = module(&mut d, MEMORY)?;
    let pipeline = compute(&mut d, shader, "memory", layout)?;
    dispatch(&mut d, pipeline, bound, [40, 1, 1])?;
    let got = words(&d.read_buffer(output, 0, items.len() as u64 * 4)?);
    for (n, (item, got)) in items.chunks(ITEM).zip(got.chunks(ITEM)).enumerate() {
        assert_eq!(remembered(item), got, "item {n}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_keeps_what_memory_holds() -> Result {
    keeps_memory(Provider::Native)
}

/// Far more invocations than elements write past the bound range: nothing outside it changes.
/// A range too small for one element is refused, so a runtime array is never empty.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_stays_inside_the_binding() -> Result {
    let mut d = device(Provider::Native)?;
    let input = buffer(&mut d, BufferUsages::STORAGE, &le(&[1, 1, 0, 0]))?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &[0xcd; 1024])?;
    let part = |size| {
        BindingResource::Buffer(BufferBinding {
            buffer: output,
            offset: 256,
            size: core::num::NonZeroU64::new(size),
        })
    };
    let kinds = [storage(true), storage(false)];
    let (layout, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[(kinds[0], whole(input)), (kinds[1], part(68))],
    )?;
    let shader = module(&mut d, EDGE)?;
    let pipeline = compute(&mut d, shader, "edge", layout)?;
    dispatch(&mut d, pipeline, bound, [64, 1, 1])?;
    let after = d.read_buffer(output, 0, 1024)?;
    assert!(
        after[..256]
            .iter()
            .chain(&after[256 + 68..])
            .all(|b| *b == 0xcd)
    );
    assert_ne!(after[256..260], [0xcd; 4]);

    let short = buffer(&mut d, BufferUsages::STORAGE, &[0; 12])?;
    let (_, bound) = group(
        &mut d,
        ShaderStages::COMPUTE,
        &[(kinds[0], whole(short)), (kinds[1], part(64))],
    )?;
    assert!(dispatch(&mut d, pipeline, bound, [1, 1, 1]).is_err());
    Ok(())
}

/// A pipeline and a group over bindings with these numbers.
fn numbered(
    d: &mut Device,
    shader: ShaderModule,
    entry: &str,
    list: &[(u32, BindingType, BindingResource)],
) -> Result<(ComputePipeline, BindGroup)> {
    let entries: Vec<_> = list
        .iter()
        .map(|(binding, ty, _)| BindGroupLayoutEntry {
            binding: *binding,
            visibility: ShaderStages::COMPUTE,
            ty: *ty,
        })
        .collect();
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?;
    let entries: Vec<_> = list
        .iter()
        .map(|(binding, _, resource)| BindGroupEntry {
            binding: *binding,
            resource: *resource,
        })
        .collect();
    let group = d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?;
    Ok((compute(d, shader, entry, layout)?, group))
}

/// A square texture of two texels a side; layer `n` of a colour one holds the red value `n`.
fn small(d: &mut Device, format: TextureFormat, layers: u32) -> Result<Texture> {
    let depth = format == TextureFormat::Depth32Float;
    let size = Extent3d {
        width: 2,
        height: 2,
        depth_or_array_layers: layers,
    };
    let texture = d.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::TEXTURE_BINDING
            | if depth {
                TextureUsages::RENDER_ATTACHMENT
            } else {
                TextureUsages::COPY_DST | TextureUsages::COPY_SRC | TextureUsages::STORAGE_BINDING
            },
    })?;
    let mut e = CommandEncoder::new(None);
    for layer in 0..layers {
        if depth {
            let view = d.create_texture_view(
                texture,
                &TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::D2),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..Default::default()
                },
            )?;
            // 0.5 in the first layer, 0.75 in the second.
            let value = if layer == 0 { 0.5 } else { 0.75 };
            e.begin_render_pass(&RenderPassDescriptor {
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(value),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        } else {
            let source = buffer(
                d,
                BufferUsages::COPY_SRC,
                &le(&[0xff00_0000 | layer; 4 * 64]),
            )?;
            e.copy_buffer_to_texture(
                TexelCopyBufferInfo {
                    buffer: source,
                    layout: TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: None,
                    },
                },
                TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                },
                Extent3d {
                    width: 2,
                    height: 2,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    d.submit([e.finish()])?;
    Ok(texture)
}

/// Depth textures, comparison samplers, cube and array textures: which are accepted, and what
/// they read. The two that are not are refused by naga's front end, on every provider.
#[allow(clippy::too_many_lines)]
fn texture_kinds(provider: Provider) -> Result {
    use TextureViewDimension as V;
    let mut d = device(provider)?;
    let blocked = shaders!("kinds":
        "compare_and_read" "Invalid access into expression",
        "read_layers_constant" "translator-panic",
    );
    for (name, bytes, expected) in blocked {
        let found = rule(spirv(&mut d, &words(bytes)));
        assert!(found.contains(expected), "{name}: {found}");
    }

    let depth = small(&mut d, TextureFormat::Depth32Float, 2)?;
    let color = small(&mut d, TextureFormat::Rgba8Unorm, 6)?;
    let nearest = d.create_sampler(&SamplerDescriptor::default())?;
    let compare = d.create_sampler(&SamplerDescriptor {
        compare: Some(CompareFunction::Less),
        ..Default::default()
    })?;
    let view = |d: &mut Device, texture, dimension, layers| {
        d.create_texture_view(
            texture,
            &TextureViewDescriptor {
                dimension: Some(dimension),
                array_layer_count: Some(layers),
                ..Default::default()
            },
        )
    };
    let textures = [
        (3, V::D2, depth, 1),
        (4, V::Cube, color, 6),
        (5, V::D2Array, color, 6),
        (6, V::D2Array, depth, 2),
    ];
    let float = TextureSampleType::Float { filterable: false };
    // The red of layer `n` is `n / 255`.
    let red = |n: f32| n / 255.0;
    let cases = shaders!("kinds":
        "read_depth" (3, float, false, [0.5, 0.5]),
        "compare_depth" (3, TextureSampleType::Depth, true, [1.0, 0.0]),
        "compare_layers" (6, TextureSampleType::Depth, true, [0.0, 1.0]),
        "read_cube" (4, float, false, [red(0.0), red(5.0)]),
        "read_layers" (5, float, false, [red(1.0), red(2.0)]),
    );
    for (name, bytes, (binding, sample_type, compares, expected)) in cases {
        let output = buffer(&mut d, BufferUsages::STORAGE, &[0xcd; 8])?;
        let (_, view_dimension, texture, layers) = textures[binding as usize - 3];
        let bound = view(&mut d, texture, view_dimension, layers)?;
        let (sampler, ty) = if compares {
            (compare, SamplerBindingType::Comparison)
        } else {
            (nearest, SamplerBindingType::NonFiltering)
        };
        let shader = module(&mut d, bytes)?;
        let (pipeline, group) = numbered(
            &mut d,
            shader,
            name,
            &[
                (0, storage(false), whole(output)),
                (
                    1 + u32::from(compares),
                    BindingType::Sampler(ty),
                    BindingResource::Sampler(sampler),
                ),
                (
                    binding,
                    BindingType::Texture {
                        sample_type,
                        view_dimension,
                        multisampled: false,
                    },
                    BindingResource::TextureView(bound),
                ),
            ],
        )?;
        dispatch(&mut d, pipeline, group, [1, 1, 1])?;
        let found = words(&d.read_buffer(output, 0, 8)?);
        assert_eq!(found, expected.map(f32::to_bits), "{name}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_reads_every_texture_kind() -> Result {
    texture_kinds(Provider::Native)
}

/// Texels outside an image read zero, by coordinate and by level, and writes there are lost.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_stays_inside_the_image() -> Result {
    let mut d = device(Provider::Native)?;
    let color = small(&mut d, TextureFormat::Rgba8Unorm, 1)?;
    let image = small(&mut d, TextureFormat::Rgba8Unorm, 1)?;
    let read = d.create_texture_view(color, &TextureViewDescriptor::default())?;
    let write = d.create_texture_view(image, &TextureViewDescriptor::default())?;
    let output = buffer(&mut d, BufferUsages::STORAGE, &[0xcd; 8])?;
    let shader = module(&mut d, include_bytes!("shaders/kinds/outside.spv"))?;
    let (pipeline, group) = numbered(
        &mut d,
        shader,
        "outside",
        &[
            (0, storage(false), whole(output)),
            (
                7,
                texture(TextureSampleType::Float { filterable: true }),
                BindingResource::TextureView(read),
            ),
            (
                8,
                BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba8Unorm,
                    view_dimension: TextureViewDimension::D2,
                },
                BindingResource::TextureView(write),
            ),
        ],
    )?;
    dispatch(&mut d, pipeline, group, [1, 1, 1])?;
    assert_eq!(words(&d.read_buffer(output, 0, 8)?), [0, 0]);
    let out = buffer(&mut d, BufferUsages::COPY_DST, &[0; 512])?;
    let mut e = CommandEncoder::new(None);
    e.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: image,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        TexelCopyBufferInfo {
            buffer: out,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 1,
        },
    );
    d.submit([e.finish()])?;
    let texels = words(&d.read_buffer(out, 0, 512)?);
    let black = 0xff00_0000;
    assert_eq!([texels[0], texels[1], texels[64]], [black; 3]);
    assert_eq!(texels[65], 0xff00_ff00);
    Ok(())
}

const SIDE: u32 = 64;

const EXTENT: Extent3d = Extent3d {
    width: SIDE,
    height: SIDE,
    depth_or_array_layers: 1,
};

fn target(
    d: &mut Device,
    format: TextureFormat,
    usage: TextureUsages,
) -> Result<(Texture, TextureView)> {
    let texture = d.create_texture(&TextureDescriptor {
        label: None,
        size: EXTENT,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::COPY_SRC,
    })?;
    let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
    Ok((texture, view))
}

fn read(d: &mut Device, texture: Texture) -> Result<Vec<u32>> {
    let out = buffer(d, BufferUsages::COPY_DST, &vec![0; (256 * SIDE) as usize])?;
    let mut e = CommandEncoder::new(None);
    e.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        TexelCopyBufferInfo {
            buffer: out,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: None,
            },
        },
        EXTENT,
    );
    d.submit([e.finish()])?;
    Ok(words(&d.read_buffer(out, 0, u64::from(256 * SIDE))?))
}

/// What the three reduced renderer shaders draw and compute.
struct Frame {
    color: Vec<u32>,
    ids: Vec<u32>,
    outlined: Vec<u32>,
    mask: Vec<u32>,
}

/// Column-major: scale, then translation.
fn matrix(scale: f32, x: f32, y: f32) -> [f32; 16] {
    let mut m = [0.0; 16];
    (m[0], m[5], m[10], m[15]) = (scale, scale, scale, 1.0);
    (m[12], m[13]) = (x, y);
    m
}

/// Two skinned grids with object ids 3 and 5, an outline around them, and a half-size mask.
#[allow(clippy::too_many_lines)]
fn frame(d: &mut Device) -> Result<Frame> {
    use ShaderStages as S;
    let sampled = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    let (color, color_view) = target(d, TextureFormat::Rgba8Unorm, sampled)?;
    let (ids, ids_view) = target(d, TextureFormat::R32Uint, sampled)?;
    let (albedo, albedo_view) = target(
        d,
        TextureFormat::Rgba8Unorm,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    )?;
    let texels: Vec<u32> = (0..SIDE * SIDE)
        .map(|i| {
            let (x, y) = (i % SIDE, i / SIDE);
            let checker = (((x / 8) ^ (y / 8)) & 1) * 200;
            0xff00_0000 | (x * 4) | ((y * 4) << 8) | (checker << 16)
        })
        .collect();
    let mut e = CommandEncoder::new(None);
    let source = buffer(d, BufferUsages::COPY_SRC, &le(&texels))?;
    e.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: source,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIDE * 4),
                rows_per_image: None,
            },
        },
        TexelCopyTextureInfo {
            texture: albedo,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        EXTENT,
    );
    let sampler = d.create_sampler(&SamplerDescriptor {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..Default::default()
    })?;

    let mut view = matrix(1.0, 0.0, 0.0).to_vec();
    view.extend([0.8, 0.0, 0.0, 0.0]);
    let view = buffer(d, BufferUsages::UNIFORM, &floats(&view))?;
    let material = buffer(
        d,
        BufferUsages::UNIFORM,
        &floats(&[1.0, 0.9, 0.8, 1.0, 0.25, 0.0, 0.0, 0.0]),
    )?;
    let mut records = Vec::new();
    for (object, x) in [(3u32, -0.45f32), (5, 0.4)] {
        records.push(matrix(0.8, x, 0.0));
        let mut extra = [0.0; 16];
        (extra[12], extra[13]) = (f32::from_bits(object), f32::from_bits(4));
        records.push(extra);
    }
    for joint in 0..4u8 {
        let at = f32::from(joint);
        records.push(matrix(1.0 - 0.1 * at, 0.05 * at, 0.1 * at - 0.1));
    }
    let records = buffer(d, BufferUsages::STORAGE, &floats(records.as_flattened()))?;
    let (view_layout, view_group) = group(d, S::VERTEX_FRAGMENT, &[(UNIFORM, whole(view))])?;
    let (material_layout, material_group) = group(
        d,
        S::FRAGMENT,
        &[
            (UNIFORM, whole(material)),
            (
                texture(TextureSampleType::Float { filterable: true }),
                BindingResource::TextureView(albedo_view),
            ),
            (
                BindingType::Sampler(SamplerBindingType::Filtering),
                BindingResource::Sampler(sampler),
            ),
        ],
    )?;
    let (record_layout, record_group) = group(d, S::VERTEX, &[(storage(true), whole(records))])?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[view_layout, material_layout, record_layout],
    })?;
    // Both stages in one source module, which an NVIDIA driver once mixed up.
    let forward = module(d, FORWARD)?;
    let attribute = |format, offset, shader_location| VertexAttribute {
        format,
        offset,
        shader_location,
    };
    let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: forward,
            entry_point: Some("vs_skin"),
            buffers: &[VertexBufferLayout {
                array_stride: 40,
                step_mode: VertexStepMode::Vertex,
                attributes: &[
                    attribute(VertexFormat::Float32x4, 0, 0),
                    attribute(VertexFormat::Float32x2, 16, 1),
                    attribute(VertexFormat::Float32x2, 24, 2),
                    attribute(VertexFormat::Uint8x4, 32, 3),
                    attribute(VertexFormat::Unorm8x4, 36, 4),
                ],
            }],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: forward,
            entry_point: Some("fs_ids"),
            targets: &[
                Some(TextureFormat::Rgba8Unorm.into()),
                Some(TextureFormat::R32Uint.into()),
            ],
        }),
    })?;
    let mut vertices = Vec::new();
    for cell in 0..16u8 {
        let (left, bottom) = (f32::from(cell % 4) / 4.0, f32::from(cell / 4) / 4.0);
        for (dx, dy) in [
            (0.0, 0.0),
            (0.25, 0.0),
            (0.25, 0.25),
            (0.0, 0.0),
            (0.25, 0.25),
            (0.0, 0.25),
        ] {
            let (x, y) = (left + dx, bottom + dy);
            vertices.extend(floats(&[
                x - 0.5,
                y - 0.5,
                0.25,
                1.0,
                x - 0.5,
                y - 0.5,
                x,
                y,
            ]));
            vertices.extend([0, 1, 2, 3]);
            let (right, top) = ((x * 127.0) as u8, (y * 127.0) as u8);
            vertices.extend([127 - right, right, 128 - top, top]);
        }
    }
    let vertices = buffer(d, BufferUsages::VERTEX, &vertices)?;

    let (outlined, outlined_view) = target(
        d,
        TextureFormat::Rgba8Unorm,
        TextureUsages::RENDER_ATTACHMENT,
    )?;
    let mut head = vec![0.0f32; 20];
    head[..8].copy_from_slice(&[1.0, 0.5, 0.0, 1.0, 0.0, 0.5, 1.0, 1.0]);
    head[16..18].copy_from_slice(&[3.0, 1.5]);
    let mut head = floats(&head);
    head.extend(le(&[8, 4, 0, 0]));
    let head = buffer(d, BufferUsages::STORAGE, &head)?;
    let groups = buffer(d, BufferUsages::STORAGE, &le(&[0, 0, 0, 1, 0, 2, 0, 0]))?;
    let (outline_layout, outline_group) = group(
        d,
        S::FRAGMENT,
        &[
            (
                texture(TextureSampleType::Uint),
                BindingResource::TextureView(ids_view),
            ),
            (storage(true), whole(head)),
            (storage(true), whole(groups)),
        ],
    )?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[outline_layout],
    })?;
    let shader = module(d, OUTLINE)?;
    let outline = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module: shader,
            entry_point: Some("vs"),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: shader,
            entry_point: Some("fs"),
            targets: &[Some(TextureFormat::Rgba8Unorm.into())],
        }),
    })?;

    let packed = buffer(
        d,
        BufferUsages::STORAGE,
        &vec![0; (SIDE / 2 * SIDE / 2) as usize],
    )?;
    let (mask_layout, mask_group) = group(
        d,
        S::COMPUTE,
        &[
            (
                texture(TextureSampleType::Float { filterable: true }),
                BindingResource::TextureView(color_view),
            ),
            (storage(false), whole(packed)),
        ],
    )?;
    let shader = module(d, MASK)?;
    let mask = compute(d, shader, "mask", mask_layout)?;

    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[
                Some(RenderPassColorAttachment::clear(
                    color_view,
                    Color::default(),
                )),
                Some(RenderPassColorAttachment::clear(ids_view, Color::default())),
            ],
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, view_group, &[]);
        pass.set_bind_group(1, material_group, &[]);
        pass.set_bind_group(2, record_group, &[]);
        pass.set_vertex_buffer(0, vertices, 0, None);
        pass.draw(0..96, 0..2);
    }
    {
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                outlined_view,
                Color::default(),
            ))],
            ..Default::default()
        });
        pass.set_pipeline(outline);
        pass.set_bind_group(0, outline_group, &[]);
        pass.draw(0..3, 0..1);
    }
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(mask);
        pass.set_bind_group(0, mask_group, &[]);
        pass.dispatch_workgroups(1, 4, 1);
    }
    d.submit([e.finish()])?;
    Ok(Frame {
        color: read(d, color)?,
        ids: read(d, ids)?,
        outlined: read(d, outlined)?,
        mask: words(&d.read_buffer(packed, 0, u64::from(SIDE / 2 * SIDE / 2))?),
    })
}

fn channel(texel: u32, index: u32) -> u32 {
    (texel >> (8 * index)) & 255
}

/// The picture is the one the scene describes, so that two equal blanks do not pass.
fn check(frame: &Frame) {
    let count = |id| frame.ids.iter().filter(|v| **v == id).count();
    let outlined = |color: u32| {
        let near = |c: u32| {
            channel(c, 3) != 0 && (0..3).all(|i| channel(c, i).abs_diff(channel(color, i)) < 2)
        };
        frame.outlined.iter().filter(|c| near(**c)).count()
    };
    let lit = frame
        .color
        .iter()
        .filter(|c| **c & 0x00ff_ffff != 0)
        .count();
    let found = (
        count(3),
        count(5),
        count(0),
        lit,
        outlined(0x0000_80ff),
        outlined(0x00ff_8000),
    );
    eprintln!("ids 3, 5 and none; lit; outlined 1 and 2: {found:?}");
    assert!(found.0 > 200 && found.1 > 200 && found.2 > 1000 && found.3 > 400);
    assert!(found.4 > 60 && found.5 > 30);
    assert!(frame.mask.iter().any(|w| *w != 0));
}

/// The frame both providers drew on lavapipe on 2026-12-24, before wgpu was removed: colour, ids
/// as bytes, outline and mask (DECISIONS.md #83).
const FRAME: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/expected/renderer-frame.bin"
);

/// Ids are the expected ones and each channel is within one step of 255 on a software adapter. A
/// GPU may put an edge elsewhere, so there the differences are only printed.
/// `PRAGMA_BLESS=1` writes the file instead.
fn check_expected(adapter: &AdapterInfo, frame: &Frame) -> Result {
    let ids = frame
        .ids
        .iter()
        .map(|id| u8::try_from(*id))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let found = [
        le(&frame.color),
        ids.clone(),
        le(&frame.outlined),
        le(&frame.mask),
    ]
    .concat();
    if std::env::var_os("PRAGMA_BLESS").is_some() {
        return Ok(std::fs::write(FRAME, found)?);
    }
    let expected = std::fs::read(FRAME)?;
    assert_eq!(found.len(), expected.len());
    let at = frame.color.len() * 4;
    let ids = ids
        .iter()
        .zip(&expected[at..])
        .filter(|(a, b)| a != b)
        .count();
    let steps = found.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b));
    let (different, largest) = (
        steps.clone().filter(|s| *s != 0).count(),
        steps.max().unwrap_or(0),
    );
    eprintln!(
        "expected frame on {}: {ids} ids and {different} bytes differ, by at most {largest}",
        adapter.name
    );
    assert!(adapter.device_type != DeviceType::Cpu || (ids == 0 && largest <= 1));
    Ok(())
}

/// The first adapter of a hardware provider, as [`device`] takes it.
fn adapter_info(provider: Provider) -> Result<AdapterInfo> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    let adapters = Instance::try_new(&desc, provider)?.try_adapters()?;
    Ok(adapters.first().ok_or("no adapter")?.info().clone())
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_draws_renderer_shaders() -> Result {
    let frame = frame(&mut device(Provider::Native)?)?;
    check(&frame);
    check_expected(&adapter_info(Provider::Native)?, &frame)
}
