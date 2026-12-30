//! The limits a native adapter reports, at the exact value and one above (DECISIONS.md #66):
//! the exact value works down to the driver, one more is the facade's own error. Run with
//! `--ignored` on a Vulkan device.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes; the assertion helper is outside a `#[test]`.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::panic
)]
use pragma_rhi::*;
use std::error::Error;
use std::num::NonZeroU64;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

fn adapter() -> Result<Adapter> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    let adapter = Instance::try_new(&desc, Provider::Native)?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    eprintln!("{}: {:#?}", adapter.info().name, adapter.limits());
    Ok(adapter)
}

/// A device with the adapter's limits, changed by `change`.
fn device(change: impl FnOnce(&mut Limits)) -> Result<Device> {
    let adapter = adapter()?;
    let mut required_limits = *adapter.limits();
    change(&mut required_limits);
    Ok(adapter.request_device(&DeviceDescriptor {
        required_limits,
        ..Default::default()
    })?)
}

/// Requires the facade's limit error with this name.
#[track_caller]
fn exceeds<T: std::fmt::Debug>(result: std::result::Result<T, RhiError>, name: &str) {
    match result {
        Err(RhiError::LimitExceeded {
            limit,
            requested,
            max,
            ..
        }) => {
            assert_eq!(limit, name);
            assert!(requested > max);
        }
        other => panic!("expected `{name}` to be exceeded, got {other:?}"),
    }
}

// -- shaders ------------------------------------------------------------------------------

/// Writes SPIR-V 1.3 modules with as many inputs, outputs and buffers as a test needs.
struct Assembler {
    words: Vec<u32>,
    next: u32,
}

const FLOAT: u32 = 1;
const VEC4: u32 = 2;
const UINT: u32 = 3;
const VOID: u32 = 4;
const FUNCTION: u32 = 5;
const MAIN: u32 = 6;
const ZERO: u32 = 7;
const WHITE: u32 = 9;
const ORIGIN: u32 = 10;
const FIRST: u32 = 11;

impl Assembler {
    /// The start of a module whose entry point has this execution model and interface.
    fn new(model: u32, interface: &[u32]) -> Self {
        let mut a = Self {
            words: vec![0x0723_0203, 0x0001_0300, 0, 4096, 0],
            next: 1024,
        };
        a.op(17, &[1]); // OpCapability Shader
        a.op(14, &[0, 1]); // OpMemoryModel Logical GLSL450
        let name = [u32::from_le_bytes(*b"main"), 0];
        a.op(15, &[&[model, MAIN], &name[..], interface].concat()); // OpEntryPoint
        a
    }
    fn op(&mut self, code: u32, operands: &[u32]) {
        self.words.push((operands.len() as u32 + 1) << 16 | code);
        self.words.extend(operands);
    }
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }
    fn types(&mut self) {
        self.op(22, &[FLOAT, 32]);
        self.op(23, &[VEC4, FLOAT, 4]);
        self.op(21, &[UINT, 32, 0]);
        self.op(19, &[VOID]);
        self.op(33, &[FUNCTION, VOID]);
        self.op(43, &[UINT, ZERO, 0]);
        let [f0, f1] = [self.id(), self.id()];
        self.op(43, &[FLOAT, f0, 0]);
        self.op(43, &[FLOAT, f1, 1.0f32.to_bits()]);
        self.op(44, &[VEC4, WHITE, f1, f1, f1, f1]);
        self.op(44, &[VEC4, ORIGIN, f0, f0, f0, f1]);
    }
    fn begin(&mut self) {
        self.op(54, &[VOID, MAIN, 0, FUNCTION]);
        let label = self.id();
        self.op(248, &[label]);
    }
    fn load(&mut self, ty: u32, pointer: u32) -> u32 {
        let id = self.id();
        self.op(61, &[ty, id, pointer]);
        id
    }
    fn finish(mut self) -> Vec<u32> {
        self.op(253, &[]);
        self.op(56, &[]);
        self.words
    }
}

/// A compute stage of this workgroup size that writes `shared` words of workgroup memory.
fn compute(size: [u32; 3], shared: u32) -> Vec<u32> {
    let mut a = Assembler::new(5, &[]);
    a.op(16, &[MAIN, 17, size[0], size[1], size[2]]); // LocalSize
    a.types();
    let variable = a.id();
    if shared > 0 {
        let [length, array, pointer, element] = [a.id(), a.id(), a.id(), a.id()];
        a.op(43, &[UINT, length, shared]);
        a.op(28, &[array, UINT, length]);
        a.op(32, &[pointer, 4, array]);
        a.op(32, &[element, 4, UINT]);
        a.op(59, &[pointer, variable, 4]);
        a.begin();
        let at = a.id();
        a.op(65, &[element, at, variable, ZERO]);
        a.op(62, &[at, ZERO]);
    } else {
        a.begin();
    }
    a.finish()
}

/// A vertex stage whose position is the sum of `inputs` vectors, at locations from 0.
fn vertex(inputs: u32) -> Vec<u32> {
    let list: Vec<u32> = (0..inputs).map(|i| FIRST + 1 + i).collect();
    let mut a = Assembler::new(0, &[&[FIRST], &list[..]].concat());
    a.op(71, &[FIRST, 11, 0]); // BuiltIn Position
    for (location, id) in (0..).zip(&list) {
        a.op(71, &[*id, 30, location]);
    }
    a.types();
    let [input, output] = [a.id(), a.id()];
    a.op(32, &[input, 1, VEC4]);
    a.op(32, &[output, 3, VEC4]);
    a.op(59, &[output, FIRST, 3]);
    for id in &list {
        a.op(59, &[input, *id, 1]);
    }
    a.begin();
    let mut sum = None;
    for id in &list {
        let value = a.load(VEC4, *id);
        sum = Some(match sum {
            None => value,
            Some(before) => {
                let id = a.id();
                a.op(129, &[VEC4, id, before, value]);
                id
            }
        });
    }
    a.op(62, &[FIRST, sum.unwrap_or(ORIGIN)]);
    a.finish()
}

/// A fragment stage that reads `buffers` storage buffers of group 0 and writes `outputs`
/// white colors.
fn fragment(outputs: u32, buffers: u32) -> Vec<u32> {
    let colors: Vec<u32> = (0..outputs).map(|i| FIRST + i).collect();
    let reads: Vec<u32> = (0..buffers).map(|i| FIRST + outputs + i).collect();
    let mut a = Assembler::new(4, &colors);
    a.op(16, &[MAIN, 7]); // OriginUpperLeft
    for (location, id) in (0..).zip(&colors) {
        a.op(71, &[*id, 30, location]);
    }
    let block = a.id();
    a.op(71, &[block, 2]); // Block
    a.op(72, &[block, 0, 35, 0]); // Offset 0
    a.op(72, &[block, 0, 24]); // NonWritable
    for (binding, id) in (0..).zip(&reads) {
        a.op(71, &[*id, 34, 0]);
        a.op(71, &[*id, 33, binding]);
        a.op(71, &[*id, 24]);
    }
    a.types();
    let [output, storage, element] = [a.id(), a.id(), a.id()];
    a.op(32, &[output, 3, VEC4]);
    a.op(30, &[block, FLOAT]);
    a.op(32, &[storage, 12, block]);
    a.op(32, &[element, 12, FLOAT]);
    for id in &colors {
        a.op(59, &[output, *id, 3]);
    }
    for id in &reads {
        a.op(59, &[storage, *id, 12]);
    }
    a.begin();
    let mut color = WHITE;
    for id in &reads {
        let at = a.id();
        a.op(65, &[element, at, *id, ZERO]);
        let value = a.load(FLOAT, at);
        let scaled = a.id();
        a.op(142, &[VEC4, scaled, color, value]); // the buffers hold 1.0
        color = scaled;
    }
    for id in &colors {
        a.op(62, &[*id, color]);
    }
    a.finish()
}

fn module(d: &mut Device, words: &[u32]) -> Result<ShaderModule> {
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })?)
}

// -- objects ------------------------------------------------------------------------------

fn buffer(d: &mut Device, size: u64, usage: BufferUsages) -> std::result::Result<Buffer, RhiError> {
    d.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: usage | BufferUsages::COPY_DST,
    })
}

const STORAGE: BindingType = BindingType::Buffer {
    ty: BufferBindingType::Storage { read_only: true },
    has_dynamic_offset: false,
    min_binding_size: None,
};
const UNIFORM: BindingType = BindingType::Buffer {
    ty: BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};

fn entries(first: u32, count: u32, ty: BindingType, to: ShaderStages) -> Vec<BindGroupLayoutEntry> {
    (first..first + count)
        .map(|binding| BindGroupLayoutEntry {
            binding,
            visibility: to,
            ty,
        })
        .collect()
}

fn group_layout(
    d: &mut Device,
    entries: &[BindGroupLayoutEntry],
) -> std::result::Result<BindGroupLayout, RhiError> {
    d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries,
    })
}

fn layout(
    d: &mut Device,
    groups: &[BindGroupLayout],
) -> std::result::Result<PipelineLayout, RhiError> {
    d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: groups,
    })
}

/// A pipeline layout with all of `entries`, over as few groups as the device allows.
fn spread(
    d: &mut Device,
    entries: &[BindGroupLayoutEntry],
) -> std::result::Result<PipelineLayout, RhiError> {
    let per_group = d.limits().max_bindings_per_bind_group;
    let mut groups = Vec::new();
    for chunk in entries.chunks(per_group as usize) {
        let mut chunk = chunk.to_vec();
        for (binding, entry) in (0..).zip(&mut chunk) {
            entry.binding = binding;
        }
        groups.push(group_layout(d, &chunk)?);
    }
    layout(d, &groups)
}

fn range(buffer: Buffer, offset: u64, size: u64) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset,
        size: NonZeroU64::new(size),
    })
}

fn group(
    d: &mut Device,
    layout: BindGroupLayout,
    resources: &[BindingResource],
) -> std::result::Result<BindGroup, RhiError> {
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| BindGroupEntry {
            binding,
            resource: *resource,
        })
        .collect();
    d.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )
}

fn compute_pipeline(
    d: &mut Device,
    layout: PipelineLayout,
    words: &[u32],
) -> Result<std::result::Result<ComputePipeline, RhiError>> {
    let module = module(d, words)?;
    Ok(d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: None,
    }))
}

fn dispatch(
    d: &mut Device,
    pipeline: ComputePipeline,
    groups: &[BindGroup],
    counts: [u32; 3],
) -> std::result::Result<(), RhiError> {
    let mut encoder = CommandEncoder::new(None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        for (index, group) in (0..).zip(groups) {
            pass.set_bind_group(index, *group, &[]);
        }
        pass.dispatch_workgroups(counts[0], counts[1], counts[2]);
    }
    let index = d.submit([encoder.finish()])?;
    d.wait(index)
}

// -- requests -----------------------------------------------------------------------------

/// Every limit, one step beyond the adapter, is refused by its own name; the adapter's own
/// limits and WebGPU's defaults (where the adapter has them) are not.
#[test]
#[ignore = "Vulkan hardware"]
fn native_requests_above_the_adapter_name_the_limit() -> Result {
    let adapter = adapter()?;
    let request = |required_limits| {
        adapter.request_device(&DeviceDescriptor {
            required_limits,
            ..Default::default()
        })
    };
    assert_eq!(request(*adapter.limits())?.limits(), adapter.limits());
    macro_rules! above {
        ($($field:ident)*) => {$(
            let mut limits = *adapter.limits();
            limits.$field += 1;
            exceeds(request(limits), stringify!($field));
        )*};
    }
    above!(
        max_texture_dimension_1d max_texture_dimension_2d max_texture_dimension_3d
        max_texture_array_layers max_buffer_size max_bind_groups
        max_bind_groups_plus_vertex_buffers max_bindings_per_bind_group
        max_dynamic_uniform_buffers_per_pipeline_layout
        max_dynamic_storage_buffers_per_pipeline_layout
        max_sampled_textures_per_shader_stage max_samplers_per_shader_stage
        max_storage_buffers_per_shader_stage max_storage_textures_per_shader_stage
        max_uniform_buffers_per_shader_stage max_uniform_buffer_binding_size
        max_storage_buffer_binding_size max_vertex_buffers max_vertex_attributes
        max_vertex_buffer_array_stride max_color_attachments
        max_compute_invocations_per_workgroup max_compute_workgroup_size_x
        max_compute_workgroup_size_y max_compute_workgroup_size_z
        max_compute_workgroups_per_dimension
    );
    macro_rules! below {
        ($($field:ident)*) => {$(
            let mut limits = *adapter.limits();
            limits.$field /= 2;
            assert!(matches!(
                request(limits),
                Err(RhiError::LimitBelowMinimum { limit: stringify!($field), .. })
            ));
        )*};
    }
    below!(min_uniform_buffer_offset_alignment min_storage_buffer_offset_alignment);
    Ok(())
}

/// What lavapipe reports, read alike by wgpu and the native provider on 2026-12-24
/// (DECISIONS.md #83). These follow from the device's own limits by one rule, so another
/// adapter prints them for a comparison by hand.
#[test]
#[ignore = "Vulkan hardware"]
fn native_reads_the_device_as_expected() -> Result {
    let adapter = adapter()?;
    let l = adapter.limits();
    let found = [
        ("max_texture_dimension_1d", l.max_texture_dimension_1d),
        ("max_texture_dimension_2d", l.max_texture_dimension_2d),
        ("max_texture_dimension_3d", l.max_texture_dimension_3d),
        ("max_texture_array_layers", l.max_texture_array_layers),
        ("max_bind_groups", l.max_bind_groups),
        (
            "max_bind_groups_plus_vertex_buffers",
            l.max_bind_groups_plus_vertex_buffers,
        ),
        ("max_vertex_buffers", l.max_vertex_buffers),
        ("max_color_attachments", l.max_color_attachments),
        (
            "max_compute_invocations_per_workgroup",
            l.max_compute_invocations_per_workgroup,
        ),
        (
            "max_compute_workgroup_size_x",
            l.max_compute_workgroup_size_x,
        ),
        (
            "max_compute_workgroup_size_y",
            l.max_compute_workgroup_size_y,
        ),
        (
            "max_compute_workgroup_size_z",
            l.max_compute_workgroup_size_z,
        ),
    ];
    eprintln!("read: {found:?}");
    if adapter.info().name.starts_with("llvmpipe") {
        let expected = [
            16384, 16384, 4096, 2048, 8, 24, 16, 8, 1024, 1024, 1024, 1024,
        ];
        assert_eq!(found.map(|(_, value)| value), expected);
    }
    Ok(())
}

// -- resources ----------------------------------------------------------------------------

#[test]
#[ignore = "Vulkan hardware"]
fn native_texture_sizes() -> Result {
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let mut create = |dimension, [width, height, depth_or_array_layers]: [u32; 3]| {
        d.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width,
                height,
                depth_or_array_layers,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension,
            format: TextureFormat::R8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
        })
    };
    use TextureDimension::{D1, D2, D3};
    for (name, max, dimension, axes) in [
        (
            "max_texture_dimension_1d",
            l.max_texture_dimension_1d,
            D1,
            0..1,
        ),
        (
            "max_texture_dimension_2d",
            l.max_texture_dimension_2d,
            D2,
            0..2,
        ),
        (
            "max_texture_dimension_3d",
            l.max_texture_dimension_3d,
            D3,
            0..3,
        ),
        (
            "max_texture_array_layers",
            l.max_texture_array_layers,
            D2,
            2..3,
        ),
    ] {
        for axis in axes {
            let mut size = [1; 3];
            size[axis] = max;
            create(dimension, size)?;
            size[axis] = max + 1;
            exceeds(create(dimension, size), name);
        }
    }
    Ok(())
}

/// The largest attachment is also a framebuffer and a viewport of the device.
#[test]
#[ignore = "Vulkan hardware"]
fn native_renders_to_the_largest_attachment() -> Result {
    let mut d = device(|_| {})?;
    let max = d.limits().max_texture_dimension_2d;
    for size in [[max, 1], [1, max]] {
        Draw {
            size,
            ..Draw::default()
        }
        .run(&mut d)?;
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn native_buffer_sizes_and_ranges() -> Result {
    // The driver may allow gigabytes; `capabilities` makes a buffer above this.
    let clip = |l: &mut Limits| {
        l.max_buffer_size = l.max_buffer_size.min(256 << 20);
        let most = l.max_buffer_size;
        l.max_uniform_buffer_binding_size = l.max_uniform_buffer_binding_size.min(most);
        l.max_storage_buffer_binding_size = l.max_storage_buffer_binding_size.min(most);
    };
    let mut d = device(clip)?;
    let l = *d.limits();
    let big = buffer(&mut d, l.max_buffer_size, BufferUsages::STORAGE)?;
    d.write_buffer(big, l.max_buffer_size - 4, &[7; 4])?;
    exceeds(
        buffer(&mut d, l.max_buffer_size + 1, BufferUsages::STORAGE),
        "max_buffer_size",
    );
    d.destroy_buffer(big)?;
    for (name, ty, usage, max) in [
        (
            "max_uniform_buffer_binding_size",
            UNIFORM,
            BufferUsages::UNIFORM,
            l.max_uniform_buffer_binding_size,
        ),
        (
            "max_storage_buffer_binding_size",
            STORAGE,
            BufferUsages::STORAGE,
            l.max_storage_buffer_binding_size,
        ),
    ] {
        // A range cannot exceed a limit equal to the largest buffer, so there a device with
        // less refuses the same range.
        let whole = max == l.max_buffer_size;
        let mut d = device(|l| {
            clip(l);
            if whole {
                l.max_uniform_buffer_binding_size = l.max_uniform_buffer_binding_size.min(max - 4);
                l.max_storage_buffer_binding_size = l.max_storage_buffer_binding_size.min(max - 4);
            }
        })?;
        let refused = if whole { max } else { max + 4 };
        let id = buffer(&mut d, refused, usage)?;
        let set = group_layout(&mut d, &entries(0, 1, ty, ShaderStages::COMPUTE))?;
        exceeds(group(&mut d, set, &[range(id, 0, refused)]), name);
        drop(d);
        let mut d = device(clip)?;
        let id = buffer(&mut d, max, usage)?;
        let set = group_layout(&mut d, &entries(0, 1, ty, ShaderStages::COMPUTE))?;
        group(&mut d, set, &[range(id, 0, max)])?;
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn native_offset_alignments() -> Result {
    let mut d = device(|_| {})?;
    let l = *d.limits();
    for (ty, usage, alignment) in [
        (
            UNIFORM,
            BufferUsages::UNIFORM,
            l.min_uniform_buffer_offset_alignment,
        ),
        (
            STORAGE,
            BufferUsages::STORAGE,
            l.min_storage_buffer_offset_alignment,
        ),
    ] {
        let alignment = u64::from(alignment);
        let id = buffer(&mut d, 2 * alignment, usage)?;
        let set = group_layout(&mut d, &entries(0, 1, ty, ShaderStages::COMPUTE))?;
        group(&mut d, set, &[range(id, alignment, alignment)])?;
        assert!(matches!(
            group(&mut d, set, &[range(id, alignment / 2, alignment)]),
            Err(RhiError::InvalidDescriptor { .. })
        ));
    }
    Ok(())
}

// -- bindings -----------------------------------------------------------------------------

#[test]
#[ignore = "Vulkan hardware"]
fn native_bindings_per_stage_and_layout() -> Result {
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let dynamic = |ty| BindingType::Buffer {
        ty,
        has_dynamic_offset: true,
        min_binding_size: None,
    };
    type Lower = fn(&mut Limits);
    let cases: [(&str, u32, BindingType, u32, Lower); 7] = [
        (
            "max_uniform_buffers_per_shader_stage",
            l.max_uniform_buffers_per_shader_stage,
            UNIFORM,
            u32::MAX,
            |l| l.max_uniform_buffers_per_shader_stage -= 1,
        ),
        (
            "max_storage_buffers_per_shader_stage",
            l.max_storage_buffers_per_shader_stage,
            STORAGE,
            u32::MAX,
            |l| l.max_storage_buffers_per_shader_stage -= 1,
        ),
        (
            "max_sampled_textures_per_shader_stage",
            l.max_sampled_textures_per_shader_stage,
            BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            u32::MAX,
            |l| l.max_sampled_textures_per_shader_stage -= 1,
        ),
        (
            "max_samplers_per_shader_stage",
            l.max_samplers_per_shader_stage,
            BindingType::Sampler(SamplerBindingType::Filtering),
            u32::MAX,
            |l| l.max_samplers_per_shader_stage -= 1,
        ),
        (
            "max_storage_textures_per_shader_stage",
            l.max_storage_textures_per_shader_stage,
            BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: TextureFormat::Rgba8Unorm,
                view_dimension: TextureViewDimension::D2,
            },
            u32::MAX,
            |l| l.max_storage_textures_per_shader_stage -= 1,
        ),
        (
            "max_dynamic_uniform_buffers_per_pipeline_layout",
            l.max_dynamic_uniform_buffers_per_pipeline_layout,
            dynamic(BufferBindingType::Uniform),
            l.max_uniform_buffers_per_shader_stage,
            |l| l.max_dynamic_uniform_buffers_per_pipeline_layout -= 1,
        ),
        (
            "max_dynamic_storage_buffers_per_pipeline_layout",
            l.max_dynamic_storage_buffers_per_pipeline_layout,
            dynamic(BufferBindingType::Storage { read_only: true }),
            l.max_storage_buffers_per_shader_stage,
            |l| l.max_dynamic_storage_buffers_per_pipeline_layout -= 1,
        ),
    ];
    let room = l.max_bind_groups * l.max_bindings_per_bind_group;
    for (name, max, ty, per_stage, lower) in cases {
        // Dynamic buffers count per layout: when one stage is full, the next takes the rest.
        let list = |count: u32| {
            let mut list = entries(0, count, ty, ShaderStages::COMPUTE);
            for (at, entry) in (0u32..).zip(&mut list) {
                entry.visibility = match at / per_stage {
                    0 => ShaderStages::COMPUTE,
                    1 => ShaderStages::VERTEX,
                    _ => ShaderStages::FRAGMENT,
                };
            }
            list
        };
        spread(&mut d, &list(max)).map_err(|e| format!("{name} {max}: {e}"))?;
        if max < room {
            exceeds(spread(&mut d, &list(max + 1)), name);
        } else {
            // No layout holds more, so a device with one less refuses the same layout.
            exceeds(spread(&mut device(lower)?, &list(max)), name);
        }
    }
    Ok(())
}

/// The largest binding number, and a group with as many buffers as one stage sees, bound and
/// dispatched.
#[test]
#[ignore = "Vulkan hardware"]
fn native_bindings_per_group() -> Result {
    const CS: ShaderStages = ShaderStages::COMPUTE;
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let max = l.max_bindings_per_bind_group;
    group_layout(&mut d, &entries(max - 1, 1, UNIFORM, CS))?;
    exceeds(
        group_layout(&mut d, &entries(max, 1, UNIFORM, CS)),
        "max_bindings_per_bind_group",
    );
    let count = max.min(l.max_storage_buffers_per_shader_stage);
    eprintln!("{count} bindings in one group");
    let set = group_layout(&mut d, &entries(0, count, STORAGE, CS))?;
    let id = buffer(&mut d, 16, BufferUsages::STORAGE)?;
    let bound = group(&mut d, set, &vec![range(id, 0, 16); count as usize])?;
    let layout = layout(&mut d, &[set])?;
    let pipeline = compute_pipeline(&mut d, layout, &compute([1; 3], 0))??;
    dispatch(&mut d, pipeline, &[bound], [1; 3])?;
    Ok(())
}

// -- pipelines ----------------------------------------------------------------------------

/// A draw over all of a target with everything a render pipeline's limits count.
struct Draw {
    size: [u32; 2],
    groups: u32,
    buffers: u32,
    attributes: u32,
    stride: u32,
    targets: u32,
    outputs: u32,
    /// Storage buffers the fragment stage reads, in group 0.
    reads: u32,
}

impl Default for Draw {
    fn default() -> Self {
        Self {
            size: [4; 2],
            groups: 0,
            buffers: 1,
            attributes: 1,
            stride: 16,
            targets: 1,
            outputs: 1,
            reads: 0,
        }
    }
}

const FORMAT: TextureFormat = TextureFormat::R8Unorm;

impl Draw {
    fn pipeline(
        &self,
        d: &mut Device,
        sets: &[BindGroupLayout],
    ) -> Result<std::result::Result<RenderPipeline, RhiError>> {
        let vertex = module(d, &vertex(self.attributes))?;
        let fragment = module(d, &fragment(self.outputs, self.reads))?;
        let layout = match layout(d, sets) {
            Ok(layout) => layout,
            Err(error) => return Ok(Err(error)),
        };
        // The last attribute ends with the last buffer's stride.
        let mut attributes = vec![Vec::new(); self.buffers as usize];
        for location in 0..self.attributes {
            let last = location + 1 == self.attributes;
            attributes[if last {
                self.buffers as usize - 1
            } else {
                (location % self.buffers) as usize
            }]
            .push(VertexAttribute {
                format: VertexFormat::Float32x4,
                offset: if last { u64::from(self.stride) - 16 } else { 0 },
                shader_location: location,
            });
        }
        let buffers: Vec<_> = attributes
            .iter()
            .map(|attributes| VertexBufferLayout {
                array_stride: u64::from(self.stride),
                step_mode: VertexStepMode::Vertex,
                attributes,
            })
            .collect();
        let targets = vec![Some(FORMAT.into()); self.targets as usize];
        Ok(d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module: vertex,
                entry_point: None,
                buffers: &buffers,
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: None,
                targets: &targets,
            }),
        }))
    }

    fn sets(&self, d: &mut Device) -> Result<Vec<BindGroupLayout>> {
        const FS: ShaderStages = ShaderStages::FRAGMENT;
        let mut sets = Vec::new();
        for at in 0..self.groups.max(u32::from(self.reads > 0)) {
            sets.push(if at == 0 && self.reads > 0 {
                group_layout(d, &entries(0, self.reads, STORAGE, FS))?
            } else {
                group_layout(d, &entries(0, 1, UNIFORM, FS))?
            });
        }
        Ok(sets)
    }

    fn create(&self, d: &mut Device) -> Result<std::result::Result<RenderPipeline, RhiError>> {
        let sets = self.sets(d)?;
        self.pipeline(d, &sets)
    }

    /// Draws and requires every pixel read back of the last target to be white.
    fn run(&self, d: &mut Device) -> Result {
        let sets = self.sets(d)?;
        let pipeline = self.pipeline(d, &sets)??;
        let ones = buffer(d, 256, BufferUsages::UNIFORM | BufferUsages::STORAGE)?;
        d.write_buffer(ones, 0, &1.0f32.to_le_bytes().repeat(64))?;
        let mut groups = Vec::new();
        for (at, set) in sets.iter().enumerate() {
            let count = if at == 0 { self.reads.max(1) } else { 1 };
            let bound = vec![range(ones, 0, 256); count as usize];
            groups.push(group(d, *set, &bound)?);
        }
        let zeros = buffer(d, 3 * u64::from(self.stride), BufferUsages::VERTEX)?;
        let corners = buffer(d, 3 * u64::from(self.stride), BufferUsages::VERTEX)?;
        // The other attributes add zero: all of `zeros`, and the start of `corners`' stride.
        d.write_buffer(zeros, 0, &vec![0; 3 * self.stride as usize])?;
        d.write_buffer(corners, 0, &vec![0; 3 * self.stride as usize])?;
        for (at, [x, y]) in (1u64..).zip([[-1.0f32, -1.0], [3.0, -1.0], [-1.0, 3.0]]) {
            let bytes = [x, y, 0.0, 1.0].map(f32::to_le_bytes);
            d.write_buffer(
                corners,
                at * u64::from(self.stride) - 16,
                bytes.as_flattened(),
            )?;
        }
        let [width, height] = self.size;
        let size = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let mut colors = Vec::new();
        let mut last = None;
        for _ in 0..self.targets {
            let texture = d.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            })?;
            colors.push(d.create_texture_view(texture, &TextureViewDescriptor::default())?);
            last = Some(texture);
        }
        let row = width.next_multiple_of(256);
        let out = d.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(height),
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        let mut encoder = CommandEncoder::new(None);
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &attachments(&colors),
                depth_stencil_attachment: None,
            });
            pass.set_pipeline(pipeline);
            for (index, group) in (0..).zip(&groups) {
                pass.set_bind_group(index, *group, &[]);
            }
            for slot in 0..self.buffers {
                let id = if slot + 1 == self.buffers {
                    corners
                } else {
                    zeros
                };
                pass.set_vertex_buffer(slot, id, 0, None);
            }
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: last.ok_or("no target")?,
                mip_level: 0,
                origin: Origin3d::default(),
            },
            TexelCopyBufferInfo {
                buffer: out,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            size,
        );
        let index = d.submit([encoder.finish()])?;
        d.wait(index)?;
        let bytes = d.read_buffer(out, 0, u64::from(row) * u64::from(height))?;
        for line in bytes.chunks(row as usize) {
            assert!(line[..width as usize].iter().all(|texel| *texel == 255));
        }
        Ok(())
    }
}

fn attachments(views: &[TextureView]) -> Vec<Option<RenderPassColorAttachment>> {
    views
        .iter()
        .map(|view| {
            Some(RenderPassColorAttachment {
                view: *view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })
        })
        .collect()
}

#[test]
#[ignore = "Vulkan hardware"]
fn native_vertex_buffers_attributes_and_groups() -> Result {
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let most = || Draw {
        groups: l.max_bind_groups,
        buffers: l.max_vertex_buffers,
        attributes: l.max_vertex_attributes,
        stride: l.max_vertex_buffer_array_stride,
        ..Draw::default()
    };
    most().run(&mut d)?;
    for (name, draw) in [
        (
            "max_bind_groups",
            Draw {
                groups: l.max_bind_groups + 1,
                ..most()
            },
        ),
        (
            "max_vertex_buffers",
            Draw {
                buffers: l.max_vertex_buffers + 1,
                groups: 0,
                ..most()
            },
        ),
        (
            "max_vertex_attributes",
            Draw {
                attributes: l.max_vertex_attributes + 1,
                ..most()
            },
        ),
        (
            "max_vertex_buffer_array_stride",
            Draw {
                stride: l.max_vertex_buffer_array_stride + 4,
                ..most()
            },
        ),
    ] {
        exceeds(draw.create(&mut d)?, name);
    }
    // The sum follows from the two counts, so a device with less refuses it.
    let sum = l.max_bind_groups + l.max_vertex_buffers;
    let mut less = device(|l| l.max_bind_groups_plus_vertex_buffers = sum - 1)?;
    exceeds(
        most().create(&mut less)?,
        "max_bind_groups_plus_vertex_buffers",
    );
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn native_color_attachments() -> Result {
    let mut d = device(|_| {})?;
    let max = d.limits().max_color_attachments;
    let of = |targets, outputs| Draw {
        targets,
        outputs,
        ..Draw::default()
    };
    of(max, max).run(&mut d)?;
    exceeds(
        of(max + 1, max + 1).create(&mut d)?,
        "max_color_attachments",
    );
    // An output without a target counts as well.
    exceeds(of(1, max + 1).create(&mut d)?, "max_color_attachments");
    // A device validates against its own limit.
    let mut one = device(|l| l.max_color_attachments = 1)?;
    exceeds(of(2, 2).create(&mut one)?, "max_color_attachments");
    exceeds(of(1, 2).create(&mut one)?, "max_color_attachments");
    // A pass has no descriptor of its own to refuse; its submission names the limit.
    let mut views = Vec::new();
    for _ in 0..=max {
        let texture = d.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
        })?;
        views.push(d.create_texture_view(texture, &TextureViewDescriptor::default())?);
    }
    let mut encoder = CommandEncoder::new(None);
    drop(encoder.begin_render_pass(&RenderPassDescriptor {
        label: None,
        color_attachments: &attachments(&views),
        depth_stencil_attachment: None,
    }));
    let refused = d.submit([encoder.finish()]).unwrap_err();
    assert!(matches!(refused, RhiError::InvalidCommand { .. }));
    assert!(refused.to_string().contains("max_color_attachments"));
    Ok(())
}

/// Vulkan bounds the outputs and storage buffers of a fragment stage together, which no
/// field of `Limits` says. The pipeline is refused by the name of that limit.
#[test]
#[ignore = "Vulkan hardware"]
fn native_fragment_outputs_and_buffers_together() -> Result {
    const NAME: &str = "max_fragment_combined_output_resources";
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let outputs = l.max_color_attachments;
    let most = l.max_storage_buffers_per_shader_stage.min(200);
    let of = |reads| Draw {
        targets: outputs,
        outputs,
        reads,
        ..Draw::default()
    };
    match of(most).create(&mut d)? {
        // The device takes the sum of both limits, or more than this test makes.
        Ok(_) => of(most).run(&mut d),
        Err(RhiError::LimitExceeded {
            limit: NAME,
            requested,
            max,
            ..
        }) => {
            assert_eq!(requested, u64::from(outputs + most));
            let reads = u32::try_from(max)? - outputs;
            eprintln!("{outputs} outputs with {reads} storage buffers");
            of(reads).run(&mut d)?;
            exceeds(of(reads + 1).create(&mut d)?, NAME);
            Ok(())
        }
        Err(other) => Err(other.into()),
    }
}

// -- compute ------------------------------------------------------------------------------

#[test]
#[ignore = "Vulkan hardware"]
fn native_workgroup_sizes() -> Result {
    let mut d = device(|_| {})?;
    let l = *d.limits();
    let layout = layout(&mut d, &[])?;
    let sides = [
        l.max_compute_workgroup_size_x,
        l.max_compute_workgroup_size_y,
        l.max_compute_workgroup_size_z,
    ];
    let refused = |result: std::result::Result<_, RhiError>, name: &str| match result {
        Err(RhiError::ShaderInterface { message, .. }) => {
            assert!(message.contains(name), "{message}");
        }
        other => panic!("expected `{name}`, got {other:?}"),
    };
    // A side over naga's own bound of 16384 is a shader error before it reaches the limit.
    for (axis, name) in ["size_x", "size_y", "size_z"].into_iter().enumerate() {
        let mut size = [1; 3];
        size[axis] = sides[axis];
        let pipeline = compute_pipeline(&mut d, layout, &compute(size, 0))??;
        dispatch(&mut d, pipeline, &[], [1; 3])?;
        if sides[axis] < 16_384 {
            size[axis] += 1;
            refused(compute_pipeline(&mut d, layout, &compute(size, 0))?, name);
        }
    }
    // The most invocations, in a shape made of whole sides, then one row more.
    let most = l.max_compute_invocations_per_workgroup;
    let mut shape = None;
    for z in (1..=sides[2]).rev().filter(|z| most % z == 0) {
        for y in (1..=sides[1]).rev().filter(|y| most / z % y == 0) {
            let x = most / z / y;
            if x <= sides[0] {
                shape = shape.or(Some([x, y, z]));
            }
        }
    }
    let shape = shape.ok_or("no workgroup has the most invocations")?;
    eprintln!("{most} invocations as {shape:?}");
    let pipeline = compute_pipeline(&mut d, layout, &compute(shape, 0))??;
    dispatch(&mut d, pipeline, &[], [1; 3])?;
    let axis = (0..3)
        .find(|axis| shape[*axis] < sides[*axis])
        .ok_or("no side is free")?;
    let mut size = shape;
    size[axis] += 1;
    refused(
        compute_pipeline(&mut d, layout, &compute(size, 0))?,
        "max_compute_invocations_per_workgroup",
    );
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn native_workgroup_counts() -> Result {
    let mut d = device(|_| {})?;
    let max = d.limits().max_compute_workgroups_per_dimension;
    let layout = layout(&mut d, &[])?;
    let pipeline = compute_pipeline(&mut d, layout, &compute([1; 3], 0))??;
    for axis in 0..3 {
        let mut counts = [1; 3];
        counts[axis] = max;
        dispatch(&mut d, pipeline, &[], counts)?;
        counts[axis] = max + 1;
        let refused = dispatch(&mut d, pipeline, &[], counts).unwrap_err();
        assert!(matches!(refused, RhiError::InvalidCommand { .. }));
        assert!(refused.to_string().contains("max_compute_workgroups"));
    }
    Ok(())
}

/// Workgroup memory has no field in `Limits` either; the pipeline is refused by name.
#[test]
#[ignore = "Vulkan hardware"]
fn native_workgroup_memory() -> Result {
    let mut d = device(|_| {})?;
    let layout = layout(&mut d, &[])?;
    // The admission's own bound on one variable, in words: 64 KiB.
    match compute_pipeline(&mut d, layout, &compute([1; 3], 16_384))? {
        Ok(_) => eprintln!("64 KiB or more: not exceeded by one variable"),
        Err(RhiError::LimitExceeded {
            limit: "max_compute_workgroup_storage_size",
            requested: 65_536,
            max,
            ..
        }) => {
            let words = u32::try_from(max / 4)?;
            let pipeline = compute_pipeline(&mut d, layout, &compute([1; 3], words))??;
            dispatch(&mut d, pipeline, &[], [1; 3])?;
            exceeds(
                compute_pipeline(&mut d, layout, &compute([1; 3], words + 1))?,
                "max_compute_workgroup_storage_size",
            );
        }
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

/// The last sampler and texture view are named as limits, not as memory that ran out, and
/// destroying one makes room.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn samplers_and_views_run_out_by_name() -> Result {
    let mut d = device(|_| {})?;
    let sampler = SamplerDescriptor::default();
    let mut last = d.create_sampler(&sampler)?;
    let refused = loop {
        match d.create_sampler(&sampler) {
            Ok(next) => last = next,
            Err(refused) => break refused,
        }
    };
    exceeds::<()>(Err(refused), "live_samplers");
    d.destroy_sampler(last)?;
    d.create_sampler(&sampler)?;

    let texture = d.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING,
        ..TextureDescriptor::default()
    })?;
    let view = TextureViewDescriptor::default();
    let mut last = d.create_texture_view(texture, &view)?;
    let refused = loop {
        match d.create_texture_view(texture, &view) {
            Ok(next) => last = next,
            Err(refused) => break refused,
        }
    };
    exceeds::<()>(Err(refused), "live_texture_views");
    d.destroy_texture_view(last)?;
    d.create_texture_view(texture, &view)?;
    Ok(())
}
