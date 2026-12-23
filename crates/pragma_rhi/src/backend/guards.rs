//! Texel loads outside an image, with every guard the native admission can write (DECISIONS.md
//! #79), and what each guard costs:
//!
//! ```text
//! cargo test --release -p pragma_rhi --all-features --lib guards::cost -- --ignored --nocapture
//! ```
mod cost;

use pragma_rhi_vk::ImageLoadGuard;

use super::DeviceBackend;
use crate::*;

type T<R = ()> = Result<R, Box<dyn std::error::Error>>;

/// The SPIR-V of a WGSL module without any guard: what a careless application would bring.
fn unguarded(source: &str) -> T<Vec<u32>> {
    use naga::back::spv::{Options, WriterFlags};
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy as P};
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)?;
    let options = Options {
        flags: WriterFlags::empty(),
        bounds_check_policies: BoundsCheckPolicies {
            index: P::Unchecked,
            buffer: P::Unchecked,
            image_load: P::Unchecked,
            binding_array: P::Unchecked,
        },
        force_loop_bounding: false,
        ..Options::default()
    };
    Ok(naga::back::spv::write_vec(&module, &info, &options, None)?)
}

fn open(provider: Provider, features: DeviceFeatures) -> T<Device> {
    let instance = Instance::try_new(&InstanceDescriptor::default(), provider)?;
    let mut adapters = instance.try_adapters()?;
    if adapters.is_empty() {
        return Err("no adapter".into());
    }
    let adapter = adapters.remove(0);
    let descriptor = DeviceDescriptor::default();
    Ok(adapter.request_device_with_features(&descriptor, features)?)
}

/// The guard the device takes by itself.
fn own_guard(d: &Device) -> Option<ImageLoadGuard> {
    match &d.backend {
        DeviceBackend::Native(d) => Some(d.image_load_guard()),
        _ => None,
    }
}

fn set_guard(d: &mut Device, guard: ImageLoadGuard) {
    if let DeviceBackend::Native(d) = &mut d.backend {
        d.guard = Some(guard);
    }
}

/// The guards this device can be given.
fn guards(d: &Device) -> Vec<ImageLoadGuard> {
    let mut all = vec![ImageLoadGuard::Zero, ImageLoadGuard::Clamp];
    if own_guard(d) == Some(ImageLoadGuard::Device) {
        all.push(ImageLoadGuard::Device);
    }
    all
}

fn module(d: &mut Device, words: &[u32]) -> T<ShaderModule> {
    Ok(d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(words),
    })?)
}

fn buffer(d: &mut Device, words: &[i32], usage: BufferUsages) -> T<Buffer> {
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size: (words.len() * 4) as u64,
        usage: usage | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    d.write_buffer(buffer, 0, &bytes)?;
    Ok(buffer)
}

const fn storage(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

const fn whole(buffer: Buffer) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: None,
    })
}

/// A layout and a group over the same list of bindings.
fn bind(
    d: &mut Device,
    visibility: ShaderStages,
    list: &[(BindingType, BindingResource)],
) -> T<(PipelineLayout, BindGroup)> {
    let entries: Vec<_> = (0..)
        .zip(list)
        .map(|(binding, (ty, _))| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: *ty,
        })
        .collect();
    let set = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?;
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[set],
    })?;
    let entries: Vec<_> = (0..)
        .zip(list)
        .map(|(binding, (_, resource))| BindGroupEntry {
            binding,
            resource: *resource,
        })
        .collect();
    let group = d.create_bind_group(
        set,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?;
    Ok((layout, group))
}

const SIDE: u32 = 4;
const LAYERS: u32 = 3;
const LEVELS: u32 = 2;

/// What kind of image a load reads, in the order of the shader's outputs.
const KINDS: [(&str, TextureFormat, TextureDimension, u32); 5] = [
    ("flat", TextureFormat::Rgba8Unorm, TextureDimension::D2, 1),
    (
        "layers",
        TextureFormat::Rgba8Unorm,
        TextureDimension::D2,
        LAYERS,
    ),
    (
        "volume",
        TextureFormat::Rgba8Unorm,
        TextureDimension::D3,
        SIDE,
    ),
    ("red", TextureFormat::R32Float, TextureDimension::D2, 1),
    ("integer", TextureFormat::R32Uint, TextureDimension::D2, 1),
];
/// Loads for each probe: every kind with the probe's level, and `flat` with a constant zero.
const LOADS: usize = KINDS.len() + 1;

const PROBE: &str = "
    @group(0) @binding(0) var<storage, read_write> out: array<vec4f>;
    @group(0) @binding(1) var<storage, read> at: array<vec4i>;
    @group(0) @binding(2) var flat_: texture_2d<f32>;
    @group(0) @binding(3) var layers: texture_2d_array<f32>;
    @group(0) @binding(4) var volume: texture_3d<f32>;
    @group(0) @binding(5) var red: texture_2d<f32>;
    @group(0) @binding(6) var integer: texture_2d<u32>;
    @group(0) @binding(7) var written: texture_storage_2d_array<rgba8unorm, write>;
    @compute @workgroup_size(1) fn main(@builtin(workgroup_id) id: vec3u) {
        let p = at[id.x];
        let o = id.x * 6u;
        out[o + 0u] = textureLoad(flat_, p.xy, p.w);
        out[o + 1u] = textureLoad(layers, p.xy, p.z, p.w);
        out[o + 2u] = textureLoad(volume, vec3u(p.xyz), u32(p.w));
        out[o + 3u] = textureLoad(red, p.xy, p.w);
        out[o + 4u] = vec4f(textureLoad(integer, p.xy, p.w));
        out[o + 5u] = textureLoad(flat_, p.xy, 0);
        textureStore(written, p.xy, p.z, vec4f(1.0));
    }";

/// `x`, `y`, layer or `z`, and level.
fn probes() -> Vec<[i32; 4]> {
    let mut all = vec![[3, 2, 1, 0], [1, 0, 0, 1], [0, 3, 2, 0]];
    let inside = [1, 1, 1, 0];
    for wrong in [4, 5, 1 << 16, i32::MAX, -1, i32::MIN] {
        for part in 0..4 {
            let mut probe = inside;
            probe[part] = wrong;
            all.push(probe);
        }
        all.push([wrong; 4]);
    }
    // One past the last layer and level, and outside level one but not level zero.
    all.extend([[1, 1, 3, 0], [1, 1, 1, 2], [2, 0, 0, 1], [0, 3, 0, 1]]);
    all
}

/// The texel the images hold there; never zero in any component of its format.
fn texel(kind: usize, [x, y, z, level]: [u32; 4]) -> [f32; 4] {
    let n = 1 + x + SIDE * (y + SIDE * (z + SIDE * level));
    match kind {
        0..=2 => [n as f32 / 255.0, 0.2, 0.4, 0.6],
        _ => [n as f32, 0.0, 0.0, 1.0],
    }
}

fn image(d: &mut Device, kind: usize) -> T<TextureView> {
    let (_, format, dimension, depth) = KINDS[kind];
    let texture = d.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: depth,
        },
        mip_level_count: LEVELS,
        sample_count: 1,
        dimension,
        format,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    })?;
    for level in 0..LEVELS {
        let side = SIDE >> level;
        let deep = if dimension == TextureDimension::D3 {
            depth >> level
        } else {
            depth
        };
        let mut bytes = Vec::new();
        for z in 0..deep {
            for y in 0..side {
                for x in 0..side {
                    let [r, g, b, a] = texel(kind, [x, y, z, level]);
                    match kind {
                        0..=2 => bytes.extend([r, g, b, a].map(|c| (c * 255.0).round() as u8)),
                        3 => bytes.extend(r.to_le_bytes()),
                        _ => bytes.extend((r as u32).to_le_bytes()),
                    }
                }
            }
        }
        d.upload_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: level,
                origin: Origin3d::default(),
            },
            &bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: Some(side),
            },
            Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: deep,
            },
        )?;
    }
    let dimension = match kind {
        1 => TextureViewDimension::D2Array,
        2 => TextureViewDimension::D3,
        _ => TextureViewDimension::D2,
    };
    Ok(d.create_texture_view(
        texture,
        &TextureViewDescriptor {
            dimension: Some(dimension),
            ..TextureViewDescriptor::default()
        },
    )?)
}

/// What every load of every probe returned, and the texels of the written image's layers.
fn probe(d: &mut Device) -> T<(Vec<[f32; 4]>, Vec<u32>)> {
    let probes = probes();
    let shader = module(d, &unguarded(PROBE)?)?;
    let out = buffer(
        d,
        &vec![-1; probes.len() * LOADS * 4],
        BufferUsages::STORAGE,
    )?;
    let at = buffer(d, probes.as_flattened(), BufferUsages::STORAGE)?;
    let mut list = vec![(storage(false), whole(out)), (storage(true), whole(at))];
    for kind in 0..KINDS.len() {
        let view = image(d, kind)?;
        list.push((
            BindingType::Texture {
                sample_type: match kind {
                    4 => TextureSampleType::Uint,
                    _ => TextureSampleType::Float { filterable: false },
                },
                view_dimension: match kind {
                    1 => TextureViewDimension::D2Array,
                    2 => TextureViewDimension::D3,
                    _ => TextureViewDimension::D2,
                },
                multisampled: false,
            },
            BindingResource::TextureView(view),
        ));
    }
    let extent = Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: LAYERS,
    };
    let written = d.create_texture(&TextureDescriptor {
        label: None,
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
    })?;
    let view = TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..TextureViewDescriptor::default()
    };
    list.push((
        BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format: TextureFormat::Rgba8Unorm,
            view_dimension: TextureViewDimension::D2Array,
        },
        BindingResource::TextureView(d.create_texture_view(written, &view)?),
    ));
    let (layout, group) = bind(d, ShaderStages::COMPUTE, &list)?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module: shader,
        entry_point: Some("main"),
    })?;
    let copy = buffer(
        d,
        &[0; (64 * SIDE * LAYERS) as usize],
        BufferUsages::empty(),
    )?;
    let mut e = CommandEncoder::new(None);
    {
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(u32::try_from(probes.len())?, 1, 1);
    }
    e.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: written,
            mip_level: 0,
            origin: Origin3d::default(),
        },
        TexelCopyBufferInfo {
            buffer: copy,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(SIDE),
            },
        },
        extent,
    );
    d.submit([e.finish()])?;
    let bytes = d.read_buffer(out, 0, (probes.len() * LOADS * 16) as u64)?;
    let (vectors, _) = bytes.as_chunks::<16>();
    let loads = vectors
        .iter()
        .map(|v| {
            let (parts, _) = v.as_chunks::<4>();
            [0, 1, 2, 3].map(|i| f32::from_le_bytes(parts[i]))
        })
        .collect();
    let bytes = d.read_buffer(copy, 0, u64::from(256 * SIDE * LAYERS))?;
    let (words, _) = bytes.as_chunks::<4>();
    let texels = (0..SIDE * SIDE * LAYERS)
        .map(|n| u32::from_le_bytes(words[(n % SIDE + 64 * (n / SIDE)) as usize]))
        .collect();
    Ok((loads, texels))
}

/// Compares the loads of [`probe`] with what `guard` promises.
fn check(guard: ImageLoadGuard, loads: &[[f32; 4]]) {
    let near = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-3);
    for (probe, found) in probes().iter().zip(loads.chunks(LOADS)) {
        for (load, found) in found.iter().enumerate() {
            let constant = load == KINDS.len();
            let kind = if constant { 0 } else { load };
            let (name, _, _, depth) = KINDS[kind];
            let mut at = probe.map(|c| c as u32);
            if constant {
                at[3] = 0;
            }
            // Only arrays and volumes look at the third part.
            if depth == 1 {
                at[2] = 0;
            }
            let level = at[3].min(LEVELS - 1);
            let side = SIDE >> level;
            let deep = if kind == 2 { depth >> level } else { depth };
            let clamped = [
                at[0].min(side - 1),
                at[1].min(side - 1),
                at[2].min(deep - 1),
                level,
            ];
            let what = format!("{guard:?} {name} at {probe:?}: {found:?}");
            let inside = clamped == at;
            if inside || guard == ImageLoadGuard::Clamp {
                assert!(near(*found, texel(kind, clamped)), "{what}");
            } else if guard == ImageLoadGuard::Zero {
                assert_eq!(*found, [0.0; 4], "{what}");
            } else {
                // Vulkan may fill in an alpha the format does not have.
                assert_eq!(found[..3], [0.0; 3], "{what}");
                assert!(found[3] == 0.0 || (kind > 2 && found[3] == 1.0), "{what}");
            }
        }
    }
}

/// No guard writes outside a storage image, or loses a write inside.
fn check_writes(texels: &[u32]) {
    let inside: Vec<_> = probes()
        .iter()
        .filter_map(|[x, y, z, _]| {
            let at = [*x, *y, *z].map(|c| u32::try_from(c).unwrap_or(u32::MAX));
            (at[0] < SIDE && at[1] < SIDE && at[2] < LAYERS)
                .then(|| at[0] + SIDE * (at[1] + SIDE * at[2]))
        })
        .collect();
    for (n, texel) in (0..).zip(texels) {
        let expected = if inside.contains(&n) { u32::MAX } else { 0 };
        assert_eq!(*texel, expected, "texel {n}");
    }
}

#[test]
#[ignore = "Vulkan hardware"]
fn loads_outside_an_image_keep_the_promise_of_every_guard() -> T {
    let mut d = open(Provider::Native, DeviceFeatures::empty())?;
    let own = own_guard(&d).ok_or("not native")?;
    println!("the device's own guard: {own:?}");
    assert_ne!(
        own,
        ImageLoadGuard::Zero,
        "the dearest guard is never the default"
    );
    let default = probe(&mut d)?;
    check(own, &default.0);
    for guard in guards(&d) {
        set_guard(&mut d, guard);
        let (loads, texels) = probe(&mut d)?;
        check(guard, &loads);
        check_writes(&texels);
    }
    // wgpu makes the same choice, so a program reads the same on both providers.
    #[cfg(feature = "wgpu")]
    {
        let mut d = open(Provider::Wgpu, DeviceFeatures::empty())?;
        let (loads, texels) = probe(&mut d)?;
        check(own, &loads);
        check_writes(&texels);
    }
    Ok(())
}
