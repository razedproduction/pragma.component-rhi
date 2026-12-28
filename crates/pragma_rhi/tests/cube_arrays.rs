//! Arrays of cube maps in shaders (DECISIONS.md #87): the optional feature, and what every way
//! of reading one gives in compute and fragment stages. Null and native run the same programs;
//! Null executes no shader, so only native compares values. The programs that need a device are
//! ignored by default.
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;
type Vec3 = [f32; 3];

macro_rules! shader {
    ($name:literal) => {
        (
            $name,
            include_bytes!(concat!("shaders/cubes/", $name, ".spv")) as &[u8],
        )
    };
}
const SHADERS: [(&str, &[u8]); 8] = [
    shader!("level"),
    shader!("gradient"),
    shader!("gather"),
    shader!("compare"),
    shader!("size"),
    shader!("level_pixel"),
    shader!("compare_pixel"),
    shader!("implicit_pixel"),
];
const COVER: (&str, &[u8]) = shader!("cover");
const COUNT: (&str, &[u8]) = shader!("count");

const CUBES: u32 = 3;
const SIDE: u32 = 8;
const LEVELS: u32 = 3;
/// The widest target: a tile of eight pixels for each side, level and cube.
const WIDTH: u32 = 8 * 6 * CUBES * LEVELS;
const FEATURE: DeviceFeatures = DeviceFeatures::CUBE_ARRAY_TEXTURES;

fn adapter(provider: Provider) -> Result<Adapter> {
    let desc = if provider == Provider::Null {
        InstanceDescriptor::null()
    } else {
        InstanceDescriptor {
            backends: Backends::VULKAN,
            ..Default::default()
        }
    };
    let mut adapters = Instance::try_new(&desc, provider)?.try_adapters()?;
    if adapters.is_empty() {
        return Err("no adapter".into());
    }
    let adapter = adapters.remove(0);
    eprintln!("{provider:?}: {:?}", adapter.info());
    Ok(adapter)
}

fn device(provider: Provider, features: DeviceFeatures) -> Result<Device> {
    let desc = DeviceDescriptor::default();
    Ok(adapter(provider)?.request_device_with_features(&desc, features)?)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

fn module(d: &mut Device, bytes: &[u8]) -> std::result::Result<ShaderModule, RhiError> {
    d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words(bytes)),
    })
}

/// An array of cubes with a depth or a colour format.
fn texture(d: &mut Device, format: TextureFormat, levels: u32) -> Result<Texture> {
    let usage = if format == TextureFormat::Depth32Float {
        TextureUsages::RENDER_ATTACHMENT
    } else {
        TextureUsages::COPY_DST
    };
    Ok(d.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: SIDE,
            height: SIDE,
            depth_or_array_layers: 6 * CUBES,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: usage | TextureUsages::TEXTURE_BINDING,
    })?)
}

/// A view of the cubes from `first` on.
fn view(
    d: &mut Device,
    texture: Texture,
    first: u32,
) -> std::result::Result<TextureView, RhiError> {
    d.create_texture_view(
        texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::CubeArray),
            base_array_layer: 6 * first,
            ..Default::default()
        },
    )
}

/// The colour of a side at a level; no two are equal, and neighbours differ in every channel.
fn color(cube: u32, side: u32, level: u32) -> [u8; 4] {
    [
        (20 + 13 * (6 * cube + side)) as u8,
        (30 + 90 * level) as u8,
        (250 - 40 * side) as u8,
        (255 - 60 * cube) as u8,
    ]
}

fn fill(d: &mut Device, texture: Texture) -> Result {
    let mut e = CommandEncoder::new(None);
    for level in 0..LEVELS {
        let size = SIDE >> level;
        for layer in 0..6 * CUBES {
            let texel = color(layer / 6, layer % 6, level);
            let mut data = vec![0; (256 * size) as usize];
            for row in data.chunks_mut(256) {
                for place in row[..4 * size as usize].chunks_mut(4) {
                    place.copy_from_slice(&texel);
                }
            }
            let source = buffer(d, BufferUsages::COPY_SRC, &data)?;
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
                    mip_level: level,
                    origin: Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                },
                Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
            );
        }
    }
    d.submit([e.finish()])?;
    Ok(())
}

fn depth(layer: u32) -> f32 {
    (layer + 1) as f32 / 32.0
}

fn fill_depth(d: &mut Device, texture: Texture) -> Result {
    let mut e = CommandEncoder::new(None);
    for layer in 0..6 * CUBES {
        let view = d.create_texture_view(
            texture,
            &TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            },
        )?;
        e.begin_render_pass(&RenderPassDescriptor {
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(depth(layer)),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    d.submit([e.finish()])?;
    Ok(())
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

/// `Row` of `cubes.slang`.
#[derive(Clone, Copy, Default)]
struct Row {
    at: Vec3,
    cube: f32,
    value: f32,
    ddx: Vec3,
    ddy: Vec3,
}

impl Row {
    const fn new(at: Vec3, cube: f32, value: f32) -> Self {
        Self {
            at,
            cube,
            value,
            ddx: [0.0; 3],
            ddy: [0.0; 3],
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let [x, y, z] = self.at;
        let ([a, b, c], [e, f, g]) = (self.ddx, self.ddy);
        let v = self.value;
        let all = [
            x, y, z, self.cube, v, 0.0, 0.0, 0.0, a, b, c, 0.0, e, f, g, 0.0,
        ];
        all.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// The direction through a side at `s` and `t`, zero to one from its first texel: the table of
/// the Vulkan specification, "Cube Map Face Selection", turned round.
fn direction(side: u32, s: f32, t: f32) -> Vec3 {
    let (s, t) = (2.0 * s - 1.0, 2.0 * t - 1.0);
    match side {
        0 => [1.0, -t, -s],
        1 => [-1.0, -t, s],
        2 => [s, 1.0, t],
        3 => [s, -1.0, -t],
        4 => [s, -t, 1.0],
        _ => [-s, -t, -1.0],
    }
}

/// A side's direction moves by this for a step of one whole side.
fn step(side: u32, across: bool, by: f32) -> Vec3 {
    let (s, t) = if across { (1.0, 0.0) } else { (0.0, 1.0) };
    let (from, to) = (direction(side, 0.0, 0.0), direction(side, s, t));
    std::array::from_fn(|n| (to[n] - from[n]) * by)
}

/// The bindings of `cubes.slang` over one texture.
struct Scene {
    rows: usize,
    input: Buffer,
    output: Buffer,
    texture: (u32, TextureView, TextureSampleType),
    sampler: (u32, Sampler, SamplerBindingType),
}

impl Scene {
    fn bind(
        &self,
        d: &mut Device,
        stage: ShaderStages,
        with_rows: bool,
    ) -> Result<(PipelineLayout, BindGroup)> {
        let storage = |read_only| BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let whole = |buffer| {
            BindingResource::Buffer(BufferBinding {
                buffer,
                offset: 0,
                size: None,
            })
        };
        let (texture, view, sample_type) = self.texture;
        let (sampler, filter, ty) = self.sampler;
        let mut list = vec![(
            texture,
            BindingType::Texture {
                sample_type,
                view_dimension: TextureViewDimension::CubeArray,
                multisampled: false,
            },
            BindingResource::TextureView(view),
        )];
        if with_rows {
            list.push((0, storage(true), whole(self.input)));
            list.push((
                sampler,
                BindingType::Sampler(ty),
                BindingResource::Sampler(filter),
            ));
        }
        if stage == ShaderStages::COMPUTE {
            list.push((1, storage(false), whole(self.output)));
        }
        let entries: Vec<_> = list
            .iter()
            .map(|(binding, ty, _)| BindGroupLayoutEntry {
                binding: *binding,
                visibility: stage,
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
        let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[layout],
        })?;
        Ok((layout, group))
    }

    /// The four numbers a compute entry point writes for each row.
    fn compute(&self, d: &mut Device, name: &str) -> Result<Vec<[f32; 4]>> {
        let (layout, group) = self.bind(d, ShaderStages::COMPUTE, name != "size")?;
        let module = module(d, find(name)?)?;
        let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout,
            module,
            entry_point: Some(name),
        })?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(self.rows as u32, 1, 1);
        }
        d.submit([e.finish()])?;
        let bytes = d.read_buffer(self.output, 0, 16 * self.rows as u64)?;
        let numbers: Vec<f32> = words(&bytes).into_iter().map(f32::from_bits).collect();
        Ok(numbers.as_chunks::<4>().0.to_vec())
    }

    /// The texels a fragment entry point draws, eight lines of [`WIDTH`].
    fn draw(&self, d: &mut Device, name: &str) -> Result<Vec<[u8; 4]>> {
        let (layout, group) = self.bind(d, ShaderStages::FRAGMENT, true)?;
        let (vertex, fragment) = (module(d, COVER.1)?, module(d, find(name)?)?);
        let format = TextureFormat::Rgba8Unorm;
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: None,
            layout,
            vertex: VertexState {
                module: vertex,
                entry_point: Some(COVER.0),
                buffers: &[],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: fragment,
                entry_point: Some(name),
                targets: &[Some(format.into())],
            }),
        })?;
        let size = Extent3d {
            width: WIDTH,
            height: 8,
            depth_or_array_layers: 1,
        };
        let target = d.create_texture(&TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        })?;
        let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
        let pitch = (4 * WIDTH).next_multiple_of(256);
        let bytes = 8 * pitch;
        let out = buffer(d, BufferUsages::COPY_DST, &vec![0; bytes as usize])?;
        let mut e = CommandEncoder::new(None);
        {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment::clear(
                    view,
                    Color::default(),
                ))],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: target,
                mip_level: 0,
                origin: Origin3d::default(),
            },
            TexelCopyBufferInfo {
                buffer: out,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: None,
                },
            },
            size,
        );
        d.submit([e.finish()])?;
        let bytes = d.read_buffer(out, 0, u64::from(bytes))?;
        Ok(bytes
            .chunks(pitch as usize)
            .flat_map(|line| line[..4 * WIDTH as usize].as_chunks::<4>().0.to_vec())
            .collect())
    }
}

fn find(name: &str) -> Result<&'static [u8]> {
    let found = SHADERS.iter().find(|(n, _)| *n == name);
    Ok(found.ok_or("no such shader")?.1)
}

/// The scene of the colour texture for these rows.
fn scene(d: &mut Device, view: TextureView, sampler: Sampler, rows: &[Row]) -> Result<Scene> {
    let data: Vec<u8> = rows.iter().flat_map(Row::bytes).collect();
    Ok(Scene {
        rows: rows.len(),
        input: buffer(d, BufferUsages::STORAGE, &data)?,
        output: buffer(d, BufferUsages::STORAGE, &vec![0xcd; 16 * rows.len()])?,
        texture: (3, view, TextureSampleType::Float { filterable: true }),
        sampler: (2, sampler, SamplerBindingType::Filtering),
    })
}

fn linear(mipmap_filter: FilterMode) -> SamplerDescriptor<'static> {
    SamplerDescriptor {
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter,
        ..Default::default()
    }
}

/// Colours in steps of a byte against the expected ones, which a filter reaches within `off`.
fn compare(what: &str, found: &[[f32; 4]], expected: &[[f32; 4]], off: f32) {
    assert_eq!(found.len(), expected.len(), "{what}");
    let mut wrong = Vec::new();
    for (n, (found, expected)) in found.iter().zip(expected).enumerate() {
        // Written so that a NaN is wrong, too.
        if !found
            .iter()
            .zip(expected)
            .all(|(f, e)| (f - e).abs() <= off)
        {
            wrong.push(format!("row {n}: {found:?}, not {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{what}: {wrong:#?}");
}

fn steps(texels: &[[f32; 4]]) -> Vec<[f32; 4]> {
    texels.iter().map(|t| t.map(|v| v * 255.0)).collect()
}

/// `a` with the share `part` of `b`.
fn mix(a: [u8; 4], b: [u8; 4], part: f32) -> [f32; 4] {
    std::array::from_fn(|n| f32::from(a[n]) * (1.0 - part) + f32::from(b[n]) * part)
}

/// What rows with an explicit level read: every side of every cube at every level, between two
/// levels, across edges, and with a cube the view lacks.
fn explicit(first: u32) -> (Vec<Row>, Vec<[f32; 4]>) {
    let cubes = CUBES - first;
    let (mut rows, mut expected) = (Vec::new(), Vec::new());
    let mut row = |at, cube: f32, level, texel| {
        rows.push(Row::new(at, cube, level));
        expected.push(texel);
    };
    for cube in 0..cubes {
        let index = cube as f32;
        let cube = cube + first;
        for side in 0..6 {
            for level in 0..LEVELS {
                // Off the centre, and longer than one: neither matters.
                let at = direction(side, 0.4, 0.55).map(|v| v * 3.0);
                let own = color(cube, side, level);
                row(at, index, level as f32, mix(own, own, 0.0));
                if level + 1 < LEVELS {
                    let next = color(cube, side, level + 1);
                    row(at, index, level as f32 + 0.5, mix(own, next, 0.5));
                }
            }
        }
        // From +X to the side beyond each of its edges: a quarter of a texel from the edge the
        // neighbour has a quarter of the weight, at the edge half.
        for level in 0..LEVELS {
            let quarter = 0.25 / (SIDE >> level) as f32;
            for (side, s, t) in [(4, 0.0, 0.5), (5, 1.0, 0.5), (2, 0.5, 0.0), (3, 0.5, 1.0)] {
                let near = |v: f32| v.clamp(quarter, 1.0 - quarter);
                let (own, next) = (color(cube, 0, level), color(cube, side, level));
                row(
                    direction(0, near(s), near(t)),
                    index,
                    level as f32,
                    mix(own, next, 0.25),
                );
                row(direction(0, s, t), index, level as f32, mix(own, next, 0.5));
            }
        }
    }
    // Vulkan clamps the layer to those of the view.
    for (index, cube) in [(cubes as f32 + 4.0, CUBES - 1), (-2.0, first)] {
        let texel = color(cube, 3, 0);
        row(direction(3, 0.5, 0.5), index, 0.0, mix(texel, texel, 0.0));
    }
    (rows, expected)
}

/// Every side of every cube at every level, by the derivatives a level needs. `texels` are the
/// steps across a side, as many as the level has texels.
fn derived(row: impl Fn(u32, f32) -> Row) -> (Vec<Row>, Vec<[f32; 4]>) {
    let (mut rows, mut expected) = (Vec::new(), Vec::new());
    for cube in 0..CUBES {
        for side in 0..6 {
            for level in 0..LEVELS {
                let texels = (SIDE >> level) as f32;
                rows.push(Row {
                    cube: cube as f32,
                    ddx: step(side, true, 1.0 / texels),
                    ddy: step(side, false, 1.0 / texels),
                    ..row(side, texels)
                });
                let texel = color(cube, side, level);
                expected.push(mix(texel, texel, 0.0));
            }
        }
    }
    (rows, expected)
}

fn reads_cube_arrays(provider: Provider) -> Result {
    let mut d = device(provider, FEATURE)?;
    let native = provider == Provider::Native;
    let texture = texture(&mut d, TextureFormat::Rgba8Unorm, LEVELS)?;
    fill(&mut d, texture)?;
    let trilinear = d.create_sampler(&linear(FilterMode::Linear))?;
    let bilinear = d.create_sampler(&linear(FilterMode::Nearest))?;
    // A driver may weigh texels in steps of 1/256, up to 210 apart here.
    let filter = 2.0;

    // The whole array, and a view that starts at the second cube.
    for first in [0, 1] {
        let view = view(&mut d, texture, first)?;
        let (rows, expected) = explicit(first);
        let scene = scene(&mut d, view, trilinear, &rows)?;
        let found = scene.compute(&mut d, "level")?;
        if native {
            compare("level, compute", &steps(&found), &expected, filter);
        }
        let found = scene.draw(&mut d, "level_pixel")?;
        if native {
            let found: Vec<_> = found[..rows.len()]
                .iter()
                .map(|t| t.map(f32::from))
                .collect();
            compare("level, fragment", &found, &expected, filter);
        }
    }

    let view = view(&mut d, texture, 0)?;
    let (rows, expected) = derived(|side, _| Row::new(direction(side, 0.5, 0.5), 0.0, 0.0));
    let scene_ = scene(&mut d, view, bilinear, &rows)?;
    let found = scene_.compute(&mut d, "gradient")?;
    if native {
        compare("gradient", &steps(&found), &expected, 0.01);
    }
    let found = scene_.compute(&mut d, "gather")?;
    if native {
        // Red of the first level, from four texels of one side.
        let red: Vec<_> = (0..rows.len() as u32)
            .map(|n| [f32::from(color(n / LEVELS / 6, n / LEVELS % 6, 0)[0]); 4])
            .collect();
        compare("gather", &steps(&found), &red, 0.01);
    }
    let found = scene_.compute(&mut d, "size")?;
    if native {
        let (side, half) = (SIDE as f32, (SIDE / 2) as f32);
        assert_eq!(found[0], [side, side, half, half]);
        assert_eq!(found[1], [LEVELS as f32; 4]);
    }

    let (rows, expected) = derived(|side, texels| Row::new(direction(side, 0.0, 0.0), 0.0, texels));
    let scene = scene(&mut d, view, bilinear, &rows)?;
    let found = scene.draw(&mut d, "implicit_pixel")?;
    if native {
        for (n, (row, expected)) in rows.iter().zip(&expected).enumerate() {
            let on_side = row.value as usize;
            for y in 0..on_side {
                for x in 0..on_side {
                    let texel = found[y * WIDTH as usize + 8 * n + x].map(f32::from);
                    // A pixel's centre is a texel's, as near as a driver computes it.
                    compare("implicit level", &[texel], &[*expected], 1.0);
                }
            }
        }
    }
    Ok(())
}

fn compares_cube_arrays(provider: Provider) -> Result {
    let mut d = device(provider, FEATURE)?;
    let texture = texture(&mut d, TextureFormat::Depth32Float, 1)?;
    fill_depth(&mut d, texture)?;
    let view = view(&mut d, texture, 0)?;
    let sampler = d.create_sampler(&SamplerDescriptor {
        compare: Some(CompareFunction::Less),
        ..Default::default()
    })?;
    let (mut rows, mut expected) = (Vec::new(), Vec::new());
    for layer in 0..6 * CUBES {
        for (off, passes) in [(-1.0 / 64.0, 1.0), (1.0 / 64.0, 0.0)] {
            let at = direction(layer % 6, 0.5, 0.5);
            rows.push(Row::new(at, (layer / 6) as f32, depth(layer) + off));
            expected.push([passes; 4]);
        }
    }
    let scene = Scene {
        texture: (5, view, TextureSampleType::Depth),
        sampler: (4, sampler, SamplerBindingType::Comparison),
        ..scene(&mut d, view, sampler, &rows)?
    };
    let compared = scene.compute(&mut d, "compare")?;
    let drawn = scene.draw(&mut d, "compare_pixel")?;
    if provider == Provider::Native {
        compare("compare, compute", &compared, &expected, 0.0);
        let drawn: Vec<_> = drawn[..rows.len()]
            .iter()
            .map(|t| t.map(|v| f32::from(v) / 255.0))
            .collect();
        compare("compare, fragment", &drawn, &expected, 0.0);
    }
    Ok(())
}

/// Without the feature a shader and a view are refused with its name and leave nothing behind;
/// everything else works.
fn refuses_without_the_feature(provider: Provider) -> Result {
    let mut d = device(provider, DeviceFeatures::empty())?;
    assert!(!d.features().contains(FEATURE));
    let missing = RhiError::UnsupportedFeatures(FEATURE);
    for (name, bytes) in SHADERS {
        assert_eq!(module(&mut d, bytes).err(), Some(missing.clone()), "{name}");
    }
    let texture = texture(&mut d, TextureFormat::Rgba8Unorm, LEVELS)?;
    assert_eq!(view(&mut d, texture, 0).err(), Some(missing));
    // No refused view holds the texture, and one cube needs no feature.
    let cube = d.create_texture_view(
        texture,
        &TextureViewDescriptor {
            dimension: Some(TextureViewDimension::Cube),
            array_layer_count: Some(6),
            ..Default::default()
        },
    )?;
    d.destroy_texture_view(cube)?;
    d.destroy_texture(texture)?;
    module(&mut d, COVER.1)?;
    Ok(())
}

/// The number of cubes cannot be asked for: naga has no name for that component.
fn refuses_the_count(provider: Provider) -> Result {
    let mut d = device(provider, FEATURE)?;
    match module(&mut d, COUNT.1) {
        Err(RhiError::Shader { message, .. }) => {
            assert!(message.contains("Index 2 is out of bounds"), "{message}");
        }
        other => return Err(format!("{other:?}").into()),
    }
    Ok(())
}

/// A program can ask before it creates a device.
#[test]
fn null_offers_the_feature() -> Result {
    let adapter = adapter(Provider::Null)?;
    assert!(adapter.features().contains(FEATURE));
    let d = adapter.request_device_with_features(&DeviceDescriptor::default(), FEATURE)?;
    assert_eq!(d.features(), FEATURE);
    Ok(())
}

#[test]
fn null_reads_cube_arrays() -> Result {
    reads_cube_arrays(Provider::Null)
}

#[test]
fn null_compares_cube_arrays() -> Result {
    compares_cube_arrays(Provider::Null)
}

#[test]
fn null_refuses_without_the_feature() -> Result {
    refuses_without_the_feature(Provider::Null)
}

#[test]
fn null_refuses_the_count() -> Result {
    refuses_the_count(Provider::Null)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_reads_cube_arrays() -> Result {
    reads_cube_arrays(Provider::Native)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_compares_cube_arrays() -> Result {
    compares_cube_arrays(Provider::Native)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_refuses_without_the_feature() -> Result {
    refuses_without_the_feature(Provider::Native)
}

#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_refuses_the_count() -> Result {
    refuses_the_count(Provider::Native)
}
