//! Native textures, views, samplers and texture copies (V5b part A, DECISIONS.md #57).
//! Every program runs on Null and, ignored by default, on native; both are compared with a
//! CPU model of the texture kept by the test. Run the native tests with `--ignored`.
#![cfg(feature = "native")]
#![forbid(unsafe_code)]
// Test arithmetic on small bounded sizes.
#![allow(clippy::arithmetic_side_effects, clippy::indexing_slicing)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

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
    let features = adapter.features()
        & (DeviceFeatures::TEXTURE_COMPRESSION_BC | DeviceFeatures::TEXTURE_COMPRESSION_ASTC);
    eprintln!("{provider:?}: {:?} {features:?}", adapter.info());
    Ok(adapter.request_device_with_features(&DeviceDescriptor::default(), features)?)
}

/// Runs `program` on Null and on native.
macro_rules! providers {
    ($null:ident, $native:ident, $program:ident) => {
        #[test]
        fn $null() -> Result {
            $program(&mut device(Provider::Null)?)
        }
        #[test]
        #[ignore = "requires Vulkan 1.2 with timelines"]
        fn $native() -> Result {
            $program(&mut device(Provider::Native)?)
        }
    };
}

const fn extent(width: u32, height: u32, depth_or_array_layers: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers,
    }
}

/// Blocks across, block rows and slices (layers, or depth of a 3D texture) of a mip.
fn shape(desc: &TextureDescriptor<'_>, mip: u32) -> (usize, usize, usize) {
    let shrink = |side: u32| (side >> mip).max(1);
    let side = desc.format.block_side();
    let height = if desc.dimension == TextureDimension::D1 {
        1
    } else {
        shrink(desc.size.height)
    };
    let slices = if desc.dimension == TextureDimension::D3 {
        shrink(desc.size.depth_or_array_layers)
    } else {
        desc.size.depth_or_array_layers
    };
    (
        shrink(desc.size.width).div_ceil(side) as usize,
        height.div_ceil(side) as usize,
        slices as usize,
    )
}

/// A box of one mip in blocks: origin and size as (x, y, slice).
#[derive(Clone, Copy)]
struct Region {
    mip: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

impl Region {
    fn whole(desc: &TextureDescriptor<'_>, mip: u32) -> Self {
        let (w, h, slices) = shape(desc, mip);
        Self {
            mip,
            origin: [0; 3],
            size: [w as u32, h as u32, slices as u32],
        }
    }
    fn at(self, t: Texture, format: TextureFormat) -> TexelCopyTextureInfo {
        let side = format.block_side();
        TexelCopyTextureInfo {
            mip_level: self.mip,
            origin: Origin3d {
                x: self.origin[0] * side,
                y: self.origin[1] * side,
                z: self.origin[2],
            },
            ..TexelCopyTextureInfo::new(t)
        }
    }
    /// The copy extent in texels (physical, block aligned).
    fn texels(self, desc: &TextureDescriptor<'_>) -> Extent3d {
        let side = desc.format.block_side();
        let height = if desc.dimension == TextureDimension::D1 {
            1
        } else {
            self.size[1] * side
        };
        extent(self.size[0] * side, height, self.size[2])
    }
    fn row(self, format: TextureFormat) -> usize {
        self.size[0] as usize * format.block_size() as usize
    }
    fn rows(self) -> usize {
        self.size[1] as usize * self.size[2] as usize
    }
}

/// The CPU model of a texture: tight blocks per mip and slice.
struct Model {
    info: TextureDescriptor<'static>,
    mips: Vec<Vec<u8>>,
}

impl Model {
    fn new(info: TextureDescriptor<'static>) -> Self {
        let block = info.format.block_size() as usize;
        let mips = (0..info.mip_level_count)
            .map(|mip| {
                let (w, h, s) = shape(&info, mip);
                vec![0; w * h * s * block]
            })
            .collect();
        Self { info, mips }
    }

    /// The model byte offset of every row of a region, in order.
    fn offsets(&self, r: Region) -> Vec<usize> {
        let (w, h, _) = shape(&self.info, r.mip);
        let block = self.info.format.block_size() as usize;
        let [x, y, z] = r.origin.map(|v| v as usize);
        (0..r.size[2] as usize)
            .flat_map(|slice| {
                (0..r.size[1] as usize)
                    .map(move |row| (((z + slice) * h + y + row) * w + x) * block)
            })
            .collect()
    }

    fn write(&mut self, r: Region, tight: &[u8]) {
        let len = r.row(self.info.format);
        for (at, line) in self.offsets(r).into_iter().zip(tight.chunks(len)) {
            self.mips[r.mip as usize][at..at + len].copy_from_slice(line);
        }
    }

    fn read(&self, r: Region) -> Vec<u8> {
        let len = r.row(self.info.format);
        self.offsets(r)
            .into_iter()
            .flat_map(|at| self.mips[r.mip as usize][at..at + len].to_vec())
            .collect()
    }
}

/// Pseudo-random bytes. Copies do not interpret texels.
fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn padded(row: usize) -> usize {
    row.div_ceil(256) * 256
}

fn layout(r: Region, format: TextureFormat, offset: usize) -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset: offset as u64,
        bytes_per_row: Some(padded(r.row(format)) as u32),
        rows_per_image: Some(r.size[1]),
    }
}

fn staging(d: &mut Device, bytes: usize) -> Result<Buffer> {
    Ok(d.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes.next_multiple_of(4) as u64,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?)
}

/// Encodes an upload of noise into the region, through a fresh staging buffer.
fn upload(
    d: &mut Device,
    e: &mut CommandEncoder,
    t: Texture,
    model: &mut Model,
    r: Region,
    seed: u64,
) -> Result {
    let format = model.info.format;
    let tight = noise(r.row(format) * r.rows(), seed);
    // A source offset that is a multiple of every block size.
    let offset = 64;
    let mut bytes = vec![0xee; offset];
    for line in tight.chunks(r.row(format)) {
        bytes.extend_from_slice(line);
        bytes.resize(bytes.len() + padded(line.len()) - line.len(), 0xee);
    }
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let src = staging(d, bytes.len())?;
    d.write_buffer(src, 0, &bytes)?;
    e.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: src,
            layout: layout(r, format, offset),
        },
        r.at(t, format),
        r.texels(&model.info),
    );
    model.write(r, &tight);
    Ok(())
}

/// Reads a region back and compares it with the model.
fn check(d: &mut Device, t: Texture, model: &Model, r: Region, what: &str) -> Result {
    let format = model.info.format;
    let row = r.row(format);
    let size = padded(row) * r.rows();
    let dst = staging(d, size)?;
    let mut e = CommandEncoder::new(None);
    e.copy_texture_to_buffer(
        r.at(t, format),
        TexelCopyBufferInfo {
            buffer: dst,
            layout: layout(r, format, 0),
        },
        r.texels(&model.info),
    );
    d.submit([e.finish()])?;
    let all = d.read_buffer(dst, 0, size.next_multiple_of(4) as u64)?;
    let got: Vec<u8> = all
        .chunks(padded(row))
        .take(r.rows())
        .flat_map(|line| line[..row].to_vec())
        .collect();
    assert_eq!(
        got,
        model.read(r),
        "{what}: {format:?} mip {} origin {:?}",
        r.mip,
        r.origin
    );
    d.destroy_buffer(dst)?;
    Ok(())
}

fn descriptor(
    format: TextureFormat,
    dimension: TextureDimension,
    size: Extent3d,
    mips: u32,
) -> TextureDescriptor<'static> {
    TextureDescriptor {
        size,
        mip_level_count: mips,
        dimension,
        format,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
        ..Default::default()
    }
}

/// Zero before the first write, partial writes, then texture-to-texture copies between
/// mips and slices, each step read back in full.
fn round_trip(d: &mut Device, info: TextureDescriptor<'static>) -> Result {
    let format = info.format;
    let t = d.create_texture(&info)?;
    let u = d.create_texture(&info)?;
    let mut a = Model::new(info.clone());
    let mut b = Model::new(info.clone());
    let last = info.mip_level_count - 1;
    check(d, t, &a, Region::whole(&info, last), "unwritten")?;
    // A partial write into an untouched subresource keeps the rest zero.
    let [w, h, slices] = Region::whole(&info, 0).size;
    let part = Region {
        mip: 0,
        origin: [1, u32::from(h > 1), u32::from(slices > 1)],
        size: [w - 1, (h - 1).max(1), 1],
    };
    let mut e = CommandEncoder::new(None);
    upload(d, &mut e, t, &mut a, part, 1)?;
    d.submit([e.finish()])?;
    check(d, t, &a, Region::whole(&info, 0), "partial")?;
    // Every mip in full, in a later submission.
    let mut e = CommandEncoder::new(None);
    for mip in 0..=last {
        let r = Region::whole(&info, mip);
        upload(d, &mut e, t, &mut a, r, 2 + u64::from(mip))?;
    }
    d.submit([e.finish()])?;
    for mip in 0..=last {
        check(d, t, &a, Region::whole(&info, mip), "full")?;
    }
    // Texture to texture: each mip whole, then one block of the last slice into slice 0.
    let mut e = CommandEncoder::new(None);
    for mip in 0..=last {
        let r = Region::whole(&info, mip);
        e.copy_texture_to_texture(r.at(t, format), r.at(u, format), r.texels(&info));
        b.write(r, &a.read(r));
    }
    let from = Region {
        mip: 0,
        origin: [0, 0, slices - 1],
        size: [1, 1, 1],
    };
    let to = Region {
        origin: [w - 1, 0, 0],
        ..from
    };
    e.copy_texture_to_texture(from.at(t, format), to.at(u, format), from.texels(&info));
    b.write(to, &a.read(from));
    d.submit([e.finish()])?;
    for mip in 0..=last {
        check(d, u, &b, Region::whole(&info, mip), "copied")?;
    }
    d.destroy_texture(t)?;
    d.destroy_texture(u)?;
    Ok(())
}

fn uncompressed_round_trips(d: &mut Device) -> Result {
    use TextureFormat as F;
    for format in [
        F::R8Unorm,
        F::Rg8Unorm,
        F::Rgba8Unorm,
        F::Rgba8UnormSrgb,
        F::Bgra8Unorm,
        F::Bgra8UnormSrgb,
        F::R16Float,
        F::Rgba16Float,
        F::R32Float,
        F::Rg32Float,
        F::Rgba32Float,
        F::R32Uint,
        F::R8Snorm,
        F::R8Uint,
        F::R8Sint,
        F::Rg8Snorm,
        F::Rg8Uint,
        F::Rg8Sint,
        F::R16Uint,
        F::R16Sint,
        F::Rg16Uint,
        F::Rg16Sint,
        F::Rg16Float,
        F::R32Sint,
        F::Rg32Uint,
        F::Rg32Sint,
    ] {
        round_trip(
            d,
            descriptor(format, TextureDimension::D2, extent(17, 9, 3), 4),
        )?;
    }
    round_trip(
        d,
        descriptor(F::Rgba8Unorm, TextureDimension::D3, extent(8, 6, 5), 3),
    )?;
    round_trip(
        d,
        descriptor(F::Rg8Unorm, TextureDimension::D1, extent(13, 1, 1), 3),
    )?;
    Ok(())
}
providers!(
    null_round_trips,
    native_round_trips,
    uncompressed_round_trips
);

fn compressed_round_trips(d: &mut Device) -> Result {
    use TextureFormat as F;
    let mut ran = 0;
    for format in [
        F::Bc1RgbaUnorm,
        F::Bc1RgbaUnormSrgb,
        F::Bc2RgbaUnorm,
        F::Bc2RgbaUnormSrgb,
        F::Bc3RgbaUnorm,
        F::Bc3RgbaUnormSrgb,
        F::Bc4RUnorm,
        F::Bc4RSnorm,
        F::Bc5RgUnorm,
        F::Bc5RgSnorm,
        F::Bc6hRgbUfloat,
        F::Bc6hRgbFloat,
        F::Bc7RgbaUnorm,
        F::Bc7RgbaUnormSrgb,
        F::Astc4x4Unorm,
        F::Astc4x4UnormSrgb,
    ] {
        let info = descriptor(format, TextureDimension::D2, extent(20, 12, 2), 5);
        if !d.features().contains(format.required_features()) {
            assert!(matches!(
                d.create_texture(&info),
                Err(RhiError::UnsupportedFeatures(_))
            ));
            continue;
        }
        round_trip(d, info)?;
        ran += 1;
    }
    eprintln!("compressed formats exercised: {ran}");
    for (name, family) in [
        ("BC", DeviceFeatures::TEXTURE_COMPRESSION_BC),
        ("ASTC", DeviceFeatures::TEXTURE_COMPRESSION_ASTC),
    ] {
        let state = if d.features().contains(family) {
            "ran"
        } else {
            "skipped"
        };
        eprintln!("{:?} {name} round trips: {state}", d.backend());
    }
    // Larger than one zeroing tile (256 by 256 texels): zeroing covers the whole mip.
    if d.features()
        .contains(DeviceFeatures::TEXTURE_COMPRESSION_BC)
    {
        let info = descriptor(
            F::Bc7RgbaUnorm,
            TextureDimension::D2,
            extent(516, 264, 1),
            1,
        );
        let t = d.create_texture(&info)?;
        let model = Model::new(info.clone());
        check(d, t, &model, Region::whole(&info, 0), "large zero")?;
    }
    Ok(())
}
providers!(null_compressed, native_compressed, compressed_round_trips);

// ---------------------------------------------------------------------------------------------
// Shader access: sampled and storage layouts, across submissions and inside one.

struct Kernel {
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
}

const fn float_2d(filterable: bool) -> BindingType {
    BindingType::Texture {
        sample_type: TextureSampleType::Float { filterable },
        view_dimension: TextureViewDimension::D2,
        multisampled: false,
    }
}

const fn storage_2d() -> BindingType {
    BindingType::StorageTexture {
        access: StorageTextureAccess::WriteOnly,
        format: TextureFormat::Rgba8Unorm,
        view_dimension: TextureViewDimension::D2,
    }
}

fn kernel(d: &mut Device, name: &str, types: &[BindingType]) -> Result<Kernel> {
    let words = TrustedModule::named(name).ok_or("unregistered")?.words();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: Some(name),
        source: ShaderSource::SpirV(&words),
    })?;
    let entries: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(binding, ty)| BindGroupLayoutEntry {
            binding: binding as u32,
            visibility: ShaderStages::COMPUTE,
            ty: *ty,
        })
        .collect();
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })?;
    let pipeline_layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let pipeline = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some(name),
        layout: pipeline_layout,
        module,
        entry_point: Some("main"),
    })?;
    Ok(Kernel { layout, pipeline })
}

const fn storage_type(read_only: bool) -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

/// The two texture kernels and a nearest sampler.
struct Kit {
    sample: Kernel,
    store: Kernel,
    sampler: Sampler,
}

impl Kit {
    fn new(d: &mut Device) -> Result<Self> {
        let sample = kernel(
            d,
            "texsample",
            &[
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                BindingType::Sampler(SamplerBindingType::NonFiltering),
                storage_type(false),
            ],
        )?;
        let store = kernel(
            d,
            "texstore",
            &[
                storage_type(true),
                BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba8Unorm,
                    view_dimension: TextureViewDimension::D2,
                },
            ],
        )?;
        let sampler = d.create_sampler(&SamplerDescriptor::default())?;
        Ok(Self {
            sample,
            store,
            sampler,
        })
    }
}

fn group(d: &mut Device, k: &Kernel, resources: &[BindingResource]) -> Result<BindGroup> {
    let entries: Vec<_> = resources
        .iter()
        .enumerate()
        .map(|(binding, resource)| BindGroupEntry {
            binding: binding as u32,
            resource: *resource,
        })
        .collect();
    Ok(d.create_bind_group(
        k.layout,
        &BindGroupDescriptor {
            label: None,
            entries: &entries,
        },
    )?)
}

fn whole(buffer: Buffer) -> BindingResource {
    BindingResource::Buffer(BufferBinding {
        buffer,
        offset: 0,
        size: None,
    })
}

fn words_buffer(d: &mut Device, words: &[u32]) -> Result<Buffer> {
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size: (words.len() * 4) as u64,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    d.write_buffer(buffer, 0, &bytes)?;
    Ok(buffer)
}

fn read_words(d: &mut Device, buffer: Buffer, count: usize) -> Result<Vec<u32>> {
    Ok(d.read_buffer(buffer, 0, (count * 4) as u64)?
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn view(
    d: &mut Device,
    t: Texture,
    dimension: TextureViewDimension,
    mip: u32,
    layer: u32,
) -> Result<TextureView> {
    Ok(d.create_texture_view(
        t,
        &TextureViewDescriptor {
            dimension: Some(dimension),
            base_mip_level: mip,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        },
    )?)
}

fn run(e: &mut CommandEncoder, k: &Kernel, g: BindGroup, size: (u32, u32)) {
    let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
    pass.set_pipeline(k.pipeline);
    pass.set_bind_group(0, g, &[]);
    pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
}

/// What the sampled kernel must have written. Null never executes shaders.
fn expect(d: &mut Device, out: Buffer, want: &[u32], what: &str) -> Result {
    let got = read_words(d, out, want.len())?;
    if d.backend() != Backend::Null {
        assert_eq!(got, want, "{what}");
    }
    Ok(())
}

fn le_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

const SHADER_USE: TextureUsages = TextureUsages::COPY_SRC
    .union(TextureUsages::COPY_DST)
    .union(TextureUsages::TEXTURE_BINDING);

/// Every mip and layer of an array is sampled, written ones and untouched ones, then
/// overwritten by a copy and sampled again.
fn sampled_reads(d: &mut Device) -> Result {
    let kit = Kit::new(d)?;
    let info = TextureDescriptor {
        usage: SHADER_USE,
        ..descriptor(
            TextureFormat::Rgba8Unorm,
            TextureDimension::D2,
            extent(19, 11, 3),
            3,
        )
    };
    let t = d.create_texture(&info)?;
    let mut model = Model::new(info.clone());
    let mut e = CommandEncoder::new(None);
    upload(d, &mut e, t, &mut model, Region::whole(&info, 0), 5)?;
    // Mip 1: only the middle layer. Mip 2: never written.
    let middle = Region {
        mip: 1,
        origin: [0, 0, 1],
        size: [9, 5, 1],
    };
    upload(d, &mut e, t, &mut model, middle, 6)?;
    d.submit([e.finish()])?;
    for round in 0..2u64 {
        for mip in 0..info.mip_level_count {
            let r = Region::whole(&info, mip);
            let [w, h, layers] = r.size;
            for layer in 0..layers {
                let v = view(d, t, TextureViewDimension::D2, mip, layer)?;
                let out = words_buffer(d, &vec![u32::MAX; (w * h) as usize])?;
                let g = group(
                    d,
                    &kit.sample,
                    &[
                        BindingResource::TextureView(v),
                        BindingResource::Sampler(kit.sampler),
                        whole(out),
                    ],
                )?;
                let mut e = CommandEncoder::new(None);
                run(&mut e, &kit.sample, g, (w, h));
                d.submit([e.finish()])?;
                let one = Region {
                    origin: [0, 0, layer],
                    size: [w, h, 1],
                    ..r
                };
                let want = le_words(&model.read(one));
                let what = format!("round {round} mip {mip} layer {layer}");
                expect(d, out, &want, &what)?;
                d.destroy_bind_group(g)?;
                d.destroy_texture_view(v)?;
                d.destroy_buffer(out)?;
            }
        }
        // The sampled subresources go back to being copy destinations.
        let mut e = CommandEncoder::new(None);
        upload(d, &mut e, t, &mut model, middle, 7 + round)?;
        d.submit([e.finish()])?;
    }
    for mip in 0..info.mip_level_count {
        check(d, t, &model, Region::whole(&info, mip), "after sampling")?;
    }
    Ok(())
}
providers!(null_sampled, native_sampled, sampled_reads);

/// A storage write, then a copy and a sample of what it wrote, within one pass and across
/// submissions. Texels no dispatch reached stay zero.
fn storage_writes(d: &mut Device) -> Result {
    let kit = Kit::new(d)?;
    let info = TextureDescriptor {
        usage: SHADER_USE | TextureUsages::STORAGE_BINDING,
        ..descriptor(
            TextureFormat::Rgba8Unorm,
            TextureDimension::D2,
            extent(16, 16, 1),
            1,
        )
    };
    let t = d.create_texture(&info)?;
    let flat = view(d, t, TextureViewDimension::D2, 0, 0)?;
    let first: Vec<u32> = le_words(&noise(1024, 8));
    let source = words_buffer(d, &first)?;
    let out = words_buffer(d, &[u32::MAX; 256])?;
    let store = group(
        d,
        &kit.store,
        &[whole(source), BindingResource::TextureView(flat)],
    )?;
    let sample = group(
        d,
        &kit.sample,
        &[
            BindingResource::TextureView(flat),
            BindingResource::Sampler(kit.sampler),
            whole(out),
        ],
    )?;
    // One workgroup covers the top left 8 by 8 texels only.
    let mut e = CommandEncoder::new(None);
    run(&mut e, &kit.store, store, (8, 8));
    d.submit([e.finish()])?;
    let mut model = Model::new(info.clone());
    for y in 0..8usize {
        let row: Vec<u8> = first[y * 16..y * 16 + 8]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        model.write(
            Region {
                mip: 0,
                origin: [0, y as u32, 0],
                size: [8, 1, 1],
            },
            &row,
        );
    }
    let all = Region::whole(&info, 0);
    if d.backend() != Backend::Null {
        check(d, t, &model, all, "partial storage write")?;
    }
    // Write everything, sample it and write again inside one submission.
    let mut e = CommandEncoder::new(None);
    run(&mut e, &kit.store, store, (16, 16));
    run(&mut e, &kit.sample, sample, (16, 16));
    run(&mut e, &kit.store, store, (16, 16));
    d.submit([e.finish()])?;
    expect(d, out, &first, "sample after a storage write")?;
    model.write(
        all,
        &first
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    if d.backend() != Backend::Null {
        check(d, t, &model, all, "full storage write")?;
    }
    Ok(())
}
providers!(null_storage, native_storage, storage_writes);

/// Solid BC1 blocks decode exactly; blocks never written decode as zero.
fn compressed_samples(d: &mut Device) -> Result {
    if !d
        .features()
        .contains(DeviceFeatures::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("skipped: no BC");
        return Ok(());
    }
    let kit = Kit::new(d)?;
    let info = TextureDescriptor {
        usage: SHADER_USE,
        ..descriptor(
            TextureFormat::Bc1RgbaUnorm,
            TextureDimension::D2,
            extent(8, 4, 2),
            1,
        )
    };
    let t = d.create_texture(&info)?;
    // Colour 0 = colour 1 = pure red (565), every index 0.
    let block = [0x00, 0xf8, 0x00, 0xf8, 0, 0, 0, 0];
    let src = staging(d, 256)?;
    d.write_buffer(src, 0, &block)?;
    let left = Region {
        mip: 0,
        origin: [0, 0, 1],
        size: [1, 1, 1],
    };
    let mut e = CommandEncoder::new(None);
    e.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: src,
            layout: layout(left, info.format, 0),
        },
        left.at(t, info.format),
        left.texels(&info),
    );
    let v = view(d, t, TextureViewDimension::D2, 0, 1)?;
    let out = words_buffer(d, &[u32::MAX; 32])?;
    let g = group(
        d,
        &kit.sample,
        &[
            BindingResource::TextureView(v),
            BindingResource::Sampler(kit.sampler),
            whole(out),
        ],
    )?;
    run(&mut e, &kit.sample, g, (8, 4));
    d.submit([e.finish()])?;
    // Layer 1: the left block was written, the right one never was.
    let want: Vec<u32> = (0..32u32)
        .map(|i| {
            // Alpha is opaque for colour blocks, including zero ones.
            if i % 8 < 4 { 0xff00_00ff } else { 0xff00_0000 }
        })
        .collect();
    expect(d, out, &want, "bc1")?;
    Ok(())
}
providers!(null_bc_samples, native_bc_samples, compressed_samples);

// ---------------------------------------------------------------------------------------------
// Rejections and lifetimes.

fn rejected_inputs(d: &mut Device) -> Result {
    let kit = Kit::new(d)?;
    let info = TextureDescriptor {
        usage: SHADER_USE | TextureUsages::STORAGE_BINDING,
        ..descriptor(
            TextureFormat::Rgba8Unorm,
            TextureDimension::D2,
            extent(8, 8, 1),
            1,
        )
    };
    for bad in [
        TextureDescriptor {
            size: extent(0, 8, 1),
            ..info.clone()
        },
        TextureDescriptor {
            size: extent(1 << 20, 8, 1),
            ..info.clone()
        },
        TextureDescriptor {
            mip_level_count: 5,
            ..info.clone()
        },
    ] {
        assert!(d.create_texture(&bad).is_err(), "{bad:?}");
    }
    let t = d.create_texture(&info)?;
    let mut model = Model::new(info.clone());
    let all = Region::whole(&info, 0);
    let mut e = CommandEncoder::new(None);
    upload(d, &mut e, t, &mut model, all, 9)?;
    d.submit([e.finish()])?;
    // A submission with a good upload and a copy out of bounds changes nothing.
    let mut e = CommandEncoder::new(None);
    let mut other = Model::new(info.clone());
    upload(d, &mut e, t, &mut other, all, 10)?;
    let outside = Region {
        origin: [1, 0, 0],
        ..all
    };
    let dst = staging(d, 4096)?;
    e.copy_texture_to_buffer(
        outside.at(t, info.format),
        TexelCopyBufferInfo {
            buffer: dst,
            layout: layout(outside, info.format, 0),
        },
        outside.texels(&info),
    );
    assert!(d.submit([e.finish()]).is_err());
    check(d, t, &model, all, "after a rejected submission")?;
    // One subresource sampled and written by the same dispatch.
    let flat = view(d, t, TextureViewDimension::D2, 0, 0)?;
    let array = view(d, t, TextureViewDimension::D2Array, 0, 0)?;
    let out = words_buffer(d, &[0; 64])?;
    let both = kernel(
        d,
        "texsample",
        &[
            BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: true },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            BindingType::Sampler(SamplerBindingType::NonFiltering),
            storage_type(false),
        ],
    )?;
    let wrong = d.create_bind_group(
        both.layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(array),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(kit.sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: whole(out),
                },
            ],
        },
    );
    assert!(wrong.is_err(), "a 2D array view at a 2D binding");
    let store = group(
        d,
        &kit.store,
        &[whole(out), BindingResource::TextureView(flat)],
    )?;
    let sample = group(
        d,
        &kit.sample,
        &[
            BindingResource::TextureView(flat),
            BindingResource::Sampler(kit.sampler),
            whole(out),
        ],
    )?;
    // A layout may hold more than the module uses: this one adds a storage binding, so one
    // dispatch sees the subresource both sampled and writable.
    let wide = kernel(
        d,
        "texsample",
        &[
            float_2d(true),
            BindingType::Sampler(SamplerBindingType::NonFiltering),
            storage_type(false),
            storage_2d(),
        ],
    )?;
    let conflict = group(
        d,
        &wide,
        &[
            BindingResource::TextureView(flat),
            BindingResource::Sampler(kit.sampler),
            whole(out),
            BindingResource::TextureView(flat),
        ],
    )?;
    let mut e = CommandEncoder::new(None);
    run(&mut e, &wide, conflict, (8, 8));
    assert!(
        d.submit([e.finish()]).is_err(),
        "sampled and written at once"
    );
    d.destroy_bind_group(conflict)?;
    // Each dispatch of its own group is fine: the layout changes between them. The store
    // writes back what the sample read.
    let mut e = CommandEncoder::new(None);
    run(&mut e, &kit.sample, sample, (8, 8));
    run(&mut e, &kit.store, store, (8, 8));
    d.submit([e.finish()])?;
    d.destroy_bind_group(sample)?;
    d.destroy_bind_group(store)?;
    check(d, t, &model, all, "after rejected bindings")?;
    d.destroy_texture_view(flat)?;
    d.destroy_texture_view(array)?;
    Ok(())
}
providers!(null_rejected, native_rejected, rejected_inputs);

/// The leaf rejects what only it can see, after a valid copy of the same stream was
/// validated: nothing of the stream happens and the tracked layouts stay.
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_leaf_rejection_keeps_tracked_state() -> Result {
    let d = &mut device(Provider::Native)?;
    if !d
        .features()
        .contains(DeviceFeatures::TEXTURE_COMPRESSION_BC)
    {
        eprintln!("skipped: no BC");
        return Ok(());
    }
    let info = descriptor(
        TextureFormat::Bc1RgbaUnorm,
        TextureDimension::D2,
        extent(8, 8, 1),
        3,
    );
    let t = d.create_texture(&info)?;
    let u = d.create_texture(&info)?;
    let mut model = Model::new(info.clone());
    let mut e = CommandEncoder::new(None);
    upload(d, &mut e, t, &mut model, Region::whole(&info, 0), 11)?;
    d.submit([e.finish()])?;
    let mut e = CommandEncoder::new(None);
    let mut other = Model::new(info.clone());
    upload(d, &mut e, t, &mut other, Region::whole(&info, 0), 12)?;
    // Mip 2 is 2 by 2 texels; one block of it cannot go into the 4 by 4 mip 1.
    let small = Region::whole(&info, 2);
    let into = Region { mip: 1, ..small };
    e.copy_texture_to_texture(
        small.at(t, info.format),
        into.at(u, info.format),
        small.texels(&info),
    );
    assert!(matches!(
        d.submit([e.finish()]),
        Err(RhiError::Backend { .. })
    ));
    check(d, t, &model, Region::whole(&info, 0), "after rejection")?;
    check(
        d,
        u,
        &Model::new(info.clone()),
        Region::whole(&info, 1),
        "never written",
    )?;
    Ok(())
}

/// Destroying everything right after submitting leaves the submitted work intact.
fn destroy_while_pending(d: &mut Device) -> Result {
    let kit = Kit::new(d)?;
    let info = TextureDescriptor {
        usage: SHADER_USE,
        ..descriptor(
            TextureFormat::Rgba8Unorm,
            TextureDimension::D2,
            extent(64, 64, 4),
            1,
        )
    };
    let t = d.create_texture(&info)?;
    let mut model = Model::new(info.clone());
    let all = Region::whole(&info, 0);
    let v = view(d, t, TextureViewDimension::D2, 0, 3)?;
    let sampler = d.create_sampler(&SamplerDescriptor::default())?;
    let out = words_buffer(d, &vec![u32::MAX; 64 * 64])?;
    let g = group(
        d,
        &kit.sample,
        &[
            BindingResource::TextureView(v),
            BindingResource::Sampler(sampler),
            whole(out),
        ],
    )?;
    let mut e = CommandEncoder::new(None);
    upload(d, &mut e, t, &mut model, all, 13)?;
    run(&mut e, &kit.sample, g, (64, 64));
    let index = d.submit([e.finish()])?;
    d.destroy_bind_group(g)?;
    d.destroy_texture_view(v)?;
    d.destroy_sampler(sampler)?;
    d.destroy_texture(t)?;
    assert!(
        d.create_texture_view(t, &TextureViewDescriptor::default())
            .is_err()
    );
    d.wait(index)?;
    let last_layer = Region {
        origin: [0, 0, 3],
        size: [64, 64, 1],
        ..all
    };
    let want = le_words(&model.read(last_layer));
    expect(d, out, &want, "destroyed while pending")?;
    assert_eq!(d.deferred_destructions(), 0);
    // Freed slots and budget are usable again.
    for _ in 0..8 {
        let t = d.create_texture(&info)?;
        let mut e = CommandEncoder::new(None);
        upload(d, &mut e, t, &mut Model::new(info.clone()), all, 14)?;
        d.submit([e.finish()])?;
        d.destroy_texture(t)?;
    }
    Ok(())
}
providers!(
    null_destroy_pending,
    native_destroy_pending,
    destroy_while_pending
);

/// A view needs a usage that can use it.
fn view_needs_usage(d: &mut Device) -> Result {
    let base = descriptor(
        TextureFormat::Rgba8Unorm,
        TextureDimension::D2,
        extent(4, 4, 1),
        1,
    );
    let copy_only = d.create_texture(&base)?;
    assert!(matches!(
        d.create_texture_view(copy_only, &TextureViewDescriptor::default()),
        Err(RhiError::InvalidDescriptor { .. })
    ));
    for usage in [
        TextureUsages::TEXTURE_BINDING,
        TextureUsages::STORAGE_BINDING,
        TextureUsages::RENDER_ATTACHMENT,
    ] {
        let t = d.create_texture(&TextureDescriptor {
            usage,
            ..base.clone()
        })?;
        let v = d.create_texture_view(t, &TextureViewDescriptor::default())?;
        d.destroy_texture_view(v)?;
        d.destroy_texture(t)?;
    }
    d.destroy_texture(copy_only)?;
    Ok(())
}
providers!(null_view_usage, native_view_usage, view_needs_usage);

/// A filtering sampler cannot be paired with a texture that may not be filtered.
fn filtering_pairs(d: &mut Device) -> Result {
    let pipeline = |d: &mut Device, filterable, sampler| {
        kernel(
            d,
            "texsample",
            &[
                float_2d(filterable),
                BindingType::Sampler(sampler),
                storage_type(false),
            ],
        )
        .map(|_| ())
    };
    let refused = pipeline(d, false, SamplerBindingType::Filtering).err();
    assert!(matches!(
        refused
            .and_then(|e| e.downcast::<RhiError>().ok())
            .as_deref(),
        Some(RhiError::ShaderInterface { .. })
    ));
    pipeline(d, false, SamplerBindingType::NonFiltering)?;
    pipeline(d, true, SamplerBindingType::Filtering)?;
    pipeline(d, true, SamplerBindingType::NonFiltering)?;
    Ok(())
}
providers!(null_filtering, native_filtering, filtering_pairs);

/// A stride that no second row or image follows does not limit a copy.
fn unused_strides(d: &mut Device) -> Result {
    let info = descriptor(
        TextureFormat::Rgba8Unorm,
        TextureDimension::D2,
        extent(4, 4, 1),
        1,
    );
    let t = d.create_texture(&info)?;
    let mut bytes = noise(16, 21);
    bytes.extend([0; 4]);
    let (src, dst) = (staging(d, 1024)?, staging(d, 1024)?);
    d.write_buffer(src, 0, &bytes)?;
    // One row with a stride near u32::MAX, then two rows of one image whose row count is it.
    for (offset, bytes_per_row, rows_per_image, height) in [
        (0, Some(0xFFFF_FF00), None, 1),
        (0, Some(0xFFFF_FF00), Some(u32::MAX), 1),
        (0, Some(256), Some(u32::MAX), 2),
    ] {
        let layout = TexelCopyBufferLayout {
            offset,
            bytes_per_row,
            rows_per_image,
        };
        let size = extent(4, height, 1);
        let mut e = CommandEncoder::new(None);
        e.copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer: src,
                layout,
            },
            TexelCopyTextureInfo::new(t),
            size,
        );
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo::new(t),
            TexelCopyBufferInfo {
                buffer: dst,
                layout,
            },
            size,
        );
        d.submit([e.finish()])?;
        assert_eq!(d.read_buffer(dst, 0, 16)?, d.read_buffer(src, 0, 16)?);
    }
    // A stride that a second row does follow must fit the buffer.
    let mut e = CommandEncoder::new(None);
    e.copy_buffer_to_texture(
        TexelCopyBufferInfo {
            buffer: src,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(0xFFFF_FF00),
                rows_per_image: None,
            },
        },
        TexelCopyTextureInfo::new(t),
        extent(4, 2, 1),
    );
    assert!(d.submit([e.finish()]).is_err());
    Ok(())
}
providers!(null_strides, native_strides, unused_strides);
