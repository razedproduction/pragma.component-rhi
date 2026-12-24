//! The golden-image suite (roadmap M5, DECISIONS #20).
//!
//! A fixed set of small scenes — interpolated colors, alpha blending, depth testing with
//! back-face culling, a 4x multisampled resolve, a sampled texture drawn with an index buffer,
//! instances, a viewport and a scissor, an sRGB target, compute shaders writing a storage
//! texture and a storage buffer — is drawn through the facade from modules of the native
//! registry, on **lavapipe** (Mesa's llvmpipe), the software Vulkan driver CI has. Each scene's
//! readback is hashed
//! (FNV-1a, 64 bits) and compared with the hash committed for that adapter in `golden.txt`
//! next to this file. Rasterizers may legitimately differ in the last bit, so every adapter has
//! its own hashes; within one adapter any change is a failure. A line may list several hashes,
//! each a reviewed image of the same adapter on another CPU (DECISIONS #65). Every scene also
//! runs twice on fresh resources and must give the same bytes both times.
//!
//! ```text
//! cargo run -p pragma_rhi --example rhi_golden                       # every Vulkan adapter
//! cargo run -p pragma_rhi --example rhi_golden -- --adapter lavapipe # lavapipe must be present
//! cargo run -p pragma_rhi --example rhi_golden -- --adapter lavapipe --bless  # rewrite its hashes
//! cargo run -p pragma_rhi --example rhi_golden -- --dump target/golden        # images on failure
//! cargo run -p pragma_rhi --example rhi_golden -- --compare-closed target/slang
//! ```
//!
//! `--dump DIR` writes, when a hash differs or is missing, every scene image of that adapter as
//! a PPM file and the `golden.txt` the run would bless, so CI can upload them. Hardware adapters
//! run the scenes too, but only for information: their hashes are printed, never compared.
//!
//! `--compare-closed ROOT` draws every scene a second time by the closed profile of
//! `pragma_rhi_vk`, which shares neither recording nor pipelines with the facade, from the
//! shaders of the packaged Slang in ROOT, and compares every byte, on any adapter
//! (DECISIONS.md #83).
// An example: indices into fixed scene arrays and small integer arithmetic.
#![allow(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use pragma_rhi::{
    Adapter, Backend, Backends, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendState,
    Buffer, BufferBinding, BufferBindingType, BufferDescriptor, BufferUsages, Color,
    ColorTargetState, CommandEncoder, ComputePassDescriptor, ComputePipelineDescriptor,
    DepthStencilState, Device, DeviceDescriptor, DeviceType, Extent3d, Face, FilterMode,
    FragmentState, IndexFormat, Instance, InstanceDescriptor, LoadOp, MultisampleState, Operations,
    PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipelineDescriptor,
    SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StorageTextureAccess, StoreOp, TexelCopyBufferLayout, TexelCopyTextureInfo,
    Texture, TextureDescriptor, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension, VertexAttribute, VertexBufferLayout, VertexFormat,
    VertexState, VertexStepMode,
};

mod closed;
mod scenes;

type Res<T> = Result<T, Box<dyn Error>>;

/// The side of every scene image.
const SIZE: u32 = 64;
const GOLDEN: &str = "golden.txt";

/// What a scene produced: RGBA8 texels of a `SIZE` x `SIZE` image, or raw bytes.
struct Output {
    bytes: Vec<u8>,
    image: bool,
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

pub(crate) const fn extent(width: u32, height: u32) -> Extent3d {
    Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

// ---------------------------------------------------------------------------------------------
// Building blocks

fn target(device: &mut Device, format: TextureFormat, samples: u32) -> Res<(Texture, TextureView)> {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("target"),
        size: extent(SIZE, SIZE),
        sample_count: samples,
        format,
        usage: if samples == 1 {
            TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC
        } else {
            TextureUsages::RENDER_ATTACHMENT
        },
        ..TextureDescriptor::default()
    })?;
    let view = device.create_texture_view(texture, &TextureViewDescriptor::default())?;
    Ok((texture, view))
}

fn vertices(device: &mut Device, usage: BufferUsages, bytes: &[u8]) -> Res<Buffer> {
    let len = bytes.len().next_multiple_of(4);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("vertices"),
        size: len as u64,
        usage: usage | BufferUsages::COPY_DST,
    })?;
    let mut padded = bytes.to_vec();
    padded.resize(len, 0);
    device.upload_buffer(buffer, 0, &padded)?;
    Ok(buffer)
}

fn read_image(device: &mut Device, texture: Texture) -> Res<Output> {
    let bytes = device.read_texture(TexelCopyTextureInfo::new(texture), extent(SIZE, SIZE))?;
    Ok(Output { bytes, image: true })
}

/// Vertices of colored triangles: a position (2 x f32) and a color (4 x unorm8).
pub(crate) fn colored(triangles: &[([f32; 6], [[u8; 4]; 3])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (positions, colors) in triangles {
        for (vertex, color) in positions.chunks(2).zip(colors) {
            for value in vertex {
                bytes.extend(value.to_le_bytes());
            }
            bytes.extend(color);
        }
    }
    bytes
}

pub(crate) fn triangles_data() -> &'static [([f32; 6], [[u8; 4]; 3])] {
    &[
        (
            [-0.9, -0.9, 0.9, -0.7, -0.2, 0.9],
            [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]],
        ),
        (
            [0.1, 0.2, 0.95, 0.95, 0.3, 0.95],
            [[255, 255, 0, 255], [0, 255, 255, 255], [255, 0, 255, 255]],
        ),
        (
            [-1.0, 1.0, -0.6, 0.3, -0.3, 1.0],
            [[40, 80, 120, 255], [200, 160, 120, 255], [10, 250, 90, 255]],
        ),
    ]
}
pub(crate) fn blend_data() -> &'static [([f32; 6], [[u8; 4]; 3])] {
    &[
        (
            [-0.8, -0.8, 0.8, -0.8, 0.0, 0.8],
            [[255, 0, 0, 160], [255, 0, 0, 160], [255, 0, 0, 160]],
        ),
        (
            [-0.8, 0.8, 0.8, 0.8, 0.0, -0.8],
            [[0, 0, 255, 96], [0, 255, 0, 200], [0, 0, 255, 32]],
        ),
    ]
}
pub(crate) fn srgb_data() -> &'static [([f32; 6], [[u8; 4]; 3])] {
    &[
        (
            [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0],
            [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]],
        ),
        (
            [1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
            [[255, 255, 255, 255], [0, 0, 255, 255], [128, 128, 128, 255]],
        ),
    ]
}
fn msaa_resolve_data() -> &'static [([f32; 6], [[u8; 4]; 3])] {
    &[
        (
            [-0.95, -0.9, 0.95, -0.75, 0.9, -0.6],
            [
                [255, 255, 255, 255],
                [255, 255, 255, 255],
                [255, 128, 0, 255],
            ],
        ),
        (
            [-0.9, -0.95, -0.7, 0.95, -0.85, 0.9],
            [[0, 255, 128, 255], [0, 255, 128, 255], [0, 64, 255, 255]],
        ),
        (
            [-0.5, 0.9, 0.9, -0.3, 0.6, 0.7],
            [[255, 0, 80, 255], [80, 0, 255, 255], [255, 255, 0, 255]],
        ),
    ]
}
fn depth_cull_bytes() -> Vec<u8> {
    let triangles: [([f32; 9], [u8; 4]); 4] = [
        // Tilted in depth: from 0.1 on the left to 0.9 on the right.
        (
            [-0.9, -0.6, 0.1, 0.9, -0.6, 0.9, 0.0, 0.8, 0.5],
            [255, 64, 0, 255],
        ),
        // Tilted the other way; the two cross in the middle.
        (
            [-0.9, 0.6, 0.9, 0.0, -0.8, 0.5, 0.9, 0.6, 0.1],
            [0, 128, 255, 255],
        ),
        // Behind everything.
        (
            [-1.0, -1.0, 0.95, 1.0, -1.0, 0.95, 1.0, 1.0, 0.95],
            [60, 60, 60, 255],
        ),
        // Clockwise: culled.
        (
            [-0.5, -0.5, 0.0, 0.0, 0.5, 0.0, 0.5, -0.5, 0.0],
            [255, 255, 255, 255],
        ),
    ];
    let mut bytes = Vec::new();
    for (positions, color) in triangles {
        for vertex in positions.chunks(3) {
            for value in vertex {
                bytes.extend(value.to_le_bytes());
            }
            bytes.extend(color);
        }
    }
    bytes
}

fn textured_bytes() -> Vec<u8> {
    let quad: [[f32; 4]; 4] = [
        [-0.6, -0.6, 0.0, 1.0],
        [0.6, -0.6, 1.0, 1.0],
        [0.6, 0.6, 1.0, 0.0],
        [-0.6, 0.6, 0.0, 0.0],
    ];
    let quad_bytes: Vec<u8> = quad
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    quad_bytes
}

// ---------------------------------------------------------------------------------------------
// The suite

/// The golden name of a software adapter; `None` for hardware.
fn golden_name(adapter: &Adapter) -> Option<&'static str> {
    let info = adapter.info();
    match (info.backend, info.device_type) {
        (Backend::Vulkan, DeviceType::Cpu) if info.name.contains("llvmpipe") => Some("lavapipe"),
        _ => None,
    }
}

/// Every scene on a device: its hash and output; each scene runs twice and must agree.
fn run_scenes(device: &mut Device) -> Res<Vec<(&'static str, u64, Output)>> {
    let mut results = Vec::new();
    for name in scenes::SCENES {
        let first = scenes::render(device, name).map_err(|err| format!("{name}: {err}"))?;
        let second = scenes::render(device, name).map_err(|err| format!("{name}: {err}"))?;
        if first.bytes != second.bytes {
            return Err(format!("{name}: two runs on one device differ").into());
        }
        results.push((name, hash(&first.bytes), first));
    }
    Ok(results)
}

/// (adapter, scene) → the accepted hashes.
type Golden = BTreeMap<(String, String), Vec<u64>>;

/// Reads `golden.txt`. A missing file is an empty table.
fn load(path: &Path) -> Res<Golden> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let mut map = BTreeMap::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [adapter, scene, ref values @ ..] = parts[..] else {
            return Err(format!("{}: bad line `{line}`", path.display()).into());
        };
        if values.is_empty() {
            return Err(format!("{}: no hash in `{line}`", path.display()).into());
        }
        let values = values
            .iter()
            .map(|value| u64::from_str_radix(value, 16))
            .collect::<Result<_, _>>()?;
        map.insert((adapter.to_owned(), scene.to_owned()), values);
    }
    Ok(map)
}

fn render(map: &Golden) -> String {
    let mut text = String::from(
        "# Golden image hashes of rhi_golden (DECISIONS #20): <adapter> <scene> <FNV-1a 64>...\n\
         # Several hashes are images of one adapter on different CPUs (DECISIONS #65).\n\
         # Rewrite an adapter's lines with:\n\
         #   cargo run -p pragma_rhi --example rhi_golden -- --adapter <adapter> --bless\n",
    );
    for ((adapter, scene), values) in map {
        let _ = writeln!(text, "{adapter} {scene} {}", list(values));
    }
    text
}

fn list(values: &[u64]) -> String {
    let values: Vec<String> = values.iter().map(|v| format!("{v:016x}")).collect();
    values.join(" ")
}

/// A binary PPM of an RGBA8 image (alpha dropped).
fn ppm(bytes: &[u8]) -> Vec<u8> {
    let mut out = format!("P6\n{SIZE} {SIZE}\n255\n").into_bytes();
    for texel in bytes.chunks(4) {
        out.extend(&texel[..3]);
    }
    out
}

struct Options {
    adapter: Option<String>,
    bless: bool,
    dump: Option<PathBuf>,
    compare: Option<PathBuf>,
}

fn options() -> Res<Options> {
    let mut options = Options {
        adapter: None,
        bless: false,
        dump: None,
        compare: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--adapter" => options.adapter = Some(args.next().ok_or("--adapter needs a name")?),
            "--compare-closed" => {
                options.compare = Some(args.next().ok_or("missing Slang root")?.into())
            }
            "--bless" => options.bless = true,
            "--dump" => options.dump = Some(args.next().ok_or("--dump needs a directory")?.into()),
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }
    if options.compare.is_some() && (options.bless || options.dump.is_some()) {
        return Err("--compare-closed goes with neither --bless nor --dump".into());
    }
    Ok(options)
}

fn suite() -> Res<bool> {
    let options = options()?;
    let golden_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("rhi_golden")
        .join(GOLDEN);
    let golden = load(&golden_path)?;
    let mut blessed = golden.clone();
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::default()
    });
    let mut ok = true;
    let mut found = false;
    for adapter in instance.try_adapters()? {
        let golden_name = golden_name(&adapter);
        let label = format!("{:?} {}", adapter.info().backend, adapter.info().name);
        if options.adapter.is_some() && options.adapter.as_deref() != golden_name {
            continue;
        }
        let mut device = match adapter.request_device(&DeviceDescriptor::default()) {
            Ok(device) => device,
            Err(err) if golden_name.is_none() && options.compare.is_none() => {
                println!("{label}: skipped ({err})");
                continue;
            }
            Err(err) => return Err(format!("{label}: {err}").into()),
        };
        let results = run_scenes(&mut device)?;
        if let Some(root) = &options.compare {
            found = true;
            ok &= closed::compare(&adapter, root, &results)?;
            continue;
        }
        let Some(name) = golden_name else {
            println!("{label} (hardware, not compared):");
            for (scene, value, _) in &results {
                println!("  {scene:<14} {value:016x}");
            }
            continue;
        };
        found = true;
        println!("{label} -> golden `{name}`:");
        let mut adapter_ok = true;
        for (scene, value, _) in &results {
            let key = (name.to_owned(), (*scene).to_owned());
            let verdict = match golden.get(&key) {
                Some(expected) if expected.contains(value) => "ok".to_owned(),
                Some(expected) => format!("DIFFERENT (golden {})", list(expected)),
                None => "MISSING from golden.txt".to_owned(),
            };
            println!("  {scene:<14} {value:016x}  {verdict}");
            // A match keeps every accepted image; a changed one replaces them all.
            if verdict != "ok" {
                adapter_ok = false;
                blessed.insert(key, vec![*value]);
            }
        }
        if !adapter_ok && let Some(dir) = &options.dump {
            std::fs::create_dir_all(dir)?;
            for (scene, _, output) in &results {
                if output.image {
                    std::fs::write(dir.join(format!("{name}-{scene}.ppm")), ppm(&output.bytes))?;
                }
            }
            std::fs::write(dir.join(GOLDEN), render(&blessed))?;
            println!(
                "  images and the blessed golden.txt are in {}",
                dir.display()
            );
        }
        ok &= adapter_ok || options.bless;
    }
    if options.compare.is_some() && !found {
        return Err("no matching Vulkan adapter".into());
    }
    if let Some(name) = &options.adapter
        && !found
    {
        println!("the `{name}` adapter is not present");
        return Ok(false);
    }
    if options.bless && blessed != golden {
        std::fs::write(&golden_path, render(&blessed))?;
        println!("blessed {}", golden_path.display());
    }
    Ok(ok)
}

fn main() -> ExitCode {
    match suite() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("rhi_golden: {err}");
            ExitCode::FAILURE
        }
    }
}
