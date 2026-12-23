//! What the guards cost on this device, against wgpu. Prints; asserts only that the pictures
//! are equal, because times of a shared machine prove nothing.
use std::time::{Duration, Instant};

use super::*;

/// Loads of a texel for each pixel: an outline of radius 9 reads that many.
const LOADS_A_PIXEL: u32 = 19 * 19;
/// The time for one scene, all variants together.
const BUDGET: Duration = Duration::from_secs(6);
const MOST_ROUNDS: usize = 60;
const FEWEST_ROUNDS: usize = 5;
/// The longest a first draw may take before the target is made smaller.
const SLOWEST: f64 = 120.0;

const TRIANGLE: &str = "
    @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
        return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
    }";

/// Fragment shaders over an image, a buffer of four words, and a storage buffer.
const SCENES: [(&str, &str); 5] = [
    (
        "loads",
        "var sum = vec4f(0.0);
         for (var y = -9; y <= 9; y++) { for (var x = -9; x <= 9; x++) {
             sum += textureLoad(image, vec2i(at.xy) + vec2i(x, y), 0);
         } }
         return sum / 361.0;",
    ),
    // The same loads, but the shader cannot know that the level is zero.
    (
        "loads-of-a-level",
        "var sum = vec4f(0.0);
         for (var y = -9; y <= 9; y++) { for (var x = -9; x <= 9; x++) {
             sum += textureLoad(image, vec2i(at.xy) + vec2i(x, y), params.x);
         } }
         return sum / 361.0;",
    ),
    // Storage indices are clamped by every guard; wgpu leaves them to the device where it has
    // `robustBufferAccess2`.
    (
        "buffer-reads",
        "var sum = 0.0;
         let start = u32(at.x) + u32(at.y) * 64u;
         for (var i = 0u; i < 361u; i++) { sum += numbers[(start + i) & 4095u]; }
         return vec4f(sum / 361.0);",
    ),
    // Nothing to guard: what is left is not the shader.
    ("no-loads", "return vec4f(at.xy / 4096.0, 0.25, 1.0);"),
    ("one-load", "return textureLoad(image, vec2i(at.xy), 0);"),
];

fn source(body: &str) -> String {
    format!(
        "{TRIANGLE}
        @group(0) @binding(0) var image: texture_2d<f32>;
        @group(0) @binding(1) var<storage, read> params: vec4i;
        @group(0) @binding(2) var<storage, read> numbers: array<f32>;
        @fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {{ {body} }}"
    )
}

struct Rig {
    name: String,
    device: Device,
    side: u32,
    image: TextureView,
    params: Buffer,
    numbers: Buffer,
    /// What the passes draw to: the scene, then the small pass after it.
    targets: [(Texture, TextureView); 2],
    report: PassTimes,
}

impl Rig {
    fn new(provider: Provider, guard: Option<ImageLoadGuard>, side: u32) -> T<Self> {
        let mut d = open(provider, DeviceFeatures::PASS_TIMESTAMPS)?;
        if let Some(guard) = guard {
            set_guard(&mut d, guard);
        }
        d.enable_pass_timing(&PassTimingDescriptor::new(4, 4))?;
        let extent = Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        };
        let mut texture = |usage| -> T<(Texture, TextureView)> {
            let texture = d.create_texture(&TextureDescriptor {
                label: None,
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: usage | TextureUsages::TEXTURE_BINDING,
            })?;
            let view = d.create_texture_view(texture, &TextureViewDescriptor::default())?;
            Ok((texture, view))
        };
        let drawn = TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC;
        let targets = [texture(drawn)?, texture(drawn)?];
        let (image, view) = texture(TextureUsages::COPY_DST)?;
        let texels: Vec<u8> = (0..side * side * 4)
            .map(|i| (i.wrapping_mul(0x9e37_79b9) >> 24) as u8)
            .collect();
        d.upload_texture(
            TexelCopyTextureInfo {
                texture: image,
                mip_level: 0,
                origin: Origin3d::default(),
            },
            &texels,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 4),
                rows_per_image: None,
            },
            extent,
        )?;
        d.flush_uploads()?;
        let ones = vec![1.0f32.to_bits().cast_signed(); 4096];
        Ok(Self {
            name: guard.map_or_else(|| format!("{provider:?}"), |g| format!("{g:?}")),
            side,
            image: view,
            params: buffer(&mut d, &[0; 4], BufferUsages::STORAGE)?,
            numbers: buffer(&mut d, &ones, BufferUsages::STORAGE)?,
            targets,
            report: PassTimes::default(),
            device: d,
        })
    }

    /// The pipeline of a scene that reads `image`, and its group.
    fn scene(&mut self, body: &str, image: TextureView) -> T<(RenderPipeline, BindGroup)> {
        let d = &mut self.device;
        let shader = module(d, &unguarded(&source(body))?)?;
        let texture = BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: false },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let list = [
            (texture, BindingResource::TextureView(image)),
            (storage(true), whole(self.params)),
            (storage(true), whole(self.numbers)),
        ];
        let (layout, group) = bind(d, ShaderStages::FRAGMENT, &list)?;
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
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
        Ok((pipeline, group))
    }

    /// Draws the passes one after another; the milliseconds of each on the GPU clock.
    fn draw(&mut self, passes: &[(RenderPipeline, BindGroup)]) -> T<Vec<f64>> {
        let mut e = CommandEncoder::new(None);
        for ((pipeline, group), (_, target)) in passes.iter().zip(self.targets) {
            let mut pass = e.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment::clear(
                    target,
                    Color::new(0.0, 0.0, 0.0, 1.0),
                ))],
                ..RenderPassDescriptor::default()
            });
            pass.set_pipeline(*pipeline);
            pass.set_bind_group(0, *group, &[]);
            pass.draw(0..3, 0..1);
        }
        let index = self.device.submit([e.finish()])?;
        self.device.wait(index)?;
        // Copies are submissions with reports of their own.
        while self.report.submission() != Some(index) {
            if !self.device.poll_pass_times(&mut self.report)? {
                return Err("no pass times".into());
            }
        }
        let times = self.report.passes().iter().map(|p| match p.time {
            PassTime::Measured(time) => Ok(time.as_secs_f64() * 1e3),
            other => Err(format!("not measured: {other:?}").into()),
        });
        times.collect()
    }

    fn picture(&mut self) -> T<Vec<u8>> {
        let row = self.side * 4;
        let size = u64::from(row) * u64::from(self.side);
        let out = self.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        })?;
        let mut e = CommandEncoder::new(None);
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: self.targets[0].0,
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
            Extent3d {
                width: self.side,
                height: self.side,
                depth_or_array_layers: 1,
            },
        );
        self.device.submit([e.finish()])?;
        let bytes = self.device.read_buffer(out, 0, size)?;
        self.device.destroy_buffer(out)?;
        Ok(bytes)
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// One rig for each guard, and wgpu; the target as large as the device draws in good time.
fn rigs() -> T<Vec<Rig>> {
    let mut side = 1024;
    let first = loop {
        let mut rig = Rig::new(Provider::Native, Some(ImageLoadGuard::Zero), side)?;
        let scene = rig.scene(SCENES[0].1, rig.image)?;
        rig.draw(&[scene])?;
        if side <= 128 || rig.draw(&[scene])?.iter().sum::<f64>() < SLOWEST {
            break rig;
        }
        side /= 2;
    };
    let plain = open(Provider::Native, DeviceFeatures::empty())?;
    let (own, others) = (own_guard(&plain), guards(&plain).split_off(1));
    drop(plain);
    let instance = Instance::try_new(&InstanceDescriptor::default(), Provider::Native)?;
    let adapters = instance.try_adapters()?;
    let adapter = adapters.first().map(|a| a.info().name.clone());
    println!("load-cost adapter={adapter:?} side={side} loads={LOADS_A_PIXEL} own={own:?}");
    let mut rigs = vec![first];
    for guard in others {
        rigs.push(Rig::new(Provider::Native, Some(guard), side)?);
    }
    #[cfg(feature = "wgpu")]
    rigs.push(Rig::new(Provider::Wgpu, None, side)?);
    Ok(rigs)
}

/// Every rig in turn, forwards and backwards, so that a drift of the clock falls on all.
/// Returns the times of every pass of every rig.
fn measure(rigs: &mut [Rig], passes: &[Vec<(RenderPipeline, BindGroup)>]) -> T<Vec<Vec<Vec<f64>>>> {
    let mut times = vec![vec![Vec::new(); passes[0].len()]; rigs.len()];
    let start = Instant::now();
    for round in 0..MOST_ROUNDS + 2 {
        for n in 0..rigs.len() {
            let i = if round % 2 == 0 {
                n
            } else {
                rigs.len() - 1 - n
            };
            let found = rigs[i].draw(&passes[i])?;
            // Two rounds to warm up.
            if round >= 2 {
                for (all, time) in times[i].iter_mut().zip(found) {
                    all.push(time);
                }
            }
        }
        if round >= FEWEST_ROUNDS + 2 && start.elapsed() > BUDGET {
            break;
        }
    }
    Ok(times)
}

#[test]
#[ignore = "a measurement; requires Vulkan 1.2 with timelines and timestamps"]
fn cost_of_each_guard() -> T {
    let mut rigs = rigs()?;
    for (scene, body) in SCENES {
        let mut passes = Vec::new();
        for rig in &mut rigs {
            passes.push(vec![rig.scene(body, rig.image)?]);
        }
        let times = measure(&mut rigs, &passes)?;
        let first = rigs[0].picture()?;
        for (rig, mut times) in rigs.iter_mut().zip(times) {
            println!(
                "load-cost scene={scene} variant={} median_ms={:.4} least_ms={:.4} rounds={}",
                rig.name,
                median(&mut times[0]),
                times[0][0],
                times[0].len(),
            );
            // Another guard may differ outside the image, so only its inside is compared.
            let picture = rig.picture()?;
            let (row, side) = (rig.side as usize * 4, rig.side as usize);
            for y in 9..side - 9 {
                let inside = y * row + 36..(y + 1) * row - 36;
                let equal = picture[inside.clone()]
                    .iter()
                    .zip(&first[inside])
                    .all(|(a, b)| a.abs_diff(*b) <= 1);
                assert!(equal, "{scene} {} row {y}", rig.name);
            }
        }
    }
    Ok(())
}

/// A small pass that reads what a long one drew: its time must not hold the end of the other.
#[test]
#[ignore = "a measurement; requires Vulkan 1.2 with timelines and timestamps"]
fn cost_of_a_small_pass_after_a_long_one() -> T {
    let mut rigs = rigs()?;
    let mut passes = Vec::new();
    for rig in &mut rigs {
        let drawn = rig.targets[0].1;
        passes.push(vec![
            rig.scene(SCENES[0].1, rig.image)?,
            rig.scene("return textureLoad(image, vec2i(at.xy), 0);", drawn)?,
        ]);
    }
    let times = measure(&mut rigs, &passes)?;
    for (rig, mut times) in rigs.iter().zip(times) {
        println!(
            "load-cost scene=small-after-long variant={} long_ms={:.4} small_ms={:.4}",
            rig.name,
            median(&mut times[0]),
            median(&mut times[1]),
        );
    }
    Ok(())
}
