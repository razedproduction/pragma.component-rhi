//! Bind group layouts without bindings: between two used groups, in a compute and in a render
//! pipeline, the same on every provider. Null accepts the program without running it; run wgpu
//! and native with `--ignored` on a Vulkan adapter.
#![forbid(unsafe_code)]
use pragma_rhi::*;
use std::error::Error;

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

/// Sets 0 and 2 hold bindings, set 1 does not exist in the shader.
const SETS: &[u8] = include_bytes!("shaders/sets.spv");
const VISIBLE: ShaderStages = ShaderStages::COMPUTE.union(ShaderStages::FRAGMENT);
const SIDE: u32 = 4;
/// One row of a texture copy.
const ROW: u32 = 256;

fn device(provider: Provider) -> Result<Device> {
    let backends = if provider == Provider::Null {
        Backends::NULL
    } else {
        Backends::VULKAN
    };
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends,
            ..Default::default()
        },
        provider,
    )?;
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or("no adapter")?;
    Ok(adapter.request_device(&DeviceDescriptor::default())?)
}

fn buffer(d: &mut Device, usage: BufferUsages, size: u64, data: &[u8]) -> Result<Buffer> {
    let id = d.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: usage | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    })?;
    d.write_buffer(id, 0, data)?;
    Ok(id)
}

fn group(
    d: &mut Device,
    list: &[(ShaderStages, BufferBindingType, Buffer)],
) -> Result<(BindGroupLayout, BindGroup)> {
    let layout: Vec<_> = (0..)
        .zip(list)
        .map(|(binding, (visibility, ty, _))| BindGroupLayoutEntry {
            binding,
            visibility: *visibility,
            ty: BindingType::Buffer {
                ty: *ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        })
        .collect();
    let layout = d.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &layout,
    })?;
    let entries: Vec<_> = (0..)
        .zip(list)
        .map(|(binding, (_, _, buffer))| BindGroupEntry {
            binding,
            resource: BindingResource::Buffer(BufferBinding {
                buffer: *buffer,
                offset: 0,
                size: None,
            }),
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

fn an_empty_group_between_two(provider: Provider) -> Result {
    let mut d = device(provider)?;
    let (words, _) = SETS.as_chunks::<4>();
    let words: Vec<u32> = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
    let module = d.create_shader_module(&ShaderModuleDescriptor {
        label: None,
        source: ShaderSource::SpirV(&words),
    })?;
    let value = |v: u32| [v, 0, 0, 0].map(u32::to_le_bytes).concat();
    let first = buffer(&mut d, BufferUsages::UNIFORM, 16, &value(40))?;
    let last = buffer(&mut d, BufferUsages::UNIFORM, 16, &value(200))?;
    let result = buffer(&mut d, BufferUsages::STORAGE, 16, &value(0))?;
    let uniform = BufferBindingType::Uniform;
    let storage = BufferBindingType::Storage { read_only: false };
    let groups = [
        group(&mut d, &[(VISIBLE, uniform, first)])?,
        group(&mut d, &[])?,
        group(
            &mut d,
            &[
                (VISIBLE, uniform, last),
                (ShaderStages::COMPUTE, storage, result),
            ],
        )?,
    ];
    let layout = d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &groups.map(|(layout, _)| layout),
    })?;
    let kernel = d.create_compute_pipeline(&ComputePipelineDescriptor {
        label: None,
        layout,
        module,
        entry_point: Some("add"),
    })?;
    let targets = [Some(TextureFormat::Rgba8Unorm.into())];
    let draw = d.create_render_pipeline(&RenderPipelineDescriptor {
        label: None,
        layout,
        vertex: VertexState {
            module,
            entry_point: Some("cover"),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: Some("mix_sets"),
            targets: &targets,
        }),
    })?;
    let extent = Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: 1,
    };
    let target = d.create_texture(&TextureDescriptor {
        size: extent,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ..Default::default()
    })?;
    let view = d.create_texture_view(target, &TextureViewDescriptor::default())?;
    let pixels = buffer(&mut d, BufferUsages::empty(), u64::from(ROW * SIDE), &[])?;

    let record = |skipped: Option<u32>| {
        let mut e = CommandEncoder::new(None);
        let bound = || {
            (0..)
                .zip(groups)
                .filter(move |(index, _)| Some(*index) != skipped)
        };
        let mut pass = e.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kernel);
        for (index, (_, group)) in bound() {
            pass.set_bind_group(index, group, &[]);
        }
        pass.dispatch_workgroups(1, 1, 1);
        drop(pass);
        let mut pass = e.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(draw);
        for (index, (_, group)) in bound() {
            pass.set_bind_group(index, group, &[]);
        }
        pass.draw(0..3, 0..1);
        drop(pass);
        e.copy_texture_to_buffer(
            TexelCopyTextureInfo::new(target),
            TexelCopyBufferInfo {
                buffer: pixels,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ROW),
                    rows_per_image: None,
                },
            },
            extent,
        );
        e.finish()
    };
    // An empty group is set like any other.
    let missing = d.submit([record(Some(1))]);
    assert!(
        matches!(missing, Err(RhiError::InvalidCommand { .. })),
        "{missing:?}"
    );
    let done = d.submit([record(None)])?;
    d.wait(done)?;
    if provider != Provider::Null {
        assert_eq!(d.read_buffer(result, 0, 4)?, 240u32.to_le_bytes());
        assert_eq!(d.read_buffer(pixels, 0, 4)?, [40, 200, 0, 255]);
    }
    for (layout, group) in groups {
        d.destroy_bind_group(group)?;
        assert!(d.destroy_bind_group_layout(layout).is_err(), "in use");
    }
    d.destroy_render_pipeline(draw)?;
    d.destroy_compute_pipeline(kernel)?;
    d.destroy_pipeline_layout(layout)?;
    for (layout, _) in groups {
        d.destroy_bind_group_layout(layout)?;
    }
    Ok(())
}

/// A pipeline whose only group is empty.
fn an_empty_group_alone(provider: Provider) -> Result {
    let mut d = device(provider)?;
    let (layout, group) = group(&mut d, &[])?;
    let again = self::group(&mut d, &[])?;
    d.destroy_bind_group(group)?;
    d.destroy_bind_group_layout(layout)?;
    d.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[again.0],
    })?;
    Ok(())
}

#[test]
fn null_takes_empty_groups() -> Result {
    an_empty_group_between_two(Provider::Null)?;
    an_empty_group_alone(Provider::Null)
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "Vulkan hardware"]
fn wgpu_takes_empty_groups() -> Result {
    an_empty_group_between_two(Provider::Wgpu)?;
    an_empty_group_alone(Provider::Wgpu)
}

#[cfg(feature = "native")]
#[test]
#[ignore = "Vulkan hardware"]
fn native_takes_empty_groups() -> Result {
    an_empty_group_between_two(Provider::Native)?;
    an_empty_group_alone(Provider::Native)
}
