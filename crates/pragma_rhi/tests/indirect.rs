//! Indirect draws and dispatches, the stencil reference and the blend constant (1.1.0,
//! DECISIONS #33, #34): the rules on the null backend, the results on every GPU adapter present.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use pragma_rhi::{
    Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, ColorTargetState, CommandEncoder, ComputePassDescriptor,
    ComputePipeline, ComputePipelineDescriptor, DISPATCH_INDIRECT_SIZE, DRAW_INDEXED_INDIRECT_SIZE,
    DRAW_INDIRECT_SIZE, Device, DeviceDescriptor, Extent3d, FragmentState, IndexFormat, Instance,
    InstanceDescriptor, MultisampleState, PipelineLayoutDescriptor, PrimitiveState,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    RhiError, ShaderModuleDescriptor, ShaderSource, ShaderStages, TexelCopyTextureInfo, Texture,
    TextureDescriptor, TextureFormat, TextureUsages, TextureView, TextureViewDescriptor,
    VertexState,
};

const SHADER: &str = r"
@group(0) @binding(0) var<uniform> tint: vec4<f32>;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;

@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(index & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4<f32> {
    return tint;
}

@compute @workgroup_size(64)
fn cs(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = id.x + 1u;
}
";

fn null_device() -> Device {
    Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0)
        .request_device(&DeviceDescriptor::default())
        .expect("a null device")
}

fn gpu_devices() -> Vec<(String, Device)> {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN | Backends::DX12,
        ..InstanceDescriptor::default()
    });
    instance
        .adapters()
        .into_iter()
        .filter_map(|adapter| {
            let name = format!("{:?} {}", adapter.info().backend, adapter.info().name);
            adapter
                .request_device(&DeviceDescriptor::default())
                .map_err(|err| eprintln!("skipping {name}: {err}"))
                .ok()
                .map(|device| (name, device))
        })
        .collect()
}

fn buffer(device: &mut Device, size: u64, usage: BufferUsages) -> Buffer {
    device
        .create_buffer(&BufferDescriptor {
            label: Some("test"),
            size,
            usage,
        })
        .expect("a buffer")
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Scene {
    group: BindGroup,
    render: RenderPipeline,
    compute: ComputePipeline,
    tint: Buffer,
    data: Buffer,
    target: Texture,
    view: TextureView,
}

fn scene(device: &mut Device) -> Result<Scene, RhiError> {
    let module = device.create_shader_module(&ShaderModuleDescriptor {
        label: Some("indirect"),
        source: ShaderSource::Wgsl(SHADER),
    })?;
    let buffer_slot = |binding, visibility, ty| BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    };
    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            buffer_slot(0, ShaderStages::FRAGMENT, BufferBindingType::Uniform),
            buffer_slot(
                1,
                ShaderStages::COMPUTE,
                BufferBindingType::Storage { read_only: false },
            ),
        ],
    })?;
    let tint = buffer(device, 16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let data = buffer(device, 1024, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let entry = |binding, buffer| BindGroupEntry {
        binding,
        resource: BindingResource::Buffer(BufferBinding {
            buffer,
            offset: 0,
            size: None,
        }),
    };
    let group = device.create_bind_group(
        layout,
        &BindGroupDescriptor {
            label: None,
            entries: &[entry(0, tint), entry(1, data)],
        },
    )?;
    let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[layout],
    })?;
    let render = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("fill"),
        layout: pipeline_layout,
        vertex: VertexState {
            module,
            entry_point: None,
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: None,
            targets: &[Some(ColorTargetState::from(TextureFormat::Rgba8Unorm))],
        }),
    })?;
    let compute = device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("ids"),
        layout: pipeline_layout,
        module,
        entry_point: None,
    })?;
    let target = device.create_texture(&TextureDescriptor {
        label: Some("target"),
        size: Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    })?;
    let view = device.create_texture_view(target, &TextureViewDescriptor::default())?;
    Ok(Scene {
        group,
        render,
        compute,
        tint,
        data,
        target,
        view,
    })
}

fn reason(result: Result<(), RhiError>) -> (&'static str, String) {
    match result {
        Err(RhiError::InvalidCommand {
            command, reason, ..
        }) => (command, reason),
        other => panic!("expected an invalid command, got {other:?}"),
    }
}

fn submit(device: &mut Device, record: impl FnOnce(&mut CommandEncoder)) -> Result<(), RhiError> {
    let mut encoder = CommandEncoder::new(Some("test"));
    record(&mut encoder);
    device.submit([encoder.finish()]).map(drop)
}

/// A frame of indirect work: one triangle drawn by `draw_indirect`, the same triangle by
/// `draw_indexed_indirect`, and two workgroups dispatched by `dispatch_workgroups_indirect`.
fn frame(device: &mut Device) -> Result<(Vec<u8>, Vec<u8>), RhiError> {
    let scene = scene(device)?;
    let tint: Vec<u8> = [1.0_f32, 0.0, 1.0, 1.0]
        .iter()
        .flat_map(|c| c.to_le_bytes())
        .collect();
    device.write_buffer(scene.tint, 0, &tint)?;
    let args = buffer(device, 64, BufferUsages::INDIRECT | BufferUsages::COPY_DST);
    // draw: 3 vertices, 1 instance, first 0, 0 | indexed: 3 indices, 1, 0, base 0, 0 | dispatch.
    device.write_buffer(args, 0, &words(&[3, 1, 0, 0]))?;
    device.write_buffer(args, 16, &words(&[3, 1, 0, 0, 0]))?;
    device.write_buffer(args, 36, &words(&[2, 1, 1]))?;
    let index = buffer(device, 8, BufferUsages::INDEX | BufferUsages::COPY_DST);
    device.write_buffer(index, 0, &words(&[0x0001_0000, 0x0000_0002]))?;

    let mut encoder = CommandEncoder::new(Some("frame"));
    {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("fill"),
            color_attachments: &[Some(RenderPassColorAttachment::clear(
                scene.view,
                Color::BLACK,
            ))],
            depth_stencil_attachment: None,
        });
        pass.set_pipeline(scene.render);
        pass.set_bind_group(0, scene.group, &[]);
        pass.set_stencil_reference(7);
        pass.set_blend_constant(Color::WHITE);
        pass.draw_indirect(args, 0);
        pass.set_index_buffer(index, IndexFormat::Uint16, 0, None);
        pass.draw_indexed_indirect(args, 16);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("ids") });
        pass.set_pipeline(scene.compute);
        pass.set_bind_group(0, scene.group, &[]);
        pass.dispatch_workgroups_indirect(args, 36);
    }
    device.submit([encoder.finish()])?;
    let pixels = device.read_texture(
        TexelCopyTextureInfo::new(scene.target),
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
    )?;
    let data = device.read_buffer(scene.data, 0, 1024)?;
    Ok((pixels, data))
}

#[test]
fn indirect_commands_are_validated_but_run_no_shaders_on_null() {
    let mut device = null_device();
    let (pixels, data) = frame(&mut device).expect("the frame");
    assert!(pixels.chunks(4).all(|texel| texel == [0, 0, 0, 255]));
    assert_eq!(data, vec![0; 1024]);
}

#[test]
fn gpu_adapters_run_indirect_commands() {
    for (name, mut device) in gpu_devices() {
        let (pixels, data) = frame(&mut device).expect(&name);
        assert!(
            pixels.chunks(4).all(|texel| texel == [255, 0, 255, 255]),
            "{name}: the indirect triangles cover the target"
        );
        for (index, word) in data.chunks(4).enumerate() {
            let value = u32::from_le_bytes(word.try_into().expect("4 bytes"));
            let expected = if index < 128 { index as u32 + 1 } else { 0 };
            assert_eq!(value, expected, "{name}: element {index}");
        }
        eprintln!("checked {name}");
    }
}

#[test]
fn indirect_arguments_follow_webgpus_rules() {
    let mut device = null_device();
    let scene = scene(&mut device).expect("the scene");
    let args = buffer(&mut device, 64, BufferUsages::INDIRECT);
    let no_indirect = buffer(&mut device, 64, BufferUsages::VERTEX);
    let index = buffer(&mut device, 8, BufferUsages::INDEX);
    let (render, compute, group, view) = (scene.render, scene.compute, scene.group, scene.view);

    let draw = |device: &mut Device, buffer: Buffer, offset: u64, indexed: bool| {
        submit(device, |encoder| {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::BLACK))],
                depth_stencil_attachment: None,
            });
            pass.set_pipeline(render);
            pass.set_bind_group(0, group, &[]);
            if indexed {
                pass.set_index_buffer(index, IndexFormat::Uint32, 0, None);
                pass.draw_indexed_indirect(buffer, offset);
            } else {
                pass.draw_indirect(buffer, offset);
            }
        })
    };
    let dispatch = |device: &mut Device, buffer: Buffer, offset: u64| {
        submit(device, |encoder| {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(compute);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups_indirect(buffer, offset);
        })
    };

    // The last argument block that fits.
    assert_eq!(
        draw(&mut device, args, 64 - DRAW_INDIRECT_SIZE, false),
        Ok(())
    );
    assert_eq!(
        draw(&mut device, args, 64 - DRAW_INDEXED_INDIRECT_SIZE, true),
        Ok(())
    );
    assert_eq!(
        dispatch(&mut device, args, 64 - DISPATCH_INDIRECT_SIZE),
        Ok(())
    );

    let (command, why) = reason(draw(&mut device, args, 52, false));
    assert_eq!(command, "draw_indirect");
    assert!(why.contains("out of the buffer's bounds"), "{why}");
    let (_, why) = reason(draw(&mut device, args, 2, false));
    assert!(why.contains("multiple of 4"), "{why}");
    let (_, why) = reason(draw(&mut device, no_indirect, 0, false));
    assert!(why.contains("INDIRECT usage"), "{why}");
    let (command, why) = reason(draw(&mut device, args, 48, true));
    assert_eq!(command, "draw_indexed_indirect");
    assert!(why.contains("out of the buffer's bounds"), "{why}");
    let (command, why) = reason(dispatch(&mut device, args, 56));
    assert_eq!(command, "dispatch_workgroups_indirect");
    assert!(why.contains("out of the buffer's bounds"), "{why}");

    // An indexed indirect draw needs an index buffer; any indirect draw a pipeline.
    let (_, why) = reason(submit(&mut device, |encoder| {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::BLACK))],
            depth_stencil_attachment: None,
        });
        pass.set_pipeline(render);
        pass.set_bind_group(0, group, &[]);
        pass.draw_indexed_indirect(args, 0);
    }));
    assert!(why.contains("no index buffer"), "{why}");
    let (_, why) = reason(submit(&mut device, |encoder| {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.dispatch_workgroups_indirect(args, 0);
    }));
    assert!(why.contains("no pipeline"), "{why}");
}

#[test]
fn an_indirect_buffer_is_not_writable_storage_in_the_same_dispatch() {
    let mut device = null_device();
    let scene = scene(&mut device).expect("the scene");
    // The storage buffer of the bind group, also used for the arguments.
    let both = buffer(
        &mut device,
        1024,
        BufferUsages::STORAGE | BufferUsages::INDIRECT,
    );
    let layout = device
        .bind_group_info(scene.group)
        .expect("the group")
        .layout;
    let group = device
        .create_bind_group(
            layout,
            &BindGroupDescriptor {
                label: None,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: scene.tint,
                            offset: 0,
                            size: None,
                        }),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: both,
                            offset: 0,
                            size: None,
                        }),
                    },
                ],
            },
        )
        .expect("the group");
    let (command, why) = reason(submit(&mut device, |encoder| {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(scene.compute);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups_indirect(both, 0);
    }));
    assert_eq!(command, "dispatch_workgroups_indirect");
    assert!(why.contains("writable storage"), "{why}");
}

#[test]
fn the_blend_constant_must_be_finite() {
    let mut device = null_device();
    let scene = scene(&mut device).expect("the scene");
    let view = scene.view;
    let record = |color: Color| {
        move |encoder: &mut CommandEncoder| {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::BLACK))],
                depth_stencil_attachment: None,
            });
            pass.set_blend_constant(color);
            pass.set_stencil_reference(u32::MAX);
        }
    };
    assert_eq!(
        submit(&mut device, record(Color::new(0.25, 2.0, -1.0, 1.0))),
        Ok(())
    );
    let (command, why) = reason(submit(
        &mut device,
        record(Color::new(f64::NAN, 0.0, 0.0, 1.0)),
    ));
    assert_eq!(command, "set_blend_constant");
    assert!(why.contains("not finite"), "{why}");
}
