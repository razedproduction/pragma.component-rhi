//! Closed Vulkan 1.2 parity workload. Each prepared scene owns its queue and
//! all dependencies until drain, including after a failed fence wait.
use super::{Adapter, Device, Error, select_memory};
use ash::vk::{
    self, AccessFlags as Access, DescriptorType as Kind, ImageLayout as Layout,
    ImageUsageFlags as Usage, PipelineStageFlags as Stage, SampleCountFlags as Samples,
};
use std::time::{Duration, Instant};

const VERTICES: u64 = 32768;
const INDICES: u64 = 33792;
const DRAW: u64 = 34048;
const TEXELS: u64 = 34560;
const SIZE: vk::Extent3D = vk::Extent3D {
    width: 64,
    height: 64,
    depth: 1,
};
const AREA: vk::Rect2D = vk::Rect2D {
    offset: vk::Offset2D { x: 0, y: 0 },
    extent: vk::Extent2D {
        width: 64,
        height: 64,
    },
};

/// Fixed input contracts matching the scenes of the example `rhi_golden` in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    /// Nine XY + RGBA8 vertices.
    Triangles,
    /// Six XY + RGBA8 vertices.
    Blend,
    /// Twelve XYZ + RGBA8 vertices.
    Depth,
    /// Nine XY + RGBA8 vertices, four samples.
    Resolve,
    /// Four XY + UV vertices. Indices and texture are private.
    Quad,
    /// Six XY + RGBA8 vertices, encoded on store.
    Srgb,
    /// No input, 4096 RGBA8 texels followed by 4096 little-endian words.
    Compute,
}
impl Scene {
    fn geometry(self) -> (u32, u32, [f32; 4]) {
        match self {
            Self::Triangles => (9, 12, [0.1, 0.1, 0.1, 1.]),
            Self::Blend => (6, 12, [0., 0., 0., 1.]),
            Self::Depth => (12, 16, [0., 0., 0., 1.]),
            Self::Resolve => (9, 12, [0.05, 0.05, 0.1, 1.]),
            Self::Quad => (4, 16, [0.2, 0., 0.2, 1.]),
            Self::Srgb => (6, 12, [0.5, 0.5, 0.5, 1.]),
            Self::Compute => (0, 0, [0.; 4]),
        }
    }
    fn validate(self, len: usize) -> Result<(), Error> {
        let (n, stride, _) = self.geometry();
        if n.checked_mul(stride).map(|x| x as usize) != Some(len) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
/// A resident pipeline and recorded command buffer for one scene.
#[derive(Debug)]
pub struct Prepared {
    device: Device,
    id: u64,
    scene: Scene,
    pending: Option<(u64, u32, Duration)>,
}
/// Completed readback and separate queue and GPU measurements.
#[derive(Debug)]
#[non_exhaustive]
pub struct Output {
    /// Caller frame identity (zero for synchronous replay).
    pub frame: u64,
    /// Pass identity within the frame.
    pub pass: u32,
    /// Tight bytes, matching the reference example.
    pub bytes: Vec<u8>,
    /// CPU time inside queue submission only.
    pub submit: Duration,
    /// Timestamp interval including the image copy, if supported.
    pub gpu_ns: Option<f64>,
    /// Timestamp interval of the render pass alone. `None` without timestamps and for the compute scene.
    pub pass_ns: Option<f64>,
    /// Sum of live Vulkan memory allocations owned by this scene.
    pub allocated: u64,
}
#[derive(Default)]
struct Image {
    raw: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
}
#[derive(Default)]
struct Handles {
    output: Image,
    aux: Image,
    pass: vk::RenderPass,
    frame: vk::Framebuffer,
    modules: [vk::ShaderModule; 2],
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    samplers: [vk::Sampler; 2],
    commands: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    queries: vk::QueryPool,
}
pub(super) struct Resources {
    raw: ash::Device,
    h: Handles,
}
impl Drop for Resources {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        let d = &self.raw;
        let h = &self.h;
        // SAFETY: only dropped before first submit or by Device after drain/loss.
        // Children precede dependencies. Partial construction leaves nullable handles.
        unsafe {
            d.destroy_command_pool(h.commands, None);
            d.destroy_query_pool(h.queries, None);
            d.destroy_fence(h.fence, None);
            d.destroy_pipeline(h.pipeline, None);
            for m in h.modules {
                d.destroy_shader_module(m, None)
            }
            d.destroy_pipeline_layout(h.layout, None);
            d.destroy_descriptor_pool(h.pool, None);
            d.destroy_descriptor_set_layout(h.set_layout, None);
            for s in h.samplers {
                d.destroy_sampler(s, None)
            }
            d.destroy_framebuffer(h.frame, None);
            d.destroy_render_pass(h.pass, None);
            for i in [&h.aux, &h.output] {
                d.destroy_image_view(i.view, None);
                d.destroy_image(i.raw, None);
                d.free_memory(i.memory, None)
            }
        }
    }
}
impl Image {
    #[allow(unsafe_code)]
    fn init(
        &mut self,
        dev: &mut Device,
        format: vk::Format,
        usage: Usage,
        samples: Samples,
        side: u32,
    ) -> Result<(), Error> {
        let d = &dev.raw;
        let a = &dev.adapter;
        let depth = usage.contains(Usage::DEPTH_STENCIL_ATTACHMENT);
        let aspect = if depth {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::COLOR
        };
        // SAFETY: fixed 2D extents and compatible usage queried on this adapter.
        // Offset zero meets alignment. Bind private memory before making the view.
        unsafe {
            let i = &a.runtime.instance;
            let limits = i.get_physical_device_image_format_properties(
                a.physical,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                vk::ImageCreateFlags::empty(),
            )?;
            if !limits.sample_counts.contains(samples)
                || limits.max_extent.width < side
                || limits.max_extent.height < side
            {
                return Err(Error::UnsupportedTile);
            }
            self.raw = d.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D {
                        width: side,
                        height: side,
                        depth: 1,
                    })
                    .samples(samples)
                    .mip_levels(1)
                    .array_layers(1)
                    .usage(usage),
                None,
            )?;
            let req = d.get_image_memory_requirements(self.raw);
            if req.size > a.max_alloc {
                return Err(Error::Memory(req.size));
            }
            let index = select_memory(&a.memory, req, false, false)?;
            let heap = super::memory::heap_of(&a.memory, index);
            dev.accounts.check(heap, req.size)?;
            dev.accounts.take(heap, req.size);
            self.memory = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )?;
            d.bind_image_memory(self.raw, self.memory, 0)?;
            self.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.raw)
                    .format(format)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(aspect)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )?;
        }
        Ok(())
    }
}

impl Adapter {
    /// Build once, then call [Prepared::render] repeatedly without compiling.
    /// ```no_run
    /// # fn run(a:&pragma_rhi_vk::Adapter,s:&pragma_rhi_vk::GoldenShaders)->Result<(),pragma_rhi_vk::Error>{
    /// let mut p=a.prepare_golden(s,pragma_rhi_vk::graphics::Scene::Compute,&[])?;
    /// assert_eq!(p.render()?.bytes.len(),32768);
    /// # Ok(()) }
    /// ```
    pub fn prepare_golden(
        &self,
        shaders: &crate::GoldenShaders,
        scene: Scene,
        vertices: &[u8],
    ) -> Result<Prepared, Error> {
        scene.validate(vertices.len())?;
        let mut device = self.open_profile(
            super::TileFeatures::default(),
            Default::default(),
            scene == Scene::Quad,
        )?;
        let (id, _) = device.allocate_profile(65536, false, true, true)?;
        if !vertices.is_empty() {
            device.write(id, VERTICES, vertices)?;
        }
        let (count, _, _) = scene.geometry();
        let args = if scene == Scene::Quad {
            [6u32, 2, 0, 0, 0]
        } else {
            [count, 1, 0, 0, 0]
        };
        device.write(id, DRAW, &args.map(u32::to_le_bytes).concat())?;
        if scene == Scene::Quad {
            device.write(
                id,
                INDICES,
                &[0u16, 1, 2, 0, 2, 3].map(u16::to_le_bytes).concat(),
            )?;
            let mut pixels = Vec::with_capacity(384);
            for y in 0u8..8 {
                for x in 0u8..8 {
                    let on = (x ^ y) & 1 == 0;
                    pixels.extend([
                        if on { 255 } else { x << 5 },
                        y << 5,
                        if on { 64 } else { 200 },
                        255,
                    ]);
                }
                pixels.extend([0; 16]);
            }
            device.write(id, TEXELS, &pixels)?;
        }
        let mut resources = Resources {
            raw: device.raw.raw.clone(),
            h: Handles::default(),
        };
        let h = &mut resources.h;
        let fmt = if scene == Scene::Srgb {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let usage = if scene == Scene::Compute {
            Usage::STORAGE
        } else {
            Usage::COLOR_ATTACHMENT
        };
        h.output.init(
            &mut device,
            fmt,
            usage | Usage::TRANSFER_SRC,
            Samples::TYPE_1,
            64,
        )?;
        match scene {
            Scene::Quad => h.aux.init(
                &mut device,
                fmt,
                Usage::SAMPLED | Usage::TRANSFER_DST,
                Samples::TYPE_1,
                8,
            )?,
            Scene::Depth => h.aux.init(
                &mut device,
                DEPTH,
                Usage::DEPTH_STENCIL_ATTACHMENT,
                Samples::TYPE_1,
                64,
            )?,
            Scene::Resolve => h.aux.init(
                &mut device,
                fmt,
                Usage::COLOR_ATTACHMENT,
                Samples::TYPE_4,
                64,
            )?,
            _ => {}
        }
        let buffer = device.get(id)?.raw;
        h.bindings(&device.raw, scene, buffer)?;
        h.pipeline(&device.raw, device.cache.raw, scene, fmt, shaders)?;
        h.record(&device, scene, buffer)?;
        device.graphics = Some(resources);
        Ok(Prepared {
            device,
            id,
            scene,
            pending: None,
        })
    }
}
/// Timestamps per prepared scene: the whole command buffer, then the render pass alone.
const fn queries(compute: bool) -> u32 {
    if compute { 2 } else { 4 }
}
const DEPTH: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
impl Handles {
    #[allow(unsafe_code)]
    fn bindings(&mut self, d: &ash::Device, scene: Scene, b: vk::Buffer) -> Result<(), Error> {
        let mut bindings = Vec::new();
        let mut sizes = Vec::new();
        let mut add = |index, ty, stage| {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(stage),
            );
            sizes.push(vk::DescriptorPoolSize {
                ty,
                descriptor_count: 1,
            });
        };
        if scene == Scene::Quad {
            add(0, Kind::SAMPLED_IMAGE, vk::ShaderStageFlags::FRAGMENT);
            for n in 1..=2 {
                add(n, Kind::SAMPLER, vk::ShaderStageFlags::FRAGMENT)
            }
        } else if scene == Scene::Compute {
            add(3, Kind::STORAGE_IMAGE, vk::ShaderStageFlags::COMPUTE);
            add(4, Kind::STORAGE_BUFFER, vk::ShaderStageFlags::COMPUTE);
        }
        // SAFETY: layouts mirror checked modules. One set, exact pool sizes,
        // aligned 16 KiB storage span, live views and immutable descriptor contents.
        unsafe {
            self.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            let layouts = [self.set_layout];
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .size(80)];
            self.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&push),
                None,
            )?;
            if bindings.is_empty() {
                return Ok(());
            }
            self.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            self.set = *d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.pool)
                        .set_layouts(&layouts),
                )?
                .first()
                .ok_or(Error::Invalid)?;
            let write = |n, k| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(n)
                    .descriptor_type(k)
            };
            if scene == Scene::Quad {
                for (s, f) in self
                    .samplers
                    .iter_mut()
                    .zip([vk::Filter::NEAREST, vk::Filter::LINEAR])
                {
                    let clamp = vk::SamplerAddressMode::CLAMP_TO_EDGE;
                    *s = d.create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .mag_filter(f)
                            .min_filter(f)
                            .address_mode_u(clamp)
                            .address_mode_v(clamp)
                            .address_mode_w(clamp),
                        None,
                    )?;
                }
                let [a, c] = self.samplers;
                d.update_descriptor_sets(
                    &[
                        write(0, Kind::SAMPLED_IMAGE).image_info(&[
                            vk::DescriptorImageInfo::default()
                                .image_view(self.aux.view)
                                .image_layout(Layout::SHADER_READ_ONLY_OPTIMAL),
                        ]),
                        write(1, Kind::SAMPLER)
                            .image_info(&[vk::DescriptorImageInfo::default().sampler(a)]),
                        write(2, Kind::SAMPLER)
                            .image_info(&[vk::DescriptorImageInfo::default().sampler(c)]),
                    ],
                    &[],
                );
            } else {
                d.update_descriptor_sets(
                    &[
                        write(3, Kind::STORAGE_IMAGE).image_info(&[
                            vk::DescriptorImageInfo::default()
                                .image_view(self.output.view)
                                .image_layout(Layout::GENERAL),
                        ]),
                        write(4, Kind::STORAGE_BUFFER).buffer_info(&[
                            vk::DescriptorBufferInfo::default()
                                .buffer(b)
                                .offset(16384)
                                .range(16384),
                        ]),
                    ],
                    &[],
                );
            }
        }
        Ok(())
    }
    #[allow(unsafe_code)]
    fn pipeline(
        &mut self,
        d: &ash::Device,
        cache: vk::PipelineCache,
        s: Scene,
        fmt: vk::Format,
        shaders: &crate::GoldenShaders,
    ) -> Result<(), Error> {
        let [cv, cf, qv, qf, cs] = &shaders.0;
        let quad = s == Scene::Quad;
        let depth = s == Scene::Depth;
        let ms = s == Scene::Resolve;
        let samples = if ms { Samples::TYPE_4 } else { Samples::TYPE_1 };
        let pair = if quad {
            [qv, qf]
        } else if s == Scene::Compute {
            [cs, cs]
        } else {
            [cv, cf]
        };
        let cleanup = |(partial, e): (Vec<vk::Pipeline>, vk::Result)| {
            for p in partial {
                // SAFETY: fresh unpublished partial pipeline from this device.
                unsafe { d.destroy_pipeline(p, None) }
            }
            Error::from(e)
        };
        let stage = |module, kind| {
            vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(kind)
                .name(c"main")
        };
        // SAFETY: only exact checked binaries, with matching descriptors and stage IO.
        // All create-info backing slices live through synchronous pipeline creation.
        unsafe {
            for (m, code) in self.modules.iter_mut().zip(pair) {
                *m = d.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(code),
                    None,
                )?;
                if s == Scene::Compute {
                    let info = vk::ComputePipelineCreateInfo::default()
                        .layout(self.layout)
                        .stage(stage(*m, vk::ShaderStageFlags::COMPUTE));
                    self.pipeline = *d
                        .create_compute_pipelines(cache, &[info], None)
                        .map_err(cleanup)?
                        .first()
                        .ok_or(Error::Invalid)?;
                    return Ok(());
                }
            }
            let [vs, fs] = self.modules;
            let stages = [
                stage(vs, vk::ShaderStageFlags::VERTEX),
                stage(fs, vk::ShaderStageFlags::FRAGMENT),
            ];
            let color = vk::AttachmentDescription::default()
                .format(fmt)
                .samples(samples)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .final_layout(Layout::COLOR_ATTACHMENT_OPTIMAL);
            let mut attachments = vec![color];
            let mut views = vec![if ms { self.aux.view } else { self.output.view }];
            let colors = [vk::AttachmentReference::default()
                .attachment(0)
                .layout(Layout::COLOR_ATTACHMENT_OPTIMAL)];
            let resolves = [vk::AttachmentReference::default()
                .attachment(1)
                .layout(Layout::COLOR_ATTACHMENT_OPTIMAL)];
            let ds = vk::AttachmentReference::default()
                .attachment(1)
                .layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            let mut sub = vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&colors);
            if ms {
                attachments.push(
                    color
                        .samples(Samples::TYPE_1)
                        .load_op(vk::AttachmentLoadOp::DONT_CARE),
                );
                views.push(self.output.view);
                sub = sub.resolve_attachments(&resolves);
            } else if depth {
                attachments.push(
                    color
                        .format(DEPTH)
                        .stencil_load_op(vk::AttachmentLoadOp::CLEAR)
                        .final_layout(Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                );
                views.push(self.aux.view);
                sub = sub.depth_stencil_attachment(&ds);
            }
            self.pass = d.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&[sub]),
                None,
            )?;
            self.frame = d.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.pass)
                    .attachments(&views)
                    .width(64)
                    .height(64)
                    .layers(1),
                None,
            )?;
            let (_, stride, _) = s.geometry();
            let binding = [vk::VertexInputBindingDescription::default().stride(stride)];
            let attrs = [
                vk::VertexInputAttributeDescription::default().format(if depth {
                    vk::Format::R32G32B32_SFLOAT
                } else {
                    vk::Format::R32G32_SFLOAT
                }),
                vk::VertexInputAttributeDescription::default()
                    .location(1)
                    .offset(if depth { 12 } else { 8 })
                    .format(if quad {
                        vk::Format::R32G32_SFLOAT
                    } else {
                        vk::Format::R8G8B8A8_UNORM
                    }),
            ];
            let vertex = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attrs);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let view = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .line_width(1.)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .cull_mode(if depth {
                    vk::CullModeFlags::BACK
                } else {
                    vk::CullModeFlags::NONE
                });
            let multisample =
                vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
            let stencil = vk::StencilOpState::default()
                .compare_op(vk::CompareOp::EQUAL)
                .compare_mask(255);
            let test = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(depth)
                .depth_write_enable(depth)
                .depth_compare_op(vk::CompareOp::LESS)
                .stencil_test_enable(depth)
                .front(stencil)
                .back(stencil);
            use vk::BlendFactor as F;
            let blend = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(s == Scene::Blend)
                .src_color_blend_factor(F::SRC_ALPHA)
                .dst_color_blend_factor(F::ONE_MINUS_SRC_ALPHA)
                .src_alpha_blend_factor(F::CONSTANT_ALPHA)
                .dst_alpha_blend_factor(F::ONE_MINUS_SRC_ALPHA)];
            let blending = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
            use vk::DynamicState as Dyn;
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[
                Dyn::VIEWPORT,
                Dyn::SCISSOR,
                Dyn::STENCIL_REFERENCE,
                Dyn::BLEND_CONSTANTS,
            ]);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .layout(self.layout)
                .render_pass(self.pass)
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
                .viewport_state(&view)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&test)
                .color_blend_state(&blending)
                .dynamic_state(&dynamic);
            self.pipeline = *d
                .create_graphics_pipelines(cache, &[info], None)
                .map_err(cleanup)?
                .first()
                .ok_or(Error::Invalid)?;
        }
        Ok(())
    }
    #[allow(unsafe_code)]
    fn record(&mut self, dev: &Device, s: Scene, b: vk::Buffer) -> Result<(), Error> {
        let d = &dev.raw;
        let a = &dev.adapter;
        let compute = s == Scene::Compute;
        let quad = s == Scene::Quad;
        let bind = if compute {
            vk::PipelineBindPoint::COMPUTE
        } else {
            vk::PipelineBindPoint::GRAPHICS
        };
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(layers)
            .image_extent(SIZE);
        let barrier = vk::ImageMemoryBarrier::default()
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        // SAFETY: private primary buffer on the selected family. Immutable indirect
        // commands address exactly the validated vertices or indices 0..=3. Fixed
        // dispatch covers only the 64x64 image and its disjoint hash span. Replays
        // follow fence completion and discard all prior image contents.
        unsafe {
            self.commands = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(a.family),
                None,
            )?;
            self.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            self.cmd = *d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.commands)
                        .command_buffer_count(1),
                )?
                .first()
                .ok_or(Error::Invalid)?;
            let c = self.cmd;
            d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default())?;
            if a.bits > 0 && a.props.limits.timestamp_compute_and_graphics != 0 {
                self.queries = d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(queries(compute)),
                    None,
                )?;
                d.cmd_reset_query_pool(c, self.queries, 0, queries(compute));
                d.cmd_write_timestamp(c, Stage::TOP_OF_PIPE, self.queries, 0);
            }
            d.cmd_bind_pipeline(c, bind, self.pipeline);
            if compute || quad {
                d.cmd_bind_descriptor_sets(c, bind, self.layout, 0, &[self.set], &[])
            }
            let transition = |src, dst, image, old, new, read, write| {
                d.cmd_pipeline_barrier(
                    c,
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier
                        .image(image)
                        .old_layout(old)
                        .new_layout(new)
                        .src_access_mask(read)
                        .dst_access_mask(write)],
                );
            };
            if compute {
                transition(
                    Stage::TOP_OF_PIPE,
                    Stage::COMPUTE_SHADER,
                    self.output.raw,
                    Layout::UNDEFINED,
                    Layout::GENERAL,
                    Access::empty(),
                    Access::SHADER_WRITE,
                );
                d.cmd_dispatch(c, 8, 8, 1);
                transition(
                    Stage::COMPUTE_SHADER,
                    Stage::TRANSFER,
                    self.output.raw,
                    Layout::GENERAL,
                    Layout::TRANSFER_SRC_OPTIMAL,
                    Access::SHADER_WRITE,
                    Access::TRANSFER_READ,
                );
            } else {
                if quad {
                    transition(
                        Stage::TOP_OF_PIPE,
                        Stage::TRANSFER,
                        self.aux.raw,
                        Layout::UNDEFINED,
                        Layout::TRANSFER_DST_OPTIMAL,
                        Access::empty(),
                        Access::TRANSFER_WRITE,
                    );
                    d.cmd_copy_buffer_to_image(
                        c,
                        b,
                        self.aux.raw,
                        Layout::TRANSFER_DST_OPTIMAL,
                        &[copy
                            .buffer_offset(TEXELS)
                            .buffer_row_length(12)
                            .image_extent(vk::Extent3D {
                                width: 8,
                                height: 8,
                                depth: 1,
                            })],
                    );
                    transition(
                        Stage::TRANSFER,
                        Stage::FRAGMENT_SHADER,
                        self.aux.raw,
                        Layout::TRANSFER_DST_OPTIMAL,
                        Layout::SHADER_READ_ONLY_OPTIMAL,
                        Access::TRANSFER_WRITE,
                        Access::SHADER_READ,
                    );
                }
                let clear = [
                    vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: s.geometry().2,
                        },
                    },
                    vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.,
                            stencil: 7,
                        },
                    },
                ];
                if self.queries != vk::QueryPool::null() {
                    d.cmd_write_timestamp(c, Stage::TOP_OF_PIPE, self.queries, 2);
                }
                d.cmd_begin_render_pass(
                    c,
                    &vk::RenderPassBeginInfo::default()
                        .render_pass(self.pass)
                        .framebuffer(self.frame)
                        .render_area(AREA)
                        .clear_values(&clear),
                    vk::SubpassContents::INLINE,
                );
                // Negative viewport height is the sole +Y up conversion.
                let (x, y, width, height) = if quad {
                    (4., 62., 56., -60.)
                } else {
                    (0., 64., 64., -64.)
                };
                d.cmd_set_viewport(
                    c,
                    0,
                    &[vk::Viewport {
                        x,
                        y,
                        width,
                        height,
                        min_depth: 0.,
                        max_depth: 1.,
                    }],
                );
                let rect = if quad {
                    vk::Rect2D {
                        offset: vk::Offset2D { x: 2, y: 6 },
                        extent: vk::Extent2D {
                            width: 58,
                            height: 50,
                        },
                    }
                } else {
                    AREA
                };
                d.cmd_set_scissor(c, 0, &[rect]);
                d.cmd_set_stencil_reference(c, vk::StencilFaceFlags::FRONT_AND_BACK, 7);
                d.cmd_set_blend_constants(c, &[1.; 4]);
                if !quad {
                    d.cmd_push_constants(
                        c,
                        self.layout,
                        vk::ShaderStageFlags::VERTEX,
                        0,
                        include_bytes!("../../shaders/transform.bin"),
                    );
                }
                d.cmd_bind_vertex_buffers(c, 0, &[b], &[VERTICES]);
                if quad {
                    d.cmd_bind_index_buffer(c, b, INDICES, vk::IndexType::UINT16);
                    d.cmd_draw_indexed_indirect(c, b, DRAW, 1, 20);
                } else {
                    d.cmd_draw_indirect(c, b, DRAW, 1, 16);
                }
                d.cmd_end_render_pass(c);
                if self.queries != vk::QueryPool::null() {
                    d.cmd_write_timestamp(c, Stage::BOTTOM_OF_PIPE, self.queries, 3);
                }
                transition(
                    Stage::COLOR_ATTACHMENT_OUTPUT,
                    Stage::TRANSFER,
                    self.output.raw,
                    Layout::COLOR_ATTACHMENT_OPTIMAL,
                    Layout::TRANSFER_SRC_OPTIMAL,
                    Access::COLOR_ATTACHMENT_WRITE,
                    Access::TRANSFER_READ,
                );
            }
            d.cmd_copy_image_to_buffer(
                c,
                self.output.raw,
                Layout::TRANSFER_SRC_OPTIMAL,
                b,
                &[copy],
            );
            d.cmd_pipeline_barrier(
                c,
                Stage::ALL_COMMANDS,
                Stage::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(Access::MEMORY_WRITE)
                    .dst_access_mask(Access::HOST_READ)],
                &[],
                &[],
            );
            if self.queries != vk::QueryPool::null() {
                d.cmd_write_timestamp(c, Stage::BOTTOM_OF_PIPE, self.queries, 1)
            }
            d.end_command_buffer(c)?;
        }
        Ok(())
    }
}
impl Prepared {
    /// Replay the resident commands and return exact output after fence completion.
    /// A failed submission or wait closes this private device.
    pub fn render(&mut self) -> Result<Output, Error> {
        self.submit(0, 0)?;
        self.collect(true)?.ok_or(Error::Invalid)
    }

    /// Enqueue one resident pass. Returns an error until the prior result is collected.
    #[allow(unsafe_code)]
    pub fn submit(&mut self, frame: u64, pass: u32) -> Result<(), Error> {
        if self.pending.is_some() {
            return Err(Error::Invalid);
        }
        let dev = &mut self.device;
        if dev.lost {
            return Err(Error::Lost);
        }
        let h = &dev.graphics.as_ref().ok_or(Error::Invalid)?.h;
        let d = &dev.raw;
        let commands = [h.cmd];
        let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
        dev.lost = true;
        // SAFETY: exclusive owner, no earlier submission pending. Errors poison
        // replay and leave all dependencies with Device for drained teardown.
        let submit = unsafe {
            d.reset_fences(&[h.fence])?;
            let start = Instant::now();
            d.queue_submit(dev.raw.queue().raw, &submits, h.fence)?;
            start.elapsed()
        };
        dev.lost = false;
        self.pending = Some((frame, pass, submit));
        Ok(())
    }

    /// Poll the outstanding pass without waiting. Collect its bytes and timestamp together.
    /// No outstanding submission is an error.
    pub fn poll(&mut self) -> Result<Option<Output>, Error> {
        self.collect(false)
    }

    #[allow(unsafe_code)]
    fn collect(&mut self, wait: bool) -> Result<Option<Output>, Error> {
        let (frame, pass, submit) = self.pending.ok_or(Error::Invalid)?;
        let dev = &mut self.device;
        if dev.lost {
            return Err(Error::Lost);
        }
        let h = &dev.graphics.as_ref().ok_or(Error::Invalid)?.h;
        let d = &dev.raw;
        dev.lost = true;
        // SAFETY: this fence covers both query writes and the host barrier.
        // Never reset the fence, reuse storage or read results before completion.
        let gpu_ns = unsafe {
            if wait {
                d.wait_for_fences(&[h.fence], true, d.patience())
                    .map_err(|e| d.gave_up(e))?
            } else if !d.get_fence_status(h.fence)? {
                dev.lost = false;
                return Ok(None);
            }
            if h.queries == vk::QueryPool::null() {
                None
            } else {
                // The compute scene writes only the first pair.
                let mut times = [0u64; 4];
                let count = queries(self.scene == Scene::Compute) as usize;
                let written = times.get_mut(..count).ok_or(Error::Invalid)?;
                d.get_query_pool_results(h.queries, 0, written, vk::QueryResultFlags::TYPE_64)?;
                Some(times)
            }
        };
        let interval = |start: u64, end: u64| {
            let mask = u64::MAX
                .checked_shr(64u32.saturating_sub(dev.adapter.bits))
                .unwrap_or(0);
            (end.wrapping_sub(start) & mask) as f64
                * f64::from(dev.adapter.props.limits.timestamp_period)
        };
        let compute = self.scene == Scene::Compute;
        let (gpu_ns, pass_ns) = match gpu_ns {
            Some([start, end, pass_start, pass_end]) => (
                Some(interval(start, end)),
                (!compute).then(|| interval(pass_start, pass_end)),
            ),
            None => (None, None),
        };
        self.pending = None;
        dev.lost = false;
        let bytes = dev.read(
            self.id,
            0,
            if self.scene == Scene::Compute {
                32768
            } else {
                16384
            },
        )?;
        Ok(Some(Output {
            frame,
            pass,
            bytes,
            submit,
            gpu_ns,
            pass_ns,
            allocated: dev.accounts.total(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_wrong_fetch_spans() {
        for s in [
            Scene::Triangles,
            Scene::Blend,
            Scene::Depth,
            Scene::Resolve,
            Scene::Quad,
            Scene::Srgb,
            Scene::Compute,
        ] {
            let (n, stride, _) = s.geometry();
            let len = n.saturating_mul(stride) as usize;
            assert!(s.validate(len).is_ok());
            assert!(s.validate(usize::MAX).is_err());
            if len > 0 {
                assert!(s.validate(len.saturating_sub(1)).is_err())
            }
        }
    }
}
