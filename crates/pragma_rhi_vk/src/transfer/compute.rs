//! One closed, audited compute profile. See decision #39.
use super::{Adapter, Device, Error};
use ash::vk;

const CODE: &[u8] = include_bytes!("../../shaders/integer.spv");
const REFLECTION: &str = include_str!("../../shaders/integer.json");

/// Proof that the module and host interface match the reviewed instruction stream.
/// No arbitrary bytecode is retained.
/// ```compile_fail
/// let forged = pragma_rhi_vk::IntegerKernel(());
/// ```
#[derive(Debug)]
pub struct IntegerKernel(());
impl IntegerKernel {
    /// Accept only the reviewed pair, including all decorations and instructions.
    /// Reflection permits platform line endings. Binding zero spans 64 uints.
    pub(crate) fn check(code: &[u8], reflection: &str, binding: u32) -> Result<Self, Error> {
        if binding != 0
            || code != CODE
            || reflection.len() > 8192
            || reflection.replace("\r\n", "\n") != REFLECTION.replace("\r\n", "\n")
        {
            return Err(Error::Invalid);
        }
        Ok(Self(()))
    }
}

/// A two-block-row transfer probe, 128 bytes between row starts.
#[derive(Clone, Copy, Debug)]
pub enum Tile {
    /// 16 by 2 texels.
    Rgba,
    /// 32 by 8 texels.
    Bc1,
    /// 16 by 8 texels.
    Astc,
}

/// Independent optional formats for the integer probe only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileFeatures {
    /// BC1 RGBA UNORM.
    pub bc1: bool,
    /// ASTC 4x4 LDR UNORM.
    pub astc_4x4: bool,
}
#[derive(Default)]
pub(super) struct Handles {
    pub(super) pool: vk::CommandPool,
    pub(super) descriptors: vk::DescriptorPool,
    pub(super) set: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) shader: vk::ShaderModule,
    pub(super) pipeline: vk::Pipeline,
    pub(super) image: vk::Image,
    pub(super) view: vk::ImageView,
    pub(super) memory: vk::DeviceMemory,
}
struct Probe<'a> {
    d: &'a mut Device,
    pending: bool,
    h: Handles,
}
impl Drop for Probe<'_> {
    fn drop(&mut self) {
        let handles = std::mem::take(&mut self.h);
        if self.pending {
            // Close before release(id). No later operation may retire the buffer
            // against the unrelated transfer timeline or overwrite this slot.
            self.d.lose();
            self.d.pending_probe = Some(handles);
        } else {
            handles.destroy(&self.d.raw);
        }
    }
}
impl Handles {
    #[allow(unsafe_code)]
    pub(super) fn destroy(self, r: &ash::Device) {
        let h = self;
        // SAFETY: never submitted, drained or lost. Same owner and allocator.
        // Partial initialization leaves nullable destruction arguments null.
        unsafe {
            r.destroy_command_pool(h.pool, None);
            r.destroy_descriptor_pool(h.descriptors, None);
            r.destroy_pipeline(h.pipeline, None);
            r.destroy_pipeline_layout(h.layout, None);
            r.destroy_descriptor_set_layout(h.set, None);
            r.destroy_shader_module(h.shader, None);
            r.destroy_image_view(h.view, None);
            r.destroy_image(h.image, None);
            r.free_memory(h.memory, None);
        }
    }
}
impl Device {
    /// Run two dependent dispatches then copy two padded rows through a sampled
    /// image across submissions. Returns 256 computed bytes and 256 readback
    /// bytes with zero padding. Synchronous, intended for startup verification.
    pub fn integer_tile(
        &mut self,
        k: &IntegerKernel,
        input: &[u8; 256],
        tile: Tile,
    ) -> Result<Vec<u8>, Error> {
        if matches!(tile, Tile::Bc1) && !self.tiles.bc1
            || matches!(tile, Tile::Astc) && !self.tiles.astc_4x4
        {
            return Err(Error::UnsupportedTile);
        }
        let (id, _) = self.allocate_with(512, false, true)?;
        let result = self.run(|d| {
            d.write(id, 0, input)?;
            let buffer = d.range(id, 0, 512)?;
            Probe {
                d,
                h: Handles::default(),
                pending: false,
            }
            .execute(k, buffer, tile)?;
            d.read(id, 0, 512)
        });
        self.release(id);
        result
    }
}
impl Adapter {
    /// Probe-only support including format, extent and usage checks.
    pub fn tile_features(&self) -> TileFeatures {
        TileFeatures {
            bc1: self.tile_profile(Tile::Bc1).is_ok(),
            astc_4x4: self.tile_profile(Tile::Astc).is_ok(),
        }
    }
    #[allow(unsafe_code)]
    pub(super) fn tile_profile(
        &self,
        tile: Tile,
    ) -> Result<(vk::Format, u32, u32, vk::ImageUsageFlags), Error> {
        let a = self;
        let (format, width, height) = match tile {
            Tile::Rgba => (vk::Format::R8G8B8A8_UNORM, 16, 2),
            Tile::Bc1 if a.compression.0 => (vk::Format::BC1_RGBA_UNORM_BLOCK, 32, 8),
            Tile::Astc if a.compression.1 => (vk::Format::ASTC_4X4_UNORM_BLOCK, 16, 8),
            _ => return Err(Error::UnsupportedTile),
        };
        let usage = vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::SAMPLED;
        // SAFETY: live adapter and a core 2D format with negotiated compression.
        let caps = unsafe {
            a.runtime
                .instance
                .get_physical_device_image_format_properties(
                    a.physical,
                    format,
                    vk::ImageType::TYPE_2D,
                    vk::ImageTiling::OPTIMAL,
                    usage,
                    vk::ImageCreateFlags::empty(),
                )
        }
        .map_err(|e| {
            if e == vk::Result::ERROR_FORMAT_NOT_SUPPORTED {
                Error::UnsupportedTile
            } else {
                e.into()
            }
        })?;
        if caps.max_extent.width < width || caps.max_extent.height < height {
            return Err(Error::UnsupportedTile);
        }
        Ok((format, width, height, usage))
    }
}
impl Probe<'_> {
    #[allow(unsafe_code)]
    fn execute(&mut self, _: &IntegerKernel, b: vk::Buffer, tile: Tile) -> Result<(), Error> {
        let a = &self.d.adapter;
        let l = a.props.limits;
        if l.max_storage_buffer_range < 256
            || l.max_compute_work_group_invocations < 8
            || !matches!(l.max_compute_work_group_size, [8..=u32::MAX, _, _])
            || !matches!(l.max_compute_work_group_count, [8..=u32::MAX, _, _])
            || self.d.allocation_count() >= l.max_memory_allocation_count.min(4096) as usize
        {
            return Err(Error::Unavailable);
        }
        let (format, width, height, usage) = a.tile_profile(tile)?;
        let extent = vk::Extent3D {
            width,
            height,
            depth: 1,
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let r = &self.d.raw;
        let h = &mut self.h;
        // SAFETY: unique 2D color subresource, exact queried usage. Allocate at
        // offset zero from a compatible heap, bind before creating the matching view.
        unsafe {
            h.image = r.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(extent)
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .usage(usage),
                None,
            )?;
            let req = r.get_image_memory_requirements(h.image);
            if req.size > a.max_alloc || req.memory_type_bits == 0 {
                return Err(Error::Memory(req.size));
            }
            let index = super::select_memory(&a.memory, req, false, false)?;
            let heap = super::memory::heap_of(&a.memory, index);
            self.d.accounts.check(heap, req.size)?;
            h.memory = r.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )?;
            r.bind_image_memory(h.image, h.memory, 0)?;
            h.view = r.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(h.image)
                    .format(format)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .subresource_range(range),
                None,
            )?;
        }
        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let stage = vk::ShaderStageFlags::COMPUTE;
        let words: Vec<_> = CODE
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        // SAFETY: fixed reviewed module, only set 0 binding 0. Descriptor
        // covers exactly 64 aligned words in the live dedicated storage buffer.
        let set = unsafe {
            h.shader =
                r.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            h.set = r.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&[
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(0)
                        .descriptor_type(ty)
                        .descriptor_count(1)
                        .stage_flags(stage),
                ]),
                None,
            )?;
            h.layout = r.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[h.set]),
                None,
            )?;
            let info = vk::ComputePipelineCreateInfo::default()
                .layout(h.layout)
                .stage(
                    vk::PipelineShaderStageCreateInfo::default()
                        .module(h.shader)
                        .stage(stage)
                        .name(c"main"),
                );
            let pipelines = r
                .create_compute_pipelines(self.d.cache.raw, &[info], None)
                .map_err(|(partial, e)| {
                    for p in partial {
                        r.destroy_pipeline(p, None)
                    }
                    Error::from(e)
                })?;
            h.pipeline = *pipelines.first().ok_or(Error::Invalid)?;
            h.descriptors = r.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&[vk::DescriptorPoolSize::default().ty(ty).descriptor_count(1)]),
                None,
            )?;
            let sets = r.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(h.descriptors)
                    .set_layouts(&[h.set]),
            )?;
            let set = *sets.first().ok_or(Error::Invalid)?;
            r.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(ty)
                    .buffer_info(&[vk::DescriptorBufferInfo::default().buffer(b).range(256)])],
                &[],
            );
            set
        };
        let core = std::sync::Arc::clone(&self.d.raw);
        let mut locked = core.queue();
        let queue = locked.raw;
        use vk::{AccessFlags as A, ImageLayout as L, PipelineStageFlags as S};
        let region = vk::BufferImageCopy::default()
            .buffer_row_length(width.saturating_mul(2))
            .image_extent(extent)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            );
        // SAFETY: two primary buffers in queue family. Exclusive resources
        // remain alive through completion. Each dispatch owns indices 0..64.
        // Both whole-block copies touch 64 bytes at offsets 0,128 or 256,384.
        // Only advance the private subresource layout after successful upload.
        unsafe {
            h.pool = r.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(a.family),
                None,
            )?;
            let commands = r.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(h.pool)
                    .command_buffer_count(2),
            )?;
            let &[first, second] = commands.as_slice() else {
                return Err(Error::Invalid);
            };
            let barrier = vk::ImageMemoryBarrier::default()
                .image(h.image)
                .subresource_range(range)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            let dst = L::TRANSFER_DST_OPTIMAL;
            let src = L::TRANSFER_SRC_OPTIMAL;
            for cmd in [first, second] {
                r.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                if cmd == first {
                    r.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, h.pipeline);
                    r.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        h.layout,
                        0,
                        &[set],
                        &[],
                    );
                    r.cmd_dispatch(cmd, 8, 1, 1);
                    let storage = vk::MemoryBarrier::default().src_access_mask(A::SHADER_WRITE);
                    r.cmd_pipeline_barrier(
                        cmd,
                        S::COMPUTE_SHADER,
                        S::COMPUTE_SHADER,
                        Default::default(),
                        &[storage.dst_access_mask(A::SHADER_READ | A::SHADER_WRITE)],
                        &[],
                        &[],
                    );
                    r.cmd_dispatch(cmd, 8, 1, 1);
                    r.cmd_pipeline_barrier(
                        cmd,
                        S::COMPUTE_SHADER,
                        S::TRANSFER,
                        Default::default(),
                        &[storage.dst_access_mask(A::TRANSFER_READ)],
                        &[],
                        &[barrier.new_layout(dst).dst_access_mask(A::TRANSFER_WRITE)],
                    );
                    r.cmd_copy_buffer_to_image(cmd, b, h.image, dst, &[region]);
                } else {
                    r.cmd_pipeline_barrier(
                        cmd,
                        S::TRANSFER,
                        S::TRANSFER,
                        Default::default(),
                        &[],
                        &[],
                        &[barrier
                            .old_layout(dst)
                            .new_layout(src)
                            .src_access_mask(A::TRANSFER_WRITE)
                            .dst_access_mask(A::TRANSFER_READ)],
                    );
                    r.cmd_copy_image_to_buffer(cmd, h.image, src, b, &[region.buffer_offset(256)]);
                }
                r.cmd_pipeline_barrier(
                    cmd,
                    S::ALL_COMMANDS,
                    S::HOST,
                    Default::default(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(A::MEMORY_WRITE)
                        .dst_access_mask(A::HOST_READ)],
                    &[],
                    &[],
                );
                r.end_command_buffer(cmd)?;
                r.queue_submit(
                    queue,
                    &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                    vk::Fence::null(),
                )?;
                self.pending = true;
                #[cfg(test)]
                let injected = super::fault(if cmd == first {
                    super::Fault::FirstWait
                } else {
                    super::Fault::SecondWait
                })
                .is_err();
                #[cfg(not(test))]
                let injected = false;
                let status = if injected {
                    Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY)
                } else {
                    core.drain(&mut locked)
                };
                self.pending = !super::retired(status);
                status.map_err(|e| {
                    if e == vk::Result::TIMEOUT {
                        core.gave_up(e)
                    } else if self.pending {
                        Error::QueueWait(e.as_raw())
                    } else {
                        Error::Lost
                    }
                })?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::{FAILURE, Fault, retired};
    #[test]
    fn drain_requires_positive_evidence() {
        assert!(retired(Ok(())));
        assert!(retired(Err(vk::Result::ERROR_DEVICE_LOST)));
        for e in [
            vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            vk::Result::ERROR_UNKNOWN,
        ] {
            assert!(!retired(Err(e)));
        }
    }

    #[test]
    #[ignore = "requires Vulkan 1.2 with timelines"]
    fn failed_wait_retains_the_whole_submission() -> Result<(), Error> {
        let a = crate::Loader::load()?
            .try_adapters()?
            .into_iter()
            .next()
            .ok_or(Error::Unavailable)?;
        let kernel = IntegerKernel::check(CODE, REFLECTION, 0)?;
        for site in [Fault::FirstWait, Fault::SecondWait] {
            let mut d = a.open()?;
            for tile in [Tile::Bc1, Tile::Astc] {
                assert!(matches!(
                    d.integer_tile(&kernel, &[0; 256], tile),
                    Err(Error::UnsupportedTile)
                ));
            }
            FAILURE.set(Some(site));
            assert!(matches!(
                d.integer_tile(&kernel, &[0; 256], Tile::Rgba),
                Err(Error::QueueWait(code)) if code == vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw()
            ));
            assert!(d.is_lost());
            assert!(d.pending_probe.is_some());
            assert_eq!(d.buffers.len(), 1);
            assert!(d.buffers.values().all(|b| b.dead));
            assert!(matches!(d.poll(None), Err(Error::Lost)));
            assert!(matches!(d.allocate(16), Err(Error::Lost)));
            if site == Fault::SecondWait {
                FAILURE.set(Some(Fault::DeviceDrain));
            }
            drop(d);
            assert!(FAILURE.get().is_none());
        }
        Ok(())
    }
}
