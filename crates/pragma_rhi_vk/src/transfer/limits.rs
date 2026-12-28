//! What a device of this leaf accepts (DECISIONS.md #66): the Vulkan limits, combined where
//! Vulkan counts differently from the facade, within the leaf's own fixed bounds.
use super::dispatch::{INDIRECT_LIMIT, MAX_BINDINGS, MAX_SETS};
use super::render::{MAX_ATTRIBUTES, MAX_COLOR, MAX_SLOTS, MAX_STRIDE};
use ash::vk;

/// The largest values the leaf accepts of what the facade's limits of the same names bound.
/// ```no_run
/// # fn run() -> Result<(), pragma_rhi_vk::Error> {
/// for adapter in pragma_rhi_vk::Loader::load()?.try_adapters()? {
///     println!("{}: {:?}", adapter.name(), adapter.limits());
/// }
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
#[allow(missing_docs)] // Each field is documented by the facade's `Limits`.
pub struct DeviceLimits {
    pub max_texture_dimension_1d: u32,
    pub max_texture_dimension_2d: u32,
    pub max_texture_dimension_3d: u32,
    pub max_texture_array_layers: u32,
    pub max_buffer_size: u64,
    pub max_bind_groups: u32,
    pub max_bind_groups_plus_vertex_buffers: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_dynamic_uniform_buffers_per_pipeline_layout: u32,
    pub max_dynamic_storage_buffers_per_pipeline_layout: u32,
    pub max_sampled_textures_per_shader_stage: u32,
    pub max_samplers_per_shader_stage: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_storage_textures_per_shader_stage: u32,
    pub max_uniform_buffers_per_shader_stage: u32,
    pub max_uniform_buffer_binding_size: u64,
    pub max_storage_buffer_binding_size: u64,
    pub min_uniform_buffer_offset_alignment: u32,
    pub min_storage_buffer_offset_alignment: u32,
    pub max_vertex_buffers: u32,
    pub max_vertex_attributes: u32,
    pub max_vertex_buffer_array_stride: u32,
    pub max_color_attachments: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_workgroup_size_z: u32,
    pub max_compute_workgroups_per_dimension: u32,
}

/// Stages one pipeline layout serves: vertex, fragment and compute. `ComputeLimits::check`
/// adds the bindings of all three against the `maxDescriptorSet*` totals.
const STAGES: u32 = 3;
/// The largest side of a compute workgroup naga validates.
const MAX_WORKGROUP_SIDE: u32 = 16_384;
/// Memory requirements round a buffer's size up, so the largest is this much smaller than the
/// largest allocation.
const ALLOCATION_ROOM: u64 = 64 << 10;

/// The largest buffer where the driver makes allocations of `max_allocation` bytes. A slice
/// over a mapped one fits the address space.
pub(super) fn max_buffer_size(max_allocation: u64) -> u64 {
    max_allocation
        .saturating_sub(ALLOCATION_ROOM)
        .min(isize::MAX as u64)
        & !3
}

impl DeviceLimits {
    /// `max_allocation` and `max_set` are `maxMemoryAllocationSize` and
    /// `maxPerSetDescriptors`. Vulkan 1.2 guarantees less than the facade's defaults for some
    /// of these; the result says so instead of rounding up.
    pub(super) fn from_vk(l: &vk::PhysicalDeviceLimits, max_allocation: u64, max_set: u32) -> Self {
        let [viewport_width, viewport_height] = l.max_viewport_dimensions;
        let [low, high] = l.viewport_bounds_range;
        // The facade lets a viewport reach from -2 to 2 times the 2D limit, minus one. A cast
        // from a float saturates.
        let viewport = viewport_width
            .min(viewport_height)
            .min((-low / 2.0) as u32)
            .min(((high + 1.0) / 2.0) as u32);
        // A square texture of six layers is created cube compatible, and a pass covers its
        // whole attachments.
        let side = l
            .max_image_dimension2_d
            .min(l.max_image_dimension_cube)
            .min(l.max_framebuffer_width)
            .min(l.max_framebuffer_height)
            .min(viewport);

        let max_buffer_size = max_buffer_size(max_allocation);

        let color = l
            .max_color_attachments
            .min(l.max_fragment_output_attachments)
            .min(l.max_fragment_combined_output_resources)
            .min(count(MAX_COLOR));
        // No pipeline layout of this leaf has more bindings than this.
        let layout = count(MAX_SETS.saturating_mul(MAX_BINDINGS));
        // The facade has no limit over a whole layout, so each stage gets a third of it.
        let stage = |per_stage: u32, per_layout: u32| {
            per_stage
                .min(per_layout.checked_div(STAGES).unwrap_or(0))
                .min(layout)
        };
        let mut uniform = stage(
            l.max_per_stage_descriptor_uniform_buffers,
            l.max_descriptor_set_uniform_buffers,
        );
        let mut storage = stage(
            l.max_per_stage_descriptor_storage_buffers,
            l.max_descriptor_set_storage_buffers,
        );
        let mut sampled = stage(
            l.max_per_stage_descriptor_sampled_images,
            l.max_descriptor_set_sampled_images,
        );
        let mut images = stage(
            l.max_per_stage_descriptor_storage_images,
            l.max_descriptor_set_storage_images,
        );
        // Samplers are no resources of a stage; the fragment stage's color attachments are.
        share(
            [&mut uniform, &mut storage, &mut sampled, &mut images],
            l.max_per_stage_resources.saturating_sub(color),
        );

        let invocations = l.max_compute_work_group_invocations;
        let [x, y, z] = l
            .max_compute_work_group_size
            .map(|side| side.min(invocations).min(MAX_WORKGROUP_SIDE));
        let [nx, ny, nz] = l.max_compute_work_group_count;
        let range = |bytes: u32| (u64::from(bytes) & !3).min(max_buffer_size);

        Self {
            max_texture_dimension_1d: l.max_image_dimension1_d,
            max_texture_dimension_2d: side,
            max_texture_dimension_3d: l.max_image_dimension3_d,
            max_texture_array_layers: l.max_image_array_layers,
            max_buffer_size,
            max_bind_groups: l.max_bound_descriptor_sets.min(count(MAX_SETS)),
            // Vulkan does not add them up; the leaf's arrays hold this many of both.
            max_bind_groups_plus_vertex_buffers: count(MAX_SETS.saturating_add(MAX_SLOTS)),
            max_bindings_per_bind_group: max_set.min(count(MAX_BINDINGS)),
            max_dynamic_uniform_buffers_per_pipeline_layout: l
                .max_descriptor_set_uniform_buffers_dynamic
                .min(l.max_descriptor_set_uniform_buffers)
                .min(layout),
            max_dynamic_storage_buffers_per_pipeline_layout: l
                .max_descriptor_set_storage_buffers_dynamic
                .min(l.max_descriptor_set_storage_buffers)
                .min(layout),
            max_sampled_textures_per_shader_stage: sampled,
            max_samplers_per_shader_stage: stage(
                l.max_per_stage_descriptor_samplers,
                l.max_descriptor_set_samplers,
            ),
            max_storage_buffers_per_shader_stage: storage,
            max_storage_textures_per_shader_stage: images,
            max_uniform_buffers_per_shader_stage: uniform,
            max_uniform_buffer_binding_size: range(l.max_uniform_buffer_range),
            max_storage_buffer_binding_size: range(l.max_storage_buffer_range),
            min_uniform_buffer_offset_alignment: alignment(l.min_uniform_buffer_offset_alignment),
            min_storage_buffer_offset_alignment: alignment(l.min_storage_buffer_offset_alignment),
            max_vertex_buffers: l.max_vertex_input_bindings.min(count(MAX_SLOTS)),
            max_vertex_attributes: l.max_vertex_input_attributes.min(count(MAX_ATTRIBUTES)),
            // The last byte of the stride must be a valid attribute offset: attributes end
            // inside it, so theirs are smaller.
            max_vertex_buffer_array_stride: l
                .max_vertex_input_binding_stride
                .min(l.max_vertex_input_attribute_offset.saturating_add(1))
                .min(MAX_STRIDE)
                & !3,
            max_color_attachments: color,
            max_compute_invocations_per_workgroup: invocations
                .min(x.saturating_mul(y).saturating_mul(z)),
            max_compute_workgroup_size_x: x,
            max_compute_workgroup_size_y: y,
            max_compute_workgroup_size_z: z,
            // Indirect counts above it dispatch nothing, whatever the device takes.
            max_compute_workgroups_per_dimension: nx.min(ny).min(nz).min(INDIRECT_LIMIT),
        }
    }
}

fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// Offsets are whole words. Vulkan promises powers of two up to 256.
fn alignment(bytes: u64) -> u32 {
    u32::try_from(bytes)
        .ok()
        .and_then(u32::checked_next_power_of_two)
        .unwrap_or(1 << 31)
        .max(4)
}

/// Lowers the largest of `parts` until they add up to at most `total`.
fn share<const N: usize>(mut parts: [&mut u32; N], total: u32) {
    parts.sort();
    let mut left = total;
    for (waiting, part) in (1..=count(N)).rev().zip(parts) {
        *part = (*part).min(left.checked_div(waiting).unwrap_or(0));
        left = left.saturating_sub(*part);
    }
}

#[cfg(test)]
mod tests {
    use super::super::dispatch::{BindingKind, ComputeLimits, LayoutBinding, Stages};
    use super::super::texture::{SampleKind, TexelFormat, ViewKind};
    use super::*;
    use crate::BufferKind;

    /// The minimums Vulkan 1.2 requires, with one graphics and compute queue.
    fn weak() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_image_dimension1_d: 4096,
            max_image_dimension2_d: 4096,
            max_image_dimension3_d: 256,
            max_image_dimension_cube: 4096,
            max_image_array_layers: 256,
            max_uniform_buffer_range: 16384,
            max_storage_buffer_range: 1 << 27,
            max_bound_descriptor_sets: 4,
            max_per_stage_descriptor_samplers: 16,
            max_per_stage_descriptor_uniform_buffers: 12,
            max_per_stage_descriptor_storage_buffers: 4,
            max_per_stage_descriptor_sampled_images: 16,
            max_per_stage_descriptor_storage_images: 4,
            max_per_stage_resources: 128,
            max_descriptor_set_samplers: 48,
            max_descriptor_set_uniform_buffers: 36,
            max_descriptor_set_uniform_buffers_dynamic: 8,
            max_descriptor_set_storage_buffers: 12,
            max_descriptor_set_storage_buffers_dynamic: 4,
            max_descriptor_set_sampled_images: 48,
            max_descriptor_set_storage_images: 12,
            max_vertex_input_attributes: 16,
            max_vertex_input_bindings: 16,
            max_vertex_input_attribute_offset: 2047,
            max_vertex_input_binding_stride: 2048,
            max_fragment_output_attachments: 4,
            max_fragment_combined_output_resources: 4,
            max_compute_work_group_count: [65535; 3],
            max_compute_work_group_invocations: 128,
            max_compute_work_group_size: [128, 128, 64],
            max_viewport_dimensions: [4096; 2],
            viewport_bounds_range: [-8192.0, 8191.0],
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 256,
            max_framebuffer_width: 4096,
            max_framebuffer_height: 4096,
            max_color_attachments: 4,
            ..Default::default()
        }
    }

    /// A desktop GPU: invented, with the shape such devices report.
    fn desktop() -> vk::PhysicalDeviceLimits {
        vk::PhysicalDeviceLimits {
            max_image_dimension1_d: 16384,
            max_image_dimension2_d: 16384,
            max_image_dimension3_d: 2048,
            max_image_dimension_cube: 16384,
            max_image_array_layers: 2048,
            max_uniform_buffer_range: 65536,
            max_storage_buffer_range: u32::MAX,
            max_bound_descriptor_sets: 32,
            max_per_stage_descriptor_samplers: 4000,
            max_per_stage_descriptor_uniform_buffers: 15,
            max_per_stage_descriptor_storage_buffers: 64,
            max_per_stage_descriptor_sampled_images: 200,
            max_per_stage_descriptor_storage_images: 16,
            max_per_stage_resources: 200,
            max_descriptor_set_samplers: 4000,
            max_descriptor_set_uniform_buffers: 90,
            max_descriptor_set_uniform_buffers_dynamic: 15,
            max_descriptor_set_storage_buffers: 384,
            max_descriptor_set_storage_buffers_dynamic: 16,
            max_descriptor_set_sampled_images: 1200,
            max_descriptor_set_storage_images: 96,
            max_vertex_input_attributes: 32,
            max_vertex_input_bindings: 32,
            max_vertex_input_attribute_offset: 2047,
            max_vertex_input_binding_stride: 2048,
            max_fragment_output_attachments: 8,
            max_fragment_combined_output_resources: 16,
            max_compute_work_group_count: [65535; 3],
            max_compute_work_group_invocations: 1536,
            max_compute_work_group_size: [1536, 1024, 64],
            max_viewport_dimensions: [16384; 2],
            viewport_bounds_range: [-32768.0, 32767.0],
            min_uniform_buffer_offset_alignment: 256,
            min_storage_buffer_offset_alignment: 32,
            max_framebuffer_width: 16384,
            max_framebuffer_height: 16384,
            max_color_attachments: 8,
            ..Default::default()
        }
    }

    /// A driver that answers "no limit" wherever it can.
    fn unlimited() -> vk::PhysicalDeviceLimits {
        const M: u32 = u32::MAX;
        vk::PhysicalDeviceLimits {
            max_image_dimension1_d: M,
            max_image_dimension2_d: M,
            max_image_dimension3_d: M,
            max_image_dimension_cube: M,
            max_image_array_layers: M,
            max_uniform_buffer_range: M,
            max_storage_buffer_range: M,
            max_bound_descriptor_sets: M,
            max_per_stage_descriptor_samplers: M,
            max_per_stage_descriptor_uniform_buffers: M,
            max_per_stage_descriptor_storage_buffers: M,
            max_per_stage_descriptor_sampled_images: M,
            max_per_stage_descriptor_storage_images: M,
            max_per_stage_resources: M,
            max_descriptor_set_samplers: M,
            max_descriptor_set_uniform_buffers: M,
            max_descriptor_set_uniform_buffers_dynamic: M,
            max_descriptor_set_storage_buffers: M,
            max_descriptor_set_storage_buffers_dynamic: M,
            max_descriptor_set_sampled_images: M,
            max_descriptor_set_storage_images: M,
            max_vertex_input_attributes: M,
            max_vertex_input_bindings: M,
            max_vertex_input_attribute_offset: M,
            max_vertex_input_binding_stride: M,
            max_fragment_output_attachments: M,
            max_fragment_combined_output_resources: M,
            max_compute_work_group_count: [M; 3],
            max_compute_work_group_invocations: M,
            max_compute_work_group_size: [M; 3],
            max_viewport_dimensions: [M; 2],
            viewport_bounds_range: [-65536.0, 65535.0],
            min_uniform_buffer_offset_alignment: 1,
            min_storage_buffer_offset_alignment: 1,
            max_framebuffer_width: M,
            max_framebuffer_height: M,
            max_color_attachments: M,
            ..Default::default()
        }
    }

    #[test]
    fn the_vulkan_minimums_are_reported_as_they_are() {
        assert_eq!(
            DeviceLimits::from_vk(&weak(), 1 << 30, 1024),
            DeviceLimits {
                max_texture_dimension_1d: 4096,
                max_texture_dimension_2d: 4096,
                max_texture_dimension_3d: 256,
                max_texture_array_layers: 256,
                max_buffer_size: (1 << 30) - ALLOCATION_ROOM,
                max_bind_groups: 4,
                max_bind_groups_plus_vertex_buffers: 24,
                max_bindings_per_bind_group: 1000,
                max_dynamic_uniform_buffers_per_pipeline_layout: 8,
                max_dynamic_storage_buffers_per_pipeline_layout: 4,
                max_sampled_textures_per_shader_stage: 16,
                max_samplers_per_shader_stage: 16,
                max_storage_buffers_per_shader_stage: 4,
                max_storage_textures_per_shader_stage: 4,
                max_uniform_buffers_per_shader_stage: 12,
                max_uniform_buffer_binding_size: 16384,
                max_storage_buffer_binding_size: 1 << 27,
                min_uniform_buffer_offset_alignment: 256,
                min_storage_buffer_offset_alignment: 256,
                max_vertex_buffers: 16,
                max_vertex_attributes: 16,
                max_vertex_buffer_array_stride: 2048,
                max_color_attachments: 4,
                max_compute_invocations_per_workgroup: 128,
                max_compute_workgroup_size_x: 128,
                max_compute_workgroup_size_y: 128,
                max_compute_workgroup_size_z: 64,
                max_compute_workgroups_per_dimension: 65535,
            }
        );
    }

    #[test]
    fn a_desktop_offers_more_than_the_defaults() {
        assert_eq!(
            DeviceLimits::from_vk(&desktop(), 4 << 30, u32::MAX),
            DeviceLimits {
                max_texture_dimension_1d: 16384,
                max_texture_dimension_2d: 16384,
                max_texture_dimension_3d: 2048,
                max_texture_array_layers: 2048,
                max_buffer_size: (4 << 30) - ALLOCATION_ROOM,
                max_bind_groups: 8,
                max_bind_groups_plus_vertex_buffers: 24,
                max_bindings_per_bind_group: 1000,
                max_dynamic_uniform_buffers_per_pipeline_layout: 15,
                max_dynamic_storage_buffers_per_pipeline_layout: 16,
                // 200 resources less 8 attachments, 15, 16 and 64 buffers and images.
                max_sampled_textures_per_shader_stage: 97,
                max_samplers_per_shader_stage: 1333,
                max_storage_buffers_per_shader_stage: 64,
                max_storage_textures_per_shader_stage: 16,
                max_uniform_buffers_per_shader_stage: 15,
                max_uniform_buffer_binding_size: 65536,
                max_storage_buffer_binding_size: (4 << 30) - ALLOCATION_ROOM,
                min_uniform_buffer_offset_alignment: 256,
                min_storage_buffer_offset_alignment: 32,
                max_vertex_buffers: 16,
                max_vertex_attributes: 32,
                max_vertex_buffer_array_stride: 2048,
                max_color_attachments: 8,
                max_compute_invocations_per_workgroup: 1536,
                max_compute_workgroup_size_x: 1536,
                max_compute_workgroup_size_y: 1024,
                max_compute_workgroup_size_z: 64,
                max_compute_workgroups_per_dimension: 65535,
            }
        );
    }

    #[test]
    fn unlimited_values_stay_within_the_leaf() {
        assert_eq!(
            DeviceLimits::from_vk(&unlimited(), u64::MAX, u32::MAX),
            DeviceLimits {
                // Images are bounded by the device alone.
                max_texture_dimension_1d: u32::MAX,
                max_texture_dimension_2d: 32768,
                max_texture_dimension_3d: u32::MAX,
                max_texture_array_layers: u32::MAX,
                max_buffer_size: isize::MAX as u64 & !3,
                max_bind_groups: 8,
                max_bind_groups_plus_vertex_buffers: 24,
                max_bindings_per_bind_group: 1000,
                max_dynamic_uniform_buffers_per_pipeline_layout: 8000,
                max_dynamic_storage_buffers_per_pipeline_layout: 8000,
                max_sampled_textures_per_shader_stage: 8000,
                max_samplers_per_shader_stage: 8000,
                max_storage_buffers_per_shader_stage: 8000,
                max_storage_textures_per_shader_stage: 8000,
                max_uniform_buffers_per_shader_stage: 8000,
                max_uniform_buffer_binding_size: u64::from(u32::MAX) & !3,
                max_storage_buffer_binding_size: u64::from(u32::MAX) & !3,
                min_uniform_buffer_offset_alignment: 4,
                min_storage_buffer_offset_alignment: 4,
                max_vertex_buffers: 16,
                max_vertex_attributes: 32,
                max_vertex_buffer_array_stride: 2048,
                max_color_attachments: 8,
                max_compute_invocations_per_workgroup: u32::MAX,
                max_compute_workgroup_size_x: 16384,
                max_compute_workgroup_size_y: 16384,
                max_compute_workgroup_size_z: 16384,
                max_compute_workgroups_per_dimension: 65535,
            }
        );
    }

    /// The leaf's own check takes the fullest layout the facade lets through: every class at
    /// its limit in every stage, no binding shared between stages.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
    fn the_leaf_takes_every_layout_within_the_limits() {
        let mut tight = desktop();
        tight.max_descriptor_set_storage_buffers = 64;
        tight.max_per_stage_resources = 40;
        for raw in [weak(), desktop(), tight, unlimited()] {
            let l = DeviceLimits::from_vk(&raw, 1 << 30, 1024);
            let classes = [
                (
                    BindingKind::Buffer(BufferKind::Uniform),
                    l.max_uniform_buffers_per_shader_stage,
                    l.max_dynamic_uniform_buffers_per_pipeline_layout,
                ),
                (
                    BindingKind::Buffer(BufferKind::Storage),
                    l.max_storage_buffers_per_shader_stage,
                    l.max_dynamic_storage_buffers_per_pipeline_layout,
                ),
                (
                    BindingKind::Texture {
                        view: ViewKind::D2,
                        sample: SampleKind::Float,
                    },
                    l.max_sampled_textures_per_shader_stage,
                    0,
                ),
                (
                    BindingKind::Sampler {
                        comparison: false,
                        filtering: true,
                    },
                    l.max_samplers_per_shader_stage,
                    0,
                ),
                (
                    BindingKind::StorageTexture {
                        view: ViewKind::D2,
                        format: TexelFormat::Rgba8Unorm,
                    },
                    l.max_storage_textures_per_shader_stage,
                    0,
                ),
            ];
            let stages = [
                Stages::new(true, false, false),
                Stages::new(false, true, false),
                Stages::new(false, false, true),
            ];
            let mut all = Vec::new();
            for (kind, most, dynamic) in classes {
                assert!(most > 0);
                let mut dynamic = dynamic;
                for stage in stages {
                    for _ in 0..most {
                        let number = all.len() as u32;
                        let mut binding = LayoutBinding::resource(number, kind, stage);
                        binding.dynamic = dynamic > 0;
                        dynamic = dynamic.saturating_sub(1);
                        all.push(binding);
                    }
                }
            }
            ComputeLimits::from_vk(&raw).check(&[&all]).unwrap();
            // The fragment stage's attachments count as resources too, in Vulkan alone.
            let resources = l.max_uniform_buffers_per_shader_stage
                + l.max_storage_buffers_per_shader_stage
                + l.max_sampled_textures_per_shader_stage
                + l.max_storage_textures_per_shader_stage
                + l.max_color_attachments;
            assert!(resources <= raw.max_per_stage_resources);
        }
    }

    #[test]
    fn each_joint_limit_lowers_what_it_bounds() {
        let with = |change: fn(&mut vk::PhysicalDeviceLimits)| {
            let mut raw = desktop();
            change(&mut raw);
            DeviceLimits::from_vk(&raw, 1 << 30, 1024)
        };
        for change in [
            (|l| l.max_image_dimension2_d = 1000) as fn(&mut vk::PhysicalDeviceLimits),
            |l| l.max_image_dimension_cube = 1000,
            |l| l.max_framebuffer_width = 1000,
            |l| l.max_framebuffer_height = 1000,
            |l| l.max_viewport_dimensions = [1000, 4096],
            |l| l.max_viewport_dimensions = [4096, 1000],
            |l| l.viewport_bounds_range = [-2000.0, 32767.0],
            |l| l.viewport_bounds_range = [-32768.0, 1999.0],
        ] {
            assert_eq!(with(change).max_texture_dimension_2d, 1000);
        }
        for change in [
            (|l| l.max_color_attachments = 3) as fn(&mut vk::PhysicalDeviceLimits),
            |l| l.max_fragment_output_attachments = 3,
            |l| l.max_fragment_combined_output_resources = 3,
        ] {
            assert_eq!(with(change).max_color_attachments, 3);
        }
        assert_eq!(
            with(|l| l.max_vertex_input_attribute_offset = 1022).max_vertex_buffer_array_stride,
            1020
        );
        for at in 0..3 {
            let mut raw = desktop();
            raw.max_compute_work_group_count[at] = 70000;
            let l = DeviceLimits::from_vk(&raw, 1 << 30, 1024);
            assert_eq!(l.max_compute_workgroups_per_dimension, 65535);
        }
        // No side can exceed all invocations, nor the invocations the product of the sides.
        let l = with(|l| l.max_compute_work_group_size = [4096, 1024, 64]);
        assert_eq!(l.max_compute_workgroup_size_x, 1536);
        let l = with(|l| l.max_compute_work_group_size = [8, 4, 2]);
        assert_eq!(l.max_compute_invocations_per_workgroup, 64);
        let l = with(|l| l.max_uniform_buffer_range = 1023);
        assert_eq!(l.max_uniform_buffer_binding_size, 1020);
    }

    #[test]
    fn small_allocations_and_sets_bound_buffers_and_bindings() {
        let l = DeviceLimits::from_vk(&desktop(), 1 << 20, 312);
        assert_eq!(l.max_buffer_size, (1 << 20) - (64 << 10));
        assert_eq!(l.max_storage_buffer_binding_size, l.max_buffer_size);
        assert_eq!(l.max_bindings_per_bind_group, 312);
        assert_eq!(DeviceLimits::from_vk(&desktop(), 0, 0).max_buffer_size, 0);
    }

    #[test]
    fn alignments_are_powers_of_two_of_at_least_a_word() {
        for (raw, reported) in [(0, 4), (1, 4), (16, 16), (48, 64), (256, 256)] {
            assert_eq!(alignment(raw), reported);
        }
        assert_eq!(alignment(u64::MAX), 1 << 31);
    }

    #[test]
    fn a_sum_is_shared_from_the_largest_down() {
        for (wanted, total, given) in [
            ([1, 2, 3], 6, [1, 2, 3]),
            ([80, 2, 80], 12, [5, 2, 5]),
            ([u32::MAX, 0, 7], u32::MAX, [u32::MAX - 7, 0, 7]),
            ([3, 3, 3], 0, [0, 0, 0]),
        ] {
            let mut parts = wanted;
            share(parts.each_mut(), total);
            assert_eq!(parts, given);
        }
    }
}
