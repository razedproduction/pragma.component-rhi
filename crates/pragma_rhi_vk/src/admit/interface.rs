//! The host interface of each entry point, read from the module that is emitted.
//!
//! naga's validator has already refused two entry points with one stage and name, two resources
//! of one entry point at one binding, and two values at one location.

use std::ffi::CString;

use naga::{AddressSpace, BuiltIn, Handle, ImageClass, Module, ScalarKind, Type, TypeInner};

use super::{Entry, Rejection, refuse};
use crate::registry::{Access, ModuleStage, Scalar, Slot};
use crate::{SampleKind, TexelFormat, ViewKind};

/// Vulkan guarantees 64 components between the stages, the position included.
const MAX_VARYING: u32 = 15;

pub(super) fn reflect(
    module: &Module,
    info: &naga::valid::ModuleInfo,
) -> Result<Vec<Entry>, Rejection> {
    let mut entries: Vec<Entry> = Vec::new();
    for (index, entry) in module.entry_points.iter().enumerate() {
        let stage = match entry.stage {
            naga::ShaderStage::Vertex => ModuleStage::Vertex,
            naga::ShaderStage::Fragment => ModuleStage::Fragment,
            naga::ShaderStage::Compute => ModuleStage::Compute,
            _ => return refuse("stage", format!("the {:?} stage", entry.stage)),
        };
        let Ok(name) = CString::new(entry.name.as_str()) else {
            return refuse("entry-point-name", "a name with a zero byte");
        };
        let uses = info.get_entry_point(index);
        let mut slots = Vec::new();
        let mut shared = 0u32;
        for (handle, var) in module.global_variables.iter() {
            if uses[handle].is_empty() {
                continue;
            }
            let inner = inner(module, var.ty)?;
            // A runtime array counts as one element: with less bound, its length would be
            // zero and there would be no element to clamp an index to.
            let size = inner.try_size(module.to_ctx()).unwrap_or(u32::MAX);
            if var.space == AddressSpace::WorkGroup {
                if stage != ModuleStage::Compute {
                    return refuse(
                        "graphics-workgroup",
                        "a vertex or fragment stage with workgroup memory",
                    );
                }
                shared = shared.saturating_add(size.checked_next_multiple_of(16).unwrap_or(size));
                continue;
            }
            let Some(binding) = &var.binding else {
                continue;
            };
            let access = access(var.space, inner)?;
            let writes = matches!(access, Access::ReadWrite | Access::StorageTexture { .. });
            if writes && stage != ModuleStage::Compute {
                return refuse(
                    "graphics-storage",
                    "a vertex or fragment stage with a writable buffer or a storage texture",
                );
            }
            slots.push(Slot {
                set: binding.group,
                binding: binding.binding,
                access,
                min_size: match access {
                    Access::Uniform | Access::ReadOnly | Access::ReadWrite => u64::from(size),
                    _ => 0,
                },
            });
        }
        slots.sort_unstable_by_key(|s| (s.set, s.binding));
        let at = |handle| {
            module
                .global_variables
                .try_get(handle)
                .ok()
                .and_then(|var| var.binding.as_ref())
                .map(|b| (b.group, b.binding))
        };
        let mut samplings: Vec<_> = uses
            .sampling_set
            .iter()
            .filter_map(|key| Some((at(key.image)?, at(key.sampler)?)))
            .collect();
        samplings.sort_unstable();
        let mut inputs = Vec::new();
        for argument in &entry.function.arguments {
            collect(module, argument.binding.as_ref(), argument.ty, &mut inputs)?;
        }
        let mut outputs = Vec::new();
        if let Some(result) = &entry.function.result {
            collect(module, result.binding.as_ref(), result.ty, &mut outputs)?;
        }
        inputs.sort_unstable_by_key(|io| io.0);
        outputs.sort_unstable_by_key(|io| io.0);
        let varyings = match stage {
            ModuleStage::Vertex => &outputs,
            _ => &inputs,
        };
        if varyings.iter().any(|io| io.0 >= MAX_VARYING) {
            return refuse(
                "varying-location",
                format!("a value between stages at location {MAX_VARYING} or above"),
            );
        }
        entries.push(Entry {
            // Filled when the entry point is written.
            words: Vec::new(),
            draw_parameters: false,
            robust_images: false,
            robust_buffers: false,
            cube_arrays: false,
            name,
            stage,
            workgroup: if stage == ModuleStage::Compute {
                entry.workgroup_size
            } else {
                [0; 3]
            },
            slots,
            samplings,
            input_widths: inputs.iter().map(|io| io.2).collect(),
            output_widths: outputs.iter().map(|io| io.2).collect(),
            inputs: inputs.iter().map(|io| (io.0, io.1)).collect(),
            outputs: outputs.iter().map(|io| (io.0, io.1)).collect(),
            shared,
        });
    }
    Ok(entries)
}

fn inner(module: &Module, ty: Handle<Type>) -> Result<&TypeInner, Rejection> {
    match module.types.get_handle(ty) {
        Ok(ty) => Ok(&ty.inner),
        Err(_) => refuse("validation", "a type out of range"),
    }
}

fn access(space: AddressSpace, ty: &TypeInner) -> Result<Access, Rejection> {
    use naga::ImageDimension as D;
    Ok(match (space, ty) {
        (AddressSpace::Uniform, _) => Access::Uniform,
        (AddressSpace::Storage { access }, _) => {
            if access.contains(naga::StorageAccess::STORE) {
                Access::ReadWrite
            } else {
                Access::ReadOnly
            }
        }
        (AddressSpace::Handle, TypeInner::Sampler { comparison: false }) => Access::Sampler,
        (AddressSpace::Handle, TypeInner::Sampler { comparison: true }) => {
            Access::ComparisonSampler
        }
        (
            AddressSpace::Handle,
            TypeInner::Image {
                dim,
                arrayed,
                class,
            },
        ) => {
            let multisampled = matches!(
                class,
                ImageClass::Sampled { multi: true, .. } | ImageClass::Depth { multi: true }
            );
            let view = match (dim, arrayed) {
                (D::D2, false) if multisampled => ViewKind::D2Multisampled,
                _ if multisampled => {
                    return refuse(
                        "multisampled-texture",
                        "a multisampled texture that is not one 2D texture",
                    );
                }
                (D::D2, false) => ViewKind::D2,
                (D::D2, true) => ViewKind::D2Array,
                (D::D3, false) => ViewKind::D3,
                (D::Cube, false) => ViewKind::Cube,
                (D::Cube, true) => ViewKind::CubeArray,
                _ => return refuse("texture-dimension", format!("{dim:?}, arrayed: {arrayed}")),
            };
            let sample = match class {
                ImageClass::Storage { format, .. } => {
                    return Ok(Access::StorageTexture {
                        view,
                        format: storage_format(*format)?,
                    });
                }
                ImageClass::Depth { .. } => SampleKind::Depth,
                ImageClass::Sampled {
                    kind: ScalarKind::Uint,
                    ..
                } => SampleKind::Uint,
                ImageClass::Sampled {
                    kind: ScalarKind::Sint,
                    ..
                } => SampleKind::Sint,
                _ => SampleKind::Float,
            };
            Access::Texture { view, sample }
        }
        _ => return refuse("binding", "a resource of an unsupported kind"),
    })
}

/// The formats every Vulkan 1.2 device takes in a shader without an extra feature.
fn storage_format(format: naga::StorageFormat) -> Result<TexelFormat, Rejection> {
    use naga::StorageFormat as F;
    Ok(match format {
        F::Rgba8Unorm => TexelFormat::Rgba8Unorm,
        F::Rgba16Float => TexelFormat::Rgba16Float,
        F::R32Float => TexelFormat::R32Float,
        F::Rgba32Float => TexelFormat::Rgba32Float,
        F::R32Uint => TexelFormat::R32Uint,
        F::R32Sint => TexelFormat::R32Sint,
        _ => return refuse("storage-texture-format", format!("{format:?}")),
    })
}

type Io = (u32, Scalar, u8);

fn collect(
    module: &Module,
    binding: Option<&naga::Binding>,
    ty: Handle<Type>,
    out: &mut Vec<Io>,
) -> Result<(), Rejection> {
    let inner = inner(module, ty)?;
    match binding {
        Some(naga::Binding::Location { location, .. }) => {
            let (scalar, width) = match inner {
                TypeInner::Scalar(scalar) => (scalar.kind, 1),
                TypeInner::Vector { size, scalar } => (scalar.kind, *size as u8),
                _ => return refuse("stage-io", "a location that is no scalar or vector"),
            };
            let scalar = match scalar {
                ScalarKind::Float => Scalar::Float,
                ScalarKind::Sint => Scalar::Sint,
                ScalarKind::Uint => Scalar::Uint,
                _ => return refuse("stage-io", "a location that is not numeric"),
            };
            out.push((*location, scalar, width));
        }
        Some(naga::Binding::BuiltIn(builtin)) => match builtin {
            BuiltIn::Position { .. }
            | BuiltIn::VertexIndex
            | BuiltIn::InstanceIndex
            | BuiltIn::BaseVertex
            | BuiltIn::BaseInstance
            | BuiltIn::FrontFacing
            | BuiltIn::FragDepth
            | BuiltIn::GlobalInvocationId
            | BuiltIn::LocalInvocationId
            | BuiltIn::LocalInvocationIndex
            | BuiltIn::WorkGroupId
            | BuiltIn::NumWorkGroups => {}
            other => return refuse("builtin", format!("{other:?}")),
        },
        None => {
            if let TypeInner::Struct { members, .. } = inner {
                for member in members {
                    collect(module, member.binding.as_ref(), member.ty, out)?;
                }
            }
        }
    }
    Ok(())
}
