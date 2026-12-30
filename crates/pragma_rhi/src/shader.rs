//! Shader modules: parsed and validated by naga on every backend, then reflected.
//!
//! A module is parsed and validated here, before any backend sees it, so the null backend
//! rejects a shader by the same rules as a GPU's. The reflection kept for each entry point —
//! the resources it uses, its vertex inputs, fragment outputs and workgroup size — is what
//! pipeline creation checks against the pipeline layout and the rest of the descriptor
//! (DECISIONS.md #13).

use core::fmt;
use std::sync::Arc;

use bitflags::bitflags;

use crate::binding::StorageTextureAccess;
use crate::screen;
use crate::{DeviceFeatures, RhiError, TextureFormat, TextureViewDimension};

/// The source of a [`ShaderModule`](crate::ShaderModule).
///
/// SPIR-V is the one input: compile Slang, HLSL, GLSL or WGSL to it when the application is
/// built (DECISIONS.md #85).
///
/// ```
/// use pragma_rhi::*;
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// // `include_bytes!` keeps a compiled module in the program; SPIR-V is little-endian words.
/// let bytes = include_bytes!("../tests/shaders/docs.spv");
/// let words: Vec<u32> = bytes.as_chunks().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
/// let module = device.create_shader_module(&ShaderModuleDescriptor {
///     label: Some("triangle"),
///     source: ShaderSource::SpirV(&words),
/// })?;
/// assert_eq!(device.shader_module_info(module)?.entry_points[0].name, "vs");
/// // Everything is validated; these words are no module.
/// let result = device.create_shader_module(&ShaderModuleDescriptor {
///     label: Some("broken"),
///     source: ShaderSource::SpirV(&[0x0723_0203, 0]),
/// });
/// assert!(matches!(result, Err(RhiError::ShaderRejected { rule: "header", .. })));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ShaderSource<'a> {
    /// SPIR-V words. No driver sees them unvalidated (DECISIONS.md #64).
    SpirV(&'a [u32]),
}

impl Default for ShaderSource<'_> {
    /// No words, which is no module: creating one is refused by the rule `header`.
    fn default() -> Self {
        Self::SpirV(&[])
    }
}

/// Describes a [`ShaderModule`](crate::ShaderModule).
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// let module = device.create_shader_module(&ShaderModuleDescriptor {
///     label: Some("triangle"),
///     source: ShaderSource::SpirV(&spirv),
/// })?;
/// assert_eq!(device.shader_module_info(module)?.entry_points[0].stage, ShaderStage::Vertex);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ShaderModuleDescriptor<'a> {
    /// A debug label. No backend uses it in this version.
    pub label: Option<&'a str>,
    /// The source.
    pub source: ShaderSource<'a>,
}

bitflags! {
    /// A set of shader stages, for example the visibility of a binding.
    ///
    /// ```
    /// use pragma_rhi::{ShaderStage, ShaderStages};
    ///
    /// assert_eq!(ShaderStages::VERTEX_FRAGMENT, ShaderStages::VERTEX | ShaderStages::FRAGMENT);
    /// assert!(ShaderStages::VERTEX_FRAGMENT.contains(ShaderStage::Fragment.as_stages()));
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct ShaderStages: u8 {
        /// The vertex stage.
        const VERTEX = 1 << 0;
        /// The fragment stage.
        const FRAGMENT = 1 << 1;
        /// The compute stage.
        const COMPUTE = 1 << 2;
        /// The vertex and fragment stages.
        const VERTEX_FRAGMENT = Self::VERTEX.bits() | Self::FRAGMENT.bits();
    }
}

/// One shader stage.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// let module = device.create_shader_module(&ShaderModuleDescriptor {
///     label: None,
///     source: ShaderSource::SpirV(&spirv),
/// })?;
/// let stages: Vec<ShaderStage> = device
///     .shader_module_info(module)?
///     .entry_points
///     .iter()
///     .map(|entry| entry.stage)
///     .collect();
/// use ShaderStage::{Compute, Fragment, Vertex};
/// assert_eq!(stages, [Vertex, Vertex, Fragment, Compute]);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum ShaderStage {
    /// The vertex stage of a render pipeline.
    Vertex,
    /// The fragment stage of a render pipeline.
    Fragment,
    /// A compute pipeline.
    Compute,
}

impl ShaderStage {
    /// The stage as a one-element [`ShaderStages`] set.
    #[must_use]
    pub const fn as_stages(self) -> ShaderStages {
        match self {
            Self::Vertex => ShaderStages::VERTEX,
            Self::Fragment => ShaderStages::FRAGMENT,
            Self::Compute => ShaderStages::COMPUTE,
        }
    }
}

impl fmt::Display for ShaderStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Vertex => "vertex",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        })
    }
}

/// An entry point of a shader module.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// let module = device.create_shader_module(&ShaderModuleDescriptor {
///     label: None,
///     source: ShaderSource::SpirV(&spirv),
/// })?;
/// let info = device.shader_module_info(module)?;
/// let kernel = &info.entry_points[3];
/// assert_eq!((kernel.name.as_str(), kernel.stage), ("cs", ShaderStage::Compute));
/// assert_eq!(kernel.workgroup_size, Some([64, 1, 1]));
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct EntryPointInfo {
    /// The function name.
    pub name: String,
    /// The stage.
    pub stage: ShaderStage,
    /// The workgroup size of a compute entry point (`[0; 3]` for other stages); `None` when it
    /// depends on pipeline-overridable constants.
    pub workgroup_size: Option<[u32; 3]>,
}

/// A live shader module's properties.
///
/// ```
/// # use pragma_rhi::*;
/// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// # let mut device = adapter.request_device(&DeviceDescriptor::default())?;
/// # let spirv = include_bytes!("../tests/shaders/docs.spv").as_chunks().0;
/// # let spirv: Vec<u32> = spirv.iter().map(|word| u32::from_le_bytes(*word)).collect();
/// let module = device.create_shader_module(&ShaderModuleDescriptor {
///     label: None,
///     source: ShaderSource::SpirV(&spirv),
/// })?;
/// assert_eq!(device.shader_module_info(module)?.entry_points.len(), 4);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct ShaderModuleInfo {
    /// The entry points of the supported stages, in the order of the module.
    pub entry_points: Vec<EntryPointInfo>,
}

// ---------------------------------------------------------------------------------------------
// Reflection (internal)

/// The scalar kind of a vertex input or a fragment output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum IoKind {
    Float,
    Sint,
    Uint,
}

impl fmt::Display for IoKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Float => "f32",
            Self::Sint => "i32",
            Self::Uint => "u32",
        })
    }
}

/// The sample type a shader declares for a sampled texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ShaderSampleKind {
    Float,
    Depth,
    Sint,
    Uint,
}

/// What a shader declares at a `@group(g) @binding(b)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum ShaderBindingType {
    Uniform {
        min_size: u64,
    },
    Storage {
        read_only: bool,
        min_size: u64,
    },
    Sampler {
        comparison: bool,
    },
    Texture {
        sample: ShaderSampleKind,
        dimension: TextureViewDimension,
        multisampled: bool,
    },
    StorageTexture {
        format: Option<TextureFormat>,
        access: StorageTextureAccess,
        dimension: TextureViewDimension,
    },
    Unsupported(&'static str),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ShaderBinding {
    pub(crate) group: u32,
    pub(crate) binding: u32,
    pub(crate) ty: ShaderBindingType,
}

/// What pipeline creation needs to know about one entry point.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct EntryReflection {
    pub(crate) name: String,
    pub(crate) stage: ShaderStage,
    pub(crate) workgroup_size: Option<[u32; 3]>,
    /// The resources the entry point uses, sorted by `(group, binding)`.
    pub(crate) bindings: Vec<ShaderBinding>,
    /// The `(group, binding)` of each texture and of a sampler it is sampled with, sorted.
    pub(crate) samplings: Vec<((u32, u32), (u32, u32))>,
    /// `@location` inputs (the vertex stage's are vertex attributes), sorted by location.
    pub(crate) inputs: Vec<(u32, IoKind)>,
    /// `@location` outputs (the fragment stage's are color targets), sorted by location.
    pub(crate) outputs: Vec<(u32, IoKind)>,
}

/// A parsed, validated and reflected module.
#[derive(Debug, Clone)]
pub(crate) struct ParsedShader {
    /// The module for a backend that compiles from naga's representation, or why there is
    /// none: a trusted binary naga cannot read, or reads differently from the registry.
    #[cfg_attr(not(feature = "native"), allow(dead_code))]
    pub(crate) module: Result<Arc<naga::Module>, String>,
    pub(crate) info: ShaderModuleInfo,
    pub(crate) entries: Arc<[EntryReflection]>,
}

impl ParsedShader {
    /// The optional features a device needs for this module.
    pub(crate) fn required_features(&self) -> DeviceFeatures {
        let cubes = self.module.as_deref().is_ok_and(|module| {
            module.types.iter().any(|(_, ty)| {
                matches!(
                    ty.inner,
                    naga::TypeInner::Image {
                        dim: naga::ImageDimension::Cube,
                        arrayed: true,
                        ..
                    }
                )
            })
        });
        if cubes {
            DeviceFeatures::CUBE_ARRAY_TEXTURES
        } else {
            DeviceFeatures::empty()
        }
    }

    /// Resolves an entry point: the named one of `stage`, or the only one of `stage`.
    pub(crate) fn entry_point(
        &self,
        stage: ShaderStage,
        name: Option<&str>,
    ) -> Result<&EntryReflection, RhiError> {
        let mismatch = |message: String| RhiError::ShaderInterface { stage, message };
        let mut of_stage = self.entries.iter().filter(|entry| entry.stage == stage);
        match name {
            Some(name) => of_stage
                .find(|entry| entry.name == name)
                .ok_or_else(|| mismatch(format!("the module has no {stage} entry point `{name}`"))),
            None => match (of_stage.next(), of_stage.next()) {
                (Some(entry), None) => Ok(entry),
                (None, _) => Err(mismatch(format!("the module has no {stage} entry point"))),
                (Some(_), Some(_)) => Err(mismatch(format!(
                    "the module has several {stage} entry points; name one"
                ))),
            },
        }
    }
}

/// Parses and validates a module and reflects its entry points. A binary of the native
/// provider's trusted registry is described by the registry, on every backend of a build
/// with the `native` feature; everything else by naga. For the `native` provider the words are
/// also checked against its subset first.
#[cfg_attr(not(feature = "native"), allow(unused_variables))]
pub(crate) fn parse(source: ShaderSource<'_>, native: bool) -> Result<ParsedShader, RhiError> {
    let ShaderSource::SpirV(words) = source;
    #[cfg(feature = "native")]
    if let Some(trusted) = pragma_rhi_vk::TrustedModule::find(words) {
        let entries = trusted_reflection(trusted)?;
        let module = match screen::structure(words).and_then(|()| naga_reflection(words)) {
            Ok(read) if read.entries == entries => Ok(Arc::new(read.module)),
            Ok(_) => Err("naga reads another interface than the registry's".to_owned()),
            Err(err) => Err(err.to_string()),
        };
        return Ok(parsed(module, entries));
    }
    screen::structure(words)?;
    #[cfg(feature = "native")]
    if native {
        screen::native_subset(words)?;
    }
    screen::loop_exits(words)?;
    let read = naga_reflection(words)?;
    Ok(parsed(Ok(Arc::new(read.module)), read.entries))
}

fn parsed(
    module: Result<Arc<naga::Module>, String>,
    entries: Vec<EntryReflection>,
) -> ParsedShader {
    let info = ShaderModuleInfo {
        entry_points: entries
            .iter()
            .map(|entry| EntryPointInfo {
                name: entry.name.clone(),
                stage: entry.stage,
                workgroup_size: entry.workgroup_size,
            })
            .collect(),
    };
    ParsedShader {
        module,
        info,
        entries: entries.into(),
    }
}

/// The registry's description of a trusted module, in the shape naga's reflection has.
#[cfg(feature = "native")]
fn trusted_reflection(
    trusted: pragma_rhi_vk::TrustedModule,
) -> Result<Vec<EntryReflection>, RhiError> {
    use pragma_rhi_vk::{Access, ModuleStage, Scalar};
    let interface = trusted.interface();
    if interface.push_bytes != 0 {
        return Err(RhiError::Shader {
            message: "the module reads push constants, which this crate does not offer; \
                      colorUniformVS reads the same values from a uniform buffer"
                .to_owned(),
        });
    }
    let kinds = |list: &[(u32, Scalar)]| {
        list.iter()
            .map(|(location, scalar)| {
                let kind = match scalar {
                    Scalar::Uint => IoKind::Uint,
                    Scalar::Sint => IoKind::Sint,
                    _ => IoKind::Float,
                };
                (*location, kind)
            })
            .collect()
    };
    let bindings = interface
        .slots
        .iter()
        .map(|slot| ShaderBinding {
            group: slot.set,
            binding: slot.binding,
            ty: match slot.access {
                Access::Uniform => ShaderBindingType::Uniform {
                    min_size: slot.min_size,
                },
                Access::ReadOnly | Access::ReadWrite => ShaderBindingType::Storage {
                    read_only: slot.access == Access::ReadOnly,
                    min_size: slot.min_size,
                },
                Access::Sampled => ShaderBindingType::Texture {
                    sample: ShaderSampleKind::Float,
                    dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                Access::Sampler => ShaderBindingType::Sampler { comparison: false },
                Access::StorageImage => ShaderBindingType::StorageTexture {
                    format: Some(TextureFormat::Rgba8Unorm),
                    access: StorageTextureAccess::WriteOnly,
                    dimension: TextureViewDimension::D2,
                },
                _ => ShaderBindingType::Unsupported("this kind of binding is not supported"),
            },
        })
        .collect();
    Ok(vec![EntryReflection {
        name: "main".to_owned(),
        stage: match interface.stage {
            ModuleStage::Vertex => ShaderStage::Vertex,
            ModuleStage::Fragment => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        },
        workgroup_size: Some(interface.workgroup),
        bindings,
        samplings: interface.samplings.to_vec(),
        inputs: kinds(interface.inputs),
        outputs: kinds(interface.outputs),
    }])
}

/// Reads words whose structure the screen accepted.
fn naga_reflection(words: &[u32]) -> Result<Read, RhiError> {
    screen::translated(words, || translate(words))
}

/// What naga read.
struct Read {
    module: naga::Module,
    entries: Vec<EntryReflection>,
}

fn translate(words: &[u32]) -> Result<Read, RhiError> {
    // Coordinates stay as the module has them, and no capability is ignored.
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    let stripped = screen::without_draw_parameters(words);
    let words = stripped.as_deref().unwrap_or(words);
    let compared = screen::ordered_comparisons(words);
    let words = compared.as_deref().unwrap_or(words);
    let loads = screen::texel_loads(words)?;
    let words = loads.as_deref().unwrap_or(words);
    let depths = screen::depth_reads(words)?;
    let words = depths.as_deref().unwrap_or(words);
    let mut module = naga::front::spv::Frontend::new(words.iter().copied(), &options)
        .parse()
        .map_err(|err| match err {
            naga::front::spv::Error::FunctionCallCycle(_) => {
                screen::rejected("recursion", error_chain(&err))
            }
            err => RhiError::Shader {
                message: error_chain(&err),
            },
        })?;
    name_layer_counts(&mut module);
    keep_gathered_depths(&mut module);
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        // A bound on the written depth and `UnpackHalf2x16` need no feature of a device.
        naga::valid::Capabilities::default()
            | naga::valid::Capabilities::EARLY_DEPTH_TEST
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    );
    let info = validator
        .validate(&module)
        .map_err(|err| RhiError::Shader {
            message: error_chain(err.as_inner()),
        })?;
    for entry in &module.entry_points {
        check_depth_mode(&module, entry)?;
    }
    let entries = reflect(&module, &info)?;
    Ok(Read { module, entries })
}

/// Takes four gathered depths for what they are.
///
/// Every other read of a depth texture is one number in naga, which its reader (30.0.1) makes a
/// vector of four. It does so with the four of a gather, too, which is no valid expression.
fn keep_gathered_depths(module: &mut naga::Module) {
    use naga::SwizzleComponent as C;
    let functions = module.functions.iter_mut().map(|(_, function)| function);
    let entries = module.entry_points.iter_mut().map(|e| &mut e.function);
    for function in functions.chain(entries) {
        let gathered: Vec<_> = function
            .expressions
            .iter()
            .filter_map(|(at, expression)| {
                let naga::Expression::Splat { value, .. } = *expression else {
                    return None;
                };
                matches!(
                    function.expressions.try_get(value),
                    Ok(naga::Expression::ImageSample {
                        gather: Some(_),
                        ..
                    })
                )
                .then_some((at, value))
            })
            .collect();
        for (at, vector) in gathered {
            // The handle comes from this arena, which keeps its length.
            *function.expressions.get_mut(at) = naga::Expression::Swizzle {
                size: naga::VectorSize::Quad,
                vector,
                pattern: [C::X, C::Y, C::Z, C::W],
            };
        }
    }
}

/// Names the number of layers in the size of an array of textures.
///
/// SPIR-V gives the size of such an array as width, height and layers in one vector. naga keeps
/// the two apart, but its reader (30.0.1, `parse_image_query_size`, "TODO: handle arrays and
/// cubes") turns the whole into a size of two components and leaves the third as an index
/// outside it. No valid module has that index, so it means the layers and nothing else.
/// Storage textures stay refused: naga's writer asks for the size of a level, which they lack.
fn name_layer_counts(module: &mut naga::Module) {
    let functions = module.functions.iter_mut().map(|(_, function)| function);
    let entries = module.entry_points.iter_mut().map(|e| &mut e.function);
    for function in functions.chain(entries) {
        let counts: Vec<_> = function
            .expressions
            .iter()
            .filter_map(|(at, expression)| {
                let naga::Expression::AccessIndex { base, index: 2 } = *expression else {
                    return None;
                };
                let naga::Expression::ImageQuery {
                    image,
                    query: naga::ImageQuery::Size { .. },
                } = *function.expressions.try_get(base).ok()?
                else {
                    return None;
                };
                let ty = match *function.expressions.try_get(image).ok()? {
                    naga::Expression::GlobalVariable(variable) => {
                        module.global_variables.try_get(variable).ok()?.ty
                    }
                    naga::Expression::FunctionArgument(index) => {
                        let index = usize::try_from(index).ok()?;
                        function.arguments.get(index)?.ty
                    }
                    _ => return None,
                };
                matches!(
                    module.types.get_handle(ty).ok()?.inner,
                    naga::TypeInner::Image {
                        dim: naga::ImageDimension::D2 | naga::ImageDimension::Cube,
                        arrayed: true,
                        class: naga::ImageClass::Sampled { multi: false, .. }
                            | naga::ImageClass::Depth { multi: false },
                    }
                )
                .then_some((at, image))
            })
            .collect();
        for (at, image) in counts {
            // The handle comes from this arena, which keeps its length.
            *function.expressions.get_mut(at) = naga::Expression::ImageQuery {
                image,
                query: naga::ImageQuery::NumLayers,
            };
        }
    }
}

/// A fragment stage may promise that the depth it writes is not above or not below its own,
/// which SPIR-V allows only beside a written depth. The other modes are not part of this API.
fn check_depth_mode(module: &naga::Module, entry: &naga::EntryPoint) -> Result<(), RhiError> {
    use naga::{BuiltIn, ConservativeDepth as Depth, EarlyDepthTest as Mode};
    let is_depth = |binding: &Option<naga::Binding>| {
        matches!(binding, Some(naga::Binding::BuiltIn(BuiltIn::FragDepth)))
    };
    match entry.early_depth_test {
        None => return Ok(()),
        Some(Mode::Allow {
            conservative: Depth::LessEqual | Depth::GreaterEqual,
        }) => {
            let written = entry.function.result.as_ref().is_some_and(|result| {
                is_depth(&result.binding)
                    || module.types.get_handle(result.ty).is_ok_and(|ty| {
                        matches!(&ty.inner, naga::TypeInner::Struct { members, .. }
                            if members.iter().any(|member| is_depth(&member.binding)))
                    })
            });
            if written {
                return Ok(());
            }
        }
        Some(_) => {}
    }
    Err(screen::rejected(
        "depth-mode",
        "early fragment tests, an unchanged depth, or a bound on a depth that is not written",
    ))
}

/// An error and its sources, joined: naga's top-level messages name only the function.
fn error_chain(err: &dyn std::error::Error) -> String {
    let mut message = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

fn reflect(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
) -> Result<Vec<EntryReflection>, RhiError> {
    let mut entries = Vec::new();
    for (index, entry) in module.entry_points.iter().enumerate() {
        let stage = match entry.stage {
            naga::ShaderStage::Vertex => ShaderStage::Vertex,
            naga::ShaderStage::Fragment => ShaderStage::Fragment,
            naga::ShaderStage::Compute => ShaderStage::Compute,
            // Mesh, task and ray tracing stages are not part of this crate's API.
            _ => continue,
        };
        let function = info.get_entry_point(index);
        let mut bindings = Vec::new();
        for (handle, var) in module.global_variables.iter() {
            let Some(binding) = &var.binding else {
                continue;
            };
            let used = function
                .global_uses
                .get(handle.index())
                .is_some_and(|uses| !uses.is_empty());
            if used {
                bindings.push(ShaderBinding {
                    group: binding.group,
                    binding: binding.binding,
                    ty: binding_type(module, var)?,
                });
            }
        }
        bindings.sort_by_key(|binding| (binding.group, binding.binding));
        let at = |handle| {
            module
                .global_variables
                .try_get(handle)
                .ok()
                .and_then(|var| var.binding.as_ref())
                .map(|binding| (binding.group, binding.binding))
        };
        let mut samplings: Vec<_> = function
            .sampling_set
            .iter()
            .filter_map(|key| Some((at(key.image)?, at(key.sampler)?)))
            .collect();
        samplings.sort_unstable();
        let mut inputs = Vec::new();
        for argument in &entry.function.arguments {
            collect_io(module, argument.binding.as_ref(), argument.ty, &mut inputs)?;
        }
        let mut outputs = Vec::new();
        if let Some(result) = &entry.function.result {
            collect_io(module, result.binding.as_ref(), result.ty, &mut outputs)?;
        }
        inputs.sort_by_key(|(location, _)| *location);
        outputs.sort_by_key(|(location, _)| *location);
        let workgroup_size = match stage {
            ShaderStage::Compute => entry
                .workgroup_size_overrides
                .is_none()
                .then_some(entry.workgroup_size),
            ShaderStage::Vertex | ShaderStage::Fragment => Some([0; 3]),
        };
        entries.push(EntryReflection {
            name: entry.name.clone(),
            stage,
            workgroup_size,
            bindings,
            samplings,
            inputs,
            outputs,
        });
    }
    Ok(entries)
}

fn reflection_error(message: &str) -> RhiError {
    RhiError::Shader {
        message: format!("reflection: {message}"),
    }
}

fn type_of(module: &naga::Module, ty: naga::Handle<naga::Type>) -> Result<&naga::Type, RhiError> {
    module
        .types
        .get_handle(ty)
        .map_err(|_| reflection_error("a type handle is out of range"))
}

fn binding_type(
    module: &naga::Module,
    var: &naga::GlobalVariable,
) -> Result<ShaderBindingType, RhiError> {
    let ty = type_of(module, var.ty)?;
    let size = || u64::from(ty.inner.size(module.to_ctx()));
    Ok(match (var.space, &ty.inner) {
        (naga::AddressSpace::Uniform, _) => ShaderBindingType::Uniform { min_size: size() },
        (naga::AddressSpace::Storage { access }, _) => ShaderBindingType::Storage {
            read_only: !access.contains(naga::StorageAccess::STORE),
            min_size: size(),
        },
        (naga::AddressSpace::Handle, naga::TypeInner::Sampler { comparison }) => {
            ShaderBindingType::Sampler {
                comparison: *comparison,
            }
        }
        (
            naga::AddressSpace::Handle,
            naga::TypeInner::Image {
                dim,
                arrayed,
                class,
            },
        ) => {
            let dimension = match (dim, arrayed) {
                (naga::ImageDimension::D1, _) => TextureViewDimension::D1,
                (naga::ImageDimension::D2, false) => TextureViewDimension::D2,
                (naga::ImageDimension::D2, true) => TextureViewDimension::D2Array,
                (naga::ImageDimension::D3, _) => TextureViewDimension::D3,
                (naga::ImageDimension::Cube, false) => TextureViewDimension::Cube,
                (naga::ImageDimension::Cube, true) => TextureViewDimension::CubeArray,
            };
            match class {
                naga::ImageClass::Sampled { kind, multi } => ShaderBindingType::Texture {
                    sample: match kind {
                        naga::ScalarKind::Sint => ShaderSampleKind::Sint,
                        naga::ScalarKind::Uint => ShaderSampleKind::Uint,
                        _ => ShaderSampleKind::Float,
                    },
                    dimension,
                    multisampled: *multi,
                },
                naga::ImageClass::Depth { multi } => ShaderBindingType::Texture {
                    sample: ShaderSampleKind::Depth,
                    dimension,
                    multisampled: *multi,
                },
                naga::ImageClass::Storage { format, access } => {
                    let read = access.contains(naga::StorageAccess::LOAD);
                    let write = access.contains(naga::StorageAccess::STORE);
                    ShaderBindingType::StorageTexture {
                        format: storage_format(*format),
                        access: match (read, write) {
                            (true, true) => StorageTextureAccess::ReadWrite,
                            (true, false) => StorageTextureAccess::ReadOnly,
                            (false, _) => StorageTextureAccess::WriteOnly,
                        },
                        dimension,
                    }
                }
                naga::ImageClass::External => {
                    ShaderBindingType::Unsupported("external textures are not supported")
                }
            }
        }
        (naga::AddressSpace::Handle, naga::TypeInner::BindingArray { .. }) => {
            ShaderBindingType::Unsupported("binding arrays are not supported")
        }
        _ => ShaderBindingType::Unsupported("this kind of binding is not supported"),
    })
}

const fn storage_format(format: naga::StorageFormat) -> Option<TextureFormat> {
    Some(match format {
        naga::StorageFormat::R8Unorm => TextureFormat::R8Unorm,
        naga::StorageFormat::Rg8Unorm => TextureFormat::Rg8Unorm,
        naga::StorageFormat::Rgba8Unorm => TextureFormat::Rgba8Unorm,
        naga::StorageFormat::Bgra8Unorm => TextureFormat::Bgra8Unorm,
        naga::StorageFormat::R16Float => TextureFormat::R16Float,
        naga::StorageFormat::Rgba16Float => TextureFormat::Rgba16Float,
        naga::StorageFormat::R32Float => TextureFormat::R32Float,
        naga::StorageFormat::Rg32Float => TextureFormat::Rg32Float,
        naga::StorageFormat::Rgba32Float => TextureFormat::Rgba32Float,
        naga::StorageFormat::R32Uint => TextureFormat::R32Uint,
        naga::StorageFormat::R8Snorm => TextureFormat::R8Snorm,
        naga::StorageFormat::R8Uint => TextureFormat::R8Uint,
        naga::StorageFormat::R8Sint => TextureFormat::R8Sint,
        naga::StorageFormat::Rg8Snorm => TextureFormat::Rg8Snorm,
        naga::StorageFormat::Rg8Uint => TextureFormat::Rg8Uint,
        naga::StorageFormat::Rg8Sint => TextureFormat::Rg8Sint,
        naga::StorageFormat::R16Uint => TextureFormat::R16Uint,
        naga::StorageFormat::R16Sint => TextureFormat::R16Sint,
        naga::StorageFormat::Rg16Uint => TextureFormat::Rg16Uint,
        naga::StorageFormat::Rg16Sint => TextureFormat::Rg16Sint,
        naga::StorageFormat::Rg16Float => TextureFormat::Rg16Float,
        naga::StorageFormat::R32Sint => TextureFormat::R32Sint,
        naga::StorageFormat::Rg32Uint => TextureFormat::Rg32Uint,
        naga::StorageFormat::Rg32Sint => TextureFormat::Rg32Sint,
        _ => return None,
    })
}

/// Collects the `@location`s of an argument or a result, descending into structs.
fn collect_io(
    module: &naga::Module,
    binding: Option<&naga::Binding>,
    ty: naga::Handle<naga::Type>,
    out: &mut Vec<(u32, IoKind)>,
) -> Result<(), RhiError> {
    let inner = &type_of(module, ty)?.inner;
    match binding {
        Some(naga::Binding::Location { location, .. }) => {
            let scalar = match inner {
                naga::TypeInner::Scalar(scalar) | naga::TypeInner::Vector { scalar, .. } => {
                    Some(scalar.kind)
                }
                _ => None,
            };
            let kind = match scalar {
                Some(naga::ScalarKind::Sint) => IoKind::Sint,
                Some(naga::ScalarKind::Uint) => IoKind::Uint,
                Some(naga::ScalarKind::Float) => IoKind::Float,
                _ => return Err(reflection_error("a @location has a non-numeric type")),
            };
            out.push((*location, kind));
        }
        Some(naga::Binding::BuiltIn(_)) => {}
        None => {
            if let naga::TypeInner::Struct { members, .. } = inner {
                for member in members {
                    collect_io(module, member.binding.as_ref(), member.ty, out)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]
mod tests {
    use super::*;
    use crate::wgsl;

    const SHADER: &str = r"
struct Globals { tint: vec4<f32> }
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(1) @binding(0) var<storage, read_write> counters: array<u32>;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOut {
    return VertexOut(vec4<f32>(position, 1.0), uv);
}

@fragment
fn fs(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, in.uv) * globals.tint;
}

@compute @workgroup_size(8, 4)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    counters[id.x] = counters[id.x] + 1u;
}
";

    #[test]
    fn reflects_entry_points() {
        let parsed = parse(ShaderSource::SpirV(&wgsl::spirv(SHADER)), false).unwrap();
        let names: Vec<_> = parsed
            .info
            .entry_points
            .iter()
            .map(|entry| (entry.name.as_str(), entry.stage))
            .collect();
        assert_eq!(
            names,
            [
                ("vs", ShaderStage::Vertex),
                ("fs", ShaderStage::Fragment),
                ("count", ShaderStage::Compute)
            ]
        );
        let vs = parsed.entry_point(ShaderStage::Vertex, None).unwrap();
        assert!(vs.bindings.is_empty(), "the vertex stage uses no resource");
        assert_eq!(vs.inputs, [(0, IoKind::Float), (1, IoKind::Float)]);
        let fs = parsed
            .entry_point(ShaderStage::Fragment, Some("fs"))
            .unwrap();
        assert_eq!(fs.inputs, [(0, IoKind::Float)]);
        assert_eq!(fs.outputs, [(0, IoKind::Float)]);
        let used: Vec<_> = fs.bindings.iter().map(|b| (b.group, b.binding)).collect();
        assert_eq!(used, [(0, 0), (0, 1), (0, 2)]);
        assert_eq!(
            fs.bindings.first().map(|b| &b.ty),
            Some(&ShaderBindingType::Uniform { min_size: 16 })
        );
        let cs = parsed.entry_point(ShaderStage::Compute, None).unwrap();
        assert_eq!(cs.workgroup_size, Some([8, 4, 1]));
        assert_eq!(
            cs.bindings.first().map(|b| &b.ty),
            Some(&ShaderBindingType::Storage {
                read_only: false,
                min_size: 4
            })
        );
    }

    #[test]
    fn entry_point_resolution() {
        let parsed = parse(ShaderSource::SpirV(&wgsl::spirv(SHADER)), false).unwrap();
        assert!(matches!(
            parsed.entry_point(ShaderStage::Vertex, Some("fs")),
            Err(RhiError::ShaderInterface {
                stage: ShaderStage::Vertex,
                ..
            })
        ));
        assert!(matches!(
            parsed.entry_point(ShaderStage::Vertex, None),
            Ok(entry) if entry.name == "vs"
        ));
        let kernel = wgsl::spirv("@compute @workgroup_size(1) fn main() {}");
        let kernel = parse(ShaderSource::SpirV(&kernel), false).unwrap();
        assert!(kernel.entry_point(ShaderStage::Vertex, None).is_err());
    }

    /// Words that are SPIR-V, and a module naga finds wrong.
    #[test]
    fn an_invalid_module_is_an_error() {
        let words = wgsl::spirv("@compute @workgroup_size(1) fn main() {}");
        // Without the execution mode that sets the size of the workgroup.
        let cut = words
            .iter()
            .position(|word| *word == (6 << 16) | 16)
            .unwrap();
        let mut broken = words[..cut].to_vec();
        broken.extend_from_slice(&words[cut + 6..]);
        let err = parse(ShaderSource::SpirV(&broken), false).unwrap_err();
        assert!(matches!(err, RhiError::Shader { .. }), "{err:?}");
    }

    /// `fn main() { main(); }`, which no compiler here writes.
    #[test]
    fn recursion_has_its_rule() {
        let words = [
            &[0x0723_0203, 0x0001_0500, 0, 6, 0][..],
            &[(2 << 16) | 17, 1],
            &[(3 << 16) | 14, 0, 1],
            &[(5 << 16) | 15, 5, 3, u32::from_le_bytes(*b"main"), 0],
            &[(6 << 16) | 16, 3, 17, 1, 1, 1],
            &[(2 << 16) | 19, 1],
            &[(3 << 16) | 33, 2, 1],
            &[(5 << 16) | 54, 1, 3, 0, 2],
            &[(2 << 16) | 248, 4],
            &[(4 << 16) | 57, 1, 5, 3],
            &[(1 << 16) | 253],
            &[(1 << 16) | 56],
        ]
        .concat();
        let error = parse(ShaderSource::SpirV(&words), false).unwrap_err();
        assert!(
            matches!(
                error,
                RhiError::ShaderRejected {
                    rule: "recursion",
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn spirv_garbage_is_an_error() {
        let err = parse(ShaderSource::SpirV(&[0xdead_beef, 1, 2, 3, 4]), false).unwrap_err();
        assert!(matches!(
            err,
            RhiError::ShaderRejected { rule: "header", .. }
        ));
    }

    /// Mutated modules made naga's front end panic before the containment. A fixed seed; the
    /// panics naga still has print through the hook.
    #[test]
    #[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
    fn mutated_spirv_never_panics() {
        let bytes = include_bytes!("../../pragma_rhi_vk/shaders/texstore.spv");
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let mut seed = 0x9e37_79b9u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut contained = 0;
        for _ in 0..4000 {
            let mut mutant = words.clone();
            for _ in 0..=next() % 3 {
                let at = 5 + next() as usize % (mutant.len() - 5);
                mutant[at] = match next() % 3 {
                    0 => mutant[at] ^ (1 << (next() % 32)),
                    1 => next() % 200,
                    _ => mutant[5 + next() as usize % (mutant.len() - 5)],
                };
            }
            if let Err(RhiError::ShaderRejected {
                rule: "translator-panic",
                ..
            }) = parse(ShaderSource::SpirV(&mutant), false)
            {
                contained += 1;
            }
        }
        assert!(
            contained > 0,
            "naga no longer panics here: choose another seed or drop the containment"
        );
    }

    /// Every trusted module reflects from the registry, and naga, where it can read the
    /// binary, says the same. `gradient`'s storage texture is the known exception: its
    /// binary has no `NonReadable` decoration.
    #[cfg(feature = "native")]
    #[test]
    fn registry_and_naga_reflection_agree() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../pragma_rhi_vk/shaders");
        let mut disagree = Vec::new();
        let mut unreadable = Vec::new();
        for name in [
            "integer",
            "reduce",
            "scanblock",
            "scanadd",
            "particle",
            "clampargs",
            "texsample",
            "texstore",
            "drawclamp",
            "colorPS",
            "quadVS",
            "quadPS",
            "gradient",
            "colorUniformVS",
            "particleVS",
            "particlePS",
        ] {
            let bytes = std::fs::read(format!("{dir}/{name}.spv")).unwrap();
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect();
            let parsed = parse(ShaderSource::SpirV(&words), false).unwrap();
            assert_eq!(parsed.entries.len(), 1, "{name}");
            assert_eq!(parsed.info.entry_points[0].name, "main", "{name}");
            match naga_reflection(&words) {
                Err(_) => unreadable.push(name),
                Ok(read) if read.entries.as_slice() != &*parsed.entries => disagree.push(name),
                Ok(_) => {}
            }
            assert_eq!(
                parsed.module.is_ok(),
                !unreadable.contains(&name) && !disagree.contains(&name),
                "{name}"
            );
        }
        assert_eq!(disagree, ["gradient"]);
        assert!(unreadable.is_empty(), "{unreadable:?}");
    }
}
