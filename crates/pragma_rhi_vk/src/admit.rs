//! Admission of application shaders (DECISIONS.md #64).
//!
//! Vulkan never receives a caller's words. [`AdmittedModule::new`] takes a naga module, which
//! safe code can build in any shape, and in this order: validates it, refuses what is outside
//! the subset, rewrites it so that no expression has an undefined result ([`rewrite`]),
//! validates the rewritten module, has naga write new SPIR-V with bounds checks, and corrects
//! and checks those words ([`finish`]). The interface the pipelines are checked against is
//! reflected from the same rewritten module.
//!
//! What this rests on: naga's validator and SPIR-V writer. What it does not prove is listed in
//! `docs/architecture.md`, "Shader admission".

mod finish;
mod interface;
mod loops;
mod rewrite;

use std::ffi::CString;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use crate::registry::{ModuleStage, Sampling, Scalar, Slot, TrustedModule, View};
use crate::speed;

/// The largest variable a shader may keep in function or private memory, in bytes.
const MAX_VARIABLE: u32 = 65_536;
/// The most bytes of all such variables of a module.
const MAX_VARIABLES: u32 = 1 << 20;
/// The most operations of a function with everything it calls, inlined.
const MAX_EXPANDED: usize = 1 << 18;

/// Why a module was not admitted.
/// ```
/// let refused = pragma_rhi_vk::AdmittedModule::new(&naga::Module::default());
/// assert_eq!(refused.map_err(|r| r.rule).err(), Some("no-entry-point"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("refused by rule `{rule}`: {message}")]
#[non_exhaustive]
pub struct Rejection {
    /// The rule, a stable short name.
    pub rule: &'static str,
    /// What broke it.
    pub message: String,
}

fn refuse<T>(rule: &'static str, message: impl Into<String>) -> Result<T, Rejection> {
    Err(Rejection {
        rule,
        message: message.into(),
    })
}

/// What an admitted shader does with a texel load outside its image (DECISIONS.md #79).
///
/// Only loads differ. A filtered sample is defined for every coordinate, and Vulkan discards a
/// write outside a storage image by itself.
///
/// ```
/// use pragma_rhi_vk::ImageLoadGuard;
/// // What works on every device.
/// assert_eq!(ImageLoadGuard::default(), ImageLoadGuard::Clamp);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ImageLoadGuard {
    /// The device checks the coordinates, the layer among them, and the load reads zero; an
    /// alpha the format lacks may read 1. The shader checks only a mip level that is not
    /// constant zero. Pipelines need a device whose
    /// [`Adapter::image_load_guard`](crate::Adapter::image_load_guard) says so.
    Device,
    /// The shader clamps the level, the coordinates and the layer: the load reads a texel of
    /// the image.
    #[default]
    Clamp,
    /// The shader compares the level, the coordinates and the layer, each with a branch: the
    /// load reads zero in every component.
    Zero,
}

/// One admitted entry point: its own SPIR-V module and its reflected host interface.
///
/// Entry points do not share a module: a capability then belongs to the stage that needs it,
/// and NVIDIA 475.14 (GTX 650) passed zero instead of a flat integer between two stages created
/// from one module, whose SPIR-V was valid.
#[derive(Debug, PartialEq, Eq, Hash)]
#[cfg_attr(pragma_speed, derive(Clone))]
struct Entry {
    words: Vec<u32>,
    draw_parameters: bool,
    robust_images: bool,
    cube_arrays: bool,
    name: CString,
    stage: ModuleStage,
    workgroup: [u32; 3],
    slots: Vec<Slot>,
    samplings: Vec<Sampling>,
    inputs: Vec<(u32, Scalar)>,
    outputs: Vec<(u32, Scalar)>,
    /// Components of each input and output, in the same order.
    input_widths: Vec<u8>,
    output_widths: Vec<u8>,
    /// Bytes of workgroup memory.
    shared: u32,
}

/// Proof that this crate wrote a module itself, from a validated representation of an
/// application's shader. Holds no caller bytes and cannot be forged.
/// ```compile_fail
/// let forged = pragma_rhi_vk::AdmittedModule(unimplemented!());
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AdmittedModule(Vec<Arc<Entry>>);

impl AdmittedModule {
    /// [`Self::with_guard`] with [`ImageLoadGuard::Clamp`], which works on every device.
    ///
    /// # Errors
    /// [`Rejection`] with the rule that refused the module.
    pub fn new(module: &naga::Module) -> Result<Self, Rejection> {
        Self::with_guard(module, ImageLoadGuard::default())
    }

    /// Validates, guards and re-emits a module.
    ///
    /// A panic inside naga is caught and refused as `translator-panic`; the process's panic
    /// hook runs first, so the default one prints it to stderr. Nothing the panicking call
    /// built survives: the source is only borrowed, and only a finished module is returned.
    ///
    /// # Errors
    /// [`Rejection`] with the rule that refused the module.
    pub fn with_guard(module: &naga::Module, guard: ImageLoadGuard) -> Result<Self, Rejection> {
        catch_unwind(AssertUnwindSafe(|| Self::build(module, guard))).unwrap_or_else(|_| {
            refuse(
                "translator-panic",
                "the shader translator panicked on this module",
            )
        })
    }

    fn build(module: &naga::Module, guard: ImageLoadGuard) -> Result<Self, Rejection> {
        rewrite::subset(module)?;
        let info = validate(module)?;
        if module.entry_points.is_empty() {
            return refuse("no-entry-point", "the module has no entry point");
        }
        let guarded = rewrite::rewrite(module, &info, guard)?;
        // The rewrite is ours, so its result is checked like any other input.
        let info = validate(&guarded)?;
        let mut entries = interface::reflect(&guarded, &info)?;
        for (entry, source) in entries.iter_mut().zip(&guarded.entry_points) {
            let emitted = finish::finish(&emit(&guarded, &info, source, guard)?)?;
            entry.words = emitted.words;
            entry.draw_parameters = emitted.draw_parameters;
            entry.cube_arrays = emitted.cube_arrays;
            entry.robust_images = guard == ImageLoadGuard::Device;
        }
        Ok(Self(entries.into_iter().map(Arc::new).collect()))
    }

    /// The words as they came in place of what this crate wrote: the lower bound of what
    /// admission costs. Nothing guards the shader any more.
    #[cfg(pragma_speed)]
    #[doc(hidden)]
    #[must_use]
    pub fn measured_with(self, words: &[u32]) -> Self {
        if !speed::on("raw-shaders") {
            return self;
        }
        Self(
            self.0
                .into_iter()
                .map(|entry| {
                    let mut entry = Entry::clone(&entry);
                    entry.words = words.to_vec();
                    Arc::new(entry)
                })
                .collect(),
        )
    }

    /// The SPIR-V this crate wrote: one module per entry point, in source order.
    pub fn modules(&self) -> impl Iterator<Item = &[u32]> {
        self.0.iter().map(|entry| entry.words.as_slice())
    }

    /// The entry point `name` of `stage`.
    pub fn entry(&self, stage: ModuleStage, name: &str) -> Option<StageModule> {
        self.0
            .iter()
            .find(|e| e.stage == stage && e.name.as_bytes() == name.as_bytes())
            .map(|entry| StageModule(Source::Admitted(entry.clone())))
    }
}

/// The shader of one pipeline stage: a registry module, or an entry point of an admitted one.
/// ```
/// use pragma_rhi_vk::{StageModule, TrustedModule};
/// let stage: StageModule = TrustedModule::named("reduce").ok_or("missing")?.into();
/// assert_eq!(stage.clone(), stage);
/// # Ok::<(), &str>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct StageModule(Source);

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Source {
    Trusted(TrustedModule),
    Admitted(Arc<Entry>),
}

impl From<TrustedModule> for StageModule {
    fn from(module: TrustedModule) -> Self {
        Self(Source::Trusted(module))
    }
}

impl StageModule {
    /// The host interface.
    pub(crate) fn view(&self) -> View<'_> {
        match &self.0 {
            Source::Trusted(module) => module.view(),
            Source::Admitted(entry) => View {
                stage: entry.stage,
                workgroup: entry.workgroup,
                slots: &entry.slots,
                samplings: &entry.samplings,
                inputs: &entry.inputs,
                outputs: &entry.outputs,
                input_widths: &entry.input_widths,
                output_widths: &entry.output_widths,
                push_bytes: 0,
                shared: entry.shared,
                draw_parameters: entry.draw_parameters,
                robust_images: entry.robust_images,
                cube_arrays: entry.cube_arrays,
                admitted: true,
            },
        }
    }

    /// The words Vulkan receives: a reviewed binary, or what this crate wrote.
    pub(crate) fn code(&self) -> std::borrow::Cow<'_, [u32]> {
        match &self.0 {
            Source::Trusted(module) => module.words().into(),
            Source::Admitted(entry) => entry.words.as_slice().into(),
        }
    }

    /// The entry point's name in [`Self::code`].
    pub(crate) fn name(&self) -> &std::ffi::CStr {
        match &self.0 {
            Source::Trusted(_) => c"main",
            Source::Admitted(entry) => &entry.name,
        }
    }
}

fn validate(module: &naga::Module) -> Result<naga::valid::ModuleInfo, Rejection> {
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        // The rest of the subset is naga's core language. The second is a bound on the depth
        // that a fragment stage writes, the third `UnpackHalf2x16` and its kind: both are plain
        // SPIR-V that needs no feature of the device.
        naga::valid::Capabilities::CUBE_ARRAY_TEXTURES
            | naga::valid::Capabilities::EARLY_DEPTH_TEST
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(module)
    .or_else(|err| {
        let mut message = err.as_inner().to_string();
        let mut source = std::error::Error::source(err.as_inner());
        while let Some(cause) = source {
            message.push_str(": ");
            message.push_str(&cause.to_string());
            source = cause.source();
        }
        refuse("validation", message)
    })
}

/// How naga writes an admitted module: every index clamped, texel loads guarded as asked, integer
/// division defined, all memory zeroed, and no debug information.
fn options(guard: ImageLoadGuard) -> naga::back::spv::Options<'static> {
    use naga::back::spv::{Options, WriterFlags, ZeroInitializeWorkgroupMemoryMode};
    use naga::proc::{BoundsCheckPolicies, BoundsCheckPolicy};
    let unless = |switch| {
        if speed::on(switch) {
            BoundsCheckPolicy::Unchecked
        } else {
            BoundsCheckPolicy::Restrict
        }
    };
    Options {
        // naga lays out every array and structure, and later versions forbid that in function
        // and private memory (VUID-StandaloneSpirv-None-10684).
        lang_version: (1, 4),
        flags: if speed::on("no-depth-clamp") {
            WriterFlags::empty()
        } else {
            WriterFlags::CLAMP_FRAG_DEPTH
        },
        bounds_check_policies: BoundsCheckPolicies {
            index: unless("no-index-clamp"),
            buffer: unless("no-buffer-clamp"),
            image_load: match guard {
                _ if speed::on("no-load-guard") => BoundsCheckPolicy::Unchecked,
                // The device checks, and the rewrite made the level exist.
                ImageLoadGuard::Device => BoundsCheckPolicy::Unchecked,
                ImageLoadGuard::Clamp => BoundsCheckPolicy::Restrict,
                ImageLoadGuard::Zero => BoundsCheckPolicy::ReadZeroSkipWrite,
            },
            binding_array: BoundsCheckPolicy::Restrict,
        },
        // By a loop at the start of the entry point: needs no device feature.
        zero_initialize_workgroup_memory: ZeroInitializeWorkgroupMemoryMode::Polyfill,
        // The rewrite counts those that may not end.
        force_loop_bounding: false,
        emit_int_div_checks: !speed::on("no-division-test"),
        use_storage_input_output_16: false,
        ..Options::default()
    }
}

fn emit(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    entry: &naga::EntryPoint,
    guard: ImageLoadGuard,
) -> Result<Vec<u32>, Rejection> {
    let only = naga::back::spv::PipelineOptions {
        shader_stage: entry.stage,
        entry_point: entry.name.clone(),
    };
    naga::back::spv::write_vec(module, info, &options(guard), Some(&only))
        .or_else(|err| refuse("translation", err.to_string()))
}

#[cfg(test)]
mod tests;
