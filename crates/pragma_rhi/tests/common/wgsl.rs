//! SPIR-V for the test shaders that are easier to read as WGSL. The crate takes SPIR-V alone;
//! naga translates here, in tests and benches, and is no part of what a user builds.

/// The module as SPIR-V, with the entry points in the order of the source.
///
/// # Panics
///
/// When the source is not valid: a mistake in the test.
#[must_use]
#[allow(clippy::panic, reason = "a mistake in a test's own shader")]
pub fn spirv(source: &str) -> Vec<u32> {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|err| panic!("{}", err.emit_to_string(source)));
    // Without the writer's flip of the vertical axis: what the source says is what runs.
    let options = naga::back::spv::Options {
        lang_version: (1, 3),
        flags: naga::back::spv::WriterFlags::empty(),
        ..Default::default()
    };
    naga::back::spv::write_vec(&module, &info, &options, None).unwrap_or_else(|err| panic!("{err}"))
}
