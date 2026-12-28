//! Fuzzing shader admission: a seed shader with some words replaced → the null device's screen
//! and naga, then the leaf's translation (DECISIONS #64). naga's panics are contained by both
//! and are not findings; a panic of this repository's code is.
#![no_main]

use std::sync::Once;

use libfuzzer_sys::fuzz_target;
use pragma_rhi::{
    DeviceDescriptor, Instance, InstanceDescriptor, ShaderModuleDescriptor, ShaderSource,
};

const SEEDS: [&[u8]; 9] = [
    include_bytes!("../../crates/pragma_rhi/tests/shaders/forward.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/outline.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/mask.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/edge.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/reads/samples.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/reads/less.spv"),
    include_bytes!("../../crates/pragma_rhi/tests/shaders/reads/layers.spv"),
    include_bytes!("../../crates/pragma_rhi_vk/shaders/scanblock.spv"),
    include_bytes!("../../crates/pragma_rhi_vk/shaders/texsample.spv"),
];

/// libFuzzer's hook aborts on every panic, contained or not. This one aborts on ours only; a
/// panic that is not contained still ends the run through the target's wrapper.
fn hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            if info
                .location()
                .is_some_and(|l| l.file().contains("pragma_rhi"))
            {
                eprintln!("{info}");
                std::process::abort();
            }
        }));
    });
}

/// The first byte picks a seed; each following six bytes replace the word at a 16-bit position.
fn decode(data: &[u8]) -> Option<Vec<u32>> {
    let (first, edits) = data.split_first()?;
    let seed = SEEDS.get(usize::from(*first) % SEEDS.len())?;
    let mut words: Vec<u32> = seed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let length = words.len();
    for [a, b, value @ ..] in edits.as_chunks::<6>().0 {
        let at = usize::from(u16::from_le_bytes([*a, *b])) % length;
        words[at] = u32::from_le_bytes(*value);
    }
    Some(words)
}

fuzz_target!(|data: &[u8]| {
    hook();
    let Some(words) = decode(data) else { return };
    let adapter = Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0);
    let mut device = adapter
        .request_device(&DeviceDescriptor::default())
        .expect("a null device");
    let accepted = device
        .create_shader_module(&ShaderModuleDescriptor {
            label: None,
            source: ShaderSource::SpirV(&words),
        })
        .is_ok();
    if !accepted {
        return;
    }
    let options = naga::front::spv::Options {
        adjust_coordinate_space: false,
        strict_capabilities: true,
        block_ctx_dump_prefix: None,
    };
    // The null device just read the same words, so this neither panics nor fails, unless they
    // declare first vertex or instance, which only the facade strips.
    if let Ok(module) = naga::front::spv::Frontend::new(words.into_iter(), &options).parse() {
        // Whether a module is admitted does not depend on the guard for its texel loads.
        use pragma_rhi_vk::{AdmittedModule, ImageLoadGuard as G};
        let admitted = [G::Device, G::Clamp, G::Zero]
            .map(|guard| AdmittedModule::with_guard(&module, guard).ok());
        assert!(
            admitted
                .iter()
                .all(|m| m.is_some() == admitted[0].is_some())
        );
        for module in admitted.iter().flatten() {
            assert!(module.modules().all(|words| words.len() > 5));
        }
    }
});
