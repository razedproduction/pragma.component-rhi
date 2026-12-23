//! Property tests against the oracles of `tests/common` (roadmap M5, DECISIONS #21).
//!
//! The same oracles back the fuzz targets in `fuzz/`; here proptest feeds them random bytes
//! through the very decoders the fuzzers use, so a fuzz finding reproduces as a test input and
//! Windows (where the fuzz jobs do not run) checks the same properties.

mod common;

use proptest::prelude::*;

fn input() -> impl Strategy<Value = Vec<u8>> {
    proptest::collection::vec(any::<u8>(), 0..2048)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Handles, memory accounting, deferred destruction and fences agree with the model after
    /// every operation.
    #[test]
    fn handles_match_the_model(data in input()) {
        common::handles::check(common::handles::decode(&data));
    }

    /// Descriptor validation agrees with the modeled rules; a failure changes nothing.
    #[test]
    fn descriptors_match_the_rules(data in input()) {
        common::descriptors::check(common::descriptors::decode(&data));
    }

    /// Queue writes, copies and clears produce exactly the modeled contents; a broken
    /// submission changes nothing.
    #[test]
    fn transfers_match_the_model(data in input()) {
        common::transfers::check(common::transfers::decode(&data));
    }
}

/// The transfer oracle on a native device: the same decoder, fixed seeds. CI runs it twice,
/// the second time with every unmapped buffer staged (`--cfg pragma_staging`).
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_transfers_match_the_model() {
    use pragma_rhi::{Backends, DeviceDescriptor, Instance, InstanceDescriptor, Provider};
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    let adapters = Instance::try_new(&desc, Provider::Native).and_then(|i| i.try_adapters());
    let adapter = adapters.expect("a loader").remove(0);
    let mut state = 0x5eed_u64;
    for _ in 0..48 {
        let data: Vec<u8> = (0..2048)
            .map(|_| {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
                (state >> 56) as u8
            })
            .collect();
        let device = adapter
            .request_device(&DeviceDescriptor {
                upload: common::transfers::BELT,
                ..Default::default()
            })
            .expect("a device");
        common::transfers::check_on(device, common::transfers::decode(&data));
    }
}
