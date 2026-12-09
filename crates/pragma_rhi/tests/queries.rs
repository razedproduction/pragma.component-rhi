//! Timestamp queries (1.1.0, DECISIONS #35): query sets, pass timestamp writes, timestamps
//! inside encoders and passes, resolution and readback, on the null backend (zeros) and on every
//! GPU adapter with timestamp support (ordered ticks).
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use pragma_rhi::{
    Backends, Buffer, BufferDescriptor, BufferUsages, CommandEncoder, ComputePassDescriptor,
    Device, DeviceDescriptor, Features, Instance, InstanceDescriptor, PassTimestampWrites,
    QUERY_SET_MAX_QUERIES, QuerySet, QuerySetDescriptor, QueryType, ResourceKind, RhiError,
};

const TIMESTAMPS: Features = Features::TIMESTAMP_QUERY;

fn null_device(features: Features) -> Device {
    Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0)
        .request_device_with_features(&DeviceDescriptor::default(), features)
        .expect("a null device")
}

/// Devices with every timestamp feature the adapter has, on adapters with timestamp queries.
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
            let wanted = TIMESTAMPS
                | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                | Features::TIMESTAMP_QUERY_INSIDE_PASSES;
            let features = adapter.features() & wanted;
            if !features.contains(TIMESTAMPS) {
                eprintln!("skipping {name}: no timestamp queries");
                return None;
            }
            adapter
                .request_device_with_features(&DeviceDescriptor::default(), features)
                .map_err(|err| eprintln!("skipping {name}: {err}"))
                .ok()
                .map(|device| (name, device))
        })
        .collect()
}

fn query_set(device: &mut Device, count: u32) -> QuerySet {
    device
        .create_query_set(&QuerySetDescriptor {
            label: Some("timings"),
            ty: QueryType::Timestamp,
            count,
        })
        .expect("a query set")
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

fn command_reason(result: Result<(), RhiError>) -> (&'static str, String) {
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

fn ticks(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks(8)
        .map(|word| u64::from_le_bytes(word.try_into().expect("8 bytes")))
        .collect()
}

/// Two compute passes timed at their beginning and end (queries 0–3), plus encoder and pass
/// timestamps (4–6) where the device has those features; resolves all 8 queries and reads
/// them back asynchronously.
fn timed_frame(device: &mut Device) -> Result<Vec<u64>, RhiError> {
    let set = query_set(device, 8);
    let resolved = buffer(
        device,
        256,
        BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
    );
    let features = device.features();
    let mut encoder = CommandEncoder::new(Some("timed"));
    if features.contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
        encoder.write_timestamp(set, 4);
    }
    for (pass, (beginning, end)) in [(0, 1), (2, 3)].into_iter().enumerate() {
        let mut compute = encoder.begin_compute_pass_with_timestamps(
            &ComputePassDescriptor {
                label: Some("pass"),
            },
            PassTimestampWrites::new(set, beginning, end),
        );
        if pass == 1 && features.contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
            compute.write_timestamp(set, 5);
        }
    }
    if features.contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS) {
        encoder.write_timestamp(set, 6);
    }
    encoder.resolve_query_set(set, 0..8, resolved, 0);
    device.submit([encoder.finish()])?;
    let pending = device.read_buffer_async(resolved, 0, 64)?;
    let bytes = device.wait_readback(pending)?;
    Ok(ticks(&bytes))
}

// ---------------------------------------------------------------------------------------------
// Query sets

#[test]
fn query_sets_need_timestamps_and_a_valid_count() {
    let mut plain = null_device(Features::empty());
    assert!(matches!(
        plain.create_query_set(&QuerySetDescriptor {
            label: None,
            ty: QueryType::Timestamp,
            count: 4,
        }),
        Err(RhiError::MissingFeatures {
            missing: TIMESTAMPS,
            ..
        })
    ));
    let mut device = null_device(TIMESTAMPS);
    for count in [0, QUERY_SET_MAX_QUERIES + 1] {
        assert!(
            device
                .create_query_set(&QuerySetDescriptor {
                    label: None,
                    ty: QueryType::Timestamp,
                    count,
                })
                .is_err(),
            "count {count}"
        );
    }
    let set = query_set(&mut device, QUERY_SET_MAX_QUERIES);
    assert_eq!(device.live(ResourceKind::QuerySet), 1);
    let info = device.query_set_info(set).expect("the info");
    assert_eq!((info.ty, info.count), (QueryType::Timestamp, 4096));
    device.destroy_query_set(set).expect("destroyed");
    assert!(matches!(
        device.query_set_info(set),
        Err(RhiError::StaleHandle {
            resource: ResourceKind::QuerySet,
            ..
        })
    ));
    assert_eq!(device.live(ResourceKind::QuerySet), 0);
}

// ---------------------------------------------------------------------------------------------
// Rules

#[test]
fn timestamp_writes_follow_webgpus_rules() {
    let mut device = null_device(TIMESTAMPS);
    let set = query_set(&mut device, 4);
    let pass = |writes: PassTimestampWrites| {
        move |encoder: &mut CommandEncoder| {
            encoder
                .begin_compute_pass_with_timestamps(&ComputePassDescriptor::default(), writes)
                .end();
        }
    };
    assert_eq!(
        submit(&mut device, pass(PassTimestampWrites::new(set, 2, 3))),
        Ok(())
    );
    let only_end = PassTimestampWrites {
        query_set: set,
        beginning_of_pass_write_index: None,
        end_of_pass_write_index: Some(0),
    };
    assert_eq!(submit(&mut device, pass(only_end)), Ok(()));

    let (command, why) = command_reason(submit(
        &mut device,
        pass(PassTimestampWrites::new(set, 3, 4)),
    ));
    assert_eq!(command, "begin_compute_pass");
    assert!(why.contains("out of the set's 4"), "{why}");
    let (_, why) = command_reason(submit(
        &mut device,
        pass(PassTimestampWrites::new(set, 1, 1)),
    ));
    assert!(why.contains("same query"), "{why}");
    let none = PassTimestampWrites {
        query_set: set,
        beginning_of_pass_write_index: None,
        end_of_pass_write_index: None,
    };
    let (_, why) = command_reason(submit(&mut device, pass(none)));
    assert!(why.contains("no query"), "{why}");

    // Timestamps inside encoders and passes need their own features.
    let (command, why) = command_reason(submit(&mut device, |encoder| {
        encoder.write_timestamp(set, 0);
    }));
    assert_eq!(command, "write_timestamp");
    assert!(why.contains("TIMESTAMP_QUERY_INSIDE_ENCODERS"), "{why}");
    let (_, why) = command_reason(submit(&mut device, |encoder| {
        let mut compute = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        compute.write_timestamp(set, 0);
    }));
    assert!(why.contains("TIMESTAMP_QUERY_INSIDE_PASSES"), "{why}");

    let mut inside = null_device(
        TIMESTAMPS
            | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | Features::TIMESTAMP_QUERY_INSIDE_PASSES,
    );
    let set = query_set(&mut inside, 2);
    assert_eq!(
        submit(&mut inside, |encoder| {
            encoder.write_timestamp(set, 0);
            let mut compute = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            compute.write_timestamp(set, 1);
        }),
        Ok(())
    );
}

#[test]
fn resolves_follow_webgpus_rules() {
    let mut device = null_device(TIMESTAMPS);
    let set = query_set(&mut device, 4);
    let resolved = buffer(&mut device, 512, BufferUsages::QUERY_RESOLVE);
    let plain = buffer(&mut device, 512, BufferUsages::COPY_DST);
    let resolve = |device: &mut Device, queries: core::ops::Range<u32>, dst: Buffer, at: u64| {
        submit(device, move |encoder| {
            encoder.resolve_query_set(set, queries, dst, at);
        })
    };
    assert_eq!(resolve(&mut device, 0..4, resolved, 256), Ok(()));
    assert_eq!(resolve(&mut device, 2..2, resolved, 0), Ok(()));
    let cases: [(core::ops::Range<u32>, Buffer, u64, &str); 5] = [
        (0..5, resolved, 0, "out of the set's"),
        (
            core::ops::Range { start: 3, end: 1 },
            resolved,
            0,
            "reversed",
        ),
        (0..4, plain, 0, "QUERY_RESOLVE usage"),
        (0..4, resolved, 8, "multiple of 256"),
        (0..4, resolved, 512, "out of bounds"),
    ];
    for (queries, dst, at, expected) in cases {
        let (command, why) = command_reason(resolve(&mut device, queries, dst, at));
        assert_eq!(command, "resolve_query_set");
        assert!(why.contains(expected), "{why} (expected {expected})");
    }
    // A destroyed set is a stale handle, not a backend error.
    device.destroy_query_set(set).expect("destroyed");
    assert!(matches!(
        resolve(&mut device, 0..1, resolved, 0),
        Err(RhiError::StaleHandle {
            resource: ResourceKind::QuerySet,
            ..
        })
    ));
}

// ---------------------------------------------------------------------------------------------
// Results

#[test]
fn null_timestamps_resolve_to_zero() {
    let mut device = null_device(
        TIMESTAMPS
            | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | Features::TIMESTAMP_QUERY_INSIDE_PASSES,
    );
    assert!((device.timestamp_period() - 1.0).abs() < f32::EPSILON);
    let values = timed_frame(&mut device).expect("the frame");
    assert_eq!(values, vec![0; 8]);
}

#[test]
fn gpu_timestamps_are_ordered() {
    for (name, mut device) in gpu_devices() {
        let period = device.timestamp_period();
        assert!(period > 0.0, "{name}: period {period}");
        let values = timed_frame(&mut device).expect(&name);
        // Each pass ends no earlier than it begins. Passes may overlap on a GPU, so their
        // order relative to each other and to encoder timestamps is not asserted.
        assert!(values[0] <= values[1], "{name}: {values:?}");
        assert!(values[2] <= values[3], "{name}: {values:?}");
        assert_ne!(values[3], 0, "{name}: timestamps were written");
        eprintln!(
            "checked {name}: features {:?}, period {period} ns",
            device.features()
        );
    }
}
