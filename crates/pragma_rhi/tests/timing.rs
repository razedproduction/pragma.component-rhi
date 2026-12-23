//! Pass timing reports and memory reports (DECISIONS.md #47).
#![forbid(unsafe_code)]
use pragma_rhi::*;
type Result = std::result::Result<(), Box<dyn std::error::Error>>;

fn null(latency: u32) -> std::result::Result<Device, RhiError> {
    let instance = Instance::new(&InstanceDescriptor {
        null: NullConfig {
            latency,
            ..NullConfig::default()
        },
        ..InstanceDescriptor::null()
    });
    instance.adapters().remove(0).request_device_with_features(
        &DeviceDescriptor::default(),
        DeviceFeatures::PASS_TIMESTAMPS,
    )
}

fn target(device: &mut Device) -> std::result::Result<TextureView, RhiError> {
    let texture = device.create_texture(&TextureDescriptor {
        size: Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        },
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        ..TextureDescriptor::default()
    })?;
    device.create_texture_view(texture, &TextureViewDescriptor::default())
}

/// A buffer with a render pass and a compute pass.
fn passes(view: TextureView, label: &str) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(Some(label));
    encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("clear"),
        color_attachments: &[Some(RenderPassColorAttachment::clear(
            view,
            Color::new(0.25, 0.5, 0.75, 1.0),
        ))],
        ..RenderPassDescriptor::default()
    });
    encoder
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("empty"),
        })
        .end();
    encoder.finish()
}

#[test]
fn null_delivers_identity_late_and_in_order() -> Result {
    let mut device = null(2)?;
    let view = target(&mut device)?;
    assert_eq!(device.timestamp_support(), TimestampSupport::Unsupported);
    let support = device.enable_pass_timing(&PassTimingDescriptor::default())?;
    assert_eq!(support, TimestampSupport::Unsupported);
    let mut submitted = Vec::new();
    for _ in 0..3 {
        let frame = device.begin_frame()?;
        let index = device.submit([passes(view, "a"), passes(view, "b")])?;
        device.end_frame()?;
        submitted.push((index, frame.index));
    }
    let mut report = PassTimes::default();
    // Latency 2: only the first submission has retired.
    assert!(device.poll_pass_times(&mut report)?);
    assert!(!device.poll_pass_times(&mut report)?);
    device.wait_idle()?;
    let mut delivered = vec![(report.submission(), report.frame())];
    let mut expected_passes = Vec::new();
    for buffer in 0..2 {
        expected_passes.push((buffer, 0, PassKind::Render, PassTime::Unsupported));
        expected_passes.push((buffer, 1, PassKind::Compute, PassTime::Unsupported));
    }
    let seen: Vec<_> = report
        .passes()
        .iter()
        .map(|p| (p.buffer, p.pass, p.kind, p.time))
        .collect();
    assert_eq!(seen, expected_passes);
    assert_eq!(report.cpu().queue, None);
    assert_eq!(report.cpu().record, None);
    assert!(report.cpu().total >= report.cpu().validate);
    while device.poll_pass_times(&mut report)? {
        delivered.push((report.submission(), report.frame()));
    }
    let expected: Vec<_> = submitted
        .iter()
        .map(|(index, frame)| (Some(*index), Some(*frame)))
        .collect();
    assert_eq!(delivered, expected);
    Ok(())
}

#[test]
fn full_ring_skips_and_counts() -> Result {
    let mut device = null(0)?;
    let view = target(&mut device)?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 1))?;
    let first = device.submit([passes(view, "a")])?;
    device.submit([passes(view, "b")])?;
    device.submit([passes(view, "c")])?;
    // Re-enabling would drop an undelivered report.
    assert!(matches!(
        device.enable_pass_timing(&PassTimingDescriptor::default()),
        Err(RhiError::Frame { .. })
    ));
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!(report.submission(), Some(first));
    // Skips after the first slotted submission belong to the next report.
    assert_eq!(report.skipped_submissions(), 0);
    assert_eq!((report.passes().len(), report.untimed_passes()), (1, 1));
    assert!(!device.poll_pass_times(&mut report)?);
    // The slot is free again; the next report owns the two skips before it.
    let fourth = device.submit([passes(view, "d")])?;
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!(
        (report.submission(), report.skipped_submissions()),
        (Some(fourth), 2)
    );
    Ok(())
}

#[test]
fn rejected_submissions_and_uploads_take_no_identity() -> Result {
    let mut device = null(0)?;
    let view = target(&mut device)?;
    device.enable_pass_timing(&PassTimingDescriptor::new(4, 1))?;
    let usage = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
    let a = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 16,
        usage,
    })?;
    let mut bad = CommandEncoder::new(Some("bad"));
    bad.copy_buffer_to_buffer(a, 0, a, 0, 32);
    assert!(device.submit([bad.finish()]).is_err());
    // Staged uploads travel as an internal first buffer; identities count the caller's.
    device.upload_buffer(a, 0, &[7; 16])?;
    let index = device.submit([CommandEncoder::new(None).finish(), passes(view, "x")])?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!(report.submission(), Some(index));
    assert_eq!(report.skipped_submissions(), 0);
    let buffers: Vec<_> = report.passes().iter().map(|p| (p.buffer, p.pass)).collect();
    assert_eq!(buffers, [(1, 0), (1, 1)]);
    Ok(())
}

#[test]
fn timing_is_opt_in_and_memory_reports_are_backend_specific() -> Result {
    let instance = Instance::new(&InstanceDescriptor::null());
    let mut device = instance
        .adapters()
        .remove(0)
        .request_device(&DeviceDescriptor::default())?;
    let mut report = PassTimes::default();
    device.submit([])?;
    device.wait_idle()?;
    assert!(!device.poll_pass_times(&mut report)?);
    assert_eq!(report.submission(), None);
    assert_eq!(device.memory_report(), None);
    assert!(matches!(
        device.enable_pass_timing(&PassTimingDescriptor::new(MAX_TIMED_PASSES + 1, 1)),
        Err(RhiError::LimitExceeded { .. })
    ));
    device.simulate_device_loss();
    assert!(matches!(
        device.poll_pass_times(&mut report),
        Err(RhiError::DeviceLost)
    ));
    Ok(())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines and timestamps"]
fn native_measures_passes() -> Result {
    let instance = Instance::try_new(
        &InstanceDescriptor {
            backends: Backends::VULKAN,
            ..Default::default()
        },
        Provider::Native,
    )?;
    let adapter = instance
        .try_adapters()?
        .into_iter()
        .find(|a| a.features().contains(DeviceFeatures::PASS_TIMESTAMPS))
        .ok_or("no adapter with timestamp queries")?;
    eprintln!("{:?}", adapter.info());
    // Without the feature the device reports, but never measures.
    let mut plain = adapter.request_device(&DeviceDescriptor::default())?;
    assert_eq!(
        plain.enable_pass_timing(&PassTimingDescriptor::default())?,
        TimestampSupport::Unsupported
    );
    let view = target(&mut plain)?;
    let index = plain.submit([passes(view, "plain")])?;
    plain.wait(index)?;
    let mut report = PassTimes::default();
    assert!(plain.poll_pass_times(&mut report)?);
    assert!(
        report
            .passes()
            .iter()
            .all(|p| p.time == PassTime::Unsupported)
    );

    let mut device = adapter.request_device_with_features(
        &DeviceDescriptor::default(),
        DeviceFeatures::PASS_TIMESTAMPS,
    )?;
    let support = device.enable_pass_timing(&PassTimingDescriptor::new(3, 2))?;
    assert!(matches!(support, TimestampSupport::Measured { period_ns } if period_ns > 0.0));
    let before = device.memory_report().ok_or("no memory report")?;
    let bytes = 1 << 20;
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes,
        usage: BufferUsages::COPY_DST,
    })?;
    let with = device.memory_report().ok_or("no memory report")?;
    assert!(with.allocated >= before.allocated + bytes);
    assert_eq!(with.allocations, before.allocations + 1);
    // Every resource has memory of its own.
    assert_eq!(
        (with.reserved, with.blocks),
        (with.allocated, with.allocations)
    );
    device.destroy_buffer(buffer)?;
    assert_eq!(device.memory_report(), Some(before));
    let view = target(&mut device)?;
    for round in 0..4 {
        let index = device.submit([passes(view, "a"), passes(view, "b")])?;
        device.wait(index)?;
        assert!(device.poll_pass_times(&mut report)?);
        assert_eq!(report.submission(), Some(index));
        assert_eq!(report.untimed_passes(), 1);
        let times: Vec<_> = report.passes().iter().map(|p| p.time).collect();
        eprintln!("round {round}: {times:?} {:?}", report.cpu());
        assert_eq!(times.len(), 3);
        assert!(times.iter().all(|t| matches!(t, PassTime::Measured(_))));
        let cpu = report.cpu();
        let (record, queue) = (
            cpu.record.ok_or("no recording time")?,
            cpu.queue.ok_or("no queue time")?,
        );
        assert!(!record.is_zero() && !queue.is_zero() && record + queue <= cpu.execute);
    }
    // Both slots pending at once, a submission without passes, and re-enabling.
    let first = device.submit([passes(view, "a")])?;
    let empty = device.submit([])?;
    device.wait(empty)?;
    for index in [first, empty] {
        assert!(device.poll_pass_times(&mut report)?);
        assert_eq!(report.submission(), Some(index));
    }
    assert!(report.passes().is_empty());
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 1))?;
    let index = device.submit([passes(view, "c")])?;
    device.wait(index)?;
    assert!(device.poll_pass_times(&mut report)?);
    assert!(matches!(
        report.passes(),
        [PassTiming {
            time: PassTime::Measured(_),
            ..
        }]
    ));
    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
#[ignore = "requires a wgpu Vulkan adapter with timestamp queries"]
fn wgpu_measures_passes_and_reports_memory() -> Result {
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .adapters()
        .into_iter()
        .find(|a| a.features().contains(DeviceFeatures::PASS_TIMESTAMPS))
        .ok_or("no adapter with timestamp queries")?;
    eprintln!("{:?}", adapter.info());
    // Without the feature the device reports, but never measures.
    let mut plain = adapter.request_device(&DeviceDescriptor::default())?;
    assert_eq!(
        plain.enable_pass_timing(&PassTimingDescriptor::default())?,
        TimestampSupport::Unsupported
    );
    let view = target(&mut plain)?;
    let index = plain.submit([passes(view, "plain")])?;
    plain.wait(index)?;
    let mut report = PassTimes::default();
    assert!(plain.poll_pass_times(&mut report)?);
    assert!(
        report
            .passes()
            .iter()
            .all(|p| p.time == PassTime::Unsupported)
    );
    assert!(report.cpu().queue.is_some() && report.cpu().record.is_some());

    let mut device = adapter.request_device_with_features(
        &DeviceDescriptor::default(),
        DeviceFeatures::PASS_TIMESTAMPS,
    )?;
    let support = device.enable_pass_timing(&PassTimingDescriptor::new(3, 2))?;
    assert!(matches!(support, TimestampSupport::Measured { period_ns } if period_ns > 0.0));
    let memory = device.memory_report().ok_or("no allocator report")?;
    assert!(memory.allocated > 0 && memory.reserved >= memory.allocated);
    let view = target(&mut device)?;
    for round in 0..4 {
        let index = device.submit([passes(view, "a"), passes(view, "b")])?;
        device.wait(index)?;
        let mut tries = 0;
        while !device.poll_pass_times(&mut report)? {
            tries += 1;
            assert!(tries < 1000, "timestamps never mapped");
            device.wait(index)?;
        }
        assert_eq!(report.submission(), Some(index));
        assert_eq!(report.untimed_passes(), 1);
        let times: Vec<_> = report.passes().iter().map(|p| p.time).collect();
        eprintln!("round {round}: {times:?} {:?}", report.cpu());
        assert_eq!(times.len(), 3);
        assert!(times.iter().all(|t| matches!(t, PassTime::Measured(_))));
        let cpu = report.cpu();
        let (Some(record), Some(queue)) = (cpu.record, cpu.queue) else {
            return Err("wgpu must time recording and queue submission".into());
        };
        assert!(record + queue <= cpu.execute && cpu.execute <= cpu.total);
    }
    Ok(())
}
