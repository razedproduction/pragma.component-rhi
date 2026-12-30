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

/// Two depth textures and two buffers to copy between.
struct Copied {
    depth: [Texture; 2],
    buffers: [Buffer; 2],
}

const SIDE: u32 = 256;
const DATA: BufferUsages = BufferUsages::COPY_SRC.union(BufferUsages::COPY_DST);

impl Copied {
    fn new(device: &mut Device) -> std::result::Result<Self, RhiError> {
        let mut depth = |usage| {
            device.create_texture(&TextureDescriptor {
                size: Extent3d {
                    width: SIDE,
                    height: SIDE,
                    depth_or_array_layers: 1,
                },
                format: TextureFormat::Depth32Float,
                usage: usage | TextureUsages::RENDER_ATTACHMENT,
                ..TextureDescriptor::default()
            })
        };
        let depth = [
            depth(TextureUsages::COPY_SRC)?,
            depth(TextureUsages::COPY_DST)?,
        ];
        let mut buffer = || {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: 1 << 20,
                usage: DATA,
            })
        };
        let buffers = [buffer()?, buffer()?];
        Ok(Self { depth, buffers })
    }

    /// The lower right quarter of one depth texture to the other, then a buffer and a clear.
    fn copy(&self, copies: &mut CopyPass<'_>) {
        let at = |texture| TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d {
                x: SIDE / 2,
                y: SIDE / 2,
                z: 0,
            },
        };
        let size = Extent3d {
            width: SIDE / 2,
            height: SIDE / 2,
            depth_or_array_layers: 1,
        };
        copies.copy_texture_to_texture(at(self.depth[0]), at(self.depth[1]), size);
        copies.copy_buffer_to_buffer(self.buffers[0], 0, self.buffers[1], 0, 1 << 20);
        copies.clear_buffer(self.buffers[0], 0, None);
    }
}

/// Copy passes among the others, and copies in none: render, copies, compute, an empty copy pass.
fn mixed(view: TextureView, copied: &Copied) -> CommandBuffer {
    let mut encoder = CommandEncoder::new(Some("mixed"));
    encoder.clear_buffer(copied.buffers[0], 0, Some(4));
    encoder.begin_render_pass(&RenderPassDescriptor {
        color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::WHITE))],
        ..RenderPassDescriptor::default()
    });
    copied.copy(&mut encoder.begin_copy_pass());
    encoder.clear_buffer(copied.buffers[0], 0, Some(4));
    encoder
        .begin_compute_pass(&ComputePassDescriptor::default())
        .end();
    encoder.begin_copy_pass().end();
    encoder.clear_buffer(copied.buffers[0], 0, Some(4));
    encoder.finish()
}

const MIXED: [PassKind; 4] = [
    PassKind::Render,
    PassKind::Copy,
    PassKind::Compute,
    PassKind::Copy,
];

fn identities(report: &PassTimes) -> Vec<(u32, u32, PassKind)> {
    let passes = report.passes().iter();
    passes.map(|p| (p.buffer, p.pass, p.kind)).collect()
}

/// The rules every provider keeps: identity in the order of recording, and what finds no room is
/// counted, whichever kind it is. `check` sees each report.
fn copy_passes_report(device: &mut Device, check: impl Fn(&PassTimes)) -> Result {
    let view = target(device)?;
    let copied = Copied::new(device)?;
    // Room for all eight, for all but the last, for the first two, and for one.
    for (room, left) in [(8, 0), (7, 1), (2, 6), (1, 7)] {
        device.enable_pass_timing(&PassTimingDescriptor::new(room, 2))?;
        // Uploads go ahead in a buffer of their own, which is no pass.
        device.upload_buffer(copied.buffers[1], 0, &[7; 16])?;
        let index = device.submit([mixed(view, &copied), mixed(view, &copied)])?;
        device.wait(index)?;
        let mut report = PassTimes::default();
        assert!(device.poll_pass_times(&mut report)?);
        let mut expected = Vec::new();
        for buffer in 0..2 {
            for (pass, kind) in (0..).zip(MIXED) {
                expected.push((buffer, pass, kind));
            }
        }
        expected.truncate(room as usize);
        assert_eq!(identities(&report), expected);
        assert_eq!(report.untimed_passes(), left);
        check(&report);
    }
    Ok(())
}

#[test]
fn copy_passes_have_a_place_among_the_others() -> Result {
    copy_passes_report(&mut null(0)?, |report| {
        let unsupported = |p: &PassTiming| p.time == PassTime::Unsupported;
        assert!(report.passes().iter().all(unsupported));
    })
}

/// A copy pass does what the same calls on the encoder do, with their errors.
fn copy_passes_only_measure(device: &mut Device) -> Result {
    let size = 16;
    let mut buffer = || {
        device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: DATA,
        })
    };
    let (a, b) = (buffer()?, buffer()?);
    device.write_buffer(a, 0, &[7; 16])?;
    let mut encoder = CommandEncoder::new(Some("copies"));
    encoder.clear_buffer(b, 0, None);
    let mut copies = encoder.begin_copy_pass();
    copies.copy_buffer_to_buffer(a, 0, b, 0, size);
    copies.clear_buffer(b, 8, None);
    // Nothing to move, but still one of the pass.
    copies.copy_buffer_to_buffer(a, 0, b, 0, 0);
    copies.end();
    encoder.copy_buffer_to_buffer(a, 0, b, 12, 4);
    // Without `end`, the pass holds what was recorded with it.
    encoder.begin_copy_pass().clear_buffer(b, 0, Some(4));
    encoder.clear_buffer(a, 0, None);
    let commands = encoder.finish();
    assert_eq!(commands.len(), 1 + (1 + 3) + 1 + (1 + 1) + 1);
    device.submit([commands])?;
    let expected = [0, 0, 0, 0, 7, 7, 7, 7, 0, 0, 0, 0, 7, 7, 7, 7];
    assert_eq!(device.read_buffer(b, 0, size)?, expected);
    assert_eq!(device.read_buffer(a, 0, size)?, [0; 16]);

    let mut encoder = CommandEncoder::new(Some("wrong"));
    encoder.begin_copy_pass().clear_buffer(a, 0, Some(20));
    assert!(matches!(
        device.submit([encoder.finish()]),
        Err(RhiError::InvalidCommand { command: "clear_buffer", label, .. })
            if label.as_deref() == Some("wrong")
    ));
    Ok(())
}

#[test]
fn copy_passes_change_nothing_else() -> Result {
    copy_passes_only_measure(&mut null(0)?)
}

/// The report of a lost device never comes; a new one times copies as the first did.
fn copy_passes_after_a_loss(adapter: &Adapter) -> Result {
    let desc = DeviceDescriptor::default();
    let open = || adapter.request_device_with_features(&desc, DeviceFeatures::PASS_TIMESTAMPS);
    let mut report = PassTimes::default();
    let mut lost = open()?;
    lost.enable_pass_timing(&PassTimingDescriptor::default())?;
    let (view, copied) = (target(&mut lost)?, Copied::new(&mut lost)?);
    lost.submit([mixed(view, &copied)])?;
    lost.simulate_device_loss();
    assert!(matches!(
        lost.poll_pass_times(&mut report),
        Err(RhiError::DeviceLost)
    ));
    assert!(matches!(
        lost.submit([mixed(view, &copied)]),
        Err(RhiError::DeviceLost)
    ));
    assert_eq!(report, PassTimes::default());
    drop(lost);

    let mut device = open()?;
    let (view, copied) = (target(&mut device)?, Copied::new(&mut device)?);
    let support = device.enable_pass_timing(&PassTimingDescriptor::default())?;
    let index = device.submit([mixed(view, &copied)])?;
    device.wait(index)?;
    assert!(device.poll_pass_times(&mut report)?);
    let kinds: Vec<_> = report.passes().iter().map(|p| p.kind).collect();
    assert_eq!(kinds, MIXED);
    let measured = matches!(support, TimestampSupport::Measured { .. });
    let timed = |p: &PassTiming| matches!(p.time, PassTime::Measured(_)) == measured;
    assert!(report.passes().iter().all(timed), "{report:?}");
    Ok(())
}

#[test]
fn a_new_device_times_copies_after_a_loss() -> Result {
    let instance = Instance::new(&InstanceDescriptor::null());
    copy_passes_after_a_loss(&instance.adapters().remove(0))
}

/// The submissions that a time of its own is for: passes, copies alone, uploads alone, nothing.
fn kinds_of_work(device: &mut Device) -> std::result::Result<Vec<SubmissionIndex>, RhiError> {
    let view = target(device)?;
    let copied = Copied::new(device)?;
    let mut copies = CommandEncoder::new(None);
    copies.copy_buffer_to_buffer(copied.buffers[0], 0, copied.buffers[1], 0, 1 << 20);
    let mut submitted = vec![
        device.submit([passes(view, "passes")])?,
        device.submit([copies.finish()])?,
    ];
    device.upload_buffer(copied.buffers[1], 0, &[7; 1 << 18])?;
    submitted.extend(device.flush_uploads()?);
    submitted.push(device.submit([])?);
    assert_eq!(submitted.len(), 4);
    Ok(submitted)
}

/// Every report that is ready, as submission and time of the submission.
fn gpu_times(
    device: &mut Device,
) -> std::result::Result<Vec<(Option<SubmissionIndex>, PassTime)>, RhiError> {
    let mut report = PassTimes::default();
    let mut times = Vec::new();
    while device.poll_pass_times(&mut report)? {
        times.push((report.submission(), report.gpu()));
    }
    Ok(times)
}

#[test]
fn a_submission_without_timestamps_says_so() -> Result {
    let mut device = null(0)?;
    assert_eq!(PassTimes::default().gpu(), PassTime::Unsupported);
    device.enable_pass_timing(&PassTimingDescriptor::default())?;
    let submitted = kinds_of_work(&mut device)?;
    let expected: Vec<_> = submitted
        .iter()
        .map(|index| (Some(*index), PassTime::Unsupported))
        .collect();
    assert_eq!(gpu_times(&mut device)?, expected);
    Ok(())
}

/// A test says how slow the GPU is; submissions keep what was set when they were made.
fn a_slow_gpu(device: &mut Device) -> Result {
    let slow = core::time::Duration::from_millis(40);
    let fast = core::time::Duration::from_micros(50);
    device.enable_pass_timing(&PassTimingDescriptor::new(4, 6))?;
    device.simulate_gpu_time(Some(slow));
    let mut expected: Vec<_> = kinds_of_work(device)?
        .iter()
        .map(|index| (Some(*index), PassTime::Measured(slow)))
        .collect();
    device.simulate_gpu_time(Some(fast));
    let last = device.submit([])?;
    expected.push((Some(last), PassTime::Measured(fast)));
    device.simulate_gpu_time(None);
    device.wait(last)?;
    assert_eq!(gpu_times(device)?, expected);
    Ok(())
}

#[test]
fn a_test_sets_the_gpu_time() -> Result {
    let mut device = null(2)?;
    a_slow_gpu(&mut device)?;
    device.submit([])?;
    device.wait_idle()?;
    let times = gpu_times(&mut device)?;
    assert!(matches!(times[..], [(_, PassTime::Unsupported)]));
    // The passes stay as they were: Null has no time for them.
    device.simulate_gpu_time(Some(core::time::Duration::ZERO));
    let view = target(&mut device)?;
    let index = device.submit([passes(view, "a")])?;
    device.wait(index)?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!(report.gpu(), PassTime::Measured(core::time::Duration::ZERO));
    let unsupported = |p: &PassTiming| p.time == PassTime::Unsupported;
    assert!(report.passes().iter().all(unsupported));
    Ok(())
}

/// A program that forgot the feature finds out on Null, too.
#[test]
fn a_gpu_time_needs_the_feature() -> Result {
    let instance = Instance::new(&InstanceDescriptor::null());
    let mut device = instance
        .adapters()
        .remove(0)
        .request_device(&DeviceDescriptor::default())?;
    device.simulate_gpu_time(Some(core::time::Duration::from_millis(1)));
    device.enable_pass_timing(&PassTimingDescriptor::default())?;
    device.submit([])?;
    let times = gpu_times(&mut device)?;
    assert!(matches!(times[..], [(_, PassTime::Unsupported)]));
    Ok(())
}

/// Every report that is ready, as submission, frame, whether it ends the frame, and skips.
type Ends = Vec<(Option<SubmissionIndex>, Option<u64>, bool, u64)>;
fn ends(device: &mut Device) -> std::result::Result<Ends, RhiError> {
    let mut report = PassTimes::default();
    let mut all = Vec::new();
    while device.poll_pass_times(&mut report)? {
        all.push((
            report.submission(),
            report.frame(),
            report.ends_frame(),
            report.skipped_submissions(),
        ));
    }
    Ok(all)
}

#[test]
fn the_last_report_of_a_frame_says_so() -> Result {
    let mut device = null(0)?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 3))?;
    let loading = device.submit([])?;
    let frame = device.begin_frame()?.index;
    let (a, b) = (device.submit([])?, device.submit([])?);
    device.end_frame()?;
    // A frame without a submission has no report, and does not end the one before it again.
    device.begin_frame()?;
    device.end_frame()?;
    assert_eq!(
        ends(&mut device)?,
        [
            (Some(loading), None, false, 0),
            (Some(a), Some(frame), false, 0),
            (Some(b), Some(frame), true, 0),
        ]
    );
    // What is asked for before the end of the frame cannot know that it was the last.
    let frame = device.begin_frame()?.index;
    let early = device.submit([])?;
    assert_eq!(ends(&mut device)?, [(Some(early), Some(frame), false, 0)]);
    device.end_frame()?;
    assert_eq!(ends(&mut device)?, []);
    // Work between two frames belongs to none.
    let between = device.submit([])?;
    device.begin_frame()?;
    device.end_frame()?;
    assert_eq!(ends(&mut device)?, [(Some(between), None, false, 0)]);
    Ok(())
}

#[test]
fn a_frame_whose_last_submission_was_skipped_has_no_end() -> Result {
    let mut device = null(0)?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 1))?;
    let first = device.begin_frame()?.index;
    let a = device.submit([])?;
    device.submit([])?;
    device.end_frame()?;
    assert_eq!(ends(&mut device)?, [(Some(a), Some(first), false, 0)]);
    let second = device.begin_frame()?.index;
    let b = device.submit([])?;
    device.end_frame()?;
    assert_eq!(ends(&mut device)?, [(Some(b), Some(second), true, 1)]);
    Ok(())
}

#[cfg(feature = "native")]
fn native_adapter() -> std::result::Result<Adapter, Box<dyn std::error::Error>> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    let adapters = Instance::try_new(&desc, Provider::Native)?.try_adapters()?;
    let timed = |a: &Adapter| a.features().contains(DeviceFeatures::PASS_TIMESTAMPS);
    let found = adapters.into_iter().find(timed);
    Ok(found.ok_or("no adapter with timestamp queries")?)
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines and timestamps"]
fn native_measures_copy_passes() -> Result {
    let adapter = native_adapter()?;
    let desc = DeviceDescriptor::default();
    let mut device =
        adapter.request_device_with_features(&desc, DeviceFeatures::PASS_TIMESTAMPS)?;
    copy_passes_only_measure(&mut device)?;
    copy_passes_report(&mut device, |report| {
        eprintln!(
            "copy passes: {:?}",
            report.passes().iter().map(|p| p.time).collect::<Vec<_>>()
        );
        let measured = |p: &PassTiming| matches!(p.time, PassTime::Measured(_));
        assert!(report.passes().iter().all(measured));
    })?;
    // Copies that move something take time; no provider may call that zero.
    let copied = Copied::new(&mut device)?;
    let mut encoder = CommandEncoder::new(None);
    copied.copy(&mut encoder.begin_copy_pass());
    let index = device.submit([encoder.finish()])?;
    device.wait(index)?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    let [copies] = report.passes() else {
        return Err("one pass was recorded".into());
    };
    assert!(matches!(copies.time, PassTime::Measured(t) if !t.is_zero()));
    copy_passes_after_a_loss(&adapter)?;
    // Without the feature nothing pretends to measure.
    let mut plain = adapter.request_device(&desc)?;
    copy_passes_report(&mut plain, |report| {
        let unsupported = |p: &PassTiming| p.time == PassTime::Unsupported;
        assert!(report.passes().iter().all(unsupported));
    })
}

/// How many commands a copy pass adds, from the most that one submission holds: none without
/// timing, and with it two for each pass that is timed.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines and timestamps"]
fn native_copy_passes_add_two_commands_when_timed() -> Result {
    const MOST: usize = MAX_SUBMISSION_COMMANDS;
    let desc = DeviceDescriptor::default();
    let mut device =
        native_adapter()?.request_device_with_features(&desc, DeviceFeatures::PASS_TIMESTAMPS)?;
    let view = target(&mut device)?;
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: 4,
        usage: DATA,
    })?;
    // Three copy passes, two of them empty, then the cheapest commands there are: `count` in all.
    let copies = |count: usize| {
        let mut encoder = CommandEncoder::new(None);
        encoder.begin_copy_pass().end();
        encoder.begin_copy_pass().clear_buffer(buffer, 0, None);
        encoder.begin_copy_pass().end();
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            color_attachments: &[Some(RenderPassColorAttachment::clear(view, Color::WHITE))],
            ..RenderPassDescriptor::default()
        });
        // The clear, and the beginning and end of this pass, are the other three.
        for _ in 3..count {
            pass.set_stencil_reference(0);
        }
        pass.end();
        encoder.finish()
    };
    let mut fits = |count: usize| -> std::result::Result<bool, RhiError> {
        match device.submit([copies(count)]) {
            Ok(index) => device.wait(index).map(|()| true),
            Err(RhiError::LimitExceeded {
                limit: "commands per submission",
                ..
            }) => Ok(false),
            Err(other) => Err(other),
        }
    };
    assert!(fits(MOST)?);
    assert!(!fits(MOST + 1)?);
    // Room to time two of the four.
    device.enable_pass_timing(&PassTimingDescriptor::new(2, 2))?;
    let mut fits = |count: usize| device.submit([copies(count)]);
    assert!(fits(MOST - 3).is_err());
    let index = fits(MOST - 4)?;
    device.wait(index)?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!((report.passes().len(), report.untimed_passes()), (2, 2));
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

/// A submission the backend refuses after its checks gives the only slot back, and the next
/// reports are complete.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines, timestamps and BC"]
fn native_refused_execution_frees_the_slot() -> Result {
    let features = DeviceFeatures::PASS_TIMESTAMPS | DeviceFeatures::TEXTURE_COMPRESSION_BC;
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..Default::default()
    };
    let adapters = Instance::try_new(&desc, Provider::Native)?.try_adapters()?;
    let Some(adapter) = adapters.iter().find(|a| a.features().contains(features)) else {
        eprintln!("skipped: no BC or no timestamps");
        return Ok(());
    };
    let mut device =
        adapter.request_device_with_features(&DeviceDescriptor::default(), features)?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 2))?;
    let view = target(&mut device)?;
    let blocks = TextureDescriptor {
        label: None,
        size: Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        mip_level_count: 3,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Bc1RgbaUnorm,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST,
    };
    let (texture, other) = (
        device.create_texture(&blocks)?,
        device.create_texture(&blocks)?,
    );
    let at = |texture, mip_level| TexelCopyTextureInfo {
        texture,
        mip_level,
        origin: Origin3d::default(),
    };
    for _ in 0..3 {
        // Vulkan cannot copy the 2 by 2 texels of mip 2 into the 4 by 4 of mip 1.
        let mut copy = CommandEncoder::new(None);
        let size = Extent3d {
            width: 4,
            height: 4,
            depth_or_array_layers: 1,
        };
        copy.copy_texture_to_texture(at(texture, 2), at(other, 1), size);
        let refused = device.submit([passes(view, "refused"), copy.finish()]);
        assert!(
            matches!(refused, Err(RhiError::Backend { .. })),
            "{refused:?}"
        );

        let index = device.submit([passes(view, "next")])?;
        device.wait(index)?;
        let mut report = PassTimes::default();
        assert!(device.poll_pass_times(&mut report)?);
        assert_eq!(report.submission(), Some(index));
        assert_eq!(report.skipped_submissions(), 0);
        let times = report.passes();
        assert!(!times.is_empty());
        assert!(
            times
                .iter()
                .all(|p| matches!(p.time, PassTime::Measured(_)))
        );
    }
    Ok(())
}

/// The time of a whole submission holds every pass, and there is one without passes, too: for
/// uploads, for copies, and for all the passes that one report has room for.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines and timestamps"]
fn native_measures_submissions() -> Result {
    let adapter = native_adapter()?;
    let desc = DeviceDescriptor::default();
    let mut device =
        adapter.request_device_with_features(&desc, DeviceFeatures::PASS_TIMESTAMPS)?;
    let most = PassTimingDescriptor::new(MAX_TIMED_PASSES, 6);
    device.enable_pass_timing(&most)?;
    let submitted = kinds_of_work(&mut device)?;
    device.wait_idle()?;
    let times = gpu_times(&mut device)?;
    eprintln!("submissions: {times:?}");
    let indices: Vec<_> = times.iter().filter_map(|(index, _)| *index).collect();
    assert_eq!(indices, submitted);
    let measured = |t: &(_, PassTime)| matches!(t.1, PassTime::Measured(_));
    assert!(times.iter().all(measured));
    // What moves bytes takes time.
    for (_, time) in &times[1..3] {
        assert!(matches!(time, PassTime::Measured(t) if !t.is_zero()));
    }

    let view = target(&mut device)?;
    let copied = Copied::new(&mut device)?;
    let many: Vec<_> = (0..65).map(|_| mixed(view, &copied)).collect();
    let index = device.submit(many)?;
    device.wait(index)?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    assert_eq!((report.passes().len(), report.untimed_passes()), (256, 4));
    let PassTime::Measured(whole) = report.gpu() else {
        return Err(format!("{:?}", report.gpu()).into());
    };
    let mut sum = core::time::Duration::ZERO;
    for pass in report.passes() {
        let PassTime::Measured(time) = pass.time else {
            return Err(format!("{pass:?}").into());
        };
        sum += time;
    }
    eprintln!("submission {whole:?}, its passes {sum:?}");
    assert!(whole >= sum && !sum.is_zero());

    a_slow_gpu(&mut device)?;
    // Without the feature nothing pretends to measure.
    let mut plain = adapter.request_device(&desc)?;
    plain.enable_pass_timing(&most)?;
    kinds_of_work(&mut plain)?;
    plain.wait_idle()?;
    let unsupported = |t: &(_, PassTime)| t.1 == PassTime::Unsupported;
    assert!(gpu_times(&mut plain)?.iter().all(unsupported));
    Ok(())
}

/// The bytes of the belt go ahead of the commands, and count.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines and timestamps"]
fn native_measures_uploads_ahead_of_the_commands() -> Result {
    const SIZE: usize = 16 << 20;
    let mut device = native_adapter()?.request_device_with_features(
        &DeviceDescriptor::default(),
        DeviceFeatures::PASS_TIMESTAMPS,
    )?;
    device.enable_pass_timing(&PassTimingDescriptor::new(1, 1))?;
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: SIZE as u64,
        usage: DATA,
    })?;
    let data = vec![7; SIZE];
    // The first use of the buffer also zeroes it.
    device.upload_buffer(buffer, 0, &data)?;
    device.flush_uploads()?;
    device.wait_idle()?;
    let mut report = PassTimes::default();
    assert!(device.poll_pass_times(&mut report)?);
    let mut fastest = |work: &dyn Fn(&mut Device) -> std::result::Result<(), RhiError>| {
        let mut best = core::time::Duration::MAX;
        for _ in 0..5 {
            work(&mut device)?;
            let index = device.submit([])?;
            device.wait(index)?;
            assert!(device.poll_pass_times(&mut report)?);
            assert_eq!(report.submission(), Some(index));
            match report.gpu() {
                PassTime::Measured(time) => best = best.min(time),
                other => panic!("{other:?}"),
            }
        }
        Ok::<_, RhiError>(best)
    };
    let nothing = fastest(&|_| Ok(()))?;
    let belt = fastest(&|d| d.upload_buffer(buffer, 0, &data))?;
    eprintln!("nothing {nothing:?}, uploaded {belt:?}");
    assert!(belt > nothing * 4, "{belt:?} {nothing:?}");
    Ok(())
}
