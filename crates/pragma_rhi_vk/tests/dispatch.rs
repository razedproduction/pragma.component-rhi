//! The leaf compute translator rejects what the facade would already have rejected
//! (defense in depth, DECISIONS.md #53), and runs a reviewed kernel end to end. Run with
//! `--ignored` on Vulkan hardware.
#![forbid(unsafe_code)]
#![allow(clippy::chunks_exact_to_as_chunks)]
use pragma_rhi_vk::{
    Adapter, BufferKind, BufferUse, Command, Error, GroupEntry, LayoutBinding, Loader, Stages,
    Transfer, TrustedModule,
};

type T = Result<(), Error>;

fn adapter() -> Result<Adapter, Error> {
    Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)
}

const fn storage() -> BufferUse {
    BufferUse::new(true, false, false)
}

fn particle_layout(d: &mut pragma_rhi_vk::Device) -> Result<u64, Error> {
    let cs = Stages::new(true, false, false);
    d.create_set_layout(&[
        LayoutBinding::new(0, BufferKind::Storage, false, cs),
        LayoutBinding::new(1, BufferKind::Uniform, false, cs),
    ])
}

#[test]
#[ignore = "Vulkan hardware"]
fn runs_the_particle_kernel_and_rejects_bad_streams() -> T {
    let a = adapter()?;
    let mut d = a.open()?;
    let particles = d.allocate_buffer(64 * 16, storage())?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let plain = d.allocate_buffer(256, BufferUse::new(false, false, false))?;
    let layout = particle_layout(&mut d)?;
    // Structural dedupe: the same layout is the same object.
    assert_eq!(layout, particle_layout(&mut d)?);
    let pipeline_layout = d.create_pipeline_layout(&[layout])?;
    let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
    let pipeline = d.create_compute_pipeline(pipeline_layout, module)?;
    assert_eq!(
        pipeline,
        d.create_compute_pipeline(pipeline_layout, module)?
    );
    // A layout that disagrees with the module's interface.
    let cs = Stages::new(true, false, false);
    let wrong = d.create_set_layout(&[
        LayoutBinding::new(0, BufferKind::Uniform, false, cs),
        LayoutBinding::new(1, BufferKind::Uniform, false, cs),
    ])?;
    let wrong_layout = d.create_pipeline_layout(&[wrong])?;
    assert!(d.create_compute_pipeline(wrong_layout, module).is_err());
    // Groups: a buffer without the layout's usage, a missing binding and an oversized range.
    assert!(
        d.create_bind_group(
            layout,
            &[
                GroupEntry::new(0, plain, 0, 256),
                GroupEntry::new(1, params, 0, 16)
            ]
        )
        .is_err()
    );
    assert!(
        d.create_bind_group(layout, &[GroupEntry::new(0, particles, 0, 1024)])
            .is_err()
    );
    assert!(
        d.create_bind_group(
            layout,
            &[
                GroupEntry::new(0, particles, 0, 4096),
                GroupEntry::new(1, params, 0, 16)
            ]
        )
        .is_err()
    );
    let group = d.create_bind_group(
        layout,
        &[
            GroupEntry::new(0, particles, 0, 1024),
            GroupEntry::new(1, params, 0, 16),
        ],
    )?;
    let mut words = Vec::new();
    for i in 0..64i32 {
        words.extend_from_slice(&[i, 1000, 3, 0].map(i32::to_le_bytes).concat());
    }
    d.write(particles, 0, &words)?;
    let mut block = Vec::new();
    for w in [64u32, 2, 0, 0] {
        block.extend_from_slice(&w.to_le_bytes());
    }
    d.write(params, 0, &block)?;
    let run = [
        Command::Pipeline(pipeline),
        Command::Group {
            index: 0,
            group,
            first: 0,
            count: 0,
        },
        Command::Dispatch([1, 1, 1]),
    ];
    d.submit_commands(&run, &[], 1)?;
    d.poll(Some(1))?;
    let out = d.read(particles, 0, 16)?;
    // One step: velocity.y -= gravity, position += velocity.
    let q: Vec<i32> = out
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(q, [3, 998, 3, -2]);
    // Rejected streams leave the device usable and record nothing.
    let bad: [&[Command]; 8] = [
        &[Command::Dispatch([1, 1, 1])],
        &[Command::Pipeline(pipeline), Command::Dispatch([1, 1, 1])],
        &[Command::Pipeline(u64::MAX)],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group: u64::MAX,
                first: 0,
                count: 0,
            },
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                first: 0,
                count: 1,
            },
            Command::Dispatch([1, 1, 1]),
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 9,
                group,
                first: 0,
                count: 0,
            },
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                first: 0,
                count: 0,
            },
            Command::Dispatch([u32::MAX, 1, 1]),
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                first: 0,
                count: 0,
            },
            Command::DispatchIndirect(particles, 0),
        ],
    ];
    for (i, stream) in bad.iter().enumerate() {
        assert!(d.submit_commands(stream, &[0], 2).is_err(), "stream {i}");
    }
    // The failed submissions did not consume index 2.
    d.submit_commands(&run, &[], 2)?;
    // Release while pending, then the id is stale.
    d.release_group(group);
    assert!(d.submit_commands(&run, &[], 3).is_err());
    d.poll(Some(2))?;
    // A foreign device rejects every id of this one.
    let mut other = a.open()?;
    assert!(other.create_pipeline_layout(&[layout]).is_err());
    assert!(
        other
            .submit_commands(&[Command::Pipeline(pipeline)], &[], 1)
            .is_err()
    );
    Ok(())
}

/// The transfers of `submit` come after what shaders of earlier submissions wrote, and after the
/// copies that go before shaders. A driver may order them by chance, so that this is defined only
/// synchronization validation of whole submissions can tell.
#[test]
#[ignore = "Vulkan hardware"]
fn transfers_follow_the_writes_of_earlier_shaders() -> T {
    let mut d = adapter()?.open()?;
    let particles = d.allocate_buffer(64 * 16, storage())?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let copy = d.allocate(64 * 16)?;
    let layout = particle_layout(&mut d)?;
    let pipeline_layout = d.create_pipeline_layout(&[layout])?;
    let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
    let pipeline = d.create_compute_pipeline(pipeline_layout, module)?;
    let group = d.create_bind_group(
        layout,
        &[
            GroupEntry::new(0, particles, 0, 64 * 16),
            GroupEntry::new(1, params, 0, 16),
        ],
    )?;
    let bytes = |words: [u32; 4]| words.map(u32::to_le_bytes).concat();
    d.write(particles, 0, &bytes([1, 1000, 2, 0]).repeat(64))?;
    d.write(params, 0, &bytes([64, 2, 0, 0]))?;
    let run = [
        Command::Pipeline(pipeline),
        Command::Group {
            index: 0,
            group,
            first: 0,
            count: 0,
        },
        Command::Dispatch([1, 1, 1]),
    ];
    d.submit_commands(&run, &[], 1)?;
    let ops = [
        Transfer::Copy(particles, 0, copy, 0, 64 * 16),
        Transfer::Clear(particles, 0, 64 * 16),
    ];
    d.submit(&ops, 2)?;
    let moved = d.read(copy, 0, 64 * 16)?;
    assert_ne!(moved, bytes([1, 1000, 2, 0]).repeat(64));
    assert_eq!(moved, moved[..16].repeat(64));
    assert_eq!(d.read(particles, 0, 16)?, [0; 16]);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn unregistered_words_are_not_modules() {
    assert!(TrustedModule::named("missing").is_none());
    let mut words = TrustedModule::named("reduce")
        .map(|m| m.words())
        .unwrap_or_default();
    assert!(TrustedModule::find(&words).is_some());
    words.push(0);
    assert!(TrustedModule::find(&words).is_none());
    assert!(TrustedModule::find(&[]).is_none());
}

/// Layouts beyond what the device declares are refused before Vulkan sees them; the limit
/// itself (up to the crate's cap) is accepted.
#[test]
#[ignore = "Vulkan hardware"]
fn layouts_follow_the_device_limits() -> T {
    let a = adapter()?;
    let mut d = a.open()?;
    let limits = d.compute_limits();
    eprintln!("{limits:?}");
    let cs = Stages::new(true, false, false);
    let storage = |n: u32, dynamic: bool| -> Vec<LayoutBinding> {
        (0..n)
            .map(|i| LayoutBinding::new(i, BufferKind::Storage, dynamic, cs))
            .collect()
    };
    // The largest count of storage buffers a stage may see, within the crate's cap of 1000.
    let most = limits.stage_storage.min(limits.layout_storage).min(1000);
    d.create_set_layout(&storage(most, false))?;
    if most < 1000 {
        assert!(matches!(
            d.create_set_layout(&storage(most + 1, false)),
            Err(Error::Layout(_))
        ));
    } else {
        assert!(d.create_set_layout(&storage(1001, false)).is_err());
    }
    // Dynamic storage buffers: the layout limit, then one more.
    let dynamic = limits.layout_storage_dynamic.min(most);
    d.create_set_layout(&storage(dynamic, true))?;
    if dynamic < most {
        assert!(matches!(
            d.create_set_layout(&storage(dynamic + 1, true)),
            Err(Error::Layout(_))
        ));
    }
    // Pipeline layouts: as many sets as the device binds (at most 8), then one more.
    let sets = limits.bound_sets.min(8);
    let layout = d.create_set_layout(&storage(1, false))?;
    let mut others = Vec::new();
    for i in 0..sets.saturating_sub(1) {
        // Distinct layouts so that no set is shared.
        others.push(d.create_set_layout(&[LayoutBinding::new(
            i + 1,
            BufferKind::Storage,
            false,
            cs,
        )])?);
    }
    let mut all = vec![layout];
    all.extend(others);
    d.create_pipeline_layout(&all)?;
    all.push(layout);
    assert!(d.create_pipeline_layout(&all).is_err() || sets >= 8);
    if sets >= 8 {
        assert!(matches!(
            d.create_pipeline_layout(&all),
            Err(Error::Layout(_))
        ));
    }
    Ok(())
}

/// The recorded stream reuses its storage and is cleared after every submission.
#[test]
#[ignore = "Vulkan hardware"]
fn recorded_streams_are_reused_and_bounded() -> T {
    let a = adapter()?;
    let mut d = a.open()?;
    let id = d.allocate(64)?;
    for index in 1..=4u64 {
        for _ in 0..16 {
            d.record(Command::Clear(id, 0, 64))?;
        }
        d.submit_recorded(index)?;
    }
    d.poll(Some(4))?;
    // A rejected stream is cleared too and consumes no index.
    d.record(Command::Dispatch([1, 1, 1]))?;
    assert!(d.submit_recorded(5).is_err());
    d.record(Command::Clear(id, 0, 64))?;
    d.submit_recorded(5)?;
    // The stream is bounded.
    for _ in 0..pragma_rhi_vk::MAX_COMMANDS {
        d.record(Command::Clear(id, 0, 4))?;
    }
    assert!(matches!(
        d.record(Command::Clear(id, 0, 4)),
        Err(Error::Interface(_))
    ));
    d.record_reset();
    Ok(())
}

/// A leaf caller that releases every id it did not create (including the translator's private
/// indirect scratch buffer and group) cannot break later indirect dispatches.
#[test]
#[ignore = "Vulkan hardware"]
fn the_indirect_scratch_survives_release_attempts() -> T {
    let a = adapter()?;
    let mut d = a.open()?;
    let particles = d.allocate_buffer(64 * 16, storage())?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let args = d.allocate_buffer(12, BufferUse::new(false, false, true))?;
    let layout = particle_layout(&mut d)?;
    let pipeline_layout = d.create_pipeline_layout(&[layout])?;
    let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
    let pipeline = d.create_compute_pipeline(pipeline_layout, module)?;
    let group = d.create_bind_group(
        layout,
        &[
            GroupEntry::new(0, particles, 0, 1024),
            GroupEntry::new(1, params, 0, 16),
        ],
    )?;
    let start: Vec<u8> = (0..64i32)
        .flat_map(|_| [0i32, 100, 1, 0].map(i32::to_le_bytes).concat())
        .collect();
    d.write(particles, 0, &start)?;
    let words = |w: [u32; 4]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    d.write(params, 0, &words([64, 0, 0, 0]))?;
    d.write(args, 0, &words([1, 1, 1, 0])[..12])?;
    let run = [
        Command::Pipeline(pipeline),
        Command::Group {
            index: 0,
            group,
            first: 0,
            count: 0,
        },
        Command::DispatchIndirect(args, 0),
    ];
    d.submit_commands(&run, &[], 1)?;
    d.poll(Some(1))?;
    // Every id up to a fresh one that is not ours: release it as a buffer and as a group.
    let upper = d.allocate(4)?;
    let ours = [
        particles,
        params,
        args,
        layout,
        pipeline_layout,
        pipeline,
        group,
        upper,
    ];
    for id in 1..=upper {
        if !ours.contains(&id) {
            d.release(id);
            d.release_group(id);
        }
    }
    d.write(particles, 0, &start)?;
    d.submit_commands(&run, &[], 2)?;
    d.poll(Some(2))?;
    let moved = d.read(particles, 0, 16)?;
    let y = i32::from_le_bytes([moved[4], moved[5], moved[6], moved[7]]);
    assert_eq!(y, 100, "gravity 0: y stays, x moves");
    let x = i32::from_le_bytes([moved[0], moved[1], moved[2], moved[3]]);
    assert_eq!(x, 1, "one step ran after the release attempts");
    Ok(())
}

/// A graphics stage is a trusted module too, and never a compute kernel.
#[test]
#[ignore = "Vulkan hardware"]
fn graphics_stages_are_not_compute_kernels() -> T {
    let mut d = adapter()?.open()?;
    let layout = d.create_pipeline_layout(&[])?;
    for name in ["colorPS", "quadVS", "particleVS"] {
        let module = TrustedModule::named(name).ok_or(Error::Invalid)?;
        assert!(matches!(
            d.create_compute_pipeline(layout, module),
            Err(Error::Interface(_))
        ));
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn timestamps_are_bounded_and_read_after_completion() -> T {
    let mut d = adapter()?.open()?;
    if d.timestamp_period_ns().is_none() {
        return Ok(());
    }
    let buffer = d.allocate_buffer(64, storage())?;
    let stamp = |slot, query| Command::Timestamp { slot, query };
    let mut ticks = [0u64; 8];
    // Nothing is enabled yet.
    d.record(stamp(0, 0))?;
    assert!(d.submit_recorded(1).is_err());
    assert!(d.read_timestamps(0, &mut ticks).is_err());
    assert!(d.enable_timestamps(0, 4).is_err());
    assert!(d.enable_timestamps(1, 0).is_err());
    d.enable_timestamps(1, 4)?;
    for bad in [
        [stamp(1, 0), stamp(0, 1)],
        [stamp(0, 4), stamp(0, 1)],
        [stamp(0, 0), stamp(0, 0)],
    ] {
        for command in bad {
            d.record(command)?;
        }
        assert!(d.submit_recorded(1).is_err());
    }
    // Query 1 is left unwritten and reads as zero.
    for command in [
        stamp(0, 0),
        Command::Clear(buffer, 0, 64),
        stamp(0, 2),
        stamp(0, 3),
    ] {
        d.record(command)?;
    }
    d.submit_recorded(1)?;
    d.poll(Some(1))?;
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(4));
    let [first, unwritten, begin, end, ..] = ticks;
    assert!(first != 0 && unwritten == 0 && begin != 0 && end >= begin);
    // Replacing the pools waits for the submission that wrote them.
    for command in [stamp(0, 0), stamp(0, 1)] {
        d.record(command)?;
    }
    d.submit_recorded(2)?;
    d.enable_timestamps(2, 2)?;
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(0));
    Ok(())
}

/// The first query of a pair waits for the work before it, which would otherwise count as part
/// of what the pair measures (DECISIONS.md #80).
#[test]
#[ignore = "Vulkan hardware"]
fn a_pair_does_not_measure_the_work_before_it() -> T {
    let mut d = adapter()?.open()?;
    if d.timestamp_period_ns().is_none() {
        return Ok(());
    }
    const SIZE: u64 = 64 << 20;
    let buffer = d.allocate_buffer(SIZE, storage())?;
    d.enable_timestamps(1, 4)?;
    let stamp = |query| Command::Timestamp { slot: 0, query };
    d.record(stamp(2))?;
    for _ in 0..8 {
        d.record(Command::Clear(buffer, 0, SIZE))?;
    }
    // A pair around nothing.
    d.record(stamp(0))?;
    d.record(stamp(1))?;
    d.submit_recorded(1)?;
    d.poll(Some(1))?;
    let mut ticks = [0u64; 3];
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(3));
    let [begin, end, before] = ticks;
    let (nothing, clears) = (end - begin, begin - before);
    println!("ticks of nothing {nothing}, of the work before it {clears}");
    assert!(nothing < clears, "the pair holds the work before it");
    Ok(())
}
