//! The leaf compute translator rejects what the facade would already have rejected
//! (defense in depth, DECISIONS.md #53), and runs a reviewed kernel end to end. Run with
//! `--ignored` on Vulkan hardware.
#![forbid(unsafe_code)]
#![allow(clippy::chunks_exact_to_as_chunks)]
use pragma_rhi_vk::{
    Adapter, BufferKind, BufferUse, Command, Error, GroupEntry, LayoutBinding, Loader, Stages,
    TrustedModule,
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
            offsets: &[],
        },
        Command::Dispatch([1, 1, 1]),
    ];
    d.submit_commands(&run, 1)?;
    d.poll(Some(1))?;
    let out = d.read(particles, 0, 16)?;
    // One step: velocity.y -= gravity, position += velocity.
    let q: Vec<i32> = out
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(q, [3, 998, 3, -2]);
    // Rejected streams leave the device usable and record nothing.
    let bad: [&[Command<'_>]; 8] = [
        &[Command::Dispatch([1, 1, 1])],
        &[Command::Pipeline(pipeline), Command::Dispatch([1, 1, 1])],
        &[Command::Pipeline(u64::MAX)],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group: u64::MAX,
                offsets: &[],
            },
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                offsets: &[0],
            },
            Command::Dispatch([1, 1, 1]),
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 9,
                group,
                offsets: &[],
            },
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                offsets: &[],
            },
            Command::Dispatch([u32::MAX, 1, 1]),
        ],
        &[
            Command::Pipeline(pipeline),
            Command::Group {
                index: 0,
                group,
                offsets: &[],
            },
            Command::DispatchIndirect(particles, 0),
        ],
    ];
    for (i, stream) in bad.iter().enumerate() {
        assert!(d.submit_commands(stream, 2).is_err(), "stream {i}");
    }
    // The failed submissions did not consume index 2.
    d.submit_commands(&run, 2)?;
    // Release while pending, then the id is stale.
    d.release_group(group);
    assert!(d.submit_commands(&run, 3).is_err());
    d.poll(Some(2))?;
    // A foreign device rejects every id of this one.
    let mut other = a.open()?;
    assert!(other.create_pipeline_layout(&[layout]).is_err());
    assert!(
        other
            .submit_commands(&[Command::Pipeline(pipeline)], 1)
            .is_err()
    );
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
