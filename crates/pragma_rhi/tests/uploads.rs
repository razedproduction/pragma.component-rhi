//! Uploads that no submission takes along: their number is bounded, and those that cannot run
//! are reported and never stand in the way of what follows (DECISIONS.md #112). The programs
//! run on Null and, ignored by default, on the native provider.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects
)]

use pragma_rhi::*;

type T<R = ()> = Result<R, Box<dyn std::error::Error>>;

const COPIES: BufferUsages = BufferUsages::COPY_SRC.union(BufferUsages::COPY_DST);

fn null() -> T<Device> {
    let adapter = Instance::new(&InstanceDescriptor::null())
        .adapters()
        .remove(0);
    Ok(adapter.request_device(&DeviceDescriptor::default())?)
}

#[cfg(feature = "native")]
fn native() -> T<Device> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::default()
    };
    let instance = Instance::try_new(&desc, Provider::Native)?;
    let adapter = instance.try_adapters()?.into_iter().next();
    Ok(adapter
        .ok_or("no adapter")?
        .request_device(&DeviceDescriptor::default())?)
}

fn buffer(d: &mut Device, size: u64) -> Result<Buffer, RhiError> {
    d.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage: COPIES,
    })
}

/// More uploads than one submission may hold, without a submission of the program. They go round
/// in a small buffer, so that validation has few ranges to follow; the last ten show whether both
/// parts arrived, in order.
fn many(d: &mut Device) -> T {
    const COUNT: u32 = MAX_SUBMISSION_COMMANDS as u32 + 10;
    const WORDS: u32 = 16;
    let to = buffer(d, u64::from(WORDS) * 4)?;
    for n in 0..COUNT {
        d.upload_buffer(to, u64::from(n % WORDS) * 4, &n.to_le_bytes())?;
    }
    d.submit([])?;
    let bytes = d.read_buffer(to, 0, u64::from(WORDS) * 4)?;
    let (words, _) = bytes.as_chunks::<4>();
    for (n, word) in (0..WORDS).zip(words) {
        let last = COUNT - 1 - (COUNT - 1 - n) % WORDS;
        assert_eq!(u32::from_le_bytes(*word), last);
    }
    Ok(())
}

/// The commands of one submission are counted alike everywhere. Uploads that would not fit
/// beside them go ahead on their own.
fn full(d: &mut Device) -> T {
    let to = buffer(d, 8)?;
    let clears = |count: usize| {
        let mut encoder = CommandEncoder::new(Some("many"));
        for _ in 0..count {
            encoder.clear_buffer(to, 4, Some(4));
        }
        encoder.finish()
    };
    d.upload_buffer(to, 0, &[7; 8])?;
    d.submit([clears(MAX_SUBMISSION_COMMANDS)])?;
    assert_eq!(d.read_buffer(to, 0, 8)?, [7, 7, 7, 7, 0, 0, 0, 0]);
    d.upload_buffer(to, 0, &[8; 8])?;
    let last = d.last_submission();
    let refused = d.submit([clears(MAX_SUBMISSION_COMMANDS), clears(1)]);
    assert!(
        matches!(
            &refused,
            Err(RhiError::LimitExceeded { limit: "commands per submission", requested, max, .. })
                if requested - 1 == *max && *max == MAX_SUBMISSION_COMMANDS as u64
        ),
        "{refused:?}"
    );
    assert_eq!(d.last_submission(), last, "nothing was submitted");
    // The program's mistake costs no upload.
    assert_eq!(d.read_buffer(to, 0, 8)?, [8; 8]);
    Ok(())
}

#[test]
fn uploads_beyond_one_submission_are_sent_on_the_way() -> T {
    many(&mut null()?)
}

#[test]
fn the_commands_of_a_submission_are_limited() -> T {
    full(&mut null()?)
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_uploads_beyond_one_submission_are_sent_on_the_way() -> T {
    many(&mut native()?)
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_commands_of_a_submission_are_limited() -> T {
    full(&mut native()?)
}
