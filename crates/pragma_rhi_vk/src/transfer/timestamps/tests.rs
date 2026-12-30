use super::super::{FAILURE, Fault};
use super::*;
use crate::{BufferUse, Command, Loader};

type T = Result<(), Error>;

fn device() -> Result<Device, Error> {
    let adapters = Loader::load()?.try_adapters()?;
    adapters
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)?
        .open()
}

/// One timestamp pair in slot 0, as submission `index`.
fn stamp(d: &mut Device, index: u64) -> T {
    d.record_reset();
    for query in 0..2 {
        d.record(Command::Timestamp { slot: 0, query })?;
    }
    d.submit_recorded(index).map(|_| ())
}

#[test]
#[ignore = "Vulkan hardware"]
fn pools_are_replaced_only_by_pools_that_exist() -> T {
    let mut d = device()?;
    d.enable_timestamps(2, 8)?;
    stamp(&mut d, 1)?;
    // The driver has no memory for the second of the new pools.
    FAILURE.set(Some(Fault::QueryPool));
    assert!(matches!(d.enable_timestamps(3, 16), Err(Error::Memory(_))));
    assert!(FAILURE.get().is_none());
    // The old ones are whole, with what they hold.
    d.poll(Some(1))?;
    let mut ticks = [0; 8];
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(2));
    stamp(&mut d, 2)?;
    d.enable_timestamps(3, 16)?;
    assert_eq!(d.read_timestamps(2, &mut ticks)?, Some(0));
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_loss_found_by_reading_times_ends_the_device() -> T {
    let mut d = device()?;
    d.enable_timestamps(1, 8)?;
    stamp(&mut d, 1)?;
    d.poll(Some(1))?;
    FAILURE.set(Some(Fault::QueryRead));
    assert!(matches!(
        d.read_timestamps(0, &mut [0; 8]),
        Err(Error::Lost)
    ));
    assert!(d.is_lost(), "told, but not noted");
    assert!(matches!(d.allocate(16), Err(Error::Lost)));
    Ok(())
}

/// The pair of a stream holds its commands and the staged writes that go ahead of them.
#[test]
#[ignore = "Vulkan hardware"]
fn a_stream_is_timed_with_its_staged_writes() -> T {
    const SIZE: usize = 16 << 20;
    super::super::staging::DISCRETE.set(true);
    let mut d = device()?;
    d.enable_timestamps(1, 4)?;
    let id = d.allocate_buffer(SIZE as u64, BufferUse::new(true, false, false))?;
    let data = vec![7; SIZE];
    let mut index = 0;
    let mut fastest = |bytes: &[u8]| -> Result<u64, Error> {
        let mut best = u64::MAX;
        for _ in 0..5 {
            if !bytes.is_empty() {
                d.write(id, 0, bytes)?;
            }
            index += 1;
            d.record_reset();
            d.time_stream(0, 0);
            for query in 2..4 {
                d.record(Command::Timestamp { slot: 0, query })?;
            }
            d.submit_recorded(index)?;
            d.poll(Some(index))?;
            let mut ticks = [0; 4];
            assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(4));
            let [begin, end, first, second] = ticks;
            assert!(begin <= first && first <= second && second <= end);
            best = best.min(end - begin);
        }
        Ok(best)
    };
    fastest(&data)?; // The first use also zeroes the buffer.
    let (nothing, written) = (fastest(&[])?, fastest(&data)?);
    eprintln!("ticks: nothing {nothing}, written {written}");
    assert!(written > nothing * 4, "{written} {nothing}");
    Ok(())
}

/// The pair obeys the rules of other queries and belongs to one stream.
#[test]
#[ignore = "Vulkan hardware"]
fn the_pair_of_a_stream_is_checked_and_used_once() -> T {
    let mut d = device()?;
    d.enable_timestamps(1, 4)?;
    let mut ticks = [0; 4];
    for (slot, query) in [(1, 0), (0, 3), (0, u32::MAX)] {
        d.time_stream(slot, query);
        assert!(matches!(d.submit_recorded(1), Err(Error::Interface(_))));
    }
    // A command that writes one of its queries.
    d.time_stream(0, 0);
    d.record(Command::Timestamp { slot: 0, query: 1 })?;
    assert!(matches!(d.submit_recorded(1), Err(Error::Interface(_))));
    d.time_stream(0, 2);
    d.record_reset();
    d.submit_recorded(1)?;
    d.poll(Some(1))?;
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(0));
    d.time_stream(0, 2);
    d.submit_recorded(2)?;
    d.submit_recorded(3)?;
    d.poll(Some(3))?;
    // Reset as every query below the highest one, and not written.
    assert_eq!(d.read_timestamps(0, &mut ticks)?, Some(4));
    assert_eq!((ticks[0], ticks[1]), (0, 0));
    assert!(ticks[2] > 0 && ticks[3] >= ticks[2]);
    Ok(())
}
