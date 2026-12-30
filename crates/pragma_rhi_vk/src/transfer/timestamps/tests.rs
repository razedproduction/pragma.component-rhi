use super::super::{FAILURE, Fault};
use super::*;
use crate::Loader;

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
