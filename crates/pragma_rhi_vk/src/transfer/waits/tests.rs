//! A queue that is really stuck: it waits for a semaphore that nobody signals, as behind a shader
//! that never ends.
use super::*;
use crate::{Device, Loader, Transfer};
use std::sync::{Arc, Weak};
use std::time::Instant;

type T<R = ()> = Result<R, Error>;

const LIMIT: Duration = Duration::from_millis(60);
/// Nothing here may come near the default limit.
const SOON: Duration = Duration::from_secs(20);

fn device() -> T<Device> {
    let adapters = Loader::load()?.try_adapters()?;
    adapters
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)?
        .open()
}

/// What holds the queue of a device up. Keeps the Vulkan device, as the queue does.
struct Block {
    core: Arc<Core>,
    semaphore: vk::Semaphore,
}

impl Block {
    #[allow(unsafe_code)]
    fn new(d: &Device) -> T<Self> {
        let core = Arc::clone(&d.raw);
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let create = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[1]);
        // SAFETY: a live device with timelines, its locked queue, a wait before the signal, which
        // timelines allow; arrays live through the calls.
        let semaphore = unsafe {
            let semaphore = core.raw.create_semaphore(&create, None)?;
            let waits = [semaphore];
            let info = vk::SubmitInfo::default()
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                .push_next(&mut timeline);
            core.raw
                .queue_submit(core.queue().raw, &[info], vk::Fence::null())?;
            semaphore
        };
        Ok(Self { core, semaphore })
    }

    /// Lets the queue go on, and waits until it has done so. The semaphore stays, as a stuck GPU
    /// would keep it.
    #[allow(unsafe_code)]
    fn lift(self) -> T {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(self.semaphore)
            .value(1);
        // SAFETY: the live semaphore above, whose value is 0; the queue then ends its work, after
        // which nothing uses the semaphore.
        unsafe {
            self.core.raw.signal_semaphore(&info)?;
            self.core.raw.queue_wait_idle(self.core.queue().raw)?;
            self.core.raw.destroy_semaphore(self.semaphore, None);
        }
        Ok(())
    }
}

fn is_hung<R>(result: &T<R>) -> bool {
    matches!(result, Err(Error::Hung(limit)) if *limit == LIMIT)
}

fn alive(core: &Weak<Core>) -> bool {
    core.strong_count() > 0
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_queue_that_hangs_ends_the_device_and_its_teardown() -> T {
    let start = Instant::now();
    let mut d = device()?;
    assert_eq!(d.wait_limit(), Some(DEFAULT_LIMIT));
    d.set_wait_limit(Some(LIMIT));
    let id = d.allocate(64)?;
    let block = Block::new(&d)?;
    d.submit(&[Transfer::Clear(id, 0, 64)], 1)?;
    // Looking is no waiting.
    assert_eq!(d.poll(None)?, 0);
    let waited = d.poll(Some(1));
    assert!(is_hung(&waited), "{waited:?}");
    assert!(d.is_lost());
    assert!(matches!(d.poll(Some(1)), Err(Error::Lost)));
    // The queue still has the buffer, so the device and all it has stay.
    let core = Arc::downgrade(&d.raw);
    drop(d);
    block.lift()?;
    assert!(alive(&core), "destroyed what the queue may use");
    assert!(start.elapsed() < SOON, "{:?}", start.elapsed());
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_queue_that_goes_on_after_the_limit_leaves_nothing_behind() -> T {
    let mut d = device()?;
    d.set_wait_limit(Some(LIMIT));
    let id = d.allocate(64)?;
    let block = Block::new(&d)?;
    d.submit(&[Transfer::Clear(id, 0, 64)], 1)?;
    assert!(is_hung(&d.poll(Some(1))));
    let core = Arc::downgrade(&d.raw);
    block.lift()?;
    drop(d);
    assert!(!alive(&core));
    Ok(())
}

/// Without a wait before it, the teardown itself finds the hang, once.
#[test]
#[ignore = "Vulkan hardware"]
fn a_teardown_waits_as_long_as_any_wait() -> T {
    let start = Instant::now();
    let mut d = device()?;
    d.set_wait_limit(Some(LIMIT));
    let id = d.allocate(64)?;
    let block = Block::new(&d)?;
    d.submit(&[Transfer::Clear(id, 0, 64)], 1)?;
    let core = Arc::downgrade(&d.raw);
    drop(d);
    assert!(start.elapsed() >= LIMIT && start.elapsed() < SOON);
    block.lift()?;
    assert!(alive(&core));
    Ok(())
}

/// The lane of blocking reads and the slots of submissions wait for themselves.
#[test]
#[ignore = "Vulkan hardware"]
fn reads_and_submissions_give_up_too() -> T {
    for read in [true, false] {
        let mut d = device()?;
        d.set_wait_limit(Some(LIMIT));
        let id = d.allocate(64)?;
        let block = Block::new(&d)?;
        let mut last = Ok(());
        if read {
            d.submit(&[Transfer::Clear(id, 0, 64)], 1)?;
            last = d.read(id, 0, 64).map(|_| ());
        } else {
            // The fourth needs the slot of the first.
            for index in 1..=4 {
                last = last.and_then(|()| d.submit(&[Transfer::Clear(id, 0, 64)], index));
            }
        }
        assert!(is_hung(&last), "{last:?}");
        assert!(d.is_lost());
        drop(d);
        block.lift()?;
    }
    Ok(())
}

/// A compiler that does not return keeps what it reads, and nobody waiting.
#[test]
#[ignore = "Vulkan hardware"]
fn a_job_that_stays_in_the_driver_does_not_hold_the_teardown() -> T {
    let start = Instant::now();
    let d = device()?;
    d.raw.set_wait_limit(Some(LIMIT));
    let gate = Arc::clone(&d.gate);
    let inside = gate.enter()?;
    let core = Arc::downgrade(&d.raw);
    drop(d);
    assert!(start.elapsed() >= LIMIT && start.elapsed() < SOON);
    assert!(alive(&core));
    drop(inside);
    Ok(())
}
