//! Waits for the queue, each with an end (DECISIONS.md #117).
//!
//! A GPU that hangs and is not reset by its driver never signals again. Every wait of the device
//! goes through here and gives up after a limit that the program sets. Then the device is lost,
//! and [`Core::hung`] keeps later waits, those of the teardown among them, from waiting again:
//! they only look. What the GPU may still use is left behind; see `Drop for Device`.
//!
//! Not under the limit, because Vulkan has none for them: a driver that does not return from a
//! submission, a presentation or the compiler.
use super::{Core, Error, present};
use ash::vk;
use std::sync::atomic::Ordering;
use std::time::Duration;

/// How long a wait lasts if the program says nothing. Drivers that reset a GPU do it within 2 to
/// 10 seconds, and at most three submissions are in flight.
pub(super) const DEFAULT_LIMIT: Duration = Duration::from_secs(60);

impl Core {
    pub(super) fn set_wait_limit(&self, limit: Option<Duration>) {
        let ns = limit.map_or(u64::MAX, |limit| {
            u64::try_from(limit.as_nanos()).unwrap_or(u64::MAX)
        });
        self.wait_limit.store(ns, Ordering::Relaxed);
    }

    /// `None` for a wait without an end.
    pub(super) fn wait_limit(&self) -> Option<Duration> {
        let ns = self.wait_limit.load(Ordering::Relaxed);
        (ns != u64::MAX).then(|| Duration::from_nanos(ns))
    }

    /// How long the next wait may last, in nanoseconds: not at all once one ran out.
    pub(super) fn patience(&self) -> u64 {
        if self.hung.load(Ordering::Relaxed) {
            return 0;
        }
        self.wait_limit.load(Ordering::Relaxed)
    }

    /// The error of a wait. A wait that ran out is noted.
    pub(super) fn gave_up(&self, result: vk::Result) -> Error {
        if result == vk::Result::TIMEOUT {
            self.hung.store(true, Ordering::Relaxed);
            return Error::Hung(self.wait_limit().unwrap_or(Duration::MAX));
        }
        result.into()
    }

    /// Waits until `timeline`, a live timeline semaphore of this device, reaches `value`, which an
    /// accepted submission signals.
    #[allow(unsafe_code)]
    pub(super) fn wait_value(&self, timeline: vk::Semaphore, value: u64) -> Result<(), vk::Result> {
        let (semaphores, values) = ([timeline], [value]);
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: per the callers a live timeline semaphore of this device; arrays live through
        // the wait. A value that is never signaled ends in a timeout.
        let waited = unsafe { self.raw.wait_semaphores(&info, self.patience()) };
        if waited == Err(vk::Result::TIMEOUT) {
            self.hung.store(true, Ordering::Relaxed);
        }
        waited
    }

    /// Waits until the locked queue has done all it was given. `TIMEOUT` if it does not in time;
    /// then it may still use everything. `vkQueueWaitIdle` has no timeout, so a signal behind all
    /// submissions goes first, and only once it arrived is there no hang left to wait for.
    #[allow(unsafe_code)]
    pub(super) fn drain(&self, queue: &mut present::Queue) -> Result<(), vk::Result> {
        if queue.marked > 0 {
            // One that gave up left its signal behind. Another behind it would say no more.
            self.wait_value(queue.marker, queue.marked)?;
        }
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let create = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let value = queue.marked.saturating_add(1);
        // SAFETY: timelines were enabled at creation. The queue is locked by the caller, the
        // semaphore is live until the last owner drops the device, its values increase, arrays
        // live through the call.
        unsafe {
            if queue.marker == vk::Semaphore::null() {
                queue.marker = self.raw.create_semaphore(&create, None)?;
            }
            let (signals, values) = ([queue.marker], [value]);
            let mut timeline =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            let info = vk::SubmitInfo::default()
                .signal_semaphores(&signals)
                .push_next(&mut timeline);
            self.raw
                .queue_submit(queue.raw, &[info], vk::Fence::null())?;
        }
        queue.marked = value;
        self.wait_value(queue.marker, value)?;
        // SAFETY: the queue is locked by the caller. Everything submitted has completed, so this
        // waits at most for presentations whose semaphores are signaled.
        unsafe { self.raw.queue_wait_idle(queue.raw) }
    }
}

#[cfg(test)]
mod tests;
