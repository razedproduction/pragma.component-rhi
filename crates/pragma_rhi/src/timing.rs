//! Per-pass GPU timestamps, submission CPU phases and device memory reports (DECISIONS.md #47).
//!
//! Pass timing is opt-in per device with [`Device::enable_pass_timing`]. Every later submission
//! that finds a free report slot records the identity of each render and compute pass (its
//! command buffer and position), the CPU time of the submission's phases and, where the device
//! measures timestamps, the GPU time between the pass's beginning and end. Reports are
//! delivered without blocking, in submission order, by [`Device::poll_pass_times`] once the GPU
//! has finished the submission. All storage is allocated when timing is enabled; a full ring
//! skips a submission instead of growing.
//!
//! A pass time is never an ambiguous zero: [`PassTime::Measured`] is a real measurement (zero
//! included), [`PassTime::Unsupported`] says the device has no timestamps (Null, native and
//! adapters without timestamp queries) and [`PassTime::Missed`] says a measuring device could
//! not time that pass.
//!
//! ```
//! use pragma_rhi::*;
//!
//! let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
//! let mut device = adapter.request_device(&DeviceDescriptor::default())?;
//! // Null has no timestamps, but reports pass identity like a GPU does.
//! assert_eq!(device.enable_pass_timing(&PassTimingDescriptor::default())?, TimestampSupport::Unsupported);
//! let usage = BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
//! let buffer = device.create_buffer(&BufferDescriptor { label: None, size: 16, usage })?;
//! let mut encoder = CommandEncoder::new(Some("simulate"));
//! encoder.begin_compute_pass(&ComputePassDescriptor { label: Some("integrate") }).end();
//! encoder.clear_buffer(buffer, 0, None);
//! let frame = device.begin_frame()?;
//! let index = device.submit([encoder.finish()])?;
//! device.end_frame()?;
//! device.wait(index)?;
//!
//! // Reuse one report: delivery allocates nothing once its storage has grown.
//! let mut report = PassTimes::default();
//! assert!(device.poll_pass_times(&mut report)?);
//! assert_eq!((report.submission(), report.frame()), (Some(index), Some(frame.index)));
//! let pass = report.passes()[0];
//! assert_eq!((pass.buffer, pass.pass, pass.kind), (0, 0, PassKind::Compute));
//! assert_eq!(pass.time, PassTime::Unsupported);
//! assert_eq!(report.cpu().queue, None); // Null has no queue submission to time.
//! assert!(!device.poll_pass_times(&mut report)?);
//! # Ok::<(), RhiError>(())
//! ```

use core::time::Duration;
use std::collections::VecDeque;
use std::time::Instant;

use crate::backend::{Batch, Op};
use crate::{Device, RhiError, SubmissionIndex};

/// The most passes one report can describe ([`PassTimingDescriptor::max_passes`]).
pub const MAX_TIMED_PASSES: u32 = 256;
/// The most report slots a device can keep ([`PassTimingDescriptor::slots`]).
pub const MAX_TIMING_SLOTS: u32 = 16;

/// Whether a device measures GPU time around passes.
///
/// ```
/// use pragma_rhi::*;
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let device = adapter.request_device_with_features(
///     &DeviceDescriptor::default(),
///     DeviceFeatures::PASS_TIMESTAMPS,
/// )?;
/// // Null accepts the feature for portable tests but never pretends to measure.
/// assert_eq!(device.timestamp_support(), TimestampSupport::Unsupported);
/// # Ok::<(), RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum TimestampSupport {
    /// No GPU timestamps: the Null and native devices, wgpu adapters without timestamp
    /// queries, or a device created without [`DeviceFeatures::PASS_TIMESTAMPS`](crate::DeviceFeatures::PASS_TIMESTAMPS).
    Unsupported,
    /// Timestamps are written at the beginning and end of every timed pass.
    Measured {
        /// Nanoseconds per timestamp tick, as the queue reports it.
        period_ns: f32,
    },
}

/// The kind of a timed pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PassKind {
    /// A render pass.
    Render,
    /// A compute pass.
    Compute,
}

/// The GPU time of one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PassTime {
    /// The time between the timestamps written at the pass's beginning and end. Zero is a valid
    /// measurement of a pass shorter than one tick.
    Measured(Duration),
    /// The device has no timestamps ([`TimestampSupport::Unsupported`]); nothing was measured.
    /// The Null device always reports this, never a synthetic zero.
    Unsupported,
    /// The device measures timestamps but not this pass: the end preceded the beginning
    /// (a wrapped or reset counter).
    Missed,
}

/// The identity and GPU time of one pass of a submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PassTiming {
    /// The position of the pass's command buffer in the submitted slice, from 0.
    pub buffer: u32,
    /// The position of the pass among the passes of its command buffer, from 0.
    pub pass: u32,
    /// Render or compute.
    pub kind: PassKind,
    /// The measured time, or why there is none.
    pub time: PassTime,
}

/// The CPU time of one submission's phases, measured on the calling thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub struct SubmitCpuTime {
    /// Validation of every command and its translation to backend objects.
    pub validate: Duration,
    /// Everything the backend did, from receiving the translated commands to returning.
    pub execute: Duration,
    /// Within `execute`: backend command recording, from the first encoder to the last
    /// finished command buffer. `None` on Null and native devices, which do not report it.
    pub record: Option<Duration>,
    /// Within `execute`: the queue submission call alone. `None` on Null and native
    /// devices, which do not report it.
    pub queue: Option<Duration>,
    /// The whole submission, from the start of validation to the returned fence.
    pub total: Duration,
}

/// A delivered timing report: one submission's identity, CPU phases and pass times.
///
/// Reuse one value with [`Device::poll_pass_times`]: the device swaps storage with it, so
/// delivery stops allocating once the report has held [`PassTimingDescriptor::max_passes`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PassTimes {
    submission: Option<SubmissionIndex>,
    frame: Option<u64>,
    cpu: SubmitCpuTime,
    passes: Vec<PassTiming>,
    untimed: u32,
    skipped: u64,
}

impl PassTimes {
    /// The submission this report describes; `None` before the first delivery.
    #[must_use]
    pub const fn submission(&self) -> Option<SubmissionIndex> {
        self.submission
    }

    /// The [`FrameInfo::index`](crate::FrameInfo::index) of the frame that was open during the
    /// submission, if one was.
    #[must_use]
    pub const fn frame(&self) -> Option<u64> {
        self.frame
    }

    /// The CPU time of the submission's phases.
    #[must_use]
    pub const fn cpu(&self) -> SubmitCpuTime {
        self.cpu
    }

    /// The submission's passes in recording order, at most
    /// [`PassTimingDescriptor::max_passes`].
    #[must_use]
    pub fn passes(&self) -> &[PassTiming] {
        &self.passes
    }

    /// Passes of the submission beyond [`PassTimingDescriptor::max_passes`], neither listed
    /// nor timed.
    #[must_use]
    pub const fn untimed_passes(&self) -> u32 {
        self.untimed
    }

    /// Submissions made without a free report slot since the previous delivered report.
    #[must_use]
    pub const fn skipped_submissions(&self) -> u64 {
        self.skipped
    }
}

/// How much pass timing storage a device reserves; see [`Device::enable_pass_timing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassTimingDescriptor {
    /// Passes described per submission, `1..=`[`MAX_TIMED_PASSES`]. Later passes are counted by
    /// [`PassTimes::untimed_passes`].
    pub max_passes: u32,
    /// Reports kept until delivered, `1..=`[`MAX_TIMING_SLOTS`]. Keep at least
    /// [`Device::frames_in_flight`] plus the frames between submission and delivery.
    pub slots: u32,
}

impl Default for PassTimingDescriptor {
    fn default() -> Self {
        Self {
            max_passes: 16,
            slots: 4,
        }
    }
}

/// One report slot.
#[derive(Debug, Default)]
struct Slot {
    report: PassTimes,
    /// Whether the backend writes timestamps for this report.
    measured: bool,
}

/// The front end's pass timing state: a fixed ring of report slots.
#[derive(Debug)]
pub(crate) struct Timing {
    max_passes: u32,
    slots: Vec<Slot>,
    /// Slots waiting for delivery, oldest submission first.
    pending: VecDeque<usize>,
    /// Slots not in `pending`.
    free: Vec<usize>,
    measured: bool,
    skipped: u64,
}

/// What a backend fills in while executing a timed submission.
#[derive(Debug, Default)]
pub(crate) struct Probe {
    /// The backend timestamp slot, when the submission is measured.
    pub(crate) slot: Option<usize>,
    pub(crate) record: Option<Duration>,
    pub(crate) queue: Option<Duration>,
}

/// A submission in progress, between validation and the backend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Started {
    start: Instant,
    slot: Option<usize>,
}

impl Timing {
    pub(crate) fn new(desc: &PassTimingDescriptor, measured: bool) -> Result<Self, RhiError> {
        if desc.max_passes == 0 || desc.slots == 0 {
            return Err(RhiError::frame(
                "pass timing needs at least one pass and one slot",
            ));
        }
        if desc.max_passes > MAX_TIMED_PASSES {
            return Err(RhiError::limit(
                "pass timing max_passes",
                desc.max_passes,
                MAX_TIMED_PASSES,
            ));
        }
        if desc.slots > MAX_TIMING_SLOTS {
            return Err(RhiError::limit(
                "pass timing slots",
                desc.slots,
                MAX_TIMING_SLOTS,
            ));
        }
        let count = desc.slots as usize;
        let passes = desc.max_passes as usize;
        let oom = |bytes: usize| RhiError::OutOfMemory {
            bytes: bytes as u64,
        };
        let mut slots = Vec::new();
        slots.try_reserve_exact(count).map_err(|_| oom(count))?;
        for _ in 0..count {
            let mut slot = Slot::default();
            slot.report
                .passes
                .try_reserve_exact(passes)
                .map_err(|_| oom(passes))?;
            slots.push(slot);
        }
        let mut pending = VecDeque::new();
        pending.try_reserve_exact(count).map_err(|_| oom(count))?;
        let mut free = Vec::new();
        free.try_reserve_exact(count).map_err(|_| oom(count))?;
        free.extend((0..count).rev());
        Ok(Self {
            max_passes: desc.max_passes,
            slots,
            pending,
            free,
            measured,
            skipped: 0,
        })
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.pending.is_empty()
    }

    /// Starts timing a submission; takes a free slot if there is one.
    pub(crate) fn start(&mut self) -> Started {
        let slot = self.free.pop();
        if slot.is_none() {
            self.skipped = self.skipped.saturating_add(1);
        }
        Started {
            start: Instant::now(),
            slot,
        }
    }

    /// The probe the backend fills in for a started submission.
    pub(crate) fn probe(&self, started: &Started) -> Probe {
        Probe {
            slot: started.slot.filter(|_| self.measured),
            record: None,
            queue: None,
        }
    }

    /// Returns a slot whose submission failed.
    pub(crate) fn abandon(&mut self, started: Started) {
        if let Some(slot) = started.slot {
            self.free.push(slot);
        }
    }

    /// Fills the started slot's report after the backend accepted the submission.
    #[expect(
        clippy::too_many_arguments,
        reason = "one call site, each value from a different phase"
    )]
    pub(crate) fn finish(
        &mut self,
        started: Started,
        validated: Instant,
        executed: Instant,
        probe: &Probe,
        batches: &[Batch<'_>],
        first_buffer: usize,
        index: u64,
        frame: Option<u64>,
    ) {
        let Some(slot_index) = started.slot else {
            return;
        };
        let end = Instant::now();
        let max = self.max_passes as usize;
        let measured = probe.slot.is_some();
        let Some(slot) = self.slots.get_mut(slot_index) else {
            return;
        };
        let report = &mut slot.report;
        report.submission = Some(SubmissionIndex(index));
        report.frame = frame;
        report.cpu = SubmitCpuTime {
            validate: validated.saturating_duration_since(started.start),
            execute: executed.saturating_duration_since(validated),
            record: probe.record,
            queue: probe.queue,
            total: end.saturating_duration_since(started.start),
        };
        report.passes.clear();
        // A delivered report may have handed back smaller storage; grow it once.
        let room = report.passes.try_reserve_exact(max).is_ok();
        let time = if measured {
            PassTime::Missed
        } else {
            PassTime::Unsupported
        };
        let mut untimed = 0u32;
        for (buffer, batch) in batches.iter().skip(first_buffer).enumerate() {
            let mut pass = 0u32;
            for op in &batch.ops {
                let kind = match op {
                    Op::RenderPass(_) => PassKind::Render,
                    Op::ComputePass(_) => PassKind::Compute,
                    _ => continue,
                };
                if room && report.passes.len() < max {
                    report.passes.push(PassTiming {
                        buffer: u32::try_from(buffer).unwrap_or(u32::MAX),
                        pass,
                        kind,
                        time,
                    });
                } else {
                    untimed = untimed.saturating_add(1);
                }
                pass = pass.saturating_add(1);
            }
        }
        report.untimed = untimed;
        slot.measured = measured;
        self.pending.push_back(slot_index);
    }

    /// The oldest undelivered submission and whether its timestamps are measured.
    pub(crate) fn oldest(&self) -> Option<(usize, u64, bool)> {
        let slot = *self.pending.front()?;
        let entry = self.slots.get(slot)?;
        let index = entry.report.submission?.0;
        Some((slot, index, entry.measured))
    }

    pub(crate) fn passes_mut(&mut self, slot: usize) -> Option<&mut [PassTiming]> {
        self.slots
            .get_mut(slot)
            .map(|slot| slot.report.passes.as_mut_slice())
    }

    /// Delivers the oldest report into `out` and frees its slot.
    pub(crate) fn deliver(&mut self, out: &mut PassTimes) {
        let Some(slot) = self.pending.pop_front() else {
            return;
        };
        if let Some(entry) = self.slots.get_mut(slot) {
            entry.report.skipped = core::mem::take(&mut self.skipped);
            core::mem::swap(out, &mut entry.report);
        }
        self.free.push(slot);
    }
}

/// Converts raw begin/end ticks to a pass time.
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) fn pass_time(begin: u64, end: u64, period_ns: f32) -> PassTime {
    match end.checked_sub(begin) {
        Some(ticks) => {
            let ns = ticks as f64 * f64::from(period_ns);
            // Float to integer casts saturate; NaN becomes zero.
            PassTime::Measured(Duration::from_nanos(ns as u64))
        }
        None => PassTime::Missed,
    }
}

/// A device memory allocator's report; see [`Device::memory_report`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MemoryReport {
    /// Bytes of device memory in live sub-allocations: buffers, textures and the backend's
    /// own internal resources.
    pub allocated: u64,
    /// Bytes of device memory blocks reserved from the driver, including unused space.
    pub reserved: u64,
    /// Live sub-allocations.
    pub allocations: u64,
    /// Memory blocks.
    pub blocks: u64,
}

impl Device {
    /// Whether passes are timed on the GPU; see [`TimestampSupport`].
    #[must_use]
    pub fn timestamp_support(&self) -> TimestampSupport {
        if self
            .features()
            .contains(crate::DeviceFeatures::PASS_TIMESTAMPS)
        {
            self.backend.timestamp_support()
        } else {
            TimestampSupport::Unsupported
        }
    }

    /// Starts reporting pass identity, CPU phases and, where supported, GPU pass times for
    /// every later submission; returns what the device measures. All report storage,
    /// including the GPU's query sets and readback buffers, is allocated here.
    ///
    /// # Errors
    ///
    /// [`RhiError::Frame`] for zero passes or slots, or while earlier reports are undelivered;
    /// [`RhiError::LimitExceeded`] above [`MAX_TIMED_PASSES`] or [`MAX_TIMING_SLOTS`];
    /// [`RhiError::OutOfMemory`]; [`RhiError::DeviceLost`]; [`RhiError::Backend`].
    pub fn enable_pass_timing(
        &mut self,
        desc: &PassTimingDescriptor,
    ) -> Result<TimestampSupport, RhiError> {
        self.alive()?;
        if self.timing.as_ref().is_some_and(|timing| !timing.is_idle()) {
            return Err(RhiError::frame(
                "pass timing reports are still waiting for delivery",
            ));
        }
        let support = self.timestamp_support();
        let measured = matches!(support, TimestampSupport::Measured { .. });
        let timing = Timing::new(desc, measured)?;
        if measured {
            self.backend
                .enable_timestamps(desc.max_passes, desc.slots)?;
        }
        self.timing = Some(timing);
        Ok(support)
    }

    /// Delivers the oldest timing report whose submission the GPU has finished, without
    /// blocking; `Ok(false)` when none is ready yet. Polls the device first, like
    /// [`Self::poll`]. Reports arrive in submission order; `report` keeps its storage
    /// across calls and receives a slot's.
    ///
    /// # Errors
    ///
    /// [`RhiError::DeviceLost`]; [`RhiError::Backend`] when a timestamp readback failed.
    pub fn poll_pass_times(&mut self, report: &mut PassTimes) -> Result<bool, RhiError> {
        self.poll()?;
        let Some((slot, index, measured)) = self.timing.as_ref().and_then(Timing::oldest) else {
            return Ok(false);
        };
        if index > self.timeline.completed {
            return Ok(false);
        }
        if measured {
            let Some(timing) = self.timing.as_mut() else {
                return Ok(false);
            };
            let Some(passes) = timing.passes_mut(slot) else {
                return Ok(false);
            };
            if !self.backend.read_timestamps(slot, passes)? {
                return Ok(false);
            }
        }
        if let Some(timing) = self.timing.as_mut() {
            timing.deliver(report);
        }
        Ok(true)
    }

    /// The device memory allocator's report, where the backend keeps one: wgpu on Vulkan and
    /// D3D12. `None` on Null (see [`Self::allocated_bytes`]) and native devices.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let device = adapter.request_device(&DeviceDescriptor::default())?;
    /// assert_eq!(device.memory_report(), None);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub fn memory_report(&self) -> Option<MemoryReport> {
        self.backend.memory_report()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_time_keeps_zero_and_rejects_reversed_intervals() {
        assert_eq!(pass_time(5, 5, 1.0), PassTime::Measured(Duration::ZERO));
        assert_eq!(
            pass_time(10, 1010, 2.5),
            PassTime::Measured(Duration::from_nanos(2500))
        );
        assert_eq!(pass_time(7, 6, 1.0), PassTime::Missed);
    }

    #[test]
    fn descriptor_limits() {
        let bad =
            |max_passes, slots| Timing::new(&PassTimingDescriptor { max_passes, slots }, false);
        assert!(matches!(bad(0, 1), Err(RhiError::Frame { .. })));
        assert!(matches!(bad(1, 0), Err(RhiError::Frame { .. })));
        assert!(matches!(
            bad(MAX_TIMED_PASSES + 1, 1),
            Err(RhiError::LimitExceeded { .. })
        ));
        assert!(matches!(
            bad(1, MAX_TIMING_SLOTS + 1),
            Err(RhiError::LimitExceeded { .. })
        ));
        assert!(bad(MAX_TIMED_PASSES, MAX_TIMING_SLOTS).is_ok());
    }
}
