//! Per-pass GPU timestamps, copies included, submission CPU phases and device memory reports (DECISIONS.md #47).
//!
//! Pass timing is opt-in per device with [`Device::enable_pass_timing`]. Every later submission
//! that finds a free report slot records the identity of each render, compute and copy pass (its
//! command buffer and position), the CPU time of the submission's phases and, where the device
//! measures timestamps, the GPU time between the pass's beginning and end and that of the whole
//! submission ([`PassTimes::gpu`], DECISIONS.md #121). Reports are
//! delivered without blocking, in submission order, by [`Device::poll_pass_times`] once the GPU
//! has finished the submission. All storage is allocated when timing is enabled; a full ring
//! skips a submission instead of growing.
//!
//! Copies and clears recorded straight into a [`CommandEncoder`](crate::CommandEncoder) are in no
//! pass; the time of the submission alone holds them. [`CommandEncoder::begin_copy_pass`](crate::CommandEncoder::begin_copy_pass)
//! gives those that matter a time (DECISIONS.md #109).
//!
//! A pass time is never an ambiguous zero: [`PassTime::Measured`] is a real measurement (zero
//! included), [`PassTime::Unsupported`] says the device has no timestamps (Null and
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
//! // Reuse one report: `poll_pass_times` allocates nothing once its storage has grown.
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
    /// No GPU timestamps: the Null device, adapters without timestamp
    /// queries, or a device created without [`DeviceFeatures::PASS_TIMESTAMPS`](crate::DeviceFeatures::PASS_TIMESTAMPS).
    Unsupported,
    /// Timestamps are written at the beginning and end of every timed pass, copy passes among
    /// them. There is no device that times some kinds of passes and not others: Vulkan lets a
    /// queue write timestamps anywhere outside a render pass or nowhere, and that is where all of
    /// them are written.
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
    /// A [`CopyPass`](crate::CopyPass).
    Copy,
}

/// The GPU time of one pass, or of a whole submission ([`PassTimes::gpu`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum PassTime {
    /// The time between the timestamps written at the pass's beginning and end. Zero is a valid
    /// measurement of a pass shorter than one tick.
    ///
    /// Both are written when all work before them is done. So the time holds no end of an earlier
    /// pass, but it holds the barriers recorded between the two: the one before each copy, and
    /// ahead of each render pass, dispatch or copy the changes of layout of the textures it uses,
    /// with what they cost the hardware, such as decompressing depth. What was never written and
    /// is read, or written in part, is zeroed first, and that counts too, once. The change back,
    /// say from the target of a copy to a texture that a shader reads, belongs to the next pass
    /// that uses the texture; if nothing in the submission does, or it is not in a timed pass, it
    /// is in no time. For the whole price of a copy, compare the passes after it as well.
    Measured(Duration),
    /// The device has no timestamps ([`TimestampSupport::Unsupported`]); nothing was measured.
    /// The Null device always reports this for passes, never a synthetic zero, and for a
    /// submission unless a test calls [`Device::simulate_gpu_time`].
    #[default]
    Unsupported,
    /// The device measures timestamps but has no valid interval for this pass: its readback
    /// failed; both timestamps read as zero (never written or resolved); the end preceded the
    /// beginning or the interval exceeded 2^35 ticks (a reset counter, or more than about 34
    /// seconds at 1 ns); or the backend timed a different number of passes than the report
    /// lists.
    Missed,
}

/// The identity and GPU time of one pass of a submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PassTiming {
    /// The position of the pass's command buffer in the submitted slice, from 0.
    pub buffer: u32,
    /// The position of the pass among the passes of its command buffer, copy passes included,
    /// from 0.
    pub pass: u32,
    /// Render, compute or copy.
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
    /// finished command buffer. On native the translation of the commands and the recording of
    /// the command buffer, without the checks between them or waiting for a free command
    /// buffer. `None` on Null.
    pub record: Option<Duration>,
    /// Within `execute`: the queue submission call alone. `None` on Null.
    pub queue: Option<Duration>,
    /// The whole submission, from the start of validation to the returned fence.
    pub total: Duration,
}

/// A delivered timing report: one submission's identity, CPU phases, GPU time and pass times.
///
/// Reuse one value with [`Device::poll_pass_times`]: the device swaps storage with it, so
/// delivery stops allocating once the report has held [`PassTimingDescriptor::max_passes`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PassTimes {
    submission: Option<SubmissionIndex>,
    frame: Option<u64>,
    ends_frame: bool,
    gpu: PassTime,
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

    /// Whether this is the last submission of [`Self::frame`]: with it and the earlier reports,
    /// everything of that frame is in. Not in are submissions that found no report slot, which
    /// [`Self::skipped_submissions`] counts.
    ///
    /// It is known once [`Device::end_frame`] was called, so a report that is taken while its own
    /// frame is still open says `false`; so does every report of a frame whose last submission
    /// was skipped. A program that adds up frames therefore also closes one when a report of a
    /// later frame arrives.
    #[must_use]
    pub const fn ends_frame(&self) -> bool {
        self.ends_frame
    }

    /// The GPU time of the whole submission, from before its first work to after its last: pending
    /// uploads that went with it, passes, copies in and outside of passes, and what lies between
    /// them. A submission without passes has one, too.
    ///
    /// What the submission waited for is not in it: neither earlier submissions nor the image of a
    /// surface. So the times of a frame's submissions add up. Work of other programs that the GPU
    /// did in between is in it, as in the time of a pass. The driver's work for a presentation and
    /// the copies that a blocking [`Device::read_buffer`] makes are in no report.
    ///
    /// [`PassTime::Unsupported`] says that this device has no timestamps, or was made without
    /// [`DeviceFeatures::PASS_TIMESTAMPS`](crate::DeviceFeatures::PASS_TIMESTAMPS): then nothing is
    /// known, and a program has to bound its work in another way.
    ///
    /// # It comes late
    ///
    /// A report is there when the GPU is done, 2 to 3 frames after the submission with 2 frames in
    /// flight. Whoever chooses the work of the next frame by it has 2 or 3 frames under way that
    /// were chosen before: leave a reserve, take more work in small steps, and take less at once.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # use std::time::Duration;
    /// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let features = DeviceFeatures::PASS_TIMESTAMPS;
    /// let mut device = adapter.request_device_with_features(&DeviceDescriptor::default(), features)?;
    /// device.enable_pass_timing(&PassTimingDescriptor::new(16, 6))?;
    /// device.simulate_gpu_time(Some(Duration::from_millis(30))); // A slow card, for this test.
    ///
    /// let (mut report, mut spent, mut probes) = (PassTimes::default(), Duration::ZERO, 8_u32);
    /// for _ in 0..4 {
    ///     while device.poll_pass_times(&mut report)? {
    ///         if let PassTime::Measured(time) = report.gpu() {
    ///             spent += time;
    ///         }
    ///         if report.ends_frame() {
    ///             let much = spent > Duration::from_millis(12);
    ///             probes = if much { (probes / 2).max(1) } else { probes + 1 };
    ///             spent = Duration::ZERO;
    ///         }
    ///     }
    ///     device.begin_frame()?;
    ///     // ... record `probes` probes ...
    ///     device.submit([])?;
    ///     device.end_frame()?;
    /// }
    /// assert_eq!(probes, 1);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub const fn gpu(&self) -> PassTime {
        self.gpu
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

    /// Submissions that found no free report slot between the previous submission that got a
    /// slot and this one. Submissions skipped after the last timed one are counted by the next
    /// report.
    #[must_use]
    pub const fn skipped_submissions(&self) -> u64 {
        self.skipped
    }
}

/// How much pass timing storage a device reserves; see [`Device::enable_pass_timing`].
///
/// Unlike the resource descriptors (DECISIONS.md #27), this one is `#[non_exhaustive]` so
/// later options stay additive: build it with [`Self::new`] or [`Default`] and set fields.
///
/// ```
/// use pragma_rhi::PassTimingDescriptor;
/// let mut desc = PassTimingDescriptor::new(8, 3);
/// desc.slots = 6;
/// assert_eq!((desc.max_passes, desc.slots), (8, 6));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct PassTimingDescriptor {
    /// Passes described per submission, `1..=`[`MAX_TIMED_PASSES`]. Later passes are counted by
    /// [`PassTimes::untimed_passes`].
    pub max_passes: u32,
    /// Reports kept until delivered, `1..=`[`MAX_TIMING_SLOTS`]. Keep at least
    /// [`Device::frames_in_flight`] plus the frames between submission and delivery.
    pub slots: u32,
}

impl PassTimingDescriptor {
    /// Room for `max_passes` passes per submission and `slots` undelivered reports.
    #[must_use]
    pub const fn new(max_passes: u32, slots: u32) -> Self {
        Self { max_passes, slots }
    }
}

impl Default for PassTimingDescriptor {
    /// 16 passes, 4 slots.
    fn default() -> Self {
        Self::new(16, 4)
    }
}

/// One report slot.
#[derive(Debug, Default)]
struct Slot {
    report: PassTimes,
    /// Whether the backend writes timestamps for this report.
    measured: bool,
    /// Whether the backend timed exactly the listed passes.
    consistent: bool,
    /// The GPU time that a test asked for.
    simulated: Option<Duration>,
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
    /// The position of the caller's first buffer among the batches (after uploads).
    pub(crate) first: usize,
    /// Most passes the backend may time.
    pub(crate) max: u32,
    /// Out: passes the backend wrote timestamps for.
    pub(crate) timed: u32,
    pub(crate) record: Option<Duration>,
    pub(crate) queue: Option<Duration>,
}

impl Probe {
    /// The timestamp commands of a submission with so many passes: two for each measured one.
    pub(crate) fn commands(&self, passes: usize) -> usize {
        let most = self.slot.map_or(0, |_| self.max as usize);
        passes.min(most).saturating_mul(2)
    }
}

/// A submission in progress, between validation and the backend.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Started {
    start: Instant,
    slot: Option<usize>,
    /// Submissions skipped since the previous slotted one, owned by this report.
    skipped: u64,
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
        let oom = |bytes: usize| RhiError::out_of_memory(bytes as u64);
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
        let skipped = if slot.is_none() {
            self.skipped = self.skipped.saturating_add(1);
            0
        } else {
            core::mem::take(&mut self.skipped)
        };
        Started {
            start: Instant::now(),
            slot,
            skipped,
        }
    }

    /// The probe the backend fills in for a started submission.
    pub(crate) fn probe(&self, started: &Started, first: usize) -> Probe {
        Probe {
            slot: started.slot.filter(|_| self.measured),
            first,
            max: self.max_passes,
            timed: 0,
            record: None,
            queue: None,
        }
    }

    /// Returns the slot of a failed submission and its skipped count. The caller resets the
    /// backend's timestamp slot of the same index.
    pub(crate) fn abandon(&mut self, started: Started) -> Option<usize> {
        let slot = started.slot?;
        self.skipped = self.skipped.saturating_add(started.skipped);
        self.free.push(slot);
        self.measured.then_some(slot)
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
        simulated: Option<Duration>,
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
        report.ends_frame = false;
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
        report.gpu = time;
        let mut untimed = 0u32;
        for (buffer, batch) in batches.iter().skip(first_buffer).enumerate() {
            let mut pass = 0u32;
            for op in &batch.ops {
                let kind = match op {
                    Op::RenderPass(_) => PassKind::Render,
                    Op::ComputePass(_) => PassKind::Compute,
                    Op::CopyPass(_) => PassKind::Copy,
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
        report.skipped = started.skipped;
        // The backend counts passes itself; a disagreement voids every time.
        slot.consistent = !measured || probe.timed as usize == report.passes.len();
        slot.measured = measured;
        slot.simulated = simulated;
        self.pending.push_back(slot_index);
    }

    /// Marks the report of a frame's last submission, if it has one that still waits.
    pub(crate) fn end_frame(&mut self, frame: Option<u64>, last: u64) {
        if let Some(slot) = self.pending.back()
            && let Some(slot) = self.slots.get_mut(*slot)
            && slot.report.frame == frame
            && slot.report.submission == Some(SubmissionIndex(last))
        {
            slot.report.ends_frame = true;
        }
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

    /// Stores the time of the submission, after the backend has read a report, and marks every
    /// pass missed if the report is inconsistent.
    pub(crate) fn settle(&mut self, slot: usize, gpu: PassTime) {
        let Some(entry) = self.slots.get_mut(slot) else {
            return;
        };
        entry.report.gpu = gpu;
        if !entry.consistent {
            for pass in &mut entry.report.passes {
                pass.time = PassTime::Missed;
            }
        }
    }

    /// Delivers the oldest report into `out` and frees its slot.
    pub(crate) fn deliver(&mut self, out: &mut PassTimes) {
        let Some(slot) = self.pending.pop_front() else {
            return;
        };
        if let Some(entry) = self.slots.get_mut(slot) {
            if let Some(time) = entry.simulated {
                entry.report.gpu = PassTime::Measured(time);
            }
            core::mem::swap(out, &mut entry.report);
        }
        self.free.push(slot);
    }
}

/// The fewest valid timestamp bits Vulkan allows a queue that has any . The exact count is not kept, so intervals are taken modulo
/// 2^36: correct whatever the bits above hold, and across one counter wrap.
const VALID_BITS: u32 = 36;

/// Converts raw begin/end ticks to a pass time. Both zero means the pair was never written:
/// the provider reads unwritten queries as zero, and a live counter does not read zero at both
/// ends of a pass. A masked interval above half the valid range is a reversed or reset pair.
#[cfg_attr(
    not(any(feature = "native", test)),
    expect(dead_code, reason = "the null backend resolves no timestamps")
)]
pub(crate) fn pass_time(begin: u64, end: u64, period_ns: f32) -> PassTime {
    let mask = (1u64 << VALID_BITS).wrapping_sub(1);
    let ticks = end.wrapping_sub(begin) & mask;
    if (begin == 0 && end == 0) || ticks > mask >> 1 {
        return PassTime::Missed;
    }
    let ns = ticks as f64 * f64::from(period_ns);
    // Float to integer casts saturate; NaN becomes zero.
    PassTime::Measured(Duration::from_nanos(ns as u64))
}

/// The memory of an adapter that belongs to the device; see
/// [`Adapter::memory`](crate::Adapter::memory).
///
/// ```
/// # use pragma_rhi::*;
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let memory = adapter.memory();
/// println!("{} MiB for textures", memory.largest_heap >> 20);
/// assert!(memory.largest_heap <= memory.device_local);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct AdapterMemory {
    /// The bytes of all heaps of the device together. A driver may list some memory twice, as
    /// a heap and as the window of it that the CPU sees.
    pub device_local: u64,
    /// The bytes of the largest heap. Textures and most buffers go there, so this is the number
    /// to choose a quality level by. On an integrated GPU it is a part of the machine's memory.
    pub largest_heap: u64,
}

/// What this process may take of the device's memory, and has taken, at one moment; see
/// [`Device::memory_budget`].
///
/// All numbers are bytes, and all but the last two are about the largest heap of the device,
/// where textures go and buffers that the host does not map. It is a report and not a promise: another program may take the
/// memory between the call and the allocation, so an allocation that fits can still fail with
/// [`RhiError::OutOfMemory`].
///
/// # On Windows
///
/// All programs share the card, the desktop among them. The operating system gives each process
/// a budget and lowers it when others need more, so `heap - budget` is roughly what others hold.
/// Going over the budget need not fail: Windows may accept the allocation and move memory out
/// to the machine's own, which shows as frames that stall. So compare with the budget instead of
/// trying whether an allocation succeeds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct MemoryBudget {
    /// The size of the heap.
    pub heap: u64,
    /// What this process may hold of the heap in all. It may be less than `used`.
    pub budget: u64,
    /// What this process holds of the heap: every device in it, the driver's own needs, and other
    /// libraries that use the GPU.
    pub used: u64,
    /// Whether the driver measured `budget` and `used` (`VK_EXT_memory_budget`). If not, `budget`
    /// is a guess of four fifths of the heap and `used` is `allocated`: nothing is known about
    /// other programs, so leave more room. Null knows its numbers exactly.
    pub measured: bool,
    /// What this device may allocate of the heap in all. An allocation over it is
    /// [`RhiError::OutOfMemory`] with this number, and the driver is not asked. It is the heap
    /// less a reserve for the driver, for the images of surfaces and for the desktop: an eighth
    /// of the heap, at most 512 MiB; a quarter where the GPU has no memory of its own. Or it is
    /// what [`Adapter::with_memory_limit`](crate::Adapter::with_memory_limit) set. On Null it is
    /// [`NullConfig::memory_budget`](crate::NullConfig::memory_budget).
    pub limit: u64,
    /// What this device has allocated of the heap for buffers and textures. What was destroyed
    /// counts until the GPU is done with it.
    pub allocated: u64,
    /// The same limit for the memory of the machine, where buffers with
    /// [`BufferUsages::MAP_READ`](crate::BufferUsages::MAP_READ) or
    /// [`MAP_WRITE`](crate::BufferUsages::MAP_WRITE) live and the device's own ones for uploads
    /// and readbacks: half of it. They take nothing from `limit`. A GPU without memory of its
    /// own, and Null, has one memory for all: then this is `limit`.
    pub host_limit: u64,
    /// What this device has allocated of that; the same as `allocated` where there is one memory.
    pub host_allocated: u64,
}

impl MemoryBudget {
    /// What can still be allocated without going over `budget` or `limit`.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let device = adapter.request_device(&DeviceDescriptor::default())?;
    /// let now = device.memory_budget()?;
    /// assert!(now.available() <= now.budget - now.used);
    /// # Ok::<(), RhiError>(())
    /// ```
    #[must_use]
    pub const fn available(&self) -> u64 {
        let budget = self.budget.saturating_sub(self.used);
        let limit = self.limit.saturating_sub(self.allocated);
        if budget < limit { budget } else { limit }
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

    /// Makes every later submission report `time` as its [`PassTimes::gpu`], on every backend, to
    /// test what a program does on a slow GPU; `None` ends it. A submission keeps what was set when
    /// it was made. No work takes longer for it, and passes keep their own times.
    ///
    /// The rules are those of a measured time: only a device with
    /// [`DeviceFeatures::PASS_TIMESTAMPS`](crate::DeviceFeatures::PASS_TIMESTAMPS) reports it, after
    /// [`Self::enable_pass_timing`] and when the submission is done, late if
    /// [`NullConfig::latency`](crate::NullConfig::latency) says so. [`Self::timestamp_support`]
    /// stays what it is, so a program that is tested on Null looks at `gpu()` itself.
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # use std::time::Duration;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// let features = DeviceFeatures::PASS_TIMESTAMPS;
    /// let mut device = adapter.request_device_with_features(&DeviceDescriptor::default(), features)?;
    /// device.enable_pass_timing(&PassTimingDescriptor::default())?;
    /// device.simulate_gpu_time(Some(Duration::from_millis(80)));
    /// device.submit([])?;
    /// let mut report = PassTimes::default();
    /// assert!(device.poll_pass_times(&mut report)?);
    /// assert_eq!(report.gpu(), PassTime::Measured(Duration::from_millis(80)));
    /// # Ok::<(), RhiError>(())
    /// ```
    pub const fn simulate_gpu_time(&mut self, time: Option<Duration>) {
        self.gpu_time = time;
    }

    /// The GPU time that a submission made now reports instead of its own.
    pub(crate) fn simulated_gpu_time(&self) -> Option<Duration> {
        self.gpu_time.filter(|_| {
            let features = self.features();
            features.contains(crate::DeviceFeatures::PASS_TIMESTAMPS)
        })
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
            let Some(gpu) = self.backend.read_timestamps(slot, passes)? else {
                return Ok(false);
            };
            timing.settle(slot, gpu);
        }
        if let Some(timing) = self.timing.as_mut() {
            timing.deliver(report);
        }
        Ok(true)
    }

    /// How much of the device's memory this process may still take, asked of the driver now. Ask
    /// before a large allocation, and again in a while: on a desktop the answer moves with the
    /// other programs. It costs one call of the driver, without a lock, an allocation or a
    /// wait, so once in each frame is fine. [`MemoryBudget`] says what the numbers mean.
    ///
    /// # Errors
    ///
    /// [`RhiError::DeviceLost`].
    ///
    /// ```
    /// # use pragma_rhi::*;
    /// # let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
    /// # let device = adapter.request_device(&DeviceDescriptor::default())?;
    /// // The largest shadow map that leaves a quarter of what is there to everything else.
    /// let room = device.memory_budget()?.available() / 4 * 3;
    /// let side = [8192_u64, 4096, 2048].into_iter().find(|side| side * side * 4 <= room);
    /// assert_eq!(side, Some(8192));
    /// # Ok::<(), RhiError>(())
    /// ```
    pub fn memory_budget(&self) -> Result<MemoryBudget, RhiError> {
        self.alive()?;
        Ok(self.backend.memory_budget())
    }

    /// The device memory allocator's report, where the backend keeps one: `None` on Null (see [`Self::allocated_bytes`]). On native every
    /// buffer, texture and block for uploads has a memory block of its own, so `reserved` equals
    /// `allocated` and `blocks` equals `allocations`; what was destroyed counts until the GPU is
    /// done with it.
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
        // Never written or resolved: not a zero-length pass.
        assert_eq!(pass_time(0, 0, 1.0), PassTime::Missed);
        // Garbage above the valid bits and a counter wrap still give the interval.
        let high = 0xABCD_u64 << 40;
        assert_eq!(
            pass_time(high | ((1 << 36) - 10), high | 5, 1.0),
            PassTime::Measured(Duration::from_nanos(15))
        );
        assert_eq!(pass_time(1, 1 + (1 << 35) + 1, 1.0), PassTime::Missed);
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
