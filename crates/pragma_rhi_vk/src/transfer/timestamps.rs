//! Timestamp queries around parts of a recorded stream (DECISIONS.md #47, #62).
//!
//! A ring of query pools, one per timed submission that may be outstanding. The stream
//! writes queries with [`Command::Timestamp`](super::Command::Timestamp), and a pair around all
//! of itself where [`Device::time_stream`] asks for it (#121); the values are read after the
//! submission that wrote them completed, without waiting.
use super::{Device, Error};
use ash::vk;

/// Most timestamp slots.
pub const MAX_TIMESTAMP_SLOTS: u32 = 16;
/// Most queries of one slot: 256 pairs, and one more for the whole stream.
pub const MAX_TIMESTAMP_QUERIES: u32 = 514;
const WORDS: usize = (MAX_TIMESTAMP_QUERIES as usize).div_ceil(64);

#[derive(Clone, Copy)]
struct Pool {
    raw: vk::QueryPool,
    /// The last submission that wrote the pool.
    until: u64,
    /// One past the highest query that submission wrote.
    used: u32,
}

/// The device's query pools. Empty until timestamps are enabled.
#[derive(Default)]
pub(super) struct State {
    pools: Vec<Pool>,
    queries: u32,
}

/// The queries one stream writes.
pub(super) struct Written {
    bits: [[u64; WORDS]; MAX_TIMESTAMP_SLOTS as usize],
}

impl Default for Written {
    fn default() -> Self {
        Self {
            bits: [[0; WORDS]; MAX_TIMESTAMP_SLOTS as usize],
        }
    }
}

impl Written {
    /// Marks a query; `false` if the stream already writes it or it is out of range.
    fn mark(&mut self, slot: u32, query: u32) -> bool {
        let word = self
            .bits
            .get_mut(slot as usize)
            .and_then(|s| s.get_mut((query / 64) as usize));
        let bit = 1u64.wrapping_shl(query % 64);
        match word {
            Some(word) if *word & bit == 0 => {
                *word |= bit;
                true
            }
            _ => false,
        }
    }

    /// One past the highest marked query of a slot.
    fn end(&self, slot: usize) -> u32 {
        let Some(words) = self.bits.get(slot) else {
            return 0;
        };
        words
            .iter()
            .enumerate()
            .rev()
            .find(|(_, w)| **w != 0)
            .map_or(0, |(at, w)| {
                (at as u32)
                    .saturating_mul(64)
                    .saturating_add(64u32.saturating_sub(w.leading_zeros()))
            })
    }
}

impl State {
    /// Checks one timestamp command of a stream.
    pub(super) fn check(&self, written: &mut Written, slot: u32, query: u32) -> Result<(), Error> {
        if (slot as usize) < self.pools.len() && query < self.queries && written.mark(slot, query) {
            Ok(())
        } else {
            Err(Error::Interface(
                "a timestamp outside the enabled queries or written twice",
            ))
        }
    }

    /// The latest submission that wrote a pool the stream writes again.
    pub(super) fn busy_until(&self, written: &Written) -> u64 {
        self.pools
            .iter()
            .enumerate()
            .filter(|(slot, _)| written.end(*slot) > 0)
            .map(|(_, p)| p.until)
            .max()
            .unwrap_or(0)
    }

    /// Checks the pair around a stream, whose first query is `query`.
    pub(super) fn check_pair(
        &self,
        written: &mut Written,
        (slot, query): (u32, u32),
    ) -> Result<(), Error> {
        self.check(written, slot, query)?;
        self.check(written, slot, query.saturating_add(1))
    }

    /// Resets every query of each written slot up to the highest one the stream writes,
    /// ahead of every pass, so a query it skips reads as unavailable.
    ///
    /// # Safety
    /// `cmd` must be recording outside a render pass, `written` must come from checking the
    /// stream and no submission that wrote these pools may be pending.
    #[allow(unsafe_code)]
    pub(super) unsafe fn reset(&self, r: &ash::Device, cmd: vk::CommandBuffer, written: &Written) {
        for (slot, pool) in self.pools.iter().enumerate() {
            let end = written.end(slot);
            if end > 0 {
                // SAFETY: the caller guarantees the recording state and that the pool is
                // idle; `end` is within the pool, since `check` bounds every query.
                unsafe { r.cmd_reset_query_pool(cmd, pool.raw, 0, end) }
            }
        }
    }

    /// Writes one checked query: a pair's first query before its work, its second after.
    ///
    /// # Safety
    /// `cmd` must be recording and the query must have been checked and reset in it.
    #[allow(unsafe_code)]
    pub(super) unsafe fn write(
        &self,
        r: &ash::Device,
        cmd: vk::CommandBuffer,
        slot: u32,
        query: u32,
    ) {
        if let Some(pool) = self.pools.get(slot as usize) {
            // At the top of the pipe the first of a pair would run ahead of the work before it,
            // and a short pass would seem to take the end of a long one (#80).
            let stage = vk::PipelineStageFlags::BOTTOM_OF_PIPE;
            // SAFETY: the caller guarantees the recording state; the query is inside the
            // pool and was reset earlier in this command buffer.
            unsafe { r.cmd_write_timestamp(cmd, stage, pool.raw, query) }
        }
    }

    /// Records that the queue accepted a stream as submission `index`.
    pub(super) fn submitted(&mut self, written: &Written, index: u64) {
        for (slot, pool) in self.pools.iter_mut().enumerate() {
            let end = written.end(slot);
            if end > 0 {
                pool.until = index;
                pool.used = end;
            }
        }
    }

    /// Teardown after the device drained.
    #[allow(unsafe_code)]
    pub(super) fn destroy(&mut self, r: &ash::Device) {
        for pool in self.pools.drain(..) {
            // SAFETY: called only once no submission that wrote the pool is pending: after the
            // device drained at teardown, after waiting for `until` on replacement, or before
            // the pool was ever written, when another one could not be created.
            unsafe { r.destroy_query_pool(pool.raw, None) }
        }
        self.queries = 0;
    }
}

impl Device {
    /// Nanoseconds per timestamp tick, or `None` when this queue writes no timestamps.
    pub fn timestamp_period_ns(&self) -> Option<f32> {
        self.adapter.timestamp_period_ns()
    }

    /// Creates `slots` query pools of `queries` timestamps each, replacing earlier ones
    /// after the submissions that wrote them completed. After an error the earlier ones are as
    /// they were.
    pub fn enable_timestamps(&mut self, slots: u32, queries: u32) -> Result<(), Error> {
        self.run(|d| d.create_pools(slots, queries))
    }

    #[allow(unsafe_code)]
    fn create_pools(&mut self, slots: u32, queries: u32) -> Result<(), Error> {
        if self.timestamp_period_ns().is_none() {
            return Err(Error::Unavailable);
        }
        if slots == 0
            || queries == 0
            || slots > MAX_TIMESTAMP_SLOTS
            || queries > MAX_TIMESTAMP_QUERIES
        {
            return Err(Error::Interface("too many or no timestamp queries"));
        }
        let mut new = State {
            pools: Vec::new(),
            queries,
        };
        new.pools
            .try_reserve_exact(slots as usize)
            .map_err(|_| Error::Memory(0))?;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(queries);
        for _ in 0..slots {
            #[cfg(test)]
            let injected = match new.pools.len() {
                1 => super::fault(super::Fault::QueryPool),
                _ => Ok(()),
            };
            #[cfg(not(test))]
            let injected = Ok(());
            // SAFETY: a timestamp pool with a bounded, nonzero count on a live device whose
            // queue family has valid timestamp bits. The pool is stored at once and
            // destroyed by `State::destroy`.
            let raw = injected.and_then(|()| unsafe {
                self.raw.create_query_pool(&info, None).map_err(Error::from)
            });
            match raw {
                Ok(raw) => new.pools.push(Pool {
                    raw,
                    until: 0,
                    used: 0,
                }),
                Err(e) => {
                    new.destroy(&self.raw);
                    return Err(e);
                }
            }
        }
        let busy = self.dispatch.timing.pools.iter().map(|p| p.until).max();
        if let Some(busy) = busy.filter(|i| *i > self.completed)
            && let Err(e) = self.poll(Some(busy))
        {
            new.destroy(&self.raw);
            return Err(e);
        }
        self.dispatch.timing.destroy(&self.raw);
        self.dispatch.timing = new;
        Ok(())
    }

    /// Times the whole recorded stream: `query` of `slot` is written before everything it does,
    /// also before the staged writes that go ahead of it, and the next query once all of it is
    /// done. What the stream waits for, earlier submissions and an acquired image, is not in
    /// between. The pair is no command and counts as none.
    /// [`Self::record_reset`] and the end of [`Self::submit_recorded`] forget it.
    pub const fn time_stream(&mut self, slot: u32, query: u32) {
        self.dispatch.span = Some((slot, query));
    }

    /// Forgets what a slot holds, so a later read reports nothing.
    pub fn forget_timestamps(&mut self, slot: u32) {
        if let Some(pool) = self.dispatch.timing.pools.get_mut(slot as usize) {
            pool.used = 0;
        }
    }

    /// The raw ticks of the queries the slot's last submission wrote, from query 0, into
    /// `out`; returns how many. `None` while that submission is still running. A query that
    /// was not written reads as 0. Never waits.
    pub fn read_timestamps(&mut self, slot: u32, out: &mut [u64]) -> Result<Option<usize>, Error> {
        self.run(|d| d.read_pool(slot, out))
    }

    #[allow(unsafe_code)]
    fn read_pool(&mut self, slot: u32, out: &mut [u64]) -> Result<Option<usize>, Error> {
        let pool = *self
            .dispatch
            .timing
            .pools
            .get(slot as usize)
            .ok_or(Error::Interface("unknown timestamp slot"))?;
        if pool.until > self.poll(None)? {
            return Ok(None);
        }
        let count = (pool.used as usize).min(out.len());
        for (query, value) in out.iter_mut().enumerate().take(count) {
            let mut data = [[0u64; 2]];
            // SAFETY: the pool is live, the query is below the highest one written by a
            // completed submission, and the buffer holds one value with its availability
            // word, as the flags ask. Without WAIT an unwritten query returns NOT_READY.
            let result = unsafe {
                self.raw.get_query_pool_results(
                    pool.raw,
                    query as u32,
                    &mut data,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
            };
            #[cfg(test)]
            let result = result.and(
                super::fault(super::Fault::QueryRead).map_err(|_| vk::Result::ERROR_DEVICE_LOST),
            );
            match result {
                Ok(()) | Err(vk::Result::NOT_READY) => {}
                Err(e) => return Err(e.into()),
            }
            let [[ticks, available]] = data;
            *value = if available == 0 { 0 } else { ticks };
        }
        Ok(Some(count))
    }
}

#[cfg(test)]
mod tests;
