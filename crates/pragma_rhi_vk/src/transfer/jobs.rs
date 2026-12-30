//! Pipelines compiled away from the device's thread (DECISIONS.md #77).
//!
//! `begin_*_pipeline` validates on the device's thread, takes a place in the table and gives
//! the caller an id and a [`PipelineJob`]. The job enters the driver on whatever thread runs
//! it. The device learns of the result when it settles the jobs that ended; nothing but the
//! device's owner touches its tables.
//!
//! What a job names stays alive because of two rules:
//!
//! 1. Until it is dropped, a job counts as a user of its table entry. The entry keeps the
//!    pipeline layout, so releasing both while the driver reads them destroys neither.
//! 2. The device's teardown closes the [`Gate`] first. A job that has not entered yet never
//!    will, and those that have are waited for before anything is destroyed. They wait for
//!    nothing but the driver. If that does not return within the wait limit, nothing is
//!    destroyed (DECISIONS.md #117).
//!
//! The pipeline cache needs no lock: without `EXTERNALLY_SYNCHRONIZED`, which this crate never
//! asks for, Vulkan synchronizes a `VkPipelineCache` itself in `vkCreate*Pipelines` and
//! `vkGetPipelineCacheData`. Only its destruction must be exclusive, and rule 2 covers that.
use super::lifetime::Kind;
use super::{Core, Error, render};
use crate::admit::StageModule;
use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Duration;

/// Why a compilation failed, as every job of the same pipeline learns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Lost,
    Memory(u64),
    Interface(&'static str),
    Driver(i32),
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        match error {
            Error::Lost => Self::Lost,
            Error::Memory(bytes) => Self::Memory(bytes),
            Error::Interface(what) => Self::Interface(what),
            Error::Driver(code) => Self::Driver(code),
            _ => Self::Driver(vk::Result::ERROR_UNKNOWN.as_raw()),
        }
    }
}

impl From<Failure> for Error {
    fn from(failure: Failure) -> Self {
        match failure {
            Failure::Lost => Self::Lost,
            Failure::Memory(bytes) => Self::Memory(bytes),
            Failure::Interface(what) => Self::Interface(what),
            Failure::Driver(code) => Self::Driver(code),
        }
    }
}

/// Who is inside the driver, and which jobs ended.
#[derive(Default)]
struct Inside {
    closed: bool,
    running: usize,
    builds: u64,
    ended: Vec<(Kind, u64)>,
}

/// What the device and its jobs share.
#[derive(Default)]
pub(super) struct Gate {
    inside: Mutex<Inside>,
    left: Condvar,
}

impl Gate {
    // Every critical section is a few assignments, so a panic elsewhere leaves it usable.
    fn lock(&self) -> MutexGuard<'_, Inside> {
        self.inside.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn enter(&self) -> Result<Entered<'_>, Error> {
        let mut inside = self.lock();
        if inside.closed {
            return Err(Error::Lost);
        }
        inside.running = inside.running.saturating_add(1);
        Ok(Entered(self))
    }

    /// No job enters the driver any more. Those inside go on.
    pub(super) fn close(&self) {
        self.lock().closed = true;
    }

    /// Closes the gate and waits until the last job has left the driver, or `limit` is over:
    /// then it is `false`, and a job may read what it names for ever.
    pub(super) fn drain(&self, limit: Option<Duration>) -> bool {
        let mut inside = self.lock();
        inside.closed = true;
        let Some(limit) = limit else {
            while inside.running > 0 {
                let woken = self.left.wait(inside);
                inside = woken.unwrap_or_else(PoisonError::into_inner);
            }
            return true;
        };
        let waited = self
            .left
            .wait_timeout_while(inside, limit, |inside| inside.running > 0);
        let (inside, _) = waited.unwrap_or_else(PoisonError::into_inner);
        inside.running == 0
    }

    pub(super) fn builds(&self) -> u64 {
        self.lock().builds
    }

    /// Exchanges the list of ended jobs for an empty one.
    pub(super) fn take_ended(&self, list: &mut Vec<(Kind, u64)>) {
        list.clear();
        std::mem::swap(list, &mut self.lock().ended);
    }
}

/// A job between entering and leaving, also by a panic.
pub(super) struct Entered<'a>(&'a Gate);

impl Drop for Entered<'_> {
    fn drop(&mut self) {
        let mut inside = self.0.lock();
        inside.running = inside.running.saturating_sub(1);
        if inside.running == 0 {
            self.0.left.notify_all();
        }
    }
}

/// What a pipeline is made of, owned.
pub(super) enum Recipe {
    Compute(StageModule),
    Render(render::Recipe),
}

/// What a compilation made, once it has ended.
type Outcome = OnceLock<Result<vk::Pipeline, Failure>>;

/// One compilation. Equal requests share it: the first job that gets to run compiles, the
/// others wait for it or leave it to that one, and a job that never runs leaves it to them.
pub(super) struct Build {
    core: Arc<Core>,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    recipe: Recipe,
    /// Whether a job is in the driver for it, or was.
    claimed: AtomicBool,
    /// Apart from the rest, so that who waits for it does not keep the device.
    made: Arc<Outcome>,
}

impl Build {
    pub(super) fn new(
        core: Arc<Core>,
        cache: vk::PipelineCache,
        layout: vk::PipelineLayout,
        recipe: Recipe,
    ) -> Self {
        Self {
            core,
            cache,
            layout,
            recipe,
            claimed: AtomicBool::new(false),
            made: Arc::default(),
        }
    }

    /// Whether the caller is the first to compile it.
    fn claim(&self) -> bool {
        !self.claimed.swap(true, Ordering::Relaxed)
    }

    /// Compiles, or waits for the job that does.
    fn compile_once(&self, gate: &Gate) -> Result<vk::Pipeline, Failure> {
        /// Ends the compilation if its thread unwinds: others may be waiting for it.
        struct Ended<'a>(&'a Outcome);
        impl Drop for Ended<'_> {
            fn drop(&mut self) {
                let unknown = Failure::Driver(vk::Result::ERROR_UNKNOWN.as_raw());
                let _ = self.0.set(Err(unknown));
            }
        }
        self.claim();
        let _ended = Ended(&self.made);
        *self.made.get_or_init(|| self.compile(gate))
    }

    /// Enters the driver, inside the gate.
    fn compile(&self, gate: &Gate) -> Result<vk::Pipeline, Failure> {
        {
            let mut inside = gate.lock();
            inside.builds = inside.builds.saturating_add(1);
        }
        #[cfg(test)]
        {
            super::fault(super::Fault::Pipeline).map_err(|_| Failure::Lost)?;
            assert!(
                super::fault(super::Fault::Panic).is_ok(),
                "asked for by a test"
            );
        }
        let raw = &self.core.raw;
        match &self.recipe {
            Recipe::Compute(module) => {
                super::dispatch::compile(raw, self.cache, self.layout, module)
            }
            Recipe::Render(recipe) => recipe.compile(raw, self.cache, self.layout),
        }
        .map_err(Failure::from)
    }
}

/// The Vulkan object of a table entry: made, or still to come from a [`Build`].
pub(super) struct Made {
    raw: vk::Pipeline,
    build: Option<Arc<Build>>,
}

impl Made {
    pub(super) fn new(build: Arc<Build>) -> Self {
        Self {
            raw: vk::Pipeline::null(),
            build: Some(build),
        }
    }

    /// The pipeline, once the device has settled it.
    pub(super) fn ready(&self) -> Option<vk::Pipeline> {
        (self.raw != vk::Pipeline::null()).then_some(self.raw)
    }

    /// The compilation, unless it is done or failed.
    fn pending(&self) -> Option<&Arc<Build>> {
        self.build.as_ref().filter(|b| b.made.get().is_none())
    }

    /// Takes over what the compilation made, if it has ended.
    pub(super) fn settle(&mut self) {
        if let Some(raw) = self
            .build
            .as_ref()
            .and_then(|b| b.made.get())
            .and_then(|made| made.ok())
        {
            self.raw = raw;
            self.build = None;
        }
    }

    fn failure(&self) -> Option<Failure> {
        self.build
            .as_ref()
            .and_then(|b| b.made.get())
            .and_then(|made| made.err())
    }

    /// Whether the compilation ended without a pipeline.
    pub(super) fn failed(&self) -> bool {
        self.failure().is_some()
    }

    /// Whether it ended because the device is lost.
    pub(super) fn lost(&self) -> bool {
        self.failure() == Some(Failure::Lost)
    }

    /// The pipeline, or why there is none (yet).
    pub(super) fn check(&self) -> Result<(), Error> {
        match self.failure() {
            Some(failure) => Err(failure.into()),
            None if self.ready().is_none() => {
                Err(Error::Interface("the pipeline is still being compiled"))
            }
            None => Ok(()),
        }
    }
}

/// The compilation of a pipeline, to be run on any thread, once.
///
/// It is made by [`Device::begin_compute_pipeline`](super::Device::begin_compute_pipeline) or
/// [`Device::begin_render_pipeline`](super::Device::begin_render_pipeline), and
/// [`Device::finish_pipeline`](super::Device::finish_pipeline) tells how it ended. Dropping it
/// without running it cancels it, unless an equal request has a job of its own. After the
/// device was lost or dropped it does not enter the driver.
/// ```
/// fn elsewhere(job: pragma_rhi_vk::PipelineJob) {
///     std::thread::spawn(move || job.run());
/// }
/// # let _ = elsewhere;
/// ```
#[must_use = "the pipeline is compiled only by running the job"]
pub struct PipelineJob {
    gate: Arc<Gate>,
    build: Arc<Build>,
    kind: Kind,
    id: u64,
}

impl std::fmt::Debug for PipelineJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineJob")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl PipelineJob {
    /// The job of a table entry that is not done, which the caller counted as its user.
    pub(super) fn of(gate: &Arc<Gate>, made: &Made, kind: Kind, id: u64) -> Option<Self> {
        made.pending().map(|build| Self {
            gate: Arc::clone(gate),
            build: Arc::clone(build),
            kind,
            id,
        })
    }

    /// Compiles the pipeline, or waits for an equal job that already does. Blocks for as long
    /// as the driver takes.
    ///
    /// # Errors
    /// The driver's, or [`Error::Lost`] after the device was lost or dropped.
    pub fn run(self) -> Result<(), Error> {
        let entered = self.gate.enter()?;
        let made = self.build.compile_once(&self.gate);
        drop(entered);
        made.map(|_| ()).map_err(Error::from)
    }

    /// [`Self::run`], but for a thread that has other work: `None` at once if an equal job is
    /// compiling, whose end [`Self::build`] tells.
    pub fn run_unless_shared(self) -> Option<Result<(), Error>> {
        let entered = match self.gate.enter() {
            Ok(entered) => entered,
            Err(error) => return Some(Err(error)),
        };
        let first = self.build.claim();
        if !first && self.build.made.get().is_none() {
            return None;
        }
        let made = self.build.compile_once(&self.gate);
        drop(entered);
        Some(made.map(|_| ()).map_err(Error::from))
    }

    /// The compilation that this job shares with its equals.
    #[must_use]
    pub fn build(&self) -> PipelineBuild {
        PipelineBuild(Arc::clone(&self.build.made))
    }
}

/// A compilation that equal [`PipelineJob`]s share. It ends when one of them has run; if all
/// are dropped before, it never does. Holding it keeps nothing else alive.
/// ```
/// fn is_done(build: &pragma_rhi_vk::PipelineBuild) -> bool {
///     build.result().is_some()
/// }
/// # let _ = is_done;
/// ```
#[derive(Clone, Debug)]
pub struct PipelineBuild(Arc<Outcome>);

impl PipelineBuild {
    /// How it ended, if it has.
    #[must_use]
    pub fn result(&self) -> Option<Result<(), Error>> {
        self.0
            .get()
            .map(|made| made.map(|_| ()).map_err(Error::from))
    }

    /// Blocks until it has ended. Only for a job that [`PipelineJob::run_unless_shared`] left to
    /// another, which then compiles or has compiled it.
    ///
    /// # Errors
    /// As [`PipelineJob::run`].
    pub fn wait(&self) -> Result<(), Error> {
        self.0.wait().map(|_| ()).map_err(Error::from)
    }
}

impl Drop for PipelineJob {
    fn drop(&mut self) {
        self.gate.lock().ended.push((self.kind, self.id));
    }
}

#[cfg(test)]
mod tests;
