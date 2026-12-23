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
//!    nothing but the driver, so this ends.
//!
//! The pipeline cache needs no lock: without `EXTERNALLY_SYNCHRONIZED`, which this crate never
//! asks for, Vulkan synchronizes a `VkPipelineCache` itself in `vkCreate*Pipelines` and
//! `vkGetPipelineCacheData`. Only its destruction must be exclusive, and rule 2 covers that.
use super::lifetime::Kind;
use super::{Core, Error, render};
use crate::admit::StageModule;
use ash::vk;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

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

    fn enter(&self) -> Result<Entered<'_>, Error> {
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

    /// Closes the gate and waits until the last job has left the driver.
    pub(super) fn drain(&self) {
        let mut inside = self.lock();
        inside.closed = true;
        while inside.running > 0 {
            inside = self
                .left
                .wait(inside)
                .unwrap_or_else(PoisonError::into_inner);
        }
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
struct Entered<'a>(&'a Gate);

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

/// One compilation. Equal requests share it: the first job that gets to run compiles, the
/// others wait for it on their own threads, and a job that never runs leaves it to them.
pub(super) struct Build {
    core: Arc<Core>,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    recipe: Recipe,
    made: OnceLock<Result<vk::Pipeline, Failure>>,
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
            made: OnceLock::new(),
        }
    }

    /// Enters the driver, inside the gate.
    fn compile(&self, gate: &Gate) -> Result<vk::Pipeline, Failure> {
        {
            let mut inside = gate.lock();
            inside.builds = inside.builds.saturating_add(1);
        }
        #[cfg(test)]
        super::fault(super::Fault::Pipeline).map_err(|_| Failure::Lost)?;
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
        let made = *self
            .build
            .made
            .get_or_init(|| self.build.compile(&self.gate));
        drop(entered);
        made.map(|_| ()).map_err(Error::from)
    }
}

impl Drop for PipelineJob {
    fn drop(&mut self) {
        self.gate.lock().ended.push((self.kind, self.id));
    }
}

#[cfg(test)]
mod tests;
