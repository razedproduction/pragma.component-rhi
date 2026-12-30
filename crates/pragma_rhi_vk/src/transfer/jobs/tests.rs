use super::super::render::{ColorTargetSpec, DepthStateSpec, RenderPipelineSpec};
use super::super::texture::TexelFormat;
use super::super::{FAILURE, Fault};
use super::*;
use crate::{
    BufferKind, BufferUse, Command, Device, GroupEntry, LayoutBinding, Loader, MAX_OBJECTS, Stages,
    TrustedModule,
};
use std::sync::mpsc;
use std::thread;

type T = Result<(), Error>;
type Begun = (u64, Option<PipelineJob>);

#[test]
fn a_closed_gate_lets_nobody_in() -> T {
    let gate = Gate::default();
    drop(gate.enter()?);
    gate.close();
    assert!(matches!(gate.enter(), Err(Error::Lost)));
    // Nobody is inside, so there is nothing to wait for.
    assert!(gate.drain(None));
    Ok(())
}

#[test]
fn draining_waits_for_every_job_inside() -> T {
    let gate = Gate::default();
    let (first, second) = (gate.enter()?, gate.enter()?);
    let (tell, told) = mpsc::channel();
    thread::scope(|s| {
        s.spawn(|| {
            assert!(gate.drain(None));
            let _ = tell.send(());
        });
        // The other thread has closed the gate, so it drains or is about to.
        while gate.enter().is_ok() {
            thread::yield_now();
        }
        drop(first);
        assert!(told.recv_timeout(Duration::from_millis(50)).is_err());
        drop(second);
        assert!(told.recv_timeout(Duration::from_secs(60)).is_ok());
    });
    Ok(())
}

fn device() -> Result<Device, Error> {
    Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)?
        .open()
}

fn layout(d: &mut Device) -> Result<[u64; 2], Error> {
    let stages = Stages::new(true, true, false);
    let set = d.create_set_layout(&[
        LayoutBinding::new(0, BufferKind::Storage, false, stages),
        LayoutBinding::new(1, BufferKind::Uniform, false, stages),
    ])?;
    Ok([set, d.create_pipeline_layout(&[set])?])
}

fn kernel(d: &mut Device, layout: u64) -> Result<Begun, Error> {
    let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
    d.begin_compute_pipeline(layout, module)
}

/// A pipeline of the particle draw that differs from others by its depth bias.
fn draw(d: &mut Device, layout: u64, n: usize) -> Result<Begun, Error> {
    let module = |name| TrustedModule::named(name).ok_or(Error::Invalid);
    let targets = [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm))];
    let mut depth = DepthStateSpec::new(TexelFormat::Depth32Float);
    depth.bias_constant = i32::try_from(n).map_err(|_| Error::Invalid)?;
    let mut spec = RenderPipelineSpec::new(layout, module("particleVS")?);
    spec.fragment = Some(module("particlePS")?.into());
    spec.targets = &targets;
    spec.depth = Some(depth);
    d.begin_render_pipeline(&spec)
}

fn job((id, job): Begun) -> Result<(u64, PipelineJob), Error> {
    Ok((id, job.ok_or(Error::Invalid)?))
}

fn run_elsewhere(job: PipelineJob) -> T {
    thread::spawn(move || job.run())
        .join()
        .unwrap_or(Err(Error::Invalid))
}

/// Set layouts, pipeline layouts, compute pipelines, render pipelines and groups.
fn live(d: &Device) -> [usize; 5] {
    d.dispatch.live()
}

const UNFINISHED: Result<(), Error> = Err(Error::Interface("the pipeline is still being compiled"));

#[track_caller]
fn same(left: Result<(), Error>, right: Result<(), Error>) {
    assert_eq!(format!("{left:?}"), format!("{right:?}"));
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_begun_pipeline_works_only_once_its_job_ran() -> T {
    let mut d = device()?;
    let [set, layout] = layout(&mut d)?;
    let storage = d.allocate_buffer(64, BufferUse::new(true, false, false))?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let entries = [
        GroupEntry::new(0, storage, 0, 64),
        GroupEntry::new(1, params, 0, 16),
    ];
    let group = d.create_bind_group(set, &entries)?;
    let (id, job) = job(kernel(&mut d, layout)?)?;
    same(d.finish_pipeline(id), UNFINISHED);
    let submit = |d: &mut Device| -> T {
        d.record(Command::Pipeline(id))?;
        d.record_group(0, group, &[])?;
        d.record(Command::Dispatch([1, 1, 1]))?;
        let next = d.submitted.saturating_add(1);
        d.submit_recorded(next).map(|_| ())
    };
    same(submit(&mut d), Err(Error::ForeignOwner));
    run_elsewhere(job)?;
    d.finish_pipeline(id)?;
    submit(&mut d)
}

#[test]
#[ignore = "Vulkan hardware"]
fn everything_may_be_released_while_a_job_waits() -> T {
    let mut d = device()?;
    let [set, layout] = layout(&mut d)?;
    let (compute, first) = job(kernel(&mut d, layout)?)?;
    let (render, second) = job(draw(&mut d, layout, 0)?)?;
    d.release_set_layout(set);
    d.release_pipeline_layout(layout);
    d.release_pipeline(compute);
    d.release_pipeline(render);
    d.poll(None)?;
    // The jobs still read the layout.
    assert_eq!(live(&d), [1, 1, 1, 1, 0]);
    run_elsewhere(first)?;
    run_elsewhere(second)?;
    d.settle_pipelines();
    d.poll(None)?;
    assert_eq!(live(&d), [0; 5]);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_dropped_job_cancels_only_itself() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    // Nobody else wants it: it goes without having been compiled.
    let (id, alone) = job(kernel(&mut d, layout)?)?;
    drop(alone);
    same(d.finish_pipeline(id), UNFINISHED);
    d.release_pipeline(id);
    assert_eq!((live(&d)[2], d.pipeline_builds()), (0, 0));
    // Two equal requests: the second compiles what the first left.
    let (id, first) = job(kernel(&mut d, layout)?)?;
    let (same_id, second) = job(kernel(&mut d, layout)?)?;
    assert_eq!(id, same_id);
    drop(first);
    d.release_pipeline(id);
    run_elsewhere(second)?;
    d.finish_pipeline(id)?;
    assert_eq!(d.pipeline_builds(), 1);
    // A third finds it done, and the last release takes it away.
    assert!(matches!(kernel(&mut d, layout)?, (found, None) if found == id));
    d.release_pipeline(id);
    d.finish_pipeline(id)?;
    d.release_pipeline(id);
    assert_eq!(live(&d)[2], 0);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn equal_and_different_jobs_run_at_once_in_any_order() -> T {
    const DIFFERENT: usize = 24;
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let mut jobs = Vec::new();
    let mut ids = Vec::new();
    for n in 0..DIFFERENT * 2 {
        let (id, job) = job(draw(&mut d, layout, n % DIFFERENT)?)?;
        ids.push(id);
        jobs.push(job);
    }
    // Ids follow the order of the requests, whatever the threads do.
    let (once, again) = ids.split_at(DIFFERENT);
    assert_eq!(once, again);
    assert!(once.is_sorted());
    let jobs = Mutex::new(jobs);
    let next = || jobs.lock().unwrap_or_else(PoisonError::into_inner).pop();
    let failed = Mutex::new(Vec::new());
    thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| {
                while let Some(job) = next() {
                    if let Err(e) = job.run() {
                        failed
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .push(format!("{e:?}"));
                    }
                }
            });
        }
        // The device goes on working and reads the cache the jobs write.
        for _ in 0..20 {
            assert!(d.poll(None).is_ok());
            assert!(d.driver_cache_bytes().is_ok());
        }
    });
    let failed = failed.into_inner().unwrap_or_else(PoisonError::into_inner);
    assert!(failed.is_empty(), "{failed:?}");
    for id in once {
        d.finish_pipeline(*id)?;
    }
    assert_eq!(d.pipeline_builds(), DIFFERENT as u64);
    for id in ids {
        d.release_pipeline(id);
    }
    assert_eq!(live(&d)[3], 0);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn unfinished_pipelines_count_against_the_limit() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let mut begun = Vec::new();
    for n in 0..MAX_OBJECTS {
        begun.push(job(draw(&mut d, layout, n)?)?);
    }
    let refused = |d: &mut Device| {
        let full = draw(d, layout, MAX_OBJECTS);
        matches!(
            full,
            Err(Error::Limit {
                limit: "live_render_pipelines",
                ..
            })
        )
    };
    assert!(refused(&mut d));
    // Giving up the handle is not enough: the job still counts.
    let (id, last) = begun.pop().ok_or(Error::Invalid)?;
    d.release_pipeline(id);
    assert!(refused(&mut d));
    drop(last);
    draw(&mut d, layout, MAX_OBJECTS)?;
    assert_eq!(d.pipeline_builds(), 0);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_job_that_loses_the_device_ends_the_others() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let (_, first) = job(draw(&mut d, layout, 0)?)?;
    let (_, second) = job(draw(&mut d, layout, 1)?)?;
    let ran = thread::spawn(move || {
        FAILURE.set(Some(Fault::Pipeline));
        first.run()
    });
    let ran = ran.join().unwrap_or(Err(Error::Invalid));
    same(ran, Err(Error::Lost));
    // The device finds out when it looks, here by polling.
    assert!(!d.is_lost());
    same(d.poll(None).map(|_| ()), Err(Error::Lost));
    assert!(d.is_lost());
    same(run_elsewhere(second), Err(Error::Lost));
    assert_eq!(d.pipeline_builds(), 1);
    same(kernel(&mut d, layout).map(|_| ()), Err(Error::Lost));
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_job_may_outlive_its_device() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let (_, never) = job(draw(&mut d, layout, 0)?)?;
    let (_, dropped) = job(draw(&mut d, layout, 1)?)?;
    let (_, done) = job(draw(&mut d, layout, 2)?)?;
    // Compiled, but the device never hears of it: its teardown must destroy it.
    run_elsewhere(done)?;
    drop(d);
    drop(dropped);
    same(run_elsewhere(never), Err(Error::Lost));
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn dropping_the_device_races_with_its_jobs() -> T {
    for _ in 0..8 {
        let mut d = device()?;
        let [_, layout] = layout(&mut d)?;
        let mut threads = Vec::new();
        for n in 0..6 {
            let (_, job) = job(draw(&mut d, layout, n)?)?;
            threads.push(thread::spawn(move || job.run()));
        }
        drop(d);
        for thread in threads {
            let ran = thread.join().unwrap_or(Err(Error::Invalid));
            assert!(matches!(ran, Ok(()) | Err(Error::Lost)), "{ran:?}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_failed_pipeline_is_compiled_again_on_request() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let (id, first) = job(kernel(&mut d, layout)?)?;
    // Stands for a driver that has no memory now.
    let _ = first.build.made.set(Err(Failure::Memory(0)));
    same(first.run(), Err(Error::Memory(0)));
    same(d.finish_pipeline(id), Err(Error::Memory(0)));
    let (next, second) = job(kernel(&mut d, layout)?)?;
    assert_ne!(id, next);
    second.run()?;
    // The failed one goes without taking its successor's key with it.
    d.release_pipeline(id);
    assert!(matches!(kernel(&mut d, layout)?, (found, None) if found == next));
    assert_eq!(live(&d)[2], 1);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_request_between_the_result_and_the_end_of_its_job_finds_the_pipeline() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    for render in [false, true] {
        let begin = |d: &mut Device| match render {
            false => kernel(d, layout),
            true => draw(d, layout, 0),
        };
        let (id, first) = job(begin(&mut d)?)?;
        // The worker has the result, and still holds its job.
        first.build.compile_once(&first.gate).map_err(Error::from)?;
        assert!(matches!(begin(&mut d)?, (found, None) if found == id));
        d.finish_pipeline(id)?;
        drop(first);
        d.finish_pipeline(id)?;
    }
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn an_equal_job_leaves_its_thread_while_another_compiles() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let (id, first) = job(kernel(&mut d, layout)?)?;
    let (_, second) = job(kernel(&mut d, layout)?)?;
    let build = second.build();
    assert!(build.result().is_none());
    // Another thread is in the driver with the first.
    assert!(first.build.claim());
    assert!(second.run_unless_shared().is_none());
    assert!(build.result().is_none());
    let waiting = {
        let build = build.clone();
        thread::spawn(move || build.wait())
    };
    first.run()?;
    waiting.join().unwrap_or(Err(Error::Invalid))?;
    assert!(matches!(build.result(), Some(Ok(()))));
    d.finish_pipeline(id)?;
    assert_eq!(d.pipeline_builds(), 1);
    Ok(())
}

#[test]
#[ignore = "Vulkan hardware"]
fn a_compilation_that_panics_leaves_nobody_waiting() -> T {
    let mut d = device()?;
    let [_, layout] = layout(&mut d)?;
    let (_, first) = job(kernel(&mut d, layout)?)?;
    let build = first.build();
    let ran = thread::spawn(move || {
        FAILURE.set(Some(Fault::Panic));
        first.run_unless_shared()
    });
    assert!(ran.join().is_err());
    assert!(matches!(build.wait(), Err(Error::Driver(_))));
    Ok(())
}
