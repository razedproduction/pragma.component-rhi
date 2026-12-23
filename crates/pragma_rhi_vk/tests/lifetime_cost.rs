//! What live objects cost (DECISIONS.md #72, #76): memory, creation, lookup in a stream and
//! release, with more and more of them alive. Nothing is asserted about the numbers.
//!
//! ```text
//! cargo test --release -p pragma_rhi_vk --test lifetime_cost -- --ignored --nocapture
//! ```
//!
//! `rss` is the growth of the process's resident memory per object, where `/proc` tells it. A
//! driver of a GPU may keep descriptor pools in memory of the device, which it leaves out. On
//! Windows it is NaN, because asking needs `unsafe`: watch the process from outside.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_precision_loss
)]
use pragma_rhi_vk::{
    BufferKind, BufferUse, ColorTargetSpec, Command, DepthStateSpec, Device, Error, GroupEntry,
    LayoutBinding, Loader, MAX_GROUPS, MAX_OBJECTS, RenderPipelineSpec, Stages, TexelFormat,
    TrustedModule,
};
use std::time::Instant;

type T = Result<(), Error>;

fn device() -> Result<Device, Error> {
    let adapter = Loader::load()?
        .try_adapters()?
        .into_iter()
        .next()
        .ok_or(Error::Unavailable)?;
    eprintln!("adapter {}", adapter.name());
    adapter.open()
}

/// Resident bytes of the process.
fn resident() -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kib: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024.0)
}

/// Nanoseconds each of `n` calls takes.
fn each(n: usize, f: impl FnOnce() -> T) -> Result<f64, Error> {
    let start = Instant::now();
    f()?;
    Ok(start.elapsed().as_nanos() as f64 / n as f64)
}

/// A fixed order that jumps through the ids, so that lookups miss the caches as far as they do.
fn scattered(ids: &[u64], n: usize) -> impl Iterator<Item = u64> + '_ {
    (0..n).map(|i| ids[i.wrapping_mul(2_654_435_761) % ids.len()])
}

#[test]
#[ignore = "measurement"]
fn groups() -> T {
    const BATCH: usize = 1000;
    let mut d = device()?;
    let storage = d.allocate_buffer(64, BufferUse::new(true, false, false))?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let compute = Stages::new(true, false, false);
    let set = d.create_set_layout(&[
        LayoutBinding::new(0, BufferKind::Storage, false, compute),
        LayoutBinding::new(1, BufferKind::Uniform, false, compute),
    ])?;
    let layout = d.create_pipeline_layout(&[set])?;
    let module = TrustedModule::named("particle").ok_or(Error::Invalid)?;
    let pipeline = d.create_compute_pipeline(layout, module)?;
    let entries = [
        GroupEntry::new(0, storage, 0, 64),
        GroupEntry::new(1, params, 0, 16),
    ];
    let mut live: Vec<u64> = Vec::with_capacity(MAX_GROUPS);
    let mut index = 0;
    let first = resident();
    let mut target = 1024;
    while target <= MAX_GROUPS {
        let made = target - live.len();
        let create = each(made, || {
            for _ in 0..made {
                live.push(d.create_bind_group(set, &entries)?);
            }
            Ok(())
        })?;
        let rss = first
            .zip(resident())
            .map_or(f64::NAN, |(a, b)| (b - a) / target as f64);
        // One dispatch, and groups that are only bound: validation, recording, bookkeeping.
        let mut submit = f64::INFINITY;
        for _ in 0..20 {
            d.record(Command::Pipeline(pipeline))?;
            for id in scattered(&live, BATCH) {
                d.record_group(0, id, &[])?;
            }
            d.record(Command::Dispatch([1, 1, 1]))?;
            index += 1;
            submit = submit.min(each(BATCH, || d.submit_recorded(index))?);
        }
        d.poll(Some(index))?;
        let idle_poll = (0..20)
            .map(|_| each(1, || d.poll(None).map(|_| ())))
            .try_fold(f64::INFINITY, |least, ns| ns.map(|ns| ns.min(least)))?;
        // Released while the submission may run, then the poll that frees them.
        let last = live.split_off(target - 512);
        d.record(Command::Pipeline(pipeline))?;
        for id in &last {
            d.record_group(0, *id, &[])?;
        }
        d.record(Command::Dispatch([1, 1, 1]))?;
        index += 1;
        d.submit_recorded(index)?;
        let release = each(last.len(), || {
            last.iter().for_each(|id| d.release_group(*id));
            Ok(())
        })?;
        let retire = each(last.len(), || d.poll(Some(index)).map(|_| ()))?;
        eprintln!(
            "groups live={target} rss={rss:.0}B create={create:.0}ns bind={submit:.0}ns \
             release={release:.0}ns retire={retire:.0}ns poll={idle_poll:.0}ns"
        );
        target *= 2;
    }
    Ok(())
}

/// The other end from `groups`: every layout has one group, so none shares a pool.
#[test]
#[ignore = "measurement"]
fn layouts_with_one_group() -> T {
    let mut d = device()?;
    let storage = d.allocate_buffer(64, BufferUse::new(true, false, false))?;
    let params = d.allocate_buffer(256, BufferUse::new(false, true, false))?;
    let mut entries = vec![GroupEntry::new(0, storage, 0, 64)];
    entries.extend((1..6).map(|binding| GroupEntry::new(binding, params, 0, 16)));
    // One storage and five uniform buffers whose stages spell the number in base 7.
    let bindings = |n: usize| -> Vec<LayoutBinding> {
        let kind = |b| {
            if b == 0 {
                BufferKind::Storage
            } else {
                BufferKind::Uniform
            }
        };
        (0..6u32)
            .map(|b| {
                let bits = if b == 0 {
                    1
                } else {
                    n / 7usize.pow(b - 1) % 7 + 1
                };
                let stages = Stages::new(bits & 1 != 0, bits & 2 != 0, bits & 4 != 0);
                LayoutBinding::new(b, kind(b), false, stages)
            })
            .collect()
    };
    let mut target = 1024;
    let mut sets = Vec::with_capacity(MAX_OBJECTS);
    let mut groups = Vec::with_capacity(MAX_OBJECTS);
    let (mut layout_bytes, mut group_bytes) = (0.0, 0.0);
    let grown = |from: Option<f64>| from.zip(resident()).map_or(f64::NAN, |(a, b)| b - a);
    while target <= MAX_OBJECTS {
        let made = target - sets.len();
        let before = resident();
        let layout = each(made, || {
            for n in sets.len()..target {
                sets.push(d.create_set_layout(&bindings(n))?);
            }
            Ok(())
        })?;
        layout_bytes += grown(before);
        let before = resident();
        let create = each(made, || {
            for set in &sets[groups.len()..] {
                groups.push(d.create_bind_group(*set, &entries)?);
            }
            Ok(())
        })?;
        group_bytes += grown(before);
        // A group replaced by the next one of its layout, as when a material changes.
        let replace = each(1000, || {
            for (set, group) in sets.iter().zip(&mut groups).take(1000) {
                let next = d.create_bind_group(*set, &entries)?;
                d.release_group(std::mem::replace(group, next));
            }
            Ok(())
        })?;
        eprintln!(
            "layouts live={target} layout_rss={:.0}B group_rss={:.0}B layout={layout:.0}ns \
             group={create:.0}ns replace={replace:.0}ns",
            layout_bytes / target as f64,
            group_bytes / target as f64,
        );
        target *= 2;
    }
    let release = each(groups.len(), || {
        groups.iter().for_each(|group| d.release_group(*group));
        Ok(())
    })?;
    eprintln!("layouts release={release:.0}ns");
    Ok(())
}

#[test]
#[ignore = "measurement"]
fn render_pipelines() -> T {
    let mut d = device()?;
    let vertex = Stages::new(false, true, false);
    let set = d.create_set_layout(&[LayoutBinding::new(0, BufferKind::Storage, false, vertex)])?;
    let layout = d.create_pipeline_layout(&[set])?;
    let module = |name| TrustedModule::named(name).ok_or(Error::Invalid);
    let targets = [Some(ColorTargetSpec::new(TexelFormat::Rgba8Unorm))];
    let mut spec = RenderPipelineSpec::new(layout, module("particleVS")?);
    spec.fragment = Some(module("particlePS")?.into());
    spec.targets = &targets;
    let mut make = |d: &mut Device, n: usize| {
        let mut depth = DepthStateSpec::new(TexelFormat::Depth32Float);
        depth.bias_constant = i32::try_from(n).map_err(|_| Error::Invalid)?;
        spec.depth = Some(depth);
        d.create_render_pipeline(&spec)
    };
    let mut live = Vec::with_capacity(MAX_OBJECTS);
    let first = resident();
    let mut target = 256;
    while target <= MAX_OBJECTS {
        let made = target - live.len();
        let create = each(made, || {
            for n in live.len()..target {
                live.push(make(&mut d, n)?);
            }
            Ok(())
        })?;
        let rss = first
            .zip(resident())
            .map_or(f64::NAN, |(a, b)| (b - a) / target as f64);
        let equal = each(1000, || {
            (0..1000).try_for_each(|n| make(&mut d, n * 31 % target).map(|_| ()))
        })?;
        eprintln!("pipelines live={target} rss={rss:.0}B create={create:.0}ns equal={equal:.0}ns");
        target *= 2;
    }
    Ok(())
}
