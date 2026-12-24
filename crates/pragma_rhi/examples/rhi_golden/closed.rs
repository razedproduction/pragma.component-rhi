//! The same scenes drawn by the closed profile of `pragma_rhi_vk`, compared byte for byte.
use super::*;
use pragma_rhi_vk::{Loader, graphics::Scene, load_golden};

pub(super) fn compare(
    drawn_on: &Adapter,
    root: &Path,
    results: &[(&str, u64, Output)],
) -> Res<bool> {
    let info = drawn_on.info();
    let name = &info.name;
    let adapter = Loader::load()?
        .try_adapters()?
        .into_iter()
        .find(|a| {
            let (v, d, _) = a.identity();
            a.name() == *name && (v, d) == (info.vendor, info.device)
        })
        .ok_or("the closed profile does not see this adapter")?;
    let cache = root.join("golden-cache");
    let (shaders, n) = load_golden(root, &cache)?;
    let (_, warm) = load_golden(root, &cache)?;
    println!("Closed profile on {name}: compiler launches {n}, warm {warm}");
    if warm != 0 {
        return Err("warm cache missed".into());
    }
    let mut ok = true;
    for (label, _, drawn) in results {
        let (scene, vertices) = match *label {
            "triangles" => (Scene::Triangles, colored(triangles_data())),
            "blend" => (Scene::Blend, colored(blend_data())),
            "depth_cull" => (Scene::Depth, depth_cull_bytes()),
            "msaa_resolve" => (Scene::Resolve, colored(msaa_resolve_data())),
            "textured" => (Scene::Quad, textured_bytes()),
            "srgb" => (Scene::Srgb, colored(srgb_data())),
            "compute" => (Scene::Compute, vec![]),
            _ => return Err("unknown scene".into()),
        };
        let prepare = || adapter.prepare_golden(&shaders, scene, &vertices);
        let first = prepare()?.render()?;
        let mut resident = prepare()?;
        let fresh = resident.render()?;
        resident.submit(42, 3)?;
        if resident.submit(43, 4).is_ok() {
            return Err("reused an outstanding slot".into());
        }
        let start = std::time::Instant::now();
        let replay = loop {
            if let Some(result) = resident.poll()? {
                break result;
            }
            if start.elapsed().as_secs() > 10 {
                return Err("timed out polling scene".into());
            }
            std::thread::yield_now();
        };
        if (replay.frame, replay.pass) != (42, 3) || resident.poll().is_ok() {
            return Err("incorrect pass retirement".into());
        }
        // Dropping outstanding work must drain before destroying its dependencies.
        resident.submit(43, 4)?;
        drop(resident);
        if first.bytes != fresh.bytes || fresh.bytes != replay.bytes {
            return Err(format!("{label} unstable").into());
        }
        let diff = first
            .bytes
            .iter()
            .zip(&drawn.bytes)
            .filter(|(a, b)| a != b)
            .count();
        ok &= first.bytes == drawn.bytes;
        println!(
            "Closed {label} {:016x} differs_from_facade={diff} submit={:?} gpu_ns={:?} allocated={}",
            hash(&first.bytes),
            replay.submit,
            replay.gpu_ns,
            replay.allocated
        );
    }
    Ok(ok)
}
