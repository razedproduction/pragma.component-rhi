//! Mutated modules through the whole native admission: the screen, naga and the leaf.
//!
//! The leaf's safety rests on what it writes, so the emitted SPIR-V of every mutant that is
//! admitted must satisfy `spirv-val`. `every_admitted_mutant_is_valid_spirv` needs its path:
//!
//! ```text
//! PRAGMA_SPIRV_VAL=path/to/spirv-val PRAGMA_MUTANTS=20000 PRAGMA_SEED=1 \
//!   cargo test --release -p pragma_rhi --all-features --lib mutants -- --ignored --nocapture
//! ```
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use pragma_rhi_vk::{BufferGuard, Guards, ImageLoadGuard};

use super::{NativeShader, native_shader};
use crate::RhiError;
use crate::shader::{ShaderSource, parse};

const GUARDS: [Guards; 3] = [
    Guards::new(ImageLoadGuard::Device, BufferGuard::Device),
    Guards::new(ImageLoadGuard::Clamp, BufferGuard::Clamp),
    Guards::new(ImageLoadGuard::Zero, BufferGuard::Device),
];

const SEEDS: [&[u8]; 28] = [
    include_bytes!("../../tests/shaders/forward.spv"),
    include_bytes!("../../tests/shaders/outline.spv"),
    include_bytes!("../../tests/shaders/mask.spv"),
    include_bytes!("../../tests/shaders/edge.spv"),
    include_bytes!("../../tests/shaders/memory.spv"),
    include_bytes!("../../tests/shaders/kinds/read_depth.spv"),
    include_bytes!("../../tests/shaders/kinds/compare_layers.spv"),
    include_bytes!("../../tests/shaders/kinds/read_cube.spv"),
    include_bytes!("../../tests/shaders/kinds/read_layers.spv"),
    include_bytes!("../../tests/shaders/cubes/gradient.spv"),
    include_bytes!("../../tests/shaders/cubes/compare.spv"),
    include_bytes!("../../tests/shaders/cubes/implicit_pixel.spv"),
    include_bytes!("../../tests/shaders/kinds/outside.spv"),
    include_bytes!("../../tests/shaders/reads/samples.spv"),
    include_bytes!("../../tests/shaders/reads/resolve.spv"),
    include_bytes!("../../tests/shaders/reads/less.spv"),
    include_bytes!("../../tests/shaders/reads/halves.spv"),
    include_bytes!("../../tests/shaders/reads/layers.spv"),
    include_bytes!("../../tests/shaders/shadows/soft.spv"),
    include_bytes!("../../tests/shaders/shadows/ways.spv"),
    include_bytes!("../../tests/shaders/shadows/beside.spv"),
    include_bytes!("../../tests/shaders/refused/draw_parameters.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/reduce.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/particle.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/texsample.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/texstore.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/quadVS.spv"),
    include_bytes!("../../../pragma_rhi_vk/shaders/quadPS.spv"),
];

/// Panics on the mutant threads that come from this repository's code.
static OURS: AtomicUsize = AtomicUsize::new(0);
const THREAD: &str = "mutants";

fn words(bytes: &[u8]) -> Vec<u32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

struct Random(u64);

impl Random {
    /// splitmix64
    fn next(&mut self) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z >> 33) as usize
    }

    fn below(&mut self, n: usize) -> usize {
        self.next() % n
    }
}

/// One to three changes of a seed: a flipped bit, a small or an existing value in place of a
/// word, an instruction left out, repeated or swapped with its neighbour, or a cut.
fn mutant(random: &mut Random) -> Vec<u32> {
    let mut words = words(SEEDS[random.below(SEEDS.len())]);
    for _ in 0..=random.below(3) {
        let mut starts = Vec::new();
        let mut at = 5;
        while let Some(word) = words.get(at) {
            starts.push(at);
            at += ((word >> 16) as usize).max(1);
        }
        starts.push(words.len());
        if starts.len() < 4 {
            break;
        }
        let place = 5 + random.below(words.len() - 5);
        let n = random.below(starts.len() - 3);
        let [first, second, third] = [starts[n], starts[n + 1], starts[n + 2]];
        match random.below(12) {
            0..=2 => words[place] ^= 1 << random.below(32),
            3..=5 => words[place] = random.below(400) as u32,
            6..=8 => words[place] = words[5 + random.below(words.len() - 5)],
            9 => words = [&words[..first], &words[second..]].concat(),
            10 => words[first..third].rotate_left(second - first),
            _ if random.below(8) == 0 => words = words[..place].to_vec(),
            _ => words = [&words[..second], &words[first..]].concat(),
        }
    }
    words
}

/// How the mutants ended.
#[derive(Default)]
struct Counts {
    refused: AtomicUsize,
    contained: AtomicUsize,
    admitted: AtomicUsize,
}

/// The emitted modules of a mutant, if it was admitted.
fn admit(words: &[u32], counts: &Counts, guard: Guards) -> Vec<Vec<u32>> {
    let source = ShaderSource::SpirV(words);
    let result = parse(source, true)
        .and_then(|parsed| native_shader(source, parsed.module.as_deref().ok(), guard));
    let counter = match &result {
        Ok(_) => &counts.admitted,
        Err(RhiError::ShaderRejected {
            rule: "translator-panic",
            ..
        }) => &counts.contained,
        Err(_) => &counts.refused,
    };
    counter.fetch_add(1, Ordering::Relaxed);
    match result {
        Ok(NativeShader::Admitted(module)) => module.modules().map(<[u32]>::to_vec).collect(),
        _ => Vec::new(),
    }
}

/// Runs `count` mutants of `seed` on `threads` threads and gives each new emitted module to
/// `check`. A panic of this repository's own code fails the test; naga's are expected.
fn run(count: usize, seed: u64, threads: usize, check: impl Fn(&[u32], usize) + Sync) -> Counts {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if std::thread::current().name() != Some(THREAD) {
            return previous(info);
        }
        // The contained panics of naga and its dependencies would flood the output. Ours are
        // not expected, and the containment would hide them.
        if info
            .location()
            .is_some_and(|l| l.file().contains("pragma_rhi"))
        {
            OURS.fetch_add(1, Ordering::Relaxed);
            previous(info);
        }
    }));
    let counts = Counts::default();
    let seen = Mutex::new(HashSet::new());
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let (counts, seen, check) = (&counts, &seen, &check);
            std::thread::Builder::new()
                .name(THREAD.into())
                .spawn_scoped(scope, move || {
                    let mut random = Random(seed.wrapping_add((thread as u64) << 32));
                    for _ in 0..count / threads {
                        // One mutant with every guard for texel loads (DECISIONS #79).
                        let mutant = mutant(&mut random);
                        for guard in GUARDS {
                            for module in admit(&mutant, counts, guard) {
                                let new = seen.lock().unwrap().insert(module.clone());
                                if new {
                                    check(&module, thread);
                                }
                            }
                        }
                    }
                })
                .unwrap();
        }
    });
    assert_eq!(OURS.load(Ordering::Relaxed), 0, "a panic of our own");
    counts
}

fn number(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

fn get(counter: &AtomicUsize) -> usize {
    counter.load(Ordering::Relaxed)
}

#[test]
#[cfg_attr(miri, ignore = "slow, and there is no unsafe code here")]
fn mutants_never_panic() {
    let counts = run(3000, 1, 2, |words, _| assert!(words.len() > 5));
    let found = (
        get(&counts.admitted),
        get(&counts.contained),
        get(&counts.refused),
    );
    assert!(found.0 > 100 && found.2 > 1000, "{found:?}");
}

#[test]
#[ignore = "needs PRAGMA_SPIRV_VAL"]
fn every_admitted_mutant_is_valid_spirv() {
    let validator = std::env::var("PRAGMA_SPIRV_VAL").unwrap();
    let (total, seed) = (number("PRAGMA_MUTANTS", 4000), number("PRAGMA_SEED", 1));
    let directory = std::env::temp_dir().join(format!("pragma-mutants-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let checked = AtomicUsize::new(0);
    let invalid = Mutex::new(Vec::new());
    let start = std::time::Instant::now();
    let threads = number("PRAGMA_THREADS", 4);
    let counts = run(total, seed as u64, threads, |words, thread| {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let n = checked.fetch_add(1, Ordering::Relaxed);
        // Each thread reuses its file, so only invalid modules stay behind.
        let path = directory.join(format!("{thread}.spv"));
        std::fs::write(&path, &bytes).unwrap();
        let result = std::process::Command::new(&validator)
            .args(["--target-env", "vulkan1.2"])
            .arg(&path)
            .output()
            .unwrap();
        if !result.status.success() {
            let kept = directory.join(format!("invalid-{n}.spv"));
            std::fs::write(&kept, &bytes).unwrap();
            let text = String::from_utf8_lossy(&result.stderr).into_owned();
            invalid.lock().unwrap().push((kept, text));
        }
    });
    let invalid = invalid.into_inner().unwrap();
    println!(
        "mutants={total} seed={seed} refused={} contained_panics={} admitted={} \
         distinct_modules_checked={} invalid={} seconds={}",
        get(&counts.refused),
        get(&counts.contained),
        get(&counts.admitted),
        get(&checked),
        invalid.len(),
        start.elapsed().as_secs(),
    );
    assert!(get(&checked) > total / 100, "too few mutants were admitted");
    // One module for each kind of message, whose ids and lines differ from case to case.
    let mut kinds = std::collections::BTreeMap::new();
    for (path, text) in invalid {
        let kind: String = text
            .chars()
            .filter(|c| !c.is_ascii_digit())
            .take(120)
            .collect();
        kinds
            .entry(kind)
            .or_insert_with(Vec::new)
            .push((path, text));
    }
    let shown: Vec<_> = kinds.values().map(|of| (of.len(), &of[0])).collect();
    assert!(shown.is_empty(), "{shown:#?}");
}
