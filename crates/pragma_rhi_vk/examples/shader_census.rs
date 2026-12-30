//! What admission does to shaders: for each SPIR-V file named, its instructions as they came and
//! as the driver gets them. `--dump DIR` also writes the emitted modules.
//!
//! `cargo run -p pragma_rhi_vk --example shader_census -- [--guard clamp|device|zero] [--clamp-buffers] FILES`
#![allow(
    clippy::arithmetic_side_effects,
    clippy::print_stderr,
    clippy::print_stdout,
    missing_docs
)]

use std::{collections::HashMap, error::Error, path::PathBuf};

use pragma_rhi_vk::{AdmittedModule, BufferGuard, Guards, ImageLoadGuard};

/// What the table counts, all over the whole module.
#[derive(Default, Clone, Copy)]
struct Count {
    /// Instructions inside functions.
    body: usize,
    loads: usize,
    /// Loads whose result is a structure, an array or a matrix.
    wide_loads: usize,
    branches: usize,
    loops: usize,
    /// Loops with a counter that ends them, seen by the two variables it has.
    counted: usize,
    /// `UMin`, `SMin`, `UMax`, `SMax` and the clamps of integers.
    clamps: usize,
    array_length: usize,
    /// Variables of function memory, and those that hold an array.
    locals: usize,
    arrays: usize,
    /// Accesses into function memory with an index that is not a constant.
    dynamic: usize,
    size_queries: usize,
    calls: usize,
}

const HEAD: &str = "body load wide branch loop count iclamp len local array dyn size call";

impl Count {
    fn row(&self) -> [usize; 13] {
        [
            self.body,
            self.loads,
            self.wide_loads,
            self.branches,
            self.loops,
            self.counted,
            self.clamps,
            self.array_length,
            self.locals,
            self.arrays,
            self.dynamic,
            self.size_queries,
            self.calls,
        ]
    }
}

fn count(words: &[u32]) -> Count {
    let mut c = Count::default();
    let mut types: HashMap<u32, (u32, Vec<u32>)> = HashMap::new();
    let mut constants = HashMap::new();
    let mut locals = HashMap::new();
    let mut inside = false;
    let mut halves = 0;
    let mut rest = words.get(5..).unwrap_or(&[]);
    while let Some(first) = rest.first() {
        let length = (first >> 16).max(1) as usize;
        let Some((whole, tail)) = rest.split_at_checked(length) else {
            break;
        };
        rest = tail;
        let a = whole.get(1..).unwrap_or(&[]);
        let at = |i: usize| a.get(i).copied().unwrap_or(0);
        let op = first & 0xffff;
        match op {
            19..=33 => {
                types.insert(at(0), (op, a.to_vec()));
            }
            41..=52 => {
                constants.insert(at(1), at(2));
            }
            54 => inside = true,
            56 => inside = false,
            _ => {}
        }
        if !inside {
            continue;
        }
        c.body += 1;
        let is_array = |pointer: u32| {
            let mut ty = types.get(&pointer).and_then(|(_, a)| a.get(2)).copied();
            while let Some(id) = ty {
                match types.get(&id) {
                    Some((28 | 29, _)) => return true,
                    Some((30, a)) => {
                        return a
                            .iter()
                            .skip(1)
                            .any(|m| matches!(types.get(m), Some((28, _))));
                    }
                    _ => ty = None,
                }
            }
            false
        };
        match op {
            59 => {
                c.locals += 1;
                let array = is_array(at(0));
                c.arrays += usize::from(array);
                locals.insert(at(1), ());
                // Nothing else that this crate writes starts at the largest integer.
                let largest = constants.get(&at(3)) == Some(&u32::MAX);
                halves += usize::from(largest);
                c.counted = halves / 2;
            }
            61 => {
                c.loads += 1;
                let wide = matches!(types.get(&at(0)), Some((24 | 28 | 30, _)));
                c.wide_loads += usize::from(wide);
            }
            65 | 66 => {
                let dynamic = a.iter().skip(3).any(|i| !constants.contains_key(i));
                c.dynamic += usize::from(dynamic && locals.contains_key(&at(2)));
            }
            12 => c.clamps += usize::from(matches!(at(3), 38 | 39 | 41 | 42 | 44 | 45)),
            57 => c.calls += 1,
            68 => c.array_length += 1,
            103 | 104 => c.size_queries += 1,
            246 => c.loops += 1,
            250 | 251 => c.branches += 1,
            _ => {}
        }
    }
    c
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut guard = ImageLoadGuard::Device;
    let mut buffers = BufferGuard::Device;
    let mut dump = None;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--guard" => {
                guard = match args.next().as_deref() {
                    Some("clamp") => ImageLoadGuard::Clamp,
                    Some("zero") => ImageLoadGuard::Zero,
                    _ => ImageLoadGuard::Device,
                }
            }
            "--clamp-buffers" => buffers = BufferGuard::Clamp,
            "--dump" => dump = args.next().map(PathBuf::from),
            _ => files.push(PathBuf::from(arg)),
        }
    }
    let print = |name: &str, c: Count| {
        let cells: Vec<String> = c.row().iter().map(|n| format!("{n:>6}")).collect();
        println!("{name:<52}{}", cells.join(" "));
    };
    let cells: Vec<String> = HEAD.split(' ').map(|n| format!("{n:>6}")).collect();
    println!("{:<52}{}", "", cells.join(" "));
    for file in files {
        let bytes = std::fs::read(&file)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        let words: Vec<u32> = chunks.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let name = file.file_stem().unwrap_or_default().to_string_lossy();
        let options = naga::front::spv::Options {
            adjust_coordinate_space: false,
            strict_capabilities: true,
            block_ctx_dump_prefix: None,
        };
        print(&format!("{name}: as it came"), count(&words));
        let module = match naga::front::spv::Frontend::new(words.into_iter(), &options).parse() {
            Ok(module) => module,
            Err(e) => {
                eprintln!("{name}: {e}");
                continue;
            }
        };
        let admitted = AdmittedModule::with_guards(&module, Guards::new(guard, buffers))?;
        for (entry, words) in module.entry_points.iter().zip(admitted.modules()) {
            print(&format!("  {} emitted", entry.name), count(words));
            if let Some(dir) = &dump {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{name}.{}.spv", entry.name)), bytes)?;
            }
        }
    }
    Ok(())
}
