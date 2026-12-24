use crate::IntegerKernel;
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

const FLAGS: &str = include_str!("../shaders/integer.args");
const MANIFEST: &str = include_str!("../shaders/integer.manifest");
const SOURCES: [(&str, &str); 2] = [
    ("integer.slang", include_str!("../shaders/integer.slang")),
    (
        "arithmetic.slang",
        include_str!("../shaders/arithmetic.slang"),
    ),
];
static STARTUP: Mutex<()> = Mutex::new(());

fn bounded(path: &Path) -> io::Result<Vec<u8>> {
    read_limit(path, 16384)
}

fn read_limit(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(limit.saturating_add(1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::other("oversize shader artifact"));
    }
    Ok(bytes)
}
fn decode<T>(
    bytes: &[u8],
    key: &[u8],
    check: impl Fn(&[u8], &str) -> Result<T, crate::Error>,
) -> io::Result<T> {
    let invalid = || io::Error::other("unreviewed Slang output or reflection");
    let payload = bytes.strip_prefix(key).ok_or_else(invalid)?;
    let (size, rest) = payload.split_at_checked(4).ok_or_else(invalid)?;
    let n = u32::from_le_bytes(size.try_into().map_err(|_| invalid())?);
    let (code, json) = rest.split_at_checked(n as usize).ok_or_else(invalid)?;
    check(code, std::str::from_utf8(json).map_err(|_| invalid())?).map_err(|_| invalid())
}
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
/// The directory without links and 8.3 names, as the check of the imports sees it: the compiler
/// lists its files under the name of its working directory. Windows takes no `\\?\` there, so a
/// drive path loses it, and a share keeps the name it was given.
fn resolved(dir: &Path) -> io::Result<PathBuf> {
    let full = dir.canonicalize()?;
    Ok(match full.to_str().and_then(|p| p.strip_prefix(r"\\?\")) {
        Some(share) if share.starts_with(r"UNC\") => dir.to_owned(),
        Some(drive) => drive.into(),
        None => full,
    })
}
/// Load the packaged integer variant on a blocking worker. Returns the
/// checked token and compiler invocation count. Trust the installation
/// directory as executable code. A cache miss requires the bundled tool.
pub fn load_integer(install: &Path, cache: &Path) -> io::Result<(IntegerKernel, u32)> {
    let key = format!(
        "v1 {MANIFEST:?} {} x86_64 {FLAGS:?} {SOURCES:?}\0",
        std::env::consts::OS
    );
    load(
        install,
        cache,
        Variant {
            stem: "integer",
            flags: FLAGS,
            sources: &SOURCES,
            key,
        },
        integer,
    )
}

fn integer(code: &[u8], json: &str) -> Result<IntegerKernel, crate::Error> {
    IntegerKernel::check(code, json, 0)
}

/// Checked scan instructions from a cache hit or packaged compiler.
/// The subgroup requirement travels with the validated words.
#[derive(Debug)]
pub struct ScanKernel {
    subgroup: bool,
    words: Vec<u32>,
}
impl ScanKernel {
    pub(crate) fn subgroup(&self) -> bool {
        self.subgroup
    }
    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    fn check(subgroup: bool, code: &[u8], json: &str) -> Result<Self, crate::Error> {
        let reference: &[u8] = if subgroup {
            include_bytes!("../shaders/scan1.spv")
        } else {
            include_bytes!("../shaders/scan0.spv")
        };
        if code != reference
            || json.replace("\r\n", "\n")
                != include_str!("../shaders/scan.json").replace("\r\n", "\n")
        {
            return Err(crate::Error::Invalid);
        }
        Ok(Self {
            subgroup,
            words: code
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect(),
        })
    }
}
/// Load only the requested scan variant. Run on a blocking worker with
/// the trusted packaged compiler installation and a per-user cache.
pub fn load_scan(install: &Path, cache: &Path, subgroup: bool) -> io::Result<(ScanKernel, u32)> {
    let (stem, flags) = if subgroup {
        ("scan1", include_str!("../shaders/scan1.args"))
    } else {
        ("scan0", include_str!("../shaders/scan0.args"))
    };
    let sources = [("scan.slang", include_str!("../shaders/scan.slang"))];
    let key = format!(
        "v1 2026.24.2 compute {} x86_64 {flags:?} {sources:?}\0",
        std::env::consts::OS
    );
    load(
        install,
        cache,
        Variant {
            stem,
            flags,
            sources: &sources,
            key,
        },
        |code, json| ScanKernel::check(subgroup, code, json),
    )
}

struct Variant<'a> {
    stem: &'a str,
    flags: &'a str,
    sources: &'a [(&'a str, &'a str)],
    key: String,
}
fn load<T>(
    install: &Path,
    cache: &Path,
    variant: Variant<'_>,
    check: impl Fn(&[u8], &str) -> Result<T, crate::Error>,
) -> io::Result<(T, u32)> {
    let _guard = STARTUP
        .lock()
        .map_err(|_| io::Error::other("startup interrupted"))?;
    let Variant {
        stem,
        flags,
        sources,
        key,
    } = variant;
    let spv_name = format!("{stem}.spv");
    let json_name = format!("{stem}.json");
    let entry = cache.join(format!("{stem}-v1.bin"));
    // The cache envelope holds two separately bounded compiler outputs and a trusted key.
    let limit = key.len().saturating_add(32772);
    if let Ok(k) = read_limit(&entry, limit).and_then(|b| decode(&b, key.as_bytes(), &check)) {
        return Ok((k, 0));
    }
    let compiler = install
        .join(if cfg!(windows) {
            "bin/slangc.exe"
        } else {
            "bin/slangc"
        })
        .canonicalize()?;
    let dir = std::env::temp_dir().join(format!(
        "pragma-slang-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    let scratch = Scratch(dir);
    let dir = &resolved(&scratch.0)?;
    for (name, src) in sources {
        fs::write(dir.join(name), src)?;
    }
    let mut child = Command::new(compiler)
        .current_dir(dir)
        .args(flags.split_ascii_whitespace())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(fs::File::create(dir.join("log"))?)
        .spawn()?;
    let start = Instant::now();
    loop {
        let status = child.try_wait();
        if start.elapsed() > Duration::from_secs(30)
            || status.is_err()
            || ["log", &json_name, &spv_name, "deps"]
                .iter()
                .any(|file| fs::metadata(dir.join(file)).is_ok_and(|m| m.len() > 16384))
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io::Error::other("compiler failed or exceeded budget"));
        }
        if let Some(exit) = status? {
            if !exit.success() {
                return Err(io::Error::other(
                    String::from_utf8_lossy(&bounded(&dir.join("log"))?).into_owned(),
                ));
            }
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let deps = String::from_utf8(bounded(&dir.join("deps"))?).map_err(io::Error::other)?;
    let paths = deps
        .replace("\\:", ":")
        .replace("\\\\", "\\")
        .replace("\\ ", " ");
    let mut remaining = paths
        .trim()
        .strip_prefix(&format!("{spv_name}:"))
        .ok_or_else(|| io::Error::other("missing target"))?
        .trim()
        .to_owned();
    for (name, _) in sources {
        let expected = dir.join(name).canonicalize()?;
        let path = expected.to_string_lossy();
        let path = path.strip_prefix(r"\\?\").unwrap_or(&path);
        if !remaining.contains(path) {
            return Err(io::Error::other(format!("missing import {name}: {deps}")));
        }
        remaining = remaining.replacen(path, "", 1);
    }
    if !remaining.trim().is_empty() {
        return Err(io::Error::other("unexpected import"));
    }
    let mut bytes = key.as_bytes().to_vec();
    let spv = bounded(&dir.join(spv_name))?;
    bytes.extend_from_slice(&(spv.len() as u32).to_le_bytes());
    bytes.extend(spv);
    bytes.extend(bounded(&dir.join(json_name))?);

    let kernel = decode(&bytes, key.as_bytes(), check)?;
    let _ = fs::create_dir_all(cache);
    let tmp = cache.join(format!(".{stem}-{}", std::process::id()));
    if let Ok(mut file) = fs::File::create_new(&tmp) {
        use std::io::Write;
        let written = file.write_all(&bytes).is_ok();
        drop(file);
        if written {
            let _ = fs::rename(&tmp, entry);
        }
        let _ = fs::remove_file(tmp);
    }
    Ok((kernel, 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    const SPV: &[u8] = include_bytes!("../shaders/integer.spv");
    const JSON: &str = include_str!("../shaders/integer.json");

    /// Runs the compiler on `sources`, the first of which is the module.
    fn compile(sources: &[(&str, &str)]) -> Result<(), String> {
        let cache = std::env::temp_dir().join(format!("pragma-no-cache-{}", std::process::id()));
        let _cache = Scratch(cache.clone());
        let variant = Variant {
            stem: "main",
            flags: "main.slang -entry main -target spirv -o main.spv -reflection-json main.json -depfile deps",
            sources,
            key: "test".into(),
        };
        let install = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/slang");
        let result = load(&install, &cache, variant, |_, _| Ok(()));
        result.map(|_| ()).map_err(|e| e.to_string())
    }

    #[test]
    #[ignore = "requires the packaged Slang compiler"]
    fn imports_are_exactly_the_sources() -> io::Result<()> {
        const KERNEL: &str = "[shader(\"compute\")] [numthreads(1, 1, 1)] void main() {}";
        let temp = std::env::temp_dir();
        println!("imports in {}", temp.display());
        let part = ("part.slang", "");
        let main = format!("#include \"part.slang\"\n{KERNEL}");
        assert_eq!(compile(&[("main.slang", &main), part]), Ok(()));

        let missing = compile(&[("main.slang", KERNEL), part]).unwrap_err();
        assert!(
            missing.starts_with("missing import part.slang"),
            "{missing}"
        );

        let outside = Scratch(temp.join(format!("pragma-foreign-{}", std::process::id())));
        fs::create_dir(&outside.0)?;
        let foreign = outside.0.join("foreign.slang");
        fs::write(&foreign, "")?;
        let foreign = foreign.to_string_lossy().replace('\\', "/");
        let main = format!("#include \"{foreign}\"\n{main}");
        let foreign = compile(&[("main.slang", &main), part]).unwrap_err();
        assert_eq!(foreign, "unexpected import");
        Ok(())
    }

    /// The same with an 8.3 name in `TEMP`, as Windows sets it for some users.
    #[cfg(windows)]
    #[test]
    #[ignore = "requires the packaged Slang compiler"]
    fn imports_with_a_short_temp() -> io::Result<()> {
        use std::os::windows::process::CommandExt;
        let name = format!("pragma slang long name {}", std::process::id());
        let long = Scratch(std::env::temp_dir().join(&name));
        fs::create_dir(&long.0)?;
        let command = format!("/d /c for %I in (\"{}\") do @echo %~sI", long.0.display());
        let out = Command::new("cmd").raw_arg(command).output()?;
        let short = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        if short.file_name() == long.0.file_name() || !short.is_dir() {
            println!("skipped: {} has no 8.3 name", long.0.display());
            return Ok(());
        }
        let out = Command::new(std::env::current_exe()?)
            .args(["--exact", "slang::tests::imports_are_exactly_the_sources"])
            .args(["--ignored", "--nocapture"])
            .env("TEMP", &short)
            .env("TMP", &short)
            .output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        println!("{text}{}", String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success());
        assert!(text.contains(&format!("imports in {}", short.display())));
        Ok(())
    }

    #[test]
    fn scan_admission() {
        let json = include_str!("../shaders/scan.json");
        for (wave, code) in [
            (false, include_bytes!("../shaders/scan0.spv").as_slice()),
            (true, include_bytes!("../shaders/scan1.spv").as_slice()),
        ] {
            assert!(ScanKernel::check(wave, code, json).is_ok());
            assert!(ScanKernel::check(!wave, code, json).is_err());
            assert!(ScanKernel::check(wave, code, &json.replace("uint32", "float32")).is_err());
            let mut changed = code.to_vec();
            if let Some(byte) = changed.last_mut() {
                *byte ^= 1;
            }
            assert!(ScanKernel::check(wave, &changed, json).is_err());
        }
    }

    #[test]
    fn bounded_cache() {
        let mut entry = b"key".to_vec();
        entry.extend((SPV.len() as u32).to_le_bytes());
        entry.extend(SPV);
        entry.extend(JSON.as_bytes());
        assert!(decode(&entry, b"key", integer).is_ok());
        assert!(decode(&entry, b"new imports", integer).is_err());
        assert!(decode(&u32::MAX.to_le_bytes(), b"", integer).is_err());
        entry.push(0);
        assert!(decode(&entry, b"key", integer).is_err());
    }

    #[test]
    fn rejects() {
        assert!(IntegerKernel::check(&[], JSON, 0).is_err());
        assert!(IntegerKernel::check(SPV, &JSON.replace("uint32", "float32"), 0).is_err());
        assert!(IntegerKernel::check(SPV, JSON, 1).is_err());
        for i in 0..SPV.len() {
            let mut bad = SPV.to_vec();
            if let Some(byte) = bad.get_mut(i) {
                *byte ^= 1;
            }
            assert!(IntegerKernel::check(&bad, JSON, 0).is_err());
        }
    }
}

/// Five checked entry points for the seven headless reference scenes.
#[derive(Debug)]
pub struct GoldenShaders(pub(crate) [Vec<u32>; 5]);

/// Compile missing variants once at startup. Returns the actual number of compiler launches.
/// ```no_run
/// # fn start() -> std::io::Result<()> {
/// let (shaders, launches) = pragma_rhi_vk::load_golden("target/slang".as_ref(), "target/golden-cache".as_ref())?;
/// # Ok(()) }
/// ```
pub fn load_golden(install: &Path, cache: &Path) -> io::Result<(GoldenShaders, u32)> {
    let mut launches = 0u32;
    macro_rules! stage {
        ($stem:literal,$file:literal) => {{
            let flags = include_str!(concat!("../shaders/", $stem, ".args"));
            let sources = [($file, include_str!(concat!("../shaders/", $file)))];
            let key = format!(
                "v1 2026.24.2 golden {} x86_64 {flags:?} {sources:?}\0",
                std::env::consts::OS
            );
            let (words, n) = load(
                install,
                cache,
                Variant {
                    stem: $stem,
                    flags,
                    sources: &sources,
                    key,
                },
                |code, json| {
                    if code != include_bytes!(concat!("../shaders/", $stem, ".spv"))
                        || json.replace("\r\n", "\n")
                            != include_str!(concat!("../shaders/", $stem, ".json"))
                                .replace("\r\n", "\n")
                    {
                        return Err(crate::Error::Invalid);
                    }
                    Ok(code
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .copied()
                        .map(u32::from_le_bytes)
                        .collect())
                },
            )?;
            launches = launches.saturating_add(n);
            words
        }};
    }
    let modules = GoldenShaders([
        stage!("colorVS", "color.slang"),
        stage!("colorPS", "color.slang"),
        stage!("quadVS", "quad.slang"),
        stage!("quadPS", "quad.slang"),
        stage!("gradient", "gradient.slang"),
    ]);
    Ok((modules, launches))
}
