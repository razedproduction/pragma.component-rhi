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
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(16385).read_to_end(&mut bytes)?;
    if bytes.len() > 16384 {
        return Err(io::Error::other("oversize shader artifact"));
    }
    Ok(bytes)
}
fn decode(bytes: &[u8], key: &[u8]) -> io::Result<IntegerKernel> {
    let invalid = || io::Error::other("unreviewed Slang output or reflection");
    let payload = bytes.strip_prefix(key).ok_or_else(invalid)?;
    let (size, rest) = payload.split_at_checked(4).ok_or_else(invalid)?;
    let n = u32::from_le_bytes(size.try_into().map_err(|_| invalid())?);
    let (code, json) = rest.split_at_checked(n as usize).ok_or_else(invalid)?;
    IntegerKernel::check(code, std::str::from_utf8(json).map_err(|_| invalid())?, 0)
        .map_err(|_| invalid())
}
struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
/// Load the packaged integer variant on a blocking worker. Returns the
/// checked token and compiler invocation count. Trust the installation
/// directory as executable code. A cache miss requires the bundled tool.
pub fn load_integer(install: &Path, cache: &Path) -> io::Result<(IntegerKernel, u32)> {
    let _guard = STARTUP
        .lock()
        .map_err(|_| io::Error::other("startup interrupted"))?;
    let key = format!(
        "v1 {MANIFEST:?} {} x86_64 {FLAGS:?} {SOURCES:?}\0",
        std::env::consts::OS
    );
    let entry = cache.join("integer-v1.bin");
    if let Ok(k) = bounded(&entry).and_then(|b| decode(&b, key.as_bytes())) {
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
    let dir = &scratch.0;
    for (name, src) in SOURCES {
        fs::write(dir.join(name), src)?;
    }
    let mut child = Command::new(compiler)
        .current_dir(dir)
        .args(FLAGS.split_ascii_whitespace())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(fs::File::create(dir.join("log"))?)
        .spawn()?;
    let start = Instant::now();
    loop {
        let status = child.try_wait();
        if start.elapsed() > Duration::from_secs(30)
            || status.is_err()
            || ["log", "integer.json", "integer.spv", "deps"]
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
        .strip_prefix("integer.spv:")
        .ok_or_else(|| io::Error::other("missing target"))?
        .trim()
        .to_owned();
    for (name, _) in SOURCES {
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
    let spv = bounded(&dir.join("integer.spv"))?;
    bytes.extend_from_slice(&(spv.len() as u32).to_le_bytes());
    bytes.extend(spv);
    bytes.extend(bounded(&dir.join("integer.json"))?);

    let kernel = decode(&bytes, key.as_bytes())?;
    let _ = fs::create_dir_all(cache);
    let tmp = cache.join(format!(".integer-{}", std::process::id()));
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

    #[test]
    fn bounded_cache() {
        let mut entry = b"key".to_vec();
        entry.extend((SPV.len() as u32).to_le_bytes());
        entry.extend(SPV);
        entry.extend(JSON.as_bytes());
        assert!(decode(&entry, b"key").is_ok());
        assert!(decode(&entry, b"new imports").is_err());
        assert!(decode(&u32::MAX.to_le_bytes(), b"").is_err());
        entry.push(0);
        assert!(decode(&entry, b"key").is_err());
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
