//! Persistent Vulkan pipeline cache (DECISIONS.md #50).
//!
//! Provenance. The driver treats `pInitialData` as opaque and trusts that it came from a
//! compatible implementation. This module therefore hands the driver only bytes that
//! (1) this component itself obtained from `vkGetPipelineCacheData` of the same adapter
//! identity (vendor, device, `pipelineCacheUUID`, driver version, API version), (2) were
//! written whole by an atomic replacement into a directory the caller chose for this
//! purpose, and (3) pass a length and checksum check plus the Vulkan header comparison on
//! every load. The checksum detects truncation and accidental damage. It does not resist a
//! principal who can write to the directory; such a principal can already replace the
//! driver search path, which the loader decision (#35) trusts. Callers must therefore point
//! the cache at a per-user location that only the user may write, as for the shader cache.
//! Nothing is loaded without an explicit [`DriverCache`]; without one every device uses an
//! empty in-memory driver cache.
use super::{Adapter, Error, vk};
use std::{
    fs, io,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime},
};

const MAGIC: [u8; 8] = *b"PRGVKPC1";
const SCHEMA: u32 = 1;
const ENVELOPE: usize = 64;
const VK_HEADER: usize = 32;
const PREFIX: &str = "pipeline-cache-";
const STALE_TMP: Duration = Duration::from_secs(600);
const MAX_ISSUES: usize = 16;
static TMP: AtomicU64 = AtomicU64::new(0);

/// Why persisted driver bytes were refused. The entry is deleted, shader entries are untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Reject {
    /// Not a readable regular file.
    #[error("not a readable regular file")]
    NotRegular,
    /// Bigger than the entry limit.
    #[error("entry exceeds the size limit")]
    TooLarge,
    /// Shorter than its envelope or declared length.
    #[error("truncated entry")]
    Length,
    /// Wrong magic or schema.
    #[error("unknown schema")]
    Schema,
    /// Checksum mismatch.
    #[error("integrity check failed")]
    Integrity,
    /// Vulkan header size or version is not the supported one.
    #[error("unsupported pipeline cache header")]
    Header,
    /// Another vendor ID.
    #[error("vendor mismatch")]
    Vendor,
    /// Another device ID.
    #[error("device mismatch")]
    Device,
    /// Another pipelineCacheUUID.
    #[error("pipeline cache UUID mismatch")]
    Uuid,
    /// Another driver or API version.
    #[error("driver version mismatch")]
    Driver,
}

/// A persistence failure. The in-memory driver cache keeps working.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CacheError {
    /// File system failure of this kind.
    #[error("driver cache I/O failed: {0}")]
    Io(io::ErrorKind),
    /// The cache location is a symbolic link, reparse point or not a directory.
    #[error("driver cache location is not a plain directory")]
    NotDirectory,
    /// The data does not belong to this adapter or exceeds the limit.
    #[error("driver cache data refused: {0}")]
    Refused(Reject),
}

/// What happened to persisted data when a device opened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheLoad {
    /// No persistent cache configured; the driver cache starts empty.
    Disabled,
    /// A cache is configured but held no entry for this adapter.
    Missing,
    /// A valid entry of this many bytes was given to the driver.
    Loaded(usize),
    /// An entry failed validation, was deleted and the cache starts empty.
    Rejected(Reject),
    /// The entry could not be read (another process may hold it). It is left in place and
    /// the cache starts empty.
    Unreadable(io::ErrorKind),
}

/// Outcome of reading one entry.
enum Loaded {
    Missing,
    Entry(Vec<u8>),
    Rejected(Reject),
    Transient(io::ErrorKind),
}

/// Limits for [`DriverCache`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct DriverCacheConfig {
    /// Directory owned by the caller for this purpose, created if absent.
    pub dir: PathBuf,
    /// Largest accepted or written driver payload. Default 16 MiB.
    pub max_entry_bytes: usize,
    /// Total size of this cache's files. Older entries are evicted. Default 64 MiB.
    pub max_total_bytes: u64,
}

impl DriverCacheConfig {
    /// Defaults with the given directory.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            max_entry_bytes: 16 << 20,
            max_total_bytes: 64 << 20,
        }
    }
}

/// Everything that must match before bytes reach the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Identity {
    pub vendor: u32,
    pub device: u32,
    pub driver: u32,
    pub api: u32,
    pub uuid: [u8; 16],
}

impl Identity {
    pub(crate) fn of(props: &vk::PhysicalDeviceProperties) -> Self {
        Self {
            vendor: props.vendor_id,
            device: props.device_id,
            driver: props.driver_version,
            api: props.api_version,
            uuid: props.pipeline_cache_uuid,
        }
    }
    // The name carries vendor, device and UUID but not the driver version, so a driver
    // update finds its predecessor's entry, rejects it and replaces it.
    fn file(&self) -> String {
        let mut s = format!("{PREFIX}{:08x}-{:08x}-", self.vendor, self.device);
        for b in self.uuid {
            s.push_str(&format!("{b:02x}"));
        }
        s.push_str(".bin");
        s
    }
}

fn checksum(parts: &[&[u8]]) -> u64 {
    // FNV-1a 64 over the envelope and payload: corruption detection only.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in parts {
        for &b in *p {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn word(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        b.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

fn quad(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        b.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// Check a Vulkan `VkPipelineCacheHeaderVersionOne` against the identity.
fn check_header(payload: &[u8], id: &Identity) -> Result<(), Reject> {
    if payload.len() < VK_HEADER {
        return Err(Reject::Length);
    }
    if word(payload, 0) != Some(VK_HEADER as u32) || word(payload, 4) != Some(1) {
        return Err(Reject::Header);
    }
    if word(payload, 8) != Some(id.vendor) {
        return Err(Reject::Vendor);
    }
    if word(payload, 12) != Some(id.device) {
        return Err(Reject::Device);
    }
    if payload.get(16..32) != Some(&id.uuid[..]) {
        return Err(Reject::Uuid);
    }
    Ok(())
}

#[cfg(windows)]
fn reparse_point(m: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    m.file_attributes() & 0x400 != 0
}

#[cfg(not(windows))]
const fn reparse_point(_: &fs::Metadata) -> bool {
    false
}

pub(crate) fn encode(id: &Identity, payload: &[u8], max: usize) -> Result<Vec<u8>, Reject> {
    if payload.len() > max {
        return Err(Reject::TooLarge);
    }
    check_header(payload, id)?;
    let mut out = Vec::with_capacity(ENVELOPE.saturating_add(payload.len()));
    out.extend_from_slice(&MAGIC);
    for w in [SCHEMA, 1, id.vendor, id.device, id.driver, id.api] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&id.uuid);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    let sum = checksum(&[&out, payload]);
    out.extend_from_slice(&sum.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

pub(crate) fn decode<'a>(bytes: &'a [u8], id: &Identity, max: usize) -> Result<&'a [u8], Reject> {
    let head = bytes.get(..ENVELOPE).ok_or(Reject::Length)?;
    if head.get(..8) != Some(&MAGIC[..])
        || word(head, 8) != Some(SCHEMA)
        || word(head, 12) != Some(1)
    {
        return Err(Reject::Schema);
    }
    let len = quad(head, 48).ok_or(Reject::Length)?;
    if len > max as u64 {
        return Err(Reject::TooLarge);
    }
    let payload = bytes.get(ENVELOPE..).ok_or(Reject::Length)?;
    if payload.len() as u64 != len {
        return Err(Reject::Length);
    }
    let covered = head.get(..56).ok_or(Reject::Length)?;
    if checksum(&[covered, payload]) != quad(head, 56).ok_or(Reject::Length)? {
        return Err(Reject::Integrity);
    }
    check_header(payload, id)?;
    if word(head, 16) != Some(id.vendor) {
        return Err(Reject::Vendor);
    }
    if word(head, 20) != Some(id.device) {
        return Err(Reject::Device);
    }
    if head.get(32..48) != Some(&id.uuid[..]) {
        return Err(Reject::Uuid);
    }
    if word(head, 24) != Some(id.driver) || word(head, 28) != Some(id.api) {
        return Err(Reject::Driver);
    }
    Ok(payload)
}

struct Inner {
    config: DriverCacheConfig,
    issues: Mutex<Vec<String>>,
}

/// A persistent pipeline cache directory shared by the devices of one process.
///
/// Entries are per adapter identity. Incompatible or damaged entries are deleted without
/// touching anything else in the directory, in particular not the shader cache entries.
/// ```no_run
/// # fn run(a: &pragma_rhi_vk::Adapter) -> Result<(), Box<dyn std::error::Error>> {
/// use pragma_rhi_vk::{DriverCache, DriverCacheConfig};
/// let cache = DriverCache::open(DriverCacheConfig::new("target/driver-cache"))?;
/// let mut device = a.with_driver_cache(&cache).open()?;
/// // ... create pipelines ...
/// device.persist_driver_cache()?;
/// # Ok(()) }
/// ```
#[derive(Clone)]
pub struct DriverCache(Arc<Inner>);

impl std::fmt::Debug for DriverCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DriverCache")
            .field("dir", &self.0.config.dir)
            .finish_non_exhaustive()
    }
}

impl DriverCache {
    /// Create the directory if needed. A failure means persistence is unavailable.
    ///
    /// The location must be a real directory: a symbolic link, junction or other reparse
    /// point is refused with [`CacheError::NotDirectory`]. Restricting the directory to the
    /// current user (owner-only permissions or ACL) is the caller's responsibility; see the
    /// module notes on provenance.
    pub fn open(config: DriverCacheConfig) -> Result<Self, CacheError> {
        fs::create_dir_all(&config.dir).map_err(|e| CacheError::Io(e.kind()))?;
        let meta = fs::symlink_metadata(&config.dir).map_err(|e| CacheError::Io(e.kind()))?;
        if !meta.is_dir() || meta.file_type().is_symlink() || reparse_point(&meta) {
            return Err(CacheError::NotDirectory);
        }
        Ok(Self(Arc::new(Inner {
            config,
            issues: Mutex::new(Vec::new()),
        })))
    }

    /// Persistence problems since the last call, oldest first, at most sixteen.
    pub fn take_issues(&self) -> Vec<String> {
        self.0
            .issues
            .lock()
            .map(|mut v| std::mem::take(&mut *v))
            .unwrap_or_default()
    }

    pub(crate) fn max_entry(&self) -> usize {
        self.0.config.max_entry_bytes
    }

    fn issue(&self, text: String) {
        if let Ok(mut v) = self.0.issues.lock()
            && v.len() < MAX_ISSUES
        {
            v.push(text)
        }
    }

    fn path(&self, id: &Identity) -> PathBuf {
        self.0.config.dir.join(id.file())
    }

    pub(crate) fn load(&self, id: &Identity) -> (Option<Vec<u8>>, CacheLoad) {
        let path = self.path(id);
        match self.read(&path, id) {
            Loaded::Missing => (None, CacheLoad::Missing),
            Loaded::Entry(payload) => {
                let n = payload.len();
                (Some(payload), CacheLoad::Loaded(n))
            }
            // A transient failure (sharing violation, interrupted read) says nothing about
            // the entry: another process may be using a valid one, so never delete it.
            Loaded::Transient(kind) => {
                self.issue(format!("could not read {}: {kind}", path.display()));
                (None, CacheLoad::Unreadable(kind))
            }
            Loaded::Rejected(reject) => {
                self.issue(format!("rejected {}: {reject}", path.display()));
                let removed = match fs::symlink_metadata(&path) {
                    Ok(m) if m.is_dir() => fs::remove_dir(&path),
                    _ => fs::remove_file(&path),
                };
                if let Err(e) = removed {
                    self.issue(format!("could not remove {}: {e}", path.display()));
                }
                (None, CacheLoad::Rejected(reject))
            }
        }
    }

    /// Opens the file once and validates the opened handle, so a swap between a check and
    /// the read cannot change what is validated.
    fn read(&self, path: &Path, id: &Identity) -> Loaded {
        let max = self.0.config.max_entry_bytes;
        match fs::symlink_metadata(path) {
            Ok(m) if m.file_type().is_symlink() || !m.is_file() || reparse_point(&m) => {
                return Loaded::Rejected(Reject::NotRegular);
            }
            Ok(_) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Loaded::Missing,
            Err(e) => return Loaded::Transient(e.kind()),
        }
        let file = match fs::File::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Loaded::Missing,
            Err(e) => return Loaded::Transient(e.kind()),
        };
        let meta = match file.metadata() {
            Ok(m) => m,
            Err(e) => return Loaded::Transient(e.kind()),
        };
        if !meta.is_file() {
            return Loaded::Rejected(Reject::NotRegular);
        }
        let limit = (max as u64).saturating_add(ENVELOPE as u64);
        if meta.len() > limit {
            return Loaded::Rejected(Reject::TooLarge);
        }
        let mut bytes = Vec::new();
        if let Err(e) = file.take(limit.saturating_add(1)).read_to_end(&mut bytes) {
            return Loaded::Transient(e.kind());
        }
        if let Err(reject) = decode(&bytes, id, max) {
            return Loaded::Rejected(reject);
        }
        // Validated: drop the envelope in place instead of copying the payload.
        bytes.drain(..ENVELOPE);
        Loaded::Entry(bytes)
    }

    /// Publish complete driver output for this identity by atomic replacement, then evict.
    pub(crate) fn save(&self, id: &Identity, payload: &[u8]) -> Result<(), CacheError> {
        let result = self.write(id, payload);
        if let Err(e) = &result {
            self.issue(e.to_string());
        }
        result
    }

    fn write(&self, id: &Identity, payload: &[u8]) -> Result<(), CacheError> {
        use io::Write;
        let bytes =
            encode(id, payload, self.0.config.max_entry_bytes).map_err(CacheError::Refused)?;
        let dir = &self.0.config.dir;
        let name = id.file();
        let tmp = dir.join(format!(
            ".{name}.{}-{}.tmp",
            std::process::id(),
            TMP.fetch_add(1, Ordering::Relaxed)
        ));
        let published = (|| {
            let mut f = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)?;
            f.write_all(&bytes)?;
            f.sync_all()?;
            drop(f);
            fs::rename(&tmp, dir.join(&name))
        })();
        if let Err(e) = published {
            let _ = fs::remove_file(&tmp);
            return Err(CacheError::Io(e.kind()));
        }
        self.evict(&name);
        Ok(())
    }

    fn evict(&self, keep: &str) {
        let Ok(rd) = fs::read_dir(&self.0.config.dir) else {
            return;
        };
        let now = SystemTime::now();
        let tmp_prefix = format!(".{PREFIX}");
        let mut entries = Vec::new();
        let mut total = 0u64;
        for e in rd.flatten() {
            let os_name = e.file_name();
            let name = os_name.to_string_lossy();
            let Ok(meta) = e.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            let age = meta.modified().ok();
            if name.starts_with(tmp_prefix.as_str()) && name.ends_with(".tmp") {
                // An interrupted write of some launch; leave recent ones to their writer.
                if age.is_some_and(|t| now.duration_since(t).unwrap_or_default() > STALE_TMP) {
                    let _ = fs::remove_file(e.path());
                }
                continue;
            }
            if name.starts_with(PREFIX) && name.ends_with(".bin") {
                total = total.saturating_add(meta.len());
                entries.push((
                    age.unwrap_or(SystemTime::UNIX_EPOCH),
                    name.into_owned(),
                    meta.len(),
                ));
            }
        }
        entries.sort();
        for (_, name, len) in entries {
            if total <= self.0.config.max_total_bytes {
                break;
            }
            if name != keep && fs::remove_file(self.0.config.dir.join(&name)).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }

    /// Delete this cache's driver entries only. Shader entries stay.
    pub fn clear(&self) -> Result<usize, CacheError> {
        let mut n = 0;
        for e in fs::read_dir(&self.0.config.dir)
            .map_err(|e| CacheError::Io(e.kind()))?
            .flatten()
        {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with(PREFIX)
                && name.ends_with(".bin")
                && fs::remove_file(e.path()).is_ok()
            {
                n = usize::saturating_add(n, 1);
            }
        }
        Ok(n)
    }
}

/// How a device's pipeline cache started and what the driver kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DriverCacheReport {
    /// Persisted data handed to the driver, or why not.
    pub load: CacheLoad,
    /// Driver cache size right after creation (header only when empty).
    pub initial_bytes: usize,
}

pub(crate) struct Live {
    pub raw: vk::PipelineCache,
    pub store: Option<DriverCache>,
    pub id: Identity,
    pub report: DriverCacheReport,
}

impl Live {
    pub(crate) const fn none() -> Self {
        Self {
            raw: vk::PipelineCache::null(),
            store: None,
            id: Identity {
                vendor: 0,
                device: 0,
                driver: 0,
                api: 0,
                uuid: [0; 16],
            },
            report: DriverCacheReport {
                load: CacheLoad::Disabled,
                initial_bytes: 0,
            },
        }
    }
}

impl Adapter {
    /// An adapter whose devices start from, and may persist, this driver cache.
    #[must_use]
    pub fn with_driver_cache(&self, cache: &DriverCache) -> Adapter {
        let mut a = self.clone();
        a.driver_cache = Some(cache.clone());
        a
    }
}

#[allow(unsafe_code)]
pub(crate) fn create(
    d: &ash::Device,
    props: &vk::PhysicalDeviceProperties,
    store: Option<&DriverCache>,
) -> Result<Live, Error> {
    let id = Identity::of(props);
    let (initial, load) = store.map_or((None, CacheLoad::Disabled), |s| s.load(&id));
    let data = initial.as_deref().unwrap_or(&[]);
    // The payload passed provenance, integrity and header checks above. Inside the
    // envelope the driver still validates its own header before use.
    let info = vk::PipelineCacheCreateInfo::default().initial_data(data);
    // SAFETY: live device, descriptor and initial data borrowed through the call, the new
    // cache is owned and destroyed by the Device before the device.
    let raw = unsafe { d.create_pipeline_cache(&info, None) }?;
    let initial_bytes = match read(d, raw, usize::MAX) {
        Ok(bytes) => bytes.len(),
        Err(e) => {
            destroy(d, raw);
            return Err(e);
        }
    };
    Ok(Live {
        raw,
        store: store.cloned(),
        id,
        report: DriverCacheReport {
            load,
            initial_bytes,
        },
    })
}

/// Read the driver's cache with the two-call pattern: the size first, so a driver blob over
/// `max` is refused before any of it is fetched.
#[allow(unsafe_code)]
pub(crate) fn read(
    d: &ash::Device,
    cache: vk::PipelineCache,
    max: usize,
) -> Result<Vec<u8>, Error> {
    let mut out: Vec<u8> = Vec::new();
    // The driver may grow the cache between the calls: bound the retries.
    for _ in 0..3 {
        let mut size = 0usize;
        // SAFETY: live cache of this device. Compilations on other threads may add to it: the
        // driver synchronizes a cache made without EXTERNALLY_SYNCHRONIZED itself, and only
        // the Device, which the caller borrows, destroys it. The first call passes a null data
        // pointer to query the size. The second passes a buffer of exactly `size` bytes and
        // the driver writes at most `size`, updating it to the bytes written.
        let status = unsafe {
            let f = d.fp_v1_0().get_pipeline_cache_data;
            let sized = f(d.handle(), cache, &mut size, std::ptr::null_mut());
            if sized != vk::Result::SUCCESS {
                sized
            } else if size > max {
                return Err(Error::Cache(CacheError::Refused(Reject::TooLarge)));
            } else {
                out.clear();
                out.resize(size, 0);
                f(d.handle(), cache, &mut size, out.as_mut_ptr().cast())
            }
        };
        match status {
            vk::Result::SUCCESS => {
                out.truncate(size);
                return Ok(out);
            }
            vk::Result::INCOMPLETE => {}
            e => return Err(e.into()),
        }
    }
    Err(Error::Cache(CacheError::Io(io::ErrorKind::Other)))
}

#[allow(unsafe_code)]
pub(crate) fn destroy(d: &ash::Device, cache: vk::PipelineCache) {
    // SAFETY: the owner destroys once, after the device drained its queue and its jobs.
    unsafe { d.destroy_pipeline_cache(cache, None) }
}

impl super::Device {
    /// Persist the driver's complete cache for this adapter and return its size. Without a
    /// configured [`DriverCache`], or when the driver cache did not grow since this device
    /// was created, nothing is written and the result is `Ok(0)`.
    pub fn persist_driver_cache(&mut self) -> Result<usize, Error> {
        let Some(store) = self.cache.store.clone() else {
            return Ok(0);
        };
        let max = store.max_entry();
        let bytes = self.run(|d| read(&d.raw, d.cache.raw, max))?;
        let n = bytes.len();
        // Nothing learned since creation (a driver without cache data, or no new pipeline):
        // keep the existing entry untouched.
        if n <= self.cache.report.initial_bytes {
            return Ok(0);
        }
        store.save(&self.cache.id, &bytes).map_err(Error::Cache)?;
        Ok(n)
    }

    /// How this device's driver cache started.
    pub fn driver_cache_report(&self) -> DriverCacheReport {
        self.cache.report
    }

    /// Size of the live driver cache, for tests and diagnostics.
    pub fn driver_cache_bytes(&mut self) -> Result<usize, Error> {
        self.run(|d| read(&d.raw, d.cache.raw, usize::MAX))
            .map(|b| b.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id() -> Identity {
        Identity {
            vendor: 0x10de,
            device: 0x0fc6,
            driver: 7,
            api: 0x40_2000,
            uuid: *b"0123456789abcdef",
        }
    }
    fn payload(id: &Identity, body: &[u8]) -> Vec<u8> {
        let mut p = Vec::new();
        for w in [VK_HEADER as u32, 1, id.vendor, id.device] {
            p.extend_from_slice(&w.to_le_bytes());
        }
        p.extend_from_slice(&id.uuid);
        p.extend_from_slice(body);
        p
    }

    #[test]
    fn roundtrip_and_rejections() {
        let id = id();
        let p = payload(&id, b"driver bytes");
        let e = encode(&id, &p, 1 << 20).unwrap_or_default();
        assert_eq!(decode(&e, &id, 1 << 20), Ok(&p[..]));
        // Each identity field is checked independently.
        for (field, want) in [
            (0, Reject::Vendor),
            (1, Reject::Device),
            (2, Reject::Driver),
            (3, Reject::Driver),
            (4, Reject::Uuid),
        ] {
            let mut other = id;
            match field {
                0 => other.vendor ^= 1,
                1 => other.device ^= 1,
                2 => other.driver ^= 1,
                3 => other.api ^= 1,
                _ => other.uuid[0] ^= 1,
            }
            // The payload header names the original device, so vendor, device and UUID
            // changes are caught there first; both paths report the same reason.
            assert_eq!(decode(&e, &other, 1 << 20), Err(want), "field {field}");
        }
        // Damage anywhere is caught; truncation too.
        for at in [0, 9, 20, 40, 60, ENVELOPE + 3, e.len() - 1] {
            let mut bad = e.clone();
            if let Some(b) = bad.get_mut(at) {
                *b ^= 0x40
            }
            assert!(decode(&bad, &id, 1 << 20).is_err(), "flip at {at}");
        }
        for n in [0, 10, ENVELOPE - 1, ENVELOPE, e.len() - 1] {
            assert!(decode(e.get(..n).unwrap_or(&[]), &id, 1 << 20).is_err());
        }
        assert_eq!(decode(&e, &id, 8), Err(Reject::TooLarge));
        // A payload whose own Vulkan header disagrees is never written.
        let mut foreign = p.clone();
        if let Some(b) = foreign.get_mut(8) {
            *b ^= 1
        }
        assert_eq!(encode(&id, &foreign, 1 << 20), Err(Reject::Vendor));
        assert_eq!(encode(&id, &p, 4), Err(Reject::TooLarge));
        assert_eq!(encode(&id, &p[..16], 1 << 20), Err(Reject::Length));
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "pragma-vk-cache-{name}-{}-{}",
            std::process::id(),
            TMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }
    fn io_err(e: io::Error) -> CacheError {
        CacheError::Io(e.kind())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn store_lifecycle() -> Result<(), CacheError> {
        let dir = scratch("life");
        let mut config = DriverCacheConfig::new(&dir);
        let entry = (ENVELOPE + VK_HEADER + 8) as u64;
        config.max_total_bytes = 3 * entry + 4;
        let cache = DriverCache::open(config)?;
        let a = id();
        assert_eq!(cache.load(&a).1, CacheLoad::Missing);
        let p = payload(&a, b"12345678");
        cache.save(&a, &p)?;
        assert_eq!(
            cache.load(&a),
            (Some(p.clone()), CacheLoad::Loaded(p.len()))
        );
        // A shader entry beside it is never touched by rejection, eviction or clear.
        let shader = dir.join("scan-v1.bin");
        fs::write(&shader, b"shader").map_err(io_err)?;
        // Damage the entry: rejected, deleted, the shader entry survives.
        let path = cache.path(&a);
        let mut bytes = fs::read(&path).map_err(io_err)?;
        let last = bytes.len() - 1;
        if let Some(b) = bytes.get_mut(last) {
            *b ^= 1
        }
        fs::write(&path, bytes).map_err(io_err)?;
        assert_eq!(cache.load(&a).1, CacheLoad::Rejected(Reject::Integrity));
        assert!(!path.exists() && shader.exists());
        assert_eq!(cache.take_issues().len(), 1);
        // Driver update: the same file name now belongs to another driver version.
        cache.save(&a, &p)?;
        let updated = Identity {
            driver: a.driver + 1,
            ..a
        };
        assert_eq!(cache.load(&updated).1, CacheLoad::Rejected(Reject::Driver));
        assert!(!path.exists());
        // Eviction: oldest entries go once the total limit is exceeded, the new one stays.
        for n in 0..5u32 {
            let o = Identity {
                device: 100 + n,
                ..a
            };
            std::thread::sleep(Duration::from_millis(30));
            cache.save(&o, &payload(&o, b"12345678"))?;
        }
        let kept: Vec<_> = fs::read_dir(&dir)
            .map_err(io_err)?
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(PREFIX))
            .collect();
        assert_eq!(kept.len(), 3);
        let newest = Identity { device: 104, ..a };
        assert!(matches!(cache.load(&newest).1, CacheLoad::Loaded(_)));
        assert!(shader.exists());
        // Stale temporary files from interrupted writes are removed, fresh ones kept.
        let stale = dir.join(format!(".{PREFIX}x.tmp"));
        let fresh = dir.join(format!(".{PREFIX}y.tmp"));
        fs::write(&stale, b"x").map_err(io_err)?;
        fs::write(&fresh, b"y").map_err(io_err)?;
        fs::File::options()
            .write(true)
            .open(&stale)
            .and_then(|f| f.set_modified(SystemTime::now() - 2 * STALE_TMP))
            .map_err(io_err)?;
        cache.save(&newest, &payload(&newest, b"12345678"))?;
        assert!(!stale.exists() && fresh.exists());
        // Independent reset.
        assert_eq!(cache.clear()?, 3);
        assert!(shader.exists());
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn oversize_and_directory_entries() -> Result<(), CacheError> {
        let dir = scratch("odd");
        let mut config = DriverCacheConfig::new(&dir);
        config.max_entry_bytes = 64;
        let cache = DriverCache::open(config)?;
        let a = id();
        assert!(matches!(
            cache.save(&a, &payload(&a, &[0; 64])),
            Err(CacheError::Refused(Reject::TooLarge))
        ));
        // A directory squatting on the entry name is refused, reported and removed.
        fs::create_dir_all(cache.path(&a)).map_err(io_err)?;
        assert_eq!(cache.load(&a).1, CacheLoad::Rejected(Reject::NotRegular));
        assert!(!cache.path(&a).exists());
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
