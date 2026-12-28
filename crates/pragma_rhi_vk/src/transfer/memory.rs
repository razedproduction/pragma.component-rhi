//! What memory an adapter has, and what is left of it now (DECISIONS.md #88), and how much of
//! it one device may take (#100).
use super::{Adapter, Device, Error};
use ash::vk;

/// The memory of an adapter that belongs to the device.
///
/// ```no_run
/// # fn run() -> Result<(), pragma_rhi_vk::Error> {
/// for adapter in pragma_rhi_vk::Loader::load()?.try_adapters()? {
///     println!("{}: {} bytes", adapter.name(), adapter.memory().largest_heap);
/// }
/// # Ok(()) }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct AdapterMemory {
    /// The bytes of all heaps of the device. A driver may list a part twice: the window that
    /// the host sees next to the heap it is a window of.
    pub device_local: u64,
    /// The bytes of the largest of them, where textures and unmapped buffers go.
    pub largest_heap: u64,
}

/// What this process may take of the largest heap of the device, and has taken, at the moment
/// of the call.
///
/// ```no_run
/// # fn run(device: &pragma_rhi_vk::Device) {
/// let now = device.memory_budget();
/// println!("{} of {} bytes, measured: {}", now.used, now.budget, now.measured);
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryBudget {
    /// The size of the heap.
    pub heap: u64,
    /// What the process may hold of it in all.
    pub budget: u64,
    /// What the process holds of it, every device and other libraries included.
    pub used: u64,
    /// Whether the driver said so (`VK_EXT_memory_budget`). Otherwise `budget` is four fifths
    /// of the heap and `used` is `allocated`: nothing is known about other programs.
    pub measured: bool,
    /// What this device may allocate of the heap in all: the heap less a reserve, or what
    /// [`Adapter::with_memory_limit`] set.
    pub limit: u64,
    /// What this device has allocated of the heap for buffers and textures. What was released
    /// counts until the GPU is done with it.
    pub allocated: u64,
    /// What this device may allocate of the memory of the host, for buffers that the host maps.
    /// Where the device has no memory of its own it is `limit`.
    pub host_limit: u64,
    /// What it has allocated of that.
    pub host_allocated: u64,
}

/// The most a card keeps back of a heap: for the driver, for swapchains, which nobody accounts,
/// and for the desktop.
const RESERVE: u64 = 512 << 20;

/// What one device may take of a heap by default.
fn allowance(size: u64, local: bool, shared: bool) -> u64 {
    let reserve = match (local, shared) {
        // The memory of the machine, which the program itself and all others live in.
        (false, _) => size / 2,
        (true, true) => size / 4,
        (true, false) => (size / 8).min(RESERVE),
    };
    size.saturating_sub(reserve)
}

/// The heap a memory type allocates from. An index past the table has no account.
pub(super) fn heap_of(memory: &vk::PhysicalDeviceMemoryProperties, index: u32) -> usize {
    usize::try_from(index)
        .ok()
        .and_then(|index| memory.memory_types.get(index))
        .and_then(|t| usize::try_from(t.heap_index).ok())
        .unwrap_or(usize::MAX)
}

/// What the buffers and textures of a device take of each heap, and may take.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Accounts {
    heaps: [Account; vk::MAX_MEMORY_HEAPS],
}

#[derive(Clone, Copy, Debug, Default)]
struct Account {
    used: u64,
    limit: u64,
}

impl Accounts {
    /// `lower` replaces the limit of the largest heap of the device, unless it is higher.
    pub(super) fn new(memory: &vk::PhysicalDeviceMemoryProperties, lower: Option<u64>) -> Self {
        let shared = host_heap(memory).is_none();
        let mut heaps = [Account::default(); vk::MAX_MEMORY_HEAPS];
        let count = usize::try_from(memory.memory_heap_count).unwrap_or(0);
        for (account, heap) in heaps.iter_mut().zip(memory.memory_heaps).take(count) {
            let local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            account.limit = allowance(heap.size, local, shared);
        }
        if let Some((index, _)) = largest(memory)
            && let Some(account) = heaps.get_mut(index)
            && let Some(lower) = lower
        {
            account.limit = account.limit.min(lower);
        }
        Self { heaps }
    }

    fn account(&self, heap: usize) -> Account {
        self.heaps.get(heap).copied().unwrap_or_default()
    }

    /// Whether `bytes` more stay within the limit of a heap.
    pub(super) fn check(&self, heap: usize, bytes: u64) -> Result<(), Error> {
        let Account { used, limit } = self.account(heap);
        match used.checked_add(bytes) {
            Some(total) if total <= limit => Ok(()),
            _ => Err(Error::MemoryLimit { bytes, limit }),
        }
    }

    pub(super) fn take(&mut self, heap: usize, bytes: u64) {
        if let Some(account) = self.heaps.get_mut(heap) {
            account.used = account.used.saturating_add(bytes);
        }
    }

    pub(super) fn give(&mut self, heap: usize, bytes: u64) {
        if let Some(account) = self.heaps.get_mut(heap) {
            account.used = account.used.saturating_sub(bytes);
        }
    }

    /// The bytes of all heaps.
    pub(super) fn total(&self) -> u64 {
        self.heaps
            .iter()
            .fold(0, |sum, account| sum.saturating_add(account.used))
    }
}

/// The largest heap that is not the device's, if there is one.
fn host_heap(memory: &vk::PhysicalDeviceMemoryProperties) -> Option<usize> {
    biggest(heaps(memory, false)).map(|(index, _)| index)
}

/// The index and size of the largest heap of the device.
fn largest(memory: &vk::PhysicalDeviceMemoryProperties) -> Option<(usize, u64)> {
    biggest(heaps(memory, true))
}

/// The first of equal ones, as the choice of a memory type has it.
fn biggest(heaps: impl Iterator<Item = (usize, u64)>) -> Option<(usize, u64)> {
    heaps.fold(None, |best, (i, size)| match best {
        Some((_, most)) if most >= size => best,
        _ => Some((i, size)),
    })
}

/// Index and size of the heaps of the device, or of the others.
fn heaps(
    memory: &vk::PhysicalDeviceMemoryProperties,
    local: bool,
) -> impl Iterator<Item = (usize, u64)> + '_ {
    let count = usize::try_from(memory.memory_heap_count).unwrap_or(0);
    memory
        .memory_heaps
        .iter()
        .take(count)
        .enumerate()
        .filter(move |(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) == local)
        .map(|(i, heap)| (i, heap.size))
}

/// The pair the driver gave for a heap, or an estimate where it gave none or no budget.
fn budget(heap: u64, driver: Option<(u64, u64)>, own: Account, host: Account) -> MemoryBudget {
    let driver = driver.filter(|(budget, _)| *budget > 0);
    let (budget, used) = driver.unwrap_or((heap.saturating_sub(heap.div_ceil(5)), own.used));
    MemoryBudget {
        heap,
        budget,
        used,
        measured: driver.is_some(),
        limit: own.limit,
        allocated: own.used,
        host_limit: host.limit,
        host_allocated: host.used,
    }
}

impl Adapter {
    /// The device's own memory. It does not change, and asking costs nothing.
    pub fn memory(&self) -> AdapterMemory {
        AdapterMemory {
            device_local: heaps(&self.memory, true)
                .fold(0, |sum, (_, size)| sum.saturating_add(size)),
            largest_heap: largest(&self.memory).map_or(0, |(_, size)| size),
        }
    }

    /// The adapter with a limit of `bytes` for what a device of it allocates of the device's
    /// largest heap. A limit above the leaf's own changes nothing. Memory of the host keeps its
    /// own limit.
    #[must_use]
    pub fn with_memory_limit(mut self, bytes: u64) -> Self {
        self.memory_limit = Some(bytes);
        self
    }

    /// Budget and use of a heap, from an adapter that has the extension.
    #[allow(unsafe_code)]
    fn ask_budget(&self, heap: usize) -> Option<(u64, u64)> {
        if !self.memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut memory = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: a live physical device of the instance that the runtime keeps, whose driver
        // lists the extension of the chained structure; both are initialized and on the stack.
        unsafe {
            self.runtime
                .instance
                .get_physical_device_memory_properties2(self.physical, &mut memory);
        }
        Some((
            *budget.heap_budget.get(heap)?,
            *budget.heap_usage.get(heap)?,
        ))
    }
}

impl Device {
    /// What is left of the device's memory now. One call of the driver without a lock, an
    /// allocation or a wait, so it may be asked in every frame.
    pub fn memory_budget(&self) -> MemoryBudget {
        let (index, heap) = largest(&self.adapter.memory).unwrap_or_default();
        let own = self.accounts.account(index);
        let host = host_heap(&self.adapter.memory).map_or(own, |i| self.accounts.account(i));
        budget(heap, self.adapter.ask_budget(index), own, host)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::super::Place;
    use super::*;

    fn table(list: &[(u64, bool)]) -> vk::PhysicalDeviceMemoryProperties {
        let mut memory = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: list.len() as u32,
            ..Default::default()
        };
        for (heap, (size, local)) in memory.memory_heaps.iter_mut().zip(list) {
            heap.size = *size;
            if *local {
                heap.flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
            }
        }
        memory
    }

    #[test]
    fn the_largest_heap_of_the_device_counts() {
        // A discrete card with a window for the host, listed first or last.
        assert_eq!(
            largest(&table(&[(1, true), (8, false), (4, true)])),
            Some((2, 4))
        );
        assert_eq!(
            largest(&table(&[(4, true), (8, false), (4, true)])),
            Some((0, 4))
        );
        assert_eq!(largest(&table(&[(8, false)])), None);
        // A count past the array and heaps past the count are not read.
        let mut odd = table(&[(4, true), (8, true)]);
        odd.memory_heap_count = 1;
        assert_eq!(largest(&odd), Some((0, 4)));
        odd.memory_heap_count = u32::MAX;
        assert_eq!(largest(&odd), Some((1, 8)));
    }

    #[test]
    fn a_missing_budget_is_an_estimate_that_says_so() {
        let own = Account {
            used: 50,
            limit: 875,
        };
        let budget = |heap, driver| budget(heap, driver, own, Account::default());
        let known = budget(1000, Some((600, 200)));
        assert_eq!((known.budget, known.used, known.measured), (600, 200, true));
        for none in [None, Some((0, 0)), Some((0, 7))] {
            let guess = budget(1000, none);
            assert_eq!((guess.budget, guess.used, guess.measured), (800, 50, false));
        }
        assert_eq!(budget(0, None).budget, 0);
        assert_eq!(budget(1, None).budget, 0);
        assert!(budget(u64::MAX, None).budget < u64::MAX);
        assert_eq!((known.limit, known.allocated), (875, 50));
    }

    #[test]
    fn the_limit_follows_the_heap() {
        const MIB: u64 = 1 << 20;
        // The GTX 650 of the acceptance runs, then a card of 8 GiB with a window for the host,
        // then a GPU without memory of its own.
        let limits = |list: &[(u64, bool)]| {
            let accounts = Accounts::new(&table(list), None);
            accounts.heaps.map(|a| a.limit / MIB)
        };
        let old = limits(&[(984 * MIB, true), (9206 * MIB, false)]);
        assert_eq!(old[..3], [861, 4603, 0]);
        let new = limits(&[(8192 * MIB, true), (16_000 * MIB, false), (256 * MIB, true)]);
        assert_eq!(new[..3], [7680, 8000, 224]);
        assert_eq!(limits(&[(16_000 * MIB, true)])[..2], [12_000, 0]);
        // Odd tables have no memory instead of too much.
        assert_eq!(limits(&[(0, true)]), [0; 16]);
        assert_eq!(limits(&[]), [0; 16]);
        assert!(allowance(u64::MAX, true, false) < u64::MAX);
    }

    #[test]
    fn heaps_have_accounts_of_their_own() {
        let limit_of = |e| match e {
            Err(Error::MemoryLimit { bytes, limit }) => (bytes, limit),
            other => panic!("{other:?}"),
        };
        let memory = table(&[(8000, true), (1000, false)]);
        let mut accounts = Accounts::new(&memory, Some(100));
        accounts.check(0, 100).unwrap();
        accounts.take(0, 60);
        accounts.check(0, 40).unwrap();
        assert_eq!(limit_of(accounts.check(0, 41)), (41, 100));
        assert_eq!(limit_of(accounts.check(0, u64::MAX)), (u64::MAX, 100));
        // The host is not touched by that, nor by the lower limit.
        accounts.check(1, 500).unwrap();
        assert_eq!(limit_of(accounts.check(1, 501)), (501, 500));
        accounts.take(1, 500);
        accounts.check(0, 40).unwrap();
        assert_eq!(accounts.total(), 560);
        accounts.give(0, 60);
        accounts.check(0, 100).unwrap();
        // A higher limit changes nothing, and a heap that does not exist has no room.
        let same = Accounts::new(&memory, Some(u64::MAX));
        assert_eq!(limit_of(same.check(0, 7001)), (7001, 7000));
        assert_eq!(limit_of(same.check(usize::MAX, 1)), (1, 0));
        assert_eq!(heap_of(&memory, 40), usize::MAX);
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_limit_is_met_before_the_driver_and_frees_what_is_released() {
        let adapter = crate::Loader::load()
            .unwrap()
            .try_adapters()
            .unwrap()
            .remove(0)
            .with_memory_limit(8 << 20);
        let mut device = adapter.open().unwrap();
        let place = Place::Unmapped { host_read: false };
        let usage = vk::BufferUsageFlags::TRANSFER_DST;
        let half = |d: &mut Device| d.allocate_flags(4 << 20, usage, place).map(|(id, _)| id);
        let first = half(&mut device).unwrap();
        half(&mut device).unwrap();
        // Not in memory of the host instead: that is for a driver without memory.
        let over = half(&mut device);
        assert!(
            matches!(over, Err(Error::MemoryLimit { bytes, limit }) if bytes >= 4 << 20 && limit == 8 << 20)
        );
        assert_eq!(device.memory_budget().limit, 8 << 20);
        device.release(first);
        half(&mut device).unwrap();
    }

    #[test]
    #[ignore = "Vulkan hardware"]
    fn a_device_reports_its_heap_with_and_without_the_extension() {
        let mut adapter = crate::Loader::load()
            .unwrap()
            .try_adapters()
            .unwrap()
            .remove(0);
        let memory = adapter.memory();
        assert!(memory.largest_heap > 0 && memory.device_local >= memory.largest_heap);
        for on in [adapter.memory_budget, false] {
            adapter.memory_budget = on;
            let mut device = adapter.open().unwrap();
            let before = device.memory_budget();
            assert_eq!(before.heap, memory.largest_heap);
            assert!(before.budget > 0 && (before.measured || !on));
            let usage = vk::BufferUsageFlags::TRANSFER_DST;
            let place = Place::Unmapped { host_read: false };
            let (buffer, _) = device.allocate_flags(1 << 20, usage, place).unwrap();
            let with = device.memory_budget();
            assert!(with.allocated >= before.allocated + (1 << 20));
            assert!(on || with.used == with.allocated);
            // A mapped one is on the account of the host, which is another one on a card.
            let mapped = device.allocate(1 << 20).unwrap();
            let both = device.memory_budget();
            assert!(both.host_allocated >= with.host_allocated + (1 << 20));
            if host_heap(&device.adapter.memory).is_some() {
                assert_eq!(both.allocated, with.allocated);
                assert_eq!(with.host_allocated, before.host_allocated);
            } else {
                assert_eq!(both.allocated, both.host_allocated);
            }
            device.release(buffer);
            device.release(mapped);
        }
    }
}
