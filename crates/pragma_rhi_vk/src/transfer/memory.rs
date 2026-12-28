//! What memory an adapter has, and what is left of it now (DECISIONS.md #88).
use super::{Adapter, BUDGET, Device};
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
    /// What this leaf lets one device allocate in all, whatever the driver has.
    pub limit: u64,
    /// What this device has allocated, in memory of the host too.
    pub allocated: u64,
}

/// The index and size of the largest heap of the device.
fn largest(memory: &vk::PhysicalDeviceMemoryProperties) -> Option<(usize, u64)> {
    local(memory).fold(None, |best, (i, size)| match best {
        // The first of equal ones, as the choice of a memory type has it.
        Some((_, most)) if most >= size => best,
        _ => Some((i, size)),
    })
}

fn local(memory: &vk::PhysicalDeviceMemoryProperties) -> impl Iterator<Item = (usize, u64)> + '_ {
    let count = usize::try_from(memory.memory_heap_count).unwrap_or(0);
    memory
        .memory_heaps
        .iter()
        .take(count)
        .enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(i, heap)| (i, heap.size))
}

/// The pair the driver gave for a heap, or an estimate where it gave none or no budget.
fn budget(heap: u64, driver: Option<(u64, u64)>, allocated: u64) -> MemoryBudget {
    let driver = driver.filter(|(budget, _)| *budget > 0);
    let (budget, used) = driver.unwrap_or((heap.saturating_sub(heap.div_ceil(5)), allocated));
    MemoryBudget {
        heap,
        budget,
        used,
        measured: driver.is_some(),
        limit: BUDGET,
        allocated,
    }
}

impl Adapter {
    /// The device's own memory. It does not change, and asking costs nothing.
    pub fn memory(&self) -> AdapterMemory {
        AdapterMemory {
            device_local: local(&self.memory).fold(0, |sum, (_, size)| sum.saturating_add(size)),
            largest_heap: largest(&self.memory).map_or(0, |(_, size)| size),
        }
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
        budget(heap, self.adapter.ask_budget(index), self.memory_use().0)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    fn heaps(list: &[(u64, bool)]) -> vk::PhysicalDeviceMemoryProperties {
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
            largest(&heaps(&[(1, true), (8, false), (4, true)])),
            Some((2, 4))
        );
        assert_eq!(
            largest(&heaps(&[(4, true), (8, false), (4, true)])),
            Some((0, 4))
        );
        assert_eq!(largest(&heaps(&[(8, false)])), None);
        // A count past the array and heaps past the count are not read.
        let mut odd = heaps(&[(4, true), (8, true)]);
        odd.memory_heap_count = 1;
        assert_eq!(largest(&odd), Some((0, 4)));
        odd.memory_heap_count = u32::MAX;
        assert_eq!(largest(&odd), Some((1, 8)));
    }

    #[test]
    fn a_missing_budget_is_an_estimate_that_says_so() {
        let known = budget(1000, Some((600, 200)), 50);
        assert_eq!((known.budget, known.used, known.measured), (600, 200, true));
        for none in [None, Some((0, 0)), Some((0, 7))] {
            let guess = budget(1000, none, 50);
            assert_eq!((guess.budget, guess.used, guess.measured), (800, 50, false));
        }
        assert_eq!(budget(0, None, 0).budget, 0);
        assert_eq!(budget(1, None, 0).budget, 0);
        assert!(budget(u64::MAX, None, 0).budget < u64::MAX);
        assert_eq!(known.limit, BUDGET);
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
            let buffer = device.allocate(1 << 20).unwrap();
            let with = device.memory_budget();
            assert!(with.allocated >= before.allocated + (1 << 20));
            assert!(on || with.used == with.allocated);
            device.release(buffer);
        }
    }
}
