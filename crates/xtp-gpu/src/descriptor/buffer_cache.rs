//! CPU-only source descriptors for repeated views of a host buffer.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::WordHasher;
use crate::shadow::Shadow;

const KIND: D3D12_DESCRIPTOR_HEAP_TYPE = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
const SHARDS: usize = 64;
const SETS: usize = 128;
const WAYS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Shape {
    Constant(u64, u32),
    Shader {
        first: u64,
        count: u32,
        stride: u32,
        format: i32,
        flags: i32,
        mapping: u32,
    },
    Unordered {
        first: u64,
        count: u32,
        stride: u32,
        format: i32,
        flags: i32,
        counter: u64,
    },
}

struct Entry {
    // The allocation identity stays unique even after the Shadow and its
    // resource die. An allocator reusing a GPU or COM address cannot hit it.
    owner: Weak<Shadow>,
    shape: Shape,
    slot: usize,
}

#[derive(Default)]
struct Set(Vec<Entry>);

impl Set {
    /// Most recently used last. The caller initializes a miss before it
    /// releases the set's lock.
    fn slot(&mut self, owner: &Arc<Shadow>, shape: Shape) -> (usize, bool) {
        let entries = &mut self.0;
        if let Some(i) = entries
            .iter()
            .position(|e| e.owner.as_ptr() == Arc::as_ptr(owner) && e.shape == shape)
        {
            let entry = entries.remove(i);
            let slot = entry.slot;
            entries.push(entry);
            return (slot, true);
        }
        // A full set first gives a dead owner's entry back (its resource is
        // gone, nothing hits it again): evicting the least recently used
        // live one instead would make that one's next look a miss, and the
        // dead entry would only be found by another eviction later.
        let slot = if let Some(i) = entries.iter().position(|e| e.owner.upgrade().is_none()) {
            entries.remove(i).slot
        } else if entries.len() < WAYS {
            entries.len()
        } else {
            entries.remove(0).slot
        };
        entries.push(Entry {
            owner: Arc::downgrade(owner),
            shape,
            slot,
        });
        (slot, false)
    }
}

struct CpuHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

impl CpuHeap {
    fn new(device: &ID3D12Device, count: usize) -> Option<Self> {
        // SAFETY: a CPU-only descriptor heap owned for the life of its handles.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: KIND,
                    NumDescriptors: count as u32,
                    ..Default::default()
                })
                .ok()?;
            Some(Self {
                start: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(KIND) as usize,
                _heap: heap,
            })
        }
    }

    fn at(&self, slot: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot * self.step,
        }
    }
}

struct Shard {
    heap: CpuHeap,
    /// One lock per set, not one for the whole shard: a write takes its
    /// set's alone, so the sets of a shard do not wait for each other (the
    /// mirror's workers and the recording's draws take tens of thousands
    /// of views a frame, spread over the sets of all shards). A miss's
    /// source is created and the copy out of it made under the set's lock
    /// as before, so a hit finds its source made.
    sets: Box<[Mutex<Set>; SETS]>,
    /// Hit and miss counts, lock-free ([`take_counts`] resets them).
    hits: AtomicU64,
    misses: AtomicU64,
}

static CACHE: [OnceLock<Option<Shard>>; SHARDS] = [const { OnceLock::new() }; SHARDS];

pub(super) fn take_counts() -> (u64, u64) {
    let mut counts = (0, 0);
    for shard in CACHE.iter().filter_map(|cell| cell.get()?.as_ref()) {
        counts.0 += shard.hits.swap(0, Ordering::Relaxed);
        counts.1 += shard.misses.swap(0, Ordering::Relaxed);
    }
    counts
}

pub(super) fn write(
    device: &ID3D12Device,
    owner: &Arc<Shadow>,
    shape: Shape,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    // The host has one device. Hash the window as well as its owner so the
    // many views of a large buffer can be mirrored by different workers.
    // WordHasher, not the default SipHash: this runs for every mirrored
    // buffer view, tens of thousands a frame.
    let mut hasher = WordHasher::default();
    (Arc::as_ptr(owner), shape).hash(&mut hasher);
    let hash = hasher.finish() as usize;
    let set_index = hash / SHARDS % SETS;
    let Some(shard) = CACHE[hash % SHARDS].get_or_init(|| {
        Some(Shard {
            heap: CpuHeap::new(device, SETS * WAYS)?,
            sets: Box::new(std::array::from_fn(|_| Mutex::new(Set::default()))),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        })
    }) else {
        return create(dst);
    };
    let mut set = shard.sets[set_index]
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (slot, hit) = set.slot(owner, shape);
    let src = shard.heap.at(set_index * WAYS + slot);
    if hit {
        shard.hits.fetch_add(1, Ordering::Relaxed);
    } else {
        shard.misses.fetch_add(1, Ordering::Relaxed);
        create(src);
    }
    // SAFETY: src is initialized, CPU-only and protected from replacement
    // through this copy. The caller owns the destination slot.
    unsafe { device.CopyDescriptorsSimple(1, dst, src, KIND) };
}

/// The mirror commonly defers a buffer view to a draw. Its null placeholder
/// has one immutable source, shared lock-free across all destination slots.
#[derive(Default)]
pub(super) struct Null(OnceLock<Option<CpuHeap>>);

impl Null {
    pub(super) const fn new() -> Self {
        Self(OnceLock::new())
    }
    pub(super) fn write(
        &self,
        device: &ID3D12Device,
        dst: D3D12_CPU_DESCRIPTOR_HANDLE,
        create: impl Fn(D3D12_CPU_DESCRIPTOR_HANDLE),
    ) {
        let Some(heap) = self.0.get_or_init(|| {
            let heap = CpuHeap::new(device, 1)?;
            create(heap.at(0));
            Some(heap)
        }) else {
            return create(dst);
        };
        // SAFETY: the published source is immutable and the caller owns dst.
        unsafe { device.CopyDescriptorsSimple(1, dst, heap.at(0), KIND) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn eviction_and_replacement_preserve_resource_identity() {
        let Some(_gpu) = crate::testgpu::device("buffer_cache::eviction_and_replacement") else {
            return;
        };
        let mut set = Set::default();
        let shape = |i| Shape::Constant(i * 256, 256);
        let buffer = crate::testgpu::TitleBuffer::new(4096);
        let owner = buffer.shadow();
        for i in 0..WAYS {
            assert_eq!(set.slot(&owner, shape(i as u64)), (i, false));
        }
        assert_eq!(set.slot(&owner, shape(0)), (0, true));
        assert_eq!(set.slot(&owner, shape(8)), (1, false));
        assert_eq!(set.slot(&owner, shape(1)), (2, false));
        let weak = Arc::downgrade(&owner);
        drop(owner);
        drop(buffer);
        assert!(weak.upgrade().is_none());
        let replacement = crate::testgpu::TitleBuffer::new(4096);
        assert!(!set.slot(&replacement.shadow(), shape(0)).1);
    }

    /// A write is a miss that creates its source once, the same view again
    /// a hit that creates nothing, and the counts (lock-free, reset by
    /// [`take_counts`]) follow.
    #[test]
    fn counts_follow_writes_and_a_hit_creates_nothing() {
        let Some(gpu) = crate::testgpu::device("buffer_cache::counts_follow_writes") else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(4096);
        let owner = buffer.shadow();
        let shape = Shape::Constant(0, 256);
        // SAFETY: a CPU-only descriptor heap for the test's destination,
        // living to the end of the test.
        let heap: ID3D12DescriptorHeap = unsafe {
            gpu.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: KIND,
                    NumDescriptors: 1,
                    ..Default::default()
                })
        }
        .expect("a descriptor heap");
        // SAFETY: the heap's first descriptor handle, read as CpuHeap does.
        let dst = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let (hits, misses) = take_counts();
        let created = AtomicUsize::new(0);
        write(&gpu.device, &owner, shape, dst, |_| {
            created.fetch_add(1, Ordering::Relaxed);
        });
        write(&gpu.device, &owner, shape, dst, |_| {
            panic!("a hit must not create its source again");
        });
        assert_eq!(created.load(Ordering::Relaxed), 1, "the miss created once");
        assert_eq!(take_counts(), (hits + 1, misses + 1), "{hits} {misses}");
    }

    /// A full set gives a dead owner's entry back before it evicts a live
    /// one: the new entry takes the dead entry's slot, and every live
    /// entry still hits — where evicting the least recently used live one
    /// would make that one's next look a miss.
    #[test]
    fn a_dead_entry_is_replaced_before_a_live_one_is_evicted() {
        let Some(_gpu) =
            crate::testgpu::device("buffer_cache::a_dead_entry_is_replaced_before_a_live_one")
        else {
            return;
        };
        let shape = |i| Shape::Constant(i * 256, 256);
        let mut buffers: Vec<_> = (0..WAYS)
            .map(|_| crate::testgpu::TitleBuffer::new(4096))
            .collect();
        // Each owner with the shape index it was filled under, so one
        // removed keeps the rest's pairings.
        let mut owners: Vec<_> = (0..WAYS).map(|i| (buffers[i].shadow(), i)).collect();
        let mut set = Set::default();
        for (owner, i) in &owners {
            assert_eq!(set.slot(owner, shape(*i as u64)), (*i, false));
        }
        // Most recently used last: a hit on 3, then owner 1 dies.
        assert_eq!(set.slot(&owners[3].0, shape(3)), (3, true));
        drop(owners.remove(1).0);
        drop(buffers.remove(1));
        let newcomer = crate::testgpu::TitleBuffer::new(4096);
        let new_owner = newcomer.shadow();
        assert_eq!(
            set.slot(&new_owner, shape(WAYS as u64)),
            (1, false),
            "the dead entry's slot is reused"
        );
        assert_eq!(
            set.slot(&owners[0].0, shape(0)),
            (0, true),
            "the least recently used live entry was not evicted"
        );
        for (owner, i) in owners.iter().skip(1) {
            let (_, hit) = set.slot(owner, shape(*i as u64));
            assert!(hit, "owner {i} still hits");
        }
    }
}
