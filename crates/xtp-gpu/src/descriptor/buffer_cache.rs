//! CPU-only source descriptors for repeated views of a host buffer.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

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
    /// releases the shard lock.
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
        let slot = if entries.len() < WAYS {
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
    sets: [Set; SETS],
    hits: u64,
    misses: u64,
}

static CACHE: [OnceLock<Option<Mutex<Shard>>>; SHARDS] = [const { OnceLock::new() }; SHARDS];

pub(super) fn take_counts() -> (u64, u64) {
    let mut counts = (0, 0);
    for shard in CACHE.iter().filter_map(|cell| cell.get()?.as_ref()) {
        let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
        counts.0 += std::mem::take(&mut shard.hits);
        counts.1 += std::mem::take(&mut shard.misses);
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
    let mut hash = DefaultHasher::new();
    (Arc::as_ptr(owner), shape).hash(&mut hash);
    let hash = hash.finish() as usize;
    let set = hash / SHARDS % SETS;
    let Some(shard) = CACHE[hash % SHARDS].get_or_init(|| {
        Some(Mutex::new(Shard {
            heap: CpuHeap::new(device, SETS * WAYS)?,
            sets: std::array::from_fn(|_| Set::default()),
            hits: 0,
            misses: 0,
        }))
    }) else {
        return create(dst);
    };
    let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
    let (slot, hit) = shard.sets[set].slot(owner, shape);
    let src = shard.heap.at(set * WAYS + slot);
    if hit {
        shard.hits += 1;
    } else {
        shard.misses += 1;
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
}
