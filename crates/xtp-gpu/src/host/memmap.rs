//! What the process's committed memory is, for the memory line (with the
//! `diagnostics` feature): a walk of its address space with `VirtualQuery`,
//! on a thread of its own, at most every [`EVERY`].
//!
//! The memory line gives the private bytes and the working set, not what
//! holds them. A world session reached 19 GiB of private bytes on a host
//! of 16 GiB, paging, with 4 GiB of it in system memory for the GPU; the
//! rest was unaccounted for. The walk splits committed memory by kind
//! (private, mapped sections, images), the private bytes by address band
//! (the title's memory lies below 1 TiB, our views of its physical pages
//! at 1 TiB and above: `xtp_hle` xmem) and names the biggest private
//! allocations, so that a session tells what to trim.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
    VirtualQuery,
};

/// The least time between two walks.
const EVERY: Duration = Duration::from_secs(20);

/// Committed bytes of the process, by kind.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Map {
    /// Committed regions walked.
    pub(super) regions: u64,
    pub(super) private: u64,
    pub(super) mapped: u64,
    pub(super) image: u64,
    /// Committed with write-combining (upload memory, among others), and
    /// the private bytes among them. A world session had 9.4 GiB of such
    /// private bytes, growing with its textures' heaps in the card's memory
    /// (`D3D12_HEAP_TYPE_DEFAULT`), while the adapter counted 4.3 GiB of
    /// system memory for the GPU: what the driver maps of the card's memory
    /// seems to count in the private bytes, not in RAM.
    pub(super) combined: u64,
    pub(super) private_combined: u64,
    /// The host's RAM available and in all, and its committed bytes and
    /// their limit: whether the private bytes press on RAM.
    pub(super) host: [u64; 4],
    /// Private bytes below 4 GiB, from there below 1 TiB, and above.
    pub(super) bands: [u64; 3],
    /// The biggest private allocations not write-combined: committed bytes
    /// and base, biggest first.
    pub(super) largest: Vec<(u64, usize)>,
    /// The host's paging since the last walk ([`paging`]), if its counters
    /// answered.
    pub(super) paging: Option<[u64; PAGING.len()]>,
}

/// The host's paging counters ([`paging`]): rates a second, then bytes.
/// The memory line counted 270,000 page faults in 5 s of a world session
/// with 2 GiB of RAM available; whether those read the disk (hard faults),
/// take pages back from the standby or modified lists (transition faults,
/// pages trimmed from the working set), or give fresh pages (demand zero)
/// tells what trimming RAM would buy.
const PAGING: [&str; 7] = [
    "\\Memory\\Page Reads/sec",
    "\\Memory\\Pages Input/sec",
    "\\Memory\\Pages Output/sec",
    "\\Memory\\Transition Faults/sec",
    "\\Memory\\Demand Zero Faults/sec",
    "\\Memory\\Modified Page List Bytes",
    "\\Memory\\Standby Cache Normal Priority Bytes",
];

/// [`PAGING`] now, rates over the time since the last call, from a PDH
/// query opened at the first call (which gives no rates yet: `None`). The
/// counters are named in English, whatever the host's language.
fn paging() -> Option<[u64; PAGING.len()]> {
    use windows_sys::Win32::System::Performance::{
        PDH_FMT_COUNTERVALUE, PDH_FMT_DOUBLE, PdhAddEnglishCounterW, PdhCollectQueryData,
        PdhGetFormattedCounterValue, PdhOpenQueryW,
    };
    /// A query and its counters, as addresses (PDH handles are pointers).
    type Query = (usize, Vec<usize>);
    /// The query, once opened (`Some(None)`: it could not be).
    static QUERY: std::sync::Mutex<Option<Option<Query>>> = std::sync::Mutex::new(None);
    let mut query = QUERY.lock().unwrap_or_else(|e| e.into_inner());
    let first = query.is_none();
    let opened = query.get_or_insert_with(|| {
        let mut handle = std::ptr::null_mut();
        // SAFETY: a new query into our own variable.
        if unsafe { PdhOpenQueryW(std::ptr::null(), 0, &mut handle) } != 0 {
            return None;
        }
        let mut counters = Vec::with_capacity(PAGING.len());
        for path in PAGING {
            let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
            let mut counter = std::ptr::null_mut();
            // SAFETY: the query just opened, a NUL-terminated path.
            if unsafe { PdhAddEnglishCounterW(handle, wide.as_ptr(), 0, &mut counter) } != 0 {
                return None;
            }
            counters.push(counter as usize);
        }
        Some((handle as usize, counters))
    });
    let (handle, counters) = opened.as_ref()?;
    // SAFETY: the query opened above, kept open for the process's life.
    if unsafe { PdhCollectQueryData(*handle as *mut _) } != 0 || first {
        return None;
    }
    let mut values = [0; PAGING.len()];
    for (value, &counter) in values.iter_mut().zip(counters) {
        let mut out = PDH_FMT_COUNTERVALUE::default();
        // SAFETY: a counter of the query, into our own variable.
        let failed = unsafe {
            PdhGetFormattedCounterValue(
                counter as *mut _,
                PDH_FMT_DOUBLE,
                std::ptr::null_mut(),
                &mut out,
            )
        } != 0;
        if failed {
            return None;
        }
        // SAFETY: asked as a double.
        *value = unsafe { out.Anonymous.doubleValue }.max(0.0) as u64;
    }
    Some(values)
}

/// Which of [`Map::bands`] an address falls in.
fn band(at: usize) -> usize {
    match at as u64 {
        a if a < 1 << 32 => 0,
        a if a < 1 << 40 => 1,
        _ => 2,
    }
}

/// Adds one committed region (`base` of allocation `allocation`, `size`
/// bytes, of host type `kind` and protection `protect`) to `map`, its
/// private bytes to `by_allocation`.
fn add(
    map: &mut Map,
    by_allocation: &mut HashMap<usize, u64>,
    (base, allocation, size): (usize, usize, u64),
    kind: u32,
    protect: u32,
) {
    map.regions += 1;
    match kind {
        MEM_PRIVATE => {
            map.private += size;
            map.bands[band(base)] += size;
            if protect & PAGE_WRITECOMBINE != 0 {
                map.private_combined += size;
            } else {
                *by_allocation.entry(allocation).or_default() += size;
            }
        }
        MEM_MAPPED => map.mapped += size,
        MEM_IMAGE => map.image += size,
        _ => {}
    }
    if protect & PAGE_WRITECOMBINE != 0 {
        map.combined += size;
    }
}

/// The `n` biggest of `by_allocation`, biggest first.
fn biggest(by_allocation: HashMap<usize, u64>, n: usize) -> Vec<(u64, usize)> {
    let mut all: Vec<(u64, usize)> = by_allocation.into_iter().map(|(a, b)| (b, a)).collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    all.truncate(n);
    all
}

/// Walks the address space once.
pub(super) fn walk() -> Map {
    let mut map = Map::default();
    let mut by_allocation = HashMap::new();
    let mut at = 0usize;
    loop {
        // SAFETY: a plain query; zeroes are a valid MEMORY_BASIC_INFORMATION.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: as above, into our own variable.
        let n = unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 {
            break;
        }
        let base = info.BaseAddress as usize;
        if info.State == MEM_COMMIT {
            let region = (base, info.AllocationBase as usize, info.RegionSize as u64);
            add(
                &mut map,
                &mut by_allocation,
                region,
                info.Type,
                info.Protect,
            );
        }
        match base.checked_add(info.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    map.largest = biggest(by_allocation, 6);
    map.host = host_memory();
    map.paging = paging();
    map
}

/// [`Map::host`], from `GetPerformanceInfo` (zeros if it fails).
fn host_memory() -> [u64; 4] {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetPerformanceInfo, PERFORMANCE_INFORMATION,
    };
    // SAFETY: zeroes are a valid PERFORMANCE_INFORMATION.
    let mut info: PERFORMANCE_INFORMATION = unsafe { std::mem::zeroed() };
    info.cb = size_of::<PERFORMANCE_INFORMATION>() as u32;
    // SAFETY: a plain query into our own variable, its size given.
    if unsafe { K32GetPerformanceInfo(&mut info, info.cb) } == 0 {
        return [0; 4];
    }
    let page = info.PageSize as u64;
    [
        info.PhysicalAvailable,
        info.PhysicalTotal,
        info.CommitTotal,
        info.CommitLimit,
    ]
    .map(|pages| pages as u64 * page)
}

/// The line of `map`.
fn line(map: &Map, took: Duration) -> String {
    let mib = |b: u64| b >> 20;
    let largest: Vec<String> = map
        .largest
        .iter()
        .map(|&(bytes, at)| format!("{} MiB at {at:#x}", mib(bytes)))
        .collect();
    let paging = map.paging.map_or_else(
        || "not known yet".to_owned(),
        |[reads, input, output, transition, zero, modified, standby]| {
            format!(
                "{reads} hard fault reads a second ({input} pages in), {output} pages out, \
                 {transition} transition faults, {zero} demand-zero faults; modified list {} \
                 MiB, standby {} MiB",
                mib(modified),
                mib(standby)
            )
        },
    );
    format!(
        "memory map: committed private {} MiB (write-combined {}; below 4 GiB {}, below 1 TiB {}, \
         above {}), mapped {} MiB, images {} MiB, write-combined {} MiB, in {} regions; host RAM \
         available {} of {} MiB, committed {} of {} MiB; host paging: {paging}; biggest private \
         not write-combined: {}; walked in {} ms",
        mib(map.private),
        mib(map.private_combined),
        mib(map.bands[0]),
        mib(map.bands[1]),
        mib(map.bands[2]),
        mib(map.mapped),
        mib(map.image),
        mib(map.combined),
        map.regions,
        mib(map.host[0]),
        mib(map.host[1]),
        mib(map.host[2]),
        mib(map.host[3]),
        largest.join(", "),
        took.as_millis()
    )
}

/// Walks and logs on a thread of its own, unless one does or the last walk
/// began less than [`EVERY`] ago.
pub(super) fn log_soon() {
    static BUSY: AtomicBool = AtomicBool::new(false);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now = START.get_or_init(Instant::now).elapsed().as_secs() + 1;
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now < last + EVERY.as_secs() {
        return;
    }
    if BUSY.swap(true, Ordering::AcqRel) {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    let spawned = std::thread::Builder::new()
        .name("xtp-memory-map".into())
        .spawn(|| {
            let began = Instant::now();
            let map = walk();
            tracing::info!("{}", line(&map, began.elapsed()));
            BUSY.store(false, Ordering::Release);
        });
    if spawned.is_err() {
        BUSY.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_add_up_by_kind_band_and_allocation() {
        let mut map = Map::default();
        let mut by = HashMap::new();
        add(&mut map, &mut by, (0x1000, 0x1000, 4096), MEM_PRIVATE, 4);
        add(&mut map, &mut by, (0x2000, 0x1000, 8192), MEM_PRIVATE, 4);
        add(
            &mut map,
            &mut by,
            (1 << 33, 1 << 33, 1 << 20),
            MEM_PRIVATE,
            4 | PAGE_WRITECOMBINE,
        );
        add(
            &mut map,
            &mut by,
            (1 << 41, 1 << 41, 1 << 21),
            MEM_MAPPED,
            4,
        );
        add(&mut map, &mut by, (1 << 42, 1 << 42, 4096), MEM_IMAGE, 2);
        assert_eq!(map.regions, 5);
        assert_eq!(
            (map.private, map.mapped, map.image),
            (12288 + (1 << 20), 1 << 21, 4096)
        );
        assert_eq!(map.bands, [12288, 1 << 20, 0]);
        assert_eq!((map.combined, map.private_combined), (1 << 20, 1 << 20));
        assert_eq!(biggest(by, 1), vec![(8192 + 4096, 0x1000)]);
    }

    #[test]
    fn a_walk_finds_this_process_committed() {
        let map = walk();
        assert!(map.private > 0 && map.image > 0, "{map:?}");
        assert!(!map.largest.is_empty());
        assert!(map.host[1] > 0 && map.host[0] <= map.host[1], "{map:?}");
        assert!(line(&map, Duration::ZERO).starts_with("memory map: committed private"));
    }

    #[test]
    fn the_hosts_paging_counters_answer_from_the_second_look() {
        let _ = paging();
        std::thread::sleep(Duration::from_millis(1100));
        let counted = paging().expect("the paging counters answer");
        let map = Map {
            paging: Some(counted),
            ..Map::default()
        };
        assert!(
            line(&map, Duration::ZERO).contains(" MiB, standby "),
            "{}",
            line(&map, Duration::ZERO)
        );
    }
}
