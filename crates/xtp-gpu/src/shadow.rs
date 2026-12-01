//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. After a submission, [`crate::readmap`] keeps a completed
//! physical page behind inaccessible title views until its first CPU access.
//! Learned pages, and memory whose aliases cannot all be guarded, receive
//! the result during submission completion ([`Shadow::gpu_writes`]).
//!
//! A range is copied at most once until the title writes it (W1): a
//! refresh asks the write watch once for its whole range, not once per gap
//! between the ranges GPU work in flight writes, and a page is copied again
//! only if written since, also where a refresh took only part of it (the
//! part is kept, [`Taken`]; before, such a page was copied at every
//! refresh). Copies between title memory and the copies are plain loads and
//! stores, which a fault on a page the title unmapped ends ([`try_copy`]):
//! the kernel's copy (`ReadProcessMemory`, `WriteProcessMemory`) they
//! replace costs a system call per range and ran at 0.25 to 0.8 GB/s in the
//! world (run-world, world-frame session C). The copy-back reads a run of
//! pieces the GPU changed at once (Marvisak/VIctory#1124) and writes only
//! the bytes the GPU changed and the title left alone (a three-way merge
//! ported from simnJS/AnyPS5), piece by piece, each byte once per
//! submission however many of its ranges overlap there
//! ([`Shadow::copy_back`]). `XTP_SHADOW_ONCE=0` brings
//! back all of it as before: kernel copies, an asking per gap, partial
//! pages copied at every refresh, the copy-back read piece by piece.
//!
//! The list's buffer copies and memory writes that touch a copy run on
//! the GPU at their place in the list ([`copy`], [`write`]), so they see
//! what shaders before them wrote and later commands see their result.
//!
//! On a discrete card, title buffers of 1 MiB and more have their copy in
//! the card's own memory ([`cards`], off with `XTP_CARD_BUFFERS=0`;
//! the idea comes from fxceless's VIctory fork, commit 578d459, its
//! `cards`; reimplemented, none of its code is taken): shaders use it there
//! without going through PCIe, and what they wrote is found on the card.
//! The CPU's side, which refreshes fill and the three-way merge takes as
//! its "before", stays in system memory. Around each submission's lists,
//! in its own `ExecuteCommandLists` ([`cards_around`]): before them, what
//! the CPU side took goes up and each piece of the ranges its shaders may
//! write is hashed on the card; after them, each is hashed again, and the
//! pieces whose hash changed are copied into system memory. Its copy-back
//! merges only those ([`Shadow::card_back`]): no snapshot and no compare on
//! the CPU, which cost about 42 and 80 ms a Series S world frame
//! (docs/analysis/lazy-copyback.md).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.
//!
//! shortcut: copies have no tracked resource state. Like every other use,
//! the GPU copies and writes take them as common (draws rely on implicit
//! promotion), with an unordered access barrier first so that earlier
//! shader writes are done; the debug layer may report the state.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::{HostList, host, transition, uav_barrier};
use crate::watch::PAGE;

#[path = "shadow_after.rs"]
mod after;
#[path = "shadow_writable.rs"]
pub(crate) mod writable;
#[cfg(test)]
pub(crate) use writable::register;
pub(crate) use writable::register_as;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// What shaders use: system memory, or the card's ([`Card`]).
    pub(crate) buffer: ID3D12Resource,
    /// The copy's bytes as the CPU sees them: `buffer`'s, or with a
    /// [`Card`] its CPU side's.
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: what the copy last took
    /// of it, and after which write-watch asking.
    copied: Mutex<CopiedPages>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges GPU work of submissions not finished yet writes (its shaders,
    /// or its buffer copies): title memory there is older than the copy,
    /// so no refresh copies it over them.
    busy: Mutex<Vec<Busy>>,
    /// Whether GPU work was ever declared for this copy ([`HostList::
    /// defer_gpu_write`], [`HostList::defer_gpu_copy`]): a range of it is
    /// never provably the title memory's own ([`Self::unchanged`]), since
    /// a declared write may still be waiting in a list to run.
    pub(crate) gpu_written: AtomicBool,
    /// Per submission not finished yet whose shaders write the copy: the
    /// copy's bytes before it ran, over the ranges they write. What the GPU
    /// wrote differs.
    before: RwLock<Snapshots>,
    // A completed mirror can serve as the next preimage until the host copy
    // changes. Track by title page, including the partial pages at its ends.
    versions: Vec<std::sync::atomic::AtomicU64>,
    /// For the first-touch census ([`census`]): whether the title memory
    /// copied back is a view of physical pages, asked once: unknown, a
    /// view, other memory.
    #[cfg(any(test, feature = "diagnostics"))]
    kind: AtomicU8,
    /// For a copy in the card's memory ([`cards`]): its CPU side and what
    /// goes between the two.
    card: Option<Card>,
    /// For the memory line, of a window copy ([`loose`]): the submission
    /// that last looked it up, the offsets its lookups reached `[low,
    /// high)`, the 64 KiB blocks of its first 4 MiB they touched, a bit
    /// each, and those refreshes took ([`loose_use`]).
    looked: [std::sync::atomic::AtomicU64; 5],
    /// Seconds of [`now_secs`]'s clock at which this copy, unused since,
    /// turns cold: the time of its last use plus [`cold_secs`] (the greatest
    /// second when [`cold_secs`] is 0: never). For the sweeps
    /// ([`evict_cold`]) — by time, which a low frame rate does not stretch
    /// (600 submissions are ten seconds at 60 fps, three minutes at 3).
    cold_at: std::sync::atomic::AtomicU64,
}

/// Seconds of a clock started on the first ask: the sweeps' time base
/// ([`cold_secs`]).
fn now_secs() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs()
}

/// The second an unused copy turns cold, as of now ([`cold_secs`]).
fn cold_at_now() -> u64 {
    match cold_secs() {
        0 => u64::MAX,
        cold => now_secs().saturating_add(cold),
    }
}

/// The CPU side of a copy in the card's memory ([`Card`]): either a D3D12
/// system-memory buffer the GPU reads uploads from, or a plain host heap
/// (ported from vix0e0e/VIctory-LITE, GPL-3.0, `shadow.rs` `CardCpu`): a
/// heap keeps the copy's CPU side out of WDDM's `NON_LOCAL` shared GPU
/// memory, whose segment pressure a 16 GiB host runs into, and the
/// uploaded ranges then go through one shared upload buffer at a time
/// instead.
enum CardCpu {
    /// A D3D12 buffer in system memory, which `Shadow::data` maps.
    Gpu(ID3D12Resource),
    /// Plain host heap of the copy's bytes, which `Shadow::data` points
    /// into. Uploads copy its uploaded ranges into one upload buffer on the
    /// CPU first, as their plan is recorded: no note in `Card::uploading`.
    Cpu(#[allow(dead_code)] Box<[u8]>),
}

/// What a copy in the card's memory ([`cards`]) has beside
/// `Shadow::buffer`, which is in the card's memory then.
///
/// Its CPU side (`staging`, which `Shadow::data` maps or points into)
/// holds title memory as refreshes took it and copy-backs merged it. The
/// card side equals it but where shaders of a submission not copied back
/// yet wrote, once `dirty` has gone up: a refresh leaves those ranges
/// alone (as it leaves a system memory copy's), and so does every other
/// write into the CPU side. So the CPU side over a range a submission
/// declares is the card side's bytes from before its shaders ran, the
/// "before" of the three-way merge, without a snapshot.
struct Card {
    /// The CPU's side: a D3D12 buffer in system memory, or a plain host
    /// heap ([`CardCpu`]).
    staging: CardCpu,
    /// Where the card copies what GPU work wrote, once some did ([`after`]).
    after: std::sync::OnceLock<after::After>,
    /// What the card side lacks of the CPU side, as offsets `[from, to)`:
    /// it goes up before the next submission's lists. Ranges refreshes
    /// copied, and the title's bytes a copy-back's merge kept.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Uploads currently reading the CPU side on the GPU (`CopyBufferRegion`
    /// from a [`CardCpu::Gpu`] side) or on the CPU (the copying into an
    /// upload buffer from a [`CardCpu::Cpu`] side's heap, until the list has
    /// run), as `(host_fence, from, to)` offsets in the copy.
    uploading: Mutex<Vec<(u64, usize, usize)>>,
    /// The work of submissions not copied back yet on this copy.
    parts: Mutex<Vec<Part>>,
    /// The card side's bytes, held against [`card_limits`]' budget.
    bytes: u64,
}

impl Drop for Card {
    fn drop(&mut self) {
        CARD_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// A submission's work on one copy in the card's memory ([`cards_around`]).
struct Part {
    submission: u64,
    /// The slot of its plan ([`CardWork`]).
    slot: usize,
    /// Where the card wrote its pieces' records: the slot's memory, which
    /// stays until the part is done with.
    records: *const u8,
    /// The pieces of the ranges its shaders may write, as offsets `[from,
    /// to)` in the copy (each in one page of title memory), with their
    /// record's index.
    spans: Vec<(usize, usize, u32)>,
}

/// What a copy holds of a page of title memory as the title wrote it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Taken {
    /// The write-watch asking after which the copy took it (0: never).
    asked: u64,
    /// The bytes taken then, as offsets in the page: the page's part in
    /// the buffer, or for a page a refresh took in part, that part.
    from: u32,
    to: u32,
}

impl Taken {
    fn fragmented(self) -> bool {
        self.asked != 0 && self.to == 0
    }

    /// Whether the copy holds the page's bytes `[from, to)` (offsets in the
    /// page) as title memory has them, the page last found written at the
    /// asking `write` (0: never).
    fn holds(&self, from: usize, to: usize, write: u64) -> bool {
        self.asked != 0
            && write <= self.asked
            && self.from as usize <= from
            && to <= self.to as usize
    }

    /// The page's bytes `[from, to)` (offsets in it), taken after the
    /// asking `now`.
    fn new(now: u64, from: usize, to: usize) -> Taken {
        Taken {
            asked: now,
            from: from as u32,
            to: to as u32,
        }
    }
}

/// Most pages have one current interval. Allocate a list only when two
/// views leave a hole in the same watched page.
struct CopiedPages {
    pages: Vec<Taken>,
    fragments: BTreeMap<usize, Vec<(usize, usize)>>,
}

impl CopiedPages {
    fn replace(&mut self, page: usize, taken: Taken) {
        if self.pages[page].fragmented() {
            self.fragments.remove(&page);
        }
        self.pages[page] = taken;
    }

    fn holds(&self, page: usize, from: usize, to: usize, write: u64) -> bool {
        let taken = self.pages[page];
        if taken.fragmented() && write <= taken.asked {
            let runs = &self.fragments[&page];
            let i = runs.partition_point(|&(_, end)| end < to);
            return runs.get(i).is_some_and(|&(a, _)| a <= from);
        }
        taken.holds(from, to, write)
    }

    /// Tell the copy loop which bytes it may skip, then record the union.
    fn cover(
        &mut self,
        page: usize,
        range: (usize, usize),
        now: u64,
        write: u64,
        mut skip: impl FnMut(usize, usize),
    ) {
        let (a, b) = range;
        let taken = self.pages[page];
        if taken.holds(a, b, write) {
            skip(a, b);
            return;
        }
        if taken.asked == 0 || write > taken.asked {
            self.replace(page, Taken::new(now, a, b));
            return;
        }
        if !taken.fragmented() {
            let (lo, hi) = (taken.from as usize, taken.to as usize);
            if a <= hi && lo <= b {
                if a.max(lo) < b.min(hi) {
                    skip(a.max(lo), b.min(hi));
                }
                self.pages[page] = Taken::new(now, a.min(lo), b.max(hi));
                return;
            }
            let pair = [(lo, hi), (a, b)];
            let mut runs = Vec::from(pair);
            runs.sort_unstable();
            self.fragments.insert(page, runs);
            self.pages[page] = Taken::new(now, 0, 0);
            return;
        }
        let runs = self.fragments.get_mut(&page).expect("fragmented page");
        let first = runs.partition_point(|&(_, hi)| hi < a);
        if runs.get(first).is_some_and(|&(lo, hi)| lo <= a && b <= hi) {
            skip(a, b);
            return;
        }
        let count = runs[first..].partition_point(|&(lo, _)| lo <= b);
        let (mut from, mut to) = (a, b);
        for &(lo, hi) in &runs[first..first + count] {
            if a.max(lo) < b.min(hi) {
                skip(a.max(lo), b.min(hi));
            }
            from = from.min(lo);
            to = to.max(hi);
        }
        runs.splice(first..first + count, [(from, to)]);
        if runs.len() == 1 {
            self.replace(page, Taken::new(now, from, to));
        } else {
            self.pages[page].asked = now;
        }
    }
}

/// A range of a copy that GPU work in flight writes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Busy {
    writer: u64,
    /// The submission ([`submission`]).
    submission: u64,
    /// Title addresses `[from, to)`.
    from: usize,
    to: usize,
    /// Its shaders write it (else a buffer copy does).
    shaders: bool,
}

/// A copy's snapshots: those of submissions not finished yet, and the
/// mirrors that served earlier ones.
#[derive(Default)]
struct Snapshots {
    live: Vec<Before>,
    /// Mirrors kept for good, for the next snapshots of the copy: their
    /// pages are touched already, so a snapshot there takes no page fault.
    /// Before, each snapshot took fresh memory from a pool of 16 buffers
    /// that freed the rest, and merged its pieces into new buffers as later
    /// ranges overlapped them: 76.5 ms and about 74 000 page faults a world
    /// frame (docs/analysis/30fps.md §4.1).
    spare: Vec<Mirror>,
}

/// Memory of a copy's size that holds a snapshot's bytes at their offsets in
/// the copy, kept for good.
struct Mirror {
    bytes: Box<[u8]>,
    versions: Vec<u64>,
    /// The 4 KiB pages of `bytes` snapshots wrote, a bit each, and how many
    /// ([`MIRRORS_WRITTEN`]).
    written: Vec<u64>,
    pages: u64,
}

/// The pages of memory that [`MIRRORS_WRITTEN`] counts.
const MIRROR_PAGE: usize = 4 << 10;

/// The most spare snapshot mirrors a copy keeps ([`Snapshots::spare`]):
/// submissions in flight overlap a little, and a copy may snapshot twice
/// again before a mirror comes back; more would hold the copy's bytes a
/// second time for nothing.
const SPARE_MIRRORS: usize = 2;

impl Mirror {
    fn new(len: usize) -> Mirror {
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Mirrors, 1);
            add(C::MirrorBytes, len as u64);
        }
        MIRRORS.fetch_add(len as u64, Ordering::Relaxed);
        Mirror {
            bytes: vec![0; len].into_boxed_slice(),
            versions: Vec::new(),
            written: vec![0; len.div_ceil(MIRROR_PAGE).div_ceil(64)],
            pages: 0,
        }
    }

    /// Notes that a snapshot wrote offsets `[from, to)`.
    fn note_written(&mut self, from: usize, to: usize) {
        if to <= from {
            return;
        }
        let mut new = 0;
        for page in from / MIRROR_PAGE..=(to - 1) / MIRROR_PAGE {
            let (word, bit) = (page / 64, 1u64 << (page % 64));
            if let Some(w) = self.written.get_mut(word)
                && *w & bit == 0
            {
                *w |= bit;
                new += 1;
            }
        }
        if new > 0 {
            self.pages += new;
            MIRRORS_WRITTEN.fetch_add(new * MIRROR_PAGE as u64, Ordering::Relaxed);
        }
    }
}

impl Drop for Mirror {
    fn drop(&mut self) {
        MIRRORS.fetch_sub(self.bytes.len() as u64, Ordering::Relaxed);
        MIRRORS_WRITTEN.fetch_sub(self.pages * MIRROR_PAGE as u64, Ordering::Relaxed);
    }
}

/// The bytes of all snapshot mirrors held (for the copystat line).
pub(crate) static MIRRORS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Of [`MIRRORS`], the 4 KiB pages snapshots wrote (for the memory line):
/// what of a mirror's commit holds memory once touched.
pub(crate) static MIRRORS_WRITTEN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Whether a finished snapshot leaves its mirror to the copy's next ones:
/// unless `XTP_SNAPSHOT_MIRRORS=0`, which gives each snapshot fresh memory
/// as before (without the old pool's merges), to time the two.
/// `XTP_SNAPSHOT_MIRRORS=ab[:<lines>]` (diagnostics) alternates them within
/// one run, switching every `<lines>` copystat lines (3 by default; kept
/// first), each line measuring one way ([`mirror_phase`]).
pub(crate) fn mirrors_kept() -> bool {
    mirror_setting();
    !FRESH.load(Ordering::Relaxed)
}

/// Each snapshot in fresh memory (`XTP_SNAPSHOT_MIRRORS=0`, or this phase
/// of an A/B run).
static FRESH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `XTP_SNAPSHOT_MIRRORS`, read once: the lines of an A/B phase (0: no A/B).
fn mirror_setting() -> usize {
    static SETTING: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| {
        let value = std::env::var("XTP_SNAPSHOT_MIRRORS").unwrap_or_default();
        let value = value.trim();
        let lines = match value.split_once(':') {
            _ if value == "0" => {
                FRESH.store(true, Ordering::Relaxed);
                0
            }
            Some(("ab", n)) => n.trim().parse().unwrap_or(3).max(1),
            None if value == "ab" => 3,
            _ => 0,
        };
        if lines > 0 || value == "0" {
            tracing::info!(value, "snapshot mirrors");
        }
        lines
    })
}

/// For the copystat line, once per line: how the line's snapshots were
/// made (`kept`, `fresh`, the line's place in its A/B phase), then the next
/// line's way.
#[cfg(feature = "diagnostics")]
pub(crate) fn mirror_phase() -> String {
    static LINE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let lines = mirror_setting();
    let way = if mirrors_kept() { "kept" } else { "fresh" };
    if lines == 0 {
        return way.into();
    }
    let line = LINE.fetch_add(1, Ordering::Relaxed);
    let place = line % lines;
    if place + 1 == lines {
        FRESH.store((line / lines).is_multiple_of(2), Ordering::Relaxed);
    }
    format!("{way}, A/B line {} of {lines}", place + 1)
}

/// A submission's snapshot of a copy ([`Shadow::writing`]).
struct Before {
    submission: u64,
    /// The snapshot's bytes, each at its offset in the copy.
    mirror: Mirror,
    /// The offsets taken, as sorted ranges that neither overlap nor touch.
    /// They cover the ranges the submission declared, not the gaps between
    /// them (a refresh may change a gap before a later declaration covers
    /// it). A copy-back makes what it put back equal to the copy
    /// ([`Shadow::put_back`]).
    taken: Vec<(usize, usize)>,
    /// Title pages a copy-back of the submission put back only in part
    /// (its range did not cover them whole), for a later one that covers
    /// them whole to note current ([`Shadow::mark_current`]).
    partial: Vec<usize>,
}

impl Before {
    /// Covers the copy's `[from, to)` (offsets): bytes this submission took
    /// already keep their value (the copy is unchanged there since, nothing
    /// refreshes a busy range), the rest is taken from `host` now, each
    /// byte once. Returns the bytes taken now.
    #[cfg(test)]
    fn cover<'a>(
        &mut self,
        from: usize,
        to: usize,
        host: impl Fn(usize, usize) -> &'a [u8],
    ) -> usize {
        self.cover_gaps(from, to, |mirror, a, b| {
            mirror.bytes[a..b].copy_from_slice(host(a, b));
            b - a
        })
    }

    fn cover_gaps(
        &mut self,
        from: usize,
        to: usize,
        mut take: impl FnMut(&mut Mirror, usize, usize) -> usize,
    ) -> usize {
        // The ranges taken that overlap or touch `[from, to)`.
        let first = self.taken.partition_point(|&(_, end)| end < from);
        let last = first
            + self.taken[first..]
                .iter()
                .take_while(|&&(at, _)| at <= to)
                .count();
        let (mut at, mut took) = (from, 0);
        for &(a, end) in &self.taken[first..last] {
            if at < a {
                took += take(&mut self.mirror, at, a);
                self.mirror.note_written(at, a);
            }
            at = at.max(end);
        }
        if at < to {
            took += take(&mut self.mirror, at, to);
            self.mirror.note_written(at, to);
        }
        let start = match self.taken.get(first) {
            Some(&(a, _)) if first < last => a.min(from),
            _ => from,
        };
        let end = self.taken[first..last]
            .last()
            .map_or(to, |&(_, end)| end.max(to));
        self.taken.splice(first..last, [(start, end)]);
        took
    }

    /// The snapshot's bytes of `[from, to)` (offsets), if it took them.
    fn bytes(&mut self, from: usize, to: usize) -> Option<&mut [u8]> {
        self.has_bytes(from, to)
            .then(|| &mut self.mirror.bytes[from..to])
    }

    /// Whether the snapshot covers `[from, to)` (offsets).
    fn has_bytes(&self, from: usize, to: usize) -> bool {
        let i = self.taken.partition_point(|&(_, end)| end < to);
        self.taken
            .get(i)
            .is_some_and(|&(at, end)| at <= from && to <= end)
    }
}

/// Numbers the host's submissions, for what they leave in the copies until
/// they finish (snapshots, busy ranges).
static SUBMISSIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new submission's number (higher than any before), taken as its
/// preparation starts. Every 64th one sweeps the cold loose windows
/// ([`evict_cold`]) and the cold copies of registered buffers
/// ([`evict_cold_buffers`]).
pub(crate) fn submission() -> u64 {
    let now = SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1;
    if now.is_multiple_of(SWEEP_EVERY) {
        evict_cold(now);
        evict_cold_buffers(now);
    }
    now
}

/// Sweeps the cold loose windows ([`evict_cold`]) and the cold copies of
/// registered buffers ([`evict_cold_buffers`]) every this many submissions.
const SWEEP_EVERY: u64 = 64;

/// The least a set `XTP_SHADOW_COLD_FRAMES` may ask, so that a typo does
/// not evict a window every other submission.
const MIN_COLD: u64 = 16;

/// The submissions a copy is left alone for, once per process:
/// `XTP_SHADOW_COLD_FRAMES` or 600 (about 10 s of frames at 60 fps); `0`
/// turns eviction off.
fn cold_frames() -> u64 {
    static COLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *COLD.get_or_init(|| {
        std::env::var("XTP_SHADOW_COLD_FRAMES")
            .ok()
            .and_then(|asked| asked.parse::<u64>().ok())
            .map_or(600, |cold| if cold == 0 { 0 } else { cold.max(MIN_COLD) })
    })
}

/// The least a set `XTP_SHADOW_COLD_SECS` may ask, for the same reason.
const MIN_COLD_SECS: u64 = 5;

/// Seconds a copy must go untouched before warm spare-mirror trimming
/// may drop its spare mirrors: copies in active use keep theirs even
/// when [`mirror_budget`] is exceeded.
const WARM_GRACE_SECS: u64 = 2;

/// The seconds a copy is left unused before the sweeps may drop it, once
/// per process: `XTP_SHADOW_COLD_SECS` or 12; `0` turns the time test off.
/// Submissions alone stretch with a low frame rate (600 of them are ten
/// seconds at 60 fps, three minutes at 3): a title that streams its world
/// keeps every window it ever asked for until then, and the paging that
/// memory brings on a 16 GiB host slows the frames further.
fn cold_secs() -> u64 {
    static COLD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *COLD.get_or_init(|| {
        std::env::var("XTP_SHADOW_COLD_SECS")
            .ok()
            .and_then(|asked| asked.parse::<u64>().ok())
            .map_or(12, |cold| {
                if cold == 0 {
                    0
                } else {
                    cold.max(MIN_COLD_SECS)
                }
            })
    })
}

/// The most bytes the loose windows may hold at once, once per process:
/// `XTP_LOOSE_BUDGET_MB` or 896; `0` turns the budget off. Past it, the
/// sweeps and every window made drop the least recently touched lone
/// windows however warm they are ([`trim_loose_locked`]): a world's
/// lookups wander, and windows left behind push a 16 GiB host into paging
/// that costs more than the copies they save. Windows a list or a pending
/// submission still holds are not the budget's to free, but their bytes
/// count toward it, so that a world whose views pin windows past the
/// budget (a host heap's listing keeps the copies its views named,
/// `descriptor::host`) does not hold windows without end beside it.
fn loose_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("XTP_LOOSE_BUDGET_MB")
            .ok()
            .and_then(|asked| asked.parse::<u64>().ok())
            .unwrap_or(896)
            << 20
    })
}

/// Whether `shadow` has gone unused for [`cold_frames()`] submissions or
/// [`cold_secs()`] seconds (`now`: the submission's number, `secs`: the
/// time of the sweep). A window never looked up is as cold as it gets.
/// A setting of `0` turns its test off, so that a budget alone (or the
/// time test alone) still sweeps.
fn is_cold(shadow: &Shadow, now: u64, secs: u64) -> bool {
    let frames = cold_frames();
    let last = shadow.looked[0].load(Ordering::Relaxed);
    (frames != 0 && (last == 0 || now.saturating_sub(last) >= frames))
        || (cold_secs() != 0 && secs >= shadow.cold_at.load(Ordering::Relaxed))
}

/// Whether any of the sweeps' tests is on (the time test, the submission
/// count, the loose budget): none, and there is nothing to sweep.
fn any_sweep_on() -> bool {
    cold_frames() != 0 || cold_secs() != 0 || loose_budget() != 0
}

/// Drops the lone loose windows ([`loose`]) the cold tests and
/// [`loose_budget`] ask for, under `LOOSE`'s lock, which the caller holds:
/// the cold ones ([`is_cold`]) first, then the least recently touched warm
/// ones while the bytes of all the windows together are past the budget.
///
/// The budget counts the pinned windows too, but the warm trim is limited
/// to a fourth of the budget a sweep: past that, a population pinned for
/// good (a host heap's listing holds the copies its views named) would
/// have every sweep drop every lone window whatever it was looked up at,
/// and the world's next lookup copied each again — 1,316 windows and
/// 1,400 MiB a run at a 512 MiB budget once, the paging of which slowed
/// every read of title memory. A fourth of the budget a sweep bounds that
/// re-copying while the total still comes down to the budget, and a
/// look-up that finds a covering window still in the map ([`loose`]) is
/// served by it without a copy at all. Windows a list or a pending
/// submission still holds ([`Arc::strong_count`] above 1) are never the
/// sweep's to free: a sole owner in [`LOOSE`] is in no flight anywhere,
/// on the GPU included. Returns the dropped windows, for the caller to
/// release with the lock let go (a `Shadow` frees a GPU resource).
fn trim_loose_locked(
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    now: u64,
    secs: u64,
) -> Vec<Arc<Shadow>> {
    if !any_sweep_on() {
        return Vec::new();
    }
    let budget = loose_budget();
    // The bytes of all the windows: the budget's measure ([`loose_budget`]).
    let mut total: u64 = map.values().map(|shadow| shadow.len).sum();
    let mut lone: Vec<(bool, u64, (u64, u64), u64)> = map
        .iter()
        .filter(|(_, shadow)| Arc::strong_count(shadow) == 1)
        .map(|(key, shadow)| {
            (
                is_cold(shadow, now, secs),
                shadow.cold_at.load(Ordering::Relaxed),
                *key,
                shadow.len,
            )
        })
        .collect();
    // Cold ones first, then by the time of the last use, so a budget past
    // trims the least recently touched.
    lone.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out = Vec::new();
    // The most bytes of warm lone windows a sweep gives up (a fourth of the
    // budget): the re-copying a population pinned past the budget costs is
    // bounded at this a sweep ([`trim_loose_locked`]'s doc).
    let warm_cap = budget / 4;
    let mut warm = 0;
    for (is_cold, _, key, len) in lone {
        if !is_cold && (budget == 0 || total <= budget || warm >= warm_cap) {
            break;
        }
        if let Some(shadow) = map.remove(&key) {
            total = total.saturating_sub(len);
            if !is_cold {
                warm += len;
            }
            out.push(shadow);
        }
    }
    out
}

/// Drops the loose windows ([`loose`]) nothing has looked up for
/// `cold_frames()` submissions or `cold_secs()` seconds and that nothing
/// else holds: no list step or pending submission keeps a window's `Arc`
/// then (each is released once its submission has finished on the host
/// fence), so a sole owner in [`LOOSE`] is in no flight anywhere, on the
/// GPU included. A window asked for again is copied again from title
/// memory; its write-watch restarts empty, as if it had just been made.
///
/// The spare snapshot mirrors of the cold windows that stay (pinned ones,
/// which [`trim_loose_locked`] cannot drop) go too: a window nobody writes
/// through is far from snapshotting, and a mirror made again costs only
/// its first taking's page faults ([`Shadow::trim_spare_mirrors`]). Past
/// [`mirror_budget`], the coldest non-recent windows' spare mirrors go as
/// well ([`trim_spare_mirrors_to_budget`]).
///
/// Past [`loose_budget`]'s memory, the least recently touched lone windows
/// go too, however warm ([`trim_loose_locked`]).
fn evict_cold(now: u64) {
    if !any_sweep_on() && mirror_budget() == 0 {
        return;
    }
    let secs = now_secs();
    let over_mirrors = mirror_budget() != 0 && MIRRORS.load(Ordering::Relaxed) > mirror_budget();
    let (dropped, cold, all) = {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let dropped = trim_loose_locked(&mut map, now, secs);
        // Cloned with the map's lock held, their mirrors trimmed with it
        // let go (the mirrors sit behind the copy's own lock).
        let cold: Vec<Arc<Shadow>> = map
            .values()
            .filter(|shadow| is_cold(shadow, now, secs))
            .cloned()
            .collect();
        let all: Vec<Arc<Shadow>> = if over_mirrors {
            map.values().cloned().collect()
        } else {
            Vec::new()
        };
        (dropped, cold, all)
    };
    if !dropped.is_empty() {
        tracing::debug!(
            windows = dropped.len(),
            mib = dropped.iter().map(|s| s.len).sum::<u64>() >> 20,
            "cold loose windows evicted"
        );
    }
    // Dropped with the lock released: a `Shadow` frees a GPU resource.
    drop(dropped);
    for shadow in &cold {
        shadow.trim_spare_mirrors();
    }
    trim_spare_mirrors_to_budget(&all, secs);
}

/// Whether `shadow` was touched within [`WARM_GRACE_SECS`]: such copies
/// keep their spare snapshot mirrors even when [`mirror_budget`] is
/// exceeded, so active snapshots never thrash.
fn recently_touched(shadow: &Shadow, secs: u64) -> bool {
    let cold = cold_secs();
    if cold == 0 {
        return false;
    }
    let touched = shadow.cold_at.load(Ordering::Relaxed).saturating_sub(cold);
    secs < touched.saturating_add(WARM_GRACE_SECS)
}

/// The most bytes all snapshot mirrors may hold together, once per
/// process: `XTP_MIRROR_BUDGET_MB` or 512; `0` turns the budget off. Past
/// it, the sweeps drop the spare mirrors of the coldest non-recent copies
/// ([`trim_spare_mirrors_to_budget`]): live snapshots and recently
/// touched copies always keep theirs.
fn mirror_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("XTP_MIRROR_BUDGET_MB")
            .ok()
            .and_then(|asked| asked.parse::<u64>().ok())
            .unwrap_or(512)
            << 20
    })
}

/// Drops the spare snapshot mirrors of the coldest non-recent copies in
/// `shadows` while [`MIRRORS`] holds past `budget` (live snapshots keep
/// theirs). If still past `budget`, trims excess spare mirrors (beyond one)
/// from recently touched copies, coldest first.
fn trim_spare_mirrors_past(shadows: &[Arc<Shadow>], budget: u64, secs: u64) {
    if MIRRORS.load(Ordering::Relaxed) <= budget {
        return;
    }
    let mut ordered: Vec<&Arc<Shadow>> = shadows.iter().collect();
    ordered.sort_by_key(|shadow| shadow.cold_at.load(Ordering::Relaxed));
    for shadow in ordered
        .iter()
        .copied()
        .filter(|shadow| !recently_touched(shadow, secs))
    {
        if MIRRORS.load(Ordering::Relaxed) <= budget {
            return;
        }
        shadow.trim_spare_mirrors();
    }
    for shadow in ordered {
        if MIRRORS.load(Ordering::Relaxed) <= budget {
            return;
        }
        shadow.trim_excess_spare_mirrors();
    }
}

fn trim_spare_mirrors_to_budget(shadows: &[Arc<Shadow>], secs: u64) {
    let budget = mirror_budget();
    if budget == 0 || shadows.is_empty() {
        return;
    }
    trim_spare_mirrors_past(shadows, budget, secs);
}

/// The most bytes the copies of registered buffers ([`find`]) may hold at
/// once, once per process: `XTP_BUFFER_BUDGET_MB` or 640; `0` turns the
/// budget off, leaving their eviction to the cold tests alone. Past it,
/// the sweeps and every copy made drop the least recently touched lone
/// copies however warm they are, bounded per call as
/// [`trim_loose_locked`] bounds warm trim.
fn buffer_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("XTP_BUFFER_BUDGET_MB")
            .ok()
            .and_then(|asked| asked.parse::<u64>().ok())
            .unwrap_or(640)
            << 20
    })
}

/// [`trim_loose_locked`] for the copies of registered buffers
/// ([`buffers`]): the cold lone ones ([`is_cold`]) first, then the least
/// recently touched warm ones while the bytes of the lone copies alone are
/// past [`buffer_budget`] (up to a fourth of the budget per call); the
/// cold tests alone when no budget is set. Returns the dropped copies,
/// for the caller to release with the table's lock let go (a `Shadow`
/// frees a GPU resource).
fn trim_buffers_locked(
    entries: &mut BTreeMap<(u64, usize), Entry>,
    now: u64,
    secs: u64,
) -> Vec<Arc<Shadow>> {
    let budget = buffer_budget();
    if cold_frames() == 0 && cold_secs() == 0 && budget == 0 {
        return Vec::new();
    }
    let mut lone: Vec<(bool, u64, (u64, usize), u64)> = entries
        .iter()
        .filter_map(|(key, entry)| {
            let shadow = entry.shadow.as_ref()?;
            (Arc::strong_count(shadow) == 1).then(|| {
                (
                    is_cold(shadow, now, secs),
                    shadow.cold_at.load(Ordering::Relaxed),
                    *key,
                    shadow.len,
                )
            })
        })
        .collect();
    lone.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut held: u64 = lone.iter().map(|&(.., len)| len).sum();
    let mut out = Vec::new();
    let warm_cap = budget / 4;
    let mut warm = 0;
    for (is_cold, _, key, len) in lone {
        if !is_cold && (budget == 0 || held <= budget || warm >= warm_cap) {
            break;
        }
        if let Some(entry) = entries.get_mut(&key)
            && let Some(shadow) = entry.shadow.take()
        {
            held -= len;
            if !is_cold {
                warm += len;
            }
            out.push(shadow);
        }
    }
    out
}

/// Drops the copies of registered buffers ([`buffers`]) gone unused for
/// [`cold_frames()`] submissions or [`cold_secs()`] seconds and that
/// nothing else holds, as [`evict_cold`] does for the loose windows: a
/// title's buffers are copied on first use and stay in the table until it
/// releases them, so the copies of buffers it streams past hold their
/// memory (and a carded copy's budget, [`CARD_BYTES`]) for nothing. A copy
/// asked for again is made again, as on first use. Past
/// [`buffer_budget`]'s memory, the least recently touched lone copies go
/// too, however warm they are. Cold pinned copies also drop their spare
/// snapshot mirrors, and past [`mirror_budget`] the coldest non-recent
/// copies drop theirs.
fn evict_cold_buffers(now: u64) {
    let secs = now_secs();
    let over_mirrors = mirror_budget() != 0 && MIRRORS.load(Ordering::Relaxed) > mirror_budget();
    let (dropped, cold, all) = {
        let mut map = buffers();
        let dropped = trim_buffers_locked(&mut map.entries, now, secs);
        let cold: Vec<Arc<Shadow>> = map
            .entries
            .values()
            .filter_map(|e| e.shadow.as_ref())
            .filter(|shadow| is_cold(shadow, now, secs))
            .cloned()
            .collect();
        let all: Vec<Arc<Shadow>> = if over_mirrors {
            map.entries
                .values()
                .filter_map(|e| e.shadow.as_ref())
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        (dropped, cold, all)
    };
    if !dropped.is_empty() {
        tracing::debug!(
            copies = dropped.len(),
            mib = dropped.iter().map(|s| s.len).sum::<u64>() >> 20,
            "cold buffer copies trimmed"
        );
    }
    // Dropped with the lock released: a `Shadow` frees a GPU resource.
    drop(dropped);
    for shadow in &cold {
        shadow.trim_spare_mirrors();
    }
    trim_spare_mirrors_to_budget(&all, secs);
}

const NOT_WATCHED: u8 = 2;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written by the submitting thread, and by the thread finishing an earlier
// submission only in ranges that one's GPU work wrote (which the submitting
// thread leaves alone until it has finished: `host::Batch::settle`).
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        self.note_refreshed(address, len);
        list.defer_refresh(self, address as usize, len as usize);
    }

    fn new(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        card: Option<Card>,
    ) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(CopiedPages {
                pages: vec![Taken::default(); pages as usize],
                fragments: BTreeMap::new(),
            }),
            watched: AtomicU8::new(0),
            busy: Mutex::default(),
            gpu_written: AtomicBool::new(false),
            before: RwLock::default(),
            versions: if crate::readmap::enabled() {
                (0..pages)
                    .map(|_| std::sync::atomic::AtomicU64::new(1))
                    .collect()
            } else {
                Vec::new()
            },
            #[cfg(any(test, feature = "diagnostics"))]
            kind: AtomicU8::new(0),
            card,
            looked: [
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(u64::MAX),
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
                std::sync::atomic::AtomicU64::new(0),
            ],
            cold_at: std::sync::atomic::AtomicU64::new(cold_at_now()),
        }
    }

    /// Notes the 64 KiB blocks a refresh of `len` bytes at `address` takes
    /// ([`loose_use`]).
    fn note_refreshed(&self, address: u64, len: u64) {
        self.cold_at.store(cold_at_now(), Ordering::Relaxed);
        // Below the copy: nothing of it (callers never ask so; a count is no
        // reason to panic).
        let Some(from) = address.checked_sub(self.start) else {
            return;
        };
        let mask = block_mask(from, from.saturating_add(len));
        let blocks = &self.looked[4];
        if blocks.load(Ordering::Relaxed) & mask != mask {
            blocks.fetch_or(mask, Ordering::Relaxed);
        }
    }

    /// Notes a lookup of `[address, end)` in a window copy: the submission
    /// numbers ([`submission`]), the offsets reached and the 64 KiB blocks
    /// touched. Read first, so that recording threads looking up the same
    /// window share its cache line.
    fn note_lookup(&self, address: u64, end: u64) {
        let now = SUBMISSIONS.load(Ordering::Relaxed);
        self.cold_at.store(cold_at_now(), Ordering::Relaxed);
        let [last, low, high, blocks, _] = &self.looked;
        if last.load(Ordering::Relaxed) != now {
            last.store(now, Ordering::Relaxed);
        }
        // Below the copy: nothing more to note (`loose` and `existing` look
        // up windows holding the address).
        let Some(from) = address.checked_sub(self.start) else {
            return;
        };
        let to = end.saturating_sub(self.start).min(self.len);
        if from < low.load(Ordering::Relaxed) {
            low.fetch_min(from, Ordering::Relaxed);
        }
        if to > high.load(Ordering::Relaxed) {
            high.fetch_max(to, Ordering::Relaxed);
        }
        let mask = block_mask(from, to);
        if blocks.load(Ordering::Relaxed) & mask != mask {
            blocks.fetch_or(mask, Ordering::Relaxed);
        }
    }

    /// Whether the copy is in the card's memory ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Whether the title memory at `at` (in the buffer) is a view of
    /// physical pages, which the guard of view memory keeps read-only
    /// ([`census`]). Asked of the system once per copy: a query in a big
    /// view walks its page tables to the region's end.
    #[cfg(any(test, feature = "diagnostics"))]
    fn census_view(&self, at: usize) -> bool {
        use windows_sys::Win32::System::Memory::{
            MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        let kind = match self.kind.load(Ordering::Relaxed) {
            0 => {
                // SAFETY: plain data filled in by the query.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
                let kind = if n != 0 && info.Type == MEM_MAPPED {
                    1
                } else {
                    2
                };
                self.kind.store(kind, Ordering::Relaxed);
                kind
            }
            kind => kind,
        };
        kind == 1
    }

    fn busy(&self) -> std::sync::MutexGuard<'_, Vec<Busy>> {
        self.busy.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (
            from - start,
            address.saturating_add(len).clamp(from, end) - start,
        )
    }

    /// Notes GPU work declared for this copy ([`HostList::defer_gpu_write`],
    /// [`HostList::defer_gpu_copy`], [`HostList::count_gpu_write`]): no
    /// range of it is ever provably the title memory's own again
    /// ([`Self::unchanged`]), since a declared write may still be waiting
    /// in a list to run.
    pub(crate) fn note_gpu_written(&self) {
        self.gpu_written.store(true, Ordering::Relaxed);
    }

    /// Whether the copy's bytes in `[address, address + len)` are still the
    /// title memory's own: what a build of the same address would read
    /// again ([`crate::rt::refit`]). A range not wholly inside the copy,
    /// one GPU work has written or will write (declared, in flight or
    /// awaiting its copy back), or whose title memory cannot be read, is
    /// not: the caller then builds or refits, never skips.
    pub(crate) fn unchanged(&self, address: u64, len: u64) -> bool {
        if address < self.start || len > self.left(address) {
            return false;
        }
        let (from, to) = (address as usize, address as usize + len as usize);
        if self.gpu_written.load(Ordering::Relaxed) {
            return false;
        }
        if self.busy().iter().any(|b| b.from < to && from < b.to) {
            return false;
        }
        let from = from - self.start as usize;
        // SAFETY: `from..from + len` lies inside the copy's bytes.
        let copy = unsafe { std::slice::from_raw_parts(self.data.add(from), len as usize) };
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(len as usize, 0);
            // The title's own bytes now: a CPU write of the title's is in
            // them as it happens, and a GPU write of ours reaches them at
            // its copy back, which the busy check rules out here.
            read_whole(address as usize, title) && !crate::compare::differ(copy, title)
        })
    }

    /// The u64 the copy holds at `address`: none if its 8 bytes are not
    /// wholly inside the copy.
    pub(crate) fn word(&self, address: u64) -> Option<u64> {
        if address < self.start || self.left(address) < 8 {
            return None;
        }
        let from = (address - self.start) as usize;
        // SAFETY: `from..from + 8` lies inside the copy's bytes.
        let bytes = unsafe { std::slice::from_raw_parts(self.data.add(from), 8) };
        Some(u64::from_le_bytes(bytes.try_into().unwrap()))
    }

    /// Hashes the copy's bytes in `[address, address + len)`, a word at a
    /// time: what a build at the same address reads again, it reads again
    /// unchanged. A range not wholly inside the copy hashes to nothing,
    /// like one with no copy.
    pub(crate) fn hash(&self, address: u64, len: u64) -> Option<u64> {
        if address < self.start || len > self.left(address) {
            return None;
        }
        let from = (address - self.start) as usize;
        // SAFETY: `from..from + len` lies inside the copy's `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(self.data.add(from), len as usize) };
        // SAFETY: `align_to` returns slices of the same bytes, just split at
        // the alignment, and none of them outlives `bytes`.
        let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for word in words {
            hash = (hash ^ word.to_le()).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        for &byte in head.iter().chain(tail) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        Some(hash)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: in a copy in system memory, what shaders wrote is found by
    /// keeping the range's bytes before the submission (a copy per declared
    /// range and submission); a copy in the card's memory finds it on the
    /// card ([`cards_around`]), with no copy. Big buffers only
    /// ([`card_limits`]): smaller ones and loose memory keep the snapshot.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At the preparation of `submission`, after the range's refresh: its
    /// shaders write this range. Its bytes are kept to tell later what the
    /// GPU wrote: one snapshot per copy and submission (submissions in
    /// flight each need the bytes from before their own GPU work: one
    /// snapshot shared by them gave a later one bytes from before an
    /// earlier one, which lost GPU writes and undid title writes), grown to
    /// cover every range the submission declares (the world declares
    /// overlapping views of its 174 MB heap dozens of times), each byte
    /// taken once, in a mirror of the copy kept for good ([`Snapshots`]: no
    /// fresh memory, so no page faults once the mirrors are warm).
    #[cfg(test)]
    pub(crate) fn writing(&self, submission: u64, address: usize, len: usize) {
        self.writing_by(submission, address, len, 0);
    }

    pub(crate) fn writing_by(&self, submission: u64, address: usize, len: usize, writer: u64) {
        self.busy().push(Busy {
            writer,
            submission,
            from: address,
            to: address + len,
            shaders: true,
        });
        if self.card.is_some() {
            // The card tells what its shaders wrote ([`cards_around`]),
            // from its CPU side, which nothing changes there meanwhile.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::CardDeclared, 1);
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let mut snapshots = self.before.write().unwrap_or_else(|e| e.into_inner());
        let Snapshots { live, spare } = &mut *snapshots;
        let i = match live.iter().position(|b| b.submission == submission) {
            Some(i) => i,
            None => {
                let mirror = spare
                    .pop()
                    .unwrap_or_else(|| Mirror::new(self.len as usize));
                live.push(Before {
                    submission,
                    mirror,
                    taken: Vec::new(),
                    partial: Vec::new(),
                });
                live.len() - 1
            }
        };
        let wide = snapshot_wide() && !crate::workers::in_wide();
        let _took = live[i].cover_gaps(from, to, |mirror, a, b| {
            self.snapshot_gap(mirror, a, b, wide)
        });
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Snapshots, 1);
            add(C::SnapshotBytes, _took as u64);
            add(C::SnapshotUs, started.elapsed().as_micros() as u64);
        }
    }

    fn snapshot_gap(&self, mirror: &mut Mirror, a: usize, b: usize, wide: bool) -> usize {
        if a >= b {
            return 0;
        }
        let start = self.start as usize;
        if self.versions.is_empty() {
            let src_base = self.data as usize;
            let dst_base = mirror.bytes.as_mut_ptr() as usize;
            if wide && b - a >= WIDE_COPY_MIN {
                let chunks = page_chunk_count(start + a, start + b);
                crate::workers::each_wide(chunks, &|idx| {
                    let (lo, hi) = page_chunk_bounds(start + a, start + b, idx);
                    let (c_from, c_to) = (lo - start, hi - start);
                    // SAFETY: `self.data` is read-only over `[a, b)` during snapshotting
                    // and each chunk `[c_from, c_to)` is disjoint inside `mirror.bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (src_base as *const u8).add(c_from),
                            (dst_base as *mut u8).add(c_from),
                            c_to - c_from,
                        );
                    }
                });
            } else {
                // SAFETY: `self.data` and `mirror.bytes` both cover `[a, b)`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.data.add(a),
                        mirror.bytes.as_mut_ptr().add(a),
                        b - a,
                    );
                }
            }
            return b - a;
        }
        mirror.versions.resize(self.versions.len(), 0);
        let shadow_len = self.len as usize;
        if wide && b - a >= WIDE_COPY_MIN {
            let chunks = page_chunk_count(start + a, start + b);
            let copied = AtomicUsize::new(0);
            let src_base = self.data as usize;
            let dst_base = mirror.bytes.as_mut_ptr() as usize;
            let mirror_versions_base = mirror.versions.as_mut_ptr() as usize;
            let version_count = mirror.versions.len();
            crate::workers::each_wide(chunks, &|idx| {
                let (lo, hi) = page_chunk_bounds(start + a, start + b, idx);
                let (c_from, c_to) = (lo - start, hi - start);
                // SAFETY: chunks partition `[a, b)` on page boundaries with disjoint
                // writes to `mirror.bytes` and disjoint whole-page writes to
                // `mirror.versions`; `self.data` and `self.versions` are shared
                // read-only.
                let mine = unsafe {
                    let mirror_versions = std::slice::from_raw_parts_mut(
                        mirror_versions_base as *mut u64,
                        version_count,
                    );
                    snapshot_versioned_run(
                        start,
                        shadow_len,
                        src_base as *const u8,
                        dst_base as *mut u8,
                        &self.versions,
                        mirror_versions,
                        c_from,
                        c_to,
                    )
                };
                copied.fetch_add(mine, Ordering::Relaxed);
            });
            return copied.into_inner();
        }
        // SAFETY: `[a, b)` lies inside both `self.data` and `mirror.bytes`.
        unsafe {
            snapshot_versioned_run(
                start,
                shadow_len,
                self.data,
                mirror.bytes.as_mut_ptr(),
                &self.versions,
                &mut mirror.versions,
                a,
                b,
            )
        }
    }

    pub(crate) fn invalidate_mirror(&self, address: usize, len: usize) {
        if self.versions.is_empty() || len == 0 {
            return;
        }
        let base = self.start as usize / PAGE;
        for page in address / PAGE..(address + len).div_ceil(PAGE) {
            self.versions[page - base].fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Drops the copy's spare snapshot mirrors ([`Snapshots::spare`]): the
    /// memory of the next snapshots, which a cold copy does not need until
    /// it is used again ([`evict_cold`]; a mirror made again costs only its
    /// first taking's page faults). The live snapshots' mirrors keep.
    fn trim_spare_mirrors(&self) {
        self.before
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .spare
            .clear();
    }

    /// Drops any spare snapshot mirrors beyond the first, keeping one warm
    /// mirror for active copies when [`mirror_budget`] is exceeded.
    fn trim_excess_spare_mirrors(&self) {
        let mut before = self.before.write().unwrap_or_else(|e| e.into_inner());
        while before.spare.len() > 1 {
            before.spare.remove(0);
        }
    }

    /// At the preparation of `submission`: a buffer copy it records on the
    /// GPU writes `[address, address + len)` of the copy, which refreshes
    /// leave alone until [`Shadow::write_back`] has put it in title memory.
    pub(crate) fn copying(&self, submission: u64, address: usize, len: usize) {
        self.invalidate_mirror(address, len);
        self.busy().push(Busy {
            writer: 0,
            submission,
            from: address,
            to: address + len,
            shaders: false,
        });
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). The title keeps
    /// writing while this runs (on the completion thread), so only the runs
    /// of bytes the GPU changed are written, not the pieces around them.
    ///
    /// Each byte goes back once per submission, whatever ranges over it
    /// the submission declared and in whatever order they come back: what
    /// a copy-back put back is in the snapshot after it ([`Shadow::put_back`]),
    /// so another range over it finds nothing the GPU changed there. (Before,
    /// a second range over bytes the first had taken from the title took
    /// them for the GPU's, and wrote them over what the title wrote since.
    /// The host merges the ranges of a submission that overlap or touch.)
    /// `[address, address + len)` covers whole ranges the submission
    /// declared: they are done with once it is back. Returns the bytes
    /// written.
    pub(crate) fn copy_back(&self, submission: u64, address: usize, len: usize) -> usize {
        self.copy_back_with(submission, address, len, None)
    }

    fn copy_back_with(
        &self,
        submission: u64,
        address: usize,
        len: usize,
        changed: Option<&[AtomicU64]>,
    ) -> usize {
        if let Some(card) = &self.card {
            return self.card_back(card, submission, address, len);
        }
        let mut snapshots = self.before.write().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if let Some(snapshot) = snapshots
            .live
            .iter_mut()
            .find(|b| b.submission == submission)
            && from < to
            && let Some(before) = snapshot.bytes(from, to)
        {
            #[cfg(any(test, feature = "diagnostics"))]
            let census = census::before_back(submission, start + from, start + to, || {
                self.census_view(start + from)
            });
            let mut synced = Vec::new();
            let mut busy_writers: Option<Vec<(usize, usize, u64)>> = None;
            #[cfg(feature = "diagnostics")]
            let scan_start = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let mut merging = std::time::Duration::ZERO;
            let mut put_run = |before: &mut [u8], at: usize, end: usize| {
                self.invalidate_mirror(start + at, end - at);
                #[cfg(feature = "diagnostics")]
                let merge_start = std::time::Instant::now();
                let old = &mut before[at - from..end - from];
                // SAFETY: inside the mapping; the submitting thread
                // leaves the range alone until this submission has
                // finished.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), end - at) };
                if crate::readmap::enabled() {
                    let writers = busy_writers.get_or_insert_with(|| {
                        self.busy()
                            .iter()
                            .filter(|b| {
                                b.shaders
                                    && b.submission == submission
                                    && b.from < start + to
                                    && start + from < b.to
                            })
                            .map(|b| (b.from, b.to, b.writer))
                            .collect()
                    });
                    written += self.put_mapped_range_with_writers(
                        writers,
                        start + at,
                        host,
                        old,
                        &mut synced,
                    );
                } else {
                    written += self.put_back(at, end, host, old, &mut synced).0;
                }
                #[cfg(feature = "diagnostics")]
                {
                    merging += merge_start.elapsed();
                }
            };
            if let Some(words) = changed {
                if words.iter().any(|w| w.load(Ordering::Relaxed) != 0) {
                    let abs_from = start + from;
                    let total_pieces = (start + to).div_ceil(PIECE) - abs_from / PIECE;
                    debug_assert_eq!(words.len(), total_pieces.div_ceil(64));
                    let first_aligned = from + PIECE - abs_from % PIECE;
                    let piece_start = |k: usize| {
                        if k == 0 {
                            from
                        } else {
                            first_aligned + (k - 1) * PIECE
                        }
                    };
                    let piece_end = |k: usize| {
                        if k + 1 == total_pieces {
                            to
                        } else {
                            first_aligned + k * PIECE
                        }
                    };
                    let is_dirty = |k: usize| {
                        (words[k / 64].load(Ordering::Relaxed) & (1u64 << (k % 64))) != 0
                    };
                    let mut k = 0usize;
                    while k < total_pieces {
                        let mut w = k / 64;
                        let mut mask = words[w].load(Ordering::Relaxed) >> (k % 64);
                        if mask == 0 {
                            w += 1;
                            while w < words.len() {
                                mask = words[w].load(Ordering::Relaxed);
                                if mask != 0 {
                                    break;
                                }
                                w += 1;
                            }
                            if mask == 0 {
                                break;
                            }
                            k = w * 64 + mask.trailing_zeros() as usize;
                        } else {
                            k += mask.trailing_zeros() as usize;
                        }
                        if k >= total_pieces {
                            break;
                        }
                        let at = piece_start(k);
                        let mut end = piece_end(k);
                        k += 1;
                        while once() && k < total_pieces && end - at < RUN && is_dirty(k) {
                            end = piece_end(k);
                            k += 1;
                        }
                        put_run(before, at, end);
                    }
                }
            } else {
                // By piece: the copy compared with its bytes before the
                // submission, title memory read only where the GPU wrote, a run
                // of such pieces with one copy (Marvisak/VIctory#1124: through
                // the kernel a call cost tens to hundreds of microseconds however
                // small, and its world put back ~650 pieces a frame).
                let end_of = |at: usize| (at + PIECE - (start + at) % PIECE).min(to);
                // SAFETY: inside the mapping; the submitting thread leaves the
                // range alone until this submission has finished.
                let host = |a: usize, b: usize| unsafe {
                    std::slice::from_raw_parts(self.data.add(a), b - a)
                };
                let differs = |before: &[u8], a: usize, b: usize| {
                    // [`crate::compare::differ`] chooses AVX2 by the CPU, and
                    // its scalar answer is the slice compare's.
                    crate::compare::differ(host(a, b), &before[a - from..b - from])
                };
                let mut at = from;
                while at < to {
                    let mut end = end_of(at);
                    if differs(before, at, end) {
                        // The pieces after it the GPU changed too, up to a run
                        // (one piece at a time as before W1).
                        while once()
                            && end < to
                            && end - at < RUN
                            && differs(before, end, end_of(end))
                        {
                            end = end_of(end);
                        }
                        put_run(before, at, end);
                    }
                    at = end;
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                if changed.is_none() {
                    add(
                        C::BackScanNs,
                        scan_start.elapsed().saturating_sub(merging).as_nanos() as u64,
                    );
                }
                add(C::BackCompared, (to - from) as u64);
                // By kind of copy, to tell which would gain from the card:
                // windows of loose memory, then title buffers by size.
                let kind =
                    if self.start.is_multiple_of(window()) && self.len.is_multiple_of(window()) {
                        C::BackComparedLoose
                    } else if self.len < 1 << 20 {
                        C::BackComparedSmall
                    } else if self.len < card_limits().0 {
                        C::BackComparedMid
                    } else {
                        C::BackComparedBig
                    };
                add(kind, (to - from) as u64);
            }
            // Pages now equal to title memory are current in the copy, so
            // our own write is not taken for the title's; others keep what
            // they had (a title write there shows at the next refresh). The
            // range's whole pages only, with those an earlier range of the
            // submission put back in part; the other part pages wait for a
            // range that covers them whole.
            if !synced.is_empty() || !snapshot.partial.is_empty() {
                let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
                let whole = |p: &usize| (first..last).contains(p);
                let mut current: Vec<usize> = synced
                    .iter()
                    .chain(&snapshot.partial)
                    .copied()
                    .filter(whole)
                    .collect();
                current.sort_unstable();
                current.dedup();
                snapshot.partial.retain(|p| !whole(p));
                snapshot
                    .partial
                    .extend(synced.into_iter().filter(|p| !whole(p)));
                if !current.is_empty() {
                    self.mark_current(&current);
                }
            }
            // Every compared byte now agrees with the host, including holes
            // which were unreadable in title memory (put_mapped_piece). Only
            // a completely covered page may supply a later full preimage.
            if !self.versions.is_empty() {
                for page in (start + from) / PAGE..(start + to).div_ceil(PAGE) {
                    let first = (page * PAGE).max(start);
                    let last = ((page + 1) * PAGE).min(start + self.len as usize);
                    if start + from <= first && last <= start + to {
                        let i = page - start / PAGE;
                        snapshot.mirror.versions[i] = self.versions[i].load(Ordering::Acquire);
                    }
                }
            }
            #[cfg(any(test, feature = "diagnostics"))]
            census::after_back(census, submission, start + from, start + to);
        } else if from < to {
            self.invalidate_mirror(start + from, to - from);
        }
        // Every step of the submission that declared a range in it is done
        // with it, and the submission's snapshot with its last range.
        let end = address.saturating_add(len);
        let mut busy = self.busy();
        busy.retain(|b| {
            !(b.shaders && b.submission == submission && address <= b.from && b.to <= end)
        });
        if !busy.iter().any(|b| b.shaders && b.submission == submission)
            && let Some(i) = snapshots
                .live
                .iter()
                .position(|b| b.submission == submission)
        {
            // Its mirror serves the copy's next snapshots (unless each is to
            // have fresh memory); no more than a couple ([`SPARE_MIRRORS`]):
            // more spare mirrors of the same copy would hold its bytes a
            // second time for nothing (a 16 GiB host pages them out
            // meanwhile), and the oldest is the one the least submissions
            // have touched since.
            let done = snapshots.live.swap_remove(i);
            if mirrors_kept() {
                let cap =
                    if mirror_budget() != 0 && MIRRORS.load(Ordering::Relaxed) >= mirror_budget() {
                        1
                    } else {
                        SPARE_MIRRORS
                    };
                while snapshots.spare.len() >= cap {
                    snapshots.spare.remove(0);
                }
                snapshots.spare.push(done.mirror);
            } else {
                snapshots.spare.clear();
            }
        }
        written
    }

    /// Publishes a completed piece while its source still belongs to this
    /// submission. GPU copies replace every byte, shader writes merge with
    /// the preimage. Other views and other shadows observe the journal write.
    fn publish_piece(
        &self,
        address: usize,
        writer: u64,
        gpu: &mut [u8],
        before: Option<&[u8]>,
    ) -> Option<usize> {
        let start = self.start as usize;
        let from = address - start;
        let key = crate::readmap::Key {
            size: self.len,
            alignment: self.start.trailing_zeros().min(16),
            writer,
            offset: from as u64,
        };
        let (written, now) = crate::watch::publish(address, key, gpu, before)?;
        if address.is_multiple_of(PAGE) && gpu.len() == PAGE {
            lock(&self.copied).replace(address / PAGE - start / PAGE, Taken::new(now, 0, PAGE));
        }
        #[cfg(feature = "diagnostics")]
        if written == 0 {
            crate::copystat::add(crate::copystat::C::DeferredBytes, gpu.len() as u64);
        }
        Some(written)
    }

    /// Publish each physical page independently, batching contiguous fallback
    /// pieces into a single [`Shadow::put_back`] run. Unmapped pieces keep the
    /// GPU bytes in the shadow and the snapshot for its next submission.
    fn put_mapped_range(
        &self,
        submission: u64,
        address: usize,
        gpu: &mut [u8],
        before: &mut [u8],
        synced: &mut Vec<usize>,
    ) -> usize {
        let range_end = address + gpu.len();
        let busy_writers: Vec<(usize, usize, u64)> = self
            .busy()
            .iter()
            .filter(|b| {
                b.shaders && b.submission == submission && b.from < range_end && address < b.to
            })
            .map(|b| (b.from, b.to, b.writer))
            .collect();
        self.put_mapped_range_with_writers(&busy_writers, address, gpu, before, synced)
    }

    fn put_mapped_range_with_writers(
        &self,
        busy_writers: &[(usize, usize, u64)],
        address: usize,
        gpu: &mut [u8],
        before: &mut [u8],
        synced: &mut Vec<usize>,
    ) -> usize {
        let start = self.start as usize;
        let flush_fallback = |fallback: &mut Option<(usize, usize)>,
                              gpu: &mut [u8],
                              before: &mut [u8],
                              synced: &mut Vec<usize>|
         -> usize {
            let Some((fb_from, fb_to)) = fallback.take() else {
                return 0;
            };
            let from = address - start + fb_from;
            let to = address - start + fb_to;
            let gpu_slice = &mut gpu[fb_from..fb_to];
            let before_slice = &mut before[fb_from..fb_to];
            let (written, read) = self.put_back(from, to, gpu_slice, before_slice, synced);
            // put_back advanced the readable parts. Unmapped gaps keep the GPU bytes.
            let mut end = 0;
            for (a, b) in read {
                before_slice[end..a].copy_from_slice(&gpu_slice[end..a]);
                end = b;
            }
            before_slice[end..].copy_from_slice(&gpu_slice[end..]);
            written
        };

        let mut written = 0;
        let mut fallback: Option<(usize, usize)> = None;
        let mut at = 0;
        while at < gpu.len() {
            let next = (at + PAGE - (address + at) % PAGE).min(gpu.len());
            let piece_addr = address + at;
            let piece_end = address + next;
            let writer = busy_writers
                .iter()
                .find(|&&(b_from, b_to, _)| b_from < piece_end && piece_addr < b_to)
                .map_or(0, |&(_, _, w)| w);
            if let Some(published) = self.publish_piece(
                piece_addr,
                writer,
                &mut gpu[at..next],
                Some(&before[at..next]),
            ) {
                written += flush_fallback(&mut fallback, gpu, before, synced);
                before[at..next].copy_from_slice(&gpu[at..next]);
                written += published;
            } else {
                match &mut fallback {
                    Some((_, fb_to)) => *fb_to = next,
                    None => fallback = Some((at, next)),
                }
            }
            at = next;
        }
        written += flush_fallback(&mut fallback, gpu, before, synced);
        written
    }

    /// A buffer copy `list` records on the GPU writes `[address, address +
    /// len)` of the copy: once the list has run, the range goes back into
    /// title memory, all of it ([`Shadow::write_back`]).
    pub(crate) fn gpu_copies(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.left(address));
        list.defer_gpu_copy(self, address as usize, len as usize);
    }

    /// After the submission ran: writes `[address, address + len)` of the
    /// copy into title memory (unmapped pages left alone), as the GPU
    /// copies that wrote it would have. Unlike [`Shadow::copy_back`], no
    /// snapshot tells the GPU's bytes apart: the range is exactly what a
    /// copy wrote. `[address, address + len)` covers ranges the
    /// submission's copies declared ([`Shadow::copying`]): refreshes may
    /// take them again. Returns the bytes written.
    pub(crate) fn write_back(&self, submission: u64, address: usize, len: usize) -> usize {
        let written = self.write_copied(submission, address, len);
        let end = address + len;
        self.busy()
            .retain(|b| b.shaders || b.submission != submission || b.from < address || b.to > end);
        if let Some(card) = &self.card {
            self.card_settled(card, submission);
        }
        written
    }

    fn write_copied(&self, submission: u64, address: usize, len: usize) -> usize {
        let (from, to) = self.inside(address, len);
        if from >= to {
            return 0;
        }
        let start = self.start as usize;
        if let Some(card) = &self.card
            && let src = after::data(card, self.data)
            && src != self.data
        {
            // What the GPU copies wrote is on the card, which copied it
            // into `after` once the submission's lists had run
            // ([`cards_around`]): the CPU side takes it, the card side
            // holds it already.
            // SAFETY: inside both mappings; the submission has run, and no
            // later GPU work writes this range before it is written back.
            unsafe { std::ptr::copy_nonoverlapping(src.add(from), self.data.add(from), to - from) };
        }
        // The submission, for the census only.
        #[cfg(not(any(test, feature = "diagnostics")))]
        let _ = submission;
        #[cfg(any(test, feature = "diagnostics"))]
        let census = census::before_back(submission, start + from, start + to, || {
            self.census_view(start + from)
        });
        if crate::readmap::enabled() {
            let mut p = from;
            let mut written = 0;
            let mut current = Vec::new();
            let mut fallback: Option<(usize, usize)> = None;
            let flush_fallback =
                |fallback: &mut Option<(usize, usize)>, current: &mut Vec<usize>| -> usize {
                    let Some((fb_from, fb_to)) = fallback.take() else {
                        return 0;
                    };
                    let addr = start + fb_from;
                    let len = fb_to - fb_from;
                    crate::watch::writing(addr, len);
                    // SAFETY: inside the mapping; the submitting thread leaves the
                    // range alone until this submission has finished.
                    let host = unsafe { self.data.add(fb_from) };
                    write_title(addr, host, len);
                    #[cfg(any(test, feature = "diagnostics"))]
                    census::wrote(addr, len);
                    let (first, last) = (addr.div_ceil(PAGE), (start + fb_to) / PAGE);
                    if first < last {
                        current.extend(first..last);
                    }
                    len
                };
            while p < to {
                let addr = start + p;
                let n = (PAGE - addr % PAGE).min(to - p);
                // SAFETY: this destination's fence completed. A later
                // overlapping GPU writer waits for its CPU consumption.
                let gpu = unsafe { std::slice::from_raw_parts_mut(self.data.add(p), n) };
                if let Some(w) = self.publish_piece(addr, u64::MAX, gpu, None) {
                    written += flush_fallback(&mut fallback, &mut current);
                    written += w;
                } else {
                    match &mut fallback {
                        Some((_, fb_to)) => *fb_to = p + n,
                        None => fallback = Some((p, p + n)),
                    }
                }
                p += n;
            }
            written += flush_fallback(&mut fallback, &mut current);
            self.mark_current(&current);
            #[cfg(any(test, feature = "diagnostics"))]
            census::after_back(census, submission, start + from, start + to);
            return written;
        }
        crate::watch::writing(start + from, to - from);
        // SAFETY: inside the mapping; the submitting thread leaves the
        // range alone until this submission has finished.
        let host = unsafe { self.data.add(from) };
        write_title(start + from, host, to - from);
        #[cfg(any(test, feature = "diagnostics"))]
        census::wrote(start + from, to - from);
        // Whole pages written are now as the copy has them, unless the
        // title wrote them meanwhile: our own write is not taken for the
        // title's.
        let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
        if first < last && self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let pages: Vec<usize> = (first..last).collect();
            self.mark_current(&pages);
        }
        #[cfg(any(test, feature = "diagnostics"))]
        census::after_back(census, submission, start + from, start + to);
        to - from
    }

    /// [`Shadow::copy_back`] of `[from, to)` (offsets in the copy), a run of
    /// pieces the GPU changed (`host`: the copy's bytes of them after the
    /// submission; `old`: before it): title memory read with one copy, where
    /// it can all be read (else the pieces that can: [`read_pieces`]), then
    /// piece by piece the GPU's bytes written into title memory where it
    /// lacks them, the title's taken into `host` elsewhere. Pieces that
    /// cannot be read are left alone; those read go into `synced` (page
    /// numbers), and `old` takes what `host` holds of them then: another
    /// range of the submission over them compares with that, and puts back
    /// only what this left. Returns the bytes written, and the parts read
    /// (offsets in the run).
    ///
    /// Unlike Marvisak/VIctory#1124, which writes back whole runs of pieces
    /// with one kernel call, only the bytes the GPU changed are written
    /// (with plain stores, which cost no call): the title writes these
    /// pages while this runs, and a piece written whole puts back the
    /// title's bytes as read before over its writes since.
    ///
    /// shortcut: what stays open (the private watch notes' review of
    /// Marvisak/VIctory#1124). A title write into bytes the GPU changed
    /// stays when it was made before this read title memory for the run
    /// (the three-way merge, [`Shadow::write_gpu_runs`]), but not when made
    /// after that read (up to 16 pieces) and before the piece's write: the
    /// merge compares with the bytes as read, and the GPU's go over it. Nor
    /// when it put back the very value the snapshot holds: the byte looks
    /// untouched. A title write into bytes the GPU left alone stays; the
    /// copy then holds the title's bytes as read, and the page is not
    /// current ([`Shadow::mark_current`] compares).
    fn put_back(
        &self,
        from: usize,
        to: usize,
        host: &mut [u8],
        old: &mut [u8],
        synced: &mut Vec<usize>,
    ) -> (usize, Vec<(usize, usize)>) {
        thread_local! {
            /// Title memory of a run, kept (already touched) for the next.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let at = self.start as usize + from;
        TITLE.with_borrow_mut(|title| {
            title.resize(to - from, 0);
            let mut written = 0;
            let parts = read_pieces(at, title);
            for &(a, b) in &parts {
                // Lazily open the part's guard on the first piece that
                // actually writes bytes: unchanged parts take zero guard locks,
                // and multi-piece writes ask watch::writing once per part.
                let mut part_opened = false;
                let mut open_part = || {
                    if !part_opened {
                        crate::watch::writing(at + a, b - a);
                        part_opened = true;
                    }
                };
                let mut piece = a;
                while piece < b {
                    let end = (piece + PIECE - (at + piece) % PIECE).min(b);
                    #[cfg(test)]
                    tests::after_reading(at + piece);
                    let (host, old, title) = (
                        &mut host[piece..end],
                        &mut old[piece..end],
                        &title[piece..end],
                    );
                    written += self.write_gpu_runs(at + piece, host, old, title, &mut open_part);
                    synced.push((at + piece) / PAGE);
                    piece = end;
                }
            }
            (written, parts)
        })
    }

    /// Writes into title memory at `at` the runs of bytes the GPU changed
    /// in a piece of the copy (`host`; `old`, its bytes before the
    /// submission; `title`, title memory as just read) where the title
    /// left them alone; the copy takes the title's bytes everywhere else.
    /// Updates the preimage to match the merged copy and returns the bytes written.
    /// `open` is invoked once before the first write in this piece so the
    /// caller ([`Self::put_back`]) can open the enclosing part's guard lazily.
    ///
    /// A three-way merge (ported from simnJS/AnyPS5 (65a1b01db4), its
    /// `CompareWriteBack`): a byte both changed, the GPU in the copy and the
    /// title in title memory since the snapshot, keeps the title's. Before,
    /// the GPU's went over it; title memory is the title's records first,
    /// and the copy-back comes late (once the submission has finished).
    ///
    /// When the title wrote nothing of the piece since the snapshot (the
    /// common one: the title's writes there are the copy-back's own), the
    /// merge's answer is known: every byte `host` differs from `old` in is
    /// the GPU's, and it goes back as exact byte runs ([`byte_runs`]),
    /// scanned once, instead of a `first_change`/`first_same` walk per run.
    fn write_gpu_runs(
        &self,
        at: usize,
        host: &mut [u8],
        old: &mut [u8],
        title: &[u8],
        open: &mut impl FnMut(),
    ) -> usize {
        let (mut written, mut opened) = (0, false);
        let piece_len = host.len();
        thread_local! {
            static RUNS: std::cell::RefCell<Vec<(usize, usize)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        // The vector compares ([`crate::compare`]) choose themselves by the
        // CPU's AVX2, which needs no `XTP_WIDE`: their answer is the scalar
        // merge's, only sooner ([`first_change`], [`byte_runs`]).
        let simd = once();
        if simd && !crate::compare::differ(title, old) {
            RUNS.with_borrow_mut(|runs| {
                crate::compare::byte_runs(host, old, runs);
                if let (Some(&(first, _)), Some(&(last, len))) = (runs.first(), runs.last()) {
                    // The piece's (or enclosing part's) guard, once.
                    open();
                    for &(from, len) in runs.iter() {
                        write_title(at + from, host[from..].as_ptr(), len);
                        written += len;
                        #[cfg(any(test, feature = "diagnostics"))]
                        census::wrote(at + from, len);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::BackRuns, runs.len() as u64);
                    // Outside the changed span the mirror already matches.
                    old[first..last + len].copy_from_slice(&host[first..last + len]);
                }
            });
            return written;
        }
        let merge_span = |from: usize,
                          end: usize,
                          host: &mut [u8],
                          written: &mut usize,
                          opened: &mut bool,
                          open: &mut dyn FnMut()| {
            let mut i = from;
            while i < end {
                let run = first_change(&host[..end], &old[..end], i);
                host[i..run].copy_from_slice(&title[i..run]);
                if run == end {
                    break;
                }
                i = first_same(&host[..end], &old[..end], run);
                // In the run the GPU changed: the parts the title left alone go
                // back, those it wrote stay its own (and the copy takes them).
                let (title_run, old_run) = (&title[..i], &old[..i]);
                let mut j = run;
                while j < i {
                    let theirs = first_change(title_run, old_run, j);
                    if theirs > j {
                        if !*opened {
                            // The piece's (or enclosing part's) guard, once.
                            open();
                            *opened = true;
                        }
                        write_title(at + j, host[j..].as_ptr(), theirs - j);
                        *written += theirs - j;
                        #[cfg(any(test, feature = "diagnostics"))]
                        census::wrote(at + j, theirs - j);
                        #[cfg(feature = "diagnostics")]
                        crate::copystat::add(crate::copystat::C::BackRuns, 1);
                    }
                    j = first_same(title_run, old_run, theirs);
                    host[theirs..j].copy_from_slice(&title[theirs..j]);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::BackKept, (j - theirs) as u64);
                }
            }
        };
        if simd {
            RUNS.with_borrow_mut(|runs| {
                crate::compare::word_runs(at, host, old, runs);
                let mut cursor = 0;
                for &(from, len) in runs.iter() {
                    host[cursor..from].copy_from_slice(&title[cursor..from]);
                    merge_span(from, from + len, host, &mut written, &mut opened, open);
                    cursor = from + len;
                }
                host[cursor..].copy_from_slice(&title[cursor..]);
            });
        } else {
            merge_span(0, piece_len, host, &mut written, &mut opened, open);
        }
        old.copy_from_slice(host);
        written
    }

    /// After our own write into title memory: notes `pages` (title page
    /// numbers, all in the copy) current where title memory still equals
    /// the copy. The write watch is asked first, so that it does not report
    /// our write later; a title write before that asking is in title memory
    /// when it is compared (the page is not current then), one after it
    /// shows at a later asking.
    fn mark_current(&self, pages: &[usize]) {
        if pages.is_empty() || self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return;
        }
        let (Some(&first), Some(&last)) = (pages.iter().min(), pages.iter().max()) else {
            return;
        };
        let Some(now) = crate::watch::writes(first * PAGE, (last + 1) * PAGE, true) else {
            return;
        };
        let start = self.start as usize;
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        // Runs of contiguous pages (capped to MAX_BATCH so thread-local scratch
        // stays bounded), verified one read and one compare apiece instead of
        // one apiece per page (a run's read costs one [`read_whole`] and one
        // [`differ`] across the whole batch).
        const MAX_BATCH: usize = 16;
        let current: Vec<usize> = TITLE.with_borrow_mut(|title| {
            let mut current = Vec::with_capacity(pages.len());
            let mut at = 0;
            while at < pages.len() {
                let first = pages[at];
                let mut end = at + 1;
                while end < pages.len() && end - at < MAX_BATCH && pages[end] == pages[end - 1] + 1
                {
                    end += 1;
                }
                let count = end - at;
                if count == 1 {
                    if Self::page_current(self.data, start, first, title) {
                        current.push(first);
                    }
                } else {
                    title.resize(count * PAGE, 0);
                    // SAFETY: whole pages inside the mapping.
                    let host = unsafe {
                        std::slice::from_raw_parts(
                            self.data.add(first * PAGE - start),
                            count * PAGE,
                        )
                    };
                    if read_whole(first * PAGE, title) && !crate::compare::differ(host, title) {
                        current.extend_from_slice(&pages[at..end]);
                    } else {
                        // A page of the run could not be read, or differs:
                        // its pages one by one, as before.
                        for &page in &pages[at..end] {
                            if Self::page_current(self.data, start, page, title) {
                                current.push(page);
                            }
                        }
                    }
                }
                at = end;
            }
            current
        });
        let base = start / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        for page in current {
            copied.replace(page - base, Taken::new(now, 0, PAGE));
        }
    }

    /// Whether title memory's `page` still equals the copy (`title`, scratch
    /// of at least [`PAGE`]).
    fn page_current(data: *mut u8, start: usize, page: usize, title: &mut Vec<u8>) -> bool {
        title.resize(PAGE, 0);
        let from = page * PAGE - start;
        // SAFETY: a whole page inside the mapping.
        let host = unsafe { std::slice::from_raw_parts(data.add(from), PAGE) };
        read_whole(page * PAGE, title) && !crate::compare::differ(host, title)
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched), but where GPU work in flight writes the copy.
    /// Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        self.update_with(address, len, None)
    }

    /// Whether [`Self::update`] can use a batch write-watch poll
    /// ([`crate::watch::poll_merged`] + [`Self::update_polled`]).
    pub(crate) fn can_batch_poll(&self) -> bool {
        once() && self.watched.load(Ordering::Relaxed) != NOT_WATCHED && !whole_ranges()
    }

    /// Like [`Self::update`], reusing a batch write-watch poll number
    /// `polled_now` so parallel refreshes do not contend on `JOURNAL`.
    pub(crate) fn update_polled(&self, address: usize, len: usize, polled_now: u64) -> usize {
        self.update_with(address, len, Some(polled_now))
    }

    fn update_with(&self, address: usize, len: usize, polled: Option<u64>) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .busy()
            .iter()
            .map(|b| (b.from, b.to))
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        busy.sort_unstable();
        let copied = if once() {
            self.update_once(from, to, &busy, polled)
        } else {
            self.update_gaps(from, to, busy)
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Updates, 1);
            add(C::Updated, (to - from) as u64);
            add(C::Refreshed, copied as u64);
            add(C::SkippedBytes, (to - from).saturating_sub(copied) as u64);
            if copied == 0 {
                add(C::Skipped, 1);
            }
        }
        copied
    }

    /// [`Shadow::update`] of `[from, to)` around `busy` (sorted): one asking
    /// of the write watch for the whole range (the journal keeps what it
    /// finds in the busy ranges for later refreshes), then the pages
    /// written since their last copy in each gap.
    fn update_once(
        &self,
        from: usize,
        to: usize,
        busy: &[(usize, usize)],
        polled: Option<u64>,
    ) -> usize {
        let mut at = from;
        let gaps = busy.iter().copied().chain([(to, to)]).filter_map(|(a, e)| {
            let gap = (at < a).then_some((at, a));
            at = at.max(e);
            gap
        });
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED && !whole_ranges() {
            let now = match polled {
                Some(now) => Some(now),
                None => {
                    #[cfg(test)]
                    tests::ASKED.set(tests::ASKED.get() + 1);
                    crate::watch::writes(from, to, true)
                }
            };
            if let Some(now) = now {
                self.watched.store(1, Ordering::Relaxed);
                let copied: usize = gaps.map(|(a, b)| self.copy_stale(a, b, now)).sum();
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        gaps.map(|(a, b)| self.copy(a, b)).sum()
    }

    /// [`Shadow::update`] as before W1 (`XTP_SHADOW_ONCE=0`): an asking per
    /// gap around `busy` (sorted).
    fn update_gaps(&self, from: usize, to: usize, busy: Vec<(usize, usize)>) -> usize {
        if !busy.is_empty() {
            // Around ranges GPU work is writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether the title may have written a page of `[from, to)` since the
    /// copy last took it, or the copy holds only another part of the page
    /// (always, for memory that is neither write-watched nor guarded).
    /// Asks the write journal, which keeps the answer for the
    /// refresh that follows. (Marvisak/VIctory#595, for refreshes that
    /// overlap what an earlier submission's GPU work writes.)
    /// Like [`Self::stale`], assuming the write journal already holds answers
    /// for `[from, to)` (for example after [`crate::watch::poll_merged`]).
    pub(crate) fn stale_polled(&self, from: usize, to: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        (from / PAGE..=(to - 1) / PAGE).any(|page| {
            let write = crate::watch::last_write(page);
            let at = page * PAGE;
            !copied.holds(
                page - base,
                from.max(at) - at,
                to.min(at + PAGE) - at,
                write,
            )
        })
    }

    /// Whether the copy holds the bytes of every range in `runs` (title
    /// addresses, ordered, the write journal already asked for their
    /// pages) as title memory has them: one asking, the copy's staleness
    /// taken once for all the ranges. A page the copy does not hold, or
    /// that the title wrote after it did, fails it.
    pub(crate) fn holds_runs(&self, runs: impl IntoIterator<Item = (u64, u64)>) -> bool {
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        runs.into_iter().all(|(from, to)| {
            let (from, to) = (from.max(start as u64) as usize, to.min(end as u64) as usize);
            if from >= to {
                return true;
            }
            (from / PAGE..=(to - 1) / PAGE).all(|page| {
                let at = page * PAGE;
                copied.holds(
                    page - base,
                    from.max(at) - at,
                    to.min(at + PAGE) - at,
                    crate::watch::last_write(page),
                )
            })
        })
    }

    pub(crate) fn stale(&self, from: usize, to: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        if crate::watch::writes(from, to, true).is_none() {
            return true;
        }
        self.stale_polled(from, to)
    }

    /// For a copy on the card, whether its CPU side holds title memory's
    /// bytes over `[from, to)` (at most 1 MiB), a range a submission in
    /// flight writes: there it is the card's bytes from before that
    /// submission, which nothing changes until its copy-back.
    pub(crate) fn card_holds(&self, from: usize, to: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if self.card.is_none() || from >= to || to - from > 1 << 20 {
            return false;
        }
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // SAFETY: inside the CPU side's mapping.
        let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) };
        TITLE.with_borrow_mut(|title| {
            title.resize(to - from, 0);
            read_whole(from, title) && !crate::compare::differ(held, title)
        })
    }

    /// [`Shadow::update_gaps`] of `[from, to)` (inside the buffer) where no
    /// GPU work writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED && !whole_ranges() {
            #[cfg(test)]
            tests::ASKED.set(tests::ASKED.get() + 1);
            if let Some(now) = crate::watch::writes(from, to, true) {
                self.watched.store(1, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        self.copy(from, to)
    }

    /// Copies the parts in `[from, to)` of the pages written after the copy
    /// took them (`now`: this asking), whole pages within the
    /// buffer. A page only partly in the range is copied in part, and that
    /// part is kept ([`Taken`]): a refresh of it (or of less) finds it
    /// current until the title writes the page. (Before W1, such a page
    /// stayed stale, and was copied at every refresh: the ends of every
    /// range that does not start and end on a page, each submission.)
    fn copy_stale(&self, from: usize, to: usize, now: u64) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let base = start / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let (mut bytes, mut run) = (0, None::<usize>);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = crate::watch::last_write(page);
            let at = page * PAGE;
            // The page's part in the range, and in the buffer (offsets in
            // the page).
            let (a, b) = (from.max(at) - at, to.min(at + PAGE) - at);
            let whole = (start.max(at) - at, end.min(at + PAGE) - at);
            run.get_or_insert(at + a);
            let mut skip = |lo, hi| {
                if let Some(first) = run.take()
                    && first < at + lo
                {
                    bytes += self.copy(first, at + lo);
                }
                run = (hi < b).then_some(at + hi);
            };
            if once() {
                copied.cover(page - base, (a, b), now, write, skip);
            } else if copied.holds(page - base, a, b, write) {
                skip(a, b);
            } else if (a, b) == whole {
                copied.replace(page - base, Taken::new(now, a, b));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy(first, to);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy
    /// (zeros for what cannot be read). Returns the bytes copied.
    fn copy(&self, from: usize, to: usize) -> usize {
        self.copy_with(from, to, crate::workers::wide())
    }

    fn copy_with(&self, from: usize, to: usize, wide: bool) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        self.invalidate_mirror(from, to - from);
        if let Some(card) = &self.card {
            // Up to the card side before the next submission's lists.
            lock(&card.dirty).push((from - start, to - start));
        }
        if !plain() {
            if wide && to - from >= WIDE_COPY_MIN {
                let chunks = page_chunk_count(from, to);
                let dst_base = self.data as usize;
                crate::workers::each_wide(chunks, &|idx| {
                    let (lo, hi) = page_chunk_bounds(from, to, idx);
                    // SAFETY: disjoint `[lo - start, hi - start)` host copy writes.
                    let host = unsafe { (dst_base as *mut u8).add(lo - start) };
                    crate::host::copy_mapped(host, lo as *const u8, hi - lo, false);
                });
            } else {
                // SAFETY: inside the mapping (`from` and `to` are within the buffer).
                let host = unsafe { self.data.add(from - start) };
                crate::host::copy_mapped(host, from as *const u8, to - from, false);
            }
            return to - from;
        }
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() == 2 {
            return to - from;
        }
        #[cfg(feature = "diagnostics")]
        let moved = std::time::Instant::now();
        let zeros = if wide && to - from >= WIDE_COPY_MIN {
            let chunks = page_chunk_count(from, to);
            let zeros = AtomicUsize::new(0);
            let dst_base = self.data as usize;
            crate::workers::each_wide(chunks, &|idx| {
                let (lo, hi) = page_chunk_bounds(from, to, idx);
                // SAFETY: disjoint `[lo - start, hi - start)` host copy writes.
                let host = unsafe { (dst_base as *mut u8).add(lo - start) };
                zeros.fetch_add(read_title(host, lo, hi - lo), Ordering::Relaxed);
            });
            zeros.into_inner()
        } else {
            // SAFETY: inside the mapping (`from` and `to` are within the buffer).
            let host = unsafe { self.data.add(from - start) };
            read_title(host, from, to - from)
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::PlainNs, moved.elapsed().as_nanos() as u64);
            add(C::Plain, (to - from - zeros) as u64);
            add(C::Zeroed, zeros as u64);
        }
        let _ = zeros;
        to - from
    }
}

/// Minimum range size (256 KiB) fanned out across worker threads for
/// snapshots and title refreshes.
const WIDE_COPY_MIN: usize = 256 << 10;
/// Chunk size (512 KiB) per worker job for parallel snapshots and refreshes.
const WIDE_COPY_CHUNK: usize = 512 << 10;
const WIDE_CHUNK_PAGES: usize = WIDE_COPY_CHUNK / PAGE;

fn page_chunk_count(from: usize, to: usize) -> usize {
    let first_page = from / PAGE;
    let last_page = (to - 1) / PAGE;
    (last_page - first_page + 1).div_ceil(WIDE_CHUNK_PAGES)
}

fn page_chunk_bounds(from: usize, to: usize, idx: usize) -> (usize, usize) {
    let first_page = from / PAGE;
    let p0 = first_page + idx * WIDE_CHUNK_PAGES;
    let p1 = p0 + WIDE_CHUNK_PAGES;
    ((p0 * PAGE).max(from), (p1 * PAGE).min(to))
}

/// Copies stale pages in `[a, b)` (coalesced into contiguous runs) from `src_base`
/// into `dst_base`, updating `mirror_versions` for every whole page copied.
///
/// # Safety
/// `src_base` and `dst_base` must be valid for reads/writes across `[a, b)`, and
/// no concurrent writer may touch `dst_base[a..b]` or the whole-page entries of
/// `mirror_versions` inside `[a, b)`.
#[allow(clippy::too_many_arguments)]
unsafe fn snapshot_versioned_run(
    start: usize,
    shadow_len: usize,
    src_base: *const u8,
    dst_base: *mut u8,
    shadow_versions: &[AtomicU64],
    mirror_versions: &mut [u64],
    a: usize,
    b: usize,
) -> usize {
    let base_page = start / PAGE;
    let mut at = a;
    let mut bytes = 0;
    while at < b {
        let page = (start + at) / PAGE;
        let next = b.min((page + 1) * PAGE - start);
        let index = page - base_page;
        let v0 = shadow_versions[index].load(Ordering::Acquire);
        if mirror_versions[index] != v0 {
            let run_start = at;
            let mut run_end = next;
            let first0 = (page * PAGE).max(start) - start;
            let last0 = ((page + 1) * PAGE).min(start + shadow_len) - start;
            if run_start <= first0 && last0 <= next {
                mirror_versions[index] = v0;
            }
            while run_end < b {
                let p = (start + run_end) / PAGE;
                let p_next = b.min((p + 1) * PAGE - start);
                let idx = p - base_page;
                let v = shadow_versions[idx].load(Ordering::Acquire);
                if mirror_versions[idx] == v {
                    break;
                }
                let last_p = ((p + 1) * PAGE).min(start + shadow_len) - start;
                if last_p <= p_next {
                    mirror_versions[idx] = v;
                }
                run_end = p_next;
            }
            let len = run_end - run_start;
            // SAFETY: `[run_start, run_end)` is within `[a, b)`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_base.add(run_start),
                    dst_base.add(run_start),
                    len,
                );
            }
            bytes += len;
            at = run_end;
        } else {
            at = next;
        }
    }
    bytes
}

/// The first offset from `at` where `a` and `b` differ (their length if
/// none): [`crate::compare::first_change`], whose AVX2 path the CPU's
/// answer chooses, without `XTP_SHADOW_ONCE=0`, where it was 8 bytes at a
/// time (the copy-back's byte loop cost about 1 ns a byte, 8 ms for each
/// 8 MiB range the GPU wrote here and there, `world_frame_copies_cost`);
/// a byte at a time as before W1 (`XTP_SHADOW_ONCE=0`).
fn first_change(a: &[u8], b: &[u8], at: usize) -> usize {
    if once() {
        return crate::compare::first_change(a, b, at);
    }
    let mut at = at;
    while at < a.len() && a[at] == b[at] {
        at += 1;
    }
    at
}

/// The first offset from `at` where `a` and `b` are the same (their length
/// if none), as [`first_change`].
fn first_same(a: &[u8], b: &[u8], at: usize) -> usize {
    if once() {
        return crate::compare::first_same(a, b, at);
    }
    let mut at = at;
    while at < a.len() && a[at] != b[at] {
        at += 1;
    }
    at
}

/// Whether the copy-back finds its changed pieces on the worker pool
/// ([`find_pieces`]): on unless `XTP_SHADOW_SCAN=0`. The scan used to
/// follow `XTP_WIDE` ([`crate::workers::wide`]); without that, the compare
/// of every declared range ran on the completion thread, one 64 KiB piece
/// at a time — hundreds of MB a world frame between a submission's fence
/// and the bottom-of-pipe writes that tell the title it is done.
fn scan_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XTP_SHADOW_SCAN")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether a submission's snapshot fans its gaps out across the worker pool
/// ([`Shadow::snapshot_gap`], each gap of [`WIDE_COPY_MIN`] or more): on
/// unless `XTP_SHADOW_SNAPSHOT=0`. The snapshot used to follow `XTP_WIDE`
/// ([`crate::workers::wide`]); without that, every mirror copy ran on the
/// preparing thread alone — tens of milliseconds a world frame of `memcpy`
/// over the big declared ranges the passes cover, beside the copy-back's
/// own scan of them.
fn snapshot_wide() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("XTP_SHADOW_SNAPSHOT")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Copies back shader-written ranges after their GPU fence has passed.
pub(crate) fn copy_back_all(submission: u64, back: &[(Arc<Shadow>, usize, usize)]) -> usize {
    copy_back_all_with(submission, back, scan_wide())
}

pub(crate) fn copy_back_all_with(
    submission: u64,
    back: &[(Arc<Shadow>, usize, usize)],
    wide: bool,
) -> usize {
    if !wide || back.is_empty() || back.iter().map(|(_, _, len)| *len).sum::<usize>() <= 4 * PIECE {
        return back
            .iter()
            .map(|(shadow, address, len)| copy_back_one(submission, shadow, *address, *len, wide))
            .sum();
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let found = find_pieces(submission, back);
    #[cfg(feature = "diagnostics")]
    if !found.words.is_empty() {
        crate::copystat::add(
            crate::copystat::C::BackScanNs,
            started.elapsed().as_nanos() as u64,
        );
    }
    // Keep completion order even for distinct title virtual addresses: two
    // views can map the same physical page. Card ranges already have a GPU
    // comparison and use the same ordered landing loop.
    back.iter()
        .zip(found.ranges)
        .enumerate()
        .map(|(i, ((shadow, address, len), range))| {
            let changed = (!range.is_empty() && !found.serial[i].load(Ordering::Relaxed))
                .then(|| &found.words[range]);
            match changed {
                Some(words) => shadow.copy_back_with(submission, *address, *len, Some(words)),
                None => copy_back_one(submission, shadow, *address, *len, wide),
            }
        })
        .sum()
}

/// One declared range's copy-back. A big range scans on the worker pool
/// ([`find_pieces`]) and lands only the pieces it found dirty, like the
/// grouped scan of [`copy_back_all_with`] — before, a range the grouped
/// scan declined (overlapping or carded groups, the serial fallback of
/// `XTP_SHADOW_SCAN=0`) compared every one of its pieces on the completion
/// thread, one 64 KiB piece at a time. Small ranges, `XTP_SHADOW_SCAN=0`,
/// and a scan already inside a worker ([`crate::workers::in_wide`]) compare
/// as they land.
fn copy_back_one(
    submission: u64,
    shadow: &Arc<Shadow>,
    address: usize,
    len: usize,
    wide: bool,
) -> usize {
    if !wide || len < WIDE_COPY_MIN || crate::workers::in_wide() {
        return shadow.copy_back(submission, address, len);
    }
    let one = [(Arc::clone(shadow), address, len)];
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let found = find_pieces(submission, &one);
    #[cfg(feature = "diagnostics")]
    if !found.words.is_empty() {
        crate::copystat::add(
            crate::copystat::C::BackScanNs,
            started.elapsed().as_nanos() as u64,
        );
    }
    let changed = (!found.ranges[0].is_empty() && !found.serial[0].load(Ordering::Relaxed))
        .then(|| &found.words[found.ranges[0].clone()]);
    match changed {
        Some(words) => shadow.copy_back_with(submission, address, len, Some(words)),
        None => shadow.copy_back(submission, address, len),
    }
}

struct ChangedPieces {
    ranges: Vec<std::ops::Range<usize>>,
    words: Vec<AtomicU64>,
    /// Ranges a chunk could not scan (its submission's snapshot is gone or
    /// lacks its bytes): they compare as they land, one piece at a time.
    /// A chunk that only found the snapshot lock held for writing does not
    /// mark its range: the scan retried it with a blocking read.
    serial: Vec<AtomicBool>,
}

/// Finds changed 64 KiB pieces before landing as a packed bitset (one `u64`
/// word per 64 pieces per range). Chunk jobs compare up to 4 words (256
/// pieces) apiece, each holding its range's snapshot lock as a shared read
/// for its own compare: the compares of a copy run side by side, and a
/// submission preparing on another thread takes the lock for writing
/// between chunks, instead of behind the whole scan of every range. A
/// chunk that finds the lock taken for writing retries with a blocking
/// read once the workers are done (its range's compared chunks keep their
/// bits); a chunk whose submission's snapshot is gone or lacks its bytes
/// compares as it lands.
fn find_pieces(submission: u64, back: &[(Arc<Shadow>, usize, usize)]) -> ChangedPieces {
    use std::sync::TryLockError;
    let mut indices: Vec<_> = (0..back.len()).collect();
    let key = |&i: &usize| (Arc::as_ptr(&back[i].0), back[i].1);
    if !indices.is_sorted_by_key(key) {
        indices.sort_unstable_by_key(key);
    }

    /// A chunk's compare, described without a snapshot lock held: its job
    /// takes the lock, finds its submission's snapshot again, and compares
    /// its pieces.
    struct ScanChunk {
        shadow: Arc<Shadow>,
        /// The declared range's offsets in the copy, and this chunk's
        /// piece-aligned byte window in it.
        from: usize,
        to: usize,
        byte_from: usize,
        byte_to: usize,
        /// The title address of the chunk's first byte (piece alignment).
        start_addr: usize,
        piece_count: usize,
        word_offset: usize,
        bit_offset: u8,
        /// The range's index in `back`, for the serial fallback.
        index: usize,
    }

    // 32 pieces (2 MiB) per chunk: fine enough to spread medium (4-16 MiB)
    // ranges across all worker threads while keeping snapshot lock overhead
    // negligible, and fits within one `u64` word of `ChangedPieces::words`.
    const PIECES_PER_CHUNK: usize = 32;

    let mut ranges = vec![0..0; back.len()];
    let mut total_words = 0;
    let mut chunks: Vec<ScanChunk> = Vec::new();
    for group in indices.chunk_by(|&a, &b| Arc::ptr_eq(&back[a].0, &back[b].0)) {
        let shadow = &back[group[0]].0;
        if shadow.carded()
            || group.windows(2).any(|pair| {
                let (_, address, len) = back[pair[0]];
                address.saturating_add(len) > back[pair[1]].1
            })
        {
            // Landing an earlier overlapping range changes a later range's
            // preimage. Compare those ranges as they land.
            continue;
        }
        for &i in group {
            let (shadow, address, len) = &back[i];
            let (from, to) = shadow.inside(*address, *len);
            if from == to {
                continue;
            }
            let start = shadow.start as usize + from;
            let count = (shadow.start as usize + to).div_ceil(PIECE) - start / PIECE;
            let word_count = count.div_ceil(64);
            ranges[i] = total_words..total_words + word_count;
            let first_aligned = PIECE - start % PIECE;
            let mut piece_offset = 0;
            let mut byte_offset = 0;
            while piece_offset < count {
                let chunk_pieces = (count - piece_offset).min(PIECES_PER_CHUNK);
                let end_piece = piece_offset + chunk_pieces;
                let byte_end = if end_piece == count {
                    to - from
                } else {
                    first_aligned + (end_piece - 1) * PIECE
                };
                chunks.push(ScanChunk {
                    shadow: Arc::clone(shadow),
                    from,
                    to,
                    byte_from: byte_offset,
                    byte_to: byte_end,
                    start_addr: start + byte_offset,
                    piece_count: chunk_pieces,
                    word_offset: total_words + piece_offset / 64,
                    bit_offset: (piece_offset % 64) as u8,
                    index: i,
                });
                piece_offset = end_piece;
                byte_offset = byte_end;
            }
            total_words += word_count;
        }
    }

    let words: Vec<_> = (0..total_words).map(|_| AtomicU64::new(0)).collect();
    let serial: Vec<_> = (0..back.len()).map(|_| AtomicBool::new(false)).collect();
    // The chunks whose snapshot lock was held for writing: retried below,
    // with a blocking read, once the workers are done.
    let blocked: Vec<_> = (0..chunks.len()).map(|_| AtomicBool::new(false)).collect();
    // One chunk's compare: the bits of its pieces that differ from its
    // submission's snapshot, into `words`. False when the submission's
    // snapshot is gone or lacks the chunk's bytes (the caller compares the
    // range as it lands).
    let compare = |chunk: &ScanChunk, snapshots: &Snapshots| -> bool {
        let Some(snapshot) = snapshots.live.iter().find(|b| b.submission == submission) else {
            return false;
        };
        if !snapshot.has_bytes(chunk.from, chunk.to) {
            return false;
        }
        // SAFETY: the declaration covers this mapped range. Its GPU
        // fence has passed, refreshes skip busy bytes, and the timeline
        // excludes overlapping GPU writers and completions through this
        // copy until the range lands. The Arc owns the mapping and the
        // lock holds the preimage while this chunk's compares run.
        let host = unsafe {
            std::slice::from_raw_parts(chunk.shadow.data.add(chunk.from), chunk.to - chunk.from)
        };
        let before = &snapshot.mirror.bytes[chunk.from..chunk.to];
        let span = chunk.byte_to - chunk.byte_from;
        let mut byte_at = 0;
        let mut mask = 0u64;
        for bit in 0..chunk.piece_count {
            let piece_end =
                byte_at + (PIECE - (chunk.start_addr + byte_at) % PIECE).min(span - byte_at);
            if crate::compare::differ(
                &host[chunk.byte_from + byte_at..chunk.byte_from + piece_end],
                &before[chunk.byte_from + byte_at..chunk.byte_from + piece_end],
            ) {
                mask |= 1u64 << bit;
            }
            byte_at = piece_end;
        }
        if mask != 0 {
            words[chunk.word_offset].fetch_or(mask << chunk.bit_offset, Ordering::Relaxed);
        }
        debug_assert_eq!(byte_at, span);
        true
    };
    crate::workers::each_wide(chunks.len(), &|idx| {
        let chunk = &chunks[idx];
        // One snapshot lock per chunk (256 pieces at most). The snapshot
        // lives until this submission's last range lands, which follows
        // the scan, and its bytes, once taken, keep their value; the lock
        // only keeps a concurrent `writing_by` from moving `live` or
        // covering gaps while this chunk reads the mirror.
        let snapshots = match chunk.shadow.before.try_read() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => {
                // The lock is held for writing (a submission's snapshot
                // being taken): retry this chunk after the workers, with
                // a blocking read, instead of landing its whole range
                // serially — the range's compared chunks keep their bits.
                blocked[idx].store(true, Ordering::Relaxed);
                return;
            }
        };
        if !compare(chunk, &snapshots) {
            serial[chunk.index].store(true, Ordering::Relaxed);
        }
    });
    // The chunks that found the lock taken: their compares, waiting for
    // the writer (a snapshot being taken) to let go.
    for (idx, retry) in blocked.iter().enumerate() {
        if !retry.load(Ordering::Relaxed) {
            continue;
        }
        let chunk = &chunks[idx];
        let snapshots = chunk
            .shadow
            .before
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if !compare(chunk, &snapshots) {
            serial[chunk.index].store(true, Ordering::Relaxed);
        }
    }
    ChangedPieces {
        ranges,
        words,
        serial,
    }
}

/// The copy-back's unit: title memory is compared, read and written back
/// by page.
const PIECE: usize = PAGE;
/// At most this many bytes of pieces the GPU changed are read at once.
const RUN: usize = 16 * PIECE;

/// Whether refreshes and copy-backs work as W1 has them (see the module):
/// unless `XTP_SHADOW_ONCE=0`.
fn once() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        std::env::var("XTP_SHADOW_ONCE")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Whether title memory is copied with plain loads and stores: with
/// [`once`], unless `XTP_COPY_MODE=kernel` (diagnostics) asks for the
/// kernel's copy to time it.
fn plain() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() == 3 {
        return false;
    }
    once()
}

// One `rep movsb` that a fault ends (see [`try_copy`]). Windows x64: the
// destination, source and length come in rcx, rdx and r8; rdi and rsi are
// the callee's to keep, hence the unwind data.
core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl xtp_gpu_try_copy",
    "xtp_gpu_try_copy:",
    ".seh_proc xtp_gpu_try_copy",
    "pushq %rdi",
    ".seh_pushreg %rdi",
    "pushq %rsi",
    ".seh_pushreg %rsi",
    ".seh_endprologue",
    "movq %rcx, %rdi",
    "movq %rdx, %rsi",
    "movq %r8, %rcx",
    ".globl xtp_gpu_try_copy_moving",
    "xtp_gpu_try_copy_moving:",
    "rep movsb",
    ".globl xtp_gpu_try_copy_stopped",
    "xtp_gpu_try_copy_stopped:",
    "movq %rcx, %rax",
    "popq %rsi",
    "popq %rdi",
    "retq",
    ".seh_endproc",
    options(att_syntax)
);

unsafe extern "C" {
    /// Copies `len` bytes from `src` to `dst`; returns how many were left
    /// when a fault stopped it (0: all of them copied).
    fn xtp_gpu_try_copy(dst: *mut u8, src: *const u8, len: usize) -> usize;
    /// Its `rep movsb`, and the instruction after it.
    safe static xtp_gpu_try_copy_moving: u8;
    safe static xtp_gpu_try_copy_stopped: u8;
}

/// The kernel's page, the unit of protections and of what can be mapped.
const KERNEL_PAGE: usize = 4096;

thread_local! {
    /// The address the last fault at the copy's instruction on this thread
    /// could not access, as the system reported it (0: not reported).
    static FAULT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The stores into guarded blocks [`stopped`] let go on in this copy.
    static OPENED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(super) fn copy_instruction(ip: usize) -> bool {
    ip == &raw const xtp_gpu_try_copy_moving as usize
}

/// What plain reads of title memory know of its 4 KiB pages ([`PAGES`]).
///
/// A plain load of a page the title guarded (`PAGE_GUARD`) takes the guard
/// off before any handler runs, so a title access to the page in the
/// meantime raises nothing: under concurrent fills, the Codex review of
/// c4893c8 counted 672 such accesses of 60,390, and a thread's stack does
/// not grow past a guard page taken that way. The kernel's copy
/// (`ReadProcessMemory`) fails on a guarded page and leaves the guard
/// (`fills_leave_guard_pages_guarded`). So a page is read with plain loads
/// only once the kernel's copy has read it whole, and only until the title
/// changes its protection or its memory: it had no guard when the kernel's
/// copy read it, and a readable page gets one only by such a change (guard
/// pages otherwise come from reserved memory, a stack growing, which the
/// kernel's copy cannot read). The title's `VirtualProtect`
/// ([`crate::watch::title_virtual_protect`]) and the runtime's reports of
/// the title's memory changes ([`crate::watch::title_memory_remapped`])
/// make the pages of their range unread, with no plain read of them under
/// way meanwhile ([`title_changing`]): a guard the title puts on a page
/// reads had read whole is never met by one (the Codex review of 84a92e6
/// found it met once, and a title access then raised nothing). A guard a
/// plain read meets anyway sends the page to the kernel's copy until the
/// next such change.
///
/// Asking the system before each read is no option: `VirtualQuery`
/// measures the run of pages alike around the address (12 µs to 2 ms in
/// the title's pools, `crate::host::copy_mapped`), `QueryWorkingSetEx`
/// costs about a microsecond (xtp-loader's `crash.rs`), and a fill's
/// plain copy about 14 ns.
///
/// shortcut: what is still met. The runtime reports the title's commits
/// and frees after the call (xmem's `VirtualAlloc`, `VirtualFree` and
/// `XMemVirtualAlloc`): a page reads had read whole that the title commits
/// again with a guard (`MEM_COMMIT` with `PAGE_GUARD`, freed first or not)
/// is read plainly until the report. Calls that go around both hooks
/// (`VirtualProtectEx`, `NtProtectVirtualMemory`, `VirtualAlloc2`) are not
/// seen at all. A plain read meets such a guard ([`stopped`]), which goes
/// back at once ([`guard_again`]); a title access between the fault and
/// its return raises nothing. A report before such a commit (in xmem)
/// would close the first.
struct Pages([std::sync::OnceLock<Box<[AtomicU64; Pages::WORDS]>>; Pages::REGIONS]);

impl Pages {
    /// Pages per region (4 GiB), whose bits are allocated together the
    /// first time one is set.
    const REGION: usize = 1 << 20;
    /// Two bits per page.
    const WORDS: usize = Self::REGION / 32;
    /// Regions of the 47-bit user address space.
    const REGIONS: usize = 1 << 15;
    /// The first of a page's bits: read whole by the kernel's copy, and no
    /// guard met since. The one above it: a guard met there, until the
    /// title changes the page ([`title_changing`]).
    const READ: u64 = 1;

    const fn new() -> Pages {
        Pages([const { std::sync::OnceLock::new() }; Self::REGIONS])
    }

    /// The bits of page number `page`.
    fn bits(&self, page: usize) -> u64 {
        self.0
            .get(page / Self::REGION)
            .and_then(std::sync::OnceLock::get)
            .map_or(0, |words| {
                (words[page / 32 % Self::WORDS].load(Ordering::Relaxed) >> (page % 32 * 2)) & 3
            })
    }

    /// How many bytes from `at` (at most `len`) lie in pages whose `READ`
    /// bit is `read`.
    fn run(&self, at: usize, len: usize, read: bool) -> usize {
        let end = at.saturating_add(len);
        let mut page = at / KERNEL_PAGE;
        while page * KERNEL_PAGE < end && (self.bits(page) & Self::READ != 0) == read {
            page += 1;
        }
        (page * KERNEL_PAGE).clamp(at, end) - at
    }

    /// How many bytes from `at` (at most `len`) plain loads may read: in
    /// pages read whole by the kernel's copy. With a census too: the pages
    /// its guards are on are noted read when it guards them ([`census`],
    /// whose handler lets a read go on through them), and a guard of the
    /// title's met keeps the page from plain loads as without it (the Codex
    /// review of 84a92e6: before, a census let plain loads read every page,
    /// those a guard was met in too).
    fn readable(&self, at: usize, len: usize) -> usize {
        self.run(at, len, true)
    }

    /// How many bytes from `at` (at most `len`) lie in pages not read
    /// whole by the kernel's copy.
    fn unread(&self, at: usize, len: usize) -> usize {
        self.run(at, len, false)
    }

    /// Applies `change(word, its READ bits of the pages)` to the words of
    /// the pages of `[at, at + len)`; regions without bits are allocated
    /// with `allocate`, else skipped whole.
    fn update(&self, at: usize, len: usize, allocate: bool, change: impl Fn(u64, u64) -> u64) {
        use std::sync::atomic::Ordering::SeqCst;
        let (mut page, end) = (
            at / KERNEL_PAGE,
            at.saturating_add(len).div_ceil(KERNEL_PAGE),
        );
        while page < end {
            let Some(region) = self.0.get(page / Self::REGION) else {
                return;
            };
            let words = if allocate {
                Some(region.get_or_init(|| {
                    let words: Box<[AtomicU64]> =
                        (0..Self::WORDS).map(|_| AtomicU64::new(0)).collect();
                    words.try_into().unwrap()
                }))
            } else {
                region.get()
            };
            let Some(words) = words else {
                page = (page / Self::REGION + 1) * Self::REGION;
                continue;
            };
            let count = (end - page).min(32 - page % 32);
            // The READ bits of `count` pages (1 to 32) from `page`.
            let read = (0x5555_5555_5555_5555u64 >> (64 - 2 * count)) << (page % 32 * 2);
            let _ = words[page / 32 % Self::WORDS]
                .fetch_update(SeqCst, SeqCst, |w| Some(change(w, read)));
            page += count;
        }
    }

    /// The kernel's copy read `[at, at + len)` whole: plain loads may read
    /// its pages, but those a guard was met in. Only within a [`Reading`],
    /// which says whether a change of the title's memory is under way.
    fn note_read(&self, at: usize, len: usize) {
        self.update(at, len, true, |w, read| w | (read & !(w >> 1)));
    }

    /// A guard is on the pages of `[at, at + len)`: the kernel's copy reads
    /// them until the title changes them.
    fn note_guarded(&self, at: usize, len: usize) {
        self.update(at, len, true, |w, read| (w | (read << 1)) & !read);
    }

    /// The pages of `[at, at + len)` could not be read: the kernel's copy
    /// reads them next, until it reads them whole.
    fn forget_read(&self, at: usize, len: usize) {
        self.update(at, len, false, |w, read| w & !read);
    }

    /// Forgets all of `[at, at + len)`: memory new to reads.
    fn forget(&self, at: usize, len: usize) {
        self.update(at, len, false, |w, read| w & !(read | (read << 1)));
    }
}

/// What plain reads of title memory know of its pages ([`Pages`]).
static PAGES: Pages = Pages::new();

/// Slots of the threads' reads under way ([`Reading`]), a thread's for as
/// long as it lives. A thread past them reads with the kernel's copy alone.
const SLOTS: usize = 512;

/// A thread's slot: the epoch its read under way began in, plus one (0:
/// none), in two cache lines of its own (the adjacent line is prefetched
/// with a line).
#[repr(align(128))]
struct ReadSlot {
    reading: AtomicU64,
    owned: std::sync::atomic::AtomicBool,
}

static READERS: [ReadSlot; SLOTS] = [const {
    ReadSlot {
        reading: AtomicU64::new(0),
        owned: std::sync::atomic::AtomicBool::new(false),
    }
}; SLOTS];
/// How many slots from the first a thread ever owned.
static OWNED: AtomicUsize = AtomicUsize::new(0);
/// The epoch reads begin in: a change moves it on, then waits for the
/// reads begun before ([`drain`]).
static EPOCH: AtomicU64 = AtomicU64::new(0);
/// How many changes of title memory are under way ([`title_changing`]),
/// and their ranges of 4 KiB pages.
static CHANGING: AtomicUsize = AtomicUsize::new(0);
static CHANGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// A thread's slot of [`READERS`], given back when the thread ends, and
/// how deep its reads are.
struct Mine {
    slot: Option<usize>,
    depth: std::cell::Cell<usize>,
}

impl Mine {
    fn claim() -> Mine {
        use std::sync::atomic::Ordering::{AcqRel, Relaxed, SeqCst};
        let slot = (0..SLOTS).find(|&i| {
            READERS[i]
                .owned
                .compare_exchange(false, true, AcqRel, Relaxed)
                .is_ok()
        });
        if let Some(i) = slot {
            // Before the thread's first read: a change that does not see it
            // here saw no read of it ([`drain`]).
            OWNED.fetch_max(i + 1, SeqCst);
            OWN.set(Some(i));
        }
        Mine {
            slot,
            depth: std::cell::Cell::new(0),
        }
    }
}

impl Drop for Mine {
    fn drop(&mut self) {
        if let Some(i) = self.slot {
            let _ = OWN.try_with(|own| own.set(None));
            READERS[i].reading.store(0, Ordering::Release);
            READERS[i].owned.store(false, Ordering::Release);
        }
    }
}

thread_local! {
    static MINE: Mine = Mine::claim();
    /// [`MINE`]'s slot, for a change on this thread (which claims none).
    static OWN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The 4 KiB pages of `[at, at + len)` (that of `at` at least), as the
/// addresses of the first and of the one past the last.
fn pages_of(at: usize, len: usize) -> (usize, usize) {
    let end = at.saturating_add(len.max(1));
    (
        at & !(KERNEL_PAGE - 1),
        end.div_ceil(KERNEL_PAGE).saturating_mul(KERNEL_PAGE),
    )
}

/// Whether a change of title memory under way covers a page of
/// `[at, at + len)` ([`title_changing`]).
fn changing_over(at: usize, len: usize) -> bool {
    use std::sync::atomic::Ordering::SeqCst;
    if CHANGING.load(SeqCst) == 0 {
        return false;
    }
    let (from, to) = pages_of(at, len);
    lock(&CHANGES).iter().any(|&(a, b)| a < to && from < b)
}

/// A read of title memory `[at, at + len)` ([`read_title`],
/// [`read_pieces`], [`read_whole`]), in its thread's slot while it lasts,
/// if no change of title memory over its range is under way: it may then
/// load pages plainly and note the pages the kernel's copy read whole.
/// Else it reads with the kernel's copy alone and notes nothing: what it
/// reads may be from before the change ([`title_changing`]).
///
/// A read costs two plain stores into its thread's slot and the loads of
/// the epoch and of the changes' count: no locked instruction, which would
/// flush the write-combining buffers of the fill's destination (an upload
/// heap of a discrete card): two atomic additions made a 64-byte fill into
/// write-combined memory take 117 ns instead of 18 (`fills_cost`). The
/// order between the slot's store and the count's load, which the processor
/// may swap, is the change's to make: it flushes every thread's stores
/// before it looks at the slots ([`drain`], an asymmetric barrier).
struct Reading {
    /// Whether it is in its thread's slot, and may read plainly.
    entered: bool,
    free: bool,
}

impl Reading {
    fn of(at: usize, len: usize) -> Reading {
        use std::sync::atomic::Ordering::Relaxed;
        let entered = MINE
            .try_with(|mine| {
                let Some(i) = mine.slot else {
                    return false;
                };
                let depth = mine.depth.get();
                if depth == 0 {
                    READERS[i].reading.store(EPOCH.load(Relaxed) + 1, Relaxed);
                    std::sync::atomic::compiler_fence(Ordering::SeqCst);
                }
                mine.depth.set(depth + 1);
                true
            })
            .unwrap_or(false);
        Reading {
            entered,
            free: entered && !changing_over(at, len),
        }
    }

    /// [`Pages::readable`]; none during a change.
    fn readable(&self, at: usize, len: usize) -> usize {
        if self.free {
            PAGES.readable(at, len)
        } else {
            0
        }
    }

    /// [`Pages::unread`]; all of it during a change.
    fn unread(&self, at: usize, len: usize) -> usize {
        if self.free {
            PAGES.unread(at, len)
        } else {
            len
        }
    }

    /// [`Pages::note_read`]; nothing during a change.
    fn note_read(&self, at: usize, len: usize) {
        if self.free {
            PAGES.note_read(at, len);
        }
    }

    /// [`Pages::note_guarded`]; nothing during a change (the guard found
    /// may be one the change takes off).
    fn note_guarded(&self, at: usize, len: usize) {
        if self.free {
            PAGES.note_guarded(at, len);
        }
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        let _ = MINE.try_with(|mine| {
            let depth = mine.depth.get() - 1;
            mine.depth.set(depth);
            if let (0, Some(i)) = (depth, mine.slot) {
                std::sync::atomic::compiler_fence(Ordering::SeqCst);
                READERS[i].reading.store(0, Ordering::Release);
            }
        });
    }
}

/// Waits for the reads begun before now ([`Reading`]): moves the epoch on,
/// flushes every thread's stores (`FlushProcessWriteBuffers`: each
/// processor running one of the process's threads serializes), then waits
/// until no slot holds a read begun in an epoch before. A read that stored
/// its slot before the flush is seen here; one that stores it after it
/// loads the changes' count after it too, and sees this change listed (the
/// caller listed it first). This thread's own read is not waited for (it
/// cannot end first); only a test changes title memory from within a read.
fn drain() {
    use std::sync::atomic::Ordering::{Acquire, SeqCst};
    let now = EPOCH.fetch_add(1, SeqCst) + 1;
    // SAFETY: a plain call.
    unsafe { windows_sys::Win32::System::Threading::FlushProcessWriteBuffers() };
    let own = OWN.try_with(std::cell::Cell::get).ok().flatten();
    for (i, slot) in READERS.iter().enumerate().take(OWNED.load(SeqCst)) {
        if Some(i) == own {
            continue;
        }
        loop {
            let began = slot.reading.load(Acquire);
            if began == 0 || began > now {
                break;
            }
            std::thread::yield_now();
        }
    }
}

/// A change of title memory under way ([`title_changing`]), until dropped.
#[must_use]
pub(crate) struct TitleChange {
    pages: (usize, usize),
}

/// Title memory `[at, at + len)` changes: its protection (the title's
/// `VirtualProtect`, [`crate::watch::title_virtual_protect`], which holds
/// the change until its call is made), or what it is (the runtime's report
/// after a commit, a free or a view mapped, before a view unmapped,
/// [`crate::watch::title_memory_remapped`]). Until it is dropped, reads
/// over its range read with the kernel's copy alone and note nothing. The
/// reads under way, which may load its pages plainly or note them read as
/// they were before, are waited for; then what reads learned of its pages
/// is forgotten ([`Pages`]): the kernel's copy reads them first again,
/// which fails on a guard and leaves it.
///
/// So a guard the title puts on a page reads had read whole is never met
/// by a plain read (the Codex review of 84a92e6: one fill met it, and a
/// title access before the guard was back raised nothing), and the title's
/// own `VirtualProtect` of a page is never made while [`guard_again`] puts
/// back a guard a plain read met there, nor undoes its call.
///
/// The reads waited for are short: a plain copy, a kernel's copy (which
/// may wait for the guards' lock, never taken while a change waits), a
/// query where a copy stopped. A change made from within a read (only a
/// test does) does not wait for that read.
pub(crate) fn title_changing(at: usize, len: usize) -> TitleChange {
    use std::sync::atomic::Ordering::SeqCst;
    let pages = pages_of(at, len);
    lock(&CHANGES).push(pages);
    CHANGING.fetch_add(1, SeqCst);
    drain();
    PAGES.forget(pages.0, pages.1 - pages.0);
    TitleChange { pages }
}

impl Drop for TitleChange {
    fn drop(&mut self) {
        let mut changes = lock(&CHANGES);
        if let Some(i) = changes.iter().position(|&p| p == self.pages) {
            changes.swap_remove(i);
        }
        CHANGING.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The census guarded `[at, at + len)` itself ([`census`]): its handler
/// lets plain loads go on through its guards, so they may read its pages,
/// but those a guard of the title's was met in, and but while the title
/// changes them.
#[cfg(any(test, feature = "diagnostics"))]
fn census_guarded(at: usize, len: usize) {
    Reading::of(at, len).note_read(at, len);
}

/// The copy's vectored handler: a fault at its `rep movsb` ends the copy
/// (the instruction after it returns what was left), the address that
/// faulted noted in [`FAULT`]. It looks at nothing else.
///
/// A store into a block the guard of view memory made read-only goes to
/// the guard first ([`crate::watch::writing`] opens it, as the guard's own
/// handler does), and on once the page is writable: both handlers come
/// first ahead of the crash reporter's, so the one registered last is
/// called first, and that depends on what ran first. Ended there, a copy
/// into title memory fell back to the kernel's ([`write_title`]), which
/// fails on a block a refresh guarded again meanwhile: the GPU's bytes
/// were lost without a word.
///
/// Reads of title memory meet a title's guard page (`PAGE_GUARD`) only
/// where the title guarded a page the kernel's copy had read whole, and
/// XTP's hooks did not see it ([`Pages`]): the system took the guard off at
/// the fault; the page goes back to the kernel's copy until the title
/// changes it, and [`guard_again`] puts the guard back before the copy
/// stops.
unsafe extern "system" fn stopped(
    info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS,
) -> i32 {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, STATUS_GUARD_PAGE_VIOLATION,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    /// At most this many guarded blocks opened per copy (a refresh may
    /// guard a block again before the store is made again).
    const OPENINGS: u32 = 16;
    const WRITE: usize = 1;
    // SAFETY: the system passes the exception being dispatched.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    // The census's guards, from any code: the system took the guard off,
    // and the access goes on (the copy's too). A write that faults while
    // the census changes a block's protection goes on once it is done.
    #[cfg(any(test, feature = "diagnostics"))]
    if record.NumberParameters >= 2 {
        let (kind, at) = (
            record.ExceptionInformation[0],
            record.ExceptionInformation[1],
        );
        let going_on = match record.ExceptionCode {
            STATUS_GUARD_PAGE_VIOLATION => census::fault(kind == WRITE, at, context.Rip as usize),
            EXCEPTION_ACCESS_VIOLATION if kind == WRITE => census::settle(at, context.Rip as usize),
            _ => false,
        };
        if going_on {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == 0
        && crate::watch::read_fault(
            record.ExceptionInformation[1],
            !copy_instruction(context.Rip as usize),
        )
    {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    let faults = [
        EXCEPTION_ACCESS_VIOLATION,
        EXCEPTION_IN_PAGE_ERROR,
        STATUS_GUARD_PAGE_VIOLATION,
    ];
    if context.Rip != &raw const xtp_gpu_try_copy_moving as u64
        || !faults.contains(&record.ExceptionCode)
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // Access violations, in-page errors and guard pages give the address.
    let at = if record.NumberParameters >= 2 {
        record.ExceptionInformation[1]
    } else {
        0
    };
    if record.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == 0
    {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
        // A read: the system took the title's guard off; it goes back on
        // before the copy ends, and reads of the page take the kernel's
        // copy from now on. (A write takes it off, as `WriteProcessMemory`
        // does.) The faulting thread's last error stays its own.
        PAGES.note_guarded(at, 1);
        #[cfg(test)]
        tests::met(at);
        // SAFETY: plain reads and writes of this thread's last error.
        let error = unsafe { GetLastError() };
        guard_again(at);
        // SAFETY: as above.
        unsafe { SetLastError(error) };
    }
    if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == WRITE
        && OPENED.get() < OPENINGS
    {
        use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
        // The faulting thread's last error stays its own (it may be the
        // title's): opening the other views of a page fails where one is
        // unmapped meanwhile, as the guard's handler knows.
        // SAFETY: plain reads and writes of this thread's last error.
        let error = unsafe { GetLastError() };
        let opened = crate::watch::write_fault(at, false);
        // SAFETY: as above.
        unsafe { SetLastError(error) };
        if opened {
            OPENED.set(OPENED.get() + 1);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
    }
    FAULT.set(at);
    #[cfg(test)]
    {
        // A string instruction may stop short of the faulting byte (fast
        // strings move blocks): as if this one had stopped `lag` bytes
        // before it.
        let lag = tests::LAG.replace(0) as u64;
        context.Rcx += lag;
        context.Rsi -= lag;
        context.Rdi -= lag;
    }
    context.Rip = &raw const xtp_gpu_try_copy_stopped as u64;
    EXCEPTION_CONTINUE_EXECUTION
}

/// Registers [`stopped`], once, first, ahead of the crash reporter's:
/// before the first plain copy, and before the census guards a page.
fn install() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static HANDLER: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that only moves past the copy's instruction (the
    // guard of a title page it met put back), opens a guarded block as the
    // guard's own handler does, or lets an access to a page the census
    // guarded go on.
    HANDLER.call_once(|| unsafe {
        #[cfg(any(test, feature = "diagnostics"))]
        census::find_our_image();
        AddVectoredExceptionHandler(1, Some(stopped));
    });
}

/// Puts back the guard (`PAGE_GUARD`) of the 4 KiB page of `at`, which a
/// plain read just took off ([`stopped`]), on the protection the fault left
/// and on nothing else. Ported from Marvisak/VIctory#1010 (79c9b93) by
/// TG0000. The guard is the title's: a guard page of one of its threads'
/// stacks (without it, the stack does not grow and overflows later), or its
/// own access tracking. `ReadProcessMemory` fails on a guarded page and
/// leaves the guard (`fills_leave_guard_pages_guarded`); `WriteProcessMemory`
/// writes the page and takes the guard off, and so does a plain write
/// ([`write_title`], `writes_treat_guard_pages_as_the_kernel_does`).
///
/// Not while a change of the page is under way ([`title_changing`]). The
/// title's `VirtualProtect` waits for the read that met the guard: it is
/// made after this, never between its query and its call, nor between the
/// call and its undo (the Codex review of 84a92e6: the undo could put an
/// older protection over the title's `PAGE_EXECUTE_READ`). A report of new
/// memory there (freed, then committed at the same address) leaves it as
/// the title committed it.
///
/// The protection is asked first, with the page's allocation, and the guard
/// stays on only if the call finds that very protection under it and the
/// page in that allocation after it (its base). Else (a change made around
/// the hooks between the steps) the call is undone, unless the page no
/// longer has ours then: a later change stays as it is
/// (`the_guard_put_back_leaves_the_titles_protection_changes`).
///
/// shortcut: what stays open. A title access between the fault and the
/// guard's return raises nothing (the query measures the run of pages
/// alike around the page, up to milliseconds in a big pool). A page freed
/// and committed again at the same address before the report of it is
/// under way gets the guard: the runtime reports frees and commits after
/// the call, and a commit in the same reservation keeps the allocation's
/// base. Calls around the hooks may change the page between the steps.
/// All only where a plain read met a guard at all ([`Pages`]).
fn guard_again(at: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect,
        VirtualQuery,
    };
    let page = at & !(KERNEL_PAGE - 1);
    // The page's allocation (its base) and protection, if committed.
    let query = || {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(page as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.State == MEM_COMMIT).then_some((info.AllocationBase as usize, info.Protect))
    };
    let protect = |protection: u32| {
        let mut old = 0;
        // SAFETY: only this page's protection changes; the call fails if the
        // page is gone meanwhile.
        (unsafe { VirtualProtect(page as *const _, 1, protection, &mut old) } != 0).then_some(old)
    };
    // What the fault left: committed, readable and unguarded. Else the page
    // is gone, or guarded again (by the title, or by another copy that met
    // the guard too), or the title changed it since.
    let Some((base, left)) = query().filter(|&(_, p)| p & (PAGE_GUARD | PAGE_NOACCESS) == 0) else {
        return;
    };
    #[cfg(test)]
    tests::guarding_again(1, page);
    // The title changes the page now (its `VirtualProtect`, which waits for
    // this read), or the runtime reports new memory there: no guard of ours
    // goes on what it makes.
    if changing_over(page, KERNEL_PAGE) {
        return;
    }
    let Some(old) = protect(left | PAGE_GUARD) else {
        return;
    };
    if old & !PAGE_GUARD == left && query().is_some_and(|(now, _)| now == base) {
        return;
    }
    #[cfg(test)]
    tests::guarding_again(2, page);
    // Another protection under the call, or another allocation, made
    // around the hooks: back to what the call found, if nothing changed it
    // again since.
    if query().is_some_and(|(_, p)| p == left | PAGE_GUARD) {
        protect(old);
    }
}

/// Whether `at` is committed memory that can be written now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && can_write(info.Protect)
}

/// Whether committed memory of protection `protect` can be written.
fn can_write(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let writes = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    protect & PAGE_GUARD == 0 && protect & writes != 0
}

/// Copies `len` bytes from `src` to `dst` with plain loads and stores;
/// returns how many were left from the first 4 KiB page of either that
/// could not be accessed (0: all of them copied), every byte before it
/// copied. The kernel's copy reports such a page instead of faulting, but
/// runs at 1 GB/s or less, and title memory can be unmapped or decommitted
/// under a copy at any time (by the title's other threads): here a
/// vectored handler turns a fault at the copy's `rep movsb` into its end
/// ([`stopped`]).
///
/// A string instruction's registers say how far it got, which may be short
/// of the faulting byte: the processor may move blocks at a time (fast
/// strings), and on a fault keeps only that the iterations before the
/// registers are done. So the copy is made again from there up to the 4
/// KiB page of the address the system reported, and only that page is out
/// of reach. (Before, the bytes between were taken for unreadable: zeros
/// in the copy, a readable piece left out of the copy-back.) The stores
/// past where it stopped (if any) are only what the copy would have
/// stored.
///
/// # Safety
///
/// `dst` and `src` are `len` bytes that do not overlap, of which every page
/// that is accessible may be read (`src`) and written (`dst`): title memory,
/// or memory of ours no reference points to meanwhile.
unsafe fn try_copy(dst: *mut u8, src: *const u8, len: usize) -> usize {
    install();
    // Every byte before `at` is copied; `[at, end)` is left to copy.
    let (mut at, mut end) = (0, len);
    while at < end {
        FAULT.set(0);
        OPENED.set(0);
        // SAFETY: as the caller vouches; a fault ends the copy.
        let left = unsafe { xtp_gpu_try_copy(dst.add(at), src.add(at), end - at) };
        if left == 0 {
            at = end;
            break;
        }
        let stop = end - left;
        // The faulting page, as an offset in the copy, if the system said
        // where in the part not copied yet; else where the copy stopped.
        let fault = FAULT.get();
        let page = [src as usize, dst as usize]
            .into_iter()
            .find(|&base| (base + stop..base + end).contains(&fault))
            .map_or(stop, |base| {
                (fault & !(KERNEL_PAGE - 1)).max(base + stop) - base
            });
        if page == stop {
            return len - stop;
        }
        (at, end) = (stop, page);
    }
    len - at
}

/// Fills upload memory with plain loads of title memory (TG0000, VIctory
/// #1010). XTP's handler goes on past a page that cannot be read and keeps
/// the readable bytes on both sides, from an unaligned start too
/// ([`read_title`]: the title's guard pages stay guarded, copy-backs still
/// pending are read). With `XTP_SHADOW_ONCE=0`, the kernel's copy.
///
/// # Safety
///
/// `dst` désigne `len` octets accessibles en écriture, réservés à la liste
/// et disjoints de la source. Les pages lisibles de `src` appartiennent au titre.
pub(super) unsafe fn fill_upload(dst: *mut u8, src: usize, len: usize) {
    // Les modes de mesure gardent leur copie brute, absente ou noyau, et
    // `XTP_SHADOW_ONCE=0` celle du noyau d’avant W1 ([`plain`]).
    #[cfg(feature = "diagnostics")]
    let measured = crate::copystat::mode() != 0;
    #[cfg(not(feature = "diagnostics"))]
    let measured = false;
    if measured || !plain() {
        crate::host::copy_mapped(dst, src as *const u8, len, false);
        return;
    }
    if len >= 1 << 20 && crate::workers::wide() && !crate::workers::in_wide() {
        let dst = dst as usize;
        crate::workers::each_wide(page_chunk_count(src, src + len), &|i| {
            let (lo, hi) = page_chunk_bounds(src, src + len, i);
            // SAFETY: the chunks partition the caller's disjoint source and
            // destination. A chunk is at most WIDE_COPY_CHUNK bytes.
            unsafe { fill_upload((dst + (lo - src)) as *mut u8, lo, hi - lo) };
        });
        return;
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let _zeros = read_title(dst, src, len);
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::MoveUs, moved.elapsed().as_micros() as u64);
        if _zeros != 0 {
            add(C::Fallbacks, 1);
            add(C::Unmapped, _zeros as u64);
        }
    }
}

/// Copies title memory `[src, src + len)` into memory of ours at `dst`
/// with plain loads; what cannot be read is left as zeros (as the kernel's
/// copy did). Returns the bytes zeroed.
///
/// Plain loads read only pages the kernel's copy has read whole since the
/// title last changed them, and none while the title changes a page of the
/// range ([`Reading`]); the others go through the kernel's copy
/// ([`read_by_kernel`]), which leaves a title's guard in place and gives
/// zeros for its page, as before 0751149 ([`Pages`]: no read takes a guard
/// the page had when reads first met it, nor one the title put on it
/// since).
/// What a plain copy stops at goes through it too, where committed: a
/// copy-back view still pending that the handler did not open (the guards'
/// lock poisoned: `crate::watch::read_fault` gives up) is pinned and read
/// again, by 4 KiB page, so that a page no access is for next to it in
/// the same region zeroes only itself; a guard met (put back by
/// [`stopped`]) gives zeros.
///
/// A fill does not mix bytes from before and after a copy-back's merge
/// when a fault cuts it: before it, the step waits for the submissions
/// whose GPU writes its range to end, copy-back included (`Batch::settle`),
/// and a publication from another one does not change the bytes of that
/// range (`crate::readmap::Owners::publish` changes only what its GPU
/// wrote). Only a title write during the copy could change them, with the
/// kernel's copy too.
fn read_title(dst: *mut u8, src: usize, len: usize) -> usize {
    #[cfg(test)]
    tests::TITLE_READS.set(tests::TITLE_READS.get() + 1);
    let reading = Reading::of(src, len);
    let (mut at, mut zeros) = (0, 0);
    while at < len {
        let plain = reading.readable(src + at, len - at);
        if plain == 0 {
            let n = reading.unread(src + at, len - at);
            // SAFETY: inside our memory, which nothing else references meanwhile.
            let piece = unsafe { std::slice::from_raw_parts_mut(dst.add(at), n) };
            zeros += read_by_kernel(src + at, piece, &reading);
            at += n;
            continue;
        }
        // SAFETY: our memory, `plain` bytes; title memory a fault leaves alone.
        let left = unsafe { try_copy(dst.add(at), (src + at) as *const u8, plain) };
        at += plain - left;
        if left == 0 {
            continue;
        }
        let out = reach(src + at, false);
        let n = out.len.min(len - at);
        PAGES.forget_read(src + at, n);
        // SAFETY: inside our memory, which nothing else references meanwhile.
        let piece = unsafe { std::slice::from_raw_parts_mut(dst.add(at), n) };
        zeros += if out.committed {
            read_by_kernel(src + at, piece, &reading)
        } else {
            piece.fill(0);
            n
        };
        at += n;
    }
    zeros
}

/// Reads all of `[src, src + dst.len())` with plain loads ([`read_title`]).
/// Returns `true` only when every byte was read cleanly (`zeros == 0`), in
/// which case all of `dst` is initialized; returns `false` if any page could
/// not be read or user-mode plain reads are disabled (`!plain()`).
pub(crate) fn read_title_all(dst: &mut [std::mem::MaybeUninit<u8>], src: usize) -> bool {
    read_title_all_with(dst, src, crate::workers::wide())
}

/// [`read_title_all`] with explicit worker-pool selection (`wide`). When
/// `dst.len() >= WIDE_COPY_CHUNK`, `wide` is true, and the caller is not
/// already inside an [`crate::workers::each_wide`] worker, fans out
/// page-aligned `512 KiB` chunks across worker threads.
pub(crate) fn read_title_all_with(
    dst: &mut [std::mem::MaybeUninit<u8>],
    src: usize,
    wide: bool,
) -> bool {
    let len = dst.len();
    if len == 0 {
        return true;
    }
    if !plain() {
        return false;
    }
    let Some(end) = src.checked_add(len) else {
        return false;
    };
    if len >= WIDE_COPY_CHUNK && wide && !crate::workers::in_wide() {
        let chunks = page_chunk_count(src, end);
        if chunks >= 2 {
            #[derive(Clone, Copy)]
            struct SendPtr(*mut u8);
            // SAFETY: each worker index `idx` writes only to its disjoint
            // `[lo - src .. hi - src)` subrange inside `dst`.
            unsafe impl Send for SendPtr {}
            // SAFETY: as above.
            unsafe impl Sync for SendPtr {}

            let dst_base = SendPtr(dst.as_mut_ptr().cast::<u8>());
            let failed = std::sync::atomic::AtomicBool::new(false);
            crate::workers::each_wide(chunks, &|idx| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let base = dst_base;
                let (lo, hi) = page_chunk_bounds(src, end, idx);
                // SAFETY: `lo >= src`, `hi <= end`, and `[lo - src .. hi - src)`
                // are pairwise disjoint across all `idx` within `dst`.
                let chunk_dst = unsafe { base.0.add(lo - src) };
                if read_title(chunk_dst, lo, hi - lo) != 0 {
                    failed.store(true, Ordering::Relaxed);
                }
            });
            return !failed.into_inner();
        }
    }
    read_title(dst.as_mut_ptr().cast::<u8>(), src, len) == 0
}

/// Reads title memory at `src` into `dst` with the kernel's copy, which
/// fails on a guarded page and leaves its guard: 64 KiB at a time, then by
/// 4 KiB page in a piece that fails, as `crate::host::copy_mapped` does;
/// zeros where a page cannot be read, up to the end of a region that is not
/// committed. Notes the pages it reads whole (in `reading`), and those it
/// finds guarded ([`PAGES`]). Returns the bytes zeroed.
fn read_by_kernel(src: usize, dst: &mut [u8], reading: &Reading) -> usize {
    const PIECE_READ: usize = 64 << 10;
    let len = dst.len();
    let (mut at, mut zeros) = (0, 0);
    // Up to where (an offset in `dst`) a query found memory that cannot be
    // read, and whether it is committed.
    let (mut queried, mut committed) = (0, true);
    while at < len {
        if at < queried && !committed {
            let end = queried.min(len);
            dst[at..end].fill(0);
            zeros += end - at;
            at = end;
            continue;
        }
        let end = (at + PIECE_READ - (src + at) % PIECE_READ).min(len);
        if read_kernel(src + at, &mut dst[at..end], reading) {
            at = end;
            continue;
        }
        while at < end {
            let page_end = (at + KERNEL_PAGE - (src + at) % KERNEL_PAGE).min(end);
            if read_kernel(src + at, &mut dst[at..page_end], reading) {
                at = page_end;
                continue;
            }
            if at >= queried {
                let out = reach(src + at, false);
                if out.guarded {
                    reading.note_guarded(src + at, out.len);
                }
                (queried, committed) = (at + out.len, out.committed);
                if !committed {
                    break;
                }
            }
            dst[at..page_end].fill(0);
            zeros += page_end - at;
            at = page_end;
        }
    }
    zeros
}

/// [`crate::host::read_into`] (the kernel's copy, which pins a copy-back
/// still pending and reads it again), the pages read whole noted, unless
/// the title changes them now ([`Reading::note_read`]).
fn read_kernel(src: usize, dst: &mut [u8], reading: &Reading) -> bool {
    let whole = crate::host::read_into(src as *const u8, dst);
    if whole && !dst.is_empty() {
        reading.note_read(src, dst.len());
    }
    whole
}

/// Reads title memory at `src` into `dst`: with one copy where it can all
/// be read, else the pieces that can be (Marvisak/VIctory#1124: a range
/// shorter than a piece can still cross a piece boundary, and a read that
/// fails keeps the readable pieces). Returns the parts read, as offsets in
/// `dst`: whole pieces of title memory, but at `dst`'s ends. With the
/// kernel's copy where a page of it was not read whole by it yet, or the
/// title changes one now ([`Reading`]).
fn read_pieces(src: usize, dst: &mut [u8]) -> Vec<(usize, usize)> {
    let len = dst.len();
    let reading = Reading::of(src, len);
    // The end of the piece holding `at` (an offset in `dst`).
    let piece_end = |at: usize| (at + PIECE - (src + at) % PIECE).min(len);
    let mut parts: Vec<(usize, usize)> = Vec::new();
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackRead, len as u64);
    if !plain() || reading.readable(src, len) < len {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackReads, 1);
        if read_kernel(src, dst, &reading) {
            parts.push((0, len));
            return parts;
        }
        // Not all of it is mapped: piece by piece.
        let mut at = 0;
        while at < len {
            let end = piece_end(at);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackReads, 1);
            if read_kernel(src + at, &mut dst[at..end], &reading) {
                match parts.last_mut() {
                    Some(last) if last.1 == at => last.1 = end,
                    _ => parts.push((at, end)),
                }
            }
            at = end;
        }
        return parts;
    }
    let mut at = 0;
    while at < len {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackReads, 1);
        #[cfg(test)]
        tests::READS.set(tests::READS.get() + 1);
        // SAFETY: our buffer, from `at` to its end; title memory a fault
        // leaves alone.
        let left = unsafe { try_copy(dst[at..].as_mut_ptr(), (src + at) as *const u8, len - at) };
        if left == 0 {
            parts.push((at, len));
            break;
        }
        // Read up to the piece the fault is in, which is left out whole.
        let stop = len - left;
        let read = stop.saturating_sub((src + stop) % PIECE).max(at);
        if read > at {
            parts.push((at, read));
        }
        // Past what cannot be read, to the end of the piece it ends in.
        let past = stop + out_of_reach(src + stop, false).min(len - stop);
        at = if past < len && !(src + past).is_multiple_of(PIECE) {
            piece_end(past)
        } else {
            past
        };
    }
    parts
}

/// How many bytes cannot be read (with `write`, written) from `at`, where
/// a copy faulted: to the end of its region if that is not committed or
/// not readable (writable), else (a page that changed since, or failed
/// otherwise) to the end of its 4 KiB page. One query per region out of
/// reach: the kernel's copy tried each 4 KiB page of it.
fn out_of_reach(at: usize, write: bool) -> usize {
    reach(at, write).len
}

/// What a query says of title memory from `at` ([`reach`]).
struct Reach {
    /// The bytes [`out_of_reach`] counts.
    len: usize,
    /// Whether they are committed (the query failed: no more than a 4 KiB
    /// page, taken for committed).
    committed: bool,
    /// Whether they are guarded (`PAGE_GUARD`).
    guarded: bool,
}

/// [`out_of_reach`], and what those bytes are.
fn reach(at: usize, write: bool) -> Reach {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let page_end = KERNEL_PAGE - at % KERNEL_PAGE;
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    let committed = info.State == MEM_COMMIT;
    let reachable = committed
        && if write {
            can_write(info.Protect)
        } else {
            info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
        };
    if n == 0 || reachable {
        return Reach {
            len: page_end,
            committed: true,
            guarded: false,
        };
    }
    let end = (info.BaseAddress as usize + info.RegionSize)
        .saturating_sub(at)
        .max(page_end);
    Reach {
        len: end,
        committed,
        guarded: committed && info.Protect & PAGE_GUARD != 0,
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it cannot be
/// read. With the kernel's copy where a page of it was not read whole by it
/// yet, or the title changes one now ([`Reading`]).
fn read_whole(src: usize, dst: &mut [u8]) -> bool {
    let reading = Reading::of(src, dst.len());
    if !plain() || reading.readable(src, dst.len()) < dst.len() {
        return read_kernel(src, dst, &reading);
    }
    // SAFETY: our buffer; title memory a fault leaves alone.
    unsafe { try_copy(dst.as_mut_ptr(), src as *const u8, dst.len()) == 0 }
}

/// Writes `len` bytes of ours at `src` into title memory at `dst`, whose
/// guarded blocks the caller opened ([`crate::watch::writing`]; one a
/// refresh guarded again meanwhile is opened at the store's fault,
/// [`stopped`]): plain stores where it is mapped and writable, the pages
/// that are not left alone, as the kernel's copy left them before W1.
/// (Before, the kernel's copy took over from the first such page, and it
/// fails on a block a refresh guarded again meanwhile: the GPU's bytes
/// there were lost without a word.)
fn write_title(dst: usize, src: *const u8, len: usize) {
    if !plain() {
        crate::host::write_mapped(dst as *mut u8, src, len);
        return;
    }
    let (mut at, mut again) = (0, usize::MAX);
    while at < len {
        // SAFETY: title memory, as the caller vouches; a fault ends it.
        let left = unsafe { try_copy((dst + at) as *mut u8, src.wrapping_add(at), len - at) };
        if left == 0 {
            break;
        }
        at = len - left;
        // Writable since the fault (opened, or mapped again): once more.
        if at != again && writable(dst + at) {
            again = at;
            continue;
        }
        at += out_of_reach(dst + at, true).min(left);
    }
}

/// First-touch census of the copy-back (diagnostics; `XTP_COPYBACK_CENSUS`,
/// docs/analysis/lazy-copyback.md): of the title memory copy-backs cover,
/// how much the CPU touches before the GPU writes it again. The idea is xcl
/// issue #1640's (its census found about 96 % of the GPU's stores into
/// title memory overwritten before any CPU read); none of its code is
/// taken.
///
/// After each copy-back ([`Shadow::copy_back`], [`Shadow::write_back`]),
/// every 4 KiB page of its range gets a guard (`PAGE_GUARD`); the first
/// access to a page faults once into [`stopped`], which counts it (a read
/// or a write, by XTP's code or another's) and lets it go on: the system
/// takes the guard off. The next copy-back over the page counts what no
/// access reached as written again by the GPU first. Only what the copy-back
/// covers is counted: the GPU's bytes it writes back, and the whole range it
/// compares, which a copy-back on first touch would leave alone.
///
/// Which memory gets guards: with `XTP_COPYBACK_CENSUS=1`, only blocks the
/// guard of view memory keeps read-only ([`crate::watch`]). The runtime opens
/// those before every kernel write into title memory (file reads,
/// DirectStorage), which takes the census's guard off with the guard's
/// protection, so no system call fails on it. Read-write memory (write-
/// watched, or view blocks written since they were guarded) gets guards
/// with `XTP_COPYBACK_CENSUS=all` only: there a kernel write fails once on
/// the guard, which BTP 6's synchronous reads retry, but a DirectStorage or
/// `fread` read into it would fail.
///
/// shortcut: what the census does not see, and what it costs. A kernel read
/// of a guarded page (`ReadProcessMemory`: the title copies' and some
/// texture reads, `host::copy_mapped`) fails on the guard and takes it off
/// without a fault; the page then counts as not touched. `copy_mapped` reads
/// again piece by piece after a failure, and meets each other guard once
/// more: with a census, such copies give the GPU zeros there (1–5 MB a frame
/// in the Series S world; docs/analysis/lazy-copyback.md). A kernel or runtime write the journal
/// sees counts as written unseen. A write to a read-only view block opens
/// the whole block ([`crate::watch`]), its other guards with it: the rest of
/// its pages count as uncounted after a write. A guard the guard of view
/// memory takes off otherwise (the other views of a page it guards, a
/// remapping) goes unnoticed.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) mod census {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};

    use super::{KERNEL_PAGE, PAGE};

    /// The 4 KiB pages of a 64 KiB block (the census's unit, and that of
    /// protections).
    const SMALL: usize = PAGE / KERNEL_PAGE;
    /// Instruction addresses kept of the touches.
    const RIPS: usize = 32;

    /// Counters since the last line: bytes (of 4 KiB pages), but where said.
    #[derive(Clone, Copy)]
    pub(crate) enum K {
        /// Bytes of copied-back ranges guarded, and those left without a
        /// guard (read-write memory without `all`, memory neither watched
        /// nor a view, a protection change that failed).
        Armed,
        Unarmed,
        /// Guarded bytes a later copy-back covered before any touch: the
        /// GPU wrote them again first.
        Again,
        /// Guarded bytes touched first by a read, or a write, of code other
        /// than XTP's (the title's, the system's it calls), and by XTP's
        /// own (its copies, its texture hashing).
        Read,
        Write,
        Ours,
        /// Guarded bytes written without a fault (the journal saw it: a
        /// kernel or runtime write, another view of the page).
        Unseen,
        /// Guarded bytes uncounted after a write to their block: to a
        /// read-only block, which opens the whole block; to another, when
        /// the journal then finds the block written (it knows blocks, not
        /// pages).
        AfterWrite,
        /// Bytes of the 64 KiB blocks with a touch (a copy-back on first
        /// touch by block would compare those).
        Blocks,
        /// Bytes the GPU changed that a copy-back wrote into guarded pages;
        /// of them, in pages touched (or written unseen, or uncounted after
        /// a write) before a later copy-back, and in pages a later
        /// copy-back covered first.
        Gpu,
        GpuTouched,
        GpuAgain,
        /// Faults on guarded pages (a count: guard faults, and stores that
        /// fault on the read-only protection under a guard first),
        /// protection changes (a count), and the census's own time in its
        /// copy-back steps (microseconds).
        Faults,
        Protections,
        Us,
    }
    const COUNTERS: usize = 15;
    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

    fn add(k: K, n: u64) {
        COUNT[k as usize].fetch_add(n, Relaxed);
    }

    /// The counters since the last call, cleared.
    pub(crate) fn take() -> [u64; COUNTERS] {
        std::array::from_fn(|i| COUNT[i].swap(0, Relaxed))
    }

    /// What a census guards: 0 nothing (no census), 1 read-only view
    /// blocks, 2 all.
    pub(crate) fn mode() -> u8 {
        #[cfg(test)]
        {
            let forced = super::tests::CENSUS.load(Relaxed);
            if forced != 0 {
                return forced - 1;
            }
        }
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| {
            match std::env::var("XTP_COPYBACK_CENSUS")
                .as_deref()
                .map(str::trim)
            {
                Ok("1" | "on") => 1,
                Ok("all") => 2,
                _ => 0,
            }
        })
    }

    /// A 64 KiB block of title memory a census guarded.
    struct Block {
        /// The submission whose copy-back guarded it last.
        submission: u64,
        /// The journal's asking after that copy-back's own writes.
        asked: u64,
        /// Its 4 KiB pages counted (bit i: the i-th), and those guarded as
        /// far as the census knows.
        armed: u16,
        guarded: u16,
        /// The bytes the GPU wrote back into each page then.
        gpu: [u16; SMALL],
        /// Its protection under the guard is read-only (the guard of view
        /// memory's): a write opens the whole block.
        read_only: bool,
        /// A copy-back over it is under way: its faults are the copy-back's.
        busy: bool,
        /// A page of it was touched since it was guarded, and written (a
        /// guard fault on a store).
        touched: bool,
        wrote: bool,
    }

    struct Census {
        blocks: BTreeMap<usize, Block>,
        /// Every block a census guarded: a guard fault there is the
        /// census's, whatever it knows of the block since.
        ever: BTreeSet<usize>,
        /// Where touches came from: instruction address, touches.
        rips: Vec<(usize, u64)>,
    }

    static CENSUS: Mutex<Census> = Mutex::new(Census {
        blocks: BTreeMap::new(),
        ever: BTreeSet::new(),
        rips: Vec::new(),
    });

    /// Taken by the handler on the faulting thread: nothing holds it while
    /// it touches title memory.
    fn census() -> std::sync::MutexGuard<'static, Census> {
        CENSUS.lock().unwrap_or_else(|e| e.into_inner())
    }

    thread_local! {
        /// The GPU's bytes the copy-back under way on this thread wrote, as
        /// (4 KiB page number, bytes), while it is counted.
        static WROTE: std::cell::RefCell<Option<Vec<(usize, u32)>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// XTP's executable image (its code faults as XTP's own), and the copy's
    /// instruction.
    static IMAGE: OnceLock<(usize, usize)> = OnceLock::new();

    /// Notes where XTP's image lies (with the handler's registration). In
    /// tests none: the tests' accesses stand in for the title's.
    pub(crate) fn find_our_image() {
        #[cfg(not(test))]
        {
            use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
            use windows_sys::Win32::System::ProcessStatus::{K32GetModuleInformation, MODULEINFO};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            // SAFETY: the process's own executable; a sized structure.
            let image = unsafe {
                let module = GetModuleHandleW(std::ptr::null());
                let mut info: MODULEINFO = std::mem::zeroed();
                let ok = K32GetModuleInformation(
                    GetCurrentProcess(),
                    module,
                    &mut info,
                    size_of::<MODULEINFO>() as u32,
                ) != 0;
                let base = info.lpBaseOfDll as usize;
                if ok {
                    (base, base + info.SizeOfImage as usize)
                } else {
                    (0, 0)
                }
            };
            let _ = IMAGE.set(image);
        }
    }

    fn ours(rip: usize) -> bool {
        let (from, to) = IMAGE.get().copied().unwrap_or_default();
        rip == &raw const super::xtp_gpu_try_copy_moving as usize || (from..to).contains(&rip)
    }

    /// The bits of the 4 KiB pages `[from, to)` of a block.
    fn mask(from: usize, to: usize) -> u16 {
        ((((1u32 << to) - 1) & !((1u32 << from) - 1)) & 0xffff) as u16
    }

    fn bits(mask: u16) -> impl Iterator<Item = usize> {
        (0..SMALL).filter(move |i| mask & (1 << i) != 0)
    }

    /// How a copy-back takes part: whether the census counts it, and
    /// guards its range after.
    #[derive(Clone, Copy)]
    pub(crate) struct Back {
        counted: bool,
        view: bool,
    }

    /// Before a copy-back of `submission` writes title memory `[from, to)`
    /// (`view`: whether it is a view of physical pages, asked only with a
    /// census): what a census guarded there and no access reached, the GPU
    /// wrote again first. Faults there until [`after_back`] are the
    /// copy-back's own.
    pub(crate) fn before_back(
        submission: u64,
        from: usize,
        to: usize,
        view: impl FnOnce() -> bool,
    ) -> Back {
        let mode = mode();
        if mode == 0 || from >= to {
            return Back {
                counted: false,
                view: false,
            };
        }
        let view = view();
        if mode == 1 && !view {
            // Read-write memory, which a census leaves alone without `all`.
            add(
                K::Unarmed,
                (to - from).div_ceil(KERNEL_PAGE) as u64 * KERNEL_PAGE as u64,
            );
            return Back {
                counted: false,
                view,
            };
        }
        let started = std::time::Instant::now();
        // The journal as before the copy-back's own writes.
        let asked = crate::watch::writes(from, to, true);
        {
            let mut census = census();
            for (&block, b) in census.blocks.range_mut(from / PAGE..=(to - 1) / PAGE) {
                b.busy = true;
                if b.submission == submission {
                    // Another copy of the same title memory, back from the
                    // same submission: the same GPU work.
                    continue;
                }
                let written = asked.map_or(0, |_| crate::watch::last_write(block));
                // Written since it was guarded: a write the guard did not see
                // (which may have taken the guards off), unless a store to
                // one of its pages faulted, which the journal cannot tell
                // apart (it knows blocks).
                let unseen = written > b.asked;
                for i in bits(b.armed & b.guarded) {
                    let (bytes, gpu) = match (unseen, b.wrote) {
                        (false, _) => (K::Again, K::GpuAgain),
                        (true, false) => (K::Unseen, K::GpuTouched),
                        (true, true) => (K::AfterWrite, K::GpuTouched),
                    };
                    add(bytes, KERNEL_PAGE as u64);
                    add(gpu, u64::from(b.gpu[i]));
                }
                b.armed = 0;
                if unseen {
                    b.guarded = 0;
                }
            }
        }
        WROTE.set(Some(Vec::new()));
        add(K::Us, started.elapsed().as_micros() as u64);
        Back {
            counted: true,
            view,
        }
    }

    /// The copy-back under way on this thread wrote the GPU's bytes into
    /// title memory `[at, at + len)`.
    pub(crate) fn wrote(at: usize, len: usize) {
        WROTE.with_borrow_mut(|wrote| {
            let Some(wrote) = wrote else {
                return;
            };
            let mut a = at;
            while a < at + len {
                let end = (a / KERNEL_PAGE + 1) * KERNEL_PAGE;
                let n = end.min(at + len) - a;
                match wrote.last_mut() {
                    Some((page, bytes)) if *page == a / KERNEL_PAGE => *bytes += n as u32,
                    _ => wrote.push((a / KERNEL_PAGE, n as u32)),
                }
                a += n;
            }
        });
    }

    /// After the copy-back of `[from, to)` by `submission` ([`before_back`]
    /// told how it takes part): guards each 4 KiB page of the range, for
    /// the first access to tell.
    pub(crate) fn after_back(back: Back, submission: u64, from: usize, to: usize) {
        if !back.counted {
            return;
        }
        super::install();
        let started = std::time::Instant::now();
        let mut wrote = WROTE.take().unwrap_or_default();
        wrote.sort_unstable();
        // The journal after the copy-back's own writes (its asking): a write
        // it finds now is another's, made while the copy-back ran.
        let asked = crate::watch::writes(from, to, true);
        let mut census = census();
        let census = &mut *census;
        if census.rips.capacity() < RIPS {
            // Room for the handler, which does not allocate.
            census.rips.reserve(RIPS);
        }
        for block in from / PAGE..=(to - 1) / PAGE {
            let at = block * PAGE;
            let (a, b) = (
                (from.max(at) - at) / KERNEL_PAGE,
                (to.min(at + PAGE) - at).div_ceil(KERNEL_PAGE),
            );
            let pages = mask(a, b);
            let bytes = ((b - a) * KERNEL_PAGE) as u64;
            let Some(now) = asked else {
                add(K::Unarmed, bytes);
                continue;
            };
            let mut gpu = [0u16; SMALL];
            let first = wrote.partition_point(|&(p, _)| p < at / KERNEL_PAGE);
            let end = (at + PAGE) / KERNEL_PAGE;
            for &(page, n) in wrote[first..].iter().take_while(|&&(p, _)| p < end) {
                let n = n.min(u32::from(u16::MAX)) as u16;
                gpu[page % SMALL] = gpu[page % SMALL].saturating_add(n);
            }
            let ours = gpu.iter().any(|&n| n != 0);
            // Where the copy-back wrote, its write and another's look alike.
            let theirs = !ours && crate::watch::last_write(block) >= now;
            let Census { blocks, ever, .. } = census;
            let entry = blocks.entry(block).or_insert(Block {
                submission,
                asked: 0,
                armed: 0,
                guarded: 0,
                gpu,
                read_only: back.view,
                busy: false,
                touched: false,
                wrote: false,
            });
            // Still guarded where it counts, and nothing took the guards
            // off: our write (the guard of view memory opens the block
            // first), another's while the copy-back ran.
            let intact = entry.guarded & pages == pages && !ours && !theirs;
            *entry = Block {
                submission,
                asked: now,
                armed: pages,
                guarded: entry.guarded,
                gpu,
                read_only: entry.read_only,
                busy: false,
                touched: false,
                wrote: false,
            };
            if theirs {
                // Touched (written) as it came back: a touch before the
                // next GPU write.
                add(K::Unseen, bytes);
                add(K::GpuTouched, gpu.iter().map(|&n| u64::from(n)).sum());
                entry.armed = 0;
                continue;
            }
            if !intact {
                // Known as the census's before it is guarded: a fault there
                // waits for the lock, then finds it.
                ever.insert(block);
                match guard(at + a * KERNEL_PAGE, b - a, back.view) {
                    Some(read_only) => {
                        entry.guarded |= pages;
                        entry.read_only = read_only;
                    }
                    None => {
                        entry.armed = 0;
                        entry.guarded &= !pages;
                        add(K::Unarmed, bytes);
                        continue;
                    }
                }
            }
            add(K::Armed, bytes);
            add(K::Gpu, gpu.iter().map(|&n| u64::from(n)).sum());
        }
        add(K::Us, started.elapsed().as_micros() as u64);
    }

    /// Guards `pages` 4 KiB pages from `at`, keeping the protection under
    /// the guard: read-only for view memory, which the guard of view memory
    /// keeps so (read-write too with `all`), read-write for other memory
    /// (`all` only). Returns whether the protection under it is read-only,
    /// or `None` (the protection as it was) for any other protection. Plain
    /// loads may read the pages it guards ([`super::census_guarded`]).
    fn guard(at: usize, pages: usize, view: bool) -> Option<bool> {
        use windows_sys::Win32::System::Memory::{
            PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
        };
        let len = pages * KERNEL_PAGE;
        let set = |protection: u32| {
            add(K::Protections, 1);
            let mut old = 0;
            // SAFETY: title memory; only its protection changes, and a
            // fault on the guard is the census's (the caller noted the
            // block first).
            let ok = unsafe { VirtualProtect(at as *const _, len, protection, &mut old) } != 0;
            ok.then_some(old)
        };
        let expected = if view { PAGE_READONLY } else { PAGE_READWRITE };
        let old = set(expected | PAGE_GUARD)?;
        let under = old & !PAGE_GUARD;
        let read_only = if under == expected {
            Some(view)
        } else if view && under == PAGE_READWRITE && mode() == 2 {
            // A view block written since it was guarded: read-write.
            set(PAGE_READWRITE | PAGE_GUARD).map(|_| false)
        } else {
            // Not what the guard or the title leaves there (another
            // modifier, no access): as it was.
            set(old);
            None
        };
        if read_only.is_some() {
            super::census_guarded(at, len);
        }
        read_only
    }

    /// The handler, at a guard fault on `at` (`write`: a store) by the
    /// instruction at `rip`: whether the census guarded it, then counted
    /// and let go on (the system took the guard off).
    pub(crate) fn fault(write: bool, at: usize, rip: usize) -> bool {
        if mode() == 0 {
            return false;
        }
        let mut census = census();
        if !census.ever.contains(&(at / PAGE)) {
            return false;
        }
        touch(&mut census, write, at, rip);
        true
    }

    /// The handler, at a write fault on `at` by the instruction at `rip`:
    /// whether it is in a block the census guarded, and writable now, then
    /// let go on. A store to a read-only page faults on its protection
    /// before its guard (which stays): the census counts it here, and the
    /// guard of view memory then opens the block, its guards with it. A
    /// store also faults on a block the census made read-only for a moment
    /// (a protection it gives back): writable once that is done.
    pub(crate) fn settle(at: usize, rip: usize) -> bool {
        if mode() == 0 {
            return false;
        }
        {
            let mut census = census();
            if !census.ever.contains(&(at / PAGE)) {
                return false;
            }
            touch(&mut census, true, at, rip);
        }
        super::writable(at)
    }

    /// Counts the first access to the 4 KiB page of `at`, if guarded and
    /// counted, by the instruction at `rip`.
    fn touch(census: &mut Census, write: bool, at: usize, rip: usize) {
        add(K::Faults, 1);
        let Some(b) = census.blocks.get_mut(&(at / PAGE)) else {
            return;
        };
        let i = at % PAGE / KERNEL_PAGE;
        let bit = 1u16 << i;
        if b.armed & b.guarded & bit != 0 && !b.busy {
            let kind = if ours(rip) {
                K::Ours
            } else if write {
                K::Write
            } else {
                K::Read
            };
            add(kind, KERNEL_PAGE as u64);
            add(K::GpuTouched, u64::from(b.gpu[i]));
            b.armed &= !bit;
            b.wrote |= write;
            if !b.touched {
                b.touched = true;
                add(K::Blocks, PAGE as u64);
            }
        }
        b.guarded &= !bit;
        if write && b.read_only {
            // The guard of view memory opens the whole block for the store:
            // the other guards go with its read-only protection.
            if !b.busy {
                for j in bits(b.armed & b.guarded) {
                    add(K::AfterWrite, KERNEL_PAGE as u64);
                    add(K::GpuTouched, u64::from(b.gpu[j]));
                }
            }
            (b.armed, b.guarded) = (0, 0);
        }
        let rips = &mut census.rips;
        if let Some(r) = rips.iter_mut().find(|r| r.0 == rip) {
            r.1 += 1;
        } else if rips.len() < rips.capacity() {
            rips.push((rip, 1));
        } else if let Some(r) = rips.iter_mut().min_by_key(|r| r.1) {
            *r = (rip, 1);
        }
    }

    /// Logs the counters per frame over `frames` frames, and where the
    /// touches came from.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn log(frames: f64) {
        if mode() == 0 {
            return;
        }
        let c = take().map(|v| v as f64 / frames);
        let (armed, mut rips) = {
            let mut census = census();
            let armed: u64 = census
                .blocks
                .values()
                .map(|b| u64::from((b.armed & b.guarded).count_ones()))
                .sum();
            let rips = std::mem::take(&mut census.rips);
            (armed * KERNEL_PAGE as u64, rips)
        };
        let mb = |k: K| c[k as usize] / 1e6;
        tracing::info!(
            "copy-back census per frame (4 KiB pages): guarded {:.1} MB (not guarded {:.1} MB); \
             the GPU wrote {:.1} MB again before any touch; touched first {:.2} MB (reads \
             {:.2}, writes {:.2}, XTP's own {:.2}; {:.1} MB of 64 KiB blocks), written unseen \
             {:.2} MB, uncounted after a write {:.2} MB; the GPU's bytes written back {:.3} MB: \
             {:.3} MB touched, {:.3} MB written again first; {:.0} guard faults, {:.0} \
             protection changes, census {:.2} ms; {:.1} MB guarded now",
            mb(K::Armed),
            mb(K::Unarmed),
            mb(K::Again),
            mb(K::Read) + mb(K::Write) + mb(K::Ours),
            mb(K::Read),
            mb(K::Write),
            mb(K::Ours),
            mb(K::Blocks),
            mb(K::Unseen),
            mb(K::AfterWrite),
            mb(K::Gpu),
            mb(K::GpuTouched),
            mb(K::GpuAgain),
            c[K::Faults as usize],
            c[K::Protections as usize],
            c[K::Us as usize] / 1e3,
            armed as f64 / 1e6,
        );
        rips.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
        for (rip, n) in rips.into_iter().take(8) {
            tracing::info!(
                "  census touches at {}: {:.1}/frame",
                place(rip),
                n as f64 / frames
            );
        }
    }

    /// `rip` as module+offset, when a module the system knows holds it.
    #[cfg(feature = "diagnostics")]
    fn place(rip: usize) -> String {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleFileNameW, GetModuleHandleExW,
        };
        let mut module = std::ptr::null_mut();
        // SAFETY: an address as the module name, with the flag that says so;
        // the reference count stays as it is.
        let found = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                rip as *const u16,
                &mut module,
            )
        } != 0;
        if !found {
            return format!("{rip:#x} (no module the system knows: the title's image?)");
        }
        let mut name = [0u16; 260];
        // SAFETY: a buffer of its stated length.
        let n =
            unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
        let path = String::from_utf16_lossy(&name[..n]);
        let file = path.rsplit('\\').next().unwrap_or(&path);
        format!("{file}+{:#x}", rip - module as usize)
    }
}

/// `XTP_FULL_REFRESH`, a diagnostic (slow): host copies brought up to date
/// whatever the write tracking (journal, guards, kernel) says, to tell
/// whether a copy the tracking left stale is what a picture lacks. The
/// idea is the fork's (watch item 226: with `VICTORY_FULL_REFRESH=1`, walls
/// that drew nothing came back in 3 runs of 3).
///
/// - `ranges`: each refresh copies its whole range from title memory, as
///   for memory that is not watched (the fork's switch).
/// - `<n>`: before every n-th submission's lists, every host copy is copied
///   whole from title memory, but where GPU work in flight writes, through
///   any copy ([`refresh_everything`]); also the memory no refresh covers
///   (buffers read through directly indexed heaps). `1` is every
///   submission: about 2 GB of copies each time in the Series S world
///   (its System pool), so `30`, about once a frame, keeps it usable.
///   First each 64 KiB piece is compared: one the copy holds otherwise
///   than title memory while the tracking has it current is a write the
///   tracking missed, counted on the copystat line, the first 64 logged
///   with the memory they are in (watch item 237: in the fork, missed
///   writes came through another view of the same physical pages). A
///   shader write outside the ranges it declared, into a copy in system
///   memory, counts too.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FullRefresh {
    Off,
    Ranges,
    Every(u64),
}

fn full_refresh() -> FullRefresh {
    static SETTING: std::sync::OnceLock<FullRefresh> = std::sync::OnceLock::new();
    *SETTING.get_or_init(|| {
        let value = std::env::var("XTP_FULL_REFRESH").unwrap_or_default();
        let setting = match value.trim() {
            "" | "0" => FullRefresh::Off,
            "ranges" => FullRefresh::Ranges,
            n => match n.parse::<u64>() {
                Ok(n) if n > 0 => FullRefresh::Every(n),
                _ => {
                    tracing::warn!(
                        value,
                        "XTP_FULL_REFRESH: 0, ranges or a number of submissions"
                    );
                    FullRefresh::Off
                }
            },
        };
        if setting != FullRefresh::Off {
            tracing::info!(
                ?setting,
                "host copies refreshed whole, whatever the write tracking says (XTP_FULL_REFRESH)"
            );
        }
        setting
    })
}

/// Whether refreshes copy their whole range (`XTP_FULL_REFRESH=ranges`).
fn whole_ranges() -> bool {
    full_refresh() == FullRefresh::Ranges
}

/// With `XTP_FULL_REFRESH=<n>`, before `submission`'s lists if its number
/// is a multiple of `n`: every host copy (title buffers' and loose memory's)
/// copied whole from title memory, but where a submission not copied back
/// yet writes through any copy: there title memory is older than the GPU's
/// bytes. Returns the bytes copied.
pub(crate) fn refresh_due(submission: u64) -> bool {
    matches!(full_refresh(), FullRefresh::Every(n) if submission.is_multiple_of(n))
}

pub(crate) fn refresh_everything(submission: u64) -> usize {
    let FullRefresh::Every(n) = full_refresh() else {
        return 0;
    };
    if !submission.is_multiple_of(n) {
        return 0;
    }
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let mut copies: Vec<Arc<Shadow>> = buffers()
        .entries
        .values()
        .filter_map(|e| e.shadow.clone())
        .collect();
    copies.extend(lock(&LOOSE).values().cloned());
    let mut busy = Vec::new();
    for shadow in &copies {
        busy.extend(shadow.busy().iter().map(|b| (b.from, b.to)));
    }
    let busy = joined(busy);
    let (mut bytes, mut missed) = (0, 0);
    for shadow in &copies {
        let (from, to) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let mut at = from;
        let mut take = |a: usize, b: usize| {
            missed += shadow.missed(a, b);
            bytes += shadow.copy(a, b);
        };
        for &(a, e) in busy.iter().filter(|&&(a, e)| a < to && e > from) {
            if a > at {
                take(at, a);
            }
            at = at.max(e);
        }
        if at < to {
            take(at, to);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::FullRefreshes, 1);
        add(C::FullRefreshBytes, bytes as u64);
        add(C::FullRefreshMissed, missed as u64);
        add(C::FullRefreshUs, started.elapsed().as_micros() as u64);
    }
    let _ = missed;
    bytes
}

impl Shadow {
    /// For [`refresh_everything`]: the bytes of the 64 KiB pieces of title
    /// memory `[from, to)` (within the copy) that the copy holds otherwise
    /// than title memory while the write tracking says it holds them as
    /// they are ([`Shadow::stale`] false): writes it missed. The first ones
    /// are logged with what memory they are in (a view of physical pages,
    /// and at how many other addresses the title shows that page, or other
    /// memory).
    /// Pieces that cannot all be read are left out.
    fn missed(&self, from: usize, to: usize) -> usize {
        /// Pieces logged at most, over the run.
        static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        thread_local! {
            static PIECE_BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let mut missed = 0;
        let mut at = from;
        PIECE_BYTES.with_borrow_mut(|title| {
            while at < to {
                let end = (at + PIECE - at % PIECE).min(to);
                title.resize(end - at, 0);
                // SAFETY: inside the copy's mapping; only this thread writes
                // the copy outside ranges in flight, which are left out.
                let held =
                    unsafe { std::slice::from_raw_parts(self.data.add(at - start), end - at) };
                if read_whole(at, title) && held != &title[..] && !self.stale(at, end) {
                    let differ = held
                        .iter()
                        .zip(title.iter())
                        .filter(|(a, b)| a != b)
                        .count();
                    missed += end - at;
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 64 {
                        use windows_sys::Win32::System::Memory::{
                            MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
                        };
                        // SAFETY: plain data filled in by the query.
                        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                        // SAFETY: a valid out pointer of the right size.
                        unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
                        tracing::info!(
                            at = format_args!("{at:#x}"),
                            len = end - at,
                            differ,
                            copy = format_args!("{start:#x}+{:#x}", self.len),
                            view = info.Type == MEM_MAPPED,
                            other_views = crate::watch::views_of(at),
                            protect = format_args!("{:#x}", info.Protect),
                            region = format_args!("{:#x}", info.AllocationBase as usize),
                            watched = self.watched.load(Ordering::Relaxed),
                            "a write the tracking missed (XTP_FULL_REFRESH)"
                        );
                    }
                }
                at = end;
            }
        });
        missed
    }
}

/// `mutex`'s guard, poisoned or not.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// [`cards`]'s default: on for a discrete card.
static CARDS_DEFAULT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Sets [`cards`]'s default (off for UMA, where nothing is gained), before
/// any [`cards`].
pub(crate) fn set_cards_default(on: bool) {
    let _ = CARDS_DEFAULT.set(on);
}

/// Whether copies of title buffers of [`card_limits`]'s least size and more
/// are in the card's memory (see the module): `XTP_CARD_BUFFERS=1` on, `0`
/// off, else the device's default (off in tests). In system memory shaders
/// reach a copy through PCIe, it holds RAM pinned, and a snapshot and a CPU
/// compare find what they wrote.
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let default = !cfg!(test) && CARDS_DEFAULT.get().copied().unwrap_or(false);
        let on = cards_for(std::env::var("XTP_CARD_BUFFERS").ok().as_deref(), default);
        if on {
            let (least, most) = card_limits();
            tracing::info!(
                least_kib = least >> 10,
                budget_mib = most >> 20,
                "title buffer copies on the card (XTP_CARD_BUFFERS=0: in system memory)"
            );
        }
        on
    })
}

/// [`cards`] for `XTP_CARD_BUFFERS`: `1` on, `0` off, else `default`.
fn cards_for(setting: Option<&str>, default: bool) -> bool {
    match setting.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether short aligned uploads into copies on the card go through the scatter
/// compute shader (`XTP_CARD_SCATTER=0` keeps every upload on `CopyBufferRegion`).
fn card_scatter() -> bool {
    static SCATTER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SCATTER.get_or_init(|| {
        std::env::var("XTP_CARD_SCATTER")
            .ok()
            .is_none_or(|v| v.trim() != "0")
    })
}

/// Parses card-buffer size limits from `min_kb` (`XTP_CARD_BUFFERS_MIN_KB`),
/// falling back to `min_mb` (`XTP_CARD_BUFFERS_MIN_MB`, default 1 MiB),
/// clamped to at least 64 KiB, and `max_mb` (`XTP_CARD_BUFFERS_MB`, default
/// 1536 MiB).
fn card_limits_for(min_kb: Option<&str>, min_mb: Option<&str>, max_mb: Option<&str>) -> (u64, u64) {
    let parse = |raw: Option<&str>| raw.and_then(|v| v.trim().parse::<u64>().ok());
    let min = if let Some(kb) = parse(min_kb) {
        kb << 10
    } else {
        parse(min_mb).unwrap_or(1) << 20
    }
    .max(1 << 16);
    let max = parse(max_mb).unwrap_or(1536) << 20;
    (min, max)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies at once: `XTP_CARD_BUFFERS_MIN_KB` (takes
/// precedence, floored at 64 KiB) or `XTP_CARD_BUFFERS_MIN_MB` (1), and
/// `XTP_CARD_BUFFERS_MB` (1536). A buffer past the budget keeps its copy in
/// system memory, as before.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        card_limits_for(
            std::env::var("XTP_CARD_BUFFERS_MIN_KB").ok().as_deref(),
            std::env::var("XTP_CARD_BUFFERS_MIN_MB").ok().as_deref(),
            std::env::var("XTP_CARD_BUFFERS_MB").ok().as_deref(),
        )
    })
}

/// Payload budget for VRAM copies. The buffer pool also uses it to avoid
/// preallocating idle heaps that these copies cannot consume. This is not a
/// hard heap limit: placement alignment and resources still held by GPU work
/// can need more room, and a waiting allocation must remain serviceable.
pub(crate) fn card_budget() -> u64 {
    card_limits().1
}

/// For tests: bytes of pieces the card found changed, at copy-backs of
/// copies in its memory ([`Shadow::card_back`]).
#[cfg(test)]
pub(crate) static CARD_CHANGED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// For tests: GPU copies within a copy in the card's memory that staged
/// in the card's memory too ([`copy`]).
#[cfg(test)]
pub(crate) static CARD_STAGED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Bytes of the card sides alive.
static CARD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The copies in the card's memory, for [`cards_around`].
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Notes `shadow` for [`cards_around`] if it is in the card's memory.
fn carded(shadow: &Arc<Shadow>) {
    if shadow.card.is_some() {
        lock(&CARDED).push(Arc::downgrade(shadow));
    }
}

/// For the frame-rate line: the copies in the card's memory and their
/// bytes there.
pub(crate) fn card_summary() -> Option<String> {
    if !cards() {
        return None;
    }
    let copies = lock(&CARDED)
        .iter()
        .filter(|w| w.strong_count() > 0)
        .count();
    Some(format!(
        "{copies} title buffer copies on the card, {} MiB, {}",
        CARD_BYTES.load(Ordering::Relaxed) >> 20,
        after::summary()
    ))
}

/// Whether copies in the card's memory keep their CPU side in plain host
/// heap memory ([`CardCpu::Cpu`]) instead of a D3D12 system-memory buffer
/// (ported from vix0e0e/VIctory-LITE, GPL-3.0, `card_cpu_heap_ok`): unless
/// `XTP_CARD_CPU_HEAP=0` (under test, only with `1`). A heap stays out of
/// WDDM's shared memory, which stays in RAM while the GPU may use it: on a
/// 16 GiB host short of RAM, a world session ran at 2.1 fps median against
/// 1.3 with D3D12 buffers, its worst frame 3.4 s against 28 s, refreshing
/// into the heaps at about 1 GB/s.
fn card_cpu_heap_ok() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| card_cpu_heap_for(std::env::var_os("XTP_CARD_CPU_HEAP").as_deref()))
}

/// [`card_cpu_heap_ok`] for `XTP_CARD_CPU_HEAP`'s value: `1` on, `0` off,
/// else on (off under test).
fn card_cpu_heap_for(text: Option<&std::ffi::OsStr>) -> bool {
    match text.and_then(std::ffi::OsStr::to_str) {
        Some("1") => true,
        Some("0") => false,
        _ => !cfg!(test),
    }
}

/// The card side of a copy of `size` bytes, its CPU side's bytes' pointer,
/// and the rest of its [`Card`], if the copy is to be in the card's
/// memory: [`cards`] is on, `size` is within [`card_limits`] and below
/// 4 GiB (the card's passes count in 32 bits), and the card's passes could
/// be made ([`work`]). The CPU side is a plain heap when
/// [`card_cpu_heap_ok`], else a D3D12 system-memory buffer. A `writable`
/// buffer may be smaller ([`writable::least`]).
fn card_for(
    host: &crate::host::Host,
    size: u64,
    w: bool,
) -> Option<(ID3D12Resource, *mut u8, Card)> {
    let (least, most) = card_limits();
    let least = if w { writable::least(least) } else { least };
    if !cards() || size < least || size > 0xFFFF_0000 {
        return None;
    }
    let work = work()?;
    // `size` bytes of the budget, if they fit.
    let reserve = || {
        CARD_BYTES
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(size).filter(|&next| next <= most)
            })
            .is_ok()
    };
    let mut reserved = reserve();
    if !reserved {
        // Copies the title let go may still be held by plans that have run.
        lock(work).let_go();
        reserved = reserve();
    }
    if !reserved {
        tracing::info!(
            size,
            most,
            "a big title buffer's copy stays in system memory: the card's budget for them is \
             taken (XTP_CARD_BUFFERS_MB)"
        );
        return None;
    }
    let Some(buffer) = crate::host::buffers::card_buffer(&host.device, size) else {
        CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    };
    let (staging, data) = if card_cpu_heap_ok() {
        // The CPU side is a plain heap: bytes on the normal heap, not in
        // WDDM's shared memory (ported from vix0e0e/VIctory-LITE, GPL-3.0).
        let mut heap = vec![0u8; size as usize].into_boxed_slice();
        let data = heap.as_mut_ptr();
        (CardCpu::Cpu(heap), data)
    } else {
        match host.shared_buffer(size) {
            Some((staging, data)) => (CardCpu::Gpu(staging), data),
            None => {
                CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
                return None;
            }
        }
    };
    let card = Card {
        staging,
        after: Default::default(),
        // The card side's bytes are undefined until the CPU side's have
        // gone up: all of them first.
        dirty: Mutex::new(vec![(0, size as usize)]),
        uploading: Mutex::default(),
        parts: Mutex::default(),
        bytes: size,
    };
    Some((buffer, data, card))
}

impl Part {
    /// Whether the card found the piece of record `i` changed.
    fn changed(&self, i: u32) -> bool {
        // SAFETY: a record of the part's slot, which stays until the part is
        // done with; the card wrote it before the submission finished.
        let flag = unsafe {
            self.records
                .add(i as usize * RECORD + 8)
                .cast::<u32>()
                .read_volatile()
        };
        flag != 0
    }
}

impl Shadow {
    /// [`Shadow::copy_back`] of a copy in the card's memory. The pieces of
    /// `[address, address + len)` whose hash changed on the card while the
    /// submission's lists ran ([`cards_around`]) are merged as a system
    /// memory copy's ([`Shadow::put_back`]): the card's bytes, which it
    /// copied into `after`, against the CPU side's from before (which
    /// nothing wrote since), and title memory. The other pieces the GPU
    /// left as they were: nothing to compare. The CPU side takes what the
    /// merge made, and the card side the title's bytes it kept (`dirty`).
    fn card_back(&self, card: &Card, submission: u64, address: usize, len: usize) -> usize {
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        let mut written = 0;
        if from < to {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            // The range's pieces the card compared, and those it found
            // changed.
            let (compared, changed) = {
                let parts = lock(&card.parts);
                match parts.iter().find(|p| p.submission == submission) {
                    Some(part) => {
                        let inside = || {
                            part.spans
                                .iter()
                                .filter(move |&&(a, b, _)| a < to && b > from)
                        };
                        let compared: usize = inside().map(|&(a, b, _)| b - a).sum();
                        let changed: Vec<(usize, usize)> = inside()
                            .filter(|&&(_, _, i)| part.changed(i))
                            .map(|&(a, b, _)| (a.max(from), b.min(to)))
                            .collect();
                        (compared, changed)
                    }
                    None => {
                        tracing::warn!(
                            address = format_args!("{:#x}", start + from),
                            len = to - from,
                            "a range shaders wrote in a copy on the card was not compared: \
                             what they wrote there does not reach title memory"
                        );
                        (0, Vec::new())
                    }
                }
            };
            #[cfg(any(test, feature = "diagnostics"))]
            let census = census::before_back(submission, start + from, start + to, || {
                self.census_view(start + from)
            });
            let mut synced = Vec::new();
            let mut i = 0;
            while i < changed.len() {
                // With the pieces after it that touch it, up to a run.
                let (a, mut b) = changed[i];
                i += 1;
                while once() && i < changed.len() && changed[i].0 == b && b - a < RUN {
                    b = changed[i].1;
                    i += 1;
                }
                written += self.card_put_back(card, submission, a, b, &mut synced);
            }
            #[cfg(test)]
            CARD_CHANGED.fetch_add(
                changed.iter().map(|&(a, b)| b - a).sum::<usize>(),
                Ordering::Relaxed,
            );
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::CardCompared, compared as u64);
                add(
                    C::CardChanged,
                    changed.iter().map(|&(a, b)| b - a).sum::<usize>() as u64,
                );
                add(C::CardBackUs, started.elapsed().as_micros() as u64);
            }
            let _ = compared;
            // As a system memory copy's: the range's whole pages put back
            // are current where title memory equals the CPU side.
            let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
            let mut current: Vec<usize> = synced
                .into_iter()
                .filter(|p| (first..last).contains(p))
                .collect();
            current.sort_unstable();
            current.dedup();
            self.mark_current(&current);
            #[cfg(any(test, feature = "diagnostics"))]
            census::after_back(census, submission, start + from, start + to);
        }
        let end = address + len;
        self.busy().retain(|b| {
            !(b.shaders && b.submission == submission && address <= b.from && b.to <= end)
        });
        self.card_settled(card, submission);
        written
    }

    /// [`Shadow::card_back`] of `[from, to)` (offsets), a run of pieces the
    /// card found changed. Returns the bytes written into title memory.
    fn card_put_back(
        &self,
        card: &Card,
        submission: u64,
        from: usize,
        to: usize,
        synced: &mut Vec<usize>,
    ) -> usize {
        thread_local! {
            /// A run's bytes as the card copied them, and as merged (kept,
            /// already touched, for the next).
            static RUN_BYTES: std::cell::RefCell<(Vec<u8>, Vec<u8>)> =
                const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
        }
        RUN_BYTES.with_borrow_mut(|(gpu, merged)| {
            let n = to - from;
            gpu.resize(n, 0);
            merged.resize(n, 0);
            // SAFETY: inside `after`'s mapping, which the card wrote before
            // the submission finished. A later submission's compare may copy
            // its pieces over this range's edges meanwhile: the same bytes,
            // as no GPU work writes the range before it is copied back.
            unsafe {
                let after = after::data(card, self.data);
                std::ptr::copy_nonoverlapping(after.add(from), gpu.as_mut_ptr(), n)
            };
            merged.copy_from_slice(gpu);
            // SAFETY: inside the CPU side's mapping, which nothing else
            // writes in this range until the submission is copied back.
            let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(from), n) };
            let (written, read) = if crate::readmap::enabled() {
                // put_mapped_range updates the CPU mirror, including holes.
                // The GPU bytes in unreadable pieces stay unchanged in merged.
                (
                    self.put_mapped_range(
                        submission,
                        self.start as usize + from,
                        merged,
                        old,
                        synced,
                    ),
                    vec![(0, n)],
                )
            } else {
                self.put_back(from, to, merged, old, synced)
            };
            // Where title memory could not be read: the CPU side takes the
            // card's bytes, as a copy in system memory keeps the GPU's.
            let mut at = 0;
            for &(a, b) in read.iter().chain([&(n, n)]) {
                if at < a {
                    old[at..a].copy_from_slice(&gpu[at..a]);
                }
                at = b;
            }
            // The title's bytes the merge kept, in place of the GPU's or
            // beside them: the card side lacks them.
            let mut dirty = Vec::new();
            for &(a, b) in &read {
                let mut i = a;
                loop {
                    let x = first_change(&merged[..b], &gpu[..b], i);
                    if x == b {
                        break;
                    }
                    i = first_same(&merged[..b], &gpu[..b], x);
                    dirty.push((from + x, from + i));
                }
            }
            if !dirty.is_empty() {
                // Where a later submission in flight declares writes (its
                // card passes wait for this copy-back, `Batch::gpu_write`),
                // the card side its shaders and compare ran over lacks
                // these: the CPU side keeps the card's bytes, its merge's
                // "before", and the title's stay in title memory (their
                // pages are not current; a later refresh takes them).
                let start = self.start as usize;
                let busy = self.busy();
                dirty.retain(|&(a, b)| {
                    let later = busy.iter().any(|l| {
                        l.submission > submission && l.from < start + b && start + a < l.to
                    });
                    if later {
                        old[a - from..b - from].copy_from_slice(&gpu[a - from..b - from]);
                    }
                    !later
                });
                lock(&card.dirty).extend(dirty);
            }
            written
        })
    }

    /// After a copy-back or write-back of `submission` on a copy in the
    /// card's memory: once none of its ranges is left, its part is done
    /// with (its slot may serve another plan once its other parts are).
    fn card_settled(&self, card: &Card, submission: u64) {
        if self.busy().iter().any(|b| b.submission == submission) {
            return;
        }
        let part = {
            let mut parts = lock(&card.parts);
            parts
                .iter()
                .position(|p| p.submission == submission)
                .map(|i| parts.swap_remove(i))
        };
        if let (Some(part), Some(work)) = (part, work()) {
            lock(work).done(part.slot);
        }
    }

    /// The newest in-flight host fence whose `CopyBufferRegion` upload still
    /// reads `Card::staging` over a dirty overlap with `[from, to)` (title
    /// addresses), so a refresh does not overwrite staging bytes on the CPU
    /// while the GPU copies them to the card.
    pub(crate) fn card_upload_conflict(
        &self,
        from: usize,
        to: usize,
        completed: u64,
        stale: impl Fn(usize, usize) -> bool,
    ) -> Option<u64> {
        let card = self.card.as_ref()?;
        let (rel_from, rel_to) = self.inside(from, to.saturating_sub(from));
        if rel_from >= rel_to {
            return None;
        }
        let start = self.start as usize;
        let mut matches: Vec<(u64, usize, usize)> = {
            let mut uploading = lock(&card.uploading);
            uploading.retain(|&(fence, ..)| fence > completed);
            uploading
                .iter()
                .filter(|&&(_, a, b)| a < rel_to && b > rel_from)
                .map(|&(fence, a, b)| (fence, start + a.max(rel_from), start + b.min(rel_to)))
                .collect()
        };
        matches.sort_unstable_by_key(|m| std::cmp::Reverse(m.0));
        matches
            .into_iter()
            .find(|&(_, a, b)| stale(a, b))
            .map(|(fence, ..)| fence)
    }

    /// `ranges` (offsets, sorted, apart) cut at the pages of title memory:
    /// the copy-back's pieces.
    fn pieces(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let start = self.start as usize;
        let mut out = Vec::new();
        for &(mut at, to) in ranges {
            while at < to {
                let end = (at + PIECE - (start + at) % PIECE).min(to);
                out.push((at, end));
                at = end;
            }
        }
        out
    }
}

/// `ranges` sorted, empty ones dropped, those that overlap or touch merged.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.retain(|&(a, b)| a < b);
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Command lists recorded for a submission's card-backed copies, together with
/// the [`CardWork`] slot whose lifetime stays pinned until the submission's
/// host fence completes.
#[derive(Default)]
pub(crate) struct CardLists {
    pub(crate) first: Option<ID3D12CommandList>,
    pub(crate) last: Option<ID3D12CommandList>,
    pub(crate) slot: Option<usize>,
}

/// One copy's work in a submission's plan ([`cards_around`]).
struct Job {
    shadow: Arc<Shadow>,
    /// Ranges of the CPU side that go up (offsets, sorted, apart).
    uploads: Vec<(usize, usize)>,
    /// The pieces of the ranges the submission's shaders may write, and of
    /// those its GPU copies write (offsets).
    spans: Vec<(usize, usize)>,
    fetches: Vec<(usize, usize)>,
    /// The first record of each.
    first_span: u32,
    first_fetch: u32,
    /// First pair and count in [`Slot::pairs`] for scatter uploads.
    first_pair: u32,
    pair_count: u32,
}

/// For a submission about to run, the lists of ours that go before and after
/// its title lists (`Host::run_part`), for the copies in the card's memory
/// ([`cards`]); empty when there is nothing to do.
///
/// - First: what their CPU side took since the last submission goes up to
///   their card side, then each piece of the ranges its shaders may write
///   is hashed on the card (128 bits of a mix of its bytes, [`CARD_PASS`]).
/// - Last, once its lists have run: each piece is hashed again; a piece
///   whose hash changed is copied into system memory (`Card::after`), and
///   so is what its GPU copies wrote.
///
/// Its copy-back then has what shaders changed, and only that, when the
/// submission's fence is reached ([`Shadow::card_back`]): no snapshot, no
/// compare on the CPU, no wait for the card. Lists run in queue order, so the
/// hashes tell the card's bytes at the start and at the end of the
/// submission's lists. Hashing each submission's pieces both times, rather than
/// keeping a hash per piece across submissions, leaves each submission's
/// result to its own bytes.
pub(crate) fn cards_around(submission: u64) -> CardLists {
    if !cards() {
        return CardLists::default();
    }
    let shadows: Vec<Arc<Shadow>> = {
        let mut all = lock(&CARDED);
        all.retain(|w| w.strong_count() > 0);
        all.iter().filter_map(std::sync::Weak::upgrade).collect()
    };
    let mut jobs = Vec::new();
    for shadow in shadows {
        let Some(card) = &shadow.card else {
            continue;
        };
        let uploads = joined(std::mem::take(&mut *lock(&card.dirty)));
        let (mut written, mut copied) = (Vec::new(), Vec::new());
        for b in shadow.busy().iter().filter(|b| b.submission == submission) {
            let (from, to) = shadow.inside(b.from, b.to - b.from);
            if from < to {
                (if b.shaders { &mut written } else { &mut copied }).push((from, to));
            }
        }
        // Each byte once, as the host merges the ranges it copies back.
        let spans = shadow.pieces(&joined(written));
        let fetches = shadow.pieces(&joined(copied));
        if uploads.is_empty() && spans.is_empty() && fetches.is_empty() {
            continue;
        }
        if !spans.is_empty() || !fetches.is_empty() {
            after::make(card);
        }
        jobs.push(Job {
            shadow,
            uploads,
            spans,
            fetches,
            first_span: 0,
            first_fetch: 0,
            first_pair: 0,
            pair_count: 0,
        });
    }
    if jobs.is_empty() {
        return CardLists::default();
    }
    // Copies are in the card's memory only once the passes are made.
    let Some(work) = work() else {
        return CardLists::default();
    };
    lock(work).plan_with(submission, jobs, true)
}

/// Associates `slot`'s recorded card work with the host queue `fence` signaled
/// after its submission so the slot stays pinned until the GPU reaches `fence`.
pub(crate) fn cards_submitted(slot: usize, fence: u64) {
    if let Some(work) = work() {
        lock(work).submitted(slot, fence);
    }
}

/// The record of a piece the card's passes take, in a slot's memory: its
/// offsets `[from, to)` in the copy (32 bits each), whether the compare
/// found it changed (32 bits), a word unused, then the hash of its bytes
/// before the submission's lists (128 bits).
const RECORD: usize = 32;

/// Words of the card's marks: two per slot ([`CardWork`]).
const MARKS: usize = 1 << 14;

/// The card's passes over the copies in its memory: one compute program,
/// four ways.
///
/// - 0: hashes each piece of its records into the record.
/// - 1: hashes each again, notes in the record whether the hash changed,
///   and copies a changed piece from `card` into `after`.
/// - 2: copies each piece into `after` (a GPU copy's destination).
/// - 3: sets word `first` of `after` (the marks) to `size` (a ticket).
///
/// A group of 256 threads takes a piece (at most 64 KiB), 16 bytes a step,
/// its ends widened to 16 bytes (inside the buffer, whose size is a
/// multiple of 64 KiB): a byte just outside a piece that changes only makes
/// a compare that finds nothing on the CPU. Each thread mixes its words
/// into 128 bits of its own, every step a bijection of them for a given
/// word, so a change of one word always changes the thread's result; the
/// group's results are joined by xor, which keeps that. Changes of several
/// words could cancel out with odds of about 2^-128.
const CARD_PASS: &str = include_str!("shadow_card.hlsl");

/// The ways of [`CARD_PASS`].
const HASH: u32 = 0;
const COMPARE: u32 = 1;
const FETCH: u32 = 2;
const MARK: u32 = 3;

/// One `(offset_bytes, word_u32)` entry written to the scatter pairs buffer.
const PAIR: usize = 8;

/// Largest 4-byte-aligned dirty run sent through [`SCATTER_PASS`] rather than
/// `CopyBufferRegion`.
const SCATTER_MAX: usize = 256;

/// Most word pairs per scatter dispatch (`64` threads/group * `65535` groups).
const SCATTER_MOST: usize = 64 * 65535;

/// Whether upload range `[a, b)` goes through [`SCATTER_PASS`].
fn scatter_run(a: usize, b: usize) -> bool {
    let len = b - a;
    len <= SCATTER_MAX && a.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Scatters short aligned dirty word runs straight into a card buffer UAV in
/// one compute pass per card buffer instead of issuing many tiny copies.
const SCATTER_PASS: &str = include_str!("shadow_scatter.hlsl");

/// Compiles a compute shader containing an embedded root signature into a
/// `(ID3D12RootSignature, ID3D12PipelineState)` pair.
fn compile_compute(
    device: &ID3D12Device,
    label: &str,
    name: windows::core::PCSTR,
    source: &str,
) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: `source`, `name`, and entry point live through `D3DCompile`;
    // `code` and `errors` are valid out pointers.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            name,
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        let text = errors.map_or_else(String::new, |errors| {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            String::from_utf8_lossy(text).into_owned()
        });
        let what = format!("{label} did not compile: {text}");
        return Err(windows::core::Error::new(e.code(), what));
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes =
            std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: bytes.as_ptr().cast(),
                BytecodeLength: bytes.len(),
            },
            ..Default::default()
        })?;
        Ok((root, pso))
    }
}

/// What the card's passes need ([`CARD_PASS`] and [`SCATTER_PASS`]), and the
/// lists of ours they are recorded into, by slot: a submission's plan takes a
/// free slot.
struct CardWork {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    scatter_root: ID3D12RootSignature,
    scatter_pso: ID3D12PipelineState,
    /// Two words per slot (system memory, mapped): the ticket of the plan
    /// whose first list, and whose last, the card ended last.
    marks: (ID3D12Resource, *mut u32),
    slots: Vec<Slot>,
    /// The last ticket given.
    ticket: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotFence {
    /// Recorded for a host submission whose queue fence has not yet been signaled.
    Pending,
    /// Signaled on the host queue at this fence value.
    Submitted(u64),
    /// Direct `CardWork::plan` call in unit tests without a host queue fence.
    Unfenced,
}

/// Pending `CopyBufferRegion` upload ranges `(from, to)` for one carded
/// `Shadow` awaiting `cards_submitted` to attach its host fence.
type SlotUpload = (Arc<Shadow>, Vec<(usize, usize)>);

/// The lists and records of one plan at a time.
struct Slot {
    /// The first list and the last (with their allocators).
    lists: [(ID3D12CommandAllocator, ID3D12GraphicsCommandList); 2],
    /// Its records (buffer, mapping, how many it holds).
    records: Option<(ID3D12Resource, *mut u8, usize)>,
    /// Scatter `(offset, word)` pairs for short aligned uploads.
    pairs: Option<(ID3D12Resource, *mut u8, usize)>,
    /// Its last plan's ticket, and which of its lists that plan ran.
    ticket: u32,
    ran: [bool; 2],
    /// Copies whose part of the last plan is not done with yet.
    parts: usize,
    /// Host queue fence state for the plan last recorded into this slot.
    fence: SlotFence,
    /// `CopyBufferRegion` upload ranges awaiting `cards_submitted` so
    /// `Card::uploading` can record the submission's fence.
    uploads: Vec<SlotUpload>,
    /// Upload buffers of heap-backed CPU sides ([`CardCpu::Cpu`]), which the
    /// last plan's first list reads, kept until it has run.
    kept: Vec<ID3D12Resource>,
    /// The copies its last plan's lists name, kept until they have run.
    keep: Vec<Arc<Shadow>>,
}

// SAFETY: D3D12 objects are free-threaded; the mappings are of buffers it
// holds, used under its lock (and by the parts its records serve).
unsafe impl Send for CardWork {}

static WORK: std::sync::OnceLock<Option<Mutex<CardWork>>> = std::sync::OnceLock::new();

/// The card's passes, made at the first copy in the card's memory; `None`
/// if they cannot be (every copy then stays in system memory).
fn work() -> Option<&'static Mutex<CardWork>> {
    WORK.get_or_init(|| {
        let made = host()
            .ok_or_else(windows::core::Error::empty)
            .and_then(CardWork::new);
        match made {
            Ok(work) => Some(Mutex::new(work)),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "copies of big title buffers stay in system memory: the card's passes could \
                     not be made"
                );
                None
            }
        }
    })
    .as_ref()
}

impl CardWork {
    fn new(host: &crate::host::Host) -> windows::core::Result<CardWork> {
        let device = host.device.clone();
        let (root, pso) = compile_compute(
            &device,
            "the card's passes",
            windows::core::s!("card passes"),
            CARD_PASS,
        )?;
        let (scatter_root, scatter_pso) = compile_compute(
            &device,
            "the card's scatter pass",
            windows::core::s!("card scatter"),
            SCATTER_PASS,
        )?;
        let (marks, marks_data) = host
            .shared_buffer((MARKS * 4) as u64)
            .ok_or_else(windows::core::Error::empty)?;
        crate::host::name(&marks, || "marks of the card's passes".into());
        Ok(CardWork {
            device,
            root,
            pso,
            scatter_root,
            scatter_pso,
            marks: (marks, marks_data.cast()),
            slots: Vec::new(),
            ticket: 0,
        })
    }

    /// A part of slot `slot`'s plan is done with.
    fn done(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            s.parts = s.parts.saturating_sub(1);
        }
    }

    /// Whether slot `i` is free: the submission's host fence (or card mark in
    /// unfenced unit tests) has completed and that plan's parts are done with.
    fn free(&self, i: usize) -> bool {
        let s = &self.slots[i];
        if s.parts != 0 {
            return false;
        }
        match s.fence {
            // Never reuse or drop resources between recording and `Signal`.
            SlotFence::Pending => false,
            // Wait for the queue fence, not just an early shader mark write:
            // upload-only plans have `parts == 0`, and `cards_first` writes its
            // mark before its allocator retires and before title lists finish.
            SlotFence::Submitted(fence) => host().is_some_and(|h| h.completed() >= fence),
            SlotFence::Unfenced => {
                // SAFETY: words inside the marks' mapping, which the card writes.
                let mark = |word: usize| unsafe { self.marks.1.add(word).read_volatile() };
                (0..2).all(|l| !s.ran[l] || mark(2 * i + l) == s.ticket)
            }
        }
    }

    /// Associates slot `slot` with `fence` right after `queue.Signal`.
    fn submitted(&mut self, slot: usize, fence: u64) {
        let Some(s) = self.slots.get_mut(slot) else {
            return;
        };
        s.fence = SlotFence::Submitted(fence);
        let completed = host().map_or(0, crate::host::Host::completed);
        for (shadow, ranges) in s.uploads.drain(..) {
            if let Some(card) = &shadow.card {
                let mut uploading = lock(&card.uploading);
                uploading.retain(|&(f, ..)| f > completed);
                uploading.extend(ranges.into_iter().map(|(a, b)| (fence, a, b)));
            }
        }
    }

    /// Lets go of the copies that free slots still hold.
    fn let_go(&mut self) {
        for i in 0..self.slots.len() {
            if self.free(i) {
                self.slots[i].keep.clear();
                self.slots[i].kept.clear();
            }
        }
    }

    /// The lists of `submission`'s plan, `jobs` ([`cards_around`]). A
    /// failure to record them ends the run: the copies' card sides would
    /// hold what the GPU did not write, or miss what the title did.
    #[cfg(test)]
    fn plan(&mut self, submission: u64, jobs: Vec<Job>) -> CardLists {
        self.plan_with(submission, jobs, false)
    }

    fn plan_with(&mut self, submission: u64, jobs: Vec<Job>, pending_fence: bool) -> CardLists {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let planned = self.record(submission, jobs, pending_fence);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::CardPlans, 1);
            add(C::CardPlanUs, started.elapsed().as_micros() as u64);
        }
        planned.unwrap_or_else(|e| {
            crate::host::fail(format_args!(
                "the card's passes over title buffer copies could not be recorded ({e})"
            ))
        })
    }

    fn record(
        &mut self,
        submission: u64,
        mut jobs: Vec<Job>,
        pending_fence: bool,
    ) -> windows::core::Result<CardLists> {
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            let sum = |f: fn(&Job) -> &Vec<(usize, usize)>| -> (u64, u64) {
                jobs.iter().flat_map(f).fold((0, 0), |(n, bytes), &(a, b)| {
                    (n + 1, bytes + (b - a) as u64)
                })
            };
            let (ups, up_bytes) = sum(|j| &j.uploads);
            add(C::CardUps, ups);
            add(C::CardUpBytes, up_bytes);
            add(C::CardSpans, sum(|j| &j.spans).0);
            add(C::CardFetched, sum(|j| &j.fetches).1);
        }
        let use_scatter = card_scatter();
        let mut records = 0u32;
        let mut total_pairs = 0usize;
        for job in &mut jobs {
            job.first_span = records;
            records += job.spans.len() as u32;
            job.first_fetch = records;
            records += job.fetches.len() as u32;
            if use_scatter {
                total_pairs += job
                    .uploads
                    .iter()
                    .filter(|&&(a, b)| scatter_run(a, b))
                    .map(|&(a, b)| (b - a) / 4)
                    .sum::<usize>();
            }
        }
        let i = self.slot(records as usize, total_pairs)?;
        self.ticket = self.ticket.wrapping_add(1).max(1);
        let ticket = self.ticket;
        let (buffer, data, _) = self.slots[i]
            .records
            .clone()
            .ok_or_else(windows::core::Error::empty)?;
        for job in &jobs {
            for (k, &(a, b)) in job.spans.iter().chain(&job.fetches).enumerate() {
                let at = (job.first_span as usize + k) * RECORD;
                // SAFETY: inside the slot's records, which no list of ours
                // uses now (the slot is free).
                unsafe {
                    data.add(at)
                        .cast::<[u32; 4]>()
                        .write_unaligned([a as u32, b as u32, 0, 0]);
                }
            }
        }
        let pairs_at = if total_pairs > 0 {
            let (pairs_buf, pairs_data, _) = self.slots[i]
                .pairs
                .clone()
                .ok_or_else(windows::core::Error::empty)?;
            let mut cursor = 0usize;
            for job in &mut jobs {
                job.first_pair = cursor as u32;
                let mut copy_uploads = Vec::new();
                for (a, b) in std::mem::take(&mut job.uploads) {
                    if scatter_run(a, b) {
                        for off in (a..b).step_by(4) {
                            // SAFETY: `off` is within `shadow.data` and `cursor < total_pairs`
                            // is within the free slot's `pairs` mapping.
                            unsafe {
                                let word = job.shadow.data.add(off).cast::<u32>().read_unaligned();
                                pairs_data
                                    .add(cursor * PAIR)
                                    .cast::<[u32; 2]>()
                                    .write_unaligned([off as u32, word]);
                            }
                            cursor += 1;
                        }
                    } else {
                        copy_uploads.push((a, b));
                    }
                }
                job.uploads = copy_uploads;
                job.pair_count = cursor as u32 - job.first_pair;
            }
            // SAFETY: a plain query of a live buffer.
            Some(unsafe { pairs_buf.GetGPUVirtualAddress() })
        } else {
            None
        };
        // SAFETY: a plain query of a live buffer.
        let records_at = unsafe { buffer.GetGPUVirtualAddress() };
        let first = jobs
            .iter()
            .any(|j| !j.uploads.is_empty() || j.pair_count > 0 || !j.spans.is_empty());
        let last = jobs
            .iter()
            .any(|j| !j.spans.is_empty() || !j.fetches.is_empty());
        if !first && !last {
            return Ok(CardLists::default());
        }
        let slot = &self.slots[i];
        let mut up = None;
        let mut back = None;
        let mut kept = Vec::new();
        // SAFETY: the slot's lists are not running (it is free); live
        // buffers (kept until the lists have run), ranges inside them.
        unsafe {
            if first {
                let (list, mut buffers) =
                    self.record_first(&slot.lists[0], &jobs, records_at, pairs_at, 2 * i, ticket)?;
                kept.append(&mut buffers);
                up = Some(list);
            }
            if last {
                back =
                    Some(self.record_last(&slot.lists[1], &jobs, records_at, 2 * i + 1, ticket)?);
            }
        }
        let mut parts = 0;
        let mut uploads = Vec::new();
        for job in &jobs {
            let gpu_reads = |c: &Card| matches!(c.staging, CardCpu::Gpu(_));
            if pending_fence
                && !job.uploads.is_empty()
                && job.shadow.card.as_ref().is_some_and(gpu_reads)
            {
                uploads.push((job.shadow.clone(), job.uploads.clone()));
            }
            let Some(card) = &job.shadow.card else {
                continue;
            };
            if job.spans.is_empty() && job.fetches.is_empty() {
                continue;
            }
            parts += 1;
            let spans = job
                .spans
                .iter()
                .zip(job.first_span..)
                .map(|(&(a, b), k)| (a, b, k))
                .collect();
            lock(&card.parts).push(Part {
                submission,
                slot: i,
                records: data.cast_const(),
                spans,
            });
        }
        let slot = &mut self.slots[i];
        slot.ticket = ticket;
        slot.ran = [up.is_some(), back.is_some()];
        slot.parts = parts;
        slot.fence = if pending_fence {
            SlotFence::Pending
        } else {
            SlotFence::Unfenced
        };
        slot.uploads = uploads;
        slot.kept = kept;
        slot.keep = jobs.into_iter().map(|j| j.shadow).collect();
        Ok(CardLists {
            first: up.and_then(|l| l.cast().ok()),
            last: back.and_then(|l| l.cast().ok()),
            slot: Some(i),
        })
    }

    /// A free slot for a plan of `records` records and `pairs` scatter pairs:
    /// one whose last plan's lists the card has ended and whose parts are done
    /// with, else a new one.
    fn slot(&mut self, records: usize, pairs: usize) -> windows::core::Result<usize> {
        let i = match (0..self.slots.len()).find(|&i| self.free(i)) {
            Some(i) => i,
            None => {
                if 2 * (self.slots.len() + 1) > MARKS {
                    return Err(windows::core::Error::empty());
                }
                let lists = [self.list()?, self.list()?];
                self.slots.push(Slot {
                    lists,
                    records: None,
                    pairs: None,
                    ticket: 0,
                    ran: [false; 2],
                    parts: 0,
                    fence: SlotFence::Unfenced,
                    uploads: Vec::new(),
                    kept: Vec::new(),
                    keep: Vec::new(),
                });
                self.slots.len() - 1
            }
        };
        let slot = &mut self.slots[i];
        // Its lists have run: what they named may go.
        slot.keep.clear();
        slot.kept.clear();
        slot.uploads.clear();
        if slot.records.as_ref().is_none_or(|r| r.2 < records) {
            let n = records.max(2048).next_power_of_two();
            let (buffer, data) = host()
                .and_then(|h| h.shared_buffer((n * RECORD) as u64))
                .ok_or_else(windows::core::Error::empty)?;
            crate::host::name(&buffer, || "records of the card's passes".into());
            slot.records = Some((buffer, data, n));
        }
        if pairs > 0 && slot.pairs.as_ref().is_none_or(|p| p.2 < pairs) {
            let n = pairs.max(2048).next_power_of_two();
            let (buffer, data) = host()
                .and_then(|h| h.shared_buffer((n * PAIR) as u64))
                .ok_or_else(windows::core::Error::empty)?;
            crate::host::name(&buffer, || "scatter pairs of the card's passes".into());
            slot.pairs = Some((buffer, data, n));
        }
        Ok(i)
    }

    /// A closed list of ours, with its allocator.
    fn list(&self) -> windows::core::Result<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            list.Close()?;
            crate::host::name(&list, || {
                format!("xtp card passes {:#x}", list.as_raw() as usize)
            });
            Ok((allocator, list))
        }
    }

    /// The plan's first list: what the CPU sides took goes up (via
    /// `CopyBufferRegion` for larger or unaligned ranges, and via
    /// [`SCATTER_PASS`] for short aligned runs), then the pieces are hashed.
    /// The card sides start in the common state (buffers decay to it between
    /// `ExecuteCommandLists`) and end in it, as the title's lists after it
    /// take them. A heap-backed CPU side ([`CardCpu::Cpu`]) the GPU cannot
    /// read: its uploaded ranges are copied on the CPU into one upload
    /// buffer first, which comes back with the list to keep alive until it
    /// has run.
    ///
    /// # Safety
    ///
    /// The list is not running; the jobs' buffers stay alive until it has
    /// run; `records` holds the jobs' records and `pairs` holds their scatter
    /// word pairs when any job has `pair_count > 0`.
    unsafe fn record_first(
        &self,
        (allocator, list): &(ID3D12CommandAllocator, ID3D12GraphicsCommandList),
        jobs: &[Job],
        records: u64,
        pairs: Option<u64>,
        mark: usize,
        ticket: u32,
    ) -> windows::core::Result<(ID3D12GraphicsCommandList, Vec<ID3D12Resource>)> {
        let (common, dest, uav) = (
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
        let mut kept = Vec::new();
        // SAFETY: as the caller vouches.
        unsafe {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            let mut copied = Vec::new();
            for job in jobs.iter().filter(|j| !j.uploads.is_empty()) {
                let Some(card) = &job.shadow.card else {
                    continue;
                };
                match &card.staging {
                    CardCpu::Gpu(staging) => {
                        for &(a, b) in &job.uploads {
                            let (at, n) = (a as u64, (b - a) as u64);
                            list.CopyBufferRegion(&job.shadow.buffer, at, staging, at, n);
                        }
                    }
                    CardCpu::Cpu(_) => {
                        // The GPU cannot read a plain heap: the uploaded
                        // ranges go into one upload buffer first
                        // (ported from vix0e0e/VIctory-LITE, GPL-3.0, whose
                        // sends take the CPU sides' bytes the same way). The
                        // copy would leave the card side short of the title's
                        // bytes: without the buffer the run ends.
                        let bytes: u64 = job.uploads.iter().map(|&(a, b)| (b - a) as u64).sum();
                        let Some((upload, data)) =
                            crate::host::host().and_then(|h| h.upload_buffer(bytes))
                        else {
                            return Err(windows::core::Error::empty());
                        };
                        crate::host::name(&upload, || "card uploads from a heap CPU side".into());
                        let mut at = 0usize;
                        for &(a, b) in &job.uploads {
                            let n = b - a;
                            // SAFETY: inside the heap, which holds the copy's
                            // whole size, and inside the upload buffer, which
                            // holds every uploaded range.
                            std::ptr::copy_nonoverlapping(job.shadow.data.add(a), data.add(at), n);
                            // SAFETY: live buffers, ranges inside both.
                            list.CopyBufferRegion(
                                &job.shadow.buffer,
                                a as u64,
                                &upload,
                                at as u64,
                                n as u64,
                            );
                            at += n;
                        }
                        kept.push(upload);
                    }
                }
                let then = if job.pair_count > 0 || !job.spans.is_empty() {
                    uav
                } else {
                    common
                };
                copied.push(transition(&job.shadow.buffer, dest, then));
            }
            if !copied.is_empty() {
                list.ResourceBarrier(&copied);
            }
            let scattered: Vec<&Job> = jobs.iter().filter(|j| j.pair_count > 0).collect();
            if !scattered.is_empty()
                && let Some(pairs_gpu) = pairs
            {
                list.SetComputeRootSignature(&self.scatter_root);
                list.SetPipelineState(&self.scatter_pso);
                list.SetComputeRootShaderResourceView(1, pairs_gpu);
                for job in &scattered {
                    list.SetComputeRootUnorderedAccessView(
                        2,
                        job.shadow.buffer.GetGPUVirtualAddress(),
                    );
                    let (mut first, mut left) = (job.first_pair, job.pair_count as usize);
                    while left > 0 {
                        let n = left.min(SCATTER_MOST);
                        let head = [first, n as u32];
                        list.SetComputeRoot32BitConstants(0, 2, head.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64) as u32, 1, 1);
                        first += n as u32;
                        left -= n;
                    }
                }
            }
            let hashed: Vec<&Job> = jobs.iter().filter(|j| !j.spans.is_empty()).collect();
            if !scattered.is_empty() && !hashed.is_empty() {
                list.ResourceBarrier(&[uav_barrier()]);
            }
            // `mark` also uses `CARD_PASS` bound at slot 2 (`marks`).
            self.bind(list, records);
            for job in &hashed {
                self.pass(list, HASH, job, job.first_span, job.spans.len());
            }
            let in_uav: Vec<D3D12_RESOURCE_BARRIER> = jobs
                .iter()
                .filter(|j| j.pair_count > 0 || !j.spans.is_empty())
                .map(|j| transition(&j.shadow.buffer, uav, common))
                .collect();
            if !in_uav.is_empty() {
                list.ResourceBarrier(&in_uav);
            }
            self.mark(list, mark, ticket);
            list.Close()?;
        }
        Ok((list.clone(), kept))
    }

    /// The plan's last list, after the submission's: its shaders' writes
    /// done first, the pieces compared, those that changed copied out, and
    /// so are the destinations of its GPU copies.
    ///
    /// # Safety
    ///
    /// As [`CardWork::record_first`].
    unsafe fn record_last(
        &self,
        (allocator, list): &(ID3D12CommandAllocator, ID3D12GraphicsCommandList),
        jobs: &[Job],
        records: u64,
        mark: usize,
        ticket: u32,
    ) -> windows::core::Result<ID3D12GraphicsCommandList> {
        // SAFETY: as the caller vouches.
        unsafe {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            list.ResourceBarrier(&[uav_barrier()]);
            self.bind(list, records);
            for job in jobs {
                if !job.spans.is_empty() {
                    self.pass(list, COMPARE, job, job.first_span, job.spans.len());
                }
                if !job.fetches.is_empty() {
                    self.pass(list, FETCH, job, job.first_fetch, job.fetches.len());
                }
            }
            self.mark(list, mark, ticket);
            list.Close()?;
        }
        Ok(list.clone())
    }

    /// Binds the passes and their records.
    ///
    /// # Safety
    ///
    /// An open list; `records` a live buffer's address.
    unsafe fn bind(&self, list: &ID3D12GraphicsCommandList, records: u64) {
        // SAFETY: as the caller vouches; our own root signature.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRootUnorderedAccessView(3, records);
        }
    }

    /// A pass of way `way` over `count` records from `first`, one group per
    /// record, on `job`'s copy: its card side bound whole, and its `after`
    /// (the card side again for a hash, which writes none).
    ///
    /// # Safety
    ///
    /// The passes bound ([`CardWork::bind`]); the records lie inside the
    /// copy.
    unsafe fn pass(
        &self,
        list: &ID3D12GraphicsCommandList,
        way: u32,
        job: &Job,
        first: u32,
        count: usize,
    ) {
        let Some(card) = &job.shadow.card else {
            return;
        };
        let size = card.bytes as u32;
        let after = if way == HASH {
            &job.shadow.buffer
        } else {
            after::buffer(card, &job.shadow.buffer)
        };
        // SAFETY: as the caller vouches.
        unsafe {
            list.SetComputeRootUnorderedAccessView(1, job.shadow.buffer.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(2, after.GetGPUVirtualAddress());
            let (mut first, mut left) = (first, count);
            while left > 0 {
                let n = left.min(65535);
                let constants = [way, first, size];
                list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
                list.Dispatch(n as u32, 1, 1);
                first += n as u32;
                left -= n;
            }
        }
    }

    /// Ends a list with its mark: the card sets word `word` of the marks to
    /// `ticket` once the list's work before it is done.
    ///
    /// # Safety
    ///
    /// The passes bound ([`CardWork::bind`]).
    unsafe fn mark(&self, list: &ID3D12GraphicsCommandList, word: usize, ticket: u32) {
        // SAFETY: as the caller vouches; the marks are ours, the word inside
        // them.
        unsafe {
            list.ResourceBarrier(&[uav_barrier()]);
            let marks = self.marks.0.GetGPUVirtualAddress();
            list.SetComputeRootUnorderedAccessView(1, marks);
            list.SetComputeRootUnorderedAccessView(2, marks);
            let constants = [MARK, word as u32, ticket];
            list.SetComputeRoot32BitConstants(0, 3, constants.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
        }
    }
}

struct Entry {
    end: u64,
    generation: u64,
    writable: bool,
    shadow: Option<Arc<Shadow>>,
}

/// Index intervals by their length's highest bit. In each class an owner
/// can only start within one class width of the queried address.
#[derive(Default)]
struct BufferTable {
    entries: BTreeMap<(u64, usize), Entry>,
    classes: BTreeMap<u32, BTreeMap<(u64, usize), u64>>,
    next_generation: u64,
}

impl BufferTable {
    fn remove(&mut self, key: (u64, usize)) -> Option<Entry> {
        let entry = self.entries.remove(&key)?;
        if let Some(class) = (entry.end - key.0).checked_ilog2()
            && let Some(group) = self.classes.get_mut(&class)
        {
            group.remove(&key);
            if group.is_empty() {
                self.classes.remove(&class);
            }
        }
        Some(entry)
    }

    fn insert(&mut self, key: (u64, usize), len: u64) {
        self.remove(key);
        self.next_generation = self
            .next_generation
            .checked_add(1)
            .expect("buffer registration generations exhausted");
        let end = key.0.saturating_add(len);
        if let Some(class) = (end - key.0).checked_ilog2() {
            self.classes.entry(class).or_default().insert(key, end);
        }
        self.entries.insert(
            key,
            Entry {
                end,
                generation: self.next_generation,
                writable: false,
                shadow: None,
            },
        );
    }

    /// The newest starting buffer holding the whole range. Usually it is
    /// among the nearest entries; many short buffers must not hide an
    /// older heap, so fall back to the length index when that scan misses.
    fn locate(&self, address: u64, bytes: u64) -> Option<((u64, usize), u64)> {
        let required = address.checked_add(bytes.max(1))?;
        if let Some((&key, entry)) = self
            .entries
            .range(..=(address, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= required)
        {
            return Some((key, entry.end));
        }
        self.covering(address, required)
            .max_by_key(|(key, _)| *key)
            .map(|(&key, &end)| (key, end))
    }

    /// Every containing entry, without scanning unrelated shorter buffers.
    /// `required` is an exclusive end strictly above `address`.
    fn covering(&self, address: u64, required: u64) -> impl Iterator<Item = (&(u64, usize), &u64)> {
        self.classes
            .iter()
            .filter_map(move |(&class, group)| {
                let max_len = u64::MAX >> (63 - class);
                (max_len >= required - address).then(|| {
                    let first = required.saturating_sub(max_len);
                    group.range((first, 0)..=(address, usize::MAX))
                })
            })
            .flatten()
            .filter(move |(_, end)| **end >= required)
    }

    fn holders(&self, address: u64) -> Vec<(u64, u64)> {
        let Some(required) = address.checked_add(1) else {
            return Vec::new();
        };
        let mut entries: Vec<_> = self.covering(address, required).collect();
        entries.sort_unstable_by(|(a, _), (b, _)| b.cmp(a));
        entries
            .into_iter()
            .map(|(k, end)| (k.0, end - k.0))
            .collect()
    }

    fn owner(&self, address: u64, bytes: u64) -> Option<(usize, u64)> {
        self.locate(address, bytes).map(|(key, end)| (key.1, end))
    }
}

fn buffers() -> std::sync::MutexGuard<'static, BufferTable> {
    static BUFFERS: std::sync::LazyLock<Mutex<BufferTable>> =
        std::sync::LazyLock::new(Default::default);
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let removed = buffers().remove((start, resource));
    if let Some(entry) = removed {
        crate::rt::release_buffer(Some(resource), start, entry.end);
    }
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let (key, entry_end, generation, w) = {
        let map = buffers();
        let found = map
            .locate(address, len)
            .and_then(|(key, _)| map.entries.get_key_value(&key));
        match found {
            Some((
                _,
                Entry {
                    shadow: Some(s), ..
                },
            )) => {
                s.note_lookup(address, end);
                return Some(s.clone());
            }
            Some((&key, e)) => (key, e.end, e.generation, writable::over(&map, key, e.end)),
            None => {
                drop(map);
                return loose(address, end);
            }
        }
    };
    // Made without the map's lock held: making a buffer may wait (for a
    // heap, or VidMm), and every recording thread looks copies up here.
    let len = entry_end - key.0;
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    let host = host()?;
    // The copy's CPU side is a plain heap only when asked
    // ([`card_cpu_heap_ok`]).
    let (buffer, data, card) = match card_for(host, size, w) {
        Some((buffer, data, card)) => {
            crate::host::name(&buffer, || {
                format!("title buffer {:#x}+{len:#x} on the card", key.0)
            });
            (buffer, data, Some(card))
        }
        None => {
            let (staging, data) = host.shared_buffer(size)?;
            crate::host::name(&staging, || format!("title buffer {:#x}+{len:#x}", key.0));
            (staging, data, None)
        }
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let made = Arc::new(Shadow::new(buffer, data, gpu, key.0, len, card));
    let mut map = buffers();
    match map.entries.get_mut(&key) {
        // Another thread made one meanwhile: that one (ours goes).
        Some(entry) if entry.generation == generation => {
            if let Some(s) = &entry.shadow {
                return Some(s.clone());
            }
            entry.shadow = Some(made.clone());
        }
        // Released (or made again) meanwhile: ours serves this use only.
        _ => {
            drop(map);
            carded(&made);
            return Some(made);
        }
    }
    // A copy made past the budget trims the lone ones at once, as a
    // window made does ([`loose`]); the clone held here keeps this one.
    let trimmed = trim_buffers_locked(
        &mut map.entries,
        SUBMISSIONS.load(Ordering::Relaxed),
        now_secs(),
    );
    drop(map);
    // Dropped with the lock released: a `Shadow` frees a GPU resource.
    drop(trimmed);
    made.note_lookup(address, end);
    carded(&made);
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            card = made.carded(),
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", key.0),
            len,
            "buffer copied to the host"
        );
    }
    Some(made)
}

/// The innermost title resource containing the entire range.
pub(crate) fn buffer_owner(address: u64, bytes: u64) -> Option<(usize, u64)> {
    buffers().owner(address, bytes)
}

/// The title buffers holding `address`, innermost first (the one [`find`]
/// copies), as (start, length); none for memory outside every buffer,
/// which [`find`] copies in windows. For logs: it makes no copy.
pub(crate) fn holders(address: u64) -> Vec<(u64, u64)> {
    buffers().holders(address)
}

/// The copy [`find`] gives `[address, address + len)`, if it is made
/// already.
pub(crate) fn existing(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    let map = buffers();
    match map
        .locate(address, len)
        .and_then(|(key, _)| map.entries.get(&key))
    {
        Some(entry) => {
            let shadow = entry.shadow.clone();
            if let Some(shadow) = &shadow {
                shadow.note_lookup(address, end);
            }
            shadow
        }
        None => {
            drop(map);
            let win = window();
            let start = address & !(win - 1);
            let len = end.next_multiple_of(win) - start;
            let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            let shadow = map.get(&(start, len)).cloned();
            drop(map);
            if let Some(shadow) = &shadow {
                shadow.note_lookup(address, end);
            }
            shadow
        }
    }
}

/// A buffer copy of `len` bytes from title address `src` to `dst` in
/// `list`. When either side has a host copy, shaders may have written the
/// source earlier in the submission or read the destination later, so the
/// copy runs on the GPU between host copies (made for the other side if
/// need be) at its place in the list, and the destination goes back to
/// title memory once the list has run. Returns false, recording nothing,
/// when neither side has a copy: title memory is then all there is, and
/// the caller copies it on the CPU at submission.
///
/// A copy within one host buffer (both ranges in the same copy) goes
/// through a staging buffer made for it, which the list keeps until it is
/// reset: one buffer cannot be the source and the destination of a GPU copy
/// at once. The staging buffer is in the card's memory when the buffer is
/// ([`Shadow::carded`]), else in system memory. If it cannot be made, this
/// returns false too (logged, counted): the caller then copies title memory
/// on the CPU at submission, which misses what shaders wrote to the source
/// earlier in the list and what they read of the destination later.
pub(crate) fn copy(list: &HostList, dst: u64, src: u64, len: u64) -> bool {
    if len == 0 {
        return true;
    }
    let (from, to) = (existing(src, len), existing(dst, len));
    if from.is_none() && to.is_none() {
        return false;
    }
    let (Some(from), Some(to), Some(host)) = (
        from.or_else(|| find(src, len)),
        to.or_else(|| find(dst, len)),
        host(),
    ) else {
        return false;
    };
    let (at, from_at) = (to.offset(dst), from.offset(src));
    let same = from.buffer.as_raw() == to.buffer.as_raw();
    // Copies within one buffer go through a staging buffer made for this
    // copy: one buffer cannot be in COPY_SOURCE and COPY_DEST at once, and
    // the debug layer rejects a source in COPY_DEST (message 538).
    // Overlapping ranges then also read the source whole first. A buffer in
    // the card's memory stages there too, not across the bus.
    let through = if same {
        let carded = from.carded();
        let staging = if carded {
            crate::host::buffers::card_buffer(&host.device, len)
        } else {
            host.shared_buffer(len).map(|(buffer, _)| buffer)
        };
        let Some(through) = staging else {
            static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let count = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::warn!(
                    count,
                    len,
                    carded,
                    "no staging buffer for a GPU copy within one buffer: copied on the CPU at \
                     submission, without what shaders of the list wrote or read around it"
                );
            }
            return false;
        };
        #[cfg(test)]
        if carded {
            CARD_STAGED.fetch_add(1, Ordering::Relaxed);
        }
        list.keep(&through);
        Some(through)
    } else {
        None
    };
    // The source as the title or earlier work of the submission left it.
    from.refresh(list, src, len);
    to.gpu_copies(list, dst, len);
    #[cfg(feature = "diagnostics")]
    list.note_read(
        || format!("copy {len:#x} bytes from {src:#x} to {dst:#x} on the GPU"),
        (from.gpu(src), len),
    );
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live buffers (the steps above keep both
    // copies until the list is reset); ranges inside both.
    unsafe {
        if let Some(through) = &through {
            let b = &from.buffer;
            let mut step1 = Vec::with_capacity(3);
            step1.push(uav_barrier());
            if let Some(barrier) = list.buffer_to(b, source) {
                step1.push(barrier);
            }
            step1.push(transition(through, common, dest));
            list.list.ResourceBarrier(&step1);
            list.list.CopyBufferRegion(through, 0, b, from_at, len);
            let mut step2 = Vec::with_capacity(2);
            if let Some(barrier) = list.buffer_to(b, dest) {
                step2.push(barrier);
            }
            step2.push(transition(through, dest, source));
            list.list.ResourceBarrier(&step2);
            list.list.CopyBufferRegion(b, at, through, 0, len);
            let mut step3 = Vec::with_capacity(2);
            if let Some(barrier) = list.buffer_to(b, common) {
                step3.push(barrier);
            }
            step3.push(transition(through, source, common));
            list.list.ResourceBarrier(&step3);
        } else {
            let (a, b) = (&from.buffer, &to.buffer);
            let mut before = Vec::with_capacity(3);
            before.push(uav_barrier());
            if let Some(barrier) = list.buffer_to(a, source) {
                before.push(barrier);
            }
            if let Some(barrier) = list.buffer_to(b, dest) {
                before.push(barrier);
            }
            list.list.ResourceBarrier(&before);
            list.list.CopyBufferRegion(b, at, a, from_at, len);
            let mut after = Vec::with_capacity(2);
            if let Some(barrier) = list.buffer_to(a, common) {
                after.push(barrier);
            }
            if let Some(barrier) = list.buffer_to(b, common) {
                after.push(barrier);
            }
            if !after.is_empty() {
                list.list.ResourceBarrier(&after);
            }
        }
    }
    true
}

/// A memory write in `list` of the low `bytes` (4 or 8) of `value` at
/// title address `address`: if the address has a host copy, also written
/// there on the GPU at this place in the list, so that later commands of
/// the list read it (title memory gets it once the list has run, as
/// before). Returns whether it was.
///
/// shortcut: only where a copy exists already (a word nothing on the GPU
/// read yet does not get one), and only values: timestamps are known when
/// the list has run.
pub(crate) fn write(list: &HostList, address: u64, value: u64, bytes: usize) -> bool {
    if !matches!(bytes, 4 | 8) || !address.is_multiple_of(4) {
        return false;
    }
    let Some(shadow) = existing(address, bytes as u64) else {
        return false;
    };
    let Ok(list2) = list.list.cast::<ID3D12GraphicsCommandList2>() else {
        return false;
    };
    let gpu = shadow.gpu(address);
    let words = [value as u32, (value >> 32) as u32];
    let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = words[..bytes / 4]
        .iter()
        .zip(0..)
        .map(|(&word, i)| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: gpu + 4 * i,
            Value: word,
        })
        .collect();
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("write {value:#x} ({bytes} bytes) at {address:#x} on the GPU"));
    list.keep(&shadow.buffer);
    list.count_gpu_write(&shadow, address as usize, bytes);
    let b = &shadow.buffer;
    // SAFETY: an open list, a live buffer (kept until the list is reset)
    // and destinations inside it.
    unsafe {
        if let Some(barrier) = list.buffer_to(b, D3D12_RESOURCE_STATE_COPY_DEST) {
            list2.ResourceBarrier(&[uav_barrier(), barrier]);
        } else {
            list2.ResourceBarrier(&[uav_barrier()]);
        }
        list2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), None);
        if let Some(barrier) = list.buffer_to(b, D3D12_RESOURCE_STATE_COMMON) {
            list2.ResourceBarrier(&[barrier]);
        }
    }
    true
}

/// Titles also use memory outside any buffer object as GPU memory (BTP 6's
/// interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches. Cold windows are evicted
/// by [`evict_cold`]; one asked for again is copied again from title
/// memory, whose CPU writes and copy-backs are all a copy ever reflects.
///
/// The window size, once per process ([`window`]): `XTP_SHADOW_WINDOW_KIB`,
/// or 256 KiB. A world session's windows held 434 MiB of system memory at
/// 256 KiB, 852 MiB at 1 MiB, for as many bytes copied a frame.
/// The loose window size in bytes, at most 4 MiB (`XTP_SHADOW_WINDOW_KIB`'s
/// cap).
fn window() -> u64 {
    static WINDOW: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *WINDOW.get_or_init(|| window_for(std::env::var("XTP_SHADOW_WINDOW_KIB").ok().as_deref()))
}

/// The window size in bytes for a `XTP_SHADOW_WINDOW_KIB` value in KiB:
/// rounded down to a power of two within 256 KiB to 4 MiB; unset, empty or
/// unreadable: 256 KiB, or the 4 MiB the copies always held under test, as
/// the tests count on it (a child process of [`alone_with`] still gets the
/// variable's size).
fn window_for(asked: Option<&str>) -> u64 {
    const MIN_KIB: u64 = 256;
    const MAX_KIB: u64 = 4 << 10;
    let default = if cfg!(test) { MAX_KIB } else { MIN_KIB };
    let kib = asked
        .and_then(|asked| asked.parse::<u64>().ok())
        .filter(|kib| *kib > 0)
        .map_or(default, |kib| kib.clamp(MIN_KIB, MAX_KIB));
    1 << (63 - (kib << 10).leading_zeros())
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// An existing window copy that covers all of `[start, end)`, the most
/// recently touched of them: a lookup whose reach differs from an earlier
/// one's (a view's end is its own) would otherwise copy an overlapping
/// window of the same title memory, and windows past [`loose_budget`] page
/// a 16 GiB host ([`trim_loose_locked`]). Only windows starting at or
/// before `start` can cover it, which the range bound asks for; the one
/// reused is the one used last (`Shadow::cold_at`), so the sweep does not
/// drop the one the next lookups share.
fn covering_loose(
    map: &BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    end: u64,
) -> Option<Arc<Shadow>> {
    let mut best: Option<(u64, &Arc<Shadow>)> = None;
    for (&(at, len), shadow) in map.range(..=(start, u64::MAX)) {
        // `at <= start` the range's bound gives; the cover needs all of the
        // lookup's reach (offsets in the window are title addresses here).
        if end - at <= len {
            let touched = shadow.cold_at.load(Ordering::Relaxed);
            if best.is_none_or(|(junior, _)| touched > junior) {
                best = Some((touched, shadow));
            }
        }
    }
    best.map(|(_, shadow)| shadow.clone())
}

fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    let win = window();
    let start = address & !(win - 1);
    let len = end.next_multiple_of(win) - start;
    let found = {
        let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&(start, len))
            .cloned()
            .or_else(|| covering_loose(&map, start, end))
    };
    if let Some(shadow) = found {
        shadow.note_lookup(address, end);
        return Some(shadow);
    }
    // Made without the lock held, as in `find`.
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let made = Arc::new(Shadow::new(buffer, data, gpu, start, len, None));
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    // The first one made stays (the clone held here keeps it lone no
    // longer, so the trim below leaves it be).
    let shadow = map.entry((start, len)).or_insert(made).clone();
    // A window made past the budget trims the lone ones at once: between
    // two sweeps (64 submissions) a world that streams its lookups makes
    // windows faster than the sweeps come, and the overshoot is the
    // commit that pages a 16 GiB host ([`evict_cold`]).
    let trimmed = trim_loose_locked(&mut map, SUBMISSIONS.load(Ordering::Relaxed), now_secs());
    drop(map);
    // Dropped with the lock released: a `Shadow` frees a GPU resource.
    drop(trimmed);
    shadow.note_lookup(address, end);
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    Some(shadow)
}

/// The 64 KiB blocks of offsets `[from, to)` in a copy's first 4 MiB, a bit
/// each (none past them).
fn block_mask(from: u64, to: u64) -> u64 {
    const BLOCK: u64 = 64 << 10;
    if to <= from || from >= 64 * BLOCK {
        return 0;
    }
    let (first, last) = (from / BLOCK, (to - 1).min(64 * BLOCK - 1) / BLOCK);
    let bits = last - first + 1;
    let ones = if bits == 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    };
    ones << first
}

/// The bytes of the `size`-byte blocks (a multiple of 64 KiB, at most 4 MiB)
/// that the 64 KiB blocks of `mask` touch.
fn blocks_bytes(mask: u64, size: u64) -> u64 {
    let per = (size >> 16).clamp(1, 64) as u32;
    let group = if per == 64 { u64::MAX } else { (1 << per) - 1 };
    (0..64 / per)
        .filter(|i| mask & (group << (i * per)) != 0)
        .count() as u64
        * size
}

/// For the memory line, once per line: the window copies ([`loose`]) held,
/// those of more than one window, the title memory they cover (overlapping
/// copies count once), how many were looked up since the previous line and
/// since the sixth line back, the bytes their lookups spanned (from the
/// lowest offset looked up to the highest), and the bytes windows of 1 MiB,
/// 256 KiB and 64 KiB would hold for the blocks lookups touched and those
/// refreshes took.
pub(crate) fn loose_use() -> String {
    const MIB: u64 = 1 << 20;
    static MARKS: Mutex<std::collections::VecDeque<u64>> =
        Mutex::new(std::collections::VecDeque::new());
    let now = SUBMISSIONS.load(Ordering::Relaxed);
    let (last, sixth) = {
        let mut marks = lock(&MARKS);
        marks.push_back(now);
        while marks.len() > 7 {
            marks.pop_front();
        }
        let back = |n: usize| marks.len().checked_sub(n + 1).map_or(0, |i| marks[i]);
        (back(1), back(6))
    };
    let copies: Vec<(u64, u64, u64, u64, u64, u64)> = lock(&LOOSE)
        .values()
        .map(|s| {
            let [used, low, high, blocks, refreshed] = &s.looked;
            let (low, high) = (low.load(Ordering::Relaxed), high.load(Ordering::Relaxed));
            (
                s.start,
                s.len,
                used.load(Ordering::Relaxed),
                high.saturating_sub(low),
                blocks.load(Ordering::Relaxed),
                refreshed.load(Ordering::Relaxed),
            )
        })
        .collect();
    let bytes: u64 = copies.iter().map(|c| c.1).sum();
    let (wide, wide_bytes) = copies
        .iter()
        .filter(|c| c.1 > window())
        .fold((0, 0), |(n, b), c| (n + 1, b + c.1));
    let mut ranges: Vec<(u64, u64)> = copies.iter().map(|c| (c.0, c.0 + c.1)).collect();
    ranges.sort_unstable();
    let (mut covered, mut reach) = (0, 0);
    for (from, to) in ranges {
        let from = from.max(reach);
        if to > from {
            covered += to - from;
            reach = to;
        }
    }
    let since = |mark: u64| {
        copies
            .iter()
            .filter(|c| c.2 > mark)
            .fold((0, 0), |(n, b), c| (n + 1, b + c.1))
    };
    let ((recent, recent_bytes), (older, older_bytes)) = (since(last), since(sixth));
    let spanned: u64 = copies.iter().map(|c| c.3).sum();
    // Single-window copies only: a wider one's blocks past 4 MiB are not
    // counted.
    let in_blocks = |size: u64, refreshed: bool| -> u64 {
        copies
            .iter()
            .filter(|c| c.1 == window())
            .map(|c| blocks_bytes(if refreshed { c.5 } else { c.4 }, size))
            .sum()
    };
    format!(
        "{} copies, {} MiB ({wide} of more than one window, {} MiB), covering {} MiB of title memory; \
         looked up since the last line {recent} ({} MiB), since the sixth line back {older} ({} MiB); \
         lookups spanned {} MiB; for the blocks lookups touched, single windows of 1 MiB would hold {} MiB, \
         of 256 KiB {} MiB, of 64 KiB {} MiB; for those refreshes took, 4 MiB ones {} MiB, 1 MiB {} MiB, \
         256 KiB {} MiB, 64 KiB {} MiB",
        copies.len(),
        bytes / MIB,
        wide_bytes / MIB,
        covered / MIB,
        recent_bytes / MIB,
        older_bytes / MIB,
        spanned / MIB,
        in_blocks(1 << 20, false) / MIB,
        in_blocks(256 << 10, false) / MIB,
        in_blocks(64 << 10, false) / MIB,
        in_blocks(4 << 20, true) / MIB,
        in_blocks(1 << 20, true) / MIB,
        in_blocks(256 << 10, true) / MIB,
        in_blocks(64 << 10, true) / MIB,
    )
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .entries
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Title memory as the runtime reserves it, write-watched and touched:
    /// `len` bytes at the start of a window of their own (one loose host
    /// copy, [`find`]). Never freed: the copy outlives the test.
    pub(super) fn watched(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let window = window() as usize;
        assert!(len <= window);
        // SAFETY: a fresh reservation of our own.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * window,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0, "write-watched memory");
        let at = base.next_multiple_of(window);
        // SAFETY: inside the reservation.
        unsafe { (at as *mut u8).write_bytes(0, window) };
        at
    }

    /// Title memory `[at, at + len)`.
    pub(super) fn title(at: usize, len: usize) -> Vec<u8> {
        // SAFETY: the test's memory.
        (0..len)
            .map(|i| unsafe { ((at + i) as *const u8).read_volatile() })
            .collect()
    }

    /// Writes title memory as the title's CPU does.
    pub(super) fn set_title(at: usize, len: usize, byte: u8) {
        for i in 0..len {
            // SAFETY: the test's memory.
            unsafe { ((at + i) as *mut u8).write_volatile(byte) };
        }
    }

    /// A title write while a copy-back runs, given the piece's address.
    type TitleWrite = Box<dyn FnMut(usize)>;

    /// The title's protection changes between [`guard_again`]'s steps,
    /// given the step and the page.
    type GuardStep = Box<dyn FnMut(u8, usize)>;

    thread_local! {
        /// What [`after_reading`] does on this thread.
        static AFTER_READING: std::cell::RefCell<Option<TitleWrite>> =
            const { std::cell::RefCell::new(None) };
        /// The plain reads [`read_pieces`] made on this thread.
        pub(super) static READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Les copies directes que [`read_title`] a faites sur ce thread.
        pub(super) static TITLE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// The write-watch askings refreshes made on this thread.
        pub(super) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// How far short of the faulting byte the next fault at the copy's
        /// instruction on this thread stops it ([`stopped`]).
        pub(super) static LAG: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// What [`guarding_again`] does on this thread.
        static GUARD_AGAIN: std::cell::RefCell<Option<GuardStep>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Called by [`guard_again`] on the faulting thread, with its step (1:
    /// after its query; 2: after its call, the protection found changed)
    /// and the page.
    pub(super) fn guarding_again(step: u8, page: usize) {
        GUARD_AGAIN.with_borrow_mut(|f| {
            if let Some(f) = f {
                f(step, page);
            }
        });
    }

    /// The 4 KiB pages where a plain read met a guard ([`stopped`]).
    static MET: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    /// A plain read met a guard at `at` ([`stopped`]).
    pub(super) fn met(at: usize) {
        MET.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(at & !(KERNEL_PAGE - 1));
    }

    /// How many times plain reads met a guard in the 4 KiB page of `at`.
    fn met_on(at: usize) -> usize {
        let page = at & !(KERNEL_PAGE - 1);
        MET.lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&p| p == page)
            .count()
    }

    /// Notes `[at, at + len)` read whole by the kernel's copy, as a first
    /// read of it does: plain loads read it from now on.
    fn known(at: usize, len: usize) {
        PAGES.note_read(at, len);
    }

    /// Held by the tests that count on what reads learned of pages
    /// ([`Pages`]): the guard tests reset the same page-read cache in
    /// [`crate::watch::tests::serial`].
    fn learned() -> std::sync::MutexGuard<'static, ()> {
        crate::watch::tests::serial()
    }

    /// The census's mode for this process ([`census::mode`]) plus one, 0
    /// to leave it to `XTP_COPYBACK_CENSUS`: set by the census tests, each
    /// in a process of its own ([`alone`]).
    pub(super) static CENSUS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

    /// The census's counters since the last call.
    fn counted() -> [u64; 15] {
        census::take()
    }

    fn at(c: &[u64; 15], k: census::K) -> u64 {
        c[k as usize]
    }

    #[path = "../../shadow_gate_tests.rs"]
    mod gate;

    /// Runs `body` in a process of its own: the test binary again, with
    /// this test alone. Guarded blocks and the order of the vectored
    /// handlers are the process's, and the guard's own tests count the
    /// guarded blocks (they hold a lock of theirs for it).
    pub(crate) fn alone(test: &str, body: impl FnOnce()) {
        alone_with(test, &[], body);
    }

    /// [`alone`], le processus du test ayant en plus les variables `vars`.
    fn alone_with(test: &str, vars: &[(&str, &str)], body: impl FnOnce()) {
        const CHILD: &str = "XTP_SHADOW_TEST_ALONE";
        if std::env::var_os(CHILD).is_some() {
            body();
            return;
        }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([test, "--exact", "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .envs(vars.iter().copied())
            .output()
            .unwrap();
        let (stdout, stderr) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{test} in a process of its own: {stdout}\n{stderr}"
        );
    }

    /// A view of a pagefile section of `len` bytes, mapped read-write, as
    /// the runtime maps physical pages: memory the guard watches. Never
    /// unmapped: copies made of it outlive the test.
    fn view(len: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, PAGE_READWRITE,
        };
        // SAFETY: a fresh section, mapped whole; the view keeps it.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null(), "a section");
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
            windows_sys::Win32::Foundation::CloseHandle(section);
            assert_ne!(view, 0, "a view");
            view
        }
    }

    /// Whether the kernel's write watch has a page of `[at, at + PAGE)`
    /// written (asked without clearing).
    fn kernel_marked(at: usize) -> bool {
        use windows_sys::Win32::System::Memory::GetWriteWatch;
        let mut found = [0usize; PAGE / KERNEL_PAGE];
        let (mut count, mut granularity) = (found.len(), 0);
        // SAFETY: room for `count` addresses; no reset.
        let failed = unsafe {
            GetWriteWatch(
                0,
                at as *const _,
                PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        assert!(!failed, "write-watched memory");
        count > 0
    }

    /// Makes `[at, at + len)` of title memory unmapped (decommitted).
    fn unmap(at: usize, len: usize) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        // SAFETY: the test's own memory, which nothing else uses.
        assert_ne!(unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) }, 0);
    }

    /// Called by [`Shadow::copy_back`] between its read of a piece of title
    /// memory at `at` and its write.
    pub(super) fn after_reading(at: usize) {
        AFTER_READING.with_borrow_mut(|f| {
            if let Some(f) = f {
                f(at);
            }
        });
    }

    impl Shadow {
        /// The copy's bytes at title addresses `[at, at + len)`.
        pub(crate) fn host_bytes(&self, at: usize, len: usize) -> Vec<u8> {
            let from = at - self.start as usize;
            assert!(from + len <= self.len as usize);
            // SAFETY: inside the mapping.
            unsafe { std::slice::from_raw_parts(self.data.add(from), len) }.to_vec()
        }

        /// The snapshot mirrors the copy holds, for submissions in flight
        /// or kept for the next.
        pub(crate) fn snapshots(&self) -> usize {
            let snapshots = self.before.read().unwrap();
            snapshots.live.len() + snapshots.spare.len()
        }

        /// Writes the copy at title addresses `[at, at + len)`, as the GPU
        /// does.
        pub(super) fn set_host(&self, at: usize, len: usize, byte: u8) {
            let from = at - self.start as usize;
            assert!(from + len <= self.len as usize);
            // SAFETY: inside the mapping; tests stand in for the GPU.
            unsafe { self.data.add(from).write_bytes(byte, len) };
        }
    }

    /// A window copy notes its lookups for the memory line: the submission
    /// that last looked it up and the offsets they reached, from the one
    /// that made it and those that found it made. On 4 MiB windows, as
    /// tests hold ([`window_for`]): its lookups reach past 2 MiB.
    #[test]
    fn window_copies_note_their_lookups() {
        let test = "shadow::tests::window_copies_note_their_lookups";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(PAGE) as u64;
        let now = submission();
        let shadow = find(window + 0x40, 0x40).expect("a window copy");
        let again = existing(window + 0x100, 0x10).expect("the same copy");
        assert!(Arc::ptr_eq(&shadow, &again));
        assert_eq!((shadow.start, shadow.len), (window, 4 << 20));
        let far = existing(window + 0x2F_0000, 0x2_0000).expect("the same copy");
        assert!(Arc::ptr_eq(&shadow, &far));
        shadow.note_refreshed(window + 0x10_0000, 0x1000);
        // Below the copy: ignored, not a panic.
        shadow.note_refreshed(window - 1, 0x1000);
        shadow.note_lookup(window - 1, window + 8);
        let [last, low, high, blocks, refreshed] =
            shadow.looked.each_ref().map(|n| n.load(Ordering::Relaxed));
        assert!(last >= now, "looked up at {last}, after submission {now}");
        assert_eq!((low, high), (0x40, 0x31_0000));
        // Blocks 0, 47 and 48: the last lookup crosses a 64 KiB boundary.
        assert_eq!(blocks, 1 | 1 << 47 | 1 << 48);
        assert_eq!(refreshed, 1 << 16, "a refresh's blocks apart");
        let line = loose_use();
        assert!(line.contains(" copies, "), "{line}");
    }

    /// The window size for a `XTP_SHADOW_WINDOW_KIB` value: 1 MiB unset or
    /// unreadable outside tests (4 MiB under test, as the copies always
    /// held), 256 KiB to 4 MiB otherwise, rounded down to a power of two.
    #[test]
    fn the_window_size_follows_its_variable() {
        assert_eq!(window_for(None), 4 << 20, "tests keep the old default");
        assert_eq!(window_for(Some("")), 4 << 20);
        assert_eq!(window_for(Some("later")), 4 << 20);
        assert_eq!(window_for(Some("0")), 4 << 20);
        assert_eq!(window_for(Some("4096")), 4 << 20);
        assert_eq!(window_for(Some("8192")), 4 << 20, "capped at 4 MiB");
        assert_eq!(window_for(Some("1024")), 1 << 20);
        assert_eq!(window_for(Some("256")), 256 << 10);
        assert_eq!(window_for(Some("128")), 256 << 10, "floored at 256 KiB");
        assert_eq!(window_for(Some("300")), 256 << 10, "a power of two below");
        assert_eq!(window_for(Some("3000")), 2 << 20, "a power of two below");
    }

    /// A cold loose window is evicted once nothing holds it, kept while a
    /// copy of it is still about, and copied again when asked for. In a
    /// process of its own: [`LOOSE`] is shared, and the sweep would see
    /// other tests' windows.
    #[test]
    fn cold_lone_windows_are_evicted() {
        let test = "shadow::tests::cold_lone_windows_are_evicted";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            let shadow = find(base + 0x40, 0x40).expect("a window copy");
            let key = (shadow.start, shadow.len);
            assert_eq!(shadow.len, window(), "one window of the current size");
            // As cold as it gets: last looked up at submission 1.
            shadow.looked[0].store(1, Ordering::Relaxed);
            let gone = cold_frames().max(MIN_COLD) + 1;
            evict_cold(gone);
            let held = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(held.contains_key(&key), "kept while a copy is held");
            drop(held);
            drop(shadow);
            evict_cold(gone);
            assert!(
                !LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "dropped once cold and lone"
            );
            // A fresh window stays: its last lookup is this submission (a
            // lookup before any `submission()` numbers 0, as good as cold).
            let now = submission();
            let again = find(base + 0x40, 0x40).expect("a copy again");
            assert_eq!((again.start, again.len), key, "copied again, same key");
            assert_eq!(
                again.looked[0].load(Ordering::Relaxed),
                now,
                "looked up at the submission that asked"
            );
            evict_cold(now);
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while looked up recently"
            );
        });
    }

    /// A window warm by submissions but unused past [`cold_secs`] is
    /// evicted too, and a fresh one stays. In a process of its own:
    /// [`LOOSE`] is shared, and the sweeps would see other tests' windows.
    #[test]
    fn time_cold_lone_windows_are_evicted() {
        let test = "shadow::tests::time_cold_lone_windows_are_evicted";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            // A submission number first: a lookup before any `submission()`
            // numbers 0, as good as cold.
            let now = submission();
            let shadow = find(base + 0x40, 0x40).expect("a window copy");
            let key = (shadow.start, shadow.len);
            // Warm by submissions: looked up at the current one.
            shadow.note_lookup(base + 0x40, base + 0x80);
            assert_eq!(shadow.looked[0].load(Ordering::Relaxed), now);
            // Its coldness by time lies a [`cold_secs`] ahead.
            assert!(
                shadow.cold_at.load(Ordering::Relaxed) >= now_secs() + cold_secs() - 1,
                "the clock of its coldness was reset by the lookup"
            );
            evict_cold(now);
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while warm by both tests"
            );
            // A window past its coldness by time goes, however warm by
            // submissions — once nothing holds it.
            shadow.cold_at.store(0, Ordering::Relaxed);
            evict_cold(now);
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while a copy is held"
            );
            drop(shadow);
            evict_cold(now);
            assert!(
                !LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "dropped once time-cold"
            );
        });
    }

    /// `XTP_SHADOW_COLD_SECS=0` turns the time test off: a window warm by
    /// submissions stays however old its coldness would be. In a process
    /// of its own: the setting is read once, and [`LOOSE`] is shared.
    #[test]
    fn the_time_cold_setting_turns_the_time_test_off() {
        let test = "shadow::tests::the_time_cold_setting_turns_the_time_test_off";
        alone_with(test, &[("XTP_SHADOW_COLD_SECS", "0")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            let now = submission();
            let shadow = find(base + 0x40, 0x40).expect("a window copy");
            let key = (shadow.start, shadow.len);
            assert_eq!(shadow.cold_at.load(Ordering::Relaxed), u64::MAX);
            shadow.note_lookup(base + 0x40, base + 0x80);
            evict_cold(now);
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while warm by submissions"
            );
        });
    }

    /// Past [`loose_budget`]'s memory, the least recently touched lone
    /// windows go however warm they are, and a window a flight holds stays.
    /// In a process of its own: the budget is read once, and [`LOOSE`] is
    /// shared.
    #[test]
    fn the_loose_budget_trims_the_least_recently_touched_windows() {
        let test = "shadow::tests::the_loose_budget_trims_the_least_recently_touched_windows";
        alone_with(test, &[("XTP_LOOSE_BUDGET_MB", "1")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            let now = submission();
            let shadow = find(base + 0x40, 0x40).expect("a window copy");
            let key = (shadow.start, shadow.len);
            assert!(shadow.len > loose_budget(), "the window is over the budget");
            // Held: not lone, so the budget does not touch it.
            evict_cold(now);
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while a copy is held"
            );
            // Lone and warm, but over the budget: trimmed.
            drop(shadow);
            evict_cold(now);
            assert!(
                !LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "trimmed once the budget is past"
            );
        });
    }

    /// The budget takes the least recently touched windows first: of two
    /// warm lone windows over it, the one looked up last stays once the
    /// room the first freed is enough. In a process of its own, for the
    /// budget read once.
    #[test]
    fn the_loose_budget_trims_the_coldest_window_first() {
        let test = "shadow::tests::the_loose_budget_trims_the_coldest_window_first";
        alone_with(test, &[("XTP_LOOSE_BUDGET_MB", "5")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            let other = watched(PAGE) as u64;
            // A submission number first: a lookup before any `submission()`
            // numbers 0, as good as cold.
            submission();
            let first = find(base + 0x40, 0x40).expect("a window copy");
            let second = find(other + 0x40, 0x40).expect("another window copy");
            let (first_key, second_key) = ((first.start, first.len), (second.start, second.len));
            assert_ne!(first_key, second_key, "distinct windows");
            assert_eq!(first.len, window(), "one window apiece");
            // Touched a second apart, so the sweep's order is not a tie.
            let secs = now_secs();
            first.cold_at.store(secs, Ordering::Relaxed);
            second.cold_at.store(secs + 1, Ordering::Relaxed);
            drop(first);
            drop(second);
            evict_cold(submission());
            let held = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!held.contains_key(&first_key), "the earlier window went");
            assert!(
                held.contains_key(&second_key),
                "the later window stayed: the room the first freed is enough"
            );
        });
    }

    /// A cold copy of a registered buffer is trimmed out of the table once
    /// nothing holds it, kept while a flight does, and made again when
    /// asked for. In a process of its own: [`buffers`] is shared, and the
    /// sweep would see other tests' copies.
    #[test]
    fn cold_lone_buffer_copies_are_trimmed() {
        let test = "shadow::tests::cold_lone_buffer_copies_are_trimmed";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(4 * PAGE) as u64;
            register(base as usize, base, (4 * PAGE) as u64);
            let first = find(base + 0x40, 0x40).expect("a buffer copy");
            assert!(
                Arc::ptr_eq(&find(base + 0x40, 0x40).unwrap(), &first),
                "the table serves the copy again"
            );
            // As cold as it gets: last looked up at submission 1.
            first.looked[0].store(1, Ordering::Relaxed);
            let gone = cold_frames().max(MIN_COLD) + 1;
            evict_cold_buffers(gone);
            assert!(
                buffers()
                    .entries
                    .values()
                    .any(|e| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &first))),
                "kept while a flight holds it"
            );
            drop(first);
            evict_cold_buffers(gone);
            assert!(
                buffers().entries.values().all(|e| e.shadow.is_none()),
                "trimmed once cold and lone"
            );
            // Asked for again: the table holds a fresh copy, as on first
            // use.
            let again = find(base + 0x40, 0x40).expect("a copy again");
            assert!(
                buffers()
                    .entries
                    .values()
                    .any(|e| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &again))),
                "the table serves a fresh copy"
            );
            // A copy past its coldness by time goes too, however warm by
            // submissions.
            again.note_lookup(base + 0x40, base + 0x80);
            again.cold_at.store(0, Ordering::Relaxed);
            drop(again);
            evict_cold_buffers(submission());
            assert!(
                buffers().entries.values().all(|e| e.shadow.is_none()),
                "trimmed once time-cold"
            );
        });
    }

    /// A window made past the budget trims the lone ones at once, without
    /// waiting for a sweep ([`loose`]): between two sweeps a world that
    /// streams its lookups makes windows faster than the sweeps come. In a
    /// process of its own: the budget, the window size and the cold tests
    /// are read once, and [`LOOSE`] is shared.
    #[test]
    fn a_window_made_past_the_budget_trims_the_lone_ones() {
        let test = "shadow::tests::a_window_made_past_the_budget_trims_the_lone_ones";
        alone_with(
            test,
            &[
                ("XTP_LOOSE_BUDGET_MB", "4"),
                ("XTP_SHADOW_WINDOW_KIB", "256"),
                ("XTP_SHADOW_COLD_FRAMES", "0"),
                ("XTP_SHADOW_COLD_SECS", "0"),
            ],
            || {
                let Some(_gpu) = crate::testgpu::device(test) else {
                    return;
                };
                assert_eq!(loose_budget(), 4 << 20, "the budget of the test");
                assert_eq!(window(), 256 << 10, "the window size of the test");
                let sweeps = SUBMISSIONS.load(Ordering::Relaxed) / SWEEP_EVERY;
                for _ in 0..20 {
                    let base = watched(PAGE) as u64;
                    // Made and let go: lone as soon as the trim looks.
                    drop(find(base + 0x40, 0x40).expect("a window copy"));
                    let held = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
                    let bytes: u64 = held.values().map(|s| s.len).sum();
                    // The window made last was not lone while the trim ran
                    // (the clone of `find` held it): one window over the
                    // budget besides the lone ones, no more.
                    assert!(
                        bytes <= loose_budget() + window(),
                        "{bytes} bytes of lone windows past the budget"
                    );
                }
                assert_eq!(
                    SUBMISSIONS.load(Ordering::Relaxed) / SWEEP_EVERY,
                    sweeps,
                    "the trim came with the windows made, not a sweep"
                );
                // The sweep settles what the windows made left: the lone
                // ones alone within the budget.
                evict_cold(SUBMISSIONS.load(Ordering::Relaxed));
                let bytes: u64 = LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|s| s.len)
                    .sum();
                assert!(bytes <= loose_budget(), "{bytes} bytes past the budget");
            },
        );
    }

    /// The budget counts the windows a flight holds ([`loose_budget`]): a
    /// world whose views pin windows past it (a host heap's listing keeps
    /// the copies its views named) does not hold lone windows without end
    /// beside them, and a sweep gives up no more warm lone windows than a
    /// fourth of the budget ([`trim_loose_locked`]) — before, counting the
    /// pinned ones had every sweep drop every lone window whatever it was
    /// looked up at, and the world's next lookup copied each again. In a
    /// process of its own, for the settings read once.
    #[test]
    fn the_loose_budget_counts_windows_a_flight_holds() {
        let test = "shadow::tests::the_loose_budget_counts_windows_a_flight_holds";
        alone_with(
            test,
            &[
                ("XTP_LOOSE_BUDGET_MB", "1"),
                ("XTP_SHADOW_WINDOW_KIB", "256"),
                ("XTP_SHADOW_COLD_FRAMES", "0"),
                ("XTP_SHADOW_COLD_SECS", "0"),
            ],
            || {
                let Some(_gpu) = crate::testgpu::device(test) else {
                    return;
                };
                assert_eq!(loose_budget(), 1 << 20, "the budget of the test");
                assert_eq!(window(), 256 << 10, "the window size of the test");
                let lone = || {
                    LOOSE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .values()
                        .filter(|shadow| Arc::strong_count(shadow) == 1)
                        .count()
                };
                // Four windows the test holds: the budget's 1 MiB, spent
                // on them.
                let mut held = Vec::new();
                for _ in 0..4 {
                    let base = watched(PAGE) as u64;
                    held.push(find(base + 0x40, 0x40).expect("a window copy"));
                }
                // A warm lone window beside them: the five are past the
                // budget together, so the sweep takes the lone one — the
                // pinned ones are not the sweep's to free.
                let base = watched(PAGE) as u64;
                let lone_window = find(base + 0x40, 0x40).expect("a window copy");
                let lone_key = (lone_window.start, lone_window.len);
                drop(lone_window);
                evict_cold(SUBMISSIONS.load(Ordering::Relaxed).max(1));
                {
                    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
                    assert!(
                        !map.contains_key(&lone_key),
                        "the budget counts the pinned windows beside the lone one"
                    );
                    assert_eq!(
                        map.len(),
                        4,
                        "the pinned ones stay: not the sweep's to free"
                    );
                }
                // A sweep gives up one window of warm lone ones (a fourth
                // of the budget is one window of the test's), however far
                // past the budget the pinned ones hold it: the world's
                // lookups are not copied again wholesale a sweep.
                for _ in 0..3 {
                    let base = watched(PAGE) as u64;
                    drop(find(base + 0x40, 0x40).expect("a window copy"));
                    assert_eq!(
                        lone(),
                        1,
                        "no more than a fourth of the budget of warm trim a sweep"
                    );
                }
                assert_eq!(
                    LOOSE.lock().unwrap_or_else(|e| e.into_inner()).len(),
                    5,
                    "the four pinned and the one lone the trim left"
                );
                // The tests' holds let go, the five are within the budget:
                // the sweeps leave them be.
                drop(held);
                evict_cold(SUBMISSIONS.load(Ordering::Relaxed).max(1));
                let bytes: u64 = LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .map(|s| s.len)
                    .sum();
                assert!(bytes <= loose_budget(), "{bytes} bytes past the budget");
            },
        );
    }

    /// A lookup whose reach differs from an earlier one's is served by the
    /// window that covers it ([`loose`]): no overlapping copy of the same
    /// title memory made. In a process of its own, for the window size
    /// read once.
    #[test]
    fn a_lookup_reuses_a_window_that_covers_it() {
        let test = "shadow::tests::a_lookup_reuses_a_window_that_covers_it";
        alone_with(test, &[("XTP_SHADOW_WINDOW_KIB", "256")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            assert_eq!(window(), 256 << 10, "the window size of the test");
            let base = watched(PAGE) as u64;
            // A two-window lookup: one copy of both windows.
            let wide = find(base + 0x40, window() + PAGE as u64).expect("a window copy");
            assert_eq!(wide.len, 2 * window(), "both windows of the lookup");
            // A one-window lookup inside it: the wide copy serves it.
            let narrow = find(wide.start + 0x100, 0x10).expect("a window copy");
            assert!(
                Arc::ptr_eq(&narrow, &wide),
                "the covering window serves the lookup"
            );
            assert_eq!(
                LOOSE.lock().unwrap_or_else(|e| e.into_inner()).len(),
                1,
                "no overlapping window made"
            );
            // A lookup reaching past it needs more than the wide copy
            // holds: its own window again.
            let wider = find(base + 0x80, window() * 2).expect("a window copy");
            assert_eq!(wider.len, 3 * window(), "the reach of the lookup");
            assert_eq!(
                LOOSE.lock().unwrap_or_else(|e| e.into_inner()).len(),
                2,
                "a second window for the wider lookup"
            );
        });
    }

    /// A copy keeps no more spare snapshot mirrors than
    /// [`SPARE_MIRRORS`]: more would hold the copy's bytes a second time
    /// for nothing ([`Snapshots::spare`]).
    #[test]
    fn a_copy_keeps_no_more_than_a_couple_of_spare_mirrors() {
        let test = "shadow::tests::a_copy_keeps_no_more_than_a_couple_of_spare_mirrors";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let window = watched(2 * PAGE);
            let shadow = find(window as u64, (2 * PAGE) as u64).expect("a host copy");
            shadow.update(window, 2 * PAGE);
            let (a, b, c) = (submission(), submission(), submission());
            shadow.writing(a, window, PAGE);
            shadow.writing(b, window + PAGE, PAGE);
            shadow.writing(c, window, PAGE);
            assert_eq!(
                shadow.before.read().unwrap().live.len(),
                3,
                "one mirror each in flight"
            );
            shadow.set_host(window + 0x10, 4, 0x61);
            assert_eq!(shadow.copy_back(a, window, PAGE), 4);
            assert_eq!(shadow.copy_back(b, window + PAGE, PAGE), 0);
            assert_eq!(
                shadow.before.read().unwrap().spare.len(),
                SPARE_MIRRORS,
                "two spare: the cap not reached yet"
            );
            // The third's mirror would be a third copy of the copy's bytes:
            // the oldest spare goes instead.
            assert_eq!(shadow.copy_back(c, window, PAGE), 0);
            assert_eq!(
                shadow.before.read().unwrap().spare.len(),
                SPARE_MIRRORS,
                "the cap"
            );
        });
    }

    /// The sweep drops the spare snapshot mirrors of the cold windows it
    /// keeps ([`evict_cold`]): a window nobody writes through is far from
    /// snapshotting, and a mirror made again costs only its first taking's
    /// page faults. A window the test holds is pinned (the sweep cannot
    /// drop it), and its mirror goes all the same.
    #[test]
    fn the_sweep_drops_the_mirrors_of_the_cold_windows_it_keeps() {
        let test = "shadow::tests::the_sweep_drops_the_mirrors_of_the_cold_windows_it_keeps";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let window = watched(2 * PAGE);
            let shadow = find(window as u64, (2 * PAGE) as u64).expect("a host copy");
            shadow.update(window, 2 * PAGE);
            let a = submission();
            shadow.writing(a, window, PAGE);
            shadow.set_host(window + 0x10, 4, 0x61);
            assert_eq!(shadow.copy_back(a, window, PAGE), 4);
            assert_eq!(
                shadow.before.read().unwrap().spare.len(),
                1,
                "the mirror kept for the next snapshots"
            );
            // As cold as it gets, and pinned by the test's hold.
            shadow.looked[0].store(1, Ordering::Relaxed);
            shadow.cold_at.store(0, Ordering::Relaxed);
            let key = (shadow.start, shadow.len);
            evict_cold(SUBMISSIONS.load(Ordering::Relaxed).max(1));
            assert!(
                LOOSE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .contains_key(&key),
                "kept while the test holds it"
            );
            assert_eq!(
                shadow.before.read().unwrap().spare.len(),
                0,
                "the mirror of a cold window goes"
            );
        });
    }

    /// The time test alone sweeps: `XTP_SHADOW_COLD_FRAMES=0` with
    /// `XTP_SHADOW_COLD_SECS` set evicts the windows the seconds ask for
    /// (before, the submission count's `0` turned the sweeps off
    /// altogether). In a process of its own, for the settings read once.
    #[test]
    fn the_time_test_alone_sweeps() {
        let test = "shadow::tests::the_time_test_alone_sweeps";
        alone_with(
            test,
            &[
                ("XTP_SHADOW_COLD_FRAMES", "0"),
                ("XTP_SHADOW_COLD_SECS", "5"),
            ],
            || {
                let Some(_gpu) = crate::testgpu::device(test) else {
                    return;
                };
                assert_eq!(cold_frames(), 0, "the submission count's test is off");
                let base = watched(PAGE) as u64;
                let shadow = find(base + 0x40, 0x40).expect("a window copy");
                let key = (shadow.start, shadow.len);
                drop(shadow);
                std::thread::sleep(std::time::Duration::from_secs(MIN_COLD_SECS + 1));
                evict_cold(SUBMISSIONS.load(Ordering::Relaxed));
                assert!(
                    !LOOSE
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&key),
                    "dropped once past its coldness by time"
                );
            },
        );
    }

    /// Past the buffer copies' budget ([`buffer_budget`]), the least
    /// recently touched lone copies go however warm they are, at the sweep
    /// and at every copy made; a copy a flight holds does not spend the
    /// budget of the lone ones. In a process of its own, for the settings
    /// read once.
    #[test]
    fn the_buffer_budget_trims_the_least_recently_touched_copies() {
        let test = "shadow::tests::the_buffer_budget_trims_the_least_recently_touched_copies";
        alone_with(
            test,
            &[
                ("XTP_BUFFER_BUDGET_MB", "1"),
                ("XTP_SHADOW_COLD_FRAMES", "0"),
                ("XTP_SHADOW_COLD_SECS", "0"),
            ],
            || {
                let Some(_gpu) = crate::testgpu::device(test) else {
                    return;
                };
                assert_eq!(buffer_budget(), 1 << 20, "the budget of the test");
                let mib = 1 << 20;
                let bases: Vec<u64> = (0..3).map(|_| watched(4 * PAGE) as u64).collect();
                for &base in &bases {
                    register(base as usize, base, mib as u64);
                }
                let copy_of = |which: usize| find(bases[which], mib as u64).expect("a buffer copy");
                // A lone copy of 1 MiB, under the budget.
                drop(copy_of(0));
                // A pinned one: the lone copy stays, though the two are
                // past the budget together (the pinned one is not the
                // sweep's to free).
                let pinned = copy_of(1);
                evict_cold_buffers(SUBMISSIONS.load(Ordering::Relaxed).max(1));
                assert!(
                    buffers()
                        .entries
                        .values()
                        .filter_map(|e| e.shadow.as_ref())
                        .count()
                        == 2,
                    "both stayed: a pinned copy does not spend the budget of a lone one"
                );
                // Lone themselves, the two are past the budget: the least
                // recently touched goes.
                let secs = now_secs();
                buffers()
                    .entries
                    .values()
                    .filter_map(|e| e.shadow.as_ref())
                    .for_each(|s| s.cold_at.store(secs, Ordering::Relaxed));
                pinned.cold_at.store(secs + 1, Ordering::Relaxed);
                drop(pinned);
                evict_cold_buffers(SUBMISSIONS.load(Ordering::Relaxed).max(1));
                assert!(
                    buffers()
                        .entries
                        .values()
                        .filter_map(|e| e.shadow.as_ref())
                        .count()
                        == 1,
                    "one copy within the budget"
                );
                // A copy made past the budget trims the lone ones at once:
                // the third's making leaves one lone copy over it.
                let third = copy_of(2);
                assert!(
                    buffers()
                        .entries
                        .values()
                        .filter_map(|e| e.shadow.as_ref())
                        .count()
                        == 2,
                    "the copy made and one lone one"
                );
                drop(third);
                evict_cold_buffers(SUBMISSIONS.load(Ordering::Relaxed).max(1));
                assert!(
                    buffers()
                        .entries
                        .values()
                        .filter_map(|e| e.shadow.as_ref())
                        .count()
                        == 1,
                    "back within the budget once the sweep sees them lone"
                );
            },
        );
    }

    /// A fresh copy of a registered buffer is not trimmed while warm: the
    /// sweeps leave what the title is using alone.
    #[test]
    fn warm_buffer_copies_are_kept() {
        let test = "shadow::tests::warm_buffer_copies_are_kept";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(4 * PAGE) as u64;
            register(base as usize, base, (4 * PAGE) as u64);
            // A submission number first: a lookup before any `submission()`
            // numbers 0, as good as cold.
            let now = submission();
            let first = find(base + 0x40, 0x40).expect("a buffer copy");
            evict_cold_buffers(now);
            assert!(
                buffers()
                    .entries
                    .values()
                    .any(|e| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &first))),
                "kept while looked up recently"
            );
        });
    }

    #[test]
    fn default_budgets_and_cold_secs_stay_generous() {
        let test = "shadow::tests::default_budgets_and_cold_secs_stay_generous";
        alone(test, || {
            assert_eq!(loose_budget(), 896 << 20);
            assert_eq!(buffer_budget(), 640 << 20);
            assert_eq!(mirror_budget(), 512 << 20);
            assert_eq!(cold_secs(), 12);
        });
    }

    #[test]
    fn mirror_budget_spares_recently_touched_copies_and_trims_coldest_first() {
        let test =
            "shadow::tests::mirror_budget_spares_recently_touched_copies_and_trims_coldest_first";
        alone_with(test, &[("XTP_MIRROR_BUDGET_MB", "1")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let mib = 1 << 20;
            let bases: Vec<u64> = (0..3).map(|_| watched(4 * PAGE) as u64).collect();
            for &base in &bases {
                register(base as usize, base, mib as u64);
            }
            let now = submission();
            let older = find(bases[0], mib as u64).expect("older buffer copy");
            let recent = find(bases[1], mib as u64).expect("recent buffer copy");
            for (shadow, base) in [(&older, bases[0]), (&recent, bases[1])] {
                shadow.update(base as usize, PAGE);
                shadow.writing(now, base as usize, PAGE);
                shadow.copy_back(now, base as usize, PAGE);
            }
            assert_eq!(MIRRORS.load(Ordering::Relaxed), 2 * mib as u64);
            let secs = now_secs().saturating_add(WARM_GRACE_SECS + 1);
            // `older` was touched `WARM_GRACE_SECS + 1` seconds before `secs`;
            // `recent` was touched at `secs` (within `WARM_GRACE_SECS`).
            older.cold_at.store(cold_secs(), Ordering::Relaxed);
            recent.cold_at.store(secs + cold_secs(), Ordering::Relaxed);
            trim_spare_mirrors_to_budget(&[older.clone(), recent.clone()], secs);
            assert_eq!(
                MIRRORS.load(Ordering::Relaxed),
                mib as u64,
                "only the non-recent copy's spare mirror is trimmed down to the 1 MiB budget"
            );
            assert_eq!(older.before.read().unwrap().spare.len(), 0);
            assert_eq!(recent.before.read().unwrap().spare.len(), 1);
            // Even when `recent` is still over the budget on its own, its
            // spare mirror is spared while within `WARM_GRACE_SECS`.
            let third = find(bases[2], mib as u64).expect("third buffer copy");
            third.update(bases[2] as usize, PAGE);
            third.writing(now, bases[2] as usize, PAGE);
            third.copy_back(now, bases[2] as usize, PAGE);
            third.cold_at.store(secs + cold_secs(), Ordering::Relaxed);
            assert_eq!(MIRRORS.load(Ordering::Relaxed), 2 * mib as u64);
            trim_spare_mirrors_to_budget(&[recent.clone(), third.clone()], secs);
            assert_eq!(
                MIRRORS.load(Ordering::Relaxed),
                2 * mib as u64,
                "recently touched copies never lose their spare mirrors"
            );
        });
    }

    #[test]
    fn cold_pinned_buffer_copies_drop_spare_mirrors() {
        let test = "shadow::tests::cold_pinned_buffer_copies_drop_spare_mirrors";
        alone_with(test, &[("XTP_MIRROR_BUDGET_MB", "0")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(4 * PAGE) as u64;
            register(base as usize, base, (4 * PAGE) as u64);
            let now = submission();
            let pinned = find(base, (4 * PAGE) as u64).expect("pinned buffer copy");
            pinned.update(base as usize, PAGE);
            pinned.writing(now, base as usize, PAGE);
            pinned.copy_back(now, base as usize, PAGE);
            assert_eq!(pinned.before.read().unwrap().spare.len(), 1);
            pinned.cold_at.store(0, Ordering::Relaxed);
            evict_cold_buffers(now);
            assert_eq!(
                pinned.before.read().unwrap().spare.len(),
                0,
                "cold pinned buffer copy drops its spare mirror"
            );
            assert!(
                buffers()
                    .entries
                    .values()
                    .any(|e| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, &pinned))),
                "pinned buffer copy itself remains in the table"
            );
        });
    }

    /// `XTP_SHADOW_WINDOW_KIB` sizes the windows from the start, in a
    /// process of its own: the size is read once.
    #[test]
    fn the_window_size_variable_sizes_the_windows() {
        let test = "shadow::tests::the_window_size_variable_sizes_the_windows";
        alone_with(test, &[("XTP_SHADOW_WINDOW_KIB", "256")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(PAGE) as u64;
            let shadow = find(base + 0x40, 0x40).expect("a window copy");
            assert_eq!(shadow.len, 256 << 10, "the variable's window size");
        });
    }

    /// Many smaller buffers may end before a lookup into an older heap.
    /// They must not hide the heap's existing host copy: a second copy
    /// loses GPU writes made through the first one.
    #[test]
    fn registered_buffer_lookup_survives_many_shorter_buffers() {
        let test = "shadow::tests::registered_buffer_lookup_survives_many_shorter_buffers";
        alone(test, || {
            let Some(gpu) = crate::testgpu::device(test) else {
                return;
            };
            let base = watched(4 * PAGE);
            let address = base + 2 * PAGE;
            register(base, base as u64, (4 * PAGE) as u64);
            let first = find(address as u64, 16).unwrap();
            first.update(address, 16);
            for i in 1..=96 {
                register(base + i, (base + i) as u64, 1);
            }
            assert_eq!(
                buffer_owner(address as u64, 16),
                Some((base, (base + 4 * PAGE) as u64))
            );
            let existing = existing(address as u64, 16).expect("the registered copy still exists");
            let found = find(address as u64, 16).unwrap();
            assert!(Arc::ptr_eq(&first, &existing));
            assert!(Arc::ptr_eq(&first, &found));
            let list = gpu.host().new_list().unwrap();
            assert!(write(&list, address as u64, 0x1234_5678, 4));
            list.close();
            gpu.host().execute(&[&list]);
            gpu.host().drain();
            assert_eq!(first.host_bytes(address, 4), 0x1234_5678u32.to_le_bytes());
            for i in 1..=96 {
                unregister(base + i, (base + i) as u64);
            }
            unregister(base, base as u64);
        });
    }

    #[test]
    fn buffer_interval_owners_match_full_search_after_mutation() {
        let mut table = BufferTable::default();
        for i in 0..256usize {
            let start = ((i * 37) % 127) as u64;
            table.insert((start, i), 1u64 << (i % 9));
        }
        table.insert((u64::MAX - 100, 500), 200);
        table.insert((u64::MAX - 1, 501), 0);
        table.insert((17, 1000), u64::MAX);
        table.insert((1 << 40, 1001), 1 << 63);
        for pass in 0..3 {
            for address in (0..640).chain([1 << 40, u64::MAX - 100, u64::MAX - 1, u64::MAX]) {
                let holders: Vec<_> = table
                    .entries
                    .range(..=(address, usize::MAX))
                    .rev()
                    .filter(|(_, e)| e.end > address)
                    .map(|(k, e)| (k.0, e.end - k.0))
                    .collect();
                assert_eq!(table.holders(address), holders);
                for bytes in [0u64, 1, 17, 64, 256, u64::MAX] {
                    let expected = address.checked_add(bytes.max(1)).and_then(|end| {
                        table
                            .entries
                            .range(..=(address, usize::MAX))
                            .rev()
                            .find(|(_, e)| e.end >= end)
                            .map(|(k, e)| (k.1, e.end))
                    });
                    assert_eq!(
                        table.owner(address, bytes),
                        expected,
                        "pass {pass}, address {address:#x}, bytes {bytes:#x}"
                    );
                }
            }
            for i in 0..256usize {
                let start = ((i * 37) % 127) as u64;
                if pass == 0 && i % 2 == 0 {
                    table.remove((start, i));
                } else if pass == 1 {
                    table.insert((start, i), (i % 23) as u64);
                }
            }
        }
    }

    /// A mirror counts each 4 KiB page snapshots wrote once.
    #[test]
    fn mirrors_count_the_pages_snapshots_write() {
        let mut mirror = Mirror::new(64 << 10);
        mirror.note_written(0, 1);
        mirror.note_written(4095, 4097);
        mirror.note_written(60 << 10, 64 << 10);
        mirror.note_written(5, 5);
        assert_eq!(mirror.pages, 3, "pages 0, 1 and 15");
        assert_eq!(mirror.written, vec![1 | 1 << 1 | 1 << 15]);
    }

    /// The 64 KiB blocks a range touches in a window's first 4 MiB, and the
    /// bytes larger blocks holding them would take.
    #[test]
    fn window_blocks_count_what_lookups_touch() {
        const K: u64 = 1 << 10;
        assert_eq!(block_mask(0, 1), 1);
        assert_eq!(block_mask(0, 64 * K), 1);
        assert_eq!(block_mask(64 * K - 1, 64 * K + 1), 0b11);
        assert_eq!(block_mask(0, 4096 * K), u64::MAX);
        assert_eq!(block_mask(4032 * K, 8192 * K), 1 << 63, "cut at 4 MiB");
        assert_eq!(block_mask(4096 * K, 4100 * K), 0, "past 4 MiB");
        assert_eq!(block_mask(5, 5), 0, "nothing");
        // Blocks 0, 5 and 63.
        let mask = 1 | 1 << 5 | 1 << 63;
        assert_eq!(blocks_bytes(mask, 64 * K), 3 * 64 * K);
        assert_eq!(blocks_bytes(mask, 256 * K), 3 * 256 * K, "0-3, 4-7, 60-63");
        assert_eq!(blocks_bytes(mask, 1024 * K), 2 * 1024 * K, "0-15, 48-63");
        assert_eq!(blocks_bytes(mask, 4096 * K), 4096 * K);
        assert_eq!(blocks_bytes(0, 4096 * K), 0);
    }

    /// `XTP_FULL_REFRESH=1` (a diagnostic): before a submission, a copy the
    /// write tracking left stale is taken whole from title memory again,
    /// but where GPU work in flight writes it. In a process of its own,
    /// where the switch is read afresh.
    #[test]
    fn a_full_refresh_takes_every_copy_whole_but_what_gpu_work_writes() {
        const CHILD: &str = "XTP_SHADOW_TEST_FULL_REFRESH";
        let test = "shadow::tests::a_full_refresh_takes_every_copy_whole_but_what_gpu_work_writes";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("XTP_FULL_REFRESH", "1")
                .output()
                .unwrap();
            let (stdout, stderr) = (
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "{test} in a process of its own: {stdout}\n{stderr}"
            );
            return;
        }
        assert_eq!(full_refresh(), FullRefresh::Every(1));
        let window = watched(4 * PAGE);
        let shadow = find(window as u64, (4 * PAGE) as u64).expect("a host copy");
        set_title(window, 4 * PAGE, 0x11);
        shadow.update(window, 4 * PAGE);
        // Stale, and the tracking does not know: the copy holds other bytes
        // than title memory.
        shadow.set_host(window, 4 * PAGE, 0x22);
        assert!(!shadow.stale(window, window + 4 * PAGE));
        // The four pieces count as writes the tracking missed; the busy
        // page is left out by the caller, not by the count.
        assert_eq!(shadow.missed(window, window + 4 * PAGE), 4 * PAGE);
        // GPU work in flight writes the second page.
        let writing = submission();
        shadow.writing(writing, window + PAGE, PAGE);
        let next = submission();
        assert!(refresh_due(next));
        refresh_everything(next);
        let lists = cards_around(next);
        assert_eq!(
            shadow.missed(window, window + PAGE),
            0,
            "taken: nothing missed now"
        );
        assert!(
            lists.first.is_none() && lists.last.is_none(),
            "no copy on the card"
        );
        let all =
            |at: usize, len: usize, byte: u8| shadow.host_bytes(at, len).iter().all(|&b| b == byte);
        assert!(all(window, PAGE, 0x11), "taken again");
        assert!(
            all(window + PAGE, PAGE, 0x22),
            "what the GPU writes, left alone"
        );
        assert!(all(window + 2 * PAGE, 2 * PAGE, 0x11), "taken again");
        assert_eq!(shadow.copy_back(writing, window + PAGE, PAGE), 0);

        // A GPU word has no shader/copy Busy entry. The independent
        // submission's whole-memory sweep must consume the earlier label
        // and its readers before it touches their shadow.
        let [first, independent] = std::array::from_fn(|_| host.new_list().unwrap());
        assert!(write(&first, window as u64, 0xdead_beef, 4));
        first.defer_write(window as _, crate::queue::Written::Value(0xdead_beef), 4);
        first.close();
        independent.close();
        let mut gate = crate::host::submissions::Gate::close(host);
        host.execute(&[&first]);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(80));
                gate.open();
            });
            host.execute(&[&independent]);
            assert_eq!(title(window, 4), 0xdead_beefu32.to_le_bytes());
        });
        host.drain();
        assert_eq!(shadow.host_bytes(window, 4), 0xdead_beefu32.to_le_bytes());
    }

    #[test]
    fn learned_copy_back_keeps_the_completed_submission_until_first_touch() {
        let test =
            "shadow::tests::learned_copy_back_keeps_the_completed_submission_until_first_touch";
        alone(test, || {
            let Some(gpu) = crate::testgpu::device(test) else {
                return;
            };
            let host = gpu.host();
            const REOPEN: &str = "XTP_TEST_REOPEN_READMAP";
            let local = tempfile::tempdir().unwrap();
            let previous = std::env::var_os(REOPEN);
            let path = previous
                .as_ref()
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| local.path().join("one-build.v1"));
            crate::configure_copy_back(Some(path.clone()));
            crate::watch::tests::with_physical_views(|at, alias, private| {
                register(1, at as u64, (4 * PAGE) as u64);
                let s = find(at as u64, (4 * PAGE) as u64).unwrap();
                // The fourth page is a write-only GPU destination. It never
                // went through an ordinary refresh or its write guard.
                s.update(at, 3 * PAGE);
                let publish = |address, byte| {
                    let id = submission();
                    s.writing_by(id, address, PAGE, 123);
                    s.set_host(address + 7, 1, byte);
                    copy_back_all_with(id, &[(s.clone(), address, PAGE)], true)
                };
                if previous.is_some() {
                    // A new process, with fresh virtual addresses and no live
                    // owners. The same writer/offset is eager on its first use.
                    assert_eq!(publish(at, 0x51), PAGE);
                    assert_eq!(title(private + 7, 1), [0x51]);
                    assert_eq!(publish(at + 3 * PAGE, 4), 0);
                    assert_eq!(title(private + 3 * PAGE + 7, 1), [0]);
                    host.drain();
                    unregister(1, at as u64);
                    return;
                }
                assert_eq!(publish(at, 0x51), 0);
                // Reuse the D3D buffer for B before the CPU consumes A.
                let b = submission();
                s.writing_by(b, at, PAGE, 123);
                s.set_host(at + 7, 1, 0x72);
                assert_eq!(title(private + 7, 1), [0]);
                {
                    let gate = std::sync::Barrier::new(2);
                    let read = |address: usize| {
                        gate.wait();
                        // SAFETY: the test holds this CPU view across the read.
                        unsafe { (address as *const u8).read_volatile() }
                    };
                    std::thread::scope(|readers| {
                        let a = readers.spawn(|| read(alias + 7));
                        assert_eq!(read(at + 7), 0x51);
                        assert_eq!(a.join().unwrap(), 0x51);
                    });
                }
                assert_eq!(s.copy_back(b, at, PAGE), PAGE);
                assert_eq!(title(private + 7, 1), [0x72]);
                crate::save_copy_back_map();

                // Identical allocation with a different page offset stays
                // cold. A kernel read must resolve it just like a CPU load.
                assert_eq!(publish(at + PAGE, 0xa1), 0);
                let mut byte = [0; 1];
                assert!(crate::host::read_into((alias + PAGE + 7) as _, &mut byte));
                assert_eq!(byte, [0xa1]);
                // Une lecture interne ne doit pas rendre le prochain résultat immédiat.
                assert_eq!(publish(at + PAGE, 0xa2), 0);
                assert_eq!(publish(at + 2 * PAGE, 0xb1), 0);
                // A DirectStorage destination is pinned before the first
                // byte is written, including writes that restore old values.
                let physical = private + 2 * PAGE;
                {
                    let _pin = crate::pin_copy_back(physical, PAGE);
                    assert_eq!(title(physical + 7, 1), [0xb1]);
                    set_title(physical + 7, 1, 0);
                    crate::watch::writing(at + 2 * PAGE, PAGE);
                }
                assert_eq!(title(alias + 2 * PAGE + 7, 1), [0]);
                // Replacing an untouched result updates the pending data
                // without publishing either result to the CPU's backing.
                assert_eq!(publish(at + 3 * PAGE, 3), 0);
                assert_eq!(publish(at + 3 * PAGE, 4), 0);
                assert_eq!(title(private + 3 * PAGE + 7, 1), [0]);
                assert_eq!(title(alias + 3 * PAGE + 7, 1), [4]);

                // Two shadows through different virtual views can land on
                // exactly the same byte. Give them in reverse address order.
                register(2, alias as u64, (4 * PAGE) as u64);
                let other = find(alias as u64, (4 * PAGE) as u64).unwrap();
                assert!(!Arc::ptr_eq(&s, &other));
                let _pin = crate::pin_copy_back(private, PAGE);
                let (first, second) = if at > alias {
                    ((&s, at + 42), (&other, alias + 42))
                } else {
                    ((&other, alias + 42), (&s, at + 42))
                };
                let id = submission();
                for ((shadow, address), byte) in [(first, 0x31), (second, 0x42)] {
                    shadow.update(address, 1);
                    shadow.writing(id, address, 1);
                    shadow.set_host(address, 1, byte);
                }
                let back = [
                    (first.0.clone(), first.1, 1),
                    (second.0.clone(), second.1, 1),
                ];
                assert_eq!(copy_back_all_with(id, &back, true), 1);
                assert_eq!(title(private + 42, 1), [0x31]);
                assert_eq!(second.0.host_bytes(second.1, 1), [0x31]);
                drop(_pin);
                unregister(2, alias as u64);
                host.drain();
                unregister(1, at as u64);
            });
            if previous.is_none() {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([test, "--exact", "--nocapture", "--test-threads=1"])
                    .env(REOPEN, path)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "fresh process: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        });
    }

    /// The card's passes compile, and their pipeline is made.
    #[test]
    fn the_cards_passes_are_made() {
        let test = "shadow::tests::the_cards_passes_are_made";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        if let Err(e) = CardWork::new(host) {
            panic!("{e}");
        }
    }

    #[test]
    fn card_limits_prefers_min_kb_and_clamps_to_page_floor() {
        assert_eq!(card_limits_for(None, None, None), (1 << 20, 1536 << 20));
        assert_eq!(
            card_limits_for(Some("64"), Some("16"), Some("1024")),
            (64 << 10, 1024 << 20)
        );
        assert_eq!(
            card_limits_for(Some("16"), Some("8"), None),
            (1 << 16, 1536 << 20)
        );
        assert!(cards_for(Some("1"), false));
        assert!(!cards_for(Some(" 0 "), true));
        assert!(cards_for(None, true), "the device's default");
        assert!(!cards_for(None, false));
        assert_eq!(
            card_limits_for(Some("bad"), Some("32"), Some("256")),
            (32 << 20, 256 << 20)
        );
        assert!(scatter_run(0, 4));
        assert!(scatter_run(128, 384));
        assert!(!scatter_run(128, 388));
        assert!(!scatter_run(129, 133));
        assert!(!scatter_run(128, 131));
    }

    /// Short aligned upload ranges go through the scatter compute shader while
    /// unaligned and longer ranges copy through `CopyBufferRegion`, and both
    /// land accurately before `CARD_PASS` hashes and fetches back.
    #[test]
    fn card_scatter_uploads_short_runs_alongside_copies() {
        let test = "shadow::tests::card_scatter_uploads_short_runs_alongside_copies";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let mut work = CardWork::new(host).expect("card work");
        const SIZE: u64 = 1 << 16;
        let buffer = crate::host::buffers::card_buffer(&host.device, SIZE).expect("card buffer");
        let (staging, data) = host.shared_buffer(SIZE).expect("staging buffer");
        let (after, after_data) = host.shared_buffer(SIZE).expect("after buffer");
        // SAFETY: `buffer` is live on `host`.
        let gpu_addr = unsafe { buffer.GetGPUVirtualAddress() };
        let card = Card {
            staging: CardCpu::Gpu(staging),
            after: after::made(after, after_data, SIZE),
            dirty: Mutex::default(),
            uploading: Mutex::default(),
            parts: Mutex::default(),
            bytes: SIZE,
        };
        let shadow = Arc::new(Shadow::new(
            buffer,
            data,
            gpu_addr,
            0x2_0000_0000,
            SIZE,
            Some(card),
        ));
        let uploads = vec![(0, 16), (128, 384), (512, 516), (1001, 1013), (2048, 2560)];
        let mut expected = vec![0u8; 4096];
        for (idx, &(a, b)) in uploads.iter().enumerate() {
            for (off, byte) in (a..b).enumerate() {
                let val = ((idx * 37 + off) % 251) as u8 + 1;
                expected[byte] = val;
                // SAFETY: `byte < 4096 <= SIZE` is inside `staging`'s mapping.
                unsafe { data.add(byte).write(val) };
            }
        }
        let job = Job {
            shadow: shadow.clone(),
            uploads,
            spans: vec![(0, 64), (1000, 1024)],
            fetches: vec![(0, 4096)],
            first_span: 0,
            first_fetch: 0,
            first_pair: 0,
            pair_count: 0,
        };
        let planned = work.plan(1, vec![job]);
        let lists = [planned.first, planned.last];
        // SAFETY: both lists are closed and keep their resources alive via `slot.keep`.
        unsafe { host.queue().ExecuteCommandLists(&lists) };
        host.submit(&[]);
        host.drain();

        // SAFETY: `after` finished copying before `drain()` returned.
        let actual = unsafe { std::slice::from_raw_parts(after_data, 4096) };
        assert_eq!(actual, &expected[..]);
        let card = shadow.card.as_ref().expect("card state");
        let parts = lock(&card.parts);
        assert_eq!(parts.len(), 1);
        assert!(parts[0].spans.iter().all(|&(_, _, i)| !parts[0].changed(i)));
    }

    /// [`card_cpu_heap_for`], for `XTP_CARD_CPU_HEAP`'s text.
    #[test]
    fn card_cpu_heap_is_off_unless_asked() {
        assert!(!card_cpu_heap_for(None));
        assert!(!card_cpu_heap_for(Some(std::ffi::OsStr::new(""))));
        assert!(card_cpu_heap_for(Some(std::ffi::OsStr::new("1"))));
        assert!(!card_cpu_heap_for(Some(std::ffi::OsStr::new("0"))));
    }

    /// A copy in the card's memory with a plain heap CPU side
    /// ([`CardCpu::Cpu`], ported from vix0e0e/VIctory-LITE, GPL-3.0):
    /// uploads go through an upload buffer, and the card side's bytes land
    /// as with a D3D12 system-memory CPU side.
    #[test]
    fn card_uploads_of_a_heap_cpu_side_go_through_an_upload_buffer() {
        let test = "shadow::tests::card_uploads_of_a_heap_cpu_side_go_through_an_upload_buffer";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let mut work = CardWork::new(host).expect("card work");
        const SIZE: u64 = 1 << 16;
        let buffer = crate::host::buffers::card_buffer(&host.device, SIZE).expect("card buffer");
        let (after, after_data) = host.shared_buffer(SIZE).expect("after buffer");
        // SAFETY: `buffer` is live on `host`.
        let gpu_addr = unsafe { buffer.GetGPUVirtualAddress() };
        // The heap CPU side: bytes on the normal heap, not a D3D12 buffer.
        let mut heap = vec![0u8; SIZE as usize].into_boxed_slice();
        let data = heap.as_mut_ptr();
        let card = Card {
            staging: CardCpu::Cpu(heap),
            after: after::made(after, after_data, SIZE),
            dirty: Mutex::default(),
            uploading: Mutex::default(),
            parts: Mutex::default(),
            bytes: SIZE,
        };
        let shadow = Arc::new(Shadow::new(
            buffer,
            data,
            gpu_addr,
            0x2_0000_0000,
            SIZE,
            Some(card),
        ));
        let uploads = vec![(0, 16), (128, 384), (512, 516), (1001, 1013), (2048, 2560)];
        let mut expected = vec![0u8; 4096];
        for (idx, &(a, b)) in uploads.iter().enumerate() {
            for (off, byte) in (a..b).enumerate() {
                let val = ((idx * 37 + off) % 251) as u8 + 1;
                expected[byte] = val;
                // SAFETY: `byte < 4096 <= SIZE` is inside the heap.
                unsafe { data.add(byte).write(val) };
            }
        }
        let job = Job {
            shadow: shadow.clone(),
            uploads,
            spans: vec![(0, 64), (1000, 1024)],
            fetches: vec![(0, 4096)],
            first_span: 0,
            first_fetch: 0,
            first_pair: 0,
            pair_count: 0,
        };
        let planned = work.plan(1, vec![job]);
        let lists = [planned.first, planned.last];
        // SAFETY: both lists are closed and keep their resources alive via `slot.keep`.
        unsafe { host.queue().ExecuteCommandLists(&lists) };
        host.submit(&[]);
        host.drain();

        // SAFETY: `after` finished copying before `drain()` returned.
        let actual = unsafe { std::slice::from_raw_parts(after_data, 4096) };
        assert_eq!(actual, &expected[..]);
        let card = shadow.card.as_ref().expect("card state");
        let parts = lock(&card.parts);
        assert_eq!(parts.len(), 1);
        assert!(parts[0].spans.iter().all(|&(_, _, i)| !parts[0].changed(i)));
        // The CPU side stayed a plain heap.
        assert!(matches!(card.staging, CardCpu::Cpu(_)));
    }

    /// An upload-only card plan (`parts == 0`) must stay pinned until the host
    /// submission fence completes, even if `cards_first` already wrote its
    /// shader mark and another thread hits the card budget and calls `let_go()`.
    #[test]
    fn card_upload_only_slot_stays_pinned_until_host_fence_completes() {
        let test = "shadow::tests::card_upload_only_slot_stays_pinned_until_host_fence_completes";
        alone_with(
            test,
            &[
                ("XTP_CARD_BUFFERS", "1"),
                ("XTP_CARD_BUFFERS_MIN_KB", "64"),
                ("XTP_CARD_BUFFERS_MB", "1"),
                ("XTP_FRAMES_IN_FLIGHT", "1"),
            ],
            || {
                let _serial = crate::host::submissions::serial();
                let Some(gpu) = crate::testgpu::device(test) else {
                    return;
                };
                let host = gpu.host();
                let a = crate::testgpu::TitleBuffer::new(512 << 10);
                let b = crate::testgpu::TitleBuffer::new(512 << 10);
                assert!(a.shadow().carded() && b.shadow().carded());
                // Upload initial card state before opening the in-flight window so
                // `list1` only touches `a` and `list2` only touches `b`.
                let init = host.new_list().unwrap();
                a.shadow().refresh(&init, a.address(), 1024);
                b.shadow().refresh(&init, b.address(), 1024);
                init.close();
                host.execute(&[&init]);
                host.drain();

                a.set_words(|i| 0x4400_0000 + i as u32);
                let list1 = host.new_list().unwrap();
                a.shadow().refresh(&list1, a.address(), 1024);
                list1.close();

                let mut gate = crate::host::submissions::Gate::close(host);
                host.execute(&[&list1]);

                // Simulate `cards_first`'s MARK dispatch finishing before the
                // submission's host fence completes (`parts == 0`).
                let slot0_ticket = {
                    let mut w = lock(work().expect("card work"));
                    assert!(!w.slots.is_empty());
                    let s = &w.slots[0];
                    assert_eq!(s.parts, 0);
                    assert!(matches!(s.fence, SlotFence::Submitted(_)));
                    let ticket = s.ticket;
                    // SAFETY: slot 0's first mark word is inside `marks`.
                    unsafe { w.marks.1.write_volatile(ticket) };
                    assert!(!w.free(0), "slot must stay pinned while fence is in flight");
                    w.let_go();
                    assert!(
                        !w.slots[0].keep.is_empty(),
                        "let_go must not drop in-flight shadow resources"
                    );
                    ticket
                };
                let _ = slot0_ticket;

                // Exceeding the 1 MiB budget invokes `let_go()` on another path
                // while submission 1 is still running; `a` stays alive and `c`
                // falls back to system memory.
                let c = crate::testgpu::TitleBuffer::new(512 << 10);
                assert!(!c.shadow().carded());

                // A second upload-only submission in flight must take a new slot
                // rather than resetting slot 0's command allocator in flight.
                b.set_words(|i| 0x5500_0000 + i as u32);
                let list2 = host.new_list().unwrap();
                b.shadow().refresh(&list2, b.address(), 1024);
                list2.close();
                host.execute(&[&list2]);
                assert!(
                    lock(work().expect("card work")).slots.len() >= 2,
                    "second in-flight upload must not reuse slot 0"
                );

                gate.open();
                host.drain();

                let mut w = lock(work().expect("card work"));
                assert!(w.free(0) && w.free(1));
                w.let_go();
                assert!(w.slots[0].keep.is_empty() && w.slots[1].keep.is_empty());
            },
        );
    }

    /// Overlapping `XTP_FRAMES_IN_FLIGHT=1` submissions must not race on a
    /// carded buffer's shared `Card::after` piece or `Card::staging` upload.
    #[test]
    fn card_in_flight_disjoint_writes_in_same_piece_and_staging_uploads_do_not_race() {
        use crate::testgpu::{Kernel, Pass, TitleBuffer, pattern};
        let test = "shadow::tests::card_in_flight_disjoint_writes_in_same_piece_and_staging_uploads_do_not_race";
        alone_with(
            test,
            &[
                ("XTP_CARD_BUFFERS", "1"),
                ("XTP_CARD_BUFFERS_MIN_KB", "64"),
                ("XTP_CARD_BUFFERS_MB", "4"),
                ("XTP_FRAMES_IN_FLIGHT", "1"),
            ],
            || {
                let _serial = crate::host::submissions::serial();
                let Some(gpu) = crate::testgpu::device(test) else {
                    return;
                };
                let host = gpu.host();
                let kernel = Kernel::new(host);
                let buf = TitleBuffer::new(256 << 10);
                let shadow = buf.shadow();
                assert!(shadow.carded());
                let at = buf.address();

                // 1) Disjoint shader writes in the same 64 KiB piece (`at + 0x1_0000`):
                // sub 2 shares `Card::after` for that piece and must wait for sub 1.
                let (s1, s2) = (host.new_list().unwrap(), host.new_list().unwrap());
                kernel.dispatch(&s1, Pass::Fill, at, at + (1 << 16));
                s1.close();
                kernel.dispatch(&s2, Pass::Fill, at, at + (1 << 16) + 512);
                s2.close();

                struct SendList(HostList);
                // SAFETY: D3D12 command lists are free-threaded; test submits one at a time.
                unsafe impl Send for SendList {}

                let mut gate = crate::host::submissions::Gate::close(host);
                host.execute(&[&s1]);
                let (done, rx) = std::sync::mpsc::channel();
                let s2 = SendList(s2);
                std::thread::scope(|scope| {
                    scope.spawn(move || {
                        let s2 = s2;
                        host.execute(&[&s2.0]);
                        let _ = done.send(());
                    });
                    assert!(
                        rx.recv_timeout(std::time::Duration::from_millis(200))
                            .is_err(),
                        "disjoint write in the same 64 KiB card piece must wait for sub 1"
                    );
                    gate.open();
                    rx.recv().unwrap();
                });
                host.drain();
                let want: Vec<u32> = (0..64).map(pattern).collect();
                let words = buf.words();
                assert_eq!(&words[(1 << 14)..][..64], &want[..]);
                assert_eq!(&words[(1 << 14) + 128..][..64], &want[..]);

                // 2) `CopyBufferRegion` upload from `Card::staging` (> 256 bytes) in
                // flight while the next submission refreshes dirty title bytes in the
                // same staging range: sub 2 must settle sub 1 before overwriting staging.
                buf.set_words(|i| if i < 1024 { 0x1111_0000 + i as u32 } else { 0 });
                let (u1, u2) = (host.new_list().unwrap(), host.new_list().unwrap());
                shadow.refresh(&u1, at, 4096);
                kernel.dispatch(&u1, Pass::Copy, at, at + (2 << 16));
                u1.close();
                shadow.refresh(&u2, at, 4096);
                kernel.dispatch(&u2, Pass::Copy, at, at + (3 << 16));
                u2.close();

                let mut gate = crate::host::submissions::Gate::close(host);
                host.execute(&[&u1]);
                buf.set_words(|i| if i < 1024 { 0x2222_0000 + i as u32 } else { 0 });
                let (done, rx) = std::sync::mpsc::channel();
                let u2 = SendList(u2);
                std::thread::scope(|scope| {
                    scope.spawn(move || {
                        let u2 = u2;
                        host.execute(&[&u2.0]);
                        let _ = done.send(());
                    });
                    assert!(
                        rx.recv_timeout(std::time::Duration::from_millis(200))
                            .is_err(),
                        "dirty staging refresh must wait for in-flight CopyBufferRegion"
                    );
                    gate.open();
                    rx.recv().unwrap();
                });
                host.drain();
                let words = buf.words();
                let expected1: Vec<u32> = (0..64).map(|i| 0x1111_0000 + i).collect();
                let expected2: Vec<u32> = (0..64).map(|i| 0x2222_0000 + i).collect();
                assert_eq!(&words[(2 << 14)..][..64], &expected1[..]);
                assert_eq!(&words[(3 << 14)..][..64], &expected2[..]);
            },
        );
    }

    /// A title list that promotes a carded `Shadow::buffer` to a read-only
    /// state (such as `VERTEX_AND_CONSTANT_BUFFER`) while also declaring shader
    /// writes must decay back to `COMMON` before `cards_last` binds it as UAV.
    #[test]
    fn card_last_survives_title_list_promoting_shadow_to_read_state() {
        let test = "shadow::tests::card_last_survives_title_list_promoting_shadow_to_read_state";
        alone_with(
            test,
            &[
                ("XTP_CARD_BUFFERS", "1"),
                ("XTP_CARD_BUFFERS_MIN_KB", "64"),
                ("XTP_CARD_BUFFERS_MB", "4"),
                ("XTP_FRAMES_IN_FLIGHT", "1"),
            ],
            || {
                let Some(gpu) = crate::testgpu::device(test) else {
                    return;
                };
                let host = gpu.host();
                let buf = crate::testgpu::TitleBuffer::new(128 << 10);
                let shadow = buf.shadow();
                assert!(shadow.carded());
                let list = host.new_list().unwrap();
                shadow.refresh(&list, buf.address(), 4096);
                shadow.gpu_writes(&list, buf.address() + (1 << 16), 256);
                let vb = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(buf.address()),
                    SizeInBytes: 256,
                    StrideInBytes: 16,
                };
                // SAFETY: `list` is open and `shadow.buffer` is live for the submission.
                unsafe { list.list.IASetVertexBuffers(0, Some(&[vb])) };
                list.close();
                host.execute(&[&list]);
                host.drain();
            },
        );
    }

    /// A carded buffer promoted to `VERTEX_AND_CONSTANT_BUFFER` by a draw's
    /// vertex-buffer bind keeps surviving `shadow::write` and `shadow::copy` in
    /// the same list without `ResourceBarrier` `Before` state mismatches.
    #[test]
    fn card_copy_and_write_after_vb_bind_survive_barrier_validation() {
        let test = "shadow::tests::card_copy_and_write_after_vb_bind_survive_barrier_validation";
        alone_with(
            test,
            &[
                ("XTP_CARD_BUFFERS", "1"),
                ("XTP_CARD_BUFFERS_MIN_KB", "64"),
                ("XTP_CARD_BUFFERS_MB", "4"),
                ("XTP_FRAMES_IN_FLIGHT", "1"),
            ],
            || {
                let Some(gpu) = crate::testgpu::device(test) else {
                    return;
                };
                let host = gpu.host();
                let _watched = crate::testgpu::watch(host);
                let buf = crate::testgpu::TitleBuffer::new(128 << 10);
                let shadow = buf.shadow();
                assert!(shadow.carded());
                let list = host.new_list().unwrap();
                shadow.refresh(&list, buf.address(), 4096);
                let vb = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(buf.address()),
                    SizeInBytes: 256,
                    StrideInBytes: 16,
                };
                // SAFETY: `list` is open and `shadow.buffer` is live for the submission.
                unsafe { list.list.IASetVertexBuffers(0, Some(&[vb])) };
                list.note_buffer_read(
                    &shadow.buffer,
                    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32,
                );
                shadow.gpu_writes(&list, buf.address() + (1 << 16), 256);
                assert!(copy(&list, buf.address(), buf.address() + 4096, 256));
                list.close();
                host.execute(&[&list]);
                host.drain();
            },
        );
    }

    /// Mixing carded buffers at the `XTP_CARD_BUFFERS_MB` cap with fallback
    /// system-memory buffers, unregistering a carded buffer while in flight,
    /// and copying between them under `XTP_FRAMES_IN_FLIGHT=1` succeeds cleanly.
    #[test]
    fn card_budget_pressure_with_mixed_carded_and_system_shadows_in_flight() {
        use crate::testgpu::{Kernel, Pass, TitleBuffer, pattern};
        let test =
            "shadow::tests::card_budget_pressure_with_mixed_carded_and_system_shadows_in_flight";
        alone_with(
            test,
            &[
                ("XTP_CARD_BUFFERS", "1"),
                ("XTP_CARD_BUFFERS_MIN_KB", "64"),
                ("XTP_CARD_BUFFERS_MB", "1"),
                ("XTP_FRAMES_IN_FLIGHT", "1"),
            ],
            || {
                let _serial = crate::host::submissions::serial();
                let Some(gpu) = crate::testgpu::device(test) else {
                    return;
                };
                let host = gpu.host();
                let kernel = Kernel::new(host);

                let c1 = TitleBuffer::new(512 << 10);
                let c2 = TitleBuffer::new(512 << 10);
                assert!(c1.shadow().carded() && c2.shadow().carded());
                // Upload both buffers' initial card images before overlapping `l1` and `l2`.
                let init = host.new_list().unwrap();
                c1.shadow().refresh(&init, c1.address(), 4096);
                c2.shadow().refresh(&init, c2.address(), 4096);
                init.close();
                host.execute(&[&init]);
                host.drain();
                // Past the 1 MiB card budget: falls back to system memory.
                let sys = TitleBuffer::new(512 << 10);
                assert!(!sys.shadow().carded());

                let l1 = host.new_list().unwrap();
                kernel.dispatch(&l1, Pass::Fill, c1.address(), c1.address() + (1 << 16));
                assert!(copy(
                    &l1,
                    sys.address() + (1 << 16),
                    c1.address() + (1 << 16),
                    256
                ));
                l1.close();

                let l2 = host.new_list().unwrap();
                kernel.dispatch(&l2, Pass::Fill, c2.address(), c2.address() + (1 << 16));
                l2.close();

                let mut gate = crate::host::submissions::Gate::close(host);
                host.execute(&[&l1]);
                host.execute(&[&l2]);
                // Unregister and drop `c2` while its submission is still in flight;
                // budget check (`let_go()`) must keep `c2`'s card resources alive until drain.
                drop(c2);
                let sys2 = TitleBuffer::new(512 << 10);
                assert!(!sys2.shadow().carded());

                gate.open();
                host.drain();

                let want: Vec<u32> = (0..64).map(pattern).collect();
                assert_eq!(&c1.words()[(1 << 14)..][..64], &want[..]);
                assert_eq!(&sys.words()[(1 << 14)..][..64], &want[..]);
                drop((c1, sys, sys2, init, l1, l2));
                // Once all carded shadows and in-flight slots release them, budget is free again.
                let c3 = TitleBuffer::new(512 << 10);
                assert!(c3.shadow().carded());
            },
        );
    }

    /// The ranges a plan of the card's passes takes are each byte once:
    /// those that overlap or touch are joined, as the host joins the ranges
    /// it copies back.
    #[test]
    fn a_cards_plan_takes_each_byte_once() {
        let ranges = vec![(10, 20), (0, 5), (5, 8), (15, 30), (40, 41), (30, 30)];
        assert_eq!(joined(ranges), [(0, 8), (10, 30), (40, 41)]);
        assert!(joined(Vec::new()).is_empty());
    }

    /// A submission's snapshot takes the bytes of each range it declares
    /// once, when first declared, and not the gaps between ranges. A range
    /// over what it took already takes only the rest: each byte is copied
    /// once (before, a range overlapping a piece merged both into a new
    /// buffer, copying the piece again).
    #[test]
    fn a_snapshot_keeps_what_it_took_first_and_skips_the_gaps() {
        let mut host = vec![1u8; 64];
        let mut before = Before {
            submission: 1,
            mirror: Mirror::new(64),
            taken: Vec::new(),
            partial: Vec::new(),
        };
        let cover = |before: &mut Before, host: &[u8], from: usize, to: usize| {
            before.cover(from, to, |a, b| &host[a..b])
        };
        assert_eq!(cover(&mut before, &host, 8, 16), 8);
        assert_eq!(cover(&mut before, &host, 32, 40), 8);
        host.fill(2);
        // Overlapping the first and touching the second: merged; what was
        // taken stays 1, the gap between them is taken now.
        assert_eq!(cover(&mut before, &host, 12, 32), 16, "the gap only");
        host.fill(3);
        assert_eq!(cover(&mut before, &host, 48, 50), 2);
        assert_eq!(cover(&mut before, &host, 10, 14), 0, "taken already");
        assert_eq!(cover(&mut before, &host, 8, 40), 0, "taken already");
        assert_eq!(before.taken, [(8, 40), (48, 50)]);
        let mut want = vec![1u8; 8];
        want.extend([2u8; 16]);
        want.extend([1u8; 8]);
        assert_eq!(before.bytes(8, 40).as_deref(), Some(&want[..]));
        assert_eq!(before.bytes(14, 18).as_deref(), Some(&[1, 1, 2, 2][..]));
        assert_eq!(before.bytes(40, 41), None, "past what it took");
        assert_eq!(before.bytes(47, 49), None);
        assert_eq!(before.bytes(48, 50).as_deref(), Some(&[3, 3][..]));
        // A range over both and the gap between them: one range.
        assert_eq!(cover(&mut before, &host, 30, 60), 18);
        assert_eq!(before.taken, [(8, 60)]);
        assert_eq!(
            before.bytes(39, 49).as_deref(),
            Some(&[1, 3, 3, 3, 3, 3, 3, 3, 3, 3][..])
        );
    }

    /// A copy's snapshot mirror outlives its submission: the next
    /// submission's snapshot takes it again (its pages touched already, no
    /// fresh memory), and two submissions in flight each have their own.
    #[test]
    fn snapshot_mirrors_are_kept_for_the_next_submissions() {
        let test = "shadow::tests::snapshot_mirrors_are_kept_for_the_next_submissions";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 * PAGE);
        let shadow = find(window as u64, (2 * PAGE) as u64).expect("a host copy");
        shadow.update(window, 2 * PAGE);
        let counts = |s: &Shadow| {
            let snapshots = s.before.read().unwrap();
            (snapshots.live.len(), snapshots.spare.len())
        };
        let (a, b) = (submission(), submission());
        shadow.writing(a, window, PAGE);
        shadow.writing(b, window + PAGE, PAGE);
        assert_eq!(counts(&shadow), (2, 0), "one mirror each");
        let held = shadow.before.read().unwrap().live[0].mirror.bytes.as_ptr();
        shadow.set_host(window + 0x10, 4, 0x61);
        assert_eq!(shadow.copy_back(a, window, PAGE), 4);
        assert_eq!(counts(&shadow), (1, 1), "a's mirror kept");
        let next = submission();
        shadow.writing(next, window, PAGE);
        assert_eq!(counts(&shadow), (2, 0));
        let snapshots = shadow.before.read().unwrap();
        let taken = snapshots
            .live
            .iter()
            .find(|s| s.submission == next)
            .unwrap();
        assert_eq!(taken.mirror.bytes.as_ptr(), held, "the same memory");
        assert_eq!(&taken.mirror.bytes[0x10..0x14], &[0x61; 4], "today's bytes");
        drop(snapshots);
        assert_eq!(shadow.copy_back(b, window + PAGE, PAGE), 0);
        assert_eq!(shadow.copy_back(next, window, PAGE), 0);
        assert_eq!(counts(&shadow), (0, 2));
    }

    /// A refresh leaves alone what a GPU buffer copy in flight writes into
    /// the host copy, even where the title wrote since: the copy's bytes go
    /// to title memory when its submission finishes, and only then may a
    /// refresh take them back.
    #[test]
    fn a_refresh_leaves_what_a_gpu_copy_in_flight_writes() {
        let test = "shadow::tests::a_refresh_leaves_what_a_gpu_copy_in_flight_writes";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(PAGE);
        let shadow = find(window as u64, PAGE as u64).expect("a host copy");
        shadow.update(window, PAGE);
        let (dst, len) = (window + 0x100, 0x100);
        let copy = submission();
        shadow.copying(copy, dst, len);
        // The GPU copy ran; the title writes the page, the destination too.
        shadow.set_host(dst, len, 0xcc);
        set_title(window, PAGE, 0x22);
        shadow.update(window, PAGE);
        assert!(shadow.host_bytes(dst, len).iter().all(|&b| b == 0xcc));
        assert!(shadow.host_bytes(window, 0x100).iter().all(|&b| b == 0x22));
        assert!(
            shadow
                .host_bytes(dst + len, 0x100)
                .iter()
                .all(|&b| b == 0x22)
        );
        assert_eq!(shadow.write_back(copy, window, PAGE), PAGE);
        assert!(title(dst, len).iter().all(|&b| b == 0xcc));
        // Written back: refreshes take the range again.
        set_title(dst, len, 0x33);
        shadow.update(window, PAGE);
        assert!(shadow.host_bytes(dst, len).iter().all(|&b| b == 0x33));
    }

    /// The title writes a piece of title memory while it is copied back,
    /// between the copy-back's read and its write: its bytes stay (only
    /// the runs the GPU changed are written), and the page is not taken
    /// for current, so the next refresh brings the title's write.
    #[test]
    fn a_copy_back_keeps_title_writes_made_while_it_runs() {
        let test = "shadow::tests::a_copy_back_keeps_title_writes_made_while_it_runs";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 * PAGE);
        let shadow = find(window as u64, PAGE as u64).expect("a host copy");
        let page = window + PAGE;
        shadow.update(window, 2 * PAGE);
        assert!(!shadow.stale(page, page + PAGE));
        let gpu = submission();
        shadow.writing(gpu, page, PAGE);
        // The GPU writes 16 bytes; the title 16 others meanwhile.
        shadow.set_host(page, 16, 0xab);
        AFTER_READING.set(Some(Box::new(move |at| {
            if at == page {
                set_title(page + 0x100, 16, 0x5c);
            }
        })));
        let written = shadow.copy_back(gpu, page, PAGE);
        AFTER_READING.set(None);
        assert_eq!(written, 16, "only the GPU's bytes");
        assert!(title(page, 16).iter().all(|&b| b == 0xab));
        assert!(
            title(page + 0x100, 16).iter().all(|&b| b == 0x5c),
            "the title's write is kept"
        );
        assert!(
            shadow.stale(page, page + PAGE),
            "not current: the title wrote it"
        );
        shadow.update(page, PAGE);
        assert!(
            shadow
                .host_bytes(page + 0x100, 16)
                .iter()
                .all(|&b| b == 0x5c)
        );
        assert!(shadow.host_bytes(page, 16).iter().all(|&b| b == 0xab));
        // Without a title write meanwhile, the page is current after it.
        let gpu = submission();
        shadow.writing(gpu, page, PAGE);
        shadow.set_host(page + 0x200, 8, 0xcd);
        assert_eq!(shadow.copy_back(gpu, page, PAGE), 8);
        assert!(title(page + 0x200, 8).iter().all(|&b| b == 0xcd));
        assert!(
            !shadow.stale(page, page + PAGE),
            "current after our own write"
        );
    }

    /// W1: a range is copied once, then not again by the submissions after
    /// it (the rest of the frame) until the title writes it: neither its
    /// whole pages nor the pages it takes only part of (before W1 those
    /// were copied at every refresh). A write brings back the page written,
    /// and only it; a part of a page next to what the copy holds of it is
    /// copied, then held with it.
    #[test]
    fn a_range_is_copied_once_until_the_title_writes_it() {
        let test = "shadow::tests::a_range_is_copied_once_until_the_title_writes_it";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(3 * PAGE);
        let shadow = find(window as u64, (3 * PAGE) as u64).expect("a host copy");
        // From inside the first page to inside the third, as views are.
        let (from, len) = (window + 0x100, 2 * PAGE);
        set_title(window, 3 * PAGE, 0x11);
        assert_eq!(shadow.update(from, len), len, "copied first");
        assert_eq!(shadow.host_bytes(from, len), title(from, len));
        for submission in 0..3 {
            assert_eq!(
                shadow.update(from, len),
                0,
                "submission {submission} after it"
            );
        }
        assert_eq!(shadow.update(from + 0x200, 0x100), 0, "a part of it");
        assert!(!shadow.stale(from, from + len));
        // The title writes the third page: its part in the range is copied
        // again, the rest is not.
        set_title(window + 2 * PAGE + 0x10, 4, 0x22);
        assert!(shadow.stale(from, from + len));
        assert!(
            !shadow.stale(from, window + 2 * PAGE),
            "the pages not written"
        );
        assert_eq!(shadow.update(from, len), 0x100);
        assert_eq!(
            shadow.host_bytes(window + 2 * PAGE, 0x100),
            title(window + 2 * PAGE, 0x100)
        );
        assert_eq!(shadow.update(from, len), 0);
        // The rest of the first page, which touches what it holds.
        assert_eq!(shadow.update(window, 0x100), 0x100);
        assert_eq!(shadow.update(window, PAGE), 0, "the first page whole");
        assert_eq!(shadow.host_bytes(window, PAGE), title(window, PAGE));
        // Disjoint views in the same page both stay current.
        assert_eq!(shadow.update(window + 2 * PAGE + 0x400, 0x100), 0x100);
        assert_eq!(shadow.update(window + 2 * PAGE + 0x400, 0x100), 0);
        assert_eq!(shadow.update(window + 2 * PAGE, 0x100), 0);
        // Only the two ends of an enclosing request are missing.
        assert_eq!(shadow.update(window + 2 * PAGE + 0x200, 0x100), 0x100);
        assert_eq!(shadow.update(window + 2 * PAGE + 0x180, 0x200), 0x100);
        assert_eq!(shadow.update(window + 2 * PAGE + 0x180, 0x200), 0);
        set_title(window + 2 * PAGE + 0x210, 1, 0x44);
        assert_eq!(shadow.update(window + 2 * PAGE + 0x180, 0x200), 0x200);
        assert_eq!(shadow.host_bytes(window + 2 * PAGE + 0x210, 1), [0x44]);
    }

    /// A refresh around what shaders in flight write: one asking for the
    /// whole range (W1; before, one per gap around it), the pages written
    /// since copied but where the GPU work writes, which keeps the GPU's
    /// bytes; the copy-back puts them in title memory.
    #[test]
    fn a_refresh_leaves_what_shaders_in_flight_write() {
        let test = "shadow::tests::a_refresh_leaves_what_shaders_in_flight_write";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(3 * PAGE);
        let shadow = find(window as u64, (3 * PAGE) as u64).expect("a host copy");
        shadow.update(window, 3 * PAGE);
        let gpu = submission();
        shadow.writing(gpu, window + PAGE, PAGE);
        shadow.set_host(window + PAGE, PAGE, 0xc1);
        // The title writes the pages around it (where both write, the title's
        // bytes stay: `where_the_gpu_and_the_title_both_wrote_the_titles_stay`).
        set_title(window, PAGE, 0x33);
        set_title(window + 2 * PAGE, PAGE, 0x33);
        ASKED.set(0);
        assert_eq!(shadow.update(window, 3 * PAGE), 2 * PAGE);
        assert_eq!(
            ASKED.get(),
            if once() { 1 } else { 2 },
            "write-watch askings"
        );
        assert!(shadow.host_bytes(window, PAGE).iter().all(|&b| b == 0x33));
        assert!(
            shadow
                .host_bytes(window + PAGE, PAGE)
                .iter()
                .all(|&b| b == 0xc1)
        );
        assert!(
            shadow
                .host_bytes(window + 2 * PAGE, PAGE)
                .iter()
                .all(|&b| b == 0x33)
        );
        assert_eq!(shadow.copy_back(gpu, window + PAGE, PAGE), PAGE);
        assert!(title(window + PAGE, PAGE).iter().all(|&b| b == 0xc1));
        assert!(!shadow.stale(window, window + 3 * PAGE), "all current");
        assert_eq!(shadow.update(window, 3 * PAGE), 0);
    }

    /// Plain copies of title memory read what the kernel's copy read, with
    /// zeros where a page is decommitted or not readable, from any offset;
    /// a copy stops at the first byte it cannot read.
    ///
    /// It counts on what reads learned of its pages ([`learned`]): a guard
    /// test's report of all title memory changed, made meanwhile, has the
    /// copy note nothing, and the pages noted [`known`] before stay read.
    #[test]
    fn plain_copies_read_as_the_kernel_did() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
        };
        let _learned = learned();
        let len = 4 * PAGE;
        // SAFETY: a fresh reservation of our own, never freed.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        for i in 0..len {
            // SAFETY: the test's memory.
            unsafe { ((base + i) as *mut u8).write((i * 7 + 3) as u8) };
        }
        // Read whole before (plain loads read it), then the second page
        // decommitted, the first 4 KiB of the third not readable.
        known(base, len);
        unmap(base + PAGE, PAGE);
        let mut old = 0;
        // SAFETY: the test's memory.
        let protected =
            unsafe { VirtualProtect((base + 2 * PAGE) as *const _, 4096, PAGE_NOACCESS, &mut old) };
        assert_ne!(protected, 0);
        let (src, n) = (base + 0x40, len - 0x80);
        let (mut plain, mut kernel) = (vec![0xeeu8; n], vec![0xeeu8; n]);
        let zeros = read_title(plain.as_mut_ptr(), src, n);
        crate::host::copy_mapped(kernel.as_mut_ptr(), src as *const u8, n, false);
        assert!(plain == kernel, "as the kernel's copy");
        assert_eq!(zeros, PAGE + 4096);
        // The pages a plain copy could not read go to the kernel's copy
        // next, and read the same.
        assert_eq!(PAGES.readable(base + PAGE, PAGE + 4096), 0);
        let mut upload = vec![0xee; n];
        // SAFETY: le vecteur couvre toute la destination, hors de la réservation.
        unsafe { fill_upload(upload.as_mut_ptr(), src, n) };
        assert!(
            upload == kernel,
            "le remplissage doit reprendre après les pages illisibles"
        );
        assert_eq!(&plain[..0x40], &title(src, 0x40)[..]);
        let mut buffer = vec![0u8; 2 * PAGE];
        // SAFETY: our buffer; title memory a fault leaves alone.
        let left = unsafe { try_copy(buffer.as_mut_ptr(), (base + 0x10) as *const u8, 2 * PAGE) };
        assert_eq!(left, PAGE + 0x10, "stopped at the decommitted page");
        assert!(!read_whole(base + PAGE - 0x10, &mut buffer[..0x20]));
        assert!(read_whole(base + 3 * PAGE, &mut buffer[..PAGE]));
        // Writes leave alone the pages they cannot write, and write what is
        // mapped past them.
        let ours = vec![0x5au8; 3 * PAGE];
        write_title(base + 0x20, ours.as_ptr(), 3 * PAGE);
        assert!(title(base + 0x20, PAGE - 0x20).iter().all(|&b| b == 0x5a));
        assert!(
            title(base + 2 * PAGE + 4096, PAGE - 4096)
                .iter()
                .all(|&b| b == 0x5a)
        );
    }

    /// `pages` pages de 4 Kio à nous, l’octet `i` valant [`pattern`]`(i)`.
    fn kernel_pages(pages: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        // SAFETY: une réservation neuve, à nous.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * KERNEL_PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0);
        for i in 0..pages * KERNEL_PAGE {
            // SAFETY: la mémoire du test.
            unsafe { ((at + i) as *mut u8).write(pattern(i)) };
        }
        // New memory, not read yet, no guard met there yet (its address may
        // have been another test's).
        PAGES.forget(at, pages * KERNEL_PAGE);
        MET.lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|page| !(at..at + pages * KERNEL_PAGE).contains(page));
        at
    }

    /// L’octet `i` des pages de [`kernel_pages`].
    fn pattern(i: usize) -> u8 {
        (i * 31 + i / 256 + 1) as u8
    }

    /// Libère des pages de [`kernel_pages`].
    fn free_pages(at: usize, pages: usize) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // What reads learned of them goes too: the address may be another
        // test's memory next.
        PAGES.forget(at, pages * KERNEL_PAGE);
        // SAFETY: une réservation du test, que plus rien n’utilise.
        assert_ne!(unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) }, 0);
    }

    /// La protection de la page de 4 Kio de `at`, `PAGE_GUARD` compris.
    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        assert_ne!(n, 0);
        info.Protect
    }

    /// Donne `protection` à la page de 4 Kio de `at`.
    fn set_protection(at: usize, protection: u32) {
        use windows_sys::Win32::System::Memory::VirtualProtect;
        let mut old = 0;
        // SAFETY: une page du test.
        let done = unsafe { VirtualProtect(at as *const _, KERNEL_PAGE, protection, &mut old) };
        assert_ne!(done, 0);
    }

    /// Si les remplissages de ce processus lisent directement (sinon, par la
    /// copie du noyau).
    fn plain_fills() -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        plain()
    }

    /// Une page de garde du titre qu’un remplissage atteint reste gardée,
    /// avec son autre protection, et le remplissage en reçoit ce que la
    /// copie du noyau en donne (des zéros pour la page, dont le noyau laisse
    /// la garde), où que la plage tombe sur elle. De même pour un
    /// rafraîchissement et pour les lectures d’une copie en retour. Ported
    /// from VIctory#1010 (79c9b93) by TG0000 (`guard_pages_stay_guarded`).
    #[test]
    fn fills_leave_guard_pages_guarded() {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        const P: usize = KERNEL_PAGE;
        for other in [PAGE_READWRITE, PAGE_READONLY, PAGE_EXECUTE_READ] {
            for (start, len) in [
                (P, 1),
                (P + 2000, 1),
                (P + 2000, 100),
                (2 * P - 1, 1),
                (P - 1, 2),
                (P - 7, 16),
                (P - 500, 1000),
                (2 * P - 8, 64),
                (0, 3 * P),
            ] {
                let case = format!("protection {other:#x}, octets {start}+{len}");
                let at = kernel_pages(3);
                let guarded = other | PAGE_GUARD;
                set_protection(at + P, guarded);
                let src = at + start;
                let mut kernel = vec![0xeeu8; len];
                crate::host::copy_mapped(kernel.as_mut_ptr(), src as *const u8, len, false);
                assert_eq!(protection(at + P), guarded, "le noyau: {case}");
                let mut filled = vec![0xeeu8; len];
                TITLE_READS.set(0);
                // SAFETY: le vecteur couvre la destination.
                unsafe { fill_upload(filled.as_mut_ptr(), src, len) };
                assert_eq!(TITLE_READS.get(), usize::from(plain_fills()), "{case}");
                assert_eq!(protection(at + P), guarded, "le remplissage: {case}");
                assert!(filled == kernel, "comme la copie du noyau: {case}");
                for (i, &b) in filled.iter().enumerate() {
                    let i = start + i;
                    let want = if (P..2 * P).contains(&i) {
                        0
                    } else {
                        pattern(i)
                    };
                    assert_eq!(b, want, "octet {i}: {case}");
                }
                let mut read = vec![0xeeu8; len];
                let guarded_bytes = (start + len).min(2 * P).saturating_sub(start.max(P));
                assert_eq!(read_title(read.as_mut_ptr(), src, len), guarded_bytes);
                assert!(read == kernel, "un rafraîchissement: {case}");
                assert!(!read_whole(src, &mut read));
                let _ = read_pieces(src, &mut read);
                assert_eq!(protection(at + P), guarded, "une copie en retour: {case}");
                // No read took the guard off, not even for a moment.
                assert_eq!(met_on(at + P), 0, "{case}");
                free_pages(at, 3);
            }
        }
    }

    /// Une écriture dans la mémoire du titre fait d’une page de garde ce
    /// qu’en fait la copie du noyau (`WriteProcessMemory`) : elle écrit la
    /// page et en retire la garde (vu sur la ferme et sur le PC). Seule une
    /// lecture la remet ([`guard_again`]).
    #[test]
    fn writes_treat_guard_pages_as_the_kernel_does() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE};
        const P: usize = KERNEL_PAGE;
        for (start, len) in [(P, 1), (P - 7, 16), (2 * P - 8, 64), (0, 3 * P)] {
            let ours = vec![0x5au8; len];
            let [direct, kernel] = [(); 2].map(|_| kernel_pages(3));
            for at in [direct, kernel] {
                set_protection(at + P, PAGE_READWRITE | PAGE_GUARD);
            }
            write_title(direct + start, ours.as_ptr(), len);
            crate::host::write_mapped((kernel + start) as *mut u8, ours.as_ptr(), len);
            let guards = [direct, kernel].map(|at| protection(at + P));
            for at in [direct, kernel] {
                set_protection(at + P, PAGE_READWRITE);
            }
            let written = |at: usize| title(at, 3 * P).iter().filter(|&&b| b == 0x5a).count();
            assert_eq!(
                (guards[0], written(direct)),
                (guards[1], written(kernel)),
                "(protection, octets écrits) directs, puis du noyau: {start}+{len}"
            );
            assert!(title(direct, 3 * P) == title(kernel, 3 * P));
            free_pages(direct, 3);
            free_pages(kernel, 3);
        }
    }

    /// Two threads fill from the same guard page, guarded when reads first
    /// meet it: every fill gives zeros, as a fill alone does (the kernel's
    /// copy reads the page and leaves the guard), and the page is guarded
    /// when they are done. Before, one could read the page's bytes between
    /// the other's fault and the guard's return. Ported from VIctory#1010
    /// (79c9b93) by TG0000.
    #[test]
    fn two_fills_of_a_guard_page() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE};
        let at = kernel_pages(1);
        set_protection(at, PAGE_READWRITE | PAGE_GUARD);
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    let mut to = [0xeeu8; 256];
                    for _ in 0..2000 {
                        // SAFETY: `to` has the room.
                        unsafe { fill_upload(to.as_mut_ptr(), at + 64, to.len()) };
                        assert_eq!(to, [0; 256], "zeros, as a fill alone gives");
                        to.fill(0xee);
                    }
                });
            }
        });
        assert_eq!(protection(at), PAGE_READWRITE | PAGE_GUARD);
        assert_eq!(met_on(at), 0, "no fill took the guard off");
        free_pages(at, 1);
    }

    /// The title's `VirtualProtect` of the 4 KiB page of `at`, through XTP's
    /// hook ([`crate::watch::title_virtual_protect`]): the protection the
    /// page had.
    fn title_protect(at: usize, protection: u32) -> u32 {
        let mut old = 0;
        // SAFETY: a page of the test's; the arguments of `VirtualProtect`.
        let done = unsafe {
            crate::watch::title_virtual_protect(at as *const _, KERNEL_PAGE, protection, &mut old)
        };
        assert_ne!(done, 0);
        old
    }

    /// The title uses a guard page while fills read it: it arms the guard
    /// (its `VirtualProtect`), and its next access is its alarm. Its handler
    /// comes ahead of XTP's, knows the page by address alone, and counts the
    /// faults of the title's thread (its alarms) apart from the others'
    /// (fills that met the guard). Every access of the title's raises its
    /// alarm, no fill meets the guard, and the page ends guarded as the
    /// title left it: whether reads had read the page whole before the
    /// title first guarded it (the Codex review of 84a92e6: a fill then met
    /// the guard, and a title access before its return raised nothing) or
    /// not. Ported from VIctory#1010 (79c9b93) by TG0000
    /// (`a_guard_page_the_title_touches_meanwhile`, where the Codex review of
    /// c4893c8 counted 672 alarms lost of 60,390).
    #[test]
    fn fills_lose_no_alarm_of_a_guard_page_the_title_uses() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::Relaxed};
        use windows_sys::Win32::Foundation::STATUS_GUARD_PAGE_VIOLATION;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
            EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE};
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        static PAGE_AT: AtomicUsize = AtomicUsize::new(0);
        static TITLE_THREAD: AtomicU32 = AtomicU32::new(0);
        /// Guard faults in the page: the title's thread's (its alarms), and
        /// the other threads' (fills that met the guard).
        static ALARMS: AtomicUsize = AtomicUsize::new(0);
        static FILLS_MET: AtomicUsize = AtomicUsize::new(0);
        /// The title's handler: a guard fault in its page is its alarm,
        /// whatever instruction made it; the test tells the threads apart.
        unsafe extern "system" fn title(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the system passes the exception being dispatched.
            let r = unsafe { &*(*info).ExceptionRecord };
            if r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION
                && r.NumberParameters >= 2
                && r.ExceptionInformation[1] & !(KERNEL_PAGE - 1) == PAGE_AT.load(Relaxed)
            {
                // SAFETY: a plain call.
                if unsafe { GetCurrentThreadId() } == TITLE_THREAD.load(Relaxed) {
                    ALARMS.fetch_add(1, Relaxed);
                } else {
                    FILLS_MET.fetch_add(1, Relaxed);
                }
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        let _learned = learned();
        let guarded = PAGE_READWRITE | PAGE_GUARD;
        for read_before in [true, false] {
            let at = kernel_pages(1);
            ALARMS.store(0, Relaxed);
            FILLS_MET.store(0, Relaxed);
            PAGE_AT.store(at, Relaxed);
            // SAFETY: a plain call.
            TITLE_THREAD.store(unsafe { GetCurrentThreadId() }, Relaxed);
            let fill = || {
                let mut to = [0xeeu8; 64];
                // SAFETY: `to` has the room.
                unsafe { fill_upload(to.as_mut_ptr(), at + 64, to.len()) };
                to
            };
            if read_before {
                let mut read = vec![0xeeu8; KERNEL_PAGE];
                assert_eq!(read_title(read.as_mut_ptr(), at, KERNEL_PAGE), 0);
                assert_eq!(
                    PAGES.readable(at, KERNEL_PAGE),
                    KERNEL_PAGE,
                    "plain loads next"
                );
            }
            // XTP's handler first, so that the title's comes ahead of it.
            install();
            // SAFETY: removed below; it takes only the faults of its page.
            let handler = unsafe { AddVectoredExceptionHandler(1, Some(title)) };
            assert_eq!(title_protect(at, guarded), PAGE_READWRITE);
            let first = fill();
            let stop = AtomicBool::new(false);
            let (mut touches, mut fills) = (0, 0);
            std::thread::scope(|s| {
                let filling: Vec<_> = (0..2)
                    .map(|_| {
                        s.spawn(|| {
                            let mut n = 0;
                            while !stop.load(Relaxed) {
                                std::hint::black_box(fill());
                                n += 1;
                                for _ in 0..2000 {
                                    std::hint::spin_loop();
                                }
                            }
                            n
                        })
                    })
                    .collect();
                let until = std::time::Instant::now() + std::time::Duration::from_millis(300);
                while std::time::Instant::now() < until {
                    // SAFETY: a committed page; its guard goes to the title's handler.
                    std::hint::black_box(unsafe { (at as *const u8).read_volatile() });
                    touches += 1;
                    title_protect(at, guarded);
                }
                stop.store(true, Relaxed);
                fills = filling
                    .into_iter()
                    .map(|f| f.join().unwrap())
                    .sum::<usize>();
            });
            // SAFETY: the handler added above.
            unsafe { RemoveVectoredExceptionHandler(handler) };
            let (alarms, met) = (ALARMS.load(Relaxed), FILLS_MET.load(Relaxed));
            println!(
                "read before: {read_before}; {alarms} alarms of the title's {touches} accesses, \
                 {met} fills met the guard, {fills} fills meanwhile"
            );
            assert_eq!(first, [0; 64], "zeros, as the kernel's copy gives");
            assert!(fills > 0 && touches > 0);
            assert_eq!(met, 0, "no fill met the guard");
            assert_eq!(alarms, touches, "no alarm lost, none too many");
            assert_eq!(met_on(at), 0, "nor did XTP's handler see one");
            assert_eq!(protection(at), guarded);
            free_pages(at, 1);
        }
    }

    /// A guard the title puts on a page reads have read whole (its
    /// `VirtualProtect`) is never met by a plain read, whatever protection
    /// it is on (read-write, read-only, executable): the page goes to the
    /// kernel's copy, which gives zeros for it and leaves the guard. The
    /// Codex review of 84a92e6 found it met once, and a title access before
    /// the guard's return raised nothing. Once the title takes the guard
    /// off, the kernel's copy reads the page whole again, then plain loads.
    #[test]
    fn a_guard_the_title_puts_on_a_page_read_before_is_never_met() {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        const P: usize = KERNEL_PAGE;
        let _learned = learned();
        for under in [PAGE_READWRITE, PAGE_READONLY, PAGE_EXECUTE_READ] {
            let at = kernel_pages(3);
            let mut read = vec![0xeeu8; 3 * P];
            assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), 0);
            assert!(read.iter().enumerate().all(|(i, &b)| b == pattern(i)));
            assert_eq!(PAGES.readable(at, 3 * P), 3 * P, "plain loads next");
            assert_eq!(title_protect(at + P, under | PAGE_GUARD), PAGE_READWRITE);
            assert_eq!(PAGES.readable(at, 3 * P), P, "unread: {under:#x}");
            for _ in 0..3 {
                read.fill(0xee);
                assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), P);
                for (i, &b) in read.iter().enumerate() {
                    let want = if (P..2 * P).contains(&i) {
                        0
                    } else {
                        pattern(i)
                    };
                    assert_eq!(b, want, "byte {i}, protection {under:#x}");
                }
                assert_eq!(protection(at + P), under | PAGE_GUARD, "{under:#x}");
            }
            assert_eq!(met_on(at + P), 0, "never met: {under:#x}");
            assert_eq!(title_protect(at + P, PAGE_READWRITE), under | PAGE_GUARD);
            read.fill(0xee);
            assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), 0);
            assert!(read.iter().enumerate().all(|(i, &b)| b == pattern(i)));
            assert_eq!(PAGES.readable(at, 3 * P), 3 * P, "plain loads again");
            free_pages(at, 3);
        }
    }

    /// A guard put on a page reads have read whole by a call around XTP's
    /// hooks (`VirtualProtectEx`, `NtProtectVirtualMemory`) is met once by
    /// a plain read ([`Pages`]'s shortcut). The guard goes back on the very
    /// protection it was on (read-write, read-only, executable), the read
    /// gives zeros for the page, as the kernel's copy does, and the
    /// kernel's copy reads it from then on. Only a title access between
    /// that fault and the guard's return raises nothing.
    #[test]
    fn a_guard_put_around_the_hooks_on_a_page_read_before_is_met_once() {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        const P: usize = KERNEL_PAGE;
        let _learned = learned();
        for under in [PAGE_READWRITE, PAGE_READONLY, PAGE_EXECUTE_READ] {
            let at = kernel_pages(3);
            let mut read = vec![0xeeu8; 3 * P];
            assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), 0);
            assert!(read.iter().enumerate().all(|(i, &b)| b == pattern(i)));
            assert_eq!(PAGES.readable(at, 3 * P), 3 * P, "plain loads next");
            set_protection(at + P, under | PAGE_GUARD);
            for _ in 0..3 {
                read.fill(0xee);
                assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), P);
                for (i, &b) in read.iter().enumerate() {
                    let want = if (P..2 * P).contains(&i) {
                        0
                    } else {
                        pattern(i)
                    };
                    assert_eq!(b, want, "byte {i}, protection {under:#x}");
                }
                assert_eq!(protection(at + P), under | PAGE_GUARD, "{under:#x}");
            }
            assert_eq!(met_on(at + P), 1, "met once: {under:#x}");
            assert_eq!(PAGES.readable(at + P, P), 0, "the kernel's copy reads it");
            free_pages(at, 3);
        }
    }

    /// The guard goes back only on the protection the fault left. A
    /// protection set around XTP's hooks between the guard's query and its
    /// call is the title's after it (read-only), and so is one set again
    /// before that call is undone (executable: before, the undo put the
    /// first over it), or the title's own guard.
    #[test]
    fn the_guard_put_back_leaves_the_titles_protection_changes() {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READ, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        let _learned = learned();
        let guarded = PAGE_READWRITE | PAGE_GUARD;
        for (first, then, left) in [
            (PAGE_READONLY, None, PAGE_READONLY),
            (PAGE_READONLY, Some(PAGE_EXECUTE_READ), PAGE_EXECUTE_READ),
            (guarded, None, guarded),
        ] {
            let at = kernel_pages(1);
            known(at, KERNEL_PAGE);
            set_protection(at, guarded);
            // The title's changes, made on the faulting thread between the
            // guard's steps (no assertion there: it runs in the handler).
            GUARD_AGAIN.set(Some(Box::new(move |step, page| {
                if page == at {
                    match (step, then) {
                        (1, _) => set_protection(page, first),
                        (2, Some(protection)) => set_protection(page, protection),
                        _ => {}
                    }
                }
            })));
            let mut read = [0xeeu8; 64];
            let zeros = read_title(read.as_mut_ptr(), at, 64);
            GUARD_AGAIN.set(None);
            let case = format!("{first:#x}, then {then:x?}");
            assert_eq!(met_on(at), 1, "{case}");
            assert_eq!(protection(at), left, "the title's: {case}");
            // The bytes the kernel's copy gives for the page as left.
            let guard = left & PAGE_GUARD != 0;
            assert_eq!(zeros, if guard { 64 } else { 0 }, "{case}");
            for (i, &b) in read.iter().enumerate() {
                assert_eq!(b, if guard { 0 } else { pattern(i) }, "byte {i}: {case}");
            }
            free_pages(at, 1);
        }
    }

    /// No guard goes back over a change of the page under way, nor on
    /// another allocation (the Codex review of 84a92e6). A plain read meets
    /// a guard put around XTP's hooks on a page it had read whole, and
    /// between [`guard_again`]'s query and its call the title changes the
    /// page: its `VirtualProtect`, whose hook waits for the read (the
    /// protection is the title's after it, put over what the fault left, no
    /// guard of ours); a free and a commit again at the same address, whose
    /// report is under way (the page stays as committed); another
    /// allocation there, around the hooks (the guard put on it is taken
    /// off).
    #[test]
    fn the_guard_goes_back_neither_over_a_change_nor_on_another_allocation() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_GUARD,
            PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        /// The title's other thread, its change waiting for the read.
        static TITLE: Mutex<Option<std::thread::JoinHandle<u32>>> = Mutex::new(None);
        let _learned = learned();
        for case in ["protect", "recommit", "reallocate"] {
            // The first page of the second 64 KiB of a reservation of two.
            // SAFETY: a fresh reservation of ours.
            let base =
                unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
                    as usize;
            assert_ne!(base, 0);
            let at = base + PAGE;
            // SAFETY: inside the reservation.
            let committed =
                unsafe { VirtualAlloc(at as *const _, KERNEL_PAGE, MEM_COMMIT, PAGE_READWRITE) };
            assert!(!committed.is_null());
            set_title(at, KERNEL_PAGE, 0x5c);
            PAGES.forget(base, 2 * PAGE);
            MET.lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|&page| page != at);
            known(at, KERNEL_PAGE);
            set_protection(at, PAGE_READWRITE | PAGE_GUARD);
            // On the faulting thread, after the guard's query (no assertion
            // there: it runs in the handler).
            GUARD_AGAIN.set(Some(Box::new(move |step, page| {
                if page != at || step != 1 {
                    return;
                }
                let title = match case {
                    "protect" => std::thread::spawn(move || title_protect(page, PAGE_EXECUTE_READ)),
                    "recommit" => {
                        // SAFETY: the test's page; nothing else uses it.
                        unsafe {
                            VirtualFree(page as *mut _, KERNEL_PAGE, MEM_DECOMMIT);
                            VirtualAlloc(page as *const _, KERNEL_PAGE, MEM_COMMIT, PAGE_READWRITE);
                        }
                        std::thread::spawn(move || {
                            crate::watch::title_memory_remapped(page, KERNEL_PAGE);
                            0
                        })
                    }
                    _ => {
                        // SAFETY: the test's reservation, released, then one
                        // of its own at the page.
                        unsafe {
                            VirtualFree(base as *mut _, 0, MEM_RELEASE);
                            VirtualAlloc(
                                page as *const _,
                                KERNEL_PAGE,
                                MEM_RESERVE | MEM_COMMIT,
                                PAGE_READWRITE,
                            );
                        }
                        return;
                    }
                };
                *lock(&TITLE) = Some(title);
                // Its change is under way, waiting for this read.
                while !changing_over(page, KERNEL_PAGE) {
                    std::thread::yield_now();
                }
            })));
            let mut read = [0xeeu8; 64];
            let zeros = read_title(read.as_mut_ptr(), at, 64);
            GUARD_AGAIN.set(None);
            let title = lock(&TITLE).take().map(|title| title.join().unwrap());
            assert_eq!(met_on(at), 1, "{case}");
            assert_eq!(zeros, 0, "{case}");
            let (left, byte) = match case {
                "protect" => (PAGE_EXECUTE_READ, 0x5c),
                _ => (PAGE_READWRITE, 0),
            };
            assert_eq!(protection(at), left, "no guard of ours: {case}");
            assert!(read.iter().all(|&b| b == byte), "{case}");
            if case == "protect" {
                assert_eq!(
                    title,
                    Some(PAGE_READWRITE),
                    "under the title's call, what the fault left"
                );
            }
            let first = if case == "reallocate" { at } else { base };
            // SAFETY: the test's reservation, which nothing uses now.
            assert_ne!(unsafe { VirtualFree(first as *mut _, 0, MEM_RELEASE) }, 0);
            PAGES.forget(base, 2 * PAGE);
        }
    }

    /// The Codex review of 84a92e6's interleaving, with a title handler
    /// ahead of XTP's that knows its guard page by address alone: reads have
    /// read the page whole, the title guards it (its `VirtualProtect`), a
    /// fill reads it. The fill takes the kernel's copy (zeros for the page),
    /// the title's handler sees no fault of it, and the guard stays for the
    /// title's own access, which raises its alarm. Before, the fill's plain
    /// load raised the title's alarm in its place, read the page's bytes and
    /// left the guard off.
    #[test]
    fn a_fill_after_the_title_guards_a_page_read_before_raises_none_of_its_alarms() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        use windows_sys::Win32::Foundation::STATUS_GUARD_PAGE_VIOLATION;
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
            EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
        };
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE};
        static PAGE_AT: AtomicUsize = AtomicUsize::new(0);
        static REPORTED: AtomicUsize = AtomicUsize::new(0);
        /// The title's handler: a guard fault in its page is its alarm,
        /// whatever instruction made it.
        unsafe extern "system" fn title(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: the system passes the exception being dispatched.
            let r = unsafe { &*(*info).ExceptionRecord };
            if r.ExceptionCode == STATUS_GUARD_PAGE_VIOLATION
                && r.NumberParameters >= 2
                && r.ExceptionInformation[1] & !(KERNEL_PAGE - 1) == PAGE_AT.load(Relaxed)
            {
                REPORTED.fetch_add(1, Relaxed);
                EXCEPTION_CONTINUE_EXECUTION
            } else {
                EXCEPTION_CONTINUE_SEARCH
            }
        }
        let _learned = learned();
        let at = kernel_pages(1);
        PAGE_AT.store(at, Relaxed);
        let mut read = [0xeeu8; 64];
        assert_eq!(read_title(read.as_mut_ptr(), at + 64, 64), 0);
        assert_eq!(
            PAGES.readable(at, KERNEL_PAGE),
            KERNEL_PAGE,
            "plain loads next"
        );
        // XTP's handler first, so that the title's comes ahead of it.
        install();
        // SAFETY: removed below; it takes only the faults of its page.
        let handler = unsafe { AddVectoredExceptionHandler(1, Some(title)) };
        assert_eq!(
            title_protect(at, PAGE_READWRITE | PAGE_GUARD),
            PAGE_READWRITE
        );
        read.fill(0xee);
        let zeros = read_title(read.as_mut_ptr(), at + 64, 64);
        let (reported, guarded) = (REPORTED.load(Relaxed), protection(at));
        // SAFETY: a committed page; its guard goes to the title's handler.
        std::hint::black_box(unsafe { (at as *const u8).read_volatile() });
        // SAFETY: the handler added above.
        unsafe { RemoveVectoredExceptionHandler(handler) };
        assert_eq!(reported, 0, "the title's handler saw no fault of the fill");
        assert_eq!((zeros, read), (64, [0; 64]), "the kernel's copy");
        assert_eq!(guarded, PAGE_READWRITE | PAGE_GUARD, "the guard stays");
        assert_eq!(
            REPORTED.load(Relaxed),
            1,
            "the title's access raised its alarm"
        );
        assert_eq!(met_on(at), 0, "XTP's handler saw no fault either");
        assert_eq!(protection(at), PAGE_READWRITE);
        free_pages(at, 1);
    }

    /// With a census (`XTP_COPYBACK_CENSUS=1`), plain loads still read only
    /// pages reads have read whole (or the census guarded), so a title's
    /// guard page is met no more than without it: one the title guarded
    /// before any read, or after one (its `VirtualProtect`), never; one
    /// guarded around XTP's hooks after a read, once, and the kernel's copy
    /// reads it from then on. Before (the Codex review of 84a92e6), a census
    /// let plain loads read every page, those a guard was met in too. In a
    /// process of its own: the census's mode is the process's.
    #[test]
    fn the_census_leaves_the_titles_guard_pages_to_the_kernels_copy() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE};
        const P: usize = KERNEL_PAGE;
        let test = "shadow::tests::the_census_leaves_the_titles_guard_pages_to_the_kernels_copy";
        alone(test, || {
            CENSUS.store(2, Ordering::SeqCst);
            assert_eq!(census::mode(), 1);
            let guarded = PAGE_READWRITE | PAGE_GUARD;
            for (case, met) in [
                ("before any read", 0),
                ("by the title after a read", 0),
                ("around the hooks after a read", 1),
            ] {
                let at = kernel_pages(3);
                let mut read = vec![0xeeu8; 3 * P];
                if case == "before any read" {
                    set_protection(at + P, guarded);
                } else {
                    assert_eq!(read_title(read.as_mut_ptr(), at, 3 * P), 0);
                    if case == "by the title after a read" {
                        title_protect(at + P, guarded);
                    } else {
                        set_protection(at + P, guarded);
                    }
                }
                for _ in 0..3 {
                    read.fill(0xee);
                    // SAFETY: the vector covers the destination.
                    unsafe { fill_upload(read.as_mut_ptr(), at, 3 * P) };
                    for (i, &b) in read.iter().enumerate() {
                        let want = if (P..2 * P).contains(&i) {
                            0
                        } else {
                            pattern(i)
                        };
                        assert_eq!(b, want, "byte {i}: {case}");
                    }
                    assert_eq!(protection(at + P), guarded, "{case}");
                }
                assert_eq!(met_on(at + P), met, "{case}");
                free_pages(at, 3);
            }
            CENSUS.store(0, Ordering::SeqCst);
        });
    }

    /// Un remplissage vide ne lit ni n’écrit rien, même depuis une page
    /// illisible ou gardée, ou l’adresse 0, vers une destination factice.
    #[test]
    fn an_empty_fill_touches_nothing() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE};
        let at = kernel_pages(2);
        set_protection(at, PAGE_NOACCESS);
        set_protection(at + KERNEL_PAGE, PAGE_READWRITE | PAGE_GUARD);
        let nowhere = std::ptr::NonNull::<u8>::dangling().as_ptr();
        for src in [0, at, at + 100, at + KERNEL_PAGE, at + KERNEL_PAGE + 100] {
            // SAFETY: rien à écrire.
            unsafe { fill_upload(nowhere, src, 0) };
        }
        assert_eq!(protection(at + KERNEL_PAGE), PAGE_READWRITE | PAGE_GUARD);
        free_pages(at, 2);
    }

    /// `XTP_SHADOW_ONCE=0` ramène la copie du noyau d’avant W1 pour les
    /// remplissages aussi : aucune copie directe, les octets du noyau. Dans
    /// un processus à lui, où la variable est lue à nouveau.
    #[test]
    fn fills_take_the_kernels_copy_with_shadow_once_off() {
        use windows_sys::Win32::System::Memory::PAGE_NOACCESS;
        let test = "shadow::tests::fills_take_the_kernels_copy_with_shadow_once_off";
        alone_with(test, &[("XTP_SHADOW_ONCE", "0")], || {
            assert!(!once() && !plain());
            let at = kernel_pages(3);
            set_protection(at + KERNEL_PAGE, PAGE_NOACCESS);
            let (start, len) = (0x40, 3 * KERNEL_PAGE - 0x80);
            let mut filled = vec![0xeeu8; len];
            TITLE_READS.set(0);
            // SAFETY: le vecteur couvre la destination.
            unsafe { fill_upload(filled.as_mut_ptr(), at + start, len) };
            assert_eq!(TITLE_READS.get(), 0, "aucune copie directe");
            for (i, &b) in filled.iter().enumerate() {
                let i = start + i;
                let unreadable = (KERNEL_PAGE..2 * KERNEL_PAGE).contains(&i);
                assert_eq!(b, if unreadable { 0 } else { pattern(i) }, "octet {i}");
            }
        });
    }

    /// Un remplissage lit une copie en retour encore en attente (vues sans
    /// accès jusqu’au premier toucher) par le gestionnaire, sans apprendre sa
    /// clé (`crate::watch::read_fault`, `learn` faux) : les octets du GPU, pas
    /// des zéros. De même à cheval sur deux pages en attente ; pendant que
    /// d’autres copies en retour publient à côté de sa plage (les octets de
    /// la plage ne changent pas : pas de mélange d’avant et d’après une
    /// fusion) ; verrou des gardes tenu par un autre thread (le remplissage
    /// l’attend) ; et verrou empoisonné (la copie du noyau épingle la page et
    /// la relit). Dans un processus à lui : la consultation des vues de xmem
    /// est la sienne.
    #[test]
    fn fills_read_pending_copy_backs_whatever_the_guards_lock() {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        let test = "shadow::tests::fills_read_pending_copy_backs_whatever_the_guards_lock";
        /// Ce que fait la prochaine consultation des vues, verrou des gardes
        /// tenu : 1 le garder 200 ms, 2 paniquer (il est alors empoisonné).
        static NEXT: AtomicU8 = AtomicU8::new(0);
        static HELD: AtomicBool = AtomicBool::new(false);
        static LEFT: AtomicBool = AtomicBool::new(false);
        /// Les adresses de blocs qui montrent la même page, comme l’index de
        /// xmem.
        static SAME: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        fn other_views(range: std::ops::Range<usize>, out: &mut Vec<(usize, usize)>) {
            match NEXT.swap(0, SeqCst) {
                1 => {
                    HELD.store(true, SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    LEFT.store(true, SeqCst);
                }
                2 => panic!("une panique, verrou des gardes tenu"),
                _ => {}
            }
            for &(a, b) in SAME.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                for (at, other) in [(a, b), (b, a)] {
                    if range.contains(&at) {
                        out.push((at, other));
                    }
                }
            }
        }
        alone(test, || {
            let Some(gpu) = crate::testgpu::device(test) else {
                return;
            };
            let host = gpu.host();
            let local = tempfile::tempdir().unwrap();
            crate::configure_copy_back(Some(local.path().join("fills.v1")));
            // Avant celle du montage : la première posée reste.
            crate::watch::set_alias_lookup(other_views);
            let elsewhere = kernel_pages(PAGE / KERNEL_PAGE);
            crate::watch::tests::with_physical_views(|at, alias, _private| {
                SAME.lock()
                    .unwrap()
                    .extend((0..4).map(|k| (at + k * PAGE, alias + k * PAGE)));
                register(1, at as u64, (4 * PAGE) as u64);
                let s = find(at as u64, (4 * PAGE) as u64).unwrap();
                s.update(at, 4 * PAGE);
                let publish = |address: usize, byte: u8| {
                    let id = submission();
                    s.writing_by(id, address, PAGE, 123);
                    s.set_host(address + 7, 1, byte);
                    s.copy_back(id, address, PAGE)
                };
                let fill = |from: usize, len: usize| {
                    let mut bytes = vec![0xeeu8; len];
                    // SAFETY: le vecteur couvre la destination.
                    unsafe { fill_upload(bytes.as_mut_ptr(), from, len) };
                    bytes
                };
                // `len` octets à zéro, sauf `byte` à l’index `at`.
                let one = |len: usize, at: usize, byte: u8| {
                    let mut bytes = vec![0u8; len];
                    bytes[at] = byte;
                    bytes
                };

                assert_eq!(publish(at + PAGE, 0xa1), 0, "en attente");
                assert!(fill(at + PAGE, PAGE) == one(PAGE, 7, 0xa1));
                assert_eq!(
                    publish(at + PAGE, 0xa2),
                    0,
                    "un remplissage n’apprend pas la clé"
                );
                assert!(
                    fill(alias + PAGE, PAGE) == one(PAGE, 7, 0xa2),
                    "l’autre vue"
                );

                // À cheval sur deux pages en attente.
                assert_eq!(publish(at, 0x51), 0);
                assert_eq!(publish(at + PAGE, 0xa3), 0);
                assert!(fill(at + 16, PAGE) == one(PAGE, PAGE - 16 + 7, 0xa3));

                // D’autres copies en retour publient à côté de la plage
                // `[at + 16, at + PAGE + 4)` pendant qu’elle est remplie.
                let done = AtomicBool::new(false);
                let mut fills = 0;
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        for i in 0..200u8 {
                            publish(at + usize::from(i % 2) * PAGE, i | 1);
                        }
                        done.store(true, SeqCst);
                    });
                    while !done.load(SeqCst) {
                        assert!(fill(at + 16, PAGE - 12) == vec![0; PAGE - 12]);
                        fills += 1;
                    }
                });
                println!("{fills} remplissages pendant 200 publications");

                // Verrou des gardes tenu par un autre thread : le
                // remplissage l’attend.
                assert_eq!(publish(at + 2 * PAGE, 0xb1), 0);
                std::thread::scope(|scope| {
                    scope.spawn(|| {
                        NEXT.store(1, SeqCst);
                        crate::watch::title_memory_remapped(elsewhere, PAGE);
                    });
                    while !HELD.load(SeqCst) {
                        std::thread::yield_now();
                    }
                    let held = !LEFT.load(SeqCst);
                    assert!(fill(at + 2 * PAGE, PAGE) == one(PAGE, 7, 0xb1));
                    assert!(!held || LEFT.load(SeqCst), "fini une fois le verrou rendu");
                });

                // Verrou des gardes empoisonné : le gestionnaire renonce, la
                // copie du noyau épingle la page et la relit.
                assert_eq!(publish(at + 3 * PAGE, 0xc1), 0);
                NEXT.store(2, SeqCst);
                let poisoned = std::panic::catch_unwind(|| {
                    crate::watch::title_memory_remapped(elsewhere, PAGE);
                });
                assert!(poisoned.is_err());
                assert!(
                    fill(at + 3 * PAGE, PAGE) == one(PAGE, 7, 0xc1),
                    "pas des zéros"
                );

                // The lock still poisoned, a pending view next to a view no
                // access is for, in one region without access: the kernel's
                // copy reads them by 4 KiB page, the GPU's bytes of the
                // pending one, zeros for the other. Before, the read of the
                // whole region failed after pinning, and zeroed both.
                assert_eq!(publish(at + 3 * PAGE, 0xc2), 0);
                let forbidden = at + 2 * PAGE;
                let protect = |protection: u32| {
                    let mut old = 0;
                    // SAFETY: a block of the test's view.
                    let done = unsafe {
                        windows_sys::Win32::System::Memory::VirtualProtect(
                            forbidden as *const _,
                            PAGE,
                            protection,
                            &mut old,
                        )
                    };
                    assert_ne!(done, 0);
                    old
                };
                let old = protect(windows_sys::Win32::System::Memory::PAGE_NOACCESS);
                let (from, len) = (forbidden + 0x100, 2 * PAGE - 0x100);
                assert!(
                    fill(from, len) == one(len, PAGE - 0x100 + 7, 0xc2),
                    "the pending view's bytes, zeros for its neighbour"
                );
                protect(old);
                SAME.lock().unwrap().clear();
                host.drain();
                unregister(1, at as u64);
            });
        });
    }

    /// Mesure (`--ignored --nocapture`) : des remplissages de tailles
    /// courantes, par la copie du noyau (`ReadProcessMemory`, avant
    /// 0751149) puis par lectures directes, vers de la mémoire en cache, de
    /// la mémoire combinée en écriture (`PAGE_WRITECOMBINE`, comme le tas
    /// d’upload d’un GPU discret) et un tampon d’upload de l’appareil de
    /// test. VIctory #1010 prévient que `rep movsb` vers de la mémoire
    /// combinée en écriture est lent sur certains processeurs.
    #[test]
    #[ignore = "benchmark"]
    fn fills_cost() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualAlloc,
        };
        const LEN: usize = 4 << 20;
        let test = "shadow::tests::fills_cost";
        let gpu = crate::testgpu::device(test);
        let src = kernel_pages(LEN / KERNEL_PAGE);
        let mut cached = vec![0u8; LEN];
        // SAFETY: une réservation neuve, à nous, jamais libérée.
        let combined = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE | PAGE_WRITECOMBINE,
            )
        } as *mut u8;
        assert!(!combined.is_null());
        let upload = gpu
            .as_ref()
            .and_then(|gpu| gpu.host().upload_buffer(LEN as u64));
        let mut destinations = vec![
            ("en cache", cached.as_mut_ptr()),
            ("combinée en écriture", combined),
        ];
        if let Some((_, data)) = &upload {
            destinations.push(("tampon d’upload", *data));
        }
        println!(
            "BENCH {}; remplissages directs : {}",
            std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_default(),
            plain()
        );
        for (name, dst) in destinations {
            for size in [64usize, 256, 1024, 4096, 64 << 10] {
                let count = ((32 << 20) / size).clamp(2_000, 200_000);
                let mut ns = [0f64; 2];
                for (k, kernel) in [true, false].into_iter().enumerate() {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let started = std::time::Instant::now();
                        for i in 0..count {
                            let at = (i * size * 7) % (LEN - size) / 64 * 64;
                            // SAFETY: dans les deux zones de LEN octets.
                            let (to, from) = (unsafe { dst.add(at) }, src + at);
                            if kernel {
                                crate::host::copy_mapped(to, from as *const u8, size, false);
                            } else {
                                read_title(to, from, size);
                            }
                        }
                        best = best.min(started.elapsed().as_secs_f64() * 1e9 / count as f64);
                    }
                    ns[k] = best;
                }
                println!(
                    "BENCH {name:>22}, {size:>6} o : noyau {:>9.0} ns ({:>5.2} Go/s), \
                     direct {:>9.0} ns ({:>5.2} Go/s), gain x{:.1}",
                    ns[0],
                    size as f64 / ns[0],
                    ns[1],
                    size as f64 / ns[1],
                    ns[0] / ns[1]
                );
            }
        }
        drop(upload);
    }

    /// The copy-back's scans by 8 bytes find what the byte loop found: the
    /// first byte that differs, and the first that does not.
    #[test]
    fn the_copy_backs_scans_find_what_the_byte_loop_found() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let len = (next() % 100) as usize;
            let a: Vec<u8> = (0..len).map(|_| (next() % 3) as u8).collect();
            let b: Vec<u8> = (0..len).map(|_| (next() % 3) as u8).collect();
            for at in 0..=len {
                let change = (at..len).find(|&i| a[i] != b[i]).unwrap_or(len);
                let same = (at..len).find(|&i| a[i] == b[i]).unwrap_or(len);
                assert_eq!(first_change(&a, &b, at), change, "{a:?} {b:?} from {at}");
                assert_eq!(first_same(&a, &b, at), same, "{a:?} {b:?} from {at}");
            }
        }
    }

    /// A copy-back reads a run of pieces the GPU changed with one copy and
    /// keeps the readable pieces of a run that crosses an unmapped page; a
    /// range shorter than a piece across a piece boundary puts back both
    /// sides (the fallback fix of Marvisak/VIctory#1124).
    #[test]
    fn a_copy_back_keeps_the_readable_pieces_of_a_run() {
        let test = "shadow::tests::a_copy_back_keeps_the_readable_pieces_of_a_run";
        let _learned = learned();
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(4 * PAGE);
        let shadow = find(window as u64, (4 * PAGE) as u64).expect("a host copy");
        shadow.update(window, 4 * PAGE);
        let (short, long) = ((window + PAGE - 0x80, 0x100), (window + PAGE, 3 * PAGE));
        let gpu = submission();
        shadow.writing(gpu, short.0, short.1);
        shadow.writing(gpu, long.0, long.1);
        // The GPU writes across the first boundary, in the third page and
        // in the fourth; the title unmaps the third.
        shadow.set_host(window + PAGE - 0x40, 0x80, 0xa1);
        shadow.set_host(window + 2 * PAGE + 0x10, 0x10, 0xa2);
        shadow.set_host(window + 3 * PAGE + 0x20, 0x10, 0xa3);
        unmap(window + 2 * PAGE, PAGE);
        READS.set(0);
        assert_eq!(shadow.copy_back(gpu, short.0, short.1), 0x80);
        assert_eq!(READS.get(), 1, "both pieces with one copy");
        assert!(title(window + PAGE - 0x40, 0x80).iter().all(|&b| b == 0xa1));
        READS.set(0);
        // The second page has the GPU's bytes already: only the fourth's go.
        assert_eq!(shadow.copy_back(gpu, long.0, long.1), 0x10);
        assert_eq!(READS.get(), 2, "the run, then past the unmapped page");
        assert!(
            title(window + 3 * PAGE + 0x20, 0x10)
                .iter()
                .all(|&b| b == 0xa3)
        );
        assert!(!shadow.stale(window + PAGE, window + 2 * PAGE));
        assert!(!shadow.stale(window + 3 * PAGE, window + 4 * PAGE));
    }

    /// A run of pieces is read at once, then put back piece by piece: a
    /// title write into a later piece after the read keeps its bytes (only
    /// the GPU's are written; Marvisak/VIctory#1124 wrote whole pieces as
    /// read), and that page is not taken for current.
    #[test]
    fn a_copy_back_run_keeps_title_writes_made_after_its_read() {
        let test = "shadow::tests::a_copy_back_run_keeps_title_writes_made_after_its_read";
        let _learned = learned();
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 * PAGE);
        let shadow = find(window as u64, (2 * PAGE) as u64).expect("a host copy");
        let second = window + PAGE;
        shadow.update(window, 2 * PAGE);
        let gpu = submission();
        shadow.writing(gpu, window, 2 * PAGE);
        shadow.set_host(window + 0x10, 8, 0xb1);
        shadow.set_host(second + 0x10, 8, 0xb2);
        shadow.set_host(second + 0x41, 1, 0xb3);
        shadow.set_host(second + 0x43, 1, 0xb3);
        READS.set(0);
        AFTER_READING.set(Some(Box::new(move |at| {
            if at == second {
                set_title(second + 0x100, 8, 0x5d);
                // A late write between two changed bytes in the same dword.
                set_title(second + 0x42, 1, 0x6e);
            }
        })));
        let written = shadow.copy_back(gpu, window, 2 * PAGE);
        AFTER_READING.set(None);
        assert_eq!(written, 18, "only the GPU's bytes");
        assert_eq!(title(second + 0x41, 3), [0xb3, 0x6e, 0xb3]);
        assert_eq!(READS.get(), 1, "the run read at once");
        assert!(title(window + 0x10, 8).iter().all(|&b| b == 0xb1));
        assert!(title(second + 0x10, 8).iter().all(|&b| b == 0xb2));
        assert!(
            title(second + 0x100, 8).iter().all(|&b| b == 0x5d),
            "the title's write is kept"
        );
        assert!(!shadow.stale(window, second), "current after our write");
        assert!(
            shadow.stale(second, second + PAGE),
            "not current: the title wrote it"
        );
        shadow.update(window, 2 * PAGE);
        assert!(
            shadow
                .host_bytes(second + 0x100, 8)
                .iter()
                .all(|&b| b == 0x5d)
        );
    }

    /// The copy-back is a three-way merge (ported from simnJS/AnyPS5
    /// (65a1b01db4)): where the GPU and, since the snapshot, the title both
    /// changed bytes, the title's stay and the copy takes them; the GPU's
    /// bytes around them go back. Before, the GPU's went over the title's.
    #[test]
    fn where_the_gpu_and_the_title_both_wrote_the_titles_stay() {
        let test = "shadow::tests::where_the_gpu_and_the_title_both_wrote_the_titles_stay";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(PAGE);
        let shadow = find(window as u64, PAGE as u64).expect("a host copy");
        shadow.update(window, PAGE);
        let gpu = submission();
        shadow.writing(gpu, window, PAGE);
        // The GPU writes 32 bytes; the title 8 of them meanwhile.
        shadow.set_host(window + 0x100, 32, 0xa7);
        set_title(window + 0x108, 8, 0x5e);
        assert_eq!(
            shadow.copy_back(gpu, window, PAGE),
            24,
            "the GPU's bytes but the title's 8"
        );
        assert!(title(window + 0x100, 8).iter().all(|&b| b == 0xa7));
        assert!(
            title(window + 0x108, 8).iter().all(|&b| b == 0x5e),
            "the title's write stays"
        );
        assert!(title(window + 0x110, 16).iter().all(|&b| b == 0xa7));
        assert!(
            shadow
                .host_bytes(window + 0x108, 8)
                .iter()
                .all(|&b| b == 0x5e),
            "the copy takes it"
        );
        assert!(title(window, 0x100).iter().all(|&b| b == 0), "nothing else");
        assert!(!shadow.stale(window, window + PAGE), "current");
    }

    /// Two ranges of one submission that overlap (the world declares
    /// overlapping views of its 174 MB heap dozens of times) go back once
    /// per byte. The first copy-back takes the title's bytes into the copy
    /// where the GPU left it alone; the second must not take them for the
    /// GPU's. Before, the snapshot kept the bytes from before the
    /// submission, and the second copy-back wrote the title's older bytes
    /// over what it wrote between the two, and took the page for current.
    #[test]
    fn overlapping_ranges_of_a_submission_go_back_once() {
        let test = "shadow::tests::overlapping_ranges_of_a_submission_go_back_once";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 * PAGE);
        let shadow = find(window as u64, (2 * PAGE) as u64).expect("a host copy");
        shadow.update(window, 2 * PAGE);
        let (small, big) = ((window, 0x1000), (window, 2 * PAGE));
        let gpu = submission();
        shadow.writing(gpu, small.0, small.1);
        shadow.writing(gpu, big.0, big.1);
        // The GPU writes in both ranges, then in the second only, in both
        // pages; the title writes A meanwhile, in the first range.
        shadow.set_host(window + 0x10, 16, 0xab);
        shadow.set_host(window + 0x2000, 16, 0xac);
        shadow.set_host(window + PAGE + 0x10, 16, 0xad);
        let x = window + 0x100;
        set_title(x, 8, 0xa0);
        assert_eq!(shadow.copy_back(gpu, small.0, small.1), 16);
        assert!(title(x, 8).iter().all(|&b| b == 0xa0));
        // Between the two copy-backs, the title writes B there.
        set_title(x, 8, 0xb0);
        assert_eq!(
            shadow.copy_back(gpu, big.0, big.1),
            32,
            "the GPU's bytes the first left, and only them"
        );
        assert!(
            title(x, 8).iter().all(|&b| b == 0xb0),
            "the title's newer write stays"
        );
        assert!(title(window + 0x10, 16).iter().all(|&b| b == 0xab));
        assert!(title(window + 0x2000, 16).iter().all(|&b| b == 0xac));
        assert!(title(window + PAGE + 0x10, 16).iter().all(|&b| b == 0xad));
        // The second copy-back took B into the copy: both pages current.
        assert!(shadow.host_bytes(x, 8).iter().all(|&b| b == 0xb0));
        assert!(!shadow.stale(window, window + 2 * PAGE));
        assert_eq!(shadow.update(window, 2 * PAGE), 0);
    }

    #[test]
    fn wide_scan_falls_back_for_overlapping_ranges() {
        let Some(_gpu) = crate::testgpu::device("wide_scan_falls_back_for_overlapping_ranges")
        else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(2 * PAGE);
        let shadow = buffer.shadow();
        let base = buffer.address() as usize;
        let id = submission();
        shadow.update(base, 2 * PAGE);
        shadow.writing(id, base, 2 * PAGE);
        shadow.set_host(base + PAGE - 1, 2, 0xb7);
        let whole = [(shadow.clone(), base, 2 * PAGE)];
        let found = find_pieces(id, &whole);
        assert!(!found.serial[0].load(Ordering::Relaxed));
        assert_eq!(found.words.len(), 1);
        assert_eq!(found.words[0].load(Ordering::Relaxed), 0b11);

        let overlapping = [
            (shadow.clone(), base + PAGE - 1, 2),
            (shadow.clone(), base, 2 * PAGE),
        ];
        assert!(find_pieces(id, &overlapping).words.is_empty());
        assert_eq!(copy_back_all_with(id, &overlapping, true), 2);
        assert_eq!(title(base + PAGE - 2, 4), [0, 0xb7, 0xb7, 0]);
        assert!(shadow.busy().iter().all(|b| b.submission != id));
    }

    /// A chunk that finds its copy's snapshot lock held for writing (a
    /// submission's snapshot being taken) does not land its range serially:
    /// the scan retries the chunk with a blocking read once the workers are
    /// done, and the range's bits say what the GPU changed. (A serial
    /// fallback would compare the range's chunks again, one piece at a
    /// time, discarding the ones already compared.)
    #[test]
    fn a_chunk_blocked_by_a_held_snapshot_retries_with_a_blocking_read() {
        let test = "shadow::tests::a_chunk_blocked_by_a_held_snapshot_retries_with_a_blocking_read";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(2 * PAGE);
        let shadow = buffer.shadow();
        let base = buffer.address() as usize;
        let id = submission();
        shadow.update(base, 2 * PAGE);
        shadow.writing(id, base, 2 * PAGE);
        shadow.set_host(base + PAGE - 1, 2, 0xb7);
        let whole = [(shadow.clone(), base, 2 * PAGE)];
        // The snapshot lock held for writing while the scan runs, from a
        // thread of its own: the scan's chunks find it taken (WouldBlock),
        // and the retry waits for it (blocking) after the workers are done.
        let (held, is_holding) = std::sync::mpsc::channel();
        let (let_go, waiting) = std::sync::mpsc::channel();
        let locker = Arc::clone(&shadow);
        let holder = std::thread::spawn(move || {
            let _guard = locker.before.write().unwrap();
            held.send(()).unwrap();
            waiting.recv().unwrap();
        });
        is_holding.recv().unwrap();
        let scan = std::thread::spawn(move || find_pieces(id, &whole));
        // The workers run against the held lock; let go once they have.
        std::thread::sleep(std::time::Duration::from_millis(100));
        let_go.send(()).unwrap();
        let found = scan.join().unwrap();
        holder.join().unwrap();
        // The retry compared the chunk: no serial fallback, and the bits
        // say which pieces the GPU changed.
        assert!(!found.serial[0].load(Ordering::Relaxed));
        assert_eq!(found.words.len(), 1);
        assert_eq!(found.words[0].load(Ordering::Relaxed), 0b11);
    }

    /// A title write into a page GPU work in flight writes, which the GPU
    /// leaves alone. The refresh around the busy range asks the write watch
    /// for it too (W1), which clears the kernel's mark, and does not copy
    /// it; the copy-back finds nothing the GPU changed there and leaves it
    /// too. Only the journal keeps the write, and the next refresh copies
    /// the page. (Marvisak/VIctory#1322 found such writes never copied in
    /// its tree.)
    #[test]
    fn a_title_write_under_a_busy_range_reaches_the_copy_later() {
        let test = "shadow::tests::a_title_write_under_a_busy_range_reaches_the_copy_later";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(3 * PAGE);
        let shadow = find(window as u64, (3 * PAGE) as u64).expect("a host copy");
        let page = window + PAGE;
        shadow.update(window, 3 * PAGE);
        let gpu = submission();
        // Shaders write the first two pages; the GPU changes the first.
        shadow.writing(gpu, window, 2 * PAGE);
        shadow.set_host(window + 0x10, 16, 0xc2);
        set_title(page + 0x40, 8, 0x44);
        set_title(window + 2 * PAGE, 8, 0x45);
        // A refresh meanwhile copies the third page only.
        assert_eq!(shadow.update(window, 3 * PAGE), PAGE);
        assert!(shadow.host_bytes(page + 0x40, 8).iter().all(|&b| b == 0));
        if once() {
            assert!(!kernel_marked(page), "asked for the busy page too");
        }
        assert_eq!(shadow.copy_back(gpu, window, 2 * PAGE), 16);
        assert!(title(window + 0x10, 16).iter().all(|&b| b == 0xc2));
        assert!(
            title(page + 0x40, 8).iter().all(|&b| b == 0x44),
            "the title's write stays"
        );
        assert!(!shadow.stale(window, page), "current after our write");
        assert!(shadow.stale(page, page + PAGE), "the journal keeps it");
        assert_eq!(shadow.update(window, 3 * PAGE), PAGE);
        assert!(shadow.host_bytes(page + 0x40, 8).iter().all(|&b| b == 0x44));
        assert_eq!(shadow.update(window, 3 * PAGE), 0);
    }

    /// A plain copy that stops short of the byte that faulted (fast strings
    /// may: the registers then say less was copied than was) is made again
    /// up to the faulting page. What comes before that page is read, not
    /// zeroed, and a copy-back's read keeps the piece before an unmapped
    /// one. Before, the bytes from where the copy stopped to the faulting
    /// page read as zeros, and that piece was left out of the copy-back.
    #[test]
    fn a_copy_that_stops_short_of_its_fault_is_made_again_up_to_it() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const LAG_BYTES: usize = 0x40;
        let _learned = learned();
        let len = 4 * PAGE;
        // SAFETY: a fresh reservation of our own, never freed.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(base, 0);
        for i in 0..len {
            // SAFETY: the test's memory.
            unsafe { ((base + i) as *mut u8).write((i * 13 + 5) as u8) };
        }
        // Read whole before (plain loads read it), then unmapped in part.
        known(base, len);
        unmap(base + 2 * PAGE, PAGE);
        let (mut ours, mut kernel) = (vec![0xeeu8; len], vec![0xeeu8; len]);
        LAG.set(LAG_BYTES);
        let zeros = read_title(ours.as_mut_ptr(), base, len);
        assert_eq!(LAG.get(), 0, "the copy faulted");
        crate::host::copy_mapped(kernel.as_mut_ptr(), base as *const u8, len, false);
        assert!(ours == kernel, "as the kernel's copy");
        assert_eq!(zeros, PAGE);
        // A copy-back's read (with plain copies; the read above sent the
        // unmapped page to the kernel's copy: as if read before again).
        if plain() {
            known(base, len);
            LAG.set(LAG_BYTES);
            let mut read = vec![0u8; len];
            assert_eq!(
                read_pieces(base, &mut read),
                [(0, 2 * PAGE), (3 * PAGE, len)]
            );
            assert_eq!(LAG.get(), 0, "the copy faulted");
            assert_eq!(&read[..2 * PAGE], &title(base, 2 * PAGE)[..]);
        }
        LAG.set(LAG_BYTES);
        let (src, n) = (base + PAGE + 0x10, 2 * PAGE);
        let mut buffer = vec![0u8; n];
        // SAFETY: our buffer; title memory a fault leaves alone.
        let left = unsafe { try_copy(buffer.as_mut_ptr(), src as *const u8, n) };
        assert_eq!(left, PAGE + 0x10, "from the faulting page");
        assert_eq!(&buffer[..n - left], &title(src, n - left)[..]);
        LAG.set(0);
    }

    /// A store of the copy into a block the guard made read-only goes on,
    /// whichever vectored handler the system calls first. With the guard's
    /// registered first (the first asking for view memory before the first
    /// plain copy), the copy's is called first, and gives the store to the
    /// guard. Before, it ended the copy there, and the copy-back fell back
    /// to the kernel's write, which fails on a block guarded again
    /// meanwhile.
    #[test]
    fn a_store_into_a_guarded_block_goes_on_whichever_handler_is_first() {
        let test = "shadow::tests::a_store_into_a_guarded_block_goes_on_whichever_handler_is_first";
        alone(test, || {
            let view = view(2 * PAGE);
            // An asking guards the blocks (and registers the guard's
            // handler), then a plain copy registers the copy's.
            crate::watch::writes(view, view + 2 * PAGE, true).expect("view memory");
            assert!(!writable(view) && !writable(view + PAGE), "guarded");
            let mut read = [0u8; 16];
            // SAFETY: our buffer; the test's view.
            let left = unsafe { try_copy(read.as_mut_ptr(), view as *const u8, 16) };
            assert_eq!(left, 0);
            let ours = [0x5au8; 0x100];
            // SAFETY: the test's view; a fault ends the copy.
            let left = unsafe { try_copy((view + PAGE + 0x10) as *mut u8, ours.as_ptr(), 0x100) };
            assert_eq!(left, 0, "the store went on");
            assert!(title(view + PAGE + 0x10, 0x100).iter().all(|&b| b == 0x5a));
            assert!(writable(view + PAGE), "the guard opened the block");
            assert!(!writable(view), "and only it");
            // Noted written, as the guard's handler notes a write.
            let now = crate::watch::writes(view, view + 2 * PAGE, true).unwrap();
            assert_eq!(crate::watch::last_write(view / PAGE + 1), now);
            assert_ne!(crate::watch::last_write(view / PAGE), now);
        });
    }

    /// W1 on view memory, which the guard watches (its blocks read-only
    /// until written) instead of the kernel: a range is copied once, then
    /// not again until the title writes it, neither its whole pages nor the
    /// pages it takes part of, and a write brings back the page written. A
    /// refresh around what shaders in flight write leaves that alone with
    /// one asking; the copy-back puts the GPU's bytes in title memory, keeps
    /// the title's write next to them and makes the page current.
    #[test]
    fn w1_on_guarded_memory() {
        let test = "shadow::tests::w1_on_guarded_memory";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            // A window of a view's own: one loose host copy.
            let mapped = view(2 * window() as usize);
            let window = mapped.next_multiple_of(window() as usize);
            let shadow = find(window as u64, (3 * PAGE) as u64).expect("a host copy");
            let (from, len) = (window + 0x100, 2 * PAGE);
            set_title(window, 3 * PAGE, 0x11);
            assert_eq!(shadow.update(from, len), len, "copied first");
            assert_eq!(shadow.host_bytes(from, len), title(from, len));
            assert!(!writable(window), "guarded");
            for submission in 0..3 {
                assert_eq!(
                    shadow.update(from, len),
                    0,
                    "submission {submission} after it"
                );
            }
            assert!(!shadow.stale(from, from + len));
            // The title writes the third page: the guard takes the fault.
            set_title(window + 2 * PAGE + 0x10, 4, 0x22);
            assert!(shadow.stale(from, from + len));
            assert!(
                !shadow.stale(from, window + 2 * PAGE),
                "the pages not written"
            );
            assert_eq!(shadow.update(from, len), 0x100);
            assert_eq!(
                shadow.host_bytes(window + 2 * PAGE, 0x100),
                title(window + 2 * PAGE, 0x100)
            );
            assert_eq!(shadow.update(from, len), 0);
            // Shaders in flight write the second page; the title writes the
            // first and, next to what the GPU changes, the second.
            let gpu = submission();
            shadow.writing(gpu, window + PAGE, PAGE);
            shadow.set_host(window + PAGE + 0x40, 16, 0xc3);
            set_title(window + 0x200, 8, 0x33);
            set_title(window + PAGE + 0x80, 8, 0x34);
            ASKED.set(0);
            assert_eq!(
                shadow.update(from, len),
                PAGE - 0x100,
                "the first page's part, not the busy page"
            );
            assert_eq!(ASKED.get(), 1, "one asking");
            assert!(
                shadow
                    .host_bytes(window + 0x200, 8)
                    .iter()
                    .all(|&b| b == 0x33)
            );
            assert_eq!(shadow.copy_back(gpu, window + PAGE, PAGE), 16);
            assert!(title(window + PAGE + 0x40, 16).iter().all(|&b| b == 0xc3));
            assert!(
                title(window + PAGE + 0x80, 8).iter().all(|&b| b == 0x34),
                "the title's write stays"
            );
            assert_eq!(
                shadow.host_bytes(window + PAGE, PAGE),
                title(window + PAGE, PAGE)
            );
            assert!(!shadow.stale(window + PAGE, window + 2 * PAGE), "current");
            assert_eq!(shadow.update(from, len), 0);
        });
    }

    /// The census on view memory (`XTP_COPYBACK_CENSUS=1`): a copy-back
    /// guards every 4 KiB page of its range; the first access to a page is
    /// counted once (a read, a write, XTP's own copy) and sees the GPU's
    /// bytes; a write to a read-only block leaves the rest of it uncounted;
    /// the next copy-back over the range counts what no access reached as
    /// written again by the GPU first. XTP's own copy goes on through the
    /// guards (before, a guard fault ended it: zeros in the copy). Without
    /// a census nothing is guarded.
    #[test]
    fn the_census_counts_the_first_touch_of_what_came_back() {
        use census::K;
        let test = "shadow::tests::the_census_counts_the_first_touch_of_what_came_back";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let mapped = view(2 * window() as usize);
            let window = mapped.next_multiple_of(window() as usize);
            let shadow = find(window as u64, (3 * PAGE) as u64).expect("a host copy");
            let len = 3 * PAGE;
            shadow.update(window, len);
            // No census: nothing counted, nothing guarded.
            let gpu = submission();
            shadow.writing(gpu, window, len);
            shadow.set_host(window + 0x40, 4, 0x99);
            assert_eq!(shadow.copy_back(gpu, window, len), 4);
            assert_eq!(counted(), [0; 15]);
            assert!(title(window + 0x40, 4).iter().all(|&b| b == 0x99));
            assert_eq!(counted(), [0; 15], "no guard fault");
            CENSUS.store(2, Ordering::SeqCst);
            // The GPU writes the first page of the first block and the third
            // of the third.
            let gpu = submission();
            shadow.writing(gpu, window, len);
            shadow.set_host(window + 0x10, 16, 0xab);
            shadow.set_host(window + 2 * PAGE + 0x2010, 8, 0xcd);
            assert_eq!(shadow.copy_back(gpu, window, len), 24);
            let c = counted();
            assert_eq!(at(&c, K::Armed), len as u64, "every page guarded");
            assert_eq!(at(&c, K::Unarmed), 0);
            assert_eq!(at(&c, K::Gpu), 24);
            assert_eq!(
                at(&c, K::Faults),
                0,
                "the copy-back's own access is not a touch"
            );
            // Reads see the GPU's bytes; a page faults once.
            assert!(title(window + 0x10, 16).iter().all(|&b| b == 0xab));
            assert!(title(window + 0x10, 16).iter().all(|&b| b == 0xab));
            let _ = title(window + KERNEL_PAGE, 4);
            assert!(
                title(window + 2 * PAGE + 0x2010, 8)
                    .iter()
                    .all(|&b| b == 0xcd)
            );
            // A write to the third block: the guard of view memory opens it
            // whole.
            set_title(window + 2 * PAGE + 0x5000, 4, 0x11);
            let c = counted();
            assert_eq!(at(&c, K::Read), 3 * KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::Write), KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::AfterWrite), 14 * KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::Blocks), 2 * PAGE as u64);
            assert_eq!(at(&c, K::GpuTouched), 24);
            assert_eq!(at(&c, K::Faults), 4);
            // The next submission writes the range again, the GPU changing
            // nothing: the first block's 14 untouched pages and the second
            // block were written again first.
            let next = submission();
            shadow.writing(next, window, len);
            assert_eq!(shadow.copy_back(next, window, len), 0);
            let c = counted();
            assert_eq!(at(&c, K::Again), 30 * KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::GpuAgain), 0);
            assert_eq!(at(&c, K::Unseen), 0);
            assert_eq!(at(&c, K::Armed), len as u64);
            // XTP's own copy through the guarded second block reads it all.
            let mut read = vec![0xeeu8; PAGE];
            assert_eq!(
                read_title(read.as_mut_ptr(), window + PAGE, PAGE),
                0,
                "no zeros"
            );
            assert_eq!(read, title(window + PAGE, PAGE));
            let c = counted();
            assert_eq!(at(&c, K::Ours), PAGE as u64);
            assert_eq!(at(&c, K::Read), 0, "the test's own reads came after");
            CENSUS.store(0, Ordering::SeqCst);
        });
    }

    /// The census on write-watched memory: left alone with
    /// `XTP_COPYBACK_CENSUS=1` (a kernel write into it would fail on the
    /// guard), guarded with `all`. A write there opens one page only, and a
    /// write the guard does not see (the kernel's) counts as written unseen
    /// at the next copy-back.
    #[test]
    fn the_census_guards_write_watched_memory_with_all_only() {
        use census::K;
        let test = "shadow::tests::the_census_guards_write_watched_memory_with_all_only";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let len = 2 * PAGE;
            let window = watched(len);
            let shadow = find(window as u64, len as u64).expect("a host copy");
            shadow.update(window, len);
            CENSUS.store(2, Ordering::SeqCst);
            let gpu = submission();
            shadow.writing(gpu, window, len);
            shadow.set_host(window + 0x10, 8, 0xa1);
            assert_eq!(shadow.copy_back(gpu, window, len), 8);
            let c = counted();
            assert_eq!(at(&c, K::Armed), 0);
            assert_eq!(at(&c, K::Unarmed), len as u64);
            assert!(title(window + 0x10, 8).iter().all(|&b| b == 0xa1));
            assert_eq!(at(&counted(), K::Faults), 0, "not guarded");
            CENSUS.store(3, Ordering::SeqCst);
            let gpu = submission();
            shadow.writing(gpu, window, len);
            shadow.set_host(window + PAGE + 0x3000, 8, 0xa2);
            assert_eq!(shadow.copy_back(gpu, window, len), 8);
            assert_eq!(at(&counted(), K::Armed), len as u64);
            // A title write opens its page only; a read of another page of
            // the block still faults.
            set_title(window + PAGE + 0x3004, 2, 0x5a);
            let _ = title(window + PAGE, 4);
            let c = counted();
            assert_eq!(at(&c, K::Write), KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::Read), KERNEL_PAGE as u64);
            assert_eq!(at(&c, K::AfterWrite), 0);
            assert_eq!(at(&c, K::GpuTouched), 8);
            // A kernel write into the first block (its guard fails it once,
            // then the system has taken the guard off).
            use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let ours = [0x77u8; 4];
            let mut done = 0;
            for _ in 0..2 {
                // SAFETY: the test's memory, our own buffer.
                unsafe {
                    WriteProcessMemory(
                        GetCurrentProcess(),
                        (window + 0x100) as *const _,
                        ours.as_ptr().cast(),
                        ours.len(),
                        &mut done,
                    )
                };
            }
            assert_eq!(title(window + 0x100, 4), ours, "written the second time");
            let c = counted();
            assert_eq!(at(&c, K::Faults), 0, "the kernel's access does not fault");
            let next = submission();
            shadow.writing(next, window, len);
            assert_eq!(shadow.copy_back(next, window, len), 0);
            let c = counted();
            assert_eq!(
                at(&c, K::Unseen),
                16 * KERNEL_PAGE as u64,
                "the first block"
            );
            assert_eq!(
                at(&c, K::AfterWrite),
                14 * KERNEL_PAGE as u64,
                "the second's others: its write shows in the journal too"
            );
            assert_eq!(at(&c, K::Again), 0);
            CENSUS.store(0, Ordering::SeqCst);
        });
    }

    /// Benchmark (`--ignored --nocapture`; `XTP_SHADOW_ONCE=0` times the
    /// path before W1, `XTP_COPY_MODE=kernel` W1 with the kernel's
    /// copies): a world-like frame of 39 submissions on one 64 MiB host
    /// copy, as in world-frame session C (copies 17.9 MB, copy-back 1.1 MB
    /// a frame). Each submission refreshes the range as its views merge
    /// (from and to inside pages) and 30 constant views of 600 bytes on
    /// their own (as after steps that write title memory), while the
    /// previous one's shaders write 8 MiB of it, after the title wrote 8
    /// scattered pages and a ring of 200 constant blocks of 600 bytes; then
    /// the previous one is copied back, its shaders having written 200 runs
    /// of 16 bytes over the 8 MiB and a 16 KiB block.
    #[test]
    #[ignore = "benchmark"]
    fn world_frame_copies_cost() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let test = "shadow::tests::world_frame_copies_cost";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        const LEN: usize = 64 << 20;
        const SUBMISSIONS: usize = 39;
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        let window = window() as usize;
        // SAFETY: a fresh reservation of our own, never freed.
        let reserved = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                LEN + window,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(reserved, 0);
        let base = reserved.next_multiple_of(window);
        set_title(base, LEN, 0);
        let shadow = find(base as u64, LEN as u64).expect("a host copy");
        shadow.update(base, LEN);
        let busy = (base + (16 << 20), 8 << 20);
        let pages = LEN / PAGE;
        let mut ring = 0;
        let (mut refresh, mut back) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let (mut copied, mut written) = (0, 0);
        let mut previous = None;
        for s in 0..SUBMISSIONS {
            let byte = (s % 250) as u8 + 1;
            if s == 0 {
                // Once, the pages the merged range takes only part of.
                set_title(base + 0x200, 16, byte);
                set_title(base + LEN - 0x400, 16, byte);
            }
            for p in 0..8 {
                set_title(
                    base + (s * 8 + p) * 7_919 % pages * PAGE + 0x40,
                    0x100,
                    byte,
                );
            }
            for _ in 0..200 {
                set_title(base + (48 << 20) + ring, 600, byte);
                ring = (ring + 600) % (8 << 20);
            }
            let started = std::time::Instant::now();
            copied += shadow.update(base + 0x100, LEN - 0x200);
            for v in 0..30 {
                copied += shadow.update(base + (48 << 20) + v * 262_144 + 0x40, 600);
            }
            refresh += started.elapsed();
            if let Some(gpu) = previous.take() {
                let started = std::time::Instant::now();
                written += shadow.copy_back(gpu, busy.0, busy.1);
                back += started.elapsed();
            }
            let gpu = submission();
            shadow.writing(gpu, busy.0, busy.1);
            for r in 0..200 {
                shadow.set_host(busy.0 + r * 40_960 + s % 64, 16, byte);
            }
            shadow.set_host(busy.0 + (4 << 20), 16 << 10, byte);
            previous = Some(gpu);
        }
        if let Some(gpu) = previous {
            let started = std::time::Instant::now();
            written += shadow.copy_back(gpu, busy.0, busy.1);
            back += started.elapsed();
        }
        println!(
            "BENCH once={} plain={}: per frame of {SUBMISSIONS} submissions, refreshes {:.2} ms \
             ({:.1} MB copied), copy-back {:.2} ms ({:.2} MB written)",
            once(),
            plain(),
            refresh.as_secs_f64() * 1e3,
            copied as f64 / 1e6,
            back.as_secs_f64() * 1e3,
            written as f64 / 1e6
        );
    }

    /// Reusing a resource key during allocation must not publish a retired
    /// copy into its replacement, or hand a replacement to an old recording.
    #[test]
    fn a_replaced_buffer_does_not_take_a_retired_generations_shadow() {
        let test = "shadow::tests::a_replaced_buffer_does_not_take_a_retired_generations_shadow";
        alone(test, || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            for make_replacement in [false, true] {
                let base = watched(2 << 20);
                let len = 0x9_0456u64;
                register(base, base as u64, len);
                let (release, held) = std::sync::mpsc::channel();
                *crate::host::buffers::HOLD.lock().unwrap() =
                    Some((len.next_multiple_of(1 << 16), held));
                let waiting = std::thread::spawn(move || find(base as u64, 16).unwrap());
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while crate::host::buffers::HOLD.lock().unwrap().is_some() {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "allocation did not reach the gate"
                    );
                    std::thread::yield_now();
                }
                // A title resource pointer and address can both be reused,
                // even with the same size, while allocation waits in VidMm.
                unregister(base, base as u64);
                register(base, base as u64, len);
                let new = make_replacement.then(|| find(base as u64, 16).unwrap());
                release.send(()).unwrap();
                let old = waiting.join().unwrap();
                if !make_replacement {
                    assert!(
                        existing(base as u64, 16).is_none(),
                        "retired allocation was published into the replacement"
                    );
                }
                let new = new.unwrap_or_else(|| find(base as u64, 16).unwrap());
                assert!(
                    !Arc::ptr_eq(&old, &new),
                    "old recording took the replacement's copy"
                );
                old.set_host(base, 16, 0x5a);
                assert_eq!(
                    new.host_bytes(base, 16),
                    vec![0; 16],
                    "copies share backing memory"
                );
                assert_eq!(old.host_bytes(base, 16), vec![0x5a; 16]);
                unregister(base, base as u64);
            }
        });
    }

    /// A copy is made without the buffer map's lock held: while one thread
    /// waits to make a buffer's copy (a heap, VidMm), another finds the
    /// copies of other buffers. Before, every recording thread queued on
    /// that lock behind the one waiting (frame-prof's session A).
    #[test]
    fn a_copy_is_made_without_the_buffer_lock_held() {
        let test = "shadow::tests::a_copy_is_made_without_the_buffer_lock_held";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 << 20);
        // Two title buffers (the resources are only keys here), the first
        // of a size no other test asks for.
        let (slow, quick) = ((window, 0x7_0123u64), (window + (1 << 20), 0x100u64));
        register(0x5eed_0001, slow.0 as u64, slow.1);
        register(0x5eed_0002, quick.0 as u64, quick.1);
        let (release, held) = std::sync::mpsc::channel();
        *crate::host::buffers::HOLD.lock().unwrap() =
            Some((slow.1.next_multiple_of(1 << 16), held));
        let waiting = std::thread::spawn(move || find(slow.0 as u64, 16).is_some());
        // The first is being made; the second is found meanwhile.
        while crate::host::buffers::HOLD.lock().unwrap().is_some() {
            std::thread::yield_now();
        }
        let (found, done) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = found.send(find(quick.0 as u64, 16).is_some());
        });
        let quick_found = done.recv_timeout(std::time::Duration::from_secs(10));
        release.send(()).unwrap();
        assert_eq!(quick_found, Ok(true), "not held up by the other's making");
        assert!(waiting.join().unwrap());
        let first = find(slow.0 as u64, 16).unwrap();
        assert!(
            Arc::ptr_eq(&first, &find(slow.0 as u64 + 8, 8).unwrap()),
            "made once"
        );
        unregister(0x5eed_0001, slow.0 as u64);
        unregister(0x5eed_0002, quick.0 as u64);
    }

    #[test]
    fn write_gpu_runs_fast_path_matches_three_way_merge() {
        let test = "shadow::tests::write_gpu_runs_fast_path_matches_three_way_merge";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let w_fast = watched(PAGE);
        let w_slow = watched(PAGE);
        register(0x5eed_1001, w_fast as u64, PAGE as u64);
        register(0x5eed_1002, w_slow as u64, PAGE as u64);
        let shadow_fast = find(w_fast as u64, PAGE as u64).unwrap();
        let shadow_slow = find(w_slow as u64, PAGE as u64).unwrap();

        let old: Vec<u8> = (0..PAGE)
            .map(|i| (i.wrapping_mul(17) ^ 0x5a) as u8)
            .collect();
        let title_fast = old.clone();
        let mut title_slow = old.clone();
        title_slow[0] ^= 0xff;
        // SAFETY: both title slices fit inside their committed `PAGE` windows.
        unsafe {
            std::ptr::copy_nonoverlapping(title_fast.as_ptr(), w_fast as *mut u8, PAGE);
            std::ptr::copy_nonoverlapping(title_slow.as_ptr(), w_slow as *mut u8, PAGE);
        }
        let mut host_fast = old.clone();
        let mut host_slow = old.clone();
        for &(from, len) in &[(64usize, 13usize), (512, 64), (4099, 250), (PAGE - 16, 16)] {
            for k in from..from + len {
                host_fast[k] ^= 0x33;
                host_slow[k] ^= 0x33;
            }
        }
        let mut before_fast = old.clone();
        let written_fast = shadow_fast.write_gpu_runs(
            w_fast,
            &mut host_fast,
            &mut before_fast,
            &title_fast,
            &mut || crate::watch::writing(w_fast, PAGE),
        );
        let mut before_slow = old;
        let written_slow = shadow_slow.write_gpu_runs(
            w_slow,
            &mut host_slow,
            &mut before_slow,
            &title_slow,
            &mut || crate::watch::writing(w_slow, PAGE),
        );
        assert_eq!(before_fast, host_fast);
        assert_eq!(before_slow, host_slow);
        assert_eq!(written_fast, written_slow);
        assert_eq!(host_fast[64..], host_slow[64..]);
        // SAFETY: both title windows remain mapped until unregister below.
        let (mem_fast, mem_slow) = unsafe {
            (
                std::slice::from_raw_parts(w_fast as *const u8, PAGE),
                std::slice::from_raw_parts(w_slow as *const u8, PAGE),
            )
        };
        assert_eq!(mem_fast[64..], mem_slow[64..]);

        unregister(0x5eed_1001, w_fast as u64);
        unregister(0x5eed_1002, w_slow as u64);
    }

    /// The copy-back's vector merges no longer follow `XTP_WIDE` (which
    /// keeps gating the thread pool): without it, [`Shadow::write_gpu_runs`]
    /// takes the byte-runs fast path where the title wrote nothing since the
    /// snapshot and the dword-run merge where it did, and both answers are
    /// the scalar three-way merge's, byte for byte, written counts included.
    #[test]
    fn write_gpu_runs_vector_paths_match_the_three_way_merge() {
        let test = "shadow::tests::write_gpu_runs_vector_paths_match_the_three_way_merge";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let w_fast = watched(PAGE);
        let w_slow = watched(PAGE);
        register(0x5eed_1101, w_fast as u64, PAGE as u64);
        register(0x5eed_1102, w_slow as u64, PAGE as u64);
        let shadow_fast = find(w_fast as u64, PAGE as u64).unwrap();
        let shadow_slow = find(w_slow as u64, PAGE as u64).unwrap();

        // (run start, length, whether the title wrote the run too since the
        // snapshot), at offsets around dword and vector boundaries.
        let patterns: &[&[(usize, usize, bool)]] = &[
            &[],
            &[(0, 1, false)],
            &[(PAGE - 1, 1, false)],
            &[(5, 37, false), (63, 130, true), (PAGE - 5, 5, false)],
            &[(100, 1, true), (4096, 100, false), (4099, 5, true)],
            &[(64, 64, false), (4096, 64, false)],
            &[(1, PAGE - 2, false)],
            &[(1, PAGE - 2, true)],
        ];
        for (p, pattern) in patterns.iter().enumerate() {
            let tag = 0x40 + p as u8;
            let old: Vec<u8> = (0..PAGE)
                .map(|i| (i.wrapping_mul(29) ^ usize::from(tag)) as u8)
                .collect();
            let title_untouched = old.clone();
            let mut title_written = old.clone();
            let mut gpu_fast = old.clone();
            let mut gpu_slow = old.clone();
            for &(from, len, title_too) in *pattern {
                for k in from..from + len {
                    gpu_fast[k] ^= 0x33;
                    gpu_slow[k] ^= 0x33;
                    if title_too {
                        title_written[k] = gpu_slow[k] ^ 0x5c;
                    }
                }
            }
            // SAFETY: both title windows fit inside their committed `PAGE`s.
            unsafe {
                std::ptr::copy_nonoverlapping(title_untouched.as_ptr(), w_fast as *mut u8, PAGE);
                std::ptr::copy_nonoverlapping(title_written.as_ptr(), w_slow as *mut u8, PAGE);
            }
            let (mut host_fast, mut host_slow) = (gpu_fast.clone(), gpu_slow.clone());
            let (mut before_fast, mut before_slow) = (old.clone(), old.clone());
            let written_fast = shadow_fast.write_gpu_runs(
                w_fast,
                &mut host_fast,
                &mut before_fast,
                &title_untouched,
                &mut || crate::watch::writing(w_fast, PAGE),
            );
            let written_slow = shadow_slow.write_gpu_runs(
                w_slow,
                &mut host_slow,
                &mut before_slow,
                &title_written,
                &mut || crate::watch::writing(w_slow, PAGE),
            );
            // The scalar three-way merge, byte for byte: a byte the title
            // wrote keeps the title's, else the GPU's goes back; written are
            // only the bytes the GPU changed and the title left alone.
            let reference = |gpu: &[u8], title: &[u8]| {
                let mut merged = gpu.to_vec();
                let mut written = 0;
                for i in 0..PAGE {
                    if title[i] != old[i] {
                        merged[i] = title[i];
                    } else if gpu[i] != old[i] {
                        written += 1;
                    }
                }
                (merged, written)
            };
            let (merged_fast, expected_fast) = reference(&gpu_fast, &title_untouched);
            let (merged_slow, expected_slow) = reference(&gpu_slow, &title_written);
            assert_eq!(host_fast, merged_fast, "pattern {p}: fast-path merge");
            assert_eq!(host_slow, merged_slow, "pattern {p}: dword-run merge");
            assert_eq!(written_fast, expected_fast, "pattern {p}: fast path");
            assert_eq!(written_slow, expected_slow, "pattern {p}: dword run");
            assert_eq!(before_fast, host_fast, "pattern {p}: fast preimage");
            assert_eq!(before_slow, host_slow, "pattern {p}: merged preimage");
            assert_eq!(title(w_fast, PAGE), merged_fast, "pattern {p}: title");
            assert_eq!(title(w_slow, PAGE), merged_slow, "pattern {p}: title");
        }

        unregister(0x5eed_1101, w_fast as u64);
        unregister(0x5eed_1102, w_slow as u64);
    }

    #[test]
    fn mark_current_batches_contiguous_runs_and_handles_mismatches() {
        let test = "shadow::tests::mark_current_batches_contiguous_runs_and_handles_mismatches";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        // 20 write-watched pages > MAX_BATCH (16): exercises multi-batch runs,
        // fallback per page on a mismatching page inside the first batch, and tail batch.
        const COUNT: usize = 20;
        let window = watched(COUNT * PAGE);
        register(0x5eed_1005, window as u64, (COUNT * PAGE) as u64);
        let shadow = find(window as u64, (COUNT * PAGE) as u64).unwrap();
        assert_eq!(shadow.update(window, COUNT * PAGE), COUNT * PAGE);

        // Simulate matching host & title updates across all 20 pages, plus a
        // mismatching page 10 that must remain stale after mark_current.
        shadow.set_host(window, COUNT * PAGE, 0x22);
        set_title(window, COUNT * PAGE, 0x22);
        set_title(window + 10 * PAGE, 16, 0x99);
        let base_page = window / PAGE;
        let pages: Vec<usize> = (base_page..base_page + COUNT).collect();
        shadow.mark_current(&pages);

        assert!(!shadow.stale(window, window + 10 * PAGE));
        assert!(shadow.stale(window + 10 * PAGE, window + 11 * PAGE));
        assert!(!shadow.stale(window + 11 * PAGE, window + COUNT * PAGE));

        unregister(0x5eed_1005, window as u64);
    }

    #[test]
    fn stale_polled_matches_stale_after_poll_merged() {
        let test = "shadow::tests::stale_polled_matches_stale_after_poll_merged";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let window = watched(2 * PAGE);
        register(0x5eed_1003, window as u64, (2 * PAGE) as u64);
        let shadow = find(window as u64, PAGE as u64).unwrap();
        assert_eq!(shadow.update(window, 2 * PAGE), 2 * PAGE);

        let p0 = window / PAGE;
        let (polled, unwatched) = crate::watch::poll_merged(&[(p0, p0 + 2)]);
        assert_ne!(polled, 0);
        assert!(unwatched.is_empty());
        assert!(!shadow.stale_polled(window, window + 2 * PAGE));
        assert!(!shadow.stale(window, window + 2 * PAGE));

        // SAFETY: `window` is a committed writable allocation of `2 * PAGE` bytes.
        unsafe { ((window + PAGE + 128) as *mut u8).write_volatile(0x7e) };
        let (polled, unwatched) = crate::watch::poll_merged(&[(p0, p0 + 2)]);
        assert_ne!(polled, 0);
        assert!(unwatched.is_empty());
        assert!(!shadow.stale_polled(window, window + PAGE));
        assert!(shadow.stale_polled(window + PAGE, window + 2 * PAGE));
        assert!(shadow.stale(window + PAGE, window + 2 * PAGE));

        unregister(0x5eed_1003, window as u64);
    }

    #[test]
    fn wide_copy_back_skips_clean_words_and_matches_sequential() {
        let test = "shadow::tests::wide_copy_back_skips_clean_words_and_matches_sequential";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 260 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_a5a5;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);

        let id_wide = submission();
        let id_seq = submission();
        shadow_wide.writing(id_wide, base_wide, total_len);
        shadow_seq.writing(id_seq, base_seq, total_len);

        // Dirty pieces in word 0 and word 4, leaving words 1..=3 completely clean.
        for &(off, len, byte) in &[
            (PAGE + 0x40, 24usize, 0xa1u8),
            (257 * PAGE + 0x100, 48, 0xb2),
            (259 * PAGE + 0x200, 32, 0xc3),
        ] {
            shadow_wide.set_host(base_wide + off, len, byte);
            shadow_seq.set_host(base_seq + off, len, byte);
        }
        set_title(base_wide + 257 * PAGE + 0x110, 8, 0x7d);
        set_title(base_seq + 257 * PAGE + 0x110, 8, 0x7d);

        let range_wide = [(shadow_wide.clone(), base_wide, total_len)];
        let found = find_pieces(id_wide, &range_wide);
        assert_eq!(found.words.len(), 5);
        assert_eq!(found.words[0].load(Ordering::Relaxed), 1 << 1);
        assert_eq!(found.words[1].load(Ordering::Relaxed), 0);
        assert_eq!(found.words[2].load(Ordering::Relaxed), 0);
        assert_eq!(found.words[3].load(Ordering::Relaxed), 0);
        assert_eq!(found.words[4].load(Ordering::Relaxed), (1 << 1) | (1 << 3));

        let written_wide = copy_back_all_with(id_wide, &range_wide, true);
        let written_seq =
            copy_back_all_with(id_seq, &[(shadow_seq.clone(), base_seq, total_len)], false);
        assert_eq!(written_wide, written_seq);
        assert_eq!(title(base_wide, total_len), title(base_seq, total_len));
        assert_eq!(
            shadow_wide.host_bytes(base_wide, total_len),
            shadow_seq.host_bytes(base_seq, total_len)
        );
        assert!(shadow_wide.busy().iter().all(|b| b.submission != id_wide));
    }

    #[test]
    fn wide_copy_back_handles_unaligned_ranges_across_page_and_word_boundaries() {
        let test = "shadow::tests::wide_copy_back_handles_unaligned_ranges_across_page_and_word_boundaries";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 70 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x045d_9f3b) ^ 0x33cc_55aa;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);

        let addr_off = 123usize;
        let range_len = 66 * PAGE + 456;
        let id_wide = submission();
        let id_seq = submission();
        shadow_wide.writing(id_wide, base_wide + addr_off, range_len);
        shadow_seq.writing(id_seq, base_seq + addr_off, range_len);

        // Piece 0 (unaligned start), pieces 63..=64 (across u64 word boundary),
        // and piece 66 (unaligned end).
        for &(off, len, byte) in &[
            (addr_off + 17, 11usize, 0x41u8),
            (64 * PAGE - 8, 16, 0x52),
            (addr_off + 66 * PAGE + 200, 19, 0x63),
        ] {
            shadow_wide.set_host(base_wide + off, len, byte);
            shadow_seq.set_host(base_seq + off, len, byte);
        }
        set_title(base_wide + 64 * PAGE, 4, 0x99);
        set_title(base_seq + 64 * PAGE, 4, 0x99);

        let written_wide = copy_back_all_with(
            id_wide,
            &[(shadow_wide.clone(), base_wide + addr_off, range_len)],
            true,
        );
        let written_seq = copy_back_all_with(
            id_seq,
            &[(shadow_seq.clone(), base_seq + addr_off, range_len)],
            false,
        );
        assert_eq!(written_wide, written_seq);
        assert_eq!(title(base_wide, total_len), title(base_seq, total_len));
        assert_eq!(
            shadow_wide.host_bytes(base_wide, total_len),
            shadow_seq.host_bytes(base_seq, total_len)
        );
    }

    #[test]
    fn wide_copy_back_dense_run_exceeding_run_matches_sequential() {
        let test = "shadow::tests::wide_copy_back_dense_run_exceeding_run_matches_sequential";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 24 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x27d4_eb2d) ^ 0x1122_3344;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);

        let addr_off = 333usize;
        let range_len = 22 * PAGE + 777;
        let id_wide = submission();
        let id_seq = submission();
        shadow_wide.writing(id_wide, base_wide + addr_off, range_len);
        shadow_seq.writing(id_seq, base_seq + addr_off, range_len);

        // 20 consecutive dirty pieces (> RUN = 16 * PIECE).
        for p in 0..20 {
            let off = addr_off + p * PAGE + 64;
            let byte = (0x80 + p) as u8;
            shadow_wide.set_host(base_wide + off, 32, byte);
            shadow_seq.set_host(base_seq + off, 32, byte);
        }
        set_title(base_wide + addr_off + 17 * PAGE + 72, 8, 0xef);
        set_title(base_seq + addr_off + 17 * PAGE + 72, 8, 0xef);

        let written_wide = copy_back_all_with(
            id_wide,
            &[(shadow_wide.clone(), base_wide + addr_off, range_len)],
            true,
        );
        let written_seq = copy_back_all_with(
            id_seq,
            &[(shadow_seq.clone(), base_seq + addr_off, range_len)],
            false,
        );
        assert_eq!(written_wide, written_seq);
        assert_eq!(title(base_wide, total_len), title(base_seq, total_len));
        assert_eq!(
            shadow_wide.host_bytes(base_wide, total_len),
            shadow_seq.host_bytes(base_seq, total_len)
        );
    }

    /// One big range on its own ([`copy_back_one`]): wide, it finds its
    /// dirty pieces on the worker pool and lands only them; sequentially it
    /// compares piece by piece as it lands. Both agree on what they write,
    /// on title memory, and on the copy.
    #[test]
    fn copy_back_one_wide_matches_sequential_on_a_big_range() {
        let test = "shadow::tests::copy_back_one_wide_matches_sequential_on_a_big_range";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 9 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x5a5a_c0de;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);

        let (id_wide, id_seq) = (submission(), submission());
        shadow_wide.writing(id_wide, base_wide, total_len);
        shadow_seq.writing(id_seq, base_seq, total_len);
        // Dirty pieces at the edges and across pages; the title writes in
        // two of them meanwhile.
        for &(off, len, byte) in &[
            (0x40, 24usize, 0x21u8),
            (PAGE + 0x100, 48, 0x32),
            (3 * PAGE + PAGE / 2, 64, 0x43),
            (7 * PAGE + 0x200, 32, 0x54),
            (total_len - 0x30, 16, 0x65),
        ] {
            shadow_wide.set_host(base_wide + off, len, byte);
            shadow_seq.set_host(base_seq + off, len, byte);
        }
        set_title(base_wide + PAGE + 0x110, 8, 0x7d);
        set_title(base_seq + PAGE + 0x110, 8, 0x7d);
        set_title(base_wide + 3 * PAGE + PAGE / 2 + 8, 8, 0x6e);
        set_title(base_seq + 3 * PAGE + PAGE / 2 + 8, 8, 0x6e);

        let written_wide = copy_back_one(id_wide, &shadow_wide, base_wide, total_len, true);
        let written_seq = copy_back_one(id_seq, &shadow_seq, base_seq, total_len, false);
        assert_eq!(written_wide, written_seq);
        assert!(written_wide > 0);
        assert_eq!(title(base_wide, total_len), title(base_seq, total_len));
        assert_eq!(
            shadow_wide.host_bytes(base_wide, total_len),
            shadow_seq.host_bytes(base_seq, total_len)
        );
        assert!(shadow_wide.busy().iter().all(|b| b.submission != id_wide));
    }

    /// [`copy_back_one`] of a range whose submission took no snapshot (the
    /// snapshot is gone, or the range was never declared): it lands nothing,
    /// wide or not.
    #[test]
    fn copy_back_one_without_a_snapshot_writes_nothing() {
        let test = "shadow::tests::copy_back_one_without_a_snapshot_writes_nothing";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 5 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x1dea_6612;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);
        shadow_wide.set_host(base_wide + 0x40, 32, 0x9a);
        shadow_seq.set_host(base_seq + 0x40, 32, 0x9a);

        let (id_wide, id_seq) = (submission(), submission());
        assert_eq!(
            copy_back_one(id_wide, &shadow_wide, base_wide, total_len, true),
            0
        );
        assert_eq!(
            copy_back_one(id_seq, &shadow_seq, base_seq, total_len, false),
            0
        );
    }

    #[test]
    fn wide_fill_preserves_unaligned_edges_across_chunks() {
        let test = "shadow::tests::wide_fill_preserves_unaligned_edges_across_chunks";
        alone_with(test, &[("XTP_WIDE", "1")], || {
            let n = (1 << 20) + 37;
            let src: Vec<u8> = (0..n + 5).map(|i| (i % 251) as u8).collect();
            let mut dst = vec![0xfe; n + 2];
            // SAFETY: the source and destination are disjoint live allocations.
            unsafe { fill_upload(dst.as_mut_ptr().add(1), src.as_ptr() as usize + 5, n) };
            assert_eq!(dst[1..=n], src[5..]);
            assert_eq!((dst[0], dst[n + 1]), (0xfe, 0xfe));
        });
    }

    #[test]
    fn wide_refresh_copy_matches_sequential_across_large_unaligned_range() {
        let test =
            "shadow::tests::wide_refresh_copy_matches_sequential_across_large_unaligned_range";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = (1 << 20) + 17 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x55aa_1234;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;

        let from_off = 333usize;
        let to_off = (1 << 20) + 9 * PAGE + 777;
        let copied_wide = shadow_wide.copy_with(base_wide + from_off, base_wide + to_off, true);
        let copied_seq = shadow_seq.copy_with(base_seq + from_off, base_seq + to_off, false);
        assert_eq!(copied_wide, to_off - from_off);
        assert_eq!(copied_wide, copied_seq);
        assert_eq!(
            shadow_wide.host_bytes(base_wide, total_len),
            shadow_seq.host_bytes(base_seq, total_len)
        );
    }

    #[test]
    fn wide_snapshot_versioned_and_unversioned_match_sequential() {
        let test = "shadow::tests::wide_snapshot_versioned_and_unversioned_match_sequential";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = (1 << 20) + 32 * PAGE;
        let buf = crate::testgpu::TitleBuffer::new(total_len);
        buf.set_words(|i| (i as u32).wrapping_mul(0x85eb_ca6b) ^ 0x0f0f_a5a5);
        let shadow = buf.shadow();
        let base = buf.address() as usize;
        assert_eq!(shadow.update(base, total_len), total_len);

        let a = 517usize;
        let b = total_len - 123;
        if shadow.versions.is_empty() {
            let mut m_wide = Mirror::new(total_len);
            let mut m_seq = Mirror::new(total_len);
            let bytes_wide = shadow.snapshot_gap(&mut m_wide, a, b, true);
            let bytes_seq = shadow.snapshot_gap(&mut m_seq, a, b, false);
            assert_eq!(bytes_wide, b - a);
            assert_eq!(bytes_wide, bytes_seq);
            assert_eq!(m_wide.bytes[..], m_seq.bytes[..]);
            return;
        }

        // With read-watch versions active, verify both coalesced runs and sparse dirty pages.
        let mut m_wide = Mirror::new(total_len);
        let mut m_seq = Mirror::new(total_len);
        let page_count = shadow.versions.len();
        m_wide.versions.resize(page_count, 0);
        m_seq.versions.resize(page_count, 0);
        // Mark dense chunk-crossing runs and sparse tail pages as stale.
        for p in (2..135).chain([160, 200, page_count - 2]) {
            if p < page_count {
                shadow.versions[p].fetch_add(1, Ordering::AcqRel);
            }
        }
        // Force an empty unversioned copy comparison via identical version arrays except marked pages.
        let bytes_wide = shadow.snapshot_gap(&mut m_wide, a, b, true);
        let bytes_seq = shadow.snapshot_gap(&mut m_seq, a, b, false);
        assert_eq!(bytes_wide, bytes_seq);
        assert!(bytes_wide > 0);
        assert_eq!(m_wide.bytes[..], m_seq.bytes[..]);
    }

    /// Two submissions in flight over the same copy: the later one's
    /// copy-back uses its own snapshot, keeps the bytes the first one
    /// landed (the title wins where it already moved) and does not land
    /// the same pieces twice — the chunk scan has to find the copied
    /// submission's entry among the snapshots still live.
    #[test]
    fn copy_back_of_a_later_submission_uses_its_own_snapshot() {
        let test = "shadow::tests::copy_back_of_a_later_submission_uses_its_own_snapshot";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 4 * PAGE;
        let buf = crate::testgpu::TitleBuffer::new(total_len);
        let shadow = buf.shadow();
        let base = buf.address() as usize;
        assert_eq!(shadow.update(base, total_len), total_len);
        // Two submissions in flight, each with a live snapshot of the copy.
        let first = submission();
        shadow.writing(first, base, total_len);
        let second = submission();
        shadow.writing(second, base, total_len);
        assert_eq!(shadow.snapshots(), 2);
        // The first submission's shaders write a piece: the copy-back lands
        // it from its own snapshot.
        shadow.set_host(base + PAGE, 8, 0x11);
        assert!(copy_back_all(first, &[(shadow.clone(), base, total_len)]) > 0);
        assert_eq!(shadow.host_bytes(base + PAGE, 8), [0x11u8; 8]);
        // The second's shaders write another piece. Its snapshot predates
        // the first's landed bytes: those must not be written back again —
        // the title wins where it already moved.
        shadow.set_host(base + 2 * PAGE, 8, 0x22);
        assert!(copy_back_all(second, &[(shadow.clone(), base, total_len)]) > 0);
        assert_eq!(shadow.host_bytes(base + PAGE, 8), [0x11u8; 8]);
        assert_eq!(shadow.host_bytes(base + 2 * PAGE, 8), [0x22u8; 8]);
        assert_eq!(title(base + PAGE, 8), [0x11u8; 8]);
        assert_eq!(title(base + 2 * PAGE, 8), [0x22u8; 8]);
    }

    #[test]
    fn wide_copy_back_sub_word_chunks_join_into_word_bitset() {
        let test = "shadow::tests::wide_copy_back_sub_word_chunks_join_into_word_bitset";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 64 * PAGE;
        let buf_wide = crate::testgpu::TitleBuffer::new(total_len);
        let buf_seq = crate::testgpu::TitleBuffer::new(total_len);
        let pattern = |i: usize| (i as u32).wrapping_mul(0x9e37_79b9) ^ 0x55aa_1122;
        buf_wide.set_words(pattern);
        buf_seq.set_words(pattern);
        let shadow_wide = buf_wide.shadow();
        let shadow_seq = buf_seq.shadow();
        let base_wide = buf_wide.address() as usize;
        let base_seq = buf_seq.address() as usize;
        assert_eq!(shadow_wide.update(base_wide, total_len), total_len);
        assert_eq!(shadow_seq.update(base_seq, total_len), total_len);

        let id_wide = submission();
        let id_seq = submission();
        shadow_wide.writing(id_wide, base_wide, total_len);
        shadow_seq.writing(id_seq, base_seq, total_len);

        // One dirty piece in chunk 0 (pieces 0..32) and one in chunk 1 (pieces 32..64).
        for &(off, len, byte) in &[
            (3 * PAGE + 0x20, 16usize, 0x3a),
            (45 * PAGE + 0x40, 24, 0x7c),
        ] {
            shadow_wide.set_host(base_wide + off, len, byte);
            shadow_seq.set_host(base_seq + off, len, byte);
        }

        let range_wide = [(shadow_wide.clone(), base_wide, total_len)];
        let found = find_pieces(id_wide, &range_wide);
        assert_eq!(found.words.len(), 1);
        assert_eq!(
            found.words[0].load(Ordering::Relaxed),
            (1u64 << 3) | (1u64 << 45)
        );

        let written_wide = copy_back_all_with(id_wide, &range_wide, true);
        let written_seq =
            copy_back_all_with(id_seq, &[(shadow_seq.clone(), base_seq, total_len)], false);
        assert_eq!(written_wide, written_seq);
        assert_eq!(title(base_wide, total_len), title(base_seq, total_len));
    }

    #[test]
    fn copy_back_only_invalidates_mirror_versions_on_dirty_runs() {
        let test = "shadow::tests::copy_back_only_invalidates_mirror_versions_on_dirty_runs";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 8 * PAGE;
        let buf = crate::testgpu::TitleBuffer::new(total_len);
        let base = buf.address() as usize;
        let (staging, data) = super::host()
            .unwrap()
            .shared_buffer(total_len as u64)
            .unwrap();
        let shadow = Arc::new(Shadow {
            versions: (0..8)
                .map(|_| std::sync::atomic::AtomicU64::new(1))
                .collect(),
            ..Shadow::new(staging, data, 0, base as u64, total_len as u64, None)
        });
        assert_eq!(shadow.update(base, total_len), total_len);

        let initial_versions: Vec<u64> = shadow
            .versions
            .iter()
            .map(|v| v.load(Ordering::Acquire))
            .collect();

        // Clean submission: versions must remain unchanged.
        let id_clean = submission();
        shadow.writing(id_clean, base, total_len);
        assert_eq!(
            copy_back_all_with(id_clean, &[(shadow.clone(), base, total_len)], true),
            0
        );
        let after_clean: Vec<u64> = shadow
            .versions
            .iter()
            .map(|v| v.load(Ordering::Acquire))
            .collect();
        assert_eq!(after_clean, initial_versions);

        // Dirty submission touching only page 2: only page 2's version bumps.
        let id_dirty = submission();
        shadow.writing(id_dirty, base, total_len);
        shadow.set_host(base + 2 * PAGE + 16, 12, 0xab);
        assert_eq!(
            copy_back_all_with(id_dirty, &[(shadow.clone(), base, total_len)], true),
            12
        );
        for (i, v) in shadow.versions.iter().enumerate() {
            if i == 2 {
                assert!(v.load(Ordering::Acquire) > initial_versions[i]);
            } else {
                assert_eq!(v.load(Ordering::Acquire), initial_versions[i]);
            }
        }
    }

    #[test]
    fn snapshot_gap_updates_mirror_versions_so_second_snapshot_skips_clean_pages() {
        let test = "shadow::tests::snapshot_gap_updates_mirror_versions_so_second_snapshot_skips_clean_pages";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let total_len = 4 * PAGE;
        let buf = crate::testgpu::TitleBuffer::new(total_len);
        let base = buf.address() as usize;
        let (staging, data) = super::host()
            .unwrap()
            .shared_buffer(total_len as u64)
            .unwrap();
        let shadow = Arc::new(Shadow {
            versions: (0..4)
                .map(|_| std::sync::atomic::AtomicU64::new(1))
                .collect(),
            ..Shadow::new(staging, data, 0, base as u64, total_len as u64, None)
        });
        assert_eq!(shadow.update(base, total_len), total_len);
        let mut mirror = Mirror::new(total_len);
        let first = shadow.snapshot_gap(&mut mirror, 0, total_len, false);
        assert_eq!(first, total_len);
        let second = shadow.snapshot_gap(&mut mirror, 0, total_len, false);
        assert_eq!(
            second, 0,
            "clean pages should be skipped on second snapshot"
        );
        shadow.invalidate_mirror(base + PAGE, PAGE);
        let third = shadow.snapshot_gap(&mut mirror, 0, total_len, false);
        assert_eq!(third, PAGE, "only the invalidated page should be recopied");
    }

    #[test]
    fn mirror_budget_trims_excess_spare_mirrors_on_recent_copies_down_to_one() {
        let test =
            "shadow::tests::mirror_budget_trims_excess_spare_mirrors_on_recent_copies_down_to_one";
        alone_with(test, &[("XTP_MIRROR_BUDGET_MB", "1")], || {
            let Some(_gpu) = crate::testgpu::device(test) else {
                return;
            };
            let mib = 1 << 20;
            let base = watched(4 * PAGE) as u64;
            register(base as usize, base, mib as u64);
            let recent = find(base, mib as u64).expect("recent buffer copy");
            let secs = now_secs();
            recent.cold_at.store(secs + cold_secs(), Ordering::Relaxed);
            {
                let mut before = recent.before.write().unwrap();
                before.spare.push(Mirror::new(mib));
                before.spare.push(Mirror::new(mib));
            }
            assert_eq!(MIRRORS.load(Ordering::Relaxed), 2 * mib as u64);
            trim_spare_mirrors_to_budget(std::slice::from_ref(&recent), secs);
            assert_eq!(
                recent.before.read().unwrap().spare.len(),
                1,
                "excess spare mirror is trimmed down to 1 even for recently touched copies"
            );
            assert_eq!(MIRRORS.load(Ordering::Relaxed), mib as u64);
        });
    }
}
