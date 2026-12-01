//! Submissions the host GPU may still be running, oldest first, and what is
//! done once each has run: its work (writing what GPU copies and shaders
//! wrote back into title memory, then the bottom-of-pipe writes that tell
//! the title the GPU is done), then the title's fence signals queued behind
//! it. Finished in submission order, one thread at a time.
//!
//! Each submission also names the title memory its GPU work writes (written
//! back when it finishes) and reads (host copies and textures brought up to
//! date for it), so that a later submission's CPU-side steps can find the
//! earlier ones they must wait for ([`Timeline::conflict`]), and so does a
//! page mapping, for the pages it replaces ([`Host::settle_remap`]).
//!
//! Ported from Marvisak/VIctory#595 (wbkepler), as `timeline.rs` there.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use super::Host;

/// Title memory ranges `[from, to)`, sorted and merged.
#[derive(Default)]
pub(crate) struct Ranges(Vec<(usize, usize)>);

impl Ranges {
    pub(crate) fn new(mut ranges: Vec<(usize, usize)>) -> Self {
        ranges.retain(|&(a, b)| a < b);
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (a, b) in ranges {
            match merged.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        Ranges(merged)
    }

    /// Whether `[from, to)` overlaps one of the ranges.
    pub(crate) fn overlaps(&self, from: usize, to: usize) -> bool {
        let i = self.0.partition_point(|&(_, b)| b <= from);
        self.0.get(i).is_some_and(|&(a, _)| a < to)
    }

    /// Whether one of `other`'s ranges overlaps one of these (a search in
    /// these for each of `other`'s: `other` is the short one).
    fn meets(&self, other: &Ranges) -> bool {
        other.0.iter().any(|&(a, b)| self.overlaps(a, b))
    }
}

/// One bit per [`crate::watch::PAGE`] (64 KiB) of title memory, 2^21 pages
/// (a 128 GiB span) before addresses fold onto the last bit: a summary of
/// what the submissions in flight write or read, so the tens of thousands
/// of hazard checks a frame make settle most ranges without the entries
/// lock and the search of every entry. A bit is a conservative yes, set
/// while any entry in flight covers the page and cleared only once none
/// does: a clear bit settles the question, a set one falls back to the
/// exact search under the lock.
const SUMMARY_SHIFT: u32 = crate::watch::PAGE.trailing_zeros();
const SUMMARY_PAGES: usize = 1 << 21;
const SUMMARY_LAST_PAGE: usize = SUMMARY_PAGES - 1;

/// The byte range a folded page stands for: past the summary's span, every
/// address shares the last page.
fn page_bytes(page: usize) -> (usize, usize) {
    (
        page << SUMMARY_SHIFT,
        if page == SUMMARY_LAST_PAGE {
            usize::MAX
        } else {
            (page + 1) << SUMMARY_SHIFT
        },
    )
}

fn page_of(at: usize) -> usize {
    (at >> SUMMARY_SHIFT).min(SUMMARY_LAST_PAGE)
}

/// The mask of bits `b0..=b1` of one word.
fn span_mask(b0: u32, b1: u32) -> u64 {
    let bits = b1 - b0 + 1;
    if bits == 64 {
        u64::MAX
    } else {
        ((1u64 << bits) - 1) << b0
    }
}

/// Runs `(word, mask)` over the words covering the (already folded) pages
/// `first..=last`; a `false` from `f` stops it.
fn for_words(first: usize, last: usize, mut f: impl FnMut(usize, u64) -> bool) {
    let (w0, b0) = (first / 64, (first % 64) as u32);
    let (w1, b1) = (last / 64, (last % 64) as u32);
    if w0 == w1 {
        f(w0, span_mask(b0, b1));
        return;
    }
    if !f(w0, u64::MAX << b0) {
        return;
    }
    for w in w0 + 1..w1 {
        if !f(w, u64::MAX) {
            return;
        }
    }
    f(w1, u64::MAX >> (63 - b1));
}

struct Bits(Box<[AtomicU64]>);

impl Bits {
    fn new() -> Self {
        Bits(Box::new([const { AtomicU64::new(0) }; SUMMARY_PAGES / 64]))
    }

    fn mark(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (first, last) = (page_of(from), page_of(to - 1));
        for_words(first, last, |w, mask| {
            self.0[w].fetch_or(mask, Ordering::Release);
            true
        });
    }

    fn clear(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let (first, last) = (page_of(from), page_of(to - 1));
        for_words(first, last, |w, mask| {
            self.0[w].fetch_and(!mask, Ordering::Release);
            true
        });
    }

    fn clear_page(&self, page: usize) {
        self.0[page / 64].fetch_and(!(1 << (page % 64)), Ordering::Release);
    }

    /// Whether any page of `[from, to)` is set.
    fn any(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        let (first, last) = (page_of(from), page_of(to - 1));
        let mut found = false;
        for_words(first, last, |w, mask| {
            found = self.0[w].load(Ordering::Acquire) & mask != 0;
            !found
        });
        found
    }
}

/// The pages the submissions in flight write and read, both summaries
/// changed only with the entries lock held (a query may read them beside
/// it: a missed fresh bit is a check that was not ordered after that push).
struct Summary {
    writes: Bits,
    reads: Bits,
}

type Signal = Box<dyn FnOnce() + Send>;

/// Why a refresh waits for a submission in flight
/// ([`Timeline::refresh_conflict_why`]), for the diagnostics' count of
/// refresh waits by reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefreshWait {
    /// Its bottom-of-pipe writes (labels) overlap the range.
    Labels,
    /// Its shaders or copies write the range through another host copy.
    Other,
    /// They write it through this copy, over pages the title wrote since.
    Same,
    /// A queued CBV copy of it reads this copy's bytes the title wrote.
    Cbv,
    /// An upload to a copy on the card reads the range
    /// (`Shadow::card_upload_conflict`).
    Upload,
    /// [`RefreshWait::Same`] for a copy on the card (told by the caller).
    SameCard,
}

/// The title memory a submission's GPU work touches.
#[derive(Default)]
pub(crate) struct Touches {
    /// What its shaders write through host copies: the host copy (by
    /// address) and the range.
    pub(crate) shaders: Vec<(usize, usize, usize)>,
    /// What its buffer copies write through host copies, likewise.
    pub(crate) copies: Vec<(usize, usize, usize)>,
    /// What its bottom-of-pipe writes write.
    pub(crate) labels: Vec<(usize, usize)>,
    /// What it reads (host copies and textures brought up to date for it).
    pub(crate) reads: Vec<(usize, usize)>,
    /// Ranges read by GPU copies into CBV memory, keyed by source shadow.
    pub(crate) cbv_reads: HashMap<usize, Vec<(usize, usize)>>,
    /// Texture staging buffers (by address) its GPU copies read.
    pub(crate) staging: HashSet<usize>,
}

struct Entry<W> {
    /// The host fence value the submission signals.
    value: u64,
    /// Everything it writes, through host copies and by labels.
    writes: Ranges,
    labels: Ranges,
    shaders: Vec<(usize, usize, usize)>,
    copies: Vec<(usize, usize, usize)>,
    reads: Ranges,
    cbv_reads: HashMap<usize, Ranges>,
    staging: HashSet<usize>,
    /// Title fence signals the title queued after it.
    signals: Vec<Signal>,
    /// Taken while it is being finished.
    work: Option<W>,
}

pub(crate) struct Timeline<W> {
    entries: Mutex<VecDeque<Entry<W>>>,
    added: Condvar,
    /// Held while submissions are finished: in order, by one thread.
    finishing: Mutex<()>,
    /// The pages the entries in flight write and read (made on the first
    /// push).
    bits: OnceLock<Box<Summary>>,
    /// Entries with queued CBV reads (for [`Timeline::refresh_conflict`]).
    cbv: AtomicUsize,
    /// Entries naming texture staging buffers (for
    /// [`Timeline::staging_conflict`]).
    staging: AtomicUsize,
    /// Submissions whose finishing began, and those finished: equal while
    /// none is being finished ([`Timeline::quiet`]).
    taken: AtomicU64,
    done: AtomicU64,
}

impl<W> Timeline<W> {
    pub(crate) const fn new() -> Self {
        Timeline {
            entries: Mutex::new(VecDeque::new()),
            added: Condvar::new(),
            finishing: Mutex::new(()),
            bits: OnceLock::new(),
            cbv: AtomicUsize::new(0),
            staging: AtomicUsize::new(0),
            taken: AtomicU64::new(0),
            done: AtomicU64::new(0),
        }
    }

    /// While no submission is being finished, the number of those whose
    /// finishing began: a check made between two equal answers saw no
    /// copy-back run (`Shadow::holds_title`). `None` while one runs.
    pub(crate) fn quiet(&self) -> Option<u64> {
        let taken = self.taken.load(Ordering::Acquire);
        (self.done.load(Ordering::Acquire) == taken).then_some(taken)
    }

    /// The summaries, made on the first push.
    fn summary(&self) -> &Summary {
        self.bits.get_or_init(|| {
            Box::new(Summary {
                writes: Bits::new(),
                reads: Bits::new(),
            })
        })
    }

    /// Marks what an entry (about to be pushed) writes and reads.
    fn mark(&self, entry: &Entry<W>) {
        let summary = self.summary();
        for &(from, to) in &entry.writes.0 {
            summary.writes.mark(from, to);
        }
        for &(from, to) in &entry.reads.0 {
            summary.reads.mark(from, to);
        }
    }

    /// Takes a popped entry's pages off the summaries: the bits no entry
    /// left in flight covers. Caller holds the entries lock.
    fn unmark(&self, done: &Entry<W>, remaining: &VecDeque<Entry<W>>) {
        if !done.cbv_reads.is_empty() {
            self.cbv.fetch_sub(1, Ordering::Release);
        }
        if !done.staging.is_empty() {
            self.staging.fetch_sub(1, Ordering::Release);
        }
        if done.writes.0.is_empty() && done.reads.0.is_empty() {
            return;
        }
        let Some(summary) = self.bits.get() else {
            return;
        };
        self.unmark_side(&done.writes.0, &summary.writes, remaining, |e| &e.writes);
        self.unmark_side(&done.reads.0, &summary.reads, remaining, |e| &e.reads);
    }

    fn unmark_side(
        &self,
        ranges: &[(usize, usize)],
        bits: &Bits,
        remaining: &VecDeque<Entry<W>>,
        side: impl Fn(&Entry<W>) -> &Ranges,
    ) {
        if remaining.is_empty() {
            for &(from, to) in ranges {
                let (first, last) = (page_of(from), page_of(to - 1));
                bits.clear(first << SUMMARY_SHIFT, page_bytes(last).1);
            }
            return;
        }
        let mut touching: Vec<&Entry<W>> = Vec::with_capacity(remaining.len());
        for &(from, to) in ranges {
            let (first, last) = (page_of(from), page_of(to - 1));
            // The entries left in flight that touch the pages the range
            // folds onto: usually none, and the bits go in one go.
            touching.clear();
            touching.extend(
                remaining
                    .iter()
                    .filter(|e| side(e).overlaps(first << SUMMARY_SHIFT, page_bytes(last).1)),
            );
            if touching.is_empty() {
                bits.clear(first << SUMMARY_SHIFT, page_bytes(last).1);
                continue;
            }
            for page in first..=last {
                let (a, b) = page_bytes(page);
                if !touching.iter().any(|e| side(e).overlaps(a, b)) {
                    bits.clear_page(page);
                }
            }
        }
    }

    fn entries(&self) -> MutexGuard<'_, VecDeque<Entry<W>>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A submission that signals `value` (higher than any before it), the
    /// title memory its GPU work touches, and its work once it ran.
    pub(crate) fn push(&self, value: u64, touches: Touches, work: W) {
        let Touches {
            shaders,
            copies,
            labels,
            reads,
            cbv_reads,
            staging,
        } = touches;
        let writes = shaders
            .iter()
            .chain(&copies)
            .map(|&(_, a, b)| (a, b))
            .chain(labels.iter().copied());
        let entry = Entry {
            value,
            writes: Ranges::new(writes.collect()),
            labels: Ranges::new(labels),
            shaders,
            copies,
            reads: Ranges::new(reads),
            cbv_reads: cbv_reads
                .into_iter()
                .map(|(c, ranges)| (c, Ranges::new(ranges)))
                .collect(),
            staging,
            signals: Vec::new(),
            work: Some(work),
        };
        {
            let mut entries = self.entries();
            if !entry.cbv_reads.is_empty() {
                self.cbv.fetch_add(1, Ordering::Release);
            }
            if !entry.staging.is_empty() {
                self.staging.fetch_add(1, Ordering::Release);
            }
            self.mark(&entry);
            entries.push_back(entry);
        }
        self.added.notify_all();
    }

    /// Submissions not finished yet.
    pub(crate) fn len(&self) -> usize {
        self.entries().len()
    }

    /// The values of the oldest and newest submissions not finished yet.
    pub(crate) fn span(&self) -> Option<(u64, u64)> {
        let entries = self.entries();
        Some((entries.front()?.value, entries.back()?.value))
    }

    /// Runs `signal` once every submission pushed so far has finished: now
    /// if none is left.
    pub(crate) fn after(&self, signal: impl FnOnce() + Send + 'static) {
        let mut entries = self.entries();
        match entries.back_mut() {
            Some(last) => last.signals.push(Box::new(signal)),
            // Under the lock, so it stays behind signals still running.
            None => signal(),
        }
    }

    /// The newest submission not finished yet whose GPU work writes
    /// `[from, to)`, or (with `writing`, for a step that writes it) reads
    /// it.
    pub(crate) fn conflict(&self, from: usize, to: usize, writing: bool) -> Option<u64> {
        if from >= to {
            return None;
        }
        // Nothing in flight touches these pages: settled without the lock
        // (the summary only says yes, never no).
        let summary = self.bits.get()?;
        if !summary.writes.any(from, to) && !(writing && summary.reads.any(from, to)) {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .find(|e| e.writes.overlaps(from, to) || writing && e.reads.overlaps(from, to))
            .map(|e| e.value)
    }

    /// A host copy with a pending GPU write overlapping this input. Its
    /// identity is a recording hint only. Submission-time refresh still
    /// resolves other writers, labels and intervening title writes.
    pub(super) fn fill_writer(&self, from: usize, to: usize) -> Option<usize> {
        if from >= to {
            return None;
        }
        if !self.bits.get()?.writes.any(from, to) {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .filter(|entry| entry.writes.overlaps(from, to))
            .flat_map(|entry| entry.shaders.iter().chain(&entry.copies))
            .find(|&&(_, a, b)| a < to && from < b)
            .map(|&(copy, ..)| copy)
    }

    /// For title memory `pages` about to show other pages (a page
    /// mapping): the newest submission not finished yet whose GPU work
    /// touches them, writing or reading them, as for a step that writes
    /// them ([`Timeline::conflict`]); and the newest that writes them.
    pub(crate) fn remap_conflict(&self, pages: &Ranges) -> (Option<u64>, Option<u64>) {
        // Page mappings are made of whole pages: when nothing in flight
        // touches any of them, the summary says so at once.
        if let Some(summary) = self.bits.get()
            && let (Some(&(first, _)), Some(&(_, last))) = (pages.0.first(), pages.0.last())
            && !summary.writes.any(first, last)
            && !summary.reads.any(first, last)
        {
            return (None, None);
        }
        let mut touched = None;
        for e in self.entries().iter().rev() {
            if e.writes.meets(pages) {
                return (touched.or(Some(e.value)), Some(e.value));
            }
            if touched.is_none() && e.reads.meets(pages) {
                touched = Some(e.value);
            }
        }
        (touched, None)
    }

    /// The newest submission not finished yet whose shaders write
    /// `[from, to)` through the host copy `copy`: what it writes back is
    /// told from a snapshot of the copy, which a later GPU write to the
    /// range would confuse.
    pub(crate) fn shader_conflict(&self, copy: usize, from: usize, to: usize) -> Option<u64> {
        if from >= to {
            return None;
        }
        if !self.bits.get()?.writes.any(from, to) {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .find(|e| {
                e.writes.overlaps(from, to)
                    && e.shaders
                        .iter()
                        .any(|&(c, a, b)| c == copy && a < to && b > from)
            })
            .map(|e| e.value)
    }

    /// The newest submission not finished yet writing `[from, to)` other
    /// than through the host copy `copy`: by bottom-of-pipe labels, or
    /// through another copy (`Batch::gpu_write`).
    pub(crate) fn foreign_conflict(&self, copy: usize, from: usize, to: usize) -> Option<u64> {
        if from >= to || !self.bits.get()?.writes.any(from, to) {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .find(|e| {
                e.labels.overlaps(from, to)
                    || e.shaders
                        .iter()
                        .chain(&e.copies)
                        .any(|&(c, a, b)| c != copy && a < to && from < b)
            })
            .map(|e| e.value)
    }

    /// The newest submission not finished yet whose shaders or GPU copies
    /// write `[from, to)` through the host copy `copy`: card-backed copies
    /// share `Card::after` across submissions at 64 KiB piece granularity.
    pub(crate) fn copy_piece_conflict(&self, copy: usize, from: usize, to: usize) -> Option<u64> {
        if from >= to {
            return None;
        }
        if !self.bits.get()?.writes.any(from, to) {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .find(|e| {
                e.shaders
                    .iter()
                    .chain(&e.copies)
                    .any(|&(c, a, b)| c == copy && a < to && b > from)
            })
            .map(|e| e.value)
    }

    /// The newest submission not finished yet whose GPU copies read the
    /// texture staging buffer `staging` (by address). Settled without the
    /// entries lock while no entry in flight names one (the counter only
    /// says yes, never no, as the page summaries do).
    pub(crate) fn staging_conflict(&self, staging: usize) -> Option<u64> {
        if self.staging.load(Ordering::Acquire) == 0 {
            return None;
        }
        self.entries()
            .iter()
            .rev()
            .find(|e| e.staging.contains(&staging))
            .map(|e| e.value)
    }

    /// For a refresh of `[from, to)` through the host copy `copy`: the
    /// newest submission not finished yet it must wait for. One whose
    /// bottom-of-pipe writes overlap the range counts, and so does one whose
    /// shaders or copies write it through another host copy; one that
    /// writes it through this copy counts only if `stale` says the title
    /// wrote some of the overlap since the copy took it. Otherwise the copy
    /// already holds what the refresh would bring, and the GPU's writes
    /// reach it in queue order. A dirty refresh also waits for queued CBV
    /// copies still reading the affected bytes of this shadow.
    #[cfg(test)]
    pub(crate) fn refresh_conflict(
        &self,
        copy: usize,
        from: usize,
        to: usize,
        stale: impl Fn(usize, usize) -> bool,
    ) -> Option<u64> {
        self.refresh_conflict_above(copy, from, to, None, stale)
    }

    /// Like [`Timeline::refresh_conflict`], ignoring entries at or below `above`.
    #[cfg(test)]
    pub(crate) fn refresh_conflict_above(
        &self,
        copy: usize,
        from: usize,
        to: usize,
        above: Option<u64>,
        stale: impl Fn(usize, usize) -> bool,
    ) -> Option<u64> {
        self.refresh_conflict_why(copy, from, to, above, stale)
            .map(|(value, _)| value)
    }

    /// [`Timeline::refresh_conflict_above`], with why the refresh waits.
    pub(crate) fn refresh_conflict_why(
        &self,
        copy: usize,
        from: usize,
        to: usize,
        above: Option<u64>,
        stale: impl Fn(usize, usize) -> bool,
    ) -> Option<(u64, RefreshWait)> {
        if from >= to {
            return None;
        }
        // A refresh waits only for a write in flight over the range (the
        // summary says whether any could) or a queued CBV copy still
        // reading its shadow.
        if !self.bits.get()?.writes.any(from, to) && self.cbv.load(Ordering::Acquire) == 0 {
            return None;
        }
        let (mut must, mut parts) = (None, Vec::new());
        // Entries are ordered oldest-first (`value` strictly increasing), so
        // walking newest-first lets us stop as soon as we reach `above` or an
        // unconditional `must`, and keeps `parts` ordered newest-first.
        for e in self.entries().iter().rev() {
            if above.is_some_and(|a| e.value <= a) {
                break;
            }
            if let Some(reads) = e.cbv_reads.get(&copy) {
                let first = reads.0.partition_point(|&(_, end)| end <= from);
                parts.extend(
                    reads.0[first..]
                        .iter()
                        .take_while(|&&(a, _)| a < to)
                        .map(|&(a, b)| (e.value, a.max(from), b.min(to), RefreshWait::Cbv)),
                );
            }
            if !e.writes.overlaps(from, to) {
                continue;
            }
            if e.labels.overlaps(from, to) {
                must = Some((e.value, RefreshWait::Labels));
                break;
            }
            let writes = e.shaders.iter().chain(&e.copies);
            let mut hit_other = false;
            for &(c, a, b) in writes.filter(|&&(_, a, b)| a < to && b > from) {
                if c == copy {
                    parts.push((e.value, a.max(from), b.min(to), RefreshWait::Same));
                } else {
                    hit_other = true;
                }
            }
            if hit_other {
                must = Some((e.value, RefreshWait::Other));
                break;
            }
        }
        // Asked outside the lock, newest first.
        parts
            .into_iter()
            .find(|&(_, a, b, _)| stale(a, b))
            .map(|(v, _, _, why)| (v, why))
            .or(must)
    }

    /// Blocks until a submission is left; its value.
    pub(crate) fn next(&self) -> u64 {
        let mut entries = self.entries();
        loop {
            if let Some(first) = entries.front() {
                return first.value;
            }
            entries = self.added.wait(entries).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Finishes, oldest first, the submissions whose values are at most
    /// `reached`: `finish` takes each one's work, then its signals run.
    /// Returns once those are all finished, by this thread or another.
    pub(crate) fn finish(&self, reached: u64, finish: impl FnMut(W)) {
        let finishing = self.finishing.lock().unwrap_or_else(|e| e.into_inner());
        self.finish_locked(finishing, reached, finish);
    }

    /// Like [`Timeline::finish`], but returns `false` without blocking if
    /// another thread is currently finishing submissions.
    pub(crate) fn try_finish(&self, reached: u64, finish: impl FnMut(W)) -> bool {
        let finishing = match self.finishing.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        self.finish_locked(finishing, reached, finish);
        true
    }

    fn finish_locked(
        &self,
        _finishing: MutexGuard<'_, ()>,
        reached: u64,
        mut finish: impl FnMut(W),
    ) {
        loop {
            let work = {
                let mut entries = self.entries();
                match entries.front_mut() {
                    Some(first) if first.value <= reached => {
                        self.taken.fetch_add(1, Ordering::AcqRel);
                        first.work.take()
                    }
                    _ => return,
                }
            };
            if let Some(work) = work {
                finish(work);
            }
            self.done.fetch_add(1, Ordering::AcqRel);
            let mut entries = self.entries();
            if let Some(done) = entries.pop_front() {
                // Under the lock, so the summary never loses a bit an
                // entry still in flight needs.
                self.unmark(&done, &entries);
                // Under the lock: a signal queued now goes behind these.
                done.signals.into_iter().for_each(|s| s());
            }
        }
    }

    /// Calls `f` with the work of the submissions not finished yet (not
    /// those being finished).
    pub(crate) fn each_work(&self, mut f: impl FnMut(&W)) {
        self.entries()
            .iter()
            .filter_map(|e| e.work.as_ref())
            .for_each(&mut f);
    }
}

impl Host {
    /// Before title memory `pages` (ranges `[from, to)`) shows other
    /// physical pages (a queue's page-mapping copy,
    /// `queue::copy_page_mappings`): finishes the submissions in flight
    /// whose GPU work touches them, as before a step that writes title
    /// memory ([`Timeline::remap_conflict`]). What they write then goes back
    /// into the pages they were submitted with, and no later refresh
    /// brings the new pages into host copies they still read; the others
    /// run on. Returns whether it waited, and whether that went past the
    /// newest submission writing the pages (for one that only reads them).
    #[track_caller]
    pub(crate) fn settle_remap(&self, pages: Vec<(usize, usize)>) -> (bool, bool) {
        let pages = Ranges::new(pages);
        match self.timeline.remap_conflict(&pages) {
            (Some(touched), written) => {
                self.settle(touched);
                (true, written != Some(touched))
            }
            (None, _) => (false, false),
        }
    }

    /// Before the first submission in an isolated test, leave write-backs
    /// pending until a caller settles them, even if the GPU is already done.
    #[cfg(test)]
    pub(crate) fn finish_on_caller(&self) {
        assert!(!self.finisher.is_completed());
        self.finisher.call_once(|| {});
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    fn note(log: &Log, what: &str) {
        log.lock().unwrap().push(what.to_owned());
    }

    /// The page summary answers the way the exact search does: a clear bit
    /// where nothing in flight touches the range, a search (and so the
    /// entry) where one does, and the bits gone once it finished.
    #[test]
    fn the_page_summary_agrees_with_the_search_as_entries_come_and_go() {
        let t: Timeline<()> = Timeline::new();
        // Nothing pushed: no summary, and no conflict to find.
        assert!(t.bits.get().is_none());
        assert_eq!(t.conflict(0x1000, 0x2000, false), None);
        let page = 0x40_0000;
        // The read-only entry is the older one, so finishing it leaves the
        // writing one in flight.
        t.push(
            1,
            Touches {
                reads: vec![(page + 0x3000, page + 0x4000)],
                ..Touches::default()
            },
            (),
        );
        t.push(
            2,
            Touches {
                labels: vec![(page + 0x100, page + 0x200)],
                ..Touches::default()
            },
            (),
        );
        let summary = t.bits.get().expect("the push made the summary");
        assert!(summary.reads.any(page, page + 0x1000));
        assert!(summary.writes.any(page, page + 0x1000));
        // Over what it writes: the search runs and finds it.
        assert_eq!(t.conflict(page + 0x180, page + 0x190, false), Some(2));
        // Next to what it writes: the summary settles the question.
        assert_eq!(t.conflict(page + 0x1000, page + 0x2000, false), None);
        // Its reads matter to a writing step only.
        assert_eq!(t.conflict(page + 0x3100, page + 0x3110, false), None);
        assert_eq!(t.conflict(page + 0x3100, page + 0x3110, true), Some(1));
        // Finished: its reads come off the summary; the writes in flight
        // stay.
        t.finish(1, |()| {});
        let summary = t.bits.get().expect("the summary stays made");
        assert!(!summary.reads.any(page, page + 0x1000));
        assert!(summary.writes.any(page, page + 0x1000));
        assert_eq!(t.conflict(page + 0x3100, page + 0x3110, true), None);
        assert_eq!(t.conflict(page + 0x180, page + 0x190, false), Some(2));
        t.finish(2, |()| {});
        let summary = t.bits.get().expect("the summary stays made");
        assert!(!summary.writes.any(page, page + 0x1000));
        assert_eq!(t.conflict(page + 0x180, page + 0x190, false), None);
    }

    /// A `watch::PAGE`-rounded question is a conservative one: an entry
    /// touching the page's start is found for a step later in the page,
    /// which the step's exact range would have missed. Settling what the
    /// rounded range names waits for at least what the exact range says.
    #[test]
    fn a_rounded_range_conflicts_with_an_entry_the_exact_one_misses() {
        let t: Timeline<()> = Timeline::new();
        let base = 0x40_0000;
        let page = crate::watch::PAGE;
        t.push(
            1,
            Touches {
                labels: vec![(base, base + 8)],
                ..Touches::default()
            },
            (),
        );
        // Exact: next to what it writes, no conflict.
        assert_eq!(t.conflict(base + 0x100, base + 0x110, false), None);
        // The range rounded to its pages covers the write: a yes.
        assert_eq!(
            t.conflict(
                base & !(page - 1),
                (base + 0x110).div_ceil(page) * page,
                false
            ),
            Some(1)
        );
    }

    /// A page stays set while another entry in flight still covers it: a
    /// finished entry takes only the bits nothing left needs. The finished
    /// one is the older (finishing is oldest first).
    #[test]
    fn a_summary_bit_survives_while_another_entry_covers_the_page() {
        let t: Timeline<()> = Timeline::new();
        let page = 0x40_0000;
        // The older one writes the page (and another it has to itself);
        // the newer one the same page elsewhere in it, and the next.
        t.push(
            1,
            Touches {
                labels: vec![(page, page + 0x10), (page + 0x30_0000, page + 0x30_0010)],
                ..Touches::default()
            },
            (),
        );
        t.push(
            2,
            Touches {
                labels: vec![
                    (page + 0x800, page + 0x810),
                    (page + 0x1_0000, page + 0x1_0010),
                ],
                ..Touches::default()
            },
            (),
        );
        // Both cover the page: its bit stays set past the older one's
        // finish, and the newer one is still found on it.
        t.finish(1, |()| {});
        assert!(t.bits.get().unwrap().writes.any(page, page + 0x1000));
        assert_eq!(t.conflict(page + 0x800, page + 0x810, false), Some(2));
        // The search under the mark stays exact: the older one's own range
        // is settled.
        assert_eq!(t.conflict(page, page + 0x10, false), None);
        // The page only the finished one touched: its bit goes.
        assert_eq!(t.conflict(page + 0x30_0000, page + 0x30_0010, false), None);
        assert!(
            !t.bits
                .get()
                .unwrap()
                .writes
                .any(page + 0x30_0000, page + 0x30_1000)
        );
        t.finish(2, |()| {});
        assert!(!t.bits.get().unwrap().writes.any(page, page + 0x1000));
        assert_eq!(t.conflict(page + 0x800, page + 0x810, false), None);
    }

    /// Addresses past the summary's span fold onto its last page: the bit
    /// is a conservative yes there, and the search under it stays exact.
    #[test]
    fn a_page_past_the_summary_stays_conservative() {
        let t: Timeline<()> = Timeline::new();
        let high = 1usize << 40;
        t.push(
            1,
            Touches {
                labels: vec![(high, high + 0x1000)],
                ..Touches::default()
            },
            (),
        );
        // Folded onto the same page, but not overlapping: the search says no.
        assert_eq!(t.conflict(high + 0x1_0000, high + 0x1_0010, false), None);
        assert_eq!(t.conflict(high + 0x800, high + 0x810, false), Some(1));
        // And nothing at all in flight says no at once.
        t.finish(1, |()| {});
        assert_eq!(t.conflict(high + 0x800, high + 0x810, false), None);
    }

    #[test]
    fn submissions_finish_in_order_and_signals_follow_their_work() {
        let log: Log = Arc::default();
        let t: Timeline<&str> = Timeline::new();
        // Nothing in flight: a signal is at once.
        let l = log.clone();
        t.after(move || note(&l, "signal 0"));
        t.push(1, Touches::default(), "work 1");
        t.push(2, Touches::default(), "work 2");
        // Queued after both: behind the second's work.
        let l = log.clone();
        t.after(move || note(&l, "signal 2"));
        let finish = |w: &str| note(&log, w);
        t.finish(0, finish);
        assert_eq!(*log.lock().unwrap(), ["signal 0"]);
        t.finish(1, finish);
        assert_eq!(*log.lock().unwrap(), ["signal 0", "work 1"]);
        assert_eq!(t.span(), Some((2, 2)));
        t.finish(5, finish);
        assert_eq!(
            *log.lock().unwrap(),
            ["signal 0", "work 1", "work 2", "signal 2"]
        );
        assert_eq!(t.len(), 0);
        // Finished again: nothing more.
        t.finish(5, finish);
        assert_eq!(log.lock().unwrap().len(), 4);
    }

    #[test]
    fn steps_conflict_with_the_newest_submission_touching_their_memory() {
        let t: Timeline<()> = Timeline::new();
        // Writes 0x1000..0x2000 and a 4-byte word at 0x9000; reads 0x5000..0x6000.
        let touches = |shaders: Vec<(usize, usize, usize)>, labels, reads| Touches {
            shaders,
            labels,
            reads,
            ..Touches::default()
        };
        t.push(
            1,
            touches(
                vec![(1, 0x1000, 0x2000)],
                vec![(0x9000, 0x9004)],
                vec![(0x5000, 0x6000)],
            ),
            (),
        );
        t.push(2, touches(vec![(1, 0x1800, 0x1900)], vec![], vec![]), ());
        // A GPU buffer copy through copy 1 of 0xa000..0xa100.
        let copied = Touches {
            copies: vec![(1, 0xa000, 0xa100)],
            ..Touches::default()
        };
        t.push(3, copied, ());
        // Reading what either writes waits for the newest that does.
        assert_eq!(t.conflict(0x1880, 0x1890, false), Some(2));
        assert_eq!(t.conflict(0x1000, 0x1010, false), Some(1));
        assert_eq!(t.conflict(0x9002, 0x9003, false), Some(1));
        // Their GPU reads matter only to steps that write.
        assert_eq!(t.conflict(0x5000, 0x5001, false), None);
        assert_eq!(t.conflict(0x5fff, 0x7000, true), Some(1));
        // Next to, not in.
        assert_eq!(t.conflict(0x2000, 0x5000, true), None);
        assert_eq!(t.conflict(0x9004, 0x9008, true), None);
        // A refresh through copy 1 waits only where the title wrote the
        // overlap; labels and other copies always count.
        let clean = |_: usize, _: usize| false;
        let dirty_at = |at: usize| move |a: usize, b: usize| (a..b).contains(&at);
        assert_eq!(t.refresh_conflict(1, 0x1000, 0x2000, clean), None);
        assert_eq!(
            t.refresh_conflict(1, 0x1000, 0x2000, dirty_at(0x1100)),
            Some(1)
        );
        assert_eq!(
            t.refresh_conflict(1, 0x1000, 0x2000, dirty_at(0x1880)),
            Some(2)
        );
        assert_eq!(t.refresh_conflict(2, 0x1000, 0x1010, clean), Some(1));
        assert_eq!(t.refresh_conflict(1, 0x8000, 0x9001, clean), Some(1));
        // A copy destination counts as a shader range for refreshes and
        // steps.
        assert_eq!(t.conflict(0xa0f0, 0xa200, false), Some(3));
        assert_eq!(t.refresh_conflict(1, 0xa000, 0xa010, clean), None);
        assert_eq!(
            t.refresh_conflict(1, 0xa000, 0xa010, dirty_at(0xa004)),
            Some(3)
        );
        assert_eq!(t.refresh_conflict(2, 0xa000, 0xa010, clean), Some(3));
        // A later GPU write waits only for shaders writing through the
        // same copy (whose write-back is told from a snapshot).
        assert_eq!(t.shader_conflict(1, 0x1880, 0xa080), Some(2));
        assert_eq!(t.shader_conflict(1, 0x1000, 0x1010), Some(1));
        assert_eq!(t.shader_conflict(1, 0xa000, 0xa100), None);
        assert_eq!(t.shader_conflict(2, 0x1000, 0x2000), None);
        t.finish(3, |()| {});
        assert_eq!(t.conflict(0x1000, 0x2000, true), None);

        // Shared texture staging buffers track the newest in-flight reader.
        let (staging_a, staging_b) = (0xdead_0000usize, 0xdead_1000usize);
        let mut t1 = Touches::default();
        t1.staging.insert(staging_a);
        let mut t2 = Touches::default();
        t2.staging.insert(staging_a);
        t2.staging.insert(staging_b);
        t.push(4, t1, ());
        t.push(5, t2, ());
        assert_eq!(t.staging_conflict(staging_a), Some(5));
        assert_eq!(t.staging_conflict(staging_b), Some(5));
        assert_eq!(t.staging_conflict(0xdead_2000), None);
        t.finish(5, |()| {});
        assert_eq!(t.staging_conflict(staging_a), None);
    }

    #[test]
    fn a_dirty_refresh_waits_for_the_cbv_copy_reading_its_shadow() {
        let t = Timeline::new();
        let read = |a, b| Touches {
            cbv_reads: HashMap::from([(1, vec![(a, b)])]),
            ..Touches::default()
        };
        t.push(1, read(10, 20), ());
        t.push(2, read(20, 30), ());
        let dirty = |a, b| (a..b).contains(&18);
        assert_eq!(t.refresh_conflict(1, 15, 25, dirty), Some(1));
        assert_eq!(t.refresh_conflict(2, 15, 25, dirty), None);
        assert_eq!(t.refresh_conflict(1, 15, 25, |_, _| false), None);
        assert_eq!(t.refresh_conflict(1, 20, 25, dirty), None);
        t.finish(1, |()| {});
        assert_eq!(t.refresh_conflict(1, 15, 25, dirty), None);
    }

    /// A page mapping finds the newest submission whose GPU work touches
    /// any of its pages, one that only reads them included, and the newest
    /// that writes them.
    #[test]
    fn a_page_mapping_conflicts_with_the_newest_submission_touching_its_pages() {
        let t: Timeline<()> = Timeline::new();
        let page = 0x1_0000;
        // 1 writes page 1 by shaders and a label on page 4; 2 reads page 2;
        // 3 writes page 3 by a buffer copy.
        let shaders = Touches {
            shaders: vec![(7, page, page + 0x100)],
            labels: vec![(4 * page + 8, 4 * page + 16)],
            ..Touches::default()
        };
        t.push(1, shaders, ());
        let reads = Touches {
            reads: vec![(2 * page, 2 * page + 0x100)],
            ..Touches::default()
        };
        t.push(2, reads, ());
        let copies = Touches {
            copies: vec![(7, 3 * page + 0x40, 3 * page + 0x80)],
            ..Touches::default()
        };
        t.push(3, copies, ());
        let pages =
            |p: &[usize]| Ranges::new(p.iter().map(|&p| (p * page, (p + 1) * page)).collect());
        // Elsewhere, and next to what they touch: nothing.
        assert_eq!(t.remap_conflict(&pages(&[0, 5])), (None, None));
        let next_to = Ranges::new(vec![(page + 0x100, 2 * page)]);
        assert_eq!(t.remap_conflict(&next_to), (None, None));
        assert_eq!(t.remap_conflict(&Ranges::default()), (None, None));
        // The one writing the old pages, labels and buffer copies included.
        assert_eq!(t.remap_conflict(&pages(&[1])), (Some(1), Some(1)));
        assert_eq!(t.remap_conflict(&pages(&[4])), (Some(1), Some(1)));
        assert_eq!(t.remap_conflict(&pages(&[3])), (Some(3), Some(3)));
        // One reading them, past the newest writing them.
        assert_eq!(t.remap_conflict(&pages(&[2])), (Some(2), None));
        assert_eq!(t.remap_conflict(&pages(&[1, 2])), (Some(2), Some(1)));
        assert_eq!(t.remap_conflict(&pages(&[0, 1, 2, 3])), (Some(3), Some(3)));
        t.finish(3, |()| {});
        assert_eq!(t.remap_conflict(&pages(&[1, 2, 3, 4])), (None, None));
    }

    /// A staging question is settled by the gate while no entry in flight
    /// names one, and answered while one does, until it finishes.
    #[test]
    fn a_staging_conflict_is_gated_on_whether_any_entry_names_one() {
        let t: Timeline<()> = Timeline::new();
        assert_eq!(t.staging_conflict(0x1000), None);
        // An entry without staging buffers leaves the gate closed.
        t.push(1, Touches::default(), ());
        assert_eq!(t.staging_conflict(0x1000), None);
        let mut names = Touches::default();
        names.staging.insert(0x1000);
        t.push(2, names, ());
        assert_eq!(t.staging_conflict(0x1000), Some(2));
        t.finish(1, |()| {});
        assert_eq!(t.staging_conflict(0x1000), Some(2));
        t.finish(2, |()| {});
        assert_eq!(t.staging_conflict(0x1000), None);
    }

    /// A thread that needs a submission finished waits for the one
    /// finishing it, and finds it done (not finished twice).
    #[test]
    fn a_submission_is_finished_once_whichever_thread_asks() {
        let t: Arc<Timeline<u32>> = Arc::new(Timeline::new());
        let done: Arc<Mutex<Vec<u32>>> = Arc::default();
        for v in 1..=50 {
            t.push(u64::from(v), Touches::default(), v);
        }
        let threads: Vec<_> = (0..4)
            .map(|_| {
                let (t, done) = (t.clone(), done.clone());
                std::thread::spawn(move || {
                    for reached in (5..=50).step_by(5) {
                        t.finish(reached, |w| done.lock().unwrap().push(w));
                        assert!(t.span().is_none_or(|(oldest, _)| oldest > reached));
                    }
                })
            })
            .collect();
        threads.into_iter().for_each(|h| h.join().unwrap());
        assert_eq!(*done.lock().unwrap(), (1..=50).collect::<Vec<u32>>());
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn try_finish_skips_when_another_thread_is_finishing() {
        let t: Arc<Timeline<u32>> = Arc::new(Timeline::new());
        t.push(1, Touches::default(), 1);
        t.push(2, Touches::default(), 2);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let t2 = t.clone();
        let handle = std::thread::spawn(move || {
            t2.finish(1, |w| {
                assert_eq!(w, 1);
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            });
        });

        entered_rx.recv().unwrap();
        let mut called = false;
        assert!(!t.try_finish(2, |_| called = true));
        assert!(!called);

        release_tx.send(()).unwrap();
        handle.join().unwrap();

        let mut finished = Vec::new();
        assert!(t.try_finish(2, |w| finished.push(w)));
        assert_eq!(finished, vec![2]);
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn refresh_conflict_why_tells_each_reason() {
        let copy = 0x100usize;
        let other = 0x200usize;
        let from = 0x10_0000usize;
        let to = from + 0x1000;
        let why = |touches: Touches, stale: bool| {
            let t: Timeline<()> = Timeline::new();
            t.push(1, touches, ());
            t.refresh_conflict_why(copy, from, to, None, |_, _| stale)
        };
        let labels = Touches {
            labels: vec![(from, to)],
            ..Touches::default()
        };
        assert_eq!(why(labels, false), Some((1, RefreshWait::Labels)));
        let others = Touches {
            shaders: vec![(other, from, to)],
            ..Touches::default()
        };
        assert_eq!(why(others, false), Some((1, RefreshWait::Other)));
        let same = || Touches {
            copies: vec![(copy, from, to)],
            ..Touches::default()
        };
        assert_eq!(why(same(), true), Some((1, RefreshWait::Same)));
        assert_eq!(
            why(same(), false),
            None,
            "the copy holds what it would bring"
        );
        let cbv = Touches {
            cbv_reads: HashMap::from([(copy, vec![(from, to)])]),
            ..Touches::default()
        };
        assert_eq!(why(cbv, true), Some((1, RefreshWait::Cbv)));
    }

    #[test]
    fn refresh_conflict_above_skips_settled_and_stops_at_must() {
        let t: Timeline<()> = Timeline::new();
        let copy = 0x100usize;
        let other = 0x200usize;
        let from = 0x10_0000usize;
        let to = from + 0x1000;
        t.push(
            1,
            Touches {
                shaders: vec![(other, from, to)],
                ..Touches::default()
            },
            (),
        );
        t.push(
            2,
            Touches {
                shaders: vec![(copy, from, to)],
                ..Touches::default()
            },
            (),
        );
        t.push(
            3,
            Touches {
                shaders: vec![(copy, from, to)],
                ..Touches::default()
            },
            (),
        );

        assert_eq!(
            t.refresh_conflict_above(copy, from, to, None, |_, _| false),
            Some(1)
        );
        assert_eq!(
            t.refresh_conflict_above(copy, from, to, Some(1), |_, _| false),
            None
        );
        assert_eq!(
            t.refresh_conflict_above(copy, from, to, Some(1), |_, _| true),
            Some(3)
        );
        assert_eq!(
            t.refresh_conflict_above(copy, from, to, Some(2), |_, _| true),
            Some(3)
        );
        assert_eq!(
            t.refresh_conflict_above(copy, from, to, Some(3), |_, _| true),
            None
        );
    }
}
