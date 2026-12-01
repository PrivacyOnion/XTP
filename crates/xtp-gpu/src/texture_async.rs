//! Background texture pre-detiling and per-frame submission time cap.
//!
//! During scene loads, bindless texture passes (`draw.rs` `heap_textures`) and
//! table draws can stage tens of megabytes of cold, paged-out title memory in
//! one frame. Preparing all of it synchronously in `Host::run_part` blocks the
//! submission thread for hundreds of milliseconds on a host that pages.
//!
//! Two controls work together here, both enabled by default and switchable for
//! A/B testing:
//! - `XTP_TEXTURE_ASYNC`: low-priority background workers (`BELOW_NORMAL`) that
//!   pre-detile blank staging buffers off the submission thread, both eagerly
//!   at record time (for watched/guarded textures >= 64 KiB) and for overflow
//!   deferrals from the frame cap. Workers only write `blank` staging buffers
//!   (which no GPU copy ever reads) and defer reserved-texture tile mapping to
//!   the submission thread, so they never touch the command queue or race
//!   in-flight GPU copies.
//! - `XTP_TEXTURE_FRAME_MS`: per-frame time cap (12 ms by default; `0`, `off`
//!   or `false` disables) on synchronous detiling of deferrable bindless first
//!   uploads during submission. Textures past the cap keep today's fallback
//!   (predicate off for this frame) and are handed to the background workers;
//!   the next frame's `heap_textures` pass drains completed ones first so they
//!   upload with near-zero submission CPU time.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use crate::texture::{PreDetile, Staging};

/// Minimum staging size (64 KiB) for eager record-time pre-warming: smaller
/// textures take microseconds on the submission thread and are not worth
/// waking a background worker for.
pub(crate) const PREWARM_MIN_BYTES: u64 = 64 << 10;

/// Maximum queued bytes for eager record-time pre-warming (32 MiB): keeps the
/// background queue from pinning excessive upload memory.
const PREWARM_QUEUE_MAX_BYTES: u64 = 32 << 20;

/// Pending async bytes at which `heap_textures` throttles new first-upload
/// staging until the background workers catch up (16 MiB).
pub(crate) const BACKPRESSURE_BYTES: u64 = 16 << 20;

/// Default per-frame cap (ms) on synchronous deferrable bindless refreshes.
const DEFAULT_FRAME_MS: u64 = 12;

fn off(value: &str) -> bool {
    let v = value.trim();
    v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
}

fn async_enabled_of(value: Option<&str>) -> bool {
    value.is_none_or(|v| !off(v))
}

/// Whether background texture pre-detiling is enabled (`XTP_TEXTURE_ASYNC`,
/// on by default; `0`, `off` or `false` disables).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| async_enabled_of(std::env::var("XTP_TEXTURE_ASYNC").ok().as_deref()))
}

fn frame_cap_of(value: Option<&str>) -> Option<Duration> {
    match value.map(str::trim) {
        None => Some(Duration::from_millis(DEFAULT_FRAME_MS)),
        Some(v) if off(v) => None,
        Some(v) => Some(Duration::from_millis(v.parse::<u64>().unwrap_or_else(
            |_| {
                tracing::warn!(
                    value = v,
                    "XTP_TEXTURE_FRAME_MS is not a number of ms: {DEFAULT_FRAME_MS}"
                );
                DEFAULT_FRAME_MS
            },
        ))),
    }
}

/// Per-frame time cap on synchronous deferrable bindless texture refreshes
/// (`XTP_TEXTURE_FRAME_MS`, 12 ms by default; `0`, `off` or `false` uncapped).
pub(crate) fn frame_cap() -> Option<Duration> {
    static CAP: OnceLock<Option<Duration>> = OnceLock::new();
    *CAP.get_or_init(|| frame_cap_of(std::env::var("XTP_TEXTURE_FRAME_MS").ok().as_deref()))
}

/// Per-frame time allowance for synchronous deferrable texture refreshes.
#[derive(Debug, Default)]
struct FrameBudget {
    frame: u64,
    initialized: bool,
    spent_us: u64,
    capped_frame: Option<u64>,
}

impl FrameBudget {
    fn renew(&mut self, frame: u64) {
        if !self.initialized || self.frame != frame {
            self.frame = frame;
            self.initialized = true;
            self.spent_us = 0;
        }
    }

    fn room_us(&mut self, frame: u64, cap_us: u64) -> u64 {
        self.renew(frame);
        cap_us.saturating_sub(self.spent_us)
    }

    fn record(&mut self, frame: u64, elapsed_us: u64, cap_us: u64) {
        self.renew(frame);
        self.spent_us = self.spent_us.saturating_add(elapsed_us);
        if self.spent_us >= cap_us {
            self.capped_frame = Some(frame);
        }
    }

    fn recently_capped(&self, frame: u64) -> bool {
        self.capped_frame
            .is_some_and(|at| frame.saturating_sub(at) <= 1)
    }
}

static FRAME_BUDGET: Mutex<FrameBudget> = Mutex::new(FrameBudget {
    frame: 0,
    initialized: false,
    spent_us: 0,
    capped_frame: None,
});

/// Remaining microseconds in the current frame's deferrable texture budget, or
/// `None` if `XTP_TEXTURE_FRAME_MS` is disabled.
pub(crate) fn frame_room_us() -> Option<u64> {
    let cap = frame_cap()?;
    let frame = crate::frame::current();
    let mut b = FRAME_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    Some(b.room_us(frame, cap.as_micros() as u64))
}

/// Records `elapsed_us` spent refreshing deferrable textures on the current
/// frame.
pub(crate) fn record_frame_us(elapsed_us: u64) {
    let Some(cap) = frame_cap() else {
        return;
    };
    let frame = crate::frame::current();
    let mut b = FRAME_BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    b.record(frame, elapsed_us, cap.as_micros() as u64);
}

/// Whether the current or previous frame hit `XTP_TEXTURE_FRAME_MS`.
pub(crate) fn recently_capped() -> bool {
    if frame_cap().is_none() {
        return false;
    }
    let frame = crate::frame::current();
    FRAME_BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .recently_capped(frame)
}

/// Pending bytes currently queued or being pre-detiled by background workers.
static PENDING_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether at least one completed deferred texture is waiting in `ready`.
static HAS_READY: AtomicBool = AtomicBool::new(false);

pub(crate) fn pending_bytes() -> u64 {
    PENDING_BYTES.load(Ordering::Relaxed)
}

enum Job {
    Deferred {
        resource: usize,
        staging: Arc<Staging>,
    },
    Prewarm {
        staging: Arc<Staging>,
    },
}

impl Job {
    fn key(&self) -> usize {
        match self {
            Job::Deferred { staging, .. } | Job::Prewarm { staging } => {
                Arc::as_ptr(staging) as usize
            }
        }
    }

    fn size(&self) -> u64 {
        match self {
            Job::Deferred { staging, .. } | Job::Prewarm { staging } => staging.staging_bytes(),
        }
    }
}

#[derive(Default)]
struct Queue {
    deferred: VecDeque<(usize, Arc<Staging>)>,
    prewarm: VecDeque<Arc<Staging>>,
    /// Deferred jobs currently being processed by workers (so a synchronous
    /// bake draw can still pick them up and wait on `Staging::last`).
    active_deferred: Vec<(usize, Arc<Staging>)>,
    /// Deferred jobs finished by workers, waiting for `heap_textures` to
    /// record their GPU copies.
    ready: Vec<(usize, Arc<Staging>)>,
    /// `Arc::as_ptr(staging) as usize` for items in `deferred` or `prewarm`.
    in_queue: HashSet<usize>,
    queued_bytes: u64,
}

struct Pool {
    queue: Mutex<Queue>,
    wake: Condvar,
}

static POOL: OnceLock<Arc<Pool>> = OnceLock::new();

fn worker_count(logical_cpus: Option<usize>) -> usize {
    if logical_cpus.is_some_and(|n| n >= 8) {
        2
    } else {
        1
    }
}

fn pool() -> &'static Arc<Pool> {
    POOL.get_or_init(|| {
        let pool = Arc::new(Pool {
            queue: Mutex::new(Queue::default()),
            wake: Condvar::new(),
        });
        let threads = worker_count(std::thread::available_parallelism().ok().map(|n| n.get()));
        for i in 0..threads {
            let shared = pool.clone();
            let _ = std::thread::Builder::new()
                .name(format!("xtp-tex-prep-{i}"))
                .spawn(move || worker_loop(&shared));
        }
        pool
    })
}

fn set_below_normal_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: pseudo-handle of the calling worker thread.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

fn worker_loop(pool: &Pool) {
    set_below_normal_priority();
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let job = if let Some((resource, staging)) = q.deferred.pop_front() {
            q.in_queue.remove(&(Arc::as_ptr(&staging) as usize));
            q.active_deferred.push((resource, staging.clone()));
            Some(Job::Deferred { resource, staging })
        } else if let Some(staging) = q.prewarm.pop_front() {
            q.in_queue.remove(&(Arc::as_ptr(&staging) as usize));
            Some(Job::Prewarm { staging })
        } else {
            None
        };
        let Some(job) = job else {
            // Release per-thread scratch if over budget or idle before sleeping.
            crate::texture::trim_room();
            q = pool.wake.wait(q).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        let key = job.key();
        let bytes = job.size();
        drop(q);

        let result = match &job {
            Job::Deferred { staging, .. } => staging.pre_detile(false),
            Job::Prewarm { staging } => staging.pre_detile(true),
        };

        q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
        q.queued_bytes = q.queued_bytes.saturating_sub(bytes);
        PENDING_BYTES.store(q.queued_bytes, Ordering::Relaxed);
        if let Job::Deferred { resource, staging } = job {
            if let Some(pos) = q
                .active_deferred
                .iter()
                .position(|(_, s)| Arc::as_ptr(s) as usize == key)
            {
                q.active_deferred.swap_remove(pos);
            }
            if matches!(result, PreDetile::Detiled | PreDetile::AlreadyReady) {
                q.ready.push((resource, staging));
                HAS_READY.store(true, Ordering::Release);
            }
        }
    }
}

/// Enqueues a blank staging buffer for eager background pre-warming at record
/// time (non-blocking; dropped if async is disabled, below `PREWARM_MIN_BYTES`,
/// already queued, or queue is at `PREWARM_QUEUE_MAX_BYTES`).
pub(crate) fn enqueue_prewarm(staging: Arc<Staging>) {
    if !enabled() || staging.staging_bytes() < PREWARM_MIN_BYTES {
        return;
    }
    let key = Arc::as_ptr(&staging) as usize;
    let bytes = staging.staging_bytes();
    let pool = pool();
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    if q.queued_bytes.saturating_add(bytes) > PREWARM_QUEUE_MAX_BYTES || !q.in_queue.insert(key) {
        return;
    }
    q.queued_bytes = q.queued_bytes.saturating_add(bytes);
    PENDING_BYTES.store(q.queued_bytes, Ordering::Relaxed);
    q.prewarm.push_back(staging);
    pool.wake.notify_one();
}

/// Enqueues a deferrable bindless upload skipped by `XTP_TEXTURE_FRAME_MS` so
/// a background worker pre-detiles it and hands it back via [`take_ready`].
pub(crate) fn enqueue_deferred(resource: usize, staging: Arc<Staging>) {
    if !enabled() {
        return;
    }
    let key = Arc::as_ptr(&staging) as usize;
    let bytes = staging.staging_bytes();
    let pool = pool();
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    if !q.in_queue.insert(key) {
        // Already queued (e.g., as a prewarm): promote to deferred so its
        // completion is reported through `ready`.
        if let Some(pos) = q
            .prewarm
            .iter()
            .position(|s| Arc::as_ptr(s) as usize == key)
        {
            q.prewarm.remove(pos);
            q.deferred.push_back((resource, staging));
            pool.wake.notify_one();
        }
        return;
    }
    q.queued_bytes = q.queued_bytes.saturating_add(bytes);
    PENDING_BYTES.store(q.queued_bytes, Ordering::Relaxed);
    q.deferred.push_back((resource, staging));
    pool.wake.notify_one();
}

/// Drains deferred textures that background workers have finished pre-detiling
/// so `heap_textures` can record their GPU copies with near-zero CPU work.
pub(crate) fn take_ready() -> Vec<(usize, Arc<Staging>)> {
    if !HAS_READY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let Some(pool) = POOL.get() else {
        return Vec::new();
    };
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    HAS_READY.store(false, Ordering::Release);
    std::mem::take(&mut q.ready)
}

/// Drains all ready, queued, and currently active deferred textures for a
/// synchronous one-shot bake pass so the bake draw never misses a texture.
pub(crate) fn take_all_deferred_for_bake() -> Vec<(usize, Arc<Staging>)> {
    let Some(pool) = POOL.get() else {
        return Vec::new();
    };
    let mut q = pool.queue.lock().unwrap_or_else(|e| e.into_inner());
    HAS_READY.store(false, Ordering::Release);
    let mut out = std::mem::take(&mut q.ready);
    while let Some((resource, staging)) = q.deferred.pop_front() {
        let key = Arc::as_ptr(&staging) as usize;
        q.in_queue.remove(&key);
        q.queued_bytes = q.queued_bytes.saturating_sub(staging.staging_bytes());
        out.push((resource, staging));
    }
    PENDING_BYTES.store(q.queued_bytes, Ordering::Relaxed);
    out.extend(q.active_deferred.iter().cloned());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_parse_defaults_and_off_values() {
        assert!(async_enabled_of(None));
        assert!(async_enabled_of(Some("1")));
        assert!(!async_enabled_of(Some("0")));
        assert!(!async_enabled_of(Some("off")));
        assert!(!async_enabled_of(Some("FALSE")));

        assert_eq!(
            frame_cap_of(None),
            Some(Duration::from_millis(DEFAULT_FRAME_MS))
        );
        assert_eq!(frame_cap_of(Some("20")), Some(Duration::from_millis(20)));
        assert_eq!(frame_cap_of(Some("0")), None);
        assert_eq!(frame_cap_of(Some("off")), None);
        assert_eq!(frame_cap_of(Some("false")), None);
        assert_eq!(
            frame_cap_of(Some("invalid")),
            Some(Duration::from_millis(DEFAULT_FRAME_MS))
        );
        assert_eq!(worker_count(None), 1);
        assert_eq!(worker_count(Some(4)), 1);
        assert_eq!(worker_count(Some(8)), 2);
        assert_eq!(worker_count(Some(16)), 2);
    }

    #[test]
    fn frame_budget_shares_cap_within_frame_and_renews_next_frame() {
        let mut b = FrameBudget::default();
        assert_eq!(b.room_us(10, 12_000), 12_000);
        assert!(!b.recently_capped(10));
        b.record(10, 7_000, 12_000);
        assert_eq!(b.room_us(10, 12_000), 5_000);
        assert!(!b.recently_capped(10));
        b.record(10, 6_000, 12_000);
        assert_eq!(b.room_us(10, 12_000), 0);
        assert!(b.recently_capped(10));
        // Next frame renews room, while still noting the prior frame hit the cap.
        assert_eq!(b.room_us(11, 12_000), 12_000);
        assert!(b.recently_capped(11));
        assert!(!b.recently_capped(12));
    }
}
