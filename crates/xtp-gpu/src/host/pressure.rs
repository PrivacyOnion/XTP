//! The WDDM shared memory segment's pressure, next to the OS commit. On a
//! 16 GiB host Windows gives the adapter some 8 GiB of non-local (shared)
//! segment: upload, readback and host-copy buffers are paid there, beside
//! the title's own allocations, and past the segment's budget the next
//! buffer creation is refused with `E_OUTOFMEMORY` (0x8007000E) — seen
//! after a scene transition on a 16 GiB host with a 4 GB card. Read at
//! most every [`SAMPLE_MS`], with the submissions; a failed reading keeps
//! the last good state. Under pressure the retired objects of
//! [`crate::host`] are dropped instead of parked, the per-thread snapshot
//! rooms of `texture.rs` are not kept, and an upload or shared buffer
//! creation refused with `E_OUTOFMEMORY` reclaims what is parked and tries
//! once more instead of failing the frame. `XTP_SHARED_PRESSURE=0`
//! switches the whole guard off.
//!
//! Ported from codec-d/cool_fox (GPL-3.0-or-later), `victory-gpu`
//! `residency.rs` (`next_shared_pressure`, `critical_commit`, `refresh`)
//! and `host.rs` (`emergency_reclaim`, bury without lag). Changed here:
//! XTP retires its lists' objects through a completion callback and keeps
//! them as spares, so burying means not parking them and emptying the
//! spare pools; the snapshot rooms are per-thread, so trimming is a
//! capacity the threads consult when they hand their room back; the
//! commit and the shared segment are read together where the fork reads
//! the shared segment once a second and the commit on its own schedule.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const MIB: u64 = 1 << 20;

/// Commit available below which pressure is critical, whatever the shared
/// segment says.
pub(crate) const CRITICAL_COMMIT: u64 = 1536 * MIB;

/// How often the host's memory is read, in milliseconds: a submission runs
/// each, and the scene transitions that fill the segment take seconds.
const SAMPLE_MS: u64 = 1_000;

/// How long an allocation refused with `E_OUTOFMEMORY` keeps the pressure
/// critical, in milliseconds, even if the next reading says otherwise.
const OOM_HOLD_MS: u64 = 1_000;

/// How often the parked memory is reclaimed after a refusal, in
/// milliseconds, so concurrent callers do not spin.
pub(crate) const RECLAIM_MS: u64 = 250;

/// The shared segment's share in use that turns the pressure on and off,
/// in percent of its budget: it takes 80 % to become pressured and 88 % to
/// become critical, and it takes 72 % and 82 % to leave them, so that
/// readings near the edge do not change the guard's mind at every turn.
pub(crate) const PRESSURED_ON: u64 = 80;
pub(crate) const PRESSURED_OFF: u64 = 72;
pub(crate) const CRITICAL_ON: u64 = 88;
pub(crate) const CRITICAL_OFF: u64 = 82;

/// The physical memory load (percent of RAM in use, Windows' own reading)
/// that makes the RAM short, and the one it takes to leave that state.
/// The shared segment and the commit can both look fine while the host
/// pages: a 16 GiB host held 22 GiB of private commit with a 6 GiB working
/// set and half its shared segment free.
pub(crate) const RAM_SHORT_ON: u32 = 90;
pub(crate) const RAM_SHORT_OFF: u32 = 84;

static SHARED_PRESSURED: AtomicBool = AtomicBool::new(false);
static SHARED_CRITICAL: AtomicBool = AtomicBool::new(false);
static COMMIT_CRITICAL: AtomicBool = AtomicBool::new(false);
static RAM_SHORT: AtomicBool = AtomicBool::new(false);
/// Until when (ms) an allocation refused lately keeps the pressure
/// critical.
static OOM_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Whether the guard runs: it does unless `XTP_SHARED_PRESSURE=0`.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("XTP_SHARED_PRESSURE").is_none_or(|v| v != "0"))
}

/// The shared pressure (pressured, critical) with `shared_used` of the
/// `shared_budget` in use, after `was_pressured` and `was_critical`; a
/// zero budget (the system tells nothing) is no pressure.
pub(crate) fn next_shared_pressure(
    was_pressured: bool,
    was_critical: bool,
    shared_budget: u64,
    shared_used: u64,
) -> (bool, bool) {
    if shared_budget == 0 {
        return (false, false);
    }
    let pct = (u128::from(shared_used) * 100 / u128::from(shared_budget)) as u64;
    let critical = if was_critical {
        pct >= CRITICAL_OFF
    } else {
        pct >= CRITICAL_ON
    };
    let pressured = critical
        || if was_pressured {
            pct >= PRESSURED_OFF
        } else {
            pct >= PRESSURED_ON
        };
    (pressured, critical)
}

/// Whether `commit_available` bytes of commit free put the host under
/// critical pressure.
pub(crate) fn commit_critical(commit_available: u64) -> bool {
    commit_available < CRITICAL_COMMIT
}

/// Whether the RAM is short with `load` percent of it in use, after
/// `was` (the state of the last reading).
pub(crate) fn next_ram_short(was: bool, load: u32) -> bool {
    if was {
        load >= RAM_SHORT_OFF
    } else {
        load >= RAM_SHORT_ON
    }
}

/// Commit available (page file and RAM still uncommitted) in bytes and
/// the physical memory load in percent, from `GlobalMemoryStatusEx`.
/// `None` if Windows cannot tell.
fn memory_status() -> Option<(u64, u32)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure of ours.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some((status.ullAvailPageFile, status.dwMemoryLoad))
}

/// Whether the host's RAM is short now ([`RAM_SHORT_ON`]): spare memory
/// kept ahead of need goes back to the OS (the buffer pools' slack heaps,
/// `host::buffers`). Apart from [`pressured`], whose readers drop memory
/// that is still warm.
pub(crate) fn ram_short() -> bool {
    enabled() && RAM_SHORT.load(Ordering::Relaxed)
}

/// The host's memory pressure now: any of the shared segment's pressured
/// or critical state, the commit's critical one, or an allocation refused
/// lately.
pub(crate) fn pressured() -> bool {
    critical()
        || SHARED_PRESSURED.load(Ordering::Relaxed)
        || COMMIT_CRITICAL.load(Ordering::Relaxed)
}

/// The host's memory pressure is critical now: the shared segment is past
/// its budget, the commit is nearly spent, or an allocation was refused
/// lately. Retired memory goes back to the OS at once.
pub(crate) fn critical() -> bool {
    enabled()
        && (SHARED_CRITICAL.load(Ordering::Relaxed)
            || COMMIT_CRITICAL.load(Ordering::Relaxed)
            || super::now_ms() < OOM_UNTIL.load(Ordering::Relaxed))
}

/// The capacity per-thread snapshot rooms are kept with now: none under
/// critical pressure (`kept` otherwise), so each worker thread's room is
/// handed back at the next check.
pub(crate) fn snapshot_cap(kept: usize) -> usize {
    if critical() { 0 } else { kept }
}

/// An allocation was refused: if it was refused with `E_OUTOFMEMORY`, the
/// pressure is critical for [`OOM_HOLD_MS`], whatever the readings say.
pub(crate) fn note_allocation_error(error: &windows::core::Error) {
    if enabled() && error.code() == E_OUTOFMEMORY {
        OOM_UNTIL.store(
            super::now_ms().saturating_add(OOM_HOLD_MS),
            Ordering::Relaxed,
        );
    }
}

/// Reads the host's memory (the shared segment from `device`'s adapter,
/// the commit from Windows), throttled to one reading every [`SAMPLE_MS`];
/// a failed reading keeps the last good state. Pressure changes are said
/// once each way.
pub(crate) fn refresh(device: &ID3D12Device) {
    if !enabled() {
        return;
    }
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    let now = super::now_ms();
    let next = NEXT_MS.load(Ordering::Relaxed);
    if now < next
        || NEXT_MS
            .compare_exchange(
                next,
                now.saturating_add(SAMPLE_MS),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_err()
    {
        return;
    }
    if let Some((budget, used)) = crate::dxgi::non_local_memory(device) {
        let was_pressured = SHARED_PRESSURED.load(Ordering::Relaxed);
        let was_critical = SHARED_CRITICAL.load(Ordering::Relaxed);
        let (pressured, critical) = next_shared_pressure(was_pressured, was_critical, budget, used);
        SHARED_PRESSURED.store(pressured, Ordering::Relaxed);
        SHARED_CRITICAL.store(critical, Ordering::Relaxed);
        if critical && !was_critical {
            tracing::warn!(
                shared_mib = used >> 20,
                shared_budget_mib = budget >> 20,
                "the WDDM shared memory segment is critical: retired memory is dropped and snapshot rooms are not kept"
            );
        } else if pressured && !was_pressured && !was_critical {
            tracing::info!(
                shared_mib = used >> 20,
                shared_budget_mib = budget >> 20,
                "the WDDM shared memory segment is pressured"
            );
        } else if !pressured && (was_pressured || was_critical) {
            tracing::info!(
                shared_mib = used >> 20,
                shared_budget_mib = budget >> 20,
                "the WDDM shared memory segment is back under its budget"
            );
        }
    }
    let status = memory_status();
    let commit = status.is_some_and(|(available, _)| commit_critical(available));
    let was = COMMIT_CRITICAL.swap(commit, Ordering::Relaxed);
    if commit && !was {
        tracing::warn!(
            commit_critical_mib = CRITICAL_COMMIT >> 20,
            "the OS commit is nearly spent: retired memory is dropped and snapshot rooms are not kept"
        );
    }
    if let Some((_, load)) = status {
        let was = RAM_SHORT.load(Ordering::Relaxed);
        let short = next_ram_short(was, load);
        RAM_SHORT.store(short, Ordering::Relaxed);
        if short != was {
            tracing::info!(
                load_pct = load,
                short,
                "the host's RAM {}",
                if short {
                    "is short: idle spare buffer heaps go back to the OS"
                } else {
                    "is no longer short"
                }
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    /// A budget the percentages of which are exact.
    const BUDGET: u64 = 100 * GIB;

    fn share(pct: u64) -> (u64, u64) {
        (BUDGET, BUDGET * pct / 100)
    }

    #[test]
    fn a_zero_budget_means_no_pressure() {
        assert_eq!(next_shared_pressure(false, false, 0, 123), (false, false));
    }

    #[test]
    fn the_shared_pressure_starts_at_80_and_88_percent() {
        let (budget, used) = share(79);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (false, false)
        );
        let (budget, used) = share(80);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (true, false)
        );
        let (budget, used) = share(87);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (true, false)
        );
        let (budget, used) = share(88);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (true, true)
        );
    }

    #[test]
    fn the_shared_pressure_is_held_until_72_and_82_percent() {
        // Critical holds to 82 %, then falls to pressured to 72 %, then off.
        let (budget, used) = share(83);
        assert_eq!(next_shared_pressure(true, true, budget, used), (true, true));
        let (budget, used) = share(81);
        assert_eq!(
            next_shared_pressure(true, true, budget, used),
            (true, false)
        );
        let (budget, used) = share(73);
        assert_eq!(
            next_shared_pressure(true, false, budget, used),
            (true, false)
        );
        let (budget, used) = share(71);
        assert_eq!(
            next_shared_pressure(true, false, budget, used),
            (false, false)
        );
    }

    #[test]
    fn a_reading_near_the_edge_flips_nothing() {
        // Rising past no line and falling under none, from both states.
        let (budget, used) = share(72);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (false, false)
        );
        assert_eq!(
            next_shared_pressure(true, false, budget, used),
            (true, false)
        );
        let (budget, used) = share(82);
        assert_eq!(next_shared_pressure(true, true, budget, used), (true, true));
    }

    #[test]
    fn the_commit_is_critical_past_its_reserve() {
        assert!(commit_critical(CRITICAL_COMMIT - 1));
        assert!(commit_critical(0));
        assert!(!commit_critical(CRITICAL_COMMIT));
        assert!(!commit_critical(4 * GIB));
    }

    /// The RAM gets short at 90 % in use and stays so down to 84 %, so a
    /// load near either line does not flip it at every reading.
    #[test]
    fn the_ram_is_short_from_90_percent_and_held_to_84() {
        assert!(!next_ram_short(false, RAM_SHORT_ON - 1));
        assert!(next_ram_short(false, RAM_SHORT_ON));
        assert!(next_ram_short(false, 100));
        assert!(next_ram_short(true, RAM_SHORT_ON - 1), "held");
        assert!(next_ram_short(true, RAM_SHORT_OFF));
        assert!(!next_ram_short(true, RAM_SHORT_OFF - 1));
        assert!(!next_ram_short(false, RAM_SHORT_OFF), "not reached yet");
    }

    #[test]
    fn one_hundred_percent_is_always_critical_whatever_came_before() {
        let (budget, used) = share(100);
        assert_eq!(
            next_shared_pressure(false, false, budget, used),
            (true, true)
        );
        assert_eq!(
            next_shared_pressure(true, false, budget, used),
            (true, true)
        );
        assert_eq!(next_shared_pressure(true, true, budget, used), (true, true));
    }
}
