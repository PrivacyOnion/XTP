//! A floor under the process's working set (`XTP_WORKING_SET_HOLD`), as a
//! console's title has its memory to itself.
//!
//! A world session on a host of 16 GiB ran with 0.3 to 1.1 GiB of RAM
//! available, the other processes holding 6.7 GiB, and read the disk 200
//! to 2,000 times a second (10 to 108 MB/s) for pages Windows had trimmed
//! from the process, while frames spent up to seconds outside submissions.
//! A hard minimum working set (`SetProcessWorkingSetSizeEx` with
//! `QUOTA_LIMITS_HARDWS_MIN_ENABLE`) keeps that many bytes of the process
//! in RAM: Windows trims the other processes first.
//!
//! `XTP_WORKING_SET_HOLD=1` sets it, `ab` alternates it by A/B phase (read
//! at each present); `XTP_WORKING_SET_MIN_MB` is its size ([`MIN_MB`] by
//! default). Off again, the process gets back the limits it had.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{LazyLock, OnceLock};

use windows_sys::Win32::System::Memory::{
    GetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
    QUOTA_LIMITS_HARDWS_MIN_ENABLE, SetProcessWorkingSetSizeEx,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The floor by default, in MiB: below the 6.3 to 7.3 GiB the process
/// held in a world session, so that Windows can still give it.
const MIN_MB: usize = 6144;

/// What leaves room above the floor (a soft maximum).
const ABOVE: usize = 1 << 30;

static HOLD: LazyLock<xtp_core::ab::Switch<bool>> =
    LazyLock::new(|| xtp_core::ab::switch("XTP_WORKING_SET_HOLD", false));

/// The floor last set: 0 none yet, 1 off, 2 on.
static NOW: AtomicU8 = AtomicU8::new(0);

/// The process's limits before the first floor: minimum and maximum.
static BEFORE: OnceLock<(usize, usize)> = OnceLock::new();

fn min_bytes() -> usize {
    std::env::var("XTP_WORKING_SET_MIN_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(MIN_MB)
        .saturating_mul(1 << 20)
}

/// At each present: sets the floor or takes it away when the switch says
/// otherwise than last time. Nothing while it stays off.
pub(super) fn frame() {
    let on = HOLD.get();
    let want = if on { 2 } else { 1 };
    let was = NOW.swap(want, Ordering::Relaxed);
    if was == want || (was == 0 && !on) {
        return;
    }
    let min = min_bytes();
    match set(on, min) {
        Ok(()) => tracing::info!(
            on,
            min_mib = min >> 20,
            "working set floor {}",
            if on { "set" } else { "taken away" }
        ),
        Err(error) => tracing::warn!(
            on,
            min_mib = min >> 20,
            error,
            "the working set floor could not be changed"
        ),
    }
}

/// The process's working set limits and flags.
fn limits() -> (usize, usize, u32) {
    let (mut min, mut max, mut flags) = (0, 0, 0);
    // SAFETY: our own process, into our own variables.
    unsafe { GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min, &mut max, &mut flags) };
    (min, max, flags)
}

/// Sets a hard floor of `min` bytes (`on`), or the limits from before it.
fn set(on: bool, min: usize) -> Result<(), String> {
    let (old_min, old_max) = *BEFORE.get_or_init(|| {
        let (min, max, _) = limits();
        (min, max)
    });
    let (min, max, flags) = if on {
        if let Err(e) = privilege() {
            return Err(format!("SeIncreaseWorkingSetPrivilege: {e}"));
        }
        let max = old_max.max(min.saturating_add(ABOVE));
        (
            min,
            max,
            QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        )
    } else {
        (
            old_min,
            old_max,
            QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
        )
    };
    // SAFETY: our own process; limits the host checks.
    if unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), min, max, flags) } == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

/// Enables the privilege a working set floor needs: users have it, off.
fn privilege() -> Result<(), String> {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_NOT_ALL_ASSIGNED, GetLastError, LUID};
    use windows_sys::Win32::Security::{
        AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_INC_WORKING_SET_NAME,
        SE_PRIVILEGE_ENABLED, TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES,
    };
    use windows_sys::Win32::System::Threading::OpenProcessToken;
    let mut token = std::ptr::null_mut();
    // SAFETY: our own process's token, into our own variable.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut token) } == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let mut luid = LUID {
        LowPart: 0,
        HighPart: 0,
    };
    // SAFETY: a constant name, into our own variable.
    let found =
        unsafe { LookupPrivilegeValueW(std::ptr::null(), SE_INC_WORKING_SET_NAME, &mut luid) };
    let result = if found == 0 {
        Err(std::io::Error::last_os_error().to_string())
    } else {
        let wanted = TOKEN_PRIVILEGES {
            PrivilegeCount: 1,
            Privileges: [LUID_AND_ATTRIBUTES {
                Luid: luid,
                Attributes: SE_PRIVILEGE_ENABLED,
            }],
        };
        // SAFETY: the token opened above, a sized structure of ours.
        let done = unsafe {
            AdjustTokenPrivileges(
                token,
                0,
                &wanted,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        // SAFETY: a plain read of this thread's last error.
        match (done, unsafe { GetLastError() }) {
            (0, _) => Err(std::io::Error::last_os_error().to_string()),
            (_, ERROR_NOT_ALL_ASSIGNED) => Err("not held by this account".into()),
            _ => Ok(()),
        }
    };
    // SAFETY: the token opened above, closed once.
    unsafe { CloseHandle(token) };
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_floor_is_set_hard_and_taken_away() {
        let (_, _, flags_before) = limits();
        set(true, 64 << 20).expect("a floor of 64 MiB");
        let (min, max, flags) = limits();
        assert_eq!(min, 64 << 20);
        assert!(max >= min + ABOVE, "{max}");
        assert_ne!(flags & QUOTA_LIMITS_HARDWS_MIN_ENABLE, 0, "{flags:#x}");
        set(false, 64 << 20).expect("the limits from before");
        let (min, max, flags) = limits();
        assert_eq!((min, max), *BEFORE.get().unwrap());
        assert_eq!(flags & QUOTA_LIMITS_HARDWS_MIN_ENABLE, 0, "{flags:#x}");
        assert_eq!(
            flags_before & QUOTA_LIMITS_HARDWS_MIN_ENABLE,
            0,
            "{flags_before:#x}"
        );
    }
}
