//! Copies of loose title memory (windows, [`super::loose`]) in the card's
//! memory, unless `XTP_CARD_LOOSE=0`. Kept beside `crate::shadow`, whose
//! size an asset policy checks.
//!
//! A window's copy in system memory is a D3D12 buffer of the system pool,
//! in RAM while resident: in a world session the windows held about 650
//! MiB of that pool, on a host with 0.5 to 2 GiB of RAM left. On the card,
//! a copy's CPU side is a plain heap (`card_cpu_heap_ok`), which the system
//! may page out, and it has no buffer for what the GPU writes until a
//! submission writes it (`shadow_after`). Moving title buffers' copies'
//! CPU sides to heaps took a world session from 1.1 to 2.0 fps median. Two
//! pairs of world sessions, windows on the card against in system memory:
//! 399 against 481 and 442 against 1098 ms a frame median, the system pool
//! at 768 MiB against 1536, no hang.

use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Card;

/// `XTP_CARD_LOOSE` as `value`: `0` off, `1` on, else on (off under test,
/// as the copies of title buffers are off there unless asked).
fn on_for(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => !cfg!(test),
    }
}

/// Whether windows' copies go to the card ([`on_for`]), read once.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on_for(std::env::var("XTP_CARD_LOOSE").ok().as_deref()))
}

/// The buffer of a window of `len` bytes at `start`, where its bytes are
/// mapped for the CPU, and its [`Card`] when it is in the card's memory:
/// there when [`on`] and the card takes it ([`super::card_for`]), else in
/// system memory.
pub(super) fn buffer(
    host: &crate::host::Host,
    start: u64,
    len: u64,
) -> Option<(ID3D12Resource, *mut u8, Option<Card>)> {
    if on()
        && let Some((buffer, data, card)) = super::card_for(host, len, None)
    {
        crate::host::name(&buffer, || {
            format!("title memory {start:#x}+{len:#x} on the card")
        });
        return Some((buffer, data, Some(card)));
    }
    let (buffer, data) = host.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    Some((buffer, data, None))
}

#[cfg(test)]
mod tests {
    use super::on_for;

    #[test]
    fn windows_go_to_the_card_only_when_asked() {
        assert!(on_for(Some("1")));
        assert!(on_for(Some(" 1 ")));
        assert!(!on_for(Some("0")));
        assert!(!on_for(Some("yes")), "under test");
        assert!(!on_for(None), "under test");
    }
}
