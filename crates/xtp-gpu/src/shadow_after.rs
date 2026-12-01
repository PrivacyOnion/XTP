//! A copy in the card's memory's `after` ([`super::Card`]): system memory
//! where the card copies what a submission's GPU work wrote, at its offsets
//! in the copy (the pieces whose hash changed, and the destinations of its
//! GPU copies), for the copy-back to read. Kept beside `crate::shadow`,
//! whose size an asset policy checks.
//!
//! It is made when a submission first writes the copy ([`make`], from
//! `cards_around`), not with the copy: many big title buffers are only
//! read by the GPU, and a D3D12 buffer in system memory stays in RAM while
//! the GPU may use it. In a world session the copies on the card held 627
//! MiB of such buffers for 11 to 13 MB a frame that the GPU changed, with
//! the process at 19 GiB of private bytes on a host of 16 GiB, paging.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::Card;

/// The buffer, and where it is mapped.
pub(super) struct After {
    buffer: ID3D12Resource,
    data: *mut u8,
    bytes: u64,
}

impl Drop for After {
    fn drop(&mut self) {
        MADE.fetch_sub(1, Ordering::Relaxed);
        BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Afters that live, and their bytes.
static MADE: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// An after of `bytes` bytes made already (tests).
#[cfg(test)]
pub(super) fn made(
    buffer: ID3D12Resource,
    data: *mut u8,
    bytes: u64,
) -> std::sync::OnceLock<After> {
    MADE.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    std::sync::OnceLock::from(After {
        buffer,
        data,
        bytes,
    })
}

/// Makes `card`'s after if it has none: before a submission's card passes
/// copy into it. Two threads may make one at once; one is kept. Without
/// system memory for it the passes copy onto the card side itself, which
/// changes nothing, and the copy-back finds nothing written: the GPU's
/// writes are lost, which is said.
pub(super) fn make(card: &Card) {
    if card.after.get().is_some() {
        return;
    }
    let made = super::host().and_then(|host| host.shared_buffer(card.bytes));
    let Some((buffer, data)) = made else {
        tracing::error!(
            bytes = card.bytes,
            "no system memory for what the GPU writes into a title buffer's copy on the card: \
             its writes are not copied back"
        );
        return;
    };
    crate::host::name(&buffer, || {
        "what the GPU wrote into a copy on the card".to_owned()
    });
    MADE.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(card.bytes, Ordering::Relaxed);
    let _ = card.after.set(After {
        buffer,
        data,
        bytes: card.bytes,
    });
}

/// The buffer the card's passes copy into: `card`'s after, else `own` (the
/// card side, which copying onto itself leaves as it is).
pub(super) fn buffer<'a>(card: &'a Card, own: &'a ID3D12Resource) -> &'a ID3D12Resource {
    card.after.get().map_or(own, |a| &a.buffer)
}

/// Where the copy-back reads what the card copied: `card`'s after, else
/// `own` (the CPU side, which reads as nothing changed).
pub(super) fn data(card: &Card, own: *mut u8) -> *mut u8 {
    card.after.get().map_or(own, |a| a.data)
}

/// For the summary of the copies on the card: how many have an after.
pub(super) fn summary() -> String {
    format!(
        "{} written by the GPU so far ({} MiB in system memory)",
        MADE.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed) >> 20
    )
}
