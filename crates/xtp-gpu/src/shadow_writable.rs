//! The least size of a title buffer the title made unordered-access whose
//! copy goes to the card's memory. Kept beside `crate::shadow`, whose size
//! an asset policy checks.
//!
//! Every GPU write into a copy in system memory makes the CPU wait for the
//! earlier submissions (`Batch::gpu_write`), while a copy on the card lets
//! its card passes wait on the GPU. In a world session about 740 GPU-written
//! ranges a frame landed in buffers under the card's least size (1 MiB),
//! and the CPU waited 47 to 209 ms a frame there.

/// The least bytes of a writable buffer's copy on the card:
/// `XTP_CARD_WRITABLE_MIN_KB` (64), floored at 64 KiB; `0` gives such
/// buffers the same least size as the others.
pub(super) fn least_for(value: Option<&str>) -> Option<u64> {
    let kb = value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(64);
    (kb != 0).then(|| (kb << 10).max(1 << 16))
}

/// The least size of a writable buffer's copy on the card, given the
/// others' (`normal`): the smaller of `normal` and [`least_for`]
/// `XTP_CARD_WRITABLE_MIN_KB`, read once.
pub(super) fn least(normal: u64) -> u64 {
    static LEAST: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let own =
        *LEAST.get_or_init(|| least_for(std::env::var("XTP_CARD_WRITABLE_MIN_KB").ok().as_deref()));
    own.map_or(normal, |own| own.min(normal))
}

/// A title buffer exists at `start` (`len` bytes), as tests make them.
#[cfg(test)]
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    register_as(resource, start, len, false);
}

/// A title buffer exists at `start` (`len` bytes); `writable` if the title
/// made it unordered-access.
pub(crate) fn register_as(resource: usize, start: u64, len: u64, writable: bool) {
    let mut map = super::buffers();
    map.insert((start, resource), len);
    if let Some(e) = map.entries.get_mut(&(start, resource)) {
        e.writable = writable;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writable_least_defaults_to_64_kib_and_zero_turns_it_off() {
        assert_eq!(least_for(None), Some(1 << 16));
        assert_eq!(least_for(Some(" 32 ")), Some(1 << 16));
        assert_eq!(least_for(Some("128")), Some(128 << 10));
        assert_eq!(least_for(Some("not a number")), Some(1 << 16));
        assert_eq!(least_for(Some("0")), None);
    }
}
