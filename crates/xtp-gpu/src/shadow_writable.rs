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

/// Whether the copy of the buffer at `key`, ending at `end`, is a writable
/// buffer's: the title made it unordered-access, or a buffer holding all
/// of it (another view of the same memory, or a bigger buffer the title
/// places it in). The copy of the innermost buffer is what shaders write
/// through the outer one's views. In a world session, refreshes waited 1
/// to 2 a frame, 15 to 79 ms, for submissions writing copies in system
/// memory of buffers under 64 KiB the title did not make unordered-access.
pub(super) fn over(map: &super::BufferTable, key: (u64, usize), end: u64) -> bool {
    let writable = |k: &(u64, usize)| map.entries.get(k).is_some_and(|e| e.writable);
    writable(&key) || map.covering(key.0, end).any(|(k, _)| writable(k))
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

/// For the count of refreshes' waits by reason: the kind of a copy in
/// system memory, a window of loose title memory (0), else a title
/// buffer's under 64 KiB (1), under 1 MiB (2) or larger (3).
#[cfg(feature = "diagnostics")]
pub(crate) fn kind(shadow: &super::Shadow) -> usize {
    let key = (shadow.start, shadow.len);
    let windows = super::lock(&super::LOOSE);
    if windows
        .get(&key)
        .is_some_and(|s| std::ptr::eq(&**s, shadow))
    {
        return 0;
    }
    match shadow.len {
        ..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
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
