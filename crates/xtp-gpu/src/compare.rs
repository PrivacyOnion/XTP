//! AVX2-accelerated buffer comparison with scalar fallback.
//!
//! Used by copy-back scanning ([`differ`]), dword-run discovery
//! ([`word_runs`]), and three-way merge scanning ([`first_change`],
//! [`first_same`]) on slices that are already safely mapped and readable.
//! AVX2 paths are chosen at runtime: the CPU's answer is asked once and
//! kept, so a call in a tight loop (a piece of a copy-back scan, a run of
//! a merge) costs a load of it, not a feature query.

/// Whether the CPU has AVX2, asked once (`std::arch::is_x86_feature_detected!`
/// caches per feature too, but behind an atomic bitset each call reloads).
#[cfg(target_arch = "x86_64")]
fn avx2() -> bool {
    static AVX2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Returns whether two equal-length slices differ in any byte.
pub(crate) fn differ(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return true;
    }
    // The same slice: the copy-back compares a piece with its preimage,
    // which a copy-back that put the very same bytes back made equal —
    // answered without a walk of the bytes.
    if std::ptr::eq(a.as_ptr(), b.as_ptr()) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 32 && avx2() {
        // SAFETY: AVX2 support was checked at runtime and both slices have the
        // same length.
        return unsafe { differ_avx2(a, b) };
    }
    differ_scalar(a, b)
}

fn differ_scalar(a: &[u8], b: &[u8]) -> bool {
    a != b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn differ_avx2(a: &[u8], b: &[u8]) -> bool {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_setzero_si256, _mm256_testz_si256,
        _mm256_xor_si256,
    };

    let blocks = a.len() / 32;
    let mut at = 0;
    // Eight vectors a step (256 bytes, two cache lines) across four
    // independent accumulators: breaks the loop-carried `vpor` dependency chain
    // for clean-slice copy-back scans.
    while at + 8 <= blocks {
        let mut any0 = _mm256_setzero_si256();
        let mut any1 = _mm256_setzero_si256();
        let mut any2 = _mm256_setzero_si256();
        let mut any3 = _mm256_setzero_si256();
        // SAFETY: `at + 8 <= blocks` ensures `at * 32 + 256 <= a.len() == b.len()`.
        unsafe {
            let ap = a.as_ptr().add(at * 32);
            let bp = b.as_ptr().add(at * 32);
            for (k, acc) in [
                (0, &mut any0),
                (2, &mut any1),
                (4, &mut any2),
                (6, &mut any3),
            ] {
                let x0 = _mm256_loadu_si256(ap.add(k * 32).cast::<__m256i>());
                let y0 = _mm256_loadu_si256(bp.add(k * 32).cast::<__m256i>());
                let x1 = _mm256_loadu_si256(ap.add((k + 1) * 32).cast::<__m256i>());
                let y1 = _mm256_loadu_si256(bp.add((k + 1) * 32).cast::<__m256i>());
                *acc = _mm256_or_si256(*acc, _mm256_xor_si256(x0, y0));
                *acc = _mm256_or_si256(*acc, _mm256_xor_si256(x1, y1));
            }
        }
        let any = _mm256_or_si256(_mm256_or_si256(any0, any1), _mm256_or_si256(any2, any3));
        if _mm256_testz_si256(any, any) == 0 {
            return true;
        }
        at += 8;
    }
    if at < blocks {
        let mut any = _mm256_setzero_si256();
        while at < blocks {
            // SAFETY: `at * 32 + 32 <= blocks * 32 <= a.len() == b.len()`.
            let (x, y) = unsafe {
                (
                    _mm256_loadu_si256(a.as_ptr().add(at * 32).cast::<__m256i>()),
                    _mm256_loadu_si256(b.as_ptr().add(at * 32).cast::<__m256i>()),
                )
            };
            any = _mm256_or_si256(any, _mm256_xor_si256(x, y));
            at += 1;
        }
        if _mm256_testz_si256(any, any) == 0 {
            return true;
        }
    }
    differ_scalar(&a[blocks * 32..], &b[blocks * 32..])
}

/// Finds all contiguous runs `(offset, len)` of aligned dwords (relative to
/// base address `at`, clamped to `0..a.len()` at unaligned ends) where `a`
/// and `b` differ in at least one byte.
pub(crate) fn word_runs(at: usize, a: &[u8], b: &[u8], runs: &mut Vec<(usize, usize)>) {
    assert_eq!(a.len(), b.len());
    runs.clear();
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 32 && avx2() {
        // SAFETY: AVX2 support was checked at runtime and both slices have the
        // same length.
        return unsafe { word_runs_avx2_into(at, a, b, runs) };
    }
    word_runs_scalar_into(at, a, b, runs)
}

fn push_run(runs: &mut Vec<(usize, usize)>, from: usize, len: usize) {
    match runs.last_mut() {
        Some((start, n)) if *start + *n == from => *n += len,
        _ => runs.push((from, len)),
    }
}

fn word_runs_scalar_into(at: usize, a: &[u8], b: &[u8], runs: &mut Vec<(usize, usize)>) {
    let n = a.len();
    let head = ((4 - (at & 3)) & 3).min(n);
    if head > 0 && a[..head] != b[..head] {
        push_run(runs, 0, head);
    }
    let tail = head + ((n - head) & !3);
    let mut i = head;
    while i < tail {
        // SAFETY: `i + 4 <= tail <= n == a.len() == b.len()`; unaligned loads of mapped bytes.
        let (wa, wb) = unsafe {
            (
                a.as_ptr().add(i).cast::<u32>().read_unaligned(),
                b.as_ptr().add(i).cast::<u32>().read_unaligned(),
            )
        };
        if wa != wb {
            push_run(runs, i, 4);
        }
        i += 4;
    }
    if tail < n && a[tail..] != b[tail..] {
        push_run(runs, tail, n - tail);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2_into(at: usize, a: &[u8], b: &[u8], runs: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::{
        __m256i, _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
    };

    let n = a.len();
    let head = ((4 - (at & 3)) & 3).min(n);
    if head > 0 && a[..head] != b[..head] {
        push_run(runs, 0, head);
    }
    let tail = head + ((n - head) & !3);
    let mut i = head;
    while i + 256 <= tail {
        let mut mask = 0u64;
        for k in 0..8 {
            // SAFETY: `i + 32 * k + 32 <= i + 256 <= tail <= n == a.len() == b.len()`.
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(a.as_ptr().add(i + 32 * k).cast::<__m256i>()),
                    _mm256_loadu_si256(b.as_ptr().add(i + 32 * k).cast::<__m256i>()),
                )
            };
            let diff_byte = (!_mm256_movemask_ps(_mm256_castsi256_ps(same))) as u8;
            mask |= u64::from(diff_byte) << (8 * k);
        }
        while mask != 0 {
            let first = mask.trailing_zeros();
            let count = (mask >> first).trailing_ones();
            push_run(runs, i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            mask &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 32 <= tail {
        // SAFETY: `i + 32 <= tail <= n == a.len() == b.len()`.
        let same = unsafe {
            _mm256_cmpeq_epi32(
                _mm256_loadu_si256(a.as_ptr().add(i).cast::<__m256i>()),
                _mm256_loadu_si256(b.as_ptr().add(i).cast::<__m256i>()),
            )
        };
        let mut mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(same))) as u8;
        while mask != 0 {
            let first = mask.trailing_zeros();
            let count = (mask >> first).trailing_ones();
            push_run(runs, i + 4 * first as usize, 4 * count as usize);
            if first + count >= 8 {
                break;
            }
            mask &= u8::MAX << (first + count);
        }
        i += 32;
    }
    while i < tail {
        if a[i..i + 4] != b[i..i + 4] {
            push_run(runs, i, 4);
        }
        i += 4;
    }
    if tail < n && a[tail..] != b[tail..] {
        push_run(runs, tail, n - tail);
    }
}

/// Maximal runs of differing bytes. Equal bytes inside a changed dword
/// must stay out of the stores, even if the title matched at read time.
pub(crate) fn byte_runs(a: &[u8], b: &[u8], runs: &mut Vec<(usize, usize)>) {
    assert_eq!(a.len(), b.len());
    runs.clear();
    let mut at = 0;
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 64 && avx2() {
        // SAFETY: AVX2 was checked and the slices have equal lengths.
        at = unsafe { byte_runs_avx2(a, b, runs) };
    }
    while at < a.len() {
        let from = first_change_scalar(a, b, at);
        if from == a.len() {
            break;
        }
        at = first_same_scalar(a, b, from);
        push_run(runs, from, at - from);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn byte_runs_avx2(a: &[u8], b: &[u8], runs: &mut Vec<(usize, usize)>) -> usize {
    use std::arch::x86_64::{_mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    let mut at = 0;
    while at + 64 <= a.len() {
        let mask_at = |offset: usize| {
            // SAFETY: the two unaligned 32-byte loads per slice fit in this block.
            let same = unsafe {
                _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.as_ptr().add(offset).cast()),
                    _mm256_loadu_si256(b.as_ptr().add(offset).cast()),
                )
            };
            u64::from(!_mm256_movemask_epi8(same) as u32)
        };
        let mut mask = mask_at(at) | (mask_at(at + 32) << 32);
        if mask == u64::MAX {
            push_run(runs, at, 64);
            at += 64;
            continue;
        }
        while mask != 0 {
            let first = mask.trailing_zeros();
            let count = (mask >> first).trailing_ones();
            push_run(runs, at + first as usize, count as usize);
            // Adding the lowest set bit carries through the whole run.
            mask &= mask.wrapping_add(1u64 << first);
        }
        at += 64;
    }
    at
}

/// First offset from `at` where `a` and `b` differ (`a.len()` if equal).
pub(crate) fn first_change(a: &[u8], b: &[u8], at: usize) -> usize {
    assert_eq!(a.len(), b.len());
    let at = at.min(a.len());
    #[cfg(target_arch = "x86_64")]
    if a.len().saturating_sub(at) >= 32 && avx2() {
        // SAFETY: AVX2 support was checked at runtime and both slices have the
        // same length.
        return unsafe { first_change_avx2(a, b, at) };
    }
    first_change_scalar(a, b, at)
}

fn first_change_scalar(a: &[u8], b: &[u8], mut at: usize) -> usize {
    while at + 8 <= a.len() {
        let x = word(a, at) ^ word(b, at);
        if x != 0 {
            return at + (x.trailing_zeros() / 8) as usize;
        }
        at += 8;
    }
    while at < a.len() && a[at] == b[at] {
        at += 1;
    }
    at
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_change_avx2(a: &[u8], b: &[u8], mut at: usize) -> usize {
    use std::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    // Two vectors a step, one mask of both: half the loop's steps of the
    // 32-byte walk for the first changed byte of a long clean span.
    while at + 64 <= a.len() {
        // SAFETY: `at + 64 <= a.len() == b.len()`.
        let mask = unsafe {
            (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.as_ptr().add(at).cast::<__m256i>()),
                _mm256_loadu_si256(b.as_ptr().add(at).cast::<__m256i>()),
            )) as u32 as u64)
                | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.as_ptr().add(at + 32).cast::<__m256i>()),
                    _mm256_loadu_si256(b.as_ptr().add(at + 32).cast::<__m256i>()),
                )) as u32 as u64)
                    << 32)
        };
        if mask != u64::MAX {
            return at + (!mask).trailing_zeros() as usize;
        }
        at += 64;
    }
    while at + 32 <= a.len() {
        // SAFETY: `at + 32 <= a.len() == b.len()`.
        let same = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.as_ptr().add(at).cast::<__m256i>()),
                _mm256_loadu_si256(b.as_ptr().add(at).cast::<__m256i>()),
            )
        };
        let mask = _mm256_movemask_epi8(same) as u32;
        if mask != u32::MAX {
            return at + (!mask).trailing_zeros() as usize;
        }
        at += 32;
    }
    first_change_scalar(a, b, at)
}

/// First offset from `at` where `a` and `b` are equal (`a.len()` if none).
pub(crate) fn first_same(a: &[u8], b: &[u8], at: usize) -> usize {
    assert_eq!(a.len(), b.len());
    let at = at.min(a.len());
    #[cfg(target_arch = "x86_64")]
    if a.len().saturating_sub(at) >= 32 && avx2() {
        // SAFETY: AVX2 support was checked at runtime and both slices have the
        // same length.
        return unsafe { first_same_avx2(a, b, at) };
    }
    first_same_scalar(a, b, at)
}

fn first_same_scalar(a: &[u8], b: &[u8], mut at: usize) -> usize {
    const ONES: u64 = u64::from_le_bytes([1; 8]);
    const HIGHS: u64 = u64::from_le_bytes([0x80; 8]);
    while at + 8 <= a.len() {
        let x = word(a, at) ^ word(b, at);
        let zero = x.wrapping_sub(ONES) & !x & HIGHS;
        if zero != 0 {
            return at + (zero.trailing_zeros() / 8) as usize;
        }
        at += 8;
    }
    while at < a.len() && a[at] != b[at] {
        at += 1;
    }
    at
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_same_avx2(a: &[u8], b: &[u8], mut at: usize) -> usize {
    use std::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    // Two vectors a step, as [`first_change_avx2`]: the first equal byte of
    // a long changed span.
    while at + 64 <= a.len() {
        // SAFETY: `at + 64 <= a.len() == b.len()`.
        let mask = unsafe {
            (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.as_ptr().add(at).cast::<__m256i>()),
                _mm256_loadu_si256(b.as_ptr().add(at).cast::<__m256i>()),
            )) as u32 as u64)
                | ((_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.as_ptr().add(at + 32).cast::<__m256i>()),
                    _mm256_loadu_si256(b.as_ptr().add(at + 32).cast::<__m256i>()),
                )) as u32 as u64)
                    << 32)
        };
        if mask != 0 {
            return at + mask.trailing_zeros() as usize;
        }
        at += 64;
    }
    while at + 32 <= a.len() {
        // SAFETY: `at + 32 <= a.len() == b.len()`.
        let same = unsafe {
            _mm256_cmpeq_epi8(
                _mm256_loadu_si256(a.as_ptr().add(at).cast::<__m256i>()),
                _mm256_loadu_si256(b.as_ptr().add(at).cast::<__m256i>()),
            )
        };
        let mask = _mm256_movemask_epi8(same) as u32;
        if mask != 0 {
            return at + mask.trailing_zeros() as usize;
        }
        at += 32;
    }
    first_same_scalar(a, b, at)
}

fn word(bytes: &[u8], at: usize) -> u64 {
    // SAFETY: `at + 8 <= bytes.len()` (the callers' 8-byte step); an
    // unaligned load of mapped bytes, in place of a copy through a bounds
    // check a step.
    unsafe { bytes.as_ptr().add(at).cast::<u64>().read_unaligned() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word_runs_check(at: usize, a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
        let mut runs = vec![(10, 10)];
        word_runs(at, a, b, &mut runs);
        runs
    }

    fn word_runs_scalar_check(at: usize, a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        word_runs_scalar_into(at, a, b, &mut runs);
        runs
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn word_runs_avx2_check(at: usize, a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        // SAFETY: the test checks AVX2 at runtime and passes equal-length slices.
        unsafe { word_runs_avx2_into(at, a, b, &mut runs) };
        runs
    }

    #[test]
    fn byte_runs_preserve_gaps_and_join_across_vectors_and_tail() {
        let old = [0u8; 131];
        let mut host = old;
        let mut runs = vec![(0, 1)];
        for mask in 0..256u16 {
            for (i, byte) in host.iter_mut().enumerate() {
                *byte = ((mask >> (i % 8)) & 1) as u8;
            }
            host[30..67].fill(1);
            host[126..].fill(1);
            for start in 0..4 {
                for end in [start, 31, 32, 33, 128, 131] {
                    let mut expected = Vec::new();
                    for (i, &byte) in host[start..end].iter().enumerate() {
                        if byte != 0 {
                            push_run(&mut expected, i, 1);
                        }
                    }
                    byte_runs(&host[start..end], &old[start..end], &mut runs);
                    assert_eq!(runs, expected);
                }
            }
        }
    }

    /// Run optimized with --ignored --nocapture. Time exact run discovery
    /// and consumption on a 64 KiB piece, excluding title stores and faults.
    #[test]
    #[ignore = "microbenchmark"]
    fn copy_back_byte_runs_cost() {
        use std::{hint::black_box, time::Instant};

        let old = vec![0u8; 64 << 10];
        for (label, stride, width) in [
            ("clean", 1, 0),
            ("sparse", 4096, 13),
            ("fragmented", 20, 13),
            ("dense", 256, 256),
        ] {
            let mut host = old.clone();
            for span in host.chunks_mut(stride) {
                let len = width.min(span.len());
                span[..len].fill(1);
            }
            let mut runs = Vec::new();
            for exact in [false, true] {
                let mut sample = || {
                    let (a, b) = (black_box(&host[..]), black_box(&old[..]));
                    if exact {
                        byte_runs(a, b, &mut runs);
                        for &run in &runs {
                            black_box(run);
                        }
                    } else {
                        word_runs(0, a, b, &mut runs);
                        for &(from, len) in &runs {
                            let end = from + len;
                            let mut at = from;
                            while at < end {
                                let run = first_change(&a[..end], &b[..end], at);
                                if run == end {
                                    break;
                                }
                                at = first_same(&a[..end], &b[..end], run);
                                black_box((run, at - run));
                            }
                        }
                    }
                };
                sample();
                let now = Instant::now();
                for _ in 0..2048 {
                    sample();
                }
                let path = if exact { "after" } else { "before" };
                println!(
                    "{label} {path}: {} ns/piece",
                    now.elapsed().as_nanos() / 2048
                );
            }
        }
    }

    /// `differ` answers a slice against itself false without a walk of the
    /// bytes, and the same bytes under two pointers false as well.
    #[test]
    fn differ_answers_a_slice_against_itself_false() {
        let bytes: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        assert!(!differ(&bytes, &bytes), "the same slice");
        let copy = bytes.clone();
        assert!(!differ(&bytes, &copy), "equal bytes, other pointers");
        let mut other = bytes.clone();
        other[50] ^= 1;
        assert!(differ(&bytes, &other), "one byte differs");
        assert!(differ(&bytes[..10], &bytes[..11]), "lengths differ");
    }

    #[test]
    fn first_change_and_first_same_agree_across_64_byte_steps() {
        // The two-vector step of the AVX2 walks: a change at every offset
        // around and past the 64-byte boundary, in clean and changed spans
        // that cross it, must answer as the byte loop does.
        let len = 320;
        let base: Vec<u8> = (0..len).map(|i| ((i * 7) ^ 0x3c) as u8).collect();
        let mut changed = base.clone();
        for i in 0..len {
            changed[i] ^= 0xa5;
            let a = &base[..];
            let b = &changed[..];
            assert_eq!(first_change(a, b, 0), i);
            assert_eq!(first_change_scalar(a, b, 0), i);
            // The same walk from inside: first equal byte after the change.
            assert_eq!(first_same(b, a, i), i + 1);
            assert_eq!(first_same_scalar(b, a, i), i + 1);
            changed[i] ^= 0xa5;
        }
        // Long spans: one change at or after the walk's start, the rest
        // equal (and the reverse: no equal byte in a changed span).
        for at in [0usize, 31, 32, 33, 63, 64, 65, 127, 128, 191, 192, 255, 256] {
            for step in [0usize, 31, 63, 64] {
                let Some(at_change) = at.checked_add(step).filter(|&i| i < len) else {
                    continue;
                };
                changed[at_change] ^= 0xa5;
                assert_eq!(first_change(&base, &changed, at), at_change);
                assert_eq!(first_change_scalar(&base, &changed, at), at_change);
                changed[at_change] ^= 0xa5;
            }
            changed[at..].fill(0xff);
            let first_same_expected = (at..len).find(|&i| changed[i] == base[i]).unwrap_or(len);
            assert_eq!(first_same(&base, &changed, at), first_same_expected);
            assert_eq!(first_same_scalar(&base, &changed, at), first_same_expected);
            changed[at..].copy_from_slice(&base[at..]);
        }
    }

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 8) as usize
        }
    }

    #[test]
    fn avx2_and_scalar_agree_on_random_unaligned_buffers() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;

        let mut rng = Random(0x5eed_cafe_1234_5678);
        let backing_len = 8192 + 64;
        let base_a: Vec<u8> = (0..backing_len).map(|_| rng.next() as u8).collect();
        let mut base_b = base_a.clone();

        // Exercise a wide matrix of unaligned starts, unaligned ends, edge sizes,
        // single-byte flips, dense flips, and all-equal / all-different cases.
        let lengths = [
            0usize, 1, 2, 3, 4, 5, 7, 8, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
            511, 512, 513, 1000, 4095, 4096, 4097,
        ];
        for &len in &lengths {
            for start_a in [0usize, 1, 2, 3, 5, 17, 31] {
                let start_b = (start_a + (rng.next() % 7)) % 32;
                let base_addr = rng.next() & 0xffff;
                let a = &base_a[start_a..start_a + len];
                base_b[start_b..start_b + len].copy_from_slice(a);

                // Equal case.
                {
                    let b = &base_b[start_b..start_b + len];
                    assert_eq!(differ(a, b), differ_scalar(a, b));
                    assert_eq!(
                        word_runs_check(base_addr, a, b),
                        word_runs_scalar_check(base_addr, a, b)
                    );
                    assert_eq!(first_change(a, b, 0), first_change_scalar(a, b, 0));
                    assert_eq!(first_same(a, b, 0), first_same_scalar(a, b, 0));
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        // SAFETY: `has_avx2` checked above.
                        unsafe {
                            assert!(!differ_avx2(a, b));
                            assert_eq!(
                                word_runs_avx2_check(base_addr, a, b),
                                word_runs_scalar_check(base_addr, a, b)
                            );
                            assert_eq!(first_change_avx2(a, b, 0), len);
                            assert_eq!(first_same_avx2(a, b, 0), 0);
                        }
                    }
                }

                if len == 0 {
                    continue;
                }

                // Single-byte flip at start, middle, and end.
                for flip in [0, len / 2, len - 1] {
                    base_b[start_b + flip] ^= 0x81;
                    let b = &base_b[start_b..start_b + len];
                    assert!(differ(a, b));
                    assert_eq!(
                        word_runs_check(base_addr, a, b),
                        word_runs_scalar_check(base_addr, a, b)
                    );
                    assert_eq!(first_change(a, b, 0), flip);
                    assert_eq!(first_change(a, b, 0), first_change_scalar(a, b, 0));
                    assert_eq!(first_same(a, b, flip), first_same_scalar(a, b, flip));
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        // SAFETY: `has_avx2` checked above.
                        unsafe {
                            assert!(differ_avx2(a, b));
                            assert_eq!(
                                word_runs_avx2_check(base_addr, a, b),
                                word_runs_scalar_check(base_addr, a, b)
                            );
                            assert_eq!(first_change_avx2(a, b, 0), flip);
                            assert_eq!(first_same_avx2(a, b, flip), first_same_scalar(a, b, flip));
                        }
                    }
                    base_b[start_b + flip] ^= 0x81;
                }
            }
        }

        // Random sparse and dense diffs across 400 rounds.
        for _ in 0..400 {
            let start_a = rng.next() % 37;
            let start_b = rng.next() % 37;
            let len = 1 + rng.next() % 4096;
            let base_addr = rng.next() & 0xffff;
            let a = &base_a[start_a..start_a + len];
            base_b[start_b..start_b + len].copy_from_slice(a);

            let flips = rng.next() % 120;
            for _ in 0..flips {
                let at = rng.next() % len;
                let span = (1 + rng.next() % 24).min(len - at);
                for k in at..at + span {
                    base_b[start_b + k] ^= (1 + (rng.next() % 255)) as u8;
                }
            }
            let b = &base_b[start_b..start_b + len];
            let scalar_diff = differ_scalar(a, b);
            let scalar_runs = word_runs_scalar_check(base_addr, a, b);
            assert_eq!(differ(a, b), scalar_diff);
            assert_eq!(word_runs_check(base_addr, a, b), scalar_runs);
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: `has_avx2` checked above.
                unsafe {
                    assert_eq!(differ_avx2(a, b), scalar_diff);
                    assert_eq!(word_runs_avx2_check(base_addr, a, b), scalar_runs);
                }
            }

            let mut cursor = 0;
            while cursor < len {
                let reference = (cursor..len).find(|&i| a[i] != b[i]).unwrap_or(len);
                let c_scalar = first_change_scalar(a, b, cursor);
                assert_eq!(c_scalar, reference);
                assert_eq!(first_change(a, b, cursor), c_scalar);
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: `has_avx2` checked above.
                    assert_eq!(unsafe { first_change_avx2(a, b, cursor) }, c_scalar);
                }
                if c_scalar == len {
                    break;
                }
                let reference = (c_scalar..len).find(|&i| a[i] == b[i]).unwrap_or(len);
                let s_scalar = first_same_scalar(a, b, c_scalar);
                assert_eq!(s_scalar, reference);
                assert_eq!(first_same(a, b, c_scalar), s_scalar);
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: `has_avx2` checked above.
                    assert_eq!(unsafe { first_same_avx2(a, b, c_scalar) }, s_scalar);
                }
                cursor = s_scalar;
            }
        }
    }

    #[test]
    fn differ_avx2_and_scalar_agree_across_256_byte_chunks() {
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

        for len in [255usize, 256, 257, 288, 511, 512, 545] {
            let a: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(13) ^ 0x5a) as u8)
                .collect();
            let mut b = a.clone();
            assert!(!differ(&a, &b));
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: `has_avx2` checked above.
                assert!(!unsafe { differ_avx2(&a, &b) });
            }
            for flip in [0, 31, 32, 64, 128, 255, len - 1] {
                if flip >= len {
                    continue;
                }
                b[flip] ^= 0x01;
                assert!(differ(&a, &b));
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: `has_avx2` checked above.
                    assert!(unsafe { differ_avx2(&a, &b) });
                }
                b[flip] ^= 0x01;
            }
        }
    }
}
