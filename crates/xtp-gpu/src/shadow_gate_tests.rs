//! GPU writes through a copy on the card while an earlier submission writing
//! the same piece of it is in flight (`Batch::gpu_write`).

use super::*;

/// Submits `list` while `gate` holds the GPU, on a thread of its own:
/// whether it waited (for 2 s) for what the gate holds. Opens the gate.
fn waits_behind(
    host: &crate::host::Host,
    list: HostList,
    gate: &mut crate::host::submissions::Gate,
) -> bool {
    struct SendList(HostList);
    // SAFETY: D3D12 command lists are free-threaded; one thread submits it.
    unsafe impl Send for SendList {}
    let list = SendList(list);
    let (done, rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            let list = list;
            host.execute(&[&list.0]);
            let _ = done.send(());
        });
        let waited = rx.recv_timeout(std::time::Duration::from_secs(2)).is_err();
        gate.open();
        waited
    })
}

/// Title memory of `len` bytes, write-watched, registered as a title
/// buffer, and its copy holding it all, as an earlier frame leaves it.
fn held_buffer(host: &crate::host::Host, resource: usize, len: u64) -> (u64, Arc<Shadow>) {
    let at = crate::host::submissions::watched(len as usize) as u64;
    register(resource, at, len);
    let shadow = find(at, len).unwrap();
    let s0 = host.new_list().unwrap();
    shadow.refresh(&s0, at, len);
    s0.close();
    host.execute(&[&s0]);
    host.drain();
    (at, shadow)
}

/// Two submissions write the same 64 KiB piece of a copy on the card, in
/// write-watched title memory: the second is prepared and submitted while
/// the first is held on the GPU (its card passes wait there for the first's
/// copy-back), and the title writes one of the first's words after both
/// are submitted. The first's merge keeps the title's word; the second
/// declares it too, and its merge must not take the card's word (the
/// first's) for a write of its own.
#[test]
fn a_write_in_a_piece_in_flight_waits_on_the_gpu_and_keeps_title_writes() {
    write_in_a_piece_in_flight(
        "shadow::tests::gate::a_write_in_a_piece_in_flight_waits_on_the_gpu_and_keeps_title_writes",
        false,
    );
}

/// The same with the read map on, as in game (`crate::readmap`).
#[test]
fn a_write_in_a_piece_in_flight_waits_on_the_gpu_with_the_read_map() {
    write_in_a_piece_in_flight(
        "shadow::tests::gate::a_write_in_a_piece_in_flight_waits_on_the_gpu_with_the_read_map",
        true,
    );
}

fn write_in_a_piece_in_flight(test: &str, read_map: bool) {
    use crate::testgpu::{Kernel, Pass, pattern};
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MIN_KB", "64"),
        ("XTP_CARD_BUFFERS_MB", "4"),
    ];
    alone_with(test, &vars, || {
        if read_map {
            crate::configure_copy_back(None);
            assert!(crate::readmap::enabled());
        }
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = Kernel::new(host);
        let (at, shadow) = held_buffer(host, 0x6a7e, 256 << 10);
        assert!(shadow.carded());
        let piece = at + (1 << 16);
        let (s1, s2) = (host.new_list().unwrap(), host.new_list().unwrap());
        kernel.dispatch(&s1, Pass::Fill, at, piece);
        s1.close();
        shadow.refresh(&s2, piece, 1024);
        shadow.gpu_writes(&s2, piece, 1024);
        kernel.dispatch(&s2, Pass::Fill, at, piece + 512);
        s2.close();
        let gated = crate::host::GATED.load(Ordering::Relaxed);
        let mut gate = crate::host::submissions::Gate::close(host);
        host.execute(&[&s1]);
        host.execute(&[&s2]);
        let both = s1.running() && s2.running();
        // SAFETY: the test's own memory, a word the first writes too.
        unsafe { (piece as *mut u32).add(5).write_volatile(0x5a5a_5a5a) };
        gate.open();
        host.drain();
        assert!(both, "the second submission waited for the first");
        assert!(crate::host::GATED.load(Ordering::Relaxed) > gated);
        // SAFETY: 1 KiB of the test's memory, the GPU done with it.
        let words: Vec<u32> = (0..256)
            .map(|i| unsafe { std::ptr::read_volatile((piece as *const u32).add(i)) })
            .collect();
        let mut want: Vec<u32> = (0..64).map(pattern).collect();
        assert_eq!(&words[128..192], &want[..]);
        want[5] = 0x5a5a_5a5a;
        assert_eq!(&words[..64], &want[..], "the title's word stays");
    });
}

/// A refresh of bytes the title wrote, which a GPU copy of a submission in
/// flight reads (a CBV's), waits for it when the copy is in system memory,
/// whose bytes the refresh writes, but not when it is on the card: the
/// refresh writes its CPU side, and the card side takes the bytes after the
/// submission in flight.
#[test]
fn a_refresh_under_a_cbv_copy_in_flight_waits_only_off_the_card() {
    let test = "shadow::tests::gate::a_refresh_under_a_cbv_copy_in_flight_waits_only_off_the_card";
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MIN_KB", "128"),
        ("XTP_CARD_BUFFERS_MB", "4"),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        for (resource, len, carded) in [(0x6a7f, 256u64 << 10, true), (0x6a80, 64 << 10, false)] {
            let (at, shadow) = held_buffer(host, resource, len);
            assert_eq!(shadow.carded(), carded);
            let (s1, s2) = (host.new_list().unwrap(), host.new_list().unwrap());
            shadow.refresh(&s1, at, 256);
            s1.cbv_read(&shadow, at, 256);
            s1.close();
            let mut gate = crate::host::submissions::Gate::close(host);
            host.execute(&[&s1]);
            // SAFETY: the test's own memory.
            unsafe { (at as *mut u32).write_volatile(0x5a5a_5a5a) };
            shadow.refresh(&s2, at, 256);
            s2.close();
            let waited = waits_behind(host, s2, &mut gate);
            host.drain();
            assert_eq!(waited, !carded, "carded: {carded}");
        }
    });
}

/// A refresh over a range a submission in flight writes through a copy on
/// the card, in a 64 KiB page the title wrote: when the title wrote beside
/// that range, the refresh does not wait for the submission and the card
/// takes the title's bytes (a copy of them reads them); when it wrote in
/// it, the refresh waits.
#[test]
fn a_refresh_beside_a_write_in_flight_on_the_card_does_not_wait() {
    refresh_beside_a_write_in_flight(
        "shadow::tests::gate::a_refresh_beside_a_write_in_flight_on_the_card_does_not_wait",
        true,
    );
}

/// The same with a copy in system memory, the submission held before its
/// GPU writes the range: the copy's bytes there are still title memory's.
#[test]
fn a_refresh_beside_a_write_in_flight_in_system_memory_does_not_wait() {
    refresh_beside_a_write_in_flight(
        "shadow::tests::gate::a_refresh_beside_a_write_in_flight_in_system_memory_does_not_wait",
        false,
    );
}

fn refresh_beside_a_write_in_flight(test: &str, card: bool) {
    use crate::testgpu::{Kernel, Pass, pattern};
    let vars = [
        ("XTP_CARD_BUFFERS", if card { "1" } else { "0" }),
        ("XTP_CARD_BUFFERS_MIN_KB", "64"),
        ("XTP_CARD_BUFFERS_MB", "4"),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = Kernel::new(host);
        for (resource, beside) in [(0x6a81, true), (0x6a82, false)] {
            let (at, shadow) = held_buffer(host, resource, 256 << 10);
            assert_eq!(shadow.carded(), card);
            let (piece, out) = (at + (1 << 16), at + (3 << 16));
            let (s1, s2) = (host.new_list().unwrap(), host.new_list().unwrap());
            kernel.dispatch(&s1, Pass::Fill, at, piece);
            s1.close();
            let mut gate = crate::host::submissions::Gate::close(host);
            host.execute(&[&s1]);
            let written = if beside { piece + 4096 } else { piece + 8 };
            // SAFETY: the test's own memory.
            unsafe { (written as *mut u32).write_volatile(0x5a5a_5a5a) };
            shadow.refresh(&s2, piece, 8192);
            kernel.dispatch(&s2, Pass::Copy, written, out);
            s2.close();
            let waited = waits_behind(host, s2, &mut gate);
            host.drain();
            assert_eq!(waited, !beside, "beside: {beside}");
            // SAFETY: the test's own memory, the GPU done with it.
            let word = |at: u64| unsafe { std::ptr::read_volatile(at as *const u32) };
            assert_eq!(word(out), 0x5a5a_5a5a, "beside: {beside}");
            if beside {
                assert_eq!(word(piece + 8), pattern(2));
            }
        }
    });
}

/// A buffer of 64 KiB the title made unordered-access has its copy on the
/// card, so that GPU writes into it do not make the CPU wait; another of
/// the same size keeps its copy in system memory (the least size is 1
/// MiB), and so do both with `XTP_CARD_WRITABLE_MIN_KB=0`.
#[test]
fn a_small_writable_buffer_has_its_copy_on_the_card() {
    small_writable_buffer(
        "shadow::tests::gate::a_small_writable_buffer_has_its_copy_on_the_card",
        "64",
    );
}

#[test]
fn a_small_writable_buffer_stays_in_system_memory_when_asked() {
    small_writable_buffer(
        "shadow::tests::gate::a_small_writable_buffer_stays_in_system_memory_when_asked",
        "0",
    );
}

fn small_writable_buffer(test: &str, writable_kb: &str) {
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MB", "4"),
        ("XTP_CARD_WRITABLE_MIN_KB", writable_kb),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        let len = 1u64 << 16;
        let a = crate::host::submissions::watched(len as usize) as u64;
        let b = crate::host::submissions::watched(len as usize) as u64;
        register_as(0x6a7e_0001, a, len, true);
        register(0x6a7e_0002, b, len);
        assert_eq!(find(a, len).unwrap().carded(), writable_kb != "0");
        assert!(!find(b, len).unwrap().carded());
        unregister(0x6a7e_0001, a);
        unregister(0x6a7e_0002, b);
    });
}

/// With `XTP_CARD_LOOSE=1` (the default outside tests), a window of loose
/// title memory has its copy on the card: a pass reads a word the title
/// wrote there, and what a shader writes into the window comes back to
/// title memory. With `0`, the window's copy is in system memory, with the
/// same results.
#[test]
fn a_window_has_its_copy_on_the_card_when_asked() {
    window_on_the_card(
        "shadow::tests::gate::a_window_has_its_copy_on_the_card_when_asked",
        true,
    );
}

#[test]
fn a_window_has_its_copy_in_system_memory_when_asked() {
    window_on_the_card(
        "shadow::tests::gate::a_window_has_its_copy_in_system_memory_when_asked",
        false,
    );
}

fn window_on_the_card(test: &str, asked: bool) {
    use crate::testgpu::{Kernel, Pass, pattern};
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MB", "4"),
        ("XTP_SHADOW_WINDOW_KIB", "256"),
        ("XTP_CARD_LOOSE", if asked { "1" } else { "0" }),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = Kernel::new(host);
        // Title memory in no buffer: the copies are windows.
        let at = crate::host::submissions::watched(1 << 20) as u64;
        let window = find(at, 256).expect("a window's copy");
        assert!(
            super::LOOSE
                .lock()
                .unwrap()
                .values()
                .any(|s| Arc::ptr_eq(s, &window))
        );
        assert_eq!(window.carded(), asked);
        // SAFETY: the test's own memory.
        unsafe { ((at + 4096) as *mut u32).write_volatile(0x5a5a_5a5a) };
        let list = host.new_list().unwrap();
        kernel.dispatch(&list, Pass::Fill, at, at + 8192);
        kernel.dispatch(&list, Pass::Copy, at + 4096, at + 16384);
        list.close();
        host.execute(&[&list]);
        host.drain();
        // SAFETY: the test's own memory, the GPU done with it.
        let word = |a: u64| unsafe { std::ptr::read_volatile(a as *const u32) };
        let filled: Vec<u32> = (0..64).map(|i| word(at + 8192 + 4 * i)).collect();
        assert_eq!(filled, (0..64).map(pattern).collect::<Vec<_>>());
        assert_eq!(
            word(at + 16384),
            0x5a5a_5a5a,
            "the title's word, read on the GPU"
        );
    });
}

/// A copy on the card has no buffer for what the GPU wrote (`Card::after`)
/// until a submission writes it: refreshes and uploads alone make none. The
/// first GPU write makes it, and comes back to title memory.
#[test]
fn a_copy_on_the_card_gets_its_after_with_its_first_gpu_write() {
    use crate::testgpu::{Kernel, Pass, pattern};
    let test = "shadow::tests::gate::a_copy_on_the_card_gets_its_after_with_its_first_gpu_write";
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MIN_KB", "64"),
        ("XTP_CARD_BUFFERS_MB", "4"),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = Kernel::new(host);
        let (at, shadow) = held_buffer(host, 0x6a7e_0101, 128 << 10);
        let card = shadow.card.as_ref().expect("a copy on the card");
        assert!(card.after.get().is_none(), "a refresh alone makes none");
        let list = host.new_list().unwrap();
        kernel.dispatch(&list, Pass::Fill, at, at + (1 << 16));
        list.close();
        host.execute(&[&list]);
        host.drain();
        assert!(card.after.get().is_some(), "the GPU write made it");
        // SAFETY: 256 bytes of the test's memory, the GPU done with it.
        let words: Vec<u32> = (0..64)
            .map(|i| unsafe { std::ptr::read_volatile((at as *const u32).add(16384 + i)) })
            .collect();
        assert_eq!(words, (0..64).map(pattern).collect::<Vec<_>>());
    });
}

/// With a heap CPU side (`XTP_CARD_CPU_HEAP=1`), an upload copies its
/// ranges into an upload buffer on the CPU while its plan is recorded: a
/// later refresh of the same bytes, the title having written them, goes on
/// while that upload is still in flight, and both submissions' results are
/// right. With a D3D12 CPU side it waits, as the GPU reads the CPU side
/// itself (`card_in_flight_disjoint_writes_in_same_piece_and_staging_uploads_do_not_race`).
#[test]
fn a_refresh_over_an_upload_in_flight_from_a_heap_does_not_wait() {
    use crate::testgpu::{Kernel, Pass, TitleBuffer};
    let test = "shadow::tests::gate::a_refresh_over_an_upload_in_flight_from_a_heap_does_not_wait";
    let vars = [
        ("XTP_CARD_BUFFERS", "1"),
        ("XTP_CARD_BUFFERS_MIN_KB", "64"),
        ("XTP_CARD_BUFFERS_MB", "4"),
        ("XTP_CARD_CPU_HEAP", "1"),
        ("XTP_FRAMES_IN_FLIGHT", "1"),
    ];
    alone_with(test, &vars, || {
        let _serial = crate::host::submissions::serial();
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = Kernel::new(host);
        let buf = TitleBuffer::new(256 << 10);
        let shadow = buf.shadow();
        assert!(shadow.carded());
        assert!(matches!(
            shadow.card.as_ref().map(|c| &c.staging),
            Some(CardCpu::Cpu(_))
        ));
        let at = buf.address();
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
        let waited = waits_behind(host, u2, &mut gate);
        host.drain();
        assert!(!waited, "the refresh waited for an upload from a heap");
        let words = buf.words();
        let first: Vec<u32> = (0..64).map(|i| 0x1111_0000 + i).collect();
        let second: Vec<u32> = (0..64).map(|i| 0x2222_0000 + i).collect();
        assert_eq!(&words[(2 << 14)..][..64], &first[..]);
        assert_eq!(&words[(3 << 14)..][..64], &second[..]);
    });
}
