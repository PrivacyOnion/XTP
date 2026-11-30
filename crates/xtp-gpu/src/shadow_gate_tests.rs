//! GPU writes through a copy on the card while an earlier submission writing
//! the same piece of it is in flight (`Batch::gpu_write`).

use super::*;

/// Two submissions write the same 64 KiB piece of a copy on the card, in
/// write-watched title memory: the second is prepared and submitted while
/// the first is held on the GPU (its card passes wait there for the first's
/// copy-back), and the title writes one of the first's words after both
/// are submitted. The first's merge keeps the title's word; the second
/// declares it too, and its merge must not take the card's word (the
/// first's) for a write of its own.
#[test]
fn a_write_in_a_piece_in_flight_waits_on_the_gpu_and_keeps_title_writes() {
    use crate::testgpu::{Kernel, Pass, pattern};
    let test =
        "shadow::tests::gate::a_write_in_a_piece_in_flight_waits_on_the_gpu_and_keeps_title_writes";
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
        let len = 256u64 << 10;
        let at = crate::host::submissions::watched(len as usize) as u64;
        register(0x6a7e, at, len);
        let shadow = find(at, len).unwrap();
        assert!(shadow.carded());
        let piece = at + (1 << 16);
        // The copy holds it all, as an earlier frame left it.
        let s0 = host.new_list().unwrap();
        shadow.refresh(&s0, at, len);
        s0.close();
        host.execute(&[&s0]);
        host.drain();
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
            let at = crate::host::submissions::watched(len as usize) as u64;
            register(resource, at, len);
            let shadow = find(at, len).unwrap();
            assert_eq!(shadow.carded(), carded);
            let s0 = host.new_list().unwrap();
            shadow.refresh(&s0, at, len);
            s0.close();
            host.execute(&[&s0]);
            host.drain();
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
            struct SendList(HostList);
            // SAFETY: D3D12 command lists are free-threaded; one thread
            // submits it.
            unsafe impl Send for SendList {}
            let s2 = SendList(s2);
            let (done, rx) = std::sync::mpsc::channel();
            let waited = std::thread::scope(|scope| {
                scope.spawn(move || {
                    let s2 = s2;
                    host.execute(&[&s2.0]);
                    let _ = done.send(());
                });
                let waited = rx.recv_timeout(std::time::Duration::from_secs(2)).is_err();
                gate.open();
                waited
            });
            host.drain();
            assert_eq!(waited, !carded, "carded: {carded}");
        }
    });
}
