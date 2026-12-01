//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! Submissions are not waited for (backlog G8, ported from
//! Marvisak/VIctory#595 by wbkepler): each signals the next value of the
//! host fence and joins the [`Timeline`], and is finished (what its GPU
//! copies and shaders wrote written back into title memory, then its
//! bottom-of-pipe writes and the title fence signals queued behind it) in
//! submission order once the GPU has run it: by our completion thread, or
//! by whichever thread first needs it (a later submission's step touching
//! memory it writes, a resubmission of one of its lists, a present).
//!
//! `XTP_SYNC_SUBMIT=1` brings back the old synchronous model, to bisect a
//! failure (gpu.md, risk 2): each submission is waited for and finished
//! before `execute` returns, and there is no completion thread.
//!
//! A present finishes every submission before it returns, unless one frame
//! is let run on while the title prepares the next (`XTP_FRAMES_IN_FLIGHT`,
//! [`frames`]).
//!
//! `XTP_CARD_AWAKE=1` ([`awake`]) runs a small compute loop on its own compute
//! queue between submissions so the driver does not lower GPU clocks during
//! short CPU gaps (off by default).

mod awake;
pub(crate) mod buffers;
pub(crate) mod commit;
mod frames;
mod hold;
#[cfg(feature = "diagnostics")]
mod memmap;
pub(crate) mod preparation;
pub(crate) mod pressure;
#[cfg(test)]
pub(crate) mod submissions;
mod timeline;
mod twins;
/// For tests elsewhere that hold submissions in flight.
#[cfg(test)]
pub(crate) use submissions::Gate;
#[cfg(feature = "diagnostics")]
pub(crate) use timeline::RefreshWait;

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use preparation::Phase;
use timeline::{Timeline, Touches};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    available_memory().map(|(physical, _)| physical)
}

/// Available physical RAM and commit (what RAM and the page file can still
/// back for this process) on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_memory() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure of ours.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some((status.ullAvailPhys, status.ullAvailPageFile))
}

/// Idle timeout in milliseconds before trimming file-backed caches from the
/// working set, scaled down when free physical RAM is low.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    /// Optional background compute loop (`XTP_CARD_AWAKE=1`) kept ahead of
    /// `device` so it shuts down and releases its GPU objects first on drop.
    awake: Option<awake::Awake>,
    pub(crate) device: ID3D12Device,
    pub(crate) depth_bounds: bool,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The value of the last submission copied back ([`Host::complete`]),
    /// signalled from the CPU: card passes that would overwrite what an
    /// earlier submission's copy-back reads wait for it on the GPU
    /// ([`Batch::gpu_write`]).
    backed: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<(u64, BatchScratch)>,
    /// The value the last submission handed to the queue signals, stored
    /// before it is handed over ([`Host::executing`]).
    executing: AtomicU64,
    /// The value the last present's copy signals: the frame a flip wait
    /// and the next present wait for (0: none yet).
    presented: AtomicU64,
    /// Submissions not finished yet, oldest first.
    timeline: Timeline<Pending>,
    /// Whether the completion thread runs.
    finisher: std::sync::Once,
    /// Whether it was started: a GPU wait for a copy-back
    /// ([`Host::card_gates`]) needs a thread that copies back on its own.
    finisher_up: std::sync::atomic::AtomicBool,
    /// When the GPU was last seen done with a submission (for the time
    /// the next one ran), behind the timeline's finishing.
    seen_done: Mutex<Option<std::time::Instant>>,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `XTP_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the timeline's lists are pinned while in it (`Pending`).
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Time spent on submissions since the last frame-rate line, in
/// microseconds: the GPU running them (from each one's submission, or the
/// end of the one before, until it was seen done), the title's threads
/// waiting for them (for the GPU, or for finishing: [`Host::waiting`]),
/// and of that waiting, the part at frame ends (flip waits and presents:
/// [`Host::at_frame_end`]).
static SUBMISSION_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Card passes that waited on the GPU for a copy-back (tests).
#[cfg(test)]
pub(crate) static GATED: AtomicU64 = AtomicU64::new(0);

/// Whether a GPU write through a copy in the card's memory leaves the
/// earlier submissions writing the same pieces of it in flight, its card
/// passes waiting for their copy-back on the GPU ([`Batch::gpu_write`]):
/// unless `XTP_CARD_GATE=0`. `XTP_CARD_GATE=ab` alternates off and on
/// within one run ([`xtp_core::ab`]), to compare them on the same scene.
fn card_gates_on() -> bool {
    static ON: std::sync::LazyLock<xtp_core::ab::Switch<bool>> =
        std::sync::LazyLock::new(|| xtp_core::ab::switch("XTP_CARD_GATE", true));
    ON.get()
}

/// The parts of [`SUBMISSION_US`].
const GPU_US: usize = 0;
const WAITED_US: usize = 1;
const FRAME_END_US: usize = 2;

/// Where the title's threads waited for submissions: the code that asked
/// for each wait (the caller of `Host::settle`, `Host::drain` or a step's
/// check, by `#[track_caller]`), with the microseconds and waits there.
#[cfg(any(test, feature = "diagnostics"))]
#[derive(Default)]
struct Waits(Vec<(&'static std::panic::Location<'static>, u64, u64)>);

#[cfg(any(test, feature = "diagnostics"))]
impl Waits {
    fn add(&mut self, at: &'static std::panic::Location<'static>, us: u64) {
        match self.0.iter_mut().find(|(place, ..)| *place == at) {
            Some((_, total, n)) => (*total, *n) = (*total + us, *n + 1),
            None => self.0.push((at, us, 1)),
        }
    }

    /// The `n` places waited at longest, over `frames` frames, as `file:line
    /// <ms> ms/frame (<waits>/frame)`; the counts start again.
    fn take(&mut self, frames: f64, n: usize) -> Vec<String> {
        let mut waits = std::mem::take(&mut self.0);
        waits.sort_by_key(|&(_, us, _)| std::cmp::Reverse(us));
        let frames = frames.max(1.0);
        waits
            .into_iter()
            .take(n)
            .map(|(at, us, count)| {
                let file = at.file().rsplit(['/', '\\']).next().unwrap_or(at.file());
                format!(
                    "{file}:{} {:.1} ms/frame ({:.1}/frame)",
                    at.line(),
                    us as f64 / 1e3 / frames,
                    count as f64 / frames
                )
            })
            .collect()
    }
}

/// The waits since the last frame-rate second (diagnostics).
#[cfg(feature = "diagnostics")]
static WAITS: Mutex<Waits> = Mutex::new(Waits(Vec::new()));

/// After submissions: GPU copy destinations and shader-written ranges
/// written back into title memory (microseconds, bytes written), since the
/// last frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// How long a submission took: on the GPU, and in all (preparing, GPU,
/// copying back, bottom-of-pipe writes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Ran {
    pub(crate) gpu: std::time::Duration,
    pub(crate) total: std::time::Duration,
}

impl std::ops::Add for Ran {
    type Output = Ran;

    fn add(self, other: Ran) -> Ran {
        Ran {
            gpu: self.gpu + other.gpu,
            total: self.total + other.total,
        }
    }
}

/// What the parts of a title submission run in parts ([`Host::run_as`])
/// took so far: their lists, and their times, each added once it ran.
type Parts = std::sync::Arc<Mutex<(usize, Ran)>>;

/// A title submission, or a part of one, as the frame-rate line counts it.
enum Title {
    /// A whole submission, or the last part of one with what the parts
    /// before it took: counted once it has run.
    Last(Option<Parts>),
    /// A part before the last: what it took goes to the last.
    Part(Parts),
}

impl Title {
    /// What the frame-rate line counts once this has run (`lists` lists,
    /// `ran`), if anything yet. Parts finish in order, the last after the
    /// others (`Host::run_as` waits for each before the next).
    fn counted(self, lists: usize, ran: Ran) -> Option<(usize, Ran)> {
        let add = |parts: &Parts| {
            let mut so_far = parts.lock().unwrap_or_else(|e| e.into_inner());
            *so_far = (so_far.0 + lists, so_far.1 + ran);
            *so_far
        };
        match self {
            Title::Last(None) => Some((lists, ran)),
            Title::Last(Some(parts)) => Some(add(&parts)),
            Title::Part(parts) => {
                add(&parts);
                None
            }
        }
    }
}

/// The title's submissions since the last frame-rate line (one per
/// `ExecuteCommandLists`, however many parts it ran in; ours, the present
/// copy, are not counted).
static TITLE: Mutex<Submissions> = Mutex::new(Submissions::new());

/// Title submissions over a frame-rate window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Submissions {
    count: u64,
    lists: u64,
    /// The longest one in all: microseconds in all and on the GPU, and its
    /// lists.
    longest_us: u64,
    longest_gpu_us: u64,
    longest_lists: u64,
}

/// [`Submissions`] per frame, as the frame-rate line shows them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PerFrame {
    submissions: f64,
    /// Lists per submission.
    lists: f64,
    longest_ms: f64,
    longest_gpu_ms: f64,
    longest_lists: u64,
}

impl Submissions {
    const fn new() -> Self {
        Submissions {
            count: 0,
            lists: 0,
            longest_us: 0,
            longest_gpu_us: 0,
            longest_lists: 0,
        }
    }

    fn add(&mut self, lists: usize, ran: Ran) {
        self.count += 1;
        self.lists += lists as u64;
        let us = ran.total.as_micros() as u64;
        if us >= self.longest_us {
            self.longest_us = us;
            self.longest_gpu_us = ran.gpu.as_micros() as u64;
            self.longest_lists = lists as u64;
        }
    }

    /// Over `frames` frames.
    fn per_frame(&self, frames: f64) -> PerFrame {
        PerFrame {
            submissions: self.count as f64 / frames.max(1.0),
            lists: self.lists as f64 / (self.count.max(1)) as f64,
            longest_ms: self.longest_us as f64 / 1e3,
            longest_gpu_ms: self.longest_gpu_us as f64 / 1e3,
            longest_lists: self.longest_lists,
        }
    }
}

/// Ranges `(of, start, len)` sorted by `key(of)` then start, those of one
/// key that overlap or touch merged into one.
pub(crate) fn merge_ranges<T>(
    mut ranges: Vec<(T, usize, usize)>,
    key: impl Fn(&T) -> usize,
) -> Vec<(T, usize, usize)> {
    ranges.sort_by_key(|(of, start, _)| (key(of), *start));
    let mut merged: Vec<(T, usize, usize)> = Vec::with_capacity(ranges.len());
    for (of, start, len) in ranges {
        match merged.last_mut() {
            Some((last, from, n)) if key(last) == key(&of) && start <= *from + *n => {
                *n = (*n).max(start + len - *from);
            }
            _ => merged.push((of, start, len)),
        }
    }
    merged
}

/// Of a frame of `frame_ms`, the time outside submissions (the title's own
/// work, recording and pipeline waits) when they took `inside_ms`.
fn outside(frame_ms: f64, inside_ms: f64) -> f64 {
    (frame_ms - inside_ms).max(0.0)
}

/// Of the GPU's time and the copying back, what the title's threads did
/// not wait for (it ran while they did other work): what is left of both
/// once `waited_ms` is taken off, never below 0. With every submission
/// waited for (`XTP_SYNC_SUBMIT`), about 0.
fn overlapped(gpu_ms: f64, back_ms: f64, waited_ms: f64) -> f64 {
    (gpu_ms + back_ms - waited_ms).max(0.0)
}

/// Whether `XTP_SYNC_SUBMIT`'s value asks for synchronous submission.
fn sync_asked(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| !v.is_empty() && v != "0")
}

/// Whether submissions are waited for and finished in `execute`, as before
/// G8 (`XTP_SYNC_SUBMIT` set and not `0`): to bisect a failure the
/// asynchronous model may cause.
pub(crate) fn sync_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = sync_asked(std::env::var_os("XTP_SYNC_SUBMIT").as_deref());
        if on {
            tracing::info!("XTP_SYNC_SUBMIT: every submission is waited for");
        }
        on
    })
}

/// How many of `runs` come before the first one named a second time (all
/// of them when none is): where a submission is split ([`Host::run_as`]).
/// Submissions name few lists; a search beats building a set.
fn first_repeat<T>(runs: &[&T]) -> usize {
    (1..runs.len())
        .find(|&i| runs[..i].iter().any(|r| std::ptr::eq(*r, runs[i])))
        .unwrap_or(runs.len())
}

/// Calls, waits before a repeated list, and microseconds spent in those waits.
#[cfg(feature = "diagnostics")]
static SPLITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`XTP_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => {
                text.push_str("; a diagnostics build with XTP_D3D12_DEBUG=1 names the command")
            }
            None => {}
        }
    }
    tracing::error!("{text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Result<Host, String>> = OnceLock::new();

/// The host GPU if it was made (never makes it): for what has to wait for
/// or follow its submissions, of which there are none without it.
pub(crate) fn made() -> Option<&'static Host> {
    HOST.get()?.as_ref().ok()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    created().as_ref().ok()
}

/// The host GPU, created on first use, or why there is none (tests print
/// it when they skip: `crate::testgpu`).
pub(crate) fn created() -> &'static Result<Host, String> {
    let began = std::time::Instant::now();
    let made = HOST.get_or_init(|| {
        let made = software().and_then(|software| create(software).map_err(|e| e.to_string()));
        if let Err(e) = &made {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
        }
        made
    });
    let waited = began.elapsed().as_millis() as u64;
    if waited >= 1000 {
        tracing::info!(
            ms = waited,
            "a call waited for the host D3D12 device's creation"
        );
    }
    // In tests, the debug layer reports to `testgpu` from the device's first
    // use on, whichever way a test reached it.
    #[cfg(test)]
    if let Ok(host) = made {
        crate::testgpu::watch(host);
    }
    made
}

/// Whether the host device is made on the software adapter (WARP): in
/// diagnostics builds with `XTP_D3D12_WARP`, where a shader's wild access
/// is an access violation in this process (a crash report with the address
/// and instruction) instead of a GPU fault and driver reset.
#[cfg(not(test))]
fn software() -> Result<bool, String> {
    Ok(diagnostics_warp())
}

/// In tests, as `XTP_TEST_ADAPTER` says (`crate::testgpu`), else as in a
/// run.
#[cfg(test)]
fn software() -> Result<bool, String> {
    crate::testgpu::software().unwrap_or_else(|| Ok(diagnostics_warp()))
}

fn diagnostics_warp() -> bool {
    cfg!(feature = "diagnostics") && std::env::var_os("XTP_D3D12_WARP").is_some()
}

fn create(software: bool) -> windows::core::Result<Host> {
    let began = std::time::Instant::now();
    tracing::info!("host D3D12 device creation begins");
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        let setup_began = std::time::Instant::now();
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && std::env::var_os("XTP_D3D12_DEBUG").is_some();
        if debug {
            let layer =
                match crate::agility::configuration_interface::<ID3D12Debug>(&CLSID_D3D12Debug) {
                    Ok(layer) => {
                        layer.EnableDebugLayer();
                        Some(layer)
                    }
                    Err(e) if crate::agility::is_loaded() => {
                        tracing::warn!(
                            error = %e,
                            "no D3D12 debug layer (XTP_D3D12_DEBUG requires \
                             d3d12SDKLayers.dll from Microsoft.Direct3D.D3D12 \
                             exactly 1.614.0 beside D3D12Core.dll)"
                        );
                        None
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "no D3D12 debug layer");
                        None
                    }
                };
            // GPU-based validation (`XTP_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if std::env::var_os("XTP_D3D12_GBV").is_some()
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on()
            && let Ok(dred) = crate::agility::configuration_interface::<
                ID3D12DeviceRemovedExtendedDataSettings,
            >(&CLSID_D3D12DeviceRemovedExtendedData)
        {
            dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
        }
        // DRED 1.2: the markers' texts kept with their breadcrumbs.
        crate::dred::enable();
        tracing::info!(
            ms = setup_began.elapsed().as_millis() as u64,
            "host device setup (the debug layer, DRED)"
        );
        let mut device: Option<ID3D12Device> = None;
        if software {
            let adapter = warp_adapter()?;
            crate::agility::create_device(&adapter, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            let adapter_began = std::time::Instant::now();
            let adapter = crate::dxgi::host_adapter();
            tracing::info!(
                ms = adapter_began.elapsed().as_millis() as u64,
                "host adapters enumerated, D3D12 support probed, one chosen"
            );
            let device_began = std::time::Instant::now();
            crate::agility::create_device(adapter.as_ref(), &mut device)?;
            tracing::info!(
                ms = device_began.elapsed().as_millis() as u64,
                "host D3D12 device created on the chosen adapter"
            );
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Prime previously recorded static samplers before any root signature
        // with static samplers is created on this device.
        crate::pipeline::samplers::prime(&device);
        let objects_began = std::time::Instant::now();
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        let depth_bounds = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS2,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .is_ok()
            && options.DepthBoundsTestSupported.as_bool();
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = (!software && crate::streamline::serving())
            .then(|| crate::streamline::device_made(&device))
            .flatten()
            .map_or_else(
                || {
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                },
                Ok,
            )?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let backed: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        // Heaps for buffers, made from now on by threads of their own.
        tracing::info!(
            ms = objects_began.elapsed().as_millis() as u64,
            "host device objects made (feature check, queue, fences, descriptor heaps)"
        );
        let buffers_began = std::time::Instant::now();
        buffers::start(&device);
        let awake = awake::Awake::start_if_enabled(&device);
        tracing::info!(
            ms = buffers_began.elapsed().as_millis() as u64,
            "host buffer heaps' threads and the awake watcher started"
        );
        tracing::info!(
            ms = began.elapsed().as_millis() as u64,
            synchronous = sync_submit(),
            depth_bounds,
            "host D3D12 device ready"
        );
        Ok(Host {
            awake,
            device,
            depth_bounds,
            queue,
            fence,
            backed,
            submitted: Mutex::default(),
            executing: AtomicU64::new(0),
            presented: AtomicU64::new(0),
            timeline: Timeline::new(),
            finisher: std::sync::Once::new(),
            finisher_up: std::sync::atomic::AtomicBool::new(false),
            seen_done: Mutex::new(None),
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
        })
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `XTP_SCRATCH_CHUNK_KIB` wins, in 64 KiB units up to 4 MiB; unset,
    /// zero or not a number, a host with less than 32 GiB of RAM takes
    /// 256 KiB chunks, another 4 MiB.
    #[test]
    fn scratch_chunks_follow_the_setting_then_the_host_memory() {
        assert_eq!(chunk_for(None, false), SCRATCH_CHUNK);
        assert_eq!(chunk_for(None, true), SCRATCH_CHUNK_LOW);
        assert_eq!(chunk_for(Some("many"), true), SCRATCH_CHUNK_LOW);
        assert_eq!(chunk_for(Some(" 0 "), false), SCRATCH_CHUNK);
        assert_eq!(chunk_for(Some("100"), false), 128 << 10);
        assert_eq!(chunk_for(Some("4096"), true), SCRATCH_CHUNK);
        assert_eq!(chunk_for(Some("65536"), true), SCRATCH_CHUNK);
        assert_eq!(chunk_for(Some("18446744073709551615"), true), SCRATCH_CHUNK);
    }

    /// Held scratch is counted by the scratch's actual chunk size, not the
    /// 4 MiB of a high-memory host: with 256 KiB chunks, three full chunks
    /// and 100 bytes are 768 KiB held, not 12 MiB.
    #[test]
    fn scratch_use_counts_chunks_at_their_actual_size() {
        assert_eq!(scratch_held(0, 0, 0, 256 << 10), 0);
        assert_eq!(scratch_held(1, 0, 100, 256 << 10), 100);
        assert_eq!(scratch_held(4, 3, 100, 256 << 10), 3 * (256 << 10) + 100);
        assert_ne!(scratch_held(4, 3, 100, 256 << 10), 3 * SCRATCH_CHUNK + 100);
    }

    #[test]
    fn spare_scratch_mib_reads_its_setting() {
        assert_eq!(spare_scratch_mib(None), 64);
        assert_eq!(spare_scratch_mib(Some("")), 64);
        assert_eq!(spare_scratch_mib(Some("  ")), 64);
        assert_eq!(spare_scratch_mib(Some("not a number")), 64);
        assert_eq!(spare_scratch_mib(Some("0")), 0);
        assert_eq!(spare_scratch_mib(Some(" 8 ")), 8);
        assert_eq!(spare_scratch_mib(Some("64")), 64);
        assert_eq!(spare_scratch_mib(Some("4096")), 4096);
        assert_eq!(spare_scratch_mib(Some("8192")), 4096);
        assert_eq!(spare_scratch_mib(Some("-1")), 64);
    }

    #[test]
    fn spare_room_counts_the_kept_widths_not_their_pointers() {
        const MIB: u64 = 1 << 20;
        assert_eq!(spare_room(64 * MIB, &[]), 64 * MIB);
        assert_eq!(spare_room(64 * MIB, &[4 * MIB; 15]), 4 * MIB);
        assert_eq!(spare_room(64 * MIB, &[4 * MIB; 16]), 0);
        // Kept widths past the budget: nothing more, and no underflow.
        assert_eq!(spare_room(64 * MIB, &[100 * MIB]), 0);
    }

    /// A hazard question is asked once per submission and its answer kept
    /// for the same range ([`Batch::hazard`]): a later step asking the
    /// same question is answered from the memo, without the timeline's
    /// entries lock. A writing question is another key; an empty range is
    /// never asked; and the scratch given back between submissions asks
    /// again. (An answer that went stale can only name a submission that
    /// finished meanwhile — nothing is pushed while a submission prepares —
    /// so settling it returns at once.)
    #[test]
    fn a_hazard_answer_is_kept_for_the_submission_and_dropped_with_its_scratch() {
        let Some(gpu) = crate::testgpu::device(
            "host::tests::a_hazard_answer_is_kept_for_the_submission_and_dropped_with_its_scratch",
        ) else {
            return;
        };
        let host = gpu.host();
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let base = buffer.address() as usize;
        let mut batch = Batch {
            host: Some(host),
            ..Batch::default()
        };
        // Nothing in flight touches the buffer: asked once, and kept.
        assert_eq!(batch.hazard(base, 64, false), None);
        assert_eq!(batch.scratch.settles.len(), 1);
        // The same question again: answered from the memo, still one entry.
        assert_eq!(batch.hazard(base, 64, false), None);
        assert_eq!(batch.scratch.settles.len(), 1);
        // A writing question is asked for itself, under its own key.
        assert_eq!(batch.hazard(base, 64, true), None);
        assert_eq!(batch.scratch.settles.len(), 2);
        // An empty range is never asked.
        assert_eq!(batch.hazard(base, 0, false), None);
        assert_eq!(batch.scratch.settles.len(), 2);
        assert!(
            batch
                .scratch
                .settles
                .keys()
                .all(|Question(from, to, ..)| from < to)
        );
        // The scratch given back between submissions: cleared, asked again.
        batch.scratch.settles.clear();
        assert_eq!(batch.hazard(base, 64, false), None);
        assert_eq!(batch.scratch.settles.len(), 1);
    }

    /// Hazard questions are keyed by the `watch::PAGE`-rounded range, so
    /// the unaligned ranges of one page ask the timeline once among them,
    /// the page after asks again, and one straddling two pages asks once
    /// for both.
    #[test]
    fn a_hazard_answer_covers_the_pages_of_its_range() {
        let Some(gpu) = crate::testgpu::device("host::tests::a_hazard_answer_covers_the_pages")
        else {
            return;
        };
        let host = gpu.host();
        let page = crate::watch::PAGE;
        // The questions are about address ranges, not the buffer's bytes.
        let at = 0x1_8000_0000 & !(page - 1);
        let mut batch = Batch {
            host: Some(host),
            ..Batch::default()
        };
        // Two unaligned ranges within one page: one question, one answer.
        let first = batch.hazard(at + 8, 8, false);
        assert_eq!(batch.hazard(at + page - 16, 8, false), first);
        assert_eq!(batch.scratch.settles.len(), 1);
        // The page after asks for itself.
        let second = batch.hazard(at + page + 8, 8, false);
        assert_eq!(batch.hazard(at + page + 120, 8, false), second);
        assert_eq!(batch.scratch.settles.len(), 2);
        // One straddling the two covers both pages in its key.
        let _ = batch.hazard(at + page - 4, 8, false);
        assert_eq!(batch.scratch.settles.len(), 3);
        assert!(
            batch
                .scratch
                .settles
                .contains_key(&Question::hazard(at, at + 2 * page, false))
        );
    }

    /// The settle watermark: a value settled once answers for every value
    /// below it, and `None` settles nothing.
    #[test]
    fn a_settled_value_answers_for_every_value_below_it() {
        let mut batch = Batch::default();
        batch.settle_up_to(None);
        assert_eq!(batch.settled, 0);
        batch.settle_up_to(Some(7));
        assert_eq!(batch.settled, 7);
        // Below the watermark: nothing asked for.
        batch.settle_up_to(Some(5));
        assert_eq!(batch.settled, 7);
        batch.settle_up_to(Some(9));
        assert_eq!(batch.settled, 9);
    }

    /// The hazard memo answers each kind under its own key: a question
    /// asked once for its pages (or its 64 KiB piece), asked again
    /// answered from the memo, the other kinds asked beside it.
    #[test]
    fn a_card_piece_and_shader_question_is_answered_once_per_piece() {
        let Some(gpu) = crate::testgpu::device(
            "host::tests::a_card_piece_and_shader_question_is_answered_once",
        ) else {
            return;
        };
        let host = gpu.host();
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let shadow = buffer.shadow();
        let base = buffer.address() as usize;
        let page = crate::watch::PAGE;
        let copy = std::sync::Arc::as_ptr(&shadow) as usize;
        let mut batch = Batch {
            host: Some(host),
            ..Batch::default()
        };
        // The card-piece question is keyed by shadow and piece: an
        // unaligned range within one piece asks once among them. (A
        // 256-byte buffer is never carded, so `settle_card_piece` itself
        // asks nothing; the question's shape is what is under test.)
        let piece = |at: usize| Question::piece(at & !(page - 1), (at & !(page - 1)) + page, copy);
        let asked = std::cell::Cell::new(0);
        let ask = |_: &Host| {
            asked.set(asked.get() + 1);
            None
        };
        assert_eq!(batch.answer(piece(base + 8), ask), None);
        assert_eq!(asked.get(), 1);
        assert_eq!(batch.answer(piece(base + 120), ask), None);
        assert_eq!(asked.get(), 1);
        batch.settle_card_piece(&shadow, base + 8, 8);
        assert_eq!(asked.get(), 1, "a non-carded shadow asks nothing");
        // The next piece asks again.
        assert_eq!(batch.answer(piece(base + page), ask), None);
        assert_eq!(asked.get(), 2);
        // The shader kind has its own keys beside the piece's.
        let shader = Question::shader(base & !(page - 1), (base & !(page - 1)) + page, copy);
        assert_eq!(batch.answer(shader, |_| Some(4)), Some(4));
        assert_eq!(batch.answer(shader, |_| Some(6)), Some(4));
        // And the hazard kind beside both.
        let hazard = Question::hazard(base, base + 8, true);
        assert_eq!(batch.answer(hazard, |_| Some(2)), Some(2));
        assert_eq!(batch.answer(hazard, |_| Some(3)), Some(2));
        // Nothing in flight: the card-piece questions settled nothing.
        assert_eq!(batch.settled, 0);
    }

    #[test]
    fn submission_callbacks_run_after_the_heap_sync_join() {
        let Some(gpu) = crate::testgpu::device(
            "host::tests::submission_callbacks_run_after_the_heap_sync_join",
        ) else {
            return;
        };
        let list = gpu.host().new_list().unwrap();
        list.submitting(|| panic!("a list without callbacks does not need an early join"));

        let joined = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let observed = joined.clone();
        list.at_submit(move |_| assert!(observed.load(Ordering::Acquire)));
        list.submitting(|| joined.store(true, Ordering::Release));
        assert!(joined.load(Ordering::Acquire));
    }

    #[test]
    fn fills_merge_only_across_contiguous_bytes_of_one_upload() {
        let Some(gpu) =
            crate::testgpu::device("fills_merge_only_across_contiguous_bytes_of_one_upload")
        else {
            return;
        };
        let list = gpu.host().new_list().unwrap();
        let mut source = [0u8; 10];
        let mut upload = [0xffu8; 10];
        let src = source.as_ptr() as usize;
        let dst = upload.as_mut_ptr() as usize;
        list.defer_fill_at(dst, 0, src, 2);
        list.defer_fill_at(dst, 2, src + 2, 2);
        // Deux mappages qui se touchent, puis un trou dans la source.
        list.defer_fill_at(dst + 4, 0, src + 4, 1);
        list.defer_fill_at(dst + 4, 1, src + 6, 1);
        // Un trou dans la destination, puis une opération intercalée.
        list.defer_fill_at(dst + 4, 3, src + 7, 1);
        list.defer_host((0, 0), || {});
        list.defer_fill_at(dst + 4, 4, src + 8, 2);
        assert!(matches!(
            list.deferred().copies.as_slice(),
            [
                Step::Fill(_, _, 4),
                Step::Fill(_, _, 1),
                Step::Fill(_, _, 1),
                Step::Fill(_, _, 1),
                Step::Host(..),
                Step::Fill(_, _, 2),
            ]
        ));
        source.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let mut batch = Batch::default();
        list.run_deferred(&mut batch);
        assert_eq!(batch.work.fill_bytes, 9);
        assert_eq!(batch.work.merged_fills, 1);
        assert_eq!(batch.work.copy_bytes, 0);
        assert_eq!(batch.work.steps[preparation::Kind::Fill as usize], 5);
        assert_eq!(batch.work.steps[preparation::Kind::Host as usize], 1);
        assert_eq!(upload, [0, 1, 2, 3, 4, 6, 0xff, 7, 8, 9]);
    }

    #[test]
    fn recording_merges_only_matching_uploads_and_gpu_writers() {
        let Some(gpu) =
            crate::testgpu::device("recording_merges_only_matching_uploads_and_gpu_writers")
        else {
            return;
        };
        let list = gpu.host().new_list().unwrap();
        for (offset, len) in [(4, 8), (0, 8), (2, 2), (12, 4)] {
            list.defer_fill_at(100, offset, 200 + offset, len);
        }
        list.defer_fill_at(100, 2, 300, 1);
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let copy = buffer.shadow();
        let at = buffer.address() as usize;
        for (offset, len) in [(8, 8), (4, 4), (6, 12), (5, 1)] {
            list.defer_gpu_write(&copy, at + offset, len);
        }
        list.writer.store(7, Ordering::Relaxed);
        list.defer_gpu_write(&copy, at + 10, 4);
        list.defer_host((0, 0), || {});
        list.defer_gpu_write(&copy, at + 10, 4);
        assert!(matches!(list.deferred().copies.as_slice(), [
            Step::Fill(100, 200, 16), Step::Fill(102, 300, 1),
            Step::GpuWrite(_, start, 14, 0), Step::GpuWrite(_, _, 4, 7),
            Step::Host(..), Step::GpuWrite(_, _, 4, 7)
        ] if *start == at + 4));
    }

    #[test]
    fn overlapping_uploads_copy_each_live_byte_and_keep_read_dependencies() {
        let src: Vec<u8> = (0..64).collect();
        let mut dst = [0xffu8; 16];
        let d = dst.as_mut_ptr() as usize;
        let s = src.as_ptr() as usize;
        let mut batch = Batch::default();
        for (offset, from, len) in [(0, 0, 12), (4, 16, 8), (7, 32, 2), (2, 48, 3)] {
            batch.scratch.fills.push((d + offset, s + from, len));
        }
        batch.fill_with(true);
        assert_eq!(batch.work.fill_bytes, 12);
        assert_eq!(
            &dst[..13],
            &[0, 1, 48, 49, 50, 17, 18, 32, 33, 21, 22, 23, 255]
        );
        batch
            .scratch
            .fills
            .extend([(d, s + 8, 4), (d + 8, d, 4), (d, s, 4)]);
        batch.fill_with(true);
        assert_eq!(&dst[8..12], &[8, 9, 10, 11]);
    }

    #[test]
    fn refreshes_merge_overlaps_and_neighbours_until_a_write() {
        let Some(gpu) =
            crate::testgpu::device("refreshes_merge_overlaps_and_neighbours_until_a_write")
        else {
            return;
        };
        let list = gpu.host().new_list().unwrap();
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let shadow = buffer.shadow();
        let base = buffer.address() as usize;
        for (offset, len) in [(8, 8), (4, 4), (12, 8), (10, 2), (24, 4), (8, 8)] {
            list.defer_refresh(&shadow, base + offset, len);
        }
        list.defer((base + 24, 4), (0, 0), || {});
        list.defer_refresh(&shadow, base + 24, 4);
        assert!(matches!(list.deferred().copies.as_slice(), [
            Step::Refresh(_, a, 16), Step::Refresh(_, b, 4),
            Step::Run(..), Step::Refresh(_, c, 4),
        ] if *a == base + 4 && *b == base + 24 && *c == *b));
    }

    #[test]
    fn batch_keeps_gaps_and_flushes_each_range_hit_by_a_copy() {
        let Some(_gpu) =
            crate::testgpu::device("batch_keeps_gaps_and_flushes_each_range_hit_by_a_copy")
        else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let base = buffer.address() as usize;
        let shadow = buffer.shadow();
        let mut batch = Batch::default();
        for offset in [24, 8, 12, 48, 0, 4] {
            batch.add(&shadow, base + offset, 4);
        }
        let ranges = |b: &Batch<'_>| {
            b.scratch
                .refreshes
                .iter()
                .map(|(_, a, z)| (a - base, z - base))
                .collect::<Vec<_>>()
        };
        assert_eq!(ranges(&batch), [(0, 16), (24, 28), (48, 52)]);
        batch.flush_before_copy(&shadow, base + 16, 8);
        assert_eq!(ranges(&batch).len(), 3);
        batch.flush_before_copy(&shadow, base + 15, 10);
        assert_eq!(ranges(&batch), [(48, 52)]);
    }

    /// Refreshes added in order take the append path (nothing before them
    /// to search, nothing to merge); one that goes back, or touches its
    /// neighbour, still merges through the search.
    #[test]
    fn refreshes_appended_in_order_merge_like_the_searched_ones() {
        let Some(_gpu) =
            crate::testgpu::device("refreshes_appended_in_order_merge_like_the_searched_ones")
        else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let base = buffer.address() as usize;
        let shadow = buffer.shadow();
        let mut batch = Batch::default();
        let ranges = |b: &Batch<'_>| {
            b.scratch
                .refreshes
                .iter()
                .map(|(_, a, z)| (a - base, z - base))
                .collect::<Vec<_>>()
        };
        // In order, with a gap between them: appended.
        batch.add(&shadow, base + 16, 8);
        batch.add(&shadow, base + 40, 8);
        batch.add(&shadow, base + 64, 8);
        assert_eq!(ranges(&batch), [(16, 24), (40, 48), (64, 72)]);
        // One that goes back: searched, and merged where it fits.
        batch.add(&shadow, base + 24, 8);
        assert_eq!(ranges(&batch), [(16, 32), (40, 48), (64, 72)]);
        batch.add(&shadow, base + 32, 8);
        assert_eq!(ranges(&batch), [(16, 48), (64, 72)]);
        // One that touches the last: merged with it.
        batch.add(&shadow, base + 72, 8);
        assert_eq!(ranges(&batch), [(16, 48), (64, 80)]);
    }

    #[test]
    fn flush_before_writes_flushes_only_overlapping_ranges() {
        let Some(_gpu) =
            crate::testgpu::device("flush_before_writes_flushes_only_overlapping_ranges")
        else {
            return;
        };
        let buf_a = crate::testgpu::TitleBuffer::new(256);
        let buf_b = crate::testgpu::TitleBuffer::new(256);
        let shadow_a = buf_a.shadow();
        let shadow_b = buf_b.shadow();
        let base_a = buf_a.address() as usize;
        let base_b = buf_b.address() as usize;
        let mut batch = Batch::default();
        batch.add(&shadow_a, base_a, 16);
        batch.add(&shadow_a, base_a + 64, 16);
        batch.add(&shadow_b, base_b, 16);

        batch.flush_before_writes(&[(
            shadow_a.clone(),
            (base_a + 12) as u64,
            (base_a + 32) as u64,
        )]);
        let remaining: Vec<_> = batch
            .scratch
            .refreshes
            .iter()
            .map(|(s, a, z)| (std::sync::Arc::ptr_eq(s, &shadow_a), *a, *z))
            .collect();
        assert_eq!(remaining.len(), 2);
        assert!(remaining.contains(&(true, base_a + 64, base_a + 80)));
        assert!(remaining.contains(&(false, base_b, base_b + 16)));
    }

    #[test]
    fn picked_write_spanning_disjoint_refreshes_flushes_each_hit() {
        let Some(_gpu) =
            crate::testgpu::device("picked_write_spanning_disjoint_refreshes_flushes_each_hit")
        else {
            return;
        };
        let buffer = crate::testgpu::TitleBuffer::new(256);
        let base = buffer.address();
        let shadow = buffer.shadow();
        let mut batch = Batch::default();
        for offset in (0..96).step_by(16) {
            batch.add(&shadow, base as usize + offset, 8);
        }
        let writes = [(8, 16), (18, 48), (56, 64), (65, 66)]
            .map(|(a, b)| (shadow.clone(), base + a, base + b));
        batch.flush_before_writes(&writes);
        assert_eq!(
            batch
                .scratch
                .refreshes
                .iter()
                .map(|r| r.1 - base as usize)
                .collect::<Vec<_>>(),
            [0, 48, 80]
        );
    }

    /// A flushed group the copy already holds whole is dropped
    /// ([`group_held`]), and one it does not hold refreshes as before:
    /// whatever the write watch serves, the bytes the copy keeps stay the
    /// title memory's, over serial and wide flushes alike.
    #[test]
    fn flushed_groups_refresh_only_what_the_copy_does_not_hold() {
        let Some(_gpu) = crate::testgpu::device(
            "host::tests::flushed_groups_refresh_only_what_the_copy_does_not_hold",
        ) else {
            return;
        };
        let page = crate::watch::PAGE;
        let buffer = crate::testgpu::TitleBuffer::new(2 * page);
        let base = buffer.address() as usize;
        let shadow = buffer.shadow();
        let words =
            |tag: u32| move |w: usize| tag.wrapping_add((w as u32).wrapping_mul(0x9e37_79b9));
        buffer.set_words(words(1));
        let ranges = [(8usize, 512usize), (page + 8, 512)];
        let title = |at: usize, len: usize| {
            // SAFETY: `buffer` owns its committed title memory.
            unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }
        };
        let mut batch = Batch::default();
        for wide in [false, true] {
            // The first flush of the ranges: the copy takes what it lacks.
            batch.add(&shadow, base + 8, 512);
            batch.add(&shadow, base + page + 8, 512);
            batch.flush_all(wide);
            for &(at, len) in &ranges {
                assert_eq!(
                    shadow.host_bytes(base + at, len),
                    title(at, len),
                    "first refresh at {at:#x} (wide={wide})"
                );
            }
            // Flushed again with nothing written, the bytes keep: a held
            // group is dropped, an unheld one finds no page written.
            batch.add(&shadow, base + 8, 512);
            batch.add(&shadow, base + page + 8, 512);
            batch.flush_all(wide);
            for &(at, len) in &ranges {
                assert_eq!(
                    shadow.host_bytes(base + at, len),
                    title(at, len),
                    "unchanged flush at {at:#x} (wide={wide})"
                );
            }
            // The title writes the ranges: the next flush lands the bytes.
            buffer.set_words(words(7));
            batch.add(&shadow, base + 8, 512);
            batch.add(&shadow, base + page + 8, 512);
            batch.flush_all(wide);
            for &(at, len) in &ranges {
                assert_eq!(
                    shadow.host_bytes(base + at, len),
                    title(at, len),
                    "written flush at {at:#x} (wide={wide})"
                );
            }
            buffer.set_words(words(1));
        }
    }

    /// [`group_held`]: a group the flush's poll did not cover never skips;
    /// a covered one skips exactly when the copy holds its runs as title
    /// memory has them, and a copy nothing has refreshed yet holds nothing.
    #[test]
    fn a_group_the_poll_covered_holds_exactly_what_its_copy_holds() {
        let Some(gpu) = crate::testgpu::device(
            "host::tests::a_group_the_poll_covered_holds_exactly_what_its_copy_holds",
        ) else {
            return;
        };
        let host = gpu.host();
        let page = crate::watch::PAGE;
        let buffer = crate::testgpu::TitleBuffer::new(2 * page);
        let base = buffer.address() as usize;
        let shadow = buffer.shadow();
        buffer.set_words(|w| 0x2200_0000u32.wrapping_add(w as u32));
        let group = |shadow: &std::sync::Arc<crate::shadow::Shadow>| {
            [
                (shadow.clone(), base + 8, base + 264),
                (shadow.clone(), base + page + 8, base + page + 264),
            ]
        };
        let pages = [(base / page, (base + 2 * page).div_ceil(page))];
        let runs =
            |group: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]| -> Vec<(u64, u64)> {
                group
                    .iter()
                    .map(|(_, from, to)| (*from as u64, *to as u64))
                    .collect()
            };
        // No poll: never held, whatever the copy holds.
        assert!(!group_held(&group(&shadow), 0, &[]));
        // The poll answered for nothing (`unwatched` covers the pages):
        // never held.
        assert!(!group_held(&group(&shadow), 1, &pages));
        // A copy nothing has refreshed holds nothing: not held even under
        // a poll that covers the pages (`holds_runs` is false for it in
        // any state of the watch).
        assert!(!group_held(&group(&shadow), 1, &[]));
        assert!(!shadow.holds_runs(runs(&group(&shadow))));
        let mut batch = Batch {
            host: Some(host),
            ..Batch::default()
        };
        for (s, from, to) in group(&shadow) {
            batch.add(&s, from, to - from);
        }
        batch.flush_all(true);
        // Under a poll that covers the pages, the flush skips the group
        // exactly when the copy holds it: the same question
        // [`crate::shadow::Shadow::update`] would ask per range.
        let (now, unwatched) = crate::watch::poll_merged(&pages);
        let g = group(&shadow);
        assert_eq!(
            group_held(&g, now, &unwatched),
            shadow.holds_runs(runs(&g)),
            "held under the poll must be holds_runs of the same runs"
        );
    }

    /// Preparation defaults to the worker pool; an explicit `XTP_WIDE`
    /// setting decides as it always did.
    #[test]
    fn preparation_defaults_to_the_pool_and_xtp_wide_still_decides() {
        assert!(prepared_wide_enabled(None));
        assert!(prepared_wide_enabled(Some("1")));
        assert!(prepared_wide_enabled(Some(" 1 ")));
        assert!(!prepared_wide_enabled(Some("0")));
        assert!(!prepared_wide_enabled(Some("")));
        assert!(!prepared_wide_enabled(Some("true")));
    }

    /// The grouping walk and its `group_held` staleness pass are copy
    /// preparation: a flush whose group is held counts them under
    /// [`Phase::Copies`], where the per-range staleness of
    /// [`crate::shadow::Shadow::update`] they replace used to be counted,
    /// not under `Other`.
    #[test]
    fn a_held_flush_counts_its_group_walk_as_copies_not_other() {
        let Some(_gpu) = crate::testgpu::device(
            "host::tests::a_held_flush_counts_its_group_walk_as_copies_not_other",
        ) else {
            return;
        };
        let page = crate::watch::PAGE;
        let window = super::submissions::watched(4 << 20);
        let shadow = crate::shadow::find(window as u64, page as u64).expect("a host copy");
        // The title writes sixty of the window's pages; the first flush
        // takes them all.
        let ranges: Vec<usize> = (0..60).map(|i| window + i * page).collect();
        for &at in &ranges {
            for i in 0..page / 4 {
                // SAFETY: the test's write-watched memory.
                unsafe { (at as *mut u32).add(i).write_volatile(0x2200_0000u32) };
            }
        }
        let mut batch = Batch::default();
        for &at in &ranges {
            batch.add(&shadow, at, page);
        }
        batch.flush_all(false);
        let runs: Vec<(u64, u64)> = ranges
            .iter()
            .map(|&at| (at as u64, (at + page) as u64))
            .collect();
        assert!(
            shadow.holds_runs(runs.iter().copied()),
            "the flush left the copy holding the pages"
        );
        let wide = prepared_wide();
        for &at in &ranges {
            batch.add(&shadow, at, page);
        }
        let _ = preparation::take();
        let waited = waited_here();
        let recording = preparation::Recording::start(std::time::Instant::now(), waited);
        batch.flush_all(wide);
        let after = waited_here();
        recording.finish(
            std::time::Instant::now(),
            after,
            std::time::Duration::ZERO,
            &preparation::Work::default(),
        );
        let frame = preparation::take();
        assert!(
            frame.times[Phase::Copies as usize] > frame.times[Phase::Other as usize],
            "the held group's walk went to {:?}, copies {:?}, all {:?}",
            frame.times[Phase::Other as usize],
            frame.times[Phase::Copies as usize],
            frame.times,
        );
    }

    #[test]
    fn wide_fills_finish_before_a_host_callback_and_keep_overlapping_fill_order() {
        let Some(gpu) = crate::testgpu::device("wide_fills_finish_before_a_host_callback") else {
            return;
        };
        let list = gpu.host().new_list().unwrap();
        let source = Box::new([0x11u8, 0x22, 0x33]);
        let mut upload = Box::new([0u8; 4]);
        let src = source.as_ptr();
        let dst = upload.as_mut_ptr();
        for i in 0..128 {
            let offset = i % 2;
            // SAFETY: each pointer is inside its own allocation.
            unsafe { list.defer_fill(dst.add(offset), src.add(offset), 1) };
        }
        let addr = dst as usize;
        list.defer_host((0, 0), move || {
            // SAFETY: the test owns this upload allocation through the callback.
            let filled = unsafe { std::slice::from_raw_parts(addr as *const u8, 4) };
            assert_eq!(filled, [0x11, 0x22, 0, 0]);
        });
        // SAFETY: both pointers are inside their allocations.
        unsafe { list.defer_fill(dst.add(1), src.add(2), 1) };
        list.run_deferred_with(&mut Batch::default(), true);
        assert_eq!(*upload, [0x11, 0x33, 0, 0]);

        let mut batch = Batch::default();
        let src = src as usize;
        batch
            .scratch
            .fills
            .extend((0..128).map(|i| (addr + i % 2, src + i % 3, 1)));
        batch.fill_with(true);
        assert_eq!(batch.work.fill_bytes, 2);
        // 126 is the last fill of byte 0 and 127 is the last of byte 1.
        assert_eq!(*upload, [0x11, 0x22, 0, 0]);
    }

    /// Concurrent shadow refreshes, batched fills, and parallel copy-back over
    /// 16 shadows on WARP produce the exact same bytes as the single-threaded
    /// path, preserving title writes (including three-way title-wins bytes).
    #[test]
    fn wide_refreshes_and_copy_back_over_16_shadows_match_single_threaded() {
        use crate::watch::PAGE;

        let test =
            "host::tests::wide_refreshes_and_copy_back_over_16_shadows_match_single_threaded";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let kernel = crate::testgpu::Kernel::new(host);

        const SHADOWS: usize = 16;
        const LEN: usize = 2 * PAGE;
        const FILLS: usize = 140;

        let initial = |shadow: usize, word: usize| {
            ((shadow as u32 + 1) << 24) ^ (word as u32).wrapping_mul(0x9e37_79b9)
        };
        let title_byte = |shadow, offset: usize| {
            initial(shadow, offset / 4).to_le_bytes()[offset % 4] ^ (0x50 + shadow) as u8
        };
        let run_case = |wide: bool| -> (Vec<Vec<u8>>, Vec<Vec<u8>>, Vec<u8>) {
            // 1. Batched upload fills above the parallel threshold (FEW = 96).
            let src_fill: Vec<u8> = (0..FILLS * 16)
                .map(|i| (i.wrapping_mul(37) + 11) as u8)
                .collect();
            let mut dst_fill = vec![0xeeu8; FILLS * 16];
            let mut fill_batch = Batch::default();
            for i in 0..FILLS {
                fill_batch.scratch.fills.push((
                    dst_fill.as_mut_ptr() as usize + i * 16,
                    src_fill.as_ptr() as usize + i * 16,
                    16,
                ));
            }
            fill_batch.fill_with(wide);
            assert_eq!(dst_fill, src_fill, "fills must match source (wide={wide})");

            // 2. 16 independent title buffers + shadows.
            let buffers: Vec<crate::testgpu::TitleBuffer> = (0..SHADOWS)
                .map(|_| crate::testgpu::TitleBuffer::new(LEN))
                .collect();
            let shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> =
                buffers.iter().map(|b| b.shadow()).collect();

            for (s, buf) in buffers.iter().enumerate() {
                buf.set_words(|w| initial(s, w));
            }

            // Disjoint intervals per shadow, added interleaved across shadows so
            // Batch::flush_all must group them per shadow cleanly.
            let mut batch = Batch::default();
            for &(offset, len) in &[(PAGE + 0x200, 0x400), (0x100, 0x300), (0x800, 0x200)] {
                for (s, buf) in buffers.iter().enumerate() {
                    batch.add(&shadows[s], buf.address() as usize + offset, len);
                }
            }
            batch.flush_all(wide);
            for (s, buf) in buffers.iter().enumerate() {
                let base = buf.address() as usize;
                // SAFETY: `buf` owns `LEN` bytes of committed title memory.
                let title = unsafe { std::slice::from_raw_parts(base as *const u8, LEN) };
                for &(offset, len) in &[(0x100, 0x300), (0x800, 0x200), (PAGE + 0x200, 0x400)] {
                    assert_eq!(
                        shadows[s].host_bytes(base + offset, len),
                        title[offset..offset + len],
                        "disjoint refresh shadow {s} offset {offset:#x} (wide={wide})"
                    );
                }
            }

            // Refresh all 16 shadows whole, then take snapshots for one submission.
            for (s, buf) in buffers.iter().enumerate() {
                batch.add(&shadows[s], buf.address() as usize, LEN);
            }
            batch.flush_all(wide);

            let sub = crate::shadow::submission();
            for (s, buf) in buffers.iter().enumerate() {
                shadows[s].writing(sub, buf.address() as usize + 1, LEN - 3);
            }

            // Run a real WARP compute dispatch writing 256 bytes into both pages
            // of every shadow.
            let list = host.new_list().unwrap();
            for (s, buf) in buffers.iter().enumerate() {
                let base = buf.address();
                kernel.dispatch_fill_raw(&list, &shadows[s], base + 0x100);
                kernel.dispatch_fill_raw(&list, &shadows[s], base + PAGE as u64 + 0x200);
            }
            list.close();
            host.execute(&[&list]);
            host.drain();

            // Simulate concurrent title CPU writes while the GPU ran:
            // - overlapping with the GPU write at 0x108..0x118 (title must win)
            // - outside the GPU write at 0x400..0x420 and PAGE + 0x500..0x520
            for (s, buf) in buffers.iter().enumerate() {
                let base = buf.address() as usize;
                let tag = (0x50 + s) as u8;
                // SAFETY: inside `buf`'s committed allocation.
                unsafe {
                    for offset in 0x108..0x118 {
                        // Flip bits relative to the exact preimage so every
                        // byte here counts as a title write in the merge.
                        ((base + offset) as *mut u8).write(title_byte(s, offset));
                    }
                    std::ptr::write_bytes((base + 0x400) as *mut u8, tag ^ 0x2a, 32);
                    std::ptr::write_bytes((base + PAGE + 0x500) as *mut u8, tag ^ 0x55, 32);
                }
            }

            let back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = buffers
                .iter()
                .enumerate()
                .map(|(s, buf)| (shadows[s].clone(), buf.address() as usize + 1, LEN - 3))
                .collect();
            let written = crate::shadow::copy_back_all_with(sub, &back, wide);
            assert!(written > 0, "expected GPU bytes written back (wide={wide})");

            let mut titles = Vec::with_capacity(SHADOWS);
            let mut hosts = Vec::with_capacity(SHADOWS);
            for (s, buf) in buffers.iter().enumerate() {
                let base = buf.address() as usize;
                // SAFETY: inside `buf`'s committed allocation.
                let title = unsafe { std::slice::from_raw_parts(base as *const u8, LEN) }.to_vec();
                let host_mem = shadows[s].host_bytes(base, LEN);

                // Verify three-way title-wins and GPU-only bytes on every shadow.
                let tag = (0x50 + s) as u8;
                assert!(
                    (0x108..0x118).all(|i| title[i] == title_byte(s, i)),
                    "shadow {s}: overlapping title write must win (wide={wide})"
                );
                assert!(
                    (0x108..0x118).all(|i| host_mem[i] == title_byte(s, i)),
                    "shadow {s}: host copy must take winning title write (wide={wide})"
                );
                assert!(
                    title[0x400..0x420].iter().all(|&b| b == tag ^ 0x2a),
                    "shadow {s}: title write on page 0 must be preserved (wide={wide})"
                );
                assert!(
                    title[PAGE + 0x500..PAGE + 0x520]
                        .iter()
                        .all(|&b| b == tag ^ 0x55),
                    "shadow {s}: title write on page 1 must be preserved (wide={wide})"
                );
                // First GPU word at 0x100 (word 0 of pattern) and 0x118 (word 6).
                assert_eq!(
                    u32::from_le_bytes(title[0x100..0x104].try_into().unwrap()),
                    crate::testgpu::pattern(0),
                    "shadow {s}: GPU write at 0x100 must land (wide={wide})"
                );
                assert_eq!(
                    u32::from_le_bytes(title[0x118..0x11c].try_into().unwrap()),
                    crate::testgpu::pattern(6),
                    "shadow {s}: GPU write at 0x118 must land (wide={wide})"
                );
                assert_eq!(
                    u32::from_le_bytes(title[PAGE + 0x200..PAGE + 0x204].try_into().unwrap()),
                    crate::testgpu::pattern(0),
                    "shadow {s}: GPU write on page 1 must land (wide={wide})"
                );

                titles.push(title);
                hosts.push(host_mem);
            }
            (titles, hosts, dst_fill)
        };

        let (single_titles, single_hosts, single_fills) = run_case(false);
        let (wide_titles, wide_hosts, wide_fills) = run_case(true);
        assert_eq!(
            wide_fills, single_fills,
            "wide fills must match single-threaded"
        );
        for s in 0..SHADOWS {
            assert_eq!(
                wide_titles[s], single_titles[s],
                "shadow {s}: wide title memory must match single-threaded byte-for-byte"
            );
            assert_eq!(
                wide_hosts[s], single_hosts[s],
                "shadow {s}: wide host copy must match single-threaded byte-for-byte"
            );
        }

        // End-to-end submission through Host::execute / Host::complete over 16 shadows.
        let src_buffers: Vec<crate::testgpu::TitleBuffer> = (0..SHADOWS)
            .map(|_| crate::testgpu::TitleBuffer::new(4096))
            .collect();
        let dst_buffers: Vec<crate::testgpu::TitleBuffer> = (0..SHADOWS)
            .map(|_| crate::testgpu::TitleBuffer::new(4096))
            .collect();
        for (s, buf) in src_buffers.iter().enumerate() {
            buf.set_words(|w| ((s as u32 + 1) << 16) | (w as u32));
        }
        let list = crate::testgpu::TitleList::new();
        for (src, dst) in src_buffers.iter().zip(&dst_buffers) {
            kernel.dispatch(
                list.host(),
                crate::testgpu::Pass::Copy,
                src.address(),
                dst.address(),
            );
        }
        list.run();
        for (s, dst) in dst_buffers.iter().enumerate() {
            let expected: Vec<u32> = (0..64).map(|w| ((s as u32 + 1) << 16) | w).collect();
            assert_eq!(
                &dst.words()[..64],
                &expected[..],
                "end-to-end WARP copy over 16 shadows failed at shadow {s}"
            );
        }
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn recorded_preserves_both_diagnostic_samples_without_deadlock() {
        let test = "host::tests::recorded_preserves_both_diagnostic_samples_without_deadlock";
        let Some(gpu) = crate::testgpu::device(test) else {
            return;
        };
        let host = gpu.host();
        let (done, result) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let list = host.new_list().unwrap();
            let snapshot = list.recorded();
            let deferred = list.deferred();
            done.send(
                std::sync::Arc::ptr_eq(&snapshot.dispatch_samples, &deferred.dispatch_samples)
                    && std::sync::Arc::ptr_eq(&snapshot.meshes, &deferred.meshes),
            )
            .unwrap();
        });
        // Un second verrouillage du même mutex bloquerait toute la suite de tests.
        assert!(
            result
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("recorded")
        );
        worker.join().unwrap();
    }

    /// A submission is split before each list it names again, by identity
    /// (equal values in two places are two lists).
    #[test]
    fn a_submission_is_split_before_a_list_named_again() {
        let (a, b, c, a_twin) = (1, 2, 3, 1);
        assert_eq!(first_repeat::<i32>(&[]), 0);
        assert_eq!(first_repeat(&[&a]), 1);
        assert_eq!(first_repeat(&[&a, &b, &c]), 3);
        assert_eq!(first_repeat(&[&a, &a]), 1);
        assert_eq!(first_repeat(&[&a, &b, &a]), 2);
        assert_eq!(first_repeat(&[&a, &b, &c, &b, &a]), 3);
        assert_eq!(first_repeat(&[&a, &a_twin]), 2);
    }

    /// Where a list stopped, the device-removed report names the commands
    /// between the barriers around it by their markers, and the noted
    /// commands after them: DRED's count may lag the GPU (xcl#1592).
    #[test]
    fn a_stopped_list_names_the_commands_around_and_after_it() {
        let (barrier, marker) = (
            D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER,
            D3D12_AUTO_BREADCRUMB_OP_SETMARKER,
        );
        let (dispatch, draw) = (
            D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
            D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED,
        );
        let history = [
            barrier, marker, dispatch, barrier, marker, dispatch, marker, draw,
        ];
        let markers = [
            (1, "first".to_owned()),
            (4, "second".to_owned()),
            (6, "third".to_owned()),
        ];
        let text = in_flight(&history, &markers, 2);
        assert!(
            text.starts_with(", commands 1..3 between its barriers:"),
            "{text}"
        );
        assert!(
            text.contains(&format!("; command 2 (op {}): first", dispatch.0)),
            "{text}"
        );
        let after = format!(
            "; after them (the count may lag the GPU): command 5 (op {}): second; command 7 \
             (op {}): third",
            dispatch.0, draw.0
        );
        assert!(text.ends_with(&after), "{text}");
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    #[test]
    fn adapter_ids_returns_vendor_and_device() {
        let Some(gpu) =
            crate::testgpu::device("host::tests::adapter_ids_returns_vendor_and_device")
        else {
            return;
        };
        let (vendor, device) = gpu.host().adapter_ids().expect("adapter IDs");
        assert!(vendor != 0 || device != 0);
    }

    #[test]
    fn the_frame_line_counts_title_submissions() {
        let ms = std::time::Duration::from_millis;
        let mut s = Submissions::new();
        let none = PerFrame {
            submissions: 0.0,
            lists: 0.0,
            longest_ms: 0.0,
            longest_gpu_ms: 0.0,
            longest_lists: 0,
        };
        assert_eq!(s.per_frame(2.0), none, "no submission: no division by zero");
        for (lists, gpu, total) in [(3, 10, 15), (5, 80, 120), (4, 30, 40), (0, 1, 2)] {
            s.add(
                lists,
                Ran {
                    gpu: ms(gpu),
                    total: ms(total),
                },
            );
        }
        // Four submissions over two frames, twelve lists; the longest is
        // the one longest in all.
        let want = PerFrame {
            submissions: 2.0,
            lists: 3.0,
            longest_ms: 120.0,
            longest_gpu_ms: 80.0,
            longest_lists: 5,
        };
        assert_eq!(s.per_frame(2.0), want);
        // Of a 500 ms frame with 300 ms in submissions, 200 outside them;
        // never below zero.
        assert_eq!(outside(500.0, 300.0), 200.0);
        assert_eq!(outside(100.0, 130.0), 0.0);
    }

    /// A title submission run in parts (a list named again) counts once on
    /// the frame-rate line, by its last part, with every part's lists and
    /// times; a whole one counts as itself.
    #[test]
    fn the_frame_line_counts_a_split_submission_once() {
        let ms = std::time::Duration::from_millis;
        let ran = |gpu, total| Ran {
            gpu: ms(gpu),
            total: ms(total),
        };
        let mut s = Submissions::new();
        let parts = Parts::default();
        // [a, b, a, c, a] runs as [a, b], [a, c], [a].
        assert_eq!(Title::Part(parts.clone()).counted(2, ran(10, 15)), None);
        assert_eq!(Title::Part(parts.clone()).counted(2, ran(20, 30)), None);
        let (lists, all) = Title::Last(Some(parts)).counted(1, ran(5, 8)).unwrap();
        s.add(lists, all);
        let whole = Title::Last(None).counted(3, ran(1, 2)).unwrap();
        s.add(whole.0, whole.1);
        let want = PerFrame {
            submissions: 2.0,
            lists: 4.0,
            longest_ms: 53.0,
            longest_gpu_ms: 35.0,
            longest_lists: 5,
        };
        assert_eq!(s.per_frame(1.0), want);
    }

    /// The GPU's time and the copying back the title's threads did not
    /// wait for: all of it waited for (synchronous submission) is no
    /// overlap; never below zero (the GPU's time is measured roughly).
    #[test]
    fn the_frame_line_shows_the_overlap() {
        assert_eq!(overlapped(200.0, 100.0, 300.0), 0.0);
        assert_eq!(overlapped(200.0, 100.0, 40.0), 260.0);
        assert_eq!(overlapped(10.0, 0.0, 15.0), 0.0);
    }

    /// Waits add up by the place that asked for them, longest first, per
    /// frame; taking them starts the counts again.
    #[test]
    fn waits_are_counted_by_where_they_were_asked() {
        #[track_caller]
        fn here() -> &'static std::panic::Location<'static> {
            std::panic::Location::caller()
        }
        let a = here();
        let b = here();
        let mut waits = Waits::default();
        waits.add(a, 1_000);
        waits.add(b, 6_000);
        waits.add(a, 3_000);
        let lines = waits.take(2.0, 8);
        let (la, lb) = (a.line(), b.line());
        assert_eq!(
            lines,
            [
                format!("host.rs:{lb} 3.0 ms/frame (0.5/frame)"),
                format!("host.rs:{la} 2.0 ms/frame (1.0/frame)"),
            ]
        );
        assert!(waits.take(1.0, 8).is_empty());
    }

    #[test]
    fn xtp_sync_submit_is_on_unless_empty_or_zero() {
        use std::ffi::OsStr;
        assert!(!sync_asked(None));
        assert!(!sync_asked(Some(OsStr::new(""))));
        assert!(!sync_asked(Some(OsStr::new("0"))));
        assert!(sync_asked(Some(OsStr::new("1"))));
        assert!(sync_asked(Some(OsStr::new("yes"))));
    }

    /// GPU copy destinations go back to title memory merged per host copy:
    /// overlapping and touching ranges as one, gaps left alone.
    #[test]
    fn copy_destinations_are_merged_per_host_copy() {
        let ranges = vec![
            (2u8, 100, 50),
            (1, 0, 10),
            (2, 150, 10),
            (1, 5, 3),
            (2, 0, 20),
            (1, 30, 5),
            (2, 140, 5),
        ];
        assert_eq!(
            merge_ranges(ranges, |k| usize::from(*k)),
            [(1, 0, 10), (1, 30, 5), (2, 0, 20), (2, 100, 60)]
        );
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    pub(crate) rt_scratch: Mutex<Option<ID3D12Resource>>,
    pub(crate) query_resolves: crate::query::Resolves,
    /// Swapped for a fresh one when the list is reset while it runs.
    allocator: Mutex<ID3D12CommandAllocator>,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) bounds_list: Option<ID3D12GraphicsCommandList1>,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Tracks host buffer states within this open list (keyed by raw
    /// `ID3D12Resource` pointer; `0` means `D3D12_RESOURCE_STATE_COMMON`), so
    /// copy/write barriers emit the real `Before` state after earlier draws
    /// implicitly promoted the buffer (e.g. to `VERTEX_AND_CONSTANT_BUFFER`).
    buffer_states: Mutex<std::collections::HashMap<usize, u32>>,
    /// The list that runs those transitions just before this one.
    prelude: Mutex<Prelude>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin (`twins`).
    twins: Mutex<twins::TwinUses>,
    /// Whether `twins` may have something for the next draw or dispatch
    /// (`HostList::planes_now`, `HostList::twins_written`): read without
    /// its lock, so that a list with nothing due takes none per bind.
    twins_due: std::sync::atomic::AtomicBool,
    /// The pipelines the list binds, for reports of slow submissions:
    /// shared with its submissions ([`Recorded`]), a reset starts a new set.
    pipelines: Mutex<std::sync::Arc<std::collections::BTreeSet<String>>>,
    writer: AtomicU64,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted.
    budget: Mutex<Option<(ID3D12Resource, usize)>>,
    pub(crate) decode_uses: Mutex<crate::resource::decode::Uses>,
    pub(crate) decode_pipeline: std::sync::atomic::AtomicBool,
    pub(crate) clamps: Mutex<crate::indirect::Runs>,
    /// The host fence value of its last submission (0: none): it is not
    /// dropped before that one has finished.
    last: AtomicU64,
    /// Up to which of its submissions the list's memory was handed to the
    /// timeline by a reset: its recording since uses none of theirs.
    fresh_after: AtomicU64,
    /// Whether its last submission was ours ([`Host::execute`]), not the
    /// title's: a reset then waits for it to finish.
    ours: std::sync::atomic::AtomicBool,
    /// Upscaling id noted on this list for frame generation (`streamline::submitted`).
    upscale_id: AtomicU64,
    /// Whether shader draws, dispatches, or indirect work on this list (or
    /// an earlier list in the submission before any barrier) may have
    /// un-barriered UAV writes pending (`list::barrier`, `barrier_groups`).
    uav_dirty: std::sync::atomic::AtomicBool,
    /// Tracks which host buffers may still have un-barriered UAV writes
    /// pending for the copy paths (`list::copy_uav_barrier`).
    uav_copy_state: Mutex<UavCopyState>,
    /// The UAV barriers this list's copy paths recorded: emitted (scoped to
    /// the buffer they order) and global ones skipped, since the list was
    /// made or reset ([`Self::barrier_recorded`], `take_barriers`). The
    /// frame line reads the mirror of every list's ([`barriers`]).
    barriers: [AtomicU64; 2],
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads:
    /// shared like `pipelines`.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<std::sync::Arc<Vec<Note>>>,
    /// With `XTP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

impl Drop for HostList {
    /// Its allocators and upload memory may not go while the GPU runs it,
    /// and a submission in flight still names it.
    fn drop(&mut self) {
        self.settle();
        crate::timestamps::forget(self);
    }
}

/// A closed prelude list and its allocator.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// What a submission keeps of a list's recording for its reports (slow
/// submissions, device removal): a reset while it runs starts the list's
/// next recording afresh without taking them from it.
#[derive(Clone, Default)]
struct Recorded {
    rt_sizes: std::sync::Arc<Vec<crate::rt::compaction::CompactedSize>>,
    #[cfg(feature = "diagnostics")]
    rt_samples: std::sync::Arc<Vec<crate::rt::probe::Sample>>,
    #[cfg(feature = "diagnostics")]
    dispatch_samples: std::sync::Arc<Vec<crate::indirect::Sample>>,
    pipelines: std::sync::Arc<std::collections::BTreeSet<String>>,
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Vec<Note>>,
    /// What its draws read and its dispatches wrote (`XTP_MESH_STATS`).
    #[cfg(feature = "diagnostics")]
    meshes: std::sync::Arc<Vec<crate::meshstat::Probe>>,
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States =
    std::collections::HashMap<usize, (u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;

/// Whether device-removed data is on (`XTP_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // `XTP_D3D12_DRED=0` (or empty) is off: not set alone.
        if !crate::dred::asked(std::env::var_os("XTP_D3D12_DRED").as_deref()) {
            return false;
        }
        cfg!(feature = "diagnostics") && std::env::var_os("XTP_D3D12_DRED").is_some()
    })
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`XTP_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `XTP_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("XTP_GPU_TIMING").is_some())
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// The name a host list gets for the device-removed report ([`name`]).
fn list_name(list: &ID3D12GraphicsCommandList) -> String {
    format!("xtp host list {:#x}", list.as_raw() as usize)
}

/// Upload chunks handed out front to back: the chunks, the one in use and
/// the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(ID3D12Resource, usize, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

/// The upload memory of one list scratch chunk, unless [`scratch_chunk`]
/// says less.
const SCRATCH_CHUNK: u64 = 4 << 20;
/// A scratch chunk on a host with less than 32 GiB of RAM
/// ([`low_memory_host`]). In a world session on such a host
/// (16 GiB), 96 % of the lists' recordings used up to 256 KiB of scratch
/// (33 KiB on average) and none more than 4 MiB, while each list kept a
/// 4 MiB chunk: 278 chunks held 1.1 GiB of upload memory for 70 MiB used.
/// With 256 KiB chunks they held 122 to 127 MiB, at the same frame rate
/// (fogydes/XTP#45). A recording that needs more takes more chunks, and an
/// allocation larger than a chunk its own buffer, as before.
const SCRATCH_CHUNK_LOW: u64 = 256 << 10;

/// Below this much RAM, list scratch chunks are [`SCRATCH_CHUNK_LOW`].
const LOW_MEMORY_BYTES: u64 = 32 << 30;

/// Whether the machine has less than [`LOW_MEMORY_BYTES`] of RAM. Unit tests
/// keep 4 MiB chunks whatever the machine runs on. The same test as
/// `resource::pool`'s `low_memory_host`, which lives there while the pool's
/// low-RAM defaults are not on `main` yet; the two become one then.
fn low_memory_host() -> bool {
    static LOW: OnceLock<bool> = OnceLock::new();
    *LOW.get_or_init(|| !cfg!(test) && total_physical_ram().is_some_and(|b| b < LOW_MEMORY_BYTES))
}

/// Total physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
fn total_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: a sized structure of ours.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status.ullTotalPhys)
}

/// The bytes of a list scratch chunk: `XTP_SCRATCH_CHUNK_KIB` (rounded up to
/// 64 KiB, D3D12's buffer placement, at most [`SCRATCH_CHUNK`]), else
/// [`SCRATCH_CHUNK_LOW`] on a host with less than 32 GiB of RAM, else
/// [`SCRATCH_CHUNK`].
fn scratch_chunk() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let asked = std::env::var("XTP_SCRATCH_CHUNK_KIB").ok();
        let bytes = chunk_for(asked.as_deref(), low_memory_host());
        if bytes != SCRATCH_CHUNK {
            tracing::info!(kib = bytes >> 10, "list scratch chunks");
        }
        bytes
    })
}

/// [`scratch_chunk`] for `XTP_SCRATCH_CHUNK_KIB`'s value and whether the
/// host has less than 32 GiB of RAM.
fn chunk_for(asked: Option<&str>, low_memory: bool) -> u64 {
    match asked.map(str::trim).and_then(|v| v.parse::<u64>().ok()) {
        Some(kib) if kib > 0 => (kib.min(SCRATCH_CHUNK >> 10) << 10).next_multiple_of(64 << 10),
        _ if low_memory => SCRATCH_CHUNK_LOW,
        _ => SCRATCH_CHUNK,
    }
}

/// What a list reset while it ran leaves to its running submission.
struct Retired {
    allocator: ID3D12CommandAllocator,
    prelude: Prelude,
    deferred: Deferred,
    scratch: Scratch,
    states: States,
    budget: Option<(ID3D12Resource, usize)>,
}

// SAFETY: D3D12 objects are free-threaded; the scratch and budget pointers
// are persistent mappings of their buffers, which go with them.
unsafe impl Send for Retired {}

/// Allocators, preludes and scratch chunks whose submissions finished,
/// for lists reset while they run (dozens per world frame).
static SPARE_ALLOCATORS: Mutex<Vec<ID3D12CommandAllocator>> = Mutex::new(Vec::new());
static SPARE_PRELUDES: Mutex<Vec<Prelude>> = Mutex::new(Vec::new());
static SPARE_SCRATCH: Mutex<Vec<(ID3D12Resource, usize, u64)>> = Mutex::new(Vec::new());
/// Spares kept of each kind at most.
const SPARES: usize = 256;

/// MiB of spare scratch chunks kept at most, from the setting's text: 64
/// when unset or not a number, else the asked count up to 4096 (`0` keeps
/// none).
fn spare_scratch_mib(text: Option<&str>) -> u64 {
    text.and_then(|t| t.trim().parse::<u64>().ok())
        .map_or(64, |mib| mib.min(4096))
}

/// The bytes of spare scratch chunks kept at most, once per process
/// (`XTP_SPARE_SCRATCH_MIB`, 64 by default; `0` keeps none). The world's
/// lists recycle a few chunks a frame; a spare for every list ever reset
/// held a GiB of mapped upload the next submission could not use
/// (`SPARES` chunks of 4 MiB). A chunk past the budget drops, which its
/// lease gives back to the upload pool, whose reserve thread frees the
/// heaps left empty.
fn spare_scratch_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        spare_scratch_mib(std::env::var("XTP_SPARE_SCRATCH_MIB").ok().as_deref()) << 20
    })
}

/// The bytes of spare scratch chunks the budget still keeps, past the widths
/// `kept` of those already in the pool.
fn spare_room(budget: u64, kept: &[u64]) -> u64 {
    budget.saturating_sub(kept.iter().copied().sum())
}

/// Recordings of lists ended (by a reset) since the last memory line, by the
/// scratch memory they used: up to 256 KiB, 1 MiB, 4 MiB, past 4 MiB; then
/// the chunks those lists held and the bytes they used.
static SCRATCH_USE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Scratch allocations larger than a chunk since the last memory line, each
/// in a buffer of its own: how many, and their bytes.
static SCRATCH_OWN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The scratch bytes a recording that ended held: the chunks before the
/// current one are full, `used` is what the current one holds. The chunk
/// size is the scratch's own ([`scratch_chunk`]), not a fixed 4 MiB: with
/// 256 KiB chunks, counting full chunks at 4 MiB overstates held memory
/// sixteen-fold.
fn scratch_held(chunks: usize, current: usize, used: u64, chunk: u64) -> u64 {
    if chunks == 0 {
        0
    } else {
        current as u64 * chunk + used
    }
}

/// Counts the scratch memory of a recording that ends ([`SCRATCH_USE`]).
fn note_scratch_use(s: &Scratch) {
    let used = scratch_held(s.chunks.len(), s.current, s.used, scratch_chunk());
    let class = match used {
        0..=0x4_0000 => 0,
        0x4_0001..=0x10_0000 => 1,
        0x10_0001..=0x40_0000 => 2,
        _ => 3,
    };
    SCRATCH_USE[class].fetch_add(1, Ordering::Relaxed);
    SCRATCH_USE[4].fetch_add(s.chunks.len() as u64, Ordering::Relaxed);
    SCRATCH_USE[5].fetch_add(used, Ordering::Relaxed);
}

/// [`SCRATCH_USE`] since the last call, for the memory line.
fn scratch_use() -> String {
    let [small, mid, chunk, big, held, used] =
        SCRATCH_USE.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let [own, own_bytes] = SCRATCH_OWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let ended = small + mid + chunk + big;
    format!(
        "{ended} list recordings ended ({small} used up to 256 KiB of scratch, {mid} up to 1 MiB, \
         {chunk} up to 4 MiB, {big} more), holding {held} chunks for {} MiB used; \
         {own} allocations larger than a chunk in buffers of their own ({} KiB)",
        used >> 20,
        own_bytes >> 10
    )
}

/// The spare scratch chunks held now (for the memory line).
fn spare_scratch_chunks() -> usize {
    pool(&SPARE_SCRATCH).len()
}

fn pool<T>(spares: &'static Mutex<Vec<T>>) -> std::sync::MutexGuard<'static, Vec<T>> {
    spares.lock().unwrap_or_else(|e| e.into_inner())
}

impl Retired {
    /// Once the submission that used them has finished.
    fn retire(self) {
        // Under critical pressure the memory goes back to the OS at once
        // (the fork's bury without lag): nothing is parked, and what is
        // already parked is reclaimed with it.
        if pressure::critical() {
            emergency_reclaim();
            drop(self);
            return;
        }
        // SAFETY: nothing running uses the allocators any more.
        unsafe {
            if self.allocator.Reset().is_ok() && pool(&SPARE_ALLOCATORS).len() < SPARES {
                pool(&SPARE_ALLOCATORS).push(self.allocator);
            }
            if self.prelude.0.Reset().is_ok() && pool(&SPARE_PRELUDES).len() < SPARES {
                pool(&SPARE_PRELUDES).push(self.prelude);
            }
        }
        let mut spare = pool(&SPARE_SCRATCH);
        // The tuple's second word is a mapped pointer, not a size: a spare
        // chunk's bytes come from its own description.
        let kept: Vec<u64> = spare
            .iter()
            // SAFETY: a plain query.
            .map(|(buffer, _, _)| unsafe { buffer.GetDesc() }.Width)
            .collect();
        let mut room = spare_room(spare_scratch_bytes(), &kept);
        for (buffer, data, gpu) in self.scratch.chunks {
            // SAFETY: a plain query.
            let len = unsafe { buffer.GetDesc() }.Width;
            if spare.len() < SPARES && len <= room {
                room -= len;
                spare.push((buffer, data, gpu));
            }
        }
        drop((self.deferred, self.states, self.budget));
    }
}

/// Union of two valid overlapping or adjacent byte ranges, in either order.
fn joined_range(a: usize, n: usize, b: usize, m: usize) -> Option<(usize, usize)> {
    let (end_a, end_b) = (a.checked_add(n)?, b.checked_add(m)?);
    (a <= end_b && b <= end_a).then(|| (a.min(b), end_a.max(end_b) - a.min(b)))
}

/// Empties the spare pools and drops the snapshot rooms, throttled so
/// concurrent callers do not spin: everything parked is finished with, so
/// dropping it gives its system memory back to the OS at once.
pub(crate) fn emergency_reclaim() {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let last = LAST_MS.load(Ordering::Relaxed);
    if now < last.saturating_add(pressure::RECLAIM_MS)
        || LAST_MS
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    // One pool at a time: three guards held together would work (all
    // leaf locks, always taken in this order) and interlock the first
    // future taker of another order.
    let dropped = pool(&SPARE_ALLOCATORS).drain(..).count();
    let preludes = pool(&SPARE_PRELUDES).drain(..).count();
    let chunks = pool(&SPARE_SCRATCH).drain(..).count();
    if (dropped, preludes, chunks) != (0, 0, 0) {
        tracing::info!(
            allocators = dropped,
            preludes,
            scratch_chunks = chunks,
            "parked host memory reclaimed under memory pressure"
        );
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies where neither side has a host copy (the others run on
    /// the GPU), which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory.
    Fill(usize, usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory: the range it writes, the range it
    /// reads (address, bytes).
    Run(Box<dyn Fn() + Send>, (usize, usize), (usize, usize)),
    /// Work that writes host memory only, and the title memory it reads.
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64),
    /// A buffer copy the list records on the GPU writes a range (address,
    /// bytes) of a buffer's host copy: all of it goes back to title memory
    /// once the list has run.
    GpuCopy(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// A memory write the list records on the GPU (bytes), for the
    /// frame-rate line.
    GpuWord(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date (and, optionally, decides
    /// its copy or records a late copy once refreshed): once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    /// `(staging, decide, resource_key, deferrable)`.
    Texture(
        std::sync::Arc<crate::texture::Staging>,
        Option<Box<dyn Fn() + Send>>,
        usize,
        bool,
    ),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// Shaders of the list pick buffer views of a view heap's title slots
    /// when they run: the runs those views read are brought up to date, and
    /// (shaders writing through them) those they write declared written,
    /// once per submission whichever lists ask, until a `Copy` or `Run`
    /// intervenes (`crate::descriptor::host::PickedStep`).
    Picked(std::sync::Arc<crate::descriptor::host::PickedStep>),
}

/// Title memory moved by submissions since the last frame-rate line, as
/// (count, bytes): buffer copies made on the GPU between host copies, memory
/// writes made on the GPU inside lists, buffer copies made on the CPU.
#[derive(Clone, Copy)]
pub(crate) enum Moved {
    GpuCopy,
    ListWrite,
    CpuCopy,
}

static MOVED: [[std::sync::atomic::AtomicU64; 2]; 3] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 3];

/// Counts title memory a submission moves (see [`Moved`]).
pub(crate) fn moved(what: Moved, bytes: usize) {
    let [count, total] = &MOVED[what as usize];
    count.fetch_add(1, Ordering::Relaxed);
    total.fetch_add(bytes as u64, Ordering::Relaxed);
}

/// Dynamic descriptor slots a recording leases (title heap, first,
/// count): given back when the recording goes, which for a list reset
/// while it runs is once that submission has finished.
struct DynamicLease(usize, u32, u32);

impl Drop for DynamicLease {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic(self.0, self.1, self.2);
    }
}

/// Work a list runs as it closes ([`HostList::at_close`]).
type Closing = Box<dyn FnOnce(&HostList) + Send>;

/// Work a list runs at each of its submissions ([`HostList::at_submit`]).
type Submitting = std::sync::Arc<dyn Fn(&HostList) + Send + Sync>;

/// Latest write at each address, represented by the starts of runs with the
/// same serial. A zero serial is a gap. An overwrite preserves both tails.
#[derive(Default)]
struct WriteRanges(std::collections::BTreeMap<usize, u64>);

impl WriteRanges {
    fn at(&self, address: usize) -> u64 {
        self.0.range(..=address).next_back().map_or(0, |(_, &v)| v)
    }

    fn record(&mut self, from: usize, to: usize, serial: u64) {
        let tail = self.at(to);
        while let Some((&at, _)) = self.0.range(from..to).next() {
            self.0.remove(&at);
        }
        self.0.insert(from, serial);
        self.0.insert(to, tail);
    }

    fn latest(&self, from: usize, to: usize) -> u64 {
        self.0
            .range(from..to)
            .map(|(_, &v)| v)
            .max()
            .unwrap_or(0)
            .max(self.at(from))
    }
}

/// Whether the buffers a bind's shaders write via unordered access are
/// tracked, so a copy takes a scoped UAV barrier only on one they wrote:
/// unless `XTP_COPY_UAV_BUFFERS=0`, where every copy of a list with
/// un-barriered shader writes takes one, as before the tracking.
fn copy_uav_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| copy_uav_buffers_for(std::env::var("XTP_COPY_UAV_BUFFERS").ok().as_deref()))
}

/// [`copy_uav_buffers`] for `XTP_COPY_UAV_BUFFERS`'s value: on unless `0`.
pub(crate) fn copy_uav_buffers_for(setting: Option<&str>) -> bool {
    setting.is_none_or(|v| v.trim() != "0")
}

/// Per-buffer UAV write state for copy paths (`list::copy_uav_barrier`).
enum UavCopyState {
    /// Any buffer may have pending UAV writes (fresh/reset list, opaque
    /// `mark_uav_dirty`, or a shader with runtime-indexed writes), except
    /// those already given a scoped UAV barrier since then.
    AllExcept(std::collections::HashSet<usize>),
    /// A global UAV barrier ran since the last unknown write; only these
    /// specific host buffers have had UAV writes since then.
    Only(std::collections::HashSet<usize>),
}

impl Default for UavCopyState {
    fn default() -> Self {
        Self::AllExcept(std::collections::HashSet::new())
    }
}

/// Per recording. Key zero covers submission-time writes to title memory.
/// GPU writes name the shadow they actually target.
#[derive(Default)]
struct BufferWrites {
    serial: u64,
    ranges: std::collections::HashMap<usize, WriteRanges>,
    unknown: u64,
    binding: bool,
    indexed_output: bool,
    shader_outputs: Vec<(usize, usize, usize)>,
    /// Host `ID3D12Resource` raw pointers written via UAV during the last
    /// completed bind, and whether that bind had runtime-indexed UAV writes.
    last_uav_buffers: Vec<usize>,
    last_uav_unknown: bool,
}

impl BufferWrites {
    fn record(&mut self, copy: usize, address: usize, len: usize) {
        if len != 0 {
            self.serial += 1;
            self.ranges.entry(copy).or_default().record(
                address,
                address.saturating_add(len),
                self.serial,
            );
        }
    }

    fn latest(&self, copy: usize, address: usize, end: usize) -> u64 {
        self.ranges.get(&copy).map_or(0, |r| r.latest(address, end))
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    rt_sizes: std::sync::Arc<Vec<crate::rt::compaction::CompactedSize>>,
    #[cfg(feature = "diagnostics")]
    rt_samples: std::sync::Arc<Vec<crate::rt::probe::Sample>>,
    #[cfg(feature = "diagnostics")]
    dispatch_samples: std::sync::Arc<Vec<crate::indirect::Sample>>,
    /// What the list's draws read and its dispatches wrote, in recorded
    /// order (`XTP_MESH_STATS`).
    #[cfg(feature = "diagnostics")]
    meshes: std::sync::Arc<Vec<crate::meshstat::Probe>>,
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Fill steps saved at record time, counted each time this list runs.
    merged_fills: u64,
    last_fill_base: usize,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    rt_recording: Option<std::sync::Arc<()>>,
    rt_size_page: crate::rt::compaction::SizePage,
    rt_results: Vec<std::sync::Arc<crate::rt::ResultBuffer>>,
    /// Dynamic descriptor slots leased by this recording.
    dynamic: Vec<DynamicLease>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize)>,
    /// Times `refreshed` was emptied ([`HostList::refresh_epoch`]).
    refresh_epoch: u64,
    /// Work the list runs as it closes ([`HostList::at_close`]).
    closing: Vec<Closing>,
    /// Work the list runs at each submission ([`HostList::at_submit`]).
    submitting: Vec<Submitting>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Title textures of wanted kinds ([`crate::texback`]) written by shaders
    /// in this list, copied to readback buffers when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Readback copies recorded at close, tiled into title memory once the
    /// submission completes.
    texture_backs: Vec<std::sync::Arc<crate::texback::Back>>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// The memory values the list waits for, in recorded order: its queue
    /// submits it once they are met (`queue::wait32`, `queue::wait64`).
    value_waits: Vec<crate::queue::ValueWait>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    indirect_writers: crate::indirect::Writers,
    buffer_writes: BufferWrites,
    /// Shadow and title range read by a recorded GPU copy into CBV memory.
    cbv_reads: std::collections::HashSet<(usize, usize, usize)>,
}

/// A list a submission in flight names.
#[derive(Clone, Copy)]
struct ListRef(*const HostList);

// SAFETY: host lists are used from any thread (their state is behind
// locks), and one is not dropped while a submission naming it is in flight
// (`HostList::last`); a reset hands the memory such a submission uses to
// the timeline instead of reusing it.
unsafe impl Send for ListRef {}

impl ListRef {
    fn get<'a>(self) -> &'a HostList {
        // SAFETY: as above, the list outlives the submission.
        unsafe { &*self.0 }
    }
}

/// What is left of a submission once the GPU has run it.
struct Pending {
    lists: Vec<ListRef>,
    /// Each list's recording as submitted.
    recorded: Vec<Recorded>,
    /// Its number in the host copies (`shadow::submission`).
    submission: u64,
    /// The destinations of its GPU buffer copies (host copy, address,
    /// bytes), merged per host copy.
    copied: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// The ranges its shaders write (host copy, address, bytes), merged
    /// per host copy.
    back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Compute-written texture readbacks to tile into title memory on completion.
    texture_backs: Vec<std::sync::Arc<crate::texback::Back>>,
    /// Its bottom-of-pipe writes, in list order: address, what, bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    submitted: std::time::Instant,
    /// The time it took to prepare.
    preparing: std::time::Duration,
    /// For a title submission or a part of one: how the frame-rate line
    /// counts it.
    title: Option<Title>,
    /// The host fence value it signals (0 in tests that push by hand).
    fence: u64,
}

impl Pending {
    /// A submission's, after its steps ran, with the title memory its GPU
    /// work writes (written back, written at the bottom of the pipe) and
    /// reads (host copies and textures brought up to date for it).
    fn of(runs: &[&HostList], submission: u64) -> (Pending, Touches) {
        type Ranges = Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>;
        let (mut back, mut copied): (Ranges, Ranges) = (Vec::new(), Vec::new());
        let mut texture_backs = Vec::new();
        let (mut writes, mut touches) = (Vec::new(), Touches::default());
        // One list's lock at a time: a submission may name a list twice.
        for list in runs {
            let deferred = list.deferred();
            for &(copy, from, to) in &deferred.cbv_reads {
                touches.cbv_reads.entry(copy).or_default().push((from, to));
            }
            for step in &deferred.copies {
                match step {
                    Step::GpuWrite(shadow, address, len, _) => {
                        back.push((shadow.clone(), *address, *len));
                    }
                    Step::GpuCopy(shadow, address, len) => {
                        copied.push((shadow.clone(), *address, *len));
                    }
                    Step::Refresh(_, address, len) => {
                        touches.reads.push((*address, address + len));
                    }
                    Step::Texture(staging, _, _, _) => {
                        touches.reads.push(staging.range());
                        touches
                            .staging
                            .insert(std::sync::Arc::as_ptr(staging) as usize);
                    }
                    Step::Plane((address, len), _) => {
                        touches.reads.push((*address, address.saturating_add(*len)));
                    }
                    // What the submission was given of the heap's listing,
                    // taken by its first step: the runs refreshed, and the
                    // runs its shaders write, which go back as `GpuWrite`s.
                    Step::Picked(step) => {
                        let (reads, writes) = step.touches(submission);
                        touches.reads.extend(reads);
                        back.extend(writes.into_iter().map(|(shadow, from, to)| {
                            (shadow, from as usize, (to - from) as usize)
                        }));
                    }
                    _ => {}
                }
            }
            for back in &deferred.texture_backs {
                texture_backs.push(back.clone());
                touches.labels.push(back.range());
            }
            for &(at, what, bytes) in &deferred.writes {
                writes.push((at, what, bytes));
                touches.labels.push((at, at + bytes));
            }
        }
        // GPU copy destinations are exactly what the GPU wrote, so all of
        // each goes back, merged per host copy (a world frame makes
        // thousands of small copies, often side by side: each write opens
        // the guard of its title memory).
        let copied = merge_ranges(copied, |s| std::sync::Arc::as_ptr(s) as usize);
        // Shader-written ranges merged per host copy too, those that overlap
        // or touch into one: each byte is compared and goes back once. The
        // world's passes declare the same big ranges dozens of times, and
        // overlapping views of its 174 MB heap; only identical ranges were
        // merged before, and a second range over bytes the first had put
        // back wrote older title bytes over newer ones.
        let back = merge_ranges(back, |s| std::sync::Arc::as_ptr(s) as usize);
        // What the GPU writes through host copies, each range once (later
        // steps look them up one by one).
        let through = |ranges: &Ranges| -> Vec<(usize, usize, usize)> {
            ranges
                .iter()
                .map(|(s, a, l)| (std::sync::Arc::as_ptr(s) as usize, *a, a + l))
                .collect()
        };
        (touches.shaders, touches.copies) = (through(&back), through(&copied));
        let pending = Pending {
            lists: runs.iter().map(|&l| ListRef(l)).collect(),
            recorded: runs.iter().map(|l| l.recorded()).collect(),
            submission,
            copied,
            back,
            texture_backs,
            writes,
            submitted: std::time::Instant::now(),
            preparing: std::time::Duration::ZERO,
            title: None,
            fence: 0,
        };
        (pending, touches)
    }
}

/// A thread's event for waiting on the host fence.
struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: our own handle, no longer waited on.
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.0) };
    }
}

thread_local! {
    /// Null if it could not be made: the fence wait then blocks by itself.
    // SAFETY: plain event creation.
    static EVENT: Event = Event(unsafe { CreateEventW(None, false, false, None) }.unwrap_or_default());
    /// Whether this is the completion thread, whose waits are not the
    /// title's.
    static FINISHER: Cell<bool> = const { Cell::new(false) };
    /// How deep this thread is in [`Host::waiting`], and the microseconds
    /// it waited so far.
    static WAITING: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

/// Microseconds this thread has waited for submissions so far.
fn waited_here() -> u64 {
    WAITING.get().1
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// The adapter's PCI vendor and device IDs; `None` if the system does
    /// not name the adapter.
    // Ported from PastiiJay/klbf-lab commit f73233c8 (author aidzz / @BrokeAsh, GPL-3.0-or-later).
    pub(crate) fn adapter_ids(&self) -> Option<(u32, u32)> {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIFactory4,
        };
        // SAFETY: plain DXGI queries for this device's adapter.
        let desc = unsafe {
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .ok()?
                .EnumAdapterByLuid::<IDXGIAdapter1>(self.device.GetAdapterLuid())
                .ok()?
                .GetDesc1()
                .ok()?
        };
        Some((desc.VendorId, desc.DeviceId))
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude_allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let prelude: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &prelude_allocator,
                None,
            )?;
            prelude.Close()?;
            // Named for the device-removed report (with its data on), which
            // finds a list by name where DRED gives no pointer to it.
            name(&list, || list_name(&list));
            name(&prelude, || {
                format!("xtp host prelude {:#x}", prelude.as_raw() as usize)
            });
            Ok(HostList {
                rt_scratch: Mutex::default(),
                allocator: Mutex::new(allocator),
                bounds_list: if self.depth_bounds {
                    Some(list.cast()?)
                } else {
                    None
                },
                list,
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                query_resolves: Default::default(),
                states: Mutex::default(),
                buffer_states: Mutex::default(),
                prelude: Mutex::new((prelude_allocator, prelude)),
                twins: Mutex::default(),
                twins_due: Default::default(),
                pipelines: Mutex::default(),
                writer: AtomicU64::new(0),
                budget: Mutex::default(),
                decode_uses: Mutex::default(),
                decode_pipeline: Default::default(),
                clamps: Mutex::default(),
                last: AtomicU64::new(0),
                fresh_after: AtomicU64::new(0),
                ours: std::sync::atomic::AtomicBool::new(false),
                upscale_id: AtomicU64::new(0),
                uav_dirty: std::sync::atomic::AtomicBool::new(true),
                uav_copy_state: Default::default(),
                barriers: Default::default(),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// A command allocator nothing runs from: a spare, or a new one.
    fn fresh_allocator(&self) -> Option<ID3D12CommandAllocator> {
        let spare = pool(&SPARE_ALLOCATORS).pop();
        spare.or_else(|| {
            // SAFETY: plain object creation.
            let made = unsafe {
                self.device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            };
            made.ok()
        })
    }

    /// A closed prelude list and its allocator, nothing running from them.
    fn fresh_prelude(&self) -> Option<Prelude> {
        let spare = pool(&SPARE_PRELUDES).pop();
        if spare.is_some() {
            return spare;
        }
        let allocator = self.fresh_allocator()?;
        // SAFETY: plain object creation.
        unsafe {
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            list.Close().ok()?;
            Some((allocator, list))
        }
    }

    /// Runs closed lists of ours (not counted on the frame-rate line). Their
    /// submission joins the timeline, finished once the GPU has run it.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        self.run(runs, false);
    }

    /// Runs closed lists of ours synchronously until GPU completion and
    /// copy-back finish.
    pub(crate) fn execute_sync(&self, runs: &[&HostList]) {
        self.run_as(runs, false, true);
    }

    /// Runs a title submission (the lists of one `ExecuteCommandLists`),
    /// counted for the frame-rate line once it has finished.
    pub(crate) fn submit(&self, runs: &[&HostList]) {
        crate::resource::reap_placed_views();
        #[cfg(feature = "diagnostics")]
        crate::passdump::submitted(runs);
        #[cfg(feature = "diagnostics")]
        crate::frameprobe::submitted(runs);
        // Light the lists read through views in another format, decoded
        // first (`resource::alias_copy`).
        crate::resource::run_decodes(self);
        self.run(runs, true);
    }

    fn run(&self, runs: &[&HostList], title: bool) {
        self.run_as(runs, title, sync_submit());
    }

    /// As [`Host::run`], waited for and finished before returning with
    /// `sync`.
    fn run_as(&self, runs: &[&HostList], title: bool, sync: bool) {
        pressure::refresh(&self.device);
        // Pressured, not critical yet: what is parked is reclaimed all the
        // same (throttled), before the pressure turns critical.
        if pressure::pressured() {
            emergency_reclaim();
        }
        crate::pipeline::trim_library();
        #[cfg(feature = "diagnostics")]
        SPLITS[0].fetch_add(1, Ordering::Relaxed);
        if !sync {
            self.finisher.call_once(|| {
                let spawned = std::thread::Builder::new()
                    .name("xtp-gpu-finisher".into())
                    .spawn(|| made().into_iter().for_each(Host::finish_loop));
                match spawned {
                    Ok(_) => self.finisher_up.store(true, Ordering::Release),
                    Err(e) => tracing::warn!(
                        error = %e,
                        "no completion thread; submissions finish when needed"
                    ),
                }
            });
        }
        // A title may name a list more than once in a submission; D3D12 runs
        // a list again only once its previous execution has finished, in one
        // `ExecuteCommandLists` or not (debug layer message 553), and each
        // run of a list rewrites its prelude, upload memory and budget word.
        // Such a submission goes in parts, each up to the next list named
        // again, run once the part before has finished: the GPU runs the
        // same lists in the same order, and each run finds what the run
        // before wrote. The wait releases the host submission lock, but a
        // title queue retains its line lock and a held submission retains
        // release_held's global lock, delaying other queues. Counted once, by
        // its last part, with all its parts' lists and their times
        // preparing, on the GPU and copying back; the waits between them
        // count as waiting, as a caller's would.
        let mut rest = runs;
        let mut parts: Option<Parts> = None;
        loop {
            let (part, next) = rest.split_at(first_repeat(rest));
            let counted = title.then(|| match next {
                [] => Title::Last(parts.take()),
                _ => Title::Part(parts.get_or_insert_default().clone()),
            });
            self.run_part(part, counted, sync);
            let Some(again) = next.first() else {
                return;
            };
            #[cfg(feature = "diagnostics")]
            let waiting = {
                SPLITS[1].fetch_add(1, Ordering::Relaxed);
                std::time::Instant::now()
            };
            self.settle(again.last.load(Ordering::Acquire));
            #[cfg(feature = "diagnostics")]
            SPLITS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            rest = next;
        }
    }

    /// Runs `runs`, no list among them twice: one submission, a title's
    /// (or a part of one) with `title`, counted for the frame-rate line as
    /// it says.
    fn run_part(&self, runs: &[&HostList], title: Option<Title>, sync: bool) {
        let is_title = title.is_some();
        // One submission at a time from preparation to submission (to
        // copy-back with `XTP_SYNC_SUBMIT`): what a step waits for is
        // decided against the submissions before it.
        let mut state = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let (submitted, scratch) = &mut *state;
        let started = std::time::Instant::now();
        let waited_before = waited_here();
        let recording = preparation::Recording::start(started, waited_before);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        // What has run is finished first, unless the completion thread is
        // already finishing submissions (then preparation proceeds in
        // parallel unless a list, cap, or hazard needs it settled).
        self.waiting(|| self.try_finish_reached());
        for list in runs {
            if list.running() {
                self.settle(list.last.load(Ordering::Acquire));
            }
        }
        // Submissions in flight at most (`frames::cap`).
        if self.timeline.len() >= frames::cap()
            && let Some((oldest, _)) = self.timeline.span()
        {
            self.settle(oldest);
        }
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let mut batch = Batch {
            scratch: std::mem::take(scratch),
            host: Some(self),
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        // A full sweep also rewrites inputs and WriteBufferImmediate words.
        // Their readers and deferred title writes must finish before the
        // sweep, and this submission must take its snapshots afterwards.
        if crate::shadow::refresh_due(batch.submission) {
            self.drain();
            let _copy = Phase::Copies.enter();
            crate::shadow::refresh_everything(batch.submission);
        }
        if batch.submission.is_multiple_of(32) {
            crate::readmap::save_copy_back_map();
        }
        // In-flight lists may still read the shader-visible slots we are
        // about to rewrite. The submission lock excludes new executions
        // while the mirror runs. The disabled path does not drain.
        let mut heaps_synced =
            is_title.then(|| crate::descriptor::begin_sync_heaps(|| self.drain_gpu()));
        for list in runs {
            list.submitting(|| {
                if let Some(sync) = heaps_synced.take() {
                    sync.finish();
                }
            });
            list.run_deferred(&mut batch);
            firsts.push(lists.len());
            // Copies of textures the title wrote after the list read them,
            // found by its steps (`texture::late_copies`): before its
            // prelude, from the states the lists before leave.
            if let Some(late) = crate::texture::late_copies(list) {
                lists.push(Some(late));
            }
            if let Some(prelude) = list.prelude() {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
        }
        batch.flush();
        // `XTP_MESH_STATS`: what the draws read, against title memory.
        #[cfg(feature = "diagnostics")]
        crate::meshstat::submitting(runs, batch.submission);
        // Copies of big title buffers in the card's memory
        // (`shadow::cards_around`): what their CPU side took goes up first,
        // and what the shaders wrote is found on the card after the lists,
        // in the same submission. Submitted in separate `ExecuteCommandLists`
        // batches so buffers implicitly promoted by title lists decay back to
        // `COMMON` before `cards.last` binds them as root UAVs.
        let mut cards = {
            let _copy = crate::shadow::cards().then(|| Phase::Copies.enter());
            crate::shadow::cards_around(batch.submission)
        };
        let gate = batch.gate;
        let (mut pending, touches) = Pending::of(runs, batch.submission);
        // Wait for the background descriptor heap sync before sending the
        // command lists to the GPU (counted in preparing if it was not
        // finished yet).
        if let Some(sync) = heaps_synced {
            sync.finish();
        }
        // Preparing, without the waits for earlier submissions (counted as
        // waiting).
        batch.scratch.textures.clear();
        batch.scratch.deferred_textures.clear();
        batch.scratch.title_write_ranges.clear();
        batch.scratch.groups.clear();
        batch.scratch.fill_destinations.clear();
        batch.scratch.gpu_writes.clear();
        batch.scratch.gpu_write_flushes.clear();
        batch.scratch.settles.clear();
        *scratch = batch.scratch;
        let waited_now = waited_here();
        let waited = std::time::Duration::from_micros(waited_now - waited_before);
        let now = std::time::Instant::now();
        let preparing = (now - started).saturating_sub(waited);
        recording.finish(now, waited_now, preparing, &batch.work);
        pending.preparing = preparing;
        pending.title = title;
        // Diagnostics: each list on its own, timed and waited for
        // (`XTP_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() && !firsts.is_empty() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        if let Some(first) = cards.first.take() {
            // SAFETY: closed list, not running; queued before the submission's lists.
            unsafe { self.queue.ExecuteCommandLists(&[Some(first)]) };
        }
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            // Before the GPU may start on it (`Host::executing`).
            self.executing.store(*submitted, Ordering::SeqCst);
            let started = std::time::Instant::now();
            let last_group = i + 1 == groups.len();
            // SAFETY: closed lists, not running (waited for above); our fence.
            let signalled = unsafe {
                if !group.is_empty() {
                    self.queue.ExecuteCommandLists(group);
                }
                if last_group && let Some(last) = cards.last.take() {
                    // The compare overwrites `Card::after`, which an earlier
                    // submission's copy-back may still read (`Batch::gpu_write`).
                    if gate != 0 && self.backed.GetCompletedValue() < gate {
                        #[cfg(test)]
                        GATED.fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::copystat::add(crate::copystat::C::CardGated, 1);
                        let _ = self.queue.Wait(&self.backed, gate);
                    }
                    self.queue.ExecuteCommandLists(&[Some(last)]);
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            if let Some(awake) = &self.awake {
                awake.note_submission();
            }
            if let Err(e) = signalled {
                // Nothing would finish it.
                let recorded: Vec<Recorded> = runs.iter().map(|l| l.recorded()).collect();
                fail(format_args!(
                    "a host submission of {} lists was not signalled ({e}){}",
                    runs.len(),
                    self.removal_data(runs, &recorded)
                ));
            }
            #[cfg(feature = "diagnostics")]
            if groups.len() > 1 {
                self.waiting(|| self.wait_gpu(*submitted));
                if started.elapsed() > std::time::Duration::from_millis(50) {
                    // SAFETY: a plain query.
                    let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                    let commands = runs[i]
                        .notes
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .len();
                    tracing::warn!(
                        ms = started.elapsed().as_millis(),
                        commands,
                        "slow host list"
                    );
                    for (ms, op) in runs[i].slowest(frequency, 6) {
                        tracing::warn!("slow list command, {ms:.1} ms: {op}");
                    }
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        if let Some(slot) = cards.slot {
            crate::shadow::cards_submitted(slot, *submitted);
        }
        for list in runs {
            list.last.store(*submitted, Ordering::Release);
            list.ours.store(!is_title, Ordering::Release);
            let id = list.take_upscale();
            if id != 0 {
                crate::streamline::submitted(id);
            }
        }
        // `XTP_PLANE_PROBE`: the probes of the lists' depth plane passes
        // are read once this submission has run.
        #[cfg(feature = "diagnostics")]
        runs.iter()
            .for_each(|list| list.twins_submitted(*submitted));
        pending.fence = *submitted;
        self.timeline.push(*submitted, touches, pending);
        crate::timestamps::submitted(&self.queue, runs, *submitted, is_title);
        // `XTP_SYNC_SUBMIT`, and timed lists: finished before returning,
        // still one submission at a time.
        #[cfg(feature = "diagnostics")]
        let sync = sync || groups.len() > 1;
        if sync {
            self.settle(*submitted);
        }
    }

    /// The host fence value of the last submission handed to the queue,
    /// stored before the GPU may start on it: once [`Host::completed`]
    /// reaches what this returned, the GPU has run every submission that
    /// could have read host memory (descriptors, the stride table) before
    /// the call, and later ones read it as it is after the call. 0: none.
    pub(crate) fn executing(&self) -> u64 {
        self.executing.load(Ordering::SeqCst)
    }

    /// The host queue: reserved textures' tile mappings
    /// (`resource::pool::Tiles`) are queued on it, in order with the
    /// submissions.
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// The host fence value the GPU has reached (all ones once the device
    /// is removed).
    pub(crate) fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Finishes, in order, the submissions the GPU has run (no waiting).
    fn finish_reached(&self) {
        // SAFETY: a plain query (all ones once the device is removed).
        let reached = unsafe { self.fence.GetCompletedValue() };
        let seen = std::time::Instant::now();
        self.timeline.finish(reached, |p| self.complete(p, seen));
        // Raw views of the stride tables that the fence has reached go
        // back to their pools now, however long their heap stays unused.
        crate::descriptor::host::fence_reached();
    }

    /// Finishes reached submissions if no other thread is currently
    /// finishing, so preparation does not stall behind copy-back.
    fn try_finish_reached(&self) {
        // SAFETY: a plain query (all ones once the device is removed).
        let reached = unsafe { self.fence.GetCompletedValue() };
        let seen = std::time::Instant::now();
        if self
            .timeline
            .try_finish(reached, |p| self.complete(p, seen))
        {
            crate::descriptor::host::fence_reached();
        }
    }

    /// Finishes every submission up to the one that signals `value`,
    /// waiting for the GPU to run them.
    #[track_caller]
    pub(crate) fn settle(&self, value: u64) {
        if self
            .timeline
            .span()
            .is_some_and(|(oldest, _)| oldest <= value)
        {
            self.waiting(|| {
                self.wait_gpu(value);
                self.finish_reached();
            });
        }
    }

    /// Whether a GPU write through a copy in the card's memory may leave
    /// the earlier submissions writing the same pieces in flight
    /// ([`Batch::gpu_write`]): [`card_gates_on`] and the completion thread
    /// runs (a wait for the GPU must not need its caller to copy back).
    ///
    /// With the read map (`crate::readmap`, on in game) a copy-back
    /// publishes the pieces of section views for the title's first touch,
    /// and its CPU side takes the card's bytes there, as the rule of
    /// `Shadow::card_put_back` would; it merges the other pieces as without
    /// it. The copy-backs and their publications still come in submission
    /// order, with the bytes they had when each submission waited for the
    /// one before. Until that was seen, the read map turned these waits on
    /// the GPU off, and a world session's GPU writes waited 70 to 77 ms a
    /// frame on the CPU.
    fn card_gates(&self) -> bool {
        card_gates_on() && self.finisher_up.load(Ordering::Acquire)
    }

    /// Finishes every submission made so far.
    #[track_caller]
    pub(crate) fn drain(&self) {
        if let Some((_, newest)) = self.timeline.span() {
            self.settle(newest);
        }
    }

    /// Waits for the GPU to finish every submission made so far without
    /// blocking on synchronous CPU copy-back.
    #[track_caller]
    fn drain_gpu(&self) {
        if let Some((_, newest)) = self.timeline.span() {
            self.waiting(|| self.wait_gpu(newest));
        }
    }

    /// Finishes the frame presented last, up to its present's copy: before
    /// a flip wait ends (a console flips a frame once the GPU is done with
    /// it), and before a present records its copy (the title is then never
    /// more than one frame ahead, even without flip waits). At once when
    /// that present finished every submission (frames in flight off).
    pub(crate) fn flip(&self) {
        let presented = self.presented.load(Ordering::Acquire);
        self.at_frame_end(|| self.settle(presented));
    }

    /// Once a present's copy is submitted (by `copy`): the frame it ends is
    /// the one the next flip and present wait for. Unless it may run on
    /// (`ahead`), every submission is finished now, as before frames in
    /// flight: the title may take a present for the GPU being done.
    fn presented(&self, copy: &HostList, ahead: bool) {
        self.presented
            .store(copy.last.load(Ordering::Acquire), Ordering::Release);
        if !ahead {
            self.at_frame_end(|| self.drain());
        }
    }

    /// Runs `f`, a wait at a frame end, adding what this thread waited in
    /// it to the frame-rate line's waiting at flips and presents.
    fn at_frame_end(&self, f: impl FnOnce()) {
        let before = waited_here();
        f();
        let waited = waited_here() - before;
        SUBMISSION_US[FRAME_END_US].fetch_add(waited, Ordering::Relaxed);
    }

    /// Identity of the host copy an earlier submission is writing in a CBV's range.
    pub(crate) fn fill_writer(&self, address: u64, len: u64) -> Option<usize> {
        self.timeline
            .fill_writer(address as usize, address.checked_add(len)? as usize)
    }

    /// Runs `signal` once every submission made so far has finished: at
    /// once if none is in flight.
    pub(crate) fn after(&self, signal: impl FnOnce() + Send + 'static) {
        self.timeline.after(signal);
    }

    /// Runs `f`, counting its time as the title's threads waiting for
    /// submissions (for the GPU, or for their finishing): not on the
    /// completion thread, and once however deep the calls go. Diagnostics
    /// builds also count it by where the wait was asked ([`Waits`]).
    #[track_caller]
    fn waiting<T>(&self, f: impl FnOnce() -> T) -> T {
        if FINISHER.get() {
            return f();
        }
        #[cfg(feature = "diagnostics")]
        let at = std::panic::Location::caller();
        let (depth, so_far) = WAITING.get();
        WAITING.set((depth + 1, so_far));
        let started = std::time::Instant::now();
        let out = f();
        let (depth, so_far) = WAITING.get();
        let us = if depth == 1 {
            started.elapsed().as_micros() as u64
        } else {
            0
        };
        WAITING.set((depth - 1, so_far + us));
        SUBMISSION_US[WAITED_US].fetch_add(us, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if us > 0 {
            WAITS.lock().unwrap_or_else(|e| e.into_inner()).add(at, us);
        }
        out
    }

    /// Blocks until the GPU has run what signals `value`; ends the run if
    /// the device is removed meanwhile. The wait goes in
    /// slices that ask about removal, which need not wake a fence's
    /// waiters, and a long one is logged (as xcl's fence waits do).
    fn wait_gpu(&self, value: u64) {
        /// Milliseconds between checks.
        const SLICE: u32 = 500;
        // SAFETY: plain calls on our fence and device and this thread's
        // event.
        unsafe {
            if self.fence.GetCompletedValue() >= value {
                return;
            }
            let started = std::time::Instant::now();
            let event = EVENT.with(|e| e.0);
            // Once: a wake for an earlier registration (left by a wait
            // that ended on removal) is told apart by the value.
            let registered = !event.is_invalid()
                && match self.fence.SetEventOnCompletion(value, event) {
                    Ok(()) => true,
                    Err(e) => {
                        tracing::warn!(error = %e, "host fence wait failed; polling");
                        false
                    }
                };
            let mut warned = 0;
            while self.fence.GetCompletedValue() < value {
                if registered {
                    WaitForSingleObject(event, SLICE);
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                if self.device.GetDeviceRemovedReason().is_err() {
                    self.removed(None);
                }
                // Every 5 s: Windows resets a GPU after about 2 s of one
                // submission, so this is work that never ends.
                let seconds = started.elapsed().as_secs();
                if seconds >= 5 * (warned + 1) {
                    warned = seconds / 5;
                    tracing::warn!(
                        value,
                        completed = self.fence.GetCompletedValue(),
                        seconds,
                        "still waiting for the host GPU"
                    );
                }
            }
        }
    }

    /// Ends the run on a removed device, with the device-removed data of
    /// every submission in flight (any of them may have faulted): the one
    /// being finished, if any, then the others. Once: a second thread that
    /// finds the device removed waits for the end.
    fn removed(&self, finishing: Option<&Pending>) -> ! {
        static REPORTING: Mutex<()> = Mutex::new(());
        let _once = REPORTING.lock().unwrap_or_else(|e| e.into_inner());
        let (mut runs, mut recorded): (Vec<&HostList>, Vec<Recorded>) = (Vec::new(), Vec::new());
        let mut add = |p: &Pending| {
            runs.extend(p.lists.iter().map(|l| l.get()));
            recorded.extend(p.recorded.iter().cloned());
        };
        finishing.into_iter().for_each(&mut add);
        let first = finishing.map_or(0, |p| p.lists.len());
        self.timeline.each_work(add);
        fail(format_args!(
            "host GPU device removed after a submission of {first} lists ({} lists in \
             flight){}{}",
            runs.len(),
            self.removal_data(&runs, &recorded),
            last_notes(&recorded)
        ));
    }

    /// The completion thread: finishes each submission as soon as the GPU
    /// has run it, so that title fences and bottom-of-pipe writes move on
    /// their own (the title waits for its events and reads its memory).
    ///
    /// A panic in it ends the run: the thread would be gone, and the title
    /// would wait for its fences for ever.
    fn finish_loop(&self) {
        crate::cores::keep_on_fast_cores("xtp-gpu-finisher");
        FINISHER.set(true);
        loop {
            let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let value = self.timeline.next();
                self.wait_gpu(value);
                self.finish_reached();
            }));
            if let Err(panic) = finished {
                let what = panic
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_owned())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                fail(format_args!(
                    "the host GPU's completion thread panicked ({what}): no submission would \
                     finish any more"
                ));
            }
        }
    }

    /// Once the GPU has run a submission (seen done at `seen`): what its
    /// GPU copies and shaders wrote goes back into title memory, then its
    /// bottom-of-pipe writes, which tell the title the GPU is done.
    fn complete(&self, p: Pending, seen: std::time::Instant) {
        #[cfg(test)]
        if submissions::PANIC_IN_COMPLETE.swap(false, Ordering::SeqCst) {
            panic!("a panic a test asked for");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            self.removed(Some(&p));
        }
        for size in p.recorded.iter().flat_map(|r| r.rt_sizes.iter()) {
            size.complete();
        }
        // About how long it ran: from its submission or the end of the one
        // before, whichever is later, until it was seen done.
        let ran = {
            let mut last = self.seen_done.lock().unwrap_or_else(|e| e.into_inner());
            let from = last.map_or(p.submitted, |l| l.max(p.submitted));
            *last = Some(last.map_or(seen, |l| l.max(seen)));
            seen.saturating_duration_since(from)
        };
        SUBMISSION_US[GPU_US].fetch_add(ran.as_micros() as u64, Ordering::Relaxed);
        // The host resets a device whose submission runs for about 2 s.
        if ran > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<&String> =
                p.recorded.iter().flat_map(|r| r.pipelines.iter()).collect();
            tracing::warn!(
                ms = ran.as_millis(),
                lists = p.lists.len(),
                ?pipelines,
                "slow host submission"
            );
        }
        // What the GPU wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done. GPU copies first: all of
        // each destination; shader-written ranges then add what differs
        // from their snapshot, each byte once per submission, however many
        // dispatches declared ranges over it (the world's passes declare the
        // same big ranges dozens of times).
        #[cfg(feature = "diagnostics")]
        for sample in p.recorded.iter().flat_map(|r| r.dispatch_samples.iter()) {
            sample.report();
        }
        #[cfg(feature = "diagnostics")]
        for sample in p.recorded.iter().flat_map(|r| r.rt_samples.iter()) {
            sample.report();
        }
        // `XTP_MESH_STATS`: what the draws read, as the GPU left it.
        #[cfg(feature = "diagnostics")]
        crate::meshstat::finished(p.submission, p.recorded.iter().map(|r| &r.meshes));
        let copying = std::time::Instant::now();
        let mut total_written = 0usize;
        for (shadow, address, len) in &p.copied {
            total_written += shadow.write_back(p.submission, *address, *len);
        }
        total_written += crate::shadow::copy_back_all(p.submission, &p.back);
        // Disjoint texture backs land independently: [`texback::land`] holds
        // the tickets' lock as a shared read for exactly these workers, so
        // the parallel pass needs no `XTP_WIDE`, only disjoint ranges.
        if p.texture_backs.len() > 1 && Self::disjoint_texture_backs(&p.texture_backs) {
            let tex_written = std::sync::atomic::AtomicUsize::new(0);
            crate::workers::each_wide(p.texture_backs.len(), &|i| {
                tex_written.fetch_add(crate::texback::land(&p.texture_backs[i]), Ordering::Relaxed);
            });
            total_written += tex_written.into_inner();
        } else {
            for back in &p.texture_backs {
                total_written += crate::texback::land(back);
            }
        }
        COPY_BACK[1].fetch_add(total_written as u64, Ordering::Relaxed);
        let back = copying.elapsed();
        COPY_BACK[0].fetch_add(back.as_micros() as u64, Ordering::Relaxed);
        // Copied back: card passes held for it on the GPU may run
        // (`Batch::gpu_write`). Submissions finish in order.
        if p.fence != 0 {
            // SAFETY: a plain signal of our fence from the CPU.
            let _ = unsafe { self.backed.Signal(p.fence) };
        }
        for &(at, what, bytes) in &p.writes {
            what.write(at as *mut u8, bytes);
        }
        self.log_messages();
        let took = Ran {
            gpu: ran,
            total: p.preparing + ran + back,
        };
        if let Some((lists, ran)) = p.title.and_then(|t| t.counted(p.lists.len(), took)) {
            TITLE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .add(lists, ran);
        }
    }

    /// Whether `backs` cover pairwise disjoint title memory ranges.
    fn disjoint_texture_backs(backs: &[std::sync::Arc<crate::texback::Back>]) -> bool {
        let mut ranges: Vec<(usize, usize)> = backs.iter().map(|b| b.range()).collect();
        ranges.sort_unstable();
        ranges.windows(2).all(|w| w[0].1 <= w[1].0)
    }

    /// With `XTP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList], recorded: &[Recorded]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        // DRED 1.2: the device state, each stopped list's last finished and
        // first unfinished commands with their markers, the faulting
        // allocations' ranges. Our markers' texts by list, for a runtime
        // that keeps none with its breadcrumbs (NVIDIA's did not).
        #[cfg(feature = "diagnostics")]
        let notes: Vec<Vec<String>> = recorded
            .iter()
            .map(|r| r.notes.iter().map(|(note, _)| note.clone()).collect())
            .collect();
        #[cfg(not(feature = "diagnostics"))]
        let notes: Vec<Vec<String>> = Vec::new();
        text.push_str(&crate::dred::report(&self.device, runs, &notes));
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1() {
                let va = fault.PageFaultVA;
                if va != 0 {
                    fault_va = Some(va);
                    text.push_str(&format!("; page fault at {va:#x}"));
                } else if dred_on() {
                    // xcl#1592: a real page fault (at 0x700000000) came back
                    // as VA 0 on NVIDIA.
                    text.push_str(
                        "; page fault VA 0: none, or one the driver did not place (not a null \
                         address)",
                    );
                }
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                if va != 0 {
                    text.push_str(&crate::shadow::near(va));
                    text.push_str(&crate::descriptor::host::near_heaps(va));
                }
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    let why = if dred_on() {
                        ""
                    } else {
                        ": device-removed data is off (XTP_D3D12_DRED=1, diagnostics builds)"
                    };
                    text.push_str(&format!("; no breadcrumbs ({e}){why}"));
                    return text;
                }
            };
            // The run a node is about: by its list, or by the name we gave
            // that (NVIDIA's DRED gave a list's name and no pointer to it,
            // xcl#1592).
            let run_of = |p: &D3D12_AUTO_BREADCRUMB_NODE| {
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let named = (!p.pCommandListDebugNameW.is_null())
                    .then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default());
                runs.iter().position(|r| {
                    Some(r.list.as_raw()) == ours
                        || named.as_deref() == Some(list_name(&r.list).as_str())
                })
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let index = run_of(p);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    let index = run_of(p);
                    text.push_str(&format!(
                        "; list {index:?} stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let run = index.and_then(|i| recorded.get(i));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = &r.notes;
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        text.push_str(&format!(", its pipelines {:?}", r.pipelines));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// The debug layer's message queue (`XTP_D3D12_DEBUG=1` in a
    /// diagnostics build), for tests to fail on its errors.
    #[cfg(test)]
    pub(crate) fn message_queue(&self) -> Option<&ID3D12InfoQueue> {
        self.messages.as_ref()
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host RTV, valid until recorded. A null resource needs a typed description.
    pub(crate) fn rtv(
        &self,
        resource: impl windows::core::Param<ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (
                    ticks as f64 * 1e3 / frequency.max(1) as f64,
                    notes[i].0.chars().take(300).collect(),
                )
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        // What the recording asked to run as it closes ([`HostList::at_close`]).
        let closing = std::mem::take(&mut self.deferred().closing);
        for work in closing {
            work(self);
        }
        // Depth textures whose twins the list wrote last get what was
        // written (`twins`).
        self.twins_to_depth();
        self.textures_back();
        crate::timestamps::close(self);
        #[cfg(feature = "diagnostics")]
        crate::passdump::closed(self);
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count =
                (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Waits for the list's last submission and finishes it (and those
    /// before it).
    #[track_caller]
    pub(crate) fn settle(&self) {
        let last = self.last.load(Ordering::Acquire);
        if last != 0
            && let Some(host) = made()
        {
            host.settle(last);
        }
    }

    /// Whether the list's last submission, with the memory the list
    /// records into now, has not finished yet.
    pub(crate) fn running(&self) -> bool {
        let last = self.last.load(Ordering::Acquire);
        last > self.fresh_after.load(Ordering::Acquire)
            && made().is_some_and(|h| h.timeline.span().is_some_and(|(oldest, _)| oldest <= last))
    }

    /// Notes that a draw, dispatch, or indirect command ran on this list
    /// whose UAV writes have not yet been flushed by a global barrier.
    /// Marks every host buffer as potentially dirty for copy paths.
    pub(crate) fn mark_uav_dirty(&self) {
        self.uav_dirty.store(true, Ordering::Release);
        *self
            .uav_copy_state
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = UavCopyState::default();
    }

    /// Notes that a draw or dispatch bound through `begin_shader_outputs` /
    /// `end_shader_outputs` ran on this list. Marks `uav_dirty` for global
    /// flushes, and marks only the buffers that bind wrote via UAV (or all
    /// buffers if it had runtime-indexed UAV writes) as needing a scoped
    /// barrier before a copy reads them: unless `XTP_COPY_UAV_BUFFERS=0`,
    /// where every buffer may have its writes pending, as
    /// [`Self::mark_uav_dirty`].
    pub(crate) fn mark_uav_dirty_for_bind(&self) {
        self.uav_dirty.store(true, Ordering::Release);
        let (unknown, buffers) = {
            let mut deferred = self.deferred();
            let writes = &mut deferred.buffer_writes;
            (
                std::mem::take(&mut writes.last_uav_unknown),
                std::mem::take(&mut writes.last_uav_buffers),
            )
        };
        let mut state = self
            .uav_copy_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !copy_uav_buffers() || unknown {
            *state = UavCopyState::default();
        } else if !buffers.is_empty() {
            match &mut *state {
                UavCopyState::AllExcept(barriered) => {
                    for buf in buffers {
                        barriered.remove(&buf);
                    }
                }
                UavCopyState::Only(dirty) => {
                    dirty.extend(buffers);
                }
            }
        }
    }

    /// Clears and returns whether an un-barriered UAV write may be pending
    /// on this list (also true right after creation or reset for cross-list
    /// ordering within multi-list submissions).
    pub(crate) fn take_uav_dirty(&self) -> bool {
        *self
            .uav_copy_state
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = UavCopyState::Only(Default::default());
        self.uav_dirty.swap(false, Ordering::AcqRel)
    }

    /// Whether an un-barriered UAV write may be pending on this list,
    /// without clearing it: a barrier scoped to one resource orders that
    /// resource's writes alone, so the others' stay pending for the next
    /// global flush ([`Self::take_uav_dirty`]).
    pub(crate) fn uav_dirty(&self) -> bool {
        self.uav_dirty.load(Ordering::Acquire)
    }

    /// Returns whether a copy reading `buffer` needs a UAV barrier scoped to
    /// `buffer`, and marks `buffer` ordered if so.
    pub(crate) fn take_copy_uav_barrier(&self, buffer: &ID3D12Resource) -> bool {
        if !self.uav_dirty() {
            return false;
        }
        let id = buffer.as_raw() as usize;
        let mut state = self
            .uav_copy_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match &mut *state {
            UavCopyState::AllExcept(barriered) => barriered.insert(id),
            UavCopyState::Only(dirty) => dirty.remove(&id),
        }
    }

    /// Counts a UAV barrier a copy path of this list recorded: `emitted`
    /// (scoped to the buffer it orders), or a global one skipped because
    /// nothing was pending (or a scoped one the same buffer had already
    /// taken). This list's own counts, and the frame line's mirror of every
    /// list's ([`barriers`]).
    pub(crate) fn barrier_recorded(&self, emitted: bool) {
        let [emitted_count, skipped] = &self.barriers;
        let own = if emitted { emitted_count } else { skipped };
        own.fetch_add(1, Ordering::Relaxed);
        if emitted {
            barriers::emitted();
        } else {
            barriers::skipped();
        }
    }

    /// The UAV barriers this list's copy paths emitted and skipped since
    /// the last call (or the list was made).
    #[cfg(test)]
    pub(crate) fn take_barriers(&self) -> [u64; 2] {
        self.barriers
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed))
    }

    /// Opens the list for recording again. D3D12 lets a list be reset as
    /// soon as it is submitted (titles record the next frame into it while
    /// the GPU runs this one): what its running submission uses (allocator,
    /// prelude, upload and scratch memory, the objects, textures and
    /// dynamic descriptors it keeps, its budget word) then goes to the
    /// timeline, freed or reused once that submission has finished, and
    /// the list records into fresh ones.
    ///
    /// A list of ours (last run by [`Host::execute`]) waits for its
    /// submission instead. The title waits for its fences before it
    /// rewrites what its running lists read; our code rewrites its own as
    /// soon as it records again (the plane compositor's shader-visible
    /// views, `dxgi::planes`), which a present finishing every submission
    /// used to make safe, and one frame in flight does not.
    pub(crate) fn reset(&self) {
        if self.ours.load(Ordering::Acquire) && self.running() {
            self.settle();
        }
        note_scratch_use(&self.scratch.lock().unwrap_or_else(|e| e.into_inner()));
        let running = if self.running() { made() } else { None };
        let allocator = {
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(host) = running {
                let (Some(fresh), Some(prelude)) = (host.fresh_allocator(), host.fresh_prelude())
                else {
                    fail(format_args!(
                        "no fresh host command allocator for a running list"
                    ));
                };
                // In the order `prelude` and `scratch` take them.
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                let mut old_prelude = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                let mut budget = self.budget.lock().unwrap_or_else(|e| e.into_inner());
                let retired = Retired {
                    allocator: std::mem::replace(&mut *allocator, fresh),
                    prelude: std::mem::replace(&mut *old_prelude, prelude),
                    deferred: std::mem::take(&mut *self.deferred()),
                    scratch: std::mem::take(&mut *scratch),
                    states: std::mem::take(&mut *states),
                    budget: budget.take(),
                };
                host.after(move || retired.retire());
                // Still named by that submission: dropping waits for it.
                self.fresh_after
                    .store(self.last.load(Ordering::Acquire), Ordering::Release);
            } else {
                *self.deferred() = Deferred::default();
                self.states
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                (scratch.current, scratch.used) = (0, 0);
                // SAFETY: nothing running uses the allocator.
                if let Err(e) = unsafe { allocator.Reset() } {
                    fail(format_args!("a host command allocator did not reset ({e})"));
                }
            }
            allocator.clone()
        };
        self.decode_uses
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.decode_pipeline.store(false, Ordering::Relaxed);
        *self.clamps.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.buffer_states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        // New ones: a submission in flight keeps its own (`Recorded`).
        *self.pipelines.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        self.writer.store(0, Ordering::Relaxed);
        self.upscale_id.store(0, Ordering::Relaxed);
        self.uav_dirty.store(true, Ordering::Relaxed);
        *self
            .uav_copy_state
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = UavCopyState::default();
        for count in &self.barriers {
            count.store(0, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        {
            *self.notes.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        }
        // SAFETY: a closed list (D3D12 allows resetting one that still
        // runs) and an allocator nothing running uses.
        if let Err(e) = unsafe { self.list.Reset(&allocator, None) } {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        crate::timestamps::open(self);
    }

    /// Records an implicit read promotion of `buffer` (such as
    /// `VERTEX_AND_CONSTANT_BUFFER`, `INDEX_BUFFER`, or `SHADER_RESOURCE`) on
    /// this open list so later explicit transition barriers name the true
    /// `Before` state instead of assuming `COMMON`.
    pub(crate) fn note_buffer_read(&self, buffer: &ID3D12Resource, read_bits: u32) {
        let write_mask =
            (D3D12_RESOURCE_STATE_COPY_DEST.0 | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0) as u32;
        let key = buffer.as_raw() as usize;
        let mut states = self.buffer_states.lock().unwrap_or_else(|e| e.into_inner());
        let state = states.entry(key).or_insert(0);
        if (*state & write_mask) == 0 {
            *state |= read_bits;
        }
    }

    /// Returns a transition barrier moving `buffer` from its tracked state on
    /// this list (`0` = `COMMON`) to `wanted`, or `None` if already in
    /// `wanted`. Updates the tracked state to `wanted` (`0` when returning to
    /// `COMMON`).
    pub(crate) fn buffer_to(
        &self,
        buffer: &ID3D12Resource,
        wanted: D3D12_RESOURCE_STATES,
    ) -> Option<D3D12_RESOURCE_BARRIER> {
        let key = buffer.as_raw() as usize;
        let mut states = self.buffer_states.lock().unwrap_or_else(|e| e.into_inner());
        let before = states.get(&key).copied().unwrap_or(0);
        let after = wanted.0 as u32;
        if before == after {
            return None;
        }
        if after == 0 {
            states.remove(&key);
        } else {
            states.insert(key, after);
        }
        Some(transition(
            buffer,
            D3D12_RESOURCE_STATES(before as i32),
            wanted,
        ))
    }

    /// Clears tracked buffer state for `buffer` after an external transition
    /// back to `COMMON` (e.g. after `ClearUnorderedAccessView`).
    pub(crate) fn note_buffer_common(&self, buffer: &ID3D12Resource) {
        self.buffer_states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(buffer.as_raw() as usize));
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let texture = crate::resource::host_resource(resource)?;
        let copy = crate::resource::host_copy(resource)?;
        let wanted = legal_state(texture, wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with.
    fn prelude(&self) -> Option<ID3D12CommandList> {
        // Depth textures with a colour twin: the side the list uses as it
        // finds it is first copied from the other if an earlier list left
        // it behind (`twins`); the copies' textures go through the copy
        // states.
        let syncs = self.twin_syncs();
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let (to_copy, mut barriers, copying) = twins::sync_states(&syncs, &states);
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first).then(|| {
                transition(
                    &copy.texture,
                    D3D12_RESOURCE_STATES(real as i32),
                    D3D12_RESOURCE_STATES(*first as i32),
                )
            })
        }));
        if barriers.is_empty() && syncs.is_empty() {
            return None;
        }
        let prelude = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
        let (allocator, list) = &*prelude;
        // SAFETY: the prelude is not executing (`run` waits for the list's
        // last submission first, unless a reset gave it a fresh one); the
        // textures are live.
        let recorded = unsafe {
            allocator.Reset().and_then(|()| {
                list.Reset(allocator, None)?;
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    twins::record_twin_copy(list, &depth.texture, twin, *colour);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        let what = crate::passdump::op(self, what);
        if dred_on() {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps()
                && at < STAMPS - 1
            {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list
                    .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            let mut notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
            std::sync::Arc::make_mut(&mut notes).push((what, range));
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if crate::readmap::enabled() {
            let digest = blake3::hash(name.as_bytes());
            self.writer.store(
                u64::from_le_bytes(digest.as_bytes()[..8].try_into().unwrap()),
                Ordering::Relaxed,
            );
        }
        if !pipelines.contains(name) {
            std::sync::Arc::make_mut(&mut pipelines).insert(name.to_owned());
        }
    }

    /// What a submission of the list keeps of its recording.
    fn recorded(&self) -> Recorded {
        #[cfg(feature = "diagnostics")]
        let (dispatch_samples, meshes) = {
            let deferred = self.deferred();
            (deferred.dispatch_samples.clone(), deferred.meshes.clone())
        };
        #[cfg(feature = "diagnostics")]
        let rt_samples = self.deferred().rt_samples.clone();
        let rt_sizes = self.deferred().rt_sizes.clone();
        Recorded {
            rt_sizes,
            #[cfg(feature = "diagnostics")]
            rt_samples,
            #[cfg(feature = "diagnostics")]
            dispatch_samples,
            pipelines: self
                .pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            #[cfg(feature = "diagnostics")]
            notes: self.notes.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            #[cfg(feature = "diagnostics")]
            meshes,
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn rt_sample(&self, sample: crate::rt::probe::Sample) {
        std::sync::Arc::make_mut(&mut self.deferred().rt_samples).push(sample);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn dispatch_sample(&self, sample: crate::indirect::Sample) {
        std::sync::Arc::make_mut(&mut self.deferred().dispatch_samples).push(sample);
    }

    /// Notes what a draw or dispatch of the list read and wrote
    /// (`crate::meshstat`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn mesh_probe(&self, probe: crate::meshstat::Probe) {
        std::sync::Arc::make_mut(&mut self.deferred().meshes).push(probe);
    }

    /// What the list's draws read and its dispatches wrote so far.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn mesh_probes(&self) -> std::sync::Arc<Vec<crate::meshstat::Probe>> {
        self.deferred().meshes.clone()
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        deferred.buffer_writes.record(0, dst as usize, len);
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
        deferred.refresh_epoch += 1;
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.defer_fill_at(dst as usize, 0, src as usize, len);
    }

    /// `base` est le début du tampon mappé. Deux tampons distincts peuvent
    /// se suivre en mémoire sans constituer une seule destination valide.
    pub(crate) fn defer_fill_at(&self, base: usize, offset: usize, src: usize, len: usize) {
        let dst = base + offset;
        let mut deferred = self.deferred();
        if deferred.last_fill_base == base
            && let Some(Step::Fill(prev_dst, prev_src, bytes)) = deferred.copies.last_mut()
            && prev_dst.abs_diff(dst) == prev_src.abs_diff(src)
            && (*prev_dst <= dst) == (*prev_src <= src)
            && let Some((first, size)) = joined_range(*prev_dst, *bytes, dst, len)
        {
            let source = (*prev_src).min(src);
            if first.saturating_add(size) <= source || source.saturating_add(size) <= first {
                (*prev_dst, *prev_src, *bytes) = (first, source, size);
                deferred.merged_fills += 1;
                return;
            }
        }
        deferred.last_fill_base = base;
        deferred.copies.push(Step::Fill(dst, src, len));
    }

    /// Counts the title copies after which [`HostList::defer_refresh`]
    /// refreshes a range again: a caller that refreshed what it reads at
    /// one count has nothing to refresh again while it holds.
    pub(crate) fn refresh_epoch(&self) -> u64 {
        self.deferred().refresh_epoch
    }

    /// Runs `work` as the list closes (before its commands end), in the
    /// order given; dropped with the recording if it never closes.
    pub(crate) fn at_close(&self, work: impl FnOnce(&HostList) + Send + 'static) {
        self.deferred().closing.push(Box::new(work));
    }

    /// Runs `work` at each submission of the list until it is reset, before
    /// its steps; what `work` defers runs after them, and at the
    /// submissions after this one too.
    pub(crate) fn at_submit(&self, work: impl Fn(&HostList) + Send + Sync + 'static) {
        self.deferred().submitting.push(std::sync::Arc::new(work));
    }

    /// Runs what the recording asked to run at each submission
    /// ([`HostList::at_submit`]), the list's lock let go meanwhile.
    fn submitting(&self, before: impl FnOnce()) {
        let work = self.deferred().submitting.clone();
        // Picked-view sweeps and their deferred refreshes need the listing
        // published by the mirror. The list's lock is free before waiting.
        if !work.is_empty() {
            before();
        }
        for work in work {
            work(self);
        }
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            if let Some(Step::Refresh(previous, from, bytes)) = deferred.copies.last_mut()
                && std::sync::Arc::ptr_eq(previous, shadow)
                && address <= *from + *bytes
                && *from <= address + len
            {
                let end = (*from + *bytes).max(address + len);
                *from = (*from).min(address);
                *bytes = end - *from;
                return;
            }
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        shadow.note_gpu_written();
        let mut deferred = self.deferred();
        let writes = &mut deferred.buffer_writes;
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        if writes.binding {
            writes.shader_outputs.push((copy, address, len));
            writes
                .last_uav_buffers
                .push(shadow.buffer.as_raw() as usize);
        } else {
            writes.record(copy, address, len);
        }
        deferred.indirect_writers.record(&shadow.buffer, true);
        let writer = self.writer.load(Ordering::Relaxed);
        if let Some(Step::GpuWrite(previous, from, bytes, previous_writer)) =
            deferred.copies.last_mut()
            && *previous_writer == writer
            && std::sync::Arc::ptr_eq(previous, shadow)
            && let Some((first, size)) = joined_range(*from, *bytes, address, len)
        {
            (*from, *bytes) = (first, size);
            return;
        }
        deferred
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len, writer));
    }

    /// A buffer copy the list records on the GPU writes `[address, address
    /// + len)` of a buffer's host copy: written into title memory, all of
    /// it, once the list has run (see [`crate::shadow::copy`]).
    pub(crate) fn defer_gpu_copy(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        shadow.note_gpu_written();
        let mut deferred = self.deferred();
        deferred
            .buffer_writes
            .record(std::sync::Arc::as_ptr(shadow) as usize, address, len);
        deferred.indirect_writers.record(&shadow.buffer, false);
        deferred
            .copies
            .push(Step::GpuCopy(shadow.clone(), address, len));
    }

    /// Counts a memory write of `bytes` the list records on the GPU, once
    /// per submission (see [`crate::shadow::write`]).
    pub(crate) fn count_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        bytes: usize,
    ) {
        shadow.note_gpu_written();
        let mut deferred = self.deferred();
        deferred
            .buffer_writes
            .record(std::sync::Arc::as_ptr(shadow) as usize, address, bytes);
        deferred.indirect_writers.record(&shadow.buffer, false);
        deferred
            .copies
            .push(Step::GpuWord(shadow.clone(), address, bytes));
    }

    pub(crate) fn unknown_buffer_write(&self) {
        let mut deferred = self.deferred();
        deferred.indirect_writers.unknown();
        deferred.buffer_writes.indexed_output = true;
    }

    /// Shader UAVs are declared while binding, but they write after all the
    /// input copies of that command, even when both views alias.
    pub(crate) fn begin_shader_outputs(&self) {
        let mut deferred = self.deferred();
        let writes = &mut deferred.buffer_writes;
        writes.binding = true;
        writes.last_uav_buffers.clear();
        writes.last_uav_unknown = false;
    }

    pub(crate) fn end_shader_outputs(&self, bound: bool) {
        let mut deferred = self.deferred();
        let writes = &mut deferred.buffer_writes;
        writes.binding = false;
        while let Some((copy, address, len)) = writes.shader_outputs.pop() {
            if bound {
                writes.record(copy, address, len);
            }
        }
        let indexed = std::mem::take(&mut writes.indexed_output);
        if indexed && bound {
            // A shader indexing writable descriptors at run time can select
            // a descriptor installed after recording.
            writes.serial += 1;
            writes.unknown = writes.serial;
            writes.last_uav_unknown = true;
        }
        if !bound {
            writes.last_uav_buffers.clear();
            writes.last_uav_unknown = false;
        }
    }

    /// A GPU copy of this list reads `[address, address + len)` of
    /// `shadow`'s buffer: until it has run, a refresh that changes those
    /// bytes waits for it (`Timeline::refresh_conflict_above`), and every
    /// refresh asks the entries in flight. Not for a copy in the card's
    /// memory: a refresh writes its CPU side only, and the card side takes
    /// the bytes in a later submission's lists, after this one's in queue
    /// order. Copies of GPU-written buffers are mostly on the card, and
    /// their CBVs are copied on the GPU (`draw::learned_cbvs`).
    pub(crate) fn cbv_read(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
    ) {
        if shadow.carded() {
            return;
        }
        self.deferred().cbv_reads.insert((
            std::sync::Arc::as_ptr(shadow) as usize,
            address as usize,
            (address + len) as usize,
        ));
    }

    /// Latest submission-time title write and GPU write to this input.
    pub(crate) fn input_writes(&self, copy: Option<usize>, address: u64, len: u64) -> (u64, u64) {
        let deferred = self.deferred();
        let writes = &deferred.buffer_writes;
        let end = address.saturating_add(len) as usize;
        let from = address as usize;
        (
            writes.latest(0, from, end),
            copy.map_or(0, |c| writes.latest(c, from, end).max(writes.unknown)),
        )
    }

    pub(crate) fn indirect_writes(
        &self,
        args: &ID3D12Resource,
        count: Option<&ID3D12Resource>,
    ) -> crate::indirect::Writes {
        self.deferred().indirect_writers.before(args, count)
    }

    /// Notes a title texture written through unordered access; if its kind is
    /// configured for readback ([`crate::texback`]), the list copies it when
    /// closing.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        deferred
            .back_wanted
            .retain(crate::texback::Target::is_valid);
        if !deferred
            .back_wanted
            .iter()
            .any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Copies wanted shader-written textures into readback buffers before the
    /// list closes ([`crate::texback::record`]).
    fn textures_back(&self) {
        if !crate::texback::tracking() {
            return;
        }
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            let copy = target.copy.clone();
            if let Some(back) = crate::texback::record(&self.list, target, || {
                self.move_to(&copy, COPY_SOURCE);
            }) {
                self.deferred()
                    .texture_backs
                    .push(std::sync::Arc::new(back));
            }
        }
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A memory value the list waits for (`queue::wait32`,
    /// `queue::wait64`), noted with where it was recorded: after work, and
    /// after how many of the list's own bottom-of-pipe writes.
    pub(crate) fn defer_value_wait(&self, mut wait: crate::queue::ValueWait) {
        let pipelines = !self
            .pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        let states = !self
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty();
        let mut deferred = self.deferred();
        wait.writes_before = deferred.writes.len() as u32;
        wait.work_before =
            pipelines || states || !deferred.copies.is_empty() || wait.writes_before > 0;
        deferred.value_waits.push(wait);
    }

    /// The memory values the list waits for, in recorded order.
    pub(crate) fn value_waits(&self) -> Vec<crate::queue::ValueWait> {
        self.deferred().value_waits.clone()
    }

    /// The values the list's bottom-of-pipe writes store once it has run
    /// (timestamps left out): address, value, bytes.
    pub(crate) fn value_writes(&self) -> Vec<(u64, u64, u8)> {
        let deferred = self.deferred();
        let values = deferred
            .writes
            .iter()
            .filter_map(|&(at, what, bytes)| match what {
                crate::queue::Written::Value(v) => Some((at as u64, v, bytes as u8)),
                _ => None,
            });
        values.collect()
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    #[track_caller]
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().uploads.push(buffer.clone());
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (gpu, base, offset) = self.scratch_region(len)?;
        Some((gpu, (base + offset) as *mut u8))
    }

    /// Réserve la destination et enregistre son remplissage à la soumission.
    pub(crate) fn scratch_fill(&self, src: u64, len: u64) -> Option<u64> {
        let (gpu, base, offset) = self.scratch_region(len)?;
        self.defer_fill_at(base, offset, src as usize, len as usize);
        Some(gpu)
    }

    /// Adresse GPU de la réservation, base CPU du tampon et décalage dans celui-ci.
    fn scratch_region(&self, len: u64) -> Option<(u64, usize, usize)> {
        let host = host()?;
        let len = len.max(1).next_multiple_of(256);
        let chunk = scratch_chunk();
        if len > chunk {
            SCRATCH_OWN[0].fetch_add(1, Ordering::Relaxed);
            SCRATCH_OWN[1].fetch_add(len, Ordering::Relaxed);
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().uploads.push(buffer);
            return Some((gpu, data as usize, 0));
        }
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if s.used + len > chunk && s.current < s.chunks.len() {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let spare = pool(&SPARE_SCRATCH).pop();
            let chunk = match spare {
                Some(chunk) => chunk,
                None => {
                    // Made without the lock held (it may wait for a heap);
                    // a list records on one thread at a time.
                    drop(s);
                    let (buffer, data) = host.upload_buffer(chunk)?;
                    name(&buffer, || "list scratch".into());
                    // SAFETY: a live buffer.
                    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                    s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                    (buffer, data as usize, gpu)
                }
            };
            s.chunks.push(chunk);
            s.current = s.chunks.len() - 1;
            s.used = 0;
        }
        let (_, data, gpu) = s.chunks[s.current];
        let at = s.used;
        s.used += len;
        Some((gpu + at, data, at as usize))
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<ID3D12Resource> {
        let made = self
            .budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let (buffer, data) = match made {
            Some(made) => made,
            None => {
                // Made without the lock held (it may wait for a heap).
                let (b, d) = host()?.shared_buffer(256)?;
                let mut budget = self.budget.lock().unwrap_or_else(|e| e.into_inner());
                budget.get_or_insert((b, d as usize)).clone()
            }
        };
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped word, written before it runs.
            deferred.copies.push(Step::Host(
                Box::new(move || unsafe { (at as *mut u32).write_volatile(0) }),
                (0, 0),
            ));
        }
        Some(buffer)
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    pub(crate) fn mark_upscale(&self, id: u64) {
        self.upscale_id.store(id, Ordering::Release);
    }

    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale_id.swap(0, Ordering::AcqRel)
    }

    pub(crate) fn rt_recording(&self) -> std::sync::Arc<()> {
        self.deferred()
            .rt_recording
            .get_or_insert_with(Default::default)
            .clone()
    }

    pub(crate) fn rt_compacted_size(&self) -> Option<(u64, crate::rt::compaction::CompactedSize)> {
        let mut deferred = self.deferred();
        let (address, slot) = deferred.rt_size_page.reserve()?;
        std::sync::Arc::make_mut(&mut deferred.rt_sizes).push(slot.clone());
        Some((address, slot))
    }

    pub(crate) fn keep_rt_result(&self, result: &std::sync::Arc<crate::rt::ResultBuffer>) {
        self.deferred().rt_results.push(result.clone());
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Keeps dynamic descriptor slots `[first, first + n)` of the title
    /// heap at `heap` leased until the list is reset, or, if it is reset
    /// while it runs, until that submission has finished.
    pub(crate) fn keep_dynamic(&self, heap: usize, first: u32, n: u32) {
        self.deferred().dynamic.push(DynamicLease(heap, first, n));
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again): the
    /// range `writes` (address, bytes); it reads `reads`.
    pub(crate) fn defer(
        &self,
        writes: (usize, usize),
        reads: (usize, usize),
        work: impl Fn() + Send + 'static,
    ) {
        let mut deferred = self.deferred();
        deferred.buffer_writes.record(0, writes.0, writes.1);
        deferred
            .copies
            .push(Step::Run(Box::new(work), writes, reads));
        deferred.refreshed.clear();
        deferred.refresh_epoch += 1;
    }

    /// As [`HostList::defer`], for work that writes only host memory (and
    /// reads the title's `reads`).
    pub(crate) fn defer_host(&self, reads: (usize, usize), work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::Host(Box::new(work), reads));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset (tests).
    #[cfg(test)]
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred()
            .copies
            .push(Step::Texture(staging, None, 0, false));
    }

    /// Like [`HostList::defer_texture`], running `after` in recorded order once
    /// the staging buffer has been refreshed.
    pub(crate) fn defer_texture_with(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        after: impl Fn() + Send + 'static,
    ) {
        self.defer_texture_deferrable(staging, 0, false, after);
    }

    /// Like [`HostList::defer_texture_with`], marking a predicated speculative
    /// bindless upload as `deferrable` past `XTP_TEXTURE_FRAME_MS`.
    pub(crate) fn defer_texture_deferrable(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        resource: usize,
        deferrable: bool,
        after: impl Fn() + Send + 'static,
    ) {
        self.deferred().copies.push(Step::Texture(
            staging,
            Some(Box::new(after)),
            resource,
            deferrable,
        ));
    }

    /// Refreshes a list-owned movie plane after settling its title memory range.
    pub(crate) fn defer_plane(&self, read: (usize, usize), fill: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::Plane(read, Box::new(fill)));
    }

    /// At each submission of the list, in order with its copies: what the
    /// buffer views of a view heap's slots that its shaders pick read is
    /// brought up to date, and what they write declared written
    /// (`crate::descriptor::host::PickedUse::defer`, once per refresh
    /// epoch).
    pub(crate) fn defer_picked(&self, step: std::sync::Arc<crate::descriptor::host::PickedStep>) {
        self.deferred().copies.push(Step::Picked(step));
    }

    /// The pipeline the list bound last, as its GPU writes name it
    /// (`crate::readmap`; 0 without it).
    pub(crate) fn writer(&self) -> u64 {
        self.writer.load(Ordering::Relaxed)
    }

    /// The steps the list runs at each submission (tests).
    #[cfg(test)]
    pub(crate) fn steps(&self) -> usize {
        self.deferred().copies.len()
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    fn run_deferred(&self, batch: &mut Batch<'_>) {
        self.run_deferred_with(batch, prepared_wide());
    }

    fn run_deferred_with(&self, batch: &mut Batch<'_>, wide: bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        use preparation::Kind;
        let _steps = Phase::Steps.enter();
        let deferred = self.deferred();
        batch.work.merged_fills += deferred.merged_fills;
        let mut texture_decisions: Vec<&dyn Fn()> = Vec::new();
        for step in &deferred.copies {
            if wide {
                // Deferred callbacks can observe upload memory or change
                // which texture should be refreshed. Keep runs within their
                // original position in this list, before its late copies, while
                // keeping texture refreshes batched across read-only steps.
                // A refresh only queues a shadow range. It cannot observe
                // the list's upload bytes or change the source of a fill.
                if !matches!(
                    step,
                    Step::Fill(..) | Step::Refresh(..) | Step::GpuWrite(..) | Step::Picked(..)
                ) {
                    batch.fill_with(true);
                }
                if !matches!(
                    step,
                    Step::Texture(..) | Step::Fill(..) | Step::Refresh(..) | Step::Picked(..)
                ) {
                    batch.refresh_textures_with(&mut texture_decisions);
                }
            }
            if !matches!(
                step,
                Step::GpuWrite(..) | Step::Fill(..) | Step::Refresh(..)
            ) {
                batch.flush_gpu_writes();
            }
            let kind = match step {
                &Step::Copy(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    batch.settle(src, len, false);
                    batch.settle(dst, len, true);
                    batch.title_written_at(dst, len);
                    let _copy = Phase::Copies.enter();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    moved(Moved::CpuCopy, len);
                    batch.work.copy_bytes += len as u64;
                    Kind::Copy
                }
                &Step::Fill(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    if wide {
                        if let Some(value) = batch.read_conflict(src, len)
                            && value > batch.settled
                        {
                            batch.fill_with(true);
                            batch.settle_up_to(Some(value));
                        }
                        batch.scratch.fills.push((dst, src, len));
                    } else {
                        batch.settle(src, len, false);
                        let _fill = Phase::Fills.enter();
                        // SAFETY: the list keeps the upload destination mapped
                        // and disjoint from title memory through submission.
                        unsafe { crate::shadow::fill_upload(dst as *mut u8, src, len) };
                        batch.work.fill_bytes += len as u64;
                    }
                    Kind::Fill
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // Coalesce overlapping refreshes before settling in-flight
                    // GPU work and flushing.
                    batch.add(shadow, *address, *len);
                    Kind::Refresh
                }
                Step::Run(work, _, _) | Step::Host(work, _) => {
                    let kind = match *step {
                        Step::Run(_, (to, written), (from, read)) => {
                            batch.settle(from, read, false);
                            batch.settle(to, written, true);
                            batch.title_written_at(to, written);
                            Kind::Run
                        }
                        Step::Host(_, (from, read)) => {
                            batch.settle(from, read, false);
                            Kind::Host
                        }
                        _ => unreachable!(),
                    };
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    work();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    kind
                }
                Step::GpuWrite(shadow, address, len, writer) => {
                    batch.add_gpu_write(shadow, *address, *len, *writer);
                    Kind::GpuWrite
                }
                // The copy reads host copies on the GPU, written back after.
                // Into a range an earlier submission's shaders write through
                // the same copy, it waits for that one: what the shaders
                // wrote is told from the copy's bytes, which it would change.
                Step::GpuCopy(shadow, address, len) => {
                    if shadow.carded() || crate::readmap::enabled() {
                        batch.settle(*address, *len, false);
                    } else {
                        batch.settle_shaders(shadow, *address, *len);
                    }
                    batch.settle_card_piece(shadow, *address, *len);
                    // Le bridage ou le titre peut avoir lu la destination avant la
                    // copie. Installer ses données initiales avant de la marquer occupée.
                    batch.flush_before_copy(shadow, *address, *len);
                    shadow.copying(batch.submission, *address, *len);
                    moved(Moved::GpuCopy, *len);
                    Kind::GpuCopy
                }
                Step::GpuWord(shadow, address, bytes) => {
                    if crate::readmap::enabled() || shadow.carded() {
                        batch.settle(*address, *bytes, false);
                        shadow.invalidate_mirror(*address, *bytes);
                    }
                    moved(Moved::ListWrite, *bytes);
                    Kind::GpuWord
                }
                Step::Texture(staging, decide, resource, deferrable) => {
                    let key = std::sync::Arc::as_ptr(staging) as usize;
                    let due = if batch.texture_due(staging) {
                        true
                    } else if !deferrable {
                        // A required draw needs a texture that was earlier
                        // queued or skipped as deferrable: promote it so the
                        // draw always sees correct texels on this frame.
                        if let Some(entry) = batch
                            .scratch
                            .texture_runs
                            .iter_mut()
                            .find(|(s, _, _)| std::sync::Arc::as_ptr(s) as usize == key)
                        {
                            entry.2 = false;
                            false
                        } else {
                            batch.scratch.deferred_textures.remove(&key)
                        }
                    } else {
                        false
                    };
                    if due {
                        let (from, to) = staging.range();
                        if wide
                            && batch
                                .read_conflict(from, to - from)
                                .is_none_or(|v| v <= batch.settled)
                            && !batch.has_staging_conflict(staging)
                        {
                            batch.scratch.texture_runs.push((
                                staging.clone(),
                                *resource,
                                *deferrable,
                            ));
                            if let Some(decide) = decide {
                                texture_decisions.push(decide.as_ref());
                            }
                        } else {
                            batch.refresh_textures_with(&mut texture_decisions);
                            batch.settle(from, to - from, false);
                            let _texture = Phase::Textures.enter();
                            batch.work.texture_bytes +=
                                staging.refresh(|| batch.settle_staging(staging)) as u64;
                            drop(_texture);
                            if let Some(decide) = decide {
                                decide();
                            }
                        }
                    } else if let Some(decide) = decide {
                        if batch.scratch.texture_runs.is_empty() {
                            decide();
                        } else {
                            texture_decisions.push(decide.as_ref());
                        }
                    }
                    Kind::Texture
                }
                Step::Plane((from, len), fill) => {
                    batch.settle(*from, *len, false);
                    let _texture = Phase::Textures.enter();
                    fill();
                    batch.work.texture_bytes += *len as u64;
                    Kind::Texture
                }
                // Each run given as a `Refresh` of it, then each run written
                // as a `GpuWrite` of it: what the heap's listing gives this
                // submission (nothing if a list before gave it all, and
                // nothing has changed since).
                Step::Picked(step) => {
                    let (reads, writes) =
                        step.due_ranges(batch.submission, &batch.scratch.title_write_ranges);
                    for (shadow, from, to) in &reads {
                        let (address, len) = (*from as usize, (to - from) as usize);
                        #[cfg(feature = "diagnostics")]
                        {
                            add(C::Refreshes, 1);
                            add(C::RefreshBytes, len as u64);
                        }
                        batch.add(shadow, address, len);
                    }
                    if !writes.is_empty() {
                        batch.refresh_textures_with(&mut texture_decisions);
                        for (shadow, from, to) in &writes {
                            let (address, len) = (*from as usize, (to - from) as usize);
                            batch.gpu_write(shadow, address, len);
                        }
                        batch.flush_before_writes(&writes);
                        for (shadow, from, to) in &writes {
                            let _snapshot = (!shadow.carded()).then(|| Phase::Snapshots.enter());
                            let (address, len) = (*from as usize, (to - from) as usize);
                            shadow.writing_by(batch.submission, address, len, step.writer());
                        }
                    }
                    Kind::Refresh
                }
            };
            batch.work.steps[kind as usize] += 1;
        }
        batch.flush_gpu_writes();
        if wide {
            batch.fill_with(true);
            batch.refresh_textures_with(&mut texture_decisions);
        }
    }
}

/// A hazard question a submission asked, as the memo's key
/// ([`BatchScratch::settles`]): the `watch::PAGE`-rounded range it is
/// about, what must not race it, and the host copy for the questions that
/// name one. Ranges are rounded to their pages so that the thousands of
/// small steps a frame makes within the same pages ask the timeline once
/// for all of them: an answer for the pages names a submission at least as
/// new as the range's own would (it covers them), and settling that one
/// settles the range's too — waiting more, never less.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Question(usize, usize, u8, usize);

impl Question {
    /// A step about to read (`writing` false) or write title memory.
    fn hazard(from: usize, to: usize, writing: bool) -> Self {
        Question(from, to, writing as u8, 0)
    }

    /// A GPU write or copy into a 64 KiB piece of a carded shadow, `copy`
    /// naming the shadow (the range comes in piece-aligned).
    fn piece(from: usize, to: usize, copy: usize) -> Self {
        Question(from, to, 2, copy)
    }

    /// A GPU copy reading `[from, to)` of `copy`'s host copy, whose bytes
    /// an earlier submission's shaders may still be writing back from.
    fn shader(from: usize, to: usize, copy: usize) -> Self {
        Question(from, to, 3, copy)
    }
}

/// The `watch::PAGE`-rounded range of `[from, to)` (see [`Question`]).
fn rounded(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    (from & !(page - 1), to.div_ceil(page).saturating_mul(page))
}

/// Whether the batch write-watch poll number `polled_now` answered for the
/// pages of `[from, to)` of `shadow`: the poll ran over the range and
/// found the watch able to serve it (`unwatched`: the page ranges of the
/// same poll it could not). A range it covers may check its staleness off
/// the stamps the poll published ([`crate::shadow::Shadow::stale_polled`],
/// [`crate::shadow::Shadow::holds_runs`]); a range it does not cover asks
/// the watch for itself.
fn is_polled(
    shadow: &crate::shadow::Shadow,
    from: usize,
    to: usize,
    polled_now: u64,
    unwatched: &[(usize, usize)],
) -> bool {
    if polled_now == 0 || from >= to || !shadow.can_batch_poll() {
        return false;
    }
    let first = from / crate::watch::PAGE;
    let last = to.div_ceil(crate::watch::PAGE);
    let i = unwatched.partition_point(|&(_, e)| e <= first);
    unwatched.get(i).is_none_or(|&(a, _)| a >= last)
}

/// Whether independent preparation work (batched fills, texture runs, and
/// refresh groups) may spread across the shared worker pool: on by default,
/// with an explicit `XTP_WIDE=1` meaning what it always did and any other
/// setting keeping the single-threaded paths. The pool itself still runs a
/// lone item or a nested call on the calling thread
/// ([`crate::workers::each_wide`]), so a parallel default cannot nest.
pub(crate) fn prepared_wide() -> bool {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WIDE.get_or_init(|| prepared_wide_enabled(std::env::var("XTP_WIDE").ok().as_deref()))
}

fn prepared_wide_enabled(setting: Option<&str>) -> bool {
    setting.is_none_or(|v| v.trim() == "1")
}

/// Whether the copy holds every range of one shadow's group (title
/// addresses, ordered) as title memory has it: the flush's poll covered
/// all of them ([`is_polled`], which the stamps' freshness needs), and
/// [`crate::shadow::Shadow::holds_runs`] — one staleness pass for the
/// whole group — found no page written since the copy took it. Nothing
/// for [`crate::shadow::Shadow::update`] to copy there; the group's
/// refreshes are dropped.
fn group_held(
    ranges: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
    polled_now: u64,
    unwatched: &[(usize, usize)],
) -> bool {
    polled_now != 0
        && ranges
            .iter()
            .all(|(shadow, from, to)| is_polled(shadow, *from, *to, polled_now, unwatched))
        && ranges.first().expect("nonempty").0.holds_runs(
            ranges
                .iter()
                .map(|(_, from, to)| (*from as u64, *to as u64)),
        )
}

/// A submission's pending refreshes, sorted by copy and address. Overlapping
/// and adjacent ranges merge. Done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch<'a> {
    work: preparation::Work,
    scratch: BatchScratch,
    /// The host, whose earlier submissions may still be in flight.
    host: Option<&'a Host>,
    /// The submission's number in the host copies (`shadow::submission`).
    submission: u64,
    /// The newest submission this one has settled ([`Batch::settle_up_to`]).
    settled: u64,
    /// The newest submission whose copy-back this one's card passes wait
    /// for on the GPU ([`Batch::gpu_write`]); 0: none.
    gate: u64,
    /// Number of non-empty [`Batch::refresh_textures_with`] flushes (tests).
    #[cfg(test)]
    texture_batches: usize,
}

/// Empty work buffers retained under the submission lock between batches.
#[derive(Default)]
struct BatchScratch {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Consecutive upload fills and scratch for checking their destinations.
    fills: Vec<(usize, usize, usize)>,
    fill_destinations: Vec<(usize, usize)>,
    fill_pieces: Vec<(usize, usize, usize)>,
    /// Consecutive distinct staging buffers with no earlier in-flight users:
    /// `(staging, resource_key, deferrable)`.
    texture_runs: Vec<(std::sync::Arc<crate::texture::Staging>, usize, bool)>,
    /// Staging buffers (by address) refreshed since the last title write.
    textures: std::collections::HashSet<usize>,
    /// Deferrable staging buffers (by address) skipped past `XTP_TEXTURE_FRAME_MS`
    /// in an earlier flush of this submission: promoted if a required draw later
    /// samples the same texture.
    deferred_textures: std::collections::HashSet<usize>,
    title_write_ranges: Vec<(usize, usize)>,
    drained: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    groups: Vec<std::ops::Range<usize>>,
    /// Consecutive `Step::GpuWrite` ranges `(shadow, from, to, writer)`.
    gpu_writes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
    gpu_write_flushes: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// Reused page-range buffer for [`Batch::flush_ranges`].
    poll_pages: Vec<(usize, usize)>,
    /// Answers to the hazard questions this submission asked
    /// ([`Batch::hazard`], [`Batch::settle_card_piece`],
    /// [`Batch::settle_shaders`]), by [`Question`]. Nothing is pushed while
    /// a submission prepares (the submission lock is held from preparation
    /// to submission) and submissions finish in order, so an answer can
    /// only grow stale by the submission it names finishing meanwhile: a
    /// settled wait for it returns at once. Cleared when the submission's
    /// scratch is given back ([`Host::run_part`]).
    settles: std::collections::HashMap<Question, Option<u64>>,
}

impl Batch<'_> {
    /// Before a step reads (or, with `writing`, writes) title memory
    /// `[address, address + len)`: earlier submissions whose GPU work
    /// writes (or reads) it are finished first.
    #[track_caller]
    fn settle(&mut self, address: usize, len: usize, writing: bool) {
        let value = self.hazard(address, len, writing);
        self.settle_up_to(value);
    }

    /// Settles the submission `value` names, unless this submission has
    /// already settled it or a later one: [`Host::settle`] finishes every
    /// submission up to the value it is given, in order, so a settled
    /// value answers for all below it. A submission's steps ask about the
    /// same ranges hundreds of times; each asked for the span's lock and a
    /// fence read again before the watermark answered for them. The wait
    /// is counted at the step that asked ([`Host::settle`]'s caller).
    #[track_caller]
    fn settle_up_to(&mut self, value: Option<u64>) {
        let Some(value) = value else {
            return;
        };
        if value > self.settled {
            self.settled = value;
            if let Some(host) = self.host {
                host.settle(value);
            }
        }
    }

    /// The submissions in flight whose GPU work touches a range, answered
    /// for this submission's steps off a memo of the questions asked
    /// ([`BatchScratch::settles`], keyed by the pages' rounded range).
    fn hazard(&mut self, address: usize, len: usize, writing: bool) -> Option<u64> {
        let orig_to = address.saturating_add(len);
        if address >= orig_to {
            return None;
        }
        let (from, to) = rounded(address, orig_to);
        let key = Question::hazard(from, to, writing);
        let value = self.answer(key, |host| host.timeline.conflict(from, to, writing))?;
        if value > self.settled && (from != address || to != orig_to) {
            return self.host?.timeline.conflict(address, orig_to, writing);
        }
        Some(value)
    }

    /// The memo's answer to `key`, asking the timeline once for it.
    fn answer(&mut self, key: Question, ask: impl FnOnce(&Host) -> Option<u64>) -> Option<u64> {
        match self.scratch.settles.get(&key) {
            Some(found) => *found,
            None => {
                let found = self.host.and_then(ask);
                self.scratch.settles.insert(key, found);
                found
            }
        }
    }

    /// Before a GPU write or copy to `[address, address + len)` of a carded
    /// `shadow`: `cards_around` compares and fetches whole 64 KiB pieces into a
    /// single `Card::after` buffer, so any in-flight submission writing to the
    /// same piece of `shadow` must finish first. Answered off the memo by
    /// piece: a shadow's writes come at the same pieces submission after
    /// submission.
    #[track_caller]
    fn settle_card_piece(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if !shadow.carded() || len == 0 {
            return;
        }
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let from = address & !(crate::watch::PAGE - 1);
        let to = address
            .saturating_add(len)
            .saturating_add(crate::watch::PAGE - 1)
            & !(crate::watch::PAGE - 1);
        let key = Question::piece(from, to, copy);
        let value = self.answer(key, |host| {
            host.timeline.copy_piece_conflict(copy, from, to)
        });
        self.settle_up_to(value);
    }

    /// Before shaders of this submission write `[address, address + len)`
    /// of `shadow`: earlier submissions writing it are finished first
    /// ([`Batch::settle`], [`Batch::settle_card_piece`]), but for a copy in
    /// the card's memory with [`Host::card_gates`], those writing the same
    /// pieces of it: they stay in flight, and this submission's card passes
    /// wait on the GPU for their copy-back ([`Host::complete`] signals
    /// `backed`). The passes write `Card::after`, which the copy-back
    /// reads; the copy's shaders run in queue order on the card, and the
    /// copy-back of the earlier one leaves the CPU side as the card has it
    /// where this one declares writes (`Shadow::card_put_back`). In a world
    /// session these waits took 3 to 98 ms a frame, the second longest of
    /// the submissions' waits. Its waits are counted at its own lines, by
    /// branch: a copy in system memory, another writer of the range, or a
    /// piece without [`Host::card_gates`].
    fn gpu_write(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if !(shadow.carded() && len != 0 && self.host.is_some_and(Host::card_gates)) {
            self.settle(address, len, false);
            self.settle_card_piece(shadow, address, len);
            return;
        }
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let end = address.saturating_add(len);
        // Bottom-of-pipe writes and other copies' are copied back into
        // title memory, which the refresh before this write reads.
        let foreign = self
            .host
            .and_then(|host| host.timeline.foreign_conflict(copy, address, end));
        self.settle_up_to(foreign);
        let from = address & !(crate::watch::PAGE - 1);
        let to = end.saturating_add(crate::watch::PAGE - 1) & !(crate::watch::PAGE - 1);
        let key = Question::piece(from, to, copy);
        let value = self.answer(key, |host| {
            host.timeline.copy_piece_conflict(copy, from, to)
        });
        if let Some(value) = value.filter(|&v| v > self.settled) {
            self.gate = self.gate.max(value);
        }
    }

    /// Before a GPU write to `[address, address + len)` of `shadow`: an
    /// earlier submission whose shaders write the range through it is
    /// finished first. Answered off the memo, by the range's pages.
    #[track_caller]
    fn settle_shaders(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let orig_to = address.saturating_add(len);
        let (from, to) = rounded(address, orig_to);
        let key = Question::shader(from, to, copy);
        let value = self.answer(key, |host| host.timeline.shader_conflict(copy, from, to));
        let value = match value {
            Some(v) if v > self.settled && (from != address || to != orig_to) => self
                .host
                .and_then(|host| host.timeline.shader_conflict(copy, address, orig_to)),
            other => other,
        };
        self.settle_up_to(value);
    }

    /// Before new bytes are detiled into a texture's staging buffer: an
    /// earlier submission whose GPU copy still reads it is finished first.
    #[track_caller]
    fn settle_staging(&self, staging: &crate::texture::Staging) {
        if let Some(host) = self.host
            && let Some(value) = host
                .timeline
                .staging_conflict(std::ptr::from_ref(staging) as usize)
        {
            host.settle(value);
        }
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow);
        // Most refreshes of a submission's big buffers come in order: past
        // everything pending (and before every range that could touch it,
        // since the last ends at or below this one's start), an append
        // merges nothing and skips the insert's memmove.
        if self
            .scratch
            .refreshes
            .last()
            .is_none_or(|(s, _, to)| (std::sync::Arc::as_ptr(s), *to) < (key, address))
        {
            self.scratch.refreshes.push((shadow.clone(), address, end));
            return;
        }
        let first = self
            .scratch
            .refreshes
            .partition_point(|(s, _, to)| (std::sync::Arc::as_ptr(s), *to) < (key, address));
        let pending = &self.scratch.refreshes[first..];
        let count = pending
            .partition_point(|(s, from, _)| (std::sync::Arc::as_ptr(s), *from) <= (key, end));
        if count == 0 {
            self.scratch
                .refreshes
                .insert(first, (shadow.clone(), address, end));
        } else {
            let to = end.max(pending[count - 1].2);
            let (_, from, last) = &mut self.scratch.refreshes[first];
            *from = address.min(*from);
            *last = to;
            self.scratch.refreshes.drain(first + 1..first + count);
        }
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.scratch
            .textures
            .insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Whether an earlier in-flight submission still reads `staging`.
    fn has_staging_conflict(&self, staging: &crate::texture::Staging) -> bool {
        self.host.is_some_and(|host| {
            host.timeline
                .staging_conflict(std::ptr::from_ref(staging) as usize)
                .is_some()
        })
    }

    fn read_conflict(&mut self, address: usize, len: usize) -> Option<u64> {
        self.hazard(address, len, false)
    }

    fn add_gpu_write(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        writer: u64,
    ) {
        if len == 0 {
            return;
        }
        let end = address.saturating_add(len);
        if let Some((prev_shadow, prev_from, prev_to, prev_writer)) =
            self.scratch.gpu_writes.last_mut()
            && *prev_writer == writer
            && std::sync::Arc::ptr_eq(prev_shadow, shadow)
            && address <= *prev_to
            && *prev_from <= end
        {
            *prev_from = (*prev_from).min(address);
            *prev_to = (*prev_to).max(end);
            return;
        }
        self.scratch
            .gpu_writes
            .push((shadow.clone(), address, end, writer));
    }

    fn flush_gpu_writes(&mut self) {
        if self.scratch.gpu_writes.is_empty() {
            return;
        }
        if self.scratch.gpu_writes.len() == 1 {
            let (shadow, from, to, writer) = self.scratch.gpu_writes.pop().expect("nonempty");
            let len = to - from;
            self.gpu_write(&shadow, from, len);
            self.flush_before_copy(&shadow, from, len);
            let _snapshot = (!shadow.carded()).then(|| Phase::Snapshots.enter());
            shadow.writing_by(self.submission, from, len, writer);
            return;
        }
        let mut writes = std::mem::take(&mut self.scratch.gpu_writes);
        writes.sort_unstable_by_key(|(s, from, _, writer)| {
            (std::sync::Arc::as_ptr(s) as usize, *writer, *from)
        });
        let mut merged_len = 0usize;
        for i in 0..writes.len() {
            if merged_len > 0 {
                let (ref prev_s, _, prev_to, prev_w) = writes[merged_len - 1];
                let (ref cur_s, cur_from, cur_to, cur_w) = writes[i];
                if prev_w == cur_w && std::sync::Arc::ptr_eq(prev_s, cur_s) && cur_from <= prev_to {
                    writes[merged_len - 1].2 = prev_to.max(cur_to);
                    continue;
                }
            }
            if i != merged_len {
                writes.swap(i, merged_len);
            }
            merged_len += 1;
        }
        writes.truncate(merged_len);

        let mut flushes = std::mem::take(&mut self.scratch.gpu_write_flushes);
        flushes.clear();
        let mut any_non_carded = false;
        for (shadow, from, to, _) in &writes {
            let len = *to - *from;
            self.gpu_write(shadow, *from, len);
            if !shadow.carded() {
                any_non_carded = true;
            }
            flushes.push((shadow.clone(), *from as u64, *to as u64));
        }
        flushes.sort_unstable_by_key(|(s, from, _)| (std::sync::Arc::as_ptr(s) as usize, *from));
        flushes.dedup_by(|next, prev| {
            if std::sync::Arc::ptr_eq(&prev.0, &next.0) && next.1 <= prev.2 {
                prev.2 = prev.2.max(next.2);
                true
            } else {
                false
            }
        });
        self.flush_before_writes(&flushes);
        flushes.clear();
        self.scratch.gpu_write_flushes = flushes;

        let _snapshot = any_non_carded.then(|| Phase::Snapshots.enter());
        for (shadow, from, to, writer) in writes.drain(..) {
            shadow.writing_by(self.submission, from, to - from, writer);
        }
        self.scratch.gpu_writes = writes;
    }

    fn refresh_textures_with(&mut self, decisions: &mut Vec<&dyn Fn()>) {
        self.refresh_textures_with_room(decisions, None);
    }

    fn refresh_textures_with_room(
        &mut self,
        decisions: &mut Vec<&dyn Fn()>,
        room_override: Option<Option<u64>>,
    ) {
        if self.scratch.texture_runs.is_empty() {
            for decide in decisions.drain(..) {
                decide();
            }
            return;
        }
        #[cfg(test)]
        {
            self.texture_batches += 1;
        }
        let _texture = Phase::Textures.enter();
        crate::texture::net_walk();
        let polled = if crate::texture::guards_enabled() {
            let poll_pages = &mut self.scratch.poll_pages;
            poll_pages.clear();
            poll_pages.extend(
                self.scratch
                    .texture_runs
                    .iter()
                    .filter(|(s, _, _)| !s.is_host_owned())
                    .map(|(s, _, _)| {
                        let (from, to) = s.range();
                        (from / crate::watch::PAGE, to.div_ceil(crate::watch::PAGE))
                    }),
            );
            if poll_pages.is_empty() {
                None
            } else {
                Some(crate::watch::poll_merged_classified(poll_pages))
            }
        } else {
            None
        };
        let classify = |staging: &crate::texture::Staging| match &polled {
            Some(p) => {
                let (from, to) = staging.range();
                p.classify(from, to)
            }
            None => crate::watch::PollKind::Fallback,
        };
        let mut runs = std::mem::take(&mut self.scratch.texture_runs);
        runs.retain(|(staging, _, _)| !staging.try_finish_clean_polled(classify(staging)));
        if !runs.is_empty() {
            let mut required = Vec::new();
            let mut deferrable = Vec::new();
            for item in runs.drain(..) {
                if item.2 {
                    deferrable.push(item);
                } else {
                    required.push(item.0);
                }
            }
            // Always refresh required (table-sampled and bake) textures on
            // this frame so draws never lose correctness.
            if required.len() == 1 {
                let kind = classify(&required[0]);
                self.work.texture_bytes += required[0].refresh_polled(kind, || ()) as u64;
            } else if !required.is_empty() {
                if required.len() > 2 {
                    required.sort_unstable_by_key(|a| std::cmp::Reverse(a.layout_size()));
                }
                let bytes = std::sync::atomic::AtomicUsize::new(0);
                crate::workers::each_wide(required.len(), &|i| {
                    let kind = classify(&required[i]);
                    bytes.fetch_add(required[i].refresh_polled(kind, || ()), Ordering::Relaxed);
                });
                self.work.texture_bytes += bytes.into_inner() as u64;
            }

            // Refresh deferrable bindless first uploads within the per-frame
            // time cap (`XTP_TEXTURE_FRAME_MS`). Any texture left past the cap
            // stays blank (predicate off: today's fallback) and is queued on
            // the background pre-detile worker for the next frame.
            if !deferrable.is_empty() {
                let room_us = room_override.unwrap_or_else(crate::texture_async::frame_room_us);
                if room_us == Some(0) {
                    for (staging, resource, _) in deferrable {
                        let key = std::sync::Arc::as_ptr(&staging) as usize;
                        self.scratch.deferred_textures.insert(key);
                        if staging.is_blank() && resource != 0 {
                            crate::texture_async::enqueue_deferred(resource, staging);
                        }
                    }
                } else {
                    if deferrable.len() > 2 {
                        // Smallest first when capped so more textures land
                        // within the frame budget while large ones spill to
                        // background workers; largest first when uncapped.
                        if room_us.is_some() {
                            deferrable.sort_unstable_by_key(|(a, _, _)| a.layout_size());
                        } else {
                            deferrable.sort_unstable_by_key(|(a, _, _)| {
                                std::cmp::Reverse(a.layout_size())
                            });
                        }
                    }
                    let started = std::time::Instant::now();
                    let bytes = std::sync::atomic::AtomicUsize::new(0);
                    let capped = std::sync::atomic::AtomicBool::new(false);
                    let ran: Vec<std::sync::atomic::AtomicBool> = (0..deferrable.len())
                        .map(|_| std::sync::atomic::AtomicBool::new(false))
                        .collect();
                    let run_one = |i: usize| {
                        if let Some(room) = room_us
                            && i > 0
                            && (capped.load(Ordering::Relaxed)
                                || started.elapsed().as_micros() as u64 >= room)
                        {
                            capped.store(true, Ordering::Relaxed);
                            return;
                        }
                        let kind = classify(&deferrable[i].0);
                        bytes.fetch_add(
                            deferrable[i].0.refresh_polled(kind, || ()),
                            Ordering::Relaxed,
                        );
                        ran[i].store(true, Ordering::Relaxed);
                    };
                    if deferrable.len() == 1 {
                        run_one(0);
                    } else {
                        crate::workers::each_wide(deferrable.len(), &run_one);
                    }
                    self.work.texture_bytes += bytes.into_inner() as u64;
                    if room_override.is_none() {
                        crate::texture_async::record_frame_us(started.elapsed().as_micros() as u64);
                    }
                    for ((staging, resource, _), done) in deferrable.into_iter().zip(ran) {
                        if !done.into_inner() {
                            let key = std::sync::Arc::as_ptr(&staging) as usize;
                            self.scratch.deferred_textures.insert(key);
                            if staging.is_blank() && resource != 0 {
                                crate::texture_async::enqueue_deferred(resource, staging);
                            }
                        }
                    }
                }
            }
        }
        self.scratch.texture_runs = runs;
        drop(_texture);
        for decide in decisions.drain(..) {
            decide();
        }
    }

    /// Keep the last writer of each destination byte. A source inside the
    /// upload destinations can depend on an earlier fill and stays ordered.
    fn prepare_fills(&mut self) -> bool {
        let BatchScratch {
            fills,
            fill_destinations: destinations,
            fill_pieces,
            ..
        } = &mut self.scratch;
        destinations.clear();
        destinations.extend(
            fills
                .iter()
                .filter(|f| f.2 != 0)
                .map(|&(dst, _, len)| (dst, dst + len)),
        );
        destinations.sort_unstable();
        let count = destinations.len();
        destinations.dedup_by(|next, prev| {
            if next.0 < prev.1 {
                prev.1 = prev.1.max(next.1);
                true
            } else {
                false
            }
        });
        if fills.iter().any(|&(_, src, len)| {
            let i = destinations.partition_point(|&(_, end)| end <= src);
            len != 0 && destinations.get(i).is_some_and(|&(dst, _)| dst < src + len)
        }) {
            return false;
        }
        if count == destinations.len() {
            return true;
        }

        // Walk backwards. Only gaps between the later writes still need
        // bytes from this fill. Each covered interval is removed at most once.
        let mut covered = std::collections::BTreeMap::<usize, usize>::new();
        fill_pieces.clear();
        for &(dst, src, len) in fills.iter().rev().filter(|f| f.2 != 0) {
            let end = dst + len;
            let (mut first, mut last, mut at) = (dst, end, dst);
            if let Some((&lo, &hi)) = covered.range(..dst).next_back()
                && hi >= dst
            {
                if hi >= end {
                    continue;
                }
                covered.remove(&lo);
                first = lo;
                at = hi;
            }
            while let Some((&lo, &hi)) = covered.range(dst..=end).next() {
                if at < lo {
                    fill_pieces.push((at, src + (at - dst), lo - at));
                }
                at = hi;
                last = last.max(hi);
                covered.remove(&lo);
            }
            if at < end {
                fill_pieces.push((at, src + (at - dst), end - at));
            }
            covered.insert(first, last);
        }
        std::mem::swap(fills, fill_pieces);
        fill_pieces.clear();
        true
    }

    fn fill_with(&mut self, wide: bool) {
        const FEW: usize = 96;
        const PART: usize = 64;
        let count = self.scratch.fills.len();
        if count == 0 {
            return;
        }
        let _fill = Phase::Fills.enter();
        // Small runs in ascending, disjoint upload slices execute in order
        // without a sort or any dependency checks.
        let ordered = count < FEW
            && self
                .scratch
                .fills
                .windows(2)
                .all(|w| w[0].0 + w[0].2 <= w[1].0);
        let parallel = !ordered && self.prepare_fills() && wide && self.scratch.fills.len() >= FEW;
        self.work.fill_bytes += self.scratch.fills.iter().map(|f| f.2 as u64).sum::<u64>();
        let fill = |&(dst, src, len): &(usize, usize, usize)| {
            // SAFETY: recording holds each mapped upload destination and
            // keeps it disjoint from its source. A parallel run also checked
            // destination ranges against one another and every source.
            unsafe { crate::shadow::fill_upload(dst as *mut u8, src, len) };
        };
        if parallel {
            let fills = &self.scratch.fills;
            crate::workers::each_wide(fills.len().div_ceil(PART), &|i| {
                let from = i * PART;
                fills[from..(from + PART).min(fills.len())]
                    .iter()
                    .for_each(fill);
            });
        } else {
            self.scratch.fills.iter().for_each(fill);
        }
        self.scratch.fills.clear();
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.scratch.textures.clear();
        self.scratch.deferred_textures.clear();
    }

    /// Like [`Batch::title_written`], recording `[address, address + len)`
    /// so later [`Step::Picked`] steps in the same submission re-refresh
    /// only picked runs touched by that write.
    fn title_written_at(&mut self, address: usize, len: usize) {
        self.title_written();
        self.scratch
            .title_write_ranges
            .push((address, address.saturating_add(len)));
    }

    fn flush_before_copy(
        &mut self,
        dst: &std::sync::Arc<crate::shadow::Shadow>,
        at: usize,
        len: usize,
    ) {
        let end = at.saturating_add(len);
        let key = std::sync::Arc::as_ptr(dst);
        let first = self
            .scratch
            .refreshes
            .partition_point(|(s, _, to)| (std::sync::Arc::as_ptr(s), *to) <= (key, at));
        let count = self.scratch.refreshes[first..]
            .partition_point(|(s, from, _)| (std::sync::Arc::as_ptr(s), *from) < (key, end));
        if count == 0 {
            return;
        }
        let mut drained = std::mem::take(&mut self.scratch.drained);
        drained.extend(self.scratch.refreshes.drain(first..first + count));
        self.flush_ranges(&drained, prepared_wide());
        drained.clear();
        self.scratch.drained = drained;
    }

    /// Both lists are ordered by copy and start. Keep a write in play until
    /// every pending refresh it overlaps has been flushed.
    fn flush_before_writes(
        &mut self,
        writes: &[(std::sync::Arc<crate::shadow::Shadow>, u64, u64)],
    ) {
        if self.scratch.refreshes.is_empty() || writes.is_empty() {
            return;
        }
        let mut writes = writes.iter().peekable();
        let mut drained = std::mem::take(&mut self.scratch.drained);
        drained.extend(self.scratch.refreshes.extract_if(.., |(shadow, from, to)| {
            let key = std::sync::Arc::as_ptr(shadow);
            while let Some(&(copy, start, end)) = writes.peek() {
                let other = std::sync::Arc::as_ptr(copy);
                if (other, *end) <= (key, *from as u64) {
                    writes.next();
                } else {
                    return other == key && *start < *to as u64;
                }
            }
            false
        }));
        self.flush_ranges(&drained, prepared_wide());
        drained.clear();
        self.scratch.drained = drained;
    }

    fn flush(&mut self) {
        self.flush_all(prepared_wide());
    }

    /// Flushes all pending disjoint shadow refreshes. When `wide` is enabled
    /// and multiple shadows are queued, ranges are grouped by shadow so no two
    /// worker threads ever contend on the same shadow's lock.
    fn flush_all(&mut self, wide: bool) {
        if self.scratch.refreshes.is_empty() {
            return;
        }
        let mut ranges = std::mem::take(&mut self.scratch.refreshes);
        self.flush_ranges(&ranges, wide);
        ranges.clear();
        self.scratch.refreshes = ranges;
    }

    #[track_caller]
    fn flush_ranges(
        &mut self,
        ranges: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
        wide: bool,
    ) {
        if ranges.is_empty() {
            return;
        }
        let host = self.host;
        let mut poll_pages = std::mem::take(&mut self.scratch.poll_pages);
        let mut poll_ranges =
            |ranges: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]| {
                if ranges.len() > 1 || host.is_some() {
                    poll_pages.clear();
                    poll_pages.extend(
                        ranges
                            .iter()
                            .filter(|(s, from, to)| from < to && s.can_batch_poll())
                            .map(|(_, from, to)| {
                                (from / crate::watch::PAGE, to.div_ceil(crate::watch::PAGE))
                            }),
                    );
                    if poll_pages.is_empty() {
                        (0, Vec::new())
                    } else {
                        crate::watch::poll_merged(&poll_pages)
                    }
                } else {
                    (0, Vec::new())
                }
            };
        let (mut polled_now, mut unwatched) = poll_ranges(ranges);
        if let Some(host) = self.host {
            let completed = host.completed();
            let mut max_settle: Option<u64> = None;
            // Why the newest submission waited for was asked (diagnostics).
            let mut why = None;
            let settled_floor = (self.settled > 0).then_some(self.settled);
            for (shadow, from, to) in ranges {
                let copy = std::sync::Arc::as_ptr(shadow) as usize;
                let can_stale_polled = is_polled(shadow, *from, *to, polled_now, &unwatched);
                let is_stale = |a, b| {
                    if can_stale_polled {
                        shadow.stale_polled(a, b)
                    } else {
                        shadow.stale(a, b)
                    }
                };
                let above = max_settle.or(settled_floor);
                // Pages are written as a whole as far as the journal knows
                // (64 KiB): over a range a submission in flight writes
                // through the same copy, a page the title wrote elsewhere
                // is looked at closer (`Shadow::holds_title`), unless a
                // copy-back ran meanwhile. In system memory that spares
                // the wait while the GPU has not written the range yet.
                let quiet = host.timeline.quiet();
                let held = std::cell::Cell::new(false);
                let value = host
                    .timeline
                    .refresh_conflict_why(copy, *from, *to, above, |a, b| {
                        is_stale(a, b)
                            && !(quiet.is_some() && shadow.holds_title(a, b) && {
                                held.set(true);
                                true
                            })
                    });
                let value = if held.get() && host.timeline.quiet() != quiet {
                    host.timeline
                        .refresh_conflict_why(copy, *from, *to, above, is_stale)
                } else {
                    #[cfg(feature = "diagnostics")]
                    if held.get() {
                        use crate::copystat::{C, add};
                        add(
                            if shadow.carded() {
                                C::CardHeld
                            } else {
                                C::SystemHeld
                            },
                            1,
                        );
                    }
                    value
                };
                let upload = shadow
                    .card_upload_conflict(*from, *to, completed, is_stale)
                    .map(|value| (value, timeline::RefreshWait::Upload));
                let card = |(value, why)| match why {
                    timeline::RefreshWait::Same if shadow.carded() => {
                        (value, timeline::RefreshWait::SameCard)
                    }
                    _ => (value, why),
                };
                for (value, reason) in value.map(card).into_iter().chain(upload) {
                    if max_settle.is_none_or(|cur| value > cur) {
                        max_settle = Some(value);
                        why = Some((reason, shadow));
                    }
                }
            }
            if let Some(value) = max_settle
                && value > self.settled
            {
                #[cfg(feature = "diagnostics")]
                let started = std::time::Instant::now();
                self.settle_up_to(Some(value));
                #[cfg(feature = "diagnostics")]
                if let Some((why, shadow)) = why {
                    let us = started.elapsed().as_micros() as u64;
                    crate::copystat::refresh_wait(why, us, shadow);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = why;
                (polled_now, unwatched) = poll_ranges(ranges);
            }
        }
        poll_pages.clear();
        self.scratch.poll_pages = poll_pages;
        let refresh = |shadow: &crate::shadow::Shadow, from: usize, to: usize| {
            if is_polled(shadow, from, to, polled_now, &unwatched) {
                Self::refresh_inner_polled(shadow, from, to, polled_now)
            } else {
                Self::refresh_inner(shadow, from, to)
            }
        };
        // `ranges` is sorted by `(Arc::as_ptr(shadow), from)`, so each
        // contiguous run belongs to one shadow. A run the flush's poll
        // covered and the copy already holds whole, as title memory has it
        // ([`crate::shadow::Shadow::holds_runs`], one staleness pass for
        // all its ranges), has nothing for `Shadow::update` to copy: it is
        // dropped here, with its per-range busy, gap and page walks, and
        // the runs left refresh as before — across the workers when `wide`.
        // The walk and its staleness passes are copy preparation: the
        // copies phase is entered before them, where the per-range checks
        // of `Shadow::update` they replace used to be counted.
        let _copy = Phase::Copies.enter();
        let groups = &mut self.scratch.groups;
        groups.clear();
        let mut start = 0;
        while start < ranges.len() {
            let mut end = start + 1;
            while end < ranges.len() && std::sync::Arc::ptr_eq(&ranges[start].0, &ranges[end].0) {
                end += 1;
            }
            let held = group_held(&ranges[start..end], polled_now, &unwatched);
            if !held {
                groups.push(start..end);
            }
            start = end;
        }
        if !wide || groups.len() < 2 {
            for group in groups.iter() {
                for (shadow, from, to) in &ranges[group.clone()] {
                    self.work.copy_bytes += refresh(shadow, *from, *to) as u64;
                }
            }
            return;
        }
        let copied = std::sync::atomic::AtomicUsize::new(0);
        crate::workers::each_wide(groups.len(), &|g| {
            let mut mine = 0usize;
            for (shadow, from, to) in &ranges[groups[g].clone()] {
                mine += refresh(shadow, *from, *to);
            }
            copied.fetch_add(mine, Ordering::Relaxed);
        });
        self.work.copy_bytes += copied.into_inner() as u64;
    }

    fn refresh_inner(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let copied = shadow.update(from, to - from);
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, started.elapsed().as_micros() as u64, 0);
        copied
    }

    fn refresh_inner_polled(
        shadow: &crate::shadow::Shadow,
        from: usize,
        to: usize,
        polled_now: u64,
    ) -> usize {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let copied = shadow.update_polled(from, to - from, polled_now);
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, started.elapsed().as_micros() as u64, 0);
        copied
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone (but what
/// the kernel wrote of it before an unmapped page).
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting, and so does an unmapped
/// destination. Asking `VirtualQuery` first cost about 2 ms per copy in the
/// title's big pools (it walks the page tables to the region's end), which
/// made copies run at 100-200 MB/s; for title destinations it is asked only
/// when the kernel's copy fails (for a world frame's 6 000 small copies into
/// the heap view, asking first cost 70-185 ms, asking on failure 6-17 ms:
/// `watch::tests::guarded_copy_costs`).
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    copy_mapped_inner(dst, src, len, title_dst, None);
}

/// Like [`copy_mapped`], returning the coalesced `(start, end)` byte ranges
/// relative to `src` that were read cleanly (excluding zero-filled holes).
pub(crate) fn copy_mapped_parts(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    title_dst: bool,
) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    copy_mapped_inner(dst, src, len, title_dst, Some(&mut parts));
    parts
}

fn push_mapped_part(parts: Option<&mut Vec<(usize, usize)>>, start: usize, len: usize) {
    if let Some(parts) = parts
        && len > 0
    {
        let end = start + len;
        match parts.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => parts.push((start, end)),
        }
    }
}

fn copy_mapped_inner(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    title_dst: bool,
    mut mapped: Option<&mut Vec<(usize, usize)>>,
) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            push_mapped_part(mapped, 0, len);
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    let _destination = (title_dst && crate::readmap::enabled())
        .then(|| crate::watch::kernel_writing_range(dst as usize, len, false));
    if title_dst && _destination.is_none() {
        // The kernel writes the destination: it must not be guarded.
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::MoveUs,
        moved.elapsed().as_micros() as u64,
    );
    if whole {
        push_mapped_part(mapped, 0, len);
        return;
    }
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let offset = at - src as usize;
        let to = dst.wrapping_add(offset);
        if read(at as *const u8, to, n) {
            push_mapped_part(mapped.as_deref_mut(), offset, n);
        } else {
            for_pieces(at, n, 4 << 10, |at, n| {
                let offset = at - src as usize;
                let to = dst.wrapping_add(offset);
                if read(at as *const u8, to, n) {
                    push_mapped_part(mapped.as_deref_mut(), offset, n);
                } else {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads title memory at `src` into uninitialized `dst`; returns `true` only
/// when all `dst.len()` bytes were transferred cleanly.
pub(crate) fn read_into_uninit(src: *const u8, dst: &mut [std::mem::MaybeUninit<u8>]) -> bool {
    read(src, dst.as_mut_ptr().cast::<u8>(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    let copy = |done: &mut usize| unsafe {
        *done = 0;
        ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, done) != 0
            && *done == len
    };
    if copy(&mut done) {
        return true;
    }
    if !crate::readmap::enabled() {
        return false;
    }
    let Some(_pin) = crate::watch::pin_read(src as usize, len) else {
        return false;
    };
    copy(&mut done)
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    write_mapped_checked(dst, src, len);
}

/// [`Self::write_mapped`], telling whether every byte went in (a piece the
/// kernel refused, as read-only title memory, leaves the answer false).
pub(crate) fn write_mapped_checked(dst: *mut u8, src: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let _pin = crate::readmap::enabled()
        .then(|| crate::watch::kernel_writing_range(dst as usize, len, false));
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return len != 0;
    }
    let mut wrote = true;
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                wrote &= write(at, n);
            });
        }
    });
    wrote
}

/// For the frame-rate line: the video memory the adapter gives this
/// process and what it uses, local (the card) and non-local (system memory
/// the adapter maps), and the process's own memory and page faults since
/// the last line. It changes nothing.
fn log_memory(device: &ID3D12Device) {
    let mib = |b: u64| b >> 20;
    let (lb, lu) = crate::dxgi::video_memory(device).unwrap_or_default();
    let (nb, nu) = crate::dxgi::non_local_memory(device).unwrap_or_default();
    let (ws, private, faults) = process_memory().unwrap_or_default();
    static FAULTS: AtomicU64 = AtomicU64::new(0);
    let new_faults = faults.saturating_sub(FAULTS.swap(faults, Ordering::Relaxed));
    tracing::info!(
        "memory: card {} of {} MiB, system for the GPU {} of {} MiB; process working set {} MiB, \
         private {} MiB, {new_faults} page faults since the last line; snapshot mirrors {} MiB \
         ({} MiB of pages written); \
         {} spare list scratch chunks",
        mib(lu),
        mib(lb),
        mib(nu),
        mib(nb),
        mib(ws),
        mib(private),
        mib(crate::shadow::MIRRORS.load(Ordering::Relaxed)),
        mib(crate::shadow::MIRRORS_WRITTEN.load(Ordering::Relaxed)),
        spare_scratch_chunks(),
    );
    tracing::info!("list scratch: {}", scratch_use());
    tracing::info!("title memory windows: {}", crate::shadow::loose_use());
    #[cfg(feature = "diagnostics")]
    memmap::log_soon();
}

/// This process's working set, private bytes and page faults so far.
fn process_memory() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS_EX {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process; the structure is ours and sized as it says.
    let ok = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(),
            c.cb,
        )
    };
    (ok != 0).then(|| {
        (
            c.WorkingSetSize as u64,
            c.PrivateUsage as u64,
            u64::from(c.PageFaultCount),
        )
    })
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer in the upload heap, mapped for writing: placed in a heap
    /// reserved ahead ([`buffers`]), else committed.
    #[track_caller]
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(placed) = buffers::buffer(buffers::Kind::Upload, size) {
            return Some(placed);
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let mut make = || unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        let mut made = make();
        if let Err(ref e) = made
            && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY
        {
            pressure::note_allocation_error(e);
            if pressure::enabled() {
                // The refused allocation is the guard's cue: reclaim what
                // is parked (the guard may not have seen the pressure yet)
                // and try once more before giving up on the frame.
                emergency_reclaim();
                // SAFETY: as above, a second plain creation and mapping.
                made = make();
            }
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// A buffer of `size` bytes in the readback heap, in `COPY_DEST`.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a readback buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no readback buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    hwnd: HWND,
    meter: Meter,
    /// Tearing swap-chain and present state (latched off on refusal; swap-chain
    /// creation flags stay fixed for `ResizeBuffers`).
    present_mode: PresentMode,
    /// With frames in flight (diagnostics builds): the readback buffer of
    /// the last frame's black-frame probe, read once that frame finished.
    #[cfg(feature = "diagnostics")]
    probe: Option<ID3D12Resource>,
}

/// Swap-chain tearing capability and one-way present fallback state.
struct PresentMode {
    /// Whether the swap chain was created with `DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING`.
    /// Must remain unchanged across `ResizeBuffers`.
    swap_chain_tearing: bool,
    /// Whether `Present(0, ...)` passes `DXGI_PRESENT_ALLOW_TEARING`; latched
    /// off for the remainder of the run if a tearing present is refused.
    presents_tearing: bool,
    /// Whether a non-tearing present failure has already been logged.
    present_refused: bool,
}

impl PresentMode {
    fn new(tearing: bool) -> Self {
        Self {
            swap_chain_tearing: tearing,
            presents_tearing: tearing,
            present_refused: false,
        }
    }

    fn swap_chain_flags(&self) -> DXGI_SWAP_CHAIN_FLAG {
        if self.swap_chain_tearing {
            DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
        } else {
            DXGI_SWAP_CHAIN_FLAG(0)
        }
    }

    fn present(
        &mut self,
        frame: u64,
        mut call: impl FnMut(DXGI_PRESENT) -> windows::core::HRESULT,
    ) -> windows::core::HRESULT {
        let flags = if self.presents_tearing {
            DXGI_PRESENT_ALLOW_TEARING
        } else {
            DXGI_PRESENT(0)
        };
        let shown = call(flags);
        if shown.is_err() && self.presents_tearing {
            tracing::warn!(
                code = %shown,
                frame,
                "tearing present refused; falling back to non-tearing presents for the rest of the run"
            );
            self.presents_tearing = false;
            let fallback = call(DXGI_PRESENT(0));
            if fallback.is_err() && !self.present_refused {
                self.present_refused = true;
                tracing::warn!(code = %fallback, frame, "present refused (logged once)");
            }
            return fallback;
        }
        if shown.is_err() && !self.present_refused {
            self.present_refused = true;
            tracing::warn!(code = %shown, frame, "present refused (logged once)");
        }
        shown
    }
}

fn tearing_enabled(env: Option<&str>) -> bool {
    env.is_none_or(|v| v.trim() != "0")
}

/// Whether DXGI allows tearing presents on `factory` (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`).
fn query_tearing_support(factory: &IDXGIFactory2) -> bool {
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else {
        return false;
    };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: `CheckFeatureSupport` writes a `BOOL`-sized value for
    // `DXGI_FEATURE_PRESENT_ALLOW_TEARING`.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// Whether the swap chain should allow tearing presents (`XTP_TEARING=0`: off).
/// Without it, a focused independent-flip window with two buffers waits for the
/// next display refresh on each present, rounding frame times up to whole
/// refreshes. On variable-refresh displays nothing tears; on fixed-refresh
/// displays frames show as soon as presented.
fn tearing(factory: &IDXGIFactory2) -> bool {
    tearing_enabled(std::env::var("XTP_TEARING").ok().as_deref()) && query_tearing_support(factory)
}

/// How often the frame-rate line is logged: every 5 s, or every
/// `XTP_FRAME_LINE` seconds (1 to 60). Each line gives the last second or
/// so; with 1, every second of a short world is in the log (a Series S
/// world lasts a few seconds before the title's crash, task 36f1e12d).
fn line_every() -> std::time::Duration {
    static EVERY: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let seconds = std::env::var("XTP_FRAME_LINE")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(5, |s| s.clamp(1, 60));
        std::time::Duration::from_secs(seconds)
    })
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds ([`line_every`]).
struct Meter {
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    /// The last present, and the longest time between two this second.
    last: std::time::Instant,
    longest: std::time::Duration,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
            last: now,
            longest: std::time::Duration::ZERO,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        // The frames' mode, and the A/B phase they ran in, before the clock
        // moves on for the next ones (`xtp_core::ab`).
        let ahead = if frames::ahead() { "on" } else { "off" };
        let ab = xtp_core::ab::present(self.since);
        hold::frame();
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "xtp_gpu::frame", token = crate::frame::current(), "present");
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let now = std::time::Instant::now();
        self.longest = self.longest.max(now - self.last);
        self.last = now;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        crate::pipeline::trim_library();
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions, the GPU running them, the
        // title's threads waiting for them, and of that the waits at flips
        // and presents.
        let [gpu, waited, at_ends] = [GPU_US, WAITED_US, FRAME_END_US]
            .map(|i| SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
        let preparation = preparation::take();
        let per_frame_ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0 / frames;
        #[cfg(feature = "diagnostics")]
        let guard_wait_ms = per_frame_ms(crate::watch::take_guard_wait());
        let cpu = per_frame_ms(preparation.total);
        let [
            copy_ms,
            fill_ms,
            texture_ms,
            snapshot_ms,
            watch_ms,
            steps_ms,
            other_ms,
        ] = preparation.times.map(per_frame_ms);
        let work = preparation.work;
        let [copy_mb, fill_mb, texture_mb] = [work.copy_bytes, work.fill_bytes, work.texture_bytes]
            .map(|bytes| bytes as f64 / 1e6 / frames);
        let [back_ms, back_mb] =
            [0, 1].map(|i| COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames);
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let [cbv_copies, cbv_hits, cbv_flushes] =
            crate::draw::take_cbv_copies().map(|n| n as f64 / frames);
        let [uav_barriers, uav_barriers_skipped] = barriers::take().map(|n| n as f64 / frames);
        let indirect = crate::list::take_indirect() as f64 / frames;
        let heap_sync = crate::descriptor::take_synced(frames);
        // The title's threads spend `cpu` and `waited` in submissions; the
        // GPU and the copying back run beside them for the rest.
        let outside_ms = outside(ms, cpu + waited);
        let overlap_ms = overlapped(gpu, back_ms, waited);
        let longest_frame = std::mem::take(&mut self.longest).as_secs_f64() * 1000.0;
        let title = std::mem::replace(
            &mut *TITLE.lock().unwrap_or_else(|e| e.into_inner()),
            Submissions::new(),
        )
        .per_frame(frames);
        let [
            (gpu_copies, gpu_copy_mb),
            (gpu_writes, _),
            (cpu_copies, cpu_copy_mb),
        ] = MOVED.each_ref().map(|[count, bytes]| {
            let [count, bytes] = [count, bytes].map(|c| c.swap(0, Ordering::Relaxed) as f64);
            (count / frames, bytes / 1e6 / frames)
        });
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        #[cfg(feature = "diagnostics")]
        let waits = WAITS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take(frames, 8);
        #[cfg(feature = "diagnostics")]
        let meshes = crate::meshstat::take();
        #[cfg(feature = "diagnostics")]
        twins::stale::frames(frames);
        if self.logged.elapsed() >= line_every() {
            self.logged = std::time::Instant::now();
            crate::loopstat::line();
            #[cfg(feature = "diagnostics")]
            crate::list::cuts::log();
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                pipelines = crate::pipeline::host::BOUNDED_PIPELINES.load(Ordering::Relaxed),
                lists = crate::list::BOUNDED_LISTS.load(Ordering::Relaxed),
                "title depth bounds"
            );
            tracing::info!(
                "{ab}{fps:.1} fps, {ms:.1} ms/frame ({cpu:.3} preparing: copies {copy_ms:.3} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.3} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB; {waited:.1} waiting for them \
                 ({at_ends:.1} at flips and presents), {overlap_ms:.1} overlapped; {outside_ms:.1} \
                 outside submissions; frames in flight {ahead}, the longest frame \
                 {longest_frame:.0} ms), \
                 {submissions:.1} submissions/frame of {lists:.1} lists, the \
                 longest {longest:.1} ms ({longest_gpu:.1} on the GPU, {longest_lists} lists), \
                 buffer copies {gpu_copies:.0} on the GPU {gpu_copy_mb:.1} MB and \
                 {cpu_copies:.0} on the CPU {cpu_copy_mb:.1} MB, {gpu_writes:.0} in-list writes \
                 on the GPU, {cbv_copies:.1} GPU CBV copies/frame ({cbv_hits:.1} cache \
                 hits/frame, {cbv_flushes:.1} of them behind an unflushed write), \
                 {draws:.0} draws/frame, dropped {dropped:.0} without a host \
                 pipeline ({making} being made) and {indirect:.0} indirect",
                submissions = title.submissions,
                lists = title.lists,
                longest = title.longest_ms,
                longest_gpu = title.longest_gpu_ms,
                longest_lists = title.longest_lists,
                making = crate::pipeline::making()
            );
            tracing::info!("snapshots per frame: {snapshot_ms:.3} ms");
            tracing::info!(
                "UAV barriers per frame for the copy paths: {uav_barriers:.1} emitted \
                 ({uav_barriers_skipped:.1} skipped, none pending or already ordered)"
            );
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                calls = SPLITS[0].load(Ordering::Relaxed),
                waits = SPLITS[1].load(Ordering::Relaxed),
                wait_us = SPLITS[2].load(Ordering::Relaxed),
                "submission split totals"
            );
            tracing::info!("guards and write watch per frame: {watch_ms:.3} ms");
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "GUARDS contention outside preparation per frame: {guard_wait_ms:.3} ms"
            );
            let merged = work.merged_fills as f64 / frames;
            tracing::info!("fills per frame: {fill_ms:.3} ms, {fill_mb:.2} MB, {merged:.2} merged");
            let steps = work.steps.iter().sum::<u64>() as f64 / frames;
            let [
                copies,
                fills,
                refreshes,
                runs,
                hosts,
                writes,
                gpu_copies,
                words,
                textures,
            ] = work.steps.map(|count| count as f64 / frames);
            tracing::info!(
                "steps per frame: {steps:.1} ({copies:.1} copy, {fills:.1} fill, {refreshes:.1} refresh, \
                 {runs:.1} run, {hosts:.1} host, {writes:.1} GPU write, {gpu_copies:.1} GPU copy, \
                 {words:.1} GPU word, {textures:.1} texture), {steps_ms:.3} ms in remaining step work, \
                 {other_ms:.3} ms in other preparation"
            );
            heap_sync.log();
            crate::descriptor::host::log_picked_frame(frames);
            #[cfg(feature = "diagnostics")]
            crate::indirect::log_counts();
            #[cfg(feature = "diagnostics")]
            twins::stale::log();
            crate::device::log_frame();
            crate::streamline::line(frames);
            if let Some(pools) = buffers::summary() {
                tracing::info!("buffer heaps: {pools}");
            }
            if let Some(host) = host() {
                log_memory(&host.device);
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                if !waits.is_empty() {
                    tracing::info!(
                        "waiting for submissions, by where it was asked: {}",
                        waits.join("; ")
                    );
                }
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
                crate::meshstat::log(meshes, frames);
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | XTP {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("xtp-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black: with
    /// frames in flight, whether the frame before it was (this one's copy
    /// runs later; `XTP_FRAMES_IN_FLIGHT=0` reports each frame at its own
    /// present).
    ///
    /// The frame presented last is finished first ([`Host::flip`]): its
    /// copy list, back buffer and probe are free then. Then every
    /// submission is finished before returning, unless frames in flight
    /// let this one run on while the title prepares the next; a captured
    /// frame is finished, to be read back.
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_with_planes(texture, state, frame, None)
    }

    pub(crate) fn present_with_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        frame: u64,
        overlay: Option<(&ID3D12Resource, u32)>,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // The back buffers may not be in use.
            self.drain();
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            // SAFETY: no back buffer is held; every submission has finished.
            let resized = unsafe {
                p.swap_chain.ResizeBuffers(
                    BUFFERS,
                    width,
                    height,
                    format,
                    p.present_mode.swap_chain_flags(),
                )
            };
            match resized {
                Ok(()) => (p.width, p.height, p.format) = (width, height, format),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state as i32);
        let ahead = frames::ahead();
        self.flip();
        // The frame before's probe: its copy has run.
        #[cfg(feature = "diagnostics")]
        let before = p.probe.take().map(|b| crate::capture::black(&b));
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            p.copy.reset();
            let list = &p.copy.list;
            list.ResourceBarrier(&[
                transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ),
            ]);
            list.CopyResource(&back, texture);
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| crate::capture::read_back(&self.device, list, texture))
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = crate::capture::probe(&self.device, list, texture);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            list.ResourceBarrier(&[
                transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ),
            ]);
            crate::streamline::fsr::before_present(
                self,
                &p.swap_chain,
                list,
                [width, height],
                format,
                (texture, state.0 as u32),
                overlay.is_some(),
            );
            // XTP_SHADER_LOOP_COUNT: the frame's counters, copied after its lists.
            crate::loopstat::record(self, list);
            p.copy.close();
            self.execute(&[&p.copy]);
            // XTP_SHADER_LOOP_COUNT: the frame's stopped lanes, once its
            // submissions have finished.
            crate::loopstat::presented(self, frame);
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state.0 as u32),
                    overlay,
                    size: [width, height],
                },
            );
            let _ = p
                .present_mode
                .present(frame, |flags| p.swap_chain.Present(0, flags));
            crate::streamline::present_ends(presenting);
            // A captured frame is finished, to be read back; its probe is
            // still read at the next present, as every probe with frames
            // in flight (each frame reported once, one present late).
            #[cfg(feature = "diagnostics")]
            let runs_on = ahead && capture.is_none();
            #[cfg(not(feature = "diagnostics"))]
            let runs_on = ahead;
            self.presented(&p.copy, runs_on);
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(if ahead {
                p.probe = probe;
                before.unwrap_or(false)
            } else {
                probe.is_some_and(|b| crate::capture::black(&b))
            });
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let present_mode = PresentMode::new(tearing(&factory));
            tracing::info!(
                tearing = present_mode.swap_chain_tearing,
                "swap chain: allow tearing presents when supported (XTP_TEARING=0: off)"
            );
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: present_mode.swap_chain_flags().0 as u32,
                ..Default::default()
            };
            let swap_chain = if let Some((proxy_factory, proxy_queue)) =
                crate::streamline::swap_chain_factory(&factory)
            {
                match proxy_factory
                    .CreateSwapChainForHwnd(&proxy_queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
                {
                    Ok(s) => {
                        crate::streamline::swap_chain_made(true, None);
                        s
                    }
                    Err(e) => {
                        crate::streamline::swap_chain_made(false, Some(&e));
                        factory
                            .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                            .cast::<IDXGISwapChain3>()?
                    }
                }
            } else if let Some(fsr_sc) =
                crate::streamline::fsr::swap_chain(&factory, &self.queue, hwnd, &desc)
            {
                fsr_sc
            } else {
                let s = factory
                    .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                    .cast::<IDXGISwapChain3>()?;
                crate::streamline::present_hooked(s)
            };
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                hwnd,
                meter: Meter::new(),
                present_mode,
                #[cfg(feature = "diagnostics")]
                probe: None,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly), zeroed. Placed
    /// in a heap reserved ahead ([`buffers`]), else committed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(placed) = buffers::buffer(buffers::Kind::System, size) {
            return Some(placed);
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let mut make = || unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        let mut made = make();
        if let Err(ref e) = made
            && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY
        {
            pressure::note_allocation_error(e);
            if pressure::enabled() {
                // As [`Host::upload_buffer`]: reclaim and try once more.
                emergency_reclaim();
                // SAFETY: as above, a second plain creation and mapping.
                made = make();
            }
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `XTP_D3D12_DRED`).
fn last_notes(runs: &[Recorded]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = &r.notes;
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!(
                    "; list {i} of {}, of its {}: {n}",
                    runs.len(),
                    notes.len()
                ));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    markers: &[(u32, String)],
    done: usize,
) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done]
        .iter()
        .rposition(barrier)
        .map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    for i in from..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    // DRED's count may lag the GPU (xcl#1592: a fault in the second of two
    // dispatches left the first not done): the next noted commands too.
    let after: Vec<String> = (to..history.len().saturating_sub(1))
        .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
        .filter_map(|m| {
            let (_, note) = markers.iter().find(|(at, _)| *at as usize == m)?;
            Some(format!(
                "command {} (op {}): {note}",
                m + 1,
                history[m + 1].0
            ))
        })
        .take(3)
        .collect();
    if !after.is_empty() {
        text.push_str(&format!(
            "; after them (the count may lag the GPU): {}",
            after.join("; ")
        ));
    }
    text
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
pub(crate) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// An unordered access barrier scoped to `resource` alone.
pub(crate) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// The copy paths' UAV barriers since the last frame line: ones emitted
/// (global ones and ones scoped to the buffer they order), and ones
/// skipped: global ones because the list had no pending un-barriered
/// shader writes ([`HostList::uav_dirty`]), so nothing was left for them
/// to order, or scoped ones the buffer had already taken
/// ([`HostList::take_copy_uav_barrier`]). A
/// mirror of every list's own counts ([`HostList::barrier_recorded`]): the
/// tests read a list's own, which other tests' lists do not touch.
pub(crate) mod barriers {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static EMITTED: AtomicU64 = AtomicU64::new(0);
    static SKIPPED: AtomicU64 = AtomicU64::new(0);

    /// Counts a barrier a copy path emitted on some list.
    pub(crate) fn emitted() {
        EMITTED.fetch_add(1, Relaxed);
    }

    /// Counts a global barrier a copy path left out on some list.
    pub(crate) fn skipped() {
        SKIPPED.fetch_add(1, Relaxed);
    }

    /// Emitted and skipped since the last call.
    pub(crate) fn take() -> [u64; 2] {
        [EMITTED.swap(0, Relaxed), SKIPPED.swap(0, Relaxed)]
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("xtp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("XTP");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("XTP"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod batch {
    // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p xtp-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn tearing_env_parses_opt_out() {
        assert!(super::tearing_enabled(None));
        assert!(super::tearing_enabled(Some("1")));
        assert!(super::tearing_enabled(Some("")));
        assert!(!super::tearing_enabled(Some("0")));
        assert!(!super::tearing_enabled(Some(" 0 ")));
    }

    #[test]
    fn tearing_present_falls_back_once_and_preserves_resize_flags() {
        use windows::Win32::Graphics::Dxgi::{
            DXGI_ERROR_INVALID_CALL, DXGI_PRESENT, DXGI_PRESENT_ALLOW_TEARING,
            DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING,
        };
        use windows::core::HRESULT;

        let ok = HRESULT(0);
        let mut mode = super::PresentMode::new(true);
        assert_eq!(mode.swap_chain_flags(), DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);

        let mut calls = Vec::new();
        assert_eq!(
            mode.present(1, |flags| {
                calls.push(flags);
                ok
            }),
            ok
        );
        assert_eq!(calls, [DXGI_PRESENT_ALLOW_TEARING]);

        // First refused tearing present retries immediately with 0 flags and latches off.
        calls.clear();
        assert_eq!(
            mode.present(2, |flags| {
                calls.push(flags);
                if flags == DXGI_PRESENT_ALLOW_TEARING {
                    DXGI_ERROR_INVALID_CALL
                } else {
                    ok
                }
            }),
            ok
        );
        assert_eq!(calls, [DXGI_PRESENT_ALLOW_TEARING, DXGI_PRESENT(0)]);
        assert!(!mode.presents_tearing);
        // ResizeBuffers must keep the original swap-chain creation flags.
        assert_eq!(mode.swap_chain_flags(), DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);

        // Subsequent presents stay on non-tearing mode without retrying tearing.
        calls.clear();
        assert_eq!(
            mode.present(3, |flags| {
                calls.push(flags);
                ok
            }),
            ok
        );
        assert_eq!(calls, [DXGI_PRESENT(0)]);

        let disabled = super::PresentMode::new(false);
        assert_eq!(disabled.swap_chain_flags(), DXGI_SWAP_CHAIN_FLAG(0));
        assert!(!disabled.presents_tearing);
    }

    #[test]
    fn dxgi_factory_tearing_query_runs_cleanly() {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIFactory2,
        };
        // SAFETY: plain DXGI factory creation.
        let factory: IDXGIFactory2 =
            unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.unwrap();
        let _ = super::query_tearing_support(&factory);
    }

    struct RunTimeViewsGuard;

    impl RunTimeViewsGuard {
        fn enable() -> Self {
            crate::descriptor::host::RUN_TIME_VIEWS_TEST.set(Some(true));
            Self
        }
    }

    impl Drop for RunTimeViewsGuard {
        fn drop(&mut self) {
            crate::descriptor::host::RUN_TIME_VIEWS_TEST.set(None);
        }
    }

    fn make_picked(
        writing: bool,
    ) -> (
        crate::testgpu::TitleBuffer,
        Arc<crate::descriptor::host::Picked>,
    ) {
        let buf = crate::testgpu::TitleBuffer::new(1 << 12);
        let heap =
            crate::descriptor::host::HostHeap::new_with(false, 8, true).expect("a host view heap");
        let slots = vec![0u64; 8 * 4];
        let slot_addr = slots.as_ptr() as u64;
        let mut w = [0u32; 10];
        w[0] = 0;
        w[1] = 1;
        if writing {
            w[2] = 0;
            w[4] = 16;
            w[5] = 16;
            w[8] = 0;
            crate::descriptor::create_uav(
                std::ptr::null(),
                buf.resource(),
                std::ptr::null(),
                &w,
                slot_addr,
            );
        } else {
            w[2] = windows::Win32::Graphics::Direct3D12::D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            w[4] = 0;
            w[6] = 16;
            w[7] = 16;
            w[8] = 0;
            crate::descriptor::create_srv(std::ptr::null(), buf.resource(), &w, slot_addr);
        }
        heap.mirror(0, slot_addr, false);
        let picked = heap.picked_spans(slot_addr).expect("a listing");
        (buf, picked)
    }

    #[test]
    fn texture_steps_batch_across_refresh_fill_and_read_only_picked() {
        let Some(gpu) = crate::testgpu::device("host::batch::texture_steps_batch_across_read_only")
        else {
            return;
        };
        let _views = RunTimeViewsGuard::enable();
        let (r0, s0) = crate::texture::tests::test_staging_4x4(0x11);
        let (r1, s1) = crate::texture::tests::test_staging_4x4(0x22);
        let (r2, s2) = crate::texture::tests::test_staging_4x4(0x33);
        let (r3, s3) = crate::texture::tests::test_staging_4x4(0x44);

        let buf = crate::testgpu::TitleBuffer::new(256);
        buf.set_words(|w| 0x1000 + w as u32);
        let shadow = buf.shadow();
        let (picked_buf, picked_ro) = make_picked(false);

        let fill_src = vec![0x7au8; 32];
        let mut fill_dst = vec![0u8; 32];

        let list = gpu.host().new_list().unwrap();
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));

        let stages = [s0.clone(), s1.clone(), s2.clone(), s3.clone()];
        let o0 = order.clone();
        let all = stages.clone();
        list.defer_texture_with(s0.clone(), move || {
            // Because read-only steps do not flush `texture_runs`, every
            // texture in the batch has already been refreshed when the first
            // post-refresh callback executes.
            for stage in &all {
                assert_eq!(crate::texture::tests::staging_written_count(stage), 1);
            }
            o0.lock().unwrap_or_else(|e| e.into_inner()).push(0);
        });
        list.defer_refresh(&shadow, buf.address() as usize, 32);
        list.defer_fill(fill_dst.as_mut_ptr(), fill_src.as_ptr(), 16);

        let o1 = order.clone();
        list.defer_texture_with(s1.clone(), move || {
            o1.lock().unwrap_or_else(|e| e.into_inner()).push(1);
        });

        let mut picked_use = crate::descriptor::host::PickedUse::default();
        picked_use.defer(&list, &picked_ro, false);

        let o2 = order.clone();
        list.defer_texture_with(s2.clone(), move || {
            o2.lock().unwrap_or_else(|e| e.into_inner()).push(2);
        });
        list.defer_refresh(&shadow, buf.address() as usize + 64, 32);
        // SAFETY: second 16-byte slice of `fill_dst`/`fill_src`.
        list.defer_fill(
            unsafe { fill_dst.as_mut_ptr().add(16) },
            unsafe { fill_src.as_ptr().add(16) },
            16,
        );

        let o3 = order.clone();
        list.defer_texture_with(s3.clone(), move || {
            o3.lock().unwrap_or_else(|e| e.into_inner()).push(3);
        });

        let mut batch = Batch {
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        list.run_deferred_with(&mut batch, true);

        assert_eq!(batch.texture_batches, 1, "expected one combined wide flush");
        assert_eq!(
            *order.lock().unwrap_or_else(|e| e.into_inner()),
            [0, 1, 2, 3]
        );
        assert_eq!(fill_dst, fill_src);
        assert_eq!(batch.scratch.refreshes.len(), 3);
        for (stage, byte) in [(&s0, 0x11), (&s1, 0x22), (&s2, 0x33), (&s3, 0x44)] {
            assert_eq!(crate::texture::tests::staging_first_row(stage), [byte; 16]);
        }

        drop(picked_buf);
        for r in [r0, r1, r2, r3] {
            crate::texture::tests::test_release(r);
        }
    }

    #[test]
    fn mutating_steps_flush_texture_runs_before_mutation() {
        let Some(gpu) = crate::testgpu::device("host::batch::mutating_steps_flush_texture_runs")
        else {
            return;
        };
        let _views = RunTimeViewsGuard::enable();
        let seen_before = Arc::new(std::sync::Mutex::new(Vec::new()));

        // 1. `Step::Copy` flushes pending textures BEFORE overwriting title memory.
        {
            let (r0, s0) = crate::texture::tests::test_staging_4x4(0x11);
            let (from, to) = s0.range();
            let len = to - from;
            let new_bytes = vec![0xAAu8; len];
            let list = gpu.host().new_list().unwrap();
            let s0_first = s0.clone();
            let sb = seen_before.clone();
            list.defer_texture_with(s0.clone(), move || {
                sb.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(crate::texture::tests::staging_first_row(&s0_first)[0]);
            });
            list.defer_copy(from as *mut u8, new_bytes.as_ptr(), len);
            list.defer_texture_with(s0.clone(), || {});
            let mut batch = Batch {
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            list.run_deferred_with(&mut batch, true);
            assert_eq!(batch.texture_batches, 2);
            assert_eq!(
                *seen_before.lock().unwrap_or_else(|e| e.into_inner()),
                [0x11],
                "Step::Copy must flush s0 before mutating its memory"
            );
            assert_eq!(crate::texture::tests::staging_first_row(&s0), [0xAA; 16]);
            crate::texture::tests::test_release(r0);
        }

        // 2. `Step::Run` flushes pending textures BEFORE running its mutating callback.
        {
            let (r0, s0) = crate::texture::tests::test_staging_4x4(0x22);
            let (from, to) = s0.range();
            let len = to - from;
            let list = gpu.host().new_list().unwrap();
            let s0_check = s0.clone();
            list.defer_texture_with(s0.clone(), || {});
            list.defer((from, len), (0, 0), move || {
                assert_eq!(crate::texture::tests::staging_written_count(&s0_check), 1);
                assert_eq!(
                    crate::texture::tests::staging_first_row(&s0_check),
                    [0x22; 16]
                );
                // SAFETY: `from..from + len` is `s0`'s live title memory.
                unsafe { (from as *mut u8).write_bytes(0xBB, len) };
            });
            list.defer_texture_with(s0.clone(), || {});
            let mut batch = Batch {
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            list.run_deferred_with(&mut batch, true);
            assert_eq!(batch.texture_batches, 2);
            assert_eq!(crate::texture::tests::staging_first_row(&s0), [0xBB; 16]);
            crate::texture::tests::test_release(r0);
        }

        // 3. `Step::Host` flushes pending textures BEFORE running its callback.
        {
            let (r0, s0) = crate::texture::tests::test_staging_4x4(0x33);
            let (r1, s1) = crate::texture::tests::test_staging_4x4(0x44);
            let list = gpu.host().new_list().unwrap();
            let s0_check = s0.clone();
            let s1_check = s1.clone();
            list.defer_texture_with(s0.clone(), || {});
            list.defer_host((0, 0), move || {
                assert_eq!(crate::texture::tests::staging_written_count(&s0_check), 1);
                assert_eq!(crate::texture::tests::staging_written_count(&s1_check), 0);
            });
            list.defer_texture_with(s1.clone(), || {});
            let mut batch = Batch {
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            list.run_deferred_with(&mut batch, true);
            assert_eq!(batch.texture_batches, 2);
            crate::texture::tests::test_release(r0);
            crate::texture::tests::test_release(r1);
        }

        // 4. `Step::GpuWrite` flushes pending textures BEFORE recording the GPU write.
        {
            let (r0, s0) = crate::texture::tests::test_staging_4x4(0x55);
            let (r1, s1) = crate::texture::tests::test_staging_4x4(0x66);
            let buf = crate::testgpu::TitleBuffer::new(256);
            let shadow = buf.shadow();
            let list = gpu.host().new_list().unwrap();
            let s0_first = s0.clone();
            let s1_first = s1.clone();
            list.defer_texture_with(s0.clone(), move || {
                assert_eq!(crate::texture::tests::staging_written_count(&s0_first), 1);
                assert_eq!(crate::texture::tests::staging_written_count(&s1_first), 0);
            });
            shadow.gpu_writes(&list, buf.address(), 64);
            list.defer_texture_with(s1.clone(), || {});
            let mut batch = Batch {
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            list.run_deferred_with(&mut batch, true);
            assert_eq!(batch.texture_batches, 2);
            crate::texture::tests::test_release(r0);
            crate::texture::tests::test_release(r1);
        }

        // 5. `Step::Picked` with non-empty `writes` flushes pending textures BEFORE
        // declaring GPU writes.
        {
            let (r0, s0) = crate::texture::tests::test_staging_4x4(0x77);
            let (r1, s1) = crate::texture::tests::test_staging_4x4(0x88);
            let (picked_buf, picked_rw) = make_picked(true);
            let list = gpu.host().new_list().unwrap();
            let s0_first = s0.clone();
            let s1_first = s1.clone();
            list.defer_texture_with(s0.clone(), move || {
                assert_eq!(crate::texture::tests::staging_written_count(&s0_first), 1);
                assert_eq!(crate::texture::tests::staging_written_count(&s1_first), 0);
            });
            let mut picked_use = crate::descriptor::host::PickedUse::default();
            picked_use.defer(&list, &picked_rw, true);
            list.defer_texture_with(s1.clone(), || {});
            let mut batch = Batch {
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            list.run_deferred_with(&mut batch, true);
            assert_eq!(batch.texture_batches, 2);
            drop(picked_buf);
            crate::texture::tests::test_release(r0);
            crate::texture::tests::test_release(r1);
        }
    }

    #[test]
    fn batch_read_conflict_checks_exact_range_not_double_address() {
        let Some(gpu) = crate::testgpu::device("host::batch::read_conflict_range") else {
            return;
        };
        let addr = 0x1000_0000usize;
        let len = 0x1000usize;
        let write_at = addr + crate::watch::PAGE * 4;
        let mut touches = super::Touches::default();
        touches.shaders.push((1, write_at, write_at + len));
        gpu.host().timeline.push(
            0,
            touches,
            super::Pending {
                lists: Vec::new(),
                recorded: Vec::new(),
                submission: 0,
                copied: Vec::new(),
                back: Vec::new(),
                texture_backs: Vec::new(),
                writes: Vec::new(),
                submitted: std::time::Instant::now(),
                preparing: std::time::Duration::ZERO,
                title: None,
                fence: 0,
            },
        );
        let mut batch = Batch {
            host: Some(gpu.host()),
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        assert_eq!(batch.read_conflict(addr, len), None);
        assert_eq!(batch.read_conflict(write_at, len), Some(0));
        gpu.host().timeline.finish(0, |_| {});
    }

    #[test]
    fn batch_coalesces_consecutive_gpu_writes_and_flushes_overlapping_refreshes() {
        let Some(gpu) = crate::testgpu::device("host::batch::coalesce_gpu_writes") else {
            return;
        };
        let buf = crate::testgpu::TitleBuffer::new(256);
        let shadow = buf.shadow();
        let list = gpu.host().new_list().unwrap();
        // Queue a refresh, then interleaved/overlapping GpuWrites on the same shadow.
        list.defer_refresh(&shadow, buf.address() as usize, 128);
        shadow.gpu_writes(&list, buf.address(), 64);
        shadow.gpu_writes(&list, buf.address() + 64, 64);
        shadow.gpu_writes(&list, buf.address() + 32, 64);

        let mut batch = Batch {
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        list.run_deferred_with(&mut batch, true);
        assert!(batch.scratch.refreshes.is_empty());
        assert!(batch.scratch.gpu_writes.is_empty());
    }

    #[test]
    fn batch_hazard_refines_page_conflict_to_exact_range() {
        // In a process of its own: an earlier test's completion thread would
        // finish the submission pushed here (the fence is past it) between
        // the page answer and its exact refinement.
        let test = "host::batch::batch_hazard_refines_page_conflict_to_exact_range";
        crate::shadow::tests::alone(test, || {
            let Some(gpu) = crate::testgpu::device("host::batch::hazard_exact_range") else {
                return;
            };
            let page = crate::watch::PAGE;
            let addr = 0x2000_0000usize;
            let write_at = addr + 0x1000;
            let mut touches = super::Touches::default();
            touches.shaders.push((1, write_at, write_at + 0x400));
            gpu.host().timeline.push(
                1,
                touches,
                super::Pending {
                    lists: Vec::new(),
                    recorded: Vec::new(),
                    submission: 1,
                    copied: Vec::new(),
                    back: Vec::new(),
                    texture_backs: Vec::new(),
                    writes: Vec::new(),
                    submitted: std::time::Instant::now(),
                    preparing: std::time::Duration::ZERO,
                    title: None,
                    fence: 0,
                },
            );
            let mut batch = Batch {
                host: Some(gpu.host()),
                submission: crate::shadow::submission(),
                ..Batch::default()
            };
            // Same 64 KiB page as `write_at`, but disjoint byte range: no wait.
            assert_eq!(batch.hazard(addr, 0x100, false), None);
            assert_eq!(batch.hazard(addr + page - 0x100, 0x100, false), None);
            // Overlapping byte range still reports the in-flight submission.
            assert_eq!(batch.hazard(write_at + 0x200, 0x100, false), Some(1));
            gpu.host().timeline.finish(1, |_| {});
        });
    }

    #[test]
    fn batch_keeps_fills_and_gpu_writes_batched_across_refreshes() {
        let Some(gpu) = crate::testgpu::device("host::batch::fills_and_writes_batched") else {
            return;
        };
        let buf = crate::testgpu::TitleBuffer::new(256);
        let shadow = buf.shadow();
        let list = gpu.host().new_list().unwrap();
        let src = [0x11u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let mut dst = [0u8; 8];
        let d = dst.as_mut_ptr() as usize;
        let s = src.as_ptr() as usize;

        list.defer_fill_at(d, 0, s, 4);
        shadow.gpu_writes(&list, buf.address(), 64);
        list.defer_refresh(&shadow, buf.address() as usize, 128);
        list.defer_fill_at(d, 4, s + 4, 4);
        shadow.gpu_writes(&list, buf.address() + 64, 64);

        let mut batch = Batch {
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        list.run_deferred_with(&mut batch, true);
        assert_eq!(dst, src);
        assert_eq!(batch.work.fill_bytes, 8);
        assert!(batch.scratch.fills.is_empty());
        assert!(batch.scratch.refreshes.is_empty());
        assert!(batch.scratch.gpu_writes.is_empty());
    }

    /// With zero frame budget left (`room_override = Some(Some(0))`), deferrable
    /// textures are skipped (staying blank, recorded in `deferred_textures`)
    /// while required textures in the same batch still refresh; a later required
    /// step for a previously deferred texture promotes and refreshes it.
    #[test]
    fn deferrable_textures_respect_frame_cap_and_required_draws_promote() {
        let Some(gpu) = crate::testgpu::device("host::batch::deferrable_frame_cap") else {
            return;
        };
        let (r_req, s_req) = crate::texture::tests::test_staging_4x4(0x11);
        let (r_def, s_def) = crate::texture::tests::test_staging_4x4(0x22);
        let (r_promo, s_promo) = crate::texture::tests::test_staging_4x4(0x33);

        // 1. Direct batch flush with zero deferrable room: `s_req` refreshes,
        // `s_def` is deferred (stays blank, tracked in `deferred_textures`).
        let mut batch = Batch {
            submission: crate::shadow::submission(),
            ..Batch::default()
        };
        batch.texture_due(&s_req);
        batch.texture_due(&s_def);
        batch
            .scratch
            .texture_runs
            .push((s_req.clone(), r_req as usize, false));
        batch.scratch.texture_runs.push((s_def.clone(), 0, true));
        let mut decisions: Vec<&dyn Fn()> = Vec::new();
        batch.refresh_textures_with_room(&mut decisions, Some(Some(0)));
        assert!(!s_req.is_blank(), "required texture must refresh");
        assert_eq!(crate::texture::tests::staging_first_row(&s_req), [0x11; 16]);
        assert!(s_def.is_blank(), "deferrable texture skipped at zero room");
        assert!(
            batch
                .scratch
                .deferred_textures
                .contains(&(Arc::as_ptr(&s_def) as usize))
        );

        // 2. A later required step in the same submission promotes `s_def` out
        // of `deferred_textures` and refreshes it synchronously.
        let list = gpu.host().new_list().unwrap();
        list.defer_texture_deferrable(s_promo.clone(), 0, true, || {});
        list.defer_texture_deferrable(s_promo.clone(), r_promo as usize, false, || {});
        list.defer_texture_deferrable(s_def.clone(), r_def as usize, false, || {});
        list.run_deferred_with(&mut batch, true);
        assert!(
            !s_promo.is_blank(),
            "promoted in-batch texture must refresh"
        );
        assert_eq!(
            crate::texture::tests::staging_first_row(&s_promo),
            [0x33; 16]
        );
        assert!(
            !s_def.is_blank(),
            "previously deferred texture must refresh when required later"
        );
        assert_eq!(crate::texture::tests::staging_first_row(&s_def), [0x22; 16]);

        for r in [r_req, r_def, r_promo] {
            crate::texture::tests::test_release(r);
        }
    }
}
