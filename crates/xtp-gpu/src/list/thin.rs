//! Opt-in thin command-list recording (`XTP_THIN=1`): title threads append
//! arguments into a stream of `u64` words while worker threads translate those
//! streams onto each list's host command list and draw state.
//!
//! Why: translating tens of thousands of list calls inline on title threads
//! stalls frame production in `outside submissions`. Recording raw call words
//! lets title threads continue immediately; closing hands the remaining words
//! to workers, and `queue::execute` (`wait_all`), `reset`/`Drop` (`abandon`),
//! and `rt` builder calls (`flush`) synchronize cleanly before reading or
//! resetting the underlying host command list.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which buffered calls are handed to the worker pool.
const CHUNK: usize = 1024;

/// Whether thin command-list recording is requested via `XTP_THIN=1`.
pub(crate) fn wanted() -> bool {
    static WANTED: OnceLock<bool> = OnceLock::new();
    *WANTED.get_or_init(|| std::env::var("XTP_THIN").is_ok_and(|v| v.trim() == "1"))
}

/// Whether thin command-list recording is active (requested and a host GPU
/// exists); starts the translation workers on first activation.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && {
            start();
            true
        }
    })
}

/// Recording state owned by a [`super::List`] when `XTP_THIN=1` is active.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.abandon();
    }
}

impl Front {
    /// Drops any buffered un-submitted commands and waits until workers stop
    /// touching this list's host state before `reset` or `Drop`.
    pub(super) fn abandon(&mut self) {
        drain_abandoned_words(&self.words);
        self.words.clear();
        self.closed = true;
        if let Some(recording) = self.recording.take() {
            recording.abandoned.store(true, Release);
            recording.wait_idle();
        }
    }

    /// Starts a fresh thin stream targeting `list` after creation or reset.
    pub(super) fn begin(&mut self, list: This) {
        self.abandon();
        self.recording = Some(Arc::new(Recording::new(list as usize)));
        self.closed = false;
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | ((args.len() as u64) << 16));
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// Appends `op` with word `args` followed by packed byte slices.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            if !blob.is_empty() {
                // SAFETY: newly zero-resized destination slice holds `blob.len()` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        blob.as_ptr(),
                        self.words.as_mut_ptr().add(from).cast(),
                        blob.len(),
                    );
                }
            }
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | (len << 16);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else {
            return;
        };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS)
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }

    fn flush(&mut self) {
        if let Some(recording) = self.recording.clone() {
            self.hand_over();
            recording.wait_idle();
        }
    }
}

/// Begins thin stream recording for a freshly created list when `XTP_THIN=1`.
pub(super) fn begin(list: This) {
    if !list.is_null() && on() {
        front(list).begin(list);
    }
}

/// Flushes any pending worker translation on `list` before direct host-list
/// access (such as raytracing acceleration-structure builds).
pub(crate) fn flush(list: This) {
    if !wanted() || !on() || list.is_null() {
        return;
    }
    front(list).flush();
}

/// Closes any still-open thin streams in `lists` and waits until every
/// command on those lists has been translated before queue submission.
pub(crate) fn wait_all(lists: &[This]) {
    if !wanted() || !on() {
        return;
    }
    let recordings: Vec<Arc<Recording>> = lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            let f = front(l);
            f.recording.as_ref()?;
            if !f.closed {
                f.close();
            }
            f.recording
                .as_ref()
                .filter(|r| !r.done.load(Acquire))
                .cloned()
        })
        .collect();
    for recording in recordings {
        recording.wait();
    }
}

static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Asynchronous translation queue for one active recording of a [`super::List`].
struct Recording {
    inner: Mutex<Inner>,
    done: AtomicBool,
    abandoned: AtomicBool,
    moved: Condvar,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// True from the first enqueue until the worker finishes the final chunk.
    scheduled: bool,
    back: usize,
}

impl Recording {
    fn new(back: usize) -> Self {
        Recording {
            inner: Mutex::new(Inner {
                back,
                ..Inner::default()
            }),
            done: AtomicBool::new(false),
            abandoned: AtomicBool::new(false),
            moved: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done.load(Acquire) {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn wait_idle(&self) {
        let mut inner = held(&self.inner);
        while inner.scheduled {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn run(&self) {
        let mut closed = false;
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    if closed {
                        self.done.store(true, Release);
                    }
                    self.moved.notify_all();
                    return;
                };
                (chunk, inner.back as This)
            };
            closed |= self.translate_on(back, &chunk);
            give_back(chunk);
        }
    }

    fn translate_on(&self, back: This, stream: &[u64]) -> bool {
        #[cfg(not(test))]
        let (_, closed) = translate(back, stream, || self.abandoned.load(Acquire));
        #[cfg(test)]
        let (_, closed) = tests::translate_or_record(back, stream, || self.abandoned.load(Acquire));
        closed
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let chunks = {
            let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut inner.chunks)
        };
        for chunk in chunks {
            drain_abandoned_words(&chunk);
            give_back(chunk);
        }
    }
}

fn give_back(mut stream: Vec<u64>) {
    let mut words = held(&WORDS);
    if words.len() < 1024 && stream.capacity() <= 16 * CHUNK {
        stream.clear();
        words.push(stream);
    }
}

/// Drops any owned [`super::External`] closures left inside an un-translated slice.
fn drain_abandoned_words(stream: &[u64]) {
    let mut i = 0;
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        if op == EXTERNAL && !w.is_empty() {
            // SAFETY: boxed by `put_external` and never freed twice.
            drop(unsafe { Box::from_raw(w[0] as *mut super::External) });
        }
    }
}

fn start() {
    let default_threads =
        std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 8));
    let threads = std::env::var("XTP_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default_threads)
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("xtp-list");
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run()))
                    .is_err()
                {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new()
            .name(format!("xtp-list-{i}"))
            .spawn(worker)
        {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(
        threads,
        "list calls are written down and translated by worker threads (XTP_THIN=1)"
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; D3D12 records each list from one thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = super::depth_bounds, (min: f32, max: f32);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT32 wait32 = crate::queue::wait32, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT64 wait64 = crate::queue::wait64, (address: u64, comparison: u32, reference: u64, flags: u32);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const CLOSE: u64 = after(0);
const BARRIER: u64 = after(1);
const BARRIER_GROUPS: u64 = after(2);
const VIEWPORTS: u64 = after(3);
const SCISSORS: u64 = after(4);
const BLEND_FACTOR: u64 = after(5);
const HEAPS: u64 = after(6);
const INDEX_BUFFER: u64 = after(9);
const VERTEX_BUFFERS: u64 = after(10);
const TARGETS: u64 = after(11);
const CLEAR_RTV: u64 = after(12);
const CLEAR_DSV: u64 = after(13);
const CLEAR_UAV_UINT: u64 = after(14);
const CLEAR_UAV_FLOAT: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const EXTERNAL: u64 = after(17);

// Consecutive root setters only update the list's draw state. Translate a
// run under one state lock, releasing it before any other command.
const GRAPHICS_SIGNATURE: u64 = after(18);
const COMPUTE_SIGNATURE: u64 = after(19);
const GRAPHICS_TABLE: u64 = after(20);
const COMPUTE_TABLE: u64 = after(21);
const GRAPHICS_VIEW: u64 = after(22);
const COMPUTE_VIEW: u64 = after(23);
const GRAPHICS_CONSTANT: u64 = after(24);
const COMPUTE_CONSTANT: u64 = after(25);
const GRAPHICS_CONSTANTS: u64 = after(26);
const COMPUTE_CONSTANTS: u64 = after(27);

macro_rules! root_setters {
    ($($name:ident($($arg:ident: $ty:ty),*) = $op:ident;)*) => {
        $(extern "system" fn $name(this: This, $($arg: $ty),*) {
            front(this).put($op, &[$($arg.word()),*]);
        })*
    };
}

root_setters! {
    graphics_signature(signature: This) = GRAPHICS_SIGNATURE;
    compute_signature(signature: This) = COMPUTE_SIGNATURE;
    graphics_table(slot: u32, handle: u64) = GRAPHICS_TABLE;
    compute_table(slot: u32, handle: u64) = COMPUTE_TABLE;
    graphics_view(slot: u32, address: u64) = GRAPHICS_VIEW;
    compute_view(slot: u32, address: u64) = COMPUTE_VIEW;
    graphics_constant(slot: u32, value: u32, offset: u32) = GRAPHICS_CONSTANT;
    compute_constant(slot: u32, value: u32, offset: u32) = COMPUTE_CONSTANT;
}

fn apply_root(state: &mut crate::draw::State, op: u64, w: &[u64]) {
    let slot = w[0] as u32;
    match op {
        GRAPHICS_SIGNATURE | COMPUTE_SIGNATURE => {
            state.set_root_signature(op == COMPUTE_SIGNATURE, w[0] as This)
        }
        GRAPHICS_TABLE | COMPUTE_TABLE => state.set_table(op == COMPUTE_TABLE, slot, w[1]),
        GRAPHICS_VIEW | COMPUTE_VIEW => state.set_view(op == COMPUTE_VIEW, slot, w[1]),
        GRAPHICS_CONSTANT | COMPUTE_CONSTANT => {
            state.set_constants(op == COMPUTE_CONSTANT, slot, &[w[1] as u32], w[2] as u32)
        }
        GRAPHICS_CONSTANTS | COMPUTE_CONSTANTS => {
            // SAFETY: constants() copied this count of u32s into aligned words.
            let values =
                unsafe { std::slice::from_raw_parts(w[2..].as_ptr().cast(), w[1] as usize) };
            state.set_constants(op == COMPUTE_CONSTANTS, slot, values, (w[0] >> 32) as u32);
        }
        _ => unreachable!(),
    }
}

/// Queues `work` inline in `this`'s thin command stream; returns `Err(work)` if
/// `this` is not recording onto a thin stream.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: title passes `count` contiguous `T` items when non-null.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() {
        std::ptr::null()
    } else {
        w[from..].as_ptr().cast()
    }
}

fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: `from.min(w.len())` stays within or at the end of `w`.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: title RTV/DSV descriptor slots hold at least `size_of::<RtvRecord>()` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<RtvRecord>(),
            );
        }
    }
    words
}

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}

extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    front(this).abandon();
    let hr = super::reset(this, allocator, pipeline);
    if hr == S_OK {
        front(this).begin(this);
    }
    hr
}

extern "system" fn list_reset_x(
    this: This,
    allocator: This,
    pipeline: This,
    _flags: u32,
) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(
            BARRIER,
            &[u64::from(count)],
            &[bytes_of(barriers, count as usize)],
        );
    }
    0
}

extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(
        VIEWPORTS,
        &[u64::from(count)],
        &[bytes_of(items, count as usize)],
    );
}

extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(
        SCISSORS,
        &[u64::from(count)],
        &[bytes_of(items, count as usize)],
    );
}

extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(
        BLEND_FACTOR,
        &[u64::from(given)],
        &[bytes_of(factor, usize::from(given))],
    );
}

extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(
        HEAPS,
        &[u64::from(count)],
        &[bytes_of(items, count as usize)],
    );
}

fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[
            u64::from(slot) | (u64::from(offset) << 32),
            u64::from(count),
        ],
        &[bytes_of(values, count as usize)],
    );
}

extern "system" fn compute_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}

extern "system" fn graphics_constants(
    this: This,
    slot: u32,
    count: u32,
    values: *const u32,
    offset: u32,
) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(
        INDEX_BUFFER,
        &[u64::from(given)],
        &[bytes_of(view, usize::from(given))],
    );
}

extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    let copy_count = if given { count as usize } else { 0 };
    front(this).put_with(
        VERTEX_BUFFERS,
        &[
            u64::from(start) | (u64::from(count) << 32),
            u64::from(given),
        ],
        &[bytes_of(views, copy_count)],
    );
}

extern "system" fn targets(
    this: This,
    count: u32,
    handles: *const u64,
    one_range: i32,
    depth: *const u64,
) {
    let count = if handles.is_null() {
        0
    } else {
        (count as usize).min(8)
    };
    // SAFETY: title passes a DSV handle pointer or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: title passes `count` handles or the first handle in a 128-byte range.
        let handle = unsafe {
            if one_range != 0 {
                *handles + 128 * i as u64
            } else {
                *handles.add(i)
            }
        };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[
            bytes_of(view.as_ptr(), RECORD),
            bytes_of(color, 1),
            bytes_of(rects, count as usize),
        ],
    );
}

extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[
            u64::from(count),
            u64::from(flags) | (u64::from(stencil) << 32),
            Word::word(depth),
        ],
        &[
            bytes_of(view.as_ptr(), RECORD),
            bytes_of(rects, count as usize),
        ],
    );
}

fn put_clear_uav<T>(
    this: This,
    op: u64,
    (gpu, cpu): (u64, u64),
    resource: This,
    values: *const [T; 4],
    count: u32,
    rects: *const Rect,
) {
    if values.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(count), gpu, cpu, resource as u64],
        &[bytes_of(values, 1), bytes_of(rects, count as usize)],
    );
}

extern "system" fn clear_uav_uint(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const Rect,
) {
    put_clear_uav(
        this,
        CLEAR_UAV_UINT,
        (gpu, cpu),
        resource,
        values,
        count,
        rects,
    );
}

extern "system" fn clear_uav_float(
    this: This,
    gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    put_clear_uav(
        this,
        CLEAR_UAV_FLOAT,
        (gpu, cpu),
        resource,
        values,
        count,
        rects,
    );
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[
            u64::from(x) | (u64::from(y) << 32),
            u64::from(z) | (u64::from(boxed) << 32),
        ],
        &[
            bytes_of(dst, 1),
            bytes_of(src, 1),
            bytes_of(source_box, usize::from(boxed)),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == EXTERNAL {
            // SAFETY: boxed once by `put_external`.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            if !skip {
                super::run_external(list, work);
            }
            continue;
        }
        if skip {
            continue;
        }
        if (GRAPHICS_SIGNATURE..=COMPUTE_CONSTANTS).contains(&op) {
            with_state(list, |_, state| {
                apply_root(state, op, w);
                while let Some(&header) = stream.get(i) {
                    let op = header & 0xffff;
                    if calls % 64 == 63 || !(GRAPHICS_SIGNATURE..=COMPUTE_CONSTANTS).contains(&op) {
                        break;
                    }
                    let end = i + 1 + (header >> 16) as usize;
                    apply_root(state, op, &stream[i + 1..end]);
                    i = end;
                    calls += 1;
                }
            });
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => super::barrier_groups(list, n as u32, std::ptr::null()),
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 {
                    at_or(w, 2)
                } else {
                    std::ptr::null()
                };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if (w[1] >> k) & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => super::clear_rtv(
                list,
                w[1..].as_ptr() as u64,
                at_or(w, 1 + RECORD),
                n as u32,
                at(w, 1 + RECORD + 2, n),
            ),
            CLEAR_DSV => super::clear_dsv(
                list,
                w[3..].as_ptr() as u64,
                w[1] as u32,
                Word::unword(w[2]),
                (w[1] >> 32) as u8,
                n as u32,
                at(w, 3 + RECORD, n),
            ),
            CLEAR_UAV_UINT => super::clear_uav_uint(
                list,
                w[1],
                w[2],
                w[3] as This,
                at_or(w, 4),
                n as u32,
                at(w, 6, n),
            ),
            CLEAR_UAV_FLOAT => super::clear_uav_float(
                list,
                w[1],
                w[2],
                w[3] as This,
                at_or(w, 4),
                n as u32,
                at(w, 6, n),
            ),
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// Vtable for a thin-recording command list (`XTP_THIN=1`).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 55] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (33, compute_signature as *const ()),
    (34, graphics_signature as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (53, clear_uav_uint as *const ()),
    (54, clear_uav_float as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait32 as *const ()),
    (72, wait64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (107, depth_bounds as *const ()),
    (127, dispatch_mesh as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static LOG: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static INTERCEPT: AtomicBool = AtomicBool::new(false);

    pub(super) fn translate_or_record(
        back: This,
        stream: &[u64],
        left: impl Fn() -> bool,
    ) -> (u64, bool) {
        if !INTERCEPT.load(Acquire) || !back.is_null() {
            return super::translate(back, stream, left);
        }
        let (mut i, mut calls, mut closed) = (0, 0, false);
        let mut skip = left();
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = &stream[i + 1..i + 1 + len];
            i += 1 + len;
            calls += 1;
            if op == EXTERNAL {
                // SAFETY: boxed once by `put_external`.
                drop(unsafe { Box::from_raw(w[0] as *mut super::External) });
                continue;
            }
            if op == CLOSE {
                closed = true;
            } else if !skip && op == Plain::TOPOLOGY as u64 {
                held(&LOG).push(w[0]);
            }
            skip = left();
        }
        (calls, closed)
    }

    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 9] = [0, 2, 7, 8, 73, 99, 124, 129, 130];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS
                    .iter()
                    .chain(MORE_METHODS.iter())
                    .any(|m| m.0 == slot),
                "slot {slot} is written down and not in base tables"
            );
        }
        let newer = table(true);
        assert_eq!(newer[146], barrier_groups as *const ());
    }

    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(
            COMPUTE_CONSTANTS,
            &[4 | (2 << 32), 3],
            &[bytes_of([7u32, 8, 9].as_ptr(), 3)],
        );
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: written immediately above in this buffer.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: written immediately above in this buffer.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
        f.recording = None;
    }

    #[test]
    fn external_work_is_taken_out_once() {
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_, _| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = super::translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));

        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(super::translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    #[test]
    #[ignore = "microbenchmark, run with XTP_THIN=1 and XTP_TEST_ADAPTER=warp"]
    fn root_run_translation_cost() {
        assert!(on());
        let list = crate::testgpu::TitleList::new();
        let this = list.this();
        for slot in 0..8 {
            graphics_constant(this, slot, 100 + slot, 0);
        }
        let stream = std::mem::take(&mut front(this).words);
        assert_eq!(translate(this, &stream, || false), (8, false));
        let mut samples = [0; 9];
        for sample in &mut samples {
            let start = std::time::Instant::now();
            for _ in 0..100_000 {
                std::hint::black_box(translate(this, std::hint::black_box(&stream), || false));
            }
            *sample = start.elapsed().as_nanos() / 100_000;
        }
        samples.sort_unstable();
        eprintln!(
            "eight thin root setters: {} ns/run (median of nine samples)",
            samples[4]
        );
    }

    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [
            0x5256_5476u64,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
        ];
        let kept = record(slot.as_ptr() as u64);
        std::hint::black_box(&mut slot)[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    #[test]
    fn root_runs_stop_at_external_work_and_abandon_checks() {
        let Some(_gpu) = crate::testgpu::device("root_runs") else {
            return;
        };
        let list = crate::testgpu::TitleList::new();
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        for value in 0..60 {
            f.put(GRAPHICS_CONSTANT, &[2, value, 1]);
        }
        f.put_with(
            COMPUTE_CONSTANTS,
            &[2, 3],
            &[bytes_of([3u32, 5, 7].as_ptr(), 3)],
        );
        let work: super::super::External = Box::new(|_, state| {
            let read = crate::draw::tests::root_constant;
            assert_eq!(read(state, false, 2, 1), 59);
            assert_eq!(read(state, true, 2, 2), 7);
            true
        });
        f.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
        f.put(GRAPHICS_CONSTANT, &[2, 61, 1]);
        f.put(GRAPHICS_CONSTANT, &[2, 62, 1]);
        let stream = std::mem::take(&mut f.words);
        let checked = std::cell::Cell::new(false);
        assert_eq!(
            translate(list.this(), &stream, || checked.replace(true)),
            (64, false)
        );
        with_state(list.this(), |_, state| {
            assert_eq!(crate::draw::tests::root_constant(state, false, 2, 1), 61);
        });
    }

    #[test]
    fn thin_list_translates_and_abandons_in_order() {
        const CHILD: &str = "XTP_THIN_TEST_CHILD";
        let test = "list::thin::tests::thin_list_translates_and_abandons_in_order";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("XTP_THIN", "1")
                .env("XTP_THIN_THREADS", "2")
                .output()
                .unwrap();
            let (stdout, stderr) = (
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "{test} in a process of its own: {stdout}\n{stderr}"
            );
            return;
        }
        assert!(on());
        INTERCEPT.store(true, Release);
        let mut a = Front::default();
        let rec_a = Arc::new(Recording::new(0));
        a.recording = Some(rec_a.clone());
        let expected: Vec<_> = (0..(CHUNK as u64 * 2)).collect();
        for &value in &expected {
            a.put(Plain::TOPOLOGY as u64, &[value]);
        }
        a.close();
        rec_a.wait();
        assert_eq!(*held(&LOG), expected);
        assert!(!held(&rec_a.inner).scheduled);

        // Unsubmitted words cleared cleanly when abandoned before close.
        let mut b = Front::default();
        b.begin(std::ptr::null());
        b.put(Plain::TOPOLOGY as u64, &[9]);
        b.abandon();
        assert!(b.words.is_empty());
        assert_eq!(*held(&LOG), expected);
        INTERCEPT.store(false, Release);
    }

    /// End-to-end WARP GPU test with `XTP_THIN=1` recording real draw-state +
    /// close + submit + reset through the title COM vtable without races.
    #[test]
    fn thin_list_runs_end_to_end_on_warp() {
        const CHILD: &str = "XTP_THIN_WARP_CHILD";
        let test = "list::thin::tests::thin_list_runs_end_to_end_on_warp";
        let Some(_gpu) = crate::testgpu::device(test) else {
            return;
        };
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args([test, "--exact", "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env("XTP_THIN", "1")
                .env("XTP_THIN_THREADS", "2")
                .output()
                .unwrap();
            let (stdout, stderr) = (
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            assert!(
                out.status.success() && stdout.contains("1 passed"),
                "{test} in a process of its own: {stdout}\n{stderr}"
            );
            return;
        }
        let list = crate::testgpu::TitleList::new();
        let this = list.this();
        // SAFETY: `this` is a live `List` created by `TitleList::new()`.
        let vtable = unsafe { *this.cast::<*const *const ()>() };
        // Slot 20: IASetPrimitiveTopology, slot 12: DrawInstanced, slot 9: Close, slot 10: Reset.
        // SAFETY: slot indices match `METHODS` in `list.rs`.
        unsafe {
            let topology: extern "system" fn(This, u32) = std::mem::transmute(*vtable.add(20));
            let draw: extern "system" fn(This, u32, u32, u32, u32) =
                std::mem::transmute(*vtable.add(12));
            let reset: extern "system" fn(This, This, This) -> HRESULT =
                std::mem::transmute(*vtable.add(10));
            topology(this, 4);
            draw(this, 3, 1, 0, 0);
            list.run();
            let dummy_alloc = 0x1000usize as This;
            assert_eq!(reset(this, dummy_alloc, std::ptr::null()), S_OK);
            topology(this, 4);
            list.run();
        }
    }
}
