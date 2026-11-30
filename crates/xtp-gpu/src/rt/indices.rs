//! The inputs of a host BLAS build, made by a pass of ours on the GPU,
//! where the build reads them (Codex review 11f27db1, P1-2). A check of
//! title memory when the build is recorded saw another version than the
//! build: the host copy is refreshed at submission, and a copy or a shader
//! of the same submission may write it before the build. So, ordered after
//! every earlier write, the pass makes every input of the build in a
//! buffer of the build's own (`indices.hlsl`):
//!
//! - each indexed geometry's indices, as 32-bit ones: copied from 16-bit
//!   or 32-bit indices, or decoded from the console builder's
//!   meshlet-packed ones ([`console`]). One past the geometry's vertices,
//!   or a packed part outside the bytes recorded for it, raises the
//!   build's flag, and then every index of the build becomes 0: degenerate
//!   triangles, which give no intersection, so the build takes none of
//!   them, and the refusal is logged once the submission has run
//!   ([`Check`]);
//! - each geometry's vertices: decoded from the console builder's
//!   quantized ones to `R32G32B32_FLOAT` positions, or copied;
//! - each geometry's transform, copied.
//!
//! The pass reads the title's copies as UAVs, as the instance rewrite does
//! (`instances::rewrite`): a shader of the title that wrote one earlier in
//! the submission left it promoted to that state, which a shader resource
//! read may not take (Codex review dcc6e70a, P1-1). It then returns them to
//! the common state, as the title's later work and the next pass take
//! them; the build reads only the pass's buffer, so no title copy is left
//! in a read state the next pass could not read as a UAV.
//!
//! shortcut: a refused build still takes the triangles of its geometries
//! without indices; only the indexed ones are left out.
//!
//! shortcut: a title copy a draw of the same submission read before the
//! pass is promoted to a read state, which a UAV read may not take; the
//! debug layer may report it (the instance rewrite shares it).

use super::*;
use windows::core::s;

/// How the pass makes one input of a build (`kind` in `indices.hlsl`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Kind {
    /// 16-bit indices, made 32-bit.
    Narrow,
    /// 32-bit indices.
    Wide,
    /// The console builder's meshlet-packed indices ([`console`]): the
    /// pass reads `limit` bytes of the window at most, and `flip` swaps
    /// each triangle's first and third corners.
    Packed { limit: u32, flip: bool },
    /// The console builder's quantized vertices ([`console`]), the window
    /// at their header, `stride` bytes apart: decoded to float3 positions.
    Quantized { stride: u32 },
    /// Words copied as they are.
    Words,
}

impl Kind {
    fn code(self) -> u32 {
        match self {
            Kind::Narrow => 0,
            Kind::Wide => 1,
            Kind::Packed { .. } => 2,
            Kind::Quantized { .. } => 3,
            Kind::Words => 4,
        }
    }
}

/// What a made input is to its geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Input {
    /// Its indices, as 32-bit ones.
    Indices,
    /// Its vertices, in `format`, `stride` bytes apart, the first `skew`
    /// bytes into the made copy (copied 2-byte aligned vertices start
    /// inside a word).
    Vertices {
        format: DXGI_FORMAT,
        stride: u64,
        skew: u32,
    },
    /// Its transform.
    Transform,
}

/// One input of a build, as the pass makes it.
pub(super) struct Job {
    /// Which geometry of the build.
    pub(super) geometry: usize,
    pub(super) input: Input,
    pub(super) kind: Kind,
    /// The title's host copy that holds the window.
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    /// The window's first byte, a host address: a 16-bit index's, or a
    /// word's.
    pub(super) source: u64,
    /// The indices, vertices or words it makes.
    pub(super) count: u32,
    /// Indices: the geometry's vertex count, which they must be below.
    pub(super) vertices: u32,
}

impl Job {
    /// The bytes it makes.
    pub(super) fn bytes(&self) -> u64 {
        let each = match self.kind {
            Kind::Quantized { .. } => 12,
            _ => 4,
        };
        u64::from(self.count) * each
    }
}

/// Total output bytes in the pass buffer for one BLAS entry's `jobs`
/// (including its 16-byte flag header), or `None` if `u32` offsets overflow.
pub(super) fn entry_bytes(jobs: &[Job]) -> Option<u64> {
    if jobs.is_empty() {
        return Some(0);
    }
    let mut bytes = 16u64;
    for job in jobs {
        let _ = u32::try_from(bytes).ok()?;
        bytes = bytes.checked_add(job.bytes())?.next_multiple_of(16);
    }
    u32::try_from(bytes).ok()?;
    Some(bytes)
}

/// The root view the pass reads `source` through, 16-byte aligned as a raw
/// view's base must be, and the byte of `source` in it (Codex review
/// dcc6e70a, P1-2).
pub(super) fn view(source: u64) -> (u64, u32) {
    (source & !15, (source & 15) as u32)
}

fn pipeline(device: &ID3D12Device5) -> Option<&'static (ID3D12RootSignature, ID3D12PipelineState)> {
    static PIPELINE: OnceLock<Option<(ID3D12RootSignature, ID3D12PipelineState)>> = OnceLock::new();
    PIPELINE
        .get_or_init(|| {
            instances::compute_pass(device, include_bytes!("indices.hlsl"), s!("rt_indices"))
        })
        .as_ref()
}

/// Thread groups for `count` threads of 64: rows of at most 65,535 groups.
fn groups(count: u32) -> (u32, u32) {
    let groups = count.div_ceil(64);
    (groups.min(65535), groups.div_ceil(65535).max(1))
}

/// The pass's steps (`step` in `indices.hlsl`).
const CLEAR: u32 = 0;
const MAKE: u32 = 1;
const ZERO_IF_FLAGGED: u32 = 2;

/// Clears every indexed entry's flag on each execution. Small or very wide
/// batches can use the existing per-entry path.
fn clear_flags(rec: &Recorder<'_>, built: &ID3D12Resource, offsets: &[u64]) -> Option<()> {
    let count = u32::try_from(offsets.len()).ok()?;
    let bytes = count.checked_mul(4)?;
    if count < 2 || offsets.iter().any(|&at| u32::try_from(at).is_err()) {
        return None;
    }
    static PIPELINE: OnceLock<Option<(ID3D12RootSignature, ID3D12PipelineState)>> = OnceLock::new();
    let (root, pso) = PIPELINE
        .get_or_init(|| {
            instances::compute_pass(
                rec.device,
                include_bytes!("clear_flags.hlsl"),
                s!("rt_clear_flags"),
            )
        })
        .as_ref()?;
    let (table, data) = rec.list.scratch(u64::from(bytes))?;
    let (x, y) = groups(count);
    // SAFETY: the recording keeps the upload table and the allocated UAV.
    // Each offset names a distinct, aligned flag word in `built`.
    unsafe {
        for (i, &at) in offsets.iter().enumerate() {
            data.cast::<u32>().add(i).write(at as u32);
        }
        let c = &rec.commands;
        c.SetComputeRootSignature(root);
        c.SetPipelineState(pso);
        c.SetComputeRoot32BitConstant(0, count, 0);
        c.SetComputeRootShaderResourceView(1, table);
        c.SetComputeRootUnorderedAccessView(2, built.GetGPUVirtualAddress());
        c.Dispatch(x, y, 1);
    }
    Some(())
}

#[test]
fn batch_clear_zeroes_only_indexed_flag_words_on_each_execution() {
    let test = "rt::indices::batch_clear_zeroes_only_indexed_flag_words_on_each_execution";
    let Some(gpu) = crate::testgpu::device(test) else {
        return;
    };
    let list = gpu.new_list().unwrap();
    let device = gpu.device.cast().unwrap();
    let rec = Recorder {
        device: &device,
        commands: list.list.cast().unwrap(),
        list: &list,
    };
    // More than one thread group, with an untouched word next to each flag.
    const FLAGS: usize = 70;
    const BYTES: u64 = FLAGS as u64 * 16;
    let (upload, data) = gpu.upload_buffer(BYTES).unwrap();
    let built = buffer(&rec, BYTES, D3D12_RESOURCE_STATE_COPY_DEST).unwrap();
    let (out, read) = gpu.shared_buffer(BYTES).unwrap();
    let offsets: Vec<_> = (0..FLAGS).map(|i| i as u64 * 16).collect();
    let (dst, uav, src) = (
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // SAFETY: all buffers are live and have at least BYTES bytes.
    unsafe {
        data.write_bytes(0xff, BYTES as usize);
        list.list.CopyBufferRegion(&built, 0, &upload, 0, BYTES);
        list.list
            .ResourceBarrier(&[crate::host::transition(&built, dst, uav)]);
    }
    clear_flags(&rec, &built, &offsets).expect("batch flag clear");
    // SAFETY: the clear leaves built in UAV state and the output is a COMMON buffer.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&built, uav, src)]);
        list.list.CopyBufferRegion(&out, 0, &built, 0, BYTES);
    }
    list.close();
    for _ in 0..2 {
        gpu.execute(&[&list]);
        gpu.drain();
        // SAFETY: the GPU is done writing the mapped output.
        let read = unsafe { std::slice::from_raw_parts(read.cast::<[u32; 4]>(), FLAGS) };
        assert!(
            read.iter()
                .all(|&words| words == [0, u32::MAX, u32::MAX, u32::MAX])
        );
    }
}

/// Patches each geometry's decoded host formats (and non-zero transform
/// placeholder when needed) so `GetRaytracingAccelerationStructurePrebuildInfo`
/// sees the decoded vertex/index formats before `record_batch` sets GPU VAs.
pub(super) fn apply_formats(geometries: &mut [Geometry], jobs: &[Job]) {
    for job in jobs {
        // SAFETY: `triangles` only constructs triangle geometry descriptors.
        let t = unsafe { &mut geometries[job.geometry].Anonymous.Triangles };
        match job.input {
            Input::Indices => t.IndexFormat = DXGI_FORMAT_R32_UINT,
            Input::Vertices { format, stride, .. } => {
                t.VertexFormat = format;
                t.VertexBuffer.StrideInBytes = stride;
            }
            Input::Transform => t.Transform3x4 = 16,
        }
    }
}

/// One BLAS entry in [`record_batch`].
pub(super) struct BatchEntry<'a> {
    pub at: u64,
    pub geometries: &'a mut [Geometry],
    pub jobs: &'a [Job],
}

/// Records, before one BLAS build, what `jobs` make, and points each of
/// their geometries at it. `at` is the BLAS's title address, for the log.
pub(super) fn record(
    rec: &Recorder<'_>,
    title_list: *const Object,
    geometries: &mut [Geometry],
    jobs: &[Job],
    at: u64,
) -> Option<()> {
    record_batch(
        rec,
        title_list,
        &mut [BatchEntry {
            at,
            geometries,
            jobs,
        }],
    )
}

/// Records, in a single pass allocation and shared barrier sequence, what each
/// entry's `jobs` make and patches every entry's `geometries` to its disjoint
/// sub-slice (with an independent flag header per entry).
pub(super) fn record_batch(
    rec: &Recorder<'_>,
    title_list: *const Object,
    entries: &mut [BatchEntry<'_>],
) -> Option<()> {
    if entries.iter().all(|e| e.jobs.is_empty()) {
        return Some(());
    }
    let (root, pso) = pipeline(rec.device)?;
    struct Plan {
        entry_idx: usize,
        entry_base: u64,
        firsts: Vec<u32>,
        indexed: bool,
        flag: Option<(ID3D12Resource, u32)>,
    }
    let mut total_bytes = 0u64;
    #[cfg(feature = "diagnostics")]
    let mut total_jobs = 0usize;
    let mut plans = Vec::new();
    for (entry_idx, entry) in entries.iter().enumerate() {
        if entry.jobs.is_empty() {
            continue;
        }
        let entry_base = total_bytes;
        // The flag word, then each job's output, 16-byte aligned relative to `entry_base`.
        let mut offset = 16u64;
        let firsts = entry
            .jobs
            .iter()
            .map(|job| {
                let first = u32::try_from(offset).ok()?;
                offset = offset.checked_add(job.bytes())?.next_multiple_of(16);
                Some(first)
            })
            .collect::<Option<Vec<u32>>>()?;
        u32::try_from(offset).ok()?;
        total_bytes = total_bytes.checked_add(offset)?;
        #[cfg(feature = "diagnostics")]
        {
            total_jobs += entry.jobs.len();
        }
        let indexed = entry.jobs.iter().any(|job| job.input == Input::Indices);
        plans.push(Plan {
            entry_idx,
            entry_base,
            firsts,
            indexed,
            flag: None,
        });
    }
    let built = evicting(|| buffer(rec, total_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS))?;
    rec.list.keep(&built);
    // Allocate flag readback slots only after all fallible checks/allocations succeed.
    for plan in &mut plans {
        if plan.indexed {
            plan.flag = flag_slot(rec.device);
        }
    }
    // Each title copy the batch reads, once across all entries.
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    for plan in &plans {
        for job in entries[plan.entry_idx].jobs {
            let buffer = &job.shadow.buffer;
            if !sources.iter().any(|s| s.as_raw() == buffer.as_raw()) {
                rec.list.keep(buffer);
                sources.push(buffer);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    rec.list.note_op(|| {
        if plans.len() == 1 {
            format!(
                "host DXR BLAS inputs made for title address {:#x}: {} jobs, {total_bytes} bytes",
                entries[plans[0].entry_idx].at, total_jobs
            )
        } else {
            format!(
                "host DXR BLAS batch inputs made for {} entries: {total_jobs} jobs, {total_bytes} bytes",
                plans.len()
            )
        }
    });
    let any_flags = plans.iter().any(|plan| plan.flag.is_some());
    let flag_offsets: Vec<_> = plans
        .iter()
        .filter(|plan| plan.indexed)
        .map(|plan| plan.entry_base)
        .collect();
    let cleared_together = clear_flags(rec, &built, &flag_offsets).is_some();
    // SAFETY: our pass's root signature and pipeline; every root view lies
    // in a live buffer the list keeps (each window was checked to lie in
    // its title copy, a packed index buffer's within its limit); every entry's
    // flag word and outputs are disjoint within `built`; the buffers are in
    // the states named.
    unsafe {
        let gpu = built.GetGPUVirtualAddress();
        let c = &rec.commands;
        c.SetComputeRootSignature(root);
        c.SetPipelineState(pso);
        // Steps that read no title copy name the entry's own slice of `built`.
        let run = |entry_gpu: u64, job: Option<(&Job, u32)>, step: u32| {
            let Some((job, first)) = job else {
                let constants = [0, 0, 0, 0, 0, step, 0, 0, 0];
                c.SetComputeRoot32BitConstants(0, 9, constants.as_ptr().cast(), 0);
                c.SetComputeRootUnorderedAccessView(1, entry_gpu);
                c.Dispatch(1, 1, 1);
                return;
            };
            let (source, offset) = if step == MAKE {
                view(job.source)
            } else {
                (entry_gpu, 0)
            };
            let (limit, flip, stride) = match job.kind {
                Kind::Packed { limit, flip } => (limit, u32::from(flip), 0),
                Kind::Quantized { stride } => (0, 0, stride),
                _ => (0, 0, 0),
            };
            let constants = [
                job.count,
                job.kind.code(),
                job.vertices,
                first,
                offset,
                step,
                limit,
                flip,
                stride,
            ];
            c.SetComputeRoot32BitConstants(0, 9, constants.as_ptr().cast(), 0);
            c.SetComputeRootUnorderedAccessView(1, source);
            let (x, y) = groups(job.count);
            c.Dispatch(x, y, 1);
        };
        let indexed = !flag_offsets.is_empty();
        if !cleared_together {
            for &at in &flag_offsets {
                let entry_gpu = gpu + at;
                c.SetComputeRootUnorderedAccessView(2, entry_gpu);
                run(entry_gpu, None, CLEAR);
            }
        }
        // Order title writers before reading inputs, and flag resets before
        // any index job updates them. Vertex-only jobs have no flag access.
        if rec.list.take_uav_dirty() {
            c.ResourceBarrier(&[uav_barrier()]);
        } else if indexed {
            c.ResourceBarrier(&[crate::host::uav_barrier_for(&built)]);
        }
        for plan in &plans {
            let entry_gpu = gpu + plan.entry_base;
            c.SetComputeRootUnorderedAccessView(2, entry_gpu);
            for (job, &first) in entries[plan.entry_idx].jobs.iter().zip(&plan.firsts) {
                run(entry_gpu, Some((job, first)), MAKE);
            }
        }
        // Return the title's copies to COMMON. The output either feeds the
        // index fixup in UAV state or goes straight to the BLAS build.
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let output = if indexed {
            crate::host::uav_barrier_for(&built)
        } else {
            crate::host::transition(&built, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, read)
        };
        let mut barriers = Vec::with_capacity(sources.len() + 1);
        barriers.push(output);
        barriers.extend(sources.iter().map(|source| {
            crate::host::transition(
                source,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            )
        }));
        c.ResourceBarrier(&barriers);
        for plan in plans.iter().filter(|plan| plan.indexed) {
            let entry_gpu = gpu + plan.entry_base;
            c.SetComputeRootUnorderedAccessView(2, entry_gpu);
            for (job, &first) in entries[plan.entry_idx].jobs.iter().zip(&plan.firsts) {
                if job.input == Input::Indices {
                    run(entry_gpu, Some((job, first)), ZERO_IF_FLAGGED);
                }
            }
        }
        if any_flags {
            c.ResourceBarrier(&[crate::host::transition(
                &built,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for plan in &plans {
                if let Some((readback, slot)) = &plan.flag {
                    c.CopyBufferRegion(readback, u64::from(*slot) * 4, &built, plan.entry_base, 4);
                }
            }
            c.ResourceBarrier(&[crate::host::transition(
                &built,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                read,
            )]);
        } else if indexed {
            c.ResourceBarrier(&[crate::host::transition(
                &built,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                read,
            )]);
        }
        for plan in &plans {
            let entry = &mut entries[plan.entry_idx];
            let entry_gpu = gpu + plan.entry_base;
            for (job, &first) in entry.jobs.iter().zip(&plan.firsts) {
                let t = &mut entry.geometries[job.geometry].Anonymous.Triangles;
                let made = entry_gpu + u64::from(first);
                match job.input {
                    Input::Indices => {
                        t.IndexFormat = DXGI_FORMAT_R32_UINT;
                        t.IndexBuffer = made;
                    }
                    Input::Vertices {
                        format,
                        stride,
                        skew,
                    } => {
                        t.VertexFormat = format;
                        t.VertexBuffer = D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: made + u64::from(skew),
                            StrideInBytes: stride,
                        };
                    }
                    Input::Transform => t.Transform3x4 = made,
                }
            }
        }
    }
    for plan in plans {
        let entry = &entries[plan.entry_idx];
        decoded(entry.jobs);
        if let Some((_, slot)) = plan.flag {
            // Dropped once the list's submission has run (or the list is reset
            // unsubmitted), which reads the flag.
            let check = Check { slot, at: entry.at };
            rec.list.defer_host((0, 0), move || {
                let _ = &check;
            });
        }
    }
    // Our pass replaced the list's compute root signature and pipeline.
    crate::list::forget_host_bindings(title_list);
    Some(())
}

/// Counts the geometries decoded from the console builder's formats, and
/// logs them at powers of two: what a session decodes.
fn decoded(jobs: &[Job]) {
    static PACKED: AtomicU64 = AtomicU64::new(0);
    static VERTICES: AtomicU64 = AtomicU64::new(0);
    let count = |kind: fn(&Kind) -> bool| jobs.iter().filter(|job| kind(&job.kind)).count() as u64;
    let packed = count(|kind| matches!(kind, Kind::Packed { .. }));
    let quantized = count(|kind| matches!(kind, Kind::Quantized { .. }));
    if packed + quantized == 0 {
        return;
    }
    let before = PACKED.fetch_add(packed, Ordering::Relaxed);
    let before_quantized = VERTICES.fetch_add(quantized, Ordering::Relaxed);
    let (was, now) = (
        before + before_quantized,
        before + before_quantized + packed + quantized,
    );
    if now.ilog2() != was.checked_ilog2().unwrap_or(u32::MAX) {
        tracing::info!(
            packed = before + packed,
            quantized = before_quantized + quantized,
            "host DXR BLAS geometries decoded on the GPU from the console builder's \
             meshlet-packed indices and quantized vertices"
        );
    }
}

/// Flag words the GPU copies the builds' flags into, read back on the CPU.
struct Flags {
    buffer: ID3D12Resource,
    mapped: *mut u32,
    free: Vec<u32>,
}

// SAFETY: the mapping is the buffer's, persistent while it lives.
unsafe impl Send for Flags {}

/// Flags in flight at most; a build past them is still checked, without a
/// log.
const FLAG_SLOTS: u32 = 16384;

static FLAGS: Mutex<Option<Flags>> = Mutex::new(None);

/// A free flag word, zeroed, and its buffer.
fn flag_slot(device: &ID3D12Device5) -> Option<(ID3D12Resource, u32)> {
    let mut flags = FLAGS.lock().unwrap_or_else(|e| e.into_inner());
    if flags.is_none() {
        *flags = make_flags(device);
    }
    let f = flags.as_mut()?;
    let slot = f.free.pop()?;
    // SAFETY: a word of the persistent mapping that no build in flight uses.
    unsafe { f.mapped.add(slot as usize).write_volatile(0) };
    Some((f.buffer.clone(), slot))
}

fn make_flags(device: &ID3D12Device5) -> Option<Flags> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(FLAG_SLOTS) * 4,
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
    let mut mapped = std::ptr::null_mut();
    // SAFETY: one read-back buffer in the state its heap requires, mapped
    // whole for as long as it lives.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        buffer.Map(0, None, Some(&mut mapped)).ok()?;
        crate::host::name(&buffer, || "host DXR index check flags".into());
        Some(Flags {
            buffer,
            mapped: mapped.cast(),
            free: (0..FLAG_SLOTS).rev().collect(),
        })
    }
}

/// The flag bits (`indices.hlsl`): an index past its vertices; a part of
/// a packed index buffer outside the bytes recorded for it.
const PAST_VERTICES: u32 = 1;
const OUTSIDE: u32 = 2;

/// A build's flag word, read once its submission has run: raised, the
/// build was refused on the GPU.
struct Check {
    slot: u32,
    at: u64,
}

impl Drop for Check {
    fn drop(&mut self) {
        let raised = {
            let mut flags = FLAGS.lock().unwrap_or_else(|e| e.into_inner());
            let Some(f) = flags.as_mut() else {
                return;
            };
            // SAFETY: this check's word of the persistent mapping, which the
            // GPU wrote, if at all, before the submission finished.
            let raised = unsafe { f.mapped.add(self.slot as usize).read_volatile() };
            f.free.push(self.slot);
            raised
        };
        if raised != 0 {
            refused_on_gpu(self.at, raised);
        }
    }
}

/// Logs a BLAS whose indices the GPU refused (counted; at powers of two).
fn refused_on_gpu(at: u64, raised: u32) {
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if refused.is_power_of_two() {
        let why = match (raised & PAST_VERTICES != 0, raised & OUTSIDE != 0) {
            (true, true) => {
                "an index past its vertices, and a part of its meshlet-packed indices \
                 outside the bytes title memory held when the build was recorded"
            }
            (false, true) => {
                "a part of its meshlet-packed indices outside the bytes title memory held \
                 when the build was recorded"
            }
            _ => "an index past its vertices",
        };
        tracing::warn!(
            address = format_args!("{at:#x}"),
            refused,
            "host DXR BLAS input refused on the GPU: {why}, as the build read it; the build \
             took none of its indexed triangles"
        );
    }
}
