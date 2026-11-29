//! A DXIL vertex, pixel, compute, mesh or geometry shader under
//! construction: the module, the `dx.op` declarations it calls, its
//! signatures and bound resources, and the metadata and container that wrap
//! it up (SM 6.6, validator 1.6; SM 6.7, validator 1.7, for a pixel shader
//! whose wave operations include its helper lanes).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};
use super::lower::geometry::GsShape;

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;
/// Where the host's runtime stride table is bound: `t0` in this space, a
/// raw buffer of one [`StrideEntry`] per view-heap slot.
pub const STRIDE_SPACE: u32 = 2;
/// Where the host binds the loop-limit counter: `u0` in this space, a root
/// UAV whose first dword counts the lanes of the pipeline that left a loop
/// at XTP's limit or budget (`crate::emit::loop_count`). The host points it
/// at the pipeline's own dword of its counters.
pub const LOOP_COUNTER_SPACE: u32 = 2;

/// What the host writes per view-heap slot in the runtime stride table, for
/// buffers a program reads by element without a stride known when it was
/// translated (the console takes it from the descriptor the title binds).
///
/// The program reads such a buffer through a raw handle, and a raw handle
/// reads a raw view only: over a structured or typed view the hosts
/// disagree (an RTX 5070 reads other dwords than a Radeon or WARP do). So
/// the host makes a raw view of the same bytes in another slot for every
/// structured or typed buffer view, and the entry names it.
///
/// An entry of zeros (and [`StrideEntry::NONE`]) holds no buffer view: the
/// access is not made, a load reads 0 and a store or atomic is dropped, as
/// the console does through a null descriptor. A slot holding a texture,
/// a constant buffer or a null view must never be read through a raw
/// handle (a mismatch the hardware does not survive in general).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StrideEntry {
    /// Bytes per element: 0 for a raw view (the console reads it at the
    /// offset alone), else a multiple of 4 up to [`StrideEntry::MAX_STRIDE`].
    pub stride: u32,
    /// The view-heap slot holding a raw view of the view's bytes (the slot
    /// itself for a raw view); none: no buffer view.
    pub raw_slot: Option<u32>,
    /// Bytes from the start of that raw view to the view's first byte: a
    /// multiple of 4 below 16 ([`RawWindow`]).
    pub bias: u32,
    /// The view's elements (dwords for a raw view). An access is made only
    /// at an element below it, and inside the element: the range checks
    /// the console's descriptor makes.
    pub count: u32,
}

impl StrideEntry {
    /// Bytes per entry in the table: slot `i`'s entry is at `i * BYTES`.
    pub const BYTES: u32 = 8;
    /// The largest stride an entry holds (D3D12's is 2048).
    pub const MAX_STRIDE: u32 = 4 * 1023;
    /// The raw slots an entry can name: 0 to this one less.
    pub const RAW_SLOTS: u32 = 1 << 22;
    /// The most elements an entry holds; more are cut to it.
    pub const MAX_COUNT: u32 = (1 << 30) - 1;
    /// No buffer view in the slot.
    pub const NONE: StrideEntry = StrideEntry {
        stride: 0,
        raw_slot: None,
        bias: 0,
        count: 0,
    };

    /// The entry as one 64-bit word (the host writes it with one store,
    /// so a shader never reads half of an old entry and half of a new one):
    /// the low dword holds the count and the bias over 4 in its top two
    /// bits, the high dword the stride over 4 and the raw slot above it.
    /// None for an entry that cannot be held (a stride off a multiple of 4
    /// or past [`Self::MAX_STRIDE`], a raw slot past [`Self::RAW_SLOTS`],
    /// a bias off a multiple of 4 or past 12); [`Self::NONE`] and an entry
    /// of no element give 0.
    pub fn bits(self) -> Option<u64> {
        let Some(raw) = self.raw_slot.filter(|_| self.count > 0) else {
            return Some(0);
        };
        if !self.stride.is_multiple_of(4)
            || self.stride > Self::MAX_STRIDE
            || raw >= Self::RAW_SLOTS
            || !self.bias.is_multiple_of(4)
            || self.bias > 12
        {
            return None;
        }
        let low = self.count.min(Self::MAX_COUNT) | ((self.bias / 4) << 30);
        let high = (self.stride / 4) | (raw << 10);
        Some(u64::from(low) | u64::from(high) << 32)
    }

    /// The entry [`Self::bits`] holds.
    pub fn from_bits(bits: u64) -> StrideEntry {
        let (low, high) = (bits as u32, (bits >> 32) as u32);
        let count = low & Self::MAX_COUNT;
        if count == 0 {
            return Self::NONE;
        }
        StrideEntry {
            stride: (high & 0x3FF) * 4,
            raw_slot: Some(high >> 10),
            bias: (low >> 30) * 4,
            count,
        }
    }
}

/// A raw view covering bytes `[start, start + len)` of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawWindow {
    /// The view's first element (4 bytes each).
    pub first: u64,
    /// Its element count.
    pub dwords: u32,
    /// Bytes from the view's start to `start` ([`StrideEntry::bias`]).
    pub bias: u32,
}

impl RawWindow {
    /// The most dwords a buffer view holds on the host (2^27).
    pub const MAX_DWORDS: u32 = 1 << 27;

    /// The window for bytes `[start, start + len)`. The host wants raw
    /// views to start on 16 bytes (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`), the
    /// console on 4, so the view starts up to 12 bytes early and the shader
    /// adds the difference; it ends on the dword holding the last byte, cut
    /// at [`Self::MAX_DWORDS`]. None for a start off a dword (raw loads drop
    /// the low address bits) or no bytes.
    pub fn covering(start: u64, len: u64) -> Option<RawWindow> {
        if !start.is_multiple_of(4) || len == 0 {
            return None;
        }
        let bias = start % 16;
        let dwords = (bias + len).div_ceil(4).min(u64::from(Self::MAX_DWORDS));
        Some(RawWindow {
            first: (start - bias) / 4,
            dwords: dwords as u32,
            bias: bias as u32,
        })
    }

    /// The elements of `stride` bytes (0: raw, counted in dwords) from the
    /// window's bias that lie wholly inside it.
    pub fn elements(self, stride: u32) -> u32 {
        let bytes = u64::from(self.dwords) * 4 - u64::from(self.bias);
        (bytes / u64::from(stride.max(4))) as u32
    }
}

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const FORCE_EARLY_DEPTH_STENCIL: u64 = 1 << 3;
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// A vertex, geometry or mesh shader that declares a UAV (the
    /// loop-limit counter): the validator wants it.
    pub const UAVS_AT_EVERY_STAGE: u64 = 1 << 16;
    pub const RASTER_ORDERED: u64 = 1 << 18;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const INT64: u64 = 1 << 20;
    pub const BARYCENTRICS: u64 = 1 << 22;
    pub const ATOMIC_INT64_TYPED: u64 = 1 << 27;
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
    pub const ATOMIC_INT64_HEAP: u64 = 1 << 32;
}

#[cfg(test)]
#[path = "early_depth_tests.rs"]
mod early_depth_tests;

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub ordered_uavs: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader's per-primitive outputs.
    pub prims: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader of this shape (`gs_6_6`): its inputs are one input
    /// vertex's, its outputs stream 0's (`docs/analysis/es-gs.md`).
    pub geometry: Option<GsShape>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// Root CBVs read, by root parameter index, with their handles.
    pub root_cbvs: Vec<(u8, V)>,
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    pub root_uavs: Vec<(u8, V)>,
    /// Registers of the root SRVs of `root_srvs` that hold the
    /// acceleration structures of inline ray queries (`lower/rayquery.rs`):
    /// declared as resource kind 16, not as raw buffers.
    pub tlases: Vec<u8>,
    /// Handle of the runtime stride table (`t0` in [`STRIDE_SPACE`]), if
    /// read.
    pub stride_table: Option<V>,
    /// The loop-limit counter (`u0` in [`LOOP_COUNTER_SPACE`]) is written.
    pub loop_counter: bool,
    /// `main`'s `"fp32-denorm-mode"`, where the program's f32 denormal mode
    /// is one DXIL names (`lower::fp32_denorm_mode`).
    pub denormals: Option<&'static str>,
    pub flags: u64,
    /// Heap handles made with a non-uniform index.
    pub nonuniform_handles: u32,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    /// Thread-group shared memory in arrays other than [`Self::lds`]'s, in
    /// bytes (the loop limit's counts of ended threads): a mesh program's
    /// PSV counts it with the rest.
    pub shared_extra: u32,
    lds: Option<V>,
    main: V,
    pub entry: usize,
    /// The `dx.op` operations called (names without overload).
    ops: std::collections::BTreeSet<String>,
}

thread_local! {
    /// See [`last_summary`].
    static LAST: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// What the module this thread finished last declares and calls: its
/// thread-group size and wave size, and its `dx.op` operations. A
/// diagnostic for tools that report a module the validator refuses, since
/// the validator's message for an operation the stage or the entry's
/// properties do not allow names neither.
pub(crate) fn last_summary() -> String {
    LAST.with(|l| l.borrow().clone())
}

impl Shader {
    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let main = m.function("main", main_ty, None, true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            ordered_uavs: false,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            tlases: Vec::new(),
            stride_table: None,
            loop_counter: false,
            denormals: None,
            flags: 0,
            nonuniform_handles: 0,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            shared_extra: 0,
            lds: None,
            main,
            entry,
            ops: std::collections::BTreeSet::new(),
        }
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    /// Whether this is a pixel program whose wave operations count its
    /// helper lanes (`"waveops-include-helper-lanes"`, SM 6.7): one that
    /// calls a wave operation whose lanes a helper lane can be one of
    /// (ballots, lane reads, reductions). Lane indices and counts do not
    /// depend on it, and quad operations read helper lanes anyway.
    pub fn includes_helper_lanes(&self) -> bool {
        self.pixel
            && self.mesh.is_none()
            && self.ops.iter().any(|op| {
                op.starts_with("wave")
                    && !matches!(op.as_str(), "waveGetLaneIndex" | "waveGetLaneCount")
            })
    }

    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        let mut params = vec![self.t.i32];
        params.extend(args.iter().map(|&a| self.m.type_of(a)));
        let fty = self.m.func_ty(ret, params);
        self.m.ptr(fty);
        // One allocation per distinct operation, not per call: every
        // translation (the runtime's too) records them.
        let op = name.split('.').next().unwrap_or(name);
        if !self.ops.contains(op) {
            self.ops.insert(op.to_owned());
        }
        let f = self
            .m
            .function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.m.i32(opcode)];
        all.extend(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the root CBV of root parameter `slot`, made in the
    /// entry block.
    pub fn root_cbv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_cbvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 13, 65536);
        self.root_cbvs.push((slot, h));
        h
    }

    /// Vue brute du paramètre racine. Ported from Marvisak/VIctory#1077 (head 873548f) by DuarttBR.
    pub fn root_raw_handle(&mut self, slot: u8, unordered: bool) -> V {
        let slots = if unordered {
            &self.root_uavs
        } else {
            &self.root_srvs
        };
        if let Some(&(_, h)) = slots.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [
            r,
            r,
            self.m.i32(ROOT_CBV_SPACE),
            self.m.i8(u8::from(unordered)),
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, if unordered { 0x100b } else { 11 }, 0);
        self.flags |= flags::RAW_BUFFERS;
        if unordered {
            self.root_uavs.push((slot, h));
        } else {
            self.root_srvs.push((slot, h));
        }
        h
    }

    /// The handle of the host's runtime stride table (`t0` in
    /// [`STRIDE_SPACE`], a raw buffer of [`StrideEntry`] words indexed by
    /// view-heap slot), made in the entry block.
    pub fn stride_table_handle(&mut self) -> V {
        if let Some(h) = self.stride_table {
            return h;
        }
        let z = self.m.i32(0);
        let bind = [z, z, self.m.i32(STRIDE_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, z, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.stride_table = Some(h);
        h
    }

    /// The handle of the loop-limit counter (`u0` in [`LOOP_COUNTER_SPACE`],
    /// a raw buffer), made in DXIL block `block`: only where a lane leaves
    /// at a limit, so that a program without one declares no counter.
    pub fn loop_counter_handle(&mut self, block: usize) -> V {
        let z = self.m.i32(0);
        let bind = [z, z, self.m.i32(LOOP_COUNTER_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, z, f],
        );
        self.flags |= flags::RAW_BUFFERS;
        // A UAV declared by a stage other than pixel and compute (vertex,
        // geometry, mesh), as DXC's shader flags have it.
        if !self.pixel && (self.threads.is_none() || self.mesh.is_some()) {
            self.flags |= flags::UAVS_AT_EVERY_STAGE;
        }
        self.loop_counter = true;
        self.annotate(block, h, 0x100b, 0)
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set).
    pub fn sampler_handle(&mut self, block: usize, n: u32) -> V {
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        self.annotate(block, h, 14 | cmp, 0)
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        self.nonuniform_handles += u32::from(nonuniform);
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        let mut kind = props.0;
        if self.ordered_uavs && kind & 0x1000 != 0 {
            self.flags |= flags::RASTER_ORDERED;
            kind |= 0x2000; // DxilResourceProperties::IsROV
        }
        self.annotate(block, h, kind, props.1)
    }

    /// The finished container.
    pub fn finish(mut self) -> Vec<u8> {
        // An unused rasterizer input can be omitted. Keeping the front face
        // beside a live interpolated float would either give it an undefined
        // mode (which crashes the AMD compiler) or change the float's mode.
        if self.pixel
            && let Some(id) = self
                .inputs
                .iter()
                .position(|e| e.kind == 13 && e.usage == 0)
            && let Some(row) = self.inputs[id].row
            && self
                .inputs
                .iter()
                .any(|e| e.row == Some(row) && e.usage != 0 && e.interp > 1)
        {
            self.m.remove_pixel_input(id, self.inputs.len());
            self.inputs.remove(id);
        }
        one_mode_per_row(&mut self.inputs, self.pixel);
        one_mode_per_row(&mut self.outputs, false);
        one_mode_per_row(&mut self.prims, false);
        let threads = self
            .threads
            .map_or(String::new(), |[x, y, z]| format!("threads {x}x{y}x{z}, "));
        let wave = self.wave_size.map_or("any".to_owned(), |n| n.to_string());
        let ops: Vec<&str> = self.ops.iter().map(String::as_str).collect();
        let summary = format!("{threads}wave size {wave}; ops: {}", ops.join(", "));
        LAST.with(|l| *l.borrow_mut() = summary);
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || !self.root_cbvs.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
            || self.stride_table.is_some()
            || self.loop_counter
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            for (slot, _) in self.root_cbvs.clone() {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, ROOT_CBV_SPACE)),
                    Some(i32c(&mut self, u32::from(slot))),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 65536)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: ROOT_CBV_SPACE,
                    register: u32::from(slot),
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            let mut srvs = None;
            if !self.root_srvs.is_empty() || self.stride_table.is_some() {
                // (space, register) of each raw buffer bound by binding.
                let mut specs: Vec<(u32, u32)> = self
                    .root_srvs
                    .iter()
                    .map(|&(slot, _)| (ROOT_CBV_SPACE, u32::from(slot)))
                    .collect();
                if self.stride_table.is_some() {
                    specs.push((STRIDE_SPACE, 0));
                }
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (space, register)) in specs.into_iter().enumerate() {
                    if space == ROOT_CBV_SPACE
                        && let Ok(slot) = u8::try_from(register)
                        && self.tlases.contains(&slot)
                    {
                        let i32t = self.t.i32;
                        let md = super::lower::rayquery::tlas_md(
                            &mut self.m,
                            i32t,
                            n as u32,
                            slot,
                            empty,
                        );
                        list.push(Some(md));
                        bindings.push(super::lower::rayquery::tlas_binding(slot));
                        continue;
                    }
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, space)),
                        Some(i32c(&mut self, register)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(i32c(&mut self, 0)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space,
                        register,
                        dxil_kind: 11,
                    });
                }
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !self.root_uavs.is_empty() || self.loop_counter {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                // (space, register) of each raw buffer bound by binding: the
                // root UAVs, then the loop-limit counter.
                let mut specs: Vec<(u32, u32)> = self
                    .root_uavs
                    .iter()
                    .map(|&(slot, _)| (ROOT_CBV_SPACE, u32::from(slot)))
                    .collect();
                if self.loop_counter {
                    specs.push((LOOP_COUNTER_SPACE, 0));
                }
                for (n, (space, register)) in specs.into_iter().enumerate() {
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, space)),
                        Some(i32c(&mut self, register)),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));

                    bindings.push(Binding {
                        kind: 7,
                        space,
                        register,
                        dxil_kind: 11,
                    });
                }
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs.
            bindings.sort_by_key(|b| match b.kind {
                2 => 0,
                1 => 1,
                7 => 3,
                _ => 2,
            });
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count.
            if self.mesh.is_some() {
                view.push(scalars(&self.prims));
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader's view-id state is per stream: stream 0's
            // output scalars and table above, then streams 1 to 3, which
            // output nothing (and so have no table).
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(self.prims.clone());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(shape) = self.geometry {
            props.push(i32c(&mut self, 1));
            let state = shape.state().map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.threads {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("xtp");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        // A pixel program with wave operations whose lanes are its helper
        // lanes too, as the console's whole-quad mode makes them (see
        // `lower/mask.rs`, `Helpers`): SM 6.7's
        // `[WaveOpsIncludeHelperLanes]`. Every other program stays SM 6.6.
        let helper_lanes = self.includes_helper_lanes();
        let minor = if helper_lanes { 7 } else { 6 };
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        // (One metadata value more only where it differs: an SM 6.6 module
        // stays as it was, byte for byte.)
        let minor_md = if helper_lanes {
            i32c(&mut self, minor)
        } else {
            six
        };
        let version = self.m.md_node(vec![Some(one), Some(minor_md)]);
        self.m.named_md("dx.version", vec![version]);
        // Validator 1.6 (1.7 for SM 6.7, the first that knows it): the parts
        // (ISG1, OSG1, PSV0 runtime info version 2) are written as both
        // write them. Validators 1.8 and 1.9 check such a module by its
        // rules; declared 1.8, they want PSV0 version 3 and other signature
        // parts (they refuse every module otherwise).
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(minor_md)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);
        if let Some(mode) = self.denormals {
            self.m.declare_fp32_denormals(mode);
        }
        if helper_lanes {
            self.m.include_helper_lanes();
        }

        let bitcode = self.m.write();
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x60 | minor).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend((0x100 | minor).to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::UAVS_AT_EVERY_STAGE != 0 {
            features |= 0x4;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::RASTER_ORDERED != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::ATOMIC_INT64_TYPED != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::ATOMIC_INT64_HEAP != 0 {
            features |= 0x1000_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        let sfi0 = features.to_le_bytes();
        // Signature parts as the declared validator writes them (1.7 differs
        // from 1.6: [`signature_1_7`]).
        let signature = |elements: &[SigElement], input: bool| {
            let part = container::signature(elements, input);
            if helper_lanes {
                signature_1_7(&part)
            } else {
                part
            }
        };
        let isg1 = signature(&self.inputs, true);
        let osg1 = signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let mut psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none() && self.geometry.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            prims: &self.prims,
            mesh: self
                .mesh
                .map(|m| (m, self.lds_dwords * 4 + self.shared_extra)),
            bindings: &bindings,
            threads: self.threads.unwrap_or_default(),
            wave_size: self.wave_size,
        });
        // GSInfo replaces VSInfo: the geometry state again, and whether a
        // position is output (its own byte, where VSInfo has its flag).
        if let Some(shape) = self.geometry {
            shape.runtime_info(&mut psv0, flag);
        }
        let hash = [0u8; 20];
        let psg1 = signature(&self.prims, false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now.
    fn fix_user_data_size(&mut self, size: u32) {
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        let new = self.m.aggregate(self.t.props, &new);
        self.m.replace_const(old, new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

/// Whether dxil.dll refuses the interpolation modes of row `row`: DXIL
/// packs one mode per row, that of the row's first element (in element
/// order), and refuses a later element of another mode, undefined (0)
/// included, once the row has a defined one ("interpolation mode that
/// differs from another element packed into the same row").
/// A signature part (`ISG1`, `OSG1`, `PSG1`) of validator 1.6's form
/// ([`container::signature`]) in validator 1.7's, which dxil.dll compares
/// byte for byte with the part it writes for a module that declares 1.7
/// (DXC's `DxilProgramSignatureWriter` without its `< 1.7` compatibility):
///
/// * one name per distinct semantic name (1.6 keys names by string object,
///   one per element but for system values), at offsets in the order the
///   names first appear in element order, which is 1.6's table order;
/// * the elements sorted by stream, register, then that offset: elements of
///   one register now sharing a name keep their order (DXC's insertion sort
///   up to 32 elements is stable, and 1.6's order there is element order);
/// * zeros after the names up to a multiple of 4 bytes.
// shortcut: past 32 elements, DXC's std::sort partitions and may swap
// elements of one key (`sort_signature_rows` in `container.rs` follows it
// for 1.6); a stable sort is used here, so such a signature with two
// elements of one register and name may be refused by the validator.
fn signature_1_7(part: &[u8]) -> Vec<u8> {
    let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"));
    let count = word(part, 0) as usize;
    let table = 8 + 32 * count;
    let mut offsets = std::collections::HashMap::new();
    let mut names: Vec<&[u8]> = Vec::new();
    let mut first: std::collections::HashMap<&[u8], u32> = std::collections::HashMap::new();
    let mut next = table as u32;
    let mut at = table;
    while at < part.len() {
        let len = part[at..]
            .iter()
            .position(|&c| c == 0)
            .expect("names end with a 0");
        let name = &part[at..at + len];
        let offset = *first.entry(name).or_insert_with(|| {
            names.push(name);
            let o = next;
            next += len as u32 + 1;
            o
        });
        offsets.insert(at as u32, offset);
        at += len + 1;
    }
    let mut elements: Vec<[u8; 32]> = (0..count)
        .map(|i| {
            part[8 + 32 * i..8 + 32 * (i + 1)]
                .try_into()
                .expect("32 bytes")
        })
        .collect();
    for e in &mut elements {
        let offset = offsets[&word(e, 4)];
        e[4..8].copy_from_slice(&offset.to_le_bytes());
    }
    // Stream, register, name.
    elements.sort_by_key(|e| (word(e, 0), word(e, 20), word(e, 4)));
    let mut out = part[..8].to_vec();
    for e in &elements {
        out.extend(e);
    }
    for name in names {
        out.extend(name);
        out.push(0);
    }
    out.resize(out.len().next_multiple_of(4), 0);
    out
}

fn row_conflict(elements: &[SigElement], row: u32) -> bool {
    let mut mode = 0;
    for e in elements.iter().filter(|e| e.row == Some(row)) {
        if mode != 0 && e.interp != mode {
            return true;
        }
        mode = e.interp;
    }
    false
}

/// Gives the elements packed into one row interpolation modes dxil.dll
/// takes together, in the rows where it would refuse theirs
/// ([`row_conflict`]).
///
/// Rows are the console's, packed by its own rules: an attribute row holds
/// a flat channel beside interpolated ones (`v_interp_mov` reads P0 of any
/// channel). The modes are DXC's defaults by type (`emit_for`), except for
/// the pixel inputs a program reads, whose reads chose theirs. Those are
/// kept (`reads`: the inputs of a pixel shader). The others do not change
/// what a program computes (an output: the next stage's inputs say how it
/// is interpolated; an input nothing reads), so they take the mode of the
/// row's read elements; else constant where the row holds an integer (DXIL
/// wants integers constant or undefined), else the mode of the row's first
/// element. An integer beside a read element of another mode is made
/// undefined, which dxil.dll takes only before the row's other elements;
/// a row read with two modes is left as it is (dxil.dll refuses it: its
/// reads would have to be lowered otherwise).
pub(crate) fn one_mode_per_row(elements: &mut [SigElement], reads: bool) {
    let mut rows: Vec<u32> = elements.iter().filter_map(|e| e.row).collect();
    rows.sort_unstable();
    rows.dedup();
    let int = |e: &SigElement| e.comp != 9;
    let kept = |e: &SigElement| reads && e.usage != 0 && e.interp != 0;
    for row in rows {
        if !row_conflict(elements, row) {
            continue;
        }
        let in_row: Vec<usize> = (0..elements.len())
            .filter(|&i| elements[i].row == Some(row))
            .collect();
        let mut read = in_row
            .iter()
            .map(|&i| &elements[i])
            .filter(|e| kept(e))
            .map(|e| e.interp);
        let mode = match read.next() {
            Some(m) if read.all(|r| r == m) => m,
            Some(_) => continue,
            None if in_row.iter().any(|&i| int(&elements[i])) => 1,
            None => in_row
                .iter()
                .map(|&i| elements[i].interp)
                .find(|&m| m != 0)
                .unwrap_or(1),
        };
        for &i in &in_row {
            let e = &mut elements[i];
            if !kept(e) {
                e.interp = if int(e) && mode != 1 { 0 } else { mode };
            }
        }
    }
}

#[cfg(all(test, windows))]
pub(crate) mod tests {
    use crate::emit::tests::{compute, emit_for};
    use crate::emit::validator::Validator;

    /// `signature_1_7` turns a signature part of validator 1.6's form into
    /// 1.7's as DXC writes them: dxc 1.8.2502's `ISG1` of one pixel shader,
    /// `-validator-version 1.6` and `1.7` (SV_Position; TEXCOORD0 and 1
    /// packed into one register; COLOR0; TEXCOORD3, 2 and 4).
    #[test]
    fn signature_parts_take_validator_1_7s_form() {
        let bytes = |hex: &[&str]| -> Vec<u8> {
            let hex: String = hex.concat();
            (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect()
        };
        let v1_6 = bytes(&[
            "070000000800000000000000e800000000000000010000000300000000000000",
            "0f0100000000000000000000f400000000000000000000000300000001000000",
            "030300000000000000000000fd00000001000000000000000300000001000000",
            "0c0c000000000000000000000601000000000000000000000300000002000000",
            "0f0f000000000000000000000c01000003000000000000000300000003000000",
            "0101000000000000000000001501000002000000000000000300000004000000",
            "0f0f000000000000000000001e01000004000000000000000100000005000000",
            "010100000000000053565f506f736974696f6e00544558434f4f524400544558",
            "434f4f524400434f4c4f5200544558434f4f524400544558434f4f5244005445",
            "58434f4f524400",
        ]);
        let v1_7 = bytes(&[
            "070000000800000000000000e800000000000000010000000300000000000000",
            "0f0100000000000000000000f400000000000000000000000300000001000000",
            "030300000000000000000000f400000001000000000000000300000001000000",
            "0c0c00000000000000000000fd00000000000000000000000300000002000000",
            "0f0f00000000000000000000f400000003000000000000000300000003000000",
            "010100000000000000000000f400000002000000000000000300000004000000",
            "0f0f00000000000000000000f400000004000000000000000100000005000000",
            "010100000000000053565f506f736974696f6e00544558434f4f524400434f4c",
            "4f520000",
        ]);
        assert_eq!(super::signature_1_7(&v1_6), v1_7);
    }

    /// `dxc -dumpbin`'s listing of `shader`; none (and a note) where the
    /// Windows SDK's `dxc.exe` is not there (`XTP_PC_DXC` names another).
    pub(crate) fn listing(shader: &crate::emit::HostShader) -> Option<String> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let dxc = match std::env::var_os("XTP_PC_DXC") {
            Some(p) => std::path::PathBuf::from(p),
            None => Validator::default_path()?.with_file_name("dxc.exe"),
        };
        if !dxc.exists() {
            eprintln!("no dxc.exe; the listing is not checked");
            return None;
        }
        let file = std::env::temp_dir().join(format!(
            "xtp-shader-{}-{}.dxil",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&file, &shader.dxil).unwrap();
        let out = std::process::Command::new(&dxc)
            .arg("-dumpbin")
            .arg(&file)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&file);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        Some(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    /// S11: `main` declares the program's f32 denormal mode, the record's
    /// float mode's unless the program writes MODE's f32 denormal field
    /// otherwise; the validator takes it, and the listing shows it on
    /// `main`.
    #[test]
    fn main_declares_the_programs_fp32_denormal_mode() {
        let mode = |float_mode: u8, words: &[u32]| {
            let native = crate::NativeProgram {
                float_mode,
                ..compute(words, false)
            };
            let p = crate::ir::build(&native.code, false, native.vgprs).unwrap();
            crate::emit::lower::fp32_denorm_mode(&native, &p)
        };
        let end = [S_ENDPGM];
        // BTP 6's records: 0xC0, f32 denormals flushed.
        assert_eq!(mode(0xC0, &end), Some("ftz"));
        assert_eq!(mode(0xF0, &end), Some("preserve"));
        // One way only: no DXIL mode.
        assert_eq!(mode(0xD0, &end), None);
        assert_eq!(mode(0xE0, &end), None);
        // BTP 6's only MODE write, its f16/f64 rounding: not the field.
        let rounding = [0xBA80_0881, 3, S_ENDPGM]; // s_setreg_imm32_b32 hwreg(MODE, 2, 2), 3
        assert_eq!(mode(0xC0, &rounding), Some("ftz"));
        // The field written with the entry's value, or with another.
        let same = [0xBA80_0901, 0, S_ENDPGM]; // s_setreg_imm32_b32 hwreg(MODE, 4, 2), 0
        assert_eq!(mode(0xC0, &same), Some("ftz"));
        let other = [0xBA80_0901, 3, S_ENDPGM];
        assert_eq!(mode(0xC0, &other), None);
        let denorm = |imm: u32| [0xBFA5_0000 | imm, S_ENDPGM]; // s_denorm_mode imm
        assert_eq!(mode(0xF0, &denorm(0xF)), Some("preserve"));
        assert_eq!(mode(0xF0, &denorm(0xC)), None);

        // v_mov_b32 v1, 1.0; v_add_f32 v1, v0, v1: an f32 operation.
        let words = [0x7E02_02F2, 0x0602_0300, S_ENDPGM];
        for (float_mode, want) in [(0xC0, Some("ftz")), (0xF0, Some("preserve")), (0xD0, None)] {
            let native = crate::NativeProgram {
                float_mode,
                ..compute(&words, false)
            };
            let mut cs = emit_for(&native, crate::emit::Target::ANY).unwrap();
            if let Ok(mut v) = Validator::load(Validator::default_path().as_deref()) {
                v.validate(&mut cs.dxil)
                    .unwrap_or_else(|e| panic!("{float_mode:#x}: validation: {e}"));
            }
            let Some(listing) = listing(&cs) else {
                continue;
            };
            let main = listing
                .lines()
                .find(|l| l.starts_with("define void @main()"))
                .expect("main");
            match want {
                Some(mode) => {
                    assert!(
                        listing.contains(&format!("\"fp32-denorm-mode\"=\"{mode}\"")),
                        "{float_mode:#x}: no fp32-denorm-mode {mode} in:\n{listing}"
                    );
                    assert!(
                        main.contains('#'),
                        "{float_mode:#x}: main has no attributes: {main}"
                    );
                }
                None => assert!(
                    !listing.contains("fp32-denorm-mode") && !main.contains('#'),
                    "{float_mode:#x}: {main}"
                ),
            }
        }
    }
}
