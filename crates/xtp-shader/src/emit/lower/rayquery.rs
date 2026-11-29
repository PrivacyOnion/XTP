//! Inline ray queries in place of a trace program's traversal walk (RT
//! phase 2b, `docs/analysis/rt-dxr.md` sections 5 and 7).
//!
//! BTP 6's trace programs walk the console's BVH themselves: a loop around
//! `image_bvh_intersect_ray` with a short stack. The host has no such
//! instruction; it has DXR 1.1's inline ray queries, which walk the host's
//! own acceleration structures on its RT cores. [`splice`] replaces a walk
//! whose site is described ([`Site`]) by one instruction of its own, a VALU
//! instruction no machine code encodes ([`RAY_QUERY`]). It reads the ray at
//! the walk's entry and writes, by kind ([`Kind`]), what the code after the
//! walk reads of it; that code runs unchanged. The lowering
//! ([`Lower::ray_query`]) emits `TraceRayInline` with an empty `Proceed`
//! loop, then the committed hit's status and t (section 5.4).
//!
//! The acceleration structure is a root SRV at a reserved register,
//! [`TLAS_REGISTER`] in [`ROOT_CBV_SPACE`], listed among the shader's root
//! SRVs as the title's root views are (`HostShader::root_srvs`), declared
//! as resource kind 16 (`RTAccelerationStructure`). The host binds its own
//! TLAS there at the dispatch (section 7), the one it built for the
//! structure the title's descriptor names ([`tlas_descriptor`]).
//!
//! Gate (section 5.2): a program is spliced only when [`SITES`] names it,
//! by the fingerprint of its code ([`fingerprint`]), and only when its walk
//! is proven by play on synthetic worlds at its translation (section 5.3,
//! [`proof`]): the program played with its walk ([`play`]) and played with
//! the host query in its place give the same answers ([`world`]). A walk the
//! play does not prove stays refused, as before. The tests prove a walk of
//! their own (`emit/rayquery_tests.rs`).
//!
//! The method (result kinds, a host query standing for the walk, a proof
//! by play) is the person's AnyPS5 design (`RayQueryResults`,
//! `RayQuerySource`, simnJS/AnyPS5), reimplemented on XTP's IR and DXIL; no
//! code of it is copied (rt-dxr.md section 2.2).

use std::collections::{HashMap, HashSet};

#[cfg(test)]
pub(crate) mod asm;
pub(crate) mod play;
pub(crate) mod proof;
mod sites;
pub(crate) mod world;

use sites::SITES;

use super::super::bitcode::{Attr, Bin, Cast, Md, Module, Term, Ty, V, pred};
use super::super::container::Binding;
use super::super::shader::{ROOT_CBV_SPACE, flags};
use super::{Lower, Stop, Val, Why};
use crate::ShaderError;
use crate::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use crate::ir::{Block, EXEC, Exit, Inst, Phi, Program, Reg, Value};
use crate::native::{NativeProgram, RootType};

/// The register of the acceleration structure's root SRV: `t240` in
/// [`ROOT_CBV_SPACE`], past every title root parameter (a root signature
/// has at most 64).
pub const TLAS_REGISTER: u8 = 240;
/// Maximum acceleration-structure root SRVs (`t240..t248`).
pub const MAX_TLAS_REGISTERS: u8 = 8;

/// Whether `slot` is one of the reserved ray-query TLAS root SRVs.
pub const fn is_tlas_register(slot: u8) -> bool {
    slot >= TLAS_REGISTER && slot < TLAS_REGISTER + MAX_TLAS_REGISTERS
}

/// DXR ray flags (`RAY_FLAG_*`).
pub(crate) mod ray_flags {
    pub const FORCE_OPAQUE: u32 = 0x01;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    /// The flags the host's answer in the proof models (`World::query`),
    /// the only ones a site may have. FORCE_OPAQUE is required besides: the
    /// lowering's `Proceed` loop commits no candidate, so a query that left
    /// a triangle non-opaque would miss it (Codex review of eb7d7d8, point
    /// 1).
    pub const MODELLED: u32 = FORCE_OPAQUE
        | ACCEPT_FIRST_HIT_AND_END_SEARCH
        | CULL_BACK_FACING_TRIANGLES
        | CULL_FRONT_FACING_TRIANGLES;
}

/// The VOP3 opcode of the spliced instruction: past the last one GFX10
/// defines (0x37f), so no decoded instruction has it.
pub(crate) const RAY_QUERY: u16 = 0x3ff;

/// The first word of the spliced instruction ("RAYQ").
const MAGIC: u32 = 0x5241_5951;

/// The operand code of `src_lds_direct`: a VALU source that reads LDS.
const LDS_DIRECT: u8 = 254;

/// What the code after a walk reads of one of its registers (section 5.3;
/// AnyPS5's `RayQueryResultKind`, the kinds the prototype needs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Not zero when a triangle was hit: 1 on the host, 0 otherwise. The
    /// walk leaves a node pointer there, which the code after it only
    /// compares with zero.
    Hit,
    /// The committed hit's t, or the ray's t-max on a miss (as the walk
    /// leaves it: t-max only shrinks on a hit).
    ///
    /// Accepted difference at the ends of the ray: the console's walk keeps
    /// a triangle at 0 <= t < t-max, DXR at t-min < t < t-max (the DXR
    /// specification, "Ray extents"). A hit exactly at t-min (a ray leaving
    /// a surface) counts on the console and not on the host. At t-max both
    /// leave it out by their rules; WARP keeps it (measured in
    /// `rayquery_tests`), which the rule leaves to the implementation.
    T,
    /// An iteration count that the code after the walk only compares with
    /// the walk's cap ([`Site::cap`]): 0 on the host, which has no cap
    /// (section 9). A walk that passes the cap (0xfffe in family A) counts
    /// as a hit at its current t-max on the console; the host answers the
    /// whole query. The proof leaves such lanes out, and checks that the
    /// code after the walk stores the same values for the others.
    Count,
}

impl Kind {
    fn code(self) -> u32 {
        match self {
            Kind::Hit => 0,
            Kind::T => 1,
            Kind::Count => 2,
        }
    }

    fn of(code: u32) -> Option<Kind> {
        [Kind::Hit, Kind::T, Kind::Count]
            .into_iter()
            .find(|k| k.code() == code)
    }
}

/// A walk's site (section 5.2): where it is, its ray, its query and what
/// the code after it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Site {
    /// Byte offset of the walk's loop header.
    pub header: usize,
    /// Byte offset of the block the walk leaves to. The walk is every block
    /// from the header's offset up to this one.
    pub exit: usize,
    /// Byte offset of the block a check before the walk jumps to when the
    /// guest structure's root (its header's dword at +0x30) is empty: a
    /// block of the walk's range that leads to the exit without walking.
    /// The guest structure is the title's, which the host never fills (its
    /// builder does not run, section 3.5): its root reads 0 there, while
    /// the host's structure is the one queried. So the check always goes on
    /// to the walk, and the root's read goes with the walk's other reads.
    /// (On an empty host structure the query misses, as the skipped walk
    /// does.)
    pub skip: Option<usize>,
    /// The VGPRs holding the ray's origin, direction and t-max where the
    /// walk is entered.
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    pub t_max: u8,
    /// t-min, a constant (float bits).
    pub t_min: u32,
    /// The instance inclusion mask.
    pub mask: u8,
    /// The ray flags ([`ray_flags`]).
    pub flags: u32,
    /// The VGPRs the code after the walk reads of it, with what each holds.
    pub results: &'static [(u8, Kind)],
    /// Registers the walk changes and gives back as it found them, which
    /// the code after it reads (EXEC, which a walk narrows to lanes and
    /// restores): proven by play.
    pub kept: &'static [Reg],
    /// The iteration count past which the walk gives up ([`Kind::Count`]).
    pub cap: Option<u32>,
    /// Where the guest structure's buffer descriptor is: the dispatch looks
    /// the host TLAS up from its address (section 8), one per descriptor.
    pub tlas: Source,
}

/// A buffer descriptor in a user-data table: the user SGPR that holds the
/// table's address, and the descriptor's byte offset in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Source {
    pub user_sgpr: u8,
    pub offset: u16,
}

/// The sites [`SITES`] (`rayquery/sites/`) names for a program's code.
pub(crate) fn sites_of(code: &[u8]) -> &'static [Site] {
    let key = fingerprint(code);
    SITES
        .iter()
        .find(|(k, _)| *k == key)
        .map_or(&[], |(_, s)| *s)
}

/// Deduplicates `sites`'s [`Source`] descriptors in first-seen order and
/// returns `(sources, tlas_indices)` mapping each site to its root SRV index.
pub(crate) fn site_tlas_indices(sites: &[Site]) -> Result<(Vec<Source>, Vec<u8>), Why> {
    let mut sources = Vec::new();
    let mut indices = Vec::with_capacity(sites.len());
    for site in sites {
        let idx = match sources.iter().position(|&s| s == site.tlas) {
            Some(i) => i,
            None => {
                sources.push(site.tlas);
                sources.len() - 1
            }
        };
        if idx >= usize::from(MAX_TLAS_REGISTERS) {
            return Err("a ray-tracing shader with too many acceleration structures");
        }
        indices.push(idx as u8);
    }
    Ok((sources, indices))
}

/// Where the dispatch of a spliced program finds the title's view of the
/// structure its walk read (section 8): the descriptor at byte `offset` of
/// the descriptor table the title binds at root parameter `slot`. The host
/// looks its own TLAS up from that descriptor (`xtp_gpu::rt`) and binds it
/// at [`TLAS_REGISTER`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlasDescriptor {
    /// The root parameter, in the title's root signature, of the table.
    pub slot: u8,
    /// The descriptor's byte offset in the table.
    pub offset: u32,
}

/// All unique [`TlasDescriptor`]s of a program [`SITES`] names, ordered by
/// `t240 + idx`.
pub fn tlas_descriptors(native: &NativeProgram) -> Vec<TlasDescriptor> {
    let sites = sites_of(&native.code);
    let Ok((sources, _)) = site_tlas_indices(sites) else {
        return Vec::new();
    };
    sources.iter().filter_map(|s| table_of(native, s)).collect()
}

/// The first [`TlasDescriptor`] of a program [`SITES`] names.
pub fn tlas_descriptor(native: &NativeProgram) -> Option<TlasDescriptor> {
    tlas_descriptors(native).into_iter().next()
}

/// [`tlas_descriptors`] of the program of a container (the bytes the title
/// gives, as `translate` takes them).
pub fn container_tlas_descriptors(container: &[u8]) -> Vec<TlasDescriptor> {
    let Ok(c) = crate::dxbc::Container::parse(container) else {
        return Vec::new();
    };
    let Some(part) = c.part(crate::dxbc::FourCC::DXIL) else {
        return Vec::new();
    };
    let Ok(progs) = crate::native_programs(part.data) else {
        return Vec::new();
    };
    progs
        .iter()
        .map(tlas_descriptors)
        .find(|v| !v.is_empty())
        .unwrap_or_default()
}

/// [`tlas_descriptor`] of the program of a container.
pub fn container_tlas_descriptor(container: &[u8]) -> Option<TlasDescriptor> {
    container_tlas_descriptors(container).into_iter().next()
}

/// The table [`Source`] reads in `native`'s root signature layout.
pub(crate) fn table_of(native: &NativeProgram, source: &Source) -> Option<TlasDescriptor> {
    let mut tables = native.layout.iter().filter(|rp| {
        rp.root == RootType::Table && native.stage.user_sgpr(rp.user_data) == source.user_sgpr
    });
    let first = tables.next()?;
    // Every range of one table shares its SGPR: one parameter.
    if tables.any(|rp| rp.slot != first.slot) {
        return None;
    }
    Some(TlasDescriptor {
        slot: first.slot,
        offset: u32::from(source.offset),
    })
}

/// FNV-1a (64 bits) of a program's code: how [`SITES`] names it.
pub(crate) fn fingerprint(code: &[u8]) -> u64 {
    code.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The program with all walks [`SITES`] names for it spliced, once proven
/// by play, or as it is. Runs on the IR before anything else reads it
/// (after `geometry::prepared`): the resource tracker then never sees the
/// walk's node reads. A walk the play does not prove is refused where the
/// play stopped.
pub(crate) fn prepared(p: Program, native: &NativeProgram) -> Result<Program, ShaderError> {
    let sites = sites_of(&native.code);
    if sites.is_empty() {
        Ok(p)
    } else {
        spliced_all(p, native, sites)
    }
}

/// [`prepared`] for the walk at `site`: its structure's descriptor must be
/// in a table the dispatch finds ([`tlas_descriptor`]), its walk proven by
/// play, then spliced.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "single-site helper used by rayquery_tests")
)]
pub(crate) fn spliced(
    p: Program,
    native: &NativeProgram,
    site: &Site,
) -> Result<Program, ShaderError> {
    spliced_all(p, native, std::slice::from_ref(site))
}

/// [`prepared`] for all `sites` of `native`: validates every table, proves
/// all sites jointly by play, then splices each walk in turn.
pub(crate) fn spliced_all(
    p: Program,
    native: &NativeProgram,
    sites: &[Site],
) -> Result<Program, ShaderError> {
    let (sources, indices) = site_tlas_indices(sites).map_err(|what| ShaderError::Unsupported {
        offset: sites.first().map_or(0, |s| s.header),
        what,
    })?;
    for s in &sources {
        if table_of(native, s).is_none() {
            return Err(ShaderError::Unsupported {
                offset: sites
                    .iter()
                    .find(|site| &site.tlas == s)
                    .map_or(0, |site| site.header),
                what: "a ray-tracing walk whose structure is not in one descriptor table",
            });
        }
    }
    proof::prove_all(&p, native, sites, &indices).map_err(|f| ShaderError::Unsupported {
        offset: f.offset,
        what: f.why,
    })?;
    splice_all(p, sites, &indices)
        .map_err(|(offset, what)| ShaderError::Unsupported { offset, what })
}

/// The value register `reg` holds at the end of block `b`.
fn value_at_end(p: &Program, mut b: usize, reg: Reg) -> Option<Value> {
    let mut seen = HashSet::new();
    loop {
        if !seen.insert(b) {
            return None;
        }
        let block = &p.blocks[b];
        if let Some(v) = block.insts.iter().rev().find_map(|i| i.write(reg)) {
            return Some(v);
        }
        if let Some(phi) = block.phis.iter().find(|phi| phi.reg == reg) {
            return Some(phi.value);
        }
        // Without a phi every predecessor brings the same value.
        match block.preds.first() {
            Some(&q) => b = q,
            None => return p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1),
        }
    }
}

/// One past the highest value the program names.
fn next_value(p: &Program) -> u32 {
    let phis = p
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .flat_map(|phi| std::iter::once(phi.value).chain(phi.args.iter().copied()));
    let insts = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .flat_map(|i| i.reads.iter().chain(&i.writes).map(|r| r.1));
    p.inputs
        .iter()
        .map(|i| i.1)
        .chain(phis)
        .chain(insts)
        .map(|v| v.0 + 1)
        .max()
        .unwrap_or(0)
}

/// `p` with the walk at `site` replaced by one ray-query instruction:
///
/// * the walk is every block whose offset is in `site.header..site.exit`;
///   it must be entered only at its header, from one block outside it,
///   and left only to the block at `site.exit`, which its header reaches;
///   no path of it may end the program (`Exit::End`, `Exit::Indirect`);
/// * it may read memory, intersect, branch and keep a stack in LDS that
///   nothing outside it touches; any other effect (a store, an atomic, a
///   message...) refuses the splice, since the query does not have it;
/// * the empty-structure check (`site.skip`), one conditional branch
///   outside the walk to the skip path, becomes a jump to its other side,
///   which must lead to the walk; the skip path goes with the walk;
/// * the instruction reads the ray's registers as they are at the end of
///   the block that enters the walk, and EXEC there (it runs in the lanes
///   that entered the walk);
/// * it writes each register of `site.results`; the code after the walk
///   reads those instead of what the walk left, and reads the registers of
///   `site.kept` as they were where the walk started. Any other value of
///   the walk read after it refuses the splice;
/// * then what only the walk read is removed ([`dead_code`]).
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "single-site helper used by rayquery_tests")
)]
pub(crate) fn splice(p: Program, site: &Site) -> Result<Program, Why> {
    splice_inner(p, site, 0, &[])
}

pub(crate) fn splice_all(
    mut p: Program,
    sites: &[Site],
    tlas_indices: &[u8],
) -> Result<Program, (usize, Why)> {
    // Splice later walks first so their internal loop bodies do not appear as
    // downstream reads of scratch VGPRs defined by earlier walks.
    let mut order: Vec<usize> = (0..sites.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(sites[i].header));
    let mut done = vec![false; sites.len()];
    for idx in order {
        done[idx] = true;
        let remaining: Vec<Site> = sites
            .iter()
            .enumerate()
            .filter(|&(i, _)| !done[i])
            .map(|(_, s)| *s)
            .collect();
        p = splice_inner(p, &sites[idx], tlas_indices[idx], &remaining)
            .map_err(|why| (sites[idx].header, why))?;
    }
    Ok(p)
}

fn splice_inner(
    mut p: Program,
    site: &Site,
    tlas_index: u8,
    remaining: &[Site],
) -> Result<Program, Why> {
    if tlas_index >= MAX_TLAS_REGISTERS {
        return Err("a ray-tracing shader with too many acceleration structures");
    }
    if p.wave64 {
        return Err("a ray-tracing walk in a wave64 program");
    }
    if site.flags & ray_flags::FORCE_OPAQUE == 0
        || site.flags & !ray_flags::MODELLED != 0
        || (site.flags & ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0
            && site.results.iter().any(|r| r.1 == Kind::T))
    {
        return Err("a ray query with ray flags the proof has no model of");
    }
    // The play captures EXEC and the results where the walk is left: a
    // register kept otherwise would go unchecked (Codex review of eb7d7d8,
    // point 6).
    if site.kept.iter().any(|&r| r != Reg::S(EXEC)) {
        return Err("a ray-tracing walk that keeps a register other than EXEC");
    }
    let one = |offset: usize| -> Result<usize, Why> {
        let mut at = p
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.offset == offset)
            .map(|(n, _)| n);
        match (at.next(), at.next()) {
            (Some(b), None) => Ok(b),
            _ => Err("a ray-tracing walk whose header or exit is not one block"),
        }
    };
    if site.exit <= site.header {
        return Err("a ray-tracing walk that ends before its header");
    }
    let header = one(site.header)?;
    let exit = one(site.exit)?;
    let mut walk: Vec<bool> = p
        .blocks
        .iter()
        .map(|b| (site.header..site.exit).contains(&b.offset))
        .collect();
    // Some shaders place an internal loop-latch block immediately before
    // `header` (the preheader branches over it to `header`). Absorb any
    // non-walk block whose predecessors are all in `walk` and whose
    // successors all stay in `{header} ∪ walk`, fixing entry detection.
    loop {
        let mut changed = false;
        for (i, b) in p.blocks.iter().enumerate() {
            let succs = b.exit.successors();
            if !walk[i]
                && i != exit
                && !b.preds.is_empty()
                && !succs.is_empty()
                && b.preds.iter().all(|&pred| walk[pred])
                && succs.into_iter().all(|succ| succ == header || walk[succ])
            {
                walk[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // A walk that ends the program, or jumps through registers, does not
    // go on to its exit on every path: the query would.
    if p.blocks
        .iter()
        .zip(&walk)
        .any(|(b, &w)| w && matches!(b.exit, Exit::End | Exit::Indirect))
    {
        return Err("a ray-tracing walk with a path that ends the program");
    }
    // What the walk does besides its registers must be what the query
    // leaves out: reads, and LDS the code outside all spliced walks never
    // reads (`ds_read*`, `LDS_DIRECT`, interpolation attrs, or LDS loads).
    let lds_read = |i: &Inst| match &i.fields {
        Fields::Ds { .. } => !i.name().starts_with("ds_write"),
        Fields::Buffer { lds, .. } | Fields::Flat { lds, .. } => *lds,
        Fields::Valu(v) => v
            .src
            .iter()
            .any(|s| matches!(s, Operand::Const(LDS_DIRECT) | Operand::Attr { .. })),
        _ => false,
    };
    let in_other_walk = |b: &Block| {
        remaining
            .iter()
            .any(|s| (s.header..s.exit).contains(&b.offset))
    };
    let lds_outside = p
        .blocks
        .iter()
        .zip(&walk)
        .any(|(b, &w)| !w && !in_other_walk(b) && b.insts.iter().any(lds_read));
    for i in p
        .blocks
        .iter()
        .zip(&walk)
        .filter(|w| *w.1)
        .flat_map(|w| &w.0.insts)
    {
        let name = i.name();
        let control = name.starts_with("s_cbranch") || name == "s_branch";
        let local = matches!(i.fields, Fields::Ds { gds: false, .. }) && !lds_outside;
        if !(pure(i) || control || local || name.starts_with("image_bvh")) {
            return Err("a ray-tracing walk with a memory effect the query does not have");
        }
    }
    if let Some(skip) = site.skip {
        let path = one(skip)?;
        let checks: Vec<usize> = (0..p.blocks.len())
            .filter(|&b| !walk[b] && p.blocks[b].exit.successors().contains(&path))
            .collect();
        let (&[check], true) = (&checks[..], walk[path] && path != header) else {
            return Err("a ray-tracing walk's empty-structure check that is not one branch");
        };
        let Exit::Branch { taken, not_taken } = p.blocks[check].exit else {
            return Err("a ray-tracing walk's empty-structure check that is not one branch");
        };
        let on = if taken == path { not_taken } else { taken };
        if walk[on] {
            return Err("a ray-tracing walk's empty-structure check that is not one branch");
        }
        let block = &mut p.blocks[check];
        block.exit = Exit::Jump(on);
        // The branch goes, and its condition with it (`dead_code`).
        if block
            .insts
            .last()
            .is_some_and(|i| i.name().starts_with("s_cbranch"))
        {
            block.insts.pop();
        }
    }
    let mut entry = None;
    for (b, block) in p.blocks.iter().enumerate() {
        for s in block.exit.successors() {
            if walk[s] && !walk[b] {
                if s != header || entry.is_some_and(|e| e != b) {
                    return Err(
                        "a ray-tracing walk entered other than at its header from one block",
                    );
                }
                entry = Some(b);
            }
            if walk[b] && !walk[s] && s != exit {
                return Err("a ray-tracing walk left other than to its exit block");
            }
        }
    }
    let pre = entry.ok_or("a ray-tracing walk that is never entered")?;
    // The walk's blocks the header reaches (not the skip path).
    let mut walked = vec![false; p.blocks.len()];
    let mut todo = vec![header];
    while let Some(b) = todo.pop() {
        if walk[b] && !walked[b] {
            walked[b] = true;
            todo.extend(p.blocks[b].exit.successors());
        }
    }
    let leaves =
        (0..p.blocks.len()).any(|b| walked[b] && p.blocks[b].exit.successors().contains(&exit));
    if !leaves {
        return Err("a ray-tracing walk whose header never reaches its exit");
    }
    let at_entry = |reg: u8| {
        value_at_end(&p, pre, Reg::V(reg))
            .ok_or("a ray register without a value where the walk starts")
    };
    let exec = value_at_end(&p, pre, Reg::S(EXEC))
        .ok_or("no lane mask where a ray-tracing walk starts")?;
    // What the walk defines, by value: its register.
    let mut defined: HashMap<Value, Reg> = HashMap::new();
    for block in p.blocks.iter().zip(&walk).filter(|w| *w.1).map(|w| w.0) {
        defined.extend(block.phis.iter().map(|phi| (phi.value, phi.reg)));
        defined.extend(
            block
                .insts
                .iter()
                .flat_map(|i| i.writes.iter().map(|w| (w.1, w.0))),
        );
    }
    let mut next = next_value(&p);
    let mut fresh = || {
        next += 1;
        Value(next - 1)
    };
    let mut added_inputs: Vec<(Reg, Value)> = Vec::new();
    let results: Vec<(u8, Kind, Value)> =
        site.results.iter().map(|&(r, k)| (r, k, fresh())).collect();
    // A kept register reads its value from before the walk.
    let mut kept: Vec<(Reg, Value)> = Vec::new();
    for &reg in site.kept {
        let v = value_at_end(&p, pre, reg)
            .ok_or("a kept register without a value where the walk starts")?;
        kept.push((reg, v));
    }
    let result_of = |reg: Reg| {
        results
            .iter()
            .find(|r| Reg::V(r.0) == reg)
            .map(|r| r.2)
            .or_else(|| kept.iter().find(|k| k.0 == reg).map(|k| k.1))
    };
    let same_exec = same_exec_values(&p, exec);
    let mut preserve_vgpr = |reg: Reg, seeds: &[Value]| -> Option<Value> {
        let Reg::V(r) = reg else { return None };
        let all_same_exec = write_guard_only(&p, &walk, seeds, r, &same_exec)?;
        let mut cur = value_at_end(&p, pre, reg);
        if all_same_exec {
            for def in p.blocks[pre].insts.iter().rev() {
                if cur.is_some()
                    && def.write(reg) == cur
                    && def
                        .read(Reg::S(EXEC))
                        .is_some_and(|e| same_exec.contains(&e))
                {
                    cur = def.read(reg);
                }
            }
        }
        if let Some(v) = cur {
            return Some(v);
        }
        if let Some(&(_, v)) = added_inputs.iter().find(|i| i.0 == reg) {
            return Some(v);
        }
        let v = fresh();
        added_inputs.push((reg, v));
        Some(v)
    };
    // The exit block's phis: what each register holds when the walk is
    // left. The new instruction's result, or the value from before the walk
    // when every way out of it brings that one (the skip path is no way
    // out any more).
    let mut subst: HashMap<Value, Value> = HashMap::new();
    let old_preds = p.blocks[exit].preds.clone();
    let outside: Vec<usize> = (0..old_preds.len())
        .filter(|&k| !walk[old_preds[k]])
        .collect();
    let mut phis = Vec::new();
    for phi in &p.blocks[exit].phis {
        let inside: Vec<Value> = (0..old_preds.len())
            .filter(|&k| walked[old_preds[k]])
            .map(|k| phi.args[k])
            .collect();
        let from_walk = match result_of(phi.reg) {
            Some(v) => v,
            None => {
                let before = value_at_end(&p, pre, phi.reg);
                match before {
                    Some(v) if inside.iter().all(|&a| a == v) => v,
                    _ => match preserve_vgpr(phi.reg, &[phi.value]) {
                        Some(v) => v,
                        None => {
                            return Err(
                                "the code after a ray-tracing walk reads a register the walk changes",
                            );
                        }
                    },
                }
            }
        };
        if outside.is_empty() {
            subst.insert(phi.value, from_walk);
        } else {
            let mut args: Vec<Value> = outside.iter().map(|&k| phi.args[k]).collect();
            args.push(from_walk);
            phis.push(Phi {
                reg: phi.reg,
                value: phi.value,
                args,
            });
        }
    }
    // Values of the walk read after it (the exit block has one way in).
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| !walk[*b]) {
        let phi_args = block
            .phis
            .iter()
            .filter(|_| b != exit)
            .flat_map(|phi| phi.args.iter().copied());
        let reads = block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1));
        for v in phi_args.chain(reads) {
            let Some(&reg) = defined.get(&v) else {
                continue;
            };
            let to = match result_of(reg) {
                Some(v) => v,
                None => preserve_vgpr(reg, &[v])
                    .ok_or("the code after a ray-tracing walk reads a register the walk changes")?,
            };
            subst.insert(v, to);
        }
    }
    // The instruction: it reads the ray, the results' old values (lanes
    // outside EXEC keep them) and EXEC.
    let mut reads: Vec<(Reg, Value)> = Vec::new();
    let mut read = |reg: u8, v: Value| {
        if !reads.iter().any(|r| r.0 == Reg::V(reg)) {
            reads.push((Reg::V(reg), v));
        }
    };
    for &r in site
        .origin
        .iter()
        .chain(&site.direction)
        .chain([&site.t_max])
    {
        read(r, at_entry(r)?);
    }
    for &(r, _, _) in &results {
        if let Some(old) = value_at_end(&p, pre, Reg::V(r)) {
            read(r, old);
        }
    }
    reads.push((Reg::S(EXEC), exec));
    let pack = |r: [u8; 3]| u32::from(r[0]) | u32::from(r[1]) << 8 | u32::from(r[2]) << 16;
    let mut words = vec![
        MAGIC,
        site.flags,
        u32::from(site.mask) | u32::from(tlas_index) << 8,
        site.t_min,
        pack(site.origin),
        pack(site.direction),
        u32::from(site.t_max),
    ];
    words.extend(results.iter().map(|r| u32::from(r.0) | r.1.code() << 8));
    let query = Inst {
        machine: Instruction {
            offset: site.header,
            encoding: Encoding::Vop3,
            opcode: RAY_QUERY,
            words,
        },
        fields: Fields::Valu(Valu::default()),
        reads,
        writes: results.iter().map(|r| (Reg::V(r.0), r.2)).collect(),
    };
    // The blocks without the walk, the new one where the header was.
    let kept: Vec<usize> = (0..p.blocks.len()).filter(|&b| !walk[b]).collect();
    let at = kept
        .iter()
        .position(|&b| b > header)
        .ok_or("a ray-tracing walk with nothing after it")?;
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in kept.iter().enumerate() {
        index[b] = if n < at { n } else { n + 1 };
    }
    let new = at;
    let map = |b: usize| if b == header { new } else { index[b] };
    let mut blocks: Vec<Block> = Vec::with_capacity(kept.len() + 1);
    let mut old = p.blocks;
    for &b in &kept {
        let mut block = std::mem::replace(
            &mut old[b],
            Block {
                offset: 0,
                preds: Vec::new(),
                phis: Vec::new(),
                insts: Vec::new(),
                exit: Exit::End,
            },
        );
        block.exit = match block.exit {
            Exit::Jump(t) => Exit::Jump(map(t)),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: map(taken),
                not_taken: map(not_taken),
            },
            e => e,
        };
        if b == exit {
            block.preds = outside.iter().map(|&k| index[old_preds[k]]).collect();
            block.preds.push(new);
            block.phis = std::mem::take(&mut phis);
        } else {
            block.preds = block.preds.iter().map(|&q| index[q]).collect();
        }
        blocks.push(block);
    }
    blocks.insert(
        new,
        Block {
            offset: site.header,
            preds: vec![index[pre]],
            phis: Vec::new(),
            insts: vec![query],
            exit: Exit::Jump(index[exit]),
        },
    );
    for block in &mut blocks {
        for phi in &mut block.phis {
            for a in &mut phi.args {
                *a = *subst.get(a).unwrap_or(a);
            }
        }
        for inst in &mut block.insts {
            for r in &mut inst.reads {
                r.1 = *subst.get(&r.1).unwrap_or(&r.1);
            }
        }
    }
    let mut inputs = p.inputs;
    inputs.extend(added_inputs);
    let mut p = Program {
        wave64: p.wave64,
        vgprs: p.vgprs,
        blocks,
        inputs,
    };
    dead_code(&mut p);
    Ok(p)
}

fn operand_reads_vgpr(op: &Operand, r: u8) -> bool {
    matches!(*op, Operand::Vector { reg, dwords } if reg <= r && r < reg.saturating_add(dwords))
}

fn explicit_vgpr_read(inst: &Inst, r: u8) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) if inst.machine.opcode == RAY_QUERY => {
            inst.reads.iter().any(|x| x.0 == Reg::V(r))
        }
        Fields::Valu(v) => {
            v.src.iter().any(|o| operand_reads_vgpr(o, r))
                || (v.dst.is_some_and(|d| operand_reads_vgpr(&d, r))
                    && (name.contains("mac")
                        || name == "v_writelane_b32"
                        || v.sdwa.is_some_and(|s| s.dst_sel < 6 && s.dst_unused == 2)))
        }
        Fields::Buffer { data, addr, .. } => {
            operand_reads_vgpr(addr, r)
                || ((name.contains("_store") || name.contains("_atomic_"))
                    && data.as_ref().is_some_and(|d| operand_reads_vgpr(d, r)))
        }
        Fields::Image { data, addr, .. } => {
            addr.iter().any(|a| operand_reads_vgpr(a, r))
                || ((name.contains("_store") || name.contains("_atomic_"))
                    && operand_reads_vgpr(data, r))
        }
        Fields::Flat { addr, data, .. } => [addr, data]
            .into_iter()
            .flatten()
            .any(|o| operand_reads_vgpr(o, r)),
        Fields::Ds { addr, data, .. } => addr.iter().chain(data).any(|o| operand_reads_vgpr(o, r)),
        Fields::Vintrp { src, .. } => operand_reads_vgpr(src, r),
        Fields::Exp { src, .. } => src.iter().flatten().any(|o| operand_reads_vgpr(o, r)),
        _ => true,
    }
}

/// Scalar `EXEC` and `Phi` values provably holding the same lane mask as `root_exec`.
fn same_exec_values(p: &Program, root_exec: Value) -> HashSet<Value> {
    let mut set = HashSet::from([root_exec]);
    loop {
        let mut grew = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if !phi.args.is_empty()
                    && phi.args.iter().all(|a| set.contains(a))
                    && set.insert(phi.value)
                {
                    grew = true;
                }
            }
            for inst in &block.insts {
                if inst.name() == "s_mov_b32"
                    && let [(Reg::S(_), src)] = inst.reads.as_slice()
                    && let [(Reg::S(_), dst)] = inst.writes.as_slice()
                    && set.contains(src)
                    && set.insert(*dst)
                {
                    grew = true;
                }
            }
        }
        if !grew {
            return set;
        }
    }
}

/// Whether `seeds` (and any non-walk `Phi` values derived from them) are
/// only used outside `walk` as implicit old-lane guards when overwriting `v<r>`.
/// Returns `Some(all_same_exec)` when safe, or `None` if an explicit read exists.
fn write_guard_only(
    p: &Program,
    walk: &[bool],
    seeds: &[Value],
    r: u8,
    same_exec: &HashSet<Value>,
) -> Option<bool> {
    let mut tracked: HashSet<Value> = seeds.iter().copied().collect();
    loop {
        let mut grew = false;
        for (b, block) in p.blocks.iter().enumerate() {
            if walk[b] {
                continue;
            }
            for phi in &block.phis {
                if phi.args.iter().any(|a| tracked.contains(a)) && tracked.insert(phi.value) {
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    let mut all_same_exec = true;
    for (b, block) in p.blocks.iter().enumerate() {
        if walk[b] {
            continue;
        }
        for inst in &block.insts {
            for &(reg, v) in &inst.reads {
                if tracked.contains(&v) {
                    if reg != Reg::V(r)
                        || inst.write(Reg::V(r)).is_none()
                        || explicit_vgpr_read(inst, r)
                    {
                        return None;
                    }
                    all_same_exec &= inst
                        .read(Reg::S(EXEC))
                        .is_some_and(|e| same_exec.contains(&e));
                }
            }
        }
    }
    Some(all_same_exec)
}

/// Whether removing `i` changes nothing but its results: ALU instructions
/// and memory reads. (Branches, stores, atomics, barriers, messages and
/// whatever this does not name stay.)
fn pure(i: &Inst) -> bool {
    let name = i.name();
    let load = name.contains("load") && !name.contains("lds");
    match &i.fields {
        Fields::Sop { .. } => {
            !(name.is_empty()
                || name.starts_with("s_setreg")
                || name.starts_with("s_setpc")
                || name.starts_with("s_swappc")
                || name.starts_with("s_set_gpr_idx")
                || name.starts_with("s_cbranch")
                || name.starts_with("s_rfe")
                || name.starts_with("s_round_mode")
                || name.starts_with("s_denorm_mode"))
        }
        Fields::Valu(_) => !name.is_empty(),
        Fields::Smem { .. } => name.starts_with("s_load") || name.starts_with("s_buffer_load"),
        Fields::Buffer { lds: false, .. } => load,
        Fields::Flat { lds: false, .. } => load,
        Fields::Ds { gds: false, .. } => {
            name.starts_with("ds_read")
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
        }
        Fields::Image { .. } => {
            name.starts_with("image_load")
                || name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name.starts_with("image_get")
        }
        _ => false,
    }
}

/// Removes the instructions and phis nothing reads ([`pure`] ones).
fn dead_code(p: &mut Program) {
    loop {
        let read: HashSet<Value> = p
            .blocks
            .iter()
            .flat_map(|b| {
                b.phis
                    .iter()
                    .flat_map(|phi| phi.args.iter().copied())
                    .chain(b.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)))
            })
            .collect();
        let mut removed = false;
        for block in &mut p.blocks {
            let before = block.insts.len() + block.phis.len();
            block
                .insts
                .retain(|i| !pure(i) || i.writes.iter().any(|w| read.contains(&w.1)));
            block.phis.retain(|phi| read.contains(&phi.value));
            removed |= block.insts.len() + block.phis.len() != before;
        }
        if !removed {
            return;
        }
    }
}

/// A spliced instruction's site, as its words hold it.
pub(super) struct Query {
    pub flags: u32,
    pub mask: u32,
    pub tlas_index: u8,
    pub t_min: u32,
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    pub t_max: u8,
    pub results: Vec<(u8, Kind)>,
}

impl Query {
    pub(super) fn of(inst: &Inst) -> Option<Query> {
        let m = &inst.machine;
        if m.encoding != Encoding::Vop3 || m.opcode != RAY_QUERY || m.words.first() != Some(&MAGIC)
        {
            return None;
        }
        let w = &m.words;
        let unpack = |x: u32| [x as u8, (x >> 8) as u8, (x >> 16) as u8];
        let mask_word = *w.get(2)?;
        let tlas_index = (mask_word >> 8) as u8;
        if tlas_index >= MAX_TLAS_REGISTERS {
            return None;
        }
        Some(Query {
            flags: *w.get(1)?,
            mask: mask_word & 0xFF,
            tlas_index,
            t_min: *w.get(3)?,
            origin: unpack(*w.get(4)?),
            direction: unpack(*w.get(5)?),
            t_max: *w.get(6)? as u8,
            results: w
                .get(7..)?
                .iter()
                .map(|&x| Some((x as u8, Kind::of(x >> 8)?)))
                .collect::<Option<_>>()?,
        })
    }
}

impl<'a> Lower<'a> {
    /// The ray query of a spliced walk ([`splice`]), when instruction `i`
    /// of block `b` is one: `TraceRayInline` in the lanes EXEC holds, an
    /// empty `Proceed` loop (no candidate needs a commit: the queries force
    /// opacity), then each result by its kind. Results it cannot compute
    /// are missing, as any value-only instruction's.
    pub(super) fn ray_query(&mut self, b: usize, i: usize) -> Option<Result<(), Stop>> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let q = Query::of(inst)?;
        if let Err(why) = self.lower_query(inst, b, i, &q) {
            for &(_, v) in &inst.writes {
                self.vals.insert(v, Val::Missing(why));
            }
        }
        Some(Ok(()))
    }

    fn lower_query(&mut self, inst: &Inst, b: usize, i: usize, q: &Query) -> Result<(), Why> {
        if self.s.m.paired_lanes() {
            return Err("a ray query with paired lanes");
        }
        let float = |l: &mut Self, r: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            l.float_of(v)
        };
        let [ox, oy, oz] = [q.origin[0], q.origin[1], q.origin[2]];
        let [dx, dy, dz] = [q.direction[0], q.direction[1], q.direction[2]];
        let origin = [float(self, ox)?, float(self, oy)?, float(self, oz)?];
        let direction = [float(self, dx)?, float(self, dy)?, float(self, dz)?];
        let t_max = float(self, q.t_max)?;
        let mut olds = Vec::with_capacity(q.results.len());
        for &(r, _) in &q.results {
            let old = match inst.read(Reg::V(r)).map(|v| self.i32_of(v)) {
                Some(Ok(x)) => x,
                // Lanes outside EXEC keep an undefined value: 0, as other
                // guarded writes do (the validator refuses undef reads).
                _ => self.s.m.i32(0),
            };
            olds.push(old);
        }
        let guard = self.guard(b, i)?;
        let tlas = self.tlas_handle(TLAS_REGISTER + q.tlas_index);
        let (i1, i32t, f32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.f32, self.s.t.void);
        let flags = self.s.m.i32(q.flags);
        let entry = self.s.entry;
        let query = self.s.op(
            entry,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            178,
            &[flags],
        );
        let at = self.begin_guarded(guard);
        let mask = self.s.m.i32(q.mask);
        let t_min = self.s.m.f32(q.t_min);
        // DXR leaves a ray undefined (a device may hang on it) where its
        // origin or direction is not finite, its direction is zero, or its
        // t-max is below its t-min or NaN; the console's walk misses it
        // (its box and triangle tests fail on NaN and on a zero direction),
        // and so does the proof's host (`World::query`). Such a lane traces
        // a ray of no length from the origin instead, which misses, and
        // answers a miss at its own t-max.
        let valid = self.valid_ray(origin, direction, t_min, t_max);
        let zero = self.s.m.f32(0);
        let unit = self.s.m.f32(1.0f32.to_bits());
        let cur = self.cur;
        let origin = origin.map(|x| self.s.m.select(cur, valid, x, zero));
        let direction = [
            self.s.m.select(cur, valid, direction[0], zero),
            self.s.m.select(cur, valid, direction[1], zero),
            self.s.m.select(cur, valid, direction[2], unit),
        ];
        let traced_t_max = self.s.m.select(cur, valid, t_max, t_min);
        let args = [
            query,
            tlas,
            flags,
            mask,
            origin[0],
            origin[1],
            origin[2],
            t_min,
            direction[0],
            direction[1],
            direction[2],
            traced_t_max,
        ];
        self.s.op(
            self.cur,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &args,
        );
        let (walk, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(self.cur, Term::Br(walk));
        let more = self.s.op(
            walk,
            "rayQuery_Proceed.i1",
            Attr::NoUnwind,
            i1,
            180,
            &[query],
        );
        self.s.m.terminate(walk, Term::CondBr(more, walk, done));
        self.cur = done;
        let status = self.s.op(
            done,
            "rayQuery_StateScalar.i32",
            Attr::ReadOnly,
            i32t,
            184,
            &[query],
        );
        // COMMITTED_TRIANGLE_HIT.
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        let hit = self.s.m.bin(done, Bin::And, hit, valid);
        let mut t = None;
        let mut values = Vec::with_capacity(q.results.len());
        for (&(_, kind), &old) in q.results.iter().zip(&olds) {
            let x = match kind {
                Kind::Hit => self.s.m.cast(done, Cast::ZExt, hit, i32t),
                Kind::T => {
                    let t = *t.get_or_insert_with(|| {
                        let committed = self.s.op(
                            done,
                            "rayQuery_StateScalar.f32",
                            Attr::ReadOnly,
                            f32t,
                            200,
                            &[query],
                        );
                        self.s.m.select(done, valid, committed, t_max)
                    });
                    self.s.m.cast(done, Cast::Bitcast, t, i32t)
                }
                Kind::Count => self.s.m.i32(0),
            };
            values.push((x, old));
        }
        let merged = self.end_guarded(at, &values);
        for (&(r, _), x) in q.results.iter().zip(merged) {
            if let Some(new) = inst.write(Reg::V(r)) {
                self.vals.insert(new, Val::I32(x));
            }
        }
        Ok(())
    }

    /// Whether a ray is one DXR defines: its origin and direction finite,
    /// its direction not zero, its t-max at or above its t-min. The compares
    /// are ordered, so a NaN fails each.
    fn valid_ray(&mut self, origin: [V; 3], direction: [V; 3], t_min: V, t_max: V) -> V {
        let at = self.cur;
        let inf = self.s.m.f32(f32::INFINITY.to_bits());
        let minus_inf = self.s.m.f32(f32::NEG_INFINITY.to_bits());
        let zero = self.s.m.f32(0);
        let mut ok = self.s.m.cmp(at, pred::OGE, t_max, t_min);
        for x in origin.into_iter().chain(direction) {
            let below = self.s.m.cmp(at, pred::OLT, x, inf);
            let above = self.s.m.cmp(at, pred::OGT, x, minus_inf);
            ok = self.s.m.bin(at, Bin::And, ok, below);
            ok = self.s.m.bin(at, Bin::And, ok, above);
        }
        let mut some = self.s.m.bool(false);
        for d in direction {
            let below = self.s.m.cmp(at, pred::OLT, d, zero);
            let above = self.s.m.cmp(at, pred::OGT, d, zero);
            some = self.s.m.bin(at, Bin::Or, some, below);
            some = self.s.m.bin(at, Bin::Or, some, above);
        }
        self.s.m.bin(at, Bin::And, ok, some)
    }

    /// An acceleration structure's handle (`t<register>` in
    /// [`ROOT_CBV_SPACE`]), made in the entry block and listed among the
    /// root SRVs; the module then needs ray-tracing tier 1.1.
    fn tlas_handle(&mut self, register: u8) -> V {
        if let Some(&(_, h)) = self.s.root_srvs.iter().find(|r| r.0 == register) {
            return h;
        }
        let r = self.s.m.i32(u32::from(register));
        let space = self.s.m.i32(ROOT_CBV_SPACE);
        let srv = self.s.m.i8(0);
        let bind = self.s.m.aggregate(self.s.t.bind, &[r, r, space, srv]);
        let f = self.s.m.bool(false);
        let entry = self.s.entry;
        let handle = self.s.t.handle;
        let h = self.s.op(
            entry,
            "createHandleFromBinding",
            Attr::ReadNone,
            handle,
            217,
            &[bind, r, f],
        );
        // RTAccelerationStructure.
        let h = self.s.annotate(entry, h, 16, 0);
        self.s.root_srvs.push((register, h));
        if !self.s.tlases.contains(&register) {
            self.s.tlases.push(register);
        }
        self.s.flags |= flags::RAYTRACING_TIER_1_1;
        h
    }
}

/// The `dx.resources` entry of an acceleration structure, SRV `id` at
/// `register`: a `struct.RaytracingAccelerationStructure` of resource kind 16
/// with an element type of i32 (tag 0, component type 4).
pub(in crate::emit) fn tlas_md(m: &mut Module, i32t: Ty, id: u32, register: u8, empty: Md) -> Md {
    let ty = m.named_struct("struct.RaytracingAccelerationStructure", vec![i32t]);
    let p = m.ptr(ty);
    let u = m.undef(p);
    let mut c = |v: u32| {
        let k = m.i32(v);
        m.md_value(k)
    };
    let (tag, i32_kind) = (c(0), c(4));
    let (id, space, register, count, kind, zero) = (
        c(id),
        c(ROOT_CBV_SPACE),
        c(u32::from(register)),
        c(1),
        c(16),
        c(0),
    );
    let element = m.md_node(vec![Some(tag), Some(i32_kind)]);
    let u = m.md_value(u);
    m.md_node(vec![
        Some(id),
        Some(u),
        Some(empty),
        Some(space),
        Some(register),
        Some(count),
        Some(kind),
        Some(zero),
        Some(element),
    ])
}

/// The acceleration structure's `PSV0` binding at `register`: a raw SRV (4)
/// of resource kind 16.
pub(in crate::emit) fn tlas_binding(register: u8) -> Binding {
    Binding {
        kind: 4,
        space: ROOT_CBV_SPACE,
        register: u32::from(register),
        dxil_kind: 16,
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, SITES, fingerprint, site_tlas_indices};

    /// Each site of `sites/` says what a walk can be: unique program keys,
    /// non-overlapping walks within each program, a skip path inside the walk,
    /// a cap exactly when a count is read, and disjoint ray/result registers.
    #[test]
    fn rayquery_sites_are_consistent() {
        for (n, (key, sites)) in SITES.iter().enumerate() {
            assert!(SITES[..n].iter().all(|(k, _)| k != key), "{key:#x}");
            assert!(!sites.is_empty(), "{key:#x}");
            assert!(site_tlas_indices(sites).is_ok(), "{key:#x}");
            for (i, site) in sites.iter().enumerate() {
                assert!(site.header < site.exit, "{key:#x} site {i}");
                for prev in &sites[..i] {
                    assert!(
                        site.exit <= prev.header || prev.exit <= site.header,
                        "{key:#x} overlapping walks"
                    );
                }
                assert!(
                    site.skip
                        .is_none_or(|s| (site.header..site.exit).contains(&s) && s != site.header),
                    "{key:#x} site {i}"
                );
                let counted = site.results.iter().any(|r| r.1 == Kind::Count);
                assert_eq!(site.cap.is_some(), counted, "{key:#x} site {i}");
                let mut ray: Vec<u8> = site.origin.into_iter().chain(site.direction).collect();
                ray.push(site.t_max);
                let mut distinct = ray.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(distinct.len(), ray.len(), "{key:#x} site {i}");
                let mut results: Vec<u8> = site.results.iter().map(|r| r.0).collect();
                results.sort_unstable();
                results.dedup();
                assert_eq!(results.len(), site.results.len(), "{key:#x} site {i}");
            }
        }
    }

    #[test]
    fn rayquery_kinds_round_trip_through_their_codes() {
        for k in [Kind::Hit, Kind::T, Kind::Count] {
            assert_eq!(Kind::of(k.code()), Some(k));
        }
        assert_eq!(Kind::of(3), None);
    }

    /// FNV-1a 64's published vectors: the empty input and "a".
    #[test]
    fn rayquery_fingerprint_is_fnv1a_64() {
        assert_eq!(fingerprint(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fingerprint(b"a"), 0xaf63_dc4c_8601_ec8c);
    }
}
