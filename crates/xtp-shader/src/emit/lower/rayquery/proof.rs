//! The proof by play (`docs/analysis/rt-dxr.md` section 5.3): a walk is
//! spliced only once the program, played with the walk and played with the
//! host query in its place, gives the same answers on synthetic worlds.
//!
//! Each world is one wave of the program, from its entry, on inputs of the
//! play's own ([`Play`]): every user SGPR points at a table whose 16-byte
//! slots are buffer descriptors, every buffer holds positive floats whose
//! halves are sane f16s too (so a ray reads as one in any record layout),
//! except the descriptor the site names as the structure's
//! ([`Site::tlas`]), which points at the world. The guest is played to the
//! walk's header; the world is then built around the rays it holds there
//! (`world::around`), laid out in the console's format, and the guest goes
//! on through the walk and to its end. The spliced program is played from
//! its entry on the same inputs, its query answered by DXR's rules on the
//! same world ([`World::query`]). The proof holds when:
//!
//! * the lanes that leave the walk are the lanes the query answered;
//! * at the walk's exit, in each of them, each result the site names is
//!   what the host answered, by its kind ([`Kind`]), a distance
//!   (`Kind::T`) within float rounding; the registers the site keeps hold
//!   what they held on entry;
//! * both programs make the same stores, in the same order, from the same
//!   lanes, at the same addresses, of the same words, bit for bit. Where the
//!   walk's t and the host's agree within rounding, the spliced program's
//!   query answers with the walk's own bits, so that the only tolerance is
//!   on the distances the site names, never on what the code after the walk
//!   makes of them (Codex review of eb7d7d8, point 2).
//!
//! Lanes where the console and DXR are known to differ are left out and
//! counted: a candidate at t-min or t-max, a walk past its iteration cap
//! (`Kind::T`, `Kind::Count`), and rays that graze a triangle's edge, where
//! float rounding decides; their stores' words are not compared (their
//! lanes and addresses are). A lane past its cap must have run the cap's
//! intersections, and the lanes left out may be a quarter of those compared
//! at most (point 3). A walk that reads memory outside its world, an
//! instruction the machine has no model of, or worlds that leave the walk
//! unexercised refuse the proof.

use std::collections::HashMap;

use super::play::{BvhRay, Env, Fail, LANES, Machine, QueryRay, Wave, lanes};
use super::world::{self, Answer, Layout, Ray, Rng, Root, World, root_pointer};
use super::{Kind, Site, Why, site_tlas_indices, splice_all};
use crate::ir::{EXEC, Inst, Program, Reg};
use crate::native::{NativeProgram, RootType, StageIo};

/// User-data tables: 1 MiB each from here, by user SGPR.
const TABLES: u64 = 0x1000_0000;
/// The buffers the tables' descriptors point at, 64 MiB each.
const BUFFERS: u64 = 0x40_0000_0000;
/// The worlds: each TLAS at `WORLD + idx * WORLD_STRIDE`, its BLASes after
/// it (base over 256 fits in a dword, as 32-bit BVH walks keep it).
const WORLD: u64 = 0x80_0000_0000;
const WORLD_STRIDE: u64 = 0x04_0000_0000;
/// Records of the play's buffers, and their count.
const STRIDE: u32 = 32;
const RECORDS: u32 = 0x10_0000;
/// The worlds a proof plays.
pub(crate) const WORLDS: u64 = 40;
/// Instructions one play may run.
const BUDGET: u64 = 4_000_000;

/// What the play saw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Report {
    pub worlds: u64,
    /// Lanes whose results were compared, and of those, hits.
    pub lanes: usize,
    pub hits: usize,
    /// Lanes left out: a candidate at t-min or t-max, a walk past its cap,
    /// a ray grazing an edge.
    pub edges: usize,
    pub capped: usize,
    pub fragile: usize,
    /// Instructions both machines ran.
    pub instructions: u64,
}

/// Why a proof failed: in which world, at which instruction, and what was
/// seen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Failure {
    pub seed: u64,
    pub offset: usize,
    pub why: Why,
    pub detail: String,
}

/// A descriptor of a buffer at `base`: 32-byte records, a 32-bit float
/// format with its channels in order.
fn descriptor(base: u64, stride: u32, records: u32) -> [u32; 4] {
    let dst_sel = 4 | 5 << 3 | 6 << 6 | 7 << 9;
    [
        base as u32,
        (base >> 32) as u32 & 0xFFFF | stride << 16,
        records,
        dst_sel | 22 << 12,
    ]
}

/// A positive float in [2^-7, 2^9) whose two halves are sane f16s, in
/// [1, 4) and [0.25, 8).
fn sane(h: u64) -> u32 {
    let exponent = 120 + (h & 15) as u32;
    let high = (h >> 4 & 0x7F) as u32;
    let low_exponent = 13 + (h >> 11) as u32 % 5;
    let low = low_exponent << 10 | (h >> 16 & 0x3FF) as u32;
    exponent << 23 | high << 16 | low
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    z = (z ^ (z >> 33)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    z ^ (z >> 33)
}

/// One play's worlds outside the wave.
pub(crate) struct Play {
    seed: u64,
    /// Distinct structure descriptors `(user_sgpr, byte_offset)`, indexed by `tlas`.
    tlases: Vec<(u8, u32)>,
    /// Each TLAS header's root pointer before its world is laid out.
    roots: Vec<u32>,
    layouts: Vec<Option<Layout>>,
    worlds: Vec<Option<World>>,
    /// Each site's header offset, matching `answers` and `agreed` indices.
    site_offsets: Vec<usize>,
    /// The guest walk's byte range, where reads must be the world's.
    walk: Option<(usize, usize)>,
    /// Memory the test planted (records it controls).
    pub planted: HashMap<u64, u32>,
    pub stores: Vec<(usize, u64, u32)>,
    pub answers: Vec<[Option<Answer>; LANES]>,
    /// The walk's t in each lane where it was left, which the query
    /// answers in place of its own where the two agree within rounding.
    agreed: Vec<[Option<u32>; LANES]>,
    /// The intersections each lane made in the walk.
    pub intersections: [u64; LANES],
}

impl Play {
    pub fn new(seed: u64, sites: &[Site], tlas_indices: &[u8], root: u32) -> Self {
        let mut tlases: Vec<(u8, u32)> = Vec::new();
        for (site, &idx) in sites.iter().zip(tlas_indices) {
            if usize::from(idx) == tlases.len() {
                tlases.push((site.tlas.user_sgpr, u32::from(site.tlas.offset)));
            }
        }
        let n_tlas = tlases.len().max(1);
        Play {
            seed,
            tlases,
            roots: vec![root; n_tlas],
            layouts: vec![None; n_tlas],
            worlds: vec![None; n_tlas],
            site_offsets: sites.iter().map(|s| s.header).collect(),
            walk: None,
            planted: HashMap::new(),
            stores: Vec::new(),
            answers: vec![[None; LANES]; sites.len()],
            agreed: vec![[None; LANES]; sites.len()],
            intersections: [0; LANES],
        }
    }

    fn world_base(idx: usize) -> u64 {
        WORLD + idx as u64 * WORLD_STRIDE
    }

    fn world_end(&self) -> u64 {
        WORLD + self.tlases.len() as u64 * WORLD_STRIDE
    }

    /// The buffer a table slot's descriptor points at.
    pub fn buffer(user_sgpr: u8, offset: u32) -> u64 {
        BUFFERS + (u64::from(user_sgpr) * 256 + u64::from(offset / 16 % 256)) * 0x400_0000
    }
}

impl Env for Play {
    fn load(&mut self, inst: &Inst, at: u64) -> Result<u32, Why> {
        if let Some(&x) = self.planted.get(&at) {
            return Ok(x);
        }
        if (WORLD..self.world_end()).contains(&at) {
            let idx = ((at - WORLD) / WORLD_STRIDE) as usize;
            if at == Self::world_base(idx) + 0x30 {
                return Ok(self.roots[idx]);
            }
            return self.layouts[idx]
                .as_ref()
                .and_then(|l| l.memory.get(&at).copied())
                .ok_or("the play reads world memory that was never planted");
        }
        if self
            .walk
            .is_some_and(|(a, b)| (a..b).contains(&inst.machine.offset))
        {
            return Err("the walk reads memory outside its world");
        }
        if (TABLES..TABLES + 0x40 * 0x10_0000).contains(&at) {
            let k = ((at - TABLES) / 0x10_0000) as u8;
            let offset = ((at - TABLES) % 0x10_0000) as u32;
            let slot = offset & !15;
            let d = if let Some(idx) = self.tlases.iter().position(|&t| t == (k, slot)) {
                descriptor(Self::world_base(idx), 0, 0x1000_0000)
            } else {
                descriptor(Self::buffer(k, slot), STRIDE, RECORDS)
            };
            return Ok(d[(offset / 4 % 4) as usize]);
        }
        if (BUFFERS..WORLD).contains(&at) {
            return Ok(sane(mix(at ^ self.seed.rotate_left(17))));
        }
        Err("a read outside the play's memory")
    }

    fn store(&mut self, _: &Inst, lane: usize, at: u64, value: u32) -> Result<(), Why> {
        if !(BUFFERS..WORLD).contains(&at) {
            return Err("a store outside the play's buffers");
        }
        self.stores.push((lane, at, value));
        Ok(())
    }

    fn intersect(&mut self, lane: usize, base: u64, ray: &BvhRay) -> Result<[u32; 4], Why> {
        self.intersections[lane] += 1;
        if !(WORLD..self.world_end()).contains(&base) {
            return Err("an intersection without a world");
        }
        let idx = ((base - WORLD) / WORLD_STRIDE) as usize;
        self.layouts[idx]
            .as_ref()
            .ok_or("an intersection without a world")?
            .intersect(base, ray)
    }

    fn query(
        &mut self,
        lane: usize,
        site_offset: usize,
        tlas: u8,
        ray: &QueryRay,
    ) -> Result<(bool, f32), Why> {
        let s_idx = self
            .site_offsets
            .iter()
            .position(|&o| o == site_offset)
            .ok_or("a query without a site")?;
        let answer = self
            .worlds
            .get(usize::from(tlas))
            .and_then(|w| w.as_ref())
            .ok_or("a query without a world")?
            .query(ray);
        self.answers[s_idx][lane] = Some(answer);
        let t = match self.agreed[s_idx][lane] {
            Some(walk) if close(f32::from_bits(walk), answer.t) => f32::from_bits(walk),
            _ => answer.t,
        };
        Ok((answer.hit, t))
    }
}

/// A wave of `native` at its entry, group `group`: user SGPRs at the play's
/// tables, small root constants, the group id, thread ids, EXEC full, the
/// rest noise.
fn wave(p: &Program, native: &NativeProgram, seed: u64, group: u32) -> Result<Wave, Why> {
    let StageIo::Cs(io) = &native.io else {
        return Err("a proof by play of a program that is not a compute program");
    };
    if io.threads != [LANES as u32, 1, 1] {
        return Err("a proof by play of a group that is not one wave of 32");
    }
    let mut rng = Rng::new(mix(seed ^ 0x5741_5645));
    let mut noise = || rng.bits() as u32;
    let mut w = Wave {
        s: std::array::from_fn(|_| noise()),
        scc: false,
        v: (0..usize::from(p.vgprs).max(1))
            .map(|_| std::array::from_fn(|_| noise()))
            .collect(),
        lds: (0..(io.lds_bytes() / 4).max(1)).map(|_| noise()).collect(),
    };
    for k in 0..io.user_sgprs() {
        w.s[usize::from(k)] = (TABLES + u64::from(k) * 0x10_0000) as u32;
    }
    for rp in &native.layout {
        if rp.root == RootType::Constants {
            let base = usize::from(native.stage.user_sgpr(rp.user_data));
            for j in 0..rp.sgprs as usize {
                if base + j < usize::from(io.user_sgprs()) {
                    w.s[base + j] = (mix(seed ^ ((base + j) as u64) ^ 0x434F_4E53) % 32) as u32;
                }
            }
        }
    }
    let (ids, info) = io.system_sgprs();
    for (n, id) in ids.iter().enumerate() {
        if let Some(s) = id {
            w.s[usize::from(*s)] = if n == 0 { group } else { 0 };
        }
    }
    if let Some(s) = info {
        w.s[usize::from(s)] = 0;
    }
    for k in 0..io.thread_id_vgprs() {
        w.v[usize::from(k)] = std::array::from_fn(|l| if k == 0 { l as u32 } else { 0 });
    }
    w.s[usize::from(EXEC)] = u32::MAX;
    w.s[usize::from(EXEC) + 1] = 0;
    Ok(w)
}

/// Whether the walk's distance `walk` is the host's `host` within float
/// rounding (a NaN never is, but for the same bits).
fn close(walk: f32, host: f32) -> bool {
    (walk - host).abs() <= 1e-4 * host.abs().max(1.0) || walk.to_bits() == host.to_bits()
}

/// Lane `l`'s ray where the walk starts, from the site's registers.
fn ray_of(w: &Wave, site: &Site, l: usize) -> Ray {
    let f = |r: u8| f32::from_bits(w.v[usize::from(r)][l]);
    Ray {
        origin: site.origin.map(f),
        direction: site.direction.map(f),
        t_max: f(site.t_max),
    }
}

/// The values a walk leaves, lane by lane, where the code after it starts.
#[derive(Debug, Clone)]
struct Exit {
    exec: u32,
    regs: Vec<(u8, Kind, [u32; LANES])>,
}

/// What builds a world from the rays at a walk's header (lane, ray).
pub(crate) type Build<'a> = dyn FnMut(&[(usize, Ray)], &mut Rng) -> World + 'a;
type SiteBuild<'a> = dyn FnMut(&Site, &[(usize, Ray)], &mut Rng) -> World + 'a;

/// One world played both ways: the guest's exit and stores, the spliced
/// program's answers and stores.
pub(crate) struct Played {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "the tests build their WARP scene from it")
    )]
    pub world: World,
    site_exits: Vec<Option<Exit>>,
    entry_execs: Vec<u32>,
    pub guest: Vec<(usize, u64, u32)>,
    pub host: Vec<(usize, u64, u32)>,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "legacy single-site answers used by rayquery_tests"
        )
    )]
    pub answers: [Option<Answer>; LANES],
    site_answers: Vec<[Option<Answer>; LANES]>,
    /// The intersections each lane made in each guest walk.
    site_intersections: Vec<[u64; LANES]>,
    pub instructions: u64,
}

/// The two machines of a proof and where the walks are.
pub(crate) struct Prover<'a> {
    sites: &'a [Site],
    tlas_indices: Vec<u8>,
    native: &'a NativeProgram,
    guest_p: &'a Program,
    host_p: &'a Program,
    guest: Machine<'a>,
    host: Machine<'a>,
    headers: Vec<usize>,
    exits: Vec<usize>,
    skips: Vec<Option<usize>>,
}

fn block_at(p: &Program, offset: usize) -> Result<usize, Why> {
    let mut at = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.offset == offset);
    match (at.next(), at.next()) {
        (Some((b, _)), None) => Ok(b),
        _ => Err("a ray-tracing walk whose header or exit is not one block"),
    }
}

fn fail(seed: u64, f: Fail) -> Failure {
    Failure {
        seed,
        offset: f.offset,
        why: f.why,
        detail: String::new(),
    }
}

impl<'a> Prover<'a> {
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "single-site helper used by rayquery_tests")
    )]
    pub fn new(
        site: &'a Site,
        native: &'a NativeProgram,
        guest_p: &'a Program,
        host_p: &'a Program,
    ) -> Result<Self, Why> {
        Self::new_all(std::slice::from_ref(site), vec![0], native, guest_p, host_p)
    }

    pub fn new_all(
        sites: &'a [Site],
        tlas_indices: Vec<u8>,
        native: &'a NativeProgram,
        guest_p: &'a Program,
        host_p: &'a Program,
    ) -> Result<Self, Why> {
        let headers = sites
            .iter()
            .map(|s| block_at(guest_p, s.header))
            .collect::<Result<_, _>>()?;
        let exits = sites
            .iter()
            .map(|s| block_at(guest_p, s.exit))
            .collect::<Result<_, _>>()?;
        let skips = sites
            .iter()
            .map(|s| s.skip.map(|k| block_at(guest_p, k)).transpose())
            .collect::<Result<_, _>>()?;
        Ok(Prover {
            sites,
            tlas_indices,
            native,
            guest_p,
            host_p,
            guest: Machine::new(guest_p, native.float_mode)?,
            host: Machine::new(host_p, native.float_mode)?,
            headers,
            exits,
            skips,
        })
    }

    /// Plays world `seed` of thread group `group`, of root `root`, both ways.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "single-site helper used by rayquery_tests")
    )]
    pub fn play(
        &self,
        seed: u64,
        group: u32,
        root: Root,
        plant: &HashMap<u64, u32>,
        build: &mut Build,
    ) -> Result<Played, Failure> {
        self.play_with(seed, group, root, plant, &mut |_, rays, rng| {
            build(rays, rng)
        })
    }

    fn play_with(
        &self,
        seed: u64,
        group: u32,
        root: Root,
        plant: &HashMap<u64, u32>,
        build: &mut SiteBuild,
    ) -> Result<Played, Failure> {
        let first_off = self.sites.first().map_or(0, |s| s.header);
        let err = |why| Failure {
            seed,
            offset: first_off,
            why,
            detail: String::new(),
        };
        let mut rng = Rng::new(mix(seed.wrapping_add(0x0057_4F52_4C44)));
        let mut budget = BUDGET;
        let mut env = Play::new(seed, self.sites, &self.tlas_indices, root_pointer(root));
        env.planted = plant.clone();
        let mut w = wave(self.guest_p, self.native, seed, group).map_err(err)?;

        let mut site_exits: Vec<Option<Exit>> = vec![None; self.sites.len()];
        let mut entry_execs = vec![0u32; self.sites.len()];
        let mut site_intersections = vec![[0u64; LANES]; self.sites.len()];
        let mut cur = 0usize;
        let mut active: Option<(usize, [u64; LANES])> = None;

        while let Some(b) = {
            let stop = |blk: usize| match active {
                Some((s_idx, _)) => blk == self.exits[s_idx],
                None => self
                    .sites
                    .iter()
                    .enumerate()
                    .any(|(i, _)| blk == self.headers[i] || self.skips[i] == Some(blk)),
            };
            self.guest
                .run(&mut w, &mut env, cur, stop, &mut budget)
                .map_err(|f| fail(seed, f))?
        } {
            if let Some((s_idx, before_counts)) = active.take() {
                let site = &self.sites[s_idx];
                site_exits[s_idx] = Some(Exit {
                    exec: w.exec(),
                    regs: site
                        .results
                        .iter()
                        .map(|&(r, k)| (r, k, w.v[usize::from(r)]))
                        .collect(),
                });
                for l in 0..LANES {
                    site_intersections[s_idx][l] = env.intersections[l] - before_counts[l];
                }
                env.walk = None;
                cur = b;
            } else if let Some(s_idx) = self
                .sites
                .iter()
                .enumerate()
                .position(|(i, _)| self.headers[i] == b || self.skips[i] == Some(b))
            {
                let site = &self.sites[s_idx];
                let tlas_idx = usize::from(self.tlas_indices[s_idx]);
                let entry_exec = w.exec();
                entry_execs[s_idx] = entry_exec;
                let walked = b == self.headers[s_idx];
                if env.worlds[tlas_idx].is_none() {
                    let world = if walked {
                        let rays: Vec<(usize, Ray)> = lanes(entry_exec)
                            .map(|l| (l, ray_of(&w, site, l)))
                            .collect();
                        build(site, &rays, &mut rng)
                    } else {
                        World::empty()
                    };
                    let layout = Layout::new(&world, Play::world_base(tlas_idx), &mut rng);
                    if walked && (world.root != root || layout.root != env.roots[tlas_idx]) {
                        return Err(err("a world whose root is not the one planted"));
                    }
                    env.worlds[tlas_idx] = Some(world);
                    env.layouts[tlas_idx] = Some(layout);
                }
                if walked {
                    env.walk = Some((site.header, site.exit));
                }
                active = Some((s_idx, env.intersections));
                cur = b;
            }
        }
        let guest = std::mem::take(&mut env.stores);
        let guest_instructions = BUDGET - budget;

        // The spliced program, from its entry, its queries answering each
        // walk's t where the two agree.
        let mut budget = BUDGET;
        let mut host_env = Play::new(seed, self.sites, &self.tlas_indices, root_pointer(root));
        host_env.planted = plant.clone();
        host_env.layouts = env.layouts;
        host_env.worlds = env.worlds;
        for (s_idx, exit_opt) in site_exits.iter().enumerate() {
            if let Some(exit) = exit_opt
                && let Some(regs) = exit.regs.iter().find(|r| r.1 == Kind::T)
            {
                let active_lanes = if self.sites[s_idx].kept.contains(&Reg::S(EXEC)) {
                    exit.exec
                } else {
                    entry_execs[s_idx]
                };
                for l in lanes(active_lanes) {
                    host_env.agreed[s_idx][l] = Some(regs.2[l]);
                }
            }
        }
        let mut w = wave(self.host_p, self.native, seed, group).map_err(err)?;
        self.host
            .run(&mut w, &mut host_env, 0, |_| false, &mut budget)
            .map_err(|f| fail(seed, f))?;
        let site_answers = host_env.answers;
        let answers = site_answers.first().copied().unwrap_or([None; LANES]);
        let world = host_env
            .worlds
            .into_iter()
            .next()
            .flatten()
            .unwrap_or_else(World::empty);
        let host = std::mem::take(&mut host_env.stores);
        Ok(Played {
            world,
            site_exits,
            entry_execs,
            guest,
            host,
            answers,
            site_answers,
            site_intersections,
            instructions: guest_instructions + BUDGET - budget,
        })
    }

    /// Compares one world's two plays into `report`.
    pub fn compare(&self, seed: u64, played: &Played, report: &mut Report) -> Result<(), Failure> {
        let mut left_out = 0u32;
        for (s_idx, site) in self.sites.iter().enumerate() {
            let wrong = |why: Why, detail: String| Failure {
                seed,
                offset: site.header,
                why,
                detail,
            };
            let entered = played.site_answers[s_idx].iter().any(Option::is_some);
            let answered = (0..LANES)
                .filter(|&l| played.site_answers[s_idx][l].is_some())
                .fold(0u32, |m, l| m | 1 << l);
            let Some(exit) = &played.site_exits[s_idx] else {
                if entered {
                    return Err(wrong(
                        "a ray-tracing walk whose lanes at its exit are not the query's",
                        format!("{answered:#x} answered, guest bypassed walk"),
                    ));
                }
                continue;
            };
            let entry_exec = played.entry_execs[s_idx];
            let keep_exec = site.kept.contains(&Reg::S(EXEC));
            if keep_exec && entered && exit.exec != entry_exec {
                return Err(wrong(
                    "a ray-tracing walk that does not keep EXEC",
                    format!("{entry_exec:#x} on entry, {:#x} on exit", exit.exec),
                ));
            }
            let expected_lanes = if keep_exec { exit.exec } else { entry_exec };
            if entered && answered != expected_lanes {
                return Err(wrong(
                    "a ray-tracing walk whose lanes at its exit are not the query's",
                    format!("{answered:#x} answered, {expected_lanes:#x} on exit"),
                ));
            }
            for l in lanes(expected_lanes) {
                let Some(answer) = played.site_answers[s_idx][l] else {
                    return Err(wrong(
                        "a lane leaves the walk that the query does not answer",
                        format!("lane {l}"),
                    ));
                };
                let value = |kind: Kind| exit.regs.iter().find(|r| r.1 == kind).map(|r| r.2[l]);
                if let (Some(cap), Some(count)) = (site.cap, value(Kind::Count))
                    && count > cap
                {
                    if played.site_intersections[s_idx][l] < u64::from(cap) {
                        return Err(wrong(
                            "a ray-tracing walk that claims its cap without reaching it",
                            format!(
                                "lane {l}: count {count:#x} after {} intersections",
                                played.site_intersections[s_idx][l]
                            ),
                        ));
                    }
                    report.capped += 1;
                    left_out |= 1 << l;
                    continue;
                }
                if answer.edge {
                    report.edges += 1;
                    left_out |= 1 << l;
                    continue;
                }
                if answer.fragile {
                    report.fragile += 1;
                    left_out |= 1 << l;
                    continue;
                }
                let hit = value(Kind::Hit).map(|x| x != 0);
                if hit.is_some_and(|h| h != answer.hit) {
                    return Err(wrong(
                        "a ray-tracing walk whose hit is not the host's",
                        format!("lane {l}: walk {hit:?}, host {answer:?}"),
                    ));
                }
                if let Some(t) = value(Kind::T) {
                    let t = f32::from_bits(t);
                    if !close(t, answer.t) {
                        return Err(wrong(
                            "a ray-tracing walk whose t is not the host's",
                            format!("lane {l}: walk {t}, host {answer:?}"),
                        ));
                    }
                }
                report.lanes += 1;
                report.hits += usize::from(answer.hit);
            }
        }
        let first_off = self.sites.first().map_or(0, |s| s.header);
        let wrong = |why: Why, detail: String| Failure {
            seed,
            offset: first_off,
            why,
            detail,
        };
        let (g, h) = (&played.guest, &played.host);
        if g.len() != h.len() {
            return Err(wrong(
                "a spliced program that stores elsewhere than its walk's",
                format!("{} stores and {}", g.len(), h.len()),
            ));
        }
        for (n, (&(l, at, x), &(hl, hat, y))) in g.iter().zip(h).enumerate() {
            if (l, at) != (hl, hat) {
                return Err(wrong(
                    "a spliced program that stores elsewhere than its walk's",
                    format!("store {n}: lane {l} at {at:#x}, then lane {hl} at {hat:#x}"),
                ));
            }
            if x != y && left_out >> l & 1 == 0 {
                return Err(wrong(
                    "a spliced program that stores other values than its walk",
                    format!("store {n}, lane {l} at {at:#x}: walk {x:#x}, query {y:#x}"),
                ));
            }
        }
        Ok(())
    }

    /// Plays the proof's worlds.
    pub fn prove(&self) -> Result<Report, Failure> {
        let mut report = Report::default();
        let mut misses = 0;
        for seed in 0..WORLDS {
            let root = match seed % 10 {
                0 => Root::Empty,
                1 | 6 => Root::Instance,
                _ => Root::Box,
            };
            let group = (mix(seed) % 64) as u32;
            let played = self.play_with(
                seed,
                group,
                root,
                &HashMap::new(),
                &mut |site, rays, rng| world::around(rays, root, u32::from(site.mask), rng),
            )?;
            let before = report.lanes - report.hits;
            self.compare(seed, &played, &mut report)?;
            misses += report.lanes - report.hits - before;
            report.worlds += 1;
            report.instructions += played.instructions;
        }
        let left_out = report.edges + report.fragile + report.capped;
        if report.hits < 64 || misses < 64 || left_out > report.lanes / 4 {
            return Err(Failure {
                seed: 0,
                offset: self.sites.first().map_or(0, |s| s.header),
                why: "a proof by play whose worlds do not exercise the walk",
                detail: format!("{report:?}"),
            });
        }
        Ok(report)
    }
}

/// Proves all walks at `sites` in `p` by play.
pub(crate) fn prove_all(
    p: &Program,
    native: &NativeProgram,
    sites: &[Site],
    tlas_indices: &[u8],
) -> Result<Report, Failure> {
    let first_off = sites.first().map_or(0, |s| s.header);
    let failure = |why| Failure {
        seed: 0,
        offset: first_off,
        why,
        detail: String::new(),
    };
    let spliced = splice_all(p.clone(), sites, tlas_indices).map_err(|(offset, why)| Failure {
        seed: 0,
        offset,
        why,
        detail: String::new(),
    })?;
    Prover::new_all(sites, tlas_indices.to_vec(), native, p, &spliced)
        .map_err(failure)?
        .prove()
}

/// Proves the single walk at `site` in `p` by play.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "single-site helper used by rayquery_tests")
)]
pub(crate) fn prove(p: &Program, native: &NativeProgram, site: &Site) -> Result<Report, Failure> {
    let (_, indices) = site_tlas_indices(std::slice::from_ref(site)).map_err(|why| Failure {
        seed: 0,
        offset: site.header,
        why,
        detail: String::new(),
    })?;
    prove_all(p, native, std::slice::from_ref(site), &indices)
}
