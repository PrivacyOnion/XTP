//! Title builds the host already mirrored: refit them, or skip them.
//!
//! The title's builder re-emits builds of structures it already has — its
//! per-frame refits (`PERFORM_UPDATE`, source = destination) of the world's
//! TLAS and of skinned BLAS above all. The host mirrored each one as a full
//! rebuild: it re-read the geometry, re-ran the decode passes and built a
//! new structure from scratch, every frame, whatever the build changed
//! ([`super::build_one`]).
//!
//! Two cheaper mirrors of a build whose address the host has already built,
//! both behind `XTP_RT_REFIT` (default on; `0` restores the full rebuild):
//!
//! - **Refit** ([`Plan::Refit`]): a title update of the structure the host
//!   already built there becomes a host update — the previous generation's
//!   result as the source, a new result as the destination. Sound when the
//!   description fields the DXR update contract holds fixed are unchanged
//!   ([`Identity`]): counts, formats, strides, input addresses and flags
//!   ("all other aspects of the description must exactly match the one
//!   from the original build"). The update still reads this frame's
//!   vertex, index and instance data — the decode and rewrite passes run
//!   as before; only the BVH construction is replaced by the cheaper refit.
//!   Without `ALLOW_UPDATE` on the previous build, or on any mismatch, the
//!   build is recorded whole, as before.
//! - **Skip** ([`Plan::Skip`]): an update whose every input is provably the
//!   one the last build read records nothing at all and publishes the last
//!   generation again. Provable per input range: the same host copy still
//!   holds the range, its bytes are the title memory's own and hash to
//!   what that build hashed ([`Shadow::unchanged`], [`Shadow::hash`]). A
//!   CPU write of the title's is in its memory as it happens, a completed
//!   GPU write of the host's is in the copy and the title memory at its
//!   copy back, and a declared or in-flight GPU write marks the copy
//!   ([`Shadow::gpu_written`], its busy ranges), so a range verifies only
//!   when its bytes are settled and equal, and a TLAS also needs the BLAS
//!   its instances resolve to unchanged, which a new build would
//!   re-resolve at the queue. The hash is only taken for inputs of at
//!   most a MiB: a larger build is refit, never skipped.
//!
//! A title build without `PERFORM_UPDATE` is always built as before: it
//! may change what the host cannot see.
//!
//! What remains unsound, and why the skip is still safe in practice: a
//! title that writes an input range after calling its builder, and reverts
//! it to the earlier bytes before the next build, could make two builds
//! hash alike; the skip then publishes one generation behind for a frame,
//! which the next build corrects.

use super::*;

/// Whether a build the host has already mirrored may be refit or skipped:
/// `XTP_RT_REFIT`, anything but `0`.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if super::tests::REFITS_OFF.get() {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = asked(std::env::var("XTP_RT_REFIT").ok().as_deref());
        if !on {
            tracing::warn!(
                "XTP_RT_REFIT=0: every title build is mirrored as a full rebuild, \
                 as before the refit and skip paths"
            );
        }
        on
    })
}

/// Whether `XTP_RT_REFIT`'s value leaves the refit paths on: anything but
/// `0`.
pub(super) fn asked(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// The most input a skipped build may name: the hash runs on the host, and
/// a larger build is refit, never skipped.
const SKIP_BYTES_LIMIT: u64 = 1 << 20;
/// The most ranges a skipped build may name.
const SKIP_RANGES_LIMIT: usize = 8;

/// A title input range a build reads, as its description names it. A
/// meshlet-packed index window's exact end is read from the packed data
/// itself, when the identity is verified.
enum InputSpan {
    /// `[start, start + bytes)`.
    Plain { start: u64, bytes: u64 },
    /// A meshlet-packed index buffer at `at` (word aligned) for `triangles`
    /// triangles ([`super::console::packed_bytes`]).
    Packed { at: u64, triangles: u32 },
}

/// An input range as the build that carried it read it: the extent, the
/// host copy that held it and the hash of the bytes it held then, all
/// filled by [`Identity::verify`] when a later build of the same address
/// compares against it. A range left unverified — no copy, past its end,
/// writes pending — verifies to no hash: the build is never skipped
/// against, only built or refit.
struct InputRange {
    span: InputSpan,
    start: u64,
    bytes: u64,
    shadow: Option<Arc<crate::shadow::Shadow>>,
    hash: Option<u64>,
}

impl InputRange {
    /// The range as its description names it, before it is verified.
    fn new(span: InputSpan) -> InputRange {
        let (start, bytes) = match span {
            InputSpan::Plain { start, bytes } => (start, bytes),
            InputSpan::Packed { .. } => (0, 0),
        };
        InputRange {
            span,
            start,
            bytes,
            shadow: None,
            hash: None,
        }
    }
}

/// What a mirrored build fixed about its inputs: the description fields
/// the DXR update contract holds fixed, and the title ranges it reads.
/// The next build of the same address compares its own against these to
/// refit or skip.
pub(super) struct Identity {
    /// Type, count, sanitized flags and layout, then one row per geometry,
    /// or the instance array's address for a TLAS.
    words: Vec<u64>,
    ranges: Vec<InputRange>,
    /// Whether the ranges are few and small enough to hash: a larger
    /// build's identity is words only, and it is never skipped against.
    verifiable: bool,
    /// Whether the build's own inputs carry `PERFORM_UPDATE`, read from the
    /// raw flags the sanitizing for the host's own build cannot see. Only
    /// such a build is refit or skipped: a title full build may change what
    /// the host cannot see, so it is always built as before.
    update: bool,
}

impl Identity {
    /// The identity of a title bottom-level build, from its raw
    /// descriptions, whose addresses [`super::triangles`] translates in its
    /// own copies. The ranges name a superset of what the build reads,
    /// wide by at most a stride and a word.
    ///
    /// # Safety
    /// The active layout supplies `NumDescs` readable CPU descriptions.
    pub(super) unsafe fn of_blas(inputs: &Inputs) -> Option<Identity> {
        let count = inputs.NumDescs;
        if count > D3D12_RAYTRACING_MAX_GEOMETRIES_PER_BOTTOM_LEVEL_ACCELERATION_STRUCTURE {
            return None;
        }
        let mut words = vec![
            inputs.Type.0 as u64,
            u64::from(count),
            sanitized_flags(inputs.Flags).0 as u64,
            inputs.DescsLayout.0 as u64,
        ];
        let mut ranges = Vec::new();
        for i in 0..count as usize {
            // SAFETY: the caller provides NumDescs CPU descriptions in the selected layout.
            let g = unsafe {
                let p = match inputs.DescsLayout {
                    D3D12_ELEMENTS_LAYOUT_ARRAY if !inputs.Anonymous.pGeometryDescs.is_null() => {
                        inputs.Anonymous.pGeometryDescs.add(i)
                    }
                    D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS
                        if !inputs.Anonymous.ppGeometryDescs.is_null() =>
                    {
                        *inputs.Anonymous.ppGeometryDescs.add(i)
                    }
                    _ => return None,
                };
                p.as_ref().copied()
            };
            let g = g?;
            if g.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                return None;
            }
            // SAFETY: the geometry type selects Triangles in our own copy.
            let t = unsafe { &g.Anonymous.Triangles };
            let raw_stride = t.VertexBuffer.StrideInBytes;
            let stride = raw_stride & console::STRIDE;
            let width: u64 = match t.VertexFormat {
                DXGI_FORMAT_R32G32B32_FLOAT => 12,
                DXGI_FORMAT_R32G32_FLOAT => console::QUANTIZED_VERTEX,
                DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_SNORM => 6,
                DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_SNORM => 4,
                _ => return None,
            };
            words.extend([
                g.Flags.0 as u64,
                t.IndexFormat.0 as u64,
                t.VertexFormat.0 as u64,
                u64::from(t.VertexCount),
                u64::from(t.IndexCount),
                t.VertexBuffer.StartAddress,
                raw_stride,
                t.IndexBuffer,
                t.Transform3x4,
            ]);
            if t.VertexCount != 0 && stride >= width {
                // The vertices, with a quantized mesh's 32-byte header
                // before them ([`super::triangles`]).
                let bytes = u64::from(t.VertexCount - 1) * stride + width;
                let (start, bytes) = match t.VertexFormat == DXGI_FORMAT_R32G32_FLOAT {
                    true => (
                        t.VertexBuffer
                            .StartAddress
                            .saturating_sub(console::QUANTIZED_HEADER),
                        console::QUANTIZED_HEADER + bytes,
                    ),
                    false => (t.VertexBuffer.StartAddress, bytes),
                };
                ranges.push(InputRange::new(InputSpan::Plain { start, bytes }));
            }
            let index_size: u64 = match t.IndexFormat {
                DXGI_FORMAT_UNKNOWN if t.IndexCount == 0 && t.IndexBuffer == 0 => 0,
                DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R16_TYPELESS => 2,
                DXGI_FORMAT_R32_UINT => 4,
                _ => return None,
            };
            if t.IndexFormat == DXGI_FORMAT_R16_TYPELESS {
                ranges.push(InputRange::new(InputSpan::Packed {
                    at: t.IndexBuffer & !3,
                    triangles: t.IndexCount / 3,
                }));
            } else if index_size != 0 {
                // Exactly the indices the build reads
                // ([`super::triangles`]): a word of slop would reach past
                // them into whatever the title packed after the buffer,
                // which no build of the indices reads.
                ranges.push(InputRange::new(InputSpan::Plain {
                    start: t.IndexBuffer,
                    bytes: u64::from(t.IndexCount) * index_size,
                }));
            }
            if t.Transform3x4 != 0 {
                ranges.push(InputRange::new(InputSpan::Plain {
                    start: t.Transform3x4,
                    bytes: 48,
                }));
            }
        }
        let verifiable = ranges.len() <= SKIP_RANGES_LIMIT
            && ranges.iter().map(|r| r.bytes).sum::<u64>() <= SKIP_BYTES_LIMIT;
        Some(Identity {
            update: inputs
                .Flags
                .contains(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE),
            words,
            ranges,
            verifiable,
        })
    }

    /// The identity of a title top-level build: its instance array, whose
    /// bytes the build reads whole ([`super::instances::rewrite`]).
    ///
    /// # Safety
    /// `inputs` is a top-level build's, whose active union member is the
    /// instance address.
    pub(super) unsafe fn of_tlas(inputs: &Inputs) -> Option<Identity> {
        // SAFETY: the caller selected TOP_LEVEL, whose active member is the instance address.
        let descs = unsafe { inputs.Anonymous.InstanceDescs };
        let ranges = (inputs.NumDescs != 0 && descs != 0)
            .then(|| {
                InputRange::new(InputSpan::Plain {
                    start: descs,
                    bytes: u64::from(inputs.NumDescs) * 64,
                })
            })
            .into_iter()
            .collect();
        Some(Identity {
            update: inputs
                .Flags
                .contains(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE),
            words: vec![
                inputs.Type.0 as u64,
                u64::from(inputs.NumDescs),
                sanitized_flags(inputs.Flags).0 as u64,
                inputs.DescsLayout.0 as u64,
                descs,
            ],
            ranges,
            verifiable: true,
        })
    }

    /// Whether every range was verified when this build was recorded: only
    /// then can a later build compare against it. An identity of no ranges
    /// (a TLAS of no instance) is verified.
    fn verified(&self) -> bool {
        self.verifiable
            && self
                .ranges
                .iter()
                .all(|r| r.shadow.is_some() && r.hash.is_some())
    }

    /// Resolves each range's host copy and hashes the bytes it holds now,
    /// for [`Self::unchanged_from`] and for the identity this build
    /// publishes. A range whose copy does not still hold the title
    /// memory's own bytes hashes to nothing: no hash is taken that the
    /// next build could not compare.
    fn verify(&mut self) {
        if !self.verifiable {
            return;
        }
        for range in &mut self.ranges {
            let extent = match range.span {
                InputSpan::Plain { start, bytes } => Some((start, bytes)),
                InputSpan::Packed { at, triangles } => {
                    console::packed_bytes(at, triangles).map(|bytes| (at, bytes))
                }
            };
            let Some((start, bytes)) = extent else {
                continue;
            };
            let Some(shadow) = crate::shadow::find(start, bytes) else {
                continue;
            };
            if !shadow.unchanged(start, bytes) {
                continue;
            }
            range.hash = shadow.hash(start, bytes);
            range.shadow = Some(shadow);
            range.start = start;
            range.bytes = bytes;
        }
    }

    /// Whether every input range still holds the bytes the previous build
    /// read, in the same host copy: nothing the build reads has moved, so
    /// it would build the last generation again. A range whose copy was
    /// not verified, here or there, is never matched.
    fn unchanged_from(&self, previous: &Identity) -> bool {
        self.ranges.len() == previous.ranges.len()
            && self.ranges.iter().zip(&previous.ranges).all(|(now, was)| {
                let (Some(now_shadow), Some(now_hash)) = (&now.shadow, now.hash) else {
                    return false;
                };
                let (Some(was_shadow), Some(was_hash)) = (&was.shadow, was.hash) else {
                    return false;
                };
                now.start == was.start
                    && now.bytes == was.bytes
                    && Arc::ptr_eq(now_shadow, was_shadow)
                    && now_hash == was_hash
            })
    }
}

/// What to record for a title build whose inputs `identity` describes,
/// given the structure last published at its address.
pub(super) enum Plan {
    /// Record nothing: the last structure at the address is the answer.
    Skip,
    /// An update of the last structure: its result as the source.
    Refit(u64),
    /// A full build, as before.
    Build,
}

/// The plan for a build at an address the host has already built, with the
/// identity of this call's inputs. Verifies the identity (the copies'
/// hashes) whatever the plan, so the structure this build publishes
/// carries it for the next.
pub(super) fn plan(
    previous: Option<&Structure>,
    identity: Option<&mut Identity>,
    list: &HostList,
) -> Plan {
    let Some(identity) = identity else {
        return Plan::Build;
    };
    if on() {
        identity.verify();
    }
    // Only a title `PERFORM_UPDATE` build is refit or skipped: it says
    // itself that it changes nothing a full build of the same inputs
    // would not, while a title full build may change what the host
    // cannot see, so it is always built as before.
    if !identity.update {
        return Plan::Build;
    }
    let Some(previous) = previous else {
        return Plan::Build;
    };
    if !previous.producer.available(&list.rt_recording()) {
        return Plan::Build;
    }
    let Some(previous_identity) = previous.identity.as_deref() else {
        return Plan::Build;
    };
    if identity.words != previous_identity.words {
        return Plan::Build;
    }
    // A BLAS's instances are none; a TLAS's descs name the BLASes its
    // build resolved at the queue: each must still resolve to the same
    // result, which a new build would bake into its own TLAS, or the skip
    // publishes one built over another BLAS's bytes.
    let map_unchanged = match previous.instances.as_ref() {
        None => true,
        Some(map) => {
            let candidates = registry().blas_candidates();
            match (
                instances::UploadMap::resolve(&candidates, &candidates),
                map.current(),
            ) {
                (None, None) => true,
                (Some(now), Some(was)) => {
                    instances_named_alike(identity, &was, &now, &list.rt_recording())
                }
                _ => false,
            }
        }
    };
    if previous_identity.verified() && identity.unchanged_from(previous_identity) && map_unchanged {
        note_skipped(previous.result.gpu());
        #[cfg(test)]
        super::tests::SKIPS.set(super::tests::SKIPS.get() + 1);
        return Plan::Skip;
    }
    if previous
        .flags
        .contains(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE)
    {
        note_refit(previous.result.gpu());
        #[cfg(test)]
        super::tests::REFITS.set(super::tests::REFITS.get() + 1);
        return Plan::Refit(previous.result.gpu());
    }
    Plan::Build
}

/// Whether every BLAS the instance descs of `identity` name still resolves
/// to the same result in both tables: the descs are byte-identical to the
/// last generation's (the words matched), so they name what its TLAS was
/// built over, and a new build would rewrite them through `now`. A BLAS
/// either table names that no desc reads is none of this TLAS's business,
/// and one rebuilt or refit in `recording` itself, whose slot update is
/// still deferred ([`super::BuildSlot::submit`]), leaves both tables on its
/// previous generation: never alike, for the skip would publish a TLAS the
/// queue would not build.
fn instances_named_alike(
    identity: &Identity,
    was: &instances::UploadMap,
    now: &instances::UploadMap,
    recording: &Arc<()>,
) -> bool {
    for range in &identity.ranges {
        let (start, bytes) = match range.span {
            InputSpan::Plain { start, bytes } => (start, bytes),
            // A TLAS's only range is its instance array, and it is plain.
            InputSpan::Packed { .. } => return false,
        };
        let Some(shadow) = range.shadow.as_ref() else {
            return false;
        };
        // Each instance desc is 64 bytes, the BLAS it names in the last 8.
        for i in 0..bytes / 64 {
            let Some(named) = shadow.word(start + i * 64 + 56) else {
                return false;
            };
            if registry().pending_blas(named, recording) {
                return false;
            }
            let alike = match (was.result_at(named), now.result_at(named)) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            if !alike {
                return false;
            }
        }
    }
    true
}

/// Logs a skipped build at powers of two.
fn note_skipped(source: u64) {
    static SKIPPED: AtomicU64 = AtomicU64::new(0);
    let skipped = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(
            source = format_args!("{source:#x}"),
            skipped,
            "host DXR build skipped: the title re-emitted its last build unchanged"
        );
    }
}

/// Logs a refit at powers of two.
fn note_refit(source: u64) {
    static REFIT: AtomicU64 = AtomicU64::new(0);
    let refit = REFIT.fetch_add(1, Ordering::Relaxed) + 1;
    if refit.is_power_of_two() {
        tracing::info!(
            source = format_args!("{source:#x}"),
            refit,
            "host DXR build refit: the title updated a structure the host has built"
        );
    }
}
