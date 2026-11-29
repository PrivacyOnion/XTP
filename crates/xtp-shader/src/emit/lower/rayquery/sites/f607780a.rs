//! `f607780aa8e502d0`, two sequential shadow-trace walks (`with-far`):
//!
//! Described by hand from its container's compute program (never committed):
//!
//! * the near walk runs from 0x438 to 0xb38; at entry v[16,47,17] hold the
//!   origin, v[19,21,5] the direction and v14 t-max, with t-min 0, mask 0x40,
//!   FORCE_OPAQUE | ACCEPT_FIRST_HIT_AND_END_SEARCH, result v7 (`Kind::Hit`),
//!   and descriptor at +0x80 in user SGPR 5; exit 0xb38 restores EXEC from s7;
//! * the far walk runs only on near misses with remaining range, from 0xc30 to
//!   0x1340; at entry v[14,15,9] hold the origin, v[17,18,13] the direction and
//!   v46 t-max, with t-min 0, mask 0x40, FORCE_OPAQUE |
//!   ACCEPT_FIRST_HIT_AND_END_SEARCH | CULL_FRONT_FACING_TRIANGLES, result v7
//!   (`Kind::Hit`), and descriptor at +0x60 in user SGPR 5; exit 0x1340
//!   restores EXEC from s22.

use super::super::{Kind, Site, Source, ray_flags};

/// The walks, by the fingerprint of the program's code.
pub(super) const SITES: (u64, &[Site]) = (
    0x8EA4_B86C_AA7F_F0DD,
    &[
        Site {
            header: 0x438,
            exit: 0xb38,
            skip: None,
            origin: [16, 47, 17],
            direction: [19, 21, 5],
            t_max: 14,
            t_min: 0,
            mask: 0x40,
            flags: ray_flags::FORCE_OPAQUE | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH,
            results: &[(7, Kind::Hit)],
            kept: &[],
            cap: None,
            tlas: Source {
                user_sgpr: 5,
                offset: 0x80,
            },
        },
        Site {
            header: 0xc30,
            exit: 0x1340,
            skip: None,
            origin: [14, 15, 9],
            direction: [17, 18, 13],
            t_max: 46,
            t_min: 0,
            mask: 0x40,
            flags: ray_flags::FORCE_OPAQUE
                | ray_flags::ACCEPT_FIRST_HIT_AND_END_SEARCH
                | ray_flags::CULL_FRONT_FACING_TRIANGLES,
            results: &[(7, Kind::Hit)],
            kept: &[],
            cap: None,
            tlas: Source {
                user_sgpr: 5,
                offset: 0x60,
            },
        },
    ],
);
