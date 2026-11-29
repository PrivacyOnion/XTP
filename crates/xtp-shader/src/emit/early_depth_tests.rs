use crate::dxbc::{self, Container, FourCC};
use crate::emit::container::{SigElement, signature};
use crate::emit::{HostShader, translate_program};
use crate::native::{HwStage, NativeProgram, StageIo};

fn pixel(db_shader_control: u32) -> HostShader {
    let words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0xF800_180F,
        0,           // exp mrt0, v0, v0, v0, v0 done vm
        0xBF81_0000, // s_endpgm
    ];
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        float_mode: 0,
        vgprs: 1,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            rsrc2: 0,
            db_shader_control,
            patches: vec![],
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let bytes = dxbc::build(&[(FourCC::OSG1, &signature(&[target], false))]);
    translate_program(&Container::parse(&bytes).unwrap(), &native).unwrap()
}

#[test]
fn depth_before_shader_sets_only_the_dxil_entry_flag() {
    // Same program, without a UAV write. Only bit 12 controls the early test.
    let neighbors = (1 << 11) | (1 << 13);
    let plain = pixel(neighbors);
    let early = pixel(neighbors | (1 << 12));
    assert_eq!(plain.dxil, pixel(0).dxil);
    let plain_parts = Container::parse(&plain.dxil).unwrap();
    let early_parts = Container::parse(&early.dxil).unwrap();
    for part in &plain_parts.parts {
        let other = early_parts.part(part.fourcc).unwrap().data;
        if part.fourcc == FourCC::DXIL {
            assert_ne!(part.data, other);
        } else {
            assert_eq!(part.data, other);
        }
    }
    #[cfg(windows)]
    if let Some(ir) = crate::emit::smem_tests::disassembly(&early) {
        assert!(ir.contains("!{i32 0, i64 8}"), "{ir}");
    }
}

#[test]
fn nan_scrub_rewrites_pixel_color_exports_only_when_enabled() {
    let vs_words = [
        0x7E00_02F2u32, // v_mov_b32 v0, 1.0
        0xF800_18CF,
        0,           // exp pos0, v0, v0, v0, v0 done
        0xBF81_0000, // s_endpgm
    ];
    let vs = NativeProgram {
        stage: HwStage::Vs,
        wave64: false,
        float_mode: 0,
        vgprs: 1,
        layout: vec![],
        used: vec![],
        io: StageIo::Vs {
            inputs: vec![],
            outputs: vec![],
        },
        code: vs_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let pos = SigElement {
        name: "SV_Position".into(),
        index: 0,
        kind: 3,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let vs_container = dxbc::build(&[(FourCC::OSG1, &signature(&[pos], false))]);
    let vs_parsed = Container::parse(&vs_container).unwrap();

    let plain_ps = crate::emit::with_nan_scrub(false, || pixel(0));
    let scrubbed_ps = crate::emit::with_nan_scrub(true, || pixel(0));
    assert_ne!(plain_ps.dxil, scrubbed_ps.dxil);

    let plain_vs =
        crate::emit::with_nan_scrub(false, || translate_program(&vs_parsed, &vs).unwrap());
    let scrubbed_vs =
        crate::emit::with_nan_scrub(true, || translate_program(&vs_parsed, &vs).unwrap());
    assert_eq!(plain_vs.dxil, scrubbed_vs.dxil);

    #[cfg(windows)]
    if let Some(ir) = crate::emit::smem_tests::disassembly(&scrubbed_ps) {
        assert!(ir.contains("fcmp uge") && ir.contains("select"), "{ir}");
    }
}
