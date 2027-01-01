#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_validation.rs"]
pub mod block_validation;

use block::{BlockFixture, D, POSITION_ZERO_TAPS};
use block_validation::{
    Error, cache::TapError, synthetic_cpu_taps, taps, validate_position_zero,
    validate_position_zero_taps,
};

#[test]
fn reports_every_independent_tap_in_declared_order() {
    let fixture = BlockFixture::new();
    let cpu = synthetic_cpu_taps();
    let completed = fixture.mock_readback();
    let reports = validate_position_zero(&fixture, &completed, |name| {
        cpu.get(name).map(Vec::as_slice)
    })
    .unwrap();
    assert_eq!(reports.len(), POSITION_ZERO_TAPS.len());
    assert_eq!(cpu.len(), POSITION_ZERO_TAPS.len());
    for (report, (cpu_name, gpu_name, rows, cols)) in reports.iter().zip(POSITION_ZERO_TAPS) {
        assert_eq!((report.cpu_name, report.gpu_name), (cpu_name, gpu_name));
        assert_eq!((report.rows, report.cols), (rows, cols));
        assert_eq!(report.report.metrics.count, rows * cols);
        assert_eq!(
            report.report.metrics.verdict,
            taps::metal_error::Verdict::Unchecked
        );
    }
    assert_eq!(cpu["k_norm"], cpu["k_rope"]);
    assert!(
        cpu["v"]
            .iter()
            .zip(&cpu["v_cache"])
            .any(|(v, cached)| v != cached)
    );
    let expected = &cpu["v"];
    let v = reports
        .iter()
        .find(|report| report.cpu_name == "v")
        .unwrap();
    assert_eq!(
        v.report.metrics.max_abs,
        expected
            .iter()
            .map(|v| f64::from(v.abs()))
            .fold(0.0, f64::max)
    );
    assert!(v.report.first_difference.is_some());
}

#[test]
fn closed_arena_rejects_changed_guards_and_unwritten_taps() {
    let fixture = BlockFixture::new();
    let completed = fixture.mock_readback();
    let mut guard = completed.clone();
    guard[0] = 0;
    assert_eq!(
        validate_position_zero(&fixture, &guard, |_| None),
        Err(Error::Arena("input or guard modified"))
    );
    let mut unwritten = completed.clone();
    unwritten[fixture.span("v").start..][..4].fill(0xff);
    assert_eq!(
        validate_position_zero(&fixture, &unwritten, |_| None),
        Err(Error::Arena("v"))
    );
    assert_eq!(
        validate_position_zero(&fixture, &completed, |_| None),
        Err(Error::MissingCpu("q_norm"))
    );
    assert!(matches!(
        validate_position_zero(&fixture, &completed, |_| Some(&[0.0])),
        Err(Error::Comparison {
            name: "q_norm",
            error: taps::Error::Shape
        })
    ));
}

#[test]
fn named_views_reject_rotation_cache_and_grouping_faults() {
    let fixture = BlockFixture::new();
    let completed = fixture.mock_readback();
    for (name, fault, expected) in [
        (
            "q_rope",
            1.0_f32.to_le_bytes(),
            Error::PositionZeroRotation(taps::Coordinate { row: 0, col: 0 }),
        ),
        (
            "v",
            1.0_f32.to_le_bytes(),
            Error::Readback(TapError::ValueRounding {
                index: 0,
                source_bits: 1.0_f32.to_bits(),
                stored_bits: 0,
            }),
        ),
        (
            "attention",
            1.0_f32.to_le_bytes(),
            Error::GroupedValue(taps::Coordinate { row: 0, col: 0 }),
        ),
    ] {
        let mut data = completed.clone();
        data[fixture.span(name).start..][..4].copy_from_slice(&fault);
        assert_eq!(
            validate_position_zero_taps(|name| data.get(fixture.span(name)), |_| None),
            Err(expected),
        );
    }
}

#[test]
fn independently_compared_value_exposes_a_consistent_head_swap() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    let mut cpu = synthetic_cpu_taps();
    cpu.values_mut().for_each(|values| values.fill(0.0));
    cpu.get_mut("v").unwrap()[0] = 1.0;
    cpu.get_mut("v_cache").unwrap()[0] = 1.0;
    for head in [0, 1] {
        cpu.get_mut("attention").unwrap()[head * D] = 1.0;
    }
    let value = fixture.span("v").start + D * 4;
    data[value..][..4].copy_from_slice(&1.0_f32.to_le_bytes());
    let stored = fixture.span("v_cache_f16").start + D * 2;
    data[stored..][..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    for head in [2, 3] {
        let output = fixture.span("attention").start + head * D * 4;
        data[output..][..4].copy_from_slice(&1.0_f32.to_le_bytes());
    }
    let reports =
        validate_position_zero(&fixture, &data, |name| cpu.get(name).map(Vec::as_slice)).unwrap();
    let v = reports
        .iter()
        .find(|report| report.cpu_name == "v")
        .unwrap();
    assert_eq!(
        v.report.first_difference,
        Some(taps::Coordinate { row: 0, col: 0 })
    );
    assert_eq!(v.report.metrics.max_abs, 1.0);
    assert_eq!(
        v.report.metrics.verdict,
        taps::metal_error::Verdict::Unchecked
    );
}

#[test]
fn key_rounds_to_even_and_only_key_ignores_zero_sign() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    let key = fixture.span("k_norm").start;
    let key_cache = fixture.span("k_cache_f16").start;
    let tie = 1.0_f32 + 1.0 / 2048.0;
    data[key..][..4].copy_from_slice(&tie.to_le_bytes());
    data[key_cache..][..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    data[key + 4..][..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    let cpu = synthetic_cpu_taps();
    let lookup = |name: &str| cpu.get(name).map(Vec::as_slice);
    validate_position_zero(&fixture, &data, lookup).unwrap();

    data[key_cache..][..2].copy_from_slice(&0x3c01_u16.to_le_bytes());
    assert_eq!(
        validate_position_zero(&fixture, &data, lookup),
        Err(Error::Readback(TapError::KeyRounding {
            index: 0,
            source_bits: tie.to_bits(),
            stored_bits: 0x3c01,
        }))
    );
    data[key_cache..][..2].copy_from_slice(&0x3c00_u16.to_le_bytes());

    let value = fixture.span("v").start;
    data[value..][..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    assert_eq!(
        validate_position_zero(&fixture, &data, lookup),
        Err(Error::Readback(TapError::ValueRounding {
            index: 0,
            source_bits: (-0.0_f32).to_bits(),
            stored_bits: 0,
        }))
    );
}
