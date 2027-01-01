#[path = "support/block_taps.rs"]
pub mod block_taps;

use block_taps::{Coordinate, Error, compare, metal_error::Verdict};

#[test]
fn reports_first_difference_separately_from_first_worst_tie() {
    let cpu = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let gpu = [1.0, 3.0, 3.0, 2.0, 5.0, 8.0];

    let report = compare(&cpu, &gpu, 2, 3).unwrap();
    assert_eq!(report.metrics.count, 6);
    assert_eq!(report.metrics.verdict, Verdict::Unchecked);
    assert_eq!(report.metrics.max_abs, 2.0);
    assert_eq!(report.metrics.rms, (9.0_f64 / 6.0).sqrt());
    assert_eq!(report.first_difference, Some(Coordinate { row: 0, col: 1 }));
    assert_eq!(report.worst, Coordinate { row: 1, col: 0 });
}

#[test]
fn signed_zeros_are_numerically_equal() {
    let report = compare(&[-0.0, 8.0, 0.0], &[0.0, 8.0, -0.0], 1, 3).unwrap();
    assert_eq!(report.metrics.verdict, Verdict::Unchecked);
    assert_eq!(report.metrics.max_abs, 0.0);
    assert_eq!(report.metrics.rms, 0.0);
    assert_eq!(report.worst, Coordinate { row: 0, col: 0 });
    assert_eq!(report.first_difference, None);
}

#[test]
fn widens_before_subtracting_f32_extremes() {
    let report = compare(&[f32::MAX, -f32::MAX], &[-f32::MAX, f32::MAX], 2, 1).unwrap();
    let expected = 2.0 * f64::from(f32::MAX);
    assert_eq!(report.metrics.max_abs, expected);
    assert_eq!(report.metrics.rms, expected);
    assert_eq!(report.worst, Coordinate { row: 0, col: 0 });
}

#[test]
fn rejects_empty_overflowed_truncated_and_extra_values() {
    for (cpu, gpu, rows, cols) in [
        (&[][..], &[][..], 0, 1),
        (&[][..], &[][..], 1, 0),
        (&[0.0][..], &[0.0][..], usize::MAX, 2),
        (&[0.0][..], &[0.0, 0.0][..], 1, 2),
        (&[0.0, 0.0][..], &[0.0][..], 1, 2),
        (&[0.0, 0.0][..], &[0.0, 0.0][..], 1, 1),
    ] {
        assert_eq!(compare(cpu, gpu, rows, cols), Err(Error::Shape));
    }
}

#[test]
fn rejects_nonfinite_values_on_either_side_in_row_major_order() {
    assert_eq!(
        compare(&[0.0, 0.0, f32::NAN, 0.0], &[1.0; 4], 2, 2),
        Err(Error::NonFinite(Coordinate { row: 1, col: 0 }))
    );
    assert_eq!(
        compare(
            &[0.0, 0.0, f32::NAN, 0.0],
            &[0.0, f32::INFINITY, 0.0, 0.0],
            2,
            2
        ),
        Err(Error::NonFinite(Coordinate { row: 0, col: 1 }))
    );
}
