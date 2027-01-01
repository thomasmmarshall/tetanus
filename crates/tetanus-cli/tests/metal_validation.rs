#[path = "support/metal_error.rs"]
mod metal_error;

use metal_error::{Bounds, Error, Verdict, compare};

#[test]
fn calibration_cannot_pass() {
    let stats = compare(&[3., 4.], &[0., 0.], None).unwrap();
    assert_eq!(stats.count, 2);
    assert_eq!(stats.max_abs, 4.);
    assert_eq!(stats.rms, 12.5_f64.sqrt());
    assert_eq!(stats.verdict, Verdict::Unchecked);
}

#[test]
fn reference_relative_inclusive_bound_and_first_failure() {
    let bounds = Some(Bounds {
        atol: 0.25,
        rtol: 0.5,
    });
    let result = compare(&[0.25, -3.25, 3.5, 10.], &[0., -2., 2., 0.], bounds).unwrap();
    assert_eq!(result.verdict, Verdict::Mismatch(2));
    assert_eq!(result.max_abs, 10.);
    let exact = Some(Bounds { atol: 0., rtol: 0. });
    assert_eq!(
        compare(&[-0.], &[0.], exact).unwrap().verdict,
        Verdict::Pass
    );
}

#[test]
fn invalid_data_cannot_look_like_agreement() {
    assert_eq!(compare(&[], &[], None), Err(Error::Shape));
    assert_eq!(compare(&[0.], &[0., 1.], None), Err(Error::Shape));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            compare(&[0., bad], &[0., 0.], None),
            Err(Error::NonFinite(1))
        );
        assert_eq!(
            compare(&[0.], &[bad.into()], None),
            Err(Error::NonFinite(0))
        );
    }
    for (atol, rtol) in [
        (-1., 0.),
        (0., -1.),
        (f64::NAN, 0.),
        (0., f64::INFINITY),
        (0., f64::MAX),
    ] {
        assert_eq!(
            compare(&[2.], &[2.], Some(Bounds { atol, rtol })),
            Err(Error::InvalidBounds)
        );
    }
}

#[test]
fn rms_survives_extreme_finite_reference_scales() {
    for scale in [1e-170, 1e170, f64::MAX, f64::from_bits(1)] {
        let stats = compare(&[0.], &[scale], None).unwrap();
        assert_eq!(stats.rms, scale);
    }
    let mixed = compare(&[0.; 4], &[1e170, 1e-170, 0., 0.], None).unwrap();
    assert_eq!(mixed.rms, 5e169);
}
