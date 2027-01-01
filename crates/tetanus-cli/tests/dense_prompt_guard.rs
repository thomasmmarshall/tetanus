#[path = "support/dense_prompt_guard.rs"]
pub mod dense_prompt_guard;

use dense_prompt_guard::{Arithmetic, Coordinate, Error, Guard, MatrixView};
use tetanus_cli::metal_prompt::PromptShape;

fn view(values: &[f32], offset: usize) -> MatrixView<'_> {
    MatrixView { values, offset }
}

fn one_dot<'a>(activations: &'a [f32], weights: &'a [f32]) -> Result<Guard<'a>, Error> {
    let inputs = activations.len();
    Guard::new(
        PromptShape {
            tokens: 1,
            rows: 1,
            inputs,
            activation_stride: inputs,
            weight_stride: inputs,
            output_stride: 1,
        },
        view(activations, 0),
        view(weights, 0),
    )
}

#[test]
fn ordered_and_norm_checks_fail_independently() {
    let guard = one_dot(&[1.0, 1.0], &[1.0, 1.0]).expect("valid dot");
    let inside = [2.0_f32.next_up()];
    let error = guard.check_ordered(view(&inside, 0)).unwrap_err();
    let Error::Ordered(row) = error else {
        panic!("expected an ordered mismatch, got {error:?}");
    };
    assert_eq!(row.cpu_ordered, 2.0);
    assert_eq!(row.actual, inside[0]);
    assert_eq!(row.k, 2);
    assert!(row.abs_terms_upper >= 2.0);
    assert!(row.absolute_error <= row.bound);
    let report = guard
        .check_bound(view(&inside, 0))
        .expect("inside norm bound");
    assert_eq!(report.count, 1);
    assert_eq!(report.rms, row.absolute_error);
    assert_eq!(report.worst, row);

    let outside = [inside[0].next_up()];
    let error = guard.check_bound(view(&outside, 0)).unwrap_err();
    let Error::Bound(row) = error else {
        panic!("expected a norm bound failure, got {error:?}");
    };
    assert!(row.absolute_error > row.bound);
}

#[test]
fn exact_zero_accepts_both_signs_and_has_a_zero_bound() {
    let guard = one_dot(&[-0.0], &[3.0]).expect("zero dot");
    for signed_zero in [0.0, -0.0] {
        let output = [signed_zero];
        guard.check_ordered(view(&output, 0)).unwrap();
        let report = guard.check_bound(view(&output, 0)).unwrap();
        assert_eq!(report.worst.reference, 0.0);
        assert_eq!(report.worst.abs_terms_upper, 0.0);
        assert_eq!(report.worst.bound, 0.0);
        assert_eq!(report.worst.relative_error, None);
        assert_eq!(report.max_zero_reference_error, Some(0.0));
    }
    assert!(matches!(
        guard.check_bound(view(&[f32::MIN_POSITIVE], 0)),
        Err(Error::Bound(_))
    ));
}

#[test]
fn cancellation_can_leave_a_nonzero_ordered_result() {
    let guard =
        one_dot(&[16_777_216.0, 1.0, -16_777_216.0, -1.0], &[1.0; 4]).expect("cancellation dot");
    guard.check_ordered(view(&[-1.0], 0)).unwrap();
    let report = guard.check_bound(view(&[-1.0], 0)).unwrap();
    assert_eq!(report.worst.reference, 0.0);
    assert!(report.worst.abs_terms_upper >= 33_554_434.0);
    assert_eq!(report.worst.relative_error, None);
    assert_eq!(report.max_zero_reference_error, Some(1.0));
}

#[test]
fn invalid_arithmetic_is_rejected_before_comparison() {
    let at = Coordinate { token: 0, row: 0 };
    for (x, w, term, operation) in [
        (vec![f32::NAN], vec![1.0], 0, Arithmetic::Input),
        (
            vec![f32::MIN_POSITIVE.next_down()],
            vec![1.0],
            0,
            Arithmetic::Input,
        ),
        (vec![f32::MIN_POSITIVE], vec![0.5], 0, Arithmetic::Product),
        (vec![f32::MAX], vec![2.0], 0, Arithmetic::Product),
        (vec![f32::MAX, 1.0], vec![1.0; 2], 1, Arithmetic::Partial),
        (
            vec![f32::MIN_POSITIVE.next_up(), -f32::MIN_POSITIVE],
            vec![1.0; 2],
            1,
            Arithmetic::Partial,
        ),
    ] {
        assert_eq!(
            one_dot(&x, &w).unwrap().check_ordered(view(&[0.0], 0)),
            Err(Error::Arithmetic {
                at,
                term,
                operation
            }),
        );
    }
}

#[test]
fn strided_views_validate_the_final_output_cell() {
    let nan = f32::NAN;
    let shape = PromptShape {
        tokens: 2,
        rows: 2,
        inputs: 3,
        activation_stride: 5,
        weight_stride: 4,
        output_stride: 4,
    };
    let activations = [nan, 2.0, -1.0, 3.0, nan, nan, 0.0, 4.0, -2.0];
    let weights = [nan, nan, 5.0, 2.0, 1.0, nan, -1.0, 3.0, 2.0];
    let output = [nan, nan, nan, 11.0, 1.0, nan, nan, 6.0, 8.0];
    let guard = Guard::new(shape, view(&activations, 1), view(&weights, 2)).unwrap();
    guard.check_ordered(view(&output, 3)).unwrap();
    let report = guard.check_bound(view(&output, 3)).unwrap();
    assert_eq!(report.count, 4);
    assert_eq!(report.worst.at, Coordinate { token: 0, row: 0 });

    let tail = Guard::new(
        PromptShape { tokens: 1, ..shape },
        view(&activations, 1 + shape.activation_stride),
        view(&weights, 2),
    )
    .unwrap();
    let chunk_output = view(&output, 3 + shape.output_stride);
    tail.check_ordered(chunk_output).unwrap();
    assert_eq!(tail.check_bound(chunk_output).unwrap().count, 2);

    let truncated = view(&output[..output.len() - 1], 3);
    assert_eq!(
        guard.check_ordered(truncated),
        Err(Error::Layout("output span"))
    );
    assert_eq!(
        guard.check_bound(truncated),
        Err(Error::Layout("output span"))
    );

    let mut unwritten = output;
    unwritten[output.len() - 1] = nan;
    let at = Coordinate { token: 1, row: 1 };
    assert!(matches!(
        guard.check_ordered(view(&unwritten, 3)),
        Err(Error::InvalidOutput { at: location, actual }) if location == at && actual.is_nan()
    ));
    assert!(matches!(
        guard.check_bound(view(&unwritten, 3)),
        Err(Error::InvalidOutput { at: location, actual }) if location == at && actual.is_nan()
    ));

    let mut wrong_tail = output;
    wrong_tail[output.len() - 1] = 9.0;
    assert!(
        matches!(guard.check_ordered(view(&wrong_tail, 3)), Err(Error::Ordered(row)) if row.at == at)
    );
    assert!(
        matches!(guard.check_bound(view(&wrong_tail, 3)), Err(Error::Bound(row)) if row.at == at)
    );
}

#[test]
fn invalid_k_is_rejected_before_reading_buffers() {
    assert!(matches!(one_dot(&[], &[]), Err(Error::Layout(_))));
    let k = 1 << 24;
    let shape = PromptShape {
        tokens: 1,
        rows: 1,
        inputs: k,
        activation_stride: k,
        weight_stride: k,
        output_stride: 1,
    };
    let empty = view(&[], 0);
    assert!(matches!(
        Guard::new(shape, empty, empty),
        Err(Error::Layout("K * unit roundoff must be less than one"))
    ));
}
