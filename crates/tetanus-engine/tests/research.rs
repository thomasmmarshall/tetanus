use tetanus_engine::{Error, Position, Prompt, SwiGlu};
use tetanus_reference::compaction::{Retained, SwiGlu as Oracle};

fn matrices() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut gate = vec![0.; 20];
    let mut up = gate.clone();
    let mut down = gate.clone();
    for (i, w) in [6., 5., 2., 1.].into_iter().enumerate() {
        gate[i * 5] = 1.;
        up[i * 5 + i + 1] = 1.;
        down[i * 4 + i] = w;
    }
    (gate, up, down)
}

fn wide(x: &[f32]) -> Vec<f64> {
    x.iter().copied().map(f64::from).collect()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-6 + 2e-6 * b.abs(), "{a} != {b}");
}

#[test]
fn valid_rows_and_activation_tap() {
    let (gate, up, down) = matrices();
    let mut session = SwiGlu::new(5, 4, &gate, &up, &down).unwrap().session(0);
    let prompts = [
        Prompt {
            rows: &[1., 1., -2., 5., -6., f32::NAN, 0., 0., 0., 0.],
            valid: 1,
        },
        Prompt {
            rows: &[1., -1., 2., -5., 6.],
            valid: 1,
        },
    ];
    let mut count = 0;
    let mut sums = [0.; 4];
    session
        .forward(&prompts, None, |pos, product, out| {
            assert_eq!(
                pos,
                Position {
                    layer: 0,
                    prompt: count,
                    row: 0
                }
            );
            assert_eq!(out.len(), 5);
            for (sum, x) in sums.iter_mut().zip(product) {
                *sum += f64::from(x.abs());
            }
            count += 1;
        })
        .unwrap();
    assert_eq!(count, 2);
    for (sum, x) in sums.into_iter().zip([1., 2., 5., 6.]) {
        close(sum / 2., x / (1. + (-1f64).exp()));
    }
}

#[test]
fn independent_dense_masked_and_compact() {
    let (gate, up, down) = matrices();
    let oracle = Oracle::new(5, 4, wide(&gate), wide(&up), wide(&down)).unwrap();
    let mut session = SwiGlu::new(5, 4, &gate, &up, &down).unwrap().session(0);
    for (tail, expected) in [
        ([1., 1., -7., -8.], [520., 122.]),
        ([7., -8., 1., -1.], [10., 6728.]),
    ] {
        let mut rows = Vec::new();
        for sign in [1., -1.] {
            rows.push(1.);
            rows.extend(tail.map(|x| x * sign));
        }
        let batch = [Prompt {
            rows: &rows,
            valid: 2,
        }];
        let mut dense = Vec::new();
        session
            .forward(&batch, None, |pos, _, out| {
                let x = &rows[pos.row * 5..][..5];
                for (&y, r) in out.iter().zip(oracle.forward(&wide(x)).unwrap()) {
                    close(y.into(), r);
                }
                dense.push(out.to_vec());
            })
            .unwrap();
        for (start, target) in [0, 2].into_iter().zip(expected) {
            let mask: Vec<bool> = (0..4).map(|i| (start..start + 2).contains(&i)).collect();
            let ids = Retained::new(4, vec![start, start + 1]).unwrap();
            let compact = oracle.compact(&ids).unwrap();
            let packed_down: Vec<_> = down
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|row| row[start..start + 2].iter().copied())
                .collect();
            let mut gathered = SwiGlu::new(
                5,
                2,
                &gate[5 * start..5 * (start + 2)],
                &up[5 * start..5 * (start + 2)],
                &packed_down,
            )
            .unwrap()
            .session(0);
            let mut outputs = vec![];
            gathered
                .forward(&batch, None, |_, _, out| outputs.push(out.to_vec()))
                .unwrap();
            let mut sse = 0.;
            let mut count = 0;
            session
                .forward(&batch, Some(&mask), |pos, _, out| {
                    assert_eq!(pos.row, count);
                    let x = wide(&rows[pos.row * 5..][..5]);
                    assert_eq!(out, outputs[pos.row]);
                    let masked = oracle.forward_masked(&x, &ids).unwrap();
                    assert_eq!(masked, compact.forward(&x).unwrap());
                    for ((&y, r), &base) in out.iter().zip(masked).zip(&dense[pos.row]) {
                        close(y.into(), r);
                        sse += (f64::from(y) - f64::from(base)).powi(2);
                    }
                    count += 1;
                })
                .unwrap();
            assert_eq!(count, 2);
            close(sse * (1. + (-1f64).exp()).powi(2), target);
        }
    }
}

#[test]
fn rejects_invalid_cases_before_callback() {
    assert!(SwiGlu::new(usize::MAX, 2, &[], &[], &[]).is_err());
    assert!(SwiGlu::new(1, 1, &[f32::NAN], &[1.], &[1.]).is_err());
    let mut s = SwiGlu::new(1, 1, &[2.], &[1.], &[1.]).unwrap().session(1);
    let good = Prompt {
        rows: &[1.],
        valid: 1,
    };
    assert_eq!(
        s.forward(&[good], Some(&[]), |_, _, _| panic!()),
        Err(Error::Mask)
    );
    for (x, n, e) in [
        (1., 2, Error::Shape),
        (1., 0, Error::Shape),
        (f32::NAN, 1, Error::NonFinite),
        (f32::MAX, 1, Error::NonFinite),
    ] {
        assert_eq!(
            s.forward(
                &[Prompt {
                    rows: &[x],
                    valid: n
                }],
                None,
                |_, _, _| panic!()
            ),
            Err(e)
        );
    }
}

#[test]
fn negative_gate_preserves_normal_product() {
    let up = [2_f32.powi(100)];
    let mut s = SwiGlu::new(1, 1, &[-100.], &up, &[1.]).unwrap().session(0);
    let mut result = None;
    s.forward(
        &[Prompt {
            rows: &[1.],
            valid: 1,
        }],
        None,
        |_, _, out| result = Some(out[0]),
    )
    .unwrap();
    let reference = -100.0 * f64::from(up[0]) / (1.0 + 100_f64.exp());
    assert!((f64::from(result.unwrap()) / reference - 1.).abs() < 1e-6);
}

#[test]
fn tiny_gate_scales_before_rounding() {
    for g in [f32::from_bits(1), -f32::from_bits(1), f32::from_bits(3)] {
        let gate = [g];
        let up = [f32::MAX];
        let mut session = SwiGlu::new(1, 1, &gate, &up, &[1.]).unwrap().session(0);
        let mut result = None;
        session
            .forward(
                &[Prompt {
                    rows: &[1.],
                    valid: 1,
                }],
                None,
                |_, _, out| result = Some(out[0]),
            )
            .unwrap();
        let reference = f64::from(g) * f64::from(up[0]) / (1. + (-f64::from(g)).exp());
        let actual = result.unwrap();
        assert!(actual.is_normal());
        assert!((f64::from(actual) / reference - 1.).abs() < 1e-6);
    }
}
