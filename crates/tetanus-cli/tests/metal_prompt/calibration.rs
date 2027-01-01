#[path = "../support/metal_error.rs"]
mod metal_error;

use super::{PREFIX, SENTINEL, fixture, project, upload};
use metal_error::{Verdict, compare};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};
use std::{
    fmt::Write as _,
    io::Write as _,
    process::{Command, Stdio},
};
use tetanus_cli::metal_prompt::{PromptMatmul, PromptShape, PromptVariant};

const SEED: u64 = 17;
const CHUNK: usize = 16;
const SHAPES: [(usize, usize, usize); 4] = [(15, 16, 17), (16, 17, 15), (17, 15, 16), (33, 31, 65)];

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Mixed,
    Cancel,
    Residual,
}

// Fixed-increment stream from Vigna's public-domain SplitMix64 reference.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^= word >> 31;

        let sign = ((word >> 63) as u32) << 31;
        let exponent = 115 + (((word >> 23) & 0xff) % 25) as u32;
        let fraction = (word as u32) & 0x007f_ffff;
        f32::from_bits(sign | (exponent << 23) | fraction)
    }
}

struct Case {
    shape: PromptShape,
    pattern: Pattern,
    activations: Vec<f32>,
    weights: Vec<f32>,
}

fn cases() -> Vec<Case> {
    let mut rng = SplitMix64(SEED);
    let mut cases = Vec::new();
    for (tokens, rows, inputs) in SHAPES {
        let shape = PromptShape {
            tokens,
            rows,
            inputs,
            activation_stride: inputs + 3,
            weight_stride: inputs + 5,
            output_stride: rows + 7,
        };
        for pattern in [Pattern::Mixed, Pattern::Cancel, Pattern::Residual] {
            let mut activations = fixture(tokens, inputs, shape.activation_stride, |_, _| {
                rng.next_f32()
            });
            let mut weights = fixture(rows, inputs, shape.weight_stride, |_, _| rng.next_f32());
            if !matches!(pattern, Pattern::Mixed) {
                let pairs = inputs / 2;
                for row in activations[PREFIX..].chunks_mut(shape.activation_stride) {
                    row.copy_within(..pairs, pairs);
                    if !inputs.is_multiple_of(2) {
                        row[2 * pairs] = 0.0;
                    }
                }
                for row in weights[PREFIX..].chunks_mut(shape.weight_stride) {
                    let (first, second) = row.split_at_mut(pairs);
                    for (original, paired) in first.iter().zip(second.iter_mut()) {
                        *paired = -*original;
                    }
                    if matches!(pattern, Pattern::Residual) {
                        second[0] = second[0].next_up();
                    }
                }
            }
            cases.push(Case {
                shape,
                pattern,
                activations,
                weights,
            });
        }
    }
    cases
}

fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum: f64 = 0.0;
    let mut correction = 0.0;
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

impl Case {
    fn oracle(&self) -> (Vec<f64>, Vec<f64>) {
        let shape = self.shape;
        let mut reference = Vec::with_capacity(shape.tokens * shape.rows);
        let mut term_norm = Vec::with_capacity(reference.capacity());
        let pairs = shape.inputs / 2;
        for a in self.activations[PREFIX..].chunks(shape.activation_stride) {
            for w in self.weights[PREFIX..].chunks(shape.weight_stride) {
                let term = |k: usize| f64::from(a[k]) * f64::from(w[k]);
                let norm = (0..shape.inputs).map(|k| term(k).abs()).sum::<f64>();
                let value = match self.pattern {
                    Pattern::Mixed => compensated_sum((0..shape.inputs).map(term)),
                    Pattern::Cancel | Pattern::Residual => {
                        // FP32 products are exact in FP64 at these scales. Sum
                        // corresponding terms first to retain the known residual.
                        let paired = (0..pairs).map(|k| term(k) + term(k + pairs));
                        let tail = (2 * pairs..shape.inputs).map(term);
                        let value = compensated_sum(paired.chain(tail));
                        let expected = f64::from(a[0]) * (f64::from(w[0]) + f64::from(w[pairs]));
                        assert_eq!(value, expected);
                        if matches!(self.pattern, Pattern::Cancel) {
                            assert_eq!(value, 0.0);
                        } else {
                            assert_ne!(value, 0.0);
                            assert!(value.abs() <= norm / 1_048_576.0);
                        }
                        value
                    }
                };
                assert!(value.is_finite() && norm.is_finite() && norm > 0.0);
                reference.push(value);
                term_norm.push(norm);
            }
        }
        (reference, term_norm)
    }
}

#[test]
fn prompt_calibration_fixtures_have_finite_references() {
    for case in cases() {
        let spans = case.shape.spans().expect("valid fixture layout");
        assert_eq!(
            size_of_val(case.activations.as_slice()) - PREFIX * size_of::<f32>(),
            spans.activations
        );
        assert_eq!(
            size_of_val(case.weights.as_slice()) - PREFIX * size_of::<f32>(),
            spans.weights
        );
        if !matches!(case.pattern, Pattern::Mixed) {
            for row in case.weights[PREFIX..].chunks(case.shape.weight_stride) {
                let original = row[0];
                assert!(original.is_normal());
                let opposite = -original;
                let expected = match case.pattern {
                    Pattern::Cancel => opposite,
                    Pattern::Residual => opposite.next_up(),
                    Pattern::Mixed => unreachable!(),
                };
                assert_eq!(row[case.shape.inputs / 2].to_bits(), expected.to_bits());
            }
        }
        let (reference, norms) = case.oracle();
        assert_eq!(reference.len(), case.shape.tokens * case.shape.rows);
        assert_eq!(norms.len(), reference.len());
    }
}

fn sha256(values: &[f32]) -> String {
    let mut child = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("shasum");
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    child
        .stdin
        .take()
        .expect("shasum stdin")
        .write_all(&bytes)
        .expect("hash input");
    let output = child.wait_with_output().expect("shasum result");
    assert!(output.status.success(), "shasum failed: {}", output.status);
    let stdout = String::from_utf8(output.stdout).expect("shasum text");
    let digest = stdout.split_whitespace().next().expect("sha256 digest");
    assert_eq!(digest.len(), 64);
    assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    digest.to_owned()
}

#[test]
#[ignore = "host-only verification and export of calibration input digests"]
fn prompt_calibration_input_hashes() {
    let mut digests =
        String::from("tokens,rows,inputs,pattern,activations_sha256,weights_sha256\n");
    for case in cases() {
        let shape = case.shape;
        case.oracle();
        writeln!(
            digests,
            "{},{},{},{:?},{},{}",
            shape.tokens,
            shape.rows,
            shape.inputs,
            case.pattern,
            sha256(&case.activations),
            sha256(&case.weights),
        )
        .expect("format digest row");
    }
    print!("{digests}");
    assert_eq!(
        digests,
        include_str!("../../../../experiments/engine/e07/calibration-inputs.csv")
    );
}

fn logical_outputs(storage: &[f32], shape: PromptShape) -> Vec<f32> {
    let (prefix, storage) = storage.split_at(PREFIX);
    let (body, suffix) = storage.split_at(shape.tokens * shape.output_stride);
    assert!(prefix.iter().chain(suffix).all(|&x| x == SENTINEL));

    let mut logical = Vec::with_capacity(shape.tokens * shape.rows);
    for (token, row) in body.chunks_exact(shape.output_stride).enumerate() {
        let (values, padding) = row.split_at(shape.rows);
        assert!(
            padding.iter().all(|&x| x == SENTINEL),
            "padding changed at token {token}"
        );
        logical.extend_from_slice(values);
    }
    logical
}

#[test]
#[ignore = "requires an exclusive physical Apple Silicon Metal calibration slot"]
fn prompt_projection_fp32_calibration() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("Metal device");
        let queue = device.newCommandQueue().expect("command queue");
        let matmul = PromptMatmul::new(&device).expect("compile E07 kernels");
        eprintln!(
            "{}: prompt pipeline execution widths tiled={}, scalar={}",
            device.name(),
            matmul.thread_execution_width(PromptVariant::Tiled),
            matmul.thread_execution_width(PromptVariant::Scalar),
        );
        println!(
            "tokens,rows,inputs,pattern,variant,chunk,verdict,count,max_abs,rms,worst_token,worst_row,max_relative,max_term_scaled"
        );
        for case in cases() {
            let shape = case.shape;
            let (reference, norm) = case.oracle();
            let activations = upload(&device, &case.activations);
            let weights = upload(&device, &case.weights);
            let mut scalar: Option<Vec<f32>> = None;
            for (variant, chunk) in [
                (PromptVariant::Scalar, shape.tokens),
                (PromptVariant::Tiled, shape.tokens),
                (PromptVariant::Tiled, CHUNK),
            ] {
                let storage = project(
                    &queue,
                    &matmul,
                    shape,
                    &activations,
                    &weights,
                    variant,
                    chunk,
                );
                let actual = logical_outputs(&storage, shape);
                let report = compare(&actual, &reference, None).unwrap_or_else(|error| {
                    panic!(
                        "{shape:?} {:?} {variant:?} chunk={chunk}: {error:?}",
                        case.pattern
                    )
                });
                assert_eq!(report.verdict, Verdict::Unchecked);
                if let Some(control) = &scalar {
                    for (index, (&candidate, &baseline)) in actual.iter().zip(control).enumerate() {
                        assert_eq!(
                            candidate, baseline,
                            "{shape:?} {:?} {variant:?} chunk={chunk} at logical index {index}",
                            case.pattern,
                        );
                    }
                }

                let errors: Vec<_> = actual
                    .iter()
                    .zip(&reference)
                    .map(|(&x, &y)| (f64::from(x) - y).abs())
                    .collect();
                let worst = errors
                    .iter()
                    .position(|&error| error == report.max_abs)
                    .expect("worst error");
                let max_ratio = |denominators: &[f64]| {
                    errors
                        .iter()
                        .zip(denominators)
                        .filter(|(_, den)| **den != 0.0)
                        .map(|(error, den)| error / den.abs())
                        .max_by(f64::total_cmp)
                        .map_or_else(|| String::from("null"), |ratio| ratio.to_string())
                };
                println!(
                    "{},{},{},{:?},{variant:?},{chunk},{:?},{},{},{},{},{},{},{}",
                    shape.tokens,
                    shape.rows,
                    shape.inputs,
                    case.pattern,
                    report.verdict,
                    report.count,
                    report.max_abs,
                    report.rms,
                    worst / shape.rows,
                    worst % shape.rows,
                    max_ratio(&reference),
                    max_ratio(&norm),
                );

                if scalar.is_none() {
                    scalar = Some(actual);
                }
            }
        }
    });
}
