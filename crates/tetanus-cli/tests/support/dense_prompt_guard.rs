//! Host-only implementation of the preregistered E07 dense FP32 checks.

use std::hint::black_box;
use tetanus_cli::metal_prompt::PromptShape;

const MAX_INPUTS: usize = (1 << 24) - 1;
const U32: f64 = 1.0 / (1u64 << 24) as f64;
const U64: f64 = 1.0 / (1u64 << 53) as f64;

#[derive(Clone, Copy)]
pub struct MatrixView<'a> {
    pub values: &'a [f32],
    pub offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coordinate {
    pub token: usize,
    pub row: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    pub at: Coordinate,
    pub k: usize,
    pub cpu_ordered: f32,
    pub actual: f32,
    pub reference: f64,
    pub abs_terms_upper: f64,
    pub bound: f64,
    pub absolute_error: f64,
    pub relative_error: Option<f64>,
}

#[derive(Debug, PartialEq)]
pub struct Report {
    pub count: usize,
    pub rms: f64,
    pub worst: Observation,
    pub max_zero_reference_error: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arithmetic {
    Input,
    Product,
    Partial,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Layout(&'static str),
    RoundingMode,
    Arithmetic {
        at: Coordinate,
        term: usize,
        operation: Arithmetic,
    },
    InvalidOutput {
        at: Coordinate,
        actual: f32,
    },
    Ordered(Observation),
    Bound(Observation),
}

#[derive(Clone, Copy)]
struct Reference {
    ordered: f32,
    compensated: f64,
    abs_terms_upper: f64,
    bound: f64,
}

pub struct Guard<'a> {
    shape: PromptShape,
    output_bytes: usize,
    activations: &'a [f32],
    weights: &'a [f32],
    factor_upper: f64,
}

fn checked_view<'a>(
    view: MatrixView<'a>,
    bytes: usize,
    matrix: &'static str,
) -> Result<&'a [f32], Error> {
    let end = view
        .offset
        .checked_add(bytes / size_of::<f32>())
        .ok_or(Error::Layout(matrix))?;
    view.values
        .get(view.offset..end)
        .ok_or(Error::Layout(matrix))
}

fn nearest_even() -> bool {
    let even32 = black_box(1.0_f32);
    let odd32 = black_box(1.0_f32.next_up());
    let half32 = black_box(f32::EPSILON / 2.0);
    let even64 = black_box(1.0_f64);
    let odd64 = black_box(1.0_f64.next_up());
    let half64 = black_box(f64::EPSILON / 2.0);
    even32.mul_add(1.0, half32) == even32
        && odd32.mul_add(1.0, half32) == odd32.next_up()
        && even64 + half64 == even64
        && odd64 + half64 == odd64.next_up()
}

// Knuth's TwoSum. Under nearest-even rounding and without overflow,
// the sum of the returned head and tail is exactly a + b.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let head = a + b;
    let b_virtual = head - a;
    let tail = (a - (head - b_virtual)) + (b - b_virtual);
    (head, tail)
}

fn magnitude((head, tail): (f64, f64)) -> (f64, f64) {
    if head < 0.0 || (head == 0.0 && tail < 0.0) {
        (-head, -tail)
    } else {
        (head.abs(), tail)
    }
}

fn in_f32_range(exact: (f64, f64)) -> bool {
    let (head, tail) = magnitude(exact);
    let min = f64::from(f32::MIN_POSITIVE);
    let max = f64::from(f32::MAX);
    (head == 0.0 && tail == 0.0)
        || ((min..=max).contains(&head)
            && (head != min || tail >= 0.0)
            && (head != max || tail <= 0.0))
}

fn normal_or_zero(value: f32) -> bool {
    value.is_normal() || value == 0.0
}

fn gamma_upper(n: usize, unit: f64) -> f64 {
    // The bounded integer n and these binary powers make both n * u and
    // 1 - n * u exactly representable in FP64.
    let nu = n as f64 * unit;
    (nu / (1.0 - nu)).next_up()
}

fn dot_reference(
    activations: &[f32],
    weights: &[f32],
    at: Coordinate,
    factor_upper: f64,
) -> Result<Reference, Error> {
    let mut ordered = 0.0_f32;
    for (term, (&x, &w)) in activations.iter().zip(weights).enumerate() {
        let invalid = |operation| Error::Arithmetic {
            at,
            term,
            operation,
        };
        if !normal_or_zero(x) || !normal_or_zero(w) {
            return Err(invalid(Arithmetic::Input));
        }
        let product = f64::from(x) * f64::from(w);
        if !in_f32_range((product, 0.0)) {
            return Err(invalid(Arithmetic::Product));
        }
        // Check the exact unrounded fused result as well as the rounded
        // accumulator so an out-of-range result cannot round into the domain.
        if !in_f32_range(two_sum(product, f64::from(ordered))) {
            return Err(invalid(Arithmetic::Partial));
        }
        ordered = x.mul_add(w, ordered);
        if !normal_or_zero(ordered) {
            return Err(invalid(Arithmetic::Partial));
        }
    }

    let mut sum: f64 = 0.0;
    let mut correction = 0.0;
    let mut abs_terms_upper: f64 = 0.0;
    for (&x, &w) in activations.iter().zip(weights) {
        let product = f64::from(x) * f64::from(w);
        let next = sum + product;
        correction += if sum.abs() >= product.abs() {
            (sum - next) + product
        } else {
            (product - next) + sum
        };
        sum = next;
        if product != 0.0 {
            abs_terms_upper = (abs_terms_upper + product.abs()).next_up();
        }
    }

    let bound = if abs_terms_upper == 0.0 {
        0.0
    } else {
        (factor_upper * abs_terms_upper).next_up()
    };
    Ok(Reference {
        ordered,
        compensated: sum + correction,
        abs_terms_upper,
        bound,
    })
}

impl<'a> Guard<'a> {
    pub fn new(
        shape: PromptShape,
        activations: MatrixView<'a>,
        weights: MatrixView<'a>,
    ) -> Result<Self, Error> {
        if !nearest_even() {
            return Err(Error::RoundingMode);
        }
        let spans = shape.spans().map_err(Error::Layout)?;
        if shape.inputs > MAX_INPUTS {
            return Err(Error::Layout("K * unit roundoff must be less than one"));
        }
        let activations = checked_view(activations, spans.activations, "activation span")?;
        let weights = checked_view(weights, spans.weights, "weight span")?;
        let factor_upper =
            (gamma_upper(shape.inputs, U32) + gamma_upper(4 * shape.inputs + 4, U64)).next_up();
        Ok(Self {
            shape,
            output_bytes: spans.output,
            activations,
            weights,
            factor_upper,
        })
    }

    fn outputs<'b>(
        &'b self,
        output: MatrixView<'b>,
    ) -> Result<impl Iterator<Item = (Coordinate, f32)> + 'b, Error> {
        if !nearest_even() {
            return Err(Error::RoundingMode);
        }
        let values = checked_view(output, self.output_bytes, "output span")?;
        let rows = self.shape.rows;
        Ok(values
            .chunks(self.shape.output_stride)
            .flat_map(move |row| row[..rows].iter().copied())
            .enumerate()
            .map(move |(index, actual)| {
                let at = Coordinate {
                    token: index / rows,
                    row: index % rows,
                };
                (at, actual)
            }))
    }

    fn reference(&self, at: Coordinate) -> Result<Reference, Error> {
        let x = at.token * self.shape.activation_stride;
        let w = at.row * self.shape.weight_stride;
        dot_reference(
            &self.activations[x..x + self.shape.inputs],
            &self.weights[w..w + self.shape.inputs],
            at,
            self.factor_upper,
        )
    }

    /// Compare the stored output with the exact ordered CPU FP32 result.
    pub fn check_ordered(&self, output: MatrixView<'_>) -> Result<(), Error> {
        for (at, actual) in self.outputs(output)? {
            if !normal_or_zero(actual) {
                return Err(Error::InvalidOutput { at, actual });
            }
            let reference = self.reference(at)?;
            if actual != reference.ordered {
                let error = magnitude(two_sum(f64::from(actual), -reference.compensated));
                return Err(Error::Ordered(
                    self.observation(at, actual, reference, error.0),
                ));
            }
        }
        Ok(())
    }

    /// Compare independently with the compensated FP64 reference and norm bound.
    pub fn check_bound(&self, output: MatrixView<'_>) -> Result<Report, Error> {
        let mut worst: Option<((f64, f64), Observation)> = None;
        let mut count = 0;
        let mut squares = 0.0;
        let mut max_zero_reference_error: Option<f64> = None;
        for (at, actual) in self.outputs(output)? {
            if !normal_or_zero(actual) {
                return Err(Error::InvalidOutput { at, actual });
            }
            let reference = self.reference(at)?;
            let error = magnitude(two_sum(f64::from(actual), -reference.compensated));
            let observation = self.observation(at, actual, reference, error.0);
            if exceeds(error, reference.bound) {
                return Err(Error::Bound(observation));
            }
            count += 1;
            squares += error.0 * error.0;
            if worst.is_none_or(|(previous, _)| error > previous) {
                worst = Some((error, observation));
            }
            if reference.compensated == 0.0 {
                max_zero_reference_error = Some(
                    max_zero_reference_error.map_or(error.0, |previous| previous.max(error.0)),
                );
            }
        }
        let (_, worst) = worst.expect("positive checked output shape");
        Ok(Report {
            count,
            rms: (squares / count as f64).sqrt(),
            worst,
            max_zero_reference_error,
        })
    }

    fn observation(
        &self,
        at: Coordinate,
        actual: f32,
        reference: Reference,
        absolute_error: f64,
    ) -> Observation {
        Observation {
            at,
            k: self.shape.inputs,
            cpu_ordered: reference.ordered,
            actual,
            reference: reference.compensated,
            abs_terms_upper: reference.abs_terms_upper,
            bound: reference.bound,
            absolute_error,
            relative_error: (reference.compensated != 0.0)
                .then(|| absolute_error / reference.compensated.abs()),
        }
    }
}

fn exceeds((head, tail): (f64, f64), bound: f64) -> bool {
    // A rounded head unequal to the representable bound already determines
    // the comparison. When they coincide, the exact tail breaks the tie.
    head > bound || (head == bound && tail > 0.0)
}

#[test]
fn bound_comparison_keeps_the_exact_tail() {
    let quarter_ulp = f64::EPSILON / 4.0;
    let above = two_sum(1.0, quarter_ulp);
    let below = two_sum(1.0, -quarter_ulp);
    assert_eq!(above.0, 1.0);
    assert_eq!(below.0, 1.0);
    assert!(exceeds(above, 1.0));
    assert!(!exceeds(below, 1.0));
    assert!(!exceeds((1.0, 0.0), 1.0));
}
