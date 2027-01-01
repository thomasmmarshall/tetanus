#[cfg(target_os = "macos")]
#[path = "metal_norm/gpu.rs"]
mod gpu;

use tetanus_cli::metal_norm::RmsShape;

const INPUT_PREFIX: usize = 3;
const GAIN_PREFIX: usize = 5;
const PADDING: f32 = f32::from_bits(0x7fc0_0000);

struct Fixture {
    shape: RmsShape,
    epsilon: f32,
    input: Vec<f32>,
    gain: Vec<f32>,
}

impl Fixture {
    fn new(
        shape: RmsShape,
        epsilon: f32,
        value: impl Fn(usize, usize) -> f32,
        scale: impl Fn(usize) -> f32,
    ) -> Self {
        let mut input =
            vec![PADDING; INPUT_PREFIX + (shape.rows - 1) * shape.input_stride + shape.width];
        for (row, values) in input[INPUT_PREFIX..]
            .chunks_mut(shape.input_stride)
            .enumerate()
        {
            for (col, slot) in values[..shape.width].iter_mut().enumerate() {
                *slot = value(row, col);
            }
        }
        let mut gain = vec![PADDING; GAIN_PREFIX];
        gain.extend((0..shape.width).map(scale));
        Self {
            shape,
            epsilon,
            input,
            gain,
        }
    }

    fn rows(&self) -> impl Iterator<Item = &[f32]> {
        self.input[INPUT_PREFIX..]
            .chunks(self.shape.input_stride)
            .map(move |row| &row[..self.shape.width])
    }

    fn reference(&self) -> Vec<f64> {
        let gain = &self.gain[GAIN_PREFIX..];
        let width = self.shape.width as f64;
        let epsilon = f64::from(self.epsilon);
        let mut output = Vec::with_capacity(self.shape.rows * self.shape.width);
        for row in self.rows() {
            let square_sum = row
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>();
            let rms = (square_sum / width + epsilon).sqrt();
            output.extend(
                row.iter()
                    .zip(gain)
                    .map(|(&x, &w)| f64::from(w) * (f64::from(x) / rms)),
            );
        }
        output
    }
}

fn exact_fixture() -> Fixture {
    Fixture::new(
        RmsShape {
            rows: 1,
            width: 2,
            input_stride: 3,
            output_stride: 5,
        },
        3.0,
        |_, col| [1.0, -1.0][col],
        |col| [2.0, 3.0][col],
    )
}

#[test]
fn independent_reference_matches_hand_calculated_rms() {
    assert_eq!(exact_fixture().reference(), [1.0, -1.5]);
}

#[test]
fn reference_distinguishes_axis_gain_and_epsilon_faults() {
    let shape = RmsShape {
        rows: 2,
        width: 3,
        input_stride: 5,
        output_stride: 4,
    };
    let values = [[1.0, -2.0, 4.0], [12.0, 5.0, -3.0]];
    let gain = [2.0, -1.0, 0.5];
    let fixture = Fixture::new(shape, 0.5, |row, col| values[row][col], |col| gain[col]);
    let reference = fixture.reference();

    let flattened = Fixture::new(
        RmsShape {
            rows: 1,
            width: 6,
            input_stride: 6,
            output_stride: 6,
        },
        fixture.epsilon,
        |_, col| values[col / shape.width][col % shape.width],
        |col| gain[col % shape.width],
    )
    .reference();
    let wrong_gain = Fixture::new(
        shape,
        fixture.epsilon,
        |row, col| values[row][col],
        |col| gain[(col + 1) % shape.width],
    )
    .reference();
    let without_epsilon = Fixture {
        epsilon: 0.0,
        ..fixture
    }
    .reference();
    for (name, fault) in [
        ("flattened heads", flattened),
        ("shifted gain", wrong_gain),
        ("omitted epsilon", without_epsilon),
    ] {
        let maximum = fault
            .iter()
            .zip(&reference)
            .map(|(fault, correct)| (fault - correct).abs())
            .fold(0.0_f64, f64::max);
        assert!(maximum > 0.01, "{name}: max difference {maximum}");
    }
}
