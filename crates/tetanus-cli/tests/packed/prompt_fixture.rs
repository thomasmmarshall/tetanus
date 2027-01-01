use super::fixture::Fixture;
use tetanus_cli::metal_decode::PackedFormat;

pub(super) const TOKEN_COUNTS: [usize; 5] = [1, 3, 4, 5, 17];

pub(super) struct PromptFixture {
    pub matrix: Fixture,
    pub tokens: usize,
    pub input: Vec<f32>,
    pub expected: Vec<f32>,
}

impl PromptFixture {
    pub fn new(format: PackedFormat, tokens: usize) -> Self {
        assert!(TOKEN_COUNTS.contains(&tokens));
        Self::with_rows(format, tokens, 7)
    }

    pub fn with_rows(format: PackedFormat, tokens: usize, rows: usize) -> Self {
        let matrix = Fixture::new(format, rows, 768, false);
        let mut input = Vec::with_capacity(tokens * matrix.columns);
        let mut expected = Vec::with_capacity(tokens * matrix.rows);
        for token in 0..tokens {
            let first = input.len();
            let gain = [1.0, -0.5, 0.25, -1.0][token % 4];
            input.extend(
                (0..matrix.columns)
                    .map(|col| gain * matrix.input[(col + 3 * token) % matrix.columns]),
            );
            for row in matrix.expanded.chunks_exact(matrix.columns) {
                let mut sum = 0.0;
                let mut magnitude = 0.0;
                for (&weight, &x) in row.iter().zip(&input[first..]) {
                    let term = f64::from(weight) * f64::from(x);
                    let units = term * 4096.0;
                    assert_eq!(units.fract(), 0.0);
                    sum += term;
                    magnitude += units.abs();
                }
                assert!(magnitude < f64::from(1 << 24));
                expected.push(sum as f32);
            }
        }
        for (left, right) in expected
            .chunks_exact(matrix.rows)
            .zip(expected[matrix.rows..].chunks_exact(matrix.rows))
        {
            assert_ne!(left, right, "adjacent tokens need distinct output controls");
        }
        Self {
            matrix,
            tokens,
            input,
            expected,
        }
    }
}
