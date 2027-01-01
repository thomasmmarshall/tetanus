//! Exact controls shared by the GPU screen and the portable fault tests.

use super::{
    attention_calibration::{Case, exact_half},
    shape,
};

pub(super) struct ExactFixture {
    pub data: Case,
    pub expected: Vec<f32>,
}

impl ExactFixture {
    pub fn new(tokens: u32) -> Self {
        let shape = shape(tokens);
        let dim = shape.head_dim as usize;
        let q_stride = (shape.query_heads * shape.head_dim) as usize;
        let kv_stride = (shape.kv_heads * shape.head_dim) as usize;
        let q = (0..tokens as usize * q_stride)
            .map(|i| if i.is_multiple_of(dim) { 1.0 } else { 0.0 })
            .collect();
        let k = vec![0; tokens as usize * kv_stride];
        let v = [-0.25, 2.0]
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(exact_half(value), dim))
            .collect::<Vec<_>>()
            .repeat(tokens as usize);
        let expected = [-0.25, -0.25, 2.0, 2.0]
            .into_iter()
            .flat_map(|value| std::iter::repeat_n(value, dim))
            .collect::<Vec<_>>()
            .repeat(tokens as usize);
        Self {
            data: Case {
                label: "exact",
                shape,
                q,
                k,
                v,
            },
            expected,
        }
    }

    /// Changes future values and keys at the published split, returning that token index.
    pub fn change_future(&mut self) -> usize {
        let shape = self.data.shape;
        let split = (shape.query_tokens as usize / 2).min(128);
        let offset = split * (shape.kv_heads * shape.head_dim) as usize;
        self.data.k[offset..].fill(exact_half(-2.0));
        self.data.v[offset..].fill(exact_half(16.0));
        split
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Failure {
    Length { expected: usize, actual: usize },
    NonFinite(usize),
    Mismatch(usize),
    MissingIncrease(usize),
}

pub(super) fn check_output(output: &[f32], expected: usize) -> Result<(), Failure> {
    if output.len() != expected {
        return Err(Failure::Length {
            expected,
            actual: output.len(),
        });
    }
    output
        .iter()
        .position(|value| !value.is_finite())
        .map_or(Ok(()), |i| Err(Failure::NonFinite(i)))
}

pub(super) fn match_bits(actual: &[f32], expected: &[f32]) -> Result<(), Failure> {
    check_output(actual, expected.len())?;
    actual
        .iter()
        .zip(expected)
        .position(|(a, b)| a.to_bits() != b.to_bits())
        .map_or(Ok(()), |i| Err(Failure::Mismatch(i)))
}

pub(super) fn check_future_change(
    changed: &[f32],
    original: &[f32],
    split_element: usize,
) -> Result<(), Failure> {
    check_output(changed, original.len())?;
    match_bits(&changed[..split_element], &original[..split_element])?;
    changed[split_element..]
        .iter()
        .zip(&original[split_element..])
        .position(|(a, b)| a <= b)
        .map_or(Ok(()), |i| Err(Failure::MissingIncrease(split_element + i)))
}

#[test]
fn rejects_a_chunk_with_the_absolute_start_omitted() {
    let mut fixture = ExactFixture::new(129);
    fixture.change_future();
    let row = (fixture.data.shape.query_heads * fixture.data.shape.head_dim) as usize;
    let whole: Vec<_> = fixture
        .data
        .reference()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    let right = &whole[128 * row..129 * row];
    let mut tail = fixture.data;
    tail.shape.query_start = 128;
    tail.shape.query_tokens = 1;
    tail.q = tail.q.split_off(128 * row);
    let correct: Vec<_> = tail
        .reference()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    assert_eq!(match_bits(&correct, right), Ok(()));
    tail.shape.query_start = 0;
    let reset: Vec<_> = tail
        .reference()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    assert_eq!(match_bits(&reset, right), Err(Failure::Mismatch(0)));
}

#[test]
fn rejects_future_leakage_and_ignored_perturbation() {
    let mut fixture = ExactFixture::new(129);
    let split = fixture.change_future();
    let row = (fixture.data.shape.query_heads * fixture.data.shape.head_dim) as usize;
    let boundary = split * row;
    let mut changed: Vec<_> = fixture
        .data
        .reference()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    assert_eq!(
        check_future_change(&changed, &fixture.expected, boundary),
        Ok(())
    );
    assert_eq!(
        check_future_change(&fixture.expected, &fixture.expected, boundary),
        Err(Failure::MissingIncrease(boundary))
    );

    // At split-1, admitting one extra key is equivalent to using the valid
    // output at split because the two queries have identical inputs.
    changed.copy_within(boundary..boundary + row, boundary - row);
    assert_eq!(
        check_future_change(&changed, &fixture.expected, boundary),
        Err(Failure::Mismatch(boundary - row))
    );
}

#[test]
fn rejects_interleaved_instead_of_contiguous_grouping() {
    let fixture = ExactFixture::new(1);
    let correct: Vec<_> = fixture
        .data
        .reference()
        .into_iter()
        .map(|value| value as f32)
        .collect();
    assert_eq!(match_bits(&correct, &fixture.expected), Ok(()));
    let mut interleaved = correct;
    let dim = fixture.data.shape.head_dim as usize;
    // Contiguous [KV0, KV0, KV1, KV1] becomes [KV0, KV1, KV0, KV1].
    interleaved[dim..3 * dim].rotate_left(dim);
    assert_eq!(
        match_bits(&interleaved, &fixture.expected),
        Err(Failure::Mismatch(dim))
    );
}

#[test]
fn rejects_missing_and_nonfinite_output() {
    let fixture = ExactFixture::new(1);
    let expected = &fixture.expected;
    let len = expected.len();
    assert_eq!(check_output(expected, len), Ok(()));
    assert_eq!(
        check_output(&expected[..len - 1], len),
        Err(Failure::Length {
            expected: len,
            actual: len - 1
        })
    );
    let mut output = expected.clone();
    for bad in [f32::from_bits(u32::MAX), f32::INFINITY] {
        output[len - 1] = bad;
        assert_eq!(check_output(&output, len), Err(Failure::NonFinite(len - 1)));
    }
}

#[test]
fn shared_exact_fixtures_match_the_published_inputs() {
    use super::attention_calibration::input_fingerprint;
    for (tokens, original, changed) in [
        (1, 0x90a7b6c7d0112373, None),
        (127, 0xb8d46c1765ccf393, Some(0x8c89c772099cf393)),
        (128, 0x49b8b524194a2503, Some(0x4a6bcee24bba2503)),
        (129, 0x651bd0cda085eb73, Some(0x9e3d7cb7cc6a2b73)),
        (512, 0x25ba75e406a95ca3, Some(0xb15b3437efc95ca3)),
    ] {
        let mut fixture = ExactFixture::new(tokens);
        let Case { shape, q, k, v, .. } = &fixture.data;
        assert_eq!(input_fingerprint(*shape, q, k, v), original);
        if let Some(changed) = changed {
            fixture.change_future();
            let Case { shape, q, k, v, .. } = &fixture.data;
            assert_eq!(input_fingerprint(*shape, q, k, v), changed);
        }
    }
}
