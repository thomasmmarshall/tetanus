//! Independent control for reducing materialized synthetic activation traces.

use std::fmt;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    InvalidPrompt { prompt: usize },
    NonFinite { row: usize, channel: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => formatter.write_str("invalid activation trace shape"),
            Self::InvalidPrompt { prompt } => {
                write!(
                    formatter,
                    "invalid activation bounds or valid rows for prompt {prompt}"
                )
            }
            Self::NonFinite { row, channel } => {
                write!(
                    formatter,
                    "nonfinite activation at row {row}, channel {channel}"
                )
            }
        }
    }
}

impl std::error::Error for Error {}

/// Compute the mean absolute activation per channel with equal weight for each prompt.
/// The data represents one layer in row-major order. Prompt ends are exclusive physical
/// row indices and partition the entire trace. Invalid rows are ignored.
pub fn means(
    width: usize,
    rows: &[f32],
    valid: &[bool],
    prompt_ends: &[usize],
) -> Result<Vec<f64>, Error> {
    if width == 0
        || valid.len().checked_mul(width) != Some(rows.len())
        || prompt_ends.is_empty()
        || prompt_ends.last().copied() != Some(valid.len())
    {
        return Err(Error::InvalidShape);
    }

    let mut start = 0;
    for (prompt, &end) in prompt_ends.iter().enumerate() {
        if end <= start || end > valid.len() || !valid[start..end].contains(&true) {
            return Err(Error::InvalidPrompt { prompt });
        }
        start = end;
    }

    for (row, (values, &keep)) in rows.chunks_exact(width).zip(valid).enumerate() {
        if keep && let Some(channel) = values.iter().position(|value| !value.is_finite()) {
            return Err(Error::NonFinite { row, channel });
        }
    }

    let means = (0..width)
        .map(|channel| {
            let mut total = 0.0;
            let mut start = 0;
            for &end in prompt_ends {
                let mut count = 0;
                let mut sum = 0.0;
                for row in (start..end).filter(|&row| valid[row]) {
                    sum += f64::from(rows[row * width + channel]).abs();
                    count += 1;
                }
                total += sum / count as f64;
                start = end;
            }
            total / prompt_ends.len() as f64
        })
        .collect();
    Ok(means)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_readback_matches_planted_means() {
        for width in [4, 257] {
            for positions in [[0, 4, 5, 8, 9, 10, 11], [2, 4, 6, 8, 9, 10, 11]] {
                let mut rows = vec![f32::NAN; 12 * width];
                let mut valid = [false; 12];
                for ((row, magnitude), sign) in positions
                    .into_iter()
                    .zip([2., 4., 8., 1., 3., 5., 7.])
                    .zip([-1., -1., 1., -1., 1., -1., 1.])
                {
                    valid[row] = true;
                    for (channel, value) in
                        rows[row * width..(row + 1) * width].iter_mut().enumerate()
                    {
                        *value = sign * (magnitude + channel as f32);
                    }
                }
                let result = means(width, &rows, &valid, &[4, 8, 12]).unwrap();
                assert_eq!(result.len(), width);
                for (channel, value) in result.into_iter().enumerate() {
                    assert_eq!(value, 4. + channel as f64, "channel {channel}");
                }
            }
        }
    }

    #[test]
    fn widens_before_summing_and_reports_nonfinite_coordinates() {
        assert_eq!(
            means(1, &[f32::MAX, -f32::MAX], &[true, true], &[2]),
            Ok(vec![f64::from(f32::MAX)])
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                means(2, &[0., 0., 1., bad], &[true, true], &[2]),
                Err(Error::NonFinite { row: 1, channel: 1 })
            );
        }
    }

    #[test]
    fn checks_shape_and_every_prompt_boundary() {
        let rows = [1., 2., 3.];
        let valid = [true, false, true];
        assert_eq!(means(0, &[], &valid, &[3]), Err(Error::InvalidShape));
        assert_eq!(means(2, &rows, &valid, &[3]), Err(Error::InvalidShape));
        assert_eq!(means(1, &rows, &valid[..2], &[3]), Err(Error::InvalidShape));
        assert_eq!(means(1, &rows, &valid, &[]), Err(Error::InvalidShape));
        assert_eq!(means(1, &rows, &valid, &[2]), Err(Error::InvalidShape));
        for (ends, prompt) in [
            (&[0, 3][..], 0),
            (&[1, 1, 3], 1),
            (&[3, 2, 3], 1),
            (&[4, 3], 0),
            (&[1, 2, 3], 1),
        ] {
            assert_eq!(
                means(1, &rows, &valid, ends),
                Err(Error::InvalidPrompt { prompt })
            );
        }
    }
}
