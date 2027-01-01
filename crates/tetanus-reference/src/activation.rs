//! Synthetic post-SwiGLU tap controls. One reducer per layer and family.
use crate::compaction::{Error, SwiGlu};

pub const CALIBRATION: [[f64; 5]; 2] = [[1., 1., -2., 5., -6.], [1., -1., 2., -5., 6.]];
pub const MATCHED: [[f64; 5]; 2] = [[1., 1., 1., -7., -8.], [1., -1., -1., 7., 8.]];
pub const SHIFTED: [[f64; 5]; 2] = [[1., 7., -8., 1., -1.], [1., -7., 8., -1., 1.]];
pub const MAGNITUDE: [usize; 2] = [0, 1];
pub const ACTIVATION: [usize; 2] = [2, 3];

/// Row-major gate, up and down matrices for hidden width 5 and intermediate width 4.
pub struct Fixture {
    pub gate: [f64; 20],
    pub up: [f64; 20],
    pub down: [f64; 20],
}

pub fn fixture() -> Fixture {
    let mut f = Fixture {
        gate: [0.; 20],
        up: [0.; 20],
        down: [0.; 20],
    };
    for (i, d) in [6., 5., 2., 1.].into_iter().enumerate() {
        f.gate[i * 5] = 1.;
        f.up[i * 5 + i + 1] = 1.;
        f.down[i * 4 + i] = d;
    }
    f
}

impl Fixture {
    pub fn reference(&self) -> Result<SwiGlu, Error> {
        SwiGlu::new(
            5,
            4,
            self.gate.to_vec(),
            self.up.to_vec(),
            self.down.to_vec(),
        )
    }
}

/// Submit one complete prompt at a time, in order. Discard the reducer after any error.
pub struct PromptMeans {
    row_sum: Vec<f64>,
    prompt_sum: Vec<f64>,
    rows: usize,
    prompts: usize,
    open: bool,
}

impl PromptMeans {
    pub fn new(width: usize) -> Result<Self, Error> {
        if width == 0 {
            return Err(Error::InvalidShape);
        }
        Ok(Self {
            row_sum: vec![0.; width],
            prompt_sum: vec![0.; width],
            rows: 0,
            prompts: 0,
            open: false,
        })
    }

    /// Invalid rows are padding. Their contents are never read.
    pub fn row<T: Copy + Into<f64>>(&mut self, values: &[T], valid: bool) -> Result<(), Error> {
        if values.len() != self.row_sum.len() {
            return Err(Error::InvalidShape);
        }
        self.open = true;
        if !valid {
            return Ok(());
        }
        for (sum, &value) in self.row_sum.iter_mut().zip(values) {
            *sum += value.into().abs();
            if !sum.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        self.rows = self.rows.checked_add(1).ok_or(Error::InvalidShape)?;
        Ok(())
    }

    pub fn end_prompt(&mut self) -> Result<(), Error> {
        if self.rows == 0 {
            return Err(Error::InvalidShape);
        }
        for (total, sum) in self.prompt_sum.iter_mut().zip(&mut self.row_sum) {
            *total += *sum / self.rows as f64;
            if !total.is_finite() {
                return Err(Error::NonFinite);
            }
            *sum = 0.;
        }
        self.prompts = self.prompts.checked_add(1).ok_or(Error::InvalidShape)?;
        self.rows = 0;
        self.open = false;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<f64>, Error> {
        if self.prompts == 0 || self.open {
            return Err(Error::InvalidShape);
        }
        for total in &mut self.prompt_sum {
            *total /= self.prompts as f64;
        }
        Ok(self.prompt_sum)
    }
}

/// Prompt-weighted means from borrowed, row-major F32 tiles for one layer and family.
///
/// Prompt ends are exclusive physical row offsets, including padding. Discard
/// the reducer after any error.
pub struct TiledPromptMeans<'a> {
    means: PromptMeans,
    width: usize,
    rows: usize,
    prompt_ends: &'a [usize],
}

impl<'a> TiledPromptMeans<'a> {
    pub fn new(width: usize, prompt_ends: &'a [usize]) -> Result<Self, Error> {
        if prompt_ends.first().copied().unwrap_or(0) == 0
            || !prompt_ends.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(Error::InvalidShape);
        }
        Ok(Self {
            means: PromptMeans::new(width)?,
            width,
            rows: 0,
            prompt_ends,
        })
    }

    /// Push a nonempty tile with one validity flag per physical row.
    pub fn push(&mut self, values: &[f32], valid: &[bool]) -> Result<(), Error> {
        let end_row = self
            .rows
            .checked_add(valid.len())
            .ok_or(Error::InvalidShape)?;
        if valid.is_empty()
            || self.width.checked_mul(valid.len()) != Some(values.len())
            || end_row > self.prompt_ends.last().copied().unwrap_or(self.rows)
        {
            return Err(Error::InvalidShape);
        }

        for (values, &valid) in values.chunks_exact(self.width).zip(valid) {
            self.means.row(values, valid)?;
            self.rows += 1;
            if self.prompt_ends.first() == Some(&self.rows) {
                self.means.end_prompt()?;
                self.prompt_ends = &self.prompt_ends[1..];
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<f64>, Error> {
        if !self.prompt_ends.is_empty() {
            return Err(Error::InvalidShape);
        }
        self.means.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compaction::Retained;

    #[test]
    fn equal_prompt_weight_excludes_padding() {
        let mut m = PromptMeans::new(2).unwrap();
        m.row(&[-2f32, 0.], true).unwrap();
        m.row(&[f32::NAN, 99.], false).unwrap();
        m.end_prompt().unwrap();
        m.row(&[4., -6.], true).unwrap();
        m.row(&[8., 2.], true).unwrap();
        m.end_prompt().unwrap();
        assert_eq!(m.finish().unwrap(), [4., 2.]);
    }

    #[test]
    fn reject_invalid_streams() {
        let layer = fixture().reference().unwrap();
        assert_eq!(layer.activations(&[f64::MAX; 5]), Err(Error::NonFinite));
        let fresh = || PromptMeans::new(1).unwrap();
        assert!(PromptMeans::new(0).is_err());
        assert!(fresh().finish().is_err());
        assert!(fresh().end_prompt().is_err());
        assert!(fresh().row(&[1., 2.], true).is_err());
        assert_eq!(fresh().row(&[f64::NAN], true), Err(Error::NonFinite));
        let mut m = fresh();
        m.row(&[1.], true).unwrap();
        m.end_prompt().unwrap();
        m.row(&[0.], false).unwrap();
        assert!(m.finish().is_err());
    }

    #[test]
    fn tiled_means_are_independent_of_tile_boundaries_and_padding() {
        let valid_magnitudes = [2., -4., 8., -12., 16., -20., 24.];
        let padded = [
            2.,
            f32::NAN,
            f32::NAN,
            f32::NAN,
            -4.,
            8.,
            f32::NAN,
            f32::NAN,
            -12.,
            16.,
            -20.,
            24.,
        ];
        for width in [4, 257] {
            for (magnitudes, ends) in [
                (&valid_magnitudes[..], [1, 3, 7]),
                (&padded[..], [4, 8, 12]),
            ] {
                for tile_height in [1, 3, 4, 5] {
                    let mut reducer = TiledPromptMeans::new(width, &ends).unwrap();
                    let mut tile = Vec::with_capacity(width * tile_height);
                    let mut valid = Vec::with_capacity(tile_height);
                    for rows in magnitudes.chunks(tile_height) {
                        tile.clear();
                        valid.clear();
                        for &magnitude in rows {
                            valid.push(magnitude.is_finite());
                            tile.extend((1..=width).map(|channel| magnitude * channel as f32));
                        }
                        reducer.push(&tile, &valid).unwrap();
                    }
                    let actual = reducer.finish().unwrap();
                    let expected: Vec<_> = (1..=width)
                        .map(|channel| f64::from(26 * channel as u32) / 3.)
                        .collect();
                    assert_eq!(
                        actual, expected,
                        "width {width}, ends {ends:?}, height {tile_height}"
                    );
                }
            }
        }
    }

    #[test]
    fn tiled_means_reject_invalid_shapes_boundaries_and_values() {
        for ends in [&[][..], &[0][..], &[1, 1][..], &[2, 1][..]] {
            assert!(matches!(
                TiledPromptMeans::new(1, ends),
                Err(Error::InvalidShape)
            ));
        }
        assert!(matches!(
            TiledPromptMeans::new(0, &[1]),
            Err(Error::InvalidShape)
        ));
        for (values, valid, error) in [
            (&[][..], &[][..], Error::InvalidShape),
            (&[1., 2.][..], &[true][..], Error::InvalidShape),
            (&[1., 2.][..], &[true, true][..], Error::InvalidShape),
            (&[f32::NAN][..], &[false][..], Error::InvalidShape),
            (&[f32::NAN][..], &[true][..], Error::NonFinite),
        ] {
            let mut reducer = TiledPromptMeans::new(1, &[1]).unwrap();
            assert_eq!(reducer.push(values, valid), Err(error));
        }

        let mut reducer = TiledPromptMeans::new(1, &[1, 2]).unwrap();
        reducer.push(&[1.], &[true]).unwrap();
        assert_eq!(reducer.finish(), Err(Error::InvalidShape));
    }

    #[test]
    fn frozen_masks_match_gathered_outputs() {
        let layer = fixture().reference().unwrap();
        let gain = 1. / (1. + (-1f64).exp());
        let mut m = PromptMeans::new(4).unwrap();
        for x in CALIBRATION {
            m.row(&layer.activations(&x).unwrap(), true).unwrap();
            m.end_prompt().unwrap();
        }
        for (score, v) in m.finish().unwrap().iter().zip([1., 2., 5., 6.]) {
            assert!((score - gain * v).abs() < 1e-12);
        }
        for (keep, expected) in [(MAGNITUDE, [520., 10.]), (ACTIVATION, [122., 6728.])] {
            let ids = Retained::new(4, keep.to_vec()).unwrap();
            let compact = layer.compact(&ids).unwrap();
            for (set, target) in [MATCHED, SHIFTED].into_iter().zip(expected) {
                let mut sse = 0.;
                for x in set {
                    let intact = layer.forward(&x).unwrap();
                    let mask = layer.forward_masked(&x, &ids).unwrap();
                    assert_eq!(mask, compact.forward(&x).unwrap());
                    assert_eq!(intact[4], 0.);
                    sse += intact
                        .iter()
                        .zip(mask)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>();
                }
                assert!((sse / gain.powi(2) - target).abs() < 1e-9);
            }
        }
    }
}
