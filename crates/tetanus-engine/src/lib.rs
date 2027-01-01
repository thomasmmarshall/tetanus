//! Research execution over stored F32 rows. The scalar oracle is test-only.

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonFinite,
    Mask,
}

/// One row-major bias-free feed-forward block. Gate and up are [width, input],
/// down is [output, width]. No projection or trace is cached across calls.
pub struct SwiGlu<'a> {
    input: usize,
    width: usize,
    output: usize,
    gate: &'a [f32],
    up: &'a [f32],
    down: &'a [f32],
}

/// Valid rows start at position zero. Padding follows and is never read.
pub struct Prompt<'a> {
    pub rows: &'a [f32],
    pub valid: usize,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub struct Position {
    pub layer: usize,
    pub prompt: usize,
    pub row: usize,
}

/// The optional mask is indexed by physical intermediate coordinate.
/// Observation always sees the product before masking.
pub struct Session<'a> {
    layer: usize,
    weights: SwiGlu<'a>,
    product: Vec<f32>,
    projected: Vec<f32>,
}

fn finite(values: &[f32]) -> Result<(), Error> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

fn dot(row: &[f32], input: &[f32]) -> f32 {
    row.iter()
        .zip(input)
        .fold(0.0, |sum, (&w, &x)| w.mul_add(x, sum))
}

impl<'a> SwiGlu<'a> {
    pub fn new(
        input: usize,
        width: usize,
        gate: &'a [f32],
        up: &'a [f32],
        down: &'a [f32],
    ) -> Result<Self, Error> {
        if input == 0
            || width == 0
            || input.checked_mul(width) != Some(gate.len())
            || up.len() != gate.len()
            || down.is_empty()
            || !down.len().is_multiple_of(width)
        {
            return Err(Error::Shape);
        }
        for weights in [gate, up, down] {
            finite(weights)?;
        }
        Ok(Self {
            input,
            width,
            output: down.len() / width,
            gate,
            up,
            down,
        })
    }

    pub fn session(self, layer: usize) -> Session<'a> {
        Session {
            layer,
            product: vec![0.; self.width],
            projected: vec![0.; self.output],
            weights: self,
        }
    }
}

impl Session<'_> {
    /// The callback borrows the unmasked product and projected output for one
    /// valid row. Discard the whole case on error, including earlier callbacks.
    pub fn forward(
        &mut self,
        prompts: &[Prompt<'_>],
        mask: Option<&[bool]>,
        mut observe: impl FnMut(Position, &[f32], &[f32]),
    ) -> Result<(), Error> {
        let w = &self.weights;
        if mask.is_some_and(|m| m.len() != w.width) {
            return Err(Error::Mask);
        }
        if prompts.is_empty() {
            return Err(Error::Shape);
        }
        for prompt in prompts {
            if prompt.valid == 0
                || !prompt.rows.len().is_multiple_of(w.input)
                || prompt.valid > prompt.rows.len() / w.input
            {
                return Err(Error::Shape);
            }
            finite(&prompt.rows[..prompt.valid * w.input])?;
        }
        for (prompt, data) in prompts.iter().enumerate() {
            for (row, input) in data.rows.chunks_exact(w.input).take(data.valid).enumerate() {
                for ((slot, gate), up) in self
                    .product
                    .iter_mut()
                    .zip(w.gate.chunks_exact(w.input))
                    .zip(w.up.chunks_exact(w.input))
                {
                    let g = dot(gate, input);
                    let u = dot(up, input);
                    finite(&[g, u])?;
                    // Evaluate sigmoid without overflowing exp on negative gates.
                    let z = (-g.abs()).exp();
                    let sigmoid = if g < 0. { z / (1. + z) } else { 1. / (1. + z) };
                    *slot = if g.abs() < 2. * f32::MIN_POSITIVE {
                        // The sigmoid rounds to 1/2 here. Apply it after the up
                        // factor so a subnormal gate is not rounded away first.
                        (f64::from(g) * f64::from(u) * 0.5) as f32
                    } else if g < 0. && z < f32::MIN_POSITIVE {
                        // Keep suppression representable until the up value is applied.
                        let half = (0.5 * g).exp();
                        (g * half) * (u * half)
                    } else {
                        (g * sigmoid) * u
                    };
                }
                finite(&self.product)?;
                for (slot, weights) in self.projected.iter_mut().zip(w.down.chunks_exact(w.width)) {
                    *slot = match mask {
                        None => dot(weights, &self.product),
                        Some(keep) => weights.iter().zip(&self.product).zip(keep).fold(
                            0.,
                            |sum, ((weight, x), active)| {
                                if *active {
                                    weight.mul_add(*x, sum)
                                } else {
                                    sum
                                }
                            },
                        ),
                    };
                }
                finite(&self.projected)?;
                observe(
                    Position {
                        layer: self.layer,
                        prompt,
                        row,
                    },
                    &self.product,
                    &self.projected,
                );
            }
        }
        Ok(())
    }
}
