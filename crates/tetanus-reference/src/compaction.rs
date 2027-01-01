//! Scalar references for physical SwiGLU compaction and a dense activation mask.

use crate::{matvec, swiglu};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidShape,
    InvalidCoordinates,
    IncompatibleGroups,
    NonFinite,
}

/// Maps each compact coordinate to its original intermediate coordinate.
#[derive(Debug)]
pub struct Retained {
    parent_width: usize,
    coordinates: Vec<usize>,
}

impl Retained {
    pub fn new(parent_width: usize, coordinates: Vec<usize>) -> Result<Self, Error> {
        if coordinates.is_empty() || coordinates.len() > parent_width {
            return Err(Error::InvalidCoordinates);
        }
        let mut sorted = coordinates.clone();
        sorted.sort_unstable();
        if sorted.iter().any(|&index| index >= parent_width)
            || sorted.windows(2).any(|pair| pair[0] == pair[1])
        {
            return Err(Error::InvalidCoordinates);
        }
        Ok(Self {
            parent_width,
            coordinates,
        })
    }

    pub fn coordinates(&self) -> &[usize] {
        &self.coordinates
    }

    /// Maps compact down-projection groups to original groups when packed bytes
    /// can be copied verbatim. The group width must be the same in both layouts.
    pub fn down_groups(&self, group_width: usize) -> Result<Vec<usize>, Error> {
        if group_width == 0 {
            return Err(Error::IncompatibleGroups);
        }
        self.coordinates
            .chunks(group_width)
            .map(|group| {
                let start = group[0];
                let source_len = (self.parent_width - start).min(group_width);
                if !start.is_multiple_of(group_width)
                    || source_len != group.len()
                    || !group.iter().copied().eq(start..start + source_len)
                {
                    return Err(Error::IncompatibleGroups);
                }
                Ok(start / group_width)
            })
            .collect()
    }
}

/// Bias-free projections stored in row-major f64 format.
#[derive(Debug)]
pub struct SwiGlu {
    hidden: usize,
    intermediate: usize,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
}

impl SwiGlu {
    pub fn new(
        hidden: usize,
        intermediate: usize,
        gate: Vec<f64>,
        up: Vec<f64>,
        down: Vec<f64>,
    ) -> Result<Self, Error> {
        let size = hidden
            .checked_mul(intermediate)
            .ok_or(Error::InvalidShape)?;
        if size == 0 || [gate.len(), up.len(), down.len()] != [size; 3] {
            return Err(Error::InvalidShape);
        }
        if gate.iter().chain(&up).chain(&down).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            hidden,
            intermediate,
            gate,
            up,
            down,
        })
    }

    /// Returns densely stored weights at the selected width, in retained order.
    pub fn compact(&self, retained: &Retained) -> Result<Self, Error> {
        self.check_parent(retained)?;
        let indices = retained.coordinates();
        let rows = |matrix: &[f64]| {
            indices
                .iter()
                .flat_map(|&index| &matrix[index * self.hidden..(index + 1) * self.hidden])
                .copied()
                .collect()
        };
        let down = self
            .down
            .chunks_exact(self.intermediate)
            .flat_map(|row| indices.iter().map(|&index| row[index]))
            .collect();
        Ok(Self {
            hidden: self.hidden,
            intermediate: indices.len(),
            gate: rows(&self.gate),
            up: rows(&self.up),
            down,
        })
    }

    /// Gate, up and down payload bytes. The retained map is separate metadata.
    pub fn payload_bytes(&self) -> u128 {
        (self.gate.len() as u128 + self.up.len() as u128 + self.down.len() as u128)
            * size_of::<f64>() as u128
    }

    pub fn forward(&self, input: &[f64]) -> Result<Vec<f64>, Error> {
        let activations = self.activations(input)?;
        self.project_down(&activations)
    }

    /// Evaluate the full matrices and zero excluded activations in parent order.
    pub fn forward_masked(&self, input: &[f64], retained: &Retained) -> Result<Vec<f64>, Error> {
        self.check_parent(retained)?;
        let activations = self.activations(input)?;
        let mut masked = vec![0.0; self.intermediate];
        for &index in retained.coordinates() {
            masked[index] = activations[index];
        }
        self.project_down(&masked)
    }

    fn check_parent(&self, retained: &Retained) -> Result<(), Error> {
        if self.intermediate != retained.parent_width {
            return Err(Error::InvalidShape);
        }
        Ok(())
    }

    /// Post-SwiGLU values in intermediate coordinate order, before masking or down projection.
    pub fn activations(&self, input: &[f64]) -> Result<Vec<f64>, Error> {
        if input.len() != self.hidden {
            return Err(Error::InvalidShape);
        }
        if input.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        let values: Vec<_> = matvec(&self.gate, input)
            .into_iter()
            .zip(matvec(&self.up, input))
            .map(|(gate, up)| swiglu(gate, up))
            .collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(values)
    }

    fn project_down(&self, activations: &[f64]) -> Result<Vec<f64>, Error> {
        let output = matvec(&self.down, activations);
        if output.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
