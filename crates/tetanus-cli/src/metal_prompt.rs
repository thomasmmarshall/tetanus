//! Dense FP32 prompt projection and checked row-major buffer layout.

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::{BufferBinding, PromptMatmul, PromptVariant};

#[cfg(any(target_os = "macos", test))]
const TILE: usize = 16;

/// Minimum Metal buffer spans in bytes, excluding padding after the last row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PromptSpans {
    pub activations: usize,
    pub weights: usize,
    pub output: usize,
}

/// Nonempty matrices for `output[token, row] = sum_k activations[token, k] * weights[row, k]`.
///
/// Strides are measured in FP32 elements. Each row's columns are contiguous.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PromptShape {
    pub tokens: usize,
    pub rows: usize,
    pub inputs: usize,
    pub activation_stride: usize,
    pub weight_stride: usize,
    pub output_stride: usize,
}

impl PromptShape {
    /// Validate the matrices and return the spans touched by the shader.
    pub fn spans(self) -> Result<PromptSpans, &'static str> {
        fn span(rows: usize, cols: usize, stride: usize) -> Result<usize, &'static str> {
            if rows == 0 || cols == 0 || stride < cols {
                return Err("prompt matrices must be nonempty with nonoverlapping rows");
            }
            for value in [rows, cols, stride] {
                u32::try_from(value).map_err(|_| "prompt dimensions exceed 32 bits")?;
            }
            let last = (rows - 1)
                .checked_mul(stride)
                .and_then(|base| base.checked_add(cols - 1))
                .ok_or("prompt element index overflow")?;
            u32::try_from(last).map_err(|_| "prompt element index exceeds 32 bits")?;
            last.checked_add(1)
                .and_then(|len| len.checked_mul(size_of::<f32>()))
                .ok_or("prompt byte span overflow")
        }

        Ok(PromptSpans {
            activations: span(self.tokens, self.inputs, self.activation_stride)?,
            weights: span(self.rows, self.inputs, self.weight_stride)?,
            output: span(self.tokens, self.rows, self.output_stride)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: PromptShape = PromptShape {
        tokens: 2,
        rows: TILE + 1,
        inputs: TILE - 1,
        activation_stride: 20,
        weight_stride: 16,
        output_stride: 21,
    };

    #[test]
    fn spans_end_at_last_valid_element() {
        assert_eq!(
            SHAPE.spans(),
            Ok(PromptSpans {
                activations: 140,
                weights: 1084,
                output: 152,
            })
        );
    }

    #[test]
    fn rejects_empty_overlapping_and_nonrepresentable_shapes() {
        for shape in [
            PromptShape { inputs: 0, ..SHAPE },
            PromptShape {
                activation_stride: 14,
                ..SHAPE
            },
            PromptShape {
                output_stride: 16,
                ..SHAPE
            },
            PromptShape {
                weight_stride: usize::MAX,
                ..SHAPE
            },
            PromptShape {
                activation_stride: u32::MAX as usize,
                ..SHAPE
            },
        ] {
            assert!(shape.spans().is_err(), "{shape:?}");
        }
    }
}
