//! Checked row-major FP32 views for RMS normalization with shared gain.

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::RmsNorm;

/// Largest supported mathematical output magnitude. This gives the rounded
/// FP32 arithmetic headroom below the representable overflow boundary.
pub const RMS_MAX_ABS_OUTPUT: f32 = f32::MAX / 2.0;

/// Minimum buffer spans in bytes, excluding padding after the last row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RmsSpans {
    pub input: usize,
    pub gain: usize,
    pub output: usize,
}

/// Each row has `width` contiguous channels. Strides are in FP32 elements.
///
/// The same contiguous gain vector applies to every row. For Qwen3 Q and K
/// normalization, each row is one head and the two projections use separate gains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RmsShape {
    pub rows: usize,
    pub width: usize,
    pub input_stride: usize,
    pub output_stride: usize,
}

impl RmsShape {
    /// Validate the layout and return the byte spans touched by the shader.
    pub fn spans(self) -> Result<RmsSpans, &'static str> {
        if self.rows == 0 || self.width == 0 {
            return Err("RMSNorm needs nonempty matrices");
        }
        let span = |rows: usize, stride: usize| {
            if stride < self.width {
                return Err("RMSNorm rows overlap");
            }
            for value in [rows, self.width, stride] {
                u32::try_from(value).map_err(|_| "RMSNorm dimensions exceed 32 bits")?;
            }
            let last_index = (rows - 1)
                .checked_mul(stride)
                .and_then(|base| base.checked_add(self.width - 1))
                .ok_or("RMSNorm element index overflow")?;
            u32::try_from(last_index).map_err(|_| "RMSNorm element index exceeds 32 bits")?;
            last_index
                .checked_add(1)
                .and_then(|elements| elements.checked_mul(size_of::<f32>()))
                .ok_or("RMSNorm byte span overflow")
        };
        Ok(RmsSpans {
            input: span(self.rows, self.input_stride)?,
            gain: span(1, self.width)?,
            output: span(self.rows, self.output_stride)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: RmsShape = RmsShape {
        rows: 2,
        width: 3,
        input_stride: 5,
        output_stride: 4,
    };

    #[test]
    fn normalisation_spans_omit_final_padding_and_share_gain() {
        assert_eq!(
            SHAPE.spans(),
            Ok(RmsSpans {
                input: 32,
                gain: 12,
                output: 28
            })
        );
    }

    #[test]
    fn normalisation_rejects_empty_overlapping_and_overflowing_shapes() {
        for shape in [
            RmsShape { rows: 0, ..SHAPE },
            RmsShape { width: 0, ..SHAPE },
            RmsShape {
                input_stride: 2,
                ..SHAPE
            },
            RmsShape {
                output_stride: 2,
                ..SHAPE
            },
            RmsShape {
                rows: usize::MAX,
                ..SHAPE
            },
            RmsShape {
                input_stride: u32::MAX as usize,
                ..SHAPE
            },
        ] {
            assert!(shape.spans().is_err(), "{shape:?}");
        }
    }
}
