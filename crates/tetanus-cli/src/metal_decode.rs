//! Matrix-vector products and selected-row decoding over native GGUF K blocks.

use std::{fmt, ops::Range};

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::{BufferBinding, PackedDecode, PackedEmbeddings, PackedPromptTile};

const BLOCK_COLUMNS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedFormat {
    Q4K,
    Q6K,
}

impl PackedFormat {
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }
}

/// Checked dimensions and occupied buffer spans for a packed row-major table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedShape {
    format: PackedFormat,
    rows: u32,
    blocks_per_row: u32,
    row_stride_bytes: usize,
    weight_span: usize,
    input_span: usize,
    output_span: usize,
}

impl PackedShape {
    /// The stride includes any gap between rows. The last row requires only its
    /// block payload, without trailing padding. Columns must be a multiple of 256.
    pub fn new(
        format: PackedFormat,
        rows: usize,
        columns: usize,
        row_stride_bytes: usize,
    ) -> Result<Self, DecodeError> {
        if rows == 0
            || columns == 0
            || !columns.is_multiple_of(BLOCK_COLUMNS)
            || u32::try_from(columns).is_err()
        {
            return Err(DecodeError::InvalidShape);
        }
        let blocks_per_row = columns / BLOCK_COLUMNS;
        let row_bytes = blocks_per_row
            .checked_mul(format.block_bytes())
            .ok_or(DecodeError::InvalidShape)?;
        if row_stride_bytes < row_bytes {
            return Err(DecodeError::InvalidShape);
        }
        let weight_span = (rows - 1)
            .checked_mul(row_stride_bytes)
            .and_then(|preceding| preceding.checked_add(row_bytes))
            .ok_or(DecodeError::InvalidShape)?;
        let input_span = columns
            .checked_mul(size_of::<f32>())
            .ok_or(DecodeError::InvalidShape)?;
        let output_span = rows
            .checked_mul(size_of::<f32>())
            .ok_or(DecodeError::InvalidShape)?;
        Ok(Self {
            format,
            rows: u32::try_from(rows).map_err(|_| DecodeError::InvalidShape)?,
            blocks_per_row: blocks_per_row as u32,
            row_stride_bytes,
            weight_span,
            input_span,
            output_span,
        })
    }

    pub const fn weight_span(self) -> usize {
        self.weight_span
    }

    /// Validate logical spans in bytes for weights, input and output, in that order.
    /// Overlap between bindings to a shared buffer is checked separately at encode.
    pub fn binding_ranges(
        self,
        offsets: [usize; 3],
        lengths: [usize; 3],
    ) -> Result<[Range<usize>; 3], DecodeError> {
        self.prompt_binding_ranges(1, offsets, lengths)
    }

    /// Validate a packed matrix and complete token-major F32 input and output.
    /// Overlap is checked separately by the encoder.
    pub fn prompt_binding_ranges(
        self,
        tokens: usize,
        offsets: [usize; 3],
        lengths: [usize; 3],
    ) -> Result<[Range<usize>; 3], DecodeError> {
        if tokens == 0 {
            return Err(DecodeError::InvalidShape);
        }
        let input = self
            .input_span
            .checked_mul(tokens)
            .ok_or(DecodeError::ShortBinding(1))?;
        let output = self
            .output_span
            .checked_mul(tokens)
            .ok_or(DecodeError::ShortBinding(2))?;
        let bytes = [self.weight_span, input, output];
        let mut ranges = [0..0, 0..0, 0..0];
        for (index, range) in ranges.iter_mut().enumerate() {
            *range = binding_range(offsets[index], lengths[index], bytes[index], index)?;
        }
        Ok(ranges)
    }

    /// Validate the complete packed table and contiguous F32 output binding.
    /// Rows must be nonempty and within the table's vocabulary.
    pub fn embedding_ranges(
        self,
        rows: &[u32],
        offsets: [usize; 2],
        lengths: [usize; 2],
    ) -> Result<[Range<usize>; 2], DecodeError> {
        if rows.is_empty() {
            return Err(DecodeError::InvalidShape);
        }
        if let Some(&row) = rows.iter().find(|&&row| row >= self.rows) {
            return Err(DecodeError::RowOutOfBounds(row));
        }
        let output_bytes = rows
            .len()
            .checked_mul(self.input_span)
            .ok_or(DecodeError::ShortBinding(1))?;
        Ok([
            binding_range(offsets[0], lengths[0], self.weight_span, 0)?,
            binding_range(offsets[1], lengths[1], output_bytes, 1)?,
        ])
    }
}

fn binding_range(
    offset: usize,
    length: usize,
    span: usize,
    index: usize,
) -> Result<Range<usize>, DecodeError> {
    if index != 0 && !offset.is_multiple_of(align_of::<f32>()) {
        return Err(DecodeError::MisalignedBinding(index));
    }
    let end = offset
        .checked_add(span)
        .filter(|&end| end <= length)
        .ok_or(DecodeError::ShortBinding(index))?;
    Ok(offset..end)
}

#[derive(Debug, PartialEq, Eq)]
pub enum DecodeError {
    InvalidShape,
    RowOutOfBounds(u32),
    MisalignedBinding(usize),
    ShortBinding(usize),
    OverlappingBindings(usize, usize),
    DeviceMismatch,
    Pipeline(String),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape => {
                f.write_str("invalid packed matrix dimensions, stride or empty request")
            }
            Self::RowOutOfBounds(row) => {
                write!(f, "packed embedding row {row} exceeds the vocabulary")
            }
            Self::MisalignedBinding(i) => write!(f, "packed decode binding {i} is misaligned"),
            Self::ShortBinding(i) => write!(f, "packed decode binding {i} exceeds its buffer"),
            Self::OverlappingBindings(i, j) => {
                write!(f, "packed decode bindings {i} and {j} overlap")
            }
            Self::DeviceMismatch => f.write_str("packed decode resources use different devices"),
            Self::Pipeline(message) => write!(f, "packed decode pipeline: {message}"),
        }
    }
}

impl std::error::Error for DecodeError {}
