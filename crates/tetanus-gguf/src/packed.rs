//! Borrow encoded tensor rows without decoding or rearranging them.

mod decode;

use std::io;

use super::{Header, Tensor, invalid, type_layout};

/// Formats supported by the dense Qwen3 packed-weight views.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PackedType {
    F32,
    Q4K,
    Q6K,
}

impl PackedType {
    fn layout(self) -> (&'static str, u64, u64) {
        let id = match self {
            Self::F32 => 0,
            Self::Q4K => 12,
            Self::Q6K => 14,
        };
        type_layout(id).expect("packed types are supported by the GGUF reader")
    }

    fn row_payload(self, k: u32) -> io::Result<u64> {
        let (_, block_elements, block_bytes) = self.layout();
        let width = u64::from(k);
        if width == 0 || !width.is_multiple_of(block_elements) {
            return Err(invalid(
                "packed row width must be a positive whole block count",
            ));
        }
        Ok(width / block_elements * block_bytes)
    }
}

/// An immutable view into encoded file bytes, with N rows of K input values.
/// The file offset is absolute and carries no GPU buffer placement information.
///
/// The view cannot outlive the owner of the file bytes.
///
/// ```compile_fail
/// use tetanus_gguf::{PackedType, PackedView};
/// let view = {
///     let file = vec![0; 144];
///     PackedView::new(&file, 0, 1, 256, 144, PackedType::Q4K).unwrap()
/// };
/// assert_eq!(view.bytes().len(), 144);
/// ```
#[derive(Clone, Copy, Debug)]
pub struct PackedView<'a> {
    bytes: &'a [u8],
    file_offset: u64,
    n: u32,
    k: u32,
    stride_bytes: u64,
    row_payload_bytes: u64,
    encoding: PackedType,
}

impl<'a> PackedView<'a> {
    /// Borrow from a slice representing the entire file. Interior row padding
    /// is included in `bytes()` and excluded from `row()`. The last row
    /// requires only its payload.
    pub fn new(
        file: &'a [u8],
        file_offset: u64,
        n: u32,
        k: u32,
        stride_bytes: u64,
        encoding: PackedType,
    ) -> io::Result<Self> {
        let row_payload_bytes = encoding.row_payload(k)?;
        if n == 0 || stride_bytes < row_payload_bytes {
            return Err(invalid(
                "packed row count is zero or stride is shorter than payload",
            ));
        }
        let end = u64::from(n - 1)
            .checked_mul(stride_bytes)
            .and_then(|prefix| prefix.checked_add(row_payload_bytes))
            .and_then(|span| file_offset.checked_add(span))
            .ok_or_else(|| invalid("packed file range overflow"))?;
        let start = usize::try_from(file_offset)
            .map_err(|_| invalid("packed file offset exceeds address space"))?;
        let end =
            usize::try_from(end).map_err(|_| invalid("packed file end exceeds address space"))?;
        let bytes = file
            .get(start..end)
            .ok_or_else(|| invalid("packed range exceeds file slice"))?;
        Ok(Self {
            bytes,
            file_offset,
            n,
            k,
            stride_bytes,
            row_payload_bytes,
            encoding,
        })
    }

    /// Bind one contiguous GGUF descriptor. GGML stores dimensions as
    /// `[K, N]`. A rank-one F32 vector is represented as one row.
    pub fn from_tensor(file: &'a [u8], tensor: &Tensor) -> io::Result<Self> {
        let encoding = match tensor.dtype {
            "F32" => PackedType::F32,
            "Q4_K" => PackedType::Q4K,
            "Q6_K" => PackedType::Q6K,
            _ => {
                return Err(invalid(format!(
                    "unsupported packed type for {}",
                    tensor.name
                )));
            }
        };
        let (n, k) = match *tensor.dimensions.as_slice() {
            [k] if encoding == PackedType::F32 => (1, k),
            [k, n] => (n, k),
            _ => {
                return Err(invalid(format!(
                    "unsupported packed rank for {}",
                    tensor.name
                )));
            }
        };
        let n = u32::try_from(n).map_err(|_| invalid("packed row count exceeds u32"))?;
        let k = u32::try_from(k).map_err(|_| invalid("packed row width exceeds u32"))?;
        let stride = encoding.row_payload(k)?;
        let (_, block_elements, block_bytes) = encoding.layout();
        if (tensor.block_elements, tensor.block_bytes) != (block_elements, block_bytes)
            || tensor.elements != u64::from(n) * u64::from(k)
            || stride.checked_mul(u64::from(n)) != Some(tensor.bytes)
        {
            return Err(invalid(format!(
                "inconsistent packed descriptor for {}",
                tensor.name
            )));
        }
        Self::new(file, tensor.offset, n, k, stride, encoding)
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
    pub fn file_offset(&self) -> u64 {
        self.file_offset
    }
    pub fn n(&self) -> u32 {
        self.n
    }
    pub fn k(&self) -> u32 {
        self.k
    }
    pub fn stride_bytes(&self) -> u64 {
        self.stride_bytes
    }
    pub fn row_payload_bytes(&self) -> u64 {
        self.row_payload_bytes
    }
    pub fn encoding(&self) -> PackedType {
        self.encoding
    }

    /// Return the encoded payload of a single row.
    pub fn row(&self, index: u32) -> Option<&'a [u8]> {
        if index >= self.n {
            return None;
        }
        // Construction proved the end of the last row fits this slice.
        let start = u64::from(index) * self.stride_bytes;
        self.bytes
            .get(start as usize..(start + self.row_payload_bytes) as usize)
    }
}

/// Bind supported physical tensors in directory order. Reuse a view for a
/// logical alias such as tied embeddings. Separate entries must be disjoint.
pub fn packed_views<'a>(file: &'a [u8], header: &Header) -> io::Result<Vec<PackedView<'a>>> {
    let mut views = Vec::with_capacity(header.tensors.len());
    let mut ranges = Vec::with_capacity(header.tensors.len());
    for tensor in &header.tensors {
        if tensor.offset < header.data_offset {
            return Err(invalid("packed tensor begins before GGUF data"));
        }
        let view = PackedView::from_tensor(file, tensor)?;
        ranges.push((tensor.offset, tensor.offset + tensor.bytes));
        views.push(view);
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(invalid("overlapping packed tensor ranges"));
    }
    Ok(views)
}
