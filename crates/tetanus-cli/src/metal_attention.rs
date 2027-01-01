//! Dense causal attention for a single sequence. Inputs are already projected
//! and position-encoded. Each tensor is contiguous in token/head/channel order.

#[cfg(target_os = "macos")]
mod dispatch;
#[cfg(target_os = "macos")]
pub use dispatch::{AttentionBuffers, BufferBinding, MetalAttention};

/// The query chunk starts at `query_start` in the full, zero-based KV prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionShape {
    pub query_tokens: u32,
    pub kv_tokens: u32,
    pub query_start: u32,
    pub query_heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
}

/// Bounds and buffer sizes for one dispatch. Q and output are F32. K and V
/// are F16. Query heads are grouped contiguously by their shared KV head.
#[derive(Clone, Copy, Debug)]
pub struct AttentionPlan {
    shape: AttentionShape,
    groups: u32,
    query_bytes: usize,
    kv_bytes: usize,
}

impl AttentionPlan {
    pub fn new(shape: AttentionShape) -> Result<Self, &'static str> {
        let AttentionShape {
            query_tokens,
            kv_tokens,
            query_start,
            query_heads,
            kv_heads,
            head_dim,
        } = shape;
        if query_tokens == 0
            || kv_heads == 0
            || query_heads == 0
            || !query_heads.is_multiple_of(kv_heads)
            || !(1..=256).contains(&head_dim)
        {
            return Err("unsupported attention shape");
        }
        if query_start
            .checked_add(query_tokens)
            .filter(|&end| end <= kv_tokens)
            .is_none()
        {
            return Err("query chunk lies outside the KV prefix");
        }
        let groups = query_tokens
            .checked_mul(query_heads)
            .ok_or("attention dispatch size overflow")?;
        let query_bytes = tensor_bytes(groups, 1, head_dim, size_of::<f32>())?;
        let kv_bytes = tensor_bytes(kv_tokens, kv_heads, head_dim, size_of::<u16>())?;
        Ok(Self {
            shape,
            groups,
            query_bytes,
            kv_bytes,
        })
    }

    pub fn shape(self) -> AttentionShape {
        self.shape
    }

    pub fn threadgroups(self) -> u32 {
        self.groups
    }

    /// Byte length of each of Q and output.
    pub fn query_bytes(self) -> usize {
        self.query_bytes
    }

    /// Byte length of each of K and V.
    pub fn kv_bytes(self) -> usize {
        self.kv_bytes
    }

    /// No auxiliary device buffer or dynamic threadgroup allocation is used.
    pub fn scratch_bytes(self) -> usize {
        0
    }
}

fn tensor_bytes(
    tokens: u32,
    heads: u32,
    head_dim: u32,
    element_bytes: usize,
) -> Result<usize, &'static str> {
    let elements = tokens
        .checked_mul(heads)
        .and_then(|rows| rows.checked_mul(head_dim))
        .ok_or("attention tensor exceeds 32-bit element indexing")?;
    (elements as usize)
        .checked_mul(element_bytes)
        .ok_or("attention tensor byte length overflow")
}
