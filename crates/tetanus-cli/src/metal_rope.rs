//! Full-width Qwen3 1.7B rotary embeddings and contiguous F16 KV cache writes.

use std::ops::Range;

#[cfg(target_os = "macos")]
mod dispatch;
#[cfg(target_os = "macos")]
pub use dispatch::{MetalRope, MetalRopeKeyTap, RopeBuffers};

pub const QUERY_HEADS: usize = 16;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const MAX_POSITIONS: usize = 40_960;
#[cfg(target_os = "macos")]
const THETA: f32 = 1_000_000.0;

/// One contiguous chunk in a single layer and sequence. Cache position zero
/// is at the start of the cache bindings, regardless of the current chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopePlan {
    position_start: usize,
    position_end: usize,
    capacity: usize,
}

impl RopePlan {
    pub fn new(
        tokens: usize,
        position_start: usize,
        capacity: usize,
    ) -> Result<Self, &'static str> {
        if tokens == 0 || capacity > MAX_POSITIONS {
            return Err("unsupported Qwen3 RoPE chunk or cache capacity");
        }
        let end = position_start
            .checked_add(tokens)
            .filter(|&end| end <= capacity)
            .ok_or("Qwen3 RoPE chunk lies outside the cache")?;
        Ok(Self {
            position_start,
            position_end: end,
            capacity,
        })
    }

    pub fn positions(self) -> Range<usize> {
        self.position_start..self.position_end
    }

    pub fn query_bytes(self) -> usize {
        self.positions().len() * QUERY_HEADS * HEAD_DIM * size_of::<f32>()
    }

    pub fn kv_input_bytes(self) -> usize {
        self.positions().len() * KV_HEADS * HEAD_DIM * size_of::<f32>()
    }

    pub fn cache_bytes(self) -> usize {
        self.capacity * KV_HEADS * HEAD_DIM * size_of::<u16>()
    }

    /// Bytes modified in each cache binding, relative to its position zero.
    pub fn cache_write_bytes(self) -> Range<usize> {
        let stride = KV_HEADS * HEAD_DIM * size_of::<u16>();
        self.position_start * stride..self.position_end * stride
    }

    pub fn rotary_pairs(self) -> usize {
        self.positions().len() * (QUERY_HEADS + KV_HEADS) * (HEAD_DIM / 2)
    }
}
