//! Portable contracts for appending KV and checking a causal attention chunk.

use std::ops::Range;
use tetanus_cli::{
    metal_attention::{AttentionPlan, AttentionShape},
    metal_rope::{HEAD_DIM, KV_HEADS, QUERY_HEADS, RopePlan},
};

use crate::block_cache::{TapError, check_value_cache};

const CACHE_ROW: usize = KV_HEADS * HEAD_DIM * size_of::<u16>();
const VALUE_ROW: usize = KV_HEADS * HEAD_DIM * size_of::<f32>();
const QUERY_ROW: usize = QUERY_HEADS * HEAD_DIM;

#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    rope: RopePlan,
    attention: AttentionPlan,
}

impl Chunk {
    /// The caller has already committed positions before start. Attention
    /// sees cache bytes through the end of this append, with its own causal mask.
    pub fn new(tokens: usize, start: usize, capacity: usize) -> Result<Self, &'static str> {
        let rope = RopePlan::new(tokens, start, capacity)?;
        let positions = rope.positions();
        let attention = AttentionPlan::new(AttentionShape {
            query_tokens: tokens as u32,
            query_start: positions.start as u32,
            kv_tokens: positions.end as u32,
            query_heads: QUERY_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
        })?;
        Ok(Self { rope, attention })
    }

    pub fn positions(self) -> Range<usize> {
        self.rope.positions()
    }

    pub fn rope(self) -> RopePlan {
        self.rope
    }

    pub fn attention(self) -> AttentionPlan {
        self.attention
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChunkError {
    Length {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    OutsideAppend {
        name: &'static str,
        byte: usize,
    },
    NonFinite {
        name: &'static str,
        position: usize,
        element: usize,
    },
    ValueRounding {
        position: usize,
        error: TapError,
    },
    CausalMismatch {
        position: usize,
        element: usize,
    },
    EmptyCausalPrefix,
}

fn length(name: &'static str, expected: usize, actual: usize) -> Result<(), ChunkError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ChunkError::Length {
            name,
            expected,
            actual,
        })
    }
}

/// K then V, each a full-capacity little-endian F16 cache snapshot. Only
/// the append interval can change. The projected F32 V contains just the
/// current chunk. K is checked for complete finite storage, with no claim
/// about unavailable nonzero-position pre-cache K.
pub fn check_append(
    chunk: Chunk,
    before: [&[u8]; 2],
    after: [&[u8]; 2],
    projected_v: &[u8],
) -> Result<(), ChunkError> {
    let positions = chunk.positions();
    let write = chunk.rope().cache_write_bytes();
    let capacity = chunk.rope().cache_bytes();
    length("v", chunk.rope().kv_input_bytes(), projected_v.len())?;

    for (index, name) in ["k_cache_f16", "v_cache_f16"].into_iter().enumerate() {
        let old = before[index];
        let new = after[index];
        length(name, capacity, old.len())?;
        length(name, capacity, new.len())?;
        for range in [0..write.start, write.end..capacity] {
            if let Some(byte) = old[range.clone()]
                .iter()
                .zip(&new[range.clone()])
                .position(|(a, b)| a != b)
            {
                return Err(ChunkError::OutsideAppend {
                    name,
                    byte: range.start + byte,
                });
            }
        }
        if let Some(index) = new[write.clone()]
            .as_chunks::<2>()
            .0
            .iter()
            .position(|&bits| u16::from_le_bytes(bits) & 0x7c00 == 0x7c00)
        {
            return Err(ChunkError::NonFinite {
                name,
                position: positions.start + index / (CACHE_ROW / 2),
                element: index % (CACHE_ROW / 2),
            });
        }
    }

    for (local, position) in positions.enumerate() {
        let v = &projected_v[local * VALUE_ROW..][..VALUE_ROW];
        let half = &after[1][position * CACHE_ROW..][..CACHE_ROW];
        check_value_cache(|name| match name {
            "v" => Some(v),
            "v_cache_f16" => Some(half),
            _ => None,
        })
        .map_err(|error| ChunkError::ValueRounding { position, error })?;
    }
    Ok(())
}

/// Compare rows before the first changed cache position bit for bit. The
/// control must include an earlier query and supply complete finite outputs.
pub fn check_causal_prefix(
    chunk: Chunk,
    original: &[f32],
    changed: &[f32],
    first_changed: usize,
) -> Result<(), ChunkError> {
    let positions = chunk.positions();
    let unaffected = positions
        .end
        .min(first_changed)
        .saturating_sub(positions.start);
    if unaffected == 0 {
        return Err(ChunkError::EmptyCausalPrefix);
    }
    let count = chunk.attention().query_bytes() / size_of::<f32>();
    for (name, output) in [
        ("original attention", original),
        ("perturbed attention", changed),
    ] {
        length(name, count, output.len())?;
        if let Some(index) = output.iter().position(|value| !value.is_finite()) {
            return Err(ChunkError::NonFinite {
                name,
                position: positions.start + index / QUERY_ROW,
                element: index % QUERY_ROW,
            });
        }
    }
    let end = unaffected * QUERY_ROW;
    if let Some(index) = original[..end]
        .iter()
        .zip(&changed[..end])
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err(ChunkError::CausalMismatch {
            position: positions.start + index / QUERY_ROW,
            element: index % QUERY_ROW,
        });
    }
    Ok(())
}
