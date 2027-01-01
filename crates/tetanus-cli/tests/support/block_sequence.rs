//! Checked named spans for one synthetic Qwen3 sequence chunk.

use std::{collections::BTreeMap, ops::Range};

use super::block::block_bindings::{self, Binding};
use super::block::{BlockFixture, D, H, KV, STEPS, Step};
use tetanus_cli::{
    metal_attention::{AttentionPlan, AttentionShape},
    metal_decode::PackedShape,
    metal_rope::RopePlan,
};

#[cfg(target_os = "macos")]
#[path = "block_sequence_metal.rs"]
pub mod metal;

pub const TOKENS: [u32; 3] = [0, 42, 42];
pub const PARTITIONS: [&[usize]; 4] = [&[3], &[1, 1, 1], &[1, 2], &[2, 1]];

#[derive(Clone, Copy, Debug)]
pub struct SequencePlan {
    rope: RopePlan,
    attention: AttentionPlan,
    capacity: usize,
}

impl SequencePlan {
    pub fn new(tokens: usize, start: usize, capacity: usize) -> Result<Self, &'static str> {
        let rope = RopePlan::new(tokens, start, capacity)?;
        // RopePlan bounds the absolute positions and token count by MAX_POSITIONS.
        let attention = AttentionPlan::new(AttentionShape {
            query_tokens: tokens as u32,
            kv_tokens: rope.positions().end as u32,
            query_start: start as u32,
            query_heads: (H / D) as u32,
            kv_heads: (KV / D) as u32,
            head_dim: D as u32,
        })?;
        Ok(Self {
            rope,
            attention,
            capacity,
        })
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

    fn multiplier(self, name: &str) -> usize {
        if cache(name) {
            self.capacity
        } else if constant(name) {
            1
        } else {
            self.positions().len()
        }
    }
}

fn cache(name: &str) -> bool {
    matches!(name, "k_cache_f16" | "v_cache_f16")
}

fn constant(name: &str) -> bool {
    STEPS.iter().any(|step| match *step {
        Step::Norm(_, gain, ..) => name == gain,
        Step::Project(_, weight, ..) => name == weight,
        _ => false,
    })
}

/// Validate the full-capacity caches, active chunk rows, and immutable weights
/// and gains before dispatch. Different names cannot share storage.
pub fn validate(plan: SequencePlan, bindings: &[Binding]) -> Result<(), String> {
    let mut singleton = Vec::with_capacity(bindings.len());
    let mut spans = Vec::with_capacity(bindings.len());
    let mut seen_key_tap = false;
    for binding in bindings {
        let name = binding.name;
        let multiplier = plan.multiplier(name);
        if !binding.extent.is_multiple_of(multiplier) {
            return Err(format!("{name}: extent does not cover whole token rows"));
        }
        // RoPE and attention require four-byte cache offsets even though the
        // stored elements are binary16.
        if cache(name) && !binding.offset.is_multiple_of(size_of::<f32>()) {
            return Err(format!("{name}: misaligned cache offset"));
        }
        let end = binding
            .offset
            .checked_add(binding.extent)
            .filter(|end| *end <= binding.capacity)
            .ok_or_else(|| format!("{name}: sequence span exceeds backing capacity"))?;
        spans.push((binding, end));
        if name == "k_rope" {
            if seen_key_tap {
                return Err("k_rope: duplicate binding".into());
            }
            seen_key_tap = true;
            if binding.packed.is_some() || binding.extent != plan.rope().kv_input_bytes() {
                return Err("k_rope: wrong compact F32 tap extent or kind".into());
            }
            if !binding.offset.is_multiple_of(size_of::<f32>()) {
                return Err("k_rope: misaligned F32 tap offset".into());
            }
        } else {
            singleton.push(Binding {
                extent: binding.extent / multiplier,
                ..*binding
            });
        }
    }
    // Reuse the fixed block's name, coefficient, capacity and scalar-layout
    // authority. Its one-token overlap check cannot replace the full check.
    block_bindings::validate(&singleton)?;
    spans.sort_unstable_by_key(|(binding, _)| (binding.buffer, binding.offset, binding.name));
    for [(left, end), (right, _)] in spans.array_windows() {
        if left.buffer == right.buffer && *end > right.offset {
            return Err(format!(
                "{} overlaps {} across sequence spans",
                left.name, right.name
            ));
        }
    }
    Ok(())
}

struct Tensor {
    span: Range<usize>,
    row_bytes: usize,
    packed: Option<PackedShape>,
}

pub struct SequenceFixture {
    bytes: Vec<u8>,
    tensors: BTreeMap<&'static str, Tensor>,
}

impl SequenceFixture {
    pub fn new() -> Self {
        Self::build(false)
    }

    pub fn with_key_tap() -> Self {
        Self::build(true)
    }

    fn build(trace_key: bool) -> Self {
        let singleton = BlockFixture::new();
        let full = SequencePlan::new(TOKENS.len(), 0, TOKENS.len()).unwrap();
        let mut bytes = Vec::new();
        let mut tensors = BTreeMap::new();
        let key_tap = trace_key.then_some(("k_rope", 0..KV * size_of::<f32>(), None));
        for (name, span, packed) in singleton.bindings().chain(key_tap) {
            let row_bytes = span.len();
            let start = (bytes.len() + 16).next_multiple_of(256);
            let end = start + row_bytes * full.multiplier(name);
            bytes.resize(start, 0xa5);
            bytes.resize(end, 0xff);
            if constant(name) {
                bytes[start..end].copy_from_slice(&singleton.bytes()[span]);
            } else if name == "input" {
                for (row, token) in bytes[start..end].chunks_exact_mut(row_bytes).zip(TOKENS) {
                    for (col, value) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *value = (((col + token as usize) % 31) as f32 / 16.0 - 15.0 / 16.0)
                            .to_le_bytes();
                    }
                }
            }
            tensors.insert(
                name,
                Tensor {
                    span: start..end,
                    row_bytes,
                    packed,
                },
            );
        }
        bytes.extend([0xa5; 16]);
        Self { bytes, tensors }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn bindings(&self, plan: SequencePlan) -> impl Iterator<Item = Binding> {
        assert_eq!(
            plan.capacity,
            TOKENS.len(),
            "fixture uses a fixed cache capacity"
        );
        self.tensors.iter().map(move |(&name, tensor)| {
            let offset = if cache(name) || constant(name) {
                tensor.span.start
            } else {
                tensor.span.start + plan.positions().start * tensor.row_bytes
            };
            Binding {
                name,
                buffer: 0,
                offset,
                extent: plan.multiplier(name) * tensor.row_bytes,
                capacity: self.bytes.len(),
                packed: tensor.packed,
            }
        })
    }

    /// Check complete device writes and preserve sentinel gaps and read-only bytes.
    pub fn check_readback(&self, data: &[u8]) -> Result<(), String> {
        if data.len() != self.bytes.len() {
            return Err("wrong sequence arena length".into());
        }
        let mut outputs: Vec<_> = self
            .tensors
            .iter()
            .filter(|(name, _)| **name != "input" && !constant(name))
            .collect();
        outputs.sort_unstable_by_key(|(_, tensor)| tensor.span.start);
        let mut cursor = 0;
        for (&name, tensor) in outputs {
            if data[cursor..tensor.span.start] != self.bytes[cursor..tensor.span.start] {
                return Err(format!("read-only bytes modified before {name}"));
            }
            let values = &data[tensor.span.clone()];
            let finite = if cache(name) {
                values
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|&v| u16::from_le_bytes(v) & 0x7c00 != 0x7c00)
            } else {
                values
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&v| f32::from_le_bytes(v).is_finite())
            };
            if !finite {
                return Err(format!("{name}: unwritten or nonfinite output"));
            }
            cursor = tensor.span.end;
        }
        if data[cursor..] != self.bytes[cursor..] {
            return Err("trailing sequence guard modified".into());
        }
        Ok(())
    }
}

impl Default for SequenceFixture {
    fn default() -> Self {
        Self::new()
    }
}
