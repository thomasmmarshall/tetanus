//! One ordered chunk. Retained taps, final outputs and caches survive across chunks.
use super::{
    block::{H, KV},
    layer_audit::{Span, audit},
    layer_schema,
    sequence::SequencePlan,
};
use std::{collections::BTreeMap, ops::Range};

pub const LAYERS: usize = 28;
pub const VOCAB: usize = 151_936;
const RETIRE: usize = LAYERS + 2;
const GUARD: usize = 16;

fn retained(layer: usize, name: &str) -> bool {
    matches!(
        (layer, name),
        (_, "k_cache_f16" | "v_cache_f16")
            | (
                0,
                "q_norm" | "k_norm" | "q_rope" | "k_rope" | "v" | "attention"
            )
            | (0 | 13 | 27, "residual")
    )
}

#[derive(Default)]
struct Arena {
    cursor: usize,
    occupied: Vec<Range<usize>>,
}

impl Arena {
    fn take(&mut self, bytes: usize) -> Result<Range<usize>, String> {
        let start = self
            .cursor
            .checked_add(GUARD)
            .and_then(|n| n.checked_next_multiple_of(256))
            .ok_or("alignment overflow")?;
        self.cursor = start.checked_add(bytes).ok_or("span overflow")?;
        let span = start..self.cursor;
        self.occupied.push(span.clone());
        Ok(span)
    }
}

pub struct LayerLayout {
    positions: Range<usize>,
    layers: Vec<BTreeMap<&'static str, Range<usize>>>,
    final_norm: Range<usize>,
    logits: Range<usize>,
    guards: Vec<Range<usize>>,
    bytes: usize,
}

impl LayerLayout {
    /// The caller supplies immutable gains and matrices outside this arena.
    /// Use one tracked serial encoder. Retire the entire chunk before host
    /// access or reuse. Preserve all full cache spans across chunks.
    pub fn new(plan: SequencePlan, trace_key: bool) -> Result<Self, String> {
        if plan.rope().cache_bytes() != 3 * KV * 2 {
            return Err("expected exactly three cache positions".into());
        }
        let full = SequencePlan::new(3, 0, 3)?;
        let sizes = layer_schema::spans(full, trace_key);
        let mut arena = Arena::default();
        let mut layers = vec![BTreeMap::new(); LAYERS];
        let mut live = Vec::new();
        let mut record = |layer, name, span: &Range<usize>, first, through| {
            live.push(Span {
                layer,
                name,
                offset: span.start,
                bytes: span.len(),
                first,
                through,
            });
        };
        // Place full-capacity caches first, independent of chunk size and tracing.
        for (i, names) in layers.iter_mut().enumerate() {
            for name in ["k_cache_f16", "v_cache_f16"] {
                let range = arena.take(sizes[name])?;
                record(i, name, &range, 0, RETIRE);
                names.insert(name, range);
            }
        }
        let row_bytes = full.positions().len() * H * size_of::<f32>();
        let mut input = arena.take(row_bytes)?;
        record(0, "input", &input, 0, 0);
        let ping = [arena.take(row_bytes)?, arena.take(row_bytes)?];
        let mut scratch = BTreeMap::<&str, Range<usize>>::new();
        for (i, names) in layers.iter_mut().enumerate() {
            // The incoming edge is the preceding residual's last use. Record
            // a single lifetime for that value, not two overlapping owners.
            names.insert("input", input);
            for (&name, &bytes) in &sizes {
                if names.contains_key(name) || name == "residual" {
                    continue;
                }
                let keep = retained(i, name);
                let range = if keep {
                    arena.take(bytes)?
                } else if let Some(range) = scratch.get(name) {
                    range.clone()
                } else {
                    let range = arena.take(bytes)?;
                    scratch.insert(name, range.clone());
                    range
                };
                record(i, name, &range, i, if keep { RETIRE } else { i });
                names.insert(name, range);
            }
            let keep = retained(i, "residual");
            input = if keep {
                arena.take(row_bytes)?
            } else {
                ping[i % 2].clone()
            };
            record(i, "residual", &input, i, if keep { RETIRE } else { i + 1 });
            names.insert("residual", input.clone());
        }
        let final_norm = arena.take(row_bytes)?;
        record(LAYERS, "final_norm", &final_norm, LAYERS, RETIRE);
        let logits = arena.take(full.positions().len() * VOCAB * size_of::<f32>())?;
        record(LAYERS, "logits", &logits, LAYERS + 1, RETIRE);
        let bytes = arena.cursor.checked_add(GUARD).ok_or("guard overflow")?;
        audit(&live, bytes)?;
        let mut guards = Vec::new();
        let mut cursor = 0;
        for span in arena.occupied {
            guards.push(cursor..span.start);
            cursor = span.end;
        }
        guards.push(cursor..bytes);
        Ok(Self {
            positions: plan.positions(),
            layers,
            final_norm,
            logits,
            guards,
            bytes,
        })
    }

    fn active(&self, range: Range<usize>) -> Range<usize> {
        let stride = range.len() / 3;
        range.start + stride * self.positions.start..range.start + stride * self.positions.end
    }

    /// Supply these byte offsets and lengths to NamedBinding. KV addressing
    /// is absolute inside the shader, so bind both caches at position zero.
    pub fn span(&self, layer: usize, name: &str) -> Option<Range<usize>> {
        let range = self.layers.get(layer)?.get(name)?.clone();
        Some(if matches!(name, "k_cache_f16" | "v_cache_f16") {
            range
        } else {
            self.active(range)
        })
    }
    /// Only retained values are valid for readback after all three tokens.
    pub fn full_span(&self, layer: usize, name: &str) -> Option<Range<usize>> {
        if !retained(layer, name) {
            return None;
        }
        self.layers.get(layer)?.get(name).cloned()
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn final_norm(&self) -> Range<usize> {
        self.active(self.full_final_norm())
    }
    pub fn logits(&self) -> Range<usize> {
        self.active(self.full_logits())
    }
    pub fn full_final_norm(&self) -> Range<usize> {
        self.final_norm.clone()
    }
    pub fn full_logits(&self) -> Range<usize> {
        self.logits.clone()
    }
    pub fn guards(&self) -> &[Range<usize>] {
        &self.guards
    }
}
