//! Test-only whole-block binding preflight for the position-zero fixture.

use std::collections::BTreeMap;

use super::{FF, H, KV, STEPS, Step::*};
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

/// Offsets, extents and capacities are bytes. Buffer identities are local to a
/// request and must match for every view of the same backing allocation.
#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub name: &'static str,
    pub buffer: usize,
    pub offset: usize,
    pub extent: usize,
    pub capacity: usize,
    pub packed: Option<PackedShape>,
}

#[derive(Clone, Copy)]
enum Layout {
    Float(usize, usize),
    Packed(usize, usize),
}

fn layouts() -> BTreeMap<&'static str, Layout> {
    let f32 = |count| Layout::Float(count, size_of::<f32>());
    let f16 = |count| Layout::Float(count, size_of::<u16>());
    let mut layouts = BTreeMap::from([("input", f32(H))]);
    for step in STEPS {
        match step {
            Norm(_, gain, output, rows, width) => {
                layouts.insert(gain, f32(width));
                layouts.insert(output, f32(rows * width));
            }
            Project(_, weights, output, rows, columns) => {
                layouts.insert(weights, Layout::Packed(rows, columns));
                layouts.insert(output, f32(rows));
            }
            Rope => {
                layouts.insert("q_rope", f32(H));
                layouts.insert("k_cache_f16", f16(KV));
                layouts.insert("v_cache_f16", f16(KV));
            }
            Attention => {
                layouts.insert("attention", f32(H));
            }
            Add(_, _, output) => {
                layouts.insert(output, f32(H));
            }
            SwiGlu => {
                layouts.insert("post_swiglu", f32(FF));
            }
        }
    }
    layouts
}

fn matches_packed_shape(shape: PackedShape, rows: usize, columns: usize) -> bool {
    [PackedFormat::Q4K, PackedFormat::Q6K]
        .into_iter()
        .any(|format| {
            let payload = columns / 256 * format.block_bytes();
            // All block projections have multiple rows. The occupied span
            // includes each preceding stride and the last row's payload.
            shape
                .weight_span()
                .checked_sub(payload)
                .and_then(|prefix| prefix.checked_div(rows - 1))
                .and_then(|stride| PackedShape::new(format, rows, columns, stride).ok())
                == Some(shape)
        })
}

fn require_layout(binding: &Binding, layout: Layout) -> Result<(), String> {
    let name = binding.name;
    match (layout, binding.packed) {
        (Layout::Float(count, size), None) => {
            if binding.extent != count * size {
                return Err(format!("{name}: wrong byte extent"));
            }
            // Both RoPE and attention require four-byte offsets even for half caches.
            if !binding.offset.is_multiple_of(size_of::<f32>()) {
                return Err(format!("{name}: misaligned byte offset"));
            }
        }
        (Layout::Packed(rows, columns), Some(shape)) => {
            if !matches_packed_shape(shape, rows, columns) {
                return Err(format!("{name}: wrong packed shape"));
            }
            if binding.extent != shape.weight_span() {
                return Err(format!("{name}: wrong packed byte extent"));
            }
        }
        _ => return Err(format!("{name}: wrong binding kind")),
    }
    Ok(())
}

/// Validate the closed position-zero block layout before any stage is recorded.
/// Scratch reuse is outside this fixture: every named span must be disjoint
/// from all other named spans in the same allocation, even across stages.
pub fn validate(bindings: &[Binding]) -> Result<(), String> {
    let mut expected = layouts();
    let mut spans = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let name = binding.name;
        let layout = expected
            .remove(name)
            .ok_or_else(|| format!("{name}: unexpected or duplicate binding"))?;
        require_layout(binding, layout)?;
        let end = binding
            .offset
            .checked_add(binding.extent)
            .filter(|&end| end <= binding.capacity)
            .ok_or_else(|| format!("{name}: span exceeds backing capacity"))?;
        spans.push((binding, end));
    }
    if let Some(name) = expected.keys().next() {
        return Err(format!("{name}: missing binding"));
    }

    spans.sort_unstable_by_key(|(binding, _)| (binding.buffer, binding.offset, binding.name));
    for [(left, end), (right, _)] in spans.array_windows() {
        if left.buffer == right.buffer {
            if left.capacity != right.capacity {
                return Err(format!(
                    "{} and {}: inconsistent capacity for the same buffer",
                    left.name, right.name
                ));
            }
            if *end > right.offset {
                return Err(format!("{} overlaps {}", left.name, right.name));
            }
        }
    }
    Ok(())
}
