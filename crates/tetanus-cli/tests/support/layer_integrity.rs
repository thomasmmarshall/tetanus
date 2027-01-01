//! Portable validation of completed arena writes and retained prefixes.

use std::ops::Range;

use super::{
    block::KV,
    block_cache::check_value_cache,
    layer_layout::{LAYERS, LayerLayout, VOCAB},
    layer_schema,
    sequence::SequencePlan,
};

const CAPACITY: usize = 3;
const CACHE_ROW: usize = KV * size_of::<u16>();
const TAP_ROW: usize = KV * size_of::<f32>();
const GUARD: u8 = 0xa5;
const POISON: u8 = 0xff;
const CACHES: [&str; 2] = ["k_cache_f16", "v_cache_f16"];
const TRACES: [&str; 6] = ["q_norm", "k_norm", "q_rope", "k_rope", "v", "attention"];
const RESIDUAL_LAYERS: [usize; 3] = [0, 13, 27];

/// Examine the executed rows and inactive future slots after a successful
/// chunk. Check committed cache rows through the end of this chunk. Prior
/// retained rows are compared against their previous snapshot separately.
pub fn check_chunk(layout: &LayerLayout, plan: SequencePlan, data: &[u8]) -> Result<(), String> {
    check_chunk_with_logits(layout, plan, data, false)
}

/// Only the final absolute position may contain logits. Earlier positions
/// remain poisoned even after their other retained outputs become active.
#[allow(dead_code)] // The last-row executor is wired separately.
pub fn check_last_chunk(
    layout: &LayerLayout,
    plan: SequencePlan,
    data: &[u8],
) -> Result<(), String> {
    check_chunk_with_logits(layout, plan, data, true)
}

fn check_chunk_with_logits(
    layout: &LayerLayout,
    plan: SequencePlan,
    data: &[u8],
    last_only: bool,
) -> Result<(), String> {
    require_arena(layout, data)?;
    let positions = plan.positions();
    if plan.rope().cache_bytes() != CAPACITY * CACHE_ROW {
        return Err("integrity checks require three-position capacity".into());
    }
    let full_logits = layout.full_logits();
    let logit_row = VOCAB * size_of::<f32>();
    if layout.logits()
        != (full_logits.start + positions.start * logit_row
            ..full_logits.start + positions.end * logit_row)
    {
        return Err("integrity layout chunk does not match sequence plan".into());
    }
    for guard in layout.guards() {
        require_fill(data, guard.clone(), GUARD, "arena guard")?;
    }

    let sizes = layer_schema::spans(plan, true);
    for layer in 0..LAYERS {
        for (&name, &extent) in &sizes {
            let range = layout
                .span(layer, name)
                .ok_or_else(|| format!("layer {layer} missing {name}"))?;
            if range.len() != extent {
                return Err(format!("layer {layer} {name}: wrong active span length"));
            }
            let context = || format!("layer {layer} {name}");
            if CACHES.contains(&name) {
                let prefix_end = range.start + positions.end * CACHE_ROW;
                let active = view(data, range.start..prefix_end)?;
                if active
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|&half| u16::from_le_bytes(half) & 0x7c00 == 0x7c00)
                {
                    return Err(format!("{}: unwritten or nonfinite cache", context()));
                }
                require_fill(data, prefix_end..range.end, POISON, &context())?;
            } else {
                check_float_tail(data, range, &positions, &context)?;
            }
        }
    }
    check_float_tail(data, layout.final_norm(), &positions, &|| {
        "final_norm".into()
    })?;
    if last_only {
        let last = CAPACITY - 1..CAPACITY;
        let last_start = full_logits.start + last.start * logit_row;
        require_fill(data, full_logits.start..last_start, POISON, "logits prefix")?;
        let last_row = last_start..full_logits.end;
        if positions.end == CAPACITY {
            check_float_tail(data, last_row, &last, &|| "last logits".into())?;
        } else {
            require_fill(data, last_row, POISON, "last logits")?;
        }
    } else {
        check_float_tail(data, layout.logits(), &positions, &|| "logits".into())?;
    }
    check_layer_zero_rounding(layout, positions, data)
}

fn check_float_tail(
    data: &[u8],
    active: Range<usize>,
    positions: &Range<usize>,
    context: &impl Fn() -> String,
) -> Result<(), String> {
    let row_bytes = active.len() / positions.len();
    let tail = active.end..active.end + (CAPACITY - positions.end) * row_bytes;
    if view(data, active)?
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&value| !f32::from_le_bytes(value).is_finite())
    {
        return Err(format!("{}: unwritten or nonfinite active row", context()));
    }
    if tail.start != tail.end {
        require_fill(data, tail, POISON, &context())?;
    }
    Ok(())
}

fn check_layer_zero_rounding(
    layout: &LayerLayout,
    positions: Range<usize>,
    data: &[u8],
) -> Result<(), String> {
    for (source, cache) in [("k_rope", "k_cache_f16"), ("v", "v_cache_f16")] {
        let raw = view(
            data,
            layout
                .span(0, source)
                .ok_or_else(|| format!("missing layer zero {source}"))?,
        )?;
        let stored = view(
            data,
            layout
                .span(0, cache)
                .ok_or_else(|| format!("missing layer zero {cache}"))?,
        )?;
        for (row, position) in positions.clone().enumerate() {
            let input_row = &raw[row * TAP_ROW..][..TAP_ROW];
            let stored_row = &stored[position * CACHE_ROW..][..CACHE_ROW];
            // Both checks require exact bits. Use the signed-zero-preserving
            // comparator on the actual F32 tap, never a k_norm substitute.
            check_value_cache(|name| match name {
                "v" => Some(input_row),
                "v_cache_f16" => Some(stored_row),
                _ => None,
            })
            .map_err(|err| format!("layer 0 position {position}: {source} -> {cache}: {err:?}"))?;
        }
    }
    Ok(())
}

fn require_arena(layout: &LayerLayout, data: &[u8]) -> Result<(), String> {
    if data.len() != layout.bytes() {
        return Err("wrong completed arena length".into());
    }
    Ok(())
}

fn view(data: &[u8], range: Range<usize>) -> Result<&[u8], String> {
    data.get(range)
        .ok_or_else(|| "integrity span exceeds arena".into())
}

fn require_fill(data: &[u8], range: Range<usize>, fill: u8, context: &str) -> Result<(), String> {
    if view(data, range)?.iter().any(|&byte| byte != fill) {
        return Err(format!("{context}: overwritten guard or inactive tail"));
    }
    Ok(())
}

fn prefix_ranges(
    layout: &LayerLayout,
    end: usize,
) -> impl Iterator<Item = Result<(usize, &'static str, Range<usize>), String>> + '_ {
    (0..LAYERS)
        .flat_map(move |layer| {
            CACHES
                .into_iter()
                .map(move |name| (layer, name, layout.full_span(layer, name)))
        })
        .chain(
            TRACES
                .into_iter()
                .map(|name| (0, name, layout.full_span(0, name))),
        )
        .chain(
            RESIDUAL_LAYERS
                .into_iter()
                .map(|layer| (layer, "residual", layout.full_span(layer, "residual"))),
        )
        .chain([
            (LAYERS, "final_norm", Some(layout.full_final_norm())),
            (LAYERS, "logits", Some(layout.full_logits())),
        ])
        .map(move |(layer, name, full)| {
            let full = full.ok_or_else(|| format!("missing retained layer {layer} {name}"))?;
            Ok((
                layer,
                name,
                full.start..full.start + full.len() / CAPACITY * end,
            ))
        })
}

/// Copy one compact retained prefix through the exclusive token end.
/// Drop this snapshot before allocating the next one or output storage.
pub fn snapshot(layout: &LayerLayout, end: usize, data: &[u8]) -> Result<Vec<u8>, String> {
    require_arena(layout, data)?;
    if end > CAPACITY {
        return Err("retained prefix exceeds arena token capacity".into());
    }
    let size = prefix_ranges(layout, end)
        .try_fold(0, |size, item| item.map(|(_, _, range)| size + range.len()))?;
    let mut saved = Vec::with_capacity(size);
    for item in prefix_ranges(layout, end) {
        let (_, _, range) = item?;
        saved.extend_from_slice(view(data, range)?);
    }
    Ok(saved)
}

/// Validate the saved prefix directly against the new arena without
/// allocating another snapshot. The bytes are compared bit for bit.
pub fn verify_prefix(
    layout: &LayerLayout,
    end: usize,
    data: &[u8],
    mut saved: &[u8],
) -> Result<(), String> {
    require_arena(layout, data)?;
    if end > CAPACITY {
        return Err("retained prefix exceeds arena token capacity".into());
    }
    for item in prefix_ranges(layout, end) {
        let (layer, name, range) = item?;
        let (prior, remaining) = saved
            .split_at_checked(range.len())
            .ok_or("short retained prefix snapshot")?;
        if prior != view(data, range)? {
            return Err(format!("retained prefix changed: layer {layer} {name}"));
        }
        saved = remaining;
    }
    if !saved.is_empty() {
        return Err("long retained prefix snapshot".into());
    }
    Ok(())
}
