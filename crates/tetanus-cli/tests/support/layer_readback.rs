//! Portable readback of completed three-position all-layer outputs.
use super::{
    block::H,
    layer_layout::{LayerLayout, VOCAB},
    sequence::PARTITIONS,
};
use std::ops::Range;

const POSITIONS: usize = 3;
const POISON: u8 = 0xff;

pub type Rows = Vec<(&'static str, Vec<f32>)>;

pub fn validate_partition(chunks: &[usize]) -> Result<(), String> {
    if PARTITIONS.contains(&chunks) {
        Ok(())
    } else {
        Err("expected one of [3], [1, 2], [2, 1], [1, 1, 1]".into())
    }
}

fn decode_rows(
    data: &[u8],
    name: &str,
    range: Range<usize>,
    width: usize,
    positions: Range<usize>,
) -> Result<Vec<f32>, String> {
    let bytes = data
        .get(range)
        .ok_or_else(|| format!("{name}: readback span is outside the arena"))?;
    let elements = positions.len() * width;
    let expected = elements * size_of::<f32>();
    if bytes.len() != expected {
        return Err(format!(
            "{name}: expected {expected} readback bytes, got {}",
            bytes.len()
        ));
    }
    // Reserve the returned payload once. Fallible iterator collection can
    // grow geometrically, retaining capacity beyond the full logits payload.
    let mut values = Vec::with_capacity(elements);
    for (index, &raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(raw);
        if !value.is_finite() {
            return Err(format!(
                "{name}: nonfinite at position {}, channel {}",
                positions.start + index / width,
                index % width
            ));
        }
        values.push(value);
    }
    Ok(values)
}

/// Read retained full spans after all ordered chunks have completed.
/// The layout may describe any one of those chunks. The caller establishes
/// completion and validates arena guards before exposing these bytes.
pub fn read_rows(layout: &LayerLayout, data: &[u8]) -> Result<Rows, String> {
    read_with_logits(layout, data, 0)
}

/// Read all retained residual and final norm rows but only position two's
/// logits. The first two logits slots must retain their byte poison.
#[allow(dead_code)] // The all-layer worker wires the last-logit mode separately.
pub fn read_last_rows(layout: &LayerLayout, data: &[u8]) -> Result<Rows, String> {
    read_with_logits(layout, data, POSITIONS - 1)
}

fn read_with_logits(
    layout: &LayerLayout,
    data: &[u8],
    first_logit_position: usize,
) -> Result<Rows, String> {
    if data.len() != layout.bytes() {
        return Err(format!(
            "expected {} arena bytes, got {}",
            layout.bytes(),
            data.len()
        ));
    }
    let logits = layout.full_logits();
    let row_bytes = VOCAB * size_of::<f32>();
    if logits.len() != POSITIONS * row_bytes || data.get(logits.clone()).is_none() {
        return Err("logits: expected an in-bounds three-row span".into());
    }
    let start = logits.start + first_logit_position * row_bytes;
    if data[logits.start..start].iter().any(|&byte| byte != POISON) {
        return Err("logits: overwritten inactive row".into());
    }

    let residual = |layer| {
        layout
            .full_span(layer, "residual")
            .ok_or_else(|| format!("missing retained residual at layer {layer}"))
    };
    [
        ("000.residual", residual(0)?, H, 0..POSITIONS),
        ("013.residual", residual(13)?, H, 0..POSITIONS),
        ("027.residual", residual(27)?, H, 0..POSITIONS),
        ("final_norm", layout.full_final_norm(), H, 0..POSITIONS),
        (
            "logits",
            start..logits.end,
            VOCAB,
            first_logit_position..POSITIONS,
        ),
    ]
    .into_iter()
    .map(|(name, range, width, positions)| {
        Ok((name, decode_rows(data, name, range, width, positions)?))
    })
    .collect()
}
