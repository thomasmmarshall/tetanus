//! Portable readback of completed three-position all-layer outputs.
use super::{
    block::H,
    layer_layout::{LayerLayout, VOCAB},
    sequence::PARTITIONS,
};
use std::ops::Range;

const POSITIONS: usize = 3;

pub type Rows = Vec<(&'static str, Vec<f32>)>;

pub fn validate_partition(chunks: &[usize]) -> Result<(), String> {
    if PARTITIONS.contains(&chunks) {
        Ok(())
    } else {
        Err("expected one of [3], [1, 2], [2, 1], [1, 1, 1]".into())
    }
}

fn decode_row(
    data: &[u8],
    name: &str,
    range: Range<usize>,
    width: usize,
) -> Result<Vec<f32>, String> {
    let bytes = data
        .get(range)
        .ok_or_else(|| format!("{name}: readback span is outside the arena"))?;
    let expected = POSITIONS * width * size_of::<f32>();
    if bytes.len() != expected {
        return Err(format!(
            "{name}: expected {expected} readback bytes, got {}",
            bytes.len()
        ));
    }
    // Reserve the returned payload once. Fallible iterator collection can
    // grow geometrically, retaining capacity beyond the full logits payload.
    let mut values = Vec::with_capacity(POSITIONS * width);
    for (index, &raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let value = f32::from_le_bytes(raw);
        if !value.is_finite() {
            return Err(format!(
                "{name}: nonfinite at position {}, channel {}",
                index / width,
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
    if data.len() != layout.bytes() {
        return Err(format!(
            "expected {} arena bytes, got {}",
            layout.bytes(),
            data.len()
        ));
    }
    let residual = |layer| {
        layout
            .full_span(layer, "residual")
            .ok_or_else(|| format!("missing retained residual at layer {layer}"))
    };
    [
        ("000.residual", residual(0)?, H),
        ("013.residual", residual(13)?, H),
        ("027.residual", residual(27)?, H),
        ("final_norm", layout.full_final_norm(), H),
        ("logits", layout.full_logits(), VOCAB),
    ]
    .into_iter()
    .map(|(name, range, width)| Ok((name, decode_row(data, name, range, width)?)))
    .collect()
}
