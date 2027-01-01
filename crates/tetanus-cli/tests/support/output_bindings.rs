//! Portable preflight for the final norm and full-vocabulary output projection.

use super::{
    block::{H, KV, block_bindings::Binding},
    sequence::SequencePlan,
};

pub const VOCABULARY: usize = 151_936;
const HIDDEN_BYTES: usize = H * size_of::<f32>();
const VOCAB_BYTES: usize = VOCABULARY * size_of::<f32>();
const POSITIONS: usize = 3;

#[derive(Debug, PartialEq, Eq)]
pub struct LastProjection {
    pub norm_offset: usize,
    pub logits_offset: usize,
}
const NAMES: [&str; 5] = [
    "residual",
    "final_gain",
    "output_weight",
    "final_norm",
    "logits",
];

/// Validate the active token views. The caller provides the correct layer 27
/// residual and chunk offsets, and ensures distinct buffer identities do not
/// alias backing storage.
pub fn validate(plan: SequencePlan, bindings: &[Binding]) -> Result<(), String> {
    validate_views(plan, bindings).map(|_| ())
}

/// Validate even skipped chunks, then select the active views' row at
/// absolute position two, if this chunk contains it.
pub fn validate_last(
    plan: SequencePlan,
    bindings: &[Binding],
) -> Result<Option<LastProjection>, String> {
    let (norm, logits) = validate_views(plan, bindings)?;
    if plan.rope().cache_bytes() != POSITIONS * KV * size_of::<u16>() {
        return Err("last output requires three-position capacity".into());
    }

    let positions = plan.positions();
    let last = POSITIONS - 1;
    Ok(positions.contains(&last).then(|| {
        // Full-span validation proved both active views contain this row and
        // that the base plus the entire view fits their backing capacities.
        let row = last - positions.start;
        LastProjection {
            norm_offset: norm.offset + row * HIDDEN_BYTES,
            logits_offset: logits.offset + row * VOCAB_BYTES,
        }
    }))
}

fn validate_views(
    plan: SequencePlan,
    bindings: &[Binding],
) -> Result<(&Binding, &Binding), String> {
    let mut named = [None; NAMES.len()];
    for binding in bindings {
        let name = binding.name;
        let slot = NAMES
            .iter()
            .position(|&expected| expected == name)
            .ok_or_else(|| format!("{name}: unexpected output binding"))?;
        if named[slot].replace(binding).is_some() {
            return Err(format!("{name}: duplicate output binding"));
        }
    }
    let [
        Some(residual),
        Some(gain),
        Some(weight),
        Some(norm),
        Some(logits),
    ] = named
    else {
        let missing = named.iter().position(Option::is_none).unwrap();
        return Err(format!("{}: missing output binding", NAMES[missing]));
    };

    let shape = weight
        .packed
        .ok_or("output_weight: expected packed binding")?;
    let [weight_range, input_row, output_row] = shape
        .binding_ranges([0; 3], [usize::MAX; 3])
        .map_err(|error| format!("output_weight: {error}"))?;
    if input_row.len() != HIDDEN_BYTES || output_row.len() != VOCAB_BYTES {
        return Err("output_weight: expected packed [151936, 2048] geometry".into());
    }

    let tokens = plan.positions().len();
    let hidden = tokens
        .checked_mul(HIDDEN_BYTES)
        .ok_or("hidden output extent overflow")?;
    let vocab = tokens
        .checked_mul(VOCAB_BYTES)
        .ok_or("logits extent overflow")?;
    let entries = [
        (residual, hidden, false),
        (gain, HIDDEN_BYTES, false),
        (weight, weight_range.len(), true),
        (norm, hidden, false),
        (logits, vocab, false),
    ];
    let mut ends = [0; NAMES.len()];
    for (i, (binding, bytes, packed)) in entries.into_iter().enumerate() {
        let name = binding.name;
        if binding.packed.is_some() != packed {
            return Err(format!("{name}: wrong output binding kind"));
        }
        if binding.extent != bytes {
            return Err(format!("{name}: wrong output byte extent"));
        }
        // PackedDecode reads weight bytes individually, so only F32 requires
        // alignment here.
        if !packed && !binding.offset.is_multiple_of(align_of::<f32>()) {
            return Err(format!("{name}: misaligned F32 output binding"));
        }
        ends[i] = binding
            .offset
            .checked_add(bytes)
            .filter(|&end| end <= binding.capacity)
            .ok_or_else(|| format!("{name}: output span exceeds backing capacity"))?;
    }
    for (i, (left, ..)) in entries.iter().enumerate() {
        for (j, (right, ..)) in entries[..i].iter().enumerate() {
            if left.buffer != right.buffer {
                continue;
            }
            if left.capacity != right.capacity {
                return Err(format!(
                    "{} and {}: inconsistent backing capacity",
                    left.name, right.name
                ));
            }
            if left.offset < ends[j] && right.offset < ends[i] {
                return Err(format!(
                    "{} overlaps {} across output spans",
                    left.name, right.name
                ));
            }
        }
    }
    Ok((norm, logits))
}
