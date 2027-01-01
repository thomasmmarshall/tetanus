//! Portable preflight for the final norm and full-vocabulary output projection.

use super::{
    block::{H, block_bindings::Binding},
    sequence::SequencePlan,
};

pub const VOCABULARY: usize = 151_936;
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
    let hidden_bytes = H * size_of::<f32>();
    let vocab_bytes = VOCABULARY * size_of::<f32>();
    if input_row.len() != hidden_bytes || output_row.len() != vocab_bytes {
        return Err("output_weight: expected packed [151936, 2048] geometry".into());
    }

    let tokens = plan.positions().len();
    let hidden = tokens
        .checked_mul(hidden_bytes)
        .ok_or("hidden output extent overflow")?;
    let vocab = tokens
        .checked_mul(vocab_bytes)
        .ok_or("logits extent overflow")?;
    let entries = [
        (residual, hidden, false),
        (gain, hidden_bytes, false),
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
    Ok(())
}
