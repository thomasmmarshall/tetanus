//! Fixed output bindings must retain their active-row provenance.

use std::ops::Range;

use super::{
    block::{H, KV, block_bindings::Binding},
    layer_layout::{LAYERS, LayerLayout, VOCAB},
    output_bindings,
    sequence::SequencePlan,
};

/// Verify both the output operator's ordinary binding contract and the exact
/// chunk views supplied by the retained layer layout.
pub fn validate_layout_bindings(
    layout: &LayerLayout,
    plan: SequencePlan,
    arena_buffer: usize,
    bindings: &[Binding],
) -> Result<(), String> {
    output_bindings::validate(plan, bindings)?;
    if plan.rope().cache_bytes() != 3 * KV * size_of::<u16>() {
        return Err("output layout requires three-position capacity".into());
    }
    let positions = plan.positions();
    let active = |full: Range<usize>, row_elements| {
        let row_bytes = row_elements * size_of::<f32>();
        full.start + positions.start * row_bytes..full.start + positions.end * row_bytes
    };
    let last = LAYERS - 1;
    let residual = layout
        .full_span(last, "residual")
        .ok_or("missing retained final-layer residual")?;
    for (name, layout_view, expected) in [
        (
            "logits",
            layout.logits(),
            active(layout.full_logits(), VOCAB),
        ),
        (
            "residual",
            layout
                .span(last, "residual")
                .ok_or("missing active final-layer residual")?,
            active(residual, H),
        ),
        (
            "final_norm",
            layout.final_norm(),
            active(layout.full_final_norm(), H),
        ),
    ] {
        if layout_view != expected {
            return Err(format!("{name}: layout chunk does not match sequence plan"));
        }
        let binding = bindings
            .iter()
            .find(|binding| binding.name == name)
            .ok_or_else(|| format!("{name}: missing output-layout binding"))?;
        if binding.buffer != arena_buffer
            || binding.capacity < layout.bytes()
            || binding.offset != expected.start
            || binding.extent != expected.len()
        {
            return Err(format!("{name}: not the planned active arena span"));
        }
    }

    for binding in bindings {
        if matches!(binding.name, "final_gain" | "output_weight") && binding.buffer == arena_buffer
        {
            return Err(format!(
                "{}: coefficients must live outside the activation arena",
                binding.name
            ));
        }
    }
    Ok(())
}
