//! Validate assembled layer bindings against the retained activation layout.
use super::{
    block::{H, KV, block_bindings::Binding},
    layer_layout::{LAYERS, LayerLayout},
    layer_schema,
    sequence::{self, SequencePlan},
};

/// Check the numbered layer and active chunk before encoding any commands.
/// Buffer identities must be assigned consistently by the caller.
pub fn validate_layer_bindings(
    layout: &LayerLayout,
    plan: SequencePlan,
    layer: usize,
    arena_buffer: usize,
    bindings: &[Binding],
) -> Result<(), String> {
    if layer >= LAYERS {
        return Err(format!("layer {layer}: outside the fixed layout"));
    }
    if plan.rope().cache_bytes() != 3 * KV * size_of::<u16>() {
        return Err("layer layout requires three-position capacity".into());
    }
    let positions = plan.positions();
    let base = layout.full_final_norm().start;
    let row_bytes = H * size_of::<f32>();
    let expected = base + positions.start * row_bytes..base + positions.end * row_bytes;
    if layout.final_norm() != expected {
        return Err("layer layout chunk does not match sequence plan".into());
    }

    sequence::validate(plan, bindings)?;
    let trace_key = layout.span(layer, "k_rope").is_some();
    if trace_key != bindings.iter().any(|binding| binding.name == "k_rope") {
        return Err(format!(
            "layer {layer} k_rope: tap presence differs from layout"
        ));
    }

    let activations = layer_schema::spans(plan, trace_key);
    for binding in bindings {
        let name = binding.name;
        if let Some(&extent) = activations.get(name) {
            let span = layout
                .span(layer, name)
                .ok_or_else(|| format!("layer {layer} {name}: missing from layout"))?;
            if binding.buffer != arena_buffer
                || binding.capacity < layout.bytes()
                || binding.offset != span.start
                || binding.extent != span.len()
                || binding.extent != extent
            {
                return Err(format!("layer {layer} {name}: not the planned arena span"));
            }
        } else if binding.buffer == arena_buffer {
            return Err(format!(
                "layer {layer} {name}: coefficient must live outside the activation arena"
            ));
        }
    }
    Ok(())
}
