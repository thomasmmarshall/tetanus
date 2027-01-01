#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_layout.rs"]
pub mod layer_layout;
#[path = "support/layer_provenance.rs"]
pub mod layer_provenance;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::{STEPS, Step, block_bindings::Binding};
use layer_layout::{LAYERS, LayerLayout};
use layer_provenance::validate_layer_bindings;
use sequence::{PARTITIONS, SequencePlan};
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

const ARENA: usize = 0;

fn bindings(layout: &LayerLayout, plan: SequencePlan, layer: usize) -> Vec<Binding> {
    let mut group = layer_schema::spans(plan, layout.span(layer, "k_rope").is_some())
        .into_iter()
        .map(|(name, extent)| Binding {
            name,
            buffer: ARENA,
            offset: layout.span(layer, name).unwrap().start,
            extent,
            capacity: layout.bytes(),
            packed: None,
        })
        .collect::<Vec<_>>();
    for (i, step) in STEPS.into_iter().enumerate() {
        let (name, extent, packed) = match step {
            Step::Norm(_, gain, _, _, width) => (gain, width * size_of::<f32>(), None),
            Step::Project(_, weight, _, rows, columns) => {
                let format = if i.is_multiple_of(2) {
                    PackedFormat::Q4K
                } else {
                    PackedFormat::Q6K
                };
                let stride = columns / 256 * format.block_bytes();
                let shape = PackedShape::new(format, rows, columns, stride).unwrap();
                (weight, shape.weight_span(), Some(shape))
            }
            _ => continue,
        };
        group.push(Binding {
            name,
            buffer: i + 1,
            offset: 0,
            extent,
            capacity: extent,
            packed,
        });
    }
    group
}

fn role<'a>(group: &'a mut [Binding], name: &str) -> &'a mut Binding {
    group
        .iter_mut()
        .find(|binding| binding.name == name)
        .unwrap()
}

#[test]
fn each_layer_accepts_its_named_views_for_every_partition() {
    for trace_key in [false, true] {
        for partition in PARTITIONS {
            let mut start = 0;
            for &tokens in partition {
                let plan = SequencePlan::new(tokens, start, 3).unwrap();
                let layout = LayerLayout::new(plan, trace_key).unwrap();
                for layer in 0..LAYERS {
                    validate_layer_bindings(
                        &layout,
                        plan,
                        layer,
                        ARENA,
                        &bindings(&layout, plan, layer),
                    )
                    .unwrap();
                }
                start += tokens;
            }
        }
    }
}

#[test]
fn rejects_swapped_equal_size_key_caches() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    for (layer, other) in [(0, 1), (1, 0)] {
        let mut group = bindings(&layout, plan, layer);
        role(&mut group, "k_cache_f16").offset = layout.span(other, "k_cache_f16").unwrap().start;
        sequence::validate(plan, &group).unwrap();
        assert_eq!(
            validate_layer_bindings(&layout, plan, layer, ARENA, &group).unwrap_err(),
            format!("layer {layer} k_cache_f16: not the planned arena span")
        );
    }
}

#[test]
fn rejects_stale_retained_residual_as_input() {
    let plan = SequencePlan::new(2, 1, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    let mut group = bindings(&layout, plan, 2);
    role(&mut group, "input").offset = layout.span(0, "residual").unwrap().start;
    sequence::validate(plan, &group).unwrap();
    assert_eq!(
        validate_layer_bindings(&layout, plan, 2, ARENA, &group).unwrap_err(),
        "layer 2 input: not the planned arena span"
    );
}

#[test]
fn rejects_layout_for_an_equal_length_chunk_at_another_position() {
    let previous = SequencePlan::new(2, 0, 3).unwrap();
    let current = SequencePlan::new(2, 1, 3).unwrap();
    let layout = LayerLayout::new(previous, true).unwrap();
    let group = bindings(&layout, previous, 0);
    sequence::validate(current, &group).unwrap();
    assert_eq!(
        validate_layer_bindings(&layout, current, 0, ARENA, &group).unwrap_err(),
        "layer layout chunk does not match sequence plan"
    );
}

#[test]
fn rejects_immutable_binding_inside_disjoint_arena_span() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let layout = LayerLayout::new(plan, false).unwrap();
    let mut group = bindings(&layout, plan, 0);
    let coefficient = group
        .iter_mut()
        .find(|binding| binding.buffer != ARENA)
        .unwrap();
    coefficient.buffer = ARENA;
    coefficient.offset = layout.logits().start;
    coefficient.capacity = layout.bytes();
    let name = coefficient.name;
    sequence::validate(plan, &group).unwrap();
    assert_eq!(
        validate_layer_bindings(&layout, plan, 0, ARENA, &group).unwrap_err(),
        format!("layer 0 {name}: coefficient must live outside the activation arena")
    );
}

#[test]
fn requires_exact_key_tap_presence() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let traced = LayerLayout::new(plan, true).unwrap();
    let untraced = LayerLayout::new(plan, false).unwrap();
    let mut missing = bindings(&traced, plan, 0);
    let tap = missing.remove(
        missing
            .iter()
            .position(|binding| binding.name == "k_rope")
            .unwrap(),
    );
    let mut extra = bindings(&untraced, plan, 0);
    extra.push(Binding {
        buffer: usize::MAX,
        offset: 0,
        capacity: tap.extent,
        ..tap
    });
    for (layout, group) in [(&traced, missing), (&untraced, extra)] {
        sequence::validate(plan, &group).unwrap();
        assert_eq!(
            validate_layer_bindings(layout, plan, 0, ARENA, &group).unwrap_err(),
            "layer 0 k_rope: tap presence differs from layout"
        );
    }
}
