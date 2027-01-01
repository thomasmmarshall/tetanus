#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_layout.rs"]
pub mod layer_layout;
#[path = "support/layer_output_layout.rs"]
pub mod layer_output_layout;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/output_bindings.rs"]
pub mod output_bindings;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use std::ops::Range;

use block::{H, block_bindings::Binding};
use layer_layout::{LAYERS, LayerLayout, VOCAB};
use layer_output_layout::validate_layout_bindings;
use sequence::{PARTITIONS, SequencePlan};
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

const ACTIVATIONS: usize = 0;
const FINAL_GAIN: usize = 1;
const OUTPUT_WEIGHTS: usize = 2;
const CAPACITY: usize = 3;

fn bindings(layout: &LayerLayout, format: PackedFormat) -> [Binding; 5] {
    let view = |name, range: Range<usize>| Binding {
        name,
        buffer: ACTIVATIONS,
        offset: range.start,
        extent: range.len(),
        capacity: layout.bytes(),
        packed: None,
    };
    let shape = PackedShape::new(format, VOCAB, H, H / 256 * format.block_bytes()).unwrap();
    let gain_size = H * size_of::<f32>();
    [
        view("residual", layout.span(LAYERS - 1, "residual").unwrap()),
        Binding {
            name: "final_gain",
            buffer: FINAL_GAIN,
            offset: 4,
            extent: gain_size,
            capacity: 4 + gain_size,
            packed: None,
        },
        Binding {
            name: "output_weight",
            buffer: OUTPUT_WEIGHTS,
            offset: 1,
            extent: shape.weight_span(),
            capacity: 1 + shape.weight_span(),
            packed: Some(shape),
        },
        view("final_norm", layout.final_norm()),
        view("logits", layout.logits()),
    ]
}

// Model only the write ranges. The packed coefficient allocations are
// metadata, and no projection or GPU operations are executed.
fn write_after_preflight(
    arena: &mut [u8],
    layout: &LayerLayout,
    plan: SequencePlan,
    bindings: &[Binding],
) -> Result<(), String> {
    validate_layout_bindings(layout, plan, ACTIVATIONS, bindings)?;
    for binding in bindings {
        let marker = match binding.name {
            "final_norm" => 0x28,
            "logits" => 0x29,
            _ => continue,
        };
        arena
            .get_mut(binding.offset..binding.offset + binding.extent)
            .ok_or("mock arena is too short")?
            .fill(marker);
    }
    Ok(())
}

fn retained(layout: &LayerLayout) -> Vec<Range<usize>> {
    let mut ranges: Vec<_> = (0..LAYERS)
        .flat_map(|layer| {
            ["k_cache_f16", "v_cache_f16"]
                .into_iter()
                .map(move |name| layout.full_span(layer, name).unwrap())
        })
        .collect();
    for (layer, name) in [
        (0, "q_norm"),
        (0, "k_norm"),
        (0, "q_rope"),
        (0, "k_rope"),
        (0, "v"),
        (0, "attention"),
        (0, "residual"),
        (13, "residual"),
        (LAYERS - 1, "residual"),
    ] {
        ranges.extend(layout.full_span(layer, name));
    }
    ranges
}

#[test]
fn output_views_follow_all_active_chunks_without_touching_retained_bytes() {
    for (trace_key, format) in [(false, PackedFormat::Q4K), (true, PackedFormat::Q6K)] {
        let whole =
            LayerLayout::new(SequencePlan::new(CAPACITY, 0, CAPACITY).unwrap(), trace_key).unwrap();
        let mut initial = vec![0xa5; whole.bytes()];
        for (i, range) in retained(&whole).into_iter().enumerate() {
            initial[range].fill(1 + i as u8);
        }
        for partition in PARTITIONS {
            let mut arena = initial.clone();
            let mut start = 0;
            for &tokens in partition {
                let plan = SequencePlan::new(tokens, start, CAPACITY).unwrap();
                let layout = LayerLayout::new(plan, trace_key).unwrap();
                let bindings = bindings(&layout, format);
                assert_eq!(
                    bindings[0].offset,
                    whole.full_span(LAYERS - 1, "residual").unwrap().start + start * H * 4
                );
                assert_eq!(
                    bindings[3].offset,
                    whole.full_final_norm().start + start * H * 4
                );
                assert_eq!(
                    bindings[4].offset,
                    whole.full_logits().start + start * VOCAB * 4
                );
                for binding in &bindings[3..] {
                    assert!(
                        arena[binding.offset..binding.offset + binding.extent]
                            .iter()
                            .all(|&x| x == 0xa5)
                    );
                }
                write_after_preflight(&mut arena, &layout, plan, &bindings).unwrap();
                start += tokens;
            }
            assert_eq!(start, CAPACITY);
            let mut expected = initial.clone();
            expected[whole.full_final_norm()].fill(0x28);
            expected[whole.full_logits()].fill(0x29);
            assert!(
                arena == expected,
                "partition {partition:?}, trace={trace_key}"
            );
        }
    }
}

#[test]
fn rejects_wrong_chunk_and_finite_same_size_retained_swap() {
    let full_plan = SequencePlan::new(CAPACITY, 0, CAPACITY).unwrap();
    let full = LayerLayout::new(full_plan, true).unwrap();
    let prefix_plan = SequencePlan::new(1, 0, CAPACITY).unwrap();
    let prefix = LayerLayout::new(prefix_plan, true).unwrap();
    let plan = SequencePlan::new(1, 2, CAPACITY).unwrap();
    let suffix = LayerLayout::new(plan, true).unwrap();
    let good = bindings(&suffix, PackedFormat::Q4K);
    let mut arena = vec![0xa5; full.bytes()];
    let retained = full.full_span(13, "residual").unwrap();
    arena[retained.clone()].fill(0x5a);
    let before = arena.clone();

    let wrong_layout = bindings(&prefix, PackedFormat::Q4K);
    assert_eq!(output_bindings::validate(plan, &wrong_layout), Ok(()));
    assert_eq!(
        write_after_preflight(&mut arena, &prefix, plan, &wrong_layout),
        Err("logits: layout chunk does not match sequence plan".into())
    );

    let mut wrong_chunk = good;
    wrong_chunk[4].offset = prefix.logits().start;
    assert_eq!(output_bindings::validate(plan, &wrong_chunk), Ok(()));
    assert_eq!(
        write_after_preflight(&mut arena, &suffix, plan, &wrong_chunk),
        Err("logits: not the planned active arena span".into())
    );

    let mut swap = good;
    let layer13 = suffix.span(13, "residual").unwrap();
    assert_eq!(layer13.len(), swap[3].extent);
    swap[3].offset = layer13.start;
    assert_eq!(output_bindings::validate(plan, &swap), Ok(()));
    assert_eq!(
        write_after_preflight(&mut arena, &suffix, plan, &swap),
        Err("final_norm: not the planned active arena span".into())
    );
    assert!(
        arena == before,
        "preflight rejected both writes without touching arena"
    );

    let mut wrong_residual = good;
    wrong_residual[0].offset = layer13.start;
    assert_eq!(output_bindings::validate(plan, &wrong_residual), Ok(()));
    assert_eq!(
        validate_layout_bindings(&suffix, plan, ACTIVATIONS, &wrong_residual),
        Err("residual: not the planned active arena span".into())
    );
}
