#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::{H, KV, STEPS, Step, block_bindings::Binding, matrix};
use layer_schema::spans;
use sequence::{SequencePlan, validate};

const CAPACITY: usize = 3;

// Assemble metadata only. No weight or activation allocation is needed
// for the independent sequence validator to check the complete bindings.
fn metadata(plan: SequencePlan, trace_key: bool) -> Vec<Binding> {
    let mut bindings = Vec::new();
    let mut append = |name, extent, packed| {
        let offset = 16;
        bindings.push(Binding {
            name,
            buffer: bindings.len(),
            offset,
            extent,
            capacity: offset + extent,
            packed,
        });
    };

    for (name, extent) in spans(plan, trace_key) {
        append(name, extent, None);
    }
    for step in STEPS {
        match step {
            Step::Norm(_, gain, _, _, width) => append(gain, width * size_of::<f32>(), None),
            Step::Project(_, weight, _, rows, columns) => {
                let packed = matrix(rows, columns);
                append(weight, packed.weight_span(), Some(packed));
            }
            _ => {}
        }
    }
    bindings
}

#[test]
fn derived_schema_validates_for_every_chunk_in_three_positions() {
    for tokens in 1..=CAPACITY {
        for start in 0..=CAPACITY - tokens {
            let plan = SequencePlan::new(tokens, start, CAPACITY).unwrap();
            let ordinary = spans(plan, false);
            let mut traced = spans(plan, true);

            assert_eq!(ordinary.len(), 19, "input plus 18 outputs");
            assert_eq!(ordinary["input"], tokens * H * size_of::<f32>());
            assert_eq!(ordinary["k_cache_f16"], CAPACITY * KV * size_of::<u16>());
            assert_eq!(ordinary["v_cache_f16"], CAPACITY * KV * size_of::<u16>());
            assert_eq!(
                traced.remove("k_rope"),
                Some(tokens * KV * size_of::<f32>())
            );
            assert_eq!(traced, ordinary, "tracing adds only the compact tap");
            for trace_key in [false, true] {
                assert_eq!(validate(plan, &metadata(plan, trace_key)), Ok(()));
            }
        }
    }
}

#[test]
fn rejects_planted_active_capacity_and_count_errors() {
    let plan = SequencePlan::new(2, 1, CAPACITY).unwrap();
    let good = metadata(plan, true);
    let expect = |name, wrong_extent, error: &str| {
        let mut planted = good.clone();
        let binding = planted
            .iter_mut()
            .find(|binding| binding.name == name)
            .unwrap();
        binding.extent = wrong_extent;
        binding.capacity = binding.offset + wrong_extent;
        assert_eq!(validate(plan, &planted), Err(error.into()));
    };

    // The cache includes all capacity, not just the two current input rows.
    expect(
        "k_cache_f16",
        2 * KV * size_of::<u16>(),
        "k_cache_f16: extent does not cover whole token rows",
    );
    // Even a wrong size divisible by the capacity must fail the layout check.
    expect(
        "v_cache_f16",
        CAPACITY * KV * size_of::<f32>(),
        "v_cache_f16: wrong byte extent",
    );
    expect(
        "k_rope",
        CAPACITY * KV * size_of::<f32>(),
        "k_rope: wrong compact F32 tap extent or kind",
    );
    expect(
        "gate",
        spans(plan, false)["gate"] - 2 * size_of::<f32>(),
        "gate: wrong byte extent",
    );

    let mut missing = good;
    missing.retain(|binding| binding.name != "post_swiglu");
    assert_eq!(
        validate(plan, &missing),
        Err("post_swiglu: missing binding".into())
    );
}
