//! Compile the test-only output stages and verify their active normalization layout.

#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/layer_output.rs"]
pub mod layer_output;
#[path = "support/output_bindings.rs"]
pub mod output_bindings;
#[path = "support/block_sequence.rs"]
pub mod sequence;

use block::{H, block_bindings::Binding, matrix};
use output_bindings::{LastProjection, VOCABULARY, validate_last};
use sequence::SequencePlan;

fn bindings(tokens: usize) -> [Binding; 5] {
    let f32_row = H * size_of::<f32>();
    let vocab_row = VOCABULARY * size_of::<f32>();
    let weight = matrix(VOCABULARY, H);
    let entries = [
        ("residual", 16, tokens * f32_row, None),
        ("final_gain", 32, f32_row, None),
        ("output_weight", 7, weight.weight_span(), Some(weight)),
        ("final_norm", 64, tokens * f32_row, None),
        ("logits", 128, tokens * vocab_row, None),
    ];
    std::array::from_fn(|buffer| {
        let (name, offset, extent, packed) = entries[buffer];
        Binding {
            name,
            buffer,
            offset,
            extent,
            capacity: offset + extent,
            packed,
        }
    })
}

#[test]
fn only_chunks_containing_position_two_select_a_projection_row() {
    for (tokens, start, relative_row) in [
        (1, 0, None),
        (2, 0, None),
        (3, 0, Some(2)),
        (1, 1, None),
        (2, 1, Some(1)),
        (1, 2, Some(0)),
    ] {
        let plan = SequencePlan::new(tokens, start, 3).unwrap();
        let expected = relative_row.map(|row| LastProjection {
            norm_offset: 64 + row * H * size_of::<f32>(),
            logits_offset: 128 + row * VOCABULARY * size_of::<f32>(),
        });
        assert_eq!(validate_last(plan, &bindings(tokens)).unwrap(), expected);
    }
}

#[test]
fn skipped_chunk_still_validates_full_output_bindings() {
    let plan = SequencePlan::new(2, 0, 3).unwrap();
    let original = bindings(2);
    assert_eq!(
        validate_last(plan, &original[..4]).unwrap_err(),
        "logits: missing output binding"
    );

    let mut malformed = original;
    malformed[4].extent -= size_of::<f32>();
    assert!(
        validate_last(plan, &malformed)
            .unwrap_err()
            .contains("logits: wrong output byte extent")
    );

    let mut malformed = original;
    malformed[4].capacity -= 1;
    assert!(
        validate_last(plan, &malformed)
            .unwrap_err()
            .contains("logits: output span exceeds backing capacity")
    );

    let mut malformed = original;
    malformed[2].packed = None;
    assert!(
        validate_last(plan, &malformed)
            .unwrap_err()
            .contains("output_weight: expected packed binding")
    );

    let mut malformed = original;
    malformed[4].buffer = malformed[3].buffer;
    malformed[4].offset = malformed[3].offset;
    malformed[3].capacity = malformed[4].capacity;
    assert!(
        validate_last(plan, &malformed)
            .unwrap_err()
            .contains("logits overlaps final_norm")
    );
}

#[test]
fn last_policy_rejects_any_other_cache_capacity() {
    for (start, capacity) in [(0, 2), (2, 4)] {
        let plan = SequencePlan::new(1, start, capacity).unwrap();
        let bound = bindings(1);
        assert!(output_bindings::validate(plan, &bound).is_ok());
        assert_eq!(
            validate_last(plan, &bound).unwrap_err(),
            "last output requires three-position capacity"
        );
    }
}
