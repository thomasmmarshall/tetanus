#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/output_bindings.rs"]
pub mod output_bindings;
#[path = "support/block_sequence.rs"]
pub mod sequence;

use block::{H, block_bindings::Binding};
use output_bindings::{VOCABULARY, validate};
use sequence::SequencePlan;
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

const F32_BYTES: usize = size_of::<f32>();
const CAPACITY: usize = 512 * 1024 * 1024;

fn bindings(tokens: usize, shape: PackedShape) -> [Binding; 5] {
    let specs = [
        ("residual", tokens * H * F32_BYTES, None),
        ("final_gain", H * F32_BYTES, None),
        ("output_weight", shape.weight_span(), Some(shape)),
        ("final_norm", tokens * H * F32_BYTES, None),
        ("logits", tokens * VOCABULARY * F32_BYTES, None),
    ];
    std::array::from_fn(|buffer| {
        let (name, extent, packed) = specs[buffer];
        Binding {
            name,
            buffer,
            offset: 0,
            extent,
            capacity: CAPACITY,
            packed,
        }
    })
}

fn packed(format: PackedFormat, padding: usize) -> PackedShape {
    PackedShape::new(
        format,
        VOCABULARY,
        H,
        H / 256 * format.block_bytes() + padding,
    )
    .unwrap()
}

fn example() -> (SequencePlan, [Binding; 5]) {
    (
        SequencePlan::new(2, 1, 3).unwrap(),
        bindings(2, packed(PackedFormat::Q6K, 0)),
    )
}

#[test]
fn accepts_full_and_partial_chunks_with_all_logits() {
    for (tokens, start, format, padding) in [
        (3, 0, PackedFormat::Q6K, 0),
        (2, 1, PackedFormat::Q4K, 7),
        (1, 2, PackedFormat::Q6K, 16),
    ] {
        let mut views = bindings(tokens, packed(format, padding));
        views[2].offset = 1; // Native K-block weights are byte-addressable.
        views.reverse();
        validate(SequencePlan::new(tokens, start, 3).unwrap(), &views).unwrap();
    }
}

#[test]
fn rejects_duplicate_missing_and_unexpected_names() {
    let (plan, views) = example();
    assert!(
        validate(plan, &views[..4])
            .unwrap_err()
            .contains("logits: missing")
    );
    let mut planted = views;
    planted[4].name = "residual";
    assert!(
        validate(plan, &planted)
            .unwrap_err()
            .contains("residual: duplicate")
    );
    planted[4].name = "top_k";
    assert!(
        validate(plan, &planted)
            .unwrap_err()
            .contains("top_k: unexpected")
    );
}

#[test]
fn rejects_truncated_logits_and_retained_capacity_as_extent() {
    let (plan, views) = example();
    for (index, extent) in [
        (0, H * F32_BYTES),
        (1, 2 * H * F32_BYTES),
        (2, views[2].extent - 1),
        (3, 3 * H * F32_BYTES),
        (4, 2 * (VOCABULARY - 1) * F32_BYTES),
        (4, 3 * VOCABULARY * F32_BYTES),
    ] {
        let mut planted = views;
        planted[index].extent = extent;
        assert!(
            validate(plan, &planted)
                .unwrap_err()
                .contains("wrong output byte extent")
        );
    }
}

#[test]
fn rejects_wrong_packed_axes_even_when_the_weight_span_matches() {
    let (plan, mut views) = example();
    let wrong = PackedShape::new(
        PackedFormat::Q6K,
        VOCABULARY / 2,
        H * 2,
        H * 2 / 256 * PackedFormat::Q6K.block_bytes(),
    )
    .unwrap();
    assert_eq!(wrong.weight_span(), views[2].extent);
    views[2].packed = Some(wrong);
    assert!(
        validate(plan, &views)
            .unwrap_err()
            .contains("expected packed [151936, 2048]")
    );
    views[2].packed = None;
    assert!(
        validate(plan, &views)
            .unwrap_err()
            .contains("expected packed binding")
    );

    let (_, mut views) = example();
    views[3].packed = views[2].packed;
    assert!(
        validate(plan, &views)
            .unwrap_err()
            .contains("final_norm: wrong output binding kind")
    );
}

#[test]
fn rejects_misalignment_overflow_and_short_allocations() {
    let (plan, views) = example();
    for index in [0, 1, 3, 4] {
        let mut planted = views;
        planted[index].offset = 2;
        assert!(validate(plan, &planted).unwrap_err().contains("misaligned"));
    }
    let mut planted = views;
    planted[4].offset = usize::MAX & !3;
    planted[4].capacity = usize::MAX;
    assert!(
        validate(plan, &planted)
            .unwrap_err()
            .contains("exceeds backing capacity")
    );
    planted = views;
    planted[2].capacity = planted[2].extent - 1;
    assert!(
        validate(plan, &planted)
            .unwrap_err()
            .contains("exceeds backing capacity")
    );
}

#[test]
fn rejects_overlap_and_capacity_disagreement_for_shared_allocation() {
    let (plan, mut views) = example();
    // Adjacency is safe and independent buffers may use equal offsets.
    views[4].buffer = views[0].buffer;
    views[4].offset = views[0].extent;
    validate(plan, &views).unwrap();

    views[4].offset -= F32_BYTES;
    assert!(validate(plan, &views).unwrap_err().contains("overlaps"));
    views[4].offset += F32_BYTES;
    views[4].capacity -= 1;
    assert!(
        validate(plan, &views)
            .unwrap_err()
            .contains("inconsistent backing capacity")
    );
}
