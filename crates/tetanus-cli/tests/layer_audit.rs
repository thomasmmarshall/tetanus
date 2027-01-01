#[path = "support/layer_audit.rs"]
pub mod layer_audit;

use layer_audit::{Span, audit};

const FIRST: Span = Span {
    name: "attention",
    layer: 0,
    offset: 256,
    bytes: 240,
    first: 0,
    through: 2,
};
const REUSE: Span = Span {
    name: "attention",
    layer: 1,
    first: 3,
    through: 5,
    ..FIRST
};
const ADJACENT: Span = Span {
    name: "residual",
    layer: 0,
    offset: 512,
    bytes: 128,
    first: 1,
    through: 4,
};
const CAPACITY: usize = 656;

#[test]
fn accepts_whole_reuse_after_expiry_and_exact_guard_boundaries() {
    audit(&[REUSE, ADJACENT, FIRST], CAPACITY).unwrap();
}

#[test]
fn rejects_identical_reuse_at_inclusive_endpoint() {
    let error = audit(&[FIRST, Span { first: 2, ..REUSE }], CAPACITY).unwrap_err();
    assert!(error.contains("identical byte range overlaps in time"));
    assert!(error.contains("layer 0 attention"));
    assert!(error.contains("layer 1 attention"));
    assert!(
        audit(
            &[
                FIRST,
                Span {
                    first: 1,
                    through: 1,
                    ..REUSE
                }
            ],
            CAPACITY
        )
        .is_err()
    );
}

#[test]
fn rejects_partial_reuse_even_after_expiry() {
    for replacement in [
        Span {
            bytes: 128,
            ..REUSE
        },
        Span {
            offset: 512,
            bytes: 64,
            ..REUSE
        },
        Span {
            bytes: 384,
            ..REUSE
        },
    ] {
        let larger = Span {
            bytes: 320,
            ..FIRST
        };
        let error = audit(&[replacement, larger], 768).unwrap_err();
        assert!(error.contains("partial byte-range overlap"));
    }
}

#[test]
fn rejects_live_neighbors_with_fewer_than_sixteen_guard_bytes() {
    for bytes in [241, 256] {
        let left = Span { bytes, ..FIRST };
        let error = audit(&[ADJACENT, left], CAPACITY).unwrap_err();
        assert!(error.contains("live spans lack a 16-byte separating guard"));
    }
    audit(
        &[
            Span {
                bytes: 256,
                ..FIRST
            },
            Span {
                first: 3,
                ..ADJACENT
            },
        ],
        CAPACITY,
    )
    .unwrap();
}

#[test]
fn rejects_missing_arena_edge_guards_and_invalid_ranges() {
    assert!(audit(&[], CAPACITY).is_err());
    assert!(audit(&[Span { offset: 0, ..FIRST }], CAPACITY).is_err());
    assert!(audit(&[ADJACENT], CAPACITY - 1).is_err());
    assert!(audit(&[ADJACENT], 0).is_err());
    for invalid in [
        Span { bytes: 0, ..FIRST },
        Span {
            first: 3,
            through: 2,
            ..FIRST
        },
        Span {
            offset: 272,
            ..FIRST
        },
        Span {
            offset: usize::MAX & !255,
            bytes: 256,
            ..FIRST
        },
    ] {
        assert!(audit(&[invalid], usize::MAX).is_err());
    }
}
