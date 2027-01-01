#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/layer_layout.rs"]
pub mod layout;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::{H, KV};
use layout::{LAYERS, LayerLayout, VOCAB};
use sequence::{PARTITIONS, SequencePlan};

#[test]
fn stable_across_partitions_and_retained_until_readback() {
    for trace in [false, true] {
        let full = LayerLayout::new(SequencePlan::new(3, 0, 3).unwrap(), trace).unwrap();
        assert_eq!(full.bytes(), if trace { 2_963_472 } else { 2_938_384 });
        for split in PARTITIONS {
            let mut arena = vec![0xa5; full.bytes()];
            let mut start = 0;
            for &tokens in split {
                let plan = SequencePlan::new(tokens, start, 3).unwrap();
                let layout = LayerLayout::new(plan, trace).unwrap();
                assert_eq!(layout.bytes(), full.bytes());
                assert_eq!(layout.guards(), full.guards());
                let sizes = layer_schema::spans(plan, trace);
                for layer in 0..LAYERS {
                    let mut slots = Vec::new();
                    for (&name, &size) in &sizes {
                        let span = layout.span(layer, name).unwrap();
                        assert_eq!(span.len(), size);
                        if !name.ends_with("_f16") {
                            let base = full.span(layer, name).unwrap().start;
                            assert_eq!(span.start, base + start * (size / tokens));
                        }
                        slots.push(span.clone());
                        if name == "input" {
                            if layer > 0 {
                                assert_eq!(span, layout.span(layer - 1, "residual").unwrap());
                            }
                        } else if name.ends_with("_f16") {
                            assert_eq!(span, full.full_span(layer, name).unwrap());
                            let write = plan.rope().cache_write_bytes();
                            assert!(
                                arena[span.start + write.start..span.start + write.end]
                                    .iter()
                                    .all(|&x| x == 0xa5)
                            );
                            arena[span.start + write.start..span.start + write.end]
                                .fill(layer as u8);
                        } else {
                            arena[span].fill(layer as u8);
                        }
                    }
                    slots.sort_by_key(|s| s.start);
                    assert!(
                        slots
                            .windows(2)
                            .all(|pair| pair[0].end + 16 <= pair[1].start)
                    );
                }
                assert_eq!(layout.final_norm().len(), tokens * H * 4);
                assert_eq!(layout.logits().len(), tokens * VOCAB * 4);
                assert_eq!(
                    layout.final_norm().start,
                    full.full_final_norm().start + start * H * 4
                );
                assert_eq!(
                    layout.logits().start,
                    full.full_logits().start + start * VOCAB * 4
                );
                arena[layout.final_norm()].fill(28);
                arena[layout.logits()].fill(29);
                start += tokens;
            }
            for i in 0..LAYERS {
                for name in ["k_cache_f16", "v_cache_f16"] {
                    let range = full.full_span(i, name).unwrap();
                    assert_eq!(range.len(), 3 * KV * 2);
                    assert!(arena[range].iter().all(|&x| x == i as u8));
                }
            }
            for (i, name) in [
                (0, "residual"),
                (13, "residual"),
                (27, "residual"),
                (0, "v"),
                (0, "q_norm"),
                (0, "k_norm"),
                (0, "q_rope"),
                (0, "attention"),
            ] {
                assert!(
                    arena[full.full_span(i, name).unwrap()]
                        .iter()
                        .all(|&x| x == i as u8)
                );
            }
            assert_eq!(full.full_span(0, "k_rope").is_some(), trace);
            if trace {
                assert!(
                    arena[full.full_span(0, "k_rope").unwrap()]
                        .iter()
                        .all(|&x| x == 0)
                );
            }
            assert!(arena[full.full_final_norm()].iter().all(|&x| x == 28));
            assert!(arena[full.full_logits()].iter().all(|&x| x == 29));
            for guard in full.guards() {
                assert!(arena[guard.clone()].iter().all(|&x| x == 0xa5));
            }
        }
    }
}

#[test]
fn rejects_other_capacities_and_hides_expired_slots() {
    for cap in [1, 2, 4] {
        assert!(LayerLayout::new(SequencePlan::new(1, 0, cap).unwrap(), false).is_err());
    }
    let layout = LayerLayout::new(SequencePlan::new(1, 2, 3).unwrap(), true).unwrap();
    assert_eq!(layout.span(28, "input"), None);
    assert_eq!(layout.span(1, "wq"), None);
    assert_eq!(layout.full_span(2, "residual"), None);
    assert_eq!(layout.full_span(1, "attention"), None);
    assert_eq!(layout.span(2, "residual"), layout.span(4, "residual"));
    assert_ne!(layout.span(2, "residual"), layout.span(3, "residual"));
}
