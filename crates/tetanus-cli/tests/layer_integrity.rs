#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_integrity.rs"]
pub mod layer_integrity;
#[path = "support/layer_layout.rs"]
pub mod layer_layout;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::KV;
use layer_integrity::{check_chunk, snapshot, verify_prefix};
use layer_layout::{LAYERS, LayerLayout};
use sequence::{PARTITIONS, SequencePlan};

fn arena(layout: &LayerLayout) -> Vec<u8> {
    let mut data = vec![0xff; layout.bytes()];
    for guard in layout.guards() {
        data[guard.clone()].fill(0xa5);
    }
    data
}

fn write_mock_chunk(layout: &LayerLayout, plan: SequencePlan, data: &mut [u8]) {
    let sizes = layer_schema::spans(plan, true);
    let write = plan.rope().cache_write_bytes();
    for layer in 0..LAYERS {
        for name in sizes.keys() {
            let span = layout.span(layer, name).unwrap();
            if matches!(*name, "k_cache_f16" | "v_cache_f16") {
                data[span.start + write.start..span.start + write.end].fill(0);
            } else {
                data[span].fill(0);
            }
        }
    }
    data[layout.final_norm()].fill(0);
    data[layout.logits()].fill(0);

    // Genuine rotated K and V rows are distinguishable across positions.
    // The encoded fixture values 1, 2 and 3 are exact in both precisions.
    for (local, position) in plan.positions().enumerate() {
        let value = (position + 1) as f32;
        let half = [0x3c00_u16, 0x4000, 0x4200][position];
        for (source, stored) in [("k_rope", "k_cache_f16"), ("v", "v_cache_f16")] {
            let source_start = layout.span(0, source).unwrap().start + local * KV * 4;
            data[source_start..source_start + 4].copy_from_slice(&value.to_le_bytes());
            let cache_start = layout.span(0, stored).unwrap().start + position * KV * 2;
            data[cache_start..cache_start + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
}

#[test]
fn partitioned_chunks_keep_one_compact_retained_prefix() {
    for partition in PARTITIONS {
        let full = LayerLayout::new(SequencePlan::new(3, 0, 3).unwrap(), true).unwrap();
        let mut data = arena(&full);
        let mut saved = Vec::new();
        let mut end = 0;
        for &tokens in partition {
            let plan = SequencePlan::new(tokens, end, 3).unwrap();
            let layout = LayerLayout::new(plan, true).unwrap();
            write_mock_chunk(&layout, plan, &mut data);
            assert_eq!(check_chunk(&layout, plan, &data), Ok(()));
            assert_eq!(verify_prefix(&layout, end, &data, &saved), Ok(()));
            drop(saved);
            end += tokens;
            saved = snapshot(&layout, end, &data).unwrap();
            assert_eq!(saved.len(), end * 792_064);
            assert_eq!(saved.capacity(), saved.len());
        }
        assert_eq!(end, 3);
    }
}

#[test]
fn catches_missing_rows_inactive_tails_and_guard_writes() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    let mut data = arena(&layout);
    write_mock_chunk(&layout, plan, &mut data);
    assert_eq!(check_chunk(&layout, plan, &data), Ok(()));
    for (index, message) in [
        (layout.span(0, "q_norm").unwrap().end, "layer 0 q_norm"),
        (layout.span(17, "post_swiglu").unwrap().end, "post_swiglu"),
        (
            layout.span(27, "k_cache_f16").unwrap().start + KV * 2,
            "layer 27 k_cache_f16",
        ),
        (layout.logits().end, "logits"),
        (layout.guards()[0].start, "arena guard"),
    ] {
        data[index] ^= 1;
        assert!(
            check_chunk(&layout, plan, &data)
                .unwrap_err()
                .contains(message)
        );
        data[index] ^= 1;
    }
    let span = layout.span(16, "attn_delta").unwrap();
    data[span.start..span.start + 4].fill(0xff);
    assert!(
        check_chunk(&layout, plan, &data)
            .unwrap_err()
            .contains("attn_delta")
    );
}

#[test]
fn checks_same_source_nonzero_rotated_keys_and_signed_zero() {
    let prefix = SequencePlan::new(1, 0, 3).unwrap();
    let first = LayerLayout::new(prefix, true).unwrap();
    let mut data = arena(&first);
    write_mock_chunk(&first, prefix, &mut data);

    let plan = SequencePlan::new(2, 1, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    write_mock_chunk(&layout, plan, &mut data);
    let key_error = "position 1: k_rope -> k_cache_f16";
    assert_eq!(check_chunk(&layout, plan, &data), Ok(()));
    let key = layout.span(0, "k_cache_f16").unwrap().start + KV * 2;
    data[key..key + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    assert!(
        check_chunk(&layout, plan, &data)
            .unwrap_err()
            .contains(key_error)
    );
    data[key..key + 2].copy_from_slice(&0x4000_u16.to_le_bytes());
    data[key + 2..key + 4].copy_from_slice(&0x8000_u16.to_le_bytes());
    assert!(
        check_chunk(&layout, plan, &data)
            .unwrap_err()
            .contains(key_error)
    );
    data[key + 2..key + 4].fill(0);
    let value = layout.span(0, "v_cache_f16").unwrap().start + 2 * KV * 2;
    data[value..value + 2].copy_from_slice(&0x4000_u16.to_le_bytes());
    assert!(
        check_chunk(&layout, plan, &data)
            .unwrap_err()
            .contains("position 2: v -> v_cache_f16")
    );
}

#[test]
fn rejects_changed_retained_bytes_and_malformed_snapshot_lengths() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    let mut data = arena(&layout);
    write_mock_chunk(&layout, plan, &mut data);
    let saved = snapshot(&layout, 1, &data).unwrap();
    for (index, name) in [
        (
            layout.full_span(27, "v_cache_f16").unwrap().start,
            "layer 27 v_cache_f16",
        ),
        (
            layout.full_span(0, "q_norm").unwrap().start,
            "layer 0 q_norm",
        ),
        (
            layout.full_span(13, "residual").unwrap().start,
            "layer 13 residual",
        ),
        (layout.full_final_norm().start, "final_norm"),
        (layout.full_logits().start, "logits"),
    ] {
        data[index] ^= 1;
        assert!(
            verify_prefix(&layout, 1, &data, &saved)
                .unwrap_err()
                .contains(name)
        );
        data[index] ^= 1;
    }

    assert!(verify_prefix(&layout, 1, &data, &saved[..saved.len() - 1]).is_err());
    assert!(verify_prefix(&layout, 0, &data, &saved).is_err());
    assert!(snapshot(&layout, 4, &data).is_err());
    assert!(snapshot(&layout, 1, &data[..data.len() - 1]).is_err());
    assert!(check_chunk(&layout, SequencePlan::new(1, 1, 3).unwrap(), &data).is_err());
}
