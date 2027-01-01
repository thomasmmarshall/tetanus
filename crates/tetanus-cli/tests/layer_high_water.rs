#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_layout.rs"]
pub mod layer_layout;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use layer_layout::LayerLayout;
use sequence::SequencePlan;
use std::{collections::BTreeSet, ops::Range};

const LAYERS: usize = 28;
const H: usize = 2048;
const KV: usize = 1024;
const FF: usize = 6144;
const VOCAB: usize = 151_936;
const ROWS: usize = 3;
const F32: usize = 4;
const F16: usize = 2;

fn insert(ranges: &mut BTreeSet<(usize, usize)>, range: Range<usize>) {
    ranges.insert((range.start, range.end));
}

fn extent(ranges: &BTreeSet<(usize, usize)>) -> usize {
    ranges.iter().map(|(start, end)| end - start).sum()
}

#[test]
fn reconciles_unique_capacities_and_guards() {
    for trace in [false, true] {
        let full = LayerLayout::new(SequencePlan::new(ROWS, 0, ROWS).unwrap(), trace).unwrap();
        let active = LayerLayout::new(SequencePlan::new(1, 0, ROWS).unwrap(), trace).unwrap();
        let mut caches = BTreeSet::new();
        let mut retained = BTreeSet::new();
        let mut scratch = BTreeSet::new();
        for i in 0..LAYERS {
            for name in ["k_cache_f16", "v_cache_f16"] {
                let span = full.full_span(i, name).unwrap();
                assert_eq!(span.len(), ROWS * KV * F16);
                assert_eq!(active.span(i, name), Some(span.clone()));
                insert(&mut caches, span);
            }
            for (name, width) in [
                ("input", H),
                ("attn_norm", H),
                ("q", H),
                ("k", KV),
                ("v", KV),
                ("q_norm", H),
                ("k_norm", KV),
                ("q_rope", H),
                ("k_rope", KV),
                ("attention", H),
                ("attn_delta", H),
                ("after_attention", H),
                ("ff_norm", H),
                ("gate", FF),
                ("up", FF),
                ("post_swiglu", FF),
                ("ff_delta", H),
                ("residual", H),
            ] {
                if name == "k_rope" && !trace {
                    assert_eq!(full.span(i, name), None);
                    continue;
                }
                let span = full.span(i, name).unwrap();
                assert_eq!(span.len(), ROWS * width * F32);
                assert_eq!(
                    active.span(i, name),
                    Some(span.start..span.start + width * F32)
                );
                if name == "input" && i > 0 {
                    assert_eq!(span, full.span(i - 1, "residual").unwrap());
                } else if matches!(
                    (i, name),
                    (
                        0,
                        "v" | "q_norm" | "k_norm" | "q_rope" | "k_rope" | "attention"
                    ) | (0 | 13 | 27, "residual")
                ) {
                    assert_eq!(full.full_span(i, name), Some(span.clone()));
                    insert(&mut retained, span);
                } else {
                    assert_eq!(full.full_span(i, name), None);
                    insert(&mut scratch, span);
                }
            }
        }
        assert_eq!(extent(&caches), LAYERS * 2 * ROWS * KV * F16);
        let key_tap_width = usize::from(trace) * KV;
        assert_eq!(
            extent(&retained),
            ROWS * F32 * (6 * H + 2 * KV + key_tap_width)
        );
        assert_eq!(
            extent(&scratch),
            ROWS * F32 * (12 * H + 3 * KV + key_tap_width + 3 * FF)
        );
        assert_eq!(full.full_final_norm().len(), ROWS * H * F32);
        assert_eq!(full.full_logits().len(), ROWS * VOCAB * F32);
        assert_eq!(active.full_final_norm(), full.full_final_norm());
        assert_eq!(active.full_logits(), full.full_logits());
        assert_eq!(active.logits().len(), VOCAB * F32);
        assert_eq!(active.bytes(), full.bytes());

        let mut partition: Vec<_> = caches.into_iter().chain(retained).chain(scratch).collect();
        for span in [full.full_final_norm(), full.full_logits()] {
            partition.push((span.start, span.end));
        }
        let payload = partition
            .iter()
            .map(|(start, end)| end - start)
            .sum::<usize>();
        assert_eq!(partition.len(), 84 + 2 * usize::from(trace));
        assert_eq!(full.guards().len(), partition.len() + 1);
        assert_eq!(
            full.guards().iter().map(Range::len).sum::<usize>(),
            partition.len() * 256 + 16
        );
        partition.extend(full.guards().iter().map(|r| (r.start, r.end)));
        partition.sort_unstable();
        let mut end = 0;
        for (start, next) in partition {
            assert_eq!(start, end);
            assert!(next > start);
            end = next;
        }
        assert_eq!(end, full.bytes());
        assert_ne!(
            end - full.full_logits().len() + active.logits().len(),
            full.bytes()
        );
        println!(
            "trace={trace} payload={payload} guard_bytes={} reservation={end}",
            end - payload
        );
    }
}

#[test]
fn sequence_phases_keep_at_most_one_prefix_and_drop_it_before_readback() {
    let layout = LayerLayout::new(SequencePlan::new(ROWS, 0, ROWS).unwrap(), true).unwrap();
    let mut retained = layout.full_final_norm().len() + layout.full_logits().len();
    for i in 0..LAYERS {
        for name in ["k_cache_f16", "v_cache_f16"] {
            retained += layout.full_span(i, name).unwrap().len();
        }
    }
    for name in ["q_norm", "k_norm", "q_rope", "k_rope", "v", "attention"] {
        retained += layout.full_span(0, name).unwrap().len();
    }
    for layer in [0, 13, 27] {
        retained += layout.full_span(layer, "residual").unwrap().len();
    }
    assert_eq!(retained, 2_376_192);
    let per_position = retained / ROWS;
    let checkpoint = 1_282_439_264;
    let immutable_with_two_embeddings = 1_101_458_560 + 1_152;
    let upload = checkpoint + 2 * layout.bytes();
    let encode = checkpoint + immutable_with_two_embeddings + layout.bytes();
    let readback_payload = ROWS * (4 * H + VOCAB) * F32;
    let readback = checkpoint + layout.bytes() + readback_payload;
    let retained_immutable_bound = encode + readback_payload;
    let writer = checkpoint + readback_payload;
    assert_eq!(readback_payload, 1_921_536);
    assert_eq!(upload, 1_288_366_208);
    assert_eq!(encode, 2_386_862_448);
    assert_eq!(readback, 1_287_324_272);
    assert_eq!(retained_immutable_bound, 2_388_783_984);
    assert_eq!(writer, 1_284_360_800);

    for (partition, (expected_prefix, expected_snapshot_phase, expected_conservative_overlap)) in
        sequence::PARTITIONS.into_iter().zip([
            (0, 2_386_862_448, 2_388_783_984),
            (1_584_128, 2_388_446_576, 2_390_368_112),
            (792_064, 2_387_654_512, 2_389_576_048),
            (1_584_128, 2_388_446_576, 2_390_368_112),
        ])
    {
        let mut start = 0;
        let mut max_prefix = 0;
        for &count in partition {
            let plan = SequencePlan::new(count, start, ROWS).unwrap();
            let chunk = LayerLayout::new(plan, true).unwrap();
            assert_eq!(chunk.bytes(), layout.bytes());
            assert_eq!(chunk.logits().len(), count * VOCAB * F32);
            max_prefix = max_prefix.max(start * per_position);
            start += count;
        }
        assert_eq!(start, ROWS);
        assert_eq!(max_prefix, expected_prefix);
        assert_eq!(encode + max_prefix, expected_snapshot_phase);
        assert_eq!(
            upload.max(encode + max_prefix).max(readback).max(writer),
            expected_snapshot_phase
        );
        // Plant a live prefix on top of the conservative immutable-retention bound.
        assert_eq!(
            retained_immutable_bound + max_prefix,
            expected_conservative_overlap
        );
    }
}

#[test]
fn sequence_residency_scenarios_charge_one_bundle_per_earlier_schedule() {
    let arena = LayerLayout::new(SequencePlan::new(ROWS, 0, ROWS).unwrap(), true)
        .unwrap()
        .bytes();
    let bundle = arena as u64 + 1_101_459_712_u64;
    let checkpoint = 1_282_439_264_u64;
    let prefix = 1_584_128_u64;
    let output = (ROWS * (4 * H + VOCAB) * F32) as u64;
    assert_eq!(bundle, 1_104_423_184);
    for (previous, (encode, readback)) in [
        (2_388_446_576, 2_388_783_984),
        (3_492_869_760, 3_493_207_168),
        (4_597_292_944, 4_597_630_352),
        (5_701_716_128, 5_702_053_536),
    ]
    .into_iter()
    .enumerate()
    {
        let current_and_retained = checkpoint + (previous as u64 + 1) * bundle;
        assert_eq!(current_and_retained + prefix, encode);
        assert_eq!(current_and_retained + output, readback);
    }
}
