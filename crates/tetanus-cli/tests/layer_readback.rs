#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/layer_audit.rs"]
pub mod layer_audit;
#[path = "support/layer_layout.rs"]
pub mod layer_layout;
#[path = "support/layer_readback.rs"]
pub mod layer_readback;
#[path = "support/layer_schema.rs"]
pub mod layer_schema;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::H;
use layer_layout::{LayerLayout, VOCAB};
use layer_readback::{read_last_rows, read_rows, validate_partition};
use sequence::SequencePlan;

const POSITIONS: usize = 3;

fn layout(tokens: usize, start: usize) -> LayerLayout {
    LayerLayout::new(SequencePlan::new(tokens, start, POSITIONS).unwrap(), true).unwrap()
}

#[test]
fn accepts_only_the_four_ordered_partitions() {
    for chunks in [&[3][..], &[1, 2], &[2, 1], &[1, 1, 1]] {
        assert_eq!(validate_partition(chunks), Ok(()));
    }
    for chunks in [
        &[][..],
        &[0],
        &[1, 1],
        &[2, 2],
        &[1, 0, 2],
        &[3, 0],
        &[0, 1, 1, 1],
        &[usize::MAX, 1],
    ] {
        assert!(validate_partition(chunks).is_err(), "{chunks:?}");
    }
}

fn marker(tap: usize, position: usize, channel: usize) -> f32 {
    (tap * 1_000_000 + position * 200_000 + channel) as f32
}

#[test]
fn full_rows_use_absolute_position_order_after_every_schedule() {
    for chunks in [&[3][..], &[1, 2], &[2, 1], &[1, 1, 1]] {
        let full = layout(POSITIONS, 0);
        let mut data = vec![0xff; full.bytes()];
        let mut start = 0;
        let mut final_layout = full;
        for &tokens in chunks {
            let active = layout(tokens, start);
            for (tap, (range, width)) in [
                (active.span(0, "residual").unwrap(), H),
                (active.span(13, "residual").unwrap(), H),
                (active.span(27, "residual").unwrap(), H),
                (active.final_norm(), H),
                (active.logits(), VOCAB),
            ]
            .into_iter()
            .enumerate()
            {
                let (words, tail) = data[range].as_chunks_mut::<4>();
                assert!(tail.is_empty());
                for (index, word) in words.iter_mut().enumerate() {
                    assert_eq!(*word, [0xff; 4], "chunk overwrote a prior row");
                    *word = marker(tap, start + index / width, index % width).to_le_bytes();
                }
            }
            start += tokens;
            final_layout = active;
        }
        assert_eq!(start, POSITIONS);
        let rows = read_rows(&final_layout, &data).unwrap();
        assert_eq!(rows.len(), 5);
        for (tap, ((name, row), (expected, width))) in rows
            .into_iter()
            .zip([
                ("000.residual", H),
                ("013.residual", H),
                ("027.residual", H),
                ("final_norm", H),
                ("logits", VOCAB),
            ])
            .enumerate()
        {
            assert_eq!(name, expected);
            assert_eq!(row.len(), POSITIONS * width);
            assert_eq!(
                row.capacity(),
                row.len(),
                "unexpected readback allocation for {name}"
            );
            for (index, value) in row.into_iter().enumerate() {
                assert_eq!(value, marker(tap, index / width, index % width));
            }
        }
    }
}

#[test]
fn rejects_wrong_arena_length_and_nonfinite_output_tail() {
    let full = layout(POSITIONS, 0);
    let mut data = vec![0; full.bytes() + 1];
    assert!(
        read_rows(&full, &data)
            .unwrap_err()
            .starts_with("expected ")
    );
    data.truncate(full.bytes() - 1);
    assert!(
        read_rows(&full, &data)
            .unwrap_err()
            .starts_with("expected ")
    );
    data.push(0);
    let end = full.full_logits().end;
    data[end - 4..end].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert_eq!(
        read_rows(&full, &data),
        Err(format!(
            "logits: nonfinite at position 2, channel {}",
            VOCAB - 1
        ))
    );
}

#[test]
fn rejects_an_unwritten_final_chunk() {
    let lead = layout(2, 0);
    let mut data = vec![0; lead.bytes()];
    let tail = lead.final_norm().end..lead.full_final_norm().end;
    data[tail].fill(0xff);
    assert_eq!(
        read_rows(&lead, &data),
        Err("final_norm: nonfinite at position 2, channel 0".into())
    );
}

#[test]
fn last_logits_keeps_full_taps_with_a_partial_chunk_layout() {
    let partial = layout(1, 2);
    let mut data = vec![0xff; partial.bytes()];
    for (tap, range) in [
        partial.full_span(0, "residual").unwrap(),
        partial.full_span(13, "residual").unwrap(),
        partial.full_span(27, "residual").unwrap(),
        partial.full_final_norm(),
    ]
    .into_iter()
    .enumerate()
    {
        for (index, word) in data[range].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *word = marker(tap, index / H, index % H).to_le_bytes();
        }
    }
    for (channel, word) in data[partial.logits()]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        *word = marker(4, 2, channel).to_le_bytes();
    }
    let start = partial.logits().start;
    data[start..start + 4].copy_from_slice(&(-0.0_f32).to_le_bytes());

    let rows = read_last_rows(&partial, &data).unwrap();
    assert_eq!(rows.len(), 5);
    for (tap, name) in ["000.residual", "013.residual", "027.residual", "final_norm"]
        .into_iter()
        .enumerate()
    {
        assert_eq!(rows[tap].0, name);
        let values = &rows[tap].1;
        assert_eq!(values.len(), POSITIONS * H);
        for (index, &value) in values.iter().enumerate() {
            assert_eq!(value, marker(tap, index / H, index % H));
        }
    }
    let (name, logits) = &rows[4];
    assert_eq!(*name, "logits");
    assert_eq!(logits.len(), VOCAB);
    assert_eq!(logits.capacity(), VOCAB);
    assert_eq!(logits[0].to_bits(), (-0.0_f32).to_bits());
    for (channel, &value) in logits.iter().enumerate().skip(1) {
        assert_eq!(value, marker(4, 2, channel));
    }
    assert!(read_rows(&partial, &data).is_err());
}

#[test]
fn rejects_inactive_writes_and_nonfinite_last_position_logits() {
    let full = layout(POSITIONS, 0);
    let mut data = vec![0; full.bytes()];
    let logits = full.full_logits();
    let last_start = logits.start + (POSITIONS - 1) * VOCAB * size_of::<f32>();
    data[logits.start..last_start].fill(0xff);
    for index in [logits.start, last_start - 1] {
        data[index] = 0;
        assert_eq!(
            read_last_rows(&full, &data),
            Err("logits: overwritten inactive row".into())
        );
        data[index] = 0xff;
    }
    assert!(read_last_rows(&full, &data[..data.len() - 1]).is_err());
    data[logits.end - 4..logits.end].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert_eq!(
        read_last_rows(&full, &data),
        Err(format!(
            "logits: nonfinite at position 2, channel {}",
            VOCAB - 1
        ))
    );
}
