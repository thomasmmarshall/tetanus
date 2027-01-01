#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/block_chunks.rs"]
mod controls;

use controls::{Chunk, ChunkError, check_append, check_causal_prefix};
use tetanus_cli::metal_rope::{HEAD_DIM, KV_HEADS, QUERY_HEADS};

const IDS: [u32; 3] = [0, 42, 42];
const PARTITIONS: [&[usize]; 4] = [&[3], &[1, 1, 1], &[1, 2], &[2, 1]];
const CAPACITY: usize = 5;
const KV: usize = KV_HEADS * HEAD_DIM;
const Q: usize = QUERY_HEADS * HEAD_DIM;
const CACHE_ROW: usize = KV * 2;

// Disjoint F32 values per head. Repeated IDs have the same projections.
// All fixture operands and prefix means are exactly representable.
fn value(id: u32, head: usize, channel: usize) -> i32 {
    head as i32 + (channel % 3) as i32 + if id == 42 { 3 } else { 0 }
}

fn half_integer(x: i32) -> [u8; 2] {
    // Independent literal encodings for the bounded fixture payload.
    const CODES: [u16; 14] = [
        0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800, 0x4880, 0x4900, 0x4980,
        0x4a00, 0x4a80,
    ];
    CODES[x as usize].to_le_bytes()
}

fn projected_values(ids: &[u32]) -> Vec<u8> {
    ids.iter()
        .flat_map(|&id| {
            (0..KV).flat_map(move |i| (value(id, i / HEAD_DIM, i % HEAD_DIM) as f32).to_le_bytes())
        })
        .collect()
}

// Host-written test bytes, not a claim about the model's nonzero-position
// keys. Distinguish each absolute slot so a shifted append is observable.
fn cache_fixture() -> [Vec<u8>; 2] {
    let mut keys = vec![0xff; CAPACITY * CACHE_ROW];
    let mut values = keys.clone();
    for (position, &id) in IDS.iter().enumerate() {
        for i in 0..KV {
            let offset = position * CACHE_ROW + i * 2;
            keys[offset..offset + 2].copy_from_slice(&half_integer(position as i32 + 1));
            values[offset..offset + 2].copy_from_slice(&half_integer(value(
                id,
                i / HEAD_DIM,
                i % HEAD_DIM,
            )));
        }
    }
    [keys, values]
}

fn views(cache: &[Vec<u8>; 2]) -> [&[u8]; 2] {
    [&cache[0], &cache[1]]
}

// Exact uniform-score attention. Zero Q gives equal weights over the
// selected prefix, independent of K. The test reads the fixture's encoded
// V values in token/head/channel order and sums them as integers.
fn attention(chunk: Chunk, cache: &[Vec<u8>; 2], leak: bool) -> Vec<f32> {
    let shape = chunk.attention().shape();
    let mut output = Vec::new();
    for position in chunk.positions() {
        let visible = if leak {
            shape.kv_tokens as usize
        } else {
            position + 1
        };
        for i in 0..Q {
            let kv_head = i / HEAD_DIM / (QUERY_HEADS / KV_HEADS);
            let channel = i % HEAD_DIM;
            let element = kv_head * HEAD_DIM + channel;
            let sum: i32 = (0..visible)
                .map(|pos| {
                    let byte = pos * CACHE_ROW + element * 2;
                    let code = &cache[1][byte..byte + 2];
                    (0..14)
                        .find(|&x| half_integer(x) == code)
                        .expect("integer half fixture")
                })
                .sum();
            output.push(sum as f32 / visible as f32);
        }
    }
    output
}

#[test]
fn fresh_partitions_preserve_absolute_cache_and_causal_rows() {
    let expected = cache_fixture();
    let full = Chunk::new(3, 0, CAPACITY).unwrap();
    let expected_attention = attention(full, &expected, false);
    // Independent analytical result per row for V offsets [0,3,3].
    for (position, &delta) in [0.0, 1.5, 2.0].iter().enumerate() {
        for i in 0..Q {
            let expected = value(0, i / HEAD_DIM / 2, i % HEAD_DIM) as f32 + delta;
            assert_eq!(expected_attention[position * Q + i], expected);
        }
    }
    for partition in PARTITIONS {
        let mut cache = std::array::from_fn(|_| vec![0xff; CAPACITY * CACHE_ROW]);
        let mut start = 0;
        let mut output = Vec::new();
        for &tokens in partition {
            let before = cache.clone();
            let chunk = Chunk::new(tokens, start, CAPACITY).unwrap();
            let positions = chunk.positions();
            let shape = chunk.attention().shape();
            assert_eq!(positions, start..start + tokens);
            assert_eq!(shape.query_start as usize, start);
            assert_eq!(shape.kv_tokens as usize, start + tokens);
            assert_eq!(chunk.attention().kv_bytes(), (start + tokens) * CACHE_ROW);
            let write = chunk.rope().cache_write_bytes();
            for (actual, wanted) in cache.iter_mut().zip(&expected) {
                actual[write.clone()].copy_from_slice(&wanted[write.clone()]);
            }
            assert_eq!(
                check_append(
                    chunk,
                    views(&before),
                    views(&cache),
                    &projected_values(&IDS[positions])
                ),
                Ok(()),
                "partition {partition:?}, start {start}"
            );
            output.extend(attention(chunk, &cache, false));
            start += tokens;
        }
        assert_eq!(start, IDS.len());
        assert_eq!(cache, expected);
        assert!(
            output
                .iter()
                .map(|x| x.to_bits())
                .eq(expected_attention.iter().map(|x| x.to_bits()))
        );
    }
}

#[test]
fn detects_reset_write_stale_values_and_incomplete_cache() {
    let full = cache_fixture();
    let mut before = full.clone();
    for cache in &mut before {
        cache[CACHE_ROW..].fill(0xff);
    }
    let tail = Chunk::new(2, 1, CAPACITY).unwrap();
    let projected = projected_values(&IDS[1..]);
    let mut reset = before.clone();
    for (cache, expected) in reset.iter_mut().zip(&full) {
        cache.copy_within(0..CACHE_ROW, 2 * CACHE_ROW);
        cache[..2 * CACHE_ROW].copy_from_slice(&expected[CACHE_ROW..3 * CACHE_ROW]);
    }
    assert!(matches!(
        check_append(tail, views(&before), views(&reset), &projected),
        Err(ChunkError::OutsideAppend {
            name: "k_cache_f16",
            ..
        })
    ));
    let mut bad = full.clone();
    bad[0][3 * CACHE_ROW] = 0;
    assert_eq!(
        check_append(tail, views(&before), views(&bad), &projected),
        Err(ChunkError::OutsideAppend {
            name: "k_cache_f16",
            byte: 3 * CACHE_ROW
        })
    );
    bad = full.clone();
    bad[0][2 * CACHE_ROW..][..2].fill(0xff);
    assert_eq!(
        check_append(tail, views(&before), views(&bad), &projected),
        Err(ChunkError::NonFinite {
            name: "k_cache_f16",
            position: 2,
            element: 0
        })
    );
    bad = full.clone();
    bad[1][2 * CACHE_ROW..][..2].copy_from_slice(&half_integer(1));
    assert!(matches!(
        check_append(tail, views(&before), views(&bad), &projected),
        Err(ChunkError::ValueRounding { position: 2, .. })
    ));
    assert!(matches!(
        check_append(
            tail,
            views(&before),
            views(&full),
            &projected[..projected.len() - 1]
        ),
        Err(ChunkError::Length { name: "v", .. })
    ));
}

#[test]
fn catches_a_later_visible_prefix_reused_for_earlier_queries() {
    let full = cache_fixture();
    let mut changed = full.clone();
    // Perturb both K and V at position 2. V adds exactly 3 for one channel
    // in KV head zero, so the two consuming query heads change at position 2.
    changed[0][2 * CACHE_ROW..][..2].copy_from_slice(&half_integer(9));
    changed[1][2 * CACHE_ROW..][..2].copy_from_slice(&half_integer(6));

    for (tokens, start) in [(3, 0), (2, 1)] {
        let chunk = Chunk::new(tokens, start, CAPACITY).unwrap();
        let original = attention(chunk, &full, false);
        let perturbed = attention(chunk, &changed, false);
        let first = 2;
        assert_eq!(
            check_causal_prefix(chunk, &original, &perturbed, first),
            Ok(())
        );
        let final_row = (first - start) * Q;
        assert_eq!(perturbed[final_row] - original[final_row], 1.0);
        let leaking = attention(chunk, &changed, true);
        assert_eq!(
            check_causal_prefix(chunk, &original, &leaking, first),
            Err(ChunkError::CausalMismatch {
                position: start,
                element: 0
            })
        );
    }
    let chunk = Chunk::new(1, 2, CAPACITY).unwrap();
    assert_eq!(
        check_causal_prefix(chunk, &[], &[], 2),
        Err(ChunkError::EmptyCausalPrefix)
    );
}

#[test]
fn rejects_chunks_outside_supported_capacity() {
    for (tokens, start, capacity) in [(0, 0, 5), (1, 5, 5), (2, usize::MAX, 5), (1, 0, 40_961)] {
        assert!(Chunk::new(tokens, start, capacity).is_err());
    }
}
