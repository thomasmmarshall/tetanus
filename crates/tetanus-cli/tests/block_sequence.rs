//! Whole-sequence synthetic Qwen3 block dispatch and layout controls.

#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
pub mod block_cache;
#[path = "support/block_sequence.rs"]
pub mod sequence;
#[path = "support/block_sequence_key.rs"]
pub mod sequence_key;

use block::{H, KV};
use sequence::{PARTITIONS, SequenceFixture, SequencePlan, TOKENS, validate};

#[test]
fn all_partitions_use_absolute_positions_and_the_same_capacity() {
    let fixture = SequenceFixture::new();
    for partition in PARTITIONS {
        let mut start = 0;
        let mut input_rows = Vec::new();
        for &tokens in partition {
            let plan = SequencePlan::new(tokens, start, TOKENS.len()).unwrap();
            let end = start + tokens;
            assert_eq!(plan.positions(), start..end);
            let attention = plan.attention().shape();
            assert_eq!(attention.query_start as usize, start);
            assert_eq!(attention.query_tokens as usize, tokens);
            assert_eq!(attention.kv_tokens as usize, end);
            assert_eq!(
                plan.rope().cache_write_bytes(),
                start * KV * 2..end * KV * 2
            );
            let bindings: Vec<_> = fixture.bindings(plan).collect();
            assert_eq!(validate(plan, &bindings), Ok(()));
            let input = bindings
                .iter()
                .find(|binding| binding.name == "input")
                .unwrap();
            let cache = bindings
                .iter()
                .find(|binding| binding.name == "k_cache_f16")
                .unwrap();
            assert_eq!(input.extent, tokens * H * 4);
            assert_eq!(cache.extent, TOKENS.len() * KV * 2);
            input_rows
                .extend_from_slice(&fixture.bytes()[input.offset..input.offset + input.extent]);
            start = end;
        }
        assert_eq!(start, TOKENS.len());
        let (rows, remainder) = input_rows.as_chunks::<{ H * 4 }>();
        assert_eq!(rows.len(), TOKENS.len());
        assert!(remainder.is_empty());
        assert_ne!(rows[0], rows[1]);
        assert_eq!(rows[1], rows[2]);
    }
    assert!(SequencePlan::new(0, 0, 3).is_err());
    assert!(SequencePlan::new(2, 2, 3).is_err());
    assert!(SequencePlan::new(2, usize::MAX, 3).is_err());
}

#[test]
fn rejects_multirow_overlap_short_cache_and_late_alignment_before_dispatch() {
    let fixture = SequenceFixture::new();
    let full = SequencePlan::new(3, 0, 3).unwrap();
    let good: Vec<_> = fixture.bindings(full).collect();

    let mut bindings = good.clone();
    let input = bindings
        .iter()
        .find(|binding| binding.name == "input")
        .unwrap()
        .offset;
    let residual = bindings
        .iter_mut()
        .find(|binding| binding.name == "residual")
        .unwrap();
    residual.offset = input + H * 4;
    assert_eq!(
        validate(full, &bindings),
        Err("input overlaps residual across sequence spans".into())
    );

    let mut bindings = good.clone();
    bindings
        .iter_mut()
        .find(|binding| binding.name == "k_cache_f16")
        .unwrap()
        .offset += 2;
    assert_eq!(
        validate(full, &bindings),
        Err("k_cache_f16: misaligned cache offset".into())
    );

    let mut bindings = good.clone();
    bindings
        .iter_mut()
        .find(|binding| binding.name == "v_cache_f16")
        .unwrap()
        .extent = KV * 2;
    assert_eq!(
        validate(full, &bindings),
        Err("v_cache_f16: extent does not cover whole token rows".into())
    );

    let mut bindings = good;
    let output = bindings
        .iter_mut()
        .find(|binding| binding.name == "residual")
        .unwrap();
    output.offset = usize::MAX - 3;
    output.capacity = usize::MAX;
    assert_eq!(
        validate(full, &bindings),
        Err("residual: sequence span exceeds backing capacity".into())
    );
}

#[test]
fn optional_key_tap_must_be_one_aligned_compact_disjoint_f32_span() {
    let fixture = SequenceFixture::with_key_tap();
    let full = SequencePlan::new(3, 0, 3).unwrap();
    let suffix = SequencePlan::new(2, 1, 3).unwrap();
    let find = |plan| fixture.bindings(plan).find(|b| b.name == "k_rope").unwrap();
    assert_eq!(find(suffix).offset, find(full).offset + KV * 4);
    assert_eq!(find(suffix).extent, 2 * KV * 4);
    let good: Vec<_> = fixture.bindings(full).collect();
    assert_eq!(validate(full, &good), Ok(()));
    let tap = good.iter().position(|b| b.name == "k_rope").unwrap();

    let mut invalid = good.clone();
    invalid[tap].offset += 2;
    assert_eq!(
        validate(full, &invalid),
        Err("k_rope: misaligned F32 tap offset".into())
    );
    let mut invalid = good.clone();
    invalid[tap].extent -= 3 * size_of::<f32>();
    assert_eq!(
        validate(full, &invalid),
        Err("k_rope: wrong compact F32 tap extent or kind".into())
    );
    let norm_offset = good.iter().find(|b| b.name == "k_norm").unwrap().offset;
    let mut invalid = good.clone();
    invalid[tap].offset = norm_offset;
    assert_eq!(
        validate(full, &invalid),
        Err("k_norm overlaps k_rope across sequence spans".into())
    );
    let mut invalid = good;
    let extra = block::block_bindings::Binding {
        buffer: 1,
        ..invalid[tap]
    };
    invalid.push(extra);
    assert_eq!(
        validate(full, &invalid),
        Err("k_rope: duplicate binding".into())
    );
}

#[test]
fn scalar_rotation_and_same_source_cache_use_absolute_chunk_positions() {
    let suffix = SequencePlan::new(1, 1, 3).unwrap();
    let mut keys = [0.0; KV];
    keys[0] = 1.0;
    let rotated = sequence_key::reference_rotation(&keys, suffix);
    assert_eq!(rotated[0], 1.0_f64.cos());
    assert_eq!(rotated[block::D / 2], 1.0_f64.sin());
    assert_ne!(
        rotated,
        sequence_key::reference_rotation(&keys, SequencePlan::new(1, 0, 3).unwrap())
    );

    let compact: Vec<_> = keys.into_iter().flat_map(f32::to_le_bytes).collect();
    let mut cache = vec![0; 3 * KV * 2];
    cache[KV * 2..KV * 2 + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    assert_eq!(
        sequence_key::check_same_source(suffix, &compact, &cache),
        Ok(())
    );
    let wrong_position = SequencePlan::new(1, 0, 3).unwrap();
    assert!(sequence_key::check_same_source(wrong_position, &compact, &cache).is_err());
    cache[KV * 2..KV * 2 + 2].copy_from_slice(&0x4000_u16.to_le_bytes());
    assert!(sequence_key::check_same_source(suffix, &compact, &cache).is_err());
}

#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::*;
    use sequence::metal::{NamedBinding, SequencePipelines};

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    fn run(
        fixture: &SequenceFixture,
        partition: &[usize],
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        pipelines: &SequencePipelines,
    ) -> Vec<u8> {
        let len = fixture.bytes().len();
        let arena = device
            .newBufferWithLength_options(
                len,
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeTracked,
            )
            .expect("sequence arena");
        // SAFETY: this freshly allocated shared buffer is exactly len bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                fixture.bytes().as_ptr(),
                arena.contents().as_ptr().cast(),
                len,
            );
        }
        let command = queue.commandBuffer().expect("command buffer");
        let encoder = command.computeCommandEncoder().expect("serial encoder");
        let mut start = 0;
        for &tokens in partition {
            let plan = SequencePlan::new(tokens, start, TOKENS.len()).unwrap();
            let bindings: Vec<_> = fixture
                .bindings(plan)
                .map(|binding| NamedBinding {
                    name: binding.name,
                    buffer: &arena,
                    offset: binding.offset,
                    extent: binding.extent,
                    packed: binding.packed,
                })
                .collect();
            // SAFETY: the prior chunk populated the visible prefix in this
            // tracked arena on the same serial encoder. Resources stay live.
            unsafe {
                pipelines
                    .encode_named(&encoder, plan, &bindings)
                    .expect("encode chunk");
            }
            start += tokens;
        }
        assert_eq!(start, TOKENS.len());
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert_eq!(
            command.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            command.error()
        );
        // SAFETY: successful completion makes all shared arena writes visible.
        let result =
            unsafe { std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u8>(), len) };
        fixture.check_readback(result).unwrap();
        result.to_vec()
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn partitioned_block_matches_full_prompt() {
        objc2::rc::autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().expect("physical Metal device");
            let queue = device.newCommandQueue().expect("command queue");
            let pipelines = SequencePipelines::new(&device).expect("sequence pipelines");
            let fixture = SequenceFixture::new();
            let full = run(&fixture, PARTITIONS[0], &device, &queue, &pipelines);
            let complete = SequencePlan::new(TOKENS.len(), 0, TOKENS.len()).unwrap();
            for partition in &PARTITIONS[1..] {
                let chunked = run(&fixture, partition, &device, &queue, &pipelines);
                for binding in fixture.bindings(complete) {
                    let span = binding.offset..binding.offset + binding.extent;
                    assert!(
                        full[span.clone()] == chunked[span],
                        "partition {partition:?}: {} differs bitwise from the complete chunk",
                        binding.name
                    );
                }
            }
            eprintln!(
                "exact full-versus-partitioned block checks: {:?}",
                PARTITIONS
            );
        });
    }

    fn tap<'a>(fixture: &SequenceFixture, data: &'a [u8], name: &str) -> &'a [u8] {
        let full = SequencePlan::new(TOKENS.len(), 0, TOKENS.len()).unwrap();
        let binding = fixture.bindings(full).find(|b| b.name == name).unwrap();
        &data[binding.offset..binding.offset + binding.extent]
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn optional_rotated_key_matches_partitions_and_cache_rounding() {
        objc2::rc::autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().expect("physical Metal device");
            let queue = device.newCommandQueue().expect("command queue");
            let pipelines =
                SequencePipelines::new_with_key_tap(&device).expect("traced sequence pipelines");
            let fixture = SequenceFixture::with_key_tap();
            let baseline = SequenceFixture::new();
            let plain = run(&baseline, PARTITIONS[0], &device, &queue, &pipelines);
            let traced = run(&fixture, PARTITIONS[0], &device, &queue, &pipelines);
            let full = SequencePlan::new(TOKENS.len(), 0, TOKENS.len()).unwrap();
            for binding in baseline.bindings(full) {
                assert!(
                    tap(&baseline, &plain, binding.name) == tap(&fixture, &traced, binding.name),
                    "{} changed when K tracing was enabled",
                    binding.name
                );
            }
            for partition in &PARTITIONS[1..] {
                let chunked = run(&fixture, partition, &device, &queue, &pipelines);
                for binding in fixture.bindings(full) {
                    assert!(
                        tap(&fixture, &traced, binding.name)
                            == tap(&fixture, &chunked, binding.name),
                        "{} differs for traced partition {partition:?}",
                        binding.name
                    );
                }
            }

            let stored = tap(&fixture, &traced, "k_cache_f16");
            let rotated_bytes = tap(&fixture, &traced, "k_rope");
            sequence_key::check_same_source(full, rotated_bytes, stored).unwrap();
            let floats = |data: &[u8]| {
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect::<Vec<_>>()
            };
            let normalized = floats(tap(&fixture, &traced, "k_norm"));
            let rotated = floats(rotated_bytes);
            let reference = sequence_key::reference_rotation(&normalized, full);
            assert_eq!(
                &normalized[..KV],
                &rotated[..KV],
                "position-zero K identity"
            );
            assert_ne!(&rotated[KV..2 * KV], &rotated[2 * KV..]);
            for (position, (actual, expected)) in rotated
                .as_chunks::<KV>()
                .0
                .iter()
                .zip(reference.as_chunks::<KV>().0)
                .enumerate()
            {
                let stats = sequence_key::metal_error::compare(actual, expected, None).unwrap();
                assert_eq!(stats.verdict, sequence_key::metal_error::Verdict::Unchecked);
                eprintln!(
                    "F32 k_rope vs F64 position {position}: count={}, max_abs={:.9e}, rms={:.9e}, {:?}",
                    stats.count, stats.max_abs, stats.rms, stats.verdict
                );
            }
        });
    }
}
