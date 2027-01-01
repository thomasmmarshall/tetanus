//! Whole-sequence synthetic Qwen3 block dispatch and layout controls.

#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_sequence.rs"]
pub mod sequence;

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
}
