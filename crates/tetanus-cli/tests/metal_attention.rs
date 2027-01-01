use tetanus_cli::metal_attention::{AttentionPlan, AttentionShape};

fn shape(tokens: u32) -> AttentionShape {
    AttentionShape {
        query_tokens: tokens,
        kv_tokens: tokens,
        query_start: 0,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 128,
    }
}

#[test]
fn estimates_dense_ranges_without_sequence_dependent_scratch() {
    for tokens in [1, 127, 128, 129, 512] {
        let plan = AttentionPlan::new(shape(tokens)).unwrap();
        assert_eq!(plan.threadgroups(), tokens * 4);
        assert_eq!(plan.query_bytes(), tokens as usize * 4 * 128 * 4);
        assert_eq!(plan.kv_bytes(), tokens as usize * 2 * 128 * 2);
        assert_eq!(plan.scratch_bytes(), 0);
    }
    let plan = AttentionPlan::new(AttentionShape {
        query_tokens: 1,
        query_start: 128,
        ..shape(129)
    })
    .unwrap();
    assert_eq!(plan.threadgroups(), 4);
    assert_eq!(plan.kv_bytes(), 129 * 2 * 128 * 2);
}

#[test]
fn rejects_invalid_dimensions_groups_prefix_and_index_overflow() {
    let base = shape(129);
    for invalid in [
        shape(0),
        AttentionShape {
            query_heads: 0,
            ..base
        },
        AttentionShape {
            kv_heads: 0,
            ..base
        },
        AttentionShape {
            kv_heads: 3,
            ..base
        },
        AttentionShape {
            query_heads: 1,
            ..base
        },
        AttentionShape {
            head_dim: 0,
            ..base
        },
        AttentionShape {
            head_dim: 257,
            ..base
        },
        AttentionShape {
            query_start: 1,
            ..base
        },
        AttentionShape {
            query_start: u32::MAX,
            ..base
        },
        AttentionShape {
            query_tokens: u32::MAX,
            kv_tokens: u32::MAX,
            ..base
        },
        AttentionShape {
            query_tokens: u32::MAX / 4,
            kv_tokens: u32::MAX,
            ..base
        },
        AttentionShape {
            query_tokens: 1,
            kv_tokens: u32::MAX,
            ..base
        },
    ] {
        assert!(AttentionPlan::new(invalid).is_err(), "{invalid:?}");
    }
}

#[path = "support/attention_calibration.rs"]
mod attention_calibration;
#[path = "support/attention_validation.rs"]
mod attention_validation;

#[cfg(target_os = "macos")]
#[path = "support/metal_error.rs"]
mod metal_error;

#[cfg(target_os = "macos")]
mod physical {
    use std::ptr;

    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_metal::*;
    use tetanus_cli::metal_attention::{AttentionBuffers, BufferBinding, MetalAttention};

    use super::{attention_calibration::*, attention_validation::*, *};

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    struct Gpu {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        attention: MetalAttention,
    }

    impl Gpu {
        fn new() -> Self {
            let device = MTLCreateSystemDefaultDevice().expect("physical Metal device");
            let queue = device.newCommandQueue().unwrap();
            let attention = MetalAttention::new(&device).unwrap();
            Self {
                device,
                queue,
                attention,
            }
        }

        fn buffer(&self, bytes: usize) -> Retained<ProtocolObject<dyn MTLBuffer>> {
            self.device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .unwrap()
        }

        fn run(&self, shape: AttentionShape, q: &[f32], k: &[u16], v: &[u16]) -> Vec<f32> {
            let plan = AttentionPlan::new(shape).unwrap();
            assert_eq!(size_of_val(q), plan.query_bytes());
            assert_eq!(size_of_val(k), plan.kv_bytes());
            assert_eq!(size_of_val(v), plan.kv_bytes());

            // Q and output share one allocation with disjoint nonzero offsets.
            let query_offset = 4;
            let output_offset = query_offset + plan.query_bytes();
            let arena = self.buffer(output_offset + plan.query_bytes());
            let key = self.buffer(plan.kv_bytes());
            let value = self.buffer(plan.kv_bytes());
            // SAFETY: these are fresh CPU-visible buffers, sized above for the copies.
            unsafe {
                ptr::copy_nonoverlapping(
                    q.as_ptr(),
                    arena.contents().add(query_offset).cast().as_ptr(),
                    q.len(),
                );
                ptr::copy_nonoverlapping(k.as_ptr(), key.contents().cast().as_ptr(), k.len());
                ptr::copy_nonoverlapping(v.as_ptr(), value.contents().cast().as_ptr(), v.len());
                // A skipped write must fail the finite-output check.
                ptr::write_bytes(
                    arena.contents().add(output_offset).as_ptr().cast::<u8>(),
                    0xff,
                    plan.query_bytes(),
                );
            }

            let command = self.queue.commandBuffer().unwrap();
            let encoder = command.computeCommandEncoder().unwrap();
            let query = BufferBinding {
                buffer: &arena,
                byte_offset: query_offset,
            };
            let key = BufferBinding {
                buffer: &key,
                byte_offset: 0,
            };
            let value = BufferBinding {
                buffer: &value,
                byte_offset: 0,
            };
            // SAFETY: CPU copies are complete, resources survive command completion,
            // and no other work accesses the buffers. The valid output is disjoint.
            unsafe {
                for (byte_offset, expected) in [
                    (query_offset, "attention output overlaps an input"),
                    (output_offset + 2, "unaligned attention buffer offset"),
                    (
                        output_offset + 4,
                        "attention buffer binding is out of bounds",
                    ),
                    (usize::MAX - 3, "attention buffer binding is out of bounds"),
                ] {
                    let output = BufferBinding {
                        buffer: &arena,
                        byte_offset,
                    };
                    assert_eq!(
                        self.attention.encode(
                            &encoder,
                            plan,
                            AttentionBuffers {
                                query,
                                key,
                                value,
                                output
                            }
                        ),
                        Err(expected)
                    );
                }
                let output = BufferBinding {
                    buffer: &arena,
                    byte_offset: output_offset,
                };
                self.attention
                    .encode(
                        &encoder,
                        plan,
                        AttentionBuffers {
                            query,
                            key,
                            value,
                            output,
                        },
                    )
                    .unwrap();
            }
            encoder.endEncoding();
            command.commit();
            command.waitUntilCompleted();
            assert_eq!(
                command.status(),
                MTLCommandBufferStatus::Completed,
                "{:?}",
                command.error()
            );
            // SAFETY: completion makes the initialized output visible to the CPU.
            let out = unsafe {
                std::slice::from_raw_parts(
                    arena.contents().add(output_offset).cast().as_ptr(),
                    q.len(),
                )
            };
            check_output(out, q.len()).expect("complete finite Metal output");
            out.to_vec()
        }
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn exact_causal_and_chunked_screen() {
        let gpu = Gpu::new();
        for tokens in [1, 127, 128, 129, 512] {
            let mut fixture = ExactFixture::new(tokens);
            let shape = fixture.data.shape;
            let q_stride = (shape.query_heads * shape.head_dim) as usize;
            let Case { q, k, v, .. } = &fixture.data;
            println!(
                "exact {shape:?}, inputs {:016x}",
                input_fingerprint(shape, q, k, v)
            );
            let whole = gpu.run(shape, q, k, v);
            match_bits(&whole, &fixture.expected).expect("exact analytic outputs");

            if tokens > 1 {
                let split = fixture.change_future();
                let Case { q, k, v, .. } = &fixture.data;
                println!(
                    "future changed from token {split}, inputs {:016x}",
                    input_fingerprint(shape, q, k, v)
                );
                let future_changed = gpu.run(shape, q, k, v);
                assert_eq!(
                    check_future_change(&future_changed, &whole, split * q_stride),
                    Ok(()),
                    "causal perturbation at token {split} for length {tokens}"
                );

                for (chunk, rows) in q.chunks(128 * q_stride).enumerate() {
                    let start = chunk * 128;
                    let offset = start * q_stride;
                    let chunk_shape = AttentionShape {
                        query_tokens: (rows.len() / q_stride) as u32,
                        query_start: start as u32,
                        ..shape
                    };
                    let output = gpu.run(chunk_shape, rows, k, v);
                    assert_eq!(
                        match_bits(&output, &future_changed[offset..offset + rows.len()]),
                        Ok(()),
                        "chunk at token {start} differs from the whole prompt of length {tokens}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn floating_point_calibration_screen() {
        use super::metal_error::{Verdict, compare};

        let gpu = Gpu::new();
        for case in mixed_cases().chain(std::iter::once(near_zero_case())) {
            let expected = case.reference();
            if case.label == "near-zero" {
                check_near_zero(&expected);
            }
            let actual = gpu.run(case.shape, &case.q, &case.k, &case.v);
            let stats = compare(&actual, &expected, None).expect("valid finite calibration output");
            assert_eq!(stats.verdict, Verdict::Unchecked);
            let worst = actual
                .iter()
                .zip(&expected)
                .position(|(&actual, &expected)| {
                    (f64::from(actual) - expected).abs() == stats.max_abs
                })
                .expect("maximum error has an index");
            println!(
                "Unchecked {} {:?}, inputs {:016x}, count {}, max abs {} at {}, RMS {}",
                case.label,
                case.shape,
                input_fingerprint(case.shape, &case.q, &case.k, &case.v),
                stats.count,
                stats.max_abs,
                worst,
                stats.rms,
            );
        }
    }
}
