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

#[cfg(target_os = "macos")]
mod physical {
    use std::ptr;

    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_metal::*;
    use tetanus_cli::metal_attention::{AttentionBuffers, BufferBinding, MetalAttention};

    use super::*;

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
            assert!(out.iter().all(|value: &f32| value.is_finite()));
            out.to_vec()
        }
    }

    fn exact_half(value: f64) -> u16 {
        match value {
            -2.0 => 0xc000,
            -1.0 => 0xbc00,
            -0.5 => 0xb800,
            -0.25 => 0xb400,
            0.0 => 0,
            0.25 => 0x3400,
            0.5 => 0x3800,
            1.0 => 0x3c00,
            2.0 => 0x4000,
            16.0 => 0x4c00,
            _ => panic!("fixture value lacks a literal half encoding"),
        }
    }

    fn input_fingerprint(shape: AttentionShape, q: &[f32], k: &[u16], v: &[u16]) -> u64 {
        let shape_bytes = [
            shape.query_tokens,
            shape.kv_tokens,
            shape.query_start,
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
        ]
        .into_iter()
        .flat_map(u32::to_le_bytes);
        let q_bytes = q.iter().flat_map(|value| value.to_le_bytes());
        let kv_bytes = k.iter().chain(v).flat_map(|value| value.to_le_bytes());
        shape_bytes
            .chain(q_bytes)
            .chain(kv_bytes)
            .fold(0xcbf29ce484222325, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            })
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn exact_causal_and_chunked_screen() {
        let gpu = Gpu::new();
        for tokens in [1, 127, 128, 129, 512] {
            let shape = shape(tokens);
            let q_stride = (shape.query_heads * shape.head_dim) as usize;
            let kv_stride = (shape.kv_heads * shape.head_dim) as usize;
            let q: Vec<_> = (0..tokens as usize * q_stride)
                .map(|i| {
                    if i.is_multiple_of(shape.head_dim as usize) {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut k = vec![0; tokens as usize * kv_stride];
            let head_row: Vec<_> = (0..kv_stride)
                .map(|i| {
                    if i < shape.head_dim as usize {
                        -0.25
                    } else {
                        2.0
                    }
                })
                .collect();
            let mut v = head_row
                .iter()
                .copied()
                .map(exact_half)
                .collect::<Vec<_>>()
                .repeat(tokens as usize);
            let expected: Vec<f32> = [-0.25, -0.25, 2.0, 2.0]
                .into_iter()
                .flat_map(|value| std::iter::repeat_n(value, shape.head_dim as usize))
                .collect::<Vec<_>>()
                .repeat(tokens as usize);

            println!(
                "exact {shape:?}, inputs {:016x}",
                input_fingerprint(shape, &q, &k, &v)
            );
            let whole = gpu.run(shape, &q, &k, &v);
            assert_eq!(whole, expected);

            if tokens > 1 {
                let split = (tokens as usize / 2).min(128);
                k[split * kv_stride..].fill(exact_half(-2.0));
                v[split * kv_stride..].fill(exact_half(16.0));
                println!(
                    "future changed from token {split}, inputs {:016x}",
                    input_fingerprint(shape, &q, &k, &v)
                );
                let future_changed = gpu.run(shape, &q, &k, &v);
                assert!(
                    whole[..split * q_stride]
                        .iter()
                        .map(|value| value.to_bits())
                        .eq(future_changed[..split * q_stride]
                            .iter()
                            .map(|value| value.to_bits())),
                    "future K/V affected outputs before token {split} for length {tokens}"
                );
                assert!(
                    future_changed[split * q_stride..]
                        .iter()
                        .zip(&whole[split * q_stride..])
                        .all(|(a, b)| a > b)
                );

                // Use the position-sensitive KV fixture here. Constant values
                // would give the same result for an incorrectly shortened prefix.
                for (chunk, rows) in q.chunks(128 * q_stride).enumerate() {
                    let start = chunk * 128;
                    let offset = start * q_stride;
                    let chunk_shape = AttentionShape {
                        query_tokens: (rows.len() / q_stride) as u32,
                        query_start: start as u32,
                        ..shape
                    };
                    let chunk_output = gpu.run(chunk_shape, rows, &k, &v);
                    assert!(
                        chunk_output
                            .iter()
                            .map(|value| value.to_bits())
                            .eq(future_changed[offset..offset + rows.len()]
                                .iter()
                                .map(|value| value.to_bits())),
                        "chunk at token {start} differs from the whole prompt of length {tokens}"
                    );
                }
            }
        }
    }

    // Independent explicit matrix rows and two-pass normalization in f64.
    fn reference(shape: AttentionShape, q: &[f32], keys: &[f64], values: &[f64]) -> Vec<f64> {
        let dim = shape.head_dim as usize;
        let q_heads = shape.query_heads as usize;
        let kv_heads = shape.kv_heads as usize;
        let mut output = Vec::with_capacity(q.len());
        for (query, query_heads) in q.chunks_exact(q_heads * dim).enumerate() {
            let visible = shape.query_start as usize + query + 1;
            for (head, q) in query_heads.chunks_exact(dim).enumerate() {
                let kv_head = head * kv_heads / q_heads;
                let keys = keys.chunks_exact(kv_heads * dim).take(visible);
                let scores: Vec<f64> = keys
                    .map(|token| {
                        q.iter()
                            .zip(&token[kv_head * dim..][..dim])
                            .map(|(&q, &k)| f64::from(q) * k)
                            .sum::<f64>()
                            / (dim as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores
                    .into_iter()
                    .map(|score| (score - max).exp())
                    .collect();
                let sum: f64 = weights.iter().sum();
                for channel in 0..dim {
                    output.push(
                        weights
                            .iter()
                            .zip(values.chunks_exact(kv_heads * dim))
                            .map(|(weight, token)| (weight / sum) * token[kv_head * dim + channel])
                            .sum(),
                    );
                }
            }
        }
        output
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn floating_point_calibration_screen() {
        let gpu = Gpu::new();
        let lut = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0];
        for dim in [1, 31, 32, 33, 128, 256] {
            let shape = AttentionShape {
                query_start: 125,
                query_tokens: 4,
                kv_heads: if dim == 31 { 4 } else { 2 },
                head_dim: dim,
                ..shape(129)
            };
            let plan = AttentionPlan::new(shape).unwrap();
            let q: Vec<_> = (0..plan.query_bytes() / 4)
                .map(|i| lut[(i * 5 + i / 7) % 9] as f32 * if i % 3 == 0 { 64.0 } else { 0.015625 })
                .collect();
            let key: Vec<_> = (0..plan.kv_bytes() / 2)
                .map(|i| lut[(i * 7 + i / 5 + 1) % 9])
                .collect();
            let value: Vec<_> = (0..plan.kv_bytes() / 2)
                .map(|i| lut[(i * 4 + i / 11 + 2) % 9])
                .collect();
            let k = key.iter().copied().map(exact_half).collect::<Vec<_>>();
            let v = value.iter().copied().map(exact_half).collect::<Vec<_>>();

            let expected = reference(shape, &q, &key, &value);
            let actual = gpu.run(shape, &q, &k, &v);
            let mut max_error = (0, 0.0);
            let mut squared_error = 0.0;
            for (i, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
                let error = (f64::from(actual) - expected).abs();
                squared_error += error * error;
                if error > max_error.1 {
                    max_error = (i, error);
                }
            }
            println!(
                "Unchecked {shape:?}, inputs {:016x}, count {}, max abs {} at {}, RMS {}",
                input_fingerprint(shape, &q, &k, &v),
                actual.len(),
                max_error.1,
                max_error.0,
                (squared_error / actual.len() as f64).sqrt(),
            );
        }
    }
}
