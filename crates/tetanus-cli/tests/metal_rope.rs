use tetanus_cli::metal_rope::{HEAD_DIM, KV_HEADS, MAX_POSITIONS, QUERY_HEADS, RopePlan};

const Q_ROW: usize = QUERY_HEADS * HEAD_DIM;
const KV_ROW: usize = KV_HEADS * HEAD_DIM;
const CAPACITY: usize = 5;
const FULL_TAP: (usize, usize) = (3, 0);
const SUFFIX_TAP: (usize, usize) = (2, 1);
const HALF_SENTINEL: u16 = 0xffff;

#[test]
fn append_ranges_match_the_attention_layout() {
    let plan = RopePlan::new(2, 1, CAPACITY).unwrap();
    assert_eq!(plan.positions(), 1..3);
    assert_eq!(plan.query_bytes(), 2 * Q_ROW * 4);
    assert_eq!(plan.kv_input_bytes(), 2 * KV_ROW * 4);
    assert_eq!(plan.cache_bytes(), CAPACITY * KV_ROW * 2);
    assert_eq!(plan.cache_write_bytes(), KV_ROW * 2..3 * KV_ROW * 2);
    assert_eq!(plan.rotary_pairs(), 2 * (Q_ROW + KV_ROW) / 2);
    let attention = tetanus_cli::metal_attention::AttentionPlan::new(
        tetanus_cli::metal_attention::AttentionShape {
            query_tokens: 2,
            query_start: 1,
            kv_tokens: 3,
            query_heads: QUERY_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
        },
    )
    .unwrap();
    assert_eq!(attention.query_bytes(), plan.query_bytes());
    assert_eq!(attention.kv_bytes(), plan.cache_write_bytes().end);

    let max = RopePlan::new(MAX_POSITIONS, 0, MAX_POSITIONS).unwrap();
    assert_eq!(max.cache_write_bytes(), 0..max.cache_bytes());
    assert!(max.rotary_pairs() <= u32::MAX as usize);
    assert!(max.query_bytes() / size_of::<f32>() <= u32::MAX as usize);
    for (tokens, start, capacity) in [
        (0, 0, CAPACITY),
        (1, 0, 0),
        (2, CAPACITY - 1, CAPACITY),
        (1, usize::MAX, CAPACITY),
        (usize::MAX, 1, CAPACITY),
        (1, 0, MAX_POSITIONS + 1),
    ] {
        assert!(RopePlan::new(tokens, start, capacity).is_err());
    }
}

struct Projections {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn fixture(ids: &[u32]) -> Projections {
    let projection = |width, salt| {
        ids.iter()
            .flat_map(|&id| {
                (0..width).map(move |i| {
                    let x = ((i * 11 + (i / 7) + id as usize * 3 + salt) % 35) as i32;
                    (x - 17) as f32 / 16.0
                })
            })
            .collect()
    };
    Projections {
        q: projection(Q_ROW, 5),
        k: projection(KV_ROW, 9),
        v: projection(KV_ROW, 23),
    }
}

// Independent channel-indexed formulation of x*cos + rotate_half(x)*sin.
// This indexes every channel directly instead of computing/copying a pair.
fn reference_projection(input: &[f32], heads: usize, start: usize) -> Vec<f64> {
    input
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let position = start + i / (heads * HEAD_DIM);
            let channel = i % HEAD_DIM;
            let pair = channel % (HEAD_DIM / 2);
            let angle = position as f64 * 10.0_f64.powf(-12.0 * pair as f64 / HEAD_DIM as f64);
            let (sin, cos) = angle.sin_cos();
            let companion = i - channel + (channel + HEAD_DIM / 2) % HEAD_DIM;
            let rotated =
                f64::from(input[companion]) * if channel < HEAD_DIM / 2 { -1.0 } else { 1.0 };
            f64::from(value) * cos + rotated * sin
        })
        .collect()
}

fn from_half(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let fraction = f64::from(bits & 0x03ff) / 1024.0;
    match (bits >> 10) & 31 {
        0 => sign * fraction * 2.0_f64.powi(-14),
        31 if fraction == 0.0 => sign * f64::INFINITY,
        31 => f64::NAN,
        exponent => sign * (1.0 + fraction) * 2.0_f64.powi(i32::from(exponent) - 15),
    }
}

// The fixture range is small. Find the two bounding positive half codes
// in order and use the nearer one, with the even code winning ties.
fn round_half(value: f64) -> u16 {
    let magnitude = value.abs();
    assert!(magnitude <= from_half(0x7bff));
    let mut lower = 0_u16;
    let mut upper = 0x7bff_u16;
    while upper - lower > 1 {
        let mid = lower + (upper - lower) / 2;
        if from_half(mid) < magnitude {
            lower = mid;
        } else {
            upper = mid;
        }
    }
    let below = magnitude - from_half(lower);
    let above = from_half(upper) - magnitude;
    let bits = if below < above || (below == above && lower.is_multiple_of(2)) {
        lower
    } else {
        upper
    };
    bits | if value.is_sign_negative() { 0x8000 } else { 0 }
}

#[test]
fn reference_exposes_reset_positions_wrong_pairing_and_rotated_values() {
    let first = fixture(&[0]);
    let inputs = fixture(&[0, 42, 42]);
    let q = reference_projection(&inputs.q, QUERY_HEADS, 0);
    let k = reference_projection(&inputs.k, KV_HEADS, 0);
    assert!(
        q[..Q_ROW]
            .iter()
            .copied()
            .eq(first.q.iter().copied().map(f64::from))
    );
    assert!(
        k[..KV_ROW]
            .iter()
            .copied()
            .eq(first.k.iter().copied().map(f64::from))
    );

    let suffix = &inputs.q[Q_ROW..];
    let correct = reference_projection(suffix, QUERY_HEADS, 1);
    assert_eq!(&q[Q_ROW..], &correct);
    assert_ne!(correct, reference_projection(suffix, QUERY_HEADS, 0));
    assert_eq!(&suffix[..Q_ROW], &suffix[Q_ROW..]);
    assert_ne!(&correct[..Q_ROW], &correct[Q_ROW..]);

    let (s, c) = 1.0_f64.sin_cos();
    let adjacent = f64::from(suffix[0]) * c - f64::from(suffix[1]) * s;
    assert_ne!(correct[0], adjacent);
    let v = &inputs.v[KV_ROW..];
    let raw: Vec<_> = v.iter().map(|&x| round_half(f64::from(x))).collect();
    let incorrectly_rotated: Vec<_> = reference_projection(v, KV_HEADS, 1)
        .into_iter()
        .map(round_half)
        .collect();
    assert_ne!(raw, incorrectly_rotated);
}

#[test]
fn reference_half_rounding_covers_ties_and_sentinel() {
    assert_eq!(round_half(1.0), 0x3c00);
    assert_eq!(round_half(-1.0), 0xbc00);
    assert_eq!(round_half(1.0 + 1.0 / 2048.0), 0x3c00);
    assert_eq!(round_half(1.0 + 3.0 / 2048.0), 0x3c02);
    assert!(from_half(HALF_SENTINEL).is_nan());
}

fn key_cache_matches_trace(trace: &[f32], cache: &[u16]) -> bool {
    trace.len() == cache.len()
        && trace.iter().zip(cache).all(|(&trace, &stored)| {
            let x = f64::from(trace);
            let stored = from_half(stored);
            x.is_finite()
                && x.abs() <= from_half(0x7bff)
                && stored.is_finite()
                && from_half(round_half(x)) == stored
        })
}

#[test]
fn rotated_key_trace_checks_rounding_without_requiring_a_zero_sign() {
    let trace = [1.0 + 2_f32.powi(-11), -0.0, -1.5];
    assert!(key_cache_matches_trace(&trace, &[0x3c00, 0, 0xbe00]));
    assert!(key_cache_matches_trace(&trace, &[0x3c00, 0x8000, 0xbe00]));
    assert!(!key_cache_matches_trace(&trace, &[0x3c01, 0, 0xbe00]));
    assert!(!key_cache_matches_trace(
        &trace,
        &[0x3c00, 0, HALF_SENTINEL]
    ));
    assert!(!key_cache_matches_trace(&trace[..2], &[0x3c00]));
    assert!(!key_cache_matches_trace(&[f32::NAN], &[0x3c00]));
}

#[test]
fn traced_overlap_probe_requires_a_full_sized_binding() {
    // Validation checks lengths before overlaps. The compact Q output can
    // hold the full F32 K tap even when the F16 cache allocation cannot.
    let full = RopePlan::new(FULL_TAP.0, FULL_TAP.1, CAPACITY).unwrap();
    assert!(full.cache_bytes() < full.kv_input_bytes());
    for (tokens, start) in [FULL_TAP, SUFFIX_TAP] {
        let plan = RopePlan::new(tokens, start, CAPACITY).unwrap();
        assert!(plan.query_bytes() >= plan.kv_input_bytes());
    }
}

#[cfg(target_os = "macos")]
#[path = "support/metal_error.rs"]
mod metal_error;

#[cfg(target_os = "macos")]
mod physical {
    use std::ptr;

    use objc2::{rc::Retained, runtime::ProtocolObject};
    use objc2_metal::*;
    use tetanus_cli::{
        metal_attention::BufferBinding,
        metal_rope::{MetalRope, MetalRopeKeyTap, RopeBuffers},
    };

    use super::{
        metal_error::{Verdict, compare},
        *,
    };

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    type Buffer = ProtocolObject<dyn MTLBuffer>;

    const OFFSET: usize = 4;

    struct Gpu {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        rope: MetalRope,
    }

    impl Gpu {
        fn new() -> Self {
            let device = MTLCreateSystemDefaultDevice().expect("physical Metal device");
            let queue = device.newCommandQueue().unwrap();
            let rope = MetalRope::new(&device).unwrap();
            Self {
                device,
                queue,
                rope,
            }
        }

        fn buffer(&self, bytes: usize) -> Retained<Buffer> {
            let buffer = self
                .device
                .newBufferWithLength_options(bytes + OFFSET, MTLResourceOptions::StorageModeShared)
                .unwrap();
            // SAFETY: The buffer is a fresh, CPU-visible allocation and its
            // entire capacity is reserved for the sentinel and payload.
            unsafe {
                ptr::write_bytes(
                    buffer.contents().as_ptr().cast::<u8>(),
                    0xff,
                    bytes + OFFSET,
                )
            };
            buffer
        }

        fn write_input(&self, input: &[f32]) -> Retained<Buffer> {
            let buffer = self.buffer(size_of_val(input));
            // SAFETY: Fresh aligned shared storage holds exactly the copied
            // number of floats starting at OFFSET, with no commands pending.
            unsafe {
                ptr::copy_nonoverlapping(
                    input.as_ptr(),
                    buffer.contents().add(OFFSET).cast().as_ptr(),
                    input.len(),
                );
            }
            buffer
        }

        fn invoke(
            &self,
            plan: RopePlan,
            input: &Projections,
            key: &Buffer,
            value: &Buffer,
        ) -> Vec<f32> {
            self.invoke_inner(plan, input, key, value, None)
        }

        fn invoke_inner(
            &self,
            plan: RopePlan,
            input: &Projections,
            key: &Buffer,
            value: &Buffer,
            tap: Option<(&MetalRopeKeyTap, &Buffer)>,
        ) -> Vec<f32> {
            let q_norm = self.write_input(&input.q);
            let k_norm = self.write_input(&input.k);
            let v = self.write_input(&input.v);
            let q_rope = self.buffer(plan.query_bytes());
            let binding = |buffer| BufferBinding {
                buffer,
                byte_offset: OFFSET,
            };
            let make_bindings = |q_out, v_cache| RopeBuffers {
                q_norm: binding(&q_norm),
                k_norm: binding(&k_norm),
                value: binding(&v),
                q_rope: binding(q_out),
                key_cache: binding(key),
                value_cache: binding(v_cache),
            };
            let command = self.queue.commandBuffer().unwrap();
            let encoder = command.computeCommandEncoder().unwrap();
            // SAFETY: These initialized shared buffers are retained until
            // completion. Earlier calls are complete. Invalid same-object
            // overlaps and undersized allocations must be rejected up front.
            unsafe {
                if let Some((traced, output)) = tap {
                    let short = self.buffer(plan.kv_input_bytes() - 4);
                    let buffers = || make_bindings(&q_rope, value);
                    for (invalid, expected) in [
                        (
                            binding(&short),
                            "Qwen3 RoPE buffer binding is out of bounds",
                        ),
                        (
                            binding(&k_norm),
                            "Qwen3 RoPE output overlaps another binding",
                        ),
                        (
                            binding(&q_rope),
                            "Qwen3 RoPE output overlaps another binding",
                        ),
                        (
                            BufferBinding {
                                buffer: output,
                                byte_offset: OFFSET + 2,
                            },
                            "unaligned Qwen3 RoPE buffer offset",
                        ),
                    ] {
                        assert_eq!(
                            traced.encode(&encoder, plan, buffers(), invalid),
                            Err(expected)
                        );
                    }
                    traced
                        .encode(&encoder, plan, buffers(), binding(output))
                        .unwrap();
                } else {
                    assert_eq!(
                        self.rope
                            .encode(&encoder, plan, make_bindings(&q_norm, value)),
                        Err("Qwen3 RoPE output overlaps another binding")
                    );
                    assert_eq!(
                        self.rope
                            .encode(&encoder, plan, make_bindings(&q_rope, key)),
                        Err("Qwen3 RoPE output overlaps another binding")
                    );
                    let short = self.buffer(plan.cache_bytes() - 2);
                    assert_eq!(
                        self.rope
                            .encode(&encoder, plan, make_bindings(&q_rope, &short)),
                        Err("Qwen3 RoPE buffer binding is out of bounds")
                    );
                    self.rope
                        .encode(&encoder, plan, make_bindings(&q_rope, value))
                        .unwrap();
                }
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
            // SAFETY: The command has finished writing the shared buffer.
            let result = unsafe { read_buffer::<f32>(&q_rope) };
            assert!(result.iter().all(|x| x.is_finite()));
            result
        }
    }

    /// The caller ensures the buffer is shared, complete, and holds elements
    /// of T throughout the payload after OFFSET.
    unsafe fn read_buffer<T: Copy>(buffer: &Buffer) -> Vec<T> {
        // SAFETY: The caller guarantees completion, alignment, and valid data.
        unsafe {
            let pointer = buffer.contents().add(OFFSET).cast::<T>().as_ptr();
            std::slice::from_raw_parts(pointer, (buffer.length() - OFFSET) / size_of::<T>())
                .to_vec()
        }
    }

    fn report(label: &str, actual: &[f32], expected: &[f64]) {
        let stats = compare(actual, expected, None).expect("complete finite RoPE output");
        assert_eq!(stats.verdict, Verdict::Unchecked);
        let index = actual
            .iter()
            .zip(expected)
            .position(|(&a, &e)| (f64::from(a) - e).abs() == stats.max_abs)
            .unwrap();
        println!(
            "{label} Unchecked count {}, max abs {} at {}, RMS {}",
            stats.count, stats.max_abs, index, stats.rms
        );
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn qwen3_rope_and_cache_screen() {
        let gpu = Gpu::new();
        let first = fixture(&[0]);
        let suffix = fixture(&[42, 42]);
        let whole = fixture(&[0, 42, 42]);

        let plan = RopePlan::new(3, 0, CAPACITY).unwrap();
        let full_key = gpu.buffer(plan.cache_bytes());
        let full_value = gpu.buffer(plan.cache_bytes());
        let full_q = gpu.invoke(plan, &whole, &full_key, &full_value);
        let key = gpu.buffer(plan.cache_bytes());
        let value = gpu.buffer(plan.cache_bytes());
        let q0 = gpu.invoke(RopePlan::new(1, 0, CAPACITY).unwrap(), &first, &key, &value);

        // SAFETY: Shared F16 cache contents are complete and aligned.
        let k0 = unsafe { read_buffer::<u16>(&key) };
        let v0 = unsafe { read_buffer::<u16>(&value) };
        assert!(
            k0[KV_ROW..]
                .iter()
                .chain(&v0[KV_ROW..])
                .all(|&bits| bits == HALF_SENTINEL)
        );
        assert_eq!(q0, first.q);
        assert!(
            k0[..KV_ROW]
                .iter()
                .copied()
                .eq(first.k.iter().map(|&x| round_half(f64::from(x))))
        );
        assert!(
            v0[..KV_ROW]
                .iter()
                .copied()
                .eq(first.v.iter().map(|&x| round_half(f64::from(x))))
        );

        let q_suffix = gpu.invoke(
            RopePlan::new(2, 1, CAPACITY).unwrap(),
            &suffix,
            &key,
            &value,
        );
        // SAFETY: All commands writing these four shared F16 caches completed.
        let (k, v, k_full, v_full) = unsafe {
            (
                read_buffer::<u16>(&key),
                read_buffer::<u16>(&value),
                read_buffer::<u16>(&full_key),
                read_buffer::<u16>(&full_value),
            )
        };
        assert!(
            full_q
                .iter()
                .map(|x| x.to_bits())
                .eq(q0.iter().chain(&q_suffix).map(|x| x.to_bits()))
        );
        assert_eq!(k, k_full);
        assert_eq!(v, v_full);
        assert_eq!(k[..KV_ROW], k0[..KV_ROW]);
        assert_eq!(v[..KV_ROW], v0[..KV_ROW]);
        assert!(
            k[3 * KV_ROW..]
                .iter()
                .chain(&v[3 * KV_ROW..])
                .all(|&bits| bits == HALF_SENTINEL)
        );
        assert!(
            v[..3 * KV_ROW]
                .iter()
                .copied()
                .eq(whole.v.iter().map(|&x| round_half(f64::from(x))))
        );

        let q_reference = reference_projection(&whole.q, QUERY_HEADS, 0);
        let k_reference = reference_projection(&whole.k, KV_HEADS, 0);
        let k_decoded: Vec<_> = k[..3 * KV_ROW]
            .iter()
            .map(|&x| from_half(x) as f32)
            .collect();
        let k_after_round: Vec<_> = k_reference
            .iter()
            .map(|&x| from_half(round_half(x)))
            .collect();
        report("q_rope F32 vs F64", &full_q, &q_reference);
        report("k_cache F16 vs F64 k_rope", &k_decoded, &k_reference);
        report(
            "k_cache F16 vs independently rounded F16",
            &k_decoded,
            &k_after_round,
        );
    }

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn qwen3_key_tap_matches_cache_and_preserves_untapped_results() {
        let gpu = Gpu::new();
        let traced = MetalRopeKeyTap::new(&gpu.device).unwrap();
        let whole = fixture(&[0, 42, 42]);
        let full = RopePlan::new(FULL_TAP.0, FULL_TAP.1, CAPACITY).unwrap();
        let key = gpu.buffer(full.cache_bytes());
        let value = gpu.buffer(full.cache_bytes());
        let expected_q = gpu.invoke(full, &whole, &key, &value);

        let key_with_tap = gpu.buffer(full.cache_bytes());
        let value_with_tap = gpu.buffer(full.cache_bytes());
        let tap = gpu.buffer(full.kv_input_bytes() + size_of::<f32>());
        let actual_q = gpu.invoke_inner(
            full,
            &whole,
            &key_with_tap,
            &value_with_tap,
            Some((&traced, &tap)),
        );
        // SAFETY: All commands accessing these shared outputs completed.
        let (tapped_k, cached_k, cached_v, key_no_tap, value_no_tap) = unsafe {
            (
                read_buffer::<f32>(&tap),
                read_buffer::<u16>(&key_with_tap),
                read_buffer::<u16>(&value_with_tap),
                read_buffer::<u16>(&key),
                read_buffer::<u16>(&value),
            )
        };
        assert!(
            actual_q
                .iter()
                .map(|x| x.to_bits())
                .eq(expected_q.iter().map(|x| x.to_bits()))
        );
        assert_eq!(cached_k, key_no_tap);
        assert_eq!(cached_v, value_no_tap);
        assert_eq!(tapped_k[3 * KV_ROW].to_bits(), u32::MAX);
        assert_eq!(tapped_k[..KV_ROW], whole.k[..KV_ROW]);
        assert!(key_cache_matches_trace(
            &tapped_k[..3 * KV_ROW],
            &cached_k[..3 * KV_ROW]
        ));
        assert_ne!(
            tapped_k[KV_ROW..2 * KV_ROW],
            tapped_k[2 * KV_ROW..3 * KV_ROW]
        );

        let suffix = fixture(&[42, 42]);
        let suffix_plan = RopePlan::new(SUFFIX_TAP.0, SUFFIX_TAP.1, CAPACITY).unwrap();
        let tap_suffix = gpu.buffer(suffix_plan.kv_input_bytes() + size_of::<f32>());
        let q_suffix = gpu.invoke_inner(
            suffix_plan,
            &suffix,
            &key_with_tap,
            &value_with_tap,
            Some((&traced, &tap_suffix)),
        );
        // SAFETY: The suffix command has finished writing both shared outputs.
        let (compact, after) = unsafe {
            (
                read_buffer::<f32>(&tap_suffix),
                read_buffer::<u16>(&key_with_tap),
            )
        };
        assert!(
            q_suffix
                .iter()
                .map(|x| x.to_bits())
                .eq(expected_q[Q_ROW..].iter().map(|x| x.to_bits()))
        );
        assert_eq!(after, cached_k);
        assert_eq!(compact[2 * KV_ROW].to_bits(), u32::MAX);
        assert!(
            compact[..2 * KV_ROW]
                .iter()
                .map(|x| x.to_bits())
                .eq(tapped_k[KV_ROW..3 * KV_ROW].iter().map(|x| x.to_bits()))
        );
        assert!(key_cache_matches_trace(
            &compact[..2 * KV_ROW],
            &after[KV_ROW..3 * KV_ROW]
        ));
    }
}
