use std::io::Cursor;

use super::*;

#[test]
fn half_scales_include_subnormal_signed_zero_and_nonfinite_values() {
    let raw_bits = [0x0001_u16, 0x8000, 0x3c00, 0x7c00, 0x7e00];
    let [subnormal, negative_zero, one, infinity, nan] =
        raw_bits.map(|bits| quant::half(bits.to_le_bytes()));
    assert_eq!(subnormal, 2.0_f32.powi(-24));
    assert_eq!(negative_zero.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(one, 1.0);
    assert_eq!(infinity, f32::INFINITY);
    assert!(nan.is_nan());
}

#[test]
fn q4_k_decodes_all_eight_scale_minimum_pairs_and_nibble_positions() {
    let scales = [1_u8, 15, 30, 63, 31, 39, 47, 55];
    let minima = [55, 47, 39, 31, 63, 30, 15, 1];
    let mut block = [0; 144];
    block[..4].copy_from_slice(&[0, 0x38, 0, 0x34]); // d = 1/2, dmin = 1/4
    for group in 0..4 {
        block[4 + group] = scales[group] | ((scales[4 + group] / 16) * 64);
        block[8 + group] = minima[group] | ((minima[4 + group] / 16) * 64);
        block[12 + group] = scales[4 + group] % 16 + (minima[4 + group] % 16) * 16;
    }
    let quant = |group, lane| ((group * 5 + lane * 3) % 16) as u8;
    for pair in 0..4 {
        for lane in 0..32 {
            block[16 + pair * 32 + lane] = quant(pair * 2, lane) + 16 * quant(pair * 2 + 1, lane);
        }
    }
    let expected: Vec<_> = (0..8)
        .flat_map(|group| {
            (0..32).map(move |lane| {
                f64::from(scales[group]) * f64::from(quant(group, lane)) / 2.0
                    - f64::from(minima[group]) / 4.0
            })
        })
        .collect();
    assert_eq!(DType::Q4K.decode(&block, 256), expected);
}

#[test]
fn q6_k_decodes_both_planes_signed_scales_and_half_boundaries() {
    let scales = [
        -128_i8, 1, -60, 2, -17, 3, -4, 4, 5, -6, 7, -8, 9, -10, 11, 127,
    ];
    let mut block = [0; 210];
    for (slot, value) in block[192..208].iter_mut().zip(scales) {
        *slot = value as u8;
    }
    block[208..].copy_from_slice(&[0, 0x34]); // d = 1/4
    let quant = |index| ((index * 13 + index / 32) % 64) as u8;
    for half in 0..2 {
        for lane in 0..32 {
            let codes = [0, 32, 64, 96].map(|offset| quant(half * 128 + offset + lane));
            let [a, b, c, d] = codes.map(|code| code % 16);
            block[half * 64 + lane] = a + 16 * c;
            block[half * 64 + lane + 32] = b + 16 * d;
            let [a, b, c, d] = codes.map(|code| code / 16);
            block[128 + half * 32 + lane] = a + 4 * b + 16 * c + 64 * d;
        }
    }
    let expected: Vec<_> = (0..256)
        .map(|index| f64::from(scales[index / 16]) * (f64::from(quant(index)) - 32.0) / 4.0)
        .collect();
    assert_eq!(DType::Q6K.decode(&block, 256), expected);
}

const SYNTHETIC: Config = Config {
    hidden: 2,
    query_heads: 1,
    kv_heads: 1,
    head_dim: 2,
    intermediate: 1,
    vocab: OUTPUT_TILE_ROWS + 1,
    max_positions: 4,
    rms_epsilon: 1.0,
    rope_theta: 16.0,
};

fn synthetic_gguf(attention_output: &[f32; 4]) -> Vec<u8> {
    let mut directory = Vec::new();
    let mut payload = Vec::new();
    let mut tensor_count = 0_u64;
    let mut tensor = |name: &str, dimensions: &[u64], values: &[f32]| {
        let offset = payload.len().next_multiple_of(32);
        payload.resize(offset, 0);
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        write_string(&mut directory, name);
        directory.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for dimension in dimensions {
            directory.extend_from_slice(&dimension.to_le_bytes());
        }
        directory.extend_from_slice(&0_u32.to_le_bytes()); // F32
        directory.extend_from_slice(&(offset as u64).to_le_bytes());
        tensor_count += 1;
    };
    let shape = [SYNTHETIC.hidden as u64, SYNTHETIC.vocab as u64];
    let embedding: Vec<_> = (0..SYNTHETIC.vocab)
        .flat_map(|row| [row as f32 + 1.0, 0.0])
        .collect();
    let output: Vec<_> = (0..SYNTHETIC.vocab)
        .flat_map(|row| [row as f32 + 3.0, 1.0])
        .collect();
    tensor("token_embd.weight", &shape, &embedding);
    tensor("output.weight", &shape, &output);
    tensor("output_norm.weight", &[2], &[1.0, 1.0]);
    for layer in 0..2 {
        for (name, dimensions, values) in [
            ("attn_norm", &[2][..], &[1.0, 1.0][..]),
            ("attn_q", &[2, 2], &[1.0, 0.0, 0.0, 2.0]),
            ("attn_k", &[2, 2], &[0.0, 0.0, 1.0, 0.0]),
            ("attn_v", &[2, 2], &[1.0, 0.0, 0.0, 0.0]),
            ("attn_q_norm", &[2], &[1.0, 1.0]),
            ("attn_k_norm", &[2], &[1.0, 1.0]),
            ("attn_output", &[2, 2], attention_output),
            ("ffn_norm", &[2], &[1.0, 1.0]),
            ("ffn_gate", &[2, 1], &[0.0; 2]),
            ("ffn_up", &[2, 1], &[0.0; 2]),
            ("ffn_down", &[1, 2], &[0.0; 2]),
        ] {
            tensor(&format!("blk.{layer}.{name}.weight"), dimensions, values);
        }
    }

    let mut file = b"GGUF".to_vec();
    file.extend_from_slice(&3_u32.to_le_bytes());
    file.extend_from_slice(&tensor_count.to_le_bytes());
    file.extend_from_slice(&2_u64.to_le_bytes());
    write_string(&mut file, "general.architecture");
    file.extend_from_slice(&8_u32.to_le_bytes());
    write_string(&mut file, "qwen3");
    write_string(&mut file, "qwen3.attention.layer_norm_rms_epsilon");
    file.extend_from_slice(&6_u32.to_le_bytes());
    file.extend_from_slice(&1.0_f32.to_le_bytes());
    file.extend_from_slice(&directory);
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(payload);
    file
}

fn write_string(data: &mut Vec<u8>, string: &str) {
    data.extend_from_slice(&(string.len() as u64).to_le_bytes());
    data.extend_from_slice(string.as_bytes());
}

#[test]
fn streamed_file_captures_selected_layer_and_uses_explicit_output_across_tile_boundary() {
    let bytes = synthetic_gguf(&[0.0; 4]);
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    assert_eq!(
        header
            .float32_metadata
            .get("qwen3.attention.layer_norm_rms_epsilon"),
        Some(&1.0)
    );
    let last = SYNTHETIC.vocab - 1;
    let trace = run(
        Source::new(Cursor::new(bytes), header),
        &Forward::new(SYNTHETIC),
        2,
        &[0, last],
        &[1],
        None,
    )
    .unwrap();
    assert_eq!(trace.tokens, [0, last]);
    assert_eq!(trace.activations.len(), 7);
    assert_eq!(
        trace.activations["001.residual"],
        [vec![1.0, 0.0], vec![last as f64 + 1.0, 0.0]]
    );
    assert_eq!(
        trace.activations["001.attention"],
        [vec![0.0; 2], vec![0.0; 2]]
    );
    let q_norm = &trace.activations["001.q_norm"];
    let q_rope = &trace.activations["001.q_rope"];
    assert_eq!(q_rope[0], q_norm[0]);
    assert_eq!(
        q_rope[1],
        [q_norm[1][0] * 1.0_f64.cos(), q_norm[1][0] * 1.0_f64.sin()]
    );
    for (i, row) in trace.logits.iter().enumerate() {
        assert_eq!(row.len(), SYNTHETIC.vocab);
        let value = trace.tokens[i] as f64 + 1.0;
        let normalized = value / (value.powi(2) / 2.0 + 1.0).sqrt();
        for (vocab, &logit) in row.iter().enumerate() {
            assert!((logit - (vocab as f64 + 3.0) * normalized).abs() < 1e-12);
        }
    }
}

#[test]
fn row_read_stays_inside_the_named_tensor() {
    let bytes = synthetic_gguf(&[0.0; 4]);
    let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64).unwrap();
    let mut source = Source::new(Cursor::new(bytes), header);
    let shape = [SYNTHETIC.hidden as u64, SYNTHETIC.vocab as u64];
    assert!(
        source
            .read(
                "token_embd.weight",
                &shape,
                SYNTHETIC.vocab..SYNTHETIC.vocab + 1
            )
            .unwrap_err()
            .to_string()
            .contains("invalid GGUF row range")
    );
}

#[test]
fn cached_chunks_match_full_trace_and_restart_with_empty_history() {
    let bytes = synthetic_gguf(&[1.0, 0.0, 0.0, 0.0]);
    let forward = Forward::new(SYNTHETIC);
    let replay = |tokens: &[usize], chunks: Option<&[usize]>| {
        let header = tetanus_gguf::read(Cursor::new(&bytes), bytes.len() as u64).unwrap();
        run(
            Source::new(Cursor::new(&bytes), header),
            &forward,
            2,
            tokens,
            &[0, 1],
            chunks,
        )
        .unwrap()
    };
    let tokens = [0, 3, 0, 5];
    let full = replay(&tokens, None);
    // Repeated ID at a later position must see a different history.
    assert_ne!(
        full.activations["000.attention"][0],
        full.activations["000.attention"][2]
    );
    for chunks in [&[1, 1, 1, 1][..], &[1, 2, 1], &[4]] {
        let cached = replay(&tokens, Some(chunks));
        assert_eq!(cached.tokens, full.tokens);
        assert_eq!(cached.activations, full.activations);
        assert_eq!(cached.logits, full.logits);
    }

    let second = [5, 0, 3];
    let reset = replay(&second, Some(&[2, 1]));
    let fresh = replay(&second, None);
    assert_eq!(reset.tokens, fresh.tokens);
    assert_eq!(reset.activations, fresh.activations);
    assert_eq!(reset.logits, fresh.logits);
}

#[test]
fn chunks_must_partition_input_before_opening_model() {
    for chunks in [&[][..], &[0, 3], &[1, 1], &[1, 3], &[usize::MAX, 1]] {
        let error =
            qwen3_1_7b_cached(Path::new("missing.gguf"), &[0, 1, 2], &[0], chunks).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("must partition"));
    }
}
