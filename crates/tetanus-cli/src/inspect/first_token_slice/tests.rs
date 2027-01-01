use super::*;
use tetanus_gguf::Tensor;
use tetanus_reference::{Config, LayerWeights, Model, Weights};

const HIDDEN: usize = 256;
const VOCAB: usize = 43;
const INTERMEDIATE: usize = 5;
const EPSILON: f64 = 0.5;

fn weights(layer: usize) -> LayerWeights {
    let coefficient = |width, salt| {
        (0..width)
            .map(|index| {
                f64::from(((index * 7 + index / 11 + salt + layer * 3) % 17) as i32 - 8) / 64.
            })
            .collect()
    };
    LayerWeights {
        attention_norm: vec![1.0; HIDDEN],
        query: coefficient(8 * HIDDEN, 1),
        key: coefficient(4 * HIDDEN, 2),
        value: coefficient(4 * HIDDEN, 3),
        query_norm: vec![1.0, 0.75],
        key_norm: vec![0.875, 1.0],
        output: coefficient(HIDDEN * 8, 4),
        mlp_norm: vec![0.875; HIDDEN],
        gate: coefficient(INTERMEDIATE * HIDDEN, 5),
        up: coefficient(INTERMEDIATE * HIDDEN, 6),
        down: coefficient(HIDDEN * INTERMEDIATE, 7),
    }
}

fn embedding() -> Vec<f64> {
    (0..VOCAB)
        .flat_map(|row| (0..HIDDEN).map(move |lane| ((lane % 32 + row * 3) % 13) as f64 / 64.))
        .collect()
}

fn gain() -> Vec<f64> {
    (0..HIDDEN)
        .map(|lane| 0.75 + (lane % 5) as f64 / 16.)
        .collect()
}

fn fixture() -> (Vec<u8>, Header) {
    let mut file = Vec::new();
    let mut tensors = Vec::new();
    let mut push = |name: String, dimensions: &[usize], kind, block, block_bytes, bytes: &[u8]| {
        let start = file.len().next_multiple_of(32);
        file.resize(start, 0);
        file.extend_from_slice(bytes);
        tensors.push(Tensor {
            name,
            dimensions: dimensions.iter().map(|&dim| dim as u64).collect(),
            dtype: kind,
            elements: dimensions.iter().product::<usize>() as u64,
            bytes: bytes.len() as u64,
            offset: start as u64,
            block_elements: block,
            block_bytes,
        });
    };
    let mut packed = Vec::new();
    for row in 0..VOCAB {
        packed.extend([0x00, 0x24, 0, 0]); // d = 1/64, dmin = 0.
        packed.extend([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
        packed.extend((0..128).map(|lane| {
            let q = ((lane % 32 + row * 3) % 13) as u8;
            q | (q << 4)
        }));
    }
    push(
        "token_embd.weight".into(),
        &[HIDDEN, VOCAB],
        "Q4_K",
        256,
        144,
        &packed,
    );
    let mut float = |name: String, shape: &[usize], values: Vec<f64>| {
        let bytes: Vec<_> = values
            .into_iter()
            .flat_map(|value| (value as f32).to_le_bytes())
            .collect();
        push(name, shape, "F32", 1, 4, &bytes);
    };
    float("output_norm.weight".into(), &[HIDDEN], gain());
    for layer in 0..2 {
        let w = weights(layer);
        for (role, shape, values) in [
            ("attn_norm", &[HIDDEN][..], w.attention_norm),
            ("attn_q", &[HIDDEN, 8], w.query),
            ("attn_k", &[HIDDEN, 4], w.key),
            ("attn_v", &[HIDDEN, 4], w.value),
            ("attn_q_norm", &[2], w.query_norm),
            ("attn_k_norm", &[2], w.key_norm),
            ("attn_output", &[8, HIDDEN], w.output),
            ("ffn_norm", &[HIDDEN], w.mlp_norm),
            ("ffn_gate", &[HIDDEN, INTERMEDIATE], w.gate),
            ("ffn_up", &[HIDDEN, INTERMEDIATE], w.up),
            ("ffn_down", &[INTERMEDIATE, HIDDEN], w.down),
        ] {
            float(format!("blk.{layer}.{role}.weight"), shape, values);
        }
    }
    // Deliberately reverse directory order while leaving the data intact.
    tensors.reverse();
    let header = Header {
        architecture: "qwen3".into(),
        block_count: Some(2),
        expert_count: None,
        expert_used_count: None,
        expert_shared_count: None,
        directory_end: 0,
        data_offset: 0,
        tensors,
        integer_metadata: [
            ("block_count", 2),
            ("context_length", 4),
            ("embedding_length", HIDDEN as u64),
            ("feed_forward_length", INTERMEDIATE as u64),
            ("attention.key_length", 2),
            ("attention.value_length", 2),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("rope.dimension_count", 2),
        ]
        .map(|(key, value)| (format!("qwen3.{key}"), value))
        .into(),
        float32_metadata: [
            (
                "qwen3.attention.layer_norm_rms_epsilon".into(),
                EPSILON as f32,
            ),
            ("qwen3.rope.freq_base".into(), 16.0),
        ]
        .into(),
    };
    (file, header)
}

fn oracle(rows: Vec<f64>, vocabulary: usize, layers: usize, final_norm: Vec<f64>) -> Vec<f64> {
    Model::new(
        Config {
            hidden: HIDDEN,
            query_heads: 4,
            kv_heads: 2,
            head_dim: 2,
            intermediate: INTERMEDIATE,
            vocab: vocabulary,
            max_positions: 4,
            rms_epsilon: EPSILON,
            rope_theta: 16.0,
        },
        Weights {
            embedding: rows,
            layers: (0..layers).map(weights).collect(),
            final_norm,
        },
    )
    .unwrap()
    .full_sequence(&[0])
    .unwrap()
    .remove(0)
}

fn close(candidate: &[f32], reference: &[f64], name: &str) {
    assert_eq!(candidate.len(), reference.len());
    for (index, (&actual, &expected)) in candidate.iter().zip(reference).enumerate() {
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= 2e-5 + 4e-4 * expected.abs(),
            "{name}[{index}]: {actual} vs {expected}"
        );
    }
}

#[test]
fn packed_first_token_matches_independent_f64_model_and_starts_fresh() {
    let (file, header) = fixture();
    let mut residuals = Vec::new();
    let mut normalized = Vec::new();
    let logits = run(&file, &header, |tap| match tap {
        Tap::Residual(layer, state) => {
            assert_eq!(layer, residuals.len());
            residuals.push(state.to_vec());
        }
        Tap::FinalNorm(state) => normalized = state.to_vec(),
    })
    .unwrap();
    assert_eq!(residuals.len(), 2);
    let expected = oracle(embedding(), VOCAB, 2, gain());
    close(&logits, &expected, "logits");
    assert_eq!(logits, run(&file, &header, |_| {}).unwrap());

    // Extra identity rows expose the independent model's final hidden vector
    // through its tied output without changing the embedding for token zero.
    let mut probe_rows = embedding()[..HIDDEN].to_vec();
    probe_rows.extend(
        (0..HIDDEN).flat_map(|row| (0..HIDDEN).map(move |column| f64::from(row == column))),
    );
    for (index, state) in residuals.iter().enumerate() {
        let probe = oracle(probe_rows.clone(), HIDDEN + 1, index + 1, vec![1.0; HIDDEN]);
        let unit_gain = &probe[1..];
        let mean_square = unit_gain.iter().map(|value| value * value).sum::<f64>() / HIDDEN as f64;
        let rms = (EPSILON / (1.0 - mean_square)).sqrt();
        let raw: Vec<_> = unit_gain.iter().map(|value| value * rms).collect();
        close(state, &raw, "layer residual");
    }
    let probe = oracle(probe_rows, HIDDEN + 1, 2, gain());
    close(&normalized, &probe[1..], "final normalization");
}

#[test]
fn first_token_rejects_truncated_rows_and_nonfinite_query_weights() {
    let (mut file, header) = fixture();
    let truncated = &file[..file.len() - 1];
    assert!(
        run(truncated, &header, |_| panic!(
            "invalid storage reached a layer tap"
        ))
        .is_err()
    );

    let query = header
        .tensors
        .iter()
        .find(|tensor| tensor.name == "blk.0.attn_q.weight")
        .unwrap();
    let offset = query.offset as usize;
    file[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    let result = run(&file, &header, |_| {
        panic!("invalid query reached a layer tap")
    });
    assert_eq!(
        result.unwrap_err().to_string(),
        "non-finite first-token projection"
    );
}

#[test]
fn block_zero_reports_independent_value_and_position_zero_taps() {
    let (mut file, header) = fixture();
    let mut residual = Vec::new();
    run(&file, &header, |tap| {
        if let Tap::Residual(0, state) = tap {
            residual = state.to_vec();
        }
    })
    .unwrap();

    // An invalid coefficient in layer 1 must not be evaluated by the slice.
    let later_query = header
        .tensors
        .iter()
        .find(|tensor| tensor.name == "blk.1.attn_q.weight")
        .unwrap()
        .offset as usize;
    file[later_query..later_query + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(run(&file, &header, |_| {}).is_err());
    let taps = block_zero(&file, &header).unwrap();
    let [
        ("q_norm", query),
        ("k_norm", key),
        ("q_rope", query_rope),
        ("k_rope", key_rope),
        ("v", value),
        ("k_cache", key_cache),
        ("v_cache", value_cache),
        ("attention", attention),
        ("residual", block_residual),
    ] = taps.as_slice()
    else {
        panic!("unexpected block-zero tap contract");
    };

    // Compute the F64 projection independently from the synthetic coefficients.
    let embeddings = embedding();
    let x = &embeddings[..HIDDEN];
    let rms = (x.iter().map(|item| item * item).sum::<f64>() / HIDDEN as f64 + EPSILON).sqrt();
    let block = weights(0);
    let projection = |matrix: &[f64]| {
        matrix
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| row.iter().zip(x).map(|(w, x)| w * x / rms).sum::<f64>())
            .collect::<Vec<_>>()
    };
    let normalized = |matrix: &[f64], gain: &[f64]| {
        projection(matrix)
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|head| {
                let rms = ((head[0] * head[0] + head[1] * head[1]) / 2. + EPSILON).sqrt();
                [head[0] * gain[0] / rms, head[1] * gain[1] / rms]
            })
            .collect::<Vec<_>>()
    };
    close(
        query,
        &normalized(&block.query, &block.query_norm),
        "q_norm",
    );
    close(key, &normalized(&block.key, &block.key_norm), "k_norm");
    close(value, &projection(&block.value), "v");
    assert_eq!(query_rope, query);
    assert_eq!(key_rope, key);

    let rounded = |values: &[f32]| {
        values
            .iter()
            .map(|&x| decode_value(encode_cache_value(x).unwrap()).unwrap())
            .collect::<Vec<_>>()
    };
    assert_ne!(value, value_cache);
    assert_eq!(key_cache, &rounded(key_rope));
    assert_eq!(value_cache, &rounded(value));
    assert_ne!(value_cache[..2], value_cache[2..]);
    assert_eq!(
        attention,
        &[
            value_cache[0],
            value_cache[1],
            value_cache[0],
            value_cache[1],
            value_cache[2],
            value_cache[3],
            value_cache[2],
            value_cache[3],
        ]
    );
    assert_eq!(block_residual, &residual);
}

#[test]
fn sequence_preserves_prefix_and_matches_explicit_f64_causal_attention() {
    let (file, header) = fixture();
    let taps = sequence(&file, &header, &[3]).unwrap();
    for chunks in [&[1, 1, 1][..], &[1, 2], &[2, 1]] {
        let streamed = sequence(&file, &header, chunks).unwrap();
        assert_eq!(streamed, taps);
    }
    for chunks in [&[][..], &[0, 3], &[1], &[usize::MAX, 4]] {
        assert!(sequence(&file, &header, chunks).is_err());
    }
    for ((name, data), (first_name, first)) in taps.iter().zip(block_zero(&file, &header).unwrap())
    {
        assert_eq!(*name, first_name);
        assert_eq!(data.len(), 3 * first.len());
        assert_eq!(data[..first.len()], first);
    }
    // The synthetic model has two channels per head and two queries per KV head.
    let get = |name| &taps.iter().find(|(n, _)| *n == name).unwrap().1;
    for (norm, rotated, width) in [("q_norm", "q_rope", 8), ("k_norm", "k_rope", 4)] {
        for t in 1..3 {
            let (s, c) = (t as f64).sin_cos();
            for offset in (t * width..(t + 1) * width).step_by(2) {
                let a = f64::from(get(norm)[offset]);
                let b = f64::from(get(norm)[offset + 1]);
                close(
                    &get(rotated)[offset..offset + 2],
                    &[a * c - b * s, b * c + a * s],
                    rotated,
                );
            }
        }
    }
    for (input, stored) in [("k_rope", "k_cache"), ("v", "v_cache")] {
        assert_eq!(widen(&cache(get(input)).unwrap()).unwrap(), *get(stored));
    }
    let mut expected = Vec::new();
    for t in 0..3 {
        for h in 0..4 {
            let q = &get("q_rope")[8 * t + 2 * h..][..2];
            let mut weighted = [0.; 2];
            let mut total = 0.;
            for pos in 0..=t {
                let start = 4 * pos + 2 * (h / 2);
                let k = &get("k_cache")[start..][..2];
                let dot = f64::from(q[0]) * f64::from(k[0]) + f64::from(q[1]) * f64::from(k[1]);
                let weight = (dot / 2_f64.sqrt()).exp();
                total += weight;
                for (i, sum) in weighted.iter_mut().enumerate() {
                    *sum += weight * f64::from(get("v_cache")[start + i]);
                }
            }
            expected.extend(weighted.map(|x| x / total));
        }
    }
    close(get("attention"), &expected, "attention");
}

#[test]
fn repeated_sequence_positions_read_embedding_row_42() {
    let (mut file, header) = fixture();
    // Break the synthetic embedding's 13-row periodicity only at token 42.
    let start = 42 * 144 + 16;
    file[start..start + 128].fill(0x11);
    let taps = sequence(&file, &header, &[1, 2]).unwrap();
    let v = &taps.iter().find(|(name, _)| *name == "v").unwrap().1;
    let x = 1.0_f64 / 64.0;
    let normalized = x / (x * x + EPSILON).sqrt();
    let expected: Vec<_> = weights(0)
        .value
        .as_chunks::<HIDDEN>()
        .0
        .iter()
        .map(|row| row.iter().sum::<f64>() * normalized)
        .collect();
    assert_ne!(&v[..4], &v[4..8]);
    close(&v[4..8], &expected, "first 42");
    close(&v[8..], &expected, "second 42");
}
