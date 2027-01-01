use tetanus_reference::{Config, Error, LayerWeights, Model, Weights};

const TOKENS: [usize; 5] = [3, 1, 8, 3, 0];

const CONFIG: Config = Config {
    hidden: 6,
    query_heads: 4,
    kv_heads: 2,
    head_dim: 4,
    intermediate: 7,
    vocab: 9,
    max_positions: TOKENS.len(),
    rms_epsilon: 1e-6,
    rope_theta: 16.0,
};

fn parameter(len: usize, salt: usize, mean: f64) -> Vec<f64> {
    (0..len)
        .map(|index| {
            let numerator = (17 * index + 23 * salt + (index * index) % 29) % 31;
            (numerator as f64 - 15.0) / 32.0 + mean
        })
        .collect()
}

fn fixture() -> Weights {
    let hidden = CONFIG.hidden;
    let query_width = CONFIG.query_heads * CONFIG.head_dim;
    let kv_width = CONFIG.kv_heads * CONFIG.head_dim;
    let mlp = CONFIG.intermediate;

    Weights {
        embedding: parameter(CONFIG.vocab * hidden, 1, 0.0),
        final_norm: parameter(hidden, 2, 1.0),
        layers: [10, 30]
            .into_iter()
            .map(|salt| LayerWeights {
                attention_norm: parameter(hidden, salt, 1.0),
                query: parameter(query_width * hidden, salt + 1, 0.0),
                key: parameter(kv_width * hidden, salt + 2, 0.0),
                value: parameter(kv_width * hidden, salt + 3, 0.0),
                query_norm: parameter(CONFIG.head_dim, salt + 4, 1.0),
                key_norm: parameter(CONFIG.head_dim, salt + 5, 1.0),
                output: parameter(hidden * query_width, salt + 6, 0.0),
                mlp_norm: parameter(hidden, salt + 7, 1.0),
                gate: parameter(mlp * hidden, salt + 8, 0.0),
                up: parameter(mlp * hidden, salt + 9, 0.0),
                down: parameter(hidden * mlp, salt + 10, 0.0),
            })
            .collect(),
    }
}

fn oracle() -> Vec<Vec<f64>> {
    let csv = include_str!("../../../experiments/qwen3-reference/logits.csv");
    let rows: Vec<_> = csv.lines().collect();
    assert_eq!(rows.len(), TOKENS.len());
    rows.iter()
        .zip(TOKENS)
        .map(|(row, token)| {
            let mut fields = row.split(',');
            assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), token);
            let logits: Vec<f64> = fields.map(|field| field.parse().unwrap()).collect();
            assert_eq!(logits.len(), CONFIG.vocab);
            logits
        })
        .collect()
}

fn assert_close(label: &str, actual: &[Vec<f64>], expected: &[Vec<f64>], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    let mut max_error = 0.0_f64;
    let mut argmax = Vec::new();
    for (position, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label} at position {position}"
        );
        for (token, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let error = (actual - expected).abs();
            assert!(
                error <= tolerance,
                "{label} at position {position}, token {token}: {actual} vs {expected} (error {error})"
            );
            max_error = max_error.max(error);
        }
        let best = |scores: &[f64]| {
            scores
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0
        };
        let winner = best(actual);
        assert_eq!(winner, best(expected), "{label} at position {position}");
        argmax.push(winner);
    }
    println!("{label}: max absolute error {max_error:e}, argmax {argmax:?}");
}

#[test]
fn full_sequence_matches_independent_tensor_oracle() {
    let model = Model::new(CONFIG, fixture()).unwrap();
    let expected = oracle();
    let complete = model.full_sequence(&TOKENS).unwrap();
    let prefix = model.full_sequence(&TOKENS[..4]).unwrap();

    assert_close("full sequence vs oracle", &complete, &expected, 3e-6);
    assert_close("four-token prefix vs oracle", &prefix, &expected[..4], 3e-6);
    assert_close(
        "causal prefix vs full sequence",
        &prefix,
        &complete[..4],
        1e-12,
    );
}

#[test]
fn cached_decode_matches_full_sequence() {
    let model = Model::new(CONFIG, fixture()).unwrap();
    let full = model.full_sequence(&TOKENS).unwrap();
    let mut stepped = model.decoder();
    let mut chunked = model.decoder();

    assert!(model.full_sequence(&[]).unwrap().is_empty());
    assert!(stepped.append(&[]).unwrap().is_empty());
    let one_at_a_time: Vec<_> = TOKENS
        .iter()
        .flat_map(|token| stepped.append(std::slice::from_ref(token)).unwrap())
        .collect();
    let first_chunk = chunked.append(&TOKENS[..2]).unwrap();
    assert_eq!(chunked.position(), 2);
    assert_eq!(
        chunked.append(&[TOKENS[2], CONFIG.vocab]),
        Err(Error::InvalidToken(CONFIG.vocab))
    );
    assert_eq!(chunked.position(), 2);
    let second_chunk = chunked.append(&TOKENS[2..]).unwrap();
    assert_eq!(chunked.position(), TOKENS.len());
    assert_eq!(chunked.append(&[0]), Err(Error::ContextExceeded));
    assert_eq!(chunked.position(), TOKENS.len());
    assert!(chunked.append(&[]).unwrap().is_empty());

    assert_close(
        "stepped decode vs full sequence",
        &one_at_a_time,
        &full,
        1e-12,
    );
    assert_close(
        "chunked decode vs full sequence",
        &[first_chunk, second_chunk].concat(),
        &full,
        1e-12,
    );
}

#[test]
fn rejected_numeric_chunk_rolls_back_every_layer() {
    let mut weights = fixture();
    weights.embedding.fill(0.0);
    weights.embedding[CONFIG.hidden..2 * CONFIG.hidden].fill(1.0);
    weights.layers[0].gate.fill(1e308);
    weights.layers[0].up.fill(1e308);
    let model = Model::new(CONFIG, weights).unwrap();
    let mut decoder = model.decoder();

    decoder.append(&[0]).unwrap();
    assert_eq!(model.full_sequence(&[0, 1]), Err(Error::NonFiniteLogits));
    assert_eq!(decoder.append(&[0, 1]), Err(Error::NonFiniteLogits));
    assert_eq!(decoder.position(), 1);
    let expected = model.full_sequence(&[0, 0, 0, 0, 0]).unwrap();
    assert_eq!(decoder.append(&[0, 0, 0, 0]).unwrap(), expected[1..]);
}

#[test]
fn rejects_invalid_geometry_and_weights() {
    assert!(matches!(
        Model::new(
            Config {
                query_heads: 3,
                ..CONFIG
            },
            fixture()
        ),
        Err(Error::InvalidConfig)
    ));
    assert!(matches!(
        Model::new(
            Config {
                hidden: usize::MAX,
                ..CONFIG
            },
            fixture()
        ),
        Err(Error::InvalidConfig)
    ));
    let mut weights = fixture();
    weights.layers[0].key.pop();
    assert!(matches!(
        Model::new(CONFIG, weights),
        Err(Error::InvalidTensor {
            layer: Some(0),
            name: "key"
        })
    ));

    let mut weights = fixture();
    weights.final_norm[0] = f64::NAN;
    assert!(matches!(
        Model::new(CONFIG, weights),
        Err(Error::InvalidTensor {
            layer: None,
            name: "final_norm"
        })
    ));
}
