use super::{Config, Error, LayerWeights, Model, Weights, rms_norm, swiglu};

fn scalar_model(embedding: Vec<f64>, layers: Vec<LayerWeights>) -> Model {
    let config = Config {
        hidden: 1,
        query_heads: 1,
        kv_heads: 1,
        head_dim: 2,
        intermediate: 1,
        vocab: embedding.len(),
        max_positions: 5,
        rms_epsilon: 1.0,
        rope_theta: 16.0,
    };
    Model::new(
        config,
        Weights {
            embedding,
            layers,
            final_norm: vec![1.0],
        },
    )
    .unwrap()
}

fn scalar_layer(gate: f64, up: f64) -> LayerWeights {
    LayerWeights {
        attention_norm: vec![1.0],
        query: vec![0.0; 2],
        key: vec![0.0; 2],
        value: vec![0.0; 2],
        query_norm: vec![1.0; 2],
        key_norm: vec![1.0; 2],
        output: vec![0.0; 2],
        mlp_norm: vec![1.0],
        gate: vec![gate],
        up: vec![up],
        down: vec![1.0],
    }
}

#[test]
fn large_finite_embeddings_survive_rms_norm() {
    let model = scalar_model(vec![1e200], vec![scalar_layer(0.0, 0.0)]);
    let full = model.full_sequence(&[0]).unwrap();
    let cached = model.decoder().append(&[0]).unwrap();
    assert!((full[0][0] / 1e200 - 1.0).abs() <= 1e-12, "{full:?}");
    assert_eq!(cached, full);
}

#[test]
fn learned_rms_weight_preserves_mixed_magnitude_logits() {
    let config = Config {
        hidden: 2,
        query_heads: 1,
        kv_heads: 1,
        head_dim: 2,
        intermediate: 1,
        vocab: 2,
        max_positions: 1,
        rms_epsilon: 1.0,
        rope_theta: 16.0,
    };
    let layer = LayerWeights {
        attention_norm: vec![1.0; 2],
        query: vec![0.0; 4],
        key: vec![0.0; 4],
        value: vec![0.0; 4],
        output: vec![0.0; 4],
        mlp_norm: vec![1.0; 2],
        gate: vec![0.0; 2],
        up: vec![0.0; 2],
        down: vec![0.0; 2],
        ..scalar_layer(0.0, 0.0)
    };
    let weights = Weights {
        embedding: vec![1e170, 1e-170, 0.0, 1e170],
        final_norm: vec![0.0, 1e170],
        layers: vec![layer],
    };
    let model = Model::new(config, weights).unwrap();
    let full = model.full_sequence(&[0]).unwrap();
    let cached = model.decoder().append(&[0]).unwrap();
    assert_eq!(full[0][0], 0.0);
    assert!((full[0][1] - 2.0_f64.sqrt()).abs() <= 1e-12, "{full:?}");
    assert_eq!(cached, full);
}

#[test]
fn learned_rms_weight_with_overflowing_gain_preserves_subnormal_input() {
    let input = f64::from_bits(1);
    let weight = 1e308;
    assert_eq!(
        rms_norm(&[input], &[weight], 0.25),
        vec![(2.0 * input) * weight]
    );
}

#[test]
fn negative_swiglu_gate_contributes_to_logits() {
    let model = scalar_model(
        vec![1.0],
        vec![scalar_layer(-710.0 * 2.0_f64.sqrt(), 1e308)],
    );
    let full = model.full_sequence(&[0]).unwrap();
    let cached = model.decoder().append(&[0]).unwrap();
    let activation = -710.0_f64;
    let up = 1e308 / 2.0_f64.sqrt();
    let residual = 1.0 + activation * activation.exp() * up / (1.0 + activation.exp());
    let expected = residual / residual.hypot(1.0);
    assert!(
        (full[0][0] - expected).abs() <= 1e-12,
        "{full:?} vs {expected}"
    );
    assert_eq!(cached, full);
}

#[test]
fn large_up_factor_preserves_a_product_below_the_exponential_range() {
    let gate = -800.0_f64;
    let up = 1e308_f64;
    // exp(gate) is far below f64 resolution, so the denominator rounds to 1.
    let expected = -(gate + (-gate).ln() + up.ln()).exp();
    let actual = swiglu(gate, up);
    assert!(
        (actual / expected - 1.0).abs() <= 1e-12,
        "{actual} vs {expected}"
    );
}

#[test]
fn rejected_numeric_chunk_rolls_back_every_layer() {
    let model = scalar_model(
        vec![0.0, 1.0],
        vec![scalar_layer(1e308, 1e308), scalar_layer(0.0, 0.0)],
    );
    let mut decoder = model.decoder();

    decoder.append(&[0]).unwrap();
    assert_eq!(model.full_sequence(&[0, 1]), Err(Error::NonFiniteLogits));
    assert_eq!(decoder.append(&[0, 1]), Err(Error::NonFiniteLogits));
    assert_eq!(decoder.position(), 1);
    for (layer, cache) in decoder.layers.iter().enumerate() {
        assert_eq!(
            cache.len(),
            1,
            "cache length after rollback at layer {layer}"
        );
    }

    let expected = model.full_sequence(&[0, 0, 0, 0, 0]).unwrap();
    assert_eq!(decoder.append(&[0, 0, 0, 0]).unwrap(), expected[1..]);
}
