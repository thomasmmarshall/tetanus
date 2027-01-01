//! Scalar CPU references for dense Qwen3 and packed ternary matrices.
//!
//! The in-memory Qwen3 model uses tied embeddings. The GGUF path streams the pinned
//! Qwen3-1.7B fixture, which stores a separate output projection. Both Qwen3 paths
//! use f64 arithmetic and full causal attention with unscaled, split-half RoPE.

#![forbid(unsafe_code)]

use std::fmt;

pub mod activation;
pub mod activation_readback;
pub mod compaction;
pub mod gguf;
pub mod ternary;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub hidden: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub max_positions: usize,
    pub rms_epsilon: f64,
    pub rope_theta: f64,
}

/// Bias-free matrices are row-major, with one row per output feature.
pub struct LayerWeights {
    pub attention_norm: Vec<f64>,
    pub query: Vec<f64>,
    pub key: Vec<f64>,
    pub value: Vec<f64>,
    pub query_norm: Vec<f64>,
    pub key_norm: Vec<f64>,
    pub output: Vec<f64>,
    pub mlp_norm: Vec<f64>,
    pub gate: Vec<f64>,
    pub up: Vec<f64>,
    pub down: Vec<f64>,
}

pub struct Weights {
    /// One row per token. Also used for the final logits projection.
    pub embedding: Vec<f64>,
    pub layers: Vec<LayerWeights>,
    pub final_norm: Vec<f64>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidTensor {
        layer: Option<usize>,
        name: &'static str,
    },
    ContextExceeded,
    InvalidToken(usize),
    NonFiniteLogits,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => formatter.write_str("invalid dense Qwen3 configuration"),
            Self::InvalidTensor { layer, name } => {
                if let Some(layer) = layer {
                    write!(formatter, "layer {layer} ")?;
                }
                write!(formatter, "invalid shape or values for {name}")
            }
            Self::ContextExceeded => formatter.write_str("Qwen3 context limit exceeded"),
            Self::InvalidToken(token) => {
                write!(formatter, "token {token} is outside the vocabulary")
            }
            Self::NonFiniteLogits => formatter.write_str("Qwen3 produced non-finite logits"),
        }
    }
}

impl std::error::Error for Error {}

pub struct Model {
    forward: Forward,
    weights: Weights,
}

impl Model {
    pub fn new(config: Config, weights: Weights) -> Result<Self, Error> {
        let Config {
            hidden,
            query_heads,
            kv_heads,
            head_dim,
            intermediate,
            vocab,
            max_positions,
            rms_epsilon,
            rope_theta,
        } = config;
        if [
            hidden,
            query_heads,
            kv_heads,
            head_dim,
            intermediate,
            vocab,
            max_positions,
        ]
        .contains(&0)
            || !query_heads.is_multiple_of(kv_heads)
            || !head_dim.is_multiple_of(2)
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
            || !rope_theta.is_finite()
            || rope_theta < 1.0
            || weights.layers.is_empty()
        {
            return Err(Error::InvalidConfig);
        }

        let size =
            |rows: usize, columns: usize| rows.checked_mul(columns).ok_or(Error::InvalidConfig);
        let embedding_size = size(vocab, hidden)?;
        let query_size = size(hidden, size(query_heads, head_dim)?)?;
        let kv_size = size(hidden, size(kv_heads, head_dim)?)?;
        let mlp_size = size(hidden, intermediate)?;

        check_tensor(None, "embedding", &weights.embedding, embedding_size)?;
        check_tensor(None, "final_norm", &weights.final_norm, hidden)?;
        for (index, layer) in weights.layers.iter().enumerate() {
            for (name, values, len) in [
                ("attention_norm", &layer.attention_norm, hidden),
                ("query", &layer.query, query_size),
                ("key", &layer.key, kv_size),
                ("value", &layer.value, kv_size),
                ("query_norm", &layer.query_norm, head_dim),
                ("key_norm", &layer.key_norm, head_dim),
                ("output", &layer.output, query_size),
                ("mlp_norm", &layer.mlp_norm, hidden),
                ("gate", &layer.gate, mlp_size),
                ("up", &layer.up, mlp_size),
                ("down", &layer.down, mlp_size),
            ] {
                check_tensor(Some(index), name, values, len)?;
            }
        }

        Ok(Self {
            forward: Forward::new(config),
            weights,
        })
    }

    /// One vocabulary-sized row of logits per input position. An empty input yields no rows.
    pub fn full_sequence(&self, tokens: &[usize]) -> Result<Vec<Vec<f64>>, Error> {
        self.forward.check_tokens(tokens, 0)?;
        let mut states: Vec<_> = tokens.iter().map(|&token| self.embedding(token)).collect();

        for layer in &self.weights.layers {
            self.forward.apply_layer(layer, &mut states, None);
        }

        states.iter().map(|state| self.logits(state)).collect()
    }

    /// Start an independent session at position zero. Weights are shared, caches are owned.
    pub fn decoder(&self) -> Decoder<'_> {
        Decoder {
            model: self,
            layers: self.weights.layers.iter().map(|_| Vec::new()).collect(),
            position: 0,
        }
    }

    fn embedding(&self, token: usize) -> Vec<f64> {
        let hidden = self.forward.config.hidden;
        self.weights.embedding[token * hidden..(token + 1) * hidden].to_vec()
    }

    fn logits(&self, state: &[f64]) -> Result<Vec<f64>, Error> {
        let normalized = self.forward.final_norm(state, &self.weights.final_norm);
        let logits = matvec(&self.weights.embedding, &normalized);
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(Error::NonFiniteLogits);
        }
        Ok(logits)
    }
}

struct Forward {
    config: Config,
    inverse_frequencies: Vec<f64>,
}

#[derive(Default)]
struct LayerCapture {
    query_norm: Vec<Vec<f64>>,
    key_norm: Vec<Vec<f64>>,
    query_rope: Vec<Vec<f64>>,
    key_rope: Vec<Vec<f64>>,
    attention: Vec<Vec<f64>>,
    residual: Vec<Vec<f64>>,
}

impl Forward {
    fn new(config: Config) -> Self {
        let Config {
            head_dim,
            rope_theta,
            ..
        } = config;
        let inverse_frequencies = (0..head_dim / 2)
            .map(|pair| rope_theta.powf(-((2 * pair) as f64) / head_dim as f64))
            .collect();
        Self {
            config,
            inverse_frequencies,
        }
    }

    fn check_tokens(&self, tokens: &[usize], offset: usize) -> Result<(), Error> {
        if tokens.len() > self.config.max_positions - offset {
            return Err(Error::ContextExceeded);
        }
        if let Some(&token) = tokens.iter().find(|&&token| token >= self.config.vocab) {
            return Err(Error::InvalidToken(token));
        }
        Ok(())
    }

    fn apply_layer(
        &self,
        layer: &LayerWeights,
        states: &mut [Vec<f64>],
        mut capture: Option<&mut LayerCapture>,
    ) {
        let (queries, kv): (Vec<_>, Vec<_>) = states
            .iter()
            .enumerate()
            .map(|(position, state)| self.project(layer, state, position, capture.as_deref_mut()))
            .unzip();
        for (position, (state, query)) in states.iter_mut().zip(queries).enumerate() {
            self.finish_layer(
                layer,
                state,
                &query,
                &kv[..=position],
                capture.as_deref_mut(),
            );
        }
    }

    fn project(
        &self,
        layer: &LayerWeights,
        state: &[f64],
        position: usize,
        mut capture: Option<&mut LayerCapture>,
    ) -> (Vec<f64>, KeyValue) {
        let normalized = rms_norm(state, &layer.attention_norm, self.config.rms_epsilon);
        let mut query = matvec(&layer.query, &normalized);
        let mut key = matvec(&layer.key, &normalized);
        self.normalize_heads(&mut query, &layer.query_norm);
        self.normalize_heads(&mut key, &layer.key_norm);
        if let Some(capture) = capture.as_deref_mut() {
            capture.query_norm.push(query.clone());
            capture.key_norm.push(key.clone());
        }
        self.rotate_heads(&mut query, position);
        self.rotate_heads(&mut key, position);
        if let Some(capture) = capture {
            capture.query_rope.push(query.clone());
            capture.key_rope.push(key.clone());
        }
        let value = matvec(&layer.value, &normalized);
        (query, KeyValue { key, value })
    }

    fn normalize_heads(&self, projection: &mut [f64], scale: &[f64]) {
        for head in projection.chunks_exact_mut(self.config.head_dim) {
            head.copy_from_slice(&rms_norm(head, scale, self.config.rms_epsilon));
        }
    }

    fn rotate_heads(&self, projection: &mut [f64], position: usize) {
        for head in projection.chunks_exact_mut(self.config.head_dim) {
            let (left, right) = head.split_at_mut(self.config.head_dim / 2);
            for ((left, right), frequency) in
                left.iter_mut().zip(right).zip(&self.inverse_frequencies)
            {
                let (sin, cos) = (position as f64 * frequency).sin_cos();
                (*left, *right) = (*left * cos - *right * sin, *left * sin + *right * cos);
            }
        }
    }

    fn finish_layer(
        &self,
        layer: &LayerWeights,
        state: &mut [f64],
        query: &[f64],
        kv: &[KeyValue],
        mut capture: Option<&mut LayerCapture>,
    ) {
        let dim = self.config.head_dim;
        let group_size = self.config.query_heads / self.config.kv_heads;
        let scale = (dim as f64).sqrt().recip();
        let mut attended = vec![0.0; query.len()];

        for (head, (query, attended)) in query
            .chunks_exact(dim)
            .zip(attended.chunks_exact_mut(dim))
            .enumerate()
        {
            let start = (head / group_size) * dim;
            let end = start + dim;
            let mut scores: Vec<_> = kv
                .iter()
                .map(|entry| dot(query, &entry.key[start..end]) * scale)
                .collect();
            softmax(&mut scores);
            for (probability, entry) in scores.into_iter().zip(kv) {
                for (sum, value) in attended.iter_mut().zip(&entry.value[start..end]) {
                    *sum += probability * value;
                }
            }
        }

        let projected_attention = matvec(&layer.output, &attended);
        if let Some(capture) = capture.as_deref_mut() {
            capture.attention.push(projected_attention.clone());
        }
        add_assign(state, projected_attention);
        let normalized = rms_norm(state, &layer.mlp_norm, self.config.rms_epsilon);
        let mut gated = matvec(&layer.gate, &normalized);
        for (gate, up) in gated.iter_mut().zip(matvec(&layer.up, &normalized)) {
            *gate = swiglu(*gate, up);
        }
        add_assign(state, matvec(&layer.down, &gated));
        if let Some(capture) = capture {
            capture.residual.push(state.to_vec());
        }
    }

    fn final_norm(&self, state: &[f64], weights: &[f64]) -> Vec<f64> {
        rms_norm(state, weights, self.config.rms_epsilon)
    }
}

struct KeyValue {
    key: Vec<f64>,
    value: Vec<f64>,
}

pub struct Decoder<'model> {
    model: &'model Model,
    layers: Vec<Vec<KeyValue>>,
    position: usize,
}

impl Decoder<'_> {
    /// Number of committed tokens.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Append a chunk and return its logits. A rejected chunk leaves the prefix intact.
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f64>>, Error> {
        self.model.forward.check_tokens(tokens, self.position)?;
        let mut result = Vec::with_capacity(tokens.len());

        for (offset, &token) in tokens.iter().enumerate() {
            let mut state = self.model.embedding(token);
            for (layer, cache) in self.model.weights.layers.iter().zip(&mut self.layers) {
                let (query, kv) =
                    self.model
                        .forward
                        .project(layer, &state, self.position + offset, None);
                cache.push(kv);
                self.model
                    .forward
                    .finish_layer(layer, &mut state, &query, cache, None);
            }
            match self.model.logits(&state) {
                Ok(logits) => result.push(logits),
                Err(error) => {
                    for cache in &mut self.layers {
                        cache.truncate(self.position);
                    }
                    return Err(error);
                }
            }
        }

        self.position += tokens.len();
        Ok(result)
    }
}

fn check_tensor(
    layer: Option<usize>,
    name: &'static str,
    values: &[f64],
    expected: usize,
) -> Result<(), Error> {
    if values.len() != expected || values.iter().any(|value| !value.is_finite()) {
        return Err(Error::InvalidTensor { layer, name });
    }
    Ok(())
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

fn matvec(matrix: &[f64], input: &[f64]) -> Vec<f64> {
    matrix
        .chunks_exact(input.len())
        .map(|row| dot(row, input))
        .collect()
}

fn rms_norm(input: &[f64], weights: &[f64], epsilon: f64) -> Vec<f64> {
    let root_epsilon = epsilon.sqrt();
    let scale = input
        .iter()
        .fold(root_epsilon, |scale, value| scale.max(value.abs()));
    let scaled_sum: f64 = input.iter().map(|value| (value / scale).powi(2)).sum();
    let rms = scale * (scaled_sum / input.len() as f64 + (root_epsilon / scale).powi(2)).sqrt();
    input
        .iter()
        .zip(weights)
        .map(|(value, weight)| {
            let normalized = value / rms;
            if normalized.abs() < f64::MIN_POSITIVE && weight.abs() > 1.0 {
                // Apply the gain before the normalized coordinate loses precision.
                // If the gain would overflow or be subnormal, multiply the numerator first.
                let gain = weight / rms;
                if gain.is_normal() {
                    value * gain
                } else {
                    (value * weight) / rms
                }
            } else {
                normalized * weight
            }
        })
        .collect()
}

fn swiglu(gate: f64, up: f64) -> f64 {
    if gate >= 0.0 {
        (gate / (1.0 + (-gate).exp())) * up
    } else {
        // Split the exponential across both factors so a large up value
        // can preserve a product even when exp(gate) alone underflows.
        let half_exp = (gate / 2.0).exp();
        (gate * half_exp) * (up * half_exp) / (1.0 + half_exp * half_exp)
    }
}

fn softmax(scores: &mut [f64]) {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for score in &mut *scores {
        *score = (*score - max).exp();
    }
    let total: f64 = scores.iter().sum();
    for score in scores {
        *score /= total;
    }
}

fn add_assign(state: &mut [f64], residual: Vec<f64>) {
    for (state, residual) in state.iter_mut().zip(residual) {
        *state += residual;
    }
}

#[cfg(test)]
mod tests;
