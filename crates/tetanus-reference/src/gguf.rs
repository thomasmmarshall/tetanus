//! Layerwise scalar reference for the baseline Qwen3-1.7B Q4_K_M GGUF.

mod quant;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::process::Command;

use tetanus_gguf::{Header, Tensor};

use crate::{Config, Forward, KeyValue, LayerCapture, LayerWeights, matvec};
use quant::DType;

const MODEL_ID: &str = "qwen3-1.7b";
const MANIFEST: &str = include_str!("../../../experiments/baseline-models.lock");
const CONFIG: Config = Config {
    hidden: 2048,
    query_heads: 16,
    kv_heads: 8,
    head_dim: 128,
    intermediate: 6144,
    vocab: 151_936,
    max_positions: 40_960,
    rms_epsilon: 1e-6_f32 as f64,
    rope_theta: 1_000_000.0,
};
const LAYERS: usize = 28;
const OUTPUT_TILE_ROWS: usize = 256;
/// Cap the experiment's activation and logit memory independently of model context.
pub const MAX_TOKENS: usize = 16;

#[derive(Debug)]
pub struct Trace {
    pub tokens: Vec<usize>,
    /// Token-major rows, with heads contiguous in the Q/K rows.
    pub activations: BTreeMap<String, Vec<Vec<f64>>>,
    pub logits: Vec<Vec<f64>>,
}

/// Verify the pinned checkpoint and run an unpadded sequence with CPU f64 arithmetic.
/// The live weights fit within one decoded transformer layer. The
/// output matrix is decoded in row tiles and the tokenizer is not loaded.
pub fn qwen3_1_7b(model: &Path, tokens: &[usize], capture_layers: &[usize]) -> io::Result<Trace> {
    load_and_run(model, tokens, capture_layers, None)
}

/// Run the same reference with a fresh KV cache and the given nonzero chunk lengths.
/// Each layer is streamed once, with KV entries retained across its chunks.
pub fn qwen3_1_7b_cached(
    model: &Path,
    tokens: &[usize],
    capture_layers: &[usize],
    chunks: &[usize],
) -> io::Result<Trace> {
    check_chunks(tokens.len(), chunks)?;
    load_and_run(model, tokens, capture_layers, Some(chunks))
}

fn check_chunks(tokens: usize, chunks: &[usize]) -> io::Result<()> {
    let total = chunks.iter().try_fold(0_usize, |total, &size| {
        if size == 0 {
            None
        } else {
            total.checked_add(size)
        }
    });
    if chunks.is_empty() || total != Some(tokens) {
        return Err(invalid(
            "nonzero chunk lengths must partition all input tokens",
        ));
    }
    Ok(())
}

fn load_and_run(
    model: &Path,
    tokens: &[usize],
    capture_layers: &[usize],
    chunks: Option<&[usize]>,
) -> io::Result<Trace> {
    if tokens.is_empty() || tokens.len() > MAX_TOKENS {
        return Err(invalid(format!("expected 1 to {MAX_TOKENS} input tokens")));
    }
    let forward = Forward::new(CONFIG);
    forward.check_tokens(tokens, 0).map_err(io::Error::other)?;
    if capture_layers.iter().any(|&layer| layer >= LAYERS) {
        return Err(invalid("capture layer outside the 28 model blocks"));
    }
    let (mut file, size) = verified_model(model)?;
    let header = tetanus_gguf::read(&mut file, size)?;
    check_metadata(&header)?;
    run(
        Source::new(file, header),
        &forward,
        LAYERS,
        tokens,
        capture_layers,
        chunks,
    )
}

fn verified_model(path: &Path) -> io::Result<(File, u64)> {
    let [_, _, _, _, size, digest] = MANIFEST
        .lines()
        .filter_map(|line| {
            line.split_ascii_whitespace()
                .collect::<Vec<_>>()
                .try_into()
                .ok()
        })
        .find(|fields: &[&str; 6]| fields[0] == MODEL_ID)
        .ok_or_else(|| invalid("missing Qwen3-1.7B manifest entry"))?;
    let size = size.parse::<u64>().map_err(io::Error::other)?;
    let mut file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() != size {
        return Err(invalid(
            "model file size differs from the baseline manifest",
        ));
    }
    // Hash stdin so the verified descriptor is also the one used for inference.
    let result = Command::new("shasum")
        .args(["-a", "256"])
        .stdin(file.try_clone()?)
        .output()?;
    let checksum = std::str::from_utf8(&result.stdout)
        .ok()
        .and_then(|output| output.split_ascii_whitespace().next());
    if !result.status.success() || checksum != Some(digest) {
        return Err(invalid("model SHA-256 differs from the baseline manifest"));
    }
    file.rewind()?;
    Ok((file, size))
}

fn check_metadata(header: &Header) -> io::Result<()> {
    if header.architecture != "qwen3" || header.tensors.len() != 3 + LAYERS * 11 {
        return Err(invalid(
            "unexpected architecture or tensor count for pinned Qwen3",
        ));
    }
    for (key, expected) in [
        ("qwen3.block_count", LAYERS),
        ("qwen3.context_length", CONFIG.max_positions),
        ("qwen3.embedding_length", CONFIG.hidden),
        ("qwen3.feed_forward_length", CONFIG.intermediate),
        ("qwen3.attention.head_count", CONFIG.query_heads),
        ("qwen3.attention.head_count_kv", CONFIG.kv_heads),
        ("qwen3.attention.key_length", CONFIG.head_dim),
        ("qwen3.attention.value_length", CONFIG.head_dim),
    ] {
        if header.integer_metadata.get(key).copied() != Some(expected as u64) {
            return Err(invalid(format!("unexpected GGUF metadata {key}")));
        }
    }
    for (key, expected) in [
        ("qwen3.rope.freq_base", CONFIG.rope_theta),
        ("qwen3.attention.layer_norm_rms_epsilon", CONFIG.rms_epsilon),
    ] {
        if header.float32_metadata.get(key).copied().map(f64::from) != Some(expected) {
            return Err(invalid(format!("unexpected GGUF metadata {key}")));
        }
    }
    Ok(())
}

struct Source<R> {
    input: R,
    tensors: BTreeMap<String, Tensor>,
}

impl<R: Read + Seek> Source<R> {
    fn new(input: R, header: Header) -> Self {
        let tensors = header
            .tensors
            .into_iter()
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect();
        Self { input, tensors }
    }

    fn read(
        &mut self,
        name: &str,
        dimensions: &[u64],
        rows: std::ops::Range<usize>,
    ) -> io::Result<Vec<f64>> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing GGUF tensor {name}")))?;
        if tensor.dimensions != dimensions {
            return Err(invalid(format!("wrong GGUF dimensions for {name}")));
        }
        let dtype = DType::from_name(tensor.dtype)
            .ok_or_else(|| invalid(format!("unsupported dequantization for {name}")))?;
        let width = dimensions[0] as usize;
        let total_rows = tensor.elements as usize / width;
        if rows.is_empty() || rows.end > total_rows {
            return Err(invalid(format!("invalid GGUF row range for {name}")));
        }
        let row_bytes = tensor.bytes as usize / total_rows;
        self.input.seek(SeekFrom::Start(
            tensor.offset + (rows.start * row_bytes) as u64,
        ))?;
        let mut packed = vec![0; rows.len() * row_bytes];
        self.input.read_exact(&mut packed)?;
        let count = width * rows.len();
        let values = dtype.decode(&packed, count);
        if values.len() != count || values.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!("invalid decoded GGUF weights in {name}")));
        }
        Ok(values)
    }

    fn layer(&mut self, index: usize, config: Config) -> io::Result<LayerWeights> {
        let hidden = config.hidden;
        let query = config.head_dim * config.query_heads;
        let kv = config.head_dim * config.kv_heads;
        let intermediate = config.intermediate;
        let mut load = |suffix, width, height| {
            let name = format!("blk.{index}.{suffix}.weight");
            match height {
                Some(rows) => self.read(&name, &[width as u64, rows as u64], 0..rows),
                None => self.read(&name, &[width as u64], 0..1),
            }
        };
        Ok(LayerWeights {
            attention_norm: load("attn_norm", hidden, None)?,
            query: load("attn_q", hidden, Some(query))?,
            key: load("attn_k", hidden, Some(kv))?,
            value: load("attn_v", hidden, Some(kv))?,
            query_norm: load("attn_q_norm", config.head_dim, None)?,
            key_norm: load("attn_k_norm", config.head_dim, None)?,
            output: load("attn_output", query, Some(hidden))?,
            mlp_norm: load("ffn_norm", hidden, None)?,
            gate: load("ffn_gate", hidden, Some(intermediate))?,
            up: load("ffn_up", hidden, Some(intermediate))?,
            down: load("ffn_down", intermediate, Some(hidden))?,
        })
    }
}

fn run(
    mut source: Source<impl Read + Seek>,
    forward: &Forward,
    layer_count: usize,
    tokens: &[usize],
    capture_layers: &[usize],
    chunks: Option<&[usize]>,
) -> io::Result<Trace> {
    let Config { hidden, vocab, .. } = forward.config;
    let vocabulary_shape = [hidden as u64, vocab as u64];
    let mut states = tokens
        .iter()
        .map(|&token| source.read("token_embd.weight", &vocabulary_shape, token..token + 1))
        .collect::<io::Result<Vec<_>>>()?;
    let mut activations = BTreeMap::new();
    for index in 0..layer_count {
        let layer = source.layer(index, forward.config)?;
        let mut capture = capture_layers.contains(&index).then(LayerCapture::default);
        if let Some(chunks) = chunks {
            let mut cache: Vec<KeyValue> = Vec::with_capacity(tokens.len());
            let mut remaining = states.as_mut_slice();
            for &length in chunks {
                let (chunk, rest) = remaining.split_at_mut(length);
                let start = cache.len();
                let queries: Vec<_> = chunk
                    .iter()
                    .map(|state| {
                        let (query, entry) =
                            forward.project(&layer, state, cache.len(), capture.as_mut());
                        cache.push(entry);
                        query
                    })
                    .collect();
                for ((state, query), position) in chunk.iter_mut().zip(queries).zip(start..) {
                    forward.finish_layer(
                        &layer,
                        state,
                        &query,
                        &cache[..=position],
                        capture.as_mut(),
                    );
                }
                remaining = rest;
            }
        } else {
            forward.apply_layer(&layer, &mut states, capture.as_mut());
        }
        if let Some(capture) = capture {
            for (name, rows) in [
                ("q_norm", capture.query_norm),
                ("k_norm", capture.key_norm),
                ("q_rope", capture.query_rope),
                ("k_rope", capture.key_rope),
                ("attention", capture.attention),
                ("residual", capture.residual),
            ] {
                activations.insert(format!("{index:03}.{name}"), rows);
            }
        }
    }
    let scales = source.read("output_norm.weight", &[hidden as u64], 0..1)?;
    let normalized: Vec<_> = states
        .iter()
        .map(|state| forward.final_norm(state, &scales))
        .collect();
    let mut logits: Vec<_> = tokens.iter().map(|_| Vec::with_capacity(vocab)).collect();
    for start in (0..vocab).step_by(OUTPUT_TILE_ROWS) {
        let end = (start + OUTPUT_TILE_ROWS).min(vocab);
        let output = source.read("output.weight", &vocabulary_shape, start..end)?;
        for (row, state) in logits.iter_mut().zip(&normalized) {
            row.extend(matvec(&output, state));
        }
    }
    activations.insert("final_norm".to_owned(), normalized);
    if activations
        .values()
        .flatten()
        .chain(logits.iter())
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(invalid("Qwen3 produced non-finite activations or logits"));
    }
    Ok(Trace {
        tokens: tokens.to_vec(),
        activations,
        logits,
    })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests;
