use std::collections::BTreeMap;
use std::io::{self, Write};

use tetanus_gguf::Header;

use super::execution::{LAYER_WEIGHTS, inventory};

const ROLES: usize = LAYER_WEIGHTS.len();

/// Directory indices are stable across the descriptor and parallel packed-view table.
pub(crate) struct Descriptor {
    pub context: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub vocabulary: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rms_epsilon: f32,
    pub rope_base: f32,
    pub embedding: usize,
    pub output: usize,
    pub output_norm: usize,
    /// Blocks in numeric order and weights in the E02 role order.
    pub layers: Vec<[usize; ROLES]>,
}

impl Descriptor {
    pub(crate) fn from_header(header: &Header) -> io::Result<Self> {
        let inventory = inventory(header)?;
        let integer = |suffix| {
            let key = format!("qwen3.{suffix}");
            header
                .integer_metadata
                .get(&key)
                .copied()
                .filter(|&value| value > 0)
                .ok_or_else(|| invalid(format!("missing or zero metadata {key}")))
        };
        let positive_float = |suffix| {
            let key = format!("qwen3.{suffix}");
            header
                .float32_metadata
                .get(&key)
                .copied()
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| invalid(format!("missing or invalid metadata {key}")))
        };
        let head_dim = integer("attention.key_length")?;
        if !head_dim.is_multiple_of(2)
            || header
                .integer_metadata
                .get("qwen3.rope.dimension_count")
                .is_some_and(|&dimension| dimension != head_dim)
        {
            return Err(invalid("dense Qwen3 requires full even-width RoPE"));
        }
        if header.expert_used_count.is_some_and(|count| count > 0)
            || header.expert_shared_count.is_some_and(|count| count > 0)
        {
            return Err(invalid(
                "dense Qwen3 cannot declare active or shared experts",
            ));
        }
        let rope_base = positive_float("rope.freq_base")?;
        if rope_base <= 1.0 {
            return Err(invalid("Qwen3 RoPE frequency base must exceed one"));
        }
        let indices: BTreeMap<_, _> = header
            .tensors
            .iter()
            .enumerate()
            .map(|(index, tensor)| (tensor.name.as_str(), index))
            .collect();
        let source_index = |read: &super::execution::Read<'_>| indices[read.source.name.as_str()];
        let [embedding, output, output_norm, blocks @ ..] = inventory.reads.as_slice() else {
            unreachable!("E02 inventory always includes the three global roles");
        };
        let (layers, remainder) = blocks.as_chunks::<ROLES>();
        if !remainder.is_empty() {
            return Err(invalid("incomplete Qwen3 layer roles"));
        }
        let layers = layers
            .iter()
            .map(|block| block.each_ref().map(source_index))
            .collect();
        let vocabulary = embedding.source.dimensions[1];
        if vocabulary == 0 {
            return Err(invalid("Qwen3 vocabulary is empty"));
        }
        Ok(Self {
            context: integer("context_length")?,
            hidden: integer("embedding_length")?,
            intermediate: integer("feed_forward_length")?,
            vocabulary,
            query_heads: integer("attention.head_count")?,
            kv_heads: integer("attention.head_count_kv")?,
            head_dim,
            rms_epsilon: positive_float("attention.layer_norm_rms_epsilon")?,
            rope_base,
            embedding: source_index(embedding),
            output: source_index(output),
            output_norm: source_index(output_norm),
            layers,
        })
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub(super) fn report(mut writer: impl Write, header: &Header) -> io::Result<()> {
    let descriptor = Descriptor::from_header(header)?;
    writeln!(
        writer,
        "dense Qwen3, {} blocks, context {}, vocabulary {}",
        descriptor.layers.len(),
        descriptor.context,
        descriptor.vocabulary
    )?;
    writeln!(
        writer,
        "hidden {}, feed-forward {}, query heads {}, KV heads {}, head width {}",
        descriptor.hidden,
        descriptor.intermediate,
        descriptor.query_heads,
        descriptor.kv_heads,
        descriptor.head_dim
    )?;
    writeln!(
        writer,
        "RMS epsilon {}, RoPE base {}",
        descriptor.rms_epsilon, descriptor.rope_base
    )?;
    writeln!(
        writer,
        "embedding {}, output {}, output norm {}",
        descriptor.embedding, descriptor.output, descriptor.output_norm
    )?;
    for (layer, indices) in descriptor.layers.iter().enumerate() {
        for ((role, _), index) in LAYER_WEIGHTS.iter().zip(indices) {
            writeln!(writer, "blk.{layer}.{role}.weight {index}")?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inspect::execution::tests::fixture as inventory_fixture;

    fn fixture(untied: bool) -> Header {
        let (mut header, _) = inventory_fixture(untied);
        header.integer_metadata.extend([
            ("qwen3.context_length".into(), 32),
            ("qwen3.rope.dimension_count".into(), 4),
        ]);
        header.float32_metadata.extend([
            ("qwen3.attention.layer_norm_rms_epsilon".into(), 1e-6),
            ("qwen3.rope.freq_base".into(), 16.0),
        ]);
        header
    }

    #[test]
    fn keeps_numeric_layer_order_and_directory_indices_for_both_output_modes() {
        for untied in [false, true] {
            let mut header = fixture(untied);
            header.block_count = Some(2);
            header
                .integer_metadata
                .insert("qwen3.block_count".into(), 2);
            let second_block: Vec<_> = header
                .tensors
                .iter()
                .filter_map(|tensor| {
                    let role = tensor.name.strip_prefix("blk.0.")?;
                    Some(tetanus_gguf::Tensor {
                        name: format!("blk.1.{role}"),
                        dimensions: tensor.dimensions.clone(),
                        dtype: tensor.dtype,
                        elements: tensor.elements,
                        bytes: tensor.bytes,
                        offset: tensor.offset + 8_000_000,
                        block_elements: tensor.block_elements,
                        block_bytes: tensor.block_bytes,
                    })
                })
                .collect();
            header.tensors.extend(second_block);
            header.tensors.reverse();
            let result = Descriptor::from_header(&header).unwrap();
            assert_eq!(result.embedding == result.output, !untied);
            assert_eq!(result.vocabulary, 3);
            assert_eq!(result.query_heads / result.kv_heads, 2);
            assert_eq!(result.layers.len(), 2);
            assert_eq!(
                header.tensors[result.output_norm].name,
                "output_norm.weight"
            );
            for (layer, indices) in result.layers.iter().enumerate() {
                for ((role, _), &index) in LAYER_WEIGHTS.iter().zip(indices) {
                    assert_eq!(
                        header.tensors[index].name,
                        format!("blk.{layer}.{role}.weight")
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_bad_geometry_unknown_roles_and_transposed_shapes() {
        type InvalidCase = (fn(&mut Header), &'static str);
        let cases: [InvalidCase; 7] = [
            (
                |h| {
                    h.integer_metadata
                        .insert("qwen3.attention.head_count_kv".into(), 3);
                },
                "key/value dimensions",
            ),
            (
                |h| {
                    h.integer_metadata
                        .insert("qwen3.rope.dimension_count".into(), 2);
                },
                "even-width RoPE",
            ),
            (
                |h| {
                    h.float32_metadata
                        .insert("qwen3.rope.freq_base".into(), f32::NAN);
                },
                "invalid metadata",
            ),
            (
                |h| {
                    h.float32_metadata
                        .remove("qwen3.attention.layer_norm_rms_epsilon");
                },
                "invalid metadata",
            ),
            (
                |h| {
                    h.tensors
                        .iter_mut()
                        .find(|t| t.name == "blk.0.attn_q.weight")
                        .unwrap()
                        .dimensions
                        .reverse();
                },
                "unexpected shape",
            ),
            (
                |h| {
                    h.tensors.last_mut().unwrap().name = "blk.0.unknown.weight".into();
                },
                "missing blk.0.ffn_down.weight",
            ),
            (
                |h| {
                    h.tensors.last_mut().unwrap().name = "blk.0.ffn_up.weight".into();
                },
                "duplicate",
            ),
        ];
        for (mutate, expected) in cases {
            let mut header = fixture(false);
            mutate(&mut header);
            let mut output = Vec::new();
            let error = report(&mut output, &header).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
            assert!(output.is_empty());
        }
    }
}
