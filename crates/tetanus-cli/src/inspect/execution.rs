use std::collections::BTreeMap;
use std::io::{self, Write};

use tetanus_gguf::{Header, Tensor};

pub(super) const LAYER_WEIGHTS: [(&str, &str); 11] = [
    ("attn_norm", "normalization"),
    ("attn_q", "attention"),
    ("attn_k", "attention"),
    ("attn_v", "attention"),
    ("attn_q_norm", "normalization"),
    ("attn_k_norm", "normalization"),
    ("attn_output", "attention"),
    ("ffn_norm", "normalization"),
    ("ffn_gate", "feed_forward"),
    ("ffn_up", "feed_forward"),
    ("ffn_down", "feed_forward"),
];

pub(super) struct Read<'a> {
    name: String,
    pub(super) source: &'a Tensor,
    component: &'static str,
    access: &'static str,
    without_logits: u128,
    with_logits: u128,
}

impl<'a> Read<'a> {
    fn new(
        name: String,
        source: &'a Tensor,
        component: &'static str,
        access: &'static str,
    ) -> Self {
        let bytes = u128::from(source.bytes);
        let (without_logits, with_logits) = match access {
            "selected_row" => {
                let row = u128::from(source.row_bytes());
                (row, row)
            }
            "logits_only" => (0, bytes),
            _ => (bytes, bytes),
        };
        Self {
            name,
            source,
            component,
            access,
            without_logits,
            with_logits,
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn scale_bytes(tensor: &Tensor) -> io::Result<u64> {
    match tensor.dtype {
        "F32" => Ok(0),
        "Q4_K" => Ok(16),
        "Q6_K" => Ok(18),
        _ => Err(invalid(format!(
            "unsupported hot type {} for {}",
            tensor.dtype, tensor.name
        ))),
    }
}

struct FileBytes {
    payload: u64,
    gaps: u64,
    trailing: u64,
}

fn file_accounting(header: &Header, file_bytes: u64) -> io::Result<FileBytes> {
    let mut tensors: Vec<_> = header.tensors.iter().collect();
    tensors.sort_unstable_by_key(|tensor| tensor.offset);
    let mut end = header.data_offset;
    let mut gaps = 0;
    let mut payload = 0;
    for tensor in tensors {
        gaps += tensor
            .offset
            .checked_sub(end)
            .ok_or_else(|| invalid("overlapping tensor ranges"))?;
        end = tensor
            .offset
            .checked_add(tensor.bytes)
            .filter(|&end| end <= file_bytes)
            .ok_or_else(|| invalid("tensor range exceeds file size"))?;
        payload += tensor.bytes;
    }
    Ok(FileBytes {
        payload,
        gaps,
        trailing: file_bytes - end,
    })
}

pub(super) struct Inventory<'a> {
    pub(super) reads: Vec<Read<'a>>,
    kv_elements_per_token: u128,
}

pub(super) fn inventory(header: &Header) -> io::Result<Inventory<'_>> {
    if header.architecture != "qwen3" || header.expert_count.is_some_and(|count| count > 0) {
        return Err(invalid("execution inventory requires dense Qwen3"));
    }
    let metadata = |suffix| {
        let key = format!("qwen3.{suffix}");
        header
            .integer_metadata
            .get(&key)
            .copied()
            .filter(|&value| value > 0)
            .ok_or_else(|| invalid(format!("missing or zero metadata {key}")))
    };
    let blocks = metadata("block_count")?;
    if blocks > header.tensors.len() as u64 / LAYER_WEIGHTS.len() as u64 {
        return Err(invalid("not enough tensors for declared Qwen3 blocks"));
    }
    let hidden = metadata("embedding_length")?;
    let intermediate = metadata("feed_forward_length")?;
    let head_dim = metadata("attention.key_length")?;
    let heads = metadata("attention.head_count")?;
    let kv_heads = metadata("attention.head_count_kv")?;
    if !heads.is_multiple_of(kv_heads) || metadata("attention.value_length")? != head_dim {
        return Err(invalid("unsupported Qwen3 key/value dimensions"));
    }
    let query_width = head_dim
        .checked_mul(heads)
        .ok_or_else(|| invalid("query width overflow"))?;
    let kv_width = head_dim
        .checked_mul(kv_heads)
        .ok_or_else(|| invalid("key/value width overflow"))?;

    let mut tensors: BTreeMap<_, _> = header
        .tensors
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor))
        .collect();
    if tensors.len() != header.tensors.len() {
        return Err(invalid("duplicate Qwen3 tensor names"));
    }
    let embedding = tensors
        .remove("token_embd.weight")
        .ok_or_else(|| invalid("missing token_embd.weight"))?;
    let [embedding_width, _] = embedding.dimensions.as_slice() else {
        return Err(invalid("expected a matrix for token_embd.weight"));
    };
    if *embedding_width != hidden {
        return Err(invalid(
            "token_embd.weight width differs from embedding length",
        ));
    }
    let output = tensors.remove("output.weight").unwrap_or(embedding);
    if output.dimensions != embedding.dimensions {
        return Err(invalid(
            "output.weight shape differs from token_embd.weight",
        ));
    }
    let mut reads = vec![
        Read::new(
            embedding.name.clone(),
            embedding,
            "embeddings",
            "selected_row",
        ),
        Read::new("output.weight".into(), output, "output", "logits_only"),
    ];

    let mut add = |name: String, shape: &[u64], component, access| {
        let tensor = tensors
            .remove(name.as_str())
            .ok_or_else(|| invalid(format!("missing {name}")))?;
        if tensor.dimensions != shape {
            return Err(invalid(format!("unexpected shape for {name}")));
        }
        reads.push(Read::new(name, tensor, component, access));
        Ok(())
    };
    add(
        "output_norm.weight".into(),
        &[hidden],
        "normalization",
        "logits_only",
    )?;
    for layer in 0..blocks {
        for (role, component) in LAYER_WEIGHTS {
            let shape: &[u64] = match role {
                "attn_norm" | "ffn_norm" => &[hidden],
                "attn_q" => &[hidden, query_width],
                "attn_k" | "attn_v" => &[hidden, kv_width],
                "attn_q_norm" | "attn_k_norm" => &[head_dim],
                "attn_output" => &[query_width, hidden],
                "ffn_gate" | "ffn_up" => &[hidden, intermediate],
                "ffn_down" => &[intermediate, hidden],
                _ => unreachable!("unregistered Qwen3 role"),
            };
            add(
                format!("blk.{layer}.{role}.weight"),
                shape,
                component,
                "full",
            )?;
        }
    }
    if let Some(name) = tensors.keys().next() {
        return Err(invalid(format!("unaccounted Qwen3 tensor {name}")));
    }
    for read in &reads {
        scale_bytes(read.source)?;
    }
    Ok(Inventory {
        reads,
        kv_elements_per_token: u128::from(blocks) * u128::from(kv_width) * 2,
    })
}

pub(super) fn report(
    mut output: impl Write,
    id: &str,
    file_bytes: u64,
    header: &Header,
) -> io::Result<()> {
    let inventory = inventory(header)?;
    let file = file_accounting(header, file_bytes)?;
    writeln!(output, "model\t{id}")?;
    for (label, bytes) in [
        ("file_bytes", file_bytes),
        ("header_and_directory_bytes", header.directory_end),
        (
            "header_alignment_bytes",
            header.data_offset - header.directory_end,
        ),
        ("tensor_payload_bytes", file.payload),
        ("inter_tensor_and_leading_data_gap_bytes", file.gaps),
        ("trailing_bytes", file.trailing),
    ] {
        writeln!(output, "{label}\t{bytes}")?;
    }
    writeln!(
        output,
        "kv_state_elements_per_cached_token\t{}",
        inventory.kv_elements_per_token
    )?;
    writeln!(
        output,
        "\nlogical_tensor\tstored_tensor\tcomponent\taccess\tshape_ggml_order\tdtype\tblock_elements\tblock_bytes\tscale_bytes_per_block\trow_bytes\tfile_offset_bytes\tsource_payload_bytes\tlogical_bytes_no_logits\tlogical_bytes_with_logits"
    )?;
    let mut components = BTreeMap::<_, (u128, u128)>::new();
    let mut total = (0, 0);
    for read in inventory.reads {
        let tensor = read.source;
        let shape = tensor
            .dimensions
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x");
        writeln!(
            output,
            "{}\t{}\t{}\t{}\t{shape}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            read.name,
            tensor.name,
            read.component,
            read.access,
            tensor.dtype,
            tensor.block_elements,
            tensor.block_bytes,
            scale_bytes(tensor)?,
            tensor.row_bytes(),
            tensor.offset,
            tensor.bytes,
            read.without_logits,
            read.with_logits
        )?;
        let component = components.entry(read.component).or_default();
        component.0 += read.without_logits;
        component.1 += read.with_logits;
        total.0 += read.without_logits;
        total.1 += read.with_logits;
    }
    writeln!(
        output,
        "\ncomponent\tlogical_bytes_no_logits\tlogical_bytes_with_logits"
    )?;
    for (component, (without_logits, with_logits)) in components {
        writeln!(output, "{component}\t{without_logits}\t{with_logits}")?;
    }
    writeln!(output, "total\t{}\t{}", total.0, total.1)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::inspect) fn fixture(untied: bool) -> (Header, u64) {
        let mut tensors = Vec::new();
        let mut offset = 640;
        let mut tensor = |name: &str, dimensions: &[u64], dtype, block_elements, block_bytes| {
            let elements = dimensions.iter().product::<u64>();
            let bytes = elements / block_elements * block_bytes;
            tensors.push(Tensor {
                name: name.into(),
                dimensions: dimensions.into(),
                dtype,
                elements,
                bytes,
                offset,
                block_elements,
                block_bytes,
            });
            offset += bytes.next_multiple_of(32);
        };
        tensor("token_embd.weight", &[256, 3], "Q4_K", 256, 144);
        if untied {
            tensor("output.weight", &[256, 3], "Q6_K", 256, 210);
        }
        tensor("output_norm.weight", &[256], "F32", 1, 4);
        for (name, shape) in [
            ("attn_norm", &[256][..]),
            ("attn_q", &[256, 8]),
            ("attn_k", &[256, 4]),
            ("attn_v", &[256, 4]),
            ("attn_q_norm", &[4]),
            ("attn_k_norm", &[4]),
            ("attn_output", &[8, 256]),
            ("ffn_norm", &[256]),
            ("ffn_gate", &[256, 512]),
            ("ffn_up", &[256, 512]),
            ("ffn_down", &[512, 256]),
        ] {
            tensor(&format!("blk.0.{name}.weight"), shape, "F32", 1, 4);
        }
        let header = Header {
            architecture: "qwen3".into(),
            block_count: Some(1),
            expert_count: None,
            expert_used_count: None,
            expert_shared_count: None,
            directory_end: 600,
            data_offset: 608,
            tensors,
            integer_metadata: [
                ("block_count", 1),
                ("embedding_length", 256),
                ("feed_forward_length", 512),
                ("attention.key_length", 4),
                ("attention.value_length", 4),
                ("attention.head_count", 2),
                ("attention.head_count_kv", 1),
            ]
            .map(|(key, value)| (format!("qwen3.{key}"), value))
            .into(),
            float32_metadata: BTreeMap::new(),
        };
        (header, offset + 7)
    }

    #[test]
    fn accounts_for_tied_and_untied_output_reads_and_storage() {
        // Dense layer: 3 x 512 KiB of MLP, 24 KiB of attention
        // matrices, and 2 KiB + 32 B of normalization weights.
        let layer_bytes = 1_599_520;
        for (untied, output_tensor, output_bytes, gaps, file_bytes) in [
            (false, "token_embd.weight", 432, 80, 1_601_671),
            (true, "output.weight", 630, 90, 1_602_311),
        ] {
            let (header, len) = fixture(untied);
            let mut output = Vec::new();
            report(&mut output, "test", len, &header).unwrap();
            let output = String::from_utf8(output).unwrap();
            let stored_output_bytes = if untied { output_bytes } else { 0 };
            assert_eq!(len, file_bytes);
            for line in [
                format!("file_bytes\t{file_bytes}"),
                "header_and_directory_bytes\t600".into(),
                "header_alignment_bytes\t8".into(),
                format!("tensor_payload_bytes\t{}", layer_bytes + 432 + 1024 + stored_output_bytes),
                format!("inter_tensor_and_leading_data_gap_bytes\t{gaps}"),
                "trailing_bytes\t7".into(),
                "kv_state_elements_per_cached_token\t8".into(),
                "token_embd.weight\ttoken_embd.weight\tembeddings\tselected_row\t256x3\tQ4_K\t256\t144\t16\t144\t640\t432\t144\t144".into(),
                format!("output\t0\t{output_bytes}"),
                format!("total\t{}\t{}", layer_bytes + 144, layer_bytes + 144 + 1024 + output_bytes),
            ] {
                assert!(output.lines().any(|row| row == line), "missing {line}");
            }
            assert!(
                output
                    .lines()
                    .any(|row| row.starts_with(&format!("output.weight\t{output_tensor}\t")))
            );
        }
    }

    #[test]
    fn rejects_hot_tensors_without_a_supported_role_or_layout() {
        let (mut header, len) = fixture(false);
        let last = header.tensors.len() - 1;
        header.tensors[last].dtype = "F16";
        assert!(
            report(io::sink(), "test", len, &header)
                .unwrap_err()
                .to_string()
                .contains("unsupported hot type")
        );
        header.tensors[last].dtype = "F32";
        header.tensors[last].dimensions.swap(0, 1);
        assert!(
            report(io::sink(), "test", len, &header)
                .unwrap_err()
                .to_string()
                .contains("unexpected shape")
        );
        header.tensors[last].dimensions.swap(0, 1);
        header.tensors.push(Tensor {
            name: "blk.0.unhandled.weight".into(),
            dimensions: vec![1],
            block_elements: 1,
            block_bytes: 4,
            dtype: "F32",
            elements: 1,
            bytes: 4,
            offset: len + 25,
        });
        assert!(
            report(io::sink(), "test", len, &header)
                .unwrap_err()
                .to_string()
                .contains("unaccounted Qwen3 tensor")
        );
    }
}
