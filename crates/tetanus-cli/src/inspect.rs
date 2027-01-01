#[cfg(test)]
mod first_token;
#[cfg(test)]
mod first_token_slice;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal_zero;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[allow(unused_imports)] // CLI wiring lands separately.
pub(crate) use metal_zero::session as metal_session;
#[cfg(test)]
mod phase_log;
#[cfg(all(test, target_os = "macos"))]
mod phase_probe;

mod execution;
mod layout;
pub(crate) mod qwen3;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Write};

use crate::inference::find_model;
use tetanus_gguf::{self as gguf, Header, Tensor};

pub(super) fn run(id: &str) -> Result<(), String> {
    let (file_bytes, header) = open_header(id)?;
    write_report(io::stdout().lock(), id, file_bytes, &header)
        .map_err(|error| format!("writing model inspection: {error}"))
}

pub(super) fn execution(id: &str) -> Result<(), String> {
    let (file_bytes, header) = open_header(id)?;
    execution::report(io::stdout().lock(), id, file_bytes, &header)
        .map_err(|error| format!("writing execution inventory: {error}"))
}

pub(super) fn descriptor(id: &str) -> Result<(), String> {
    let (_, header) = open_header(id)?;
    qwen3::report(io::stdout().lock(), &header)
        .map_err(|error| format!("Qwen3 descriptor: {error}"))
}

pub(super) fn layout(id: &str, width: Option<&str>) -> Result<(), String> {
    let width = width
        .map(|value| value.parse::<std::num::NonZeroU64>())
        .transpose()
        .map_err(|_| "retained width must be a positive integer")?;
    let (_, header) = open_header(id)?;
    layout::report(io::stdout().lock(), id, &header, width)
}

fn open_header(id: &str) -> Result<(u64, Header), String> {
    let model = find_model(id)?;
    let context =
        |error: &dyn std::fmt::Display| format!("{id} ({}): {error}", model.path.display());
    model.check_file().map_err(|error| context(&error))?;
    let file = File::open(&model.path).map_err(|error| context(&error))?;
    let metadata = file.metadata().map_err(|error| context(&error))?;
    let file_bytes = metadata.len();
    model
        .check_metadata(metadata)
        .map_err(|error| context(&error))?;
    let header = gguf::read(file, file_bytes).map_err(|error| context(&error))?;
    Ok((file_bytes, header))
}

#[derive(Default)]
struct Totals {
    count: u64,
    elements: u128,
    bytes: u128,
}

impl Totals {
    fn add(&mut self, tensor: &Tensor) {
        self.count += 1;
        self.elements += u128::from(tensor.elements);
        self.bytes += u128::from(tensor.bytes);
    }

    fn write_row(&self, mut output: impl Write, label: &str) -> io::Result<()> {
        writeln!(
            output,
            "{label}\t{}\t{}\t{}",
            self.count, self.elements, self.bytes
        )
    }
}

fn write_report(
    mut output: impl Write,
    id: &str,
    file_bytes: u64,
    header: &Header,
) -> io::Result<()> {
    let mut total = Totals::default();
    let mut by_type: BTreeMap<_, Totals> = BTreeMap::new();
    let mut by_component: BTreeMap<_, Totals> = BTreeMap::new();
    let mut by_layer: BTreeMap<_, Totals> = BTreeMap::new();
    let mut composition: BTreeMap<_, Totals> = BTreeMap::new();
    let mut expert_layouts = BTreeMap::new();
    for tensor in &header.tensors {
        let (layer, component) = classify(&tensor.name);
        total.add(tensor);
        by_type.entry(tensor.dtype).or_default().add(tensor);
        by_component.entry(component).or_default().add(tensor);
        by_layer.entry(layer).or_default().add(tensor);
        composition
            .entry((layer, component))
            .or_default()
            .add(tensor);
        if component == "routed_experts" {
            let layout = expert_layouts.entry(layer).or_insert(true);
            *layout &=
                tensor.dimensions.len() == 3 && Some(tensor.dimensions[2]) == header.expert_count;
        }
    }

    writeln!(output, "model\t{id}")?;
    writeln!(
        output,
        "architecture\t{}",
        header.architecture.escape_default()
    )?;
    writeln!(output, "gguf_version\t3")?;
    writeln!(output, "declared_blocks\t{}", optional(header.block_count))?;
    let inspected_blocks = by_layer.keys().filter(|layer| layer.is_some()).count();
    writeln!(output, "inspected_blocks\t{inspected_blocks}")?;
    writeln!(output, "stored_tensors\t{}", total.count)?;
    writeln!(output, "stored_elements\t{}", total.elements)?;
    writeln!(output, "file_bytes\t{file_bytes}")?;
    writeln!(output, "tensor_payload_bytes\t{}", total.bytes)?;
    writeln!(
        output,
        "non_payload_bytes\t{}",
        u128::from(file_bytes) - total.bytes
    )?;
    writeln!(output, "tensor_data_offset_bytes\t{}", header.data_offset)?;
    writeln!(
        output,
        "fp16_equivalent_tensor_bytes\t{}",
        total.elements * 2
    )?;
    writeln!(
        output,
        "declared_routed_experts\t{}",
        optional(header.expert_count)
    )?;
    writeln!(
        output,
        "declared_routed_experts_per_token\t{}",
        optional(header.expert_used_count)
    )?;
    writeln!(
        output,
        "declared_shared_experts\t{}",
        optional(header.expert_shared_count)
    )?;
    writeln!(
        output,
        "blocks_with_routed_expert_tensors\t{}",
        expert_layouts.keys().flatten().count()
    )?;

    writeln!(output, "\ntype\ttensors\telements\tpayload_bytes")?;
    for (dtype, totals) in &by_type {
        totals.write_row(&mut output, dtype)?;
    }
    writeln!(output, "\ncomponent\ttensors\telements\tpayload_bytes")?;
    for (component, totals) in &by_component {
        totals.write_row(&mut output, component)?;
    }
    writeln!(output, "\nblock\ttensors\telements\tpayload_bytes")?;
    for (layer, totals) in &by_layer {
        totals.write_row(&mut output, &block_label(*layer))?;
    }
    writeln!(
        output,
        "\nblock\tcomponent\ttensors\telements\tpayload_bytes"
    )?;
    for ((layer, component), totals) in &composition {
        write!(output, "{}\t", block_label(*layer))?;
        totals.write_row(&mut output, component)?;
    }
    if !expert_layouts.is_empty() {
        writeln!(
            output,
            "\nblock\trouted_payload_bytes\tpayload_bytes_per_routed_expert"
        )?;
        for (layer, evenly_stacked) in expert_layouts {
            let bytes = composition[&(layer, "routed_experts")].bytes;
            let bytes_per_expert = header
                .expert_count
                .filter(|&count| count > 0 && evenly_stacked)
                .map(|count| bytes / u128::from(count));
            writeln!(
                output,
                "{}\t{bytes}\t{}",
                block_label(layer),
                optional(bytes_per_expert)
            )?;
        }
    }
    writeln!(
        output,
        "\ntensor\tshape_ggml_order\ttype\telements\tpayload_bytes\tfile_offset_bytes"
    )?;
    for tensor in &header.tensors {
        let shape = tensor
            .dimensions
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join("x");
        writeln!(
            output,
            "{}\t{shape}\t{}\t{}\t{}\t{}",
            tensor.name.escape_default(),
            tensor.dtype,
            tensor.elements,
            tensor.bytes,
            tensor.offset
        )?;
    }
    Ok(())
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "n/a".into(), |value| value.to_string())
}

fn block_label(layer: Option<u32>) -> String {
    layer.map_or_else(|| "global".into(), |number| format!("blk.{number}"))
}

fn classify(name: &str) -> (Option<u32>, &'static str) {
    let (block, local_name) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(index, rest)| index.parse::<u32>().ok().map(|index| (Some(index), rest)))
        .unwrap_or((None, name));
    let stem = local_name.split('.').next().unwrap_or(local_name);
    let component = if stem.split('_').any(|part| part == "norm") {
        "normalization"
    } else if stem.split('_').any(|part| part == "embd") {
        "embeddings"
    } else if stem.starts_with("attn_") {
        "attention"
    } else if stem.starts_with("ssm_") {
        "state_space"
    } else if stem.starts_with("ffn_") {
        if stem.ends_with("_exps") {
            "routed_experts"
        } else if stem.ends_with("_shexp") {
            "shared_experts"
        } else if stem == "ffn_gate_inp" {
            "router"
        } else {
            "feed_forward"
        }
    } else if stem == "output" && block.is_none() {
        "output"
    } else {
        "other"
    };
    (block, component)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    type Descriptor<'a> = (&'a str, &'a [u64], u32, u64);

    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    fn fixture(descriptors: &[Descriptor<'_>], payload_len: usize) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend((descriptors.len() as u64).to_le_bytes());
        bytes.extend(7_u64.to_le_bytes());
        for (key, value) in [
            ("general.alignment", 64_u32),
            ("test-moe.block_count", 4),
            ("test-moe.expert_used_count", 2),
            ("test-moe.expert_shared_count", 1),
        ] {
            string(&mut bytes, key);
            bytes.extend(4_u32.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, "test-moe.expert_count");
        bytes.extend(10_u32.to_le_bytes());
        bytes.extend(4_u64.to_le_bytes());
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9_u32.to_le_bytes());
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(2_u64.to_le_bytes());
        string(&mut bytes, "hello");
        string(&mut bytes, "");
        string(&mut bytes, "general.architecture");
        bytes.extend(8_u32.to_le_bytes());
        string(&mut bytes, "test-moe");
        for (name, dimensions, dtype, offset) in descriptors {
            string(&mut bytes, name);
            bytes.extend((dimensions.len() as u32).to_le_bytes());
            for dimension in *dimensions {
                bytes.extend(dimension.to_le_bytes());
            }
            bytes.extend(dtype.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(64) + payload_len, 0);
        bytes
    }

    #[test]
    fn inventories_mixed_types_and_experts_with_exact_byte_counts() {
        let bytes = fixture(
            &[
                ("token_embd.weight", &[4, 8], 1, 0),
                ("blk.1.ffn_gate_exps.weight", &[256, 2, 4], 12, 64),
                ("blk.1.ffn_gate_inp.weight", &[4, 4], 0, 1216),
                ("blk.1.ffn_norm.weight", &[4], 0, 1280),
                ("blk.1.ffn_up_shexp.weight", &[4, 2], 0, 1344),
                ("blk.1.attn_q.weight", &[4, 4], 0, 1408),
                ("blk.3.ssm_a.weight", &[4], 0, 1472),
            ],
            1488,
        );
        let file_bytes = bytes.len() as u64;
        let header = gguf::read(Cursor::new(bytes), file_bytes).unwrap();
        assert_eq!(header.data_offset, file_bytes - 1488);
        let mut output = Vec::new();
        write_report(&mut output, "test-model", file_bytes, &header).unwrap();
        let report = String::from_utf8(output).unwrap();
        for row in [
            "architecture\ttest-moe",
            "declared_blocks\t4",
            "inspected_blocks\t2",
            "stored_tensors\t7",
            "stored_elements\t2128",
            "tensor_payload_bytes\t1408",
            "fp16_equivalent_tensor_bytes\t4256",
            "declared_routed_experts\t4",
            "declared_routed_experts_per_token\t2",
            "declared_shared_experts\t1",
            "blocks_with_routed_expert_tensors\t1",
            "Q4_K\t1\t2048\t1152",
            "blk.1\t5\t2092\t1328",
            "blk.1\tattention\t1\t16\t64",
            "blk.1\tnormalization\t1\t4\t16",
            "blk.1\trouter\t1\t16\t64",
            "blk.1\tshared_experts\t1\t8\t32",
            "blk.3\tstate_space\t1\t4\t16",
            "blk.1\t1152\t288",
        ] {
            assert!(report.lines().any(|line| line == row), "missing {row:?}");
        }
        let tensor_offset = header.data_offset + 64;
        assert!(report.contains(&format!(
            "blk.1.ffn_gate_exps.weight\t256x2x4\tQ4_K\t2048\t1152\t{tensor_offset}\n"
        )));
    }

    #[test]
    fn rejects_inconsistent_tensor_descriptors() {
        let cases: &[(&[Descriptor<'_>], &str)] = &[
            (&[("short_row", &[128, 2], 12, 0)], "row width"),
            (&[("huge_shape", &[u64::MAX, 2], 1, 0)], "tensor shape"),
            (
                &[("unknown_type", &[4], 255, 0)],
                "unsupported GGUF tensor type",
            ),
            (&[("outside", &[4], 1, 128)], "exceeds file size"),
            (&[("unaligned", &[4], 1, 1)], "unaligned GGUF tensor"),
            (
                &[("first", &[24], 0, 0), ("second", &[8], 0, 64)],
                "overlapping",
            ),
            (
                &[("repeated", &[8], 0, 0), ("repeated", &[8], 0, 64)],
                "duplicate",
            ),
        ];
        for (descriptors, message) in cases {
            let bytes = fixture(descriptors, 128);
            let file_bytes = bytes.len() as u64;
            let error = gguf::read(Cursor::new(bytes), file_bytes).err().unwrap();
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn rejects_truncated_header_and_oversized_string_array() {
        let mut bytes = fixture(&[("weight", &[4], 0, 0)], 16);
        let key = b"tokenizer.ggml.tokens";
        let key_start = bytes
            .windows(key.len())
            .position(|window| window == key)
            .unwrap();
        let count_offset = key_start + key.len() + 8;
        bytes[count_offset..count_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        for slice in [&bytes[..], &bytes[..count_offset]] {
            assert!(gguf::read(Cursor::new(slice), slice.len() as u64).is_err());
        }
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod joined_zero;
