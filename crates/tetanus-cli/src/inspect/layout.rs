//! E02 storage ledger. Derive shapes from the directory without reading weights.
use super::{Header, Tensor};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write;
use std::num::NonZeroU64;

const NAMES: [&str; 3] = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];

struct Projection<'a> {
    source: &'a Tensor,
    rows: u64,
    columns: u64,
}

#[derive(Debug, PartialEq)]
struct Packed {
    padding: u128,
    codes: u128,
    scales: u128,
}

impl Packed {
    fn bytes(&self) -> u128 {
        self.codes + self.scales
    }
}

impl Projection<'_> {
    fn packed(&self, group: u128) -> Packed {
        // The parser bounds the original element count to u64. Narrowing a
        // projection cannot increase it. Use u128 for row padding and totals.
        let rows = u128::from(self.rows);
        let columns = u128::from(self.columns);
        let groups = rows * columns.div_ceil(group);
        Packed {
            padding: groups * group - rows * columns,
            codes: groups * group / 4,
            scales: groups * 2,
        }
    }
}

fn projections(header: &Header, width: Option<NonZeroU64>) -> Result<Vec<Projection<'_>>, String> {
    if !matches!(header.architecture.as_str(), "qwen3" | "qwen35")
        || header.expert_count.unwrap_or(0) != 0
    {
        return Err("layout requires dense Qwen3 or Qwen3.5 text weights".into());
    }
    let count = header.block_count.ok_or("missing block count")?;
    let mut layers = BTreeMap::new();
    for tensor in &header.tensors {
        let Some((index, name)) = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
        else {
            continue;
        };
        let Some(slot) = NAMES.iter().position(|&candidate| candidate == name) else {
            continue;
        };
        let block = index.parse::<u64>().map_err(|_| "invalid block number")?;
        if block >= count || index != block.to_string() {
            return Err(format!("unexpected block number {index:?}"));
        }
        let layer = layers.entry(block).or_insert([None; 3]);
        if layer[slot].replace(tensor).is_some() {
            return Err(format!("duplicate projection in block {block}"));
        }
    }
    if count == 0 || layers.len() as u64 != count {
        return Err("incomplete dense projection inventory".into());
    }

    let mut result = Vec::new();
    for (block, tensors) in layers {
        let [Some(gate), Some(up), Some(down)] = tensors else {
            return Err(format!("missing projection in block {block}"));
        };
        // GGML stores the input dimension first. Removing a channel removes
        // one gate/up row and the corresponding down column.
        let &[hidden, channels] = gate.dimensions.as_slice() else {
            return Err(format!("expected a gate matrix in block {block}"));
        };
        if up.dimensions != [hidden, channels] || down.dimensions != [channels, hidden] {
            return Err(format!("inconsistent projection shapes in block {block}"));
        }
        let retained = width.map_or(channels, NonZeroU64::get);
        if retained > channels {
            return Err(format!(
                "retained width exceeds {channels} in block {block}"
            ));
        }
        for source in [gate, up] {
            result.push(Projection {
                source,
                rows: retained,
                columns: hidden,
            });
        }
        result.push(Projection {
            source: down,
            rows: hidden,
            columns: retained,
        });
    }
    Ok(result)
}

pub(super) fn report(
    mut output: impl Write,
    id: &str,
    header: &Header,
    width: Option<NonZeroU64>,
) -> Result<(), String> {
    let matrices = projections(header, width)?;
    let total: u128 = header.tensors.iter().map(|t| u128::from(t.bytes)).sum();
    let original: u128 = matrices.iter().map(|p| u128::from(p.source.bytes)).sum();
    let fixed = total - original;
    let mut table = format!(
        "model\t{id}\nsource_payload_bytes\t{total}\nsource_mlp_bytes\t{original}\nunchanged_bytes\t{fixed}\n"
    );
    table.push_str("\ngroup\tprojected_mlp_bytes\tprojected_payload_bytes\n");
    for group in [64, 128] {
        let packed: u128 = matrices.iter().map(|p| p.packed(group).bytes()).sum();
        writeln!(table, "{group}\t{packed}\t{}", fixed + packed).unwrap();
    }
    table.push_str(
        "\ntensor\tsource_type\tsource_bytes\trows\tcolumns\tgroup\tpadding_codes\tcode_bytes\tscale_bytes\tpacked_bytes\n",
    );
    for matrix in matrices {
        for group in [64, 128] {
            let packed = matrix.packed(group);
            writeln!(
                table,
                "{}\t{}\t{}\t{}\t{}\t{group}\t{}\t{}\t{}\t{}",
                matrix.source.name,
                matrix.source.dtype,
                matrix.source.bytes,
                matrix.rows,
                matrix.columns,
                packed.padding,
                packed.codes,
                packed.scales,
                packed.bytes(),
            )
            .unwrap();
        }
    }
    output
        .write_all(table.as_bytes())
        .map_err(|error| format!("writing layout: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Header {
        let matrix = |name: &str, columns, rows| Tensor {
            name: format!("blk.0.{name}"),
            dimensions: vec![columns, rows],
            block_elements: 1,
            block_bytes: 2,
            dtype: "F16",
            elements: columns * rows,
            bytes: columns * rows * 2,
            offset: 0,
        };
        Header {
            architecture: "qwen3".into(),
            block_count: Some(1),
            expert_count: None,
            expert_used_count: None,
            expert_shared_count: None,
            directory_end: 0,
            data_offset: 0,
            integer_metadata: Default::default(),
            float32_metadata: Default::default(),
            tensors: vec![
                matrix(NAMES[2], 130, 64),
                matrix("ffn_norm.weight", 64, 1),
                matrix(NAMES[1], 64, 130),
                matrix(NAMES[0], 64, 130),
            ],
        }
    }

    #[test]
    fn narrowing_removes_down_columns_and_preserves_other_tensors() {
        let mut out = Vec::new();
        report(&mut out, "sample", &fixture(), NonZeroU64::new(65)).unwrap();
        let text = String::from_utf8(out).unwrap();
        // G64: 130 single-group rows and 64 double-group rows.
        // G128: 194 single-group rows. The norm stays at 128 bytes.
        for row in [
            "source_payload_bytes\t50048",
            "source_mlp_bytes\t49920",
            "unchanged_bytes\t128",
            "64\t4644\t4772",
            "128\t6596\t6724",
            "blk.0.ffn_down.weight\tF16\t16640\t64\t65\t64\t4032\t2048\t256\t2304",
        ] {
            assert!(text.lines().any(|line| line == row), "{row}");
        }
    }

    #[test]
    fn full_width_counts_tail_groups_independently_per_row() {
        let header = fixture();
        let matrices = projections(&header, None).unwrap();
        assert_eq!(matrices[0].rows, 130);
        assert_eq!(matrices[2].packed(128).bytes(), 64 * 2 * 34);
        assert_eq!(matrices[2].packed(64).padding, 64 * 62);
        assert!(projections(&header, NonZeroU64::new(131)).is_err());
    }

    #[test]
    fn invalid_directories_never_produce_partial_reports() {
        for change in 0..7 {
            let mut header = fixture();
            match change {
                0 => header.block_count = Some(u64::MAX),
                1 => header.expert_count = Some(2),
                2 => header.tensors[0].dimensions.reverse(),
                3 => header.tensors[2].name = "blk.0.ffn_up.bias".into(),
                4 => header.tensors[2].name = "blk.0.ffn_gate.weight".into(),
                5 => header.architecture = "unknown".into(),
                _ => header.tensors[3].dimensions.push(1),
            }
            let mut output = Vec::new();
            assert!(report(&mut output, "bad", &header, None).is_err());
            assert!(output.is_empty());
        }
    }
}
