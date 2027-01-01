//! Synthetic E17 ledger. Compiled without the runtime or a model file.

#[derive(Clone, Copy)]
struct Fixture<'a> {
    hidden: u32,
    parent_width: u32,
    retained: &'a [u32],
}

#[derive(Debug, PartialEq, Eq)]
struct Matrix {
    rows: u32,
    columns: u32,
    structural_slots: u64,
    tail_slots: u64,
    code_bytes: u64,
    scale_bytes: u64,
}

impl Matrix {
    fn new(rows: u32, columns: u32, semantic: u64, group: u32) -> Self {
        let groups = u64::from(rows) * u64::from(columns.div_ceil(group));
        let padded = groups * u64::from(group);
        let allocated = u64::from(rows) * u64::from(columns);
        Self {
            rows,
            columns,
            structural_slots: allocated - semantic,
            tail_slots: padded - allocated,
            code_bytes: padded / 4,
            scale_bytes: groups * 2,
        }
    }

    fn packed_bytes(&self) -> u64 {
        self.code_bytes + self.scale_bytes
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct DownGroups {
    single_source: usize,
    mixed_sources: usize,
    zero_only: usize,
}

fn down_groups(retained: &[u32], width: u32, group: u32) -> DownGroups {
    let mut result = DownGroups {
        zero_only: width.div_ceil(group) as usize - retained.len().div_ceil(group as usize),
        ..DownGroups::default()
    };
    for chunk in retained.chunks(group as usize) {
        // The coordinate order is strictly increasing, so the endpoints
        // identify whether the destination group draws on one source scale.
        if chunk[0] / group == chunk[chunk.len() - 1] / group {
            result.single_source += 1;
        } else {
            result.mixed_sources += 1;
        }
    }
    result
}

impl Fixture<'_> {
    fn retained_width(self) -> Result<u32, &'static str> {
        let Some(&last) = self.retained.last() else {
            return Err("empty retained coordinates");
        };
        if self.hidden == 0
            || last >= self.parent_width
            || self.retained.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err("expected positive shapes and ascending in-range coordinates");
        }
        // Strictly increasing in-range u32 coordinates bound the length.
        Ok(self.retained.len() as u32)
    }

    fn widths(self) -> Result<[(&'static str, u32); 3], &'static str> {
        let retained = self.retained_width()?;
        let channel_alignment = 128;
        let aligned = retained
            .div_ceil(channel_alignment)
            .checked_mul(channel_alignment)
            .ok_or("aligned width overflow")?;
        Ok([
            ("masked", self.parent_width),
            ("compact", retained),
            ("aligned", aligned),
        ])
    }

    fn report_coordinates(self, layer: usize) {
        let coordinates = self
            .retained
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        println!("coordinates\t{layer}\t{}\t{coordinates}", self.parent_width);
    }

    fn report(self, layer: usize) -> Result<(), &'static str> {
        let widths = self.widths()?;
        self.report_coordinates(layer);
        let semantic = u64::from(self.hidden) * u64::from(widths[1].1);
        for (arm, width) in widths {
            for group in [64, 128] {
                let gate_up = Matrix::new(width, self.hidden, semantic, group);
                let down = Matrix::new(self.hidden, width, semantic, group);
                for (name, matrix) in [("gate", &gate_up), ("up", &gate_up), ("down", &down)] {
                    let Matrix {
                        rows,
                        columns,
                        structural_slots,
                        tail_slots,
                        code_bytes,
                        scale_bytes,
                    } = matrix;
                    let provenance = if arm != "masked" && name == "down" {
                        let groups = down_groups(self.retained, width, group);
                        format!(
                            "{}\t{}\t{}",
                            groups.single_source, groups.mixed_sources, groups.zero_only
                        )
                    } else {
                        "-\t-\t-".into()
                    };
                    println!(
                        "matrix\t{layer}\t{arm}\t{group}\t{name}\t{rows}\t{columns}\t{structural_slots}\t{tail_slots}\t{code_bytes}\t{scale_bytes}\t{}\t{provenance}",
                        matrix.packed_bytes()
                    );
                }
            }
        }
        Ok(())
    }
}

const K_BLOCK: u32 = 256;

#[derive(Debug, PartialEq, Eq)]
struct KRow {
    physical_columns: u64,
    code_bytes: u64,
    metadata_bytes: u64,
}

impl KRow {
    fn new(columns: u32, codes_per_block: u64, metadata_per_block: u64) -> Self {
        let blocks = u64::from(columns.div_ceil(K_BLOCK));
        Self {
            physical_columns: blocks * u64::from(K_BLOCK),
            code_bytes: blocks * codes_per_block,
            metadata_bytes: blocks * metadata_per_block,
        }
    }

    fn stride(&self) -> u64 {
        self.code_bytes + self.metadata_bytes
    }
}

fn report_k_block(fixture: Fixture<'_>, layer: usize) -> Result<(), &'static str> {
    let widths = fixture.widths()?;
    let semantic = u64::from(fixture.hidden) * u64::from(widths[1].1);
    for (arm, width) in widths {
        for (format, codes, metadata) in [("Q4_K", 128, 16), ("Q6_K", 192, 18)] {
            for (projection, rows, columns) in [
                ("gate", width, fixture.hidden),
                ("up", width, fixture.hidden),
                ("down", fixture.hidden, width),
            ] {
                let row = KRow::new(columns, codes, metadata);
                let input_slots = u64::from(columns);
                let tail = row.physical_columns - input_slots;
                let rows = u64::from(rows);
                let structural = rows * input_slots - semantic;
                let mixed = if projection == "down" && arm != "masked" {
                    down_groups(fixture.retained, width, K_BLOCK)
                        .mixed_sources
                        .to_string()
                } else {
                    "-".into()
                };
                let activation_zero_bytes = if projection == "down" {
                    (row.physical_columns - u64::from(widths[1].1)) * 4
                } else {
                    tail * 4
                };
                println!(
                    "native_k\t{layer}\t{arm}\t{format}\t{projection}\t{rows}\t{columns}\t{}\t{structural}\t{}\t{}\t{}\t{}\t{}\t{}\t{activation_zero_bytes}\t{mixed}",
                    row.physical_columns,
                    rows * tail,
                    row.stride(),
                    rows * row.code_bytes,
                    rows * row.metadata_bytes,
                    rows * row.stride(),
                    row.physical_columns * 4
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), &'static str> {
    let complete_group: Vec<_> = (64..128).collect();
    let split_group: Vec<_> = (0..63).chain([128, 129]).collect();
    println!(
        "record\tlayer\tparent_width\tretained_coordinates\nrecord\tlayer\tarm\tgroup\tprojection\trows\tcolumns\tstructural_slots\ttail_slots\tcode_bytes\tscale_bytes\tpacked_bytes\tsingle_source_per_row\tmixed_sources_per_row\tzero_only_per_row"
    );
    let original = [complete_group.as_slice(), split_group.as_slice()].map(|retained| Fixture {
        hidden: 96,
        parent_width: 192,
        retained,
    });
    for (layer, fixture) in original.into_iter().enumerate() {
        fixture.report(layer)?;
    }

    println!(
        "record\tlayer\tarm\tformat\tprojection\trows\tlogical_columns\tphysical_columns\tstructural_slots\ttail_slots\tstride_bytes\tcode_bytes\tmetadata_bytes\tpacked_bytes\tf32_input_bytes\tf32_input_zero_bytes\tmixed_parent_blocks_per_down_row"
    );
    for (layer, fixture) in original.into_iter().enumerate() {
        report_k_block(fixture, layer)?;
    }
    let prefix: Vec<_> = (0..257).collect();
    for (layer, width) in (255..=257).enumerate() {
        let fixture = Fixture {
            hidden: 256,
            parent_width: 512,
            retained: &prefix[..width],
        };
        fixture.report_coordinates(layer + original.len());
        report_k_block(fixture, layer + original.len())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_stride_stays_flat_through_256_then_doubles() {
        for (codes, metadata, stride) in [(128, 16, 144), (192, 18, 210)] {
            let below = KRow::new(255, codes, metadata);
            let exact = KRow::new(256, codes, metadata);
            let above = KRow::new(257, codes, metadata);
            assert_eq!(below, exact);
            assert_eq!(exact.physical_columns, 256);
            assert_eq!(exact.stride(), stride);
            assert_eq!(above.physical_columns, 512);
            assert_eq!(above.stride(), stride * 2);
        }
    }

    #[test]
    fn threshold_separates_tail_padding_from_channel_alignment() {
        let down_64 = Matrix::new(96, 64, 96 * 64, 64);
        let down_65 = Matrix::new(96, 65, 96 * 65, 64);
        let aligned_65 = Matrix::new(96, 128, 96 * 65, 64);
        assert_eq!(down_64.packed_bytes(), 1728);
        assert_eq!(down_65.packed_bytes(), 3456);
        assert_eq!(aligned_65.packed_bytes(), 3456);
        assert_eq!(down_65.tail_slots, 6048);
        assert_eq!(down_65.structural_slots, 0);
        assert_eq!(aligned_65.structural_slots, 6048);
        assert_eq!(aligned_65.tail_slots, 0);
        let gate_65 = Matrix::new(65, 96, 65 * 96, 64);
        assert_eq!(gate_65.tail_slots, 2080);
        assert_eq!(gate_65.code_bytes, 2080);
        assert_eq!(gate_65.scale_bytes, 260);
    }

    #[test]
    fn down_groups_identify_mixed_and_zero_only_scales() {
        let complete: Vec<_> = (64..128).collect();
        assert_eq!(
            down_groups(&complete, 128, 64),
            DownGroups {
                single_source: 1,
                mixed_sources: 0,
                zero_only: 1,
            }
        );
        let split: Vec<_> = (0..63).chain([128, 129]).collect();
        assert_eq!(
            down_groups(&split, 65, 64),
            DownGroups {
                single_source: 1,
                mixed_sources: 1,
                zero_only: 0,
            }
        );
        assert_eq!(
            down_groups(&split, 128, 128),
            DownGroups {
                single_source: 0,
                mixed_sources: 1,
                zero_only: 0,
            }
        );
    }

    #[test]
    fn rejects_missing_duplicate_reordered_or_out_of_bounds_coordinates() {
        for retained in [&[][..], &[3, 3], &[1, 0], &[192]] {
            let fixture = Fixture {
                hidden: 96,
                parent_width: 192,
                retained,
            };
            assert!(fixture.retained_width().is_err());
        }
    }
}
