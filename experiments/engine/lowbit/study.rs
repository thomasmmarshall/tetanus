//! Offline synthetic weight reconstruction. Compile with rustc --edition 2024.
use std::fmt::Write as _;

#[derive(Clone, Copy)]
enum Arm {
    Mean,
    Fit,
    Four,
    Mixed,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Mean => "ternary_mean",
            Self::Fit => "ternary_fit",
            Self::Four => "four_bit",
            Self::Mixed => "mixed",
        }
    }
}

struct Group {
    bits: usize,
    scale: usize,
    codes: Vec<u8>,
    sse: f64,
}

fn half_values() -> Vec<f64> {
    (0..0x7c00)
        .map(|bits| {
            let exponent = bits >> 10;
            let fraction = f64::from(bits & 1023);
            if exponent == 0 {
                fraction * 2f64.powi(-24)
            } else {
                (1024.0 + fraction) * 2f64.powi(exponent - 25)
            }
        })
        .collect()
}

fn round_scale(values: &[f64], scale: f64) -> usize {
    let high = values.partition_point(|&value| value < scale);
    if high == 0 {
        return 0;
    }
    let below = scale - values[high - 1];
    let above = values[high] - scale;
    if below < above || (below == above && high % 2 == 1) {
        high - 1
    } else {
        high
    }
}

fn quantize(weights: &[f64], halves: &[f64], scale: usize, bits: usize) -> Group {
    let step = halves[scale];
    let max = if bits == 2 { 1 } else { 7 };
    let mut sse = 0.0;
    let codes = weights
        .iter()
        .map(|&weight| {
            let mut magnitude = 0;
            while step > 0.0
                && magnitude < max
                && weight.abs() > (f64::from(magnitude) + 0.5) * step
            {
                magnitude += 1;
            }
            sse += (weight.abs() - f64::from(magnitude) * step).powi(2);
            let sign = u8::from(weight < 0.0 && magnitude > 0) << (bits - 1);
            if bits == 2 && sign != 0 {
                2
            } else {
                magnitude as u8 | sign
            }
        })
        .collect();
    Group {
        bits,
        scale,
        codes,
        sse,
    }
}

fn fit(weights: &[f64], halves: &[f64]) -> Group {
    let mut magnitudes: Vec<_> = weights.iter().map(|value| value.abs()).collect();
    magnitudes.sort_by(|left, right| right.total_cmp(left));
    let mut sum = 0.0;
    let mut best = quantize(weights, halves, 0, 2);
    for (index, magnitude) in magnitudes.into_iter().enumerate() {
        sum += magnitude;
        let scale = round_scale(halves, sum / (index + 1) as f64);
        let candidate = quantize(weights, halves, scale, 2);
        if candidate.sse < best.sse || (candidate.sse == best.sse && candidate.scale < best.scale) {
            best = candidate;
        }
    }
    best
}

fn fixture(family: &str, rows: usize, cols: usize) -> Vec<f64> {
    let mut state = 0x71c0_5e01_u32;
    (0..rows * cols)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = (f64::from(state >> 24) - 128.0) / 128.0;
            match family {
                "bounded" => value,
                "outliers" if index % cols % 64 == 0 => 8.0 * value,
                "outliers" => value / 8.0,
                "ternary" if value.abs() > 0.5 => value.signum() / 2.0,
                "ternary" => 0.0,
                _ => unreachable!(),
            }
        })
        .collect()
}

fn choose_groups(arm: Arm, chunks: &[&[f64]], halves: &[f64]) -> (Vec<Group>, usize) {
    let mean = |group: &[f64]| {
        let scale = group.iter().map(|value| value.abs()).sum::<f64>() / group.len() as f64;
        quantize(group, halves, round_scale(halves, scale), 2)
    };
    let four = |group: &[f64]| {
        let largest = group.iter().map(|value| value.abs()).fold(0.0, f64::max);
        quantize(group, halves, round_scale(halves, largest / 7.0), 4)
    };
    match arm {
        Arm::Mean => (chunks.iter().map(|group| mean(group)).collect(), 0),
        Arm::Fit => (chunks.iter().map(|group| fit(group, halves)).collect(), 0),
        Arm::Four => (chunks.iter().map(|group| four(group)).collect(), 0),
        Arm::Mixed => {
            let mut fitted: Vec<_> = chunks.iter().map(|group| fit(group, halves)).collect();
            let four_bit: Vec<_> = chunks.iter().map(|group| four(group)).collect();
            let mut savings: Vec<_> = fitted
                .iter()
                .zip(&four_bit)
                .enumerate()
                .filter_map(|(index, (base, upgrade))| {
                    let saved = base.sse - upgrade.sse;
                    (saved > 0.0).then_some((index, saved))
                })
                .collect();
            savings.sort_by(|(left, a), (right, b)| b.total_cmp(a).then(left.cmp(right)));
            let upgrades = savings.len().min(chunks.len() / 4);
            let mut selected = vec![false; chunks.len()];
            for &(index, _) in savings.iter().take(upgrades) {
                selected[index] = true;
            }
            for (index, alternative) in four_bit.into_iter().enumerate() {
                if selected[index] {
                    fitted[index] = alternative;
                }
            }
            (fitted, upgrades)
        }
    }
}

fn pack(groups: &[Group], groups_per_row: usize, width: usize, mixed: bool) -> Vec<u8> {
    let mut payload = Vec::new();
    for row in groups.chunks_exact(groups_per_row) {
        if mixed {
            for bitmap in row.chunks(8) {
                payload.push(bitmap.iter().enumerate().fold(0, |byte, (index, group)| {
                    byte | (u8::from(group.bits == 4) << index)
                }));
            }
        }
        for group in row {
            let slots = 8 / group.bits;
            for start in (0..width).step_by(slots) {
                let mut byte = 0;
                for offset in 0..slots {
                    byte |= group.codes.get(start + offset).copied().unwrap_or(0)
                        << (offset * group.bits);
                }
                payload.push(byte);
            }
            payload.extend_from_slice(&(group.scale as u16).to_le_bytes());
        }
    }
    payload
}

fn main() {
    let mut args = std::env::args().skip(1);
    let command = args.next();
    assert!(args.next().is_none());
    let include_payload = command.as_deref() == Some("--payloads");
    let halves = half_values();
    if command.as_deref() == Some("--t01-fixture") {
        let mut first = [0.0; 64];
        first[..4].copy_from_slice(&[0.0, 0.5, -0.5, -0.5]);
        let groups = [fit(&first, &halves), fit(&[-0.25], &halves)];
        for byte in pack(&groups, 2, 64, false) {
            print!("{byte:02x}");
        }
        println!();
        return;
    }
    assert!(command.is_none() || include_payload);
    let suffix = if include_payload { ",payload_hex" } else { "" };
    println!(
        "family,rows,cols,group,arm,upgrades,code_bytes,scale_bytes,bitmap_bytes,padding_slots,payload_bytes,bits_per_weight,sse,source_energy,relative_l2,max_abs{suffix}"
    );

    let rows = 8;
    for family in ["bounded", "outliers", "ternary"] {
        for cols in [128_usize, 129, 255] {
            let weights = fixture(family, rows, cols);
            let energy: f64 = weights.iter().map(|value| value.powi(2)).sum();
            for width in [64, 128] {
                let groups_per_row = cols.div_ceil(width);
                let chunks: Vec<_> = weights
                    .chunks_exact(cols)
                    .flat_map(|row| row.chunks(width))
                    .collect();
                for arm in [Arm::Mean, Arm::Fit, Arm::Four, Arm::Mixed] {
                    let mixed = matches!(arm, Arm::Mixed);
                    let (groups, upgrades) = choose_groups(arm, &chunks, &halves);
                    let payload = pack(&groups, groups_per_row, width, mixed);
                    let code_bytes: usize = groups.iter().map(|group| width * group.bits / 8).sum();
                    let scale_bytes = 2 * groups.len();
                    let bitmap_bytes = if mixed {
                        rows * groups_per_row.div_ceil(8)
                    } else {
                        0
                    };
                    let padding = rows * (groups_per_row * width - cols);
                    assert_eq!(payload.len(), code_bytes + scale_bytes + bitmap_bytes);
                    let total_sse: f64 = groups.iter().map(|group| group.sse).sum();
                    let max_abs = groups
                        .iter()
                        .zip(&chunks)
                        .flat_map(|(group, weights)| {
                            group.codes.iter().zip(*weights).map(|(&code, &weight)| {
                                let magnitude = if group.bits == 2 {
                                    u8::from(code != 0)
                                } else {
                                    code & 7
                                };
                                (weight.abs() - f64::from(magnitude) * halves[group.scale]).abs()
                            })
                        })
                        .fold(0.0, f64::max);
                    let relative = if energy == 0.0 {
                        0.0
                    } else {
                        (total_sse / energy).sqrt()
                    };
                    let bpw = (payload.len() * 8) as f64 / weights.len() as f64;
                    let mut hex = String::new();
                    if include_payload {
                        hex.push(',');
                        for byte in &payload {
                            write!(hex, "{byte:02x}").unwrap();
                        }
                    }
                    println!(
                        "{family},{rows},{cols},{width},{},{upgrades},{code_bytes},{scale_bytes},{bitmap_bytes},{padding},{},{bpw:.12},{total_sse:.12},{energy:.12},{relative:.12},{max_abs:.12}{hex}",
                        arm.name(),
                        payload.len(),
                    );
                }
            }
        }
    }
}
