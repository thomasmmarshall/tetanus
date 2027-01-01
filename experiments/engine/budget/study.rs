const GROUP: usize = 64;
const ROWS: usize = 2;
const HEADER: usize = 16;

struct Block {
    codes: Vec<u8>,
    scale: f32,
    sse: f64,
}

fn quantize(weights: &[f64], bits: usize) -> Block {
    let limit = (1 << (bits - 1)) - 1;
    let peak = weights.iter().map(|w| w.abs()).fold(0.0, f64::max);
    let scale = (peak / f64::from(limit)) as f32;
    let step = f64::from(scale);
    let mut sse = 0.0;
    let codes = weights
        .iter()
        .map(|&weight| {
            let magnitude = (0..limit)
                .take_while(|&m| step > 0.0 && weight.abs() > (f64::from(m) + 0.5) * step)
                .count();
            sse += (weight.abs() - magnitude as f64 * step).powi(2);
            match (bits, magnitude, weight < 0.0) {
                (2, 1, true) => 2,
                (_, 0, _) => 0,
                (_, _, true) => ((1 << (bits - 1)) | magnitude) as u8,
                _ => magnitude as u8,
            }
        })
        .collect();
    Block { codes, scale, sse }
}

#[derive(Default)]
struct Ledger {
    tags: usize,
    scales: usize,
    codes: usize,
    alignment: usize,
}

impl Ledger {
    fn useful(&self) -> usize {
        HEADER + self.tags + self.scales + self.codes + self.alignment
    }
}

fn ledger(bits: &[usize], groups: usize, mixed: bool) -> Ledger {
    let mut result = Ledger::default();
    for row in bits.chunks_exact(groups) {
        let tags = usize::from(mixed);
        let scales = 4 * groups;
        let codes = row.iter().sum::<usize>() * GROUP / 8;
        let used = tags + scales + codes;
        result.tags += tags;
        result.scales += scales;
        result.codes += codes;
        result.alignment += used.next_multiple_of(8) - used;
    }
    result
}

fn widths(mask: usize, count: usize) -> Vec<usize> {
    (0..count)
        .map(|group| 2 + 2 * (mask >> group & 1))
        .collect()
}

fn select(blocks: &[[Block; 3]], groups: usize, budget: usize) -> Vec<usize> {
    let mut best = None;
    for mask in 0..(1 << blocks.len()) {
        let bits = widths(mask, blocks.len());
        let useful = ledger(&bits, groups, true).useful();
        if useful > budget {
            continue;
        }
        let loss: f64 = bits
            .iter()
            .zip(blocks)
            .map(|(&b, block)| block[b - 2].sse)
            .sum();
        let score = (loss, useful, mask);
        if best.is_none_or(|current| score < current) {
            best = Some(score);
        }
    }
    widths(best.expect("all-two-bit allocation fits").2, blocks.len())
}

fn pack(bits: &[usize], blocks: &[[Block; 3]], cols: usize, mixed: bool, budget: usize) -> Vec<u8> {
    let groups = cols.div_ceil(GROUP);
    let mut result = b"BP01".to_vec();
    result.extend((ROWS as u16).to_le_bytes());
    result.extend((cols as u16).to_le_bytes());
    result.extend([GROUP as u8, if mixed { 0 } else { 3 }, 0, 0]);
    result.extend((budget as u32).to_le_bytes());
    for (row, blocks) in bits.chunks_exact(groups).zip(blocks.chunks_exact(groups)) {
        let start = result.len();
        if mixed {
            let bitmap = row
                .iter()
                .enumerate()
                .fold(0, |map, (i, &b)| map | (u8::from(b == 4) << i));
            result.push(bitmap);
        }
        for (&b, options) in row.iter().zip(blocks) {
            let block = &options[b - 2];
            let start = result.len();
            result.resize(start + b * GROUP / 8, 0);
            for (slot, &code) in block.codes.iter().enumerate() {
                let first = slot * b;
                for bit in 0..b {
                    let pos = first + bit;
                    result[start + pos / 8] |= ((code >> bit) & 1) << (pos % 8);
                }
            }
            result.extend(block.scale.to_le_bytes());
        }
        result.resize(start + (result.len() - start).next_multiple_of(8), 0);
    }
    assert_eq!(result.len(), ledger(bits, groups, mixed).useful());
    assert!(result.len() <= budget);
    result.resize(budget, 0);
    result
}

fn decode_and_score(payload: &[u8], weights: &[f64]) -> f64 {
    assert_eq!(&payload[..4], b"BP01");
    let rows = usize::from(u16::from_le_bytes(payload[4..6].try_into().unwrap()));
    let cols = usize::from(u16::from_le_bytes(payload[6..8].try_into().unwrap()));
    let group = usize::from(payload[8]);
    let mode = payload[9];
    assert!(mode == 0 || mode == 3);
    assert_eq!(payload[10..12], [0, 0]);
    assert_eq!(
        u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize,
        payload.len()
    );
    assert_eq!(rows * cols, weights.len());
    let mut loss = 0.0;
    let mut cursor = 16;
    for row in weights.chunks_exact(cols) {
        let start = cursor;
        let map = if mode == 0 {
            cursor += 1;
            payload[start]
        } else {
            0
        };
        assert_eq!(map >> cols.div_ceil(group), 0);
        for (i, source) in row.chunks(group).enumerate() {
            let b = if mode == 0 {
                2 + 2 * usize::from(map >> i & 1)
            } else {
                3
            };
            let size = b * group / 8;
            let data = &payload[cursor..cursor + size];
            let step = f64::from(f32::from_le_bytes(
                payload[cursor + size..cursor + size + 4]
                    .try_into()
                    .unwrap(),
            ));
            assert!(step.is_finite() && step.is_sign_positive());
            // Stream codes through a byte accumulator independently of the bitwise packer.
            let (mut accumulator, mut available) = (0u16, 0);
            let mut bytes = data.iter();
            for slot in 0..group {
                if available < b {
                    accumulator |= u16::from(*bytes.next().unwrap()) << available;
                    available += 8;
                }
                let code = accumulator & ((1 << b) - 1);
                accumulator >>= b;
                available -= b;
                let value = if b == 2 {
                    [0.0, 1.0, -1.0][usize::from(code)]
                } else {
                    let sign = 1 << (b - 1);
                    assert_ne!(code, sign);
                    if code < sign {
                        f64::from(code)
                    } else {
                        -f64::from(code - sign)
                    }
                };
                if let Some(&weight) = source.get(slot) {
                    loss += (weight - value * step).powi(2);
                } else {
                    assert_eq!(code, 0);
                }
            }
            cursor += size + 4;
        }
        let aligned = start + (cursor - start).next_multiple_of(8);
        assert!(payload[cursor..aligned].iter().all(|&byte| byte == 0));
        cursor = aligned;
    }
    assert!(payload[cursor..].iter().all(|&byte| byte == 0));
    loss
}

fn fixture(family: &str, cols: usize) -> Vec<f64> {
    let mut state = 0x41e0_51d1_u32;
    (0..ROWS * cols)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (f64::from(state >> 24) - 128.0) / 128.0;
            let column = i % cols;
            match family {
                "bounded" => v,
                "concentrated" if column < GROUP => 4.0 * v,
                "concentrated" if v.abs() > 0.5 => v.signum() / 8.0,
                "outliers" if column % GROUP == 0 => 8.0 * v,
                "outliers" => v / 8.0,
                _ => 0.0,
            }
        })
        .collect()
}

fn check_controls() {
    let weights = [-1.0, 1.0, -7.0, 3.0];
    let blocks: Vec<_> = weights
        .chunks_exact(2)
        .map(|w| [quantize(w, 2), quantize(w, 3), quantize(w, 4)])
        .collect();

    // Two 32-byte fixed rows leave exactly enough for a mixed 24-byte
    // row and a 40-byte row. The first row reconstructs at two bits.
    let bits = select(&blocks, 1, 80);
    assert_eq!(bits, [2, 4]);
    let payload = pack(&bits, &blocks, 2, true, 80);
    let mut expected = [0u8; 80];
    expected[..16].copy_from_slice(b"BP01\x02\0\x02\0\x40\0\0\0\x50\0\0\0");
    expected[17] = 0x06;
    expected[33..37].copy_from_slice(&[0, 0, 0x80, 0x3f]);
    expected[40] = 1;
    expected[41] = 0x3f;
    expected[73..77].copy_from_slice(&[0, 0, 0x80, 0x3f]);
    assert_eq!(payload, expected);
    assert_eq!(decode_and_score(&expected, &weights), 0.0);
}

fn main() {
    check_controls();
    println!(
        "family,rows,columns,arm,total_bytes,used_bytes,header_bytes,tag_bytes,scale_bytes,code_bytes,row_padding_bytes,slack_bytes,padding_slots,four_bit_groups,sse"
    );
    for family in ["bounded", "concentrated", "outliers", "zero"] {
        for cols in [128_usize, 129, 255] {
            let groups = cols.div_ceil(GROUP);
            let weights = fixture(family, cols);
            let blocks: Vec<_> = weights
                .chunks_exact(cols)
                .flat_map(|row| row.chunks(GROUP))
                .map(|block| [quantize(block, 2), quantize(block, 3), quantize(block, 4)])
                .collect();
            let fixed = vec![3; ROWS * groups];
            let budget = ledger(&fixed, groups, false).useful();
            let mixed = select(&blocks, groups, budget);
            for (arm, bits) in [("fixed", fixed), ("mixed", mixed)] {
                let ledger = ledger(&bits, groups, arm == "mixed");
                let used = ledger.useful();
                let payload = pack(&bits, &blocks, cols, arm == "mixed", budget);
                let loss = decode_and_score(&payload, &weights);
                let direct: f64 = bits
                    .iter()
                    .zip(&blocks)
                    .map(|(&b, block)| block[b - 2].sse)
                    .sum();
                assert!((loss - direct).abs() <= 1e-9);
                let padding = ROWS * (groups * GROUP - cols);
                let upgraded = bits.iter().filter(|&&b| b == 4).count();
                println!(
                    "{family},{ROWS},{cols},{arm},{budget},{used},{HEADER},{},{},{},{},{},{padding},{upgraded},{loss:.10}",
                    ledger.tags,
                    ledger.scales,
                    ledger.codes,
                    ledger.alignment,
                    budget - used
                );
            }
        }
    }
}
