use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

pub(super) struct Fixture {
    pub format: PackedFormat,
    pub rows: usize,
    pub columns: usize,
    pub shape: PackedShape,
    pub packed: Vec<u8>,
    pub expanded: Vec<f32>,
    pub input: Vec<f32>,
    // Reciprocal of the common exact unit for any dot-product term.
    unit_inverse: f64,
}

impl Fixture {
    pub fn new(format: PackedFormat, rows: usize, columns: usize, tiny: bool) -> Self {
        let block_bytes = format.block_bytes();
        let stride = columns / 256 * block_bytes + usize::from(rows != 1);
        let shape = PackedShape::new(format, rows, columns, stride).unwrap();
        let mut packed = vec![0xa5; shape.weight_span()];
        let mut expanded = Vec::with_capacity(rows * columns);
        let input = (0..columns)
            .map(|column| [-1.0, 0.0, 0.125, -0.25, 0.5, 1.0, 0.25][column % 7])
            .collect();
        for row in 0..rows {
            for block in 0..columns / 256 {
                let first = row * stride + block * block_bytes;
                let bytes = &mut packed[first..first + block_bytes];
                bytes.fill(0);
                let phase = 11 * row + 19 * block;
                match format {
                    PackedFormat::Q4K => q4k(bytes, &mut expanded, phase, tiny),
                    PackedFormat::Q6K => q6k(bytes, &mut expanded, phase, tiny),
                }
            }
        }
        Self {
            format,
            rows,
            columns,
            shape,
            packed,
            expanded,
            input,
            unit_inverse: if tiny { 134_217_728.0 } else { 1024.0 },
        }
    }

    pub fn expected(&self) -> Vec<f32> {
        self.expanded
            .chunks_exact(self.columns)
            .map(|row| {
                let terms = row
                    .iter()
                    .zip(&self.input)
                    .map(|(&w, &x)| f64::from(w) * f64::from(x));
                let mut sum = 0.0;
                let mut sum_abs = 0.0;
                for term in terms {
                    let units = term * self.unit_inverse;
                    assert_eq!(units.fract(), 0.0);
                    sum += term;
                    sum_abs += units.abs();
                }
                assert!(sum_abs < f64::from(1 << 24));
                sum as f32
            })
            .collect()
    }
}

fn q4k(bytes: &mut [u8], expanded: &mut Vec<f32>, phase: usize, tiny: bool) {
    let (d, d_bits): (f32, u16) = if tiny {
        (1.0 / 16_777_216.0, 1)
    } else {
        (1.0 / 128.0, 0x2000)
    };
    let (dmin, dmin_bits): (f32, u16) = if tiny { (0.0, 0) } else { (1.0 / 32.0, 0x2800) };
    let scales = [0_u8, 17, 34, 63, 13, 26, 45, 60].map(|value| (value + (phase % 64) as u8) % 64);
    let minima = [63_u8, 0, 33, 16, 37, 2, 55, 11].map(|value| (value + (phase % 64) as u8) % 64);
    let codes: [u8; 256] = std::array::from_fn(|i| ((i * 7 + i / 16 + phase) % 16) as u8);
    // The scalar control depends on the logical array, before byte packing.
    for (group, group_codes) in codes.as_chunks::<32>().0.iter().enumerate() {
        expanded.extend(group_codes.iter().map(|&code| {
            d * f32::from(scales[group]) * f32::from(code) - dmin * f32::from(minima[group])
        }));
    }
    bytes[..2].copy_from_slice(&d_bits.to_le_bytes());
    bytes[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    for i in 0..4 {
        bytes[4 + i] = scales[i] | ((scales[i + 4] & 0x30) << 2);
        bytes[8 + i] = minima[i] | ((minima[i + 4] & 0x30) << 2);
        bytes[12 + i] = (scales[i + 4] & 15) | ((minima[i + 4] & 15) << 4);
    }
    for (pair, codes) in codes.as_chunks::<64>().0.iter().enumerate() {
        let dest = &mut bytes[16 + pair * 32..][..32];
        for (i, packed) in dest.iter_mut().enumerate() {
            *packed = codes[i] | (codes[i + 32] << 4);
        }
    }
}

fn q6k(bytes: &mut [u8], expanded: &mut Vec<f32>, phase: usize, tiny: bool) {
    let (d, d_bits): (f32, u16) = if tiny {
        (1.0 / 16_777_216.0, 1)
    } else {
        (1.0 / 128.0, 0x2000)
    };
    let scales: [i8; 16] = [
        -128, -97, -65, -33, -17, -1, 0, 1, 2, 9, 16, 31, 63, 64, 95, 127,
    ];
    let scales: [i8; 16] = std::array::from_fn(|i| scales[(i + phase) % scales.len()]);
    let codes: [u8; 256] = std::array::from_fn(|i| ((19 * i + i / 32 + phase) % 64) as u8);
    for (group, group_codes) in codes.as_chunks::<16>().0.iter().enumerate() {
        expanded.extend(
            group_codes
                .iter()
                .map(|&code| d * f32::from(scales[group]) * (f32::from(code) - 32.0)),
        );
    }
    for (half, codes) in codes.as_chunks::<128>().0.iter().enumerate() {
        for lane in 0..32 {
            let [a, b, c, d] = std::array::from_fn(|i| codes[i * 32 + lane]);
            bytes[half * 64 + lane] = (a & 15) | (c << 4);
            bytes[half * 64 + 32 + lane] = (b & 15) | (d << 4);
            bytes[128 + half * 32 + lane] =
                (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
        }
    }
    for (dest, scale) in bytes[192..208].iter_mut().zip(scales) {
        *dest = scale.to_le_bytes()[0];
    }
    bytes[208..210].copy_from_slice(&d_bits.to_le_bytes());
}

pub(super) fn cases() -> impl Iterator<Item = Fixture> {
    [PackedFormat::Q4K, PackedFormat::Q6K]
        .into_iter()
        .flat_map(|format| {
            let dense = [(1, 256), (7, 512), (7, 768), (33, 6144)]
                .into_iter()
                .map(move |(rows, columns)| Fixture::new(format, rows, columns, false));
            let mut tiny = Fixture::new(format, 1, 256, true);
            tiny.input.fill(0.0);
            tiny.input[255] = 0.125;
            assert_ne!(tiny.expected(), [0.0]);
            let probes = [0, 15, 16, 31, 32, 127, 128, 191, 255, 256, 511]
                .into_iter()
                .map(move |column| {
                    let mut probe = Fixture::new(format, 7, 512, false);
                    probe.input.fill(0.0);
                    probe.input[column] = 1.0;
                    probe
                });
            dense.chain([tiny]).chain(probes)
        })
}
