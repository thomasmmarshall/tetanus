//! Synthetic T02 correctness screen. The physical GPU test is explicitly opt-in.

const ROWS: usize = 7;
const MAX_COLUMNS: usize = 4097;
const WIDTHS: [usize; 2] = [64, 128];

struct Fixture {
    columns: usize,
    width: usize,
    packed: Vec<u8>,
    expanded: Vec<u16>,
    input: Vec<u16>,
    expected: [f32; ROWS],
}

// Exact binary fractions and their binary16 encodings. This avoids depending
// on the training quantiser or the packed decoder to construct the control.
const SCALES: [(f32, u16); 4] = [
    (0.28125, 0x3480),
    (0.5, 0x3800),
    (1.0, 0x3c00),
    (2.0, 0x4000),
];
const INPUTS: [(f32, u16); 5] = [
    (1.0, 0x3c00),
    (-0.5, 0xb800),
    (2.0, 0x4000),
    (-1.0, 0xbc00),
    (0.25, 0x3400),
];

fn sign(row: usize, col: usize, columns: usize, width: usize) -> i8 {
    match row {
        0 => 0,
        1 => 1,
        2 => -1,
        3 => [1, -1, 0, 1, 0, -1, 1][col % 7],
        4 => i8::from(col == width - 1),
        5 => -i8::from(col == width),
        6 => i8::from(col == columns - 1),
        _ => unreachable!(),
    }
}

fn fixture(columns: usize, width: usize) -> Fixture {
    assert!((1..=MAX_COLUMNS).contains(&columns) && WIDTHS.contains(&width));
    let mut packed = Vec::new();
    let mut expanded = Vec::new();
    let input = (0..columns).map(|i| INPUTS[i % INPUTS.len()].1).collect();
    let mut expected = [0.0; ROWS];
    for (row, sum) in expected.iter_mut().enumerate() {
        for (group, first) in (0..columns).step_by(width).enumerate() {
            let (scale, bits) = SCALES[(group + row) % SCALES.len()];
            let start = packed.len();
            packed.resize(start + width / 4, 0);
            for col in first..columns.min(first + width) {
                let s = sign(row, col, columns, width);
                *sum += f32::from(s) * scale * INPUTS[col % INPUTS.len()].0;
                let (code, half) = match s {
                    1 => (1, bits),
                    -1 => (2, bits | 0x8000),
                    0 => (0, 0),
                    _ => unreachable!(),
                };
                expanded.push(half);
                let i = col - first;
                packed[start + i / 4] |= code << (2 * (i % 4));
            }
            packed.extend_from_slice(&bits.to_le_bytes());
        }
    }
    Fixture {
        columns,
        width,
        packed,
        expanded,
        input,
        expected,
    }
}

impl Fixture {
    fn validate(&self) -> Result<(), &'static str> {
        let Self { columns, width, .. } = *self;
        if !WIDTHS.contains(&width) || !(1..=MAX_COLUMNS).contains(&columns) {
            return Err("shape");
        }
        let groups = columns.div_ceil(width);
        let stride = width / 4 + 2;
        if self.packed.len() != ROWS * groups * stride
            || self.expanded.len() != ROWS * columns
            || self.input.len() != columns
        {
            return Err("length");
        }
        for (n, block) in self.packed.chunks_exact(stride).enumerate() {
            let scale = u16::from_le_bytes([block[stride - 2], block[stride - 1]]);
            if scale > 0x7bff && scale != 0x8000 {
                return Err("scale");
            }
            for i in 0..width {
                let code = block[i / 4] >> (2 * (i % 4)) & 3;
                if code == 3 {
                    return Err("reserved code");
                }
                if n % groups * width + i >= columns && code != 0 {
                    return Err("padding");
                }
            }
        }
        Ok(())
    }
}

// First two rows are T01's literal 2x5 fixture. Five zero rows complete
// this screen's fixed-height dispatch, without changing either row offset.
fn wire_case() -> Fixture {
    let mut packed = vec![0; ROWS * 18];
    packed[0] = 0x91;
    packed[1] = 2;
    packed[17] = 0x38;
    packed[18] = 6;
    packed[19] = 1;
    packed[35] = 0x40;
    let mut expanded = vec![0; ROWS * 5];
    expanded[..5].copy_from_slice(&[0x3800, 0, 0x3800, 0xb800, 0xb800]);
    expanded[5..10].copy_from_slice(&[0xc000, 0x4000, 0, 0, 0x4000]);
    Fixture {
        columns: 5,
        width: 64,
        packed,
        expanded,
        input: vec![0x3c00, 0xc000, 0x4200, 0, 0x3800],
        expected: [1.75, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }
}

fn cases() -> impl Iterator<Item = Fixture> {
    WIDTHS.into_iter().flat_map(|g| {
        [1, 3, 4, 5, g - 1, g, g + 1, 2 * g + 3, 4096, MAX_COLUMNS]
            .into_iter()
            .map(move |cols| fixture(cols, g))
    })
}

#[test]
fn verify_host_controls() {
    for case in cases().chain([wire_case()]) {
        case.validate().unwrap();
        // Decode in a separate pass from literal bits. Only the finite set
        // of values used in these dyadic development fixtures is needed.
        let value = |bits| match bits {
            0 => 0.0_f32,
            0x3400 => 0.25,
            0x3480 => 0.28125,
            0x3800 => 0.5,
            0x3c00 => 1.0,
            0x4000 => 2.0,
            0x4200 => 3.0,
            0xb480 => -0.28125,
            0xb800 => -0.5,
            0xbc00 => -1.0,
            0xc000 => -2.0,
            _ => panic!("unknown fixture bits"),
        };
        let stride = case.width / 4 + 2;
        let bytes_per_row = case.packed.len() / ROWS;
        for (row, bytes) in case.packed.chunks_exact(bytes_per_row).enumerate() {
            let mut sum = 0.0;
            for (col, &x) in case.input.iter().enumerate() {
                let block = &bytes[col / case.width * stride..];
                let scale = value(u16::from_le_bytes([block[stride - 2], block[stride - 1]]));
                let b = block[col % case.width / 4];
                let weight = scale * [0.0, 1.0, -1.0][usize::from((b >> (2 * (col % 4))) & 3)];
                assert_eq!(weight, value(case.expanded[row * case.columns + col]));
                sum += weight * value(x);
            }
            assert_eq!(sum, case.expected[row]);
        }
    }
}

#[test]
fn reject_invalid_bindings_before_dispatch() {
    for g in WIDTHS {
        let mut case = fixture(g + 1, g);
        case.width = 0;
        assert_eq!(case.validate(), Err("shape"));
        case.width = g;
        case.columns = usize::MAX;
        assert_eq!(case.validate(), Err("shape"));
        case.columns = g + 1;
        for scale in [0x0000_u16, 0x0001, 0x7bff, 0x8000] {
            case.packed[g / 4..g / 4 + 2].copy_from_slice(&scale.to_le_bytes());
            case.validate().unwrap();
        }
        for scale in [0x8001_u16, 0x7c00, 0x7e00, 0xfc00] {
            case.packed[g / 4..g / 4 + 2].copy_from_slice(&scale.to_le_bytes());
            assert_eq!(case.validate(), Err("scale"));
        }

        let mut case = fixture(g + 1, g);
        case.packed[0] = 3 << 6;
        assert_eq!(case.validate(), Err("reserved code"));
        case.packed[0] = 0;
        case.packed[g / 4 + 2] = 1 << 2;
        assert_eq!(case.validate(), Err("padding"));
        case.packed.pop();
        assert_eq!(case.validate(), Err("length"));
        let mut case = fixture(g, g);
        case.expanded.pop();
        assert_eq!(case.validate(), Err("length"));
        let mut case = fixture(g, g);
        case.input.pop();
        assert_eq!(case.validate(), Err("length"));
    }
}

#[cfg(target_os = "macos")]
#[path = "ternary/gpu.rs"]
mod gpu;
