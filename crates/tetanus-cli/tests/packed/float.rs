use std::{
    fs::File,
    io::{Read, Write},
    process::{Command, Stdio},
};

use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

use super::{Matrix, Screen};

#[path = "../support/metal_error.rs"]
mod metal_error;

const ROWS: usize = 7;
const CASES: usize = 76;
const MAX_ARCHIVE_BYTES: u64 = 8 * 1024 * 1024;
const ARCHIVE_SHA256: &str = "af4a880c6d995f5a869e13308730f6f04ec138f9e2c0a5637156c04f67a5bd3e";
const U: f64 = 1.0 / 16_777_216.0;

struct Archive<'a>(&'a [u8]);

impl<'a> Archive<'a> {
    fn take(&mut self, bytes: usize) -> &'a [u8] {
        let (head, tail) = self
            .0
            .split_at_checked(bytes)
            .expect("truncated E05 fixture");
        self.0 = tail;
        head
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn floats(&mut self, count: usize) -> Vec<f32> {
        self.take(count * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| f32::from_le_bytes(bytes))
            .collect()
    }
}

fn report(
    prefix: &str,
    path: &str,
    actual: &[f32],
    references: &[f64; ROWS],
    magnitudes: &[f64; ROWS],
) {
    let aggregate = metal_error::compare(actual, references, None)
        .unwrap_or_else(|error| panic!("{prefix},{path}: {error:?}"));
    assert_eq!(aggregate.verdict, metal_error::Verdict::Unchecked);
    let mut worst = 0;
    let mut max_abs = 0.0_f64;
    let mut max_relative = None::<f64>;
    let mut max_normalized = None::<f64>;
    for (row, ((&value, &reference), &magnitude)) in
        actual.iter().zip(references).zip(magnitudes).enumerate()
    {
        let abs = (f64::from(value) - reference).abs();
        assert!(
            magnitude.is_finite() && magnitude >= reference.abs(),
            "{prefix},{path}, row {row}: invalid F64 sum of magnitudes"
        );
        if abs > max_abs {
            max_abs = abs;
            worst = row;
        }
        if magnitude == 0.0 {
            assert_eq!(value, 0.0, "{prefix},{path}, row {row}: zero-input control");
        } else {
            let normalized = abs / (U * magnitude);
            assert!(normalized.is_finite(), "{prefix},{path}, row {row}");
            max_normalized = Some(max_normalized.unwrap_or(0.0).max(normalized));
            if reference.abs() >= magnitude / 1024.0 {
                let relative = abs / reference.abs();
                max_relative = Some(max_relative.unwrap_or(0.0).max(relative));
            }
        }
    }
    let optional =
        |value: Option<f64>| value.map_or_else(|| "null".to_owned(), |x| format!("{x:.17e}"));
    println!(
        "{prefix},{path},{},{:.17e},{:.17e},{},{},{worst},{:.17e},{:.17e},{:.17e}",
        aggregate.count,
        aggregate.max_abs,
        aggregate.rms,
        optional(max_relative),
        optional(max_normalized),
        actual[worst],
        references[worst],
        magnitudes[worst],
    );
}

fn read_case(
    archive: &mut Archive<'_>,
    screen: &Screen,
    kind: u32,
    blocks: usize,
    gap: usize,
    mode: u32,
) {
    let format = match kind {
        12 => PackedFormat::Q4K,
        14 => PackedFormat::Q6K,
        _ => unreachable!(),
    };
    let columns = 256 * blocks;
    let stride = blocks * format.block_bytes() + gap;
    let descriptor = [kind, ROWS as u32, columns as u32, stride as u32, mode];
    assert_eq!(std::array::from_fn(|_| archive.u32()), descriptor);
    let shape = PackedShape::new(format, ROWS, columns, stride).unwrap();
    let packed = archive.take(shape.weight_span());
    let input = archive.floats(columns);
    let expanded = archive.floats(ROWS * columns);
    assert!(input.iter().chain(&expanded).all(|value| value.is_finite()));
    let mut reference = [0.0_f64; ROWS];
    let mut magnitude = [0.0_f64; ROWS];
    for (r, a) in reference.iter_mut().zip(&mut magnitude) {
        *r = f64::from_le_bytes(archive.take(8).try_into().unwrap());
        *a = f64::from_le_bytes(archive.take(8).try_into().unwrap());
    }
    let (packed, materialized) = screen.run(Matrix {
        rows: ROWS,
        shape,
        packed,
        expanded: &expanded,
        input: &input,
    });
    let prefix = format!("{kind},{mode},{ROWS},{columns},{stride}");
    report(&prefix, "packed", &packed, &reference, &magnitude);
    report(
        &prefix,
        "materialized",
        &materialized,
        &reference,
        &magnitude,
    );
}

fn matches_sha256(bytes: &[u8], expected: &str) -> bool {
    let mut process = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("start macOS shasum");
    process
        .stdin
        .take()
        .expect("shasum stdin")
        .write_all(bytes)
        .expect("hash E05 archive");
    let output = process.wait_with_output().expect("read shasum result");
    assert!(output.status.success(), "E05 fixture digest command failed");
    std::str::from_utf8(&output.stdout)
        .expect("text shasum result")
        .split_ascii_whitespace()
        .next()
        == Some(expected)
}

#[test]
fn rejects_mutated_or_empty_archive_digest() {
    let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert!(matches_sha256(b"abc", digest));
    assert!(!matches_sha256(b"abd", digest));
    assert!(!matches_sha256(b"", digest));
}

#[test]
#[ignore = "requires a granted physical Metal calibration slot and seeded fixture archive"]
fn calibrate_packed_float() {
    let path =
        std::env::var_os("TETANUS_E05_FLOAT_FIXTURE").expect("synthetic calibration archive");
    let mut bytes = Vec::new();
    File::open(path)
        .expect("open E05 calibration archive")
        .take(MAX_ARCHIVE_BYTES + 1)
        .read_to_end(&mut bytes)
        .expect("read E05 calibration archive");
    assert!(bytes.len() as u64 <= MAX_ARCHIVE_BYTES);
    assert!(
        matches_sha256(&bytes, ARCHIVE_SHA256),
        "E05 calibration archive SHA-256 mismatch"
    );
    let mut archive = Archive(&bytes);
    assert_eq!(archive.take(8), b"E05F32V1");
    assert_eq!(archive.u32() as usize, CASES);

    objc2::rc::autoreleasepool(|_| {
        let screen = Screen::new();
        println!(
            "format,mode,rows,columns,stride_bytes,path,count,max_abs,rms,max_relative,max_abs_over_u_a,worst_abs_row,worst_actual,worst_reference,worst_a"
        );
        for kind in [12, 14] {
            for blocks in [1, 2, 3, 5, 8, 24] {
                for gap in [0, 1, 17] {
                    for mode in [0, 1] {
                        read_case(&mut archive, &screen, kind, blocks, gap, mode);
                    }
                }
            }
            for mode in [2, 3] {
                read_case(&mut archive, &screen, kind, 3, 17, mode);
            }
        }
        assert!(archive.0.is_empty(), "trailing E05 fixture data");
    });
}
