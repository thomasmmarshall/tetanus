//! One synthetic Qwen3 block, one token, absolute position zero.
//! Test-only bindings. No model, allocator reuse or runtime submission.

use std::{collections::BTreeMap, ops::Range};
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

#[path = "block_bindings.rs"]
pub mod block_bindings;

#[cfg(target_os = "macos")]
#[path = "synthetic_block_metal.rs"]
pub mod metal;

pub const H: usize = 2048;
pub const KV: usize = 1024;
pub const D: usize = 128;
pub const FF: usize = 6144;
pub const EPSILON: f32 = 1e-6;

type Name = &'static str;

#[derive(Clone, Copy, Debug)]
pub enum Step {
    Norm(Name, Name, Name, usize, usize),
    Project(Name, Name, Name, usize, usize),
    Rope,
    Attention,
    Add(Name, Name, Name),
    SwiGlu,
}

use Step::*;

pub const STEPS: [Step; 16] = [
    Norm("input", "attn_gain", "attn_norm", 1, H),
    Project("attn_norm", "wq", "q", H, H),
    Project("attn_norm", "wk", "k", KV, H),
    Project("attn_norm", "wv", "v", KV, H),
    Norm("q", "q_gain", "q_norm", H / D, D),
    Norm("k", "k_gain", "k_norm", KV / D, D),
    Rope,
    Attention,
    Project("attention", "wo", "attn_delta", H, H),
    Add("input", "attn_delta", "after_attention"),
    Norm("after_attention", "ff_gain", "ff_norm", 1, H),
    Project("ff_norm", "wg", "gate", FF, H),
    Project("ff_norm", "wu", "up", FF, H),
    SwiGlu,
    Project("post_swiglu", "wd", "ff_delta", H, FF),
    Add("after_attention", "ff_delta", "residual"),
];

pub fn matrix(rows: usize, columns: usize) -> PackedShape {
    PackedShape::new(PackedFormat::Q4K, rows, columns, columns / 256 * 144).unwrap()
}

pub struct BlockFixture {
    bytes: Vec<u8>,
    spans: BTreeMap<Name, Range<usize>>,
}

impl BlockFixture {
    /// Immutable upload image. Outputs begin as NaN and gaps use 0xa5.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn span(&self, name: &str) -> Range<usize> {
        self.spans[name].clone()
    }

    fn allocate(&mut self, name: Name, bytes: usize) -> &mut [u8] {
        let start = (self.bytes.len() + 16).next_multiple_of(256);
        let end = start + bytes;
        assert!(
            self.spans.insert(name, start..end).is_none(),
            "duplicate {name}"
        );
        self.bytes.resize(start, 0xa5);
        self.bytes.resize(end, 0xff);
        &mut self.bytes[start..end]
    }

    fn floats(&mut self, name: Name, count: usize, value: impl Fn(usize) -> f32) {
        for (i, slot) in self
            .allocate(name, count * 4)
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            slot.copy_from_slice(&value(i).to_le_bytes());
        }
    }

    pub fn new() -> Self {
        let mut fixture = Self {
            bytes: Vec::new(),
            spans: BTreeMap::new(),
        };
        fixture.floats("input", H, |i| ((i % 31) as f32 - 15.) / 16.);
        for (index, step) in STEPS.into_iter().enumerate() {
            match step {
                Norm(_, gain, out, rows, width) => {
                    fixture.floats(gain, width, |i| 1. + ((i + index) % 5) as f32 / 16.);
                    fixture.allocate(out, rows * width * 4);
                }
                Project(_, weights, out, rows, columns) => {
                    let span = matrix(rows, columns).weight_span();
                    let bytes = fixture.allocate(weights, span);
                    bytes.fill(0);
                    // One positive dyadic weight per row. All unused scales,
                    // minima and codes are zero. Vary row and role independently.
                    for (row, data) in bytes.chunks_exact_mut(span / rows).enumerate() {
                        let column = (row * 17 + index * 37) % columns;
                        let block = &mut data[column / 256 * 144..][..144];
                        block[..2].copy_from_slice(&0x3000_u16.to_le_bytes()); // 1/8
                        let group = column % 256 / 32;
                        if group < 4 {
                            block[4 + group] = 1;
                        } else {
                            block[8 + group] = 1;
                        }
                        block[16 + (column % 256 / 64) * 32 + column % 32] =
                            ((1 + (row + index) % 7) as u8) << (4 * (group % 2));
                    }
                    fixture.allocate(out, rows * 4);
                }
                Rope => {
                    fixture.allocate("q_rope", H * 4);
                    fixture.allocate("k_cache_f16", KV * 2);
                    fixture.allocate("v_cache_f16", KV * 2);
                }
                Attention => {
                    fixture.allocate("attention", H * 4);
                }
                Add(_, _, out) => {
                    fixture.allocate(out, H * 4);
                }
                SwiGlu => {
                    fixture.allocate("post_swiglu", FF * 4);
                }
            }
        }
        fixture.bytes.extend([0xa5; 16]);
        fixture
    }
}

impl Default for BlockFixture {
    fn default() -> Self {
        Self::new()
    }
}

/// Row-major host taps, with one row per head for Q, K, V and attention.
/// The two caches contain binary16 bytes. Other taps are binary32.
pub const TAPS: [(&str, usize, usize, usize); 9] = [
    ("q_norm", 16, 128, 4),
    ("k_norm", 8, 128, 4),
    ("q_rope", 16, 128, 4),
    ("k_cache_f16", 8, 128, 2),
    ("v_cache_f16", 8, 128, 2),
    ("attention", 16, 128, 4),
    ("after_attention", 1, H, 4),
    ("post_swiglu", 1, FF, 4),
    ("residual", 1, H, 4),
];

impl BlockFixture {
    pub fn tap<'a>(&self, completed: &'a [u8], name: &str) -> Option<&'a [u8]> {
        let (_, rows, width, size) = TAPS.iter().find(|t| t.0 == name)?;
        let span = self.span(name);
        if completed.len() < self.bytes.len() || span.len() != rows * width * size {
            return None;
        }
        completed.get(span)
    }

    pub fn bindings(
        &self,
    ) -> impl Iterator<Item = (&'static str, Range<usize>, Option<PackedShape>)> {
        self.spans().map(|(name, span)| {
            let packed = STEPS.iter().find_map(|step| match *step {
                Project(_, weight, _, n, k) if weight == name => Some(matrix(n, k)),
                _ => None,
            });
            (name, span, packed)
        })
    }

    pub fn spans(&self) -> impl Iterator<Item = (&'static str, Range<usize>)> {
        self.spans.iter().map(|(&n, s)| (n, s.clone()))
    }
}

const OUTPUTS: [&str; 18] = [
    "attn_norm",
    "q",
    "k",
    "v",
    "q_norm",
    "k_norm",
    "q_rope",
    "k_cache_f16",
    "v_cache_f16",
    "attention",
    "attn_delta",
    "after_attention",
    "ff_norm",
    "gate",
    "up",
    "post_swiglu",
    "ff_delta",
    "residual",
];

impl BlockFixture {
    /// Require every logical output to have been written, every read-only
    /// byte and guard to be intact, and position-zero identities to hold.
    pub fn check_readback(&self, data: &[u8]) -> Result<(), &'static str> {
        if data.len() != self.bytes.len() {
            return Err("wrong arena length");
        }
        let mut spans = OUTPUTS.map(|name| (name, self.span(name)));
        spans.sort_by_key(|(_, range)| range.start);
        let mut cursor = 0;
        for (name, range) in spans {
            if data[cursor..range.start] != self.bytes[cursor..range.start] {
                return Err("input or guard modified");
            }
            let written = &data[range.clone()];
            let valid = if name.ends_with("_f16") {
                written
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|&v| u16::from_le_bytes(v) & 0x7c00 != 0x7c00)
            } else {
                written
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|&v| f32::from_le_bytes(v).is_finite())
            };
            if !valid {
                return Err(name);
            }
            cursor = range.end;
        }
        if data[cursor..] != self.bytes[cursor..] {
            return Err("trailing guard modified");
        }
        let q = &data[self.span("q_norm")];
        let rotated = &data[self.span("q_rope")];
        if !q
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rotated.as_chunks::<4>().0)
            .all(|(&x, &y)| f32::from_le_bytes(x) == f32::from_le_bytes(y))
        {
            return Err("position-zero rotation");
        }
        // One visible key gives weight one. Compare each head with the
        // stored value. Permuting both consistently requires an independent V tap.
        let v = &data[self.span("v_cache_f16")];
        let attention = &data[self.span("attention")];
        for (i, output) in attention.as_chunks::<4>().0.iter().enumerate() {
            let index = (i / D / 2) * D + i % D;
            let bits = u16::from_le_bytes(v[index * 2..index * 2 + 2].try_into().unwrap());
            let e = i32::from((bits >> 10) & 31);
            let fraction = f32::from(bits & 1023) / 1024.;
            let magnitude = if e == 0 {
                fraction * 2f32.powi(-14)
            } else {
                (1. + fraction) * 2f32.powi(e - 15)
            };
            let value = if bits & 0x8000 == 0 {
                magnitude
            } else {
                -magnitude
            };
            if f32::from_le_bytes(*output) != value {
                return Err("GQA stored value");
            }
        }
        Ok(())
    }

    /// Mock successful writes for host-only negative controls.
    pub fn mock_readback(&self) -> Vec<u8> {
        let mut data = self.bytes.clone();
        for name in OUTPUTS {
            data[self.span(name)].fill(0);
        }
        data
    }
}

/// (CPU tap suffix, GPU view, rows, columns) for block zero. The caller
/// supplies the block prefix. Both cache views have already widened to F32.
pub const POSITION_ZERO_TAPS: [(&str, &str, usize, usize); 9] = [
    ("q_norm", "q_norm", H / D, D),
    ("k_norm", "k_norm", KV / D, D),
    ("q_rope", "q_rope", H / D, D),
    ("k_rope", "k_rope", KV / D, D),
    ("v", "v", KV / D, D),
    ("k_cache", "k_cache_f16", KV / D, D),
    ("v_cache", "v_cache_f16", KV / D, D),
    ("attention", "attention", H / D, D),
    ("residual", "residual", 1, H),
];
