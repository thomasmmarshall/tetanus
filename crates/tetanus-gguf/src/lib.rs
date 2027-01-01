//! Bounded little-endian GGUF v3 metadata reader.

#![forbid(unsafe_code)]

mod packed;

pub use packed::{PackedType, PackedView, packed_views};

use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufReader, Read, Seek};

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RECORDS: u64 = 65_536;
const MAX_KEY_BYTES: u64 = 65_535;
const MAX_TENSOR_NAME_BYTES: u64 = 63;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

pub struct Header {
    pub architecture: String,
    pub block_count: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub expert_shared_count: Option<u64>,
    pub directory_end: u64,
    pub data_offset: u64,
    pub tensors: Vec<Tensor>,
    pub integer_metadata: BTreeMap<String, u64>,
    pub float32_metadata: BTreeMap<String, f32>,
}

pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub block_elements: u64,
    pub block_bytes: u64,
    pub dtype: &'static str,
    pub elements: u64,
    pub bytes: u64,
    pub offset: u64,
}

impl Tensor {
    /// Packed byte stride for moving one row along the second dimension.
    pub fn row_bytes(&self) -> u64 {
        self.dimensions[0] / self.block_elements * self.block_bytes
    }
}

pub fn read(source: impl Read + Seek, file_bytes: u64) -> io::Result<Header> {
    let mut reader = HeaderReader {
        source: BufReader::new(source),
        position: 0,
        limit: file_bytes.min(MAX_HEADER_BYTES),
    };
    if reader.read_bytes::<4>()? != *b"GGUF" {
        return Err(invalid("invalid GGUF magic"));
    }
    let version = reader.u32()?;
    if version != 3 {
        return Err(invalid(format!(
            "unsupported GGUF version {version}, expected little-endian GGUF v3"
        )));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if tensor_count == 0 || tensor_count > MAX_RECORDS || metadata_count > MAX_RECORDS {
        return Err(invalid("GGUF record count out of range"));
    }

    let mut architecture = None;
    let mut settings = BTreeMap::new();
    let mut floats = BTreeMap::new();
    let mut keys = HashSet::new();
    for _ in 0..metadata_count {
        let key = reader.name(MAX_KEY_BYTES)?;
        if !keys.insert(key.clone()) {
            return Err(invalid(format!("duplicate GGUF key {key:?}")));
        }
        let kind = reader.u32()?;
        if key == "general.architecture" && kind == STRING {
            architecture = Some(reader.name(MAX_KEY_BYTES)?);
        } else if kind == 4 {
            settings.insert(key, u64::from(reader.u32()?));
        } else if key == "general.alignment" {
            return Err(invalid("GGUF alignment must be a uint32"));
        } else if kind == 10 {
            settings.insert(key, reader.u64()?);
        } else if kind == 6 {
            floats.insert(key, f32::from_le_bytes(reader.read_bytes()?));
        } else {
            reader.skip_value(kind)?;
        }
    }
    let architecture = architecture.ok_or_else(|| invalid("missing GGUF architecture string"))?;
    let alignment = settings.get("general.alignment").copied().unwrap_or(32);
    if alignment == 0 || !alignment.is_multiple_of(8) {
        return Err(invalid("invalid GGUF alignment"));
    }

    let mut tensors = Vec::new();
    let mut names = HashSet::new();
    for _ in 0..tensor_count {
        let tensor = reader.tensor()?;
        if !names.insert(tensor.name.clone()) {
            return Err(invalid(format!("duplicate GGUF tensor {:?}", tensor.name)));
        }
        tensors.push(tensor);
    }
    let data_offset = reader.position.next_multiple_of(alignment);
    let mut ranges = Vec::new();
    for tensor in &mut tensors {
        if !tensor.offset.is_multiple_of(alignment) {
            return Err(invalid(format!("unaligned GGUF tensor {:?}", tensor.name)));
        }
        tensor.offset = data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid("GGUF tensor offset overflow"))?;
        let end = tensor
            .offset
            .checked_add(tensor.bytes)
            .filter(|&end| end <= file_bytes)
            .ok_or_else(|| invalid(format!("GGUF tensor {:?} exceeds file size", tensor.name)))?;
        ranges.push((tensor.offset, end));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(invalid("overlapping GGUF tensor payloads"));
    }

    let setting = |suffix| settings.get(&format!("{architecture}.{suffix}")).copied();
    Ok(Header {
        block_count: setting("block_count"),
        expert_count: setting("expert_count"),
        expert_used_count: setting("expert_used_count"),
        expert_shared_count: setting("expert_shared_count"),
        architecture,
        directory_end: reader.position,
        data_offset,
        tensors,
        integer_metadata: settings,
        float32_metadata: floats,
    })
}

struct HeaderReader<R> {
    source: BufReader<R>,
    position: u64,
    limit: u64,
}

impl<R: Read + Seek> HeaderReader<R> {
    fn advance(&mut self, bytes: u64) -> io::Result<()> {
        self.position = self
            .position
            .checked_add(bytes)
            .filter(|&position| position <= self.limit)
            .ok_or_else(|| invalid("truncated GGUF header or header exceeds 64 MiB"))?;
        Ok(())
    }

    fn read_bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.advance(N as u64)?;
        let mut bytes = [0; N];
        self.source.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes()?))
    }

    fn name(&mut self, max_length: u64) -> io::Result<String> {
        let length = self.u64()?;
        if length == 0 || length > max_length {
            return Err(invalid("GGUF name length out of range"));
        }
        self.advance(length)?;
        let mut bytes = vec![0; length as usize];
        self.source.read_exact(&mut bytes)?;
        String::from_utf8(bytes)
            .ok()
            .filter(|name| !name.contains('\0'))
            .ok_or_else(|| invalid("invalid GGUF name"))
    }

    fn skip(&mut self, bytes: u64) -> io::Result<()> {
        self.advance(bytes)?;
        self.source.seek_relative(bytes as i64)
    }

    fn skip_value(&mut self, kind: u32) -> io::Result<()> {
        match kind {
            STRING => {
                let bytes = self.u64()?;
                self.skip(bytes)
            }
            ARRAY => {
                let element_kind = self.u32()?;
                let count = self.u64()?;
                if element_kind == STRING {
                    for _ in 0..count {
                        let bytes = self.u64()?;
                        self.skip(bytes)?;
                    }
                    Ok(())
                } else {
                    let bytes = scalar_bytes(element_kind)?
                        .checked_mul(count)
                        .ok_or_else(|| invalid("GGUF metadata array size overflow"))?;
                    self.skip(bytes)
                }
            }
            _ => self.skip(scalar_bytes(kind)?),
        }
    }

    fn tensor(&mut self) -> io::Result<Tensor> {
        let name = self.name(MAX_TENSOR_NAME_BYTES)?;
        let rank = self.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(invalid(format!("invalid GGUF tensor rank for {name:?}")));
        }
        let dimensions = (0..rank)
            .map(|_| self.u64())
            .collect::<io::Result<Vec<_>>>()?;
        let elements = dimensions
            .iter()
            .try_fold(1_u64, |product, &length| product.checked_mul(length))
            .filter(|&elements| elements > 0)
            .ok_or_else(|| invalid(format!("invalid GGUF tensor shape for {name:?}")))?;
        let type_id = self.u32()?;
        let (dtype, block_elements, block_bytes) = type_layout(type_id).ok_or_else(|| {
            invalid(format!(
                "unsupported GGUF tensor type {type_id} for {name:?}"
            ))
        })?;
        if !dimensions[0].is_multiple_of(block_elements) {
            return Err(invalid(format!(
                "invalid {dtype} GGUF row width for {name:?}"
            )));
        }
        let bytes = (elements / block_elements)
            .checked_mul(block_bytes)
            .ok_or_else(|| invalid(format!("GGUF tensor byte size overflow for {name:?}")))?;
        let offset = self.u64()?;
        Ok(Tensor {
            name,
            dimensions,
            block_elements,
            block_bytes,
            dtype,
            elements,
            bytes,
            offset,
        })
    }
}

fn scalar_bytes(kind: u32) -> io::Result<u64> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(invalid(format!("unsupported GGUF metadata type {kind}"))),
    }
}

// GGML type ID, elements per block and bytes per block, including scales.
// https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py
fn type_layout(id: u32) -> Option<(&'static str, u64, u64)> {
    Some(match id {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        40 => ("NVFP4", 64, 36),
        41 => ("Q1_0", 128, 18),
        42 => ("Q2_0", 64, 18),
        _ => return None,
    })
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
