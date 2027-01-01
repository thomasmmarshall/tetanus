//! Persistent, single-sequence Qwen3 1.7B inference. Callers verify the
//! manifest and parse the header from the same bytes before construction.
use super::*;
use super::{
    chunks as sequence,
    layers::{Weight, Weights},
};
use objc2::rc::autoreleasepool;

#[path = "../../../tests/support/layer_output.rs"]
pub(super) mod layer_output;
#[path = "../../../tests/support/layer_schema.rs"]
pub(super) mod layer_schema;
#[path = "../../../tests/support/output_bindings.rs"]
pub(super) mod output_bindings;

const CHUNK: usize = 32;
const VOCAB: usize = 151_936;
const ROW: usize = H / 256 * 144;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

struct Parameter {
    name: &'static str,
    buffer: Buffer,
    offset: usize,
    packed: Option<PackedShape>,
    extent: usize,
}
impl Parameter {
    fn new(image: &Buffer, weight: &Weight<'_>) -> io::Result<Self> {
        let offset = weight
            .bytes
            .as_ptr()
            .addr()
            .checked_sub(image.contents().as_ptr().addr())
            .filter(|&i| {
                i.checked_add(weight.bytes.len())
                    .is_some_and(|end| end <= image.length())
            })
            .ok_or_else(|| invalid("weight outside verified image"))?;
        Ok(Self {
            name: weight.name,
            buffer: image.clone(),
            offset,
            packed: weight.packed,
            extent: weight.bytes.len(),
        })
    }
    fn binding(&self) -> NamedBinding<'_> {
        NamedBinding {
            name: self.name,
            buffer: &self.buffer,
            offset: self.offset,
            extent: self.extent,
            packed: self.packed,
        }
    }
}

struct Layer {
    parameters: Vec<Parameter>,
    key: Buffer,
    value: Buffer,
}

struct Cursor {
    capacity: usize,
    position: usize,
    failed: bool,
}
impl Cursor {
    fn reset(&mut self) {
        self.position = 0;
        self.failed = false;
    }

    fn check(&self, tokens: &[u32]) -> io::Result<()> {
        if self.failed {
            return Err(invalid("failed Metal session requires reset"));
        }
        if tokens.is_empty()
            || tokens.len() > self.capacity - self.position
            || tokens.iter().any(|&id| id as usize >= VOCAB)
        {
            return Err(invalid(
                "empty input, invalid token or context capacity exceeded",
            ));
        }
        Ok(())
    }
}

pub(crate) struct MetalSession {
    table_offset: usize,
    image: Buffer,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    embeddings: PackedEmbeddings,
    blocks: SequencePipelines,
    output: layer_output::OutputPipelines,
    layers: Vec<Layer>,
    gain: Parameter,
    head: Parameter,
    scratch: BTreeMap<&'static str, Buffer>,
    slot: Buffer,
    norm: Buffer,
    logits: Buffer,
    cursor: Cursor,
}

fn dense<'a>(
    name: &'static str,
    buffer: &'a Buffer,
    offset: usize,
    extent: usize,
) -> NamedBinding<'a> {
    NamedBinding {
        name,
        buffer,
        offset,
        extent,
        packed: None,
    }
}

impl MetalSession {
    pub(crate) fn open(
        capacity: usize,
    ) -> Result<(std::fs::File, Self), Box<dyn std::error::Error>> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| io::Error::other("no Metal device"))?;
        let size = crate::inference::qwen_bytes()?;
        let image = device
            .newBufferWithLength_options(
                size,
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeTracked,
            )
            .ok_or_else(|| io::Error::other("cannot allocate model image"))?;
        // SAFETY: fresh zeroed shared allocation, unique host access before any GPU submission.
        let file =
            unsafe { std::slice::from_raw_parts_mut(image.contents().as_ptr().cast::<u8>(), size) };
        let (fd, _) = crate::inference::read_verified_qwen(file, true)?;
        let header = tetanus_gguf::read(std::io::Cursor::new(&*file), size as u64)?;
        let session = Self::new(&image, file, &header, capacity)?;
        Ok((fd, session))
    }

    fn new(image: &Buffer, file: &[u8], header: &Header, capacity: usize) -> io::Result<Self> {
        let plan = SequencePlan::new(capacity.min(CHUNK), 0, capacity).map_err(invalid)?;
        let weights = Weights::new(file, header)?;
        let descriptor = Descriptor::from_header(header)?;
        let table = PackedView::from_tensor(file, &header.tensors[descriptor.embedding])?;
        if table.n() != VOCAB as u32
            || table.k() != H as u32
            || table.stride_bytes() != ROW as u64
            || table.row_payload_bytes() != ROW as u64
            || weights.embedding.bytes.len() != ROW
        {
            return Err(invalid("invalid embedding table"));
        }
        let device = image.device();
        let allocate = |size| {
            device
                .newBufferWithLength_options(
                    size,
                    MTLResourceOptions::StorageModeShared
                        | MTLResourceOptions::HazardTrackingModeTracked,
                )
                .ok_or_else(|| io::Error::other("Metal session allocation failed"))
        };
        let mut scratch = BTreeMap::new();
        for (name, extent) in layer_schema::spans(plan, false) {
            if !matches!(name, "k_cache_f16" | "v_cache_f16") {
                scratch.insert(name, allocate(extent)?);
            }
        }
        let mut layers = Vec::new();
        for group in &weights.layers {
            layers.push(Layer {
                parameters: group
                    .iter()
                    .map(|p| Parameter::new(image, p))
                    .collect::<io::Result<_>>()?,
                key: allocate(plan.rope().cache_bytes())?,
                value: allocate(plan.rope().cache_bytes())?,
            });
        }
        let mut blocks = SequencePipelines::new(&device).map_err(io::Error::other)?;
        let mut output = layer_output::OutputPipelines::new(&device).map_err(io::Error::other)?;
        let packed = tetanus_cli::metal_decode::PackedDecode::for_session(&device)
            .map_err(io::Error::other)?;
        blocks.projection = packed.clone();
        output.projection = packed;
        blocks.prompt_tile = Some(
            tetanus_cli::metal_decode::PackedPromptTile::for_session(&device)
                .map_err(io::Error::other)?,
        );
        Ok(Self {
            table_offset: usize::try_from(table.file_offset()).map_err(invalid)?,
            image: image.clone(),
            queue: device
                .newCommandQueue()
                .ok_or_else(|| io::Error::other("no Metal queue"))?,
            embeddings: PackedEmbeddings::new(&device).map_err(io::Error::other)?,
            blocks,
            output,
            layers,
            gain: Parameter::new(image, &weights.final_gain)?,
            head: Parameter::new(image, &weights.output_weight)?,
            scratch,
            slot: allocate(CHUNK * ROW)?,
            norm: allocate(H * 4)?,
            logits: allocate(VOCAB * 4)?,
            cursor: Cursor {
                capacity,
                position: 0,
                failed: false,
            },
        })
    }

    pub(crate) fn position(&self) -> usize {
        self.cursor.position
    }

    /// Old cache rows cannot be read: attention sees only the newly written prefix.
    pub(crate) fn reset(&mut self) {
        self.cursor.reset();
    }

    /// Retain a known prefix. The next submission overwrites the stale suffix
    /// and causal attention reads only through its current position.
    pub(crate) fn rewind(&mut self, position: usize) -> io::Result<()> {
        if self.cursor.failed || position > self.cursor.position {
            return Err(invalid("cannot rewind to an uncommitted cache position"));
        }
        self.cursor.position = position;
        Ok(())
    }

    pub(crate) fn step(&mut self, token: u32) -> io::Result<&[f32]> {
        self.prefill(&[token])
    }

    pub(crate) fn prefill(&mut self, tokens: &[u32]) -> io::Result<&[f32]> {
        self.cursor.check(tokens)?;
        self.cursor.failed = true;
        let target = self.cursor.position + tokens.len();
        for chunk in tokens.chunks(CHUNK) {
            let end = self.cursor.position + chunk.len();
            let last = end == target;
            autoreleasepool(|_| self.submit(chunk, last))?;
            self.cursor.position = end;
        }
        // SAFETY: dedicated aligned shared storage has one complete F32 row
        // from the final waited command. A new submission needs exclusive self.
        let scores = unsafe {
            std::slice::from_raw_parts(self.logits.contents().as_ptr().cast::<f32>(), VOCAB)
        };
        if scores.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite Metal logits"));
        }
        self.cursor.failed = false;
        Ok(scores)
    }

    fn submit(&self, tokens: &[u32], last: bool) -> io::Result<()> {
        let n = tokens.len();
        let plan =
            SequencePlan::new(n, self.cursor.position, self.cursor.capacity).map_err(invalid)?;
        for (index, &id) in tokens.iter().enumerate() {
            let start = self.table_offset + id as usize * ROW;
            if start + ROW > self.image.length() {
                return Err(invalid("embedding outside verified image"));
            }
            // SAFETY: the verified Q4_K table has ROW payload bytes per row.
            // The prior command retired and index < CHUNK. No GPU access yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.image.contents().as_ptr().cast::<u8>().add(start),
                    self.slot.contents().as_ptr().cast::<u8>().add(index * ROW),
                    ROW,
                );
            }
        }
        if last {
            // SAFETY: this session exclusively owns the retired shared row.
            // Poison it so a missing output write cannot reuse prior scores.
            unsafe {
                self.logits
                    .contents()
                    .as_ptr()
                    .cast::<u8>()
                    .write_bytes(0xff, VOCAB * 4);
            }
        }
        let command = self
            .queue
            .commandBuffer()
            .ok_or_else(|| io::Error::other("no command buffer"))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| io::Error::other("no compute encoder"))?;
        let encoded = self.encode(&encoder, plan, last);
        encoder.endEncoding();
        encoded?;
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err(io::Error::other(format!(
                "Metal command failed: {:?}",
                command.error()
            )));
        }
        Ok(())
    }

    fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: SequencePlan,
        last: bool,
    ) -> io::Result<()> {
        let tokens = plan.positions().len();
        let shape = PackedShape::new(PackedFormat::Q4K, tokens, H, ROW).map_err(invalid)?;
        let ids: Vec<_> = (0..tokens as u32).collect();
        let mut input = &self.scratch["input"];
        let mut residual = &self.scratch["residual"];
        // SAFETY: immutable weights share disjoint checked spans. Mutable buffers are distinct and tracked. The serial
        // encoder consumes each layer's writes before reusing storage.
        // K/V belong to one layer each, with only the committed prefix
        // readable. All buffers remain live through synchronous completion.
        unsafe {
            self.embeddings
                .encode_rows(
                    encoder,
                    shape,
                    BufferBinding {
                        buffer: &self.slot,
                        offset: 0,
                    },
                    &ids,
                    BufferBinding {
                        buffer: input,
                        offset: 0,
                    },
                )
                .map_err(io::Error::other)?;
            let spans = layer_schema::spans(plan, false);
            for layer in &self.layers {
                let mut bindings = Vec::with_capacity(layer.parameters.len() + spans.len());
                bindings.extend(layer.parameters.iter().map(Parameter::binding));
                for (&name, &extent) in &spans {
                    let buffer = match name {
                        "input" => input,
                        "residual" => residual,
                        "k_cache_f16" => &layer.key,
                        "v_cache_f16" => &layer.value,
                        _ => &self.scratch[name],
                    };
                    bindings.push(dense(name, buffer, 0, extent));
                }
                self.blocks
                    .encode_named(encoder, plan, &bindings)
                    .map_err(io::Error::other)?;
                std::mem::swap(&mut input, &mut residual);
            }
            if last {
                let final_plan =
                    SequencePlan::new(1, plan.positions().end - 1, self.cursor.capacity)
                        .map_err(invalid)?;
                self.output
                    .encode_named(
                        encoder,
                        final_plan,
                        &[
                            dense("residual", input, (tokens - 1) * H * 4, H * 4),
                            self.gain.binding(),
                            dense("final_norm", &self.norm, 0, H * 4),
                            self.head.binding(),
                            dense("logits", &self.logits, 0, VOCAB * 4),
                        ],
                    )
                    .map_err(io::Error::other)?;
            }
        }
        Ok(())
    }
}

#[test]
fn cursor_rejects_overrun_bad_ids_and_failed_sessions_before_upload() {
    let mut c = Cursor {
        position: 1022,
        capacity: 1024,
        failed: false,
    };
    assert!(c.check(&[0, 151935]).is_ok());
    for tokens in [&[][..], &[151936], &[1, 2, 3]] {
        assert!(c.check(tokens).is_err());
    }
    c.failed = true;
    assert!(c.check(&[0]).is_err());
    c.reset();
    assert_eq!(c.position, 0);
    assert!(c.check(&[1; 1024]).is_ok());
}

#[test]
fn persistent_cache_is_independent_of_prompt_chunk_and_scratch_sizes() {
    for (start, n) in [(0, 32), (32, 32), (64, 1), (1023, 1)] {
        let plan = SequencePlan::new(n, start, 1024).unwrap();
        let spans = layer_schema::spans(plan, false);
        assert_eq!(spans["input"], n * H * 4);
        assert_eq!(spans["residual"], n * H * 4);
        assert_eq!(spans["k_cache_f16"], 1024 * KV * 2);
        assert_eq!(spans["v_cache_f16"], 1024 * KV * 2);
        assert_eq!(
            plan.rope().cache_write_bytes(),
            start * KV * 2..(start + n) * KV * 2
        );
    }
    assert!(SequencePlan::new(1, 1024, 1024).is_err());
}
