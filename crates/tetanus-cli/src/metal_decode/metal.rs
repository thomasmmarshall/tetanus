use std::ptr::{self, NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLResource, MTLSize,
};

use super::{DecodeError, PackedFormat, PackedShape};

#[path = "prompt_tile.rs"]
mod prompt_tile;
pub use prompt_tile::PackedPromptTile;

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

/// Buffer and byte offset for a GPU-resident tensor.
#[derive(Clone, Copy)]
pub struct BufferBinding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub offset: usize,
}

#[derive(Clone)]
pub struct PackedDecode {
    paired: Option<Retained<Pipeline>>,
    head: Option<Retained<Pipeline>>,
    q4k: Retained<Pipeline>,
    q6k: Retained<Pipeline>,
}

#[repr(C)]
struct DispatchShape {
    row_stride_bytes: u64,
    blocks_per_row: u32,
    reserved: u32,
}

fn load_pipelines<const N: usize>(
    device: &Device,
    names: [&str; N],
) -> Result<[Retained<Pipeline>; N], DecodeError> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version2_4);
    // This setter is available on older macOS releases as well.
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let source = NSString::from_str(concat!(
        include_str!("matvec.metal"),
        "\n",
        include_str!("partial.metal"),
        "\n",
        include_str!("head.metal"),
        "\n",
        include_str!("matrix.metal")
    ));
    let library = device
        .newLibraryWithSource_options_error(&source, Some(&options))
        .map_err(|error| DecodeError::Pipeline(error.to_string()))?;
    let pipeline = |name: &str| {
        let function = library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| DecodeError::Pipeline(format!("missing kernel {name}")))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| DecodeError::Pipeline(error.to_string()))?;
        let width = pipeline.threadExecutionWidth();
        if width == 0
            || width > pipeline.maxTotalThreadsPerThreadgroup()
            || width > device.maxThreadsPerThreadgroup().width
        {
            return Err(DecodeError::Pipeline(format!(
                "unsupported SIMD width {width} for {name}"
            )));
        }
        Ok(pipeline)
    };
    let pipelines = names
        .map(pipeline)
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    Ok(pipelines
        .try_into()
        .unwrap_or_else(|_| unreachable!("one pipeline per name")))
}

fn validate_prompt_bindings(
    pipeline: &Pipeline,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    shape: PackedShape,
    tokens: usize,
    bindings: [BufferBinding<'_>; 3],
) -> Result<(), DecodeError> {
    let ranges = shape.prompt_binding_ranges(
        tokens,
        bindings.map(|binding| binding.offset),
        bindings.map(|binding| binding.buffer.length()),
    )?;
    let device = pipeline.device();
    if !ptr::eq(&*device, &*encoder.device())
        || bindings
            .iter()
            .any(|binding| !ptr::eq(&*device, &*binding.buffer.device()))
    {
        return Err(DecodeError::DeviceMismatch);
    }
    for i in 0..bindings.len() {
        for j in i + 1..bindings.len() {
            if ptr::eq(bindings[i].buffer, bindings[j].buffer)
                && ranges[i].start < ranges[j].end
                && ranges[j].start < ranges[i].end
            {
                return Err(DecodeError::OverlappingBindings(i, j));
            }
        }
    }
    Ok(())
}

impl PackedDecode {
    pub fn new(device: &Device) -> Result<Self, DecodeError> {
        let [q4k, q6k] = load_pipelines(device, ["packed_q4k", "packed_q6k"])?;
        Ok(Self {
            q4k,
            q6k,
            head: None,
            paired: None,
        })
    }

    /// Session-only projections. Grouped sums can round differently from the
    /// ordered control. Keep that control on unsupported SIMD widths.
    pub fn for_session(device: &Device) -> Result<Self, DecodeError> {
        let [q4k, q6k, head, paired] = load_pipelines(
            device,
            ["partial_q4k", "packed_q6k", "head_q6k", "paired_q4k"],
        )?;
        if q4k.threadExecutionWidth() != 32 || q6k.threadExecutionWidth() != 32 {
            return Self::new(device);
        }
        let supported = head.threadExecutionWidth() == 32
            && head.maxTotalThreadsPerThreadgroup() >= 64
            && device.maxThreadsPerThreadgroup().width >= 64;
        Ok(Self {
            q4k,
            q6k,
            paired: (paired.threadExecutionWidth() == 32).then_some(paired),
            head: supported.then_some(head),
        })
    }

    /// SIMD lanes per row on the device used to build these pipelines.
    pub fn thread_execution_width(&self, format: PackedFormat) -> usize {
        self.pipeline(format).threadExecutionWidth()
    }

    fn pipeline(&self, format: PackedFormat) -> &Pipeline {
        match format {
            PackedFormat::Q4K => &self.q4k,
            PackedFormat::Q6K => &self.q6k,
        }
    }

    /// Encode a one-token packed projection.
    ///
    /// # Safety
    ///
    /// The caller must satisfy the resource and synchronization conditions of
    /// [`Self::encode_prompt`].
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: PackedShape,
        weights: BufferBinding<'_>,
        input: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), DecodeError> {
        // SAFETY: this is a one-token instance of the same binding contract.
        unsafe { self.encode_prompt(encoder, shape, 1, weights, input, output) }
    }

    /// Encode one packed matrix-vector dispatch per token into an existing encoder.
    /// Input rows are contiguous F32 in token order, with one element per matrix
    /// column. Output rows are contiguous F32 in the same order, with one element
    /// per matrix row. The whole request is validated before the first dispatch.
    ///
    /// The caller provides initialized little-endian GGUF blocks and F32
    /// activations and owns encoder completion, command status and synchronization.
    ///
    /// # Safety
    ///
    /// Use an active encoder. Keep resources alive and accessible until the
    /// command has completed, including backing storage for no-copy buffers.
    /// Distinct buffer objects must not alias within the bound spans. Ensure
    /// all prior writes are visible and order conflicting accesses, including
    /// CPU accesses, resource reuse and hazards on untracked buffers.
    pub unsafe fn encode_prompt(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: PackedShape,
        tokens: usize,
        weights: BufferBinding<'_>,
        input: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), DecodeError> {
        let head = self.head.as_deref().filter(|_| {
            shape.format == PackedFormat::Q6K
                && shape.blocks_per_row == 8
                && shape.row_stride_bytes == 1680
                && shape.rows == 151_936
                && weights.offset.is_multiple_of(16)
        });
        let paired = self
            .paired
            .as_deref()
            .filter(|_| shape.format == PackedFormat::Q4K && shape.rows.is_multiple_of(2));
        let (pipeline, rows) = match (head, paired) {
            (Some(p), _) => (p, 8),
            (_, Some(p)) => (p, 2),
            _ => (self.pipeline(shape.format), 1),
        };
        let bindings = [weights, input, output];
        validate_prompt_bindings(pipeline, encoder, shape, tokens, bindings)?;

        let args = DispatchShape {
            row_stride_bytes: shape.row_stride_bytes as u64,
            blocks_per_row: shape.blocks_per_row,
            reserved: 0,
        };
        let grid = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(pipeline);
        // SAFETY: the full matrix span, device and alignment were checked.
        // setBytes copies the initialized, repr(C) dispatch arguments.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(weights.buffer), weights.offset, 0);
            encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of_val(&args), 3);
        }
        for token in 0..tokens {
            let input_offset = input.offset + token * shape.input_span;
            let output_offset = output.offset + token * shape.output_span;
            // SAFETY: the checked full spans bound every token offset and
            // guarantee disjoint aligned reads and writes. The caller keeps
            // the resources alive and synchronized through completion.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(input.buffer), input_offset, 1);
                encoder.setBuffer_offset_atIndex(Some(output.buffer), output_offset, 2);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                grid(shape.rows as usize / rows),
                grid(if rows == 8 {
                    64
                } else {
                    pipeline.threadExecutionWidth()
                }),
            );
        }
        Ok(())
    }
}

/// Pipelines for selecting and expanding native packed embedding rows.
pub struct PackedEmbeddings {
    q4k: Retained<Pipeline>,
    q6k: Retained<Pipeline>,
}

impl PackedEmbeddings {
    pub fn new(device: &Device) -> Result<Self, DecodeError> {
        let [q4k, q6k] = load_pipelines(device, ["embedding_q4k", "embedding_q6k"])?;
        Ok(Self { q4k, q6k })
    }

    /// Decode rows in request order into contiguous row-major F32 storage.
    /// Repeated row IDs produce repeated output rows. Validate the whole
    /// request before binding anything to the caller's compute encoder.
    ///
    /// # Safety
    ///
    /// Supply initialized packed blocks of the selected format, an active
    /// encoder and live, accessible GPU resources until completion. Distinct
    /// buffer objects must not alias within the bound spans. Synchronize prior
    /// writes and subsequent accesses, including CPU access and untracked
    /// resources. The caller submits the command and checks its status.
    pub unsafe fn encode_rows(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: PackedShape,
        weights: BufferBinding<'_>,
        rows: &[u32],
        output: BufferBinding<'_>,
    ) -> Result<(), DecodeError> {
        let pipeline = match shape.format {
            PackedFormat::Q4K => &self.q4k,
            PackedFormat::Q6K => &self.q6k,
        };
        let [weight_range, output_range] = shape.embedding_ranges(
            rows,
            [weights.offset, output.offset],
            [weights.buffer.length(), output.buffer.length()],
        )?;
        let device = pipeline.device();
        if !ptr::eq(&*device, &*encoder.device())
            || !ptr::eq(&*device, &*weights.buffer.device())
            || !ptr::eq(&*device, &*output.buffer.device())
        {
            return Err(DecodeError::DeviceMismatch);
        }
        if ptr::eq(weights.buffer, output.buffer)
            && weight_range.start < output_range.end
            && output_range.start < weight_range.end
        {
            return Err(DecodeError::OverlappingBindings(0, 1));
        }

        let grid = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(pipeline);
        for (slot, &row) in rows.iter().enumerate() {
            let source = weights.offset + row as usize * shape.row_stride_bytes;
            let dest = output.offset + slot * shape.input_span;
            // SAFETY: every row lies in the validated table span. The total
            // output span bounds the aligned destinations and is disjoint.
            // The caller guarantees device resource lifetime and ordering.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(weights.buffer), source, 0);
                encoder.setBuffer_offset_atIndex(Some(output.buffer), dest, 1);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                grid(shape.blocks_per_row as usize),
                grid(pipeline.threadExecutionWidth()),
            );
        }
        Ok(())
    }
}
