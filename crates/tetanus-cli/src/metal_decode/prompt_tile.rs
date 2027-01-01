use super::{
    BufferBinding, DecodeError, Device, PackedFormat, PackedShape, Pipeline, load_pipelines,
    validate_prompt_bindings,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};
use std::ptr::NonNull;

const TILE_TOKENS: usize = 4;

#[repr(C)]
struct PromptDispatchShape {
    row_stride_bytes: u64,
    blocks_per_row: u32,
    rows: u32,
    tokens: u32,
    reserved: u32,
}

/// The four-token native packed projection. Construct separately from
/// batch-one decode to keep the tiled pipelines out of decode preparation.
pub struct PackedPromptTile {
    q4k: Retained<Pipeline>,
    q6k: Retained<Pipeline>,
}

impl PackedPromptTile {
    pub fn new(device: &Device) -> Result<Self, DecodeError> {
        let [q4k, q6k] =
            load_pipelines(device, ["packed_prompt_q4k_tile", "packed_prompt_q6k_tile"])?;
        Ok(Self { q4k, q6k })
    }

    fn pipeline(&self, format: PackedFormat) -> &Pipeline {
        match format {
            PackedFormat::Q4K => &self.q4k,
            PackedFormat::Q6K => &self.q6k,
        }
    }

    pub fn thread_execution_width(&self, format: PackedFormat) -> usize {
        self.pipeline(format).threadExecutionWidth()
    }

    /// Encode one tiled dispatch on the caller's encoder. The input and output
    /// use the same contiguous token rows as the serial packed prompt.
    ///
    /// # Safety
    /// The caller must satisfy the same resource lifetime, initialized packed
    /// data, disjoint backing storage and synchronization requirements as
    /// [`super::PackedDecode::encode_prompt`].
    pub unsafe fn encode_prompt(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: PackedShape,
        tokens: usize,
        weights: BufferBinding<'_>,
        input: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), DecodeError> {
        let token_count = u32::try_from(tokens).map_err(|_| DecodeError::InvalidShape)?;
        let pipeline = self.pipeline(shape.format);
        let bindings = [weights, input, output];
        validate_prompt_bindings(pipeline, encoder, shape, tokens, bindings)?;

        let paired = pipeline.threadExecutionWidth() == 32
            && tokens.is_multiple_of(4)
            && shape.rows.is_multiple_of(2);
        let args = PromptDispatchShape {
            row_stride_bytes: shape.row_stride_bytes as u64,
            blocks_per_row: shape.blocks_per_row,
            rows: shape.rows,
            tokens: token_count,
            reserved: u32::from(paired),
        };

        encoder.setComputePipelineState(pipeline);
        // SAFETY: the full bindings, device and all shader index bounds
        // were checked. setBytes copies the initialized parameter block.
        unsafe {
            for (index, binding) in bindings.into_iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.offset, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of_val(&args), 3);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: shape.rows as usize / if paired { 2 } else { 1 },
                height: tokens.div_ceil(TILE_TOKENS),
                depth: 1,
            },
            MTLSize {
                width: pipeline.threadExecutionWidth(),
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}
