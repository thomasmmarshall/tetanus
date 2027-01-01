use std::{ops::Range, ptr::NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;

use super::AttentionPlan;

const SIMD_WIDTH: usize = 32;

#[repr(C)]
struct Params {
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    query_start: u32,
    scale: f32,
}

pub struct MetalAttention {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

#[derive(Clone, Copy)]
pub struct BufferBinding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub byte_offset: usize,
}

pub struct AttentionBuffers<'a> {
    pub query: BufferBinding<'a>,
    pub key: BufferBinding<'a>,
    pub value: BufferBinding<'a>,
    pub output: BufferBinding<'a>,
}

impl MetalAttention {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        // Keep the same floating-point mode on hosts predating setMathMode.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("causal.metal")),
                Some(&options),
            )
            .map_err(|error| error.to_string())?;
        let kernel = library
            .newFunctionWithName(&NSString::from_str("causal_attention"))
            .ok_or("missing causal attention kernel")?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&kernel)
            .map_err(|error| error.to_string())?;
        if pipeline.threadExecutionWidth() != SIMD_WIDTH
            || pipeline.maxTotalThreadsPerThreadgroup() < SIMD_WIDTH
        {
            return Err("causal attention requires a 32-lane SIMD group".into());
        }
        Ok(Self { pipeline })
    }

    /// Encodes one dispatch using a live encoder. Buffer offsets must be
    /// multiples of four bytes. With a shared arena buffer, the output byte
    /// range must be disjoint from every input range.
    ///
    /// # Safety
    ///
    /// All resources, including the pipeline, must remain alive until GPU
    /// completion. They must be resident and usable with this encoder. Every
    /// input must have been initialized in the documented format by execution
    /// time. Callers must synchronize accesses across CPU and GPU, including
    /// other encoders and untracked resources. Distinct buffer objects must
    /// not provide overlapping backing storage between output and inputs.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: AttentionPlan,
        buffers: AttentionBuffers<'_>,
    ) -> Result<(), &'static str> {
        let device = self.pipeline.device();
        if !std::ptr::eq(&*encoder.device(), &*device) {
            return Err("attention encoder belongs to a different Metal device");
        }
        let output_range = buffers.output.range(plan.query_bytes())?;
        let inputs = [
            (buffers.query, plan.query_bytes()),
            (buffers.key, plan.kv_bytes()),
            (buffers.value, plan.kv_bytes()),
        ];
        for (input, bytes) in inputs {
            let input_range = input.range(bytes)?;
            if std::ptr::eq(input.buffer, buffers.output.buffer)
                && input_range.start < output_range.end
                && output_range.start < input_range.end
            {
                return Err("attention output overlaps an input");
            }
        }
        for binding in [buffers.query, buffers.key, buffers.value, buffers.output] {
            if !std::ptr::eq(&*binding.buffer.device(), &*device) {
                return Err("attention buffer belongs to a different Metal device");
            }
        }

        let shape = plan.shape();
        let params = Params {
            query_heads: shape.query_heads,
            kv_heads: shape.kv_heads,
            head_dim: shape.head_dim,
            query_start: shape.query_start,
            scale: (shape.head_dim as f32).sqrt().recip(),
        };
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: the ranges are aligned and sized for all shader indices.
        // setBytes copies the fully initialized repr(C) parameters. The caller
        // maintains GPU resource lifetime, residency, and synchronization.
        unsafe {
            for (index, binding) in [buffers.query, buffers.key, buffers.value, buffers.output]
                .into_iter()
                .enumerate()
            {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.byte_offset, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of::<Params>(), 4);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: plan.threadgroups() as usize,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: SIMD_WIDTH,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}

impl BufferBinding<'_> {
    fn range(self, bytes: usize) -> Result<Range<usize>, &'static str> {
        if !self.byte_offset.is_multiple_of(size_of::<f32>()) {
            return Err("unaligned attention buffer offset");
        }
        let end = self
            .byte_offset
            .checked_add(bytes)
            .filter(|&end| end <= self.buffer.length())
            .ok_or("attention buffer binding is out of bounds")?;
        Ok(self.byte_offset..end)
    }
}
