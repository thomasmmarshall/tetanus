use std::{ops::Range, ptr::NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::metal_attention::BufferBinding;

use super::{HEAD_DIM, KV_HEADS, QUERY_HEADS, RopePlan, THETA};

#[repr(C)]
struct Params {
    position_start: u32,
    pairs: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    theta: f32,
}

pub struct MetalRope {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    width: usize,
}

pub struct RopeBuffers<'a> {
    pub q_norm: BufferBinding<'a>,
    pub k_norm: BufferBinding<'a>,
    pub value: BufferBinding<'a>,
    pub q_rope: BufferBinding<'a>,
    pub key_cache: BufferBinding<'a>,
    pub value_cache: BufferBinding<'a>,
}

impl MetalRope {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(
                &NSString::from_str(include_str!("apply.metal")),
                Some(&options),
            )
            .map_err(|error| error.to_string())?;
        let kernel = library
            .newFunctionWithName(&NSString::from_str("qwen3_rope_cache"))
            .ok_or("missing Qwen3 rotary cache kernel")?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&kernel)
            .map_err(|error| error.to_string())?;
        let width = pipeline.threadExecutionWidth();
        if width == 0 || width > pipeline.maxTotalThreadsPerThreadgroup() {
            return Err("unsupported Qwen3 rotary cache pipeline width".into());
        }
        Ok(Self { pipeline, width })
    }

    /// Encodes a chunk with no additional allocation or command submission.
    /// All offsets are four-byte aligned. Output ranges must be disjoint
    /// from one another and the three input ranges. Cache bindings cover
    /// the full capacity and only the planned absolute slots are written.
    ///
    /// # Safety
    /// The encoder must be live and all resources must be resident and remain
    /// alive until execution completes. Each input must be initialized in the
    /// documented format. The caller synchronizes CPU and GPU access, protects
    /// recorded cache history and commits visible depth only after success.
    /// Distinct Metal buffer objects must not alias any writable backing range.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: RopePlan,
        buffers: RopeBuffers<'_>,
    ) -> Result<(), &'static str> {
        let device = self.pipeline.device();
        if !std::ptr::eq(&*encoder.device(), &*device) {
            return Err("Qwen3 RoPE encoder belongs to a different device");
        }
        let bindings = [
            buffers.q_norm,
            buffers.k_norm,
            buffers.value,
            buffers.q_rope,
            buffers.key_cache,
            buffers.value_cache,
        ];
        let lengths = [
            plan.query_bytes(),
            plan.kv_input_bytes(),
            plan.kv_input_bytes(),
            plan.query_bytes(),
            plan.cache_bytes(),
            plan.cache_bytes(),
        ];
        let mut regions: [Range<usize>; 6] = std::array::from_fn(|_| 0..0);
        for (index, binding) in bindings.iter().enumerate() {
            if !std::ptr::eq(&*binding.buffer.device(), &*device) {
                return Err("Qwen3 RoPE buffer belongs to a different device");
            }
            if !binding.byte_offset.is_multiple_of(size_of::<f32>()) {
                return Err("unaligned Qwen3 RoPE buffer offset");
            }
            let end = binding
                .byte_offset
                .checked_add(lengths[index])
                .filter(|&end| end <= binding.buffer.length())
                .ok_or("Qwen3 RoPE buffer binding is out of bounds")?;
            regions[index] = binding.byte_offset..end;
        }
        for write in 3..bindings.len() {
            for other in 0..write {
                if std::ptr::eq(bindings[write].buffer, bindings[other].buffer)
                    && regions[write].start < regions[other].end
                    && regions[other].start < regions[write].end
                {
                    return Err("Qwen3 RoPE output overlaps another binding");
                }
            }
        }

        let params = Params {
            position_start: plan.positions().start as u32,
            pairs: plan.rotary_pairs() as u32,
            query_heads: QUERY_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            theta: THETA,
        };
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: Every binding covers the full range used by the kernel.
        // setBytes copies the initialized repr(C) parameter block. The caller
        // maintains resource lifetime and synchronization.
        unsafe {
            for (index, binding) in bindings.into_iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.byte_offset, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of::<Params>(), 6);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: plan.rotary_pairs().div_ceil(self.width),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: self.width,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }
}
