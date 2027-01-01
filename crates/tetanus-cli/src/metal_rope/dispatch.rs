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

pub struct MetalRope(RopeKernel);

/// Opt-in rotary cache encoder with a compact pre-cache F32 K output.
pub struct MetalRopeKeyTap(RopeKernel);

struct RopeKernel {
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

impl RopeKernel {
    fn new(device: &ProtocolObject<dyn MTLDevice>, name: &str) -> Result<Self, String> {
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
            .newFunctionWithName(&NSString::from_str(name))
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

    unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: RopePlan,
        buffers: RopeBuffers<'_>,
        key_tap: Option<BufferBinding<'_>>,
    ) -> Result<(), &'static str> {
        let device = self.pipeline.device();
        if !std::ptr::eq(&*encoder.device(), &*device) {
            return Err("Qwen3 RoPE encoder belongs to a different device");
        }
        let bindings = [
            (buffers.q_norm, plan.query_bytes()),
            (buffers.k_norm, plan.kv_input_bytes()),
            (buffers.value, plan.kv_input_bytes()),
            (buffers.q_rope, plan.query_bytes()),
            (buffers.key_cache, plan.cache_bytes()),
            (buffers.value_cache, plan.cache_bytes()),
        ];
        let mut regions: [Range<usize>; 6] = std::array::from_fn(|_| 0..0);
        for (index, &(binding, bytes)) in bindings.iter().enumerate() {
            regions[index] = binding_range(&device, binding, bytes)?;
        }
        for write in 3..bindings.len() {
            for other in 0..write {
                reject_overlap(
                    (bindings[write].0, &regions[write]),
                    (bindings[other].0, &regions[other]),
                )?;
            }
        }
        if let Some(tap) = key_tap {
            let range = binding_range(&device, tap, plan.kv_input_bytes())?;
            for ((binding, _), bound) in bindings.iter().zip(&regions) {
                reject_overlap((tap, &range), (*binding, bound))?;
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
            for (index, (binding, _)) in bindings.into_iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.byte_offset, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of::<Params>(), 6);
            if let Some(tap) = key_tap {
                encoder.setBuffer_offset_atIndex(Some(tap.buffer), tap.byte_offset, 7);
            }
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

fn binding_range(
    device: &ProtocolObject<dyn MTLDevice>,
    binding: BufferBinding<'_>,
    bytes: usize,
) -> Result<Range<usize>, &'static str> {
    if !std::ptr::eq(&*binding.buffer.device(), device) {
        return Err("Qwen3 RoPE buffer belongs to a different device");
    }
    if !binding.byte_offset.is_multiple_of(size_of::<f32>()) {
        return Err("unaligned Qwen3 RoPE buffer offset");
    }
    let end = binding
        .byte_offset
        .checked_add(bytes)
        .filter(|&end| end <= binding.buffer.length())
        .ok_or("Qwen3 RoPE buffer binding is out of bounds")?;
    Ok(binding.byte_offset..end)
}

fn reject_overlap(
    (a, a_range): (BufferBinding<'_>, &Range<usize>),
    (b, b_range): (BufferBinding<'_>, &Range<usize>),
) -> Result<(), &'static str> {
    if std::ptr::eq(a.buffer, b.buffer)
        && a_range.start < b_range.end
        && b_range.start < a_range.end
    {
        Err("Qwen3 RoPE output overlaps another binding")
    } else {
        Ok(())
    }
}

impl MetalRope {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        RopeKernel::new(device, "qwen3_rope_cache").map(Self)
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
        // SAFETY: no tap binding is needed for the untapped entry. The
        // caller satisfies the shared lifetime and synchronization contract.
        unsafe { self.0.encode(encoder, plan, buffers, None) }
    }
}

impl MetalRopeKeyTap {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        RopeKernel::new(device, "qwen3_rope_cache_key_tap").map(Self)
    }

    /// Encodes the same RoPE and cache writes with an additional pre-cache
    /// K output. The tap covers `plan.kv_input_bytes()` in contiguous F32
    /// token/head/channel order starting at its own four-byte-aligned offset.
    /// It must be disjoint from all other bindings.
    ///
    /// # Safety
    /// The caller must satisfy the resource, disjointness, and synchronization
    /// conditions of [`MetalRope::encode`], including the additional tap.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: RopePlan,
        buffers: RopeBuffers<'_>,
        key_tap: BufferBinding<'_>,
    ) -> Result<(), &'static str> {
        // SAFETY: this pipeline expects the extra tap, which the shared
        // encoder validates. The caller owns lifetime and synchronization.
        unsafe { self.0.encode(encoder, plan, buffers, Some(key_tap)) }
    }
}
