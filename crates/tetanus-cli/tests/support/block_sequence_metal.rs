use std::{collections::BTreeMap, ptr};

use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice, MTLResource};
use tetanus_cli::{
    metal_attention::{self as attn, AttentionBuffers, MetalAttention},
    metal_decode::{self as decode, PackedDecode},
    metal_norm::{RmsNorm, RmsShape},
    metal_pointwise::{Operation, Pointwise},
    metal_prompt,
    metal_rope::{MetalRope, MetalRopeKeyTap, RopeBuffers},
};

pub use super::super::block::metal::NamedBinding;
use super::super::block::{EPSILON, FF, H, STEPS, Step::*, block_bindings::Binding};
use super::{SequencePlan, validate};

pub struct SequencePipelines {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    norm: RmsNorm,
    pub(crate) projection: PackedDecode,
    pub prompt_tile: Option<decode::PackedPromptTile>,
    rope: MetalRope,
    key_tap: Option<MetalRopeKeyTap>,
    attention: MetalAttention,
    pointwise: Pointwise,
}

impl SequencePipelines {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        Ok(Self {
            device: device.retain(),
            norm: RmsNorm::new(device)?,
            prompt_tile: None,
            projection: PackedDecode::new(device).map_err(|e| e.to_string())?,
            rope: MetalRope::new(device)?,
            key_tap: None,
            attention: MetalAttention::new(device)?,
            pointwise: Pointwise::new(device).map_err(|e| e.to_string())?,
        })
    }

    pub fn new_with_key_tap(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        let mut pipelines = Self::new(device)?;
        pipelines.key_tap = Some(MetalRopeKeyTap::new(device)?);
        Ok(pipelines)
    }

    /// Record a contiguous chunk of the named synthetic block.
    ///
    /// # Safety
    /// Use an active serial encoder and tracked, live resources. Distinct
    /// Metal objects must not alias storage. Initialize operator inputs and
    /// the cache prefix before this chunk. Preserve ordered lifetimes through
    /// completion, discard the command buffer on error and read outputs
    /// only after successful completion.
    pub unsafe fn encode_named(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: SequencePlan,
        bindings: &[NamedBinding<'_>],
    ) -> Result<(), String> {
        if !ptr::eq(&*encoder.device(), &*self.device)
            || bindings
                .iter()
                .any(|binding| !ptr::eq(&*binding.buffer.device(), &*self.device))
        {
            return Err("sequence bindings use different Metal devices".into());
        }
        let spans: Vec<_> = bindings
            .iter()
            .map(|binding| Binding {
                name: binding.name,
                buffer: ptr::from_ref(binding.buffer).addr(),
                offset: binding.offset,
                extent: binding.extent,
                capacity: binding.buffer.length(),
                packed: binding.packed,
            })
            .collect();
        validate(plan, &spans)?;
        let by_name: BTreeMap<_, _> = bindings.iter().map(|b| (b.name, b)).collect();
        let dense = |name: &str| metal_prompt::BufferBinding {
            buffer: by_name[name].buffer,
            offset: by_name[name].offset,
        };
        let packed = |name: &str| decode::BufferBinding {
            buffer: by_name[name].buffer,
            offset: by_name[name].offset,
        };
        let cache = |name: &str| attn::BufferBinding {
            buffer: by_name[name].buffer,
            byte_offset: by_name[name].offset,
        };
        let key_tap = if by_name.contains_key("k_rope") {
            Some((
                self.key_tap
                    .as_ref()
                    .ok_or("k_rope requires traced RoPE pipeline")?,
                cache("k_rope"),
            ))
        } else {
            None
        };
        let tokens = plan.positions().len();
        // SAFETY: the whole named layout, device, cache bounds and absolute
        // positions were checked. Caller provides ordered cache visibility.
        unsafe {
            for step in STEPS {
                match step {
                    Norm(x, g, y, rows, width) => self.norm.encode(
                        encoder,
                        RmsShape {
                            rows: rows * tokens,
                            width,
                            input_stride: width,
                            output_stride: width,
                        },
                        EPSILON,
                        dense(x),
                        dense(g),
                        dense(y),
                    )?,
                    Project(x, w, y, ..) => {
                        let shape = by_name[w].packed.ok_or("missing packed shape")?;
                        // Keep one-token decoding and serial reference runs unchanged.
                        if let Some(tile) = self.prompt_tile.as_ref().filter(|_| tokens > 1) {
                            tile.encode_prompt(
                                encoder,
                                shape,
                                tokens,
                                packed(w),
                                packed(x),
                                packed(y),
                            )
                        } else {
                            self.projection.encode_prompt(
                                encoder,
                                shape,
                                tokens,
                                packed(w),
                                packed(x),
                                packed(y),
                            )
                        }
                        .map_err(|e| e.to_string())?;
                    }
                    Rope => {
                        let buffers = RopeBuffers {
                            q_norm: cache("q_norm"),
                            k_norm: cache("k_norm"),
                            value: cache("v"),
                            q_rope: cache("q_rope"),
                            key_cache: cache("k_cache_f16"),
                            value_cache: cache("v_cache_f16"),
                        };
                        if let Some((pipeline, tap)) = key_tap {
                            pipeline.encode(encoder, plan.rope(), buffers, tap)?;
                        } else {
                            self.rope.encode(encoder, plan.rope(), buffers)?;
                        }
                    }
                    Attention => self.attention.encode(
                        encoder,
                        plan.attention(),
                        AttentionBuffers {
                            query: cache("q_rope"),
                            key: cache("k_cache_f16"),
                            value: cache("v_cache_f16"),
                            output: cache("attention"),
                        },
                    )?,
                    Add(x, b, y) => self
                        .pointwise
                        .encode(
                            encoder,
                            Operation::Residual,
                            tokens * H,
                            [packed(x), packed(b), packed(y)],
                        )
                        .map_err(|e| e.to_string())?,
                    SwiGlu => self
                        .pointwise
                        .encode(
                            encoder,
                            Operation::SwiGlu,
                            tokens * FF,
                            [packed("gate"), packed("up"), packed("post_swiglu")],
                        )
                        .map_err(|e| e.to_string())?,
                }
            }
        }
        Ok(())
    }
}
