use super::block_bindings;
use super::{BlockFixture, D, EPSILON, FF, H, KV, STEPS, Step::*};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice};
use std::collections::BTreeMap;
use tetanus_cli::{
    metal_attention::{
        self as attn, AttentionBuffers, AttentionPlan, AttentionShape, MetalAttention,
    },
    metal_decode::{self as decode, PackedDecode},
    metal_norm::{RmsNorm, RmsShape},
    metal_pointwise::{Operation, Pointwise},
    metal_prompt,
    metal_rope::{MetalRope, RopeBuffers, RopePlan},
};

/// One exact tensor span. Offsets and extents are bytes within this Metal
/// buffer, independent of any file offset. Only matrix weights carry a shape.
pub struct NamedBinding<'a> {
    pub name: &'static str,
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub offset: usize,
    pub extent: usize,
    pub packed: Option<decode::PackedShape>,
}

pub struct BlockPipelines {
    norm: RmsNorm,
    projection: PackedDecode,
    rope: MetalRope,
    attention: MetalAttention,
    pointwise: Pointwise,
}

impl BlockPipelines {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        Ok(Self {
            norm: RmsNorm::new(device)?,
            projection: PackedDecode::new(device).map_err(|e| e.to_string())?,
            rope: MetalRope::new(device)?,
            attention: MetalAttention::new(device)?,
            pointwise: Pointwise::new(device).map_err(|e| e.to_string())?,
        })
    }

    /// Record one block. Discard the whole command buffer on any error.
    ///
    /// # Safety
    /// Use an active serial compute encoder on Apple Silicon and a tracked
    /// buffer initialized with the complete fixture at byte zero. Keep the
    /// backing storage alive, resident and untouched by other work through
    /// command completion. Read results only on successful completion.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        buffer: &ProtocolObject<dyn MTLBuffer>,
        fixture: &BlockFixture,
    ) -> Result<(), String> {
        if buffer.length() < fixture.bytes().len() {
            return Err("short synthetic block arena".into());
        }
        let bindings: Vec<_> = fixture
            .bindings()
            .map(|(name, span, packed)| NamedBinding {
                name,
                buffer,
                offset: span.start,
                extent: span.len(),
                packed,
            })
            .collect();
        // SAFETY: the fixture provides the complete tracked layout above.
        unsafe { self.encode_named(encoder, &bindings) }
    }

    /// Record the fixed position-zero schedule. V and both caches have
    /// distinct destinations. For the pre-cache K rotation tap read k_norm
    /// (identity at zero). Discard the entire command on any error.
    ///
    /// # Safety
    /// Use an active serial Apple Silicon compute encoder with tracked
    /// resources. Different buffer objects must not alias storage. Initialize
    /// input, gains and packed weights in their declared formats. Retain all
    /// backing through completion without concurrent mutation or access to
    /// destinations. Read outputs only after successful completion.
    pub unsafe fn encode_named(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bindings: &[NamedBinding<'_>],
    ) -> Result<(), String> {
        let spans: Vec<_> = bindings
            .iter()
            .map(|b| block_bindings::Binding {
                name: b.name,
                buffer: std::ptr::from_ref(b.buffer).addr(),
                offset: b.offset,
                extent: b.extent,
                capacity: b.buffer.length(),
                packed: b.packed,
            })
            .collect();
        block_bindings::validate(&spans)?;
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
        // SAFETY: the preflight checked the entire schedule for missing names,
        // overlapping spans and shape errors. Primitive checks cover devices.
        // Caller ensures cross-object disjointness and ordered lifetimes.
        unsafe {
            for step in STEPS {
                match step {
                    Norm(x, g, y, rows, width) => {
                        let shape = RmsShape {
                            rows,
                            width,
                            input_stride: width,
                            output_stride: width,
                        };
                        self.norm
                            .encode(encoder, shape, EPSILON, dense(x), dense(g), dense(y))?;
                    }
                    Project(x, w, y, _, _) => self
                        .projection
                        .encode(
                            encoder,
                            by_name[w].packed.ok_or("missing packed shape")?,
                            packed(w),
                            packed(x),
                            packed(y),
                        )
                        .map_err(|e| e.to_string())?,
                    Rope => self.rope.encode(
                        encoder,
                        RopePlan::new(1, 0, 1)?,
                        RopeBuffers {
                            q_norm: cache("q_norm"),
                            k_norm: cache("k_norm"),
                            value: cache("v"),
                            q_rope: cache("q_rope"),
                            key_cache: cache("k_cache_f16"),
                            value_cache: cache("v_cache_f16"),
                        },
                    )?,
                    Attention => {
                        let plan = AttentionPlan::new(AttentionShape {
                            query_tokens: 1,
                            kv_tokens: 1,
                            query_start: 0,
                            query_heads: (H / D) as u32,
                            kv_heads: (KV / D) as u32,
                            head_dim: D as u32,
                        })?;
                        self.attention.encode(
                            encoder,
                            plan,
                            AttentionBuffers {
                                query: cache("q_rope"),
                                key: cache("k_cache_f16"),
                                value: cache("v_cache_f16"),
                                output: cache("attention"),
                            },
                        )?;
                    }
                    Add(x, b, y) => self
                        .pointwise
                        .encode(
                            encoder,
                            Operation::Residual,
                            H,
                            [packed(x), packed(b), packed(y)],
                        )
                        .map_err(|e| e.to_string())?,
                    SwiGlu => self
                        .pointwise
                        .encode(
                            encoder,
                            Operation::SwiGlu,
                            FF,
                            [packed("gate"), packed("up"), packed("post_swiglu")],
                        )
                        .map_err(|e| e.to_string())?,
                }
            }
        }
        Ok(())
    }
}
