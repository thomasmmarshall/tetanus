use super::{BlockFixture, D, EPSILON, FF, H, KV, STEPS, Step::*, matrix};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice};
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
        let offset = |name: &str| fixture.span(name).start;
        let dense = |name| metal_prompt::BufferBinding {
            buffer,
            offset: offset(name),
        };
        let packed = |name| decode::BufferBinding {
            buffer,
            offset: offset(name),
        };
        let cache = |name| attn::BufferBinding {
            buffer,
            byte_offset: offset(name),
        };
        // SAFETY: the closed fixture layout assigns each tensor a unique,
        // aligned span. Each primitive checks device and extent again. Serial
        // dispatch order preserves dependencies under the caller contract.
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
                    Project(x, w, y, n, k) => self
                        .projection
                        .encode(encoder, matrix(n, k), packed(w), packed(x), packed(y))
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
