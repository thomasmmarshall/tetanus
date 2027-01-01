//! Final RMS normalization and full raw logits for the pinned Qwen3 stack.

use super::{block::H, sequence::SequencePlan};
use tetanus_cli::metal_norm::RmsShape;

#[cfg(target_os = "macos")]
use {
    super::{
        block::{EPSILON, block_bindings::Binding, metal::NamedBinding},
        output_bindings,
    },
    objc2::{Message, rc::Retained, runtime::ProtocolObject},
    objc2_metal::{MTLBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLDevice, MTLResource},
    std::{collections::BTreeMap, ptr},
    tetanus_cli::{
        metal_decode::{self, PackedDecode},
        metal_norm::RmsNorm,
        metal_prompt,
    },
};

fn norm_shape(plan: SequencePlan) -> RmsShape {
    RmsShape {
        rows: plan.positions().len(),
        width: H,
        input_stride: H,
        output_stride: H,
    }
}

/// Append the final gain and full vocabulary projection to the serial encoder.
#[cfg(target_os = "macos")]
pub struct OutputPipelines {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    norm: RmsNorm,
    projection: PackedDecode,
}

#[cfg(target_os = "macos")]
impl OutputPipelines {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, String> {
        Ok(Self {
            device: device.retain(),
            norm: RmsNorm::new(device)?,
            projection: PackedDecode::new(device).map_err(|e| e.to_string())?,
        })
    }

    /// Encode final normalization and one full raw vocabulary row for each
    /// active token, in input row order. All named spans and devices are
    /// checked before the first dispatch.
    ///
    /// # Safety
    ///
    /// Use an active serial encoder with tracked resources. Supply the ordered
    /// layer-27 residual, final gain and packed output weights. Validate the
    /// pinned model's RMS epsilon before using this path. Ensure distinct
    /// Metal buffer objects do not alias backing storage, and retain all
    /// storage untouched by other work through command completion. Discard the
    /// entire command on error and only read outputs after success.
    pub unsafe fn encode_named(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: SequencePlan,
        bindings: &[NamedBinding<'_>],
    ) -> Result<(), String> {
        if !ptr::eq(&*encoder.device(), &*self.device)
            || bindings
                .iter()
                .any(|b| !ptr::eq(&*b.buffer.device(), &*self.device))
        {
            return Err("final output bindings use different Metal devices".into());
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
        output_bindings::validate(plan, &spans)?;
        let shape = norm_shape(plan);
        shape.spans()?;

        let named: BTreeMap<_, _> = bindings
            .iter()
            .map(|binding| (binding.name, binding))
            .collect();
        let dense = |name| metal_prompt::BufferBinding {
            buffer: named[name].buffer,
            offset: named[name].offset,
        };
        let packed = |name| metal_decode::BufferBinding {
            buffer: named[name].buffer,
            offset: named[name].offset,
        };
        let projection = named["output_weight"]
            .packed
            .ok_or("missing packed output shape")?;
        // SAFETY: the shared preflight established that named spans are
        // complete, disjoint and on this device. The caller owns the tracked,
        // serial lifetime, so the projection observes the preceding writes.
        unsafe {
            self.norm.encode(
                encoder,
                shape,
                EPSILON,
                dense("residual"),
                dense("final_gain"),
                dense("final_norm"),
            )?;
            self.projection
                .encode_prompt(
                    encoder,
                    projection,
                    shape.rows,
                    packed("output_weight"),
                    packed("final_norm"),
                    packed("logits"),
                )
                .map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_covers_active_tokens_and_one_shared_gain_at_nonzero_start() {
        for (tokens, start) in [(1, 0), (2, 1), (3, 0)] {
            let plan = SequencePlan::new(tokens, start, 3).unwrap();
            let shape = norm_shape(plan);
            let spans = shape.spans().unwrap();
            assert_eq!(shape.rows, tokens);
            assert_eq!(spans.input, tokens * H * size_of::<f32>());
            assert_eq!(spans.output, spans.input);
            assert_eq!(spans.gain, H * size_of::<f32>());
        }
    }
}
