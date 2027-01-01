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
    pub(crate) projection: PackedDecode,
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
        // SAFETY: the caller upholds the documented encoder and resource contract.
        unsafe { self.encode_output(encoder, plan, bindings, false) }
    }

    /// Normalize each active row and project only absolute position two.
    /// Other logits rows stay untouched. Requires cache capacity three and
    /// validates the ordinary full active bindings even if projection is skipped.
    ///
    /// # Safety
    /// The caller must uphold the same contract as [Self::encode_named].
    #[allow(dead_code)] // The selected output path has a separate integration.
    pub unsafe fn encode_last_named(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: SequencePlan,
        bindings: &[NamedBinding<'_>],
    ) -> Result<(), String> {
        // SAFETY: the caller upholds the documented encoder and resource contract.
        unsafe { self.encode_output(encoder, plan, bindings, true) }
    }

    unsafe fn encode_output(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        plan: SequencePlan,
        bindings: &[NamedBinding<'_>],
        last_only: bool,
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
        let last = if last_only {
            output_bindings::validate_last(plan, &spans)?
        } else {
            output_bindings::validate(plan, &spans)?;
            None
        };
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
        let project = if last_only {
            last.map(|row| (1, row.norm_offset, row.logits_offset))
        } else {
            Some((
                shape.rows,
                named["final_norm"].offset,
                named["logits"].offset,
            ))
        };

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
            if let Some((tokens, norm_offset, logits_offset)) = project {
                self.projection
                    .encode_prompt(
                        encoder,
                        projection,
                        tokens,
                        packed("output_weight"),
                        metal_decode::BufferBinding {
                            offset: norm_offset,
                            ..packed("final_norm")
                        },
                        metal_decode::BufferBinding {
                            offset: logits_offset,
                            ..packed("logits")
                        },
                    )
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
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
