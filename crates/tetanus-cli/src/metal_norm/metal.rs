use super::RmsShape;
use crate::metal_prompt::BufferBinding;
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{
    ops::Range,
    ptr::{NonNull, eq},
};

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

#[repr(C)]
struct Params {
    width: u32,
    input_stride: u32,
    output_stride: u32,
    epsilon: f32,
}

fn checked_range(
    binding: BufferBinding<'_>,
    device: &Device,
    bytes: usize,
) -> Result<Range<usize>, &'static str> {
    if !eq(&*binding.buffer.device(), device) {
        return Err("RMSNorm buffer belongs to another Metal device");
    }
    if !binding.offset.is_multiple_of(size_of::<f32>()) {
        return Err("RMSNorm buffer offset must be FP32 aligned");
    }
    let end = binding
        .offset
        .checked_add(bytes)
        .ok_or("RMSNorm buffer end overflow")?;
    if end > binding.buffer.length() {
        return Err("RMSNorm buffer is too short");
    }
    Ok(binding.offset..end)
}

/// Reusable Metal pipeline for RMS normalization of independent FP32 rows.
pub struct RmsNorm {
    device: Retained<Device>,
    pipeline: Retained<Pipeline>,
    execution_width: usize,
}

impl RmsNorm {
    pub fn new(device: &Device) -> Result<Self, String> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let source = NSString::from_str(include_str!("rms_norm.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|error| format!("compile RMSNorm shader: {error}"))?;
        let function = library
            .newFunctionWithName(&NSString::from_str("rms_norm"))
            .ok_or("missing RMSNorm shader")?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| format!("build RMSNorm pipeline: {error}"))?;
        let execution_width = pipeline.threadExecutionWidth();
        if execution_width == 0
            || execution_width > pipeline.maxTotalThreadsPerThreadgroup()
            || execution_width > device.maxThreadsPerThreadgroup().width
            || pipeline.staticThreadgroupMemoryLength() != 0
        {
            return Err(
                "Metal device cannot dispatch one SIMD group per RMSNorm row without scratch"
                    .into(),
            );
        }
        Ok(Self {
            device: device.retain(),
            pipeline,
            execution_width,
        })
    }

    /// SIMD execution width reported by the compiled pipeline.
    pub fn thread_execution_width(&self) -> usize {
        self.execution_width
    }

    /// Encode one dispatch. The caller submits it and checks completion.
    ///
    /// The caller must supply finite FP32 input and gain values and keep the
    /// mathematical output magnitude within [`super::RMS_MAX_ABS_OUTPUT`].
    /// Epsilon must be positive and normal. Subnormal values can be flushed
    /// on Metal, so the baseline provides no subnormal parity guarantee.
    ///
    /// # Safety
    ///
    /// The encoder must be active. Initialize both input spans before execution.
    /// Keep every buffer valid and resident through command completion and order
    /// conflicting GPU and CPU accesses. The output must never alias input or gain
    /// through distinct buffer objects. Synchronize managed storage when required.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: RmsShape,
        epsilon: f32,
        input: BufferBinding<'_>,
        gain: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), &'static str> {
        let spans = shape.spans()?;
        if !epsilon.is_normal() || epsilon < 0.0 {
            return Err("RMSNorm epsilon must be positive and normal");
        }
        if !eq(&*encoder.device(), &*self.device) {
            return Err("RMSNorm encoder belongs to another Metal device");
        }
        let input_range = checked_range(input, &self.device, spans.input)?;
        let gain_range = checked_range(gain, &self.device, spans.gain)?;
        let output_range = checked_range(output, &self.device, spans.output)?;
        for (read, range) in [(input, input_range), (gain, gain_range)] {
            if eq(read.buffer, output.buffer)
                && range.start < output_range.end
                && output_range.start < range.end
            {
                return Err("RMSNorm output overlaps a read span");
            }
        }

        let params = Params {
            width: shape.width as u32,
            input_stride: shape.input_stride as u32,
            output_stride: shape.output_stride as u32,
            epsilon,
        };
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(&self.pipeline);
        // SAFETY: the checked byte spans cover shader accesses, and Params
        // matches the four fields in MSL. Metal copies Params during setBytes.
        // The caller maintains resource validity and synchronization.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(input.buffer), input.offset, 0);
            encoder.setBuffer_offset_atIndex(Some(gain.buffer), gain.offset, 1);
            encoder.setBuffer_offset_atIndex(Some(output.buffer), output.offset, 2);
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of_val(&params), 3);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(shape.rows),
                size(self.execution_width),
            );
        }
        Ok(())
    }
}
