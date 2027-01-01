use super::{PromptShape, TILE};
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{
    ops::Range,
    ptr::{NonNull, eq},
};

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

/// A caller-owned Metal buffer view with an FP32-aligned byte offset.
#[derive(Clone, Copy)]
pub struct BufferBinding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub offset: usize,
}

impl BufferBinding<'_> {
    fn checked_range(self, device: &Device, bytes: usize) -> Result<Range<usize>, &'static str> {
        if !eq(&*self.buffer.device(), device) {
            return Err("prompt buffer belongs to another Metal device");
        }
        if !self.offset.is_multiple_of(size_of::<f32>()) {
            return Err("prompt buffer offset must be FP32 aligned");
        }
        let end = self
            .offset
            .checked_add(bytes)
            .ok_or("prompt buffer end overflow")?;
        if end > self.buffer.length() {
            return Err("prompt buffer is too short");
        }
        Ok(self.offset..end)
    }
}

/// Both kernels evaluate the same dot products with accumulation in FP32.
#[derive(Clone, Copy, Debug)]
pub enum PromptVariant {
    Tiled,
    Scalar,
}

impl PromptVariant {
    /// Static scratch bytes per threadgroup. Neither kernel allocates global scratch.
    pub const fn threadgroup_scratch_bytes(self) -> usize {
        match self {
            Self::Tiled => 2 * TILE * TILE * size_of::<f32>(),
            Self::Scalar => 0,
        }
    }
}

/// Reusable pipelines for an existing Metal device.
pub struct PromptMatmul {
    device: Retained<Device>,
    tiled: Retained<Pipeline>,
    scalar: Retained<Pipeline>,
}

impl PromptMatmul {
    pub fn new(device: &Device) -> Result<Self, String> {
        let source = NSString::from_str(include_str!("matmul.metal"));
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        // Keep the MSL 2.4 fast-math setting available on earlier macOS versions.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|error| format!("compile prompt shaders: {error}"))?;
        let make_pipeline = |name| {
            let kernel = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| format!("missing prompt shader {name}"))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&kernel)
                .map_err(|error| format!("build prompt pipeline {name}: {error}"))?;
            let limit = device.maxThreadsPerThreadgroup();
            if pipeline.maxTotalThreadsPerThreadgroup() < TILE * TILE
                || limit.width < TILE
                || limit.height < TILE
                || pipeline.staticThreadgroupMemoryLength() > device.maxThreadgroupMemoryLength()
            {
                return Err(format!(
                    "Metal device cannot dispatch prompt pipeline {name}"
                ));
            }
            Ok(pipeline)
        };
        Ok(Self {
            device: device.retain(),
            tiled: make_pipeline("prompt_tiled")?,
            scalar: make_pipeline("prompt_scalar")?,
        })
    }

    fn pipeline(&self, variant: PromptVariant) -> &Pipeline {
        match variant {
            PromptVariant::Tiled => &self.tiled,
            PromptVariant::Scalar => &self.scalar,
        }
    }

    /// SIMD execution width reported by the compiled pipeline.
    pub fn thread_execution_width(&self, variant: PromptVariant) -> usize {
        self.pipeline(variant).threadExecutionWidth()
    }

    /// Encode one dispatch into an active compute encoder. The caller submits it
    /// and checks command completion before reading on the host.
    ///
    /// # Safety
    ///
    /// All buffers must remain valid and resident through completion, including
    /// for encoders that do not retain resources. Initialize the input ranges
    /// before execution and order all conflicting CPU and GPU accesses. The output
    /// must never alias either input through distinct Metal buffer objects.
    /// Overlapping spans within one buffer are rejected before dispatch. Do not reuse heap or arena storage
    /// while accessed by the GPU. Synchronize managed storage where required.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        variant: PromptVariant,
        shape: PromptShape,
        activations: BufferBinding<'_>,
        weights: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), &'static str> {
        let spans = shape.spans()?;
        if !eq(&*encoder.device(), &*self.device) {
            return Err("prompt encoder belongs to another Metal device");
        }
        let activation_range = activations.checked_range(&self.device, spans.activations)?;
        let weight_range = weights.checked_range(&self.device, spans.weights)?;
        let output_range = output.checked_range(&self.device, spans.output)?;
        for (input, range) in [(activations, activation_range), (weights, weight_range)] {
            if eq(input.buffer, output.buffer)
                && range.start < output_range.end
                && output_range.start < range.end
            {
                return Err("prompt output overlaps an input span");
            }
        }

        // spans() verified the dimensions and index ranges before narrowing.
        let params = [
            shape.tokens as u32,
            shape.rows as u32,
            shape.inputs as u32,
            shape.activation_stride as u32,
            shape.weight_stride as u32,
            shape.output_stride as u32,
        ];
        let pipeline = self.pipeline(variant);
        let size = |width, height| MTLSize {
            width,
            height,
            depth: 1,
        };
        encoder.setComputePipelineState(pipeline);
        // SAFETY: the shader's argument layout matches these buffers and the
        // validated spans cover its accesses. Metal copies params during setBytes.
        // The caller maintains resource validity and synchronization.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(activations.buffer), activations.offset, 0);
            encoder.setBuffer_offset_atIndex(Some(weights.buffer), weights.offset, 1);
            encoder.setBuffer_offset_atIndex(Some(output.buffer), output.offset, 2);
            encoder.setBytes_length_atIndex(NonNull::from(&params).cast(), size_of_val(&params), 3);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(shape.rows.div_ceil(TILE), shape.tokens.div_ceil(TILE)),
                size(TILE, TILE),
            );
        }
        Ok(())
    }
}
