use std::ptr::{self, NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLResource, MTLSize,
};

use super::{DecodeError, PackedFormat, PackedShape};

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

/// Buffer and byte offset for a GPU-resident tensor.
#[derive(Clone, Copy)]
pub struct BufferBinding<'a> {
    pub buffer: &'a ProtocolObject<dyn MTLBuffer>,
    pub offset: usize,
}

pub struct PackedDecode {
    q4k: Retained<Pipeline>,
    q6k: Retained<Pipeline>,
}

#[repr(C)]
struct DispatchShape {
    row_stride_bytes: u64,
    blocks_per_row: u32,
    reserved: u32,
}

impl PackedDecode {
    pub fn new(device: &Device) -> Result<Self, DecodeError> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        // This setter is available on older macOS releases as well.
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let source = NSString::from_str(include_str!("matvec.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|error| DecodeError::Pipeline(error.to_string()))?;
        let pipeline = |name: &str| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| DecodeError::Pipeline(format!("missing kernel {name}")))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|error| DecodeError::Pipeline(error.to_string()))?;
            let width = pipeline.threadExecutionWidth();
            if width == 0
                || width > pipeline.maxTotalThreadsPerThreadgroup()
                || width > device.maxThreadsPerThreadgroup().width
            {
                return Err(DecodeError::Pipeline(format!(
                    "unsupported SIMD width {width} for {name}"
                )));
            }
            Ok(pipeline)
        };
        Ok(Self {
            q4k: pipeline("packed_q4k")?,
            q6k: pipeline("packed_q6k")?,
        })
    }

    /// SIMD lanes per row on the device used to build these pipelines.
    pub fn thread_execution_width(&self, format: PackedFormat) -> usize {
        self.pipeline(format).threadExecutionWidth()
    }

    fn pipeline(&self, format: PackedFormat) -> &Pipeline {
        match format {
            PackedFormat::Q4K => &self.q4k,
            PackedFormat::Q6K => &self.q6k,
        }
    }

    /// Encode a dispatch on an existing compute encoder. The caller handles
    /// encoder completion, command submission and any synchronization.
    ///
    /// For numerical correctness, the read spans must contain initialized
    /// GGUF little-endian blocks of the selected format and F32 activations.
    /// Finite arithmetic is the caller's responsibility. GPU-private weights
    /// are never copied to the host for inspection.
    ///
    /// # Safety
    ///
    /// Use an active encoder. Keep resources alive and accessible until the
    /// command has completed, including backing storage for no-copy buffers.
    /// Distinct buffer objects must not alias within the bound spans. Ensure
    /// all prior writes are visible and order conflicting accesses, including
    /// CPU accesses, resource reuse and hazards on untracked buffers.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        shape: PackedShape,
        weights: BufferBinding<'_>,
        input: BufferBinding<'_>,
        output: BufferBinding<'_>,
    ) -> Result<(), DecodeError> {
        let pipeline = self.pipeline(shape.format);
        let bindings = [weights, input, output];
        let ranges = shape.binding_ranges(
            bindings.map(|binding| binding.offset),
            bindings.map(|binding| binding.buffer.length()),
        )?;
        let device = pipeline.device();
        if !ptr::eq(&*device, &*encoder.device())
            || bindings
                .iter()
                .any(|binding| !ptr::eq(&*device, &*binding.buffer.device()))
        {
            return Err(DecodeError::DeviceMismatch);
        }
        for i in 0..bindings.len() {
            for j in i + 1..bindings.len() {
                if ptr::eq(bindings[i].buffer, bindings[j].buffer)
                    && ranges[i].start < ranges[j].end
                    && ranges[j].start < ranges[i].end
                {
                    return Err(DecodeError::OverlappingBindings(i, j));
                }
            }
        }

        let args = DispatchShape {
            row_stride_bytes: shape.row_stride_bytes as u64,
            blocks_per_row: shape.blocks_per_row,
            reserved: 0,
        };
        let grid = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(pipeline);
        // SAFETY: sizes, alignment, overlap and device identity were checked
        // before binding. The caller guarantees external lifetime and hazards.
        // setBytes copies the initialized, repr(C) dispatch arguments.
        unsafe {
            for (index, binding) in bindings.into_iter().enumerate() {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.offset, index);
            }
            encoder.setBytes_length_atIndex(NonNull::from(&args).cast(), size_of_val(&args), 3);
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            grid(shape.rows as usize),
            grid(pipeline.threadExecutionWidth()),
        );
        Ok(())
    }
}
