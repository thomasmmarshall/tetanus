use super::{BufferBinding, Error, Operation, validate};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLDevice, MTLLanguageVersion, MTLLibrary, MTLResource, MTLSize,
};

type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

pub struct Pointwise {
    add: Retained<Pipeline>,
    swiglu: Retained<Pipeline>,
}

impl Pointwise {
    /// For Apple Silicon devices supporting nonuniform threadgroups.
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self, Error> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let source = NSString::from_str(include_str!("ops.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .map_err(|e| Error::Pipeline(e.to_string()))?;
        let build = |name: &str| {
            let function = library
                .newFunctionWithName(&NSString::from_str(name))
                .ok_or_else(|| Error::Pipeline(format!("missing {name}")))?;
            let pipeline = device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| Error::Pipeline(e.to_string()))?;
            let width = pipeline.threadExecutionWidth();
            if width == 0
                || width > pipeline.maxTotalThreadsPerThreadgroup()
                || width > device.maxThreadsPerThreadgroup().width
            {
                return Err(Error::Pipeline(format!("invalid SIMD width for {name}")));
            }
            Ok(pipeline)
        };
        Ok(Self {
            add: build("residual_add")?,
            swiglu: build("swiglu")?,
        })
    }

    fn pipeline(&self, op: Operation) -> &Pipeline {
        match op {
            Operation::Residual => &self.add,
            Operation::SwiGlu => &self.swiglu,
        }
    }

    pub fn thread_execution_width(&self, op: Operation) -> usize {
        self.pipeline(op).threadExecutionWidth()
    }

    /// Bind [skip, delta, residual] or [gate, up, post_swiglu] in that order.
    /// All spans are contiguous FP32. The caller owns command submission.
    ///
    /// # Safety
    /// Use an active encoder on Apple Silicon. Initialize the inputs and
    /// keep all resources and backing storage alive through completion.
    /// Distinct buffers must not alias writes. Order CPU and GPU accesses,
    /// including untracked hazards and cancellation, before any reuse.
    pub unsafe fn encode(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        op: Operation,
        elements: usize,
        bindings: [BufferBinding<'_>; 3],
    ) -> Result<(), Error> {
        let pipeline = self.pipeline(op);
        let device = pipeline.device();
        if !std::ptr::eq(&*device, &*encoder.device())
            || bindings
                .iter()
                .any(|b| !std::ptr::eq(&*device, &*b.buffer.device()))
        {
            return Err(Error::DeviceMismatch);
        }
        validate(
            elements,
            bindings.map(|b| (std::ptr::from_ref(b.buffer), b.offset, b.buffer.length())),
        )?;
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder.setComputePipelineState(pipeline);
        for (index, binding) in bindings.into_iter().enumerate() {
            // SAFETY: all three ranges were checked before mutating the encoder.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(binding.buffer), binding.offset, index);
            }
        }
        // Exactly one thread per element. Neither kernel uses group barriers.
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(elements),
            size(pipeline.threadExecutionWidth()),
        );
        Ok(())
    }
}
