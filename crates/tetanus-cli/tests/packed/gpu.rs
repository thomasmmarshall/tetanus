use super::fixture::{Fixture, cases};
use std::ptr::{self, NonNull};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;
use tetanus_cli::metal_decode::{BufferBinding, DecodeError, PackedDecode, PackedFormat};

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;

const SENTINEL: f32 = -123_456.0;

fn upload<T: Copy>(device: &Device, values: &[T]) -> Buffer {
    let bytes = size_of_val(values);
    let buffer = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .expect("shared allocation");
    // SAFETY: callers supply initialized primitive slices. The fresh shared
    // buffer is disjoint and has room for the complete slice.
    unsafe {
        ptr::copy_nonoverlapping(
            values.as_ptr().cast::<u8>(),
            buffer.contents().cast::<u8>().as_ptr(),
            bytes,
        );
    }
    buffer
}

fn grid(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

struct Screen {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    packed: PackedDecode,
    materialized: Retained<Pipeline>,
}

impl Screen {
    fn new() -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        eprintln!("Metal device: {}", device.name());
        let packed = PackedDecode::new(&device).expect("compile packed shaders");
        for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
            eprintln!(
                "{format:?}: {} SIMD lanes per row",
                packed.thread_execution_width(format)
            );
        }
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version2_4);
        #[allow(deprecated)]
        options.setFastMathEnabled(false);
        let source = NSString::from_str(include_str!("materialized.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, Some(&options))
            .expect("compile materialized shader");
        let kernel = library
            .newFunctionWithName(&NSString::from_str("materialized_matvec"))
            .unwrap();
        let materialized = device
            .newComputePipelineStateWithFunction_error(&kernel)
            .unwrap();
        let queue = device.newCommandQueue().unwrap();
        Self {
            device,
            queue,
            packed,
            materialized,
        }
    }

    fn check(&self, case: &Fixture) {
        let expected = case.expected();
        let mut bytes = vec![0xed];
        bytes.extend_from_slice(&case.packed);
        let weights = upload(&self.device, &bytes);
        let expanded = upload(&self.device, &case.expanded);

        let mut shared = vec![SENTINEL];
        shared.extend_from_slice(&case.input);
        shared.push(SENTINEL);
        let output_start = shared.len();
        shared.extend(vec![f32::NAN; case.rows]);
        shared.push(SENTINEL);
        let workspace = upload(&self.device, &shared);
        let control = upload(&self.device, &vec![f32::NAN; case.rows]);
        let input = BufferBinding {
            buffer: &workspace,
            offset: 4,
        };
        let output = BufferBinding {
            buffer: &workspace,
            offset: output_start * 4,
        };
        let packed = BufferBinding {
            buffer: &weights,
            offset: 1,
        };
        let command = self.queue.commandBuffer().unwrap();
        let encoder = command.computeCommandEncoder().unwrap();

        // SAFETY: all live, synchronized buffers are owned by this call. The
        // intentional overlap probes report errors before encoding work.
        unsafe {
            assert_eq!(
                self.packed
                    .encode(&encoder, case.shape, packed, input, input),
                Err(DecodeError::OverlappingBindings(1, 2))
            );
            self.packed
                .encode(&encoder, case.shape, packed, input, output)
                .unwrap();
        }
        encoder.setComputePipelineState(&self.materialized);
        let columns = u32::try_from(case.columns).unwrap();
        // SAFETY: the control uses dense rows and the same bounded input span,
        // and writes one checked element per dispatched threadgroup.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&expanded), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(input.buffer), input.offset, 1);
            encoder.setBuffer_offset_atIndex(Some(&control), 0, 2);
            encoder.setBytes_length_atIndex(
                NonNull::from(&columns).cast(),
                size_of_val(&columns),
                3,
            );
        }
        encoder.dispatchThreadgroups_threadsPerThreadgroup(grid(case.rows), grid(1));
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert_eq!(
            command.status(),
            MTLCommandBufferStatus::Completed,
            "{:?}",
            command.error()
        );

        // SAFETY: both buffers contain initialized f32 values and the
        // completed command is no longer accessing them.
        let (workspace, control) = unsafe {
            (
                std::slice::from_raw_parts(
                    workspace.contents().cast::<f32>().as_ptr(),
                    shared.len(),
                ),
                std::slice::from_raw_parts(control.contents().cast::<f32>().as_ptr(), case.rows),
            )
        };
        assert_eq!(&workspace[..output_start], &shared[..output_start]);
        assert_eq!(workspace[output_start + case.rows], SENTINEL);
        assert_eq!(control, expected, "materialized control");
        assert_eq!(
            &workspace[output_start..output_start + case.rows],
            expected,
            "packed {:?}, {}x{}",
            case.format,
            case.rows,
            case.columns
        );
    }
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn compare_packed_and_materialized() {
    objc2::rc::autoreleasepool(|_| {
        let screen = Screen::new();
        for case in cases() {
            screen.check(&case);
        }
    });
}
