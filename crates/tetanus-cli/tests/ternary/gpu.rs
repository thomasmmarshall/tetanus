use super::{Fixture, ROWS, cases, wire_case};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::*;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

type Device = ProtocolObject<dyn MTLDevice>;
type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

fn upload<T: Copy>(device: &Device, values: &[T]) -> Buffer {
    let bytes = size_of_val(values);
    assert_ne!(bytes, 0);
    let buffer = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .expect("shared allocation");
    // SAFETY: copy exactly the slice's byte span to fresh disjoint storage.
    // All callers use plain primitive numbers and no command is in flight.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr().cast::<u8>(),
            buffer.contents().cast::<u8>().as_ptr(),
            bytes,
        );
    }
    buffer
}

fn pipeline(
    device: &Device,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Retained<Pipeline> {
    let kernel = library
        .newFunctionWithName(&NSString::from_str(name))
        .expect("kernel name");
    device
        .newComputePipelineStateWithFunction_error(&kernel)
        .expect("compute pipeline")
}

struct Screen {
    device: Retained<Device>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    packed: Retained<Pipeline>,
    expanded: Retained<Pipeline>,
}

impl Screen {
    fn new() -> Self {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        let source = NSString::from_str(include_str!("matvec.metal"));
        let library = device
            .newLibraryWithSource_options_error(&source, None)
            .expect("compile ternary shaders");
        eprintln!("Metal device: {}", device.name());
        Self {
            queue: device.newCommandQueue().expect("command queue"),
            packed: pipeline(&device, &library, "ternary_packed"),
            expanded: pipeline(&device, &library, "ternary_expanded"),
            device,
        }
    }

    fn check(&self, case: &Fixture, packed: bool) {
        case.validate().expect("validate all buffer bounds");
        let (kernel, weights) = if packed {
            (&self.packed, upload(&self.device, &case.packed))
        } else {
            (&self.expanded, upload(&self.device, &case.expanded))
        };
        let input = upload(&self.device, &case.input);
        let output = upload(&self.device, &[f32::NAN; ROWS]);
        let shape = upload(&self.device, &[case.columns as u32, case.width as u32]);
        let command = self.queue.commandBuffer().expect("command buffer");
        let encoder = command.computeCommandEncoder().expect("encoder");
        encoder.setComputePipelineState(kernel);
        let grid = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        // SAFETY: validation bounds the 32-bit shader offsets and verifies
        // both layouts. Each threadgroup has one SIMD group writing one row.
        // Shared buffers remain alive and untouched until completion.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(&weights), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(&input), 0, 1);
            encoder.setBuffer_offset_atIndex(Some(&output), 0, 2);
            encoder.setBuffer_offset_atIndex(Some(&shape), 0, 3);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                grid(ROWS),
                grid(kernel.threadExecutionWidth()),
            );
        }
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        assert!(
            command.status() == MTLCommandBufferStatus::Completed,
            "Metal command failed: {:?}",
            command.error()
        );
        // SAFETY: all ROWS output slots were initialised with NaNs before
        // submission. The completed command no longer accesses shared memory.
        let actual = unsafe { output.contents().cast::<[f32; ROWS]>().read_unaligned() };
        assert_eq!(
            actual, case.expected,
            "columns={} group={} packed={packed}",
            case.columns, case.width
        );
    }
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn compare_packed_and_expanded() {
    objc2::rc::autoreleasepool(|_| {
        let screen = Screen::new();
        for case in cases().chain([wire_case()]) {
            screen.check(&case, false);
            screen.check(&case, true);
        }
    });
}
