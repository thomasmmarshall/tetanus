use objc2_metal::*;
use tetanus_cli::metal_decode::{BufferBinding, DecodeError, PackedDecode, PackedFormat};

use super::{Device, SENTINEL, upload};
use crate::prompt_fixture::{PromptFixture, TOKEN_COUNTS};

fn check(
    case: &PromptFixture,
    device: &Device,
    queue: &objc2::runtime::ProtocolObject<dyn MTLCommandQueue>,
    decode: &PackedDecode,
) {
    let mut packed_bytes = vec![0xa5];
    packed_bytes.extend_from_slice(&case.matrix.packed);
    let packed = upload(device, &packed_bytes);

    let mut floats = vec![SENTINEL];
    floats.extend_from_slice(&case.input);
    floats.push(SENTINEL);
    let first_output = floats.len();
    floats.extend(vec![SENTINEL; case.expected.len() + 1]);
    let workspace = upload(device, &floats);
    let short_output = upload(device, &vec![SENTINEL; case.expected.len() - 1]);

    let weights = BufferBinding {
        buffer: &packed,
        offset: 1,
    };
    let input = BufferBinding {
        buffer: &workspace,
        offset: 4,
    };
    let output = BufferBinding {
        buffer: &workspace,
        offset: first_output * 4,
    };
    let too_short = BufferBinding {
        buffer: &short_output,
        offset: 0,
    };
    let command = queue.commandBuffer().unwrap();
    let encoder = command.computeCommandEncoder().unwrap();

    // SAFETY: the real bindings are synchronized, live through completion,
    // and use disjoint validated spans. Negative probes must return before
    // they encode any GPU work.
    unsafe {
        assert_eq!(
            decode.encode_prompt(
                &encoder,
                case.matrix.shape,
                case.tokens,
                weights,
                input,
                too_short
            ),
            Err(DecodeError::ShortBinding(2))
        );
        assert_eq!(
            decode.encode_prompt(
                &encoder,
                case.matrix.shape,
                case.tokens,
                weights,
                input,
                input
            ),
            Err(DecodeError::OverlappingBindings(1, 2))
        );
        decode
            .encode_prompt(
                &encoder,
                case.matrix.shape,
                case.tokens,
                weights,
                input,
                output,
            )
            .unwrap();
    }
    encoder.endEncoding();
    command.commit();
    command.waitUntilCompleted();
    assert_eq!(
        command.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        command.error()
    );

    // SAFETY: both shared buffers were initialized and the command has completed.
    let (workspace, rejected) = unsafe {
        (
            std::slice::from_raw_parts(workspace.contents().cast::<f32>().as_ptr(), floats.len()),
            std::slice::from_raw_parts(
                short_output.contents().cast::<f32>().as_ptr(),
                case.expected.len() - 1,
            ),
        )
    };
    assert_eq!(&workspace[..first_output], &floats[..first_output]);
    assert_eq!(workspace[first_output + case.expected.len()], SENTINEL);
    assert!(rejected.iter().all(|&value| value == SENTINEL));
    assert_eq!(
        &workspace[first_output..first_output + case.expected.len()],
        case.expected,
        "serial prompt {:?}, T={}",
        case.matrix.format,
        case.tokens
    );
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn serial_packed_prompt_matches_independent_scalar_control() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        eprintln!("Metal device: {}", device.name());
        let queue = device.newCommandQueue().unwrap();
        let decode = PackedDecode::new(&device).expect("compile packed matvec shaders");
        let mut compared = 0;
        for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
            for tokens in TOKEN_COUNTS {
                let case = PromptFixture::new(format, tokens);
                check(&case, &device, &queue, &decode);
                compared += case.expected.len();
            }
        }
        assert_eq!(compared, 420);
        eprintln!("exact serial packed prompt outputs: {compared}");
    });
}
