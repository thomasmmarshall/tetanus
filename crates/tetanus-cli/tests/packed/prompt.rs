use objc2_metal::*;
use tetanus_cli::metal_decode::{
    BufferBinding, DecodeError, PackedDecode, PackedFormat, PackedPromptTile,
};

use super::{Device, SENTINEL, upload};
use crate::prompt_fixture::{PromptFixture, TOKEN_COUNTS};

fn check(
    case: &PromptFixture,
    device: &Device,
    queue: &objc2::runtime::ProtocolObject<dyn MTLCommandQueue>,
    encode: impl Fn(
        &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
        [BufferBinding<'_>; 3],
    ) -> Result<(), DecodeError>,
) -> Vec<f32> {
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

    assert_eq!(
        encode(&encoder, [weights, input, too_short]),
        Err(DecodeError::ShortBinding(2))
    );
    assert_eq!(
        encode(&encoder, [weights, input, input]),
        Err(DecodeError::OverlappingBindings(1, 2))
    );
    encode(&encoder, [weights, input, output]).unwrap();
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
    workspace[first_output..first_output + case.expected.len()].to_vec()
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn serial_packed_prompt_matches_independent_scalar_control() {
    verify_serial(PackedDecode::new);
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn partial_packed_prompt_matches_independent_scalar_control() {
    verify_serial(PackedDecode::for_session);
}

fn verify_serial(build: fn(&Device) -> Result<PackedDecode, DecodeError>) {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        eprintln!("Metal device: {}", device.name());
        let queue = device.newCommandQueue().unwrap();
        let decode = build(&device).expect("compile packed matvec shaders");
        let mut compared = 0;
        for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
            for (tokens, rows) in TOKEN_COUNTS.into_iter().map(|n| (n, 7)).chain([(1, 8)]) {
                let case = PromptFixture::with_rows(format, tokens, rows);
                let serial = check(
                    &case,
                    &device,
                    &queue,
                    |encoder, [weights, input, output]| {
                        // SAFETY: `check` keeps the buffers live, uses synchronized
                        // shared storage and expects invalid ranges to be rejected.
                        unsafe {
                            decode.encode_prompt(
                                encoder,
                                case.matrix.shape,
                                case.tokens,
                                weights,
                                input,
                                output,
                            )
                        }
                    },
                );
                assert_eq!(
                    serial, case.expected,
                    "serial prompt {format:?}, T={tokens}"
                );
                compared += case.expected.len();
            }
        }
        assert_eq!(compared, 436);
        eprintln!("exact serial packed prompt outputs: {compared}");
    });
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal access"]
fn tiled_packed_prompt_matches_serial_and_independent_scalar_control() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        eprintln!("Metal device: {}", device.name());
        let queue = device.newCommandQueue().unwrap();
        let decode = PackedDecode::new(&device).expect("compile packed matvec shaders");
        let tiled =
            PackedPromptTile::for_session(&device).expect("compile packed prompt tile shaders");
        let mut compared = 0;
        for format in [PackedFormat::Q4K, PackedFormat::Q6K] {
            assert_eq!(
                tiled.thread_execution_width(format),
                decode.thread_execution_width(format)
            );
            for (tokens, rows) in
                TOKEN_COUNTS
                    .into_iter()
                    .map(|n| (n, 7))
                    .chain([(4, 8), (8, 8), (16, 8), (32, 8)])
            {
                let case = PromptFixture::with_rows(format, tokens, rows);
                let serial = check(
                    &case,
                    &device,
                    &queue,
                    |encoder, [weights, input, output]| {
                        // SAFETY: `check` uses live, synchronized shared storage and
                        // checks rejection of invalid binding ranges.
                        unsafe {
                            decode.encode_prompt(
                                encoder,
                                case.matrix.shape,
                                case.tokens,
                                weights,
                                input,
                                output,
                            )
                        }
                    },
                );
                let tile = check(
                    &case,
                    &device,
                    &queue,
                    |encoder, [weights, input, output]| {
                        // SAFETY: same checked lifetime and synchronization as serial.
                        unsafe {
                            tiled.encode_prompt(
                                encoder,
                                case.matrix.shape,
                                case.tokens,
                                weights,
                                input,
                                output,
                            )
                        }
                    },
                );
                assert_eq!(
                    serial, case.expected,
                    "serial prompt {format:?}, T={tokens}"
                );
                assert_eq!(tile, serial, "tiled prompt {format:?}, T={tokens}");
                compared += case.expected.len();
            }
        }
        assert!(tiled.supports_matrix());
        assert_eq!(compared, 1380);
        eprintln!("exact tiled prompt outputs matched to serial and scalar control: {compared}");
    });
}
