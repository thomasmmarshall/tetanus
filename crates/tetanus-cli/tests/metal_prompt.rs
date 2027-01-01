#![cfg(target_os = "macos")]

#[path = "metal_prompt/calibration.rs"]
mod calibration;

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use tetanus_cli::metal_prompt::{BufferBinding, PromptMatmul, PromptShape, PromptVariant};

type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = ProtocolObject<dyn MTLBuffer>;

const PREFIX: usize = 3;
const PADDING: f32 = f32::from_bits(0x7fc0_0000);
const SENTINEL: f32 = -123456.0;
const SCALE: f32 = 1024.0;

fn upload(device: &Device, values: &[f32]) -> Retained<Buffer> {
    let buffer = device
        .newBufferWithLength_options(size_of_val(values), MTLResourceOptions::StorageModeShared)
        .expect("allocate shared buffer");
    // SAFETY: the new buffer is disjoint, aligned, and the same length as values.
    unsafe {
        std::ptr::copy_nonoverlapping(
            values.as_ptr(),
            buffer.contents().cast::<f32>().as_ptr(),
            values.len(),
        );
    }
    buffer
}

fn binding(buffer: &Buffer, elements: usize) -> BufferBinding<'_> {
    BufferBinding {
        buffer,
        offset: elements * size_of::<f32>(),
    }
}

fn fixture(
    rows: usize,
    width: usize,
    stride: usize,
    mut value: impl FnMut(usize, usize) -> f32,
) -> Vec<f32> {
    let mut data = vec![PADDING; PREFIX + (rows - 1) * stride + width];
    for (row, columns) in data[PREFIX..].chunks_mut(stride).enumerate() {
        for (col, slot) in columns[..width].iter_mut().enumerate() {
            *slot = value(row, col);
        }
    }
    data
}

fn activation(token: usize, k: usize) -> i32 {
    let value = ((token * 11 + k * 7) % 19) as i32 - 9;
    if k.is_multiple_of(5) {
        value * 128
    } else {
        value
    }
}

fn weight(row: usize, k: usize) -> i32 {
    ((row * 3 + k * 5) % 11) as i32 - 5
}

fn check_shape(
    device: &Device,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    matmul: &PromptMatmul,
    shape: PromptShape,
) {
    let activations = upload(
        device,
        &fixture(
            shape.tokens,
            shape.inputs,
            shape.activation_stride,
            |token, k| activation(token, k) as f32 / SCALE,
        ),
    );
    let weights = upload(
        device,
        &fixture(shape.rows, shape.inputs, shape.weight_stride, |row, k| {
            weight(row, k) as f32
        }),
    );
    let output_len = PREFIX + shape.tokens * shape.output_stride + 1;
    let mut expected = vec![SENTINEL; output_len];
    for (token, outputs) in expected[PREFIX..]
        .chunks_mut(shape.output_stride)
        .take(shape.tokens)
        .enumerate()
    {
        for (row, slot) in outputs[..shape.rows].iter_mut().enumerate() {
            let sum: i64 = (0..shape.inputs)
                .map(|k| i64::from(activation(token, k)) * i64::from(weight(row, k)))
                .sum();
            *slot = sum as f32 / SCALE;
        }
    }

    let tile_chunk = if shape.tokens <= 17 { 16 } else { 128 };
    for (variant, chunk) in [
        (PromptVariant::Scalar, shape.tokens),
        (PromptVariant::Tiled, shape.tokens),
        (PromptVariant::Tiled, tile_chunk),
    ] {
        let actual = project(queue, matmul, shape, &activations, &weights, variant, chunk);
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                actual.is_finite() && actual == expected,
                "{shape:?} {variant:?} chunk={chunk} index={index}: {actual} != {expected}",
            );
        }
    }
}

fn project(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    matmul: &PromptMatmul,
    shape: PromptShape,
    activations: &Buffer,
    weights: &Buffer,
    variant: PromptVariant,
    chunk: usize,
) -> Vec<f32> {
    let output_len = PREFIX + shape.tokens * shape.output_stride + 1;
    let mut initial = vec![SENTINEL; output_len];
    for row in initial[PREFIX..]
        .chunks_mut(shape.output_stride)
        .take(shape.tokens)
    {
        row[..shape.rows].fill(PADDING);
    }
    let output = upload(&queue.device(), &initial);
    let command = queue.commandBuffer().expect("command buffer");
    let encoder = command.computeCommandEncoder().expect("encoder");
    for start in (0..shape.tokens).step_by(chunk) {
        let piece = PromptShape {
            tokens: chunk.min(shape.tokens - start),
            ..shape
        };
        // SAFETY: all bindings use separate shared buffers with no host access
        // until the command finishes. Each dispatch writes disjoint rows.
        unsafe {
            matmul.encode(
                &encoder,
                variant,
                piece,
                binding(activations, PREFIX + start * shape.activation_stride),
                binding(weights, PREFIX),
                binding(&output, PREFIX + start * shape.output_stride),
            )
        }
        .expect("encode prompt");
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
    // SAFETY: after completion the shared output is initialized and idle.
    unsafe {
        std::slice::from_raw_parts(output.contents().cast::<f32>().as_ptr(), output_len).to_vec()
    }
}

fn check_rejections(
    device: &Device,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    matmul: &PromptMatmul,
) {
    let input = upload(device, &[1.0, 2.0, 3.0, 4.0]);
    let output = upload(device, &[SENTINEL; 4]);
    let shape = PromptShape {
        tokens: 1,
        rows: 2,
        inputs: 2,
        activation_stride: 2,
        weight_stride: 2,
        output_stride: 2,
    };
    let command = queue.commandBuffer().expect("command buffer");
    let encoder = command.computeCommandEncoder().expect("encoder");
    for (weights, result, message) in [
        (
            binding(&input, 1),
            binding(&output, 0),
            "prompt buffer is too short",
        ),
        (
            binding(&input, 0),
            BufferBinding {
                buffer: &output,
                offset: 1,
            },
            "prompt buffer offset must be FP32 aligned",
        ),
        (
            binding(&input, 0),
            binding(&input, 0),
            "prompt output overlaps an input span",
        ),
    ] {
        // SAFETY: buffers are valid shared allocations and idle. The checked
        // ranges are invalid, so encode returns before using the encoder.
        assert_eq!(
            unsafe {
                matmul.encode(
                    &encoder,
                    PromptVariant::Tiled,
                    shape,
                    binding(&input, 0),
                    weights,
                    result,
                )
            },
            Err(message)
        );
    }
    encoder.endEncoding();
}

#[test]
#[ignore = "requires an exclusive physical Apple Silicon Metal slot"]
fn prompt_projection_matches_integer_oracle() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("Metal device");
        let queue = device.newCommandQueue().expect("command queue");
        let matmul = PromptMatmul::new(&device).expect("compile E07 kernels");
        eprintln!(
            "{}: prompt pipeline execution widths tiled={}, scalar={}",
            device.name(),
            matmul.thread_execution_width(PromptVariant::Tiled),
            matmul.thread_execution_width(PromptVariant::Scalar),
        );
        check_rejections(&device, &queue, &matmul);
        for (tokens, rows, inputs) in [
            (1, 1, 1),
            (15, 16, 17),
            (16, 17, 15),
            (17, 15, 16),
            (127, 19, 27),
            (128, 32, 32),
            (129, 31, 33),
            (512, 33, 31),
        ] {
            check_shape(
                &device,
                &queue,
                &matmul,
                PromptShape {
                    tokens,
                    rows,
                    inputs,
                    activation_stride: inputs + 3,
                    weight_stride: inputs + 5,
                    output_stride: rows + 7,
                },
            );
        }
    });
}
