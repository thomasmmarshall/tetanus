#[path = "../support/metal_error.rs"]
mod metal_error;

use super::{Fixture, GAIN_PREFIX, INPUT_PREFIX, PADDING, exact_fixture};
use metal_error::{Verdict, compare};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use tetanus_cli::{
    metal_norm::{RmsNorm, RmsShape},
    metal_prompt::BufferBinding,
};

type Device = ProtocolObject<dyn MTLDevice>;
type Buffer = ProtocolObject<dyn MTLBuffer>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;

const OUTPUT_PREFIX: usize = 7;
const GUARD: f32 = 123456.0;

fn upload(device: &Device, values: &[f32]) -> Retained<Buffer> {
    let buffer = device
        .newBufferWithLength_options(size_of_val(values), MTLResourceOptions::StorageModeShared)
        .expect("shared buffer");
    // SAFETY: the fresh buffer is aligned, disjoint and sized to the source.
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

fn check_rejections(device: &Device, queue: &Queue, pipeline: &RmsNorm) {
    let shape = RmsShape {
        rows: 1,
        width: 2,
        input_stride: 2,
        output_stride: 2,
    };
    let input = upload(device, &[1.0, 2.0]);
    let gain = upload(device, &[1.0, 1.0]);
    let output = upload(device, &[PADDING; 2]);
    let command = queue.commandBuffer().expect("command buffer");
    let encoder = command.computeCommandEncoder().expect("compute encoder");

    for (epsilon, gain, output, error) in [
        (
            0.0,
            binding(&gain, 0),
            binding(&output, 0),
            "RMSNorm epsilon must be positive and normal",
        ),
        (
            f32::MIN_POSITIVE.next_down(),
            binding(&gain, 0),
            binding(&output, 0),
            "RMSNorm epsilon must be positive and normal",
        ),
        (
            1.0,
            binding(&gain, 1),
            binding(&output, 0),
            "RMSNorm buffer is too short",
        ),
        (
            1.0,
            binding(&gain, 0),
            BufferBinding {
                buffer: &output,
                offset: 1,
            },
            "RMSNorm buffer offset must be FP32 aligned",
        ),
        (
            1.0,
            binding(&gain, 0),
            binding(&input, 0),
            "RMSNorm output overlaps a read span",
        ),
        (
            1.0,
            binding(&gain, 0),
            binding(&gain, 0),
            "RMSNorm output overlaps a read span",
        ),
    ] {
        // SAFETY: all objects are live on the encoder's device. The checked
        // invalid binding or epsilon must return without encoding a dispatch.
        assert_eq!(
            unsafe { pipeline.encode(&encoder, shape, epsilon, binding(&input, 0), gain, output) },
            Err(error)
        );
    }
    encoder.endEncoding();
}

fn evaluate(
    device: &Device,
    queue: &Queue,
    pipeline: &RmsNorm,
    label: &str,
    fixture: &Fixture,
) -> Vec<f32> {
    let shape = fixture.shape;
    let mut initial = vec![GUARD; OUTPUT_PREFIX + shape.rows * shape.output_stride + 1];
    for row in initial[OUTPUT_PREFIX..]
        .chunks_mut(shape.output_stride)
        .take(shape.rows)
    {
        row[..shape.width].fill(PADDING);
    }
    let input = upload(device, &fixture.input);
    let gain = upload(device, &fixture.gain);
    let output = upload(device, &initial);
    let command = queue.commandBuffer().expect("command buffer");
    let encoder = command.computeCommandEncoder().expect("compute encoder");
    // SAFETY: all three buffers have distinct shared backing and stay alive
    // through completion. No host access happens while the command is in flight.
    unsafe {
        pipeline.encode(
            &encoder,
            shape,
            fixture.epsilon,
            binding(&input, INPUT_PREFIX),
            binding(&gain, GAIN_PREFIX),
            binding(&output, OUTPUT_PREFIX),
        )
    }
    .expect("encode RMSNorm");
    encoder.endEncoding();
    command.commit();
    command.waitUntilCompleted();
    assert_eq!(
        command.status(),
        MTLCommandBufferStatus::Completed,
        "{label}: {:?}",
        command.error()
    );

    // SAFETY: the initialized shared buffer is idle after successful completion.
    let storage = unsafe {
        std::slice::from_raw_parts(output.contents().cast::<f32>().as_ptr(), initial.len())
    };
    let (prefix, rest) = storage.split_at(OUTPUT_PREFIX);
    let (body, suffix) = rest.split_at(shape.rows * shape.output_stride);
    assert!(
        prefix.iter().chain(suffix).all(|&value| value == GUARD),
        "{label}: output guard"
    );
    let mut actual = Vec::with_capacity(shape.rows * shape.width);
    for (row_index, row) in body.chunks_exact(shape.output_stride).enumerate() {
        let (values, padding) = row.split_at(shape.width);
        assert!(
            padding.iter().all(|&value| value == GUARD),
            "{label}: padding at row {row_index}"
        );
        actual.extend_from_slice(values);
    }
    let reference = fixture.reference();
    assert!(
        reference
            .iter()
            .all(|value| value.is_finite() && value.abs() <= f64::from(f32::MAX))
    );
    let report =
        compare(&actual, &reference, None).unwrap_or_else(|error| panic!("{label}: {error:?}"));
    assert_eq!(report.verdict, Verdict::Unchecked);
    println!(
        "{label},rows={},width={},count={},max_abs={},rms={},verdict={:?}",
        shape.rows, shape.width, report.count, report.max_abs, report.rms, report.verdict
    );
    actual
}

fn padded(rows: usize, width: usize) -> RmsShape {
    RmsShape {
        rows,
        width,
        input_stride: width + 3,
        output_stride: width + 5,
    }
}

fn standard(rows: usize, width: usize, gain_phase: usize) -> Fixture {
    Fixture::new(
        padded(rows, width),
        1.0e-6,
        |row, col| {
            let value = ((row * 7 + col * 13) % 43) as i32 - 21;
            value as f32 * (row % 4 + 1) as f32 / 32.0
        },
        |col| ((col * 3 + gain_phase) % 19) as f32 / 8.0 - 0.5,
    )
}

#[test]
#[ignore = "requires an exclusive physical Apple Silicon Metal slot"]
fn rms_norm_synthetic_screen() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("Metal device");
        let queue = device.newCommandQueue().expect("command queue");
        let pipeline = RmsNorm::new(&device).expect("compile RMSNorm");
        eprintln!(
            "{}: RMSNorm execution width {}",
            device.name(),
            pipeline.thread_execution_width()
        );
        check_rejections(&device, &queue, &pipeline);
        assert_eq!(
            evaluate(&device, &queue, &pipeline, "exact", &exact_fixture()),
            [1.0, -1.5]
        );

        let zeros = Fixture::new(padded(2, 3), 1.0e-6, |_, _| 0.0, |col| col as f32 - 1.0);
        assert_eq!(
            evaluate(&device, &queue, &pipeline, "zeros", &zeros),
            [0.0; 6]
        );

        for (label, rows, width, phase) in [
            ("one_channel", 2, 1, 1),
            ("tail31", 2, 31, 1),
            ("width32", 3, 32, 1),
            ("tail33", 2, 33, 1),
            ("hidden_t1", 1, 2048, 1),
            ("q_t1", 16, 128, 2),
            ("k_t1", 8, 128, 3),
            ("hidden_t3", 3, 2048, 1),
            ("q_t3", 48, 128, 2),
            ("k_t3", 24, 128, 3),
        ] {
            evaluate(
                &device,
                &queue,
                &pipeline,
                label,
                &standard(rows, width, phase),
            );
        }

        let extremes = Fixture::new(
            padded(2, 2),
            f32::MIN_POSITIVE,
            |row, col| {
                [
                    [f32::MAX, 2.0_f32.powi(-100)],
                    [2.0_f32.powi(-110), -2.0_f32.powi(-112)],
                ][row][col]
            },
            |col| [0.5, 2.0_f32.powi(120)][col],
        );
        let actual = evaluate(&device, &queue, &pipeline, "extreme", &extremes);
        assert!(
            actual[1].is_normal() && actual[1] > 0.0,
            "large gain must preserve the small channel"
        );
    });
}
