#![cfg(target_os = "macos")]

#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_validation.rs"]
pub mod block_validation;

use block::{
    BlockFixture,
    metal::{BlockPipelines, NamedBinding},
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;

type Buffer = ProtocolObject<dyn MTLBuffer>;
const PAD: usize = 256;

fn upload(device: &ProtocolObject<dyn MTLDevice>, image: &[u8]) -> Retained<Buffer> {
    let buffer = device
        .newBufferWithLength_options(image.len(), MTLResourceOptions::StorageModeShared)
        .unwrap();
    assert_eq!(buffer.length(), image.len());
    // SAFETY: the fresh shared allocation is disjoint and sized to image.
    unsafe {
        std::ptr::copy_nonoverlapping(
            image.as_ptr(),
            buffer.contents().cast::<u8>().as_ptr(),
            image.len(),
        )
    }
    buffer
}

fn submit(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    record: impl FnOnce(&ProtocolObject<dyn MTLComputeCommandEncoder>) -> Result<(), String>,
) {
    let command = queue.commandBuffer().unwrap();
    let encoder = command.computeCommandEncoder().unwrap();
    let result = record(&encoder);
    encoder.endEncoding();
    result.expect("discard failed recording");
    command.commit();
    command.waitUntilCompleted();
    assert_eq!(
        command.status(),
        MTLCommandBufferStatus::Completed,
        "{:?}",
        command.error()
    );
}

/// # Safety
/// The shared allocation must be fully initialized and idle for this borrow.
unsafe fn completed(buffer: &Buffer) -> &[u8] {
    // SAFETY: guaranteed by the caller. The slice cannot outlive the buffer.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u8>().as_ptr(), buffer.length()) }
}

#[test]
#[ignore = "requires exclusive physical Apple Silicon Metal slot"]
fn composed_position_zero() {
    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().unwrap();
        let queue = device.newCommandQueue().unwrap();
        let pipelines = BlockPipelines::new(&device).unwrap();
        let fixture = BlockFixture::new();
        let cpu = block_validation::synthetic_cpu_taps();
        let oracle = block_validation::oracle::expected();
        let arena = upload(&device, fixture.bytes());
        eprintln!("Metal device: {}", device.name());
        submit(&queue, |encoder| {
            // SAFETY: serial encoder, tracked fixture retained through submit.
            unsafe { pipelines.encode(encoder, &arena, &fixture) }
        });
        // SAFETY: submit verified completion; no further writes to arena.
        let reference = unsafe { completed(&arena) };
        let validate = |label: &str, data: &[u8]| {
            let reports = block_validation::validate_position_zero(&fixture, data, |name| {
                cpu.get(name).map(Vec::as_slice)
            })
            .unwrap();
            assert_eq!(reports.len(), block::POSITION_ZERO_TAPS.len());
            let post: Vec<_> = data[fixture.span("post_swiglu")]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            assert_eq!(post.len(), block::FF);
            let nonfinite = post.iter().filter(|x| !x.is_finite()).count();
            let l1: f64 = post.iter().map(|&x| f64::from(x).abs()).sum();
            let metrics =
                block_validation::taps::metal_error::compare(&post, &oracle["post_swiglu"], None)
                    .unwrap();
            eprintln!(
                "{label} post_swiglu count={} nonfinite={nonfinite} l1={l1} max_abs={} Unchecked",
                metrics.count, metrics.max_abs
            );
            for report in reports {
                eprintln!("{label} {report:?}");
            }
        };
        validate("arena", reference);

        let buffers: Vec<_> = fixture
            .bindings()
            .map(|(name, span, packed)| {
                let mut image = vec![0xa5; span.len() + 2 * PAD];
                image[PAD..PAD + span.len()].copy_from_slice(&fixture.bytes()[span.clone()]);
                (name, span, packed, upload(&device, &image))
            })
            .collect();
        let bindings: Vec<_> = buffers
            .iter()
            .map(|(name, span, packed, buffer)| NamedBinding {
                name,
                buffer,
                offset: PAD,
                extent: span.len(),
                packed: *packed,
            })
            .collect();
        submit(&queue, |encoder| {
            // SAFETY: each initialized tensor owns a distinct tracked buffer
            // retained through completion on this serial queue.
            unsafe { pipelines.encode_named(encoder, &bindings) }
        });
        let mut assembled = fixture.bytes().to_vec();
        for (name, span, _, buffer) in &buffers {
            // SAFETY: successful synchronous completion, no future writes.
            let bytes = unsafe { completed(buffer) };
            assert_eq!(bytes[..PAD], [0xa5; PAD], "{name} prefix");
            assert_eq!(bytes[PAD + span.len()..], [0xa5; PAD], "{name} suffix");
            assembled[span.clone()].copy_from_slice(&bytes[PAD..PAD + span.len()]);
        }
        validate("separate", &assembled);
        assert_eq!(
            reference.iter().zip(&assembled).position(|(a, b)| a != b),
            None,
            "first differing arena byte"
        );
        assert_eq!(bindings.len(), 30);
        eprintln!("{} tensor spans identical", bindings.len());
    });
}
