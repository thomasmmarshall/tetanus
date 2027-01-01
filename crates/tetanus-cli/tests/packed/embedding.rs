use objc2_metal::*;
use tetanus_cli::metal_decode::{
    BufferBinding, DecodeError, PackedEmbeddings, PackedFormat, PackedShape,
};

use super::{
    Device, SENTINEL,
    archive::{Archive, read_verified},
    upload,
};

const ARCHIVE_SHA256: &str = "81cbc71ae9fdcd785bafd1fde1b7231e098cb8fd2a2fd83baea3df91ace72be3";
const VOCAB: u32 = 43;
const TOKEN_SETS: [&[u32]; 3] = [&[0], &[0, 42, 42], &[41]];

struct Fixture<'a> {
    shape: PackedShape,
    packed: &'a [u8],
    columns: usize,
    reference: [Vec<f32>; 3],
}

fn check(
    fixture: &Fixture<'_>,
    device: &Device,
    queue: &objc2::runtime::ProtocolObject<dyn MTLCommandQueue>,
    embeddings: &PackedEmbeddings,
) -> usize {
    let mut packed_bytes = vec![0xa5];
    packed_bytes.extend_from_slice(fixture.packed);
    let packed = upload(device, &packed_bytes);
    let weights = BufferBinding {
        buffer: &packed,
        offset: 1,
    };
    let mut compared = 0;
    for rows in TOKEN_SETS {
        let count = fixture.columns * rows.len();
        let workspace = upload(device, &vec![SENTINEL; count + 2]);
        let rejected = upload(device, &vec![SENTINEL; 2 * fixture.columns]);
        let output = BufferBinding {
            buffer: &workspace,
            offset: 4,
        };
        let rejected_output = BufferBinding {
            buffer: &rejected,
            offset: 0,
        };
        let command = queue.commandBuffer().unwrap();
        let encoder = command.computeCommandEncoder().unwrap();
        // SAFETY: complete owned resources stay live until GPU completion.
        // The negative probes must fail before encoding any writes.
        unsafe {
            assert_eq!(
                embeddings.encode_rows(
                    &encoder,
                    fixture.shape,
                    weights,
                    &[0, VOCAB],
                    rejected_output
                ),
                Err(DecodeError::RowOutOfBounds(VOCAB))
            );
            let alias = BufferBinding {
                buffer: &packed,
                offset: 4,
            };
            assert_eq!(
                embeddings.encode_rows(&encoder, fixture.shape, weights, &[0], alias),
                Err(DecodeError::OverlappingBindings(0, 1))
            );
            embeddings
                .encode_rows(&encoder, fixture.shape, weights, rows, output)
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

        // SAFETY: shared buffers were initialized and are no longer in flight.
        let (workspace, rejected) = unsafe {
            (
                std::slice::from_raw_parts(workspace.contents().cast::<f32>().as_ptr(), count + 2),
                std::slice::from_raw_parts(
                    rejected.contents().cast::<f32>().as_ptr(),
                    2 * fixture.columns,
                ),
            )
        };
        assert_eq!(workspace[0], SENTINEL);
        assert_eq!(workspace[count + 1], SENTINEL);
        assert!(rejected.iter().all(|&value| value == SENTINEL));
        for (token, row) in rows
            .iter()
            .zip(workspace[1..count + 1].chunks_exact(fixture.columns))
        {
            let index = match token {
                0 => 0,
                41 => 1,
                42 => 2,
                _ => unreachable!(),
            };
            for (column, (&actual, &expected)) in
                row.iter().zip(&fixture.reference[index]).enumerate()
            {
                assert!(
                    actual.is_finite() && actual.to_bits() == expected.to_bits(),
                    "rows {rows:?}, token {token}, column {column}: {actual} versus GGML {expected}"
                );
            }
            compared += row.len();
        }
    }
    compared
}

#[test]
#[ignore = "requires an exclusive physical Metal slot and the synthetic GGML embedding archive"]
fn decode_embedding_rows_exactly() {
    let bytes = read_verified("TETANUS_E05_EMBEDDING_FIXTURE", 256 * 1024, ARCHIVE_SHA256);
    let mut archive = Archive(&bytes);
    assert_eq!(archive.take(8), b"E05EMBV1");

    objc2::rc::autoreleasepool(|_| {
        let device = MTLCreateSystemDefaultDevice().expect("physical Metal device required");
        eprintln!("Metal device: {}", device.name());
        let queue = device.newCommandQueue().unwrap();
        let embeddings = PackedEmbeddings::new(&device).expect("compile packed embedding shaders");
        let mut compared = 0;
        for (kind, format) in [(12, PackedFormat::Q4K), (14, PackedFormat::Q6K)] {
            for (columns, gap) in [(512, 1), (2048, 0)] {
                let stride = columns / 256 * format.block_bytes() + gap;
                assert_eq!(
                    std::array::from_fn(|_| archive.u32()),
                    [kind, VOCAB, columns as u32, stride as u32]
                );
                let shape = PackedShape::new(format, VOCAB as usize, columns, stride).unwrap();
                let packed = archive.take(shape.weight_span());
                let reference = std::array::from_fn(|_| archive.floats(columns));
                compared += check(
                    &Fixture {
                        shape,
                        packed,
                        columns,
                        reference,
                    },
                    &device,
                    &queue,
                    &embeddings,
                );
            }
        }
        assert_eq!(compared, 25_600);
        assert!(archive.0.is_empty(), "trailing E05 fixture data");
        eprintln!("exact GGML embedding values: {compared}");
    });
}
