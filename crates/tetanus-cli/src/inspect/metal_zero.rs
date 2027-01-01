//! Block-zero Metal binding for the pinned Qwen3 correctness experiment.
//! The caller owns manifest verification and admission to the physical job.

use std::{collections::BTreeMap, io, ops::Range};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::*;
use tetanus_cli::metal_decode::{BufferBinding, PackedEmbeddings, PackedFormat, PackedShape};
use tetanus_gguf::{Header, PackedType, PackedView};

use super::qwen3::Descriptor;

#[path = "../../tests/support/block_cache.rs"]
mod cache;
#[allow(dead_code)] // The integration test also consumes the synthetic fixture in this module.
#[path = "../../tests/support/synthetic_block.rs"]
mod schedule;

use schedule as block;
#[allow(dead_code)] // Synthetic fixture and live adapter share the checked scheduler.
#[path = "../../tests/support/block_sequence.rs"]
mod chunks;
use chunks::{SequencePlan, metal::SequencePipelines};
mod streamed;
use schedule::metal::{BlockPipelines, NamedBinding};
use schedule::{D, EPSILON, FF, H, KV, POSITION_ZERO_TAPS, STEPS, Step::*};

fn invalid(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error.to_string())
}

fn packed(view: PackedView<'_>) -> io::Result<PackedShape> {
    let format = match view.encoding() {
        PackedType::Q4K => PackedFormat::Q4K,
        PackedType::Q6K => PackedFormat::Q6K,
        PackedType::F32 => return Err(invalid("expected Q4_K or Q6_K packed weights")),
    };
    PackedShape::new(
        format,
        view.n() as usize,
        view.k() as usize,
        usize::try_from(view.stride_bytes()).map_err(invalid)?,
    )
    .map_err(invalid)
}

fn upload(
    device: &ProtocolObject<dyn MTLDevice>,
    bytes: &[u8],
) -> io::Result<Retained<ProtocolObject<dyn MTLBuffer>>> {
    let buffer = device
        .newBufferWithLength_options(
            bytes.len(),
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked,
        )
        .ok_or_else(|| io::Error::other("Metal shared buffer allocation failed"))?;
    // SAFETY: the fresh shared buffer is at least bytes.len() bytes and this
    // is its only access before the initialized buffer is returned.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            buffer.contents().as_ptr().cast(),
            bytes.len(),
        );
    }
    Ok(buffer)
}

fn scratch_spans(tokens: usize) -> BTreeMap<&'static str, Range<usize>> {
    let mut spans = BTreeMap::new();
    let mut end = 0_usize;
    let mut add = |name, extent| {
        let offset = end.next_multiple_of(4);
        end = offset + tokens * extent;
        spans.insert(name, offset..end);
    };
    add("input", H * 4);
    for step in STEPS {
        match step {
            Norm(_, _, output, rows, width) => add(output, rows * width * 4),
            Project(_, _, output, rows, _) => add(output, rows * 4),
            Rope => {
                add("q_rope", H * 4);
                if tokens > 1 {
                    add("k_rope", KV * 4);
                }
                add("k_cache_f16", KV * 2);
                add("v_cache_f16", KV * 2);
            }
            Attention => add("attention", H * 4),
            Add(_, _, output) => add(output, H * 4),
            SwiGlu => add("post_swiglu", FF * 4),
        }
    }
    spans
}

const ROLE_NAMES: [&str; 11] = [
    "attn_gain",
    "wq",
    "wk",
    "wv",
    "q_gain",
    "k_gain",
    "wo",
    "ff_gain",
    "wg",
    "wu",
    "wd",
];

fn check_geometry(descriptor: &Descriptor, sequence: bool) -> io::Result<()> {
    if sequence
        && (descriptor.rope_base != 1_000_000.0 || descriptor.context < chunks::TOKENS.len() as u64)
    {
        return Err(invalid("incompatible sequence RoPE base or context"));
    }
    if descriptor.hidden != H as u64
        || descriptor.intermediate != FF as u64
        || descriptor.query_heads != (H / D) as u64
        || descriptor.kv_heads != (KV / D) as u64
        || descriptor.head_dim != D as u64
        || descriptor.vocabulary != 151_936
        || descriptor.layers.len() != 28
        || descriptor.rms_epsilon != EPSILON
    {
        return Err(invalid(
            "model geometry differs from the block-zero schedule",
        ));
    }
    Ok(())
}

fn collect_taps(
    data: &[u8],
    spans: &BTreeMap<&'static str, Range<usize>>,
) -> io::Result<Vec<(&'static str, Vec<f32>)>> {
    let lookup = |name: &str| spans.get(name).and_then(|span| data.get(span.clone()));
    cache::check_key_cache(lookup).map_err(|e| invalid(format!("position-zero K cache: {e:?}")))?;
    cache::check_value_cache(lookup)
        .map_err(|e| invalid(format!("position-zero V cache: {e:?}")))?;
    let mut views = cache::extract_position_zero(lookup)
        .map_err(|e| invalid(format!("position-zero readback: {e:?}")))?;
    POSITION_ZERO_TAPS
        .into_iter()
        .map(|(suffix, view, rows, cols)| {
            let row = views
                .remove(view)
                .filter(|values| values.len() == rows * cols)
                .ok_or_else(|| invalid(format!("position-zero tap shape: {view}")))?;
            Ok((suffix, row))
        })
        .collect()
}

/// Run just block zero for a fresh token ID 0, at absolute position 0.
/// The caller must pass the same manifest-verified bytes that produced header.
#[allow(dead_code)] // The released runner will wire this adapter separately.
pub(super) fn block_zero(
    file: &[u8],
    header: &Header,
) -> io::Result<Vec<(&'static str, Vec<f32>)>> {
    run(file, header, None)
}

/// Fresh cache, one serial submission, one of the four registered partitions.
#[allow(dead_code)] // Wired by the joined CPU/Metal experiment.
pub(super) fn sequence(
    file: &[u8],
    header: &Header,
    chunks: &[usize],
) -> io::Result<Vec<(&'static str, Vec<f32>)>> {
    run(file, header, Some(streamed::plans(chunks)?))
}

fn run(
    file: &[u8],
    header: &Header,
    plans: Option<Vec<SequencePlan>>,
) -> io::Result<Vec<(&'static str, Vec<f32>)>> {
    let descriptor = Descriptor::from_header(header)?;
    check_geometry(&descriptor, plans.is_some())?;
    let ids: &[u32] = if plans.is_some() {
        &chunks::TOKENS
    } else {
        &[0]
    };
    let tensor = |index| PackedView::from_tensor(file, &header.tensors[index]);
    let embedding = tensor(descriptor.embedding)?;
    // Gather only requested packed rows in token order, including repeats.
    let mut table = Vec::new();
    for &id in ids {
        table.extend_from_slice(
            embedding
                .row(id)
                .ok_or_else(|| invalid("missing embedding row"))?,
        );
    }
    let local_ids: Vec<_> = (0..ids.len() as u32).collect();
    let embedding_shape = packed(PackedView::new(
        &table,
        0,
        local_ids.len() as u32,
        embedding.k(),
        embedding.row_payload_bytes(),
        embedding.encoding(),
    )?)?;
    let weights = ROLE_NAMES
        .into_iter()
        .zip(descriptor.layers[0])
        .map(|(name, index)| {
            let view = tensor(index)?;
            let shape = if name.ends_with("_gain") {
                if view.encoding() != PackedType::F32
                    || view
                        .bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|&x| !f32::from_le_bytes(x).is_finite())
                {
                    return Err(invalid(format!("{name}: expected finite F32 gain")));
                }
                None
            } else {
                Some(packed(view)?)
            };
            Ok((name, view.bytes(), shape))
        })
        .collect::<io::Result<Vec<_>>>()?;

    let device =
        MTLCreateSystemDefaultDevice().ok_or_else(|| io::Error::other("no Metal device"))?;
    enum Dispatch {
        Single(BlockPipelines),
        Sequence(SequencePipelines, Vec<SequencePlan>),
    }
    let dispatch = match plans {
        None => Dispatch::Single(BlockPipelines::new(&device).map_err(io::Error::other)?),
        Some(plans) => Dispatch::Sequence(
            SequencePipelines::new_with_key_tap(&device).map_err(io::Error::other)?,
            plans,
        ),
    };
    let embeddings = PackedEmbeddings::new(&device).map_err(io::Error::other)?;
    let embedding_buffer = upload(&device, &table)?;
    let weights = weights
        .into_iter()
        .map(|(name, bytes, shape)| Ok((name, upload(&device, bytes)?, bytes.len(), shape)))
        .collect::<io::Result<Vec<_>>>()?;

    let spans = scratch_spans(ids.len());
    let scratch = vec![
        0xff;
        spans
            .values()
            .map(|span| span.end)
            .max()
            .unwrap_or_default()
    ];
    let arena = upload(&device, &scratch)?;
    let bindings = |plan: Option<SequencePlan>| -> Vec<_> {
        spans
            .iter()
            .map(|(&name, span)| {
                let span =
                    plan.map_or_else(|| span.clone(), |plan| streamed::binding(name, span, plan));
                NamedBinding {
                    name,
                    buffer: &arena,
                    offset: span.start,
                    extent: span.len(),
                    packed: None,
                }
            })
            .chain(
                weights
                    .iter()
                    .map(|(name, buffer, extent, packed)| NamedBinding {
                        name,
                        buffer,
                        offset: 0,
                        extent: *extent,
                        packed: *packed,
                    }),
            )
            .collect()
    };

    let queue = device
        .newCommandQueue()
        .ok_or_else(|| io::Error::other("no Metal queue"))?;
    let command = queue
        .commandBuffer()
        .ok_or_else(|| io::Error::other("no Metal command buffer"))?;
    let encoder = command
        .computeCommandEncoder()
        .ok_or_else(|| io::Error::other("no Metal encoder"))?;
    // SAFETY: All buffers are owned, initialized, tracked and disjoint except
    // the explicitly named non-overlapping spans in arena. This serial encoder
    // writes embeddings before the block reads them. Contiguous plans append
    // to each cache after all earlier chunks. All buffers are retained
    // and CPU access to the arena starts only after successful completion.
    let encoded = unsafe {
        embeddings
            .encode_rows(
                &encoder,
                embedding_shape,
                BufferBinding {
                    buffer: &embedding_buffer,
                    offset: 0,
                },
                &local_ids,
                BufferBinding {
                    buffer: &arena,
                    offset: spans["input"].start,
                },
            )
            .map_err(io::Error::other)
            .and_then(|()| match &dispatch {
                Dispatch::Single(pipelines) => pipelines
                    .encode_named(&encoder, &bindings(None))
                    .map_err(io::Error::other),
                Dispatch::Sequence(pipelines, plans) => plans.iter().try_for_each(|&plan| {
                    pipelines
                        .encode_named(&encoder, plan, &bindings(Some(plan)))
                        .map_err(io::Error::other)
                }),
            })
    };
    encoder.endEncoding();
    encoded?;
    command.commit();
    command.waitUntilCompleted();
    if command.status() != MTLCommandBufferStatus::Completed {
        return Err(io::Error::other(format!(
            "block-zero Metal command failed: {:?}",
            command.error()
        )));
    }
    // SAFETY: initialized shared bytes remain in scope; all GPU writes have
    // completed successfully. Read only the uploaded arena extent.
    let completed = unsafe {
        std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u8>(), scratch.len())
    };
    match dispatch {
        Dispatch::Single(_) => collect_taps(completed, &spans),
        Dispatch::Sequence(..) => streamed::collect(completed, &spans),
    }
}

#[test]
fn readback_keeps_independent_v_and_checks_cache_bits() {
    let spans = scratch_spans(1);
    let mut bytes = vec![0; spans.values().map(|span| span.end).max().unwrap()];
    let v = spans["v"].start;
    let cached = spans["v_cache_f16"].start;
    bytes[v..v + 4].copy_from_slice(&1.0001_f32.to_le_bytes());
    bytes[cached..cached + 2].copy_from_slice(&0x3c00_u16.to_le_bytes());

    let taps: BTreeMap<_, _> = collect_taps(&bytes, &spans).unwrap().into_iter().collect();
    assert_eq!(taps.len(), 9);
    assert_eq!(taps["v"][0], 1.0001);
    assert_eq!(taps["v_cache"][0], 1.0);

    let key = spans["k_cache_f16"].start;
    bytes[key] = 1;
    assert!(collect_taps(&bytes, &spans).is_err());
    bytes[key] = 0;
    bytes[cached] = 1;
    assert!(
        collect_taps(&bytes, &spans)
            .unwrap_err()
            .to_string()
            .contains("ValueRounding")
    );
}

#[test]
fn descriptor_roles_match_named_inputs_even_for_equal_shapes() {
    for ((role, _), binding) in super::execution::LAYER_WEIGHTS.into_iter().zip(ROLE_NAMES) {
        let expected = match role {
            "attn_norm" => "attn_gain",
            "attn_q" => "wq",
            "attn_k" => "wk",
            "attn_v" => "wv",
            "attn_q_norm" => "q_gain",
            "attn_k_norm" => "k_gain",
            "attn_output" => "wo",
            "ffn_norm" => "ff_gain",
            "ffn_gate" => "wg",
            "ffn_up" => "wu",
            "ffn_down" => "wd",
            _ => panic!("unexpected role {role}"),
        };
        assert_eq!(binding, expected, "{role}");
    }
}
