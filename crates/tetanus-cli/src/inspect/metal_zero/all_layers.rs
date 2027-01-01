//! Ordered all-layer passes with a fresh arena per invocation.
use super::*;
use super::{
    cache as block_cache, chunks as sequence,
    layers::{Weight, Weights},
};
use block::block_bindings::Binding;
use layer_layout::{LAYERS, LayerLayout, VOCAB};
use layer_output::OutputPipelines;

#[path = "../../../tests/support/layer_audit.rs"]
mod layer_audit;
#[path = "../../../tests/support/layer_integrity.rs"]
mod layer_integrity;
#[path = "../../../tests/support/layer_layout.rs"]
mod layer_layout;
#[path = "../../../tests/support/layer_output.rs"]
mod layer_output;
#[path = "../../../tests/support/layer_output_layout.rs"]
mod layer_output_layout;
#[path = "../../../tests/support/layer_provenance.rs"]
mod layer_provenance;
#[path = "../../../tests/support/layer_readback.rs"]
mod layer_readback;
#[path = "../../../tests/support/layer_schema.rs"]
mod layer_schema;
#[path = "../../../tests/support/output_bindings.rs"]
mod output_bindings;

#[path = "../../../tests/support/rollout_embedding.rs"]
mod rollout_embedding;
#[path = "../../../tests/support/rollout_feedback.rs"]
mod rollout_feedback;
#[path = "../../../tests/support/rollout_logits.rs"]
mod rollout_logits;

const RETAINED: [&str; 6] = ["q_norm", "k_norm", "q_rope", "k_rope", "v", "attention"];
const GUARD: u8 = 0xa5;
const POISON: u8 = 0xff;
const EMBEDDING_ROWS: [u32; 2] = [0, 42];
const EMBEDDING_IDS: [u32; 3] = [0, 1, 1];

fn initial_arena(layout: &LayerLayout) -> Vec<u8> {
    let mut data = vec![POISON; layout.bytes()];
    for range in layout.guards() {
        data[range.clone()].fill(GUARD);
    }
    data
}
type Rows = Vec<(&'static str, Vec<f32>)>;
type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;

fn activation<'a>(name: &'static str, arena: &'a Buffer, span: Range<usize>) -> NamedBinding<'a> {
    NamedBinding {
        name,
        buffer: arena,
        offset: span.start,
        extent: span.len(),
        packed: None,
    }
}

fn coefficient<'a>(w: &Weight<'_>, buffer: &'a Buffer) -> NamedBinding<'a> {
    NamedBinding {
        name: w.name,
        buffer,
        offset: 0,
        extent: w.bytes.len(),
        packed: w.packed,
    }
}

fn span(layout: &LayerLayout, index: usize, name: &str) -> io::Result<Range<usize>> {
    layout
        .span(index, name)
        .ok_or_else(|| invalid(format!("layer {index} missing {name}")))
}

fn readback(layout: &LayerLayout, data: &[u8]) -> io::Result<Rows> {
    if data.len() != layout.bytes() {
        return Err(invalid("wrong completed arena length"));
    }
    let check = |range: Range<usize>, expected: u8| {
        if data[range.clone()].iter().any(|&x| x != expected) {
            return Err(invalid(format!("overwritten inactive bytes at {range:?}")));
        }
        Ok(())
    };
    for range in layout.guards() {
        check(range.clone(), GUARD)?;
    }
    for i in 0..LAYERS {
        for name in ["k_cache_f16", "v_cache_f16"] {
            let cache = span(layout, i, name)?;
            let active_end = cache.start + KV * 2;
            if data[cache.start..active_end]
                .as_chunks::<2>()
                .0
                .iter()
                .any(|&half| u16::from_le_bytes(half) & 0x7c00 == 0x7c00)
            {
                return Err(invalid(format!(
                    "unwritten or nonfinite {name} at layer {i}"
                )));
            }
            check(active_end..cache.end, POISON)?;
        }
    }
    for name in RETAINED {
        let full = layout
            .full_span(0, name)
            .ok_or_else(|| invalid(format!("missing retained {name}")))?;
        let active = span(layout, 0, name)?;
        if full.start != active.start || full.len() != 3 * active.len() {
            return Err(invalid(format!("wrong retained extent for {name}")));
        }
        check(active.end..full.end, POISON)?;
        if data[active]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|&x| !f32::from_le_bytes(x).is_finite())
        {
            return Err(invalid(format!("unwritten or nonfinite block zero {name}")));
        }
    }
    let mut rows = Vec::new();
    for (name, range, width) in [
        ("000.residual", span(layout, 0, "residual")?, H),
        ("013.residual", span(layout, 13, "residual")?, H),
        ("027.residual", span(layout, 27, "residual")?, H),
        ("final_norm", layout.final_norm(), H),
        ("logits", layout.logits(), VOCAB),
    ] {
        if range.len() != width * 4 {
            return Err(invalid(format!("wrong active width for {name}")));
        }
        check(range.end..range.end + 2 * range.len(), POISON)?;
        let bytes = &data[range];
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if values.iter().any(|x| !x.is_finite()) {
            return Err(invalid(format!("nonfinite {name}")));
        }
        rows.push((name, values));
    }
    Ok(rows)
}

struct Embedding<'a> {
    rows: &'a [&'a [u8]],
    shape: PackedShape,
    ids: &'a [u32],
}

/// Borrow only the registered embedding rows in remapped ID order.
fn embedding_rows(table: PackedView<'_>) -> io::Result<([&[u8]; 2], PackedShape)> {
    if table.encoding() != PackedType::Q4K {
        return Err(invalid("expected Q4_K embedding"));
    }
    let [first, repeated] = EMBEDDING_ROWS.map(|id| {
        table
            .row(id)
            .ok_or_else(|| invalid(format!("missing embedding row {id}")))
    });
    let rows = [first?, repeated?];
    let shape = PackedShape::new(
        PackedFormat::Q4K,
        rows.len(),
        table.k() as usize,
        rows[0].len(),
    )
    .map_err(invalid)?;
    Ok((rows, shape))
}

/// Write directly to the compact shared table without host concatenation.
fn upload_embedding(
    device: &ProtocolObject<dyn MTLDevice>,
    embedding: &Embedding<'_>,
) -> io::Result<Buffer> {
    let bytes = embedding.shape.weight_span();
    let stride = embedding
        .rows
        .first()
        .ok_or_else(|| invalid("missing embedding rows"))?
        .len();
    if stride.checked_mul(embedding.rows.len()) != Some(bytes)
        || embedding.rows.iter().any(|row| row.len() != stride)
    {
        return Err(invalid(
            "embedding row payload disagrees with compact shape",
        ));
    }
    let buffer = device
        .newBufferWithLength_options(
            bytes,
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked,
        )
        .ok_or_else(|| io::Error::other("Metal embedding allocation failed"))?;
    for (index, row) in embedding.rows.iter().enumerate() {
        // SAFETY: these copies initialize disjoint, in-bounds rows of a fresh
        // shared allocation. The buffer has not been submitted to Metal.
        unsafe {
            std::ptr::copy_nonoverlapping(
                row.as_ptr(),
                buffer.contents().as_ptr().cast::<u8>().add(index * stride),
                stride,
            );
        }
    }
    Ok(buffer)
}

/// One device for the entire observed worker, including the final sample.
/// Allocation samples describe Metal resources, not residency or a peak.
pub(in crate::inspect) struct MetalObservation {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
}

impl MetalObservation {
    pub(in crate::inspect) fn new() -> io::Result<Self> {
        let device =
            MTLCreateSystemDefaultDevice().ok_or_else(|| io::Error::other("no Metal device"))?;
        Ok(Self { device })
    }

    pub(in crate::inspect) fn registry_id(&self) -> u64 {
        self.device.registryID()
    }

    /// A zero allocation sample is valid.
    pub(in crate::inspect) fn allocated_bytes(&self) -> u64 {
        self.device.currentAllocatedSize() as u64
    }
}

type Sample<'a> = &'a mut dyn FnMut(&'static str, Option<usize>) -> io::Result<()>;

fn execute<'a>(
    observer: &MetalObservation,
    sample: Sample<'_>,
    weights: &Weights<'_>,
    embedding: Embedding<'_>,
    plans: &[(SequencePlan, LayerLayout)],
    mut on_complete: impl FnMut(&LayerLayout, SequencePlan, &[u8]) -> io::Result<Option<&'a [u8]>>,
) -> io::Result<Buffer> {
    let (_, first) = plans
        .first()
        .ok_or_else(|| invalid("empty layer schedule"))?;
    if plans.iter().any(|(plan, layout)| {
        layout.bytes() != first.bytes() || plan.positions().end > embedding.ids.len()
    }) {
        return Err(invalid(
            "chunk layout disagrees with shared arena or embedding IDs",
        ));
    }
    let device = &*observer.device;
    let embeddings = PackedEmbeddings::new(device).map_err(io::Error::other)?;
    let blocks = SequencePipelines::new_with_key_tap(device).map_err(io::Error::other)?;
    let output = OutputPipelines::new(device).map_err(io::Error::other)?;
    // The temporary host initialization is released before immutable uploads.
    let arena = upload(device, &initial_arena(first))?;
    let embedding_buffer = upload_embedding(device, &embedding)?;
    let buffers = weights
        .layers
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|w| upload(device, w.bytes))
                .collect::<io::Result<Vec<_>>>()
        })
        .collect::<io::Result<Vec<_>>>()?;
    let gain = upload(device, weights.final_gain.bytes)?;
    let projection = upload(device, weights.output_weight.bytes)?;
    let queue = device
        .newCommandQueue()
        .ok_or_else(|| io::Error::other("no Metal queue"))?;
    sample("uploaded", None)?;
    let submit = |layout: &LayerLayout, plan: SequencePlan| {
        let input = span(layout, 0, "input")?;
        let outputs = [
            activation("residual", &arena, span(layout, LAYERS - 1, "residual")?),
            coefficient(&weights.final_gain, &gain),
            activation("final_norm", &arena, layout.final_norm()),
            coefficient(&weights.output_weight, &projection),
            activation("logits", &arena, layout.logits()),
        ];
        let describe = |b: &NamedBinding<'_>| Binding {
            name: b.name,
            buffer: std::ptr::from_ref(b.buffer).addr(),
            offset: b.offset,
            extent: b.extent,
            capacity: b.buffer.length(),
            packed: b.packed,
        };
        let portable = outputs.each_ref().map(describe);
        layer_output_layout::validate_layout_bindings(
            layout,
            plan,
            std::ptr::from_ref(&*arena).addr(),
            &portable,
        )
        .map_err(invalid)?;
        let sizes = layer_schema::spans(plan, true);
        let mut groups = Vec::with_capacity(LAYERS);
        for (index, (group, storage)) in weights.layers.iter().zip(&buffers).enumerate() {
            let mut bindings: Vec<_> = group
                .iter()
                .zip(storage)
                .map(|(w, b)| coefficient(w, b))
                .collect();
            for (&name, &size) in &sizes {
                let range = span(layout, index, name)?;
                if range.len() != size {
                    return Err(invalid(format!("layer {index} wrong extent for {name}")));
                }
                bindings.push(activation(name, &arena, range));
            }
            let spans = bindings.iter().map(describe).collect::<Vec<_>>();
            layer_provenance::validate_layer_bindings(
                layout,
                plan,
                index,
                std::ptr::from_ref(&*arena).addr(),
                &spans,
            )
            .map_err(invalid)?;
            groups.push(bindings);
        }
        let command = queue
            .commandBuffer()
            .ok_or_else(|| io::Error::other("no command buffer"))?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or_else(|| io::Error::other("no compute encoder"))?;
        // SAFETY: all uploads have separate tracked storage. The audited arena
        // aliases only ordered producer/consumer spans and retired scratch. A single
        // serial encoder writes the embedding, then the 28 residuals in order and
        // finally the projection. No CPU access or release until successful completion.
        let encoded = unsafe {
            embeddings
                .encode_rows(
                    &encoder,
                    embedding.shape,
                    BufferBinding {
                        buffer: &embedding_buffer,
                        offset: 0,
                    },
                    &embedding.ids[plan.positions()],
                    BufferBinding {
                        buffer: &arena,
                        offset: input.start,
                    },
                )
                .map_err(|e| e.to_string())
                .and_then(|()| {
                    groups
                        .iter()
                        .try_for_each(|group| blocks.encode_named(&encoder, plan, group))
                })
                .and_then(|()| output.encode_named(&encoder, plan, &outputs))
        };
        encoder.endEncoding();
        encoded.map_err(io::Error::other)?;
        command.commit();
        command.waitUntilCompleted();
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err(io::Error::other(format!(
                "all-layer command failed: {:?}",
                command.error()
            )));
        }

        // Keep these owners until after sampling and validation. This field
        // order preserves their original reverse declaration drop order.
        Ok((encoder, command, groups, sizes))
    };
    execute_chunks(plans, sample, submit, |layout, plan| {
        // SAFETY: this chunk completed successfully. No subsequent command
        // starts until the callback returns and the shared view is dropped.
        let data = unsafe {
            std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u8>(), arena.length())
        };
        if let Some(row) = on_complete(layout, plan, data)? {
            let payload = embedding.shape.weight_span();
            if payload > embedding_buffer.length() {
                return Err(invalid("short embedding buffer"));
            }
            // SAFETY: the previous command completed, the next has not been
            // created, and this private shared buffer is disjoint from the
            // borrowed checkpoint row and the arena. Only its initialized
            // payload is borrowed, exclusively until this replacement ends.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    embedding_buffer.contents().as_ptr().cast::<u8>(),
                    payload,
                )
            };
            replace_slot(slot, row, plan.positions().end, embedding.ids.len())?;
        }
        Ok(())
    })?;
    Ok(arena)
}

fn replace_slot(slot: &mut [u8], row: &[u8], end: usize, steps: usize) -> io::Result<()> {
    if row.len() != slot.len() || end >= steps {
        return Err(invalid("invalid embedding replacement"));
    }
    slot.copy_from_slice(row);
    Ok(())
}

fn execute_chunks<T>(
    plans: &[(SequencePlan, LayerLayout)],
    sample: Sample<'_>,
    mut submit: impl FnMut(&LayerLayout, SequencePlan) -> io::Result<T>,
    mut validate: impl FnMut(&LayerLayout, SequencePlan) -> io::Result<()>,
) -> io::Result<()> {
    for (plan, layout) in plans {
        let completed = submit(layout, *plan)?;
        sample("completed", Some(plan.positions().end))?;
        validate(layout, *plan)?;
        drop(completed);
    }
    Ok(())
}

/// Caller verifies the manifest against these same bytes and parses the header.
#[allow(dead_code)] // The release-gated test is wired separately.
pub(in crate::inspect) fn run(file: &[u8], header: &Header) -> io::Result<Rows> {
    let weights = Weights::new(file, header)?;
    let plan = SequencePlan::new(1, 0, 3).map_err(invalid)?;
    let layout = LayerLayout::new(plan, true).map_err(invalid)?;
    let embedding = Embedding {
        rows: &[weights.embedding.bytes],
        shape: weights
            .embedding
            .packed
            .ok_or_else(|| invalid("missing embedding shape"))?,
        ids: &[0],
    };
    let mut rows = Vec::new();
    execute(
        &MetalObservation::new()?,
        &mut |_, _| Ok(()),
        &weights,
        embedding,
        &[(plan, layout)],
        |layout, _, data| {
            rows = readback(layout, data)?;
            Ok(None)
        },
    )?;
    Ok(rows)
}

/// Run the pinned three-position schedule with one fresh arena per invocation.
/// Caller verifies the manifest against these same bytes and parses the header.
#[allow(dead_code)] // Worker and supervisor are wired separately.
pub(in crate::inspect) fn run_sequence(
    file: &[u8],
    header: &Header,
    chunks: &[usize],
) -> io::Result<Rows> {
    run_sequence_observed(file, header, chunks, &MetalObservation::new()?, |_, _| {
        Ok(())
    })
}

/// Observation only. Retain ordinary command references and the original
/// schedule-local pipelines, uploads and arena. No explicit pool drain.
pub(in crate::inspect) fn run_sequence_observed(
    file: &[u8],
    header: &Header,
    chunks: &[usize],
    observer: &MetalObservation,
    sample: impl FnMut(&'static str, Option<usize>) -> io::Result<()>,
) -> io::Result<Rows> {
    let weights = Weights::new(file, header)?;
    let descriptor = Descriptor::from_header(header)?;
    let table = PackedView::from_tensor(file, &header.tensors[descriptor.embedding])?;
    let (rows, shape) = embedding_rows(table)?;
    let embedding = Embedding {
        rows: &rows,
        shape,
        ids: &EMBEDDING_IDS,
    };

    checked_sequence(&weights, embedding, chunks, observer, sample, |_, _, _| {
        Ok(None)
    })
}

/// The caller verifies the checkpoint and supplies selection policy. Only the
/// first two selections become inputs. There is no fourth command.
#[allow(dead_code)] // The supervised worker is wired separately.
pub(in crate::inspect) fn run_rollout_observed(
    file: &[u8],
    header: &Header,
    observer: &MetalObservation,
    sample: impl FnMut(&'static str, Option<usize>) -> io::Result<()>,
    mut select: impl FnMut(usize, &[f32]) -> io::Result<u32>,
) -> io::Result<Rows> {
    let weights = Weights::new(file, header)?;
    let descriptor = Descriptor::from_header(header)?;
    let table = PackedView::from_tensor(file, &header.tensors[descriptor.embedding])?;
    let mut feedback = rollout_feedback::Feedback::new();
    let seed = rollout_embedding::token_row(table, feedback.input(0)?)?;
    let embedding = Embedding {
        rows: &[seed],
        shape: weights
            .embedding
            .packed
            .ok_or_else(|| invalid("missing embedding shape"))?,
        // Each command decodes slot zero. The slot's contents change only
        // after guard checks on the preceding single-token command.
        ids: &[0; 3],
    };
    let rows = checked_sequence(
        &weights,
        embedding,
        &[1, 1, 1],
        observer,
        sample,
        |layout, plan, data| {
            let position = plan.positions().start;
            let logits =
                rollout_logits::logits(data, layout.logits(), layout.full_logits(), position)?;
            advance(&mut feedback, position, logits, &mut select, |id| {
                rollout_embedding::token_row(table, id)
            })
        },
    )?;
    feedback.finish()?;
    Ok(rows)
}

fn advance<'a>(
    feedback: &mut rollout_feedback::Feedback,
    position: usize,
    logits: &[f32],
    select: &mut impl FnMut(usize, &[f32]) -> io::Result<u32>,
    gather: impl FnOnce(u32) -> io::Result<&'a [u8]>,
) -> io::Result<Option<&'a [u8]>> {
    feedback.input(position)?;
    feedback.selected(position, select(position, logits)?)?;
    if position == 2 {
        return Ok(None);
    }
    gather(feedback.input(position + 1)?).map(Some)
}

fn checked_sequence<'a>(
    weights: &Weights<'_>,
    embedding: Embedding<'_>,
    chunks: &[usize],
    observer: &MetalObservation,
    mut sample: impl FnMut(&'static str, Option<usize>) -> io::Result<()>,
    mut after_checks: impl FnMut(&LayerLayout, SequencePlan, &[u8]) -> io::Result<Option<&'a [u8]>>,
) -> io::Result<Rows> {
    layer_readback::validate_partition(chunks).map_err(invalid)?;
    let mut start = 0;
    let mut plans = Vec::with_capacity(chunks.len());
    for &tokens in chunks {
        let plan = SequencePlan::new(tokens, start, 3).map_err(invalid)?;
        plans.push((plan, LayerLayout::new(plan, true).map_err(invalid)?));
        start += tokens;
    }
    let (_, final_layout) = plans
        .last()
        .ok_or_else(|| invalid("empty layer schedule"))?;
    let mut saved: Option<Vec<u8>> = None;
    let arena = with_release(&mut sample, |sample| {
        execute(
            observer,
            sample,
            weights,
            embedding,
            &plans,
            |layout, plan, data| {
                validate_then(layout, plan, data, &mut saved, || {
                    after_checks(layout, plan, data)
                })
            },
        )
    })?;
    // SAFETY: all chunks retired successfully. No GPU work remains and the
    // shared, initialized arena is still owned here.
    let data = unsafe {
        std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u8>(), arena.length())
    };
    layer_readback::read_rows(final_layout, data).map_err(invalid)
}

/// No caller decision or next embedding read until this position and
/// every previously committed position have passed their checks.
fn validate_then<T>(
    layout: &LayerLayout,
    plan: SequencePlan,
    data: &[u8],
    saved: &mut Option<Vec<u8>>,
    next: impl FnOnce() -> io::Result<T>,
) -> io::Result<T> {
    let positions = plan.positions();
    if let Some(prefix) = saved.take() {
        layer_integrity::verify_prefix(layout, positions.start, data, &prefix).map_err(invalid)?;
    }
    layer_integrity::check_chunk(layout, plan, data).map_err(invalid)?;
    if positions.end < 3 {
        *saved = Some(layer_integrity::snapshot(layout, positions.end, data).map_err(invalid)?);
    }
    next()
}

/// Only the arena escapes execution. Local immutable handles have dropped,
/// but Metal or autorelease queues may still retain resources.
fn with_release<T>(
    sample: Sample<'_>,
    dispatch: impl FnOnce(Sample<'_>) -> io::Result<T>,
) -> io::Result<T> {
    let arena = dispatch(sample)?;
    sample("released", None)?;
    Ok(arena)
}

#[test]
fn replacement_overwrites_only_one_complete_row_before_the_terminal_step() {
    let mut storage = [0xa5; 1154];
    for end in 1..=2 {
        let next = [end as u8; 1152];
        replace_slot(&mut storage[1..1153], &next, end, 3).unwrap();
        assert_eq!(&storage[1..1153], &next);
        assert_eq!([storage[0], storage[1153]], [0xa5; 2]);
    }
    let before = storage;
    assert!(replace_slot(&mut storage[1..1153], &[0; 1151], 1, 3).is_err());
    assert!(replace_slot(&mut storage[1..1153], &[0; 1152], 3, 3).is_err());
    assert_eq!(storage, before);
}

#[test]
fn corrupted_guard_or_retained_prefix_prevents_selection() {
    let plan = SequencePlan::new(1, 0, 3).unwrap();
    let layout = LayerLayout::new(plan, true).unwrap();
    let mut data = initial_arena(&layout);
    let guard = layout.guards()[0].start;
    data[guard] ^= 1;
    let never = || -> io::Result<()> { panic!("selection before integrity checks") };
    let err = validate_then(&layout, plan, &data, &mut None, never).unwrap_err();
    assert!(err.to_string().contains("arena guard"));
    data[guard] ^= 1;
    let mut saved = Some(layer_integrity::snapshot(&layout, 1, &data).unwrap());
    data[layout.logits().start] ^= 1;
    let plan = SequencePlan::new(1, 1, 3).unwrap();
    let second = LayerLayout::new(plan, true).unwrap();
    let err = validate_then(&second, plan, &data, &mut saved, never).unwrap_err();
    assert!(err.to_string().contains("logits"), "{err}");
}

#[test]
fn only_nonterminal_selections_gather_and_failures_stop() {
    let mut state = rollout_feedback::Feedback::new();
    let mut chosen = Vec::new();
    let mut select = |p: usize, row: &[f32]| {
        chosen.push(p);
        Ok(row[0] as u32)
    };
    let mut gathered = Vec::new();
    let source = [5u8, 6, 7];
    for (p, id) in [2usize, 1, 0].into_iter().enumerate() {
        let next = advance(&mut state, p, &[id as f32], &mut select, |id| {
            gathered.push(id);
            Ok(&source[id as usize..][..1])
        })
        .unwrap();
        assert_eq!(next, (p != 2).then_some(&source[id..][..1]));
    }
    state.finish().unwrap();
    assert_eq!(chosen, [0, 1, 2]);
    assert_eq!(gathered, [2, 1]);
    for result in [Err(io::Error::other("selection failed")), Ok(VOCAB as u32)] {
        let mut state = rollout_feedback::Feedback::new();
        let mut result = Some(result);
        assert!(
            advance(
                &mut state,
                0,
                &[0.],
                &mut |_, _| result.take().unwrap(),
                |_| panic!("unexpected gather")
            )
            .is_err()
        );
    }
    let mut state = rollout_feedback::Feedback::new();
    assert!(
        advance(&mut state, 0, &[0.], &mut |_, _| Ok(1), |_| Err(
            io::Error::other("gather failed")
        ))
        .is_err()
    );
    assert!(state.finish().is_err());
}

#[test]
fn release_observes_live_arena_only_and_propagates_errors() {
    use std::rc::Rc;
    let immutable = Rc::new(());
    let arena = Rc::new(());
    let mut events = Vec::new();
    let result = with_release(
        &mut |phase, end| {
            events.push((phase, end));
            assert_eq!(Rc::strong_count(&arena), 2);
            assert_eq!(
                Rc::strong_count(&immutable),
                if phase == "released" { 1 } else { 2 }
            );
            if phase == "released" {
                return Err(io::Error::other("probe failed"));
            }
            Ok(())
        },
        |sample| {
            let _upload = immutable.clone();
            let active = arena.clone();
            sample("uploaded", None)?;
            sample("completed", Some(3))?;
            Ok(active)
        },
    );
    assert_eq!(result.unwrap_err().to_string(), "probe failed");
    assert_eq!(
        events,
        [
            ("uploaded", None),
            ("completed", Some(3)),
            ("released", None)
        ]
    );
    assert_eq!(Rc::strong_count(&arena), 1);
    let failure: io::Result<()> = with_release(&mut |_, _| panic!("false release"), |_| {
        Err(io::Error::other("dispatch failed"))
    });
    assert!(failure.is_err());
}

#[test]
fn chunk_failures_stop_sampling_validation_and_later_submissions() {
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Event {
        Submit(usize),
        Sample(usize),
        Validate(usize),
        Retired(usize),
        Released,
    }
    use Event::*;

    struct Completed<'a>(&'a RefCell<Vec<Event>>, usize);
    impl Drop for Completed<'_> {
        fn drop(&mut self) {
            self.0.borrow_mut().push(Retired(self.1));
        }
    }

    let plans = [(1, 0), (2, 1)].map(|(tokens, start)| {
        let plan = SequencePlan::new(tokens, start, 3).unwrap();
        (plan, LayerLayout::new(plan, true).unwrap())
    });
    for (fail_at, expected) in [
        (Some(Submit(1)), &[Submit(1)][..]),
        (Some(Sample(1)), &[Submit(1), Sample(1), Retired(1)]),
        (
            Some(Validate(1)),
            &[Submit(1), Sample(1), Validate(1), Retired(1)],
        ),
        (
            None,
            &[
                Submit(1),
                Sample(1),
                Validate(1),
                Retired(1),
                Submit(3),
                Sample(3),
                Validate(3),
                Retired(3),
                Released,
            ],
        ),
    ] {
        let events = RefCell::new(Vec::new());
        let record = |event| {
            events.borrow_mut().push(event);
            if fail_at == Some(event) {
                return Err(io::Error::other(format!("injected {event:?}")));
            }
            Ok(())
        };
        let result = with_release(
            &mut |phase, end| match (phase, end) {
                ("completed", Some(end)) => record(Sample(end)),
                ("released", None) => record(Released),
                _ => panic!("unexpected phase {phase} at {end:?}"),
            },
            |sample| {
                execute_chunks(
                    &plans,
                    sample,
                    |_, plan| {
                        let end = plan.positions().end;
                        record(Submit(end))?;
                        Ok(Completed(&events, end))
                    },
                    |_, plan| record(Validate(plan.positions().end)),
                )
            },
        );
        if let Some(event) = fail_at {
            assert_eq!(
                result.unwrap_err().to_string(),
                format!("injected {event:?}")
            );
        } else {
            result.unwrap();
        }
        assert_eq!(events.into_inner(), expected);
    }
}

#[test]
fn compact_embeddings_borrow_only_registered_payloads() {
    let stride = 160;
    let mut file = vec![0xa5; 43 * stride];
    for (i, row) in file.chunks_exact_mut(stride).enumerate() {
        row[..144].fill(i as u8);
    }
    let table = PackedView::new(&file, 0, 43, 256, stride as u64, PackedType::Q4K).unwrap();
    let (rows, shape) = embedding_rows(table).unwrap();
    assert_eq!(shape.weight_span(), 288);
    assert_eq!(rows, [&file[..144], &file[42 * stride..42 * stride + 144]]);
    assert!(std::ptr::eq(rows[0], &file[..144]));
    assert!(std::ptr::eq(rows[1], &file[42 * stride..42 * stride + 144]));
    assert_eq!(
        EMBEDDING_IDS.map(|id| u32::from(rows[id as usize][0])),
        sequence::TOKENS
    );
    let missing = PackedView::new(&file, 0, 42, 256, stride as u64, PackedType::Q4K).unwrap();
    assert!(
        embedding_rows(missing)
            .unwrap_err()
            .to_string()
            .contains("42")
    );
}

#[test]
fn only_active_rows_are_copied_and_corrupt_tails_stop_readback() {
    let layout = LayerLayout::new(SequencePlan::new(1, 0, 3).unwrap(), true).unwrap();
    let mut data = initial_arena(&layout);
    for i in 0..LAYERS {
        for name in ["k_cache_f16", "v_cache_f16"] {
            let start = layout.span(i, name).unwrap().start;
            data[start..start + KV * 2].fill(0);
        }
    }
    for name in RETAINED {
        data[layout.span(0, name).unwrap()].fill(0);
    }
    let spans = [0, 13, 27].map(|i| layout.span(i, "residual").unwrap());
    for (i, r) in spans
        .into_iter()
        .chain([layout.final_norm(), layout.logits()])
        .enumerate()
    {
        assert!(readback(&layout, &data).is_err());
        for x in data[r].as_chunks_mut::<4>().0 {
            x.copy_from_slice(&(i as f32).to_le_bytes());
        }
    }
    let rows = readback(&layout, &data).unwrap();
    assert_eq!(rows.iter().map(|(_, x)| x.len() * 4).sum::<usize>(), 640512);
    for (i, name) in [
        "000.residual",
        "013.residual",
        "027.residual",
        "final_norm",
        "logits",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(rows[i].0, *name);
        assert!(rows[i].1.iter().all(|&x| x == i as f32));
    }
    for pos in [
        0,
        layout.bytes() - 1,
        layout.logits().end,
        layout.span(0, "k_rope").unwrap().end,
        layout.span(27, "v_cache_f16").unwrap().end - 1,
    ] {
        data[pos] ^= 1;
        assert!(readback(&layout, &data).is_err());
        data[pos] ^= 1;
    }
    let key = layout.span(0, "k_rope").unwrap().end - 4;
    data[key..key + 4].fill(POISON);
    assert!(
        readback(&layout, &data)
            .unwrap_err()
            .to_string()
            .contains("k_rope")
    );
    data[key..key + 4].fill(0);
    let start = layout.span(13, "k_cache_f16").unwrap().start;
    data[start..start + 2].fill(POISON);
    assert!(readback(&layout, &data).is_err());
    data[start..start + 2].fill(0);
    let end = layout.logits().end;
    data[end - 4..end].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(readback(&layout, &data).is_err());
}
