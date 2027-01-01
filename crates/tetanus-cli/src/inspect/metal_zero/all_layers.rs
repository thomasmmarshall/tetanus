//! One fresh position-zero pass, with no intermediate host synchronization.
use super::*;
use super::{
    chunks as sequence,
    layers::{Weight, Weights},
};
use block::block_bindings::Binding;
use layer_layout::{LAYERS, LayerLayout, VOCAB};
use layer_output::OutputPipelines;

#[path = "../../../tests/support/layer_audit.rs"]
mod layer_audit;
#[path = "../../../tests/support/layer_layout.rs"]
mod layer_layout;
#[path = "../../../tests/support/layer_output.rs"]
mod layer_output;
#[path = "../../../tests/support/layer_output_layout.rs"]
mod layer_output_layout;
#[path = "../../../tests/support/layer_provenance.rs"]
mod layer_provenance;
#[path = "../../../tests/support/layer_schema.rs"]
mod layer_schema;
#[path = "../../../tests/support/output_bindings.rs"]
mod output_bindings;

const RETAINED: [&str; 6] = ["q_norm", "k_norm", "q_rope", "k_rope", "v", "attention"];
const GUARD: u8 = 0xa5;
const POISON: u8 = 0xff;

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

/// Caller verifies the manifest against these same bytes and parses the header.
#[allow(dead_code)] // The release-gated test is wired separately.
pub(in crate::inspect) fn run(file: &[u8], header: &Header) -> io::Result<Rows> {
    let weights = Weights::new(file, header)?;
    let plan = SequencePlan::new(1, 0, 3).map_err(invalid)?;
    let layout = LayerLayout::new(plan, true).map_err(invalid)?;
    let device =
        MTLCreateSystemDefaultDevice().ok_or_else(|| io::Error::other("no Metal device"))?;
    let embeddings = PackedEmbeddings::new(&device).map_err(io::Error::other)?;
    let blocks = SequencePipelines::new_with_key_tap(&device).map_err(io::Error::other)?;
    let output = OutputPipelines::new(&device).map_err(io::Error::other)?;
    let arena = upload(&device, &initial_arena(&layout))?;
    let embedding = upload(&device, weights.embedding.bytes)?;
    let shape = weights
        .embedding
        .packed
        .ok_or_else(|| invalid("missing embedding shape"))?;
    let input = span(&layout, 0, "input")?;
    let buffers = weights
        .layers
        .iter()
        .map(|group| {
            group
                .iter()
                .map(|w| upload(&device, w.bytes))
                .collect::<io::Result<Vec<_>>>()
        })
        .collect::<io::Result<Vec<_>>>()?;
    let gain = upload(&device, weights.final_gain.bytes)?;
    let projection = upload(&device, weights.output_weight.bytes)?;
    let outputs = [
        activation("residual", &arena, span(&layout, LAYERS - 1, "residual")?),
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
        &layout,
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
            let range = span(&layout, index, name)?;
            if range.len() != size {
                return Err(invalid(format!("layer {index} wrong extent for {name}")));
            }
            bindings.push(activation(name, &arena, range));
        }
        let spans = bindings.iter().map(describe).collect::<Vec<_>>();
        layer_provenance::validate_layer_bindings(
            &layout,
            plan,
            index,
            std::ptr::from_ref(&*arena).addr(),
            &spans,
        )
        .map_err(invalid)?;
        groups.push(bindings);
    }
    let queue = device
        .newCommandQueue()
        .ok_or_else(|| io::Error::other("no Metal queue"))?;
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
                shape,
                BufferBinding {
                    buffer: &embedding,
                    offset: 0,
                },
                &[0],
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
    // SAFETY: the completed shared arena is initialized and still owned here.
    let data = unsafe {
        std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u8>(), layout.bytes())
    };
    readback(&layout, data)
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
