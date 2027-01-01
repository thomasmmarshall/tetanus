use std::io;

use tetanus_gguf::Header;
use tetanus_gguf::{PackedView, packed_views};

use super::first_token::{
    add_residual, attend, decode_value, encode_cache_value, normalize_qk, rms_norm,
};
use super::qwen3::Descriptor;

enum Tap<'a> {
    Residual(usize, &'a [f32]),
    FinalNorm(&'a [f32]),
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn row(view: &PackedView<'_>, index: u32) -> io::Result<Vec<f32>> {
    let mut values = vec![0.; view.k() as usize];
    view.decode_row_f32(index, &mut values)?;
    Ok(values)
}

fn project(view: &PackedView<'_>, input: &[f32], scratch: &mut Vec<f32>) -> io::Result<Vec<f32>> {
    if input.len() != view.k() as usize {
        return Err(invalid("first-token projection input width mismatch"));
    }
    scratch.resize(input.len(), 0.);
    (0..view.n())
        .map(|index| {
            view.decode_row_f32(index, scratch)?;
            let value = scratch
                .iter()
                .zip(input)
                .fold(0_f32, |sum, (&weight, &x)| weight.mul_add(x, sum));
            value
                .is_finite()
                .then_some(value)
                .ok_or_else(|| invalid("non-finite first-token projection"))
        })
        .collect()
}

type BlockTaps = Vec<(&'static str, Vec<f32>)>;

fn cache(values: &[f32]) -> io::Result<Vec<u16>> {
    values
        .iter()
        .copied()
        .map(encode_cache_value)
        .collect::<Result<_, _>>()
        .map_err(invalid)
}

fn widen(values: &[u16]) -> io::Result<Vec<f32>> {
    values
        .iter()
        .copied()
        .map(decode_value)
        .collect::<Result<_, _>>()
        .map_err(invalid)
}

mod sequence;

pub(super) fn sequence(file: &[u8], header: &Header, chunks: &[usize]) -> io::Result<BlockTaps> {
    sequence::run_chunks(file, header, chunks)
}

fn layer(
    views: &[PackedView<'_>],
    descriptor: &Descriptor,
    index: usize,
    state: &[f32],
    scratch: &mut Vec<f32>,
    history: Option<&mut sequence::History>,
    taps: Option<&mut BlockTaps>,
) -> io::Result<Vec<f32>> {
    // Descriptor roles follow the shared E02 execution order.
    let [
        attn_norm,
        q,
        k,
        v,
        q_norm,
        k_norm,
        attn_out,
        ffn_norm,
        gate,
        up,
        down,
    ] = descriptor.layers[index].map(|index| &views[index]);
    let epsilon = descriptor.rms_epsilon;
    let input = rms_norm(state, &row(attn_norm, 0)?, epsilon).map_err(invalid)?;
    let query = project(q, &input, scratch)?;
    let key = project(k, &input, scratch)?;
    let (query, key) =
        normalize_qk(&query, &key, &row(q_norm, 0)?, &row(k_norm, 0)?, epsilon).map_err(invalid)?;
    let values = project(v, &input, scratch)?;
    let stored_values = cache(&values)?;
    let (rotation, attention) = if let Some(history) = history {
        let (rotation, attention) = history.append(descriptor, &query, &key, &stored_values)?;
        (Some(rotation), attention)
    } else {
        let attention = attend(
            &stored_values,
            descriptor.query_heads as usize,
            descriptor.kv_heads as usize,
            descriptor.head_dim as usize,
        )
        .map_err(invalid)?;
        (None, attention)
    };
    let state = add_residual(state, &project(attn_out, &attention, scratch)?).map_err(invalid)?;

    let input = rms_norm(&state, &row(ffn_norm, 0)?, epsilon).map_err(invalid)?;
    let mut product = project(gate, &input, scratch)?;
    for (g, u) in product.iter_mut().zip(project(up, &input, scratch)?) {
        *g = tetanus_engine::swiglu_product(*g, u);
    }
    let state = add_residual(&state, &project(down, &product, scratch)?).map_err(invalid)?;
    if let Some(taps) = taps {
        let (rotated_q, rotated_k, stored_key) = match rotation {
            Some(rotation) => (rotation.query, rotation.key, rotation.stored_key),
            None => (query.clone(), key.clone(), cache(&key)?),
        };
        taps.extend([
            ("q_norm", query),
            ("k_norm", key),
            ("q_rope", rotated_q),
            ("k_rope", rotated_k),
            ("v", values),
            ("k_cache", widen(&stored_key)?),
            ("v_cache", widen(&stored_values)?),
            ("attention", attention),
            ("residual", state.clone()),
        ]);
    }
    Ok(state)
}

/// Token zero at position zero, with one freshly stored K/V row.
pub(super) fn block_zero(file: &[u8], header: &Header) -> io::Result<BlockTaps> {
    let descriptor = Descriptor::from_header(header)?;
    let views = packed_views(file, header)?;
    let state = row(&views[descriptor.embedding], 0)?;
    if descriptor.layers.is_empty() {
        return Err(invalid("Qwen3 has no block zero"));
    }
    let mut taps = Vec::new();
    layer(
        &views,
        &descriptor,
        0,
        &state,
        &mut Vec::new(),
        None,
        Some(&mut taps),
    )?;
    Ok(taps)
}

fn run(file: &[u8], header: &Header, mut observe: impl FnMut(Tap<'_>)) -> io::Result<Vec<f32>> {
    let descriptor = Descriptor::from_header(header)?;
    let views = packed_views(file, header)?;
    let mut state = row(&views[descriptor.embedding], 0)?;
    let mut scratch = Vec::new();
    let epsilon = descriptor.rms_epsilon;
    for index in 0..descriptor.layers.len() {
        state = layer(&views, &descriptor, index, &state, &mut scratch, None, None)?;
        observe(Tap::Residual(index, &state));
    }
    let normalized =
        rms_norm(&state, &row(&views[descriptor.output_norm], 0)?, epsilon).map_err(invalid)?;
    observe(Tap::FinalNorm(&normalized));
    project(&views[descriptor.output], &normalized, &mut scratch)
}

mod tests;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) mod pinned;
