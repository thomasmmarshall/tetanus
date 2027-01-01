use std::io;

use tetanus_gguf::Header;
use tetanus_gguf::{PackedView, packed_views};

use super::first_token::{add_residual, attend, encode_cache_value, normalize_qk, rms_norm};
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

fn run(file: &[u8], header: &Header, mut observe: impl FnMut(Tap<'_>)) -> io::Result<Vec<f32>> {
    let descriptor = Descriptor::from_header(header)?;
    let views = packed_views(file, header)?;
    let mut state = row(&views[descriptor.embedding], 0)?;
    let mut scratch = Vec::new();
    let epsilon = descriptor.rms_epsilon;

    for (layer, indices) in descriptor.layers.iter().enumerate() {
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
        ] = indices.map(|index| &views[index]);
        let input = rms_norm(&state, &row(attn_norm, 0)?, epsilon).map_err(invalid)?;
        let query = project(q, &input, &mut scratch)?;
        let key = project(k, &input, &mut scratch)?;
        // Q/K are checked even though one visible value makes their scores immaterial.
        normalize_qk(&query, &key, &row(q_norm, 0)?, &row(k_norm, 0)?, epsilon).map_err(invalid)?;
        let values = project(v, &input, &mut scratch)?
            .into_iter()
            .map(encode_cache_value)
            .collect::<Result<Vec<_>, _>>()
            .map_err(invalid)?;
        let attention = attend(
            &values,
            descriptor.query_heads as usize,
            descriptor.kv_heads as usize,
            descriptor.head_dim as usize,
        )
        .map_err(invalid)?;
        state =
            add_residual(&state, &project(attn_out, &attention, &mut scratch)?).map_err(invalid)?;

        let input = rms_norm(&state, &row(ffn_norm, 0)?, epsilon).map_err(invalid)?;
        let mut product = project(gate, &input, &mut scratch)?;
        for (g, u) in product.iter_mut().zip(project(up, &input, &mut scratch)?) {
            *g = tetanus_engine::swiglu_product(*g, u);
        }
        state = add_residual(&state, &project(down, &product, &mut scratch)?).map_err(invalid)?;
        observe(Tap::Residual(layer, &state));
    }
    let normalized =
        rms_norm(&state, &row(&views[descriptor.output_norm], 0)?, epsilon).map_err(invalid)?;
    observe(Tap::FinalNorm(&normalized));
    project(&views[descriptor.output], &normalized, &mut scratch)
}

mod tests;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod pinned;
