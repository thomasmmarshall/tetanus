//! Ordered scalar control. Chunk boundaries retain only the rounded KV prefix.
use super::*;

#[derive(Default)]
pub(super) struct History {
    keys: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
}

fn rotate(x: &[f32], d: usize, base: f32, position: usize) -> io::Result<Vec<f32>> {
    let mut out = x.to_vec();
    if position == 0 {
        return Ok(out);
    }
    let half = d / 2;
    for head in out.chunks_exact_mut(d) {
        for i in 0..half {
            let angle = position as f32 / base.powf(i as f32 / half as f32);
            let (s, c) = angle.sin_cos();
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * c - b * s;
            head[i + half] = b * c + a * s;
        }
    }
    if out.iter().any(|x| !x.is_finite()) {
        return Err(invalid("nonfinite rotation"));
    }
    Ok(out)
}

pub(super) struct Rotation {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub stored_key: Vec<u16>,
}

impl History {
    pub(super) fn append(
        &mut self,
        desc: &Descriptor,
        q: &[f32],
        k: &[f32],
        v: &[u16],
    ) -> io::Result<(Rotation, Vec<f32>)> {
        let d = desc.head_dim as usize;
        let position = self.keys.len();
        let query = rotate(q, d, desc.rope_base, position)?;
        let key = rotate(k, d, desc.rope_base, position)?;
        self.keys.push(cache(&key)?);
        self.values.push(v.to_vec());
        let group = (desc.query_heads / desc.kv_heads) as usize;
        let mut attention = Vec::with_capacity(q.len());
        for (h, head) in query.chunks_exact(d).enumerate() {
            let offset = h / group * d;
            let mut scores = Vec::new();
            for row in &self.keys {
                let key = widen(&row[offset..offset + d])?;
                let dot = head
                    .iter()
                    .zip(key)
                    .fold(0_f32, |sum, (&x, y)| x.mul_add(y, sum));
                if !dot.is_finite() {
                    return Err(invalid("nonfinite attention score"));
                }
                scores.push(dot / (d as f32).sqrt());
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in &mut scores {
                *score = (*score - peak).exp();
            }
            let denominator = scores.iter().sum::<f32>();
            let mut output = vec![0_f32; d];
            for (score, row) in scores.into_iter().zip(&self.values) {
                for (sum, value) in output.iter_mut().zip(widen(&row[offset..offset + d])?) {
                    *sum = (score / denominator).mul_add(value, *sum);
                }
            }
            attention.extend(output);
        }
        Ok((
            Rotation {
                query,
                key,
                stored_key: self.keys[position].clone(),
            },
            attention,
        ))
    }
}

pub(super) fn run_chunks(file: &[u8], header: &Header, chunks: &[usize]) -> io::Result<BlockTaps> {
    if !matches!(chunks, [3] | [1, 1, 1] | [1, 2] | [2, 1]) {
        return Err(invalid("invalid three-token partition"));
    }
    let desc = Descriptor::from_header(header)?;
    if desc.layers.is_empty() || desc.context < 3 || desc.vocabulary <= 42 {
        return Err(invalid("sequence outside model limits"));
    }
    let views = packed_views(file, header)?;
    let mut history = History::default();
    let mut tokens = &[0, 42, 42][..];
    let mut result = BlockTaps::new();
    for &count in chunks {
        let (chunk, rest) = tokens.split_at(count);
        tokens = rest;
        let mut scratch = Vec::new();
        for &token in chunk {
            let state = row(&views[desc.embedding], token)?;
            let mut taps = Vec::new();
            layer(
                &views,
                &desc,
                0,
                &state,
                &mut scratch,
                Some(&mut history),
                Some(&mut taps),
            )?;
            if result.is_empty() {
                result = taps;
            } else {
                for ((_, dst), (_, src)) in result.iter_mut().zip(taps) {
                    dst.extend(src);
                }
            }
        }
    }
    Ok(result)
}

#[test]
fn split_half_rotation_uses_frequency_per_pair() {
    let y = rotate(&[1., 0., 0., 1.], 4, 16., 2).unwrap();
    for (a, b) in y
        .iter()
        .zip([2_f32.cos(), -0.5_f32.sin(), 2_f32.sin(), 0.5_f32.cos()])
    {
        assert!((a - b).abs() <= f32::EPSILON);
    }
}
