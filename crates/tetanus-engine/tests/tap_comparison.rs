//! Independent forwards. Only the full-capture arm retains every product.
#[path = "support/activation_ledger.rs"]
mod activation_ledger;

use tetanus_engine::{Position, Prompt, SwiGlu};
use tetanus_reference::{activation::TiledPromptMeans, activation_readback};

fn compare(layer: usize, width: usize, inputs: &[&[f32]], tile_rows: usize) {
    let gate = [1., 0.].repeat(width);
    let coefficient = |i: usize| (1 + i % 5) as f32 * if i.is_multiple_of(2) { 1. } else { -1. };
    let up: Vec<_> = (0..width).flat_map(|i| [0., coefficient(i)]).collect();
    let mut down = vec![0.; width];
    down[0] = 1.;
    let data: Vec<_> = inputs
        .iter()
        .map(|xs| {
            let mut values = [f32::NAN; 8];
            for (row, x) in xs.iter().enumerate() {
                values[2 * row..2 * row + 2].copy_from_slice(&[1., *x]);
            }
            values
        })
        .collect();
    let prompts: Vec<_> = data
        .iter()
        .zip(inputs)
        .map(|(rows, x)| Prompt {
            rows,
            valid: x.len(),
        })
        .collect();
    let lengths: Vec<_> = inputs.iter().map(|x| x.len()).collect();
    let ends: Vec<_> = lengths
        .iter()
        .scan(0, |n, k| {
            *n += k;
            Some(*n)
        })
        .collect();
    let n = *ends.last().unwrap();
    let costs = activation_ledger::ledger(width, 4, &lengths, tile_rows).unwrap();
    let mut session = SwiGlu::new(2, width, &gate, &up, &down)
        .unwrap()
        .session(layer);
    let mut run = |consume: &mut dyn FnMut(&[f32])| {
        let mut expected = lengths
            .iter()
            .enumerate()
            .flat_map(|(prompt, &len)| (0..len).map(move |row| Position { layer, prompt, row }));
        session
            .forward(&prompts, None, |pos, product, y| {
                assert_eq!(Some(pos), expected.next());
                assert_eq!(y, &[product[0]]);
                consume(product);
            })
            .unwrap();
        assert_eq!(expected.next(), None);
    };
    let dense = {
        let mut trace = Vec::with_capacity(width * n);
        run(&mut |p| trace.extend_from_slice(p));
        assert_eq!(size_of_val(trace.as_slice()), costs.compact.payload);
        activation_readback::means(width, &trace, &vec![true; n], &ends).unwrap()
    };
    let borrowed_bytes = {
        let mut direct = TiledPromptMeans::new(width, &ends).unwrap();
        run(&mut |p| direct.push(p, &[true]).unwrap());
        assert_eq!(direct.finish().unwrap(), dense);
        let one = activation_ledger::ledger(width, 4, &lengths, 1)
            .unwrap()
            .streamed;
        let bytes = one.peak - one.session_scratch - one.capture_or_tile;
        assert_eq!(bytes, 16 * width + 1 + ends.len() * 8);
        bytes
    };
    let mut summary = TiledPromptMeans::new(width, &ends).unwrap();
    let mut tile = vec![0.; tile_rows * width];
    let valid = vec![true; tile_rows];
    assert_eq!(size_of_val(tile.as_slice()), costs.streamed.capture_or_tile);
    let mut count = 0;
    run(&mut |p| {
        tile[count * width..(count + 1) * width].copy_from_slice(p);
        count += 1;
        if count == tile_rows {
            summary.push(&tile, &valid).unwrap();
            count = 0;
        }
    });
    if count > 0 {
        summary
            .push(&tile[..count * width], &valid[..count])
            .unwrap();
    }
    let scores = summary.finish().unwrap();
    assert_eq!(size_of_val(scores.as_slice()), costs.streamed.payload);
    assert_eq!(scores, dense);
    let mean = if n == 1 { 1. } else { 3. };
    for (i, score) in scores.iter().enumerate() {
        let analytic = mean * f64::from(coefficient(i).abs()) / (1. + (-1f64).exp());
        assert!((score - analytic).abs() <= 2e-6);
    }
    println!(
        "{layer},{width},{n},{tile_rows},{},{},{},{},{borrowed_bytes}",
        costs.compact.payload,
        costs.streamed.payload,
        costs.compact.peak - costs.compact.session_scratch,
        costs.streamed.peak - costs.streamed.session_scratch
    );
}

#[test]
fn identical_taps_across_chunk_and_prompt_boundaries() {
    for (layer, width) in [4, 257].into_iter().enumerate() {
        compare(layer, width, &[&[-1.]], 3);
        compare(layer, width, &[&[-1.], &[2., -4.], &[4., -8., 2., -6.]], 3);
    }
    for tile in [1, 3] {
        compare(0, 6144, &[&[-1., 2., -6.]], tile);
    }
}
