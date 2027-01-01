#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_oracle.rs"]
pub mod oracle;

use block::{BlockFixture, TAPS};

#[test]
fn closed_layout_and_expected_taps() {
    let fixture = BlockFixture::new();
    let bytes = fixture.bytes();
    let mut spans: Vec<_> = fixture.spans().collect();
    spans.sort_by_key(|(_, s)| s.start);
    let mut end = 0;
    for (name, s) in spans {
        assert_eq!(s.start % 256, 0);
        assert!(s.start >= end + 16 && s.end <= bytes.len(), "{name}");
        assert!(bytes[end..s.start].iter().all(|&b| b == 0xa5));
        end = s.end;
    }
    assert_eq!(&bytes[end..], &[0xa5; 16]);
    let refs = oracle::expected();
    for (name, rows, width, size) in TAPS {
        let view = fixture.tap(bytes, name).unwrap();
        assert_eq!(view.len(), rows * width * size);
        assert!(view.iter().all(|&b| b == 0xff));
        assert!(fixture.tap(&bytes[..bytes.len() - 1], name).is_none());
        assert_eq!(refs[name].len(), rows * width);
        assert!(refs[name].iter().all(|v| v.is_finite()));
    }
    assert_eq!(refs["q_norm"], refs["q_rope"]);
    for name in ["k_cache_f16", "v_cache_f16"] {
        let heads: Vec<_> = refs[name].as_chunks::<128>().0.iter().collect();
        for (h, row) in heads.iter().enumerate() {
            assert!(row.iter().any(|&x| x != 0.));
            assert!(!heads[..h].contains(row));
            if name == "v_cache_f16" {
                for query in [2 * h, 2 * h + 1] {
                    assert_eq!(&refs["attention"][query * 128..(query + 1) * 128], *row);
                }
            }
        }
    }
    assert_ne!(refs["residual"], refs["after_attention"]);
}

#[test]
fn packed_rows_match_analytical_coordinates() {
    let fixture = BlockFixture::new();
    for (name, role, n, k) in [
        ("wq", 1, 2048, 2048),
        ("wk", 2, 1024, 2048),
        ("wv", 3, 1024, 2048),
        ("wo", 8, 2048, 2048),
        ("wg", 11, 6144, 2048),
        ("wu", 12, 6144, 2048),
        ("wd", 14, 2048, 6144),
    ] {
        let bytes = &fixture.bytes()[fixture.span(name)];
        let stride = k / 256 * 144;
        assert_eq!(bytes.len(), n * stride);
        for (row, data) in bytes.chunks_exact(stride).enumerate() {
            let column = (row * 17 + role * 37) % k;
            let mut count = 0;
            for (b, block) in data.as_chunks::<144>().0.iter().enumerate() {
                if block.iter().all(|&v| v == 0) {
                    continue;
                }
                assert_eq!(&block[..4], &[0, 0x30, 0, 0]);
                for (j, &pair) in block[16..].iter().enumerate() {
                    for (part, code) in [pair & 15, pair >> 4].into_iter().enumerate() {
                        if code == 0 {
                            continue;
                        }
                        let group = 2 * (j / 32) + part;
                        let scale = if group < 4 {
                            block[4 + group] & 63
                        } else {
                            (block[8 + group] & 15) | ((block[group] >> 6) << 4)
                        };
                        assert_eq!(b * 256 + 32 * group + j % 32, column);
                        assert_eq!(usize::from(code) * usize::from(scale), 1 + (row + role) % 7);
                        count += 1;
                    }
                }
            }
            assert_eq!(count, 1);
        }
    }
}

#[test]
fn detects_incomplete_writes_and_corruption() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    assert_eq!(fixture.check_readback(&data), Ok(()));
    // A nonzero key/value head must reach exactly two adjacent query heads.
    let v = fixture.span("v_cache_f16").start + 128 * 2;
    data[v..v + 2].copy_from_slice(&0xbc00u16.to_le_bytes());
    assert_eq!(fixture.check_readback(&data), Err("GQA stored value"));
    for h in [2, 3] {
        let i = fixture.span("attention").start + h * 128 * 4;
        data[i..i + 4].copy_from_slice(&(-1.0_f32).to_le_bytes());
    }
    data[fixture.span("q_rope").start + 3] = 0x80;
    assert_eq!(fixture.check_readback(&data), Ok(()));
    assert!(fixture.check_readback(fixture.bytes()).is_err());
    assert!(fixture.check_readback(&data[1..]).is_err());
    for name in [
        "wq",
        "q_gain",
        "k_cache_f16",
        "q_rope",
        "attention",
        "residual",
    ] {
        let i = fixture.span(name).start;
        let before = data[i..i + 4].to_vec();
        data[i..i + 4].fill(0xff);
        assert!(fixture.check_readback(&data).is_err(), "{name}");
        data[i..i + 4].copy_from_slice(&before);
    }
    for i in [
        0,
        fixture.span("up").end,
        data.len() - 1,
        fixture.span("q_rope").start,
        fixture.span("attention").start,
    ] {
        data[i] ^= 1;
        assert!(fixture.check_readback(&data).is_err(), "{i}");
        data[i] ^= 1;
    }
}

use block::block_bindings;
#[path = "support/block_cache.rs"]
pub mod cache;
#[path = "support/block_taps.rs"]
pub mod taps;

#[test]
fn fixture_adapter_preserves_spans_and_packed_shapes() {
    let fixture = BlockFixture::new();
    let spans: Vec<_> = fixture
        .bindings()
        .map(|(name, span, packed)| block_bindings::Binding {
            name,
            buffer: 1,
            offset: span.start,
            extent: span.len(),
            capacity: fixture.bytes().len(),
            packed,
        })
        .collect();
    block_bindings::validate(&spans).unwrap();
    assert_eq!(spans.iter().filter(|b| b.packed.is_some()).count(), 7);
}

#[test]
fn consistent_head_swap_needs_an_independent_value_tap() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    // The CPU expects one in head zero. Move it to head one in all GPU
    // views. Both routing and same-source rounding still agree.
    let mut cpu = vec![0.0; block::KV];
    cpu[0] = 1.0;
    let v = fixture.span("v").start + block::D * 4;
    data[v..v + 4].copy_from_slice(&1.0f32.to_le_bytes());
    let cache = fixture.span("v_cache_f16").start + block::D * 2;
    data[cache..cache + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for h in [2, 3] {
        let i = fixture.span("attention").start + h * block::D * 4;
        data[i..i + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }
    fixture.check_readback(&data).unwrap();
    let lookup = |name: &str| data.get(fixture.span(name));
    cache::check_value_cache(lookup).unwrap();
    let views = cache::extract_position_zero(lookup).unwrap();
    for (_, view, rows, cols) in block::POSITION_ZERO_TAPS {
        assert_eq!(views[view].len(), rows * cols, "{view}");
    }
    let report = taps::compare(&cpu, &views["v"], block::KV / block::D, block::D).unwrap();
    assert_eq!(
        report.first_difference,
        Some(taps::Coordinate { row: 0, col: 0 })
    );
    assert_eq!(report.metrics.max_abs, 1.0);
}

#[test]
fn single_post_swiglu_row_needs_no_other_tap_for_reduction() {
    use tetanus_reference::{activation::TiledPromptMeans, activation_readback};

    let fixture = BlockFixture::new();
    assert!(TAPS.contains(&("post_swiglu", 1, 6144, 4)));
    let span = fixture.span("post_swiglu");
    assert_eq!(span.len(), 24_576);
    // Populate only this span, leaving every other output poisoned.
    let mut image = fixture.bytes().to_vec();
    let expected = oracle::expected();
    assert_eq!(expected["post_swiglu"].len(), block::FF);
    for (slot, &x) in image[span.clone()]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&expected["post_swiglu"])
    {
        slot.copy_from_slice(&(x as f32).to_le_bytes());
    }
    let tap = fixture.tap(&image, "post_swiglu").unwrap();
    assert_eq!(tap.as_ptr(), image[span.start..].as_ptr());
    let row: Vec<f32> = tap
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    assert_eq!(size_of_val(row.as_slice()), span.len());
    let dense = activation_readback::means(block::FF, &row, &[true], &[1]).unwrap();
    let mut online = TiledPromptMeans::new(block::FF, &[1]).unwrap();
    online.push(&row, &[true]).unwrap();
    let summary = online.finish().unwrap();
    assert_eq!(size_of_val(summary.as_slice()), 49_152);
    assert_eq!(dense, summary);
    for (score, value) in summary.into_iter().zip(row) {
        assert_eq!(score, f64::from(value.abs()));
    }
}
