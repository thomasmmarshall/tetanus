#[path = "support/synthetic_block.rs"]
pub mod block;
#[path = "support/block_cache.rs"]
mod cache;

use block::{BlockFixture, TAPS};
use cache::{TapError, check_key_cache, check_value_cache, extract_position_zero};

fn lookup<'a>(fixture: &'a BlockFixture, data: &'a [u8]) -> impl Fn(&str) -> Option<&'a [u8]> {
    move |name| {
        if name == "v" {
            data.get(fixture.span(name))
        } else {
            fixture.tap(data, name)
        }
    }
}

fn write<const N: usize>(
    fixture: &BlockFixture,
    data: &mut [u8],
    name: &str,
    index: usize,
    bytes: [u8; N],
) {
    let start = fixture.span(name).start + index * N;
    data[start..start + N].copy_from_slice(&bytes);
}

#[test]
fn extracts_raw_f32_position_zero_and_widened_cache_taps() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    write(
        &fixture,
        &mut data,
        "k_norm",
        128,
        1.000_488_3_f32.to_le_bytes(),
    );
    write(
        &fixture,
        &mut data,
        "k_cache_f16",
        128,
        0x3c00_u16.to_le_bytes(),
    );
    write(&fixture, &mut data, "v", 1023, (-0.5_f32).to_le_bytes());
    write(
        &fixture,
        &mut data,
        "v_cache_f16",
        1023,
        0xb800_u16.to_le_bytes(),
    );
    let read = lookup(&fixture, &data);
    let taps = extract_position_zero(&read).unwrap();
    assert_eq!(taps.len(), TAPS.len() + 2);
    for (name, rows, width, _) in TAPS {
        assert_eq!(taps[name].len(), rows * width);
    }
    assert_eq!(taps["k_rope"], taps["k_norm"]);
    assert_eq!(taps["k_rope"][128], 1.000_488_3);
    assert_eq!(taps["k_cache_f16"][128], 1.0);
    assert_eq!(taps["v"][1023], -0.5);
    assert_eq!(taps["v_cache_f16"][1023], -0.5);
    assert_eq!(check_key_cache(&read), Ok(()));
    assert_eq!(check_value_cache(read), Ok(()));
}

#[test]
fn requires_complete_finite_named_taps() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    {
        let read = lookup(&fixture, &data);
        assert_eq!(
            extract_position_zero(|name| (name != "v").then(|| read(name)).flatten()),
            Err(TapError::Missing("v"))
        );
        assert_eq!(
            extract_position_zero(|name| read(name).map(|tap| {
                if name == "k_cache_f16" {
                    &tap[..tap.len() - 1]
                } else {
                    tap
                }
            })),
            Err(TapError::Length {
                name: "k_cache_f16",
                expected_bytes: 2048,
                actual_bytes: 2047
            })
        );
        assert_eq!(
            check_value_cache(|name| read(name).map(|tap| {
                if name == "v" {
                    &tap[..tap.len() - 4]
                } else {
                    tap
                }
            })),
            Err(TapError::Length {
                name: "v",
                expected_bytes: 4096,
                actual_bytes: 4092
            })
        );
    }
    for (name, raw) in [("v_cache_f16", [0x00, 0x7c]), ("k_cache_f16", [0xff; 2])] {
        let start = fixture.span(name).start + 2;
        data[start..start + 2].copy_from_slice(&raw);
        assert_eq!(
            extract_position_zero(lookup(&fixture, &data)),
            Err(TapError::NonFinite { name, index: 1 })
        );
        data[start..start + 2].fill(0);
    }
    write(&fixture, &mut data, "v", 2, f32::NAN.to_le_bytes());
    assert_eq!(
        check_value_cache(lookup(&fixture, &data)),
        Err(TapError::NonFinite {
            name: "v",
            index: 2
        })
    );
}

#[test]
fn cache_conversion_checks_ties_subnormals_overflow_and_signed_zero() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    for (i, (value, half)) in [
        (1.0 + 2_f32.powi(-11), 0x3c00_u16),
        (1.0 + 3.0 * 2_f32.powi(-11), 0x3c02),
        (2_f32.powi(-24), 0x0001),
        (-2_f32.powi(-25), 0x8000),
        (-0.0, 0x8000),
        (65_504.0, 0x7bff),
    ]
    .into_iter()
    .enumerate()
    {
        write(&fixture, &mut data, "v", i, value.to_le_bytes());
        write(&fixture, &mut data, "v_cache_f16", i, half.to_le_bytes());
    }
    assert_eq!(check_value_cache(lookup(&fixture, &data)), Ok(()));
    for (index, bad) in [(0, 0x3c01_u16), (4, 0)] {
        let mut planted = data.clone();
        write(
            &fixture,
            &mut planted,
            "v_cache_f16",
            index,
            bad.to_le_bytes(),
        );
        assert!(matches!(
            check_value_cache(lookup(&fixture, &planted)),
            Err(TapError::ValueRounding { index: wrong, .. }) if wrong == index
        ));
    }
    write(&fixture, &mut data, "v", 5, 65_520.0_f32.to_le_bytes());
    write(
        &fixture,
        &mut data,
        "v_cache_f16",
        5,
        0x7c00_u16.to_le_bytes(),
    );
    assert_eq!(
        check_value_cache(lookup(&fixture, &data)),
        Err(TapError::NonFinite {
            name: "v_cache_f16",
            index: 5
        })
    );
}

#[test]
fn catches_a_wrong_v_cache_even_when_attention_agrees_with_it() {
    let fixture = BlockFixture::new();
    let mut data = fixture.mock_readback();
    // Plant a stale or shifted cache at the first channel of KV head 1.
    // Both query heads consistently consume the wrong cached value.
    write(&fixture, &mut data, "v", 128, 1.0_f32.to_le_bytes());
    write(
        &fixture,
        &mut data,
        "v_cache_f16",
        128,
        0x4000_u16.to_le_bytes(),
    );
    for head in [2, 3] {
        write(
            &fixture,
            &mut data,
            "attention",
            head * 128,
            2.0_f32.to_le_bytes(),
        );
    }
    assert_eq!(fixture.check_readback(&data), Ok(()));
    assert_eq!(
        check_value_cache(lookup(&fixture, &data)),
        Err(TapError::ValueRounding {
            index: 128,
            source_bits: 1.0_f32.to_bits(),
            stored_bits: 0x4000,
        })
    );
}
