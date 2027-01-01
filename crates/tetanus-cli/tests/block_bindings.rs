#[path = "support/synthetic_block.rs"]
pub mod block;
use block::block_bindings;

use block::{BlockFixture, FF, H, KV, STEPS, Step, matrix};
use block_bindings::{Binding, validate};
use tetanus_cli::metal_decode::{PackedFormat, PackedShape};

fn fixture_bindings() -> Vec<Binding> {
    let fixture = BlockFixture::new();
    [
        "input",
        "attn_gain",
        "attn_norm",
        "wq",
        "q",
        "wk",
        "k",
        "wv",
        "v",
        "q_gain",
        "q_norm",
        "k_gain",
        "k_norm",
        "q_rope",
        "k_cache_f16",
        "v_cache_f16",
        "attention",
        "wo",
        "attn_delta",
        "after_attention",
        "ff_gain",
        "ff_norm",
        "wg",
        "gate",
        "wu",
        "up",
        "post_swiglu",
        "wd",
        "ff_delta",
        "residual",
    ]
    .into_iter()
    .map(|name| {
        let range = fixture.span(name);
        Binding {
            name,
            buffer: 0,
            offset: range.start,
            extent: range.len(),
            capacity: fixture.bytes().len(),
            packed: STEPS.iter().find_map(|step| match *step {
                Step::Project(_, weights, _, rows, columns) if weights == name => {
                    Some(matrix(rows, columns))
                }
                _ => None,
            }),
        }
    })
    .collect()
}

fn named<'a>(bindings: &'a mut [Binding], name: &str) -> &'a mut Binding {
    bindings
        .iter_mut()
        .find(|binding| binding.name == name)
        .unwrap()
}

#[test]
fn validates_the_actual_fixture_and_rejects_extra_missing_or_repeated_names() {
    let mut bindings = fixture_bindings();
    assert_eq!(bindings.len(), 30);
    assert_eq!(validate(&bindings), Ok(()));
    bindings.reverse();
    assert_eq!(validate(&bindings), Ok(()));

    let mut omitted = bindings.clone();
    omitted.retain(|binding| binding.name != "k_norm");
    assert_eq!(validate(&omitted), Err("k_norm: missing binding".into()));
    let mut repeated = bindings.clone();
    repeated.push(bindings[0]);
    assert_eq!(
        validate(&repeated),
        Err(format!(
            "{}: unexpected or duplicate binding",
            bindings[0].name
        ))
    );
    named(&mut bindings, "k_norm").name = "k_rope";
    assert_eq!(
        validate(&bindings),
        Err("k_rope: unexpected or duplicate binding".into())
    );
}

#[test]
fn accepts_q6k_padded_rows_and_rejects_wrong_dimensions_at_equal_bytes() {
    let mut bindings = fixture_bindings();
    let wd = named(&mut bindings, "wd");
    let stride = FF / 256 * PackedFormat::Q6K.block_bytes() + 1;
    let shape = PackedShape::new(PackedFormat::Q6K, H, FF, stride).unwrap();
    wd.buffer = 1;
    wd.offset = 1; // Packed shaders read bytes.
    wd.extent = shape.weight_span();
    wd.capacity = wd.offset + wd.extent;
    wd.packed = Some(shape);
    assert_eq!(validate(&bindings), Ok(()));

    let wrong = PackedShape::new(PackedFormat::Q4K, H / 2, H * 2, H * 2 / 256 * 144).unwrap();
    let wq = named(&mut bindings, "wq");
    assert_eq!(wq.extent, wrong.weight_span());
    wq.packed = Some(wrong);
    assert_eq!(validate(&bindings), Err("wq: wrong packed shape".into()));
}

#[test]
fn rejects_wrong_binding_kind_extent_alignment_and_out_of_range_spans() {
    let valid = fixture_bindings();
    let cases: [(_, fn(&mut Binding), _); 9] = [
        (
            "wk",
            |b: &mut Binding| b.packed = None,
            "wk: wrong binding kind",
        ),
        (
            "wk",
            |b: &mut Binding| b.extent -= 1,
            "wk: wrong packed byte extent",
        ),
        (
            "ff_gain",
            |b: &mut Binding| b.extent = H * 4 - 4,
            "ff_gain: wrong byte extent",
        ),
        (
            "q_rope",
            |b: &mut Binding| b.offset += 2,
            "q_rope: misaligned byte offset",
        ),
        (
            "k_cache_f16",
            |b: &mut Binding| b.offset += 2,
            "k_cache_f16: misaligned byte offset",
        ),
        (
            "v_cache_f16",
            |b: &mut Binding| b.offset += 2,
            "v_cache_f16: misaligned byte offset",
        ),
        (
            "v_cache_f16",
            |b: &mut Binding| b.offset += 1,
            "v_cache_f16: misaligned byte offset",
        ),
        (
            "k_cache_f16",
            |b: &mut Binding| b.capacity = b.offset + KV * 2 - 1,
            "k_cache_f16: span exceeds backing capacity",
        ),
        (
            "wk",
            |b: &mut Binding| {
                b.offset = usize::MAX;
                b.capacity = usize::MAX;
            },
            "wk: span exceeds backing capacity",
        ),
    ];
    for (name, mutate, error) in cases {
        let mut bindings = valid.clone();
        mutate(named(&mut bindings, name));
        assert_eq!(validate(&bindings), Err(error.into()));
    }
}

#[test]
fn detects_cross_step_overlap_and_inconsistent_backing_identity() {
    let mut bindings = fixture_bindings();
    let input = *named(&mut bindings, "input");
    let residual = named(&mut bindings, "residual");
    residual.offset = input.offset + 4;
    assert_eq!(validate(&bindings), Err("input overlaps residual".into()));

    named(&mut bindings, "residual").buffer = 1;
    assert_eq!(validate(&bindings), Ok(()));
    let attention = named(&mut bindings, "attention");
    attention.buffer = 1;
    attention.offset = input.offset + 4 + input.extent;
    assert_eq!(validate(&bindings), Ok(()));
    named(&mut bindings, "attention").capacity += 4;
    assert!(
        validate(&bindings)
            .unwrap_err()
            .contains("inconsistent capacity")
    );
}
