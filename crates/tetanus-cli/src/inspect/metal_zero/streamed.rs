//! Full diagnostic storage, compact chunk bindings, absolute cache slots.
use super::{
    chunks::{PARTITIONS, TOKENS},
    *,
};

pub(super) fn plans(chunks: &[usize]) -> io::Result<Vec<SequencePlan>> {
    if !PARTITIONS.contains(&chunks) {
        return Err(invalid("unregistered sequence partition"));
    }
    let mut start = 0;
    chunks
        .iter()
        .map(|&len| {
            let plan = SequencePlan::new(len, start, TOKENS.len()).map_err(invalid)?;
            start += len;
            Ok(plan)
        })
        .collect()
}

fn rows(span: &Range<usize>, positions: Range<usize>) -> Range<usize> {
    let stride = span.len() / TOKENS.len();
    span.start + positions.start * stride..span.start + positions.end * stride
}

pub(super) fn binding(name: &str, span: &Range<usize>, plan: SequencePlan) -> Range<usize> {
    match name {
        "k_cache_f16" | "v_cache_f16" => span.clone(),
        _ => rows(span, plan.positions()),
    }
}

pub(super) fn collect(
    data: &[u8],
    spans: &BTreeMap<&'static str, Range<usize>>,
) -> io::Result<Vec<(&'static str, Vec<f32>)>> {
    let mut result: Vec<_> = POSITION_ZERO_TAPS
        .iter()
        .map(|&(suffix, _, r, c)| (suffix, Vec::with_capacity(TOKENS.len() * r * c)))
        .collect();
    for pos in 0..TOKENS.len() {
        let lookup = |name: &str| {
            spans
                .get(name)
                .and_then(|span| data.get(rows(span, pos..pos + 1)))
        };
        cache::check_value_cache(lookup)
            .map_err(|e| invalid(format!("V cache at {pos}: {e:?}")))?;
        // Use the bit-exact conversion guard for rotated K too, including signed zero.
        cache::check_value_cache(|name| match name {
            "v" => lookup("k_rope"),
            "v_cache_f16" => lookup("k_cache_f16"),
            _ => None,
        })
        .map_err(|e| invalid(format!("rotated K cache at {pos}: {e:?}")))?;
        let mut views = cache::extract_position_zero(lookup)
            .map_err(|e| invalid(format!("sequence row {pos}: {e:?}")))?;
        // The singleton extractor aliases K to k_norm. Always use the actual trace.
        let rotated = lookup("k_rope").ok_or_else(|| invalid("missing rotated K"))?;
        views.insert(
            "k_rope",
            rotated
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        );
        for ((_, values), (_, name, r, c)) in result.iter_mut().zip(POSITION_ZERO_TAPS) {
            let row = views
                .remove(name)
                .filter(|row| row.len() == r * c)
                .ok_or_else(|| invalid(format!("sequence tap shape: {name}")))?;
            values.extend(row);
        }
    }
    Ok(result)
}

#[test]
fn partitions_cover_all_rows_and_retain_cache_origin() {
    assert_eq!(TOKENS, [0, 42, 42]);
    for bad in [&[][..], &[1], &[0, 3], &[usize::MAX, 1]] {
        assert!(plans(bad).is_err());
    }
    let spans = scratch_spans(3);
    for parts in PARTITIONS {
        let plans = plans(parts).unwrap();
        for (&name, span) in &spans {
            let mut start = span.start;
            for &plan in &plans {
                let current = binding(name, span, plan);
                if name.ends_with("_cache_f16") {
                    assert_eq!(current, *span);
                    continue;
                }
                assert_eq!(current.start, start);
                start = current.end;
            }
            if !name.ends_with("_cache_f16") {
                assert_eq!(start, span.end)
            }
        }
    }
}

#[test]
fn later_rotated_keys_use_trace_and_reject_corrupt_final_slot() {
    let spans = scratch_spans(3);
    let mut data = vec![0; spans.values().map(|s| s.end).max().unwrap()];
    let key = spans["k_rope"].end;
    let slot = spans["k_cache_f16"].end;
    data[key - 4..key].copy_from_slice(&1.0f32.to_le_bytes());
    data[slot - 2..slot].copy_from_slice(&0x3c00u16.to_le_bytes());
    let taps: BTreeMap<_, _> = collect(&data, &spans).unwrap().into_iter().collect();
    assert_eq!(taps["k_rope"][3 * KV - 1], 1.0);
    assert_eq!(taps["k_norm"][3 * KV - 1], 0.0);
    data[slot - 2] ^= 1;
    assert!(
        collect(&data, &spans)
            .unwrap_err()
            .to_string()
            .contains("rotated K cache at 2")
    );
}

#[test]
fn rejects_wrong_rotary_base_context_and_epsilon_before_dispatch() {
    let mut descriptor = Descriptor {
        context: 3,
        hidden: 2048,
        intermediate: 6144,
        vocabulary: 151_936,
        query_heads: 16,
        kv_heads: 8,
        head_dim: 128,
        rms_epsilon: 1e-6,
        rope_base: 1_000_000.0,
        embedding: 0,
        output: 1,
        output_norm: 2,
        layers: vec![[0; 11]; 28],
    };
    check_geometry(&descriptor, true).unwrap();
    descriptor.rope_base = 10_000.0;
    assert!(check_geometry(&descriptor, true).is_err());
    descriptor.rope_base = 1_000_000.0;
    descriptor.context = 2;
    assert!(check_geometry(&descriptor, true).is_err());
    descriptor.context = 3;
    descriptor.rms_epsilon = 1e-5;
    assert!(check_geometry(&descriptor, true).is_err());
}
