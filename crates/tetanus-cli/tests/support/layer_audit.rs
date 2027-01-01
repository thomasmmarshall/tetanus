//! Independent checks on an already placed all-layer arena schedule.

const ALIGNMENT: usize = 256;
const GUARD: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub name: &'static str,
    pub layer: usize,
    pub offset: usize,
    pub bytes: usize,
    /// First command that may access the span.
    pub first: usize,
    /// Last command that may access the span, inclusive.
    pub through: usize,
}

/// Audit half-open byte ranges and inclusive command lifetimes. An occupied
/// range may be reused only as a whole and only after its lifetime ends.
pub fn audit(spans: &[Span], capacity: usize) -> Result<(), String> {
    if spans.is_empty() {
        return Err("empty arena schedule".into());
    }
    let mut checked = Vec::with_capacity(spans.len());
    for span in spans {
        let label = |message| format!("layer {} {}: {message}", span.layer, span.name);
        if span.bytes == 0 {
            return Err(label("empty byte span"));
        }
        if span.first > span.through {
            return Err(label("inverted lifetime"));
        }
        if !span.offset.is_multiple_of(ALIGNMENT) {
            return Err(label("offset is not 256-byte aligned"));
        }
        let end = span
            .offset
            .checked_add(span.bytes)
            .ok_or_else(|| label("byte extent overflow"))?;
        if span.offset < GUARD || capacity.checked_sub(end).is_none_or(|tail| tail < GUARD) {
            return Err(label("span lacks a 16-byte arena edge guard"));
        }
        checked.push((span, end));
    }

    for (i, &(left, left_end)) in checked.iter().enumerate() {
        for &(right, right_end) in &checked[..i] {
            let live = left.first <= right.through && right.first <= left.through;
            let pair = |message| {
                format!(
                    "layer {} {} and layer {} {}: {message}",
                    left.layer, left.name, right.layer, right.name,
                )
            };
            if left.offset == right.offset && left_end == right_end {
                if live {
                    return Err(pair("identical byte range overlaps in time"));
                }
                continue;
            }
            let gap = if left.offset < right.offset {
                right.offset.checked_sub(left_end)
            } else {
                left.offset.checked_sub(right_end)
            }
            .ok_or_else(|| pair("partial byte-range overlap"))?;
            if live && gap < GUARD {
                return Err(pair("live spans lack a 16-byte separating guard"));
            }
        }
    }
    Ok(())
}
