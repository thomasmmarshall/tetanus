//! Logical array sizes for the synthetic forward capture schedules.

#[derive(Debug, PartialEq, Eq)]
pub struct Arm {
    pub payload: usize,
    pub transport_metadata: usize,
    pub capture_or_tile: usize,
    pub local_metadata: usize,
    pub reduction: usize,
    pub session_scratch: usize,
    pub peak: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Ledger {
    pub useful_activation: usize,
    pub padded: Arm,
    pub compact: Arm,
    pub streamed: Arm,
}

pub fn ledger(
    width: usize,
    physical_rows_per_prompt: usize,
    valid_prefixes: &[usize],
    tile_rows: usize,
) -> Option<Ledger> {
    if width == 0
        || tile_rows == 0
        || valid_prefixes.is_empty()
        || valid_prefixes
            .iter()
            .any(|&rows| rows == 0 || rows > physical_rows_per_prompt)
    {
        return None;
    }
    let physical_rows = physical_rows_per_prompt.checked_mul(valid_prefixes.len())?;
    let valid_rows = valid_prefixes
        .iter()
        .try_fold(0_usize, |sum, &rows| sum.checked_add(rows))?;
    let row = width.checked_mul(size_of::<f32>())?;
    let summary = width.checked_mul(size_of::<f64>())?;
    // Model the 64-bit boundary format independently of the compilation host.
    let ends = valid_prefixes.len().checked_mul(8)?;
    let session_scratch = row.checked_add(size_of::<f32>())?;

    let useful_activation = valid_rows.checked_mul(row)?;
    let padded_capture = physical_rows.checked_mul(row)?;
    let stream_tile = tile_rows.checked_mul(row)?;
    let full_arm = |capture: usize, mask: usize, transport_metadata| {
        let local_metadata = ends.checked_add(mask)?;
        Some(Arm {
            payload: capture,
            transport_metadata,
            capture_or_tile: capture,
            local_metadata,
            reduction: summary,
            session_scratch,
            peak: capture
                .checked_add(local_metadata)?
                .checked_add(summary)?
                .checked_add(session_scratch)?,
        })
    };

    let padded = full_arm(
        padded_capture,
        physical_rows,
        ends.checked_add(physical_rows)?,
    )?;
    let compact = full_arm(useful_activation, valid_rows, ends)?;
    let stream_metadata = ends.checked_add(tile_rows)?;
    let stream_reduction = summary.checked_mul(2)?;
    let streamed = Arm {
        payload: summary,
        transport_metadata: 0,
        capture_or_tile: stream_tile,
        local_metadata: stream_metadata,
        reduction: stream_reduction,
        session_scratch,
        peak: stream_tile
            .checked_add(stream_metadata)?
            .checked_add(stream_reduction)?
            .checked_add(session_scratch)?,
    };
    Some(Ledger {
        useful_activation,
        padded,
        compact,
        streamed,
    })
}
