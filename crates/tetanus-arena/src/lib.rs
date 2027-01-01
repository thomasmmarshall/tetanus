//! Checked, single-session scratch placement for an ordered execution graph.
//!
//! A step ends only after its declared completion dependencies are satisfied.
//! The executor must enforce those dependencies, including on cancellation.
//! This module plans offsets only. It never allocates the backing buffers.

#![forbid(unsafe_code)]

use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    /// Control with a disjoint region for every value.
    Dedicated,
    /// First aligned gap among regions still live at the start of each value.
    Reuse,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Budget {
    /// Usable session bytes after reserving system and other application headroom.
    pub limit: usize,
    pub resident_weights: usize,
    pub state_bytes_per_token: usize,
    pub token_capacity: usize,
    /// Other persistent state, command resources and fixed allocation overhead.
    pub fixed_bytes: usize,
    /// Peak extra copies that may coexist with the full session.
    pub conversion_bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Value {
    pub bytes: usize,
    /// Nonzero power of two, in bytes.
    pub alignment: usize,
    pub first_write: u64,
    /// Last scheduled use, inclusive.
    pub last_use: u64,
    /// Final pending device access, inclusive. None for host-only values.
    pub gpu_through: Option<u64>,
}

impl Value {
    fn release_after(self) -> u64 {
        self.last_use.max(self.gpu_through.unwrap_or(0))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidValue { index: usize },
    Overflow,
    OverBudget { required: usize, limit: usize },
}

#[derive(Debug, Eq, PartialEq)]
pub struct Plan {
    ranges: Vec<Range<usize>>,
    pub state_bytes: usize,
    /// One contiguous buffer including offsets, gaps and trailing alignment.
    pub scratch_bytes: usize,
    /// The executor must obtain at least this base alignment.
    pub base_alignment: usize,
    pub total_bytes: usize,
    /// Last step that must retire before discarding this scratch schedule.
    pub retire_after: Option<u64>,
}

impl Plan {
    /// The caller indexes by original input order, even for unsorted schedules.
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }
}

fn align(offset: usize, alignment: usize) -> Result<usize, Error> {
    offset
        .checked_next_multiple_of(alignment)
        .ok_or(Error::Overflow)
}

/// Returns a deterministic layout. Equal start times break ties in input order.
/// A rejected layout is not a proof that every alternative placement would fail.
pub fn plan(budget: Budget, values: &[Value], mode: Mode) -> Result<Plan, Error> {
    let state_bytes = budget
        .state_bytes_per_token
        .checked_mul(budget.token_capacity)
        .ok_or(Error::Overflow)?;
    let mut base_alignment = 1;
    for (index, value) in values.iter().enumerate() {
        if value.bytes == 0
            || !value.alignment.is_power_of_two()
            || value.last_use < value.first_write
            || value
                .gpu_through
                .is_some_and(|step| step < value.first_write)
        {
            return Err(Error::InvalidValue { index });
        }
        base_alignment = base_alignment.max(value.alignment);
    }

    let mut order: Vec<_> = (0..values.len()).collect();
    order.sort_unstable_by_key(|&i| (values[i].first_write, i));
    let mut ranges: Vec<Range<usize>> = vec![0..0; values.len()];
    let mut live = Vec::<usize>::new();
    let mut peak = 0;
    for i in order {
        let value = values[i];
        let mut cursor = peak;
        if mode == Mode::Reuse {
            live.retain(|&j| values[j].release_after() >= value.first_write);
            cursor = 0;
            for &j in &live {
                let gap_start = align(cursor, value.alignment)?;
                if ranges[j].start.saturating_sub(gap_start) >= value.bytes {
                    break;
                }
                cursor = ranges[j].end;
            }
        }
        let start = align(cursor, value.alignment)?;
        let end = start.checked_add(value.bytes).ok_or(Error::Overflow)?;
        ranges[i] = start..end;
        peak = peak.max(end);
        if mode == Mode::Reuse {
            let position = live.partition_point(|&j| ranges[j].start < start);
            live.insert(position, i);
        }
    }

    let scratch_bytes = align(peak, base_alignment)?;
    let total_bytes = [
        budget.resident_weights,
        state_bytes,
        budget.fixed_bytes,
        budget.conversion_bytes,
        scratch_bytes,
    ]
    .into_iter()
    .try_fold(0usize, usize::checked_add)
    .ok_or(Error::Overflow)?;
    if total_bytes > budget.limit {
        return Err(Error::OverBudget {
            required: total_bytes,
            limit: budget.limit,
        });
    }
    Ok(Plan {
        ranges,
        state_bytes,
        scratch_bytes,
        base_alignment,
        total_bytes,
        retire_after: values.iter().copied().map(Value::release_after).max(),
    })
}
