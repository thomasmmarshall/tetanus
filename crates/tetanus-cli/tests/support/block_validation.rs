//! Host validation of the completed synthetic position-zero block.

use std::collections::BTreeMap;

use super::block::{BlockFixture, D, H, KV, POSITION_ZERO_TAPS};

#[path = "block_cache.rs"]
pub mod cache;
#[path = "block_oracle.rs"]
pub mod oracle;
#[path = "block_taps.rs"]
pub mod taps;

#[derive(Debug, PartialEq)]
pub struct TapReport {
    pub cpu_name: &'static str,
    pub gpu_name: &'static str,
    pub rows: usize,
    pub cols: usize,
    pub report: taps::Report,
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Arena(&'static str),
    Readback(cache::TapError),
    PositionZeroRotation(taps::Coordinate),
    GroupedValue(taps::Coordinate),
    MissingCpu(&'static str),
    Comparison {
        name: &'static str,
        error: taps::Error,
    },
}

/// Assemble the independent analytical taps used by the synthetic runner.
/// The FP64 oracle is rounded to F32 for this diagnostic. Cache taps have
/// already been rounded to binary16 and widened by the oracle.
pub fn synthetic_cpu_taps() -> BTreeMap<&'static str, Vec<f32>> {
    let expected = oracle::expected();
    POSITION_ZERO_TAPS
        .iter()
        .map(|&(cpu, gpu, _, _)| {
            let source = if cpu == "k_rope" { "k_norm" } else { gpu };
            (
                cpu,
                expected[source].iter().map(|&value| value as f32).collect(),
            )
        })
        .collect()
}

fn validate_identities(values: &BTreeMap<&'static str, Vec<f32>>) -> Result<(), Error> {
    let coordinate = |index| taps::Coordinate {
        row: index / D,
        col: index % D,
    };
    if let Some(index) = values["q_norm"]
        .iter()
        .zip(&values["q_rope"])
        .position(|(before, after)| before != after)
    {
        return Err(Error::PositionZeroRotation(coordinate(index)));
    }
    let stored_values = &values["v_cache_f16"];
    let query_group_size = H / KV;
    for (index, &output) in values["attention"].iter().enumerate() {
        let at = coordinate(index);
        let kv_head = at.row / query_group_size;
        if stored_values[kv_head * D + at.col] != output {
            return Err(Error::GroupedValue(at));
        }
    }
    Ok(())
}

/// Validate position-zero logical taps after successful command completion.
/// The caller checks intact read-only spans and guards for its allocation.
pub fn validate_position_zero_taps<'gpu, 'cpu>(
    lookup: impl Fn(&str) -> Option<&'gpu [u8]>,
    cpu_tap: impl Fn(&str) -> Option<&'cpu [f32]>,
) -> Result<Vec<TapReport>, Error> {
    let values = cache::extract_position_zero(&lookup).map_err(Error::Readback)?;
    cache::check_key_cache(&lookup).map_err(Error::Readback)?;
    cache::check_value_cache(lookup).map_err(Error::Readback)?;
    validate_identities(&values)?;
    POSITION_ZERO_TAPS
        .into_iter()
        .map(|(cpu_name, gpu_name, rows, cols)| {
            let cpu = cpu_tap(cpu_name).ok_or(Error::MissingCpu(cpu_name))?;
            let report = taps::compare(cpu, &values[gpu_name], rows, cols).map_err(|error| {
                Error::Comparison {
                    name: cpu_name,
                    error,
                }
            })?;
            Ok(TapReport {
                cpu_name,
                gpu_name,
                rows,
                cols,
                report,
            })
        })
        .collect()
}

/// Validate a completed, closed arena including its read-only bytes and guards.
pub fn validate_position_zero<'cpu>(
    fixture: &BlockFixture,
    completed: &[u8],
    cpu_tap: impl Fn(&str) -> Option<&'cpu [f32]>,
) -> Result<Vec<TapReport>, Error> {
    fixture.check_readback(completed).map_err(Error::Arena)?;
    validate_position_zero_taps(|name| completed.get(fixture.span(name)), cpu_tap)
}
