//! Compare independently populated, logical row-major F32 block taps.

#[path = "metal_error.rs"]
pub mod metal_error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coordinate {
    pub row: usize,
    pub col: usize,
}

#[derive(Debug, PartialEq)]
pub struct Report {
    pub metrics: metal_error::Report,
    /// First coordinate with the largest absolute error, even for identical taps.
    pub worst: Coordinate,
    /// First numerically unequal pair. Either sign of zero compares equal.
    pub first_difference: Option<Coordinate>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonFinite(Coordinate),
}

/// Compare one F32 tap without assigning an acceptance verdict.
pub fn compare(cpu: &[f32], gpu: &[f32], rows: usize, cols: usize) -> Result<Report, Error> {
    let count = rows.checked_mul(cols).ok_or(Error::Shape)?;
    if count == 0 || cpu.len() != count || gpu.len() != count {
        return Err(Error::Shape);
    }
    let coordinate = |index| Coordinate {
        row: index / cols,
        col: index % cols,
    };
    let reference: Vec<_> = cpu.iter().copied().map(f64::from).collect();
    let metrics = metal_error::compare(gpu, &reference, None).map_err(|error| match error {
        metal_error::Error::Shape => Error::Shape,
        metal_error::Error::NonFinite(index) => Error::NonFinite(coordinate(index)),
        metal_error::Error::InvalidBounds => unreachable!("comparison uses no bounds"),
    })?;

    let worst_index = gpu
        .iter()
        .zip(&reference)
        .position(|(&actual, &expected)| (f64::from(actual) - expected).abs() == metrics.max_abs)
        .expect("validated nonempty tap has a maximum");
    let first_difference = gpu
        .iter()
        .zip(cpu)
        .position(|(actual, expected)| actual != expected)
        .map(coordinate);

    Ok(Report {
        metrics,
        worst: coordinate(worst_index),
        first_difference,
    })
}
