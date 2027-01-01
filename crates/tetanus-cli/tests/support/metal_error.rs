//! Compare logical output elements in trace order, excluding storage padding.
//! Callers choose the independent oracle and supply any frozen tolerances.

#[derive(Debug, PartialEq)]
pub struct Bounds {
    pub atol: f64,
    pub rtol: f64,
}

#[derive(Debug, PartialEq)]
pub struct Report {
    pub count: usize,
    pub max_abs: f64,
    pub rms: f64,
    /// Unchecked during calibration. A checked result contains the first bad index, if any.
    pub verdict: Verdict,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Unchecked,
    Pass,
    Mismatch(usize),
}

#[derive(Debug, PartialEq)]
pub enum Error {
    Shape,
    InvalidBounds,
    NonFinite(usize),
}

/// Supply None to collect calibration statistics without a pass/fail decision.
pub fn compare(actual: &[f32], reference: &[f64], bounds: Option<Bounds>) -> Result<Report, Error> {
    if actual.is_empty() || actual.len() != reference.len() {
        return Err(Error::Shape);
    }
    if let Some(b) = &bounds
        && [b.atol, b.rtol].iter().any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(Error::InvalidBounds);
    }
    let mut verdict = match bounds {
        None => Verdict::Unchecked,
        Some(_) => Verdict::Pass,
    };
    let mut max_abs = 0.0_f64;
    for (i, (&candidate, &expected)) in actual.iter().zip(reference).enumerate() {
        let error = (f64::from(candidate) - expected).abs();
        if !error.is_finite() {
            return Err(Error::NonFinite(i));
        }
        max_abs = max_abs.max(error);
        if let Some(b) = &bounds {
            let limit = b.atol + b.rtol * expected.abs();
            if !limit.is_finite() {
                return Err(Error::InvalidBounds);
            }
            if error > limit && verdict == Verdict::Pass {
                verdict = Verdict::Mismatch(i);
            }
        }
    }
    // Normalize before squaring so finite errors near either exponent
    // limit do not overflow or disappear from a single-scale fixture.
    let rms = if max_abs == 0.0 {
        0.0
    } else {
        let squares = actual.iter().zip(reference).map(|(&x, &y)| {
            let scaled = (f64::from(x) - y) / max_abs;
            scaled * scaled
        });
        max_abs * (squares.sum::<f64>() / actual.len() as f64).sqrt()
    };
    Ok(Report {
        count: actual.len(),
        max_abs,
        rms,
        verdict,
    })
}
