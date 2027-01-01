use crate::Error;

/// Eligibility for one draw. IDs have set semantics and may be unsorted.
#[derive(Clone, Copy, Debug)]
pub enum TokenFilter<'a> {
    /// Only these IDs may win, including an explicit answer terminator.
    Allowed(&'a [u32]),
    /// All IDs except these end-of-generation tokens may win.
    ExcludeEog(&'a [u32]),
}

/// Select from one complete vocabulary row, breaking exact ties by lowest ID.
///
/// The caller supplies the full row in token-ID order and owns stopping and
/// tokenization. Only eligible scores must be finite, including losing ones.
pub fn greedy(logits: &[f32], filter: TokenFilter<'_>) -> Result<u32, Error> {
    let vocab = u32::try_from(logits.len()).map_err(|_| Error::Shape)?;
    if vocab == 0 {
        return Err(Error::Shape);
    }
    let (TokenFilter::Allowed(ids) | TokenFilter::ExcludeEog(ids)) = filter;
    if ids.iter().any(|&id| id >= vocab) {
        return Err(Error::Mask);
    }

    let mut best = None;
    let mut consider = |id: u32| {
        let score = logits[id as usize];
        if !score.is_finite() {
            return Err(Error::NonFinite);
        }
        if best.is_none_or(|leader: u32| {
            let current = logits[leader as usize];
            score > current || (score == current && id < leader)
        }) {
            best = Some(id);
        }
        Ok(())
    };
    match filter {
        TokenFilter::Allowed(ids) => ids.iter().copied().try_for_each(consider)?,
        TokenFilter::ExcludeEog(ids) => {
            for id in 0..vocab {
                if !ids.contains(&id) {
                    consider(id)?;
                }
            }
        }
    }
    best.ok_or(Error::Mask)
}
