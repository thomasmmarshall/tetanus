# Working agreements

- Before each new idea, search the literature, repositories and public discussions including X where accessible. Record search terms, dates, nearest work, differences and access gaps in docs/prior-art.md. Treat novelty as an open question.
- Prefer Rust and Metal. Keep reference implementations independent. Justify assembly or other backend work with profiles and numerical tests.
- Write down the hypothesis, controls, metric and stop condition before measuring. Keep calibration, development and sealed evaluation data separate.
- Update docs/index.md in the same change as each experiment. Include negative results. Keep equations, raw aggregate data, plot source, hardware details, model revision, build flags, commit and seeds together.
- Use small, single-purpose commits. Keep weights, private data, credentials and local traces out of Git. Use synthetic examples. Review public artefacts before publication.
- Shift left. When a bug or preventable issue appears, add the earliest practical regression test, hook, CI check or agent rule in the same change. Run scripts/check before handoff and cargo run --locked -- doctor for Metal changes on a physical Mac. Enable .githooks on new clones after reviewing them. Never substitute hosted VM results for physical GPU measurements.
- Check model downloads against the manifest before timing. Record system swap-out deltas around each inference run and flag increases even if every layer is offloaded. Keep raw diagnostic logs local.
