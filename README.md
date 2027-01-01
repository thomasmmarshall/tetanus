# Tetanus

*An unfortunate consequence of combining Rust and Metal.*

How small can a language model become while still working out what to look up, using evidence correctly and noticing when a task is impossible?

Tetanus is a research project for an 8 GB Apple M2. Our first application is reconciling invoices against orders, receipts and changing purchasing rules. A correct answer requires the right decision, amount and source records.

**Status** · Study design and worked examples. No model measurements yet.

## Three questions

1. **Inference.** How few bytes must cross from storage into RAM, and from RAM into compute, for each correct decision?
2. **Representation.** Which weights deserve high precision? Can we fetch refinements only when the answer depends on them?
3. **Capability extraction.** Can structured pruning separate factual recall from the ability to reason over supplied evidence? Can a smaller student learn that behaviour independently?

Start with the [research log](docs/index.md), [prior work](docs/prior-art.md) and [first experiment](experiments/001/protocol.md). The intended implementation is Rust and Metal. Use existing engines as controls. Optimise lower down when profiles show why.

The long-term target is 100× more correct decisions per joule at matched quality. Always report the reference system, task distribution, model changes and total cost of tools alongside any speedup.
