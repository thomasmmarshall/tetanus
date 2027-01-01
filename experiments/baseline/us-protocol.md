# US models · Phase 1 extension

Frozen before timing on 2027-01-01. Run after all transfers and SHA-256 verification on the same 8 GB M2 with AC power, using the [existing baseline protocol](protocol.md) and llama.cpp build 13368. Synthetic IDs only, no user prompts, calibration or sealed examples.

## Resident workloads

Hypothesis: Granite 4.1 3B and Gemma 4 E2B Q4_K_M can complete pp512 and tg128 with full layer offload. In that order, run the same five warm repetitions per workload, settings, and exclusion criteria as the Qwen series. Record means, sample standard deviations, layer counts and system swap-out page deltas. A change in this system-wide counter flags pressure and does not identify a particular process. Stop the affected process on critical memory pressure, an OS thermal warning or a 5-minute timeout. Do not interpret throughput as task quality.

## Muse capacity probe

The smallest text model at the selected Unsloth revision is 10,746,373,152 bytes at UD-IQ2_XXS, larger than physical memory and Metal's recommended working set. Exclude it from full-residency tests by design. Hypothesis: lazy CPU mapping can complete a small decode within 120 seconds without critical memory pressure. Test one llama-bench tg4 run at depth zero with four threads, memory mapping, lazy loading, no repacking, no warmup and no GPU offload. Record completion, elapsed time, generated tokens per second if available, and swap-out change. End on the first of completion, 120 seconds, critical pressure, thermal warning or 32,768 additional 16 KiB swap-out pages. Include startup in the timeout. Preserve the outcome even on failure. A single out-of-core observation with different precision and execution settings cannot be ranked with warm Metal decode.

All model IDs and revisions are in the [lockfile](../baseline-models.lock). No vision projector, speculative drafting or other auxiliary model is needed for these text workloads.
