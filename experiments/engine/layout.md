# E02 · Dense feed-forward layout projections

**Synthetic checks passed. Real model validation pending.** This part of [E02](tasks.md) prepares shapes for [T01 and T02](ternary.md). It does not select neurons, convert weights, establish routing, measure active traffic or estimate throughput.

## Hypothesis and comparison

For each pinned dense Qwen3 or Qwen3.5 text model, the three per-block projections should reconcile with the original directory. Full-width ternary payloads should be smaller than their GGUF counterparts. Narrowing a matrix by one channel may leave its packed size unchanged. Larger groups can cost more despite fewer scales.

Keep the manifest, layer set and source types fixed. Run the original inspector as a control. The layout command shares its bounded directory reader and file-size checks. Verify hashes separately before reporting model figures. No weights are materialised. Use the synthetic tests for development and keep the sealed task set untouched.

## Accounting

For hidden width H and retained width W the gate and up matrices each have W rows of H inputs. Down has H rows of W inputs. GGML lists input width first. The optional positive W applies to all layers and must fit every original layer. Without it, preserve each block's own width. A partial, duplicated, routed or incompatible projection set is outside the supported scope.

For R rows of K inputs, group count B = R × ceil(K/G). Each group stores G/4 two-bit code bytes followed by two little-endian scale bytes, without further alignment. Padding consumes B × G − R × K codes. Compare G = 64 and G = 128. This byte calculation also applies to four-value codes with identical scales and grouping. It cannot distinguish their quality or execution costs.

The denominator is tensor payload only. Retain every other tensor unchanged. Report original and projected bytes separately, including any expansion. Exclude file metadata, inter-tensor alignment, scratch, state, conversion copies and allocator overhead. Comparing a narrowed projection against the original combines two effects. Compare full versus narrow within a group to isolate width.

## Queued commands

Use the repo root and a verified model directory. Repeat the inspection and layout commands for qwen3-4b and qwen3.5-0.8b.

    cargo test --locked -p tetanus-cli layout
    scripts/check
    scripts/models verify
    cargo run --locked -- inspect qwen3-1.7b
    cargo run --locked -- layout qwen3-1.7b
    cargo run --locked -- layout qwen3-1.7b 1024
    cargo run --locked -- layout qwen3-1.7b 1025

Stop at the first mismatch. Check every matrix row against the formula above and compare source totals to [the stored inventory](../../docs/model-inspect.md). Confirm unchanged bytes plus the selected projections recover the source total. Reject partial reports. Record exact revisions, group widths, model digests and aggregate bytes before using any shapes for T02. These deterministic checks have no random seed.
