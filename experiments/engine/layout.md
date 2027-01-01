# E02 · Dense feed-forward layout projections

**Synthetic checks and three verified model inventories passed.** This part of [E02](tasks.md) prepares shapes for [T01 and T02](ternary.md). It does not select neurons, convert weights, establish routing, measure active traffic or estimate throughput.

## Hypothesis and comparison

For each pinned dense Qwen3 or Qwen3.5 text model, the three per-block projections should reconcile with the original directory. Full-width ternary payloads should be smaller than their GGUF counterparts. Narrowing a matrix by one channel may leave its packed size unchanged. Larger groups can cost more despite fewer scales.

Keep the manifest, layer set and source types fixed. Run the original inspector as a control. The layout command shares its bounded directory reader and file-size checks. Verify hashes separately before reporting model figures. No weights are materialised. Use the synthetic tests for development and keep the sealed task set untouched.

## Accounting

For hidden width H and retained width W the gate and up matrices each have W rows of H inputs. Down has H rows of W inputs. GGML lists input width first. The optional positive W applies to all layers and must fit every original layer. Without it, preserve each block's own width. A partial, duplicated, routed or incompatible projection set is outside the supported scope.

For R rows of K inputs, group count B = R × ceil(K/G). Each group stores G/4 two-bit code bytes followed by two little-endian scale bytes, without further alignment. Padding consumes B × G − R × K codes. Compare G = 64 and G = 128. This byte calculation also applies to four-value codes with identical scales and grouping. It cannot distinguish their quality or execution costs.

The denominator is tensor payload only. Retain every other tensor unchanged. Report original and projected bytes separately, including any expansion. Exclude file metadata, inter-tensor alignment, scratch, state, conversion copies and allocator overhead. Comparing a narrowed projection against the original combines two effects. Compare full versus narrow within a group to isolate width.

## Reproduction

Use the repo root and a verified model directory. Repeat the inspection and layout commands for qwen3-4b and qwen3.5-0.8b.

    cargo test --locked -p tetanus-cli layout
    scripts/check
    scripts/models verify
    cargo run --locked -- inspect qwen3-1.7b
    cargo run --locked -- layout qwen3-1.7b
    cargo run --locked -- layout qwen3-1.7b 1024
    cargo run --locked -- layout qwen3-1.7b 1025

Stop at the first mismatch. Check every matrix row against the formula above and compare source totals to [the stored inventory](../../docs/model-inspect.md). Confirm unchanged bytes plus the selected projections recover the source total. Reject partial reports. Record exact revisions, group widths, model digests and aggregate bytes before using any shapes for T02. These deterministic checks have no random seed.

## Results · 2027-01-01

On a physical Apple M2 running macOS 27.3.1, commit `2d5f61efa186a56f16c4591a46e6235d57820966` passed the checks above with Rust 1.101.0 and default Cargo dev and test settings. All six files passed size and SHA-256 verification against the [pinned revisions and digests](https://github.com/thomasmmarshall/tetanus/blob/2d5f61efa186a56f16c4591a46e6235d57820966/experiments/baseline-models.lock). Only the three dense Qwen models entered this comparison.

| Model | H × full W | Source payload bytes | Source MLP bytes | Full G64 MLP bytes | Full G128 MLP bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-1.7b | 2048 × 6144 | 1,276,487,680 | 639,959,040 | 297,271,296 | 280,756,224 |
| qwen3-4b | 2560 × 9728 | 2,491,323,904 | 1,628,467,200 | 756,449,280 | 714,424,320 |
| qwen3.5-0.8b | 1024 × 3584 | 521,555,200 | 159,989,760 | 74,317,824 | 70,189,056 |

The inspector totals matched the stored inventory. An independent calculation checked all 1,584 matrix and group rows against the inspector's names, types, dimensions and source bytes, then recomputed padding, code bytes, scales and totals. The [18 aggregate rows](layout.csv) cover 88 blocks × 3 projections × 3 widths × 2 groups before aggregation. Source MLP plus unchanged bytes recovered each source payload exactly.

G128 used fewer bytes in every comparison. Full width and W = 1024 needed no padding. At W = 1025 each down row needed 127 padding codes for G128 and 63 for G64. The extra padding narrowed the advantage of fewer scales. For qwen3-1.7b the G128 saving fell from 2,752,512 bytes at 1024 to 1,836,800 at 1025. Neither width selected a model or a training layout. Active reads and alias accounting remain open in [E02](tasks.md#e02--which-weights-are-active).
