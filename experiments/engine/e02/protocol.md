# E02 pinned static reconciliation

**Hypothesis.** The execution inventory agrees exactly with the GGML directory for the manifest-pinned Qwen3 1.7B Q4_K_M. Compare all physical tensor names, shapes, types, absolute offsets, row strides and payload bytes, and reconcile both logical read columns and their component totals. The independent directory comes from the existing Qwen reference's GGML reader with allocation disabled. The comparator reverses the oracle's matrix shape convention and derives logical roles from the pinned graph. It verifies the combined header and alignment size against GGML's aligned data offset.

Require 311 physical tensors, 1,276,487,680 payload bytes and a 1,282,439,264-byte file, as established by the [storage control](../../../docs/model-inspect.md). Require an explicit vocabulary projection and its source name, `output.weight`, in the success JSON. Stop on missing prerequisites, manifest failure, process failure or the first discrepancy. Retain the error locally. Synthetic planted offsets, orientation, alignment, totals and pinned postcondition errors must be detected before requesting a slot. There is no calibration, sealed evaluation, inference, timing or seed.

## Physical Mac queue request

After merge, request one two-minute slot for one sequential manifest hash and two directory reads. Use the exact merged revision and record it with the build flags, macOS release, Apple chip and pinned GGML 1.4.0 library version. Prerequisites are the locally installed `qwen3-1.7b.gguf` manifest file in the original checkout's models directory, Python 3, and the Homebrew GGML base library with the callback API used by the existing oracle. Build the locked CLI ahead of the slot. From the merged checkout root, the exact commands are:

```sh
cargo build --locked --bin tetanus
mkdir -p runs/e02-static
python3 -B experiments/engine/e02/reconcile.py \
  --binary "$PWD/target/debug/tetanus" \
  --ggml /opt/homebrew/opt/ggml/lib/libggml-base.1.4.0.dylib \
  --models "/Users/thomasmarshall/Github Repos/tetanus/models" \
  > runs/e02-static/reconciliation.json 2> runs/e02-static/reconciliation.stderr
```

Use the success JSON only after exit zero. Keep both files local pending artifact review. There are no inference swap-out deltas to report. E06 can consume the stored name, shape, dtype, absolute offset, payload extent, block and row sizes, and the output-to-embedding alias convention from E02. It still needs verified immutable view lifetimes, metadata binding including RoPE and RMS epsilon, and independent block and layer numeric controls.
