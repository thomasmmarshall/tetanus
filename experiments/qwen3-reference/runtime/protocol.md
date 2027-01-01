# Qwen3 1.7B · pinned llama.cpp control

Frozen before running the checkpoint, 2027-01-01. The hypothesis is that the Rust and llama.cpp implementations select the same top token at every position of two short inputs. Separately compare one llama.cpp prompt batch with one-token-at-a-time decoding. The independent PyTorch comparison tests the scalar implementation at matched arithmetic. Here quantized runtime kernels can round intermediate activations differently, so these distances are descriptive. A disagreement falsifies exact top-token agreement for the fixture. It does not by itself establish a loader or attention error.

Use the exact [manifest](../../baseline-models.lock) Q4_K_M GGUF in every implementation. Fix calibration IDs to `[0,42,42]` and separate development IDs to `[151935,271,0,271]`. No tokenization, added BOS, chat template, padding, sampling or RNG. Never retune on the development input. For each input run a fresh CPU context per mode, sequence 0 and positions from 0. Compare every vocabulary column at every position. Stop on invalid weights, sizes, IDs, process failure or nonfinite output. No retries for ranking disagreements. No throughput or energy inference.

For a full-batch runtime row x and a candidate row y of length V = 151936, report max |x−y|, RMS = sqrt(sum((x−y)²)/V), top-1 equality, top-five intersection size and the full-batch difference between its two largest logits. Resolve equal values by ascending vocabulary index. Raw rows remain local. Record system swap-out deltas for all four processes including startup, flagging every increase.

The C adapter calls the installed llama.cpp C API directly because the CLI does not export this complete matrix through the existing harness. It contains no Tetanus arithmetic. Use trusted Homebrew llama.cpp 1.2.0 build 13368 (7b923e60a), GGML 1.4.0 and their matching development files. The Python driver checks package versions, compiles the adapter with Apple clang `-std=c11 -O2 -Wall -Wextra -Werror` in a private temporary directory and verifies model size and SHA-256 before each process. It passes the verified open file to the C API on stdin. The reader checks token IDs, mode, native byte order and payload digest before comparing each saved matrix. CPU configuration uses one thread, mmap, zero GPU layers, KQV and operation offload disabled, flash attention off, F32 K/V and requested context, batch and microbatch sizes 128 (context padded to 256). There is no custom model download. Run from the root with the same model directory as the Rust runner, using a new ignored output directory.

```sh
mkdir -p runs
python3 -B experiments/qwen3-reference/runtime/test_control.py
python3 -B experiments/qwen3-reference/runtime/control.py runs/runtime > runs/loads.jsonl 2> runs/runtime.log
python3 -B experiments/qwen3-reference/runtime/control.py runs/runtime --compare runs/qwen3-reference > runs/agreement.json
```

The initial calibration process stopped before inference at Metal command queue creation, with zero swap-out delta. Zero GPU layers still allowed backend initialization. Before collecting any rows, restrict the offload device list to empty and restart in a fresh directory with the original IDs and metrics. As a native regression check, verify that the captured stderr contains no Metal context allocation. Hosted tests cannot exercise this Mac backend.
