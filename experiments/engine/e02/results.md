# E02 pinned static reconciliation results

The [registered comparison](protocol.md) completed once with exit code 0. The verified manifest file was Qwen3 1.7B Q4_K_M from `ggml-org/Qwen3-1.7B-GGUF` at revision `daeb8e2d528a760970442092f6bf1e55c3b659eb`, with SHA-256 `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`. The run used commit `6e2f66cfe70e346dc466fd1a4d0323a9750cdcc5`, the locked debug CLI build, and installed GGML 1.4.0 on the physical Apple M2 with macOS 27.3.1 (26C91). The Metal doctor passed separately. There was no random seed.

The execution report matched the independent GGML directory for all 311 stored tensors. The 1,282,439,264-byte file held 1,276,487,680 tensor payload bytes and 5,951,584 bytes across the header, directory, alignment, gaps and trailing space. The vocabulary projection had its own stored tensor, `output.weight`.

| Component | Logical bytes without logits | Logical bytes with logits |
| --- | ---: | ---: |
| Attention | 205,750,272 | 205,750,272 |
| Embeddings | 1,152 | 1,152 |
| Feed-forward | 639,959,040 | 639,959,040 |
| Normalization | 487,424 | 495,616 |
| Output projection | 0 | 255,252,480 |
| Total | 846,197,888 | 1,101,458,560 |

The embedding charge is one packed row and the 255,260,672-byte logits increment includes the vocabulary projection and output norm. KV state is separate at `2 × 28 × 8 × 128 = 57,344` elements per cached token. The file and payload totals agree with the [previous storage validation](../../../docs/model-inspect.md). The feed-forward subtotal agrees with the [earlier layout inventory](../layout.csv).

The result validates static accounting for one pinned artifact. It leaves payload decoding, immutable view lifetimes and numerical binding checks to E06. There was no inference, timing, DRAM traffic measurement, energy measurement or task evaluation.
