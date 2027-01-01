# GGUF inspection

`cargo run --locked -- inspect <model-id>` inventories a local model in the [pinned manifest](../experiments/baseline-models.lock). Use `tetanus models list` for IDs and paths. Run `scripts/models verify` to check the pinned hashes before recording results. The inspector opens the manifest path and checks its size on that file handle. It parses the header and tensor directory without decoding weights or launching inference.

## Reading the report

The report shows tab-separated summary fields and tables. `stored_elements` counts parameter slots in the GGUF tensor directory. `tensor_payload_bytes` is storage as encoded, including quantization scales. `non_payload_bytes` accounts for metadata and padding. `fp16_equivalent_tensor_bytes` charges two bytes for every stored element. These weight-only figures leave KV cache, activations, backend reformatting and system overhead to runtime measurements.

Layer numbers come from `blk.<number>.` tensor names. `global` covers the remaining tensors. Component labels follow GGML naming conventions, with unclassified tensors under `other`. Expert counts come from the architecture metadata. `payload_bytes_per_routed_expert` is shown when every routed tensor in the block has three dimensions and its slowest dimension equals the declared expert count. Router, shared expert and routed expert bytes have distinct component rows. `n/a` indicates unavailable metadata or a layout the inspector cannot size per expert.

The reader supports little-endian GGUF v3, with at most 64 MiB of header and 65,536 records per section. Unsupported tensor types and inconsistent descriptors return an error. The tensor table uses absolute offsets from the beginning of the file.

Use `tetanus inspect <model-id> --execution` for the [dense Qwen3 execution inventory](../experiments/engine/layout.md#dense-qwen3-execution-inventory). It adds packed strides, file byte reconciliation and separate logical weight counts for steps with and without a logits request.

## Validation protocol · 2027-01-01

**Hypothesis.** Tensor descriptors suffice to account for every serialized tensor element and payload byte in the six existing manifest files, including mixed quantization. A separate synthetic fixture exercises stacked expert weights. Shape dimensions use GGML storage order, fastest dimension first. For a tensor of shape `d`, elements are `∏dᵢ` and payload bytes are `∏dᵢ / block_elements × block_bytes`. The first dimension must be a whole number of quantization blocks. Aggregate tensor elements include biases and any auxiliary stored tensors. A tied tensor stored once contributes once.

**Controls and metric.** Verify manifest hashes, hold all six artifacts fixed, and compare names, shapes, types, parameter counts and payload byte counts against the installed llama.cpp GGUF tools or their linked GGML type traits. Use synthetic fixtures with hand-computed storage sizes, mixed types and experts for independent confirmation and rejection of malformed input. Inspect every manifest artifact once per implementation or correction, and stop when counts agree exactly and a fixture guards each encountered discrepancy. Report all six aggregates and any discrepancy. No calibration, evaluation cases, randomness or inference are involved.

## Validation results · 2027-01-01

All six `scripts/models verify` checks passed. On the physical M2 (8 GB, macOS 27.3.1), the CLI built with `cargo build --locked` in the default dev profile using Homebrew Rust 1.101.0. Using the GGML 1.4.0 library linked by llama.cpp build 13368 (`7b923e60a`), a local comparison opened the same fixed files with `gguf_init_from_file` and `no_alloc=true`. The name, shape (padded with trailing ones to GGML's four dimensions), type, element count, payload size and absolute offset matched for all 2,723 tensors. The model revisions and hashes are in the [manifest](../experiments/baseline-models.lock). The implementation and results are recorded in the commit that introduced this page. No seeds or timing flags were used.

| Model | Numbered blocks | Tensors | Stored elements | Tensor payload (bytes) | Non-payload bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| qwen3-1.7b | 28 | 311 | 2,031,739,904 | 1,276,487,680 | 5,951,584 |
| qwen3-4b | 36 | 398 | 4,022,468,096 | 2,491,323,904 | 5,957,216 |
| qwen3.5-0.8b | 24 | 320 | 752,393,024 | 521,555,200 | 10,961,920 |
| granite-4.1-3b | 40 | 362 | 3,402,836,480 | 2,095,933,440 | 3,568,224 |
| gemma-4-e2b | 35 | 601 | 4,647,450,147 | 3,090,917,516 | 15,820,756 |
| muse-glimmer-30b | 52 | 731 | 27,854,794,240 | 10,733,259,264 | 13,113,888 |

None of the six files declares routed experts or contains recognized routed-expert tensors. The synthetic `test-moe` fixture exercises the expert reporting and verifies its 1,152 routed bytes and 288 bytes per expert. These are physical storage counts. For example, Gemma's E2B label describes effective parameter scale, while the pinned text GGUF stores over 4.6 billion elements.

## Dense Qwen3 descriptor

`tetanus inspect <model-id> --descriptor` validates dense Qwen3 geometry and
prints the tensor directory indices for globals and all block roles. Layer
numbers follow numerical order even if the directory is reordered. Matrix
dimensions follow GGUF's input-width-first convention. An absent
`output.weight` resolves to the embedding index. The descriptor requires a
positive finite RMS epsilon and a finite RoPE base above one. It supports full
even-width RoPE and equal key/value head widths. Vocabulary size comes from the
embedding matrix. This metadata pass does not interpret tokenizer arrays or
RoPE scaling extensions.
