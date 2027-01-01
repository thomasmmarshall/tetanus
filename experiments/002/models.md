# Study 002 · Candidate artifacts and forward-pass requirements

## Evidence before any transfer

The [candidate lock](candidates.lock) is a review list independent of the baseline fetch list. Each space-delimited row records local ID, converter repository, immutable revision, filename, bytes and LFS SHA-256. On 1 January 2027 the Hugging Face model API at `/api/models/{repository}/revision/{revision}?blobs=true` matched each revision, filename, length, digest and declared base model. The publisher and converter cards list Apache-2.0. The following publisher snapshots identify the configuration reviewed. Converter metadata does not prove which upstream commit supplied the weights.

| Priority | Publisher snapshot | Converter snapshot | Bytes |
|---|---|---|---:|
| 1 | [4B Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | [Unsloth](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) | 2,497,281,120 |
| 1 | [4B Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/tree/768f209d9ea81521153ed38c47d515654e938aea) | [Unsloth](https://huggingface.co/unsloth/Qwen3-4B-Thinking-2507-GGUF/tree/f40adb104d4d44aee52f398b60597c5866a973a3) | 2,497,281,152 |
| 2 | [Original 1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | [ggml-org](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/tree/daeb8e2d528a760970442092f6bf1e55c3b659eb) | 1,282,439,264 |
| 2 | [Original 8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) | [Unsloth](https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/a6adef130ffb23ddaf1a62fec9dced968c9bc482) | 5,027,784,512 |

The first two lock rows reproduce existing pins. No files were fetched or loaded for this inventory. Before use, verify actual length and SHA-256, tokenizer, template and tensor types. Match the quantization recipe or report differences explicitly. The same Q4_K_M label does not prove identical policies. Compare 2507 checkpoints as systems, then the original hybrid models within mode. Size, training, converter and compute remain potential confounds.

## Resource screen

The physical 8 GiB M2 showed about 36 GiB free disk during planning. Recheck before any approved transfer, allowing space for staging and the final file. For one sequence and 4,096 positions, an F16 KV estimate in bytes is 2 × layers × 8 KV heads × 128 coordinates × 2 bytes × 4,096. That is 448 MiB for 28 layers at 1.7B and 576 MiB for 36 layers at either 4B or 8B. The 8B file plus KV alone is about 5.25 GiB, before OS, workspaces, logits or application memory. A file fitting on disk does not establish runnable capacity. Prioritize one 4B checkpoint resident at a time. Defer 8B until a separate memory review.

Queue transfers, preflights and measurements separately. Before each inference including warmups, verify the file and record a system swap-out baseline. Record the final counter on success and abort. Flag any increase and stop the proposed feasibility screen on an increase, invalid counters, pressure or an integrity error. Keep raw diagnostics local. No local timing or ability claim follows from these estimates.

## Engine handoff

Start with the existing [1.7B numerical control](../qwen3-reference/protocol.md). A single input ID 0 at absolute position 0, fresh KV and no template, BOS or padding, must yield 151,936 finite unnormalized next-token logits. Compare with row zero of the independent causal calibration prefix [0, 42, 42]. Then check all three positions against their reference rows under the applicable preregistered numerical tolerance. Stop on mismatch before timing. Optional taps at scored positions are residuals after blocks 0, 13 and 27 and final RMS output. Use Q/K normalization, RoPE and pre-residual attention for localization only. Layer indices belong to this checkpoint.

For synthetic load planning use lengths 64, 256 and 1,024, four siblings per length. At zero-based position i in sibling j (0 through 3), use ID (17i + 3 + offset) mod 10000, offset zero before position 32 and 997j thereafter. Positions are contiguous. These opaque IDs test shapes only. Compare fresh batch-one execution with an explicit same-model fork after exactly 32 shared tokens. Require the same outputs as cold independent cases before assessing reuse. No implicit cross-case cache. Record model setup, prefill and decode separately, wall time, peak footprint and swap deltas.

For candidate scoring, the final prompt position predicts the first suffix token. Teacher-force the rest, including the registered terminator. Sum target logits minus full-vocabulary log-sum-exp at each corresponding position. Reuse only identical verified token prefixes with identical positions and attention state. For free generation retain full logits at every step, count reasoning, boundary and answer costs separately and constrain only the final answer. Neither path receives a gold label or hidden split identifier. Real prompt lengths must come from verified rendered templates before dispatch. These shapes are planning inputs only.
