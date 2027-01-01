# Prior work · 2027-01-01

## Phase-scoped memory writer · 2027-01-01

Searched “Perfetto clock snapshots correlate timestamps trace process monotonic counter memory stats sample duration”, “site:github.com phase JSONL telemetry process RSS monotonic memory timestamp benchmark” and “site:x.com perfetto memory counter clock snapshot tracing profiling”. [Perfetto clock snapshots](https://perfetto.dev/docs/concepts/clock-sync) align separate clock domains. Its [counter and slice tracks](https://perfetto.dev/docs/analysis/perfetto-sql-getting-started) represent samples and intervals. The phase-v1 writer brackets each sequential host and device snapshot with writer-relative monotonic timestamps and flushes a local JSONL row before deciding whether captured telemetry requires stopping. The intervals remain local to the worker's clock and have no cross-process alignment. Indexed X returned no directly relevant result. Direct X search was unavailable. Novelty remains open.

## Phase-v1 final-row failure controls · 2027-01-01

Searched “fault injection final telemetry sample process completion tests finalization record error test logs software fault injection final write”, “site:github.com telemetry final flush test failure exporter forceflush opentelemetry SDK” and “site:x.com opentelemetry final span shutdown flush error telemetry test”. The [OpenTelemetry metrics SDK](https://github.com/open-telemetry/opentelemetry-specification/blob/main/specification/metrics/sdk.md) surfaces failures from a final flush, and an [SDK discussion](https://github.com/open-telemetry/opentelemetry-python/issues/5020) evaluates how to communicate flush status. The phase-v1 control injects a fault on the last of 23 sample rows and asserts that a structurally complete local receipt can still accompany a worker error. Indexed X yielded no directly relevant result. Direct X search was unavailable. Novelty remains open.

## E10 chunked allocation lifetimes · 2027-01-01

Searched `arxiv Sarathi chunked prefill KV cache partition memory github vllm chunked prefill activation memory`, `github vllm discussions chunked prefill peak activation memory cache logits`, and `site:x.com chunked prefill activation memory KV cache Sarathi vLLM`. [Sarathi](https://arxiv.org/abs/2308.16369) splits prefill and preallocates KV capacity. [vLLM's configuration documentation](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md) covers prefill chunking and scheduler limits. The repository discussion search surfaced the configuration guide rather than a directly relevant snapshot-lifetime discussion. This ledger keeps a fixed three-position arena and accounts for host copies used to validate the retained prefix between chunks. Indexed X had no directly relevant result and native search was unavailable. Novelty remains open.

## Phase-v1 receipt reduction · 2027-01-01

Searched `MLPerf power synchronization measurement telemetry phase timestamps SPEC peak memory boundaries github process memory phase sampling` and `site:x.com phase memory profiling process footprint Metal timestamp telemetry Apple Silicon`. The [MLPerf Inference measurement policy](https://github.com/mlcommons/inference_policies/blob/master/power_measurement.adoc) aligns independently recorded measurement windows with workload timestamps. This report instead checks externally pinned identity fields and reconciles cumulative memory telemetry over a fixed offline sequence of boundaries. Indexed X results had no close match and native X search was inaccessible. Novelty remains open.

## Paired projection receipt audit · 2027-01-01

Searched `MLPerf benchmark sequential paired run counter reconciliation setup teardown intervals shared system swap timestamp SPEC GitHub` and `site:x.com paired benchmark memory swap counter setup teardown telemetry`. [MLPerf submission rules](https://github.com/mlcommons/policies/blob/master/submission_rules.adoc) discuss reproducible setup and execution records. Its [training rules](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc) address run ordering and contiguous measurement intervals. Here a common supervisor clock establishes worker order while absolute swap counters reconcile two worker-local phase receipts and the intervening gap. No close indexed X result surfaced and native search was unavailable. Novelty remains open.

## Three-step greedy rollout receipts · 2027-01-01

Searched `site:arxiv.org greedy autoregressive exact outputs speculative decoding Leviathan`, `site:github.com huggingface transformers greedy decoding next_token_logits argmax generation utils`, `site:discuss.huggingface.co logits forward vs generate different greedy` and `site:x.com greedy generation prefix logits inference difference`. [Leviathan et al.](https://arxiv.org/abs/2211.17192) study distribution-preserving speculative decoding. [Transformers generation](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/utils.py) feeds selected tokens into subsequent steps. [Forward versus generation discussion](https://discuss.huggingface.co/t/what-is-the-difference-between-forward-and-generate/10235) highlights the difference between one pass and a loop. Here the existing phase receipt gets a distinct three-step schedule contract to prevent replaying a fixed-input control as a dynamic rollout. It does not certify which tokens were used. Indexed X returned no direct result and authenticated search was unavailable. Novelty remains open.

## Prospective Mac memory and phase telemetry · 2027-01-01

Searched `macOS vm_stat swapouts cumulative pages xnu HOST_VM_INFO64 swapouts GitHub Apple DISPATCH memory pressure critical`, `Prometheus node exporter darwin vm_stat swapout pages counter memory pressure github`, `Linux PSI pressure stall information monitor threshold memory workload systemd oomd docs`, `arxiv MLPerf inference benchmark reproducibility phase telemetry measurement timestamps warmup validation`, `site:github.com phys_footprint proc_pid_rusage ri_lifetime_max_phys_footprint macOS`, `site:developer.apple.com currentAllocatedSize Metal allocated resources bytes`, `JSON Lines newline delimited JSON NDJSON strict parsing spec monotonically timestamp performance telemetry GitHub OpenTelemetry events` and `site:x.com "vm_stat" "Swapouts" Mac memory swap`. Indexed X yielded no relevant post. Direct X search was unavailable.

[Apple's VM guide](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/ManagingMemory/Articles/VMPages.html), [XNU pressure notifications](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus_notify.md) and the [Darwin exporter](https://github.com/prometheus/node_exporter/blob/master/collector/meminfo_darwin.go) inform host counters. [Linux PSI](https://www.kernel.org/doc/html/latest/accounting/psi.html) uses windowed thresholds for a different signal. [Local inference discussion](https://github.com/yibie/strata-mlx/issues/6) distinguishes swap occupancy and outflow. [MLPerf Inference](https://arxiv.org/abs/1911.02549) separates scheduling and verification. [Metal allocation](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize), [process peak accounting](https://github.com/Liquid4All/pipette-mgmt/blob/main/docs/methodology/peak-memory-macos.md), [NDJSON](https://github.com/ndjson/ndjson-spec) and [framing discussion](https://github.com/wardi/jsonlines/issues/22) inform separate phase records. Our class-specific stops, conservative irregular-sample window and ordered E10 lifetime boundaries are local design choices. These sources do not validate our numeric limits. Novelty remains open.

## Offline HostProbe receipt replay · 2027-01-01

Searched for `deterministic runtime verification offline trace replay monitor missing observations incomplete traces RV LTL3 paper`, `Prometheus counter reset offline sample gaps temporal monitor trace replay GitHub runtime verification`, and `site:x.com "vm_stat" "swapouts" trace monitor macOS`. [Uncertainty in runtime verification](https://www.sciencedirect.com/science/article/pii/S1574013723000618) and [partial timed streams](https://arxiv.org/abs/1907.07761) distinguish recorded evidence from unobserved behavior. [Stream Runtime Verification](https://stream-runtime-verification.github.io/) covers offline evaluation and efficient online monitors. [Prometheus counter conventions](https://github.com/prometheus/docs/blob/main/docs/instrumenting/writing_clientlibs.md) recognize counter resets. This replay reconciles Tetanus-specific raw receipt pairs and checks fixed operational thresholds with full recorded history. It makes no inference about missing polls or unobserved events. Indexed X searches found no relevant posts and direct X search was inaccessible. Novelty remains open.

## Adjacent swap-out rates · 2027-01-01

Searched `Prometheus rate irate last two counter samples extrapolation reset official functions`, `OpenTelemetry metrics cumulative delta monotonic counter reset gap timestamp specification rate` and `site:x.com swap out rate vm_stat macOS memory benchmark cumulative`. [Prometheus irate](https://prometheus.io/docs/prometheus/latest/querying/functions/#irate) uses the last two samples and adjusts for resets. [OpenTelemetry counter guidelines](https://opentelemetry.io/docs/specs/otel/metrics/supplementary-guidelines/) explain how interval counts follow from differences of cumulative observations. Host replay reports the integer numerator and duration for each comparable adjacent receipt pair without extrapolation, reset adjustment or interpolation. Indexed X searches did not surface a relevant post. Direct X search was inaccessible in the earlier HostProbe search. Novelty remains open.

## Pinned attention discrepancy replay · 2027-01-01

Searched “attention output differences decompose softmax weights value perturbation quantization attention numerical error frozen keys queries values cache”, “site:github.com attention reference causal grouped query kv cache compare float64 softmax torch test” and “site:x.com attention key value cache rounding softmax numerical diagnostic fixed values”. [DeCo-Attention](https://borowiecki.dev/pdf/2611.32035#page=3) distinguishes attention-path error sources. [KV-cache quantization analysis](https://borowiecki.dev/pdf/2612.38796#page=1) separates key effects on scores from value effects in aggregation. [FlashInfer's GQA tests](https://github.com/flashinfer-ai/flashinfer/blob/main/tests/attention/test_hopper_fp8_attention.py) compare grouped attention against a reference. The pinned diagnostic uses existing capture data in a symmetric F64 contrast and reports a separate native arithmetic residual. Indexed X yielded no directly relevant result. Direct X search was unavailable. Novelty remains open.

## E10 all-layer high-water reconciliation · 2027-01-01

Searched `GPU memory peak allocation live ranges KV cache logits staging LLM FlashAttention arxiv vLLM github memory profiling discussion` and `site:x.com vLLM KV cache peak activation memory profiling logits`. [vAttention](https://www.microsoft.com/en-us/research/uploads/prodnew/2024/05/vattention_arxiv24.pdf) separates KV demand and capacity. The [vLLM GPU worker](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu_worker.py) profiles worker memory before choosing a cache budget. The [Apron write-up](https://huggingface.co/blog/VladRyzhkov/will-it-boot-vllm-gpu-memory) discusses replaying allocator history to attribute peak live bytes. The E10 host check reconciles a fixed three-position arena and separates the arena reservation from host-side capture, without observing an allocator or running inference. Indexed X found no directly relevant result. Direct X search was unavailable. Novelty remains open.

## Study 002 tied 4B tensor ownership · 2027-01-01

Searched `tied embeddings Press Wolf 2017 weight tying input output language models arxiv`, `llama.cpp tied token_embd output weight mmap Metal no copy duplicate GitHub Qwen3`, `site:github.com/ikawrakow/ik_llama.cpp 2976 Do not duplicate tok_embd when not necessary`, `site:github.com/ggml-org/llama.cpp discussions Metal mmap CPU_Mapped tied embedding overlap Qwen3`, `site:x.com llama.cpp tied embeddings GGUF output tensor Metal mmap weight tying Qwen3` and `site:x.com "llama.cpp" "CPU_Mapped" "token_embd"`. [Press and Wolf](https://aclanthology.org/E17-2025/) study training-time weight tying. [ik_llama.cpp #2976](https://github.com/ikawrakow/ik_llama.cpp/pull/2976) shares a tied tensor under compatible backend placement. [vLLM Metal](https://github.com/vllm-project/vllm-metal/blob/main/docs/gguf.md) preserves explicit output weights even for tied models when a GGUF stores a distinct output encoding. The [llama.cpp mmap discussion](https://github.com/ggml-org/llama.cpp/discussions/29347) and [Metal span issue](https://github.com/ggml-org/llama.cpp/issues/29465) describe shared file backing and enclosing spans. This audit applies those distinctions to Tetanus's future Qwen3 4B binding and the existing study's rounded mapping totals. No relevant indexed X results surfaced and authenticated X search was unavailable. Apple's API reference returned a JavaScript shell, so we relied on the pinned Metal source for backend behavior. Novelty remains open.

## Study 002 file-backed map accounting · 2027-01-01

Searched `macOS vmmap mapped file virtual size resident size file offsets repeated mmap dedup accounting man proc smaps GitHub overlapping intervals`, `site:arxiv.org memory mapping shared pages physical memory proportional set size PSS virtual memory accounting` and `site:x.com macOS vmmap double count mapped files resident memory`. Apple's [vmmap guide](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/ManagingMemory/Articles/VMPages.html) distinguishes virtual reservations from loaded pages. [XNU map entries](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/vm/vm_map_xnu.h) retain object offsets and distinguish I/O Kit accounting. [Memory Analysis of macOS Page Queues](https://www.sciencedirect.com/science/article/pii/S2666281720302535) explains lookup by object and offset. The [macOS footprint manual](https://man.freebsd.org/cgi/man.cgi?manpath=macOS+13.6.5&query=footprint&sektion=1) describes kernel ledger and unmapped objects. This study counts exact synthetic file intervals and computes conditional bounds from existing rounded totals. It does not inspect or infer physical pages. No useful indexed X result surfaced. Native X coverage was unavailable. Novelty remains open.

## Activation summary transport · 2027-01-01

Searched `activation statistics GPU reduce before CPU readback observer activation quantization PyTorch aminmax github issue`, `online activation statistics GPU streaming reduction Welford activation memory roofline flashattention IO arxiv` and `site:x.com GPU activation statistics reduction CPU readback Metal GPU buffer`. [FlashAttention](https://arxiv.org/abs/2205.14135) models memory traffic for tiled attention. [PPQ's observer](https://github.com/OpenPPL/ppq/blob/master/ppq/quantization/observer/range.py) reduces GPU activations to histograms before moving the summary to the CPU. [LLM Compressor](https://github.com/vllm-project/llm-compressor/blob/main/docs/guides/observers.md) synchronizes reduced activation statistics across ranks, and [PyTorch issue #172082](https://github.com/pytorch/pytorch/issues/172082) discusses GPU calibration encountering CPU observer state. This fixture compares padded and valid-only captures against equal-prompt channel means and counts simultaneous intermediate buffers and logical output payload separately. Indexed X found no directly relevant match and direct X search was unavailable. Novelty remains open.

## Pinned Qwen3 weight binding · 2027-01-01

Searched `site:arxiv.org Qwen3 technical report`, `site:github.com ggml llama.cpp qwen3 output tensor token_embd` and `site:x.com Qwen3 gguf output.weight tied embedding`. The [Qwen3 report](https://arxiv.org/abs/2505.09388) describes the model family. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp) provides the closest model binding. This adapter narrows the existing E02 inventory to one pinned geometry and requires separate Q6_K output and Q4_K embedding sources. No relevant indexed X discussion surfaced. Direct X search was unavailable. Novelty remains open.

## Combined-tree validation · 2027-01-01

Searched `GitHub actions pull request synthetic merge commit strict branch protection stale checks combined merge race merge queue github discussion`, `site:arxiv.org speculative continuous integration merge queue software changes test merge build premerge speculative batching`, `site:github.com merge queue bors speculative parallel integration test merge train GitHub`, `Uber SubmitQueue multi repository speculative continuous integration merge queue paper ACM SubmitQueue` and `site:x.com github merge queue stale branch protection required checks merge race`. [GitHub documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) describes strict and loose required checks. [Bors](https://github.com/bors-ng/bors-ng) and [SubmitQueue](https://github.com/uber/submitqueue) validate prospective merged states. A [GitHub discussion](https://github.com/orgs/community/discussions/75568) documents a related stale-check concern. The local procedure only checks specifically identified interactions and supplies no merge-time guarantee. No directly applicable indexed paper or X post surfaced. Native X search was inaccessible. Novelty remains open.

## Arm collection and meter qualification · 2027-01-01

Searched `site:arxiv.org MLPerf Power inference measurement synchronization accuracy`, `site:github.com mlcommons power timestamps server synchronization PTD`, `site:reddit.com power meter sampling rate short workload power measurement` and `site:x.com MLPerf energy meter sampling interval inference`. [MLPerf Power](https://arxiv.org/abs/2410.12032) and its [measurement policy](https://github.com/mlcommons/inference_policies/blob/master/power_measurement.adoc) address system boundaries and synchronized collection. [Meter sampling discussion](https://www.reddit.com/r/ElectricalEngineering/comments/17h1moo) considers cumulative readings and integration resolution. E00 couples per-request replay and pressure checks with a separate cumulative-meter uncertainty screen. No relevant indexed X result surfaced. Native X search was unavailable. Novelty remains open.

## Forced-input llama.cpp benchmark control · 2027-01-01

Searched `llama.cpp simple.cpp llama_decode logits batch last token forced decode benchmark llama-bench GitHub arxiv inference latency` and `site:x.com llama.cpp llama-bench forced decode token argmax prompt prefill benchmark`. The [llama.cpp simple example](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple/simple.cpp) requests the last prompt logits and samples tokens. [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) separates prompt processing and generation timing and excludes sampling. This paired control uses identical caller-supplied input IDs and includes synchronized full-vocabulary raw argmax in each timed phase. Indexed X returned no close match and native search was unavailable. Novelty remains open.

## Synthetic tap comparison · 2027-01-01

Searched `arxiv activation cache streaming summary statistics large language models activation memory NNsight`, `site:github.com transformer_lens activation cache hooks memory selective capture`, `site:discuss.pytorch.org forward hook activation memory cpu transfer` and `site:x.com activation cache transformer lens memory reduction hooks`. [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens/blob/main/docs/source/content/hook_system.md) and [NNsight](https://nnsight.net/tutorials/tutorials/engineering/activation_caching/) support activation capture. [PyTorch discussion](https://discuss.pytorch.org/t/forward-hook-cuda-out-of-memory-despite-detach-gc-collect-and-cuda-empty-cache/174343/3) covers retained activations. [KV-activation caching](https://arxiv.org/abs/2501.01792) studies inference reuse. Here synthetic forwards compare equal-prompt reductions at identical callback positions with explicit tile storage. Indexed X returned no relevant result and native search was unavailable. Novelty remains open.

## Research forward pass · 2027-01-01

Searched `site:arxiv.org activation pruning LLM Wanda FLAP channel activations`, `site:github.com ggml-org llama.cpp llama_batch logits outputs eval callback`, `site:github.com ggml-org llama.cpp discussions prefix cache batch logits precision reproducibility` and `site:x.com llama.cpp logits prefix cache reproducibility`. [Wanda](https://arxiv.org/abs/2306.11695) uses activation and weight information for pruning. The [llama.cpp batch example](https://github.com/ggml-org/llama.cpp/blob/master/examples/batched/batched.cpp) and [server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) cover batched decoding and cache behavior. We need position-labelled intermediate rows for mask validation and exact case-level replay before comparing throughput. The discussion query surfaced documentation rather than a directly relevant thread. No relevant indexed X result surfaced. Native X was unavailable. Novelty remains open.

## Paired CLI replay · 2027-01-01

Searched “Kalibera Jones rigorous benchmarking randomization paired speedup ratios”, “site:github.com ggml llama-bench repetitions discussion warmup” and “site:x.com llama-bench warmup repetitions”. [Kalibera and Jones](https://kar.kent.ac.uk/33611/) discuss variation across repetitions. [llama-bench](https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench) and [discussion 20896](https://github.com/ggml-org/llama.cpp/discussions/20896) address warmup and repeats. We pair fresh processes with fixed feedback inputs and use rank bounds on paired ratios. No relevant indexed X result, direct X unavailable. Novelty open.

## Identical-control calibration · 2027-01-01

Searched `Kalibera Jones rigorous benchmarking bootstrap execution time`, `site:github.com benchmark paired bootstrap interleaving google benchmark`, `site:news.ycombinator.com benchmarking noise running benchmarks` and `site:x.com benchmarking noise interleaving paired benchmarks`. [Kalibera and Jones](https://evaluate.inf.usi.ch/node/364.html) discuss repeated executions and uncertainty. [Google Benchmark](https://github.com/google/benchmark/blob/main/docs/random_interleaving.md) interleaves repetitions. [Public discussion](https://news.ycombinator.com/item?id=49967427) describes round-robin controls under changing load. E00 applies balanced paired orders and a two-sided noise screen to fixed replay workloads with per-request swap flags. No relevant indexed X result surfaced. Native X was unavailable. Novelty remains open.

## Native CLI conversation and forced replay · 2027-01-01

Searched “site:github.com llama.cpp simple-chat chat template messages sampler”, “site:github.com llama.cpp discussions prompt cache chat history multi turn”, “site:arxiv.org LLM inference benchmarking time first token decode latency” and “site:x.com llama.cpp prompt processing chat benchmarking”. No useful indexed X results or direct X access. The [simple chat example](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple-chat/simple-chat.cpp) and [context discussion](https://github.com/ggml-org/llama.cpp/discussions/2110) cover templating and retaining state. Here the Rust CLI re-renders turn history for a fresh Metal cache and exposes a separate forced suffix with raw winner telemetry to keep benchmark inputs identical. No novelty claim.

## Greedy feedback against cold prefixes · 2027-01-01

Searched “autoregressive greedy decoding cached KV versus recompute full prefix inference parity transformers github discussions”, “site:arxiv.org greedy decoding kv cache recomputation inference”, “site:discuss.huggingface.co cache logits different use_cache greedy” and “site:x.com greedy decoding cache numerical parity”. No useful indexed X results and no native X search access.

[KV recomputation work](https://arxiv.org/abs/2603.19664) compares greedy outputs with and without caching. [Transformers generation tests](https://github.com/huggingface/transformers/blob/main/tests/generation/test_utils.py) compare decoding paths, and [a public cache discussion](https://discuss.huggingface.co/t/why-if-use-cache-in-gpt2-model-from-transformers-the-logits-are-different-if-i-do-a-forward-pass-from-scratch/59702) reports different logits. Here the [three-draw control](../experiments/qwen3-reference/greedy-rollout.md) checks a packed Metal feedback path against independently frozen F64 prefixes, stopping before a divergent append. No novelty claim.

## Observing Metal schedule lifetimes · 2027-01-01

Searched “site:developer.apple.com MTLDevice currentAllocatedSize memory autorelease command buffer”, “site:github.com MLX Metal cache memory footprint autorelease pool discussion inference”, “site:github.com/ml-explore/mlx/discussions memory cache clear metal allocation inference”, “arxiv large language model inference Apple Silicon memory pressure swap unified memory” and “site:x.com macOS Metal inference swap memory pressure footprint”. No useful indexed X results. Native X coverage unavailable.

[Apple's allocation counter](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize?language=objc), [MLX memory accounting](https://github.com/ml-explore/mlx/blob/main/mlx/memory.h) and [Apple Silicon profiling](https://arxiv.org/abs/2508.08531) inform the distinction between resource allocation, cache management and host pressure. The [sequence observation](../experiments/qwen3-reference/sequence-observation.md) samples fixed ownership boundaries alongside an exact partition comparison before changing any pooling behavior. It cannot identify surviving objects or attribute system swap. Novelty remains open.

## Full-stack Metal control · 2027-01-01

Searched “arxiv LLM inference memory reuse activations KV cache PagedAttention”, “site:github.com/ggml-org/llama.cpp Metal compute graph reuse buffers memory discussion”, “site:github.com/ggml-org/llama.cpp/discussions Metal compute buffer size allocation” and “site:x.com llama.cpp activation buffer reuse Metal KV”. No relevant indexed X result surfaced. [PagedAttention](https://arxiv.org/abs/2309.06180) manages KV allocation across requests. [llama.cpp issue 6861](https://github.com/ggml-org/llama.cpp/issues/6861) discusses a Metal buffer validation failure. This control checks named spans before submission and retained guard regions after a single fixed-capacity evaluation, with archived CPU and F64 comparisons. Novelty remains open.

## Borrowed rollout logit row · 2027-01-01

Searched “Rust bytemuck try_cast_slice alignment f32 no copy slice github”, “site:github.com ggml llama get logits ith output tensor contiguous float position pointer” and “site:x.com rust bytemuck zero copy alignment slice”. [Bytemuck slice casts](https://docs.rs/crate/bytemuck/latest/source/src/internal.rs) check alignment and size before borrowing the same storage. [llama.cpp's logit API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) exposes a selected contiguous output row. The rollout helper applies those ideas to the pinned three-position arena and rejects finite, shape-compatible rows with the wrong positional span. Indexed X yielded no directly relevant result. Direct X search was unavailable. Novelty remains open.

## Pinned sequence comparison · 2027-01-01

Searched “arxiv chunked prefill Sarathi splitwise”, “Qwen3 cached prefill chunking equivalence logits llama.cpp GitHub discussions KV cache positions”, “site:github.com/ggml-org/llama.cpp/discussions batch size logits differences reproducibility” and “site:x.com chunked prefill logits equivalence KV cache”. No useful indexed X result surfaced. [Sarathi](https://arxiv.org/abs/2308.16369) partitions prefills for scheduling. [llama.cpp discussion 6328](https://github.com/ggml-org/llama.cpp/discussions/6328) distinguishes batch and microbatch limits. We extend the repository’s synthetic partition check to separate CPU and Metal paths over pinned weights with nine internal taps at every position. Novelty remains open.

## Last-position logits with inactive-slot validation · 2027-01-01

Searched “site:github.com huggingface transformers qwen3 modeling_qwen3 logits_to_keep last tokens compute only logits”, “site:arxiv.org LLM prefill last token only logits skip output vocabulary projection” and “site:x.com Qwen3 last token logits prefill logits_to_keep”. [Transformers Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) slices hidden rows before projecting logits, and its [generation tests](https://github.com/huggingface/transformers/blob/main/tests/generation/test_utils.py) compare last-token logits against the full output. The Tetanus readback checks that inactive earlier slots retain byte poison and returns one finite last-position row while preserving the full residual and final-norm taps. No relevant indexed X result surfaced. Direct X search was unavailable. Novelty remains open.

## Joined first block · 2027-01-01

Searched “arxiv Qwen3 technical report GQA”, “llama.cpp test backend ops compare CPU Metal intermediate tensors GGML github discussion”, “site:github.com/ggml-org/llama.cpp/issues Metal numerical differences CPU logits” and “site:x.com llama.cpp Metal CPU compare intermediate tensors”. No relevant indexed X post surfaced. The [Qwen3 report](https://arxiv.org/abs/2505.09388) describes the model family. [Backend operation tests](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-backend-ops.cpp) compare operators and [GGML discussion 1063](https://github.com/ggml-org/ggml/discussions/1063) concerns cross-implementation logit disagreement. Here we localize differences at nine named boundaries within one real packed block, including independent values before cache rounding. Novelty remains open.

## Physical first-token capture · 2027-01-01

Searched `llama.cpp logit trace validation compare first token GGUF CPU backend discussion eval callback vm_stat macOS swap reproducibility` and `site:x.com llama.cpp GGUF logits parity first token`. The [llama.cpp debugging guide](https://factory.com/open-source-wikis/llama-cpp?page=how-to-contribute%2Fdebugging.md) describes collecting logits and identifying invalid rows. The existing [Tetanus GGUF parity harness](../experiments/qwen3-reference/run_gguf.py) is the closest control for raw trace shape and swap accounting. Here one explicitly released first-token capture retains model and executable provenance and compares across precision only for localization. No relevant indexed X result surfaced, and native X coverage was unavailable. Novelty remains open.

## E04 parity controls · 2027-01-01

Searched `Qwen3 Hugging Face modeling qwen3 rotate_half repeat_kv PyTorch assert_close mutation testing transpose rotary position grouped query attention`, `site:github.com ggml llama.cpp test-backend-ops rope gqa numerical tolerance` and `site:x.com LLM parity rotary grouped query attention transpose testing tolerance`. The [Qwen3 technical report](https://arxiv.org/abs/2505.09388) establishes the architectural context. [Transformers Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) provides the RoPE and KV replication conventions. [llama.cpp RoPE tests](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-rope.cpp) and [backend validation discussion](https://github.com/ggml-org/llama.cpp/discussions/6345) cover operator and backend comparisons. E04 checks whether explicitly wrong but shape-compatible traces are rejected and localized at intermediate stages. No relevant indexed X result surfaced. Direct X search coverage was unavailable. Novelty remains open.

## E04 cached replay · 2027-01-01

Searched `LLM cached decoding full sequence equivalence chunked prefill Huggingface cache position llama.cpp github discussion arxiv sarathi site:github.com OR site:arxiv.org` and `site:x.com chunked prefill cache position parity llama.cpp`. [Sarathi](https://arxiv.org/abs/2308.16369) studies chunked prefill scheduling. [Transformers' batching post](https://github.com/huggingface/blog/blob/main/continuous_batching.md) explains incremental reuse, and [llama.cpp discussion #15958](https://github.com/ggml-org/llama.cpp/discussions/15958) covers chunked batches and position handling. This change checks identical intermediate and final rows on one invented GGUF using a bounded layer-streaming reference. No relevant indexed X result surfaced and native X search was unavailable. Novelty remains open.

## E06 dense Qwen3 descriptor · 2027-01-01

Searched `Qwen3 GGUF metadata tensor names shape validation llama.cpp qwen3 model loader HuggingFace technical report` and `site:x.com Qwen3 GGUF tensor metadata shape validation rope`. The [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) defines tensor directory orientation. [Qwen3 conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py) and [Qwen3's llama.cpp guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md) describe the deployment path. A [public loader discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/357) shows related model metadata in a different MoE variant. This descriptor reuses E02 shape and role validation and exposes a stable mapping to local packed views. No relevant indexed X result surfaced and native X was unavailable. Novelty remains open.

## First-token F32 operators · 2027-01-01

Searched `Qwen3 GQA single token softmax attention Q K RMSNorm position zero RoPE huggingface source GQA RoFormer arxiv` and `site:x.com Qwen3 QK norm grouped query attention first token`. [RoFormer](https://arxiv.org/abs/2104.09864) defines rotational position encoding. [GQA](https://arxiv.org/abs/2305.13245) shares each KV head within a query group, and the [ARENA Qwen3 exercises](https://learn.arena.education/chapter1_transformer_interp/01_transformers/bonus-modern-transformers/) combine Q/K RMSNorm with RoPE and grouped attention. Here the case is restricted to one visible position, with a test for copying the stored binary16 values into contiguous query groups. Indexed X yielded no useful direct discussion, and native X was unavailable. Novelty remains open.

## First-token CPU slice · 2027-01-01

Searched `Qwen3 single token forward implementation Hugging Face github Qwen3 model GGUF quantized row matvec RMSNorm SwiGLU independent reference parity` and `site:x.com Qwen3 first token CPU reference GGUF parity`. [Qwen3's llama.cpp guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md) covers GGUF execution. [inferno.rs](https://inference.yashkothari.dev/post/act-i-05-qwen3-forward/) shows a shape-checked GGUF forward with tied and untied scores. This slice validates a borrowed packed checkpoint header, decodes individual rows, and compares independently evaluated residuals and logits on an invented two-layer fixture. Indexed X yielded no directly comparable result and native access was unavailable. Novelty remains open.

## Batched hook index checks · 2027-01-01

Searched `site:git-scm.com git ls-files --error-unmatch pathspec`, `site:github.com pre-commit git ls-files --error-unmatch batch hooks performance`, `site:stackoverflow.com git ls-files --error-unmatch multiple files`, `site:x.com git pre-commit hook batching git ls-files performance` and `site:arxiv.org software engineering git hooks pre-commit performance latency`. [Git](https://git-scm.com/docs/git-ls-files) documents path filtering and cached entries. [Public discussion](https://stackoverflow.com/questions/2405305/how-to-tell-if-a-file-is-git-tracked-by-shell-exit-code/2406813) uses exit status to check tracking. [pre-commit](https://github.com/pre-commit/pre-commit/blob/main/pre_commit/commands/run.py) gathers candidate files for hooks. Here the hook must report the first absent required path in declaration order, even with an alternate index and ignored working copy. No directly relevant paper or indexed X result surfaced. Native X search was unavailable. Novelty remains open.

## Checkout launcher · 2027-01-01

Searched `site:doc.rust-lang.org cargo run current working directory freshness build`, `site:github.com/rust-lang/cargo cargo build freshness mtime`, `site:arxiv.org incremental builds source freshness build systems` and `site:x.com cargo run Rust rebuild wrapper`. [Cargo run](https://doc.rust-lang.org/cargo/commands/cargo-run.html) combines building and running. [Cargo discussion](https://github.com/rust-lang/cargo/issues/9971) covers timestamp limitations. [LaForge](https://arxiv.org/abs/2108.12469) studies incremental builds. Here we reuse Cargo from a trusted checkout while executing the binary in the caller's directory. No relevant indexed X result surfaced and native X was unavailable. Novelty remains open.

## Prompt-weighted activation taps · 2027-01-01

Searched `Wanda activation norm pruning arxiv LLM calibration samples`, `site:github.com/locuslab/wanda layerwrapper scaler_row samples`, `site:github.com/locuslab/wanda/issues padding calibration activations norm` and `site:x.com wanda pruning calibration activation padding`. [Wanda](https://arxiv.org/abs/2306.11695) and its [layer wrapper](https://github.com/locuslab/wanda/blob/main/lib/layerwrapper.py) accumulate input norms for weight pruning. Our Phase 2B fixture checks equal prompt weights for post-SwiGLU absolute means and physical compaction on fixed coordinates. No relevant indexed issue or X discussion surfaced. Native X search was unavailable. Novelty remains open.

## E16 scale provenance · 2027-01-01

Searched `groupwise quantization permutation scales reordering RPTQ arxiv`, `site:github.com gptq act order static groups scales discussion`, `site:github.com/IST-DASLab/gptq/issues "static-groups" act-order` and `site:x.com GPTQ static groups act order quantization`. [RPTQ](https://arxiv.org/abs/2304.01089) clusters reordered channels for activation quantisation. [GPTQ](https://github.com/IST-DASLab/gptq) can precompute static grids before activation ordering. The issue search surfaced the repository without a directly matching discussion. Indexed X yielded no relevant result and native search was unavailable. Here the selected ternary codes are fixed and we ask whether the new down groups can copy existing scales exactly. Novelty remains open.

## E17 representation costs · 2027-01-01

Searched `structured channel pruning hardware aligned width sparse packed indexes metadata LLM SwiGLU LLM Pruner SliceGPT NVIDIA 2:4`, `github structured pruning llm hardware aligned channel width SwiGLU compact mask packed metadata` and `site:x.com SliceGPT Nvidia 2:4 sparsity structured pruning LLM`. [SliceGPT](https://proceedings.iclr.cc/paper_files/paper/2024/hash/316648eb8b4ffb6010f531b07848c300-Abstract-Conference.html) removes rows and columns across a transformed model. [Pruning-LLMs](https://github.com/jordddan/Pruning-LLMs) shows coupled SwiGLU index selection. [SlideSparse](https://proceedings.mlr.press/v306/hao26a.html) targets NVIDIA sparse Tensor Cores via structured layouts and activation remapping. Our synthetic ledger applies [E02 row packing](../experiments/engine/layout.md) to fixed SwiGLU coordinates and counts where compact down groups span different parent scale groups. It compares whole-channel dense layouts. Indexed X yielded no relevant result and native X coverage was unavailable. Novelty remains open.

## E17 native K-block padding · 2027-01-01

Searched `GGML Q4_K Q6_K 256 block dimensions padding llama.cpp discussion compressed row size`, `K quant llama.cpp paper quantization Q4_K Q6_K 256 padding` and `site:x.com llama.cpp Q4_K Q6_K 256 block padding`. The original [llama.cpp K-quants PR discussion](https://github.com/ggml-org/llama.cpp/pull/1684) and [GGML block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) establish the formats. The [E17 synthetic ledger](../experiments/engine/e17.md#native-k-block-padding-protocol--2027-01-01) applies those block sizes to matched whole-channel controls and checks the discontinuity at the block boundary. Indexed X yielded no useful result and native search was unavailable. Novelty remains open.

## Fixed-context empty allocation · 2027-01-01

Searched `site:arxiv.org KV cache sequence length PagedAttention memory inference`, `site:github.com/ggml-org/llama.cpp/discussions memory n_ctx KV cache buffer size` and `site:x.com llama.cpp kv context memory footprint`. [PagedAttention](https://arxiv.org/abs/2309.06180) studies dynamic KV memory management. A [llama.cpp allocation discussion](https://github.com/ggml-org/llama.cpp/discussions/9936) and [pinned source](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-context.cpp) distinguish cache and compute reservations. Here one empty context retains the same F16 storage format, physical microbatch, and host barriers. Exact token fit precedes candidate selection. No relevant indexed X result surfaced. Native X was unavailable. Novelty remains open.

## Physical microbatch and graph reservation · 2027-01-01

Searched `site:arxiv.org chunked prefill Sarathi serving LLM`, `site:github.com/ggml-org/llama.cpp/discussions microbatch ubatch memory compute buffer n_batch n_ubatch` and `site:x.com llama.cpp n_ubatch memory footprint`. [SARATHI](https://arxiv.org/abs/2308.16369) studies prompt scheduling. The [batch terminology discussion](https://github.com/ggml-org/llama.cpp/discussions/10260) and [pinned native implementation](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-context.cpp) distinguish the logical submission limit from physical graph capacity. Here a single empty Instruct context isolates a capacity request under fixed host guards. No useful indexed X result appeared and native X was unavailable. Novelty remains open.

## Independent forced-prefix calibration · 2027-01-01

Searched `site:arxiv.org teacher forcing greedy decoding numerical divergence LLM inference`, `site:github.com ggml-org llama.cpp compare logits forced tokens inference difference` and `site:x.com LLM compare logits teacher forcing greedy decoding`. [Decision flips in compressed models](https://arxiv.org/abs/2610.00694) examines changes in model decisions. [llama.cpp issue 31206](https://github.com/ggml-org/llama.cpp/issues/31206) reports differing log probabilities for repeated requests. The [existing CPU oracle](../experiments/qwen3-reference/gguf_oracle.py) accepts fixed input IDs. Here each new prefix is derived solely from the preceding independent F64 row and frozen before candidate use. No relevant indexed X result surfaced. Native X search unavailable. Novelty remains open.

## Host greedy selection · 2027-01-01

Searched `site:arxiv.org constrained decoding token masks greedy language models`, `site:github.com ggml-org llama.cpp greedy sampler argmax tie issue`, `site:discuss.pytorch.org argmax first occurrence ties` and `site:x.com greedy sampling ties logits argmax`. [Constrained decoding with finite automata](https://arxiv.org/abs/2607.07026) considers structured generation. [llama.cpp sampling](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-sampler.cpp) implements greedy draws. [PyTorch discussion](https://discuss.pytorch.org/t/best-way-to-obtain-first-occurance-in-a-tensor/45039) addresses first occurrence. The closest control is [Study 002](../experiments/002/live/shim.c). The portable Rust path checks its registered IDs and winners directly without a model or controller. No relevant indexed X post surfaced. Native X search unavailable. Novelty remains open.

## Host sampling lifecycle · 2027-01-01

Searched `site:arxiv.org performance monitoring sampling system metrics overhead`, `site:github.com vm_stat Swapouts macOS pressure issue`, `site:github.com/issues vm_stat Swapouts macOS swap measurements` and `site:x.com vm_stat memory pressure swapouts macOS`. [XNU memory pressure notifications](https://github.com/apple-oss-distributions/xnu/blob/main/doc/vm/memorystatus_notify.md) describe pressure signals. [Strata MLX issue 6](https://github.com/yibie/strata-mlx/issues/6) reports application swap with system counters. [Study 002](../experiments/002/supervisor.py) takes paired command samples. This adapter bounds both commands together and preserves evidence after a policy stop. No close literature or indexed X result surfaced. Native X search unavailable. Novelty remains open.

## Native read-ahead and deferred pressure · 2027-01-01

Searched `site:arxiv.org model loading cold start first token memory mapped LLM inference serverlessllm`, `site:github.com/ggml-org/llama.cpp/issues prefetch mmap madvise macOS slow first token`, `site:github.com/ggml-org/llama.cpp/discussions mmap prefetch first token macOS Metal page faults` and `site:x.com llama.cpp mmap first token prefetch Mac memory pressure`. [Cold-start work](https://arxiv.org/abs/2611.16180) considers sharing and prewarming. The [mmap discussion](https://github.com/ggml-org/llama.cpp/discussions/29347) and [pinned source](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/src/llama-mmap.cpp#L705-L755) separate mapped access from prefetch. The question here is whether omitting one Darwin advice call would shift pressure into first use. No relevant indexed X result surfaced and native search was unavailable. Novelty remains open.

## Model mapping and residency · 2027-01-01

Searched `site:arxiv.org LLM in a flash flash memory on device weight loading memory mapped`, `site:github.com/ggml-org/llama.cpp mmap no prefetch Apple Metal unified memory`, `site:github.com/ggml-org/llama.cpp/discussions Metal mmap no mmap memory usage macOS` and `site:x.com llama.cpp prefetch mmap Mac Metal unified memory`. [LLM in a flash](https://arxiv.org/abs/2312.11514) considers limited-memory weight loading. The [mmap discussion](https://github.com/ggml-org/llama.cpp/discussions/29347) and [pinned loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-model-loader.cpp) motivate distinguishing file backing from device views. This audit reconstructs no physical page counts from logical spans. No relevant X result surfaced and native X search was unavailable. Novelty remains open.

## Study 002 model and forward-pass planning · 2027-01-01

Searched `site:huggingface.co/unsloth/Qwen3-4B-Thinking-2507-GGUF Q4_K_M GGUF sha256`, `site:huggingface.co/unsloth/Qwen3-8B-GGUF Q4_K_M license`, `site:huggingface.co/Qwen/Qwen3-8B apache 2.0`, `site:huggingface.co/Qwen/Qwen3-4B-Thinking-2507 apache 2.0`, `site:arxiv.org efficient llm inference prefix sharing prompt scoring KV cache radix attention`, `site:github.com/ggml-org/llama.cpp prefix caching logits positions KV reuse discussion`, `site:github.com/ggml-org/llama.cpp/discussions model memory size KV cache macbook 8gb` and `site:x.com prefix caching logits evaluation llama.cpp`. [Hydragen](https://arxiv.org/abs/2402.05099) explores shared prefixes. The [server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and [offload discussion](https://github.com/ggml-org/llama.cpp/discussions/27898) motivate checking cache and memory behavior. Here an independent cold control precedes reuse and the [candidate list](../experiments/002/models.md) pins converter artifacts. No relevant indexed X result surfaced and native X was unavailable. Novelty remains open.

## Study 002 token-level live adapter · 2027-01-01

Searched `llama.cpp raw token completion return_tokens ignore_eos grammar llama_decode Qwen3 Thinking 2507`, `reasoning budget forced end think token s1 budget forcing paper constrained decoding Qwen3 site:arxiv.org`, `llama.cpp reasoning budget forced closing think Qwen3 x.com`, `Qwen3 2507 thinking budget site:x.com Qwen llama.cpp`, `structured generation token trie constrained decoding finite state automata Outlines arxiv` and `llama.cpp GBNF token ids exact labels constrained decoding grammar Qwen 2507 github discussion tokenization`. [s1](https://arxiv.org/abs/2501.19393) limits or extends thought at inference. The [Qwen documentation](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/quickstart.md) describes injecting a thought delimiter at a cap. [llama.cpp's budget discussion](https://github.com/ggml-org/llama.cpp/discussions/21445) and [implementation PR](https://github.com/ggml-org/llama.cpp/pull/25961) cover budget-driven termination. [Finite-state guided generation](https://arxiv.org/abs/2307.09702) and [GBNF token filtering](https://github.com/ggml-org/llama.cpp/discussions/22213) are close precedents for output constraints. The Study 002 adapter uses the pinned native API, keeps one uninterrupted context per cell, separates receipt counters and restricts the final phase to verified canonical label paths and a sampled end token. No relevant indexed X result surfaced. Native X search was unavailable. Novelty remains open.

## Study 002 native vocabulary inspection · 2027-01-01

Searched `llama.cpp vocab_only tokenizer no weights GitHub discussion llama tokenize X Qwen model`, `site:x.com llama.cpp vocab only tokenizer gguf` and `arxiv GGUF tokenizer reproducible tokenization scores token lengths language models`. [Tokenizer analysis](https://arxiv.org/abs/2601.09039) connects token counts with context and compute. The [llama.cpp tokenize tool](https://github.com/ggml-org/llama.cpp/blob/master/tools/tokenize/tokenize.cpp) and [Ollama tokenization proposal](https://github.com/ollama/ollama/pull/12030) use vocabulary-only loading. A [llama.cpp discussion in issue #23252](https://github.com/ggml-org/llama.cpp/issues/23252) demonstrates tokenizer behavior can differ independently of weights. Here the same verified descriptor and pinned tokenizer establish exact Study 002 context lengths with no context allocation. No relevant indexed X result surfaced. Native X search was unavailable. Novelty remains open.

## GGUF inventory · 2027-01-01

Searched `GGUF tensor inspection gguf dump llama.cpp gguf-py tensor sizes layers experts memory`, `Candle Rust gguf tensor info inspect quantized dtype experts`, `GGUF tensor inspection per layer storage model quantization tensor quantization distribution`, `site:arxiv.org GGUF quantization format GGUF llama.cpp model storage empirical MoE model quantization analysis` and `site:x.com GGUF tensor viewer GGML inspect quantization`. The [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) and [llama.cpp type table](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py) define the input. [llama.cpp's dump tool](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/scripts/gguf_dump.py), [gguf-inspect](https://pypi.org/project/gguf-inspect/) and [Hugging Face's viewer](https://huggingface.co/docs/hub/gguf) already expose GGUF tensors and metadata. The latter has a [public discussion](https://www.reddit.com/r/LocalLLaMA/comments/1bhwsbh). [GGUF-Metadata Prediction](https://arxiv.org/abs/2609.14864) fits measured throughput to metadata. This CLI focuses on an offline, manifest-scoped static storage account by layer, component, quantization and routed expert group. Indexed X yielded no relevant result and native X search was inaccessible. The pinned llama.cpp source view was unavailable via the web tool. Novelty remains open.

Initial search of arXiv, public web, GitHub and web-indexed X results. No useful X match surfaced. Native X coverage remains unchecked. This is a starting bibliography. No novelty claim.

| Search theme | Closest work | Implication |
|---|---|---|
| LLM flash memory SSD offload | [Apple, LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) | Compare bytes and read patterns against established flash-aware techniques. |
| 8 GB M2 expert streaming | [TurboFieldfare](https://github.com/drumih/turbo-fieldfare) and [measurements](https://github.com/drumih/turbo-fieldfare/blob/main/docs/BENCHMARKS.md) | Project reports 5.5–6.8 decode tokens/s on three warmed M2 workloads. Reproduce with cold and warm caches, prefill and system memory pressure. |
| Dynamic precision MoE | [MatMoE](https://arxiv.org/abs/2611.01704) | Dynamic expert precision has prior art. Measure the cost of extra reads. |
| Memory versus reasoning | [Disentangling Memory and Reasoning](https://arxiv.org/abs/2411.13504), [Engram](https://arxiv.org/abs/2601.07372), [Thinking to Recall](https://arxiv.org/abs/2603.09906) | Distinguish inference decomposition, architectural separation during training and post-training removal. Probe indirect recall too. |
| Structured pruning reasoning MLP | [LayerTrim](https://arxiv.org/abs/2610.19121) | Compare against attention-preserving MLP trimming at matched physical size. |
| Retrieval and distillation | [KARD](https://arxiv.org/abs/2305.18395) | Distillation offers a separate path to useful behaviour. |
| Freehand harness | [Freehand](https://arxiv.org/abs/2612.02442) | Include a guided baseline because the paper reports a reversal on weaker models. |
| Reconciliation benchmark | [FinBalance](https://arxiv.org/abs/2606.15949) | Use paired interventions for diagnosis and investigate independent external validation. |

Before implementation, expand the search for causal subnetwork extraction, factual recall ablation, budgeted tool use and matched-size negative controls. Record conflicting results and exact versions used for replications.


### Dense Qwen3 execution accounting · 2027-01-01

| Scope and search terms | Nearest work | Difference or access gap |
| --- | --- | --- |
| Specification and literature · `GGUF format spec tensor alignment block ggml Hugging Face Qwen3 paper technical report` | [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [Small and Fast LLMs on Commodity Hardware](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/13751/2025_LLM_Hardware.pdf) | Both describe storage. The execution inventory applies those rules to one explicit Qwen3 token step and reconciles bytes by role. |
| Repository · `llama.cpp Qwen3 output tensor duplicated token embeddings GGUF ggml nb block sizes Q4_K Q6_K GitHub` | [Pinned Qwen3 loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp), [GGML packed blocks](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/ggml/src/ggml-common.h) | The loader resolves an absent output tensor to the embedding. The inventory surfaces that mapping alongside the distinct storage and logical costs. |
| Public discussions · `GGUF quantized tensor byte stride llama.cpp discussion site:github.com ggml row size`, `site:x.com GGUF llama.cpp quantized layout Q4_K row stride tied embeddings` | [llama.cpp dimension order discussion](https://github.com/ggml-org/llama.cpp/issues/6040) | The discussion explains GGML axis order and strides. No relevant indexed X result surfaced. No direct X access was used. |

This is project accounting based on existing formats and graph behavior. Novelty remains open.

### Pinned execution reconciliation · 2027-01-01

Searched `GGUF llama.cpp GGUFReader tensor data_offset n_bytes validation literature post training quantization Commodity Hardware` and `github llama.cpp gguf-py GGUFReader data_offset field tensor offsets gguf dump discussion`. The nearest implementations are [GGUFReader](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/gguf_reader.py) and [gguf-dump](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/scripts/gguf_dump.py). The [offset discussion](https://github.com/ggml-org/llama.cpp/discussions/11737) explains why the data start is derived, and [Small and Fast LLMs on Commodity Hardware](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/13751/2025_LLM_Hardware.pdf) describes byte alignment and quantized blocks. E02 independently checks a complete runtime-oriented report against the existing GGML directory oracle. The search `site:x.com GGUFReader gguf tensor offset verification llama.cpp` surfaced no relevant indexed posts. Direct X was unavailable. No novelty claim is made.

### Checked packed views · 2027-01-01

Searched `GGUF specification ggml tensor block mmap alignment packed row llama.cpp discussion row stride`, `Rust ndarray view from shape slice strides checked alias lifetime repository literature`, and `Small and Fast LLMs on Commodity Hardware Post Training Quantization llama.cpp block GGUF`. The [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) defines file and tensor alignment. [Small and Fast LLMs on Commodity Hardware](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/13751/2025_LLM_Hardware.pdf) describes packed blocks with embedded scales. The [GGML stride discussion](https://github.com/ggml-org/llama.cpp/issues/6040) explains axis order, and [numrust ArrayView](https://docs.rs/numrust-array/latest/numrust_array/struct.ArrayView.html) checks reachable element offsets in borrowed slices. E06 uses encoded-block and byte arithmetic with a distinct file offset and validates nonoverlap of directory entries. Searching `site:x.com GGUF mmap tensor view rust row strides` produced no relevant indexed X results. Direct X was not accessed. Novelty remains open.

### Packed row decoding · 2027-01-01

Searched `Q4_K Q6_K dequantize scale signed llama.cpp discussion github layout Rust candle`, `Small and Fast LLMs on Commodity Hardware post training quantization ggml Q4_K Q6_K`, and `site:x.com llama.cpp Q6_K Q4_K signed scale dequantization`. The [pinned GGML C implementation](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/ggml/src/ggml-quants.c) and [Candle's Rust K-quants](https://github.com/huggingface/candle/blob/main/candle-core/src/quantized/k_quants.rs) decode these layouts. [GGML's Q4_K discussion](https://github.com/ggml-org/llama.cpp/discussions/6760) explains its affine minimum. [Small and Fast LLMs on Commodity Hardware](https://bonndoc.ulb.uni-bonn.de/xmlui/bitstream/handle/20.500.11811/13751/2025_LLM_Hardware.pdf) describes the quantization context. This implementation binds scalar decoding to a checked borrowed row and caller-owned destination. The X search returned no relevant indexed posts. Direct X was not accessed. Novelty remains open.

## Inference systems search · 2027-01-01

| Search terms | Nearest work | Difference to test |
|---|---|---|
| `LLM in a Flash Apple flash aware inference memory M2 8GB GitHub PowerInfer`, `PowerInfer-2 smartphone SSD GitHub` | [LLM in a Flash](https://aclanthology.org/2024.acl-long.678/), [PowerInfer-2](https://arxiv.org/abs/2406.06282), [TurboFieldfare](https://github.com/drumih/turbo-fieldfare/blob/main/docs/BENCHMARKS.md) | Charge actual I/O, warmed reuse, system pressure and complete task cost against a resident or explicitly instrumented streaming control. |
| `Any-Precision LLM bit truncation GitHub`, `Matryoshka Quantization LLM bit width`, `dynamic precision token adaptive LLM inference progressive precision bitwidth uncertainty` | [Any-Precision LLM](https://proceedings.mlr.press/v235/park24e.html), [Matryoshka Quantization](https://proceedings.mlr.press/v267/nair25a.html), [FlexQuant](https://aclanthology.org/2025.findings-emnlp.221/), [MatMoE](https://arxiv.org/abs/2611.01704) | Measure physical refinement reads and exact evidence-grounded task utility under a fixed memory budget. |
| `Apple Silicon M2 llama.cpp Metal fused quantized kernel MLX dynamic precision per layer GitHub 8GB`, `site:github.com/ml-explore/mlx quantized metal qmv`, `site:github.com/ggml-org/llama.cpp metal kernel mul mv q4 K`, `FlashAttention IO aware arXiv` | [MLX Metal kernels](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h), [llama.cpp M-series public discussion](https://github.com/ggml-org/llama.cpp/discussions/4167), [FlashAttention](https://arxiv.org/abs/2205.14135) | Demonstrate a profile-identified improvement over existing kernels on identical weights, then measure it in complete requests. |

X web-index searches included `site:x.com MLX Metal M2 8GB llama.cpp` and `site:x.com "llama.cpp" "M2" Metal benchmark`. No relevant result surfaced, and the native X search URL was inaccessible through the web tool. The llama.cpp Metal source link tried via GitHub and raw GitHub was also inaccessible, so kernel claims here are grounded in the accessible MLX source. The review did not replicate reported device measurements and leaves novelty open. [Systems review](systems.md)

## Capabilities search · 2027-01-01

Searched arXiv and the public web, GitHub repositories, and web-indexed discussions. The [capabilities review](capabilities.md) records findings and candidate controls.

| Search terms | Nearest work and difference |
|---|---|
| `language model causal reasoning factual memory disentangling weight extraction neurons pruning`, `causal subnetwork extraction ACDC EAP-IG ROME localization fails Hase`, `knowledge localization pruning factual recall reasoning J-space Anthropic` | [ROME](https://arxiv.org/abs/2202.05262), [Hase et al.](https://arxiv.org/abs/2301.04213), [EAP-IG](https://arxiv.org/abs/2403.17806) and [J-space](https://www.anthropic.com/research/global-workspace) motivate interventions and caution against equating activation attribution with physical removability. |
| `GitHub LLM knowledge neurons factual recall causal reasoning pruning LayerTrim KARD`, `reasonprune differential J-space bootstrap recall compaction`, `structured pruning LLM reasoning MLP LayerTrim SliceGPT LLM Pruner ShortGPT` | [reasonprune](https://github.com/latent-variable/reasonprune) is direct prior art for differential MLP pruning and provides a slicer. Its [report](https://github.com/latent-variable/reasonprune/blob/main/docs/report_built.html#L1398-L1452) leaves the compact runtime benchmark and larger-model replication pending. Tetanus can independently test physical bytes, policy counterfactuals, live evidence and cost per correct pair. [LayerTrim](https://arxiv.org/abs/2610.19121) and [SliceGPT](https://arxiv.org/abs/2401.15024) are complementary physical-size comparisons. |
| `tool dependent knowledge distillation reasoning KARD Toolformer ToolLLM Gorilla retrieval small model`, `AgentTuning AgentInstruct held-out tool environment ToolLLM ToolBench StableToolBench`, `ToolLLM StableToolBench unstable real APIs ToolSandbox` | [KARD](https://arxiv.org/abs/2305.18395) is closest for retrieved evidence and teacher rationales. [AgentTuning](https://arxiv.org/abs/2310.12823) and [ToolLLM](https://arxiv.org/abs/2307.16789) address trajectory training. [ToolSandbox](https://arxiv.org/abs/2408.04682) supplies precedents for state-dependent tests and insufficient evidence. Study 001 uses deterministic, read-only tools and exact paired policy outcomes. |
| `"reasonprune" discussion reddit Hacker News site:x.com OR site:reddit.com OR site:news.ycombinator.com`, `site:x.com LLM reasoning recall pruning Engram LayerTrim knowledge neurons factual`, `site:x.com Anthropic global workspace J-space pruning reasoning knowledge`, `site:reddit.com/r/LocalLLaMA model pruned reasoning factual knowledge structured pruning` | Indexed results yielded no directly relevant independent discussion of reasonprune. Native X search was inaccessible via the search tool. The hosted reasonprune report was also inaccessible through the tool, but its checked-in HTML was readable on GitHub. Private posts, unindexed threads and independent reruns remain outside coverage. |

No external results were rerun for this review.

## Study 001 model and export search · 2027-01-01

| Source and search terms | Closest result and difference | Access gap |
|---|---|---|
| Hugging Face Hub/web: `Qwen3 4B Instruct 2507 Q4_K_M GGUF`, `Qwen3 1.7B 0.6B Q4_K_M`, `Qwen3.5 4B 2B 0.8B GGUF`, `Qwen3.6 4B Qwen3.7 4B`, `SmolLM3 3B tool calling`, `granite 4.0 micro GGUF`, `Ministral 3 3B instruct GGUF`, `Phi-4-mini-instruct GGUF`, `Gemma 4 E2B E4B GGUF`, `LFM2.5 1.2B Instruct GGUF` | [Study 001 shortlist](models.md). Publisher cards and quantizer file listings support model, licensing and file-size comparisons. The models establish candidate starting points for the study's paired reconciliation and controlled compaction. | Files and metadata were checked through the web index. Weights were not fetched. No revision was loaded or benchmarked on the target M2. Some file pages required searching the exact quantizer repository and filename. |
| GitHub: `llama.cpp function calling Qwen3 SmolLM3`, `convert_hf_to_gguf intermediate_size Metal`, `llama.cpp Qwen3.5 small tool call template issue` | [llama.cpp tool calling](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md), [conversion guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md), [Qwen3.5 tool-call regression report](https://github.com/ggml-org/llama.cpp/issues/19905). These cover transport and model integration. The study needs to validate exact template, parser and tool-result cycles under a pinned build. | The regression report involves an earlier build and a larger hybrid checkpoint. Status on the selected files and build remains untested. |
| Literature: `LLM-Pruner FLAP SliceGPT structured pruning MLP` | [FLAP](https://arxiv.org/abs/2312.11983) scores recoverability of output features and compensates removed channels, [LLM-Pruner](https://arxiv.org/abs/2305.11627) prunes coupled structures and recovers with tuning, and [SliceGPT](https://arxiv.org/abs/2401.15024) rotates representations and slices widths for dense execution. Study 001 uses intervention scores tied to recall and evidence-dependent answers, and tests whether they outperform matched-width random and magnitude controls on held-out tasks. | Search expanded around physical compaction. It does not establish novelty or replace a broader literature review of factual recall interventions. |
| Public discussions and X: `site:reddit.com/r/LocalLLaMA Qwen3.5 4B M2 8GB tool calling`, `site:x.com Qwen3.5 4B 2B small models`, `site:x.com Qwen3.5 4B small model Gated DeltaNet Qwen`, native X search for `Qwen3.5 4B M2` | An [Ollama user report](https://www.reddit.com/r/LocalLLM/comments/1ugiz7o/anyone_running_a_local_llm_as_a_personal/) cites intermittent tool-call errors on Qwen3.5 4B under an RTX workload. This motivates tracing tool completion, while the runner, hardware, context and task differ. Indexed X results surfaced release discussion without a matched M2 test. | Native X search was inaccessible through the web tool. Third-party reports are anecdotes. No public result verified this exact model, quantization, harness and hardware combination. |

## Cale, evaluation and environment · 2027-01-01

- Searched `2135200646123209096 shonuudle`, `shonu Qwen reasoning core neuron 97% github` and `site:github.com/ParkingSoman/Cale 35B Qwen pruning results`. The supplied [X post](https://x.com/shonuudle/status/2135200646123209096) was inaccessible directly. The [thread mirror](https://nitter.gq/shonuudle/status/2135200646123209096) and [Cale prototype](https://github.com/ParkingSoman/Cale_Experimentation/blob/main/prototypes/qwen4-3b-reasoning-core/README.md) establish direct prior art for extraction without gradient training. The historical branch and independent replication remain unverified. Study 001 tests physical bytes and paired decisions on an unseen distribution against native small models.
- Searched `Freehand controlled ablations lower-tier models Terminal-Bench GDPval`, `FinBalance reconciliation invoices policies GitHub`, `tau bench retail policy adherence` and indexed X and HN discussions. [Evaluation review and search details](evaluation.md). Study 001 isolates a single policy change with fixed facts and deterministic tools. No native X access or matched replication.
- Searched `objc2-metal MTLCreateSystemDefaultDevice`, `Metal compiling source runtime`, `rust metal compute shader example` across Apple, docs.rs, GitHub, Reddit and indexed X. Used [objc2-metal](https://docs.rs/objc2-metal/latest/objc2_metal/) and [Apple's runtime library API](https://developer.apple.com/documentation/metal/mtllibrary) for the device check. [metal-rs](https://github.com/gfx-rs/metal-rs) is deprecated. No useful X result. This is setup verification with no novelty claim.

## Packed and attention numerical rules · 2027-01-01

Searched `site:arxiv.org error analysis floating point softmax online attention accuracy`, `site:github.com ggml metal simd_sum q4_K dequantize ggml-metal.metal`, `site:github.com pytorch issues attention numerical differences flash softmax`, `site:github.com/pytorch/pytorch/issues scaled_dot_product_attention numerical discrepancy` and `site:x.com simd_sum Metal attention softmax rounding accuracy`. [Blanchard, Higham and Higham](https://arxiv.org/abs/1909.03469) analyse softmax evaluation. [GGML Metal](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal) supplies adjacent implementations. [PyTorch's MPS discussion](https://github.com/pytorch/pytorch/issues/181133) illustrates layout-sensitive failures. Extend the [dense dot-product search](#ordered-dense-prompt-validation--2027-01-01) with separate path lengths for native packed and serial controls. Keep the online attention check empirical and restrict it to registered score families. Indexed X produced no relevant result and native X was unavailable. Novelty remains open.

## Ordered dense prompt validation · 2027-01-01

Team 2 searched `Higham dot product gamma n floating point rounding error FMA absolute sum`, `site:github.com FMA dot product gamma error bound unit roundoff`, `site:stackoverflow.com floating point dot product cancellation FMA` and `site:x.com dot product error bounds Higham cancellation`. Nearest work includes Higham's standard dot-product bounds, [Rump's survey](https://www.tuhh.de/ti3/rump/intlab/ActaNumerica2010.pdf), [flpoint](https://github.com/BlueFatWhale/flpoint) and a [discussion of explicit FMA](https://stackoverflow.com/questions/55974090/).

Team 3 searched `Higham dot product gamma n floating point fused multiply add error bound Rump Jeannerod arxiv`, `site:github.com floating point dot product error bound gamma_n fma test`, `site:stackoverflow.com floating point fma dot product rounding error bound` and `site:x.com floating point dot product error bound FMA Higham`. [Jeannerod and Rump](https://www.tuhh.de/ti3/paper/rump/JeaRu13.pdf) study sharper inner-product bounds. Here a deterministic same-order CPU check accompanies a conservative scale-aware engineering guard for finite dense FP32 fixtures. Neither search found a relevant indexed X result. Native X was unavailable. Novelty remains open.

## Dense host checker arithmetic · 2027-01-01

Searched `Higham floating point dot product gamma n fused multiply add error bound TwoSum Knuth Ogita Rump Oishi arxiv`, `site:github.com two_sum upward rounding next_up floating point rigorous interval Rust IEEE exact residual` and `site:x.com floating point dot product gamma n TwoSum error bound fused multiply add Knuth`. Existing work describes error-free floating-point transformations and outward rounding. This implementation uses TwoSum at the fixed E07 comparison boundary and uses directed upper estimates for its predetermined norm allowance. No directly comparable indexed X discussion surfaced. Native X and private discussions were outside coverage. [Ogita, Rump and Oishi](https://www.tuhh.de/ti3/paper/rump/OgRuOi05.pdf) · [Rust TwoSum example](https://docs.rs/gam-math/latest/src/gam_math/jet_partitions.rs.html) · [Outward-rounded Rust intervals](https://github.com/Magic-Man-us/RustPhysicsEngine)

## Synthetic Metal block composition · 2027-01-01

Searched `site:arxiv.org Qwen3 technical report grouped query attention RMSNorm`, `site:github.com huggingface transformers Qwen3DecoderLayer residual order`, `site:developer.apple.com Metal serial compute encoder dispatch resource dependencies barriers`, `site:github.com llama.cpp Metal single encoder synchronization discussion` and `site:x.com Metal serial compute encoder inference attention barriers`. The [Qwen3 report](https://arxiv.org/abs/2505.09388) and [Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) inform the layout. [Metal backend discussion](https://github.com/ggml-org/llama.cpp/issues/15228) covers command buffers. This offline fixture isolates one-token dependencies with analytical sparse Q4_K projections and dedicated spans. Indexed X had no useful match and native X was unavailable. Novelty remains open.

## Metal residual and SwiGLU · 2027-01-01

Searched `site:arxiv.org SwiGLU GLU variants improve transformer`, `site:github.com/ggml-org/llama.cpp metal swiglu silu mul kernel ggml`, `site:github.com pytorch issues silu numerical overflow negative sigmoid` and `site:x.com Metal SwiGLU kernel inference residual Apple Silicon`. [Shazeer](https://arxiv.org/abs/2002.05202) describes gated feed-forward variants. [GGML Metal](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-metal) implements GPU operators. A [PyTorch discussion](https://github.com/pytorch/pytorch/issues/195682) considers extreme SiLU derivatives. Here the forward product uses the existing Tetanus reference's split exponential on the negative branch and a separate widened oracle. Indexed X had no useful match and native X was unavailable. Novelty remains open.

## Dense Qwen3 reference · 2027-01-01

Searched `Qwen3 Technical Report arXiv 2505.09388 Qwen3 qk norm dense decoder`, `Qwen3 reference implementation Qwen3 1.7B query key RMSNorm GQA RoPE transformers modeling_qwen3 github llama.cpp`, `Qwen3 Rust CPU reference implementation qwen3 Candle mistral.rs Github cached full sequence Hugging Face Qwen3 exact parity X discussion`, `site:github.com/huggingface/candle candle transformers models qwen3 source`, `site:github.com/ggml-org/llama.cpp Qwen3 wrong KV cache rope norm parity transformers accuracy` and `site:x.com "Qwen3" "Candle" transformers rust`.

The [technical report](https://arxiv.org/abs/2505.09388) and [Transformers implementation](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/qwen3/modeling_qwen3.py) specify per-head Q/K RMSNorm before split-half RoPE. [Candle](https://github.com/huggingface/candle/blob/main/candle-transformers/src/models/qwen3.rs) already implements dense Qwen3 in Rust using tensor kernels and internal KV state. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp) implements the GGUF graph used by the baseline. [Candle's public issue](https://github.com/huggingface/candle/issues/2931) discusses Rust support. [loom.cpp's parity retrospective](https://github.com/loom-ai-org/loom.cpp/blob/main/docs/retros/retro-001-layout-healing-heuristics.md) describes axis-aliasing failures at sequence lengths equal to the number of heads. Include a synthetic fixture where those axes coincide. The local target is a dependency-free scalar oracle for future kernel comparisons with an independent tensor calculation and explicit full-sequence and session paths. Native X search was unavailable and indexed X yielded no relevant match. No novelty claim.

### Numerical review follow-up · 2027-01-01

Searched `BLAS LAPACK DLASSQ safe scaling sum squares overflow RMSNorm scale max norm PyTorch github`, `site:github.com pytorch stable sigmoid negative branch exp(x) avoid exponential overflow silu -710`, `site:github.com scipy expit stable negative exp(x) special expit source` and indexed X for RMSNorm and sigmoid overflow. [LAPACK DLASSQ](https://www.netlib.org/lapack/explore-html/d8/d76/group__lassq_gae8f40b0a34771b4f2d9c863de3af7be5.html) accumulates squared magnitudes in scaled form. Our denominator also contains the RMS epsilon. [SciPy's sign-aware exponential scaling](https://github.com/scipy/scipy/blob/main/scipy/special/_logsumexp.py) illustrates keeping exponentials bounded. The SwiGLU check also covers an up projection that makes a contribution representable even when the standalone exponential underflows. Native X was inaccessible and indexed results yielded no directly relevant match. These are numerical regression fixes.

Searched `LAPACK DLASCL safe multiplication cto cfrom scaling avoids underflow overflow netlib source`, GitHub for operation ordering in DLASCL, and indexed X for `floating point multiply divide reorder underflow scale numerical`. [LAPACK DLASCL](https://www.netlib.org/lapack/explore-html/de/d3c/dlascl_8f_source.html) orders scaling to avoid intermediate range loss when multiplying by a ratio. The follow-up applies the same numerical principle to the learned RMSNorm weights when the normalized coordinate would be subnormal. Native X was inaccessible and no directly relevant indexed discussion surfaced.

## Study 002 deductive contrasts · 2027-01-01

- Searches in literature and web indexes used `RuleTaker ProofWriter depth deductive reasoning open closed world counterfactual benchmark github variable binding distractors` and `CLUTRR systematic generalization transitivity github counterfactual benchmark PrOntoQA discussion site:x.com OR site:github.com`. [ProofWriter](https://aclanthology.org/2021.findings-acl.317/) already uses depth-indexed open-world deductions. [CLUTRR](https://github.com/facebookresearch/clutrr) already holds out compositions and discusses syntax leakage even with some structural splits.
- Repository and public discussion searches used `PrOntoQA Saparov He github inductive reasoning distractors discussion hacker news` and `site:x.com ProofWriter RuleTaker PrOntoQA Saparov logical reasoning benchmark`. [PrOntoQA](https://github.com/asaparov/prontoqa) already uses invented worlds, multi-hop proofs and distractors against query-overlap shortcuts. The [public Hard Decisions report](https://hard-decisions.anth.us/how-we-measured/) describes balancing depths and labels. The X index yielded no directly relevant accessible thread, and in-platform search was unavailable. Search coverage and novelty remain open.
- This proposal combines minimal changed and unchanged pairs with an independent signed-logic oracle, a separate contradiction label and executable no-model baselines. The public fixtures support harness and calibration work for matched local comparisons.

## Recalibration after pruning · 2027-01-01

Searched `LLM pruning recovery fine tuning LoRA`, `Self-RAG retrieval on demand GitHub`, `Sufficient Context RAG abstention`, `site:x.com shonuudle reasoning core fine tuning uncertainty` and `site:news.ycombinator.com shonuudle reasoning core 35b`. [LLM-Pruner](https://arxiv.org/abs/2305.11627) trains for recovery after structural pruning. [Self-RAG](https://github.com/AkariAsai/self-rag) learns when to retrieve. [Sufficient Context](https://research.google/pubs/sufficient-context-a-new-lens-on-retrieval-augmented-generation-systems-2/) separates missing evidence from failure to use it. [HN discussion](https://news.ycombinator.com/item?id=49324985) describes external thinking caps. No matched post-pruning experiment surfaced in indexed X or HN results. Native X access remains limited. Whether training can repair tool selection and stopping after extreme extraction while recall stays low remains open.

## Separate factual recall and evidence recovery · 2027-01-01

Searched literature, repositories and public discussions for `Factual recall closed book QA language models independent retrieval Roberts Raffel Shazeer paper github`, `evidence recovery synthetic needle in haystack shortcuts RULER benchmark NVIDIA github discussion issues`, `site:github.com/NVIDIA/RULER/issues needle retrieval benchmark discussion`, `site:arxiv.org language models context knowledge conflicts counterfactual entity substitution context faithfulness` and `site:x.com "RULER" "needle" Nvidia context benchmark`. Indexed X returned no relevant result and native X coverage was unavailable.

[Closed-book QA](https://arxiv.org/abs/2002.08910) measures knowledge without external context. [RULER](https://github.com/NVIDIA/RULER) implements synthetic retrieval with distractors and varied context positions. Its [scoring discussion](https://github.com/NVIDIA/RULER/issues/95) notes that substring recall can accept extra answers. [Context-faithful prompting](https://arxiv.org/abs/2303.11315) evaluates parametric disagreement and abstention. This fixture combines two closed-book paraphrases with separate exact single-row evidence recovery, paired archive positions and replacements, missing rows and prompt-only baselines. It uses short control prompts and exact final fields. Novelty remains open.

## Phase 1 implementation · 2027-01-01

- Searched `Apple Metal memory bandwidth benchmark STREAM simd_sum`, `Darwin fcntl F_NOCACHE xnu GitHub fio macOS direct I/O` and `site:x.com Apple Silicon M2 Metal benchmark memory bandwidth`. [metal-gpu-bench](https://github.com/fangde/metal-gpu-bench) uses copy and triad. Study 000 compares scan with matrix-vector work over equal matrix bytes. [Apple GPU timing](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) and [XNU tests](https://github.com/apple/darwin-xnu/blob/main/tests/proc_info.c) inform timing and cache hints. No relevant indexed X result.
- Searched `llama.cpp llama-bench Apple Silicon Metal prompt processing token generation GitHub benchmarks Qwen3`, `site:arxiv.org Apple Silicon llama.cpp inference benchmark` and `site:x.com llama.cpp llama-bench Apple Silicon benchmark`. See [edge-inference-bench](https://github.com/joeyvictorino/edge-inference-bench), [BaseRT](https://arxiv.org/abs/2607.19438) and [community discussion](https://github.com/ggml-org/llama.cpp/discussions/4167). Our goal is a local reference with pinned files and build. No indexed X match or claim of novelty.
- Searched `deterministic synthetic invoice purchase order goods receipt three-way matching policy benchmark` and `virtual filesystem tool sandbox benchmark AppWorld`. See [prior harness and public discussion review](evaluation.md) for Freehand, FinBalance and AppWorld. We restrict tool access to synthetic records and score exact pairs. Native X coverage remains unavailable.

### US comparators · 2027-01-01

Searched `site:huggingface.co/meta-models Muse Glimmer 3B 4B`, `site:ai.meta.com Muse small models open weights` and `site:huggingface.co/unsloth Gemma 4 E2B GGUF`. [Meta's paper](https://ai.meta.com/research/publications/muse-glimmer-30b-an-on-device-agentic-model) describes the 30B model. The [assistant](https://huggingface.co/blog/muse-glimmer) is a speculative drafter. Four bits per parameter alone would put 30B at 15 GB. [Gemma 4 E2B](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) is the more plausible US comparison for this memory budget. No hands-on compatibility check yet.

## Terminal chat · 2027-01-01

Searched `site:arxiv.org llama.cpp on-device inference local terminal chat LLM`, `"llama.cpp" "local models" "terminal" tui select model github llama tui`, `site:github.com/ggml-org/llama.cpp/discussions llama-cli interactive chat local GGUF terminal` and `site:x.com llama.cpp interactive terminal GGUF model picker`. [tbench-local](https://github.com/petipoua/tbench-local) has a similar keyboard-driven GGUF picker for benchmark runs. [TinyCode](https://github.com/greyrofl/TinyCode) selects and manages llama.cpp models for a coding agent. Tetanus uses its existing research manifest to select files for a direct local conversation. [llama.cpp's CLI documentation](https://llama.app/docs/cli) and [interactive-mode issue](https://github.com/ggml-org/llama.cpp/issues/17933) cover the underlying chat flow. No relevant paper or indexed X discussion for this picker surfaced. Native X coverage remains unchecked. No novelty claim.

### Terminal chat KV reuse · 2027-01-01

Searched `llama.cpp common prefix prompt cache KV reuse chat n_past GitHub X exact token prefix SGLang RadixAttention`, `site:arxiv.org SGLang RadixAttention prefix KV reuse` and `site:x.com llama.cpp SGLang exact prefix KV cache chat turns`. [SGLang](https://arxiv.org/abs/2312.07104) uses a radix tree to share KV across requests. [llama.cpp's server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp) reuses cached token prefixes, as discussed in [#8860](https://github.com/ggml-org/llama.cpp/discussions/8860). This CLI retains one private cache and rewinds its cursor to an exact matching token prefix before appending the rest of the rendered prompt. Indexed X yielded no directly relevant results and authenticated X search was unavailable. No novelty claim.

## Picker PTY test deadline · 2027-01-01

Searched `arxiv flaky tests asynchronous wait timeout Luo empirical analysis flaky tests`, `github pexpect expect timeout EOF time monotonic expect_loop issue poll`, `site:github.com/pexpect/pexpect issues expect timeout remaining time EOF pty read`, `site:x.com flaky test pexpect pty timeout poll EOF Rust` and `site:x.com pexpect PTY integration test timeout EOF flaky`. Indexed X yielded no relevant hits and direct X coverage was unavailable. [Flaky test research in Rust](https://arxiv.org/abs/2502.02760) identifies asynchronous waits as a recurring cause. [Pexpect](https://github.com/pexpect/pexpect/blob/master/doc/overview.rst) documents buffered pattern matching and separate timeout and EOF handling, with a [public discussion](https://github.com/pexpect/pexpect/issues/406) showing deadline-based reads. This test uses the existing Unix descriptors and shares one monotonic deadline across both picker markers and child exit. No novelty claim.

## Apple bindings build time · 2027-01-01

Searched `objc2 default features compile time site:github.com/madsmtm/objc2`, `site:x.com objc2 disabling default features compile time Rust` and `site:arxiv.org Rust compile time Cargo features`. [Upstream CI](https://github.com/madsmtm/objc2/blob/main/.github/workflows/ci.yml) reduces debug information for checks. Here we restrict generated bindings to APIs used by the CLI. No directly relevant paper or indexed X thread surfaced. Native X was unavailable. No novelty claim.

## US baseline extension · 2027-01-01

Searched `Granite 4.1 3B tool calling`, `Gemma 4 E2B Q4_K_M`, `Muse Glimmer llama.cpp GGUF IQ2`, `site:github.com/ggml-org/llama.cpp Muse Glimmer`, `site:reddit.com/r/LocalLLaMA Muse Glimmer Mac memory SSD` and `site:x.com Muse Glimmer 8GB M2 benchmark`. See the earlier [systems search](systems.md) for Apple's flash inference paper and streaming engines. [IBM](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF) and [Gemma quantizations](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) offer resident controls. [Meta's GGUF release](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) distinguishes the main model and drafter. [Unsloth's files](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/tree/main) include a smaller IQ2 text option. [Upstream issue](https://github.com/ggml-org/llama.cpp/issues/26844) documents early loader failures. [Public MLX discussion](https://www.reddit.com/r/LocalLLaMA/comments/1vmo2sp/) used larger hardware and speculative decoding. No directly comparable M2 run surfaced on indexed X. Native X access remains limited. We test basic feasibility with the installed build.

### Runtime interpretation · 2027-01-01

Searched `llama.cpp 7b923e60a lazy-mode mmap no-repack`, `llama-model-loader per layer embeddings lazy mode`, `Gemma 4 E2B 2.3B 5.1B effective PLE parameters`, `Granite 4.1 3B dense vocabulary config`, GitHub benchmarks and indexed X for M2 Gemma throughput and lazy reads. No matching X result. [Gemma report](https://arxiv.org/abs/2607.02770), [Google's model card](https://huggingface.co/google/gemma-4-E2B-it), [IBM's configuration](https://huggingface.co/ibm-granite/granite-4.1-3b/blob/main/config.json) and [host placement discussion](https://github.com/ggml-org/llama.cpp/pull/30160) explain why file bytes and active computation differ. The [pinned loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-model-loader.cpp#L1389) only applies lazy row reads to flagged tensors. [Muse](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/muse-glimmer.cpp#L20-L47) sets no such flag. [Gemma](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/gemma4.cpp#L58) flags its per-layer token embeddings. Neither architecture provides evidence about the task accuracy of the selected GGUFs.

## Codex review gate · 2027-01-01

Searched `GitHub Actions pull_request_target issue_comment default branch events secure workflows concurrency commit statuses`, `Codex GitHub automatic code review security review @codex security review`, `site:github.com Codex GitHub review required status codex-review-state` and `site:x.com Codex GitHub required status security review GitHub Actions`. [GitHub's event and permission guidance](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target) and [OpenAI's automatic security review guidance](https://developers.openai.com/blog/building-security-review-into-your-sdlc-with-codex-security) provide the platform mechanisms. The [repository's PR #3 summary](https://github.com/thomasmmarshall/tetanus/pull/3#issuecomment-8282919646) shows the bot-authored versioned payload and an empty security review. The [PR #4 summary](https://github.com/thomasmmarshall/tetanus/pull/4#issuecomment-8282989739) shows a completed security review with null finding fields. The bot's summary describes its PR thumbs-up as confirmation that all reviews finished without findings. The gate combines the two current-head results into a single status and requires a fresh bot reaction when both security finding fields are null. Indexed X searches surfaced no relevant discussion. Native X and private discussions were outside coverage, and the summary payload has no public stability guarantee.

### Pending review recovery · 2027-01-01

Searched `GitHub Actions schedule issue_comment reactions workflow event commit statuses pending delayed schedule`, `site:github.com Codex Review Summary waiting security review GitHub Actions status pending missed comment event`, `site:arxiv.org continuous integration GitHub Actions lost scheduled events status polling cron pull request review` and `site:x.com Codex review security in progress GitHub status pending`. GitHub documents [comment and scheduled triggers](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows) and [commit status descriptions](https://docs.github.com/en/rest/commits/statuses). Public Codex reports describe [running reviews that do not finish](https://github.com/openai/codex/issues/55890) and [completed security reviews with null finding fields](https://github.com/openai/codex/issues/57326). The repository change uses its existing scheduled job to refresh missing or pending gate results after a missed summary update or late reaction. A review that Codex still reports as running stays pending and is identified by name. No directly relevant paper or indexed X discussion surfaced. Native X and private discussions were outside coverage. No novelty claim.

### Separate code and security checks · 2027-01-01

Searched `GitHub commit statuses multiple contexts required status checks branch protection distinct check name`, `site:github.com GitHub commit status separate code review security review contexts codex bot codex-review-state`, `site:arxiv.org code review security review required multiple status checks GitHub CI` and `site:x.com Codex separate security review GitHub required check status context`. GitHub documents [commit status contexts](https://docs.github.com/en/rest/commits/statuses) and [separately required checks from a specific GitHub App](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches). [Fleet's adoption guide](https://github.com/AnthonyPluth/fleet/blob/main/docs/adopting.md) describes a current-head Codex review gate. With security review paused, Tetanus publishes the code review context from the trusted bot summary. No directly relevant paper or indexed X discussion surfaced. Native X and private discussions were outside coverage. No novelty claim.

Searched `GitHub REST API base_ref_changed pull request issue events pagination`, `GitHub pull_request_target policy disabled repository pull_request edited base ref changed workflow`, `GitHub Commit pushedDate deprecated null head_ref_force_pushed afterCommit`, `site:arxiv.org GitHub pull requests base branch retarget required check reviews` and `site:x.com GitHub pull request retargeted base branch required checks review GitHub Actions`. GitHub lists [base reference changes as issue events](https://docs.github.com/en/rest/using-the-rest-api/issue-event-types#base_ref_changed) and documents the [paginated issue-events endpoint](https://docs.github.com/en/rest/issues/events#list-issue-events) and [workflow event policies](https://docs.github.com/en/actions/reference/security/securely-using-pull_request_target). Its [GraphQL commit reference](https://docs.github.com/en/graphql/reference/commits) lists `pushedDate` as unsupported, consistent with [public reports](https://github.com/orgs/community/discussions/24730). The Codex summary shows when reviews completed and which head they covered. It lacks the reviewed base. Tetanus requires a new PR and head commit after a base change. No directly relevant paper or indexed X thread surfaced. Native X was unavailable.

## Phase 2B structured SwiGLU masks · 2027-01-01

| Search terms | Nearest work and difference |
| --- | --- |
| `transformer FFN structured neuron pruning SwiGLU Wanda FLAP LLM Pruner activation magnitude Qwen` and `site:github.com neuron activation pruning Wanda FLAP LLM pruner SwiGLU neuron mask` | [Wanda](https://arxiv.org/abs/2306.11695) scores individual weights using input activation norms, [FLAP](https://arxiv.org/abs/2312.11983) scores structured feature removal with reconstruction compensation, and [LLM-Pruner](https://github.com/horseee/LLM-Pruner) uses coupled groups and recovery tuning. Phase 2B uses fixed per-layer channel counts with explicit magnitude and activation controls and no recovery tuning. |
| `language model selective MLP neuron pruning factual knowledge reasoning attribution integrated gradients knowledge neurons Qwen SwiGLU` and `site:github.com LLM-Pruner dependency groups SwiGLU gated FFN structured pruning FLAP reasonprune differential pruning factual reasoning Qwen` | [Knowledge Neurons](https://arxiv.org/abs/2104.08696) attributes known facts to neurons in masked language models. [Detecting and Pruning Prominent but Detrimental Neurons](https://arxiv.org/abs/2507.09185) uses integrated gradients for dataset-specific mechanisms. [reasonprune](https://github.com/latent-variable/reasonprune) already compares closed-book and inline importance for gated MLP pruning. Phase 2B independently tests ranking under Study 001's paired rule interventions, explicit same-width controls and a separate physical-compaction check. |
| `site:x.com reasonprune differential MLP pruning factual reasoning Cale Wanda Flap LLM-Pruner neuron structured`, `site:news.ycombinator.com neuron pruning language model factual recall reasoning Cale reasonprune` and `site:reddit.com/r/LocalLLaMA reasonprune Cale reasoning engine memorized trivia neuron pruning` | An [HN discussion](https://news.ycombinator.com/item?id=37583136) discusses removing low-activation channels and the risk to rare features. Indexed X and Reddit searches found no directly comparable run. Native X search and the reasonprune report site were inaccessible through the web tool. The reasonprune repository was accessible. |

The search did not establish novelty or independently replicate model results.

### Synthetic activation and magnitude controls · 2027-01-01

Searched `site:arxiv.org Wanda activation magnitude pruning FLAP structured channel activation held out`, `site:github.com Wanda FLAP activation channel pruning magnitude comparisons`, and `site:x.com Wanda activation magnitude pruning FLAP`. [Wanda](https://arxiv.org/abs/2306.11695) combines input activation norms with individual weight magnitudes. [FLAP](https://arxiv.org/abs/2312.11983) scores structured features and compensates their removal. A [TorchAO discussion](https://github.com/pytorch/ao/issues/2517) describes variants of Wanda's scoring rule. No relevant indexed X result surfaced. Here two single-signal rankings use the Phase 2B planner and compare same-width masks on constructed same-pattern and shifted activations in one fixed layer. Novelty remains open.

## Clean Cargo profiles in hosted CI · 2027-01-01

Searched `Cargo CI disable incremental debug build time github Rust cargo profile CARGO_INCREMENTAL CI`, `site:x.com CARGO_INCREMENTAL CI Cargo debug build time Rust` and `site:arxiv.org Rust Cargo incremental compilation CI build time profile`. The [Cargo Book](https://doc.rust-lang.org/cargo/reference/config.html#buildincremental) documents the environment override and the CI default in current Cargo documentation. [objc2 CI](https://github.com/madsmtm/objc2/blob/main/.github/workflows/ci.yml) reduces debug information. This trial applies the flags to the repository's Linux job and measures hosted workflow durations. No directly relevant paper or indexed X thread surfaced. Native X coverage was unavailable. No novelty claim.

## 2027-01-01 · Intact development profiles

Searched web index for `arxiv tau bench tool use multi turn tasks exact success`, `site:github.com llama.cpp server chat completions cache_prompt`, `site:reddit.com LocalLLaMA llama server tool calling small models` and `site:x.com llama.cpp tool calling benchmarks small models`. [Multi-turn synthetic training](https://arxiv.org/abs/2601.22607) uses verifiable rewards. [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/29001) raises cache effects and [local model discussion](https://www.reddit.com/r/LocalLLaMA/comments/1m2mdc8) concerns MCP. Here we compare intact models on paired fictional policies using a bounded text protocol without training. Indexed X surfaced a Muse launch, no matched study. Native X and exhaustive coverage unavailable. Novelty open.

## Streaming terminal Markdown · 2027-01-01

Searched `llama.cpp llama-cli markdown rendering stream display terminal github conversation output color logs pipes`, `terminal streaming Markdown LLM rendering line ANSI code fence aichat github llm rich terminal arxiv X`, `site:arxiv.org terminal LLM streaming markdown rendering command line` and `site:x.com terminal streaming markdown LLM CLI formatting`. [streamd](https://github.com/Gaurav-Gosain/streamd) and [mdANSI](https://github.com/justinhuangai/mdansi) render streamed Markdown at broader scope. [llama.cpp's transcript discussion](https://github.com/ggml-org/llama.cpp/issues/25404) covers output redirection and simple I/O. The installed [llama.cpp console](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/common/console.cpp) opens the terminal directly for advanced editing and its [transcript export](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/tools/cli/cli-context.cpp) writes completed turns. Tetanus styles existing Markdown markers and headings in its interactive console, retaining the original visible text. No relevant paper or indexed X result surfaced. Native X coverage remains unchecked. No novelty claim.

## Model-specific Metal inference · 2027-01-01

Search record for the [proposed engine experiments](../experiments/engine/tasks.md). Novelty remains open.

- Searched `site:arxiv.org apple silicon metal LLM decode bandwidth kernel fusion inference`, `site:github.com rust Metal inference Qwen3 Metal fused kernels inference engine`, `site:github.com/ggml-org/llama.cpp Metal fusion mul_mv q4_K flash attention discussion` and `site:github.com/ggml-org/llama.cpp qwen35 gated delta net Metal performance discussion`. [BaseRT](https://arxiv.org/abs/2607.00501) reports native Metal speedups on different chips. [infero](https://github.com/jackwangfeng/infero) already combines Rust and Metal. Compare [MLX packed kernels](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h), [llama.cpp matrix discussion](https://github.com/ggml-org/llama.cpp/issues/5197) and [Qwen3.5 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35.cpp). Our question concerns matched weights, memory pressure and whole requests on one 8 GB M2. Published speedups have not been reproduced here.
- Searched `site:arxiv.org LLM pruning hardware aligned widths latency structured pruning feed forward`, `site:arxiv.org LLM prefix caching RadixAttention SGLang` and `site:github.com/ggml-org/llama.cpp discussion prompt cache reuse prefix`. [Hardware-aware structured pruning](https://arxiv.org/abs/2610.15781), [prefix scheduling](https://arxiv.org/abs/2502.04677) and [llama-server prefix sharing](https://github.com/ggml-org/llama.cpp/discussions/30664) overlap. Separate equal-coordinate compaction from changing widths and test exact policy-prefix reuse under a single-user memory cap. For conditional streaming and precision trials reuse the [systems bibliography](systems.md) and refresh before scheduling.
- Searched `site:x.com llama.cpp Metal Apple silicon inference bandwidth qwen` and `site:x.com prefix caching llama.cpp Metal Apple Silicon inference`. No directly comparable indexed evidence surfaced. Native X, private discussions and exhaustive implementation comparisons were outside coverage.

## Packed GGUF decode on Metal · 2027-01-01

- Literature searches for `BaseRT Apple Silicon LLM decode packed quantized Metal matrix vector Q4_K arxiv` found [BaseRT](https://arxiv.org/abs/2607.00501), which uses format-specialized native Metal GEMV for decode. Its M3 and M4 Pro throughput does not establish performance for this M2 implementation.
- Repository and discussion searches for `llama.cpp ggml metal kernel_mul_mv_q4_K_f32 kernel_mul_mv_q6_K_f32 packed decode github` found the pinned [GGML block declarations](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/ggml/src/ggml-common.h), [Metal layout discussion](https://github.com/ggml-org/llama.cpp/issues/5197) and [M5 Q4_K row and SIMD group tuning discussion](https://github.com/ggml-org/llama.cpp/issues/19303). The pinned Metal source view was inaccessible via web search. E05 starts with one SIMD group per row, byte-indexed GGUF reads and FP32 arithmetic for an untimed check. Kernel geometry remains a later empirical decision.
- Public web searches for `site:x.com llama.cpp Metal Q4_K Q6_K matvec packed decode llama.cpp` and `site:x.com mlx llama.cpp Apple Metal quantized matvec Q4_K decode` yielded no verifiable matching X discussion. Direct X coverage remains unverified. No novelty claim.

### Packed decode floating-point calibration · 2027-01-01

Searches for `Hallman Ipsen floating point summation error cancellation sum absolute terms mixed precision arxiv GEMV validation` and `site:github.com ggml llama.cpp test backend ops normalized mean squared error Q4_K Q6_K GPU matvec validation cublas cpu oracle` surfaced [Hallman and Ipsen](https://arxiv.org/abs/2203.15928), [LAProof's GEMV accuracy development](https://verinum.org/LAProof/LAProof.accuracy_proofs.vec_op_acc.html) and [llama.cpp backend comparisons](https://github.com/ggml-org/llama.cpp/discussions/34057). The first two characterize summation and GEMV error. The backend comparison checks a CPU kernel against GGML values. E05 uses independent GGML row materialization and F64 accumulation to compare two Metal paths on the same serialized fixture, including cancellation and zero work. The query `site:x.com floating point cancellation sum of absolute products dot product GPU FP32 error tolerance calibrated` returned no verifiable directly relevant X result. Direct X access was unverified. Novelty remains open.

### E05 planted packing faults · 2027-01-01

Searched `mutation testing negative controls packed bitfields numerical oracle quantization packing dequantize tests software testing paper offutt mutation analysis`, `site:github.com ggml-org llama.cpp dequantize_row_q4_K Q6_K scale bits test quantization pack high bit unit tests` and `site:x.com llama.cpp Q4_K Q6_K quantization packed scale bits dequantization test mutation`. [Selective mutation testing](https://people.cs.gmu.edu/~tr-admin/papers/ISSE-TR-94-00.pdf), [GGUF Python dequantizers](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/quants.py) and [GGML quantizer checks](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-quantize-perf.cpp) cover selective faults, format layout and dequantization respectively. E05 plants four single-bit faults in the fixture writer output and checks fixed probe lanes with hand-computed values on the host. The indexed X search uncovered no verifiable matching discussion. Direct X access was unverified. Novelty remains open.

### E05 packed embedding lookup · 2027-01-01

Searched `llama.cpp Metal kernel_get_rows_q4_K q6_K embedding quantized rows GGUF kernel get_rows GitHub ggml`, `site:github.com/ggml-org/llama.cpp "kernel_get_rows_q4_K" "kernel_get_rows_q6_K" ggml Metal`, `MLX Metal quantized embedding gather dequantize only selected rows take arxiv Apple Silicon quantized embeddings` and `site:arxiv.org quantized embedding lookup inference row dequantization embedding matrix native GPU`. [llama.cpp Metal GET_ROWS logs](https://github.com/ggml-org/llama.cpp/issues/15977) show native quantized row lookup, [MLX QuantizedEmbedding](https://ml-explore.github.io/mlx/build/html/python/nn/_autosummary/mlx.nn.QuantizedEmbedding.html) exposes quantized embedding lookup, and [Post-Training 4-bit Quantization on Embedding Tables](https://arxiv.org/abs/1911.02079) addresses embedding compression in recommender systems. E05 selects rows by checked host token offsets and expands their original K blocks into a GPU-resident FP32 buffer for runtime integration. The indexed search `site:x.com llama.cpp Metal quantized embeddings get_rows Q4_K GPU dequantize` yielded no verifiable directly relevant result. Direct X access remained unverified. Novelty remains open.

### E05 serial packed prefill · 2027-01-01

Searched `llama.cpp metal Q4_K Q6_K prompt prefill repeated matvec instead of matmul narrow batch kernel min rows discussion ggml Metal`, `BaseRT Metal prefill quantized GEMV loop matmul batch short prompt Apple Silicon LLM paper`, and `site:x.com llama.cpp Metal prompt prefill repeated matvec Q4_K batch GEMM`. [BaseRT](https://arxiv.org/abs/2607.00501) uses a dedicated prefill path and [llama.cpp few-row Metal kernels](https://github.com/ggml-org/llama.cpp/pull/30065) reuse quantized weights in matrix multiplication. The E05 control repeats an existing matvec in one encoder to keep the arithmetic and original packed layout fixed for integration and comparison with a tiled path. The indexed X queries yielded no verifiable directly relevant posts. Native X and private discussions were unavailable. Novelty remains open.

### Optional F32 rotated K sequence tap · 2027-01-01

Searched `llama.cpp Qwen3 rotated k RoPE fp16 kv cache pre cache internal trace K debug attention llama-graph cpy_k discussion`, `Hugging Face Transformers Qwen3 modeling query key rotary apply_rotary_pos_emb past_key_values update GitHub`, and `site:x.com Qwen3 rotated key RoPE cache pre rounding float16 trace`. [Transformers Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) and the [llama.cpp cache graph](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp) expose the boundary between RoPE and the cache update. A [llama.cpp cache discussion](https://github.com/ggml-org/llama.cpp/discussions/8377) considers storing keys before rotation. This diagnostic exports the same F32 key used for the existing F16 cache store, after rotation, and checks it across partitions. Indexed X results had no directly matching discussion. Direct X access remained unverified. Novelty remains open.

### Qwen3 final RMSNorm and raw vocabulary output · 2027-01-01

Searched `Qwen3 final RMSNorm lm_head all logits tied weights Transformers Qwen3 modeling llama.cpp GGUF GPU full logits`, `Qwen3 full vocabulary logits final norm logits_to_keep all token raw score llama.cpp ggml output rows discussion`, `Qwen3 output normalization logits output dimension 151936 GGUF reference shape ggml llama.cpp output tensor`, `site:github.com llama.cpp wrong tensor shape output.weight vocabulary GGUF expected dimensions` and `llama.cpp graph final norm logits output tensor n_outputs n_batch ggml graph source github`. The [pinned llama.cpp Qwen3 graph](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp) and [Transformers Qwen3](https://huggingface.co/docs/transformers/v4.53.0/en/model_doc/qwen3) expose final normalization and the vocabulary projection, with tied or explicit weight resolution and optional logits row selection. The E10 parity operator takes already resolved original GGUF weights and full raw logits for every active token.

Searched `Metal compute buffer binding byte offset alignment Apple device shader F32 matrix packed ggml` and `tensor view base position range provenance binding overlap activation memory planner ggml Metal offsets final logits layer github`. [Apple device-buffer alignment](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbuffer(_:offset:index:)), [GGUF logical/storage convention](https://github.com/ggml-org/llama.cpp/discussions/21639), [GGML Metal offset handling](https://github.com/ggml-org/ggml/blob/master/src/ggml-metal/ggml-metal-ops.cpp) and [llama.cpp graph-view tests](https://github.com/ggml-org/llama.cpp/blob/master/tests/test-export-graph-ops.cpp) distinguish tensor shape and byte views. Here the portable validator checks exact extents and the layout adapter separately proves active-position and final-layer provenance. Indexed queries `site:x.com llama.cpp Qwen3 full logits final norm output projection prefill token rows`, `site:x.com "Qwen3" "logits" "final" "RMSNorm"`, `site:x.com Qwen3 GGUF output weight logits tensor shape alignment Metal` and `site:x.com Metal tensor output binding wrong offset retained activations logits` yielded no usable directly relevant posts. Direct X access was unverified. Novelty remains open.

## E07 bounded causal Metal attention · 2027-01-01

Search date 2027-01-01. Literature queries: "online normalizer softmax Milakov Gimelshein FlashAttention causal bounded memory Rabe Staats arxiv" and "Rabe Staats Self-attention Does Not Need O(n2) Memory arxiv". Repository and discussion query: "github mlx Metal scaled dot product attention causal online softmax grouped attention llama.cpp metal flash attention". Public X queries: 'site:x.com "Flash Attention" "Metal" MLX' and "site:x.com Apple Metal FlashAttention online softmax MLX causal attention bounded memory". The searches returned no usable X discussions. Indexed results may omit login-gated or unindexed posts.

[Milakov and Gimelshein](https://arxiv.org/abs/1805.02867) give the running softmax normalizer. [Rabe and Staats](https://arxiv.org/abs/2112.05682) extend the running accumulation to memory-efficient attention. [FlashAttention](https://arxiv.org/abs/2205.14135) tiles exact attention to reduce data movement. [MLX Metal SDPA](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/scaled_dot_product_attention.cpp) and [vLLM Metal](https://github.com/vllm-project/vllm-metal/blob/main/vllm_metal/metal/README.md) already implement Metal attention variants. Public [MLX issue #3404](https://github.com/ml-explore/mlx/issues/3404) discusses reading a quantized cache directly in the kernel. E07 uses a single SIMD group per query head and retains F16 K/V to provide a bounded-scratch baseline with an independent numerical control. It makes no algorithmic novelty or speed claim.

## Metal dispatch and numerical screens · 2027-01-01

Searched `Metal GPU compute dispatch threadExecutionWidth maxTotalThreadsPerThreadgroup Apple pipeline`, `site:github.com ggml metal dispatchThreadgroups llama.cpp pipeline`, `site:arxiv.org Apple GPU Metal inference dispatch overhead BaseRT`, `site:github.com/ggml-org/llama.cpp discussions Metal Q4_K mul_mm prompt dequantize` and `site:arxiv.org Metal Apple Silicon quantized matmul prefill tiling inference`. [Apple](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes) describes pipeline-specific limits. [BaseRT](https://arxiv.org/abs/2607.19438) targets newer hardware. [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/issues/23752) highlights overheads on Metal. Here we separate packed decode from a dense prompt control and charge staging explicitly.

Searched `site:github.com/pytorch/pytorch assert_close rtol atol near zero issues` and `site:arxiv.org numerical accuracy GPU floating point reduction summation error`. [PyTorch](https://docs.pytorch.org/docs/stable/testing.html#torch.testing.assert_close) uses a reference-relative bound. [Hallman and Ipsen](https://arxiv.org/abs/2107.01604) study summation errors. Our test helper distinguishes collecting errors from applying a frozen bound and rejects nonfinite values. No directly applicable tolerance emerged. Indexed X queries `Metal threadExecutionWidth compute dispatch Apple GPU`, `Metal Apple Silicon quantized matmul prefill` and `assert_close atol rtol floating point near zero` yielded no useful matches. No native X access. Novelty remains open.

## Lane-strided packed Metal projection · 2027-01-01

Searched `llama.cpp Metal mul mv q4_K q6_K SIMD block unpack vector optimization GitHub discussion`, `literature fused weight dequantization matrix vector Apple Metal SIMD low bit llama.cpp Q4_K`, and `site:x.com llama.cpp Metal Q4_K Q6_K matrix vector quantization SIMD`. [llama.cpp's Metal disassembly discussion](https://github.com/ggml-org/llama.cpp/discussions/2279) describes a Q4_0 design assigning a weight block per lane and applying integer-code tricks. [Its Metal verify discussion](https://github.com/ggml-org/llama.cpp/issues/25618) reports effects from changing scale placement and SIMD reductions. Here 32 lanes still follow the existing per-block column sequence, with shared packed-byte extraction and fixed tile sizes. Indexed X yielded no relevant result. Native X was unavailable. Novelty remains open.

## Tiled Metal prompt projection · 2027-01-01

Searched `Metal tiled matrix multiplication prefill Apple Silicon MLX Steel llama.cpp github threadgroup matrix multiplication MSL`, `arxiv Apple silicon GPU tiled matrix multiplication Metal prefill MLX GEMM`, `site:github.com mlx discussion Metal matmul tile ragged prefill GEMM llama.cpp` and `site:x.com Metal Apple silicon prefill tiled GEMM MLX`. The [llama.cpp Metal selector](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.cpp) uses SIMD-group matrix operations and varies tiling for narrow workloads. A [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/issues/15228) discusses threadgroup-memory tiling on older devices. [Metal matrix multiplication examples](https://github.com/bkvogel/metal_performance_testing) compare straightforward and register-tiled dense multiplication. [BaseRT](https://arxiv.org/abs/2607.19438) uses Metal 4 tensor operations on M5. The E07 fixture compares explicit 16×16 threadgroup staging with repeated scalar dot products on flat FP32 views for the M2 and checks tails and caller-owned offsets. [Apple's compute binding guidance](https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/setbuffer%28_%3Aoffset%3Aindex%3A%29) specifies element alignment for device pointers. No directly relevant indexed X post surfaced. Native X and private discussions were outside coverage. Novelty remains open.

## Dense FP32 prompt calibration · 2027-01-01

Searched `Hallman Ipsen floating point summation deterministic probabilistic error cancellation compensated summation arxiv`, `site:github.com pytorch assert_close rtol atol near zero cancellation numerical accuracy matrix multiplication issues`, `SplitMix64 Steele Lea Flood Faster Splittable Pseudorandom Number Generators source reproducible test fixtures SplitMix Vigna` and `site:x.com GPU FP32 dot product cancellation relative error FMA numerical validation matmul`. E07 uses a fixed generator stream and exact stored input bytes. It varies dot-product conditioning with planted cancellation, reports independent FP64 residuals, and leaves tolerance selection to the numerical owner. No directly comparable indexed X discussion surfaced. Native X and private discussions were unavailable. [Hallman and Ipsen](https://arxiv.org/abs/2203.15928) · [PyTorch comparison discussion](https://github.com/pytorch/pytorch/issues/61844) · [SplitMix paper](https://gee.cs.oswego.edu/dl/papers/oopsla14.pdf) · [SplitMix64 reference](https://prng.di.unimi.it/splitmix.c)

## Qwen3 Metal RMSNorm · 2027-01-01

Searched `Qwen3 technical report QK normalization head dimension Hugging Face transformers Qwen3RMSNorm q_norm k_norm before rope github`, `Root Mean Square Layer Normalization Zhang Sennrich 1910.07467 scale invariance`, `site:github.com/ml-explore/mlx rms_norm.metal rms norm simd_group metal kernel`, `site:github.com/ggml-org/llama.cpp rms_norm Metal simd_sum ggml metal discussions issue`, `LAPACK SLASSQ scaled sum of squares avoids overflow Blue Anderson single precision github`, `Metal Shading Language frexp ldexp thread int floating point function MSL frexp shader` and `site:x.com Apple Metal RMSNorm kernel MLX Qwen3 QK norm Apple silicon`. Qwen3 supplies per-head Q and K gains. MLX provides a Metal kernel and a narrowed-stride fault report. LAPACK provides a precedent for scaled sum-of-squares arithmetic. The baseline here checks 32-bit layout bounds on caller-owned FP32 views, power-of-two scaling and independent per-row output on an M2. No directly comparable indexed X discussion surfaced. Native X and private discussions were outside coverage. [RMSNorm paper](https://arxiv.org/abs/1910.07467) · [Qwen3 report](https://arxiv.org/abs/2505.09388) · [Qwen3 forward](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/qwen3/modeling_qwen3.py) · [MLX kernel](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/rms_norm.metal) · [MLX stride report](https://github.com/ml-explore/mlx/issues/4605) · [SLASSQ](https://github.com/Reference-LAPACK/lapack/blob/master/SRC/slassq.f90)

## Ternary core on Apple Silicon · 2027-01-01

Searched `site:arxiv.org ternary quantization aware training BitNet b1.58 ternary training TriLM`, `site:arxiv.org lookup table language model inference LUT GEMM T-MAC`, `site:github.com ternary bitnet metal Apple silicon kernels ternary`, `site:github.com ggml-org llama.cpp ternary Metal TQ1_0 TQ2_0 discussion` and `site:x.com BitNet ternary Metal M2 inference`.

[BitNet b1.58](https://arxiv.org/abs/2402.17764) motivates training ternary weights. [BitNet](https://github.com/microsoft/BitNet) and [T-MAC](https://arxiv.org/abs/2407.00088) provide low-bit execution precedents. The [llama.cpp group-format discussion](https://github.com/ggml-org/llama.cpp/discussions/22019) and [BitNet ARM layout report](https://github.com/microsoft/BitNet/issues/585) motivate explicit group ordering and independent cross-boundary fixtures. These discussions do not establish an M2 Metal result. The [planned comparison](../experiments/engine/ternary.md) asks whether a layout selected on retained SwiGLU shapes earns a training run and improves exact decisions per joule over equally compact Q4. No relevant indexed X result surfaced. Native X and private discussions were outside coverage. Novelty remains open.

## Development contrast aggregation · 2027-01-01

Searched `site:arxiv.org benchmark evaluation paired robustness consistency group accuracy contrast sets`, `site:github.com/EleutherAI/lm-evaluation-harness/issues group exact match evaluation subtasks` and `site:x.com benchmark paired group accuracy prompt evaluation`. [How Much Consistency Is Your Accuracy Worth?](https://arxiv.org/abs/2310.13781) considers correctness over related examples. [Harness issue 3986](https://github.com/EleutherAI/lm-evaluation-harness/issues/3986) discusses missing aggregates from mismatched metric names. Here a fixed development roster binds keys to prompts and distinguishes an observed change from two correct answers. No relevant indexed X result surfaced and native X was unavailable. Novelty remains open.

## Inline terminal Markdown · 2027-01-01

Searched “terminal streaming markdown inline table syntax highlighting streamdown” (GitHub), “streaming markdown terminal LLM rendering highlight” (arXiv), “streamdown terminal markdown streaming tables” (X) and “streaming markdown terminal tables buffering” (GitHub issues). [Day 50 Streamdown](https://github.com/day50-dev/streamdown) renders terminal tables and code. [Vercel Streamdown](https://github.com/vercel/streamdown) handles incomplete web Markdown. [Claude Code issue 67834](https://github.com/anthropics/claude-code/issues/67834) reports repeated table redraws. Here we keep source punctuation and append once with bounded lookahead. No directly relevant paper or X post surfaced. Native X search unavailable. Novelty unknown.

## Format, arithmetic and retrieval diagnostics · 2027-01-01

| Search terms | Nearest work and difference |
| --- | --- |
| `JSONSchemaBench generating structured outputs from language models benchmark arXiv grammar constrained decoding Benchmarks` and `site:github.com ggml-org llama.cpp tools server response_format grammar GBNF chat completions grammar` | [JSONSchemaBench](https://arxiv.org/abs/2501.10868) evaluates compliance and the effect of constraints on task quality. The [llama.cpp server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) and [grammar discussion](https://github.com/ggml-org/llama.cpp/discussions/22408) document request-level grammar behavior. Here the same five-line parser, prompts and text tool interface score both decoding arms. |
| `Program of Thoughts Prompting disentangling computation from reasoning for numerical reasoning arxiv` | [Program of Thoughts](https://arxiv.org/abs/2211.12588) delegates arithmetic to an interpreter. Study 001 supplies two fixed policy-independent calculations to both worlds in the controlled arm. The model still selects and cites the rule. |
| `ToolSandbox benchmark stateful interactions tool execution arXiv few shot tool use Gorilla` and `site:reddit.com/r/LocalLLaMA grammar Qwen llama.cpp tool call structured output GBNF few shot example` | [ToolSandbox](https://aclanthology.org/2025.findings-naacl.65/) evaluates tool execution and final answers as separate milestones. The [llama.cpp community discussion](https://www.reddit.com/r/LocalLLaMA/comments/1i3r6iu) discusses tool schemas and grammar. Study 001 holds the read dispatcher fixed and compares a single worked exchange with zero examples. |
| `site:x.com llm structured generation JSONSchemaBench grammar constrained decoding` and `site:x.com llama.cpp Qwen GBNF few shot tool calls exact reading` | No directly comparable X result surfaced. Native X and exhaustive coverage were unavailable. Novelty remains open. |

## Streamed Qwen3 GGUF parity · 2027-01-01

Searched `Qwen3 technical report 2505.09388 arxiv RMSNorm QK-norm RoPE Qwen3 modeling_qwen3 v4.51.3`, `gguf-py GGUFReader tensor data NumPy memmap ggml-org llama.cpp gguf-reader.py`, `site:github.com/ggml-org/llama.cpp Qwen3 perplexity logits compare Transformers llama.cpp Q4_K_M gguf-py dequantize`, `site:reddit.com/r/LocalLLaMA Qwen3 compare llama.cpp GGUF pytorch logits quantization` and `site:x.com Qwen3 llama.cpp GGUF logits PyTorch dequantize`.

The [Qwen3 report](https://arxiv.org/abs/2505.09388) describes the architecture. The [Transformers forward](https://github.com/huggingface/transformers/blob/v4.53.3/src/transformers/models/qwen3/modeling_qwen3.py) provides the split-half layer implementation. [GGML's reader and quantization tests](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/gguf-py/tests/test_quants.py) already check dequantization across independent implementations. [Qwen's runtime guide](https://github.com/QwenLM/Qwen3/blob/main/docs/source/quantization/llama.cpp.md) and a [public quantization benchmark](https://www.reddit.com/r/LocalLLaMA/comments/1tr9vzn/qwen3627b_quantization_benchmark/) compare quantizations using distribution-level metrics. Here the PyTorch control and the Rust reference read the same manifest-pinned quantized bytes and compare named intermediate activations and all logits on fixed short ID sequences. The control uses GGML only for reading and decoding the stored weights. Indexed X returned no direct comparison. Native X and a systematic survey of unpublished parity tests were unavailable. Novelty remains open.

The Rust-side search also covered `Qwen3 llama.cpp src models qwen3 GGUF RoPE NeoX QK norm Q4_K_M dequantization GGML reference parity Candle Rust GitHub`, `Candle Rust dequantize Q4K Q6K ggml implementation k_quants github GGUF` and `site:x.com llama.cpp Qwen Q4_K_M GGUF dequantization activations logits parity`. The [llama.cpp Qwen3 graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3.cpp), [GGML row dequantizers](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c) and [Candle's Q4_K and Q6_K layouts](https://github.com/huggingface/candle/blob/main/candle-core/src/quantized/k_quants.rs) give format and graph controls. Here the Rust program stages one layer and tiles the vocabulary projection to fit the target Mac. The additional indexed X search yielded no relevant results.

### Qwen3 runtime comparison · 2027-01-01

Web-index searches for `site:arxiv.org quantization llama.cpp reference logits comparison perplexity KL divergence`, `site:github.com ggml-org llama.cpp llama_get_logits_ith llama_batch_add perplexity`, `site:reddit.com LocalLLaMA llama.cpp logits CPU batched prompt differences`, `site:x.com llama.cpp logits batch size determinism`. [Quantization evaluation](https://arxiv.org/abs/2601.14277) considers Llama 3.1 at different precisions. [llama.cpp C API](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/include/llama.h) provides per-position logits. [Local user discussion](https://www.reddit.com/r/LocalLLaMA/comments/1va0kit) concerns CPU throughput. We hold GGUF bytes fixed and compare logits across execution paths on two Qwen3 ID sequences. Indexed X results were unrelated, native X inaccessible. Novelty remains open.

## Citation runner integration · 2027-01-01

Searched `site:arxiv.org lessons learned language model evaluations harness`, `site:github.com EleutherAI lm evaluation harness log_samples issues reproducibility`, `site:github.com/EleutherAI/lm-evaluation-harness/issues log_samples` and `site:x.com lm eval harness log_samples reproducibility`. [Lessons from the Trenches](https://arxiv.org/abs/2405.14782) addresses reproducible evaluation. The [EleutherAI harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/config/evaluate_config.py) supports sample logging and [issue 3196](https://github.com/EleutherAI/lm-evaluation-harness/issues/3196) discusses which outputs get preserved. We retain terminal replies for independent strict Rust scoring alongside system swap samples for a fixed paired schedule. No relevant indexed X discussion surfaced and native X was unavailable. Novelty remains open.

## Citation requirements and arithmetic · 2027-01-01

- Searches for `ALCE citation completeness citation recall ASQA ELI5 automatic evaluation GitHub Gao` and `Verifiability generative search engines citation recall Liu Zhang Liang` found [ALCE](https://arxiv.org/abs/2305.14627), its [evaluator](https://github.com/princeton-nlp/ALCE/blob/main/eval.py) and [Liu et al.](https://aclanthology.org/2023.findings-emnlp.467/). They assess support for generated claims. Here the scorer requires an exact set of available record IDs even if the answer could be inferred from fewer records.
- Searches for `arithmetic diagnostics LLM GSM-Symbolic perturbations calculator exact match` and `isolated arithmetic carry exact match BIG-bench` found [GSM-Symbolic](https://arxiv.org/abs/2410.05229), [templates](https://github.com/apple/ml-gsm-symbolic), [BIG-bench arithmetic](https://github.com/google/BIG-bench/blob/main/bigbench/benchmark_tasks/multistep_arithmetic/README.md) and [an arithmetic harness with a documented parsing issue](https://github.com/maxim-saplin/llm_arithmetic). Here each pair shares numbers and changes policy. The model must still choose which amounts to return. Keep parse errors distinct.
- GSM-Symbolic discussion searches on [Reddit](https://www.reddit.com/r/MachineLearning/comments/1g1wbir) and [Hacker News](https://news.ycombinator.com/item?id=41823822) surfaced debate about controls and inference. Searches for `site:x.com "GSM-Symbolic" Mirzadeh Apple` and `site:x.com "Enabling Large Language Models to Generate Text with Citations" Gao` yielded no verified directly comparable X result. The [linked X thread](https://x.com/MFarajtabar/status/1844456880971858028) was inaccessible. Novelty remains open.

## Instruct cache and native load barriers · 2027-01-01

Searched `site:arxiv.org file cache pollution direct IO sequential read cache bypass`, `site:github.com/ggml-org/llama.cpp "lazy" "token_embd" ggml_get_rows macOS`, `site:github.com issues F_NOCACHE macOS cache pollution read performance discussion` and `site:x.com F_NOCACHE macOS file cache pollution`. [Cache research](https://arxiv.org/abs/2111.03297) considers cache decisions. A [Mac streaming discussion](https://github.com/Helldez/BigMoeOnEdge/issues/179) concerns expert reads. The pinned [model loader](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-model-loader.cpp) can still request mmap prefetch. Here the intervention ends before native access. Separate host samples bracket backend initialization and model open. No relevant indexed X result appeared and native X was unavailable. Novelty remains open.

## Study 002 numerical run registration · 2027-01-01

Searched `Qwen3 4B Thinking 2507 Instruct 2507 template max tokens official github Hugging Face discussion`,
`budget controlled reasoning thinking tokens s1 simple test time scaling github independent evaluation`,
`site:github.com/ggml-org/llama.cpp discussion Qwen3 thinking budget forced end reasoning limit`,
`site:arxiv.org reasoning model matched test-time compute tokens budget accuracy overthinking efficiency benchmark`,
`site:x.com Qwen 4B 2507 thinking instruct token budget qwen` and
`site:x.com/Qwen_LM "4B" "Thinking-2507"`. Indexed X searches returned no usable posts. Native X was outside the accessible search.
The [Qwen3 repository](https://github.com/QwenLM/Qwen3) and
[Thinking model card](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)
describe separate 2507 checkpoints, native thinking boundaries and long-budget benchmarks.
[s1](https://arxiv.org/abs/2501.19393) and its
[repository](https://github.com/simplescaling/s1) test forced stops and extensions for test-time scaling.
The [llama.cpp budget discussion](https://github.com/ggml-org/llama.cpp/discussions/21445)
and a [parser issue](https://github.com/ggml-org/llama.cpp/issues/28182) illustrate
why the adapter must validate the actual token transition and receipt boundaries.
A [public checkpoint discussion](https://www.reddit.com/r/LocalLLaMA/comments/1mj7i8b/qwen34bthinking2507_and_qwen34binstruct2507/)
raises compute as a confound. The local [run registration](../experiments/002/registration.md) fixes
short caps, exact independent contrast scoring and a checkpoint-resident counterbalanced schedule.
Novelty remains open.

## 2027-01-01 · Study 002 physical dispatch

- `site:arxiv.org LLM benchmark harness reproducibility order effects inference evaluation changing batch sizes` found [Harness-Bench](https://arxiv.org/abs/2605.27922), which studies harness effects in agent workflows.
- `site:github.com/EleutherAI/lm-evaluation-harness/issues batch size changes results accuracy` surfaced a [reported accuracy mismatch](https://github.com/EleutherAI/lm-evaluation-harness/issues/2091). It does not establish a cause for this study.
- `site:github.com/ggml-org/llama.cpp/discussions swap mac context memory llama` found a [discussion of server conversation memory](https://github.com/ggml-org/llama.cpp/discussions/18488).
- `site:x.com LLM evaluation batch sizes reproducibility inference` returned no relevant indexed result. Native X search was unavailable.

Here six fixed arm orders balance sweep position, each worker holds a single checkpoint, and a separate token preflight binds generation to a reviewed plan. Nested swap samples and a full ledger preserve evidence on abort. Novelty remains open.

## Study 002 memory phase boundaries · 2027-01-01

Searched `site:arxiv.org inference profiling LLM model loading memory footprint phases`, `site:github.com llama.cpp issues memory pressure mac model loading context swap`, `site:github.com/ggml-org/llama.cpp/discussions macOS memory pressure swap loading models` and `site:x.com llama.cpp model loading memory pressure profiling`. [SelectInfer](https://arxiv.org/abs/2607.18081) studies selective loading. A [llama.cpp Metal issue](https://github.com/ggml-org/llama.cpp/issues/25937) discusses release without a prompt and a [Mac memory discussion](https://github.com/ggml-org/Llama-macOS/issues/58) concerns model limits. These do not diagnose the observed pressure. Here full verification and the native load remain unchanged while synchronous parent samples separate setup stages. No relevant indexed X result surfaced. Native X search was unavailable. Novelty remains open.

## Study 002 matched outcome reporting · 2027-01-01

Searched `contrast sets paired evaluation NLP Gardner CheckList behavior testing GitHub paired accuracy`,
`paired classification cross tab McNemar benchmark model assessment matched pairs descriptive`,
`site:github.com marcotcr checklist behavioral testing NLP invariance directional expectation`,
`site:aclweb.org Beyond Accuracy Behavioral Testing NLP Models CheckList`,
`site:x.com NLP contrast sets CheckList behavioral testing matched evaluation` and
`site:x.com marcotcr CheckList behavioral testing NLP contrast sets`. Indexed X
results were inconclusive. Native X was outside the accessible search.
[Contrast Sets](https://arxiv.org/abs/2004.02709) use local gold-changing edits.
[CheckList](https://github.com/marcotcr/checklist) also tests invariance.
The [minimal-pairs repository](https://github.com/heralddi/minimal-pairs)
aligns models on the same units to compare their successes. The local scorer
keeps paired correctness, observed label changes and incomplete receipts
separate and reports descriptive matched counts. Novelty remains open.

## Study 002 single-output reservation · 2027-01-01

Searched `site:arxiv.org chunked prefill Sarathi serving LLM`, `site:github.com/ggml-org/llama.cpp "n_outputs_max" graph reserve logits`, `"n_ubatch" "memory" site:github.com/ggml-org/llama.cpp/discussions/` and `site:x.com llama.cpp n_outputs_max logits memory reserve`. [SARATHI](https://arxiv.org/abs/2308.16369) schedules chunked prefills alongside decodes. The [llama.cpp implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp) and [batch terminology discussion](https://github.com/ggml-org/llama.cpp/discussions/10260) distinguish context and batch controls. The installed 7b923e60a header exposes output count limits independently. We keep the registered token batch fixed and cap graph output rows to match actual last-position requests. No relevant indexed X result surfaced and native X search was unavailable. Novelty remains open.

## Matched Qwen3 reasoning-budget harness · 2027-01-01

Searched `arxiv Qwen3 technical report thinking budget 2505.09388`, `Qwen3 technical report thinking budget 2507 instruct thinking apply chat template official huggingface Qwen`, `site:huggingface.co/Qwen/Qwen3-4B-Instruct-2507 enable_thinking not supported template`, `llama.cpp reasoning budget grammar Qwen3 thinking github discussion reasoning budget`, `site:x.com Qwen 4B Thinking 2507 QwenLM thinking budget`, and `site:x.com/QwenLM "Qwen3-4B-Thinking-2507" budget`. Indexed X searches yielded no relevant posts. Direct X coverage was unavailable.

The [Qwen3 technical report](https://arxiv.org/abs/2505.09388) describes hybrid mode selection and inference budgets. The [Qwen3 repository quickstart](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/quickstart.md) and the [Thinking-2507](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) and [Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) cards distinguish fixed-mode releases from original hybrid Qwen3. The [llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) describes a reasoning cap and optional forced closure message. Its [per-request budget discussion](https://github.com/ggml-org/llama.cpp/discussions/21445), [parser issue](https://github.com/ggml-org/llama.cpp/issues/28182) and [grammar interaction issue](https://github.com/ggml-org/llama.cpp/issues/20345) document failure modes at the transition into the final answer. This harness uses a backend-independent receipt contract, explicit phase accounting and the same constrained label set on paired synthetic cases. Novelty remains open.

## Darwin checkpoint verification cache control · 2027-01-01

Searched `site:arxiv.org file cache pollution direct IO sequential read cache bypass`, `site:github.com/apple-oss-distributions/xnu F_NOCACHE fcntl 0 macOS`, `site:github.com issues F_NOCACHE macOS cache pollution read performance discussion` and `site:x.com F_NOCACHE macOS file cache pollution`. No relevant indexed X results surfaced. Native X was inaccessible. The [XNU header](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/fcntl.h) defines descriptor-local `F_NOCACHE` as 48. The [BigMoeOnEdge discussion](https://github.com/Helldez/BigMoeOnEdge/issues/179) considers cache behavior during model reads. Study 002 confines the flag to the SHA-256 read and restores normal caching before passing the verified descriptor to native loading. Novelty and physical effects remain open.

## Exact development token inventory · 2027-01-01

Searched `LLM benchmark exact token counts chat template tokenizer request sequence length MLPerf llama.cpp vocab_only tokenize GGUF github discussions` and `site:x.com llama.cpp vocab_only chat template token counts preflight`. No relevant indexed X results surfaced. Native X search was inaccessible. The [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) describes embedded vocabulary and context metadata. The [llama.cpp tokenizer discussion](https://github.com/ggml-org/llama.cpp/discussions/26091) proposes testing exact token arrays across vocabularies and templates, and [WinML benchmark docs](https://github.com/microsoft/winml-cli/blob/main/docs/samples/gguf-llama-perf.md) describe fixed prompt IDs with sequence capacity checks. This inventory applies the registered checkpoint templates and exact token plans to each development cell, compares full budget capacity, and never starts inference. Novelty remains open.

## Offline Study 002 context budget audit · 2027-01-01

Searched `site:arxiv.org LLM context truncation token budget benchmark lost in the middle`, `site:github.com lm evaluation harness truncation context max length issues token budget` and `site:x.com LLM evaluation context truncation token prompt budget`. [Lost in the Middle](https://arxiv.org/abs/2307.03172) studies sensitivity to context position. The [lm-evaluation-harness API](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md) defines the combined input and output limit. Its public [over-length policy discussion](https://github.com/EleutherAI/lm-evaluation-harness/issues/3421) and [budget-alias report](https://github.com/EleutherAI/lm-evaluation-harness/issues/4487) illustrate how truncation can change what is evaluated. This offline cross-check uses complete per-arm maxima and fixed reserves to verify fit of the registered development grid. Indexed X yielded no relevant result and native X search was inaccessible. Novelty remains open.

## Fixed-mode checkpoint and token preflight · 2027-01-01

Searched `Qwen3 technical report Thinking 2507 template assistant think newline tokenizer llama.cpp tokenize add_special parse_special apply-template props GGUF GitHub`, `site:github.com/ggml-org/llama.cpp discussions Qwen3 Thinking 2507 grammar reasoning budget tokenize think token apply template`, and `site:x.com Qwen3-4B-Thinking-2507 template think token llama.cpp grammar tokenizer`. No relevant indexed X results surfaced. Direct X was inaccessible.

The [Qwen3 report](https://arxiv.org/abs/2505.09388) describes reasoning modes and budgets. The [Qwen3 quickstart](https://github.com/QwenLM/Qwen3) documents the fixed-mode Thinking opening delimiter in the prompt. The pinned [llama.cpp server contract](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/tools/server/README.md) exposes tokenizer and template operations without generation. Its [GBNF format](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) supports exact token rules, and [parser discussion](https://github.com/ggml-org/llama.cpp/issues/27661) documents ambiguity when ordinary delimiters occur inside thought. Here the check pins two converter templates, independently validates the single-turn boundary and gives the adapter canonical label token paths with a reserved terminator. Novelty remains open.

## Citation run telemetry · 2027-01-01

Searched the web and indexed repositories and discussions for `macOS vm_stat swapouts page size benchmark harness llama.cpp GitHub telemetry sha256 manifest benchmark`, `site:x.com macOS vm_stat swapouts llama.cpp benchmarking`, `site:x.com "vm_stat" "Swapouts" macOS` and Apple's documentation. [Apple's virtual memory guide](https://developer.apple.com/library/archive/documentation/Performance/Conceptual/ManagingMemory/Articles/VMPages.html) documents point sampling and measured page sizes. [A strata-mlx discussion](https://github.com/yibie/strata-mlx/issues/6) records before and after swap-outs for model startup. Tetanus already records both episode and process windows in the earlier [Study 001 diagnostics](../experiments/001/diagnostics-results.md). Citation telemetry adds validation of the registered manifest and settings plus abort records. The indexed X queries returned no relevant results, and direct X search was unavailable. No novelty claim.

### E00 arm supervision · 2027-01-01

Searched public literature, repositories and indexed discussions for `MLPerf Inference LoadGen compliance run harness fail fast benchmark process paired reproducibility GitHub hyperfine warmup` and `site:x.com MLPerf LoadGen reproducible benchmark process warmup verification`. No usable indexed X result surfaced. Direct coverage was unavailable. MLPerf LoadGen separates load generation, logging and validation from the model implementation. E00 reuses its repository-local collector as a live arm gate for a frozen paired local schedule, including host swap evidence and replay receipts. Novelty remains open. [MLPerf LoadGen](https://github.com/mlcommons/inference/tree/master/loadgen) · [MLPerf rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)

### Matched engine replay · 2027-01-01

Searched public literature, repositories and discussions for `llama.cpp llama-bench historical synthetic random token IDs replay llama_batch logits KV positions github discussion`, `MLPerf inference LLM benchmark fixed token IDs replay deterministic prefill decode benchmarking workload replay paper llm`, and `site:x.com llama-bench synthetic random tokens prefill decode benchmark llama.cpp`. No usable X result surfaced through the search index. Direct X coverage was unavailable.

The pinned llama-bench source is the closest shape and settings control. It generates its inputs internally with libc RNG, while E01 exports a platform-independent stream and checks per-batch work. XPerf describes replaying captured output token IDs to control decode length and routing, while E01 uses invented inputs for a single local dense model and checks positions, logits requests, cache depth and placement. MLPerf provides the broader precedent for fixed workload and output validation rules. The repository’s existing short llama.cpp CPU probe already submits explicit IDs and checks logits. E01 freezes a distinct Metal workload contract. Novelty remains open. [Pinned llama-bench source](https://raw.githubusercontent.com/ggml-org/llama.cpp/7b923e60a/tools/llama-bench/llama-bench.cpp) · [XPerf](https://arxiv.org/abs/2608.20376) · [MLPerf rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) · [CPU probe](../experiments/qwen3-reference/runtime/protocol.md)

### E01 llama.cpp capture adapter · 2027-01-01

Searched `llama.cpp llama_model_dev_layer llama_model_dev_output llama_memory_seq_pos_max C API metal replay llm measurement github XPerf` and `site:x.com llama.cpp C API batch decode synchronize benchmarking`. No usable X result surfaced in the public index and direct coverage was unavailable. The pinned llama-bench synchronizes prompt and serial decode and the existing repository CPU parity probe submits explicit token IDs. E01 uses the installed pinned API with fixed token input, observes fresh context boundaries and retains validated receipts alongside request telemetry. XPerf is a nearby replay precedent focused on traced serving workloads. Novelty remains open. [Pinned llama-bench](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/tools/llama-bench/llama-bench.cpp) · [CPU parity probe](../experiments/qwen3-reference/runtime/probe.c) · [XPerf](https://arxiv.org/abs/2608.20376)

## Synthetic SwiGLU compaction · 2027-01-01

Searched `site:arxiv.org SliceGPT FLAP gated MLP row column structured pruning compaction dense mask equivalence`, `site:github.com reasonprune SwiGLU gate up down slice structured pruning`, `site:github.com/latent-variable/reasonprune slicing gate up down prune model`, `site:x.com SwiGLU SliceGPT structured pruning gate up down compaction dense` and `site:x.com "SliceGPT" pruning rows columns`. The indexed X search surfaced no relevant posts. [SliceGPT](https://arxiv.org/abs/2401.15024) reduces model dimensions with transformed dense matrices. [reasonprune](https://github.com/latent-variable/reasonprune) reports SwiGLU channel pruning and checkpoint slicing. The [PyTorchSim discussion](https://github.com/PSAL-POSTECH/PyTorchSim/issues/244) surfaced an independent gate/up split-shape concern. E16 fixes the retained set and checks scalar equivalence, physical element ordering and whole-group scale preservation on synthetic layers. Novelty remains open.

### Exact ternary scale preservation · 2027-01-01

Searched for `exact quantized channel pruning repacking group scale preserve ternary LLM GitHub GPTQ group scales`, `site:arxiv.org ternary weight groupwise quantization scales BitNet pruning`, and `site:x.com GPTQ group scales pruning repacking exact scale`. No useful indexed X discussion surfaced. [GPTQModel's group-aware discussion](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ) describes limiting permutations to preserve quantization groups. [JointQ](https://arxiv.org/abs/2611.20384) allows scale refitting with integer codes held fixed. E16 tests exact preservation across original group boundaries while holding ternary signs fixed and copying stored scale bits. Novelty remains open.

## Equal-byte precision study · 2027-01-01

Searched literature, repositories and public discussion for `mixed precision quantization exact target bit rate byte budget knapsack fixed uniform llm HAWQ SliM-LLM padding metadata GitHub` and indexed X for `site:x.com mixed precision LLM quantization knapsack exact bit budget ExLlama llama.cpp`. Native X search was unavailable and indexed X returned no relevant discussion.

[SliM-LLM](https://arxiv.org/abs/2405.14917) budgets groupwise precision informed by salience. [HAWQ](https://arxiv.org/abs/1905.03696) uses Hessian spectra for layerwise selection. [RAM](https://arxiv.org/abs/2609.33923) allocates under exact byte budgets using propagated error proxies. [GPT-QModel](https://github.com/ModelCloud/GPTQModel/blob/main/docs/quantization-config-design.md) distinguishes the quantized payload from the full checkpoint size. This offline control uses tiny fully enumerated byte allocations, an in-band header and row alignment, and directly scores invented weights. Novelty remains open.

## Synthetic grouped low-bit reconstruction · 2027-01-01

Searched the public web, literature and repositories for `LLM low bit grouped mixed precision ternary quantization BitNet GPTQ SpQR reconstruction group scales padding llama.cpp github` and indexed X for `site:x.com ternary BitNet absmean group quantization mixed precision SpQR`. Native X search was unavailable and indexed X returned no relevant posts. Public repository documentation and method descriptions were accessible.

[BitNet.cpp](https://arxiv.org/abs/2502.11880) compares ternary encodings for trained weights. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) documents a 128-weight FP16-scaled base-3 post-training format and tensor-level mixed-precision selection. [GPT-QModel](https://github.com/ModelCloud/GPTQModel/blob/main/README.md) documents per-group bit allocation in SliM-LLM and group-scale refinement in Iterative-GPTQ. [SpQR](https://htor.inf.ethz.ch/publications/img/2024_iclr_spqr.pdf) keeps individual outliers at higher precision. This study keeps T01's fixed two-bit codes, considers upgrading entire groups and checks exact payload/reconstruction on invented matrices under weight SSE. No novelty claim.

## E07 near-zero attention calibration · 2027-01-01

Searched "floating point cancellation binary16 near zero test numerical attention oracle github allclose" and "site:x.com fp16 cancellation attention softmax near zero testing github". Indexed X returned no usable posts. Direct X coverage was unavailable. [InterflopBench](https://github.com/interflop/InterflopBench) groups floating-point examples by numerical failure mechanism. The [Floating-Point-ALU regression suite](https://github.com/Shayan-Amz/Floating-Point-ALU) includes near-cancelling binary operands. The E07 fixture puts an exactly representable binary16 residual in paired, equal-score values within a causal prefix. It verifies that the higher-precision oracle produces near-zero outputs and measures numerical error without establishing an acceptance threshold. Novelty remains open.

## Retrospective policy and citation audit · 2027-01-01

Searched `site:arxiv.org contrast sets minimal pairs counterfactual evaluation shortcut baselines hypothesis only`, `site:github.com allenai contrast sets evaluation checklists directional expectation`, `site:arxiv.org citation correctness completeness ALCE evidence minimum attribution`, `site:github.com/princeton-nlp/ALCE/issues citation recall precision`, `site:reddit.com/r/MachineLearning benchmark shortcuts language models evaluation reasoning benchmarks` and `site:x.com contrast sets NLP shortcut counterfactual evaluation`. [Contrast sets](https://arxiv.org/abs/2004.02709) and their [repository](https://github.com/allenai/contrast-sets) examine local decision boundaries. [ALCE](https://arxiv.org/abs/2305.14627) and its [evaluation code](https://github.com/princeton-nlp/ALCE/blob/main/eval.py) assess attribution. [Public benchmark discussion](https://www.reddit.com/r/MachineLearning/comments/1rsdify) raises interpretation limits. Here we separate decision changes from invariance and exact record membership on retained synthetic development data. No relevant indexed X result surfaced, native X was unavailable and the ALCE issue query returned code rather than specific discussion. Novelty remains open.

For matched controls searched `site:arxiv.org CheckList behavioral testing NLP invariance directional expectation`, `site:github.com marcotcr checklist invariance`, `site:reddit.com reasoning benchmark shortcut dataset contamination controls` and `site:x.com NLP checklist invariance testing shortcut`. [CheckList](https://arxiv.org/abs/2005.04118) and its [implementation](https://github.com/marcotcr/checklist) motivate changes that should preserve answers alongside directional edits. Here a present receipt and an unchanged answer must coexist. No relevant indexed discussion surfaced for the latter two searches.

## Model size and reasoning budgets · 2027-01-01

Searched `Qwen3 technical report scaling 0.6B 1.7B 4B thinking non-thinking budget benchmark`, `Qwen3 4B thinking budget 512 1024 2048 benchmark paper overthinking Qwen3 1.7B`, `github llama.cpp Qwen3 thinking enable_thinking chat template Qwen3 2507 max tokens Mac M2 8GB Q4`, `site:github.com/ggml-org/llama.cpp Qwen3 2507 reasoning budget chat template enable thinking forced close`, `Qwen3 4B 1.7B thinking comparison 8GB M2 Mac reddit X discussion`, `site:x.com Qwen3 4B Thinking 2507 benchmark budget qwen`, `site:x.com/QwenLM Qwen3 4B Thinking 2507 Instruct launch` and `site:huggingface.co Qwen3-4B-Thinking-2507-GGUF Q4_K_M 2.5 GB unsloth Qwen3 4B Instruct Q4_K_M`. The [Qwen3 report](https://arxiv.org/abs/2505.09388) covers hybrid modes. [Thinking-KT](https://openreview.net/pdf?id=aEsnfYbOeN) compares reasoning budgets on education prediction. [Qwen deployment guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md), [parser discussion](https://github.com/ggml-org/llama.cpp/discussions/21445) and [Mac anecdotes](https://www.reddit.com/r/LocalLLaMA/comments/1rf5zts) do not verify the pinned backend or fit here. No relevant indexed X result surfaced, native search was inaccessible. No matched comparison located for this task, quantization, template, budget and hardware. Novelty remains open.

## E07 attention validator fault tests · 2027-01-01

Searched "mutation testing planted faults oracle test causal attention masking grouped query validation github" and "site:x.com mutation testing attention causal mask test planted fault". No usable indexed X result surfaced and direct X access was unavailable. [Causal Testing](https://people.cs.gmu.edu/~johnsonb/docs/Johnson20icse.pdf) motivates minimally different passing and failing executions. [Mantra](https://github.com/wndif/Mantra) applies planted mutations to hardware implementations. E07 uses established fault testing on synthetic attention outputs with independent causal scores and the existing exact GPU fixture. It exercises the validation harness without compiling mutated shaders or reporting GPU coverage. Novelty remains open.

## Qwen3 rotary cache write on Metal · 2027-01-01

Searched "Qwen3 rotate_half modeling_qwen3 cos sin cache key value transformers github llama.cpp Metal rope neox kv cache", "RoFormer Enhanced Transformer Rotary Position Embedding Su arxiv 2104.09864 Qwen3 technical report rotary qk norm arxiv", "github huggingface transformers qwen3 modeling_qwen3 apply_rotary_pos_emb rotate_half" and "site:x.com Qwen3 Metal RoPE KV cache rotate half". Indexed X did not return a usable discussion. Direct X access was unavailable. [RoFormer](https://arxiv.org/abs/2104.09864) introduces the rotation. The [Transformers Qwen3 path](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) applies head normalization, split-half rotation and cache updates. The [llama.cpp model guide](https://github.com/ggml-org/llama.cpp/discussions/16770) distinguishes channel pair arrangements. [vllm.cpp Metal](https://github.com/localai-org/vllm.cpp/blob/main/src/vt/metal/metal_msl.h) documents both direct and table-driven rotary kernels. E07 pins the existing Qwen3 1.7B convention and combines direct rotation with writes to the dense F16 cache consumed by its bounded attention operator. The controls separate pre-round and stored cache error. Novelty remains open.

## E07 four-token native packed prefill · 2027-01-01

Searched “llama.cpp ggml metal mul_mm Q4_K Q6_K prefill dequantize simdgroup github discussion”, “Apple Silicon Metal quantized prefill GEMM Q4_K Q6_K dequantization arxiv BaseRT prefill” and “site:x.com llama.cpp Metal Q4_K Q6_K quantized GEMM prefill”. No useful indexed X results surfaced and native X access was unavailable. [llama.cpp Metal GEMM](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/mul_mm.metal) stages decoded weights and uses SIMD-group matrix operations. [Metal tuning discussion](https://github.com/ggml-org/llama.cpp/issues/19303) reports device-specific tradeoffs. [BaseRT](https://arxiv.org/abs/2607.00501) and its [M5 follow-up](https://arxiv.org/abs/2607.19438) specialize prefill for other hardware. This E07 baseline reuses decoded coefficients across four tokens while deliberately preserving the existing matvec's per-token arithmetic and comparing both on the same fixtures. Novelty remains open.

### Three-position layer layout · 2027-01-01

Searched `site:arxiv.org neural network memory planning tensor lifetimes inference arena reuse`, `site:github.com ggml gallocr tensor lifetime buffer reuse inference`, `site:x.com llama.cpp inference tensor arena buffer reuse`, `arxiv ML tensor memory planning lifetime interval reuse static memory allocation memory planner TFLite`, `site:github.com pytorch memory planner reuse tensor lifetime overlap static runtime arena testing` and `site:x.com tensor arena memory planning buffer lifetime overlap guard ML memory reuse`. Compare [GGML allocation](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-alloc.c), [TFLM lifetime rectangles](https://proceedings.mlsys.org/paper_files/paper/2021/file/6c44dc73014d66ba49b28d483a8f8b0d-Paper.pdf) and [ExecuTorch lifetime checks](https://github.com/pytorch/executorch/blob/main/exir/memory_planning.py). This fixed 28-layer test uses stable full cache bases, retained three-position diagnostic spans, alternating residual buffers and an independent pairwise audit of whole-slot reuse and guards. No closely matching indexed X result surfaced. Native X was unavailable. Novelty remains open.

For the layer schema, searched `llama.cpp ggml computation graph gallocr activation buffers registered tensor shapes KV cache capacity source`, `MLX cache capacity prefill allocation activation shapes LLM Rust layer inference arxiv memory liveness planning` and `site:x.com KV cache activation buffer memory planner tensor shape layer prefill Metal`. The [llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.h) defines Q/K/V tensor shapes. [Cache reuse discussion](https://github.com/ggml-org/llama.cpp/discussions/13816) separates the cache head from graph shape. This schema derives byte extents directly from the Qwen3 schedule and checked chunk without allocating a model image. No relevant indexed X result surfaced. Native X was unavailable.

### Composed block placement and chunk controls · 2027-01-01

Searched `site:github.com llama.cpp Metal backend test transformer block numerical parity`, `site:arxiv.org GPU transformer intermediate layer numerical reproducibility`, `site:x.com Metal transformer block GPU numerical parity`, `Qwen3 technical report QK norm rotary grouped query causal attention Hugging Face Qwen3 modeling repeated tokens KV cache`, `ONNX MLIR compare intermediate tensor output numerical error layer by layer validation activation portability`, `site:github.com mlx llama.cpp causal attention GQA KV cache reference prefill chunk decode equivalence testing` and `site:x.com Qwen3 grouped query attention KV cache intermediate parity RoPE prefill validation`. The [Qwen3 report](https://arxiv.org/abs/2505.09388) describes the architecture. [ONNX-MLIR](https://onnx.ai/onnx-mlir/DebuggingNumericalError.html) retains intermediate comparisons. Here a fixed sparse Q4_K block checks arena versus independent placement, same-source rounding, routing and separate independent V diagnostics.

For sequences searched `chunked prefill causal mask kv cache test chunk equivalence vLLM chunked prefill tests attention block repeated tokens github llama.cpp`, `Rabe Staats self attention does not need quadratic memory online softmax causal prefix correctness arxiv`, `site:x.com chunked prefill cache causal masking validation attention test`, `llama.cpp Qwen3 q k normalization graph forward RoPE KV cache prefix batch causal decode source GitHub`, `Qwen3 technical report query key RMSNorm RoPE causal GQA prefill arxiv`, `site:x.com llama.cpp Qwen3 prefill chunked RoPE cache positions GQA` and `site:x.com "Qwen3" "RoPE" "prefill" cache positions`. [Rabe and Staats](https://arxiv.org/abs/2112.05682) address bounded attention memory. Compare the [llama.cpp Qwen3 graph](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/models/qwen3.cpp) and [KV implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp). Our checks track prefix visibility and unchanged cache bytes across partitions with repeated token IDs. Neither set of indexed X searches surfaced a direct match. Native X was unavailable. Novelty remains open.

### Named block bindings and tap diagnostics · 2027-01-01

Searched `site:arxiv.org transformer activation tracing numerical differences inference GPU`, `site:github.com llama.cpp eval callback intermediate tensors debug`, `site:x.com Metal llama.cpp intermediate tensors debugging activations`, `PyTorch assert_close greatest absolute difference index tensor numerical accuracy GitHub intermediate model layer comparison`, `arxiv intermediate layer activation model conversion numerical discrepancy compare tensor outputs ONNX quantization debugging` and `site:x.com tensor model conversion compare intermediate activations maximum absolute error first differing index`. The [llama.cpp evaluation callback](https://github.com/ggml-org/llama.cpp/blob/master/examples/eval-callback/README.md) inspects tensors during inference. [ONNX-MLIR](https://onnx.ai/onnx-mlir/DebuggingNumericalError.html) compares intermediate operations and [PyTorch](https://docs.pytorch.org/docs/stable/testing.html) reports tensor differences. Here one fixed Metal schedule checks named byte ranges before encoding, separates cache rounding from independent CPU comparisons and retains both first divergence and maximum error coordinates. No closely matching indexed X thread surfaced. Native X access was unavailable. Novelty remains open.

For the same-source cache check, searched `IEEE binary16 tie nearest half conversion signed zero rust half from_f32 github test routine Metal float to half` and `site:x.com float16 KV cache rounding signed zero binary16 round to nearest`. See the [Metal specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf), [half-rs](https://github.com/VoidStarKat/half-rs) and [Imath](https://cary-ilm-imath.readthedocs.io/_/downloads/en/stable/pdf/#page=12) for storage and conversion precedents. The test isolates rounding of the actual projection, including signed zero. No usable indexed X result surfaced. Native X was unavailable.

## Packed prompt activation sharing across output rows · 2027-01-01

Searched `Metal Apple GPU activation threadgroup shared quantized prefill matmul MLX llama.cpp Q4 activation tiling arxiv`, `site:github.com llama.cpp Metal quantized matrix multiply threadgroup activation prefill shared` and `site:x.com Metal Apple silicon llama.cpp activation tile threadgroup prefill`. The [llama.cpp Metal GEMM](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/mul_mm.metal) and its [public layout discussion](https://github.com/ggml-org/llama.cpp/issues/5197) describe tiling packed products. [SpQt](https://arxiv.org/abs/2511.04477) co-designs activation work assignment with a different quantized layout. This candidate adds four output SIMD groups to the existing four-token tile and stages the shared F32 inputs while retaining the existing packed layout, per-lane accumulation order and SIMD reduction. No directly relevant indexed X discussion surfaced. Native X and private discussions were unavailable. Novelty remains open.

## E16 bounded activation tiles · 2027-01-01

Searched `PyTorch forward hook online reduction activation statistics streaming full hidden states sparsegpt wanda channel pruning sum square GitHub`, `arxiv Wanda 2306.11695 activation norm no weight updates`, `GitHub locuslab wanda layerwrapper scaler_row add_batch activation sum squares`, `site:discuss.pytorch.org forward hooks save activation to cpu memory intermediate output`, `site:x.com model activation statistics forward hook streaming readback GPU activation pruning Wanda` and `site:x.com OR site:twitter.com Wanda activation norm pruning Sun Liu Bair Kolter`. [Wanda](https://arxiv.org/abs/2306.11695) and its [implementation](https://github.com/locuslab/wanda/blob/main/lib/layerwrapper.py) accumulate norms from activations. [TorchLens](https://pmc.ncbi.nlm.nih.gov/articles/PMC10474256/) extracts hidden activations, and a [PyTorch discussion](https://discuss.pytorch.org/t/forward-hook-cuda-out-of-memory-despite-detach-gc-collect-and-cuda-empty-cache/174343/3) reports host memory limits when retaining them. The existing E16 reducer uses prompt-equal mean absolute post-SwiGLU activations. The new control feeds it bounded synthetic tiles with explicit physical prompt ends and valid rows. The indexed X queries yielded no relevant post. Native X coverage was unavailable. Novelty remains open.

## Synthetic activation readback oracle · 2027-01-01

Searched `site:arxiv.org activation-aware weight pruning Wanda activation norm per channel reduction calibration Wanda`, `site:github.com activation statistics hook streaming reduce activation CPU transfer pytorch observer per channel`, `site:github.com pytorch issues activation hooks CPU transfer memory overhead mean reduce` and `site:x.com pytorch activation hooks collect mean activation CPU transfer streaming statistics`. [Wanda](https://arxiv.org/abs/2306.11695) and its [layer wrapper](https://github.com/locuslab/wanda/blob/main/lib/layerwrapper.py) maintain input feature norms. [timm's activation statistics hooks](https://github.com/huggingface/pytorch-image-models/blob/main/timm/utils/model.py) aggregate statistics of intermediate tensors. [PyTorch's TorchInductor debugging guide](https://github.com/pytorch/pytorch/blob/main/.agents/skills/fix-issue/torch_compile_manual.md) discusses device-to-host synchronization and the [Torchtitan public issue](https://github.com/pytorch/torchtitan/issues/2379) discusses asynchronous training activation offload. This fixture independently reduces materialized, invented FP32 post-SwiGLU traces in FP64 with equal weights for unequal-length prompts. Indexed X returned no relevant results and native X search was inaccessible. Novelty remains open.

## Optional pre-cache K trace for Qwen3 Metal RoPE · 2027-01-01

Searched “FlashInfer fused RoPE quantize append KV cache pre quantization rotated output K flashinfer github”, “RoPE Metal cache key precision trace before fp16 llama.cpp ggml k cache rotary output github Qwen3” and “site:x.com RoPE trace pre cache keys FP16 debug rotary embeddings”. Indexed X results contained no useful direct discussion and direct X was unavailable. [FlashInfer paged KV append](https://docs.flashinfer.ai/generated/flashinfer.rope.rope_quantize_fp8_append_paged_kv_cache.html) fuses rotation and narrowing; its [fused Q/K normalization and rotary append](https://docs.flashinfer.ai/generated/flashinfer.cake_fused_qk_rope_append.cake_fused_qk_rmsnorm_rope_append_paged_kv_cache.html) also describes optional output bindings. Those paths use a different backend and cache layout. The Tetanus opt-in tap writes Qwen3's actual F32 key at the same calculation point as the F16 cache store, using compile-time specialization to preserve the untapped entry. Novelty remains open.

## First-position archive replay · 2027-01-01

Searched `site:arxiv.org numerical precision reproducibility LLM inference logits`, `site:github.com/ggml-org/llama.cpp/discussions logits compare GPU CPU` and `site:x.com compare logits CPU Metal reproducibility llama.cpp`. [Reproducible reasoning](https://arxiv.org/abs/2506.09501) examines numerical sensitivity to inference configuration. [llama.cpp issue 28211](https://github.com/ggml-org/llama.cpp/issues/28211) reports backend-dependent logit errors with longer prompts. Here we retain the first position only and verify archived residuals and logits against a pinned receipt before comparing a candidate. Indexed X search yielded no relevant post. Direct X search unavailable. Novelty remains open.

## Persistent Qwen3 Metal session · 2027-01-01

Searched `site:github.com transformers Qwen3 logits_to_keep last token hidden_states`,
`site:github.com ggml llama.cpp batch logits only last token kv cache discussion`,
`site:arxiv.org chunked prefill KV cache SARATHI` and
`site:x.com LLM prefill last token logits memory chunked prefill`.
[SARATHI](https://arxiv.org/abs/2308.16369) schedules split prompts and
[Transformers Qwen3](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
selects positions before projection. Here a single sequence uses a 32-row
workspace, a separate persistent cache per layer and one raw vocabulary row.
No direct indexed X result surfaced and native X was unavailable. Novelty
remains open.

## Three-position Metal feedback · 2027-01-01

Searched `site:github.com ggml llama.cpp examples simple llama_sampler_sample llama_batch_get_one token loop`,
`site:arxiv.org autoregressive decode KV cache next token generation attention PagedAttention`,
`site:github.com ggml llama.cpp discussions greedy token decode cache`
and `site:x.com autoregressive Metal KV cache token decode llama.cpp`.
[llama.cpp's simple example](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple/simple.cpp)
feeds the chosen token back to the decoder.
[PagedAttention](https://arxiv.org/abs/2309.06180) manages KV storage for
autoregressive serving. This small diagnostic keeps a fixed three-position
arena and replaces one shared Q4_K row only after command completion and
prefix, cache and guard checks. Indexed X yielded no direct result and
native search was unavailable. Novelty is open.

## E10 all-layer binding provenance · 2027-01-01

Searched `ggml Metal tensor buffer offset view arena alias lifetime layer cache per layer llama.cpp retrieval github neural network memory planning`, `TVM tensor alias storage planning lifetime buffer management static memory planner neural networks USMP arxiv`, `ggml metal ggml_metal_get_buffer_id tensor view offset ggml-metal-ops github` and `site:x.com llama.cpp Metal KV cache swapped layer buffer offset`. [GGML Metal's binding code](https://github.com/ggml-org/ggml/blob/master/src/ggml-metal/ggml-metal-ops.cpp) selects backing buffer and view offset. A [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/issues/5623) illustrates why the backing buffer alone cannot identify a tensor. [TVM's unified static memory planning](https://github.com/apache/tvm-rfcs/blob/main/rfcs/0009_Unified_Static_Memory_Planning.md) addresses allocation and lifetimes. This control checks caller-assembled bindings against the existing fixed layout's layer and chunk after ordinary sequence validation. Indexed X returned no usable match. Native X was unavailable. Novelty remains open.

## Prospective two-pin preflight · 2027-01-01

Searched `arxiv language model evaluation reproducibility tokenization templates`,
`site:github.com lm-evaluation-harness check integrity tokenizer`,
`site:github.com/ggerganov/llama.cpp/discussions n_ctx n_ubatch actual size` and
`site:x.com llama.cpp preflight tokenizer evaluation`.
[Reproducible evaluation](https://arxiv.org/abs/2405.14782) discusses
sensitivity to evaluation setup. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
provides an evaluation framework. [Ollama issue 18865](https://github.com/ollama/ollama/issues/18865)
discusses capacity and microbatch settings on a different architecture.
Here we compare all 324 case-bound token fingerprints against a prior
vocabulary-only export during a supervised allocation preflight. No
relevant indexed X result surfaced. Novelty remains open.

## Final aligned 4B capacity · 2027-01-01

Searched `site:github.com ggml llama.cpp n_ctx_seq padding 256 n_ubatch`,
`site:github.com/ggml-org/llama.cpp/discussions context padding n_ctx 256`,
`site:x.com llama.cpp KV cache padding n_ctx` and
`arxiv PagedAttention memory KV cache fragmentation`.
[PagedAttention](https://arxiv.org/abs/2309.06180) covers KV memory
management. The [pinned context constructor](https://github.com/ggml-org/llama.cpp/blob/7b923e60a/src/llama-context.cpp#L363-L451)
caps causal batches and rounds context to 256. Our control uses the
smallest aligned capacity covering the existing fixed token inventory.
No directly relevant discussion or indexed X post surfaced. Novelty open.

## Prospective 4B allocation under monitored pressure · 2027-01-01

Searched `site:github.com macOS vm_stat swapouts memory pressure monitor`,
`site:github.com discussions macos swap inference memory pressure mlx`,
`site:x.com macos vm_stat swapouts pressure` and
`arxiv apple silicon inference memory pressure swapping`.
[Check_MK](https://github.com/ThomasKaiser/Check_MK/blob/master/agents/check_mk_agent.macosx)
covers host monitoring. [Ollama issue 16030](https://github.com/ollama/ollama/issues/16030)
discusses inference under memory pressure. [BaseRT](https://arxiv.org/abs/2607.19438)
addresses Apple inference on different hardware. None establishes a safe
swap budget for our M2. Here we test a prospective operational policy at
specific allocation barriers and during blocked reads. No relevant indexed
X result surfaced. Novelty remains open.

## Qwen3 1.7B CLI vocabulary bridge · 2027-01-01

Searched `Qwen3 1.7B tokenizer_config.json enable_thinking huggingface generation prompt`,
`site:github.com ggml-org llama.cpp discussion Qwen3 no thinking template`,
`site:x.com Qwen3 enable_thinking template` and `arxiv Qwen3 technical report thinking mode`.
The [technical report](https://arxiv.org/abs/2505.09388),
[official template](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/tokenizer_config.json)
and [llama.cpp discussion](https://github.com/ggml-org/llama.cpp/discussions/18424)
inform the fixed non-thinking generation prefix. We use a vocabulary-only
helper over a verified descriptor and stream the native engine's selected IDs.
No useful indexed X result surfaced. Novelty remains open.

## Study 002 tokenizer and termination parity · 2027-01-01

Searched `site:github.com ggml llama.cpp test-tokenizer huggingface`,
`site:github.com/ggml-org/llama.cpp/discussions tokenizer EOG tokens`,
`site:x.com llama.cpp EOG tokenizer` and
`arxiv tokenization multiple segmentations language models marginalization`.
[Retokenization symmetry](https://arxiv.org/abs/2606.15521) motivates comparing
IDs even when text agrees. [llama.cpp issue 21471](https://github.com/ggml-org/llama.cpp/issues/21471)
discusses termination differences. Our fixture checks byte fidelity, exact
segmentation and every synthetic EOG flag together before replay. No useful
indexed X result or closer discussion surfaced. Novelty remains open.

## Study 002 native replay controls — 2027-01-01

Searched `arxiv constrained decoding grammar language models`,
`site:github.com ggml llama.cpp test sampling greedy grammar`,
`site:github.com discussions llama.cpp teacher forcing logits evaluation`
and `site:x.com llama.cpp teacher forcing logits`. [Grammar-Aligned
Decoding](https://arxiv.org/abs/2405.21047) studies distributional effects
of constraints. [llama.cpp sampling](https://github.com/ggml-org/llama.cpp/blob/master/common/sampling.h)
provides sampler infrastructure. Here we freeze synthetic position, mask
and accounting expectations across two template branches. No relevant
discussion or X result surfaced. Novelty remains open.

## Three-position partition comparison · 2027-01-01

Searched `site:arxiv.org batch invariant inference numeric determinism LLM batching`, `site:github.com llama.cpp different logits batch size reproducibility discussion` and `site:x.com batch invariant inference logits chunked prefill`. [LLM-42](https://arxiv.org/abs/2601.17768) discusses deterministic inference under varying batching. [llama.cpp issue 7228](https://github.com/ggml-org/llama.cpp/issues/7228) compares repeatability across backends and batch settings. This check compares F32 bits at five named outputs per position across four partitions of a single calibration sequence and separately reports F64 deviations. Indexed X search yielded no relevant post. Native X search unavailable. Novelty remains open.

## E10 Metal lifetime observation · 2027-01-01

Searched `site:developer.apple.com Metal command buffer retainedReferences resources completed autoreleasepool`,
`site:github.com objc2 autoreleasepool Metal commandBuffer memory`,
`site:arxiv.org Metal GPU inference memory residency Apple Silicon` and
`site:x.com Metal autoreleasepool commandBuffer memory leak`.
[Apple's Metal guidance](https://developer.apple.com/videos/play/wwdc2022/10101/)
and the [locked objc2-metal queue bindings](https://docs.rs/objc2-metal/0.3.2/objc2_metal/trait.MTLCommandQueue.html)
inform the distinction between completing work and releasing resources.
Here one device supplies allocation samples on both sides of the Rust upload
owners' scope. No direct indexed X result was available and native X was
inaccessible. Novelty remains open.

## E10 last-row write integrity · 2027-01-01

Searched `site:github.com ggml llama.cpp logits mask only last output row
tests poison sentinel`, `arxiv LLM inference last token logits memory
optimization prefill output projection`, and `site:x.com llama.cpp only
last token logits prefill mask`. [llama.cpp's batch interface](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h)
returns logits for requested tokens. The [Scaling Book](https://github.com/jax-ml/scaling-book/blob/main/inference.md)
describes forwarding the last prompt row alongside the populated KV cache.
Our fixed diagnostic keeps three physical logit slots and asserts that
the omitted rows retain their exact poison bytes, while still examining
active normalization, cache and retained trace data. No directly
matching paper or indexed X result surfaced. Native X search was
unavailable. Novelty remains open.

## E10 three-position token feedback · 2027-01-01

Searched `site:arxiv.org autoregressive next token feedback greedy
decoding selected token previous step`, `site:github.com ggml-org
llama.cpp simple.cpp llama_sampler_sample llama_batch_get_one next token
discussion`, and `site:x.com llama.cpp greedy autoregressive next token
feed back token`. [llama.cpp's simple chat example](https://github.com/ggml-org/llama.cpp/blob/master/examples/simple-chat/simple-chat.cpp)
feeds each sampled token into the next batch, and
[issue 6475](https://github.com/ggml-org/llama.cpp/issues/6475) discusses
selecting the correct logits row. [CADENCE](https://arxiv.org/abs/2610.22788)
uses single-token autoregressive decoding as a fallback. The portable
control checks position and vocabulary bounds independently of the
decoder, and validates the last selection without exposing another input.
No directly relevant indexed X result surfaced. Native X search was
unavailable. Novelty remains open.

## E10 per-chunk failure ordering · 2027-01-01

Searched `Metal command buffer error waitUntilCompleted autoreleasepool GPU
resource lifetime Metal validation test github`, `site:arxiv.org fault
injection resource lifetime GPU asynchronous error propagation`, and
`site:x.com Metal waitUntilCompleted autoreleasepool error GPU memory
lifetime`. [Apple's wait documentation](https://developer.apple.com/documentation/metal/mtlcommandbuffer/waituntilcompleted%28%29)
defines the completion boundary. [MNN's Metal backend](https://github.com/alibaba/MNN/blob/master/source/backend/metal/MetalBackend.mm)
joins completion handlers before accessing live state and reports command
errors. This fixture injects submit, sample and validation failures into
the same control flow used by the all-layer executor. No directly
matching paper or indexed X discussion surfaced. Native X search was
unavailable. Novelty remains open.

## Q6_K vocabulary-head row pairing · 2027-01-01

Searched `llama.cpp ggml metal kernel_mul_mv_q6_K Q6_K simdgroup nrows
matrix vector apple m2 output head`, `MLX quantized matvec Metal qmv_fast
Apple SIMD multiple output rows`, `site:arxiv.org memory bandwidth
quantized LLM inference Apple Silicon matrix vector m2` and
`site:x.com llama.cpp Q6_K Metal Apple Silicon matvec output head performance`.
[llama.cpp's Metal constants](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-impl.h)
already assign two output rows per SIMD group to Q6_K.
[MLX](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/quantized.h)
also groups rows for quantized matvec, with its own affine packing.
[Benazir and Lin](https://arxiv.org/abs/2508.08531) analyze quantized
inference bottlenecks on Apple Silicon. This candidate specializes
Tetanus's existing FP32 lane arithmetic to the eight GGUF blocks in the
2048-column Qwen3 head and shares the input loads across two output
accumulators. Indexed X returned no directly relevant result. Native X
search was unavailable. Novelty remains open.

## E10 one requested vocabulary projection · 2027-01-01

Searched `llama.cpp last token logits output selection llama_batch logits flag ggml graph output gather GitHub`, `arxiv last token logits prefill inference selective output projection chunked prefill Sarathi` and `site:x.com llama.cpp only last token logits prefill output selection`. [llama.cpp's batch implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-batch.cpp) and [public API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) describe selecting which input tokens produce outputs. [SARATHI](https://arxiv.org/abs/2308.16369) splits the prompt into chunks for scheduling. Here final RMS still covers all active rows, and the adapter writes only the absolute position-two vocabulary row into the existing retained destination. Indexed X produced no directly relevant discussion. Native X was unavailable. Novelty remains open.

## E10 compact rollout embedding lookup · 2027-01-01

Searched `llama.cpp ggml get_rows quantized embedding Q4_K GitHub token lookup row GGUF stride`, `site:arxiv.org quantized embedding lookup row language model embedding compression` and `site:x.com llama.cpp quantized token embedding get_rows packed row GGUF`. [llama.cpp's graph](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-graph.cpp) selects embedding rows by token ID. [Quantized lookup table research](https://arxiv.org/abs/2610.21810) studies compressing and reconstructing rows on demand. This helper borrows the unchanged encoded payload of one row from a checked Qwen3 table for later Metal staging. Indexed X surfaced no directly relevant result and native X was unavailable. Novelty remains open.

## E10 all-layer sequence adapter · 2027-01-01

Searched `llama.cpp Metal chunked prefill llama_batch token positions KV cache split GitHub test`, `site:arxiv.org chunked prefill KV cache split prompts inference Sarathi`, `llama.cpp chunked prompt logits rows llama_get_logits_ith batch github all tokens` and `site:x.com llama.cpp chunked prefill Metal KV cache position batch`. [llama.cpp's KV implementation](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp) places microbatches using cache positions, and its [public API](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) exposes selected output rows in batch order. [SARATHI](https://arxiv.org/abs/2308.16369) splits prefill for inference scheduling. This fixed calibration reuses one arena across serial chunks and validates retained bytes at each completion before returning all three raw output rows. The compact embedding table contains only the two distinct token rows. Indexed X returned no direct match. Native X was unavailable. Novelty remains open.

For arena integrity, searched `KV cache immutable prefix testing chunked prefill snapshot vLLM paged attention preserved previous cache positions`, `sanitizer poison guard uninitialized accelerator buffer validation cuda compute sanitizer padding initialized memory` and `site:x.com KV cache preserved prefix regression test chunked prefill poison`. [vLLM prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) retains shared prefix blocks. [Compute Sanitizer](https://docs.nvidia.com/cuda/archive/11.4.1/sanitizer-docs/ComputeSanitizer/index.html) uses guard padding and initialization checks. This adapter scans fixed arena slots on the CPU after each completed chunk and compares retained bytes against one compact snapshot. Indexed X produced no usable match and native X was unavailable.

## Sequence retention scenarios · 2027-01-01

Searched `Apple Metal shared resources residency autorelease Metal buffer GitHub llama.cpp memory memory footprint arxiv unified memory` and `site:x.com Apple Metal unified memory autorelease buffers residency llama.cpp`. Apple's [Metal sample](https://github.com/apple/game-porting-toolkit/blob/main/samples/StartingAGamePortWithMetal/08%20-%20MetalRendering/README.md) distinguishes resource residency from resource use. [llama.cpp issue #30556](https://github.com/ggml-org/llama.cpp/issues/30556) discusses discrepancies between freed allocations and reported footprint in another implementation. Here we vary retained bundles analytically and leave actual residency unobserved. The indexed X search did not surface a directly comparable result, and native search was unavailable. Novelty remains open.

## E10 phase host counters · 2027-01-01

Searched `Apple proc_pid_rusage rusage_info_v4 ri_lifetime_max_phys_footprint
HOST_VM_INFO64 swapouts`, `kern.memorystatus_vm_pressure_level 1 2 4 XNU`,
`site:github.com psutil macOS proc_pid_rusage phys footprint vm_statistics64
swapouts`, `site:arxiv.org apple silicon unified memory macOS LLM inference
memory pressure swapouts` and `site:x.com macOS proc_pid_rusage memory
footprint swapouts`. [gopsutil](https://github.com/shirou/gopsutil/blob/master/process/process_darwin.go)
reads both footprint fields from one V4 result.
[XNU](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/host.c)
exposes revisioned VM counters, and
[psutil's changelog](https://github.com/giampaolo/psutil/blob/master/docs/changelog.rst)
documents the distinction between swapouts and general pageouts.
[Anubis issue 29](https://github.com/uncSoft/anubis-oss/issues/29) discusses
the footprint ledger's exclusion of clean mapped model pages. This probe
combines the same-process footprint pair with separately read host pressure
and cumulative swap pages for phase logging. No directly matching paper or
indexed X discussion surfaced. Native X search was unavailable. Novelty
remains open.

### Scale-after-partial decode matvec · 2027-01-01

Searched `llama.cpp Metal Q4_K Q6_K mul_mv scale partial accumulation simdgroup GitHub`, `arxiv fused dequantization matrix vector groupwise weight only AWQ TinyChat scales dot product GEMV`, `site:github.com/ggml-org/llama.cpp discussion metal optimize Q4_K Q6_K matvec dequant scale` and `site:x.com llama.cpp Metal Q4_K dequantization dot product accumulation scales`. [AWQ and TinyChat](https://arxiv.org/abs/2306.00978) motivate fused weight-only kernels. [llama.cpp’s Q4_K OpenCL matvec](https://fossies.org/linux/misc/llama.cpp-1.1.1.tar.gz/llama.cpp-1.1.1/ggml/src/ggml-opencl/kernels/mul_mv_q4_k_f32_flat.cl) also scales code-dot and activation-sum partials, and [a Q4_K discussion](https://github.com/ggml-org/llama.cpp/discussions/6760) explains the separate offset term. This Metal candidate accumulates eight products per lane, uses one 32-lane SIMD group per row and leaves the independent packed decode control available under the existing ABI. These sources provide no M2 result for this mapping. Indexed X yielded no close result and direct search was unavailable. Novelty remains open.

### Q4_K row pairs · 2027-01-01

Searched `ggml metal Q4_K mul_mv rows per simdgroup vectorize llama.cpp`,
`site:arxiv.org quantized GEMV multiple rows SIMD Apple GPU Metal`, and
`site:x.com Metal Q4_K matvec multiple rows SIMD llama.cpp`. The
[ggml dispatcher](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.cpp)
also selects kernels based on shape. Here a pair shares the correction
sum for a Q4_K group as well as the activations. See the prior grouped
decode and paired Q6_K entries. No directly matching paper or X result
identified, native X unavailable. Novelty remains open.

### SIMD matrix prompt · 2027-01-01

Searched `simdgroup_float8x8 simdgroup_load transpose Metal github 8x8 matrix multiply apple silicon`,
`site:arxiv.org Metal Apple GPU simdgroup matrix multiplication tiling`
and `site:x.com simdgroup_matrix Apple GEMM`. The
[Metal examples](https://github.com/roryclear/matrix-multiplication/blob/main/matmulmetal.py)
use SIMD matrices on dense inputs. Here each group unpacks a stripe of eight
GGUF rows once for sixteen tokens. See also the ggml dispatcher above.
No direct paper or indexed X comparison identified. Native X unavailable.

### Narrow Q6_K output unpack · 2027-01-01

Searched `site:github.com ggml metal q6_K mul_mv uchar4 quantize q6_K bandwidth`,
`site:arxiv.org Apple GPU GEMV quantization vectorized load` and
`site:x.com q6_K Metal SIMD matvec`. The [ggml discussion](https://github.com/ggml-org/llama.cpp/issues/5197)
covers block matrix organisation. Test narrower intermediate codes and
row count on the fixed head with the same F32 reduction. No directly
matching indexed X result or paper surfaced. Native X unavailable.

### Fused gate, up and SwiGLU · 2027-01-01

Searched `site:github.com Metal fused SwiGLU gate up projections Q4_K ggml`,
`site:arxiv.org fused swiglu gate up projection inference` and
`site:x.com Metal fused gate up swiglu matrix`. [MNN](https://github.com/alibaba/MNN/blob/master/source/backend/metal/MetalConvolution1x1.hpp)
tracks gate/up fusion for Metal. This experiment retains GGUF Q4_K
scales and the negative-gate split exponential. No directly matching
paper or indexed X post found. Native X unavailable. Novelty open.

### In-place Q6_K vocabulary interleave · 2027-01-01

Searched `site:github.com llama.cpp quantization repack interleaved rows Q6_K weights at load Metal`,
`site:arxiv.org weight preprocessing repack quantized GPU GEMV Marlin` and
`site:x.com llm inference weight repacking Metal GEMV`.
[ggml CPU repacking](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/repack.h)
defines multi-row block layouts. Here four independent Q6_K head rows
share a byte-addressed Metal read with no increase to packed file size.
No directly comparable X post or paper identified. Novelty remains open.
