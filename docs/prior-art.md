# Prior work · 2027-01-01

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
