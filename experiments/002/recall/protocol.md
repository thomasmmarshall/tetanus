# Study 002 · Factual recall and evidence recovery

## Registration

Closed-book questions test recall of familiar factual associations. Each asks for one
word in two paraphrases. The hypothesis is that a model with reliable factual recall
will give the canonical answer to both paraphrases. Familiarity, language and model
training are confounds. These questions do not identify where the association is stored.

Evidence recovery uses synthetic archive entries about the same subjects. Archive
values are opaque invented labels. A conflicting neighboring entry repeats the
real-world answer, and repeated filler values allow a frequency shortcut to be checked.
The hypothesis is that exact subject matching recovers the archive label regardless of
position, follows a replacement of that label and abstains when the target record is
removed. The inline arm supplies the decisive row alone. A failed inline control
blocks interpretation of the distractor penalty. Each prompt receives a fresh context.
Recovery requires one row lookup and makes no inference about reasoning depth.

Calibration uses a separate animal-name family to verify rendering and output format
using offline fixtures. Development families are national capitals, planetary ordinal
positions and elemental names. Hold out whole relation families with disjoint
subjects for any future sealed study. This generator exposes only calibration and
development. A separate reviewed registration must assign sealed families and commit
their selection, sources, seed and scoring rules before any access. The generator
uses fixed fact order and rotates target positions by within-family index. There is no
random seed or seed search.

## Arms and metrics

Every development family has four subjects. Each subject produces two recall prompts
and five evidence prompts with depth 0. Run each registered prompt once per model
and budget after an independent launch approval. Report exact matches per family and
variant and all-passed counts per subject for the following groups.

- Recall requires both paraphrases.
- Position robustness requires distracted and reordered.
- Value flips require distracted and replaced.
- Missing-record abstention reports the missing arm separately.
- Inline recovery reports the oracle arm separately.

Score the final field only, after stripping surrounding ASCII whitespace. A valid
answer is a single lower-case ASCII word. The evidence prompt also allows the
literal `missing`. Additional tokens, uppercase and truncation are misses.
Incomplete run receipts stop interpretation. Preserve the denominator and report
invalid outputs and truncation counts. Treat subjects, not individual variants, as
the units for uncertainty because paired prompts share the facts. Report counts
even for zero successes. Stop after the fixed set once, or on infrastructure failure.
Report calibration separately and exclude it from development metrics.

## Shortcut controls and proposed floors

For evidence, report the first row, last row, most frequent value (ties use first
appearance), always missing and closed-book-response reuse. Reuse the first
paraphrase's scored final from the same subject, model and budget. A missing or invalid
recall response scores as a miss. Compare each baseline on the same groups. An exact
key-match oracle is a positive fixture control. A constant recall prediction would
score at most one of four subjects in each development family because the gold labels
are unique within each family. Neither the constant bound nor the extraction oracle
is a model measurement.

For later ablation planning, propose separate development floors of at least 10/12
both-paraphrase recall, 12/12 inline recovery, at least 10/12 position-robust
subjects, at least 10/12 value-flip subjects and at least 11/12 missing abstentions.
Require at least 3/4 in each family for each proposed floor and compare recovery
against the best shortcut on the paired development groups. These small-sample
floors are screening proposals. Freeze independent retention tolerances and qualify
the parent on a future registered sealed set before treating recall loss or recovery
retention as an ablation result. The invoice gate remains 16/20.

## Reproduction

```sh
python3 -B experiments/002/recall/fixtures.py dev /tmp/recall-tasks.tsv /tmp/recall-key.tsv
python3 -B experiments/002/recall/test_fixtures.py
python3 -B experiments/002/recall/fixtures.py dev --baselines
```

The task TSV carries public prompt fields and the key TSV carries scoring labels.
The public [choice vocabulary](choices.tsv) lists allowed final tokens by capability
for matched constrained decoding. It exposes neither task IDs nor answer mappings.
All runs should use identical choice sets within each capability. Factual recall under
these choices includes a recognition cue and must be reported as constrained recall.
An open-answer comparison, if separately registered, would use the word grammar
without a supplied choice list.
Evidence values necessarily appear among the archive rows. Keep keys and generated
model responses outside the inference input. Use the same task file across models.
No inference, model files, timings, build flags or hardware measurements are part of
this offline fixture check.

## Offline fixture evidence

The development export contains 84 prompts across 12 subjects. The best
position-only shortcuts score 3/12 on distracted recovery and 0/12 on the
position pair. They score 3/12 on the value-flip pair because the target position
stays constant in that pair. Always missing scores 12/12 for the missing arm
and 0/12 for the other arms. The frequency shortcut scores 12/12 with the
oracle row alone and 0/12 with distractors. Reusing the correct closed-book
fact scores 0/12 in each recovery arm. On a later model run, the harness must
supply the actual first-paraphrase response to the baseline. The offline
baseline command uses the known real fact to check the design.
