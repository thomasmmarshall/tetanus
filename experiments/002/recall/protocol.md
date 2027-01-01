# Study 002 · Factual recall and evidence recovery

## Registration

Closed-book questions test recall of familiar factual associations. Each asks for one
word in two paraphrases. The hypothesis is that a model with reliable factual recall
will give the canonical answer to both paraphrases. Familiarity, language and model
training are confounds. These questions do not identify where the association is stored.

Evidence recovery uses synthetic archive entries about the same subjects. Archive
values are opaque invented labels. All rows use the same format and draw subjects
from the same family. Each three-row archive is queried for both a present subject
and its omitted peer. The task IDs remain stable, and only the query differs
between these two contexts.
The hypothesis is that exact subject matching recovers the archive label regardless of
position, follows a replacement of that label and abstains when the query names the
omitted subject. The inline arm supplies the decisive row alone. A failed inline control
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
- Query sensitivity requires correct answers to both queries on the same archive.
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
appearance), lexicographically first key, always missing and closed-book-response
reuse. Group identical archive bytes across distracted and missing cases and sum
the largest gold-label count in each group to calculate the maximum correct for a
deterministic archive-only predictor. The lexical-key baseline ignores the query. Reuse the first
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

The development export contains 84 prompts across 12 subjects. Independent review
found that the original draft marked the target and missing cases through row
names. The original check verified edits within each subject and missed this
archive-only strategy. The regression fixture now requires every distracted
archive to also appear with a missing query and a different answer. It checks
that both prompts produce identical archive-only baseline predictions.

The best position-only shortcuts score 4/12 on distracted retrieval and 0/12 on
the position pair. They score 4/12 on the value-flip pair because the target
position is fixed there. The lexical-key baseline scores 3/12 on each pair.
Always missing scores 12/12 for the missing arm and 0/12 elsewhere. The
archive-only ceiling is 12/24 across the two queries on each of 12 identical
archives. The sole row gives away the answer in the inline positive control.
Reusing the real fact scores 0/12 in each recovery arm. A model run supplies the
actual first-paraphrase response for reuse. The offline report uses the known fact.
