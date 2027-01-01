Profile 6f8f4cc plus local timing instrumentation on M2, battery, same release
flags, model lock and forced IDs as battery.csv, context 32. One excluded
warmup then one measured pass, no repeat. Hypothesis: GPU command duration
dominates. Record host time through encoding, commit through wait, Metal
command GPU time within that window, and greedy selection. Reject missing
rows, invalid GPU spans, token mismatches or v2 correctness monitor stop,
60 s worker timeout. No inter-engine inference.
