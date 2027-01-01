# Study 001 · Integrated citation runner

The [registered protocol](citation.md) governs all outcomes and stop rules. The [runner](citation_runner.py) joins the episode adapter, manifest observer, swap windows and independent report. The rehearsal tests whether these pieces preserve all 56 scheduled rows and fail closed on infrastructure errors. Compare the deterministic scripted backend with an injected exception and changed seed. Require one swap event per physical row plus a process event, exact scheduled prompts, and no report after an abort. Stop on any discrepancy.

Run `scripts/check` from the root. The [integration tests](test_citation_runner.py) use fake counters and a fake server with real Rust fixtures, tools and scoring. All 56 scripted rows reached the report. The injected failure left two aborted windows and zero completed rows. A changed seed stopped before startup. These are wiring checks only.

## Future execution

No release or reservation is implied. Only after explicit release and a direct physical Mac grant, run the following command in a clean dedicated checkout at the approved SHA with no competing jobs. Set RELEASED_SHA to that full approved commit. Use the registered host and default Rust build environment.

```sh
python3 -B experiments/001/citation_runner.py --released-commit "$RELEASED_SHA" --mac-slot-granted
```

The flags acknowledge external decisions. They cannot authenticate them. The command creates a fresh private directory under ignored `runs/citation-<SHA>/` and refuses reuse. Retain process.log, events.jsonl and rows.jsonl locally, including partial output on failure. No replacements or retries. Only a complete run yields report.json. Check the process swap event after server exit as well as each episode flag. Any increase precludes speed claims. Review the aggregate before sharing it. Never publish raw traces.
