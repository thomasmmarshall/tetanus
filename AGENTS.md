# Working agreements

- Before each new idea, search the literature, repositories and public discussions including X where accessible. Record search terms, dates, nearest work, differences and access gaps in docs/prior-art.md. Treat novelty as an open question.
- Prefer Rust and Metal. Keep reference implementations independent. Justify assembly or other backend work with profiles and numerical tests.
- Write down the hypothesis, controls, metric and stop condition before measuring. Keep calibration, development and sealed evaluation data separate.
- Update docs/index.md in the same change as each experiment. Include negative results. Keep equations, raw aggregate data, plot source, hardware details, model revision, build flags, commit and seeds together.
- Use small, single-purpose commits. Keep weights, private data, credentials and local traces out of Git. Use synthetic examples. Review public artefacts before publication.
- Shift left. When a bug or preventable issue appears, add the earliest practical regression test, hook, CI check or agent rule in the same change. Run scripts/check before handoff and cargo run --locked -- doctor for Metal changes on a physical Mac. Enable .githooks on new clones after reviewing them. Never substitute hosted VM results for physical GPU measurements.
- Check model downloads against the manifest before timing. Record system swap-out deltas around each inference run and flag increases even if every layer is offloaded. Keep raw diagnostic logs local.
- Keep [SECURITY.md](SECURITY.md) current when reporting routes, supported versions, model verification or local execution trust boundaries change.

## Pull requests

- Give each implementation agent its own worktree and topic branch. Run independent tasks in parallel when they can make progress without waiting on each other. Each implementation agent runs the relevant checks in its worktree and opens its own PR when the change is ready.
- Use a topic branch and the template in .github/pull_request_template.md. Never push to main. Include the reason, visible change, evidence and limits in every PR.
- Have a fresh-context agent (fork_turns="none") review the diff against main independently. Give it the PR number and the user request, without the implementation conversation. It must read the diff, check evidence, run appropriate tests and report blockers. Resolve findings and repeat review for each new head.
- A passing reviewer posts its findings as a PR comment and sets the GitHub commit status `Independent review` to success on the exact SHA it inspected. The author must never set its own passing status. Use `gh api repos/thomasmmarshall/tetanus/statuses/SHA -f state=success -f context='Independent review' -f description='Fresh-context review passed' -f target_url=COMMENT_URL` with the actual SHA and review URL. Use failure for blockers. Shared credentials cannot provide a distinct GitHub approver. This status records agent review, not a second person's identity.
- Require both CI jobs, resolved conversations and the current review status. Merge by PR with the expected head SHA, then sync local main by fast-forward. Do not bypass protections. A new commit requires fresh review.
