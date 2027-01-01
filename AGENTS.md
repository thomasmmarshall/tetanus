# Working agreements

- Before each new idea, search the literature, repositories and public discussions including X where accessible. Record search terms, dates, nearest work, differences and access gaps in docs/prior-art.md. Treat novelty as an open question.
- Prefer Rust and Metal. Keep reference implementations independent. Justify assembly or other backend work with profiles and numerical tests.
- Write down the hypothesis, controls, metric and stop condition before measuring. Keep calibration, development and sealed evaluation data separate.
- Update docs/index.md in the same change as each experiment. Include negative results. Keep equations, raw aggregate data, plot source, hardware details, model revision, build flags, commit and seeds together.
- Use small, single-purpose commits. Keep weights, private data, credentials and local traces out of Git. Use synthetic examples. Review public artefacts before publication.
- Shift left. Every agent that finds a bug, whether implementing, reviewing or shepherding a PR or working elsewhere, must investigate how it escaped existing guardrails. Add the earliest proportionate regression test, hook, CI check or agent rule with the fix, or record why a preventive guard is impractical. Record the guard or rationale in the PR evidence while keeping nonpublic security details out of public artifacts. Run scripts/check before handoff and cargo run --locked -- doctor for Metal changes on a physical Mac. Enable .githooks on new clones after reviewing them. Never substitute hosted VM results for physical GPU measurements.
- Check model downloads against the manifest before timing. Record system swap-out deltas around each inference run and flag increases even if every layer is offloaded. Keep raw diagnostic logs local.

## Pull requests

- Give each implementation agent its own worktree and topic branch. Run independent tasks in parallel when they can make progress without waiting on each other. Each implementation agent runs the relevant checks in its worktree and opens its own PR when the change is ready.
- Use a topic branch and the template in .github/pull_request_template.md. Never push to main. Include the reason, visible change, evidence and limits in every PR.
- Have a fresh-context agent (fork_turns="none") review the diff against main independently. Give it the PR number and the user request, without the implementation conversation. It must read the diff, check evidence, run appropriate tests and report blockers. Resolve findings and repeat review for each new head.
- Require both CI jobs, resolved conversations and the `Codex reviews` status on the current PR head. Enable automatic code review and automatic security review for this repository in Codex. The status only passes after the Codex bot reports both reviews complete and free of unresolved findings on that SHA.
- The implementation agent owns fixes and follow-up in its worktree. After a fix or other head update, rerun local checks, push, and confirm both Codex reviews and both CI jobs run on the new SHA. If Codex did not start a review for the new head, request it on the PR with `@codex review` or `@codex security review`. Resolve findings and confirm all required checks pass before handoff.
- On user-authorized PRs from trusted repository branches, opt in to GitHub auto-merge with `gh pr merge --auto --merge --match-head-commit SHA` using the verified head. Verify the merge and sync local main by fast-forward. Follow branch protection for every merge.
