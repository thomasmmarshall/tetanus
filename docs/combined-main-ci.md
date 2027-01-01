# Combined-tree checks for interacting pull requests

When two open PRs change the same interface, test support or platform-specific module, coordinate one focused check of their combined tree. Record the base SHA, ordered topic SHAs, command, target and outcome in the PR evidence. Start from the current `origin/main` and merge the reviewed heads in expected landing order in a fresh detached worktree. Use the command that covers the shared code and platform. Stop on a merge conflict or failed check. Coordinate a fix before the affected PRs merge.

For the Apple cache validator incident, the focused command is `cargo clippy --locked -p tetanus-cli --bin tetanus --tests --target aarch64-apple-darwin -- -D warnings`. This target and Clippy must already be available. Use a platform-appropriate command for other changes. The existing Linux CI still supplies the full workspace Apple cross-check.

From the repository, substitute exact topic commits for `TOPIC_A` and `TOPIC_B`. Omit the first merge if that topic is already on the chosen base.

```sh
scratch=$(mktemp -d) &&
git fetch origin main &&
base=$(git rev-parse origin/main) &&
git worktree add --detach "$scratch/tree" "$base" &&
git -C "$scratch/tree" -c rerere.enabled=false merge --no-edit TOPIC_A &&
git -C "$scratch/tree" -c rerere.enabled=false merge --no-commit --no-ff TOPIC_B &&
(
    cd "$scratch/tree" &&
    TMPDIR="$scratch" CARGO_TARGET_DIR="$scratch/target" \
        cargo clippy --locked -p tetanus-cli --bin tetanus --tests \
        --target aarch64-apple-darwin -- -D warnings
)
```

This temporary checkout uses a history-only first merge to preserve ordering and an uncommitted final merge to expose the combined source to Clippy. Inspect the outcome before cleaning up. In the scratch checkout only, abort any pending merge with `git -C "$scratch/tree" merge --abort`, then use `git worktree remove "$scratch/tree"`. Keep the scratch directory if any evidence is still needed. Do not push these temporary commits.

## January 1 incident

| Event | Tested or merged commit | Evidence |
| --- | --- | --- |
| #125 PR CI | `3b3acb5685fbac60aaab40510bd87849f9132a9a` | [Checkout and Apple lint](https://github.com/thomasmmarshall/tetanus/actions/runs/53188553766/job/164708342083) |
| #126 PR CI | `8f7f644e7488f432265b2ab6e202436c6eb5ac20` | [Checkout and Apple lint](https://github.com/thomasmmarshall/tetanus/actions/runs/53188582485/job/164708432169) |
| #125 merged at 19:35:14 UTC | `7bab8aaa533f0203137edd22a0e70afb6701fd80` | [PR #125](https://github.com/thomasmmarshall/tetanus/pull/125) |
| #126 merged at 19:35:54 UTC | `15c5c7ef589db858473ba6be34d783acdf693dbb`, parent `85eac29` includes #125 | [PR #126](https://github.com/thomasmmarshall/tetanus/pull/126) |
| #124 Apple CI failed | `8a188d2f1c0bd88e8c472e414faf95d3e6668df2` | [Dead code errors](https://github.com/thomasmmarshall/tetanus/actions/runs/53188925014/job/164709495183) |
| #129 supplied the missing caller | `0ff8c704da57cc1a427455077995cce801abdfe9` | [PR #129](https://github.com/thomasmmarshall/tetanus/pull/129) |

Both PR checkouts began before #125 merged. #126's later merge brought the test support into an Apple build where `check_key_cache` and its `Key` variant had no caller. The `main` push CI on #126's merge was [cancelled](https://github.com/thomasmmarshall/tetanus/actions/runs/53188852778) under the workflow's shared main concurrency group. A subsequent PR check on the combined code reported both errors with `-D warnings`.

GitHub required the Linux CI and Codex status checks with the strict up-to-date setting disabled. The PR workflow already runs the lint on a synthetic merge. A second workflow check would leave the same interval for main to advance after validation. The focused check above catches known interactions on an explicit tree and also leaves that interval. Binding validation to the actual merge would require merge-time enforcement such as GitHub's strict status checks or merge queue. [GitHub branch protection documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)

## Focused replay

In a private detached checkout at `85eac29`, merge the #126 topic `ab94c8f` without committing. Require the index tree to match `15c5c7e^{tree}` and the focused lint to report both historical errors. Then run the same lint at the repaired `0ff8c70` and require success. Stop on a tree mismatch, different failure or failed repair control.

The merge was textually clean and the index tree matched exactly. The focused command reported both dead-code errors on the combined tree and passed on the repaired control. The replay used Git 2.54.0 and Rust 1.101.0 on arm64 macOS with the Apple Silicon target and no additional Rust flags. No GPU work, timing comparison or model ran.
