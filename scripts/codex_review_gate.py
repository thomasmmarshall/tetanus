"""Combine the trusted Codex review summary into one commit status."""

import json
import os
from pathlib import Path
import re
import subprocess


BOT_ID = 199175422
BOT_LOGIN = "chatgpt-codex-connector[bot]"
MARKER = "codex-review-state:v1"
SUMMARY = re.compile(r"<!--\s*codex-review-state:v1\s+({.*?})\s*-->", re.DOTALL)
REVIEW_TYPES = ("code_review", "security_review")
STATUS_CONTEXT = "Codex reviews"


def evaluate(comments, head_sha):
    summaries = [
        comment
        for comment in comments
        if (comment.get("user") or {}).get("id") == BOT_ID
        and comment["user"].get("login") == BOT_LOGIN
        and comment["user"].get("type") == "Bot"
        and MARKER in (comment.get("body") or "")
    ]
    if not summaries:
        return "pending", "Waiting for the Codex review summary"
    if len(summaries) != 1:
        return "failure", "Multiple Codex review summaries"
    body = summaries[0]["body"]
    matches = SUMMARY.findall(body)
    if len(matches) != 1 or body.count(MARKER) != 1:
        return "failure", "Invalid Codex review summary"
    try:
        summary = json.loads(matches[0])
    except json.JSONDecodeError:
        return "failure", "Invalid Codex review summary"

    reviews = [summary.get(kind) for kind in REVIEW_TYPES]
    if not all(isinstance(review, dict) for review in reviews):
        return "failure", "Incomplete Codex review summary"
    current = [review for review in reviews if review.get("commit_sha") == head_sha]
    if any(review.get("has_unresolved_findings") is True for review in current):
        return "failure", "Codex reported unresolved findings on this commit"
    if all(
        review.get("commit_sha") == head_sha
        and review.get("status") == "completed"
        and review.get("has_unresolved_findings") is False
        for review in reviews
    ):
        return "success", "Codex code and security reviews passed on this commit"
    return "pending", "Waiting for clean code and security reviews on this commit"


def github_api(*args):
    response = subprocess.check_output(["gh", "api", *args], text=True)
    return json.loads(response)


def pull_head(pull):
    if pull["state"] != "open" or pull["base"]["ref"] != "main":
        return None
    sha = pull["head"]["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("GitHub returned an invalid head SHA")
    return sha


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if "inputs" in event:
        # The workflow_dispatch event payload serializes inputs as strings.
        number = event["inputs"]["pull_request"]
    else:
        number = (event.get("pull_request") or event["issue"])["number"]
    if not re.fullmatch(r"[1-9][0-9]*", str(number)):
        raise ValueError("Invalid pull request number")
    repo = os.environ["GITHUB_REPOSITORY"]
    pull_url = f"repos/{repo}/pulls/{number}"
    head = pull_head(github_api(pull_url))
    if head is None:
        return

    status_url = f"repos/{repo}/statuses/{head}"
    run_url = f'{os.environ["GITHUB_SERVER_URL"]}/{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'

    def publish(state, description):
        github_api(
            status_url,
            "--method", "POST",
            "-f", f"context={STATUS_CONTEXT}",
            "-f", f"state={state}",
            "-f", f"description={description}",
            "-f", f"target_url={run_url}",
        )

    # Invalidate a previous result if fetching the current review summary fails.
    publish("pending", "Checking current Codex reviews")
    pages = github_api(
        f"repos/{repo}/issues/{number}/comments?per_page=100", "--paginate", "--slurp"
    )
    state, description = evaluate((comment for page in pages for comment in page), head)
    # The status belongs only to the head actually inspected. A synchronize
    # event schedules its own evaluation if the PR moved while we read comments.
    if pull_head(github_api(pull_url)) == head:
        publish(state, description)


if __name__ == "__main__":
    main()
