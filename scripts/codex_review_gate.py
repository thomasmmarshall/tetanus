"""Combine the trusted Codex review summary into one commit status."""

from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import time


BOT_ID = 199175422
BOT_LOGIN = "chatgpt-codex-connector[bot]"
MARKER = "codex-review-state:v1"
SUMMARY = re.compile(r"<!--\s*codex-review-state:v1\s+({.*?})\s*-->", re.DOTALL)
REVIEW_TYPES = ("code_review", "security_review")
STATUS_CONTEXT = "Codex reviews"
AWAITING_ATTESTATION = "Waiting for the Codex bot to confirm both reviews are clean"


def is_codex(user):
    return bool(user) and user.get("id") == BOT_ID and user.get("login") == BOT_LOGIN


def github_timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def has_fresh_attestation(reactions, summary_updated_at):
    summary_time = github_timestamp(summary_updated_at)
    if summary_time is None:
        return False
    for reaction in reactions:
        if reaction.get("content") == "+1" and is_codex(reaction.get("user")):
            reaction_time = github_timestamp(reaction.get("created_at"))
            if reaction_time is not None and reaction_time >= summary_time:
                return True
    return False


def review_progress(review, head_sha):
    sha = review.get("commit_sha")
    if not sha:
        return "waiting for current commit"
    if sha != head_sha:
        return "on another commit"
    status = review.get("status")
    if status in ("queued", "running", "completed", "failed"):
        return status
    return "pending"


def evaluate(comments, head_sha, reactions=()):
    summaries = [
        comment
        for comment in comments
        if is_codex(comment.get("user"))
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
    code, security = reviews
    current = [review for review in reviews if review.get("commit_sha") == head_sha]
    if any(review.get("has_unresolved_findings") is True for review in current):
        return "failure", "Codex reported unresolved findings on this commit"
    if len(current) != len(REVIEW_TYPES) or any(
        review.get("status") != "completed" for review in reviews
    ):
        return (
            "pending",
            f"Codex code review {review_progress(code, head_sha)}, "
            f"security review {review_progress(security, head_sha)}",
        )
    if code.get("has_unresolved_findings") is False:
        if security.get("has_unresolved_findings") is False:
            return "success", "Codex code and security reviews passed on this commit"
        # Codex can complete security review with null finding fields. Its
        # documented +1 on the PR confirms both completed reviews were clean.
        if (
            "has_unresolved_findings" in security
            and security["has_unresolved_findings"] is None
            and "has_any_findings" in security
            and security["has_any_findings"] is None
        ):
            if has_fresh_attestation(reactions, summaries[0].get("updated_at")):
                return "success", "Codex confirmed both completed reviews were clean"
            return "pending", AWAITING_ATTESTATION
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


def review_status(repo, head):
    statuses = github_api(f"repos/{repo}/commits/{head}/status")
    for status in statuses["statuses"]:
        if status["context"] == STATUS_CONTEXT:
            return status
    return None


def needs_refresh(status):
    return status is None or status["state"] == "pending"


def discover(repo):
    pages = github_api(
        f"repos/{repo}/pulls?state=open&base=main&per_page=100", "--paginate", "--slurp"
    )
    waiting = []
    for page in pages:
        for pull in page:
            head = pull_head(pull)
            if head is not None and needs_refresh(review_status(repo, head)):
                waiting.append(pull["number"])
                if len(waiting) == 256:
                    return waiting
    return waiting


def reconcile(repo, number, scheduled=False):
    pull_url = f"repos/{repo}/pulls/{number}"
    head = pull_head(github_api(pull_url))
    if head is None:
        return

    status_url = f"repos/{repo}/statuses/{head}"
    if scheduled and not needs_refresh(review_status(repo, head)):
        return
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
    if not scheduled:
        publish("pending", "Checking current Codex reviews")

    def issue_items(kind):
        pages = github_api(
            f"repos/{repo}/issues/{number}/{kind}?per_page=100", "--paginate", "--slurp"
        )
        return (item for page in pages for item in page)

    state, description = evaluate(issue_items("comments"), head)
    if description == AWAITING_ATTESTATION:
        # The bot can add its reaction after the summary edit that triggered
        # this run. GitHub has no Actions event for reaction creation.
        for attempt in range(1 if scheduled else 7):
            if attempt:
                time.sleep(5)
            reactions = list(issue_items("reactions"))
            state, description = evaluate(issue_items("comments"), head, reactions)
            if description != AWAITING_ATTESTATION:
                break
    # Publish only if the inspected head is still current. Bot comments for a
    # newer head trigger a separate evaluation.
    if scheduled:
        previous = review_status(repo, head)
        # Recover missed summary updates and late reactions while avoiding
        # repeated writes for reviews that are still in the same state.
        if not needs_refresh(previous) or (
            previous is not None and state == "pending" and previous.get("description") == description
        ):
            return
    if pull_head(github_api(pull_url)) == head:
        publish(state, description)


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    if os.environ.get("GITHUB_EVENT_NAME") == "schedule":
        if "CODEX_REVIEW_PR" in os.environ:
            reconcile(repo, int(os.environ["CODEX_REVIEW_PR"]), scheduled=True)
        else:
            with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
                print(f"pull_requests={json.dumps(discover(repo))}", file=output)
        return

    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    if "inputs" in event:
        number = event["inputs"]["pull_request"]
    else:
        number = event["issue"]["number"]
    if not re.fullmatch(r"[1-9][0-9]*", str(number)):
        raise ValueError("Invalid pull request number")
    reconcile(repo, number)


if __name__ == "__main__":
    main()
