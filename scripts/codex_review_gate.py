"""Publish separate commit statuses from the trusted Codex review summary."""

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
CODE_CONTEXT = "Codex code review"
SECURITY_CONTEXT = "Codex security review"
STATUS_CONTEXTS = (CODE_CONTEXT, SECURITY_CONTEXT)
AWAITING_ATTESTATION = "Waiting for the Codex bot to confirm the security review is clean"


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


def same_result(state, description):
    return dict.fromkeys(STATUS_CONTEXTS, (state, description))


def evaluate_review(review, head_sha):
    if not isinstance(review, dict):
        return "failure", "Review missing from the Codex summary"
    sha = review.get("commit_sha")
    if not sha:
        return "pending", "Waiting for a review on this commit"
    if sha != head_sha:
        return "pending", "Review covers another commit"
    if review.get("has_unresolved_findings") is True:
        return "failure", "Codex reported unresolved findings on this commit"
    status = review.get("status")
    if status == "failed":
        return "failure", "Codex reported that the review failed"
    if status in ("queued", "running"):
        return "pending", f"Codex review {status} on this commit"
    if status != "completed":
        return "pending", "Waiting for the review to complete on this commit"
    if review.get("has_unresolved_findings") is False:
        return "success", "Codex review passed on this commit"
    return "pending", "Waiting for Codex to confirm the completed review is clean"


def evaluate(comments, head_sha, reactions=()):
    summaries = [
        comment
        for comment in comments
        if is_codex(comment.get("user"))
        and comment["user"].get("type") == "Bot"
        and MARKER in (comment.get("body") or "")
    ]
    if not summaries:
        return same_result("pending", "Waiting for the Codex review summary")
    if len(summaries) != 1:
        return same_result("failure", "Multiple Codex review summaries")
    body = summaries[0]["body"]
    matches = SUMMARY.findall(body)
    if len(matches) != 1 or body.count(MARKER) != 1:
        return same_result("failure", "Invalid Codex review summary")
    try:
        summary = json.loads(matches[0])
    except json.JSONDecodeError:
        return same_result("failure", "Invalid Codex review summary")

    code_result = evaluate_review(summary.get("code_review"), head_sha)
    security = summary.get("security_review")
    security_result = evaluate_review(security, head_sha)
    # A PR reaction attests to both reviews. Use it only with a completed
    # clean code review and an explicit pair of null security finding fields.
    if (
        isinstance(security, dict)
        and security.get("commit_sha") == head_sha
        and security.get("status") == "completed"
        and "has_unresolved_findings" in security
        and security["has_unresolved_findings"] is None
        and "has_any_findings" in security
        and security["has_any_findings"] is None
    ):
        if code_result[0] == "success":
            if has_fresh_attestation(reactions, summaries[0].get("updated_at")):
                security_result = ("success", "Codex confirmed the completed security review was clean")
            else:
                security_result = ("pending", AWAITING_ATTESTATION)
        else:
            security_result = ("pending", "Waiting for a clean code review and Codex approval")
    return {CODE_CONTEXT: code_result, SECURITY_CONTEXT: security_result}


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


def review_statuses(repo, head):
    statuses = github_api(f"repos/{repo}/commits/{head}/status")
    return {
        status["context"]: (status["state"], status.get("description"))
        for status in statuses["statuses"]
        if status["context"] in STATUS_CONTEXTS
    }


def has_unsettled_review(statuses):
    return any(context not in statuses or statuses[context][0] == "pending" for context in STATUS_CONTEXTS)


def discover(repo):
    pages = github_api(
        f"repos/{repo}/pulls?state=open&base=main&per_page=100", "--paginate", "--slurp"
    )
    waiting = []
    for page in pages:
        for pull in page:
            head = pull_head(pull)
            if head is not None and has_unsettled_review(review_statuses(repo, head)):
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
    previous = review_statuses(repo, head) if scheduled else {}
    if scheduled and not has_unsettled_review(previous):
        return
    run_url = f'{os.environ["GITHUB_SERVER_URL"]}/{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'

    def publish_changes(results):
        changes = {
            context: result
            for context, result in results.items()
            if previous.get(context) != result
        }
        if not changes:
            return True
        if pull_head(github_api(pull_url)) != head:
            return False
        # The statuses are separate API writes. Withdraw any previous success
        # before publishing a new one so auto-merge cannot see two stale greens.
        for context in sorted(changes, key=lambda context: changes[context][0] == "success"):
            state, description = changes[context]
            github_api(
                status_url,
                "--method", "POST",
                "-f", f"context={context}",
                "-f", f"state={state}",
                "-f", f"description={description}",
                "-f", f"target_url={run_url}",
            )
        previous.update(changes)
        return True

    def issue_items(kind):
        pages = github_api(
            f"repos/{repo}/issues/{number}/{kind}?per_page=100", "--paginate", "--slurp"
        )
        return (item for page in pages for item in page)

    try:
        results = evaluate(issue_items("comments"), head)
        if not scheduled:
            previous = review_statuses(repo, head)
    except (subprocess.SubprocessError, ValueError):
        if not scheduled:
            publish_changes(same_result("pending", "Unable to refresh the Codex review summary"))
        raise

    # Publish code as soon as it is evaluated, even when the security check
    # still needs its attestation. Skip unchanged statuses during later edits.
    if not scheduled and not publish_changes(results):
        return
    if results[SECURITY_CONTEXT][1] == AWAITING_ATTESTATION:
        # The bot can add its reaction after the summary edit that triggered
        # this run. GitHub has no Actions event for reaction creation.
        for attempt in range(1 if scheduled else 7):
            if attempt:
                time.sleep(5)
            reactions = list(issue_items("reactions"))
            results = evaluate(issue_items("comments"), head, reactions)
            if results[SECURITY_CONTEXT][1] != AWAITING_ATTESTATION:
                break
    if scheduled:
        previous = review_statuses(repo, head)
        if not has_unsettled_review(previous):
            return
    publish_changes(results)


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
