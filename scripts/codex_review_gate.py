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
AWAITING_BASE_REVIEW = "Waiting for a completed Codex review after the PR base changed"
UNVERIFIED_BASE = "Unable to verify the current PR base history"
REVIEW_ROW = re.compile(
    r"^\|[^|\n]*\*\*(Code Review|Security Review)\*\*[^\S\n]*\|([^|\n]*)\|([^|\n]*)\|",
    re.MULTILINE,
)
COMPLETED_ROW_STATUS = re.compile(
    r'\s*✅ \*\*Completed\*\* <relative-time datetime="([^"]+)">[^<]+</relative-time>\s*'
)


def is_codex(user):
    return bool(user) and user.get("id") == BOT_ID and user.get("login") == BOT_LOGIN


def github_timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value
    ):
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


def completed_after_base_change(body, name, head_sha, base_changed_at, summary_updated_at):
    if base_changed_at is None:
        return True
    rows = [(status, sha) for review, status, sha in REVIEW_ROW.findall(body) if review == name]
    if len(rows) != 1:
        return False
    status, sha = rows[0]
    matched_status = COMPLETED_ROW_STATUS.fullmatch(status)
    matched_sha = re.fullmatch(r"\s*`([0-9a-f]{7,40})`\s*", sha)
    if not matched_status or not matched_sha or not head_sha.startswith(matched_sha[1]):
        return False
    completed_at = github_timestamp(matched_status[1])
    summary_time = github_timestamp(summary_updated_at)
    # GitHub timeline timestamps have second precision. The event and the
    # review cannot be ordered safely when both fall in the same second.
    return (
        completed_at is not None
        and summary_time is not None
        and base_changed_at < completed_at.replace(microsecond=0) <= summary_time
    )


def evaluate(comments, head_sha, reactions=(), *, base_changed_at=None):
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

    summary_updated_at = summaries[0].get("updated_at")
    code_result = evaluate_review(summary.get("code_review"), head_sha)
    if code_result[0] == "success" and not completed_after_base_change(
        body, "Code Review", head_sha, base_changed_at, summary_updated_at
    ):
        code_result = ("pending", AWAITING_BASE_REVIEW)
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
            if has_fresh_attestation(reactions, summary_updated_at):
                security_result = ("success", "Codex confirmed the completed security review was clean")
            else:
                security_result = ("pending", AWAITING_ATTESTATION)
        else:
            security_result = ("pending", "Waiting for a clean code review and Codex approval")
    if (
        security_result[0] == "success" or security_result[1] == AWAITING_ATTESTATION
    ) and not completed_after_base_change(body, "Security Review", head_sha, base_changed_at, summary_updated_at):
        security_result = ("pending", AWAITING_BASE_REVIEW)
    return {CODE_CONTEXT: code_result, SECURITY_CONTEXT: security_result}


def github_api(*args):
    response = subprocess.check_output(["gh", "api", *args], text=True)
    return json.loads(response)


def issue_items(repo, number, kind):
    pages = github_api(
        f"repos/{repo}/issues/{number}/{kind}?per_page=100", "--paginate", "--slurp"
    )
    if not isinstance(pages, list) or any(not isinstance(page, list) for page in pages):
        raise ValueError("GitHub returned invalid issue data")
    items = [item for page in pages for item in page]
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("GitHub returned an invalid issue item")
    return items


def base_history(repo, number):
    try:
        timeline = issue_items(repo, number, "timeline")
    except (subprocess.SubprocessError, ValueError):
        return False, None
    if any(not isinstance(item.get("event"), str) for item in timeline):
        return False, None
    changes = [
        github_timestamp(item.get("created_at")) for item in timeline if item["event"] == "base_ref_changed"
    ]
    if None in changes:
        return False, None
    return True, max(changes, default=None)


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
        status["context"]: status
        for status in statuses["statuses"]
        if status["context"] in STATUS_CONTEXTS
    }


def has_unsettled_review(statuses):
    return any(context not in statuses or statuses[context]["state"] == "pending" for context in STATUS_CONTEXTS)


def status_covers_base(status, history):
    known, base_changed_at = history
    if not known:
        return False
    if base_changed_at is None:
        return True
    created_at = github_timestamp(status.get("created_at"))
    return created_at is not None and created_at > base_changed_at


def has_outdated_success(statuses, history):
    return any(
        status["state"] == "success" and not status_covers_base(status, history)
        for status in statuses.values()
    )


def discover(repo):
    pages = github_api(
        f"repos/{repo}/pulls?state=open&base=main&per_page=100", "--paginate", "--slurp"
    )
    waiting = []
    for page in pages:
        for pull in page:
            head = pull_head(pull)
            if head is None:
                continue
            number = pull["number"]
            statuses = review_statuses(repo, head)
            if has_unsettled_review(statuses) or (
                any(status["state"] == "success" for status in statuses.values())
                and has_outdated_success(statuses, base_history(repo, number))
            ):
                waiting.append(number)
                if len(waiting) == 256:
                    return waiting
    return waiting


def reconcile(repo, number, scheduled=False):
    pull_url = f"repos/{repo}/pulls/{number}"
    head = pull_head(github_api(pull_url))
    if head is None:
        return

    status_url = f"repos/{repo}/statuses/{head}"
    history = base_history(repo, number)
    previous = review_statuses(repo, head) if scheduled else {}
    if scheduled and not (has_unsettled_review(previous) or has_outdated_success(previous, history)):
        return
    run_url = f'{os.environ["GITHUB_SERVER_URL"]}/{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'

    def changed_statuses(results):
        changes = {}
        for context, (state, description) in results.items():
            old = previous.get(context, {})
            if (old.get("state"), old.get("description")) != (state, description) or (
                state == "success" and not status_covers_base(old, history)
            ):
                changes[context] = (state, description)
        return changes

    def publish_changes(results):
        changes = changed_statuses(results)
        if not changes:
            return True
        if pull_head(github_api(pull_url)) != head:
            return False
        # The head can stay unchanged through a retarget. Re-read the base
        # history just before publishing any new success.
        current_history = True
        if any(state == "success" for state, _ in changes.values()) and base_history(repo, number) != history:
            current_history = False
            changes = changed_statuses(same_result("pending", UNVERIFIED_BASE))
        # The statuses are separate API writes. Withdraw any previous success
        # before publishing a new one so auto-merge cannot see two stale greens.
        for context in sorted(changes, key=lambda context: changes[context][0] == "success"):
            state, description = changes[context]
            previous[context] = github_api(
                status_url,
                "--method", "POST",
                "-f", f"context={context}",
                "-f", f"state={state}",
                "-f", f"description={description}",
                "-f", f"target_url={run_url}",
            )
        return current_history

    try:
        if history[0]:
            results = evaluate(issue_items(repo, number, "comments"), head, base_changed_at=history[1])
        else:
            results = same_result("pending", UNVERIFIED_BASE)
        if not scheduled:
            previous = review_statuses(repo, head)
    except (subprocess.SubprocessError, ValueError):
        if not scheduled or has_outdated_success(previous, history):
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
            reactions = issue_items(repo, number, "reactions")
            results = evaluate(issue_items(repo, number, "comments"), head, reactions, base_changed_at=history[1])
            if results[SECURITY_CONTEXT][1] != AWAITING_ATTESTATION:
                break
    if scheduled:
        previous = review_statuses(repo, head)
        if not (has_unsettled_review(previous) or has_outdated_success(previous, history)):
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
