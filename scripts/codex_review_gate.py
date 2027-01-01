"""Publish the code review status from the trusted Codex review summary."""

import json
import os
from pathlib import Path
import re
import subprocess


BOT_ID = 199175422
BOT_LOGIN = "chatgpt-codex-connector[bot]"
MARKER = "codex-review-state:v1"
SUMMARY = re.compile(r"<!--\s*codex-review-state:v1\s+({.*?})\s*-->", re.DOTALL)
STATUS_CONTEXT = "Codex code review"
RETARGETED_PR = "PR base changed. Open a new PR against main with a new head commit"
UNVERIFIED_BASE = "Unable to verify the current PR base history"


def is_codex(user):
    return bool(user) and user.get("id") == BOT_ID and user.get("login") == BOT_LOGIN


def blocked_base_result(retargeted):
    if retargeted:
        return "failure", RETARGETED_PR
    return "pending", UNVERIFIED_BASE


def evaluate(comments, head_sha):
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

    review = summary.get("code_review")
    if not isinstance(review, dict):
        return "failure", "Code review missing from the Codex summary"
    sha = review.get("commit_sha")
    if not sha:
        return "pending", "Waiting for a code review on this commit"
    if sha != head_sha:
        return "pending", "Code review covers another commit"
    if review.get("has_unresolved_findings") is True:
        return "failure", "Codex reported unresolved findings on this commit"
    status = review.get("status")
    if status == "failed":
        return "pending", "Codex code review execution failed. Waiting for a retry"
    if status in ("queued", "running"):
        return "pending", f"Codex code review {status} on this commit"
    if status != "completed":
        return "pending", "Waiting for the code review to complete on this commit"
    if review.get("has_unresolved_findings") is False:
        return "success", "Codex code review passed on this commit"
    return "pending", "Waiting for Codex to confirm the completed code review is clean"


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


def was_retargeted(repo, number):
    # The summary identifies the reviewed head commit and omits the base.
    try:
        events = issue_items(repo, number, "events")
    except (subprocess.SubprocessError, ValueError):
        return None
    if any(not isinstance(item.get("event"), str) for item in events):
        return None
    return any(item["event"] in ("base_ref_changed", "automatic_base_change_succeeded") for item in events)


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
            return status["state"], status.get("description")
    return None


def needs_refresh(status, retargeted=False):
    return status is None or status[0] == "pending" or (status[0] == "success" and retargeted is not False)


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
            status = review_status(repo, head)
            if needs_refresh(status) or (status[0] == "success" and was_retargeted(repo, number) is not False):
                waiting.append(number)
                if len(waiting) == 256:
                    return waiting
    return waiting


def reconcile(repo, number, scheduled=False):
    pull_url = f"repos/{repo}/pulls/{number}"
    head = pull_head(github_api(pull_url))
    if head is None:
        return

    retargeted = was_retargeted(repo, number)
    previous = review_status(repo, head) if scheduled else None
    if scheduled and not needs_refresh(previous, retargeted):
        return

    def publish(result):
        if result == previous or pull_head(github_api(pull_url)) != head:
            return
        if result[0] == "success":
            # The SHA can stay unchanged through a retarget. Re-read the base
            # history just before publishing a new success.
            live_retarget = was_retargeted(repo, number)
            if live_retarget is not False:
                result = blocked_base_result(live_retarget)
        state, description = result
        run_url = f'{os.environ["GITHUB_SERVER_URL"]}/{repo}/actions/runs/{os.environ["GITHUB_RUN_ID"]}'
        github_api(
            f"repos/{repo}/statuses/{head}",
            "--method", "POST",
            "-f", f"context={STATUS_CONTEXT}",
            "-f", f"state={state}",
            "-f", f"description={description}",
            "-f", f"target_url={run_url}",
        )

    try:
        if retargeted is False:
            result = evaluate(issue_items(repo, number, "comments"), head)
        else:
            result = blocked_base_result(retargeted)
        previous = review_status(repo, head)
    except (subprocess.SubprocessError, ValueError):
        if not scheduled:
            publish(("pending", "Unable to refresh the Codex review summary"))
        raise

    if not scheduled or needs_refresh(previous, retargeted):
        publish(result)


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
