import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_review_gate import BOT_ID, BOT_LOGIN, discover, evaluate, main, pull_head, was_retargeted


CONTEXT = "Codex code review"
HEAD = "a" * 40
OTHER_HEAD = "b" * 40
REPO = "owner/repo"
LIVE_PULL = {"number": 42, "state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
UPDATED_PULL = {**LIVE_PULL, "head": {"sha": OTHER_HEAD}}
COMMIT_STATUS_URL = f"repos/{REPO}/commits/{HEAD}/status"
WRITE_STATUS_URL = f"repos/{REPO}/statuses/{HEAD}"
SUCCESS = ("success", "Codex code review passed on this commit")
RUNNING = ("pending", "Codex code review running on this commit")
STALE = ("pending", "Code review covers another commit")
FINDING = ("failure", "Codex reported unresolved findings on this commit")
UNCHECKED = ("pending", "Unable to refresh the Codex review summary")
UNVERIFIED_BASE = ("pending", "Unable to verify the current PR base history")
RETARGETED = ("failure", "PR base changed. Open a new PR against main with a new head commit")
WAITING_FOR_RETRY = ("pending", "Codex code review execution failed. Waiting for a retry")
BASE_CHANGED = {"event": "base_ref_changed", "created_at": "2027-01-01T14:19:44Z"}


def review(sha=HEAD, status="completed", unresolved=False):
    return {"commit_sha": sha, "status": status, "has_unresolved_findings": unresolved}


def comment(code, **other_reviews):
    summary = json.dumps({"code_review": code, **other_reviews})
    return {
        "user": {"id": BOT_ID, "login": BOT_LOGIN, "type": "Bot"},
        "body": f"<!-- codex-review-state:v1 {summary} -->",
        "updated_at": "2027-01-01T14:19:47Z",
    }


def status(result, context=CONTEXT):
    state, description = result
    return {"context": context, "state": state, "description": description}


class ReviewGateTest(unittest.TestCase):
    def test_workflow_avoids_the_repository_blocked_trigger(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/codex-reviews.yml"
        self.assertNotIn("pull_request_target", workflow.read_text())

    def test_code_review_passes_with_security_disabled_or_in_any_state(self):
        for extra in (
            {},
            {"security_review": None},
            {"security_review": review(status="running")},
            {"security_review": review(status="failed", unresolved=True)},
            {"security_review": review(unresolved=None)},
        ):
            with self.subTest(extra=extra):
                summary = comment(review(), **extra)
                self.assertEqual(evaluate([summary], HEAD), SUCCESS)
                self.assertEqual(self.run_gate(summary), [SUCCESS])

    def test_other_review_cannot_cover_a_missing_or_nonpassing_code_review(self):
        for code, expected in (
            (None, ("failure", "Code review missing from the Codex summary")),
            (review(sha=OTHER_HEAD, unresolved=True), STALE),
            (review(status="running"), RUNNING),
            (review(status="failed"), WAITING_FOR_RETRY),
            (review(unresolved=True), FINDING),
            (review(status="failed", unresolved=True), FINDING),
        ):
            with self.subTest(code=code):
                self.assertEqual(evaluate([comment(code, security_review=review())], HEAD), expected)

    def test_missing_stale_pending_or_indeterminate_review_cannot_pass(self):
        for incomplete in (
            review(sha=None, status=None, unresolved=None),
            review(sha=OTHER_HEAD),
            review(status="in_progress"),
            review(unresolved=None),
            review(unresolved=0),
            review(unresolved="false"),
        ):
            with self.subTest(incomplete=incomplete):
                self.assertEqual(evaluate([comment(incomplete)], HEAD)[0], "pending")

    def test_comment_author_must_be_the_codex_bot(self):
        for field, value in (("id", 123), ("login", "different[bot]"), ("type", "User")):
            with self.subTest(field=field):
                forged = comment(review())
                forged["user"][field] = value
                self.assertEqual(evaluate([forged], HEAD)[0], "pending")

    def test_malformed_or_ambiguous_summary_fails(self):
        valid = comment(review())
        duplicate_marker = {**valid, "body": valid["body"] * 2}
        invalid_json = {**valid, "body": "<!-- codex-review-state:v1 {broken} -->"}
        for summaries in ([valid, valid], [duplicate_marker], [invalid_json]):
            self.assertEqual(evaluate(summaries, HEAD)[0], "failure")

    def run_gate(self, summary, *, scheduled=False, previous=(), latest=LIVE_PULL, events=(), newest_events=None):
        writes = []
        heads = iter((LIVE_PULL, latest))
        event_reads = iter((events, events if newest_events is None else newest_events))

        def api(url, *args):
            if url == f"repos/{REPO}/pulls/42":
                return next(heads, latest)
            if url == COMMIT_STATUS_URL:
                return {"statuses": previous}
            if url == f"repos/{REPO}/issues/42/events?per_page=100":
                return [list(next(event_reads, events))]
            if url == f"repos/{REPO}/issues/42/comments?per_page=100":
                if isinstance(summary, Exception):
                    raise summary
                return [[summary]]
            self.assertEqual(url, WRITE_STATUS_URL)
            self.assertEqual(args[:2], ("--method", "POST"))
            fields = dict(arg.split("=", 1) for arg in args[3::2])
            self.assertEqual(fields.pop("target_url"), "https://github.example/owner/repo/actions/runs/123")
            self.assertEqual(fields["context"], CONTEXT)
            writes.append((fields["state"], fields["description"]))
            return fields

        with TemporaryDirectory() as temp:
            event_path = Path(temp, "event.json")
            event_path.write_text(json.dumps({"inputs": {"pull_request": "42"}}))
            env = {
                "GITHUB_EVENT_NAME": "schedule" if scheduled else "workflow_dispatch",
                "CODEX_REVIEW_PR": "42",
                "GITHUB_EVENT_PATH": str(event_path),
                "GITHUB_REPOSITORY": REPO,
                "GITHUB_SERVER_URL": "https://github.example",
                "GITHUB_RUN_ID": "123",
            }
            with patch.dict(os.environ, env), patch("codex_review_gate.github_api", side_effect=api):
                if isinstance(summary, Exception):
                    with self.assertRaises(type(summary)):
                        main()
                else:
                    main()
        return writes

    def test_dispatch_and_schedule_do_not_publish_for_a_stale_head(self):
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                self.assertEqual(self.run_gate(comment(review()), scheduled=scheduled, latest=UPDATED_PULL), [])

    def test_gate_rechecks_base_history_before_publishing_a_success(self):
        self.assertEqual(self.run_gate(comment(review()), newest_events=[BASE_CHANGED]), [RETARGETED])

    def test_base_changes_use_paginated_issue_events(self):
        for event in ("base_ref_changed", "automatic_base_change_succeeded"):
            pages = [[{"event": "subscribed"}], [{"event": event}]]
            with self.subTest(event=event), patch("codex_review_gate.github_api", return_value=pages) as api:
                self.assertIs(was_retargeted(REPO, 42), True)
                api.assert_called_once_with(f"repos/{REPO}/issues/42/events?per_page=100", "--paginate", "--slurp")

    def test_retarget_blocks_later_completion_on_same_commit(self):
        fresh_summary = comment(review())
        completed = '<relative-time datetime="2027-01-01T14:19:46Z">2027-01-01T14:19:46Z</relative-time>'
        fresh_summary["body"] += f"\n| **Code Review** | ✅ **Completed** {completed} | `{HEAD[:7]}` | Manual request |"
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                self.assertEqual(
                    self.run_gate(fresh_summary, scheduled=scheduled, events=[BASE_CHANGED]), [RETARGETED]
                )

    def test_schedule_withdraws_terminal_success_after_retargeting_or_unknown_history(self):
        for events, expected in (([BASE_CHANGED], RETARGETED), ([{"event": None}], UNVERIFIED_BASE)):
            with self.subTest(events=events):
                self.assertEqual(
                    self.run_gate(comment(review()), scheduled=True, previous=[status(SUCCESS)], events=events),
                    [expected],
                )

    def test_dispatch_invalidates_results_if_the_summary_cannot_be_fetched(self):
        self.assertEqual(
            self.run_gate(subprocess.CalledProcessError(1, "gh"), previous=[status(SUCCESS)]), [UNCHECKED]
        )

    def test_scheduled_refresh_recovers_missing_or_pending_result(self):
        for previous, code, expected in (
            ([], review(), [SUCCESS]),
            ([status(SUCCESS, "Codex reviews")], review(), [SUCCESS]),
            ([status(FINDING, "Codex security review")], review(), [SUCCESS]),
            ([status(RUNNING)], review(), [SUCCESS]),
            ([status(RUNNING)], review(unresolved=True), [FINDING]),
            ([status(RUNNING)], review(status="running"), []),
            ([status(SUCCESS)], review(), []),
        ):
            with self.subTest(previous=previous, code=code):
                self.assertEqual(self.run_gate(comment(code), scheduled=True, previous=previous), expected)

    def test_scheduled_refresh_recovers_a_successful_retry_after_execution_failed(self):
        writes = self.run_gate(comment(review(status="failed")))
        self.assertEqual(writes, [WAITING_FOR_RETRY])
        self.assertEqual(self.run_gate(comment(review()), scheduled=True, previous=[status(writes[0])]), [SUCCESS])

    def test_schedule_discovers_missing_pending_and_retargeted_success(self):
        pulls = [{**LIVE_PULL, "number": number, "head": {"sha": letter * 40}}
                 for number, letter in enumerate("abcdef", 42)]
        responses = [
            [pulls],
            {"statuses": [status(SUCCESS, "Codex reviews")]},
            {"statuses": [status(RUNNING)]},
            {"statuses": [status(WAITING_FOR_RETRY)]},
            {"statuses": [status(FINDING)]},
            {"statuses": [status(SUCCESS)]},
            [[]],
            {"statuses": [status(SUCCESS)]},
            [[BASE_CHANGED]],
        ]
        with patch("codex_review_gate.github_api", side_effect=responses):
            self.assertEqual(discover(REPO), [42, 43, 44, 47])

    def test_gate_only_targets_open_pull_requests_to_main(self):
        self.assertEqual(pull_head(LIVE_PULL), HEAD)
        self.assertIsNone(pull_head({**LIVE_PULL, "state": "closed"}))
        self.assertIsNone(pull_head({**LIVE_PULL, "base": {"ref": "other"}}))


if __name__ == "__main__":
    unittest.main()
