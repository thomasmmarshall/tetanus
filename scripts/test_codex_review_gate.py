import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_review_gate import BOT_ID, BOT_LOGIN, evaluate, main, pull_head


HEAD = "a" * 40
OTHER_HEAD = "b" * 40


def review(sha=HEAD, status="completed", unresolved=False):
    return {
        "commit_sha": sha,
        "status": status,
        "has_unresolved_findings": unresolved,
    }


def comment(code, security):
    summary = json.dumps({"code_review": code, "security_review": security})
    return {
        "user": {"id": BOT_ID, "login": BOT_LOGIN, "type": "Bot"},
        "body": f"<!-- codex-review-state:v1 {summary} -->",
    }


class ReviewGateTest(unittest.TestCase):
    def test_both_current_reviews_must_pass(self):
        self.assertEqual(evaluate([comment(review(), review())], HEAD)[0], "success")

    def test_missing_stale_pending_or_indeterminate_review_cannot_pass(self):
        for security in (
            review(sha=None, status=None, unresolved=None),
            review(sha=OTHER_HEAD),
            review(status="in_progress"),
            review(unresolved=None),
            review(unresolved=0),
            review(unresolved="false"),
        ):
            with self.subTest(security=security):
                self.assertEqual(evaluate([comment(review(), security)], HEAD)[0], "pending")
                self.assertEqual(evaluate([comment(security, review())], HEAD)[0], "pending")

    def test_unresolved_finding_in_either_current_review_blocks_merge(self):
        finding = review(unresolved=True)
        for summary in (comment(review(), finding), comment(finding, review())):
            self.assertEqual(evaluate([summary], HEAD)[0], "failure")

    def test_comment_author_must_be_the_codex_bot(self):
        for field, value in (("id", 123), ("login", "different[bot]"), ("type", "User")):
            with self.subTest(field=field):
                forged = comment(review(), review())
                forged["user"][field] = value
                self.assertEqual(evaluate([forged], HEAD)[0], "pending")

    def test_malformed_or_ambiguous_summary_cannot_pass(self):
        summary = comment(review(), review())
        self.assertEqual(evaluate([summary, summary], HEAD)[0], "failure")
        summary["body"] += summary["body"]
        self.assertEqual(evaluate([summary], HEAD)[0], "failure")
        summary["body"] = "<!-- codex-review-state:v1 {broken} -->"
        self.assertEqual(evaluate([summary], HEAD)[0], "failure")
        summary["body"] = '<!-- codex-review-state:v1 {"code_review": null} -->'
        self.assertEqual(evaluate([summary], HEAD)[0], "failure")

    def test_dispatch_checks_live_pull_and_never_publishes_stale_success(self):
        pull = {"state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
        updated_pull = {**pull, "head": {"sha": OTHER_HEAD}}
        for latest, expected_states in (
            (pull, ["state=pending", "state=success"]),
            (updated_pull, ["state=pending"]),
        ):
            with self.subTest(latest=latest), TemporaryDirectory() as temp:
                event_path = Path(temp, "event.json")
                event_path.write_text(json.dumps({"inputs": {"pull_request": "42"}}))
                env = {
                    "GITHUB_EVENT_PATH": str(event_path),
                    "GITHUB_REPOSITORY": "owner/repo",
                    "GITHUB_SERVER_URL": "https://github.example",
                    "GITHUB_RUN_ID": "123",
                }
                responses = [pull, {}, [[comment(review(), review())]], latest, {}]
                with patch.dict(os.environ, env), patch(
                    "codex_review_gate.github_api", side_effect=responses
                ) as api:
                    main()
                calls = [call.args for call in api.call_args_list]
                self.assertEqual(calls[0], ("repos/owner/repo/pulls/42",))
                self.assertEqual(calls[2][0], "repos/owner/repo/issues/42/comments?per_page=100")
                statuses = [call for call in calls if "--method" in call]
                self.assertEqual([call[6] for call in statuses], expected_states)
                self.assertTrue(all(call[0] == f"repos/owner/repo/statuses/{HEAD}" for call in statuses))

    def test_gate_only_targets_open_pull_requests_to_main(self):
        pull = {"state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
        self.assertEqual(pull_head(pull), HEAD)
        self.assertIsNone(pull_head({**pull, "state": "closed"}))
        self.assertIsNone(pull_head({**pull, "base": {"ref": "other"}}))


if __name__ == "__main__":
    unittest.main()
