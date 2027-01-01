import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_review_gate import AWAITING_ATTESTATION, BOT_ID, BOT_LOGIN, discover, evaluate, main, pull_head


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
    def test_workflow_avoids_the_repository_blocked_trigger(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/codex-reviews.yml"
        self.assertNotIn("pull_request_target", workflow.read_text())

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

    def test_pending_description_distinguishes_current_and_other_commit_reviews(self):
        running = review(status="running", unresolved=None)
        stale = review(sha=OTHER_HEAD, status="running", unresolved=True)
        missing = review(sha=None, status=None, unresolved=None)
        for code, security, description in (
            (review(), running, "Codex code review completed, security review running"),
            (stale, running, "Codex code review on another commit, security review running"),
            (review(), stale, "Codex code review completed, security review on another commit"),
            (missing, review(), "Codex code review waiting for current commit, security review completed"),
        ):
            with self.subTest(code=code, security=security):
                self.assertEqual(evaluate([comment(code, security)], HEAD), ("pending", description))

    def test_null_security_fields_need_a_fresh_reaction_from_codex(self):
        unknown_security = {**review(unresolved=None), "has_any_findings": None}
        summary = {**comment(review(), unknown_security), "updated_at": "2027-01-01T14:19:47Z"}
        attestation = {
            "content": "+1",
            "user": {"id": BOT_ID, "login": BOT_LOGIN, "type": "User"},
            "created_at": "2027-01-01T14:19:49Z",
        }
        self.assertEqual(evaluate([summary], HEAD), ("pending", AWAITING_ATTESTATION))
        self.assertEqual(evaluate([summary], HEAD, [attestation])[0], "success")
        self.assertEqual(
            evaluate([summary], HEAD, [{**attestation, "created_at": summary["updated_at"]}])[0],
            "success",
        )
        for reaction in (
            {**attestation, "created_at": "2027-01-01T14:19:46Z"},
            {**attestation, "created_at": "unknown"},
            {**attestation, "content": "eyes"},
            {**attestation, "user": {"id": 123, "login": BOT_LOGIN}},
            {**attestation, "user": {"id": BOT_ID, "login": "different[bot]"}},
        ):
            with self.subTest(reaction=reaction):
                self.assertEqual(evaluate([summary], HEAD, [reaction])[0], "pending")
        for code, security in (
            (review(unresolved=None), unknown_security),
            (review(), {**unknown_security, "has_any_findings": True}),
            (review(), {**unknown_security, "commit_sha": OTHER_HEAD}),
            (review(), {**unknown_security, "status": "in_progress"}),
            (review(), review(unresolved=None)),
            (review(), {**unknown_security, "has_unresolved_findings": True}),
        ):
            with self.subTest(code=code, security=security):
                changed = {**summary, "body": comment(code, security)["body"]}
                self.assertNotEqual(evaluate([changed], HEAD, [attestation])[0], "success")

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

    def test_scheduled_refresh_publishes_late_reaction_without_churning_success(self):
        pull = {"number": 42, "state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
        security = {**review(unresolved=None), "has_any_findings": None}
        summary = {**comment(review(), security), "updated_at": "2027-01-01T14:19:47Z"}
        reaction = {
            "content": "+1",
            "user": {"id": BOT_ID, "login": BOT_LOGIN},
            "created_at": "2027-01-01T15:02:00Z",
        }
        pending = {"context": "Codex reviews", "state": "pending", "description": AWAITING_ATTESTATION}
        success = {**pending, "state": "success"}
        env = {
            "GITHUB_EVENT_NAME": "schedule",
            "CODEX_REVIEW_PR": "42",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_SERVER_URL": "https://github.example",
            "GITHUB_RUN_ID": "123",
        }
        for expected in (False, True):
            initial = [pull, {"statuses": [pending if expected else success]}]
            if expected:
                initial += [[[summary]], [[reaction]], [[summary]], {"statuses": [pending]}, pull, {}]
            with self.subTest(expected=expected), patch.dict(os.environ, env), patch(
                "codex_review_gate.github_api", side_effect=initial
            ) as api:
                main()
            writes = [call.args for call in api.call_args_list if "--method" in call.args]
            self.assertEqual([args[6] for args in writes], ["state=success"] if expected else [])

    def test_scheduled_refresh_recovers_missed_summary_edit_without_churning_pending(self):
        pull = {"number": 42, "state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
        generic = "Waiting for both Codex reviews to complete on this commit"
        running = "Codex code review completed, security review running"
        stale = "Codex code review completed, security review on another commit"
        clean = "Codex code and security reviews passed on this commit"
        unknown_security = {**review(unresolved=None), "has_any_findings": None}
        env = {
            "GITHUB_EVENT_NAME": "schedule",
            "CODEX_REVIEW_PR": "42",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_SERVER_URL": "https://github.example",
            "GITHUB_RUN_ID": "123",
        }
        for prior, security, latest_head, expected in (
            (None, review(), HEAD, ("success", clean)),
            (None, review(sha=OTHER_HEAD), HEAD, ("pending", stale)),
            (None, review(), OTHER_HEAD, None),
            (generic, review(), HEAD, ("success", clean)),
            (generic, review(unresolved=True), HEAD, ("failure", "Codex reported unresolved findings on this commit")),
            (generic, review(status="running"), HEAD, ("pending", running)),
            (running, unknown_security, HEAD, ("pending", AWAITING_ATTESTATION)),
            (running, review(status="running"), HEAD, None),
            (running, review(), OTHER_HEAD, None),
        ):
            with self.subTest(prior=prior, security=security, latest_head=latest_head):
                statuses = [] if prior is None else [{
                    "context": "Codex reviews", "state": "pending", "description": prior,
                }]
                summary = [[comment(review(), security)]]
                responses = [pull, {"statuses": statuses}, summary]
                if security == unknown_security:
                    responses += [[], summary]
                responses += [{"statuses": statuses}, {**pull, "head": {"sha": latest_head}}, {}]
                with patch.dict(os.environ, env), patch(
                    "codex_review_gate.github_api", side_effect=responses
                ) as api:
                    main()
                writes = [call.args for call in api.call_args_list if "--method" in call.args]
                if expected is None:
                    self.assertEqual(writes, [])
                else:
                    self.assertEqual(
                        [(args[0], args[6], args[8]) for args in writes],
                        [(f"repos/owner/repo/statuses/{HEAD}", f"state={expected[0]}", f"description={expected[1]}")],
                    )

    def test_schedule_discovers_prs_without_a_terminal_gate_status(self):
        def pull(number, sha):
            return {"number": number, "state": "open", "base": {"ref": "main"}, "head": {"sha": sha}}

        another_head = "c" * 40
        pending = {"context": "Codex reviews", "state": "pending", "description": AWAITING_ATTESTATION}
        running = {**pending, "description": "Waiting for both Codex reviews to complete on this commit"}
        responses = [
            [[pull(42, HEAD), pull(43, OTHER_HEAD), pull(44, another_head), pull(45, "d" * 40)]],
            {"statuses": [pending]},
            {"statuses": [running]},
            {"statuses": []},
            {"statuses": [{**pending, "state": "success"}]},
        ]
        with patch("codex_review_gate.github_api", side_effect=responses):
            self.assertEqual(discover("owner/repo"), [42, 43, 44])

    def test_gate_only_targets_open_pull_requests_to_main(self):
        pull = {"state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
        self.assertEqual(pull_head(pull), HEAD)
        self.assertIsNone(pull_head({**pull, "state": "closed"}))
        self.assertIsNone(pull_head({**pull, "base": {"ref": "other"}}))


if __name__ == "__main__":
    unittest.main()
