import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from codex_review_gate import (
    AWAITING_ATTESTATION,
    AWAITING_BASE_REVIEW,
    BOT_ID,
    BOT_LOGIN,
    discover,
    evaluate,
    github_timestamp,
    main,
    pull_head,
)


CODE = "Codex code review"
SECURITY = "Codex security review"
HEAD = "a" * 40
OTHER_HEAD = "b" * 40
REPO = "owner/repo"
LIVE_PULL = {"number": 42, "state": "open", "base": {"ref": "main"}, "head": {"sha": HEAD}}
UPDATED_PULL = {**LIVE_PULL, "head": {"sha": OTHER_HEAD}}
COMMIT_STATUS_URL = f"repos/{REPO}/commits/{HEAD}/status"
WRITE_STATUS_URL = f"repos/{REPO}/statuses/{HEAD}"
SUCCESS = ("success", "Codex review passed on this commit")
RUNNING = ("pending", "Codex review running on this commit")
STALE = ("pending", "Review covers another commit")
FINDING = ("failure", "Codex reported unresolved findings on this commit")
ATTESTATION = ("pending", AWAITING_ATTESTATION)
ATTESTED = ("success", "Codex confirmed the completed security review was clean")
UNCHECKED = ("pending", "Unable to refresh the Codex review summary")
UNVERIFIED_BASE = ("pending", "Unable to verify the current PR base history")
OLD_BASE = {"event": "base_ref_changed", "created_at": "2027-01-01T14:19:40Z"}
BASE_CHANGED = {"event": "base_ref_changed", "created_at": "2027-01-01T14:19:44Z"}


def review(sha=HEAD, status="completed", unresolved=False):
    return {"commit_sha": sha, "status": status, "has_unresolved_findings": unresolved}


def comment(code, security):
    summary = json.dumps({"code_review": code, "security_review": security})
    return {
        "user": {"id": BOT_ID, "login": BOT_LOGIN, "type": "Bot"},
        "body": f"<!-- codex-review-state:v1 {summary} -->",
        "updated_at": "2027-01-01T14:19:47Z",
    }


def reaction():
    return {
        "content": "+1",
        "user": {"id": BOT_ID, "login": BOT_LOGIN, "type": "User"},
        "created_at": "2027-01-01T14:19:49Z",
    }


def completed_row(name, sha, timestamp):
    return (
        f'| **{name}** | ✅ **Completed** <relative-time datetime="{timestamp}">'
        f"{timestamp}</relative-time> | `{sha[:7]}` | Manual request |"
    )


def retargeted_comment(code_time, security_time, *, code_sha=HEAD, security_sha=HEAD):
    summary = comment(review(), review())
    summary["body"] += (
        f"\n{completed_row('Code Review', code_sha, code_time)}"
        f"\n{completed_row('Security Review', security_sha, security_time)}"
    )
    return summary


def status(context, result, created_at="2027-01-01T14:19:41Z"):
    state, description = result
    return {"context": context, "state": state, "description": description, "created_at": created_at}


class ReviewGateTest(unittest.TestCase):
    def test_workflow_avoids_the_repository_blocked_trigger(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/codex-reviews.yml"
        self.assertNotIn("pull_request_target", workflow.read_text())

    def test_explicit_review_results_are_independent(self):
        for alternate, expected in (
            (review(), SUCCESS),
            (review(status="running"), RUNNING),
            (review(sha=OTHER_HEAD, unresolved=True), STALE),
            (review(status="running", unresolved=True), FINDING),
            (review(status="failed"), ("failure", "Codex reported that the review failed")),
            (None, ("failure", "Review missing from the Codex summary")),
        ):
            with self.subTest(alternate=alternate):
                self.assertEqual(evaluate([comment(review(), alternate)], HEAD), {CODE: SUCCESS, SECURITY: expected})
                self.assertEqual(evaluate([comment(alternate, review())], HEAD), {CODE: expected, SECURITY: SUCCESS})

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
                self.assertEqual(evaluate([comment(incomplete, review())], HEAD)[CODE][0], "pending")
                self.assertEqual(evaluate([comment(review(), incomplete)], HEAD)[SECURITY][0], "pending")

    def test_null_security_fields_need_a_fresh_reaction_from_codex(self):
        unknown_security = {**review(unresolved=None), "has_any_findings": None}
        summary = comment(review(), unknown_security)
        attestation = reaction()
        self.assertEqual(evaluate([summary], HEAD), {CODE: SUCCESS, SECURITY: ATTESTATION})
        self.assertEqual(evaluate([summary], HEAD, [attestation]), {CODE: SUCCESS, SECURITY: ATTESTED})
        self.assertEqual(
            evaluate([summary], HEAD, [{**attestation, "created_at": summary["updated_at"]}])[SECURITY],
            ATTESTED,
        )
        for invalid in (
            {**attestation, "created_at": "2027-01-01T14:19:46Z"},
            {**attestation, "created_at": "unknown"},
            {**attestation, "content": "eyes"},
            {**attestation, "user": {"id": 123, "login": BOT_LOGIN}},
            {**attestation, "user": {"id": BOT_ID, "login": "different[bot]"}},
        ):
            with self.subTest(invalid=invalid):
                self.assertEqual(evaluate([summary], HEAD, [invalid]), {CODE: SUCCESS, SECURITY: ATTESTATION})
        for code, security in (
            (review(unresolved=None), unknown_security),
            (review(unresolved=True), unknown_security),
            (review(sha=OTHER_HEAD), unknown_security),
            (review(status="running"), unknown_security),
            (review(), {**unknown_security, "has_any_findings": True}),
            (review(), {**unknown_security, "commit_sha": OTHER_HEAD}),
            (review(), {**unknown_security, "status": "running"}),
            (review(), review(unresolved=None)),
            (review(), {**unknown_security, "has_unresolved_findings": True}),
        ):
            with self.subTest(code=code, security=security):
                results = evaluate([comment(code, security)], HEAD, [attestation])
                self.assertNotEqual(results[SECURITY][0], "success")

    def test_comment_author_must_be_the_codex_bot(self):
        for field, value in (("id", 123), ("login", "different[bot]"), ("type", "User")):
            with self.subTest(field=field):
                forged = comment(review(), review())
                forged["user"][field] = value
                results = evaluate([forged], HEAD)
                self.assertEqual([result[0] for result in results.values()], ["pending", "pending"])

    def test_malformed_or_ambiguous_summary_fails_both_checks(self):
        valid = comment(review(), review())
        duplicate_marker = {**valid, "body": valid["body"] * 2}
        invalid_json = {**valid, "body": "<!-- codex-review-state:v1 {broken} -->"}
        for summaries in ([valid, valid], [duplicate_marker], [invalid_json]):
            results = evaluate(summaries, HEAD, [reaction()])
            self.assertEqual([result[0] for result in results.values()], ["failure", "failure"])

    def test_retarget_requires_a_fresh_completion_for_each_review(self):
        retarget = github_timestamp(BASE_CHANGED["created_at"])
        old = "2027-01-01T14:19:42.999999Z"
        ambiguous = "2027-01-01T14:19:44.999999Z"
        fresh = "2027-01-01T14:19:46.123456Z"
        awaiting = ("pending", AWAITING_BASE_REVIEW)
        for summary, expected in (
            (comment(review(), review()), {CODE: awaiting, SECURITY: awaiting}),
            (retargeted_comment(old, old), {CODE: awaiting, SECURITY: awaiting}),
            (retargeted_comment(old, fresh), {CODE: awaiting, SECURITY: SUCCESS}),
            (retargeted_comment(fresh, ambiguous), {CODE: SUCCESS, SECURITY: awaiting}),
            (retargeted_comment(fresh, fresh, security_sha=OTHER_HEAD), {CODE: SUCCESS, SECURITY: awaiting}),
            (retargeted_comment("malformed", fresh), {CODE: awaiting, SECURITY: SUCCESS}),
            (retargeted_comment(fresh, fresh), {CODE: SUCCESS, SECURITY: SUCCESS}),
        ):
            with self.subTest(summary=summary):
                self.assertEqual(evaluate([summary], HEAD, base_changed_at=retarget), expected)

    def test_post_retarget_attestation_cannot_substitute_for_fresh_completion(self):
        fresh = "2027-01-01T14:19:46.123456Z"
        old = "2027-01-01T14:19:42.999999Z"
        security = {**review(unresolved=None), "has_any_findings": None}
        for code_time, security_time, expected in (
            (old, fresh, ("pending", "Waiting for a clean code review and Codex approval")),
            (fresh, old, ("pending", AWAITING_BASE_REVIEW)),
            (fresh, fresh, ATTESTED),
        ):
            summary = comment(review(), security)
            summary["body"] += (
                f"\n{completed_row('Code Review', HEAD, code_time)}"
                f"\n{completed_row('Security Review', HEAD, security_time)}"
            )
            result = evaluate(
                [summary], HEAD, [reaction()], base_changed_at=github_timestamp(BASE_CHANGED["created_at"])
            )
            self.assertEqual(result[SECURITY], expected)

    def run_gate(
        self, summary, *, scheduled=False, previous=(), latest=LIVE_PULL, reactions=(),
        timeline=(), newest_timeline=None,
    ):
        writes = []
        heads = iter((LIVE_PULL, latest))
        reaction_reads = []
        timelines = iter((timeline, timeline if newest_timeline is None else newest_timeline))

        def api(url, *args):
            if url == f"repos/{REPO}/pulls/42":
                return next(heads, latest)
            if url == COMMIT_STATUS_URL:
                return {"statuses": previous}
            if url == f"repos/{REPO}/issues/42/timeline?per_page=100":
                return [list(next(timelines, timeline))]
            if url == f"repos/{REPO}/issues/42/comments?per_page=100":
                if isinstance(summary, Exception):
                    raise summary
                return [[summary]]
            if url == f"repos/{REPO}/issues/42/reactions?per_page=100":
                reaction_reads.append(len(writes))
                return [list(reactions)]
            self.assertEqual(url, WRITE_STATUS_URL)
            self.assertEqual(args[:2], ("--method", "POST"))
            fields = dict(arg.split("=", 1) for arg in args[3::2])
            self.assertEqual(fields.pop("target_url"), "https://github.example/owner/repo/actions/runs/123")
            writes.append((fields["context"], (fields["state"], fields["description"])))
            return {**fields, "created_at": "2027-01-01T14:19:50Z"}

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
            with patch.dict(os.environ, env), patch("codex_review_gate.github_api", side_effect=api), patch(
                "codex_review_gate.time.sleep"
            ):
                if isinstance(summary, Exception):
                    with self.assertRaises(type(summary)):
                        main()
                else:
                    main()
        return writes, reaction_reads

    def test_dispatch_publishes_only_the_two_independent_statuses(self):
        for code, security, expected in (
            (review(), review(), [(CODE, SUCCESS), (SECURITY, SUCCESS)]),
            (review(), review(status="running"), [(SECURITY, RUNNING), (CODE, SUCCESS)]),
            (review(unresolved=True), review(), [(CODE, FINDING), (SECURITY, SUCCESS)]),
        ):
            with self.subTest(code=code, security=security):
                self.assertEqual(self.run_gate(comment(code, security)), (expected, []))

    def test_dispatch_and_schedule_do_not_publish_for_a_stale_head(self):
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                self.assertEqual(
                    self.run_gate(comment(review(), review()), scheduled=scheduled, latest=UPDATED_PULL),
                    ([], []),
                )

    def test_gate_rechecks_base_history_before_publishing_a_success(self):
        self.assertEqual(
            self.run_gate(comment(review(), review()), newest_timeline=[BASE_CHANGED]),
            ([(CODE, UNVERIFIED_BASE), (SECURITY, UNVERIFIED_BASE)], []),
        )

    def test_gate_recovers_terminal_statuses_after_retargeting(self):
        previous = [status(CODE, SUCCESS), status(SECURITY, SUCCESS)]
        fresh = "2027-01-01T14:19:46Z"
        stale = ("pending", AWAITING_BASE_REVIEW)
        for timeline, summary, expected in (
            ([BASE_CHANGED, OLD_BASE], comment(review(), review()), [(CODE, stale), (SECURITY, stale)]),
            ([BASE_CHANGED, OLD_BASE], retargeted_comment(fresh, fresh), [(CODE, SUCCESS), (SECURITY, SUCCESS)]),
            ([{**BASE_CHANGED, "created_at": "malformed"}], comment(review(), review()),
             [(CODE, UNVERIFIED_BASE), (SECURITY, UNVERIFIED_BASE)]),
        ):
            with self.subTest(timeline=timeline, summary=summary):
                self.assertEqual(
                    self.run_gate(summary, scheduled=True, previous=previous, timeline=timeline),
                    (expected, []),
                )

    def test_dispatch_invalidates_results_if_the_summary_cannot_be_fetched(self):
        previous = [status(CODE, SUCCESS), status(SECURITY, SUCCESS)]
        self.assertEqual(
            self.run_gate(subprocess.CalledProcessError(1, "gh"), previous=previous),
            ([(CODE, UNCHECKED), (SECURITY, UNCHECKED)], []),
        )
        self.assertEqual(
            self.run_gate(
                subprocess.CalledProcessError(1, "gh"), scheduled=True, previous=previous, timeline=[BASE_CHANGED]
            ),
            ([(CODE, UNCHECKED), (SECURITY, UNCHECKED)], []),
        )

    def test_dispatch_publishes_code_before_waiting_for_security_attestation(self):
        security = {**review(unresolved=None), "has_any_findings": None}
        writes, reads = self.run_gate(comment(review(), security), reactions=[reaction()])
        self.assertEqual(writes, [(SECURITY, ATTESTATION), (CODE, SUCCESS), (SECURITY, ATTESTED)])
        self.assertEqual(reads, [2])

    def test_dispatch_does_not_republish_an_unchanged_code_status(self):
        previous = [status(CODE, SUCCESS), status(SECURITY, RUNNING)]
        self.assertEqual(self.run_gate(comment(review(), review()), previous=previous), ([(SECURITY, SUCCESS)], []))

    def test_reconcile_downgrades_the_other_review_before_publishing_success(self):
        previous = [status(CODE, RUNNING), status(SECURITY, SUCCESS)]
        summary = comment(review(), review(unresolved=True))
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                self.assertEqual(
                    self.run_gate(summary, scheduled=scheduled, previous=previous),
                    ([(SECURITY, FINDING), (CODE, SUCCESS)], []),
                )
        previous = [status(CODE, SUCCESS), status(SECURITY, RUNNING)]
        summary = comment(review(status="running"), review())
        for scheduled in (False, True):
            with self.subTest(scheduled=scheduled):
                self.assertEqual(
                    self.run_gate(summary, scheduled=scheduled, previous=previous),
                    ([(CODE, RUNNING), (SECURITY, SUCCESS)], []),
                )

    def test_scheduled_refresh_publishes_late_security_reaction_only(self):
        summary = comment(review(), {**review(unresolved=None), "has_any_findings": None})
        previous = [status(CODE, SUCCESS), status(SECURITY, ATTESTATION)]
        self.assertEqual(
            self.run_gate(summary, scheduled=True, previous=previous, reactions=[reaction()]),
            ([(SECURITY, ATTESTED)], [0]),
        )
        settled = [status(CODE, SUCCESS), status(SECURITY, ATTESTED)]
        self.assertEqual(self.run_gate(summary, scheduled=True, previous=settled), ([], []))

    def test_scheduled_refresh_recovers_missing_or_pending_result(self):
        for previous, code, security, expected in (
            ([], review(), review(), [(CODE, SUCCESS), (SECURITY, SUCCESS)]),
            ([status("Codex reviews", SUCCESS)], review(), review(), [(CODE, SUCCESS), (SECURITY, SUCCESS)]),
            ([status(CODE, SUCCESS)], review(), review(sha=OTHER_HEAD), [(SECURITY, STALE)]),
            ([status(CODE, SUCCESS), status(SECURITY, RUNNING)], review(), review(), [(SECURITY, SUCCESS)]),
            ([status(CODE, SUCCESS), status(SECURITY, RUNNING)], review(), review(unresolved=True), [(SECURITY, FINDING)]),
            ([status(CODE, SUCCESS), status(SECURITY, RUNNING)], review(), review(status="running"), []),
            ([status(SECURITY, SUCCESS)], review(), review(), [(CODE, SUCCESS)]),
            ([status(SECURITY, FINDING), status(CODE, RUNNING)], review(), review(unresolved=True), [(CODE, SUCCESS)]),
        ):
            with self.subTest(previous=previous, code=code, security=security):
                self.assertEqual(
                    self.run_gate(comment(code, security), scheduled=True, previous=previous),
                    (expected, []),
                )

    def test_schedule_discovers_prs_with_either_status_missing_or_pending(self):
        pulls = [{**LIVE_PULL, "number": number, "head": {"sha": letter * 40}}
                 for number, letter in enumerate("abcdef", 42)]
        responses = [
            [pulls],
            {"statuses": [status(CODE, SUCCESS), status(SECURITY, ATTESTATION)]},
            {"statuses": [status(SECURITY, SUCCESS), status(CODE, RUNNING)]},
            {"statuses": [status(CODE, SUCCESS)]},
            {"statuses": []},
            {"statuses": [status(CODE, SUCCESS), status(SECURITY, FINDING)]},
            [[]],
            {"statuses": [status(CODE, SUCCESS), status(SECURITY, SUCCESS)]},
            [[BASE_CHANGED, OLD_BASE]],
        ]
        with patch("codex_review_gate.github_api", side_effect=responses):
            self.assertEqual(discover(REPO), [42, 43, 44, 45, 47])

    def test_gate_only_targets_open_pull_requests_to_main(self):
        self.assertEqual(pull_head(LIVE_PULL), HEAD)
        self.assertIsNone(pull_head({**LIVE_PULL, "state": "closed"}))
        self.assertIsNone(pull_head({**LIVE_PULL, "base": {"ref": "other"}}))


if __name__ == "__main__":
    unittest.main()
