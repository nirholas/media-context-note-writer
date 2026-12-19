"""Submission. Dry-run unless the owner has unlocked it (see ``mcnw.ops.guards``)."""

from __future__ import annotations

import logging
from typing import Any

from mcnw.config import Secrets, Settings, SubmissionMode
from mcnw.models import Decision, PostOutcome
from mcnw.ops.guards import KillSwitch, submission_permission
from mcnw.ops.logs import log
from mcnw.ops.metrics import METRICS
from mcnw.ops.store import Store

logger = logging.getLogger("mcnw.submit")


def build_payload(outcome: PostOutcome, test_mode: bool) -> dict[str, Any]:
    assert outcome.note is not None
    return {
        "test_mode": test_mode,
        "post_id": outcome.post_id,
        "info": {
            "text": outcome.note.text,
            "classification": "misinformed_or_potentially_misleading",
            "misleading_tags": outcome.note.misleading_tags,
            "trustworthy_sources": True,
            # Post notes only. Media notes are reserved for writers with 100+ impact.
        },
    }


class Submitter:
    def __init__(
        self,
        settings: Settings,
        secrets: Secrets,
        kill: KillSwitch,
        store: Store,
        x_client: Any | None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.settings = settings
        self.secrets = secrets
        self.kill = kill
        self.store = store
        self.x = x_client
        self.env = env

    def handle(self, outcome: PostOutcome) -> PostOutcome:
        if outcome.decision is not Decision.write or outcome.note is None:
            return outcome
        perm = submission_permission(self.settings, self.secrets, self.kill, self.env)
        outcome.submission_mode = perm.mode.value if perm.allowed else "dry_run"
        if not perm.allowed:
            log(
                logger,
                logging.INFO,
                "draft only (not submitted)",
                post_id=outcome.post_id,
                reason=perm.reason,
                note=outcome.note.text,
            )
            METRICS.inc("drafts_total", mode="dry_run")
            return outcome
        if self.x is None:
            outcome.reasons.append("submit_blocked:no_x_client")
            return outcome
        if self.store.already_submitted(outcome.post_id):
            outcome.reasons.append("submit_blocked:already_submitted")
            return outcome
        if outcome.note.claim_opinion_score is None:
            outcome.reasons.append("submit_blocked:no_claim_opinion_score")
            return outcome
        quota = self.x.quota() if perm.mode is SubmissionMode.live else {"can_write_notes": True, "remaining_quota": 1}
        if not quota.get("can_write_notes") or int(quota.get("remaining_quota") or 0) <= 0:
            outcome.reasons.append("submit_blocked:quota")
            return outcome
        # Last look at the kill switch immediately before the only POST in the codebase.
        if self.kill.engaged():
            outcome.reasons.append("submit_blocked:kill_switch")
            return outcome
        if not self.store.claim_submission(outcome.post_id, perm.mode.value, outcome.note.text):
            outcome.reasons.append("submit_blocked:already_submitted")
            return outcome
        payload = build_payload(outcome, test_mode=perm.mode is SubmissionMode.test)
        try:
            resp = self.x.create_note(payload)
        except Exception as exc:  # noqa: BLE001 - outcome unknown: never retried automatically
            outcome.reasons.append(f"submit_failed_unknown_state:{type(exc).__name__}")
            METRICS.inc("submissions_failed_total", mode=perm.mode.value)
            log(
                logger,
                logging.ERROR,
                "note submission failed; post stays reserved, check notes_written before any manual retry",
                post_id=outcome.post_id,
                error=str(exc)[:200],
            )
            return outcome
        note_id = str((resp.get("data") or {}).get("note_id") or (resp.get("data") or {}).get("id") or "")
        self.store.record_submission(outcome.post_id, perm.mode.value, note_id or None, outcome.note.text)
        outcome.submitted = True
        outcome.note_id = note_id or None
        METRICS.inc("submissions_total", mode=perm.mode.value)
        log(logger, logging.INFO, "note submitted", post_id=outcome.post_id, mode=perm.mode.value, note_id=note_id)
        return outcome
