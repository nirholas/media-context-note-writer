"""Kill switch, daily cost cap, and the submission guard.

The submission guard is the only path to ``POST /2/notes``. It allows a POST only when
**all** of these hold:

1. ``submission.mode`` in the owner's config file is ``test`` or ``live`` (default is
   ``dry_run``), and that file is owned by the running user and not writable by others
   (checked when the config is loaded);
2. the environment variable ``MCNW_SUBMIT_ACK`` equals the exact phrase for that mode
   (``SUBMIT_ACK`` in ``mcnw.config``);
3. the kill switch is off (no kill file, ``MCNW_KILL`` unset);
4. X credentials are present.

Anything else returns a refusal reason and the note stays a draft.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from mcnw.config import SUBMIT_ACK, Secrets, Settings, SubmissionMode
from mcnw.ops.store import Store


class KillSwitch:
    def __init__(self, path: str | Path, env: dict[str, str] | None = None) -> None:
        self.path = Path(path)
        self._env = env

    def _environ(self) -> dict[str, str]:
        return dict(os.environ) if self._env is None else self._env

    def engaged(self) -> bool:
        flag = self._environ().get("MCNW_KILL", "").strip().lower()
        return flag in {"1", "true", "yes", "on"} or self.path.exists()

    def engage(self, reason: str = "manual") -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(reason + "\n", encoding="utf-8")

    def release(self) -> None:
        self.path.unlink(missing_ok=True)


class BudgetExceeded(Exception):
    pass


class Budget:
    """Daily USD cap on model and search spend, checked before every paid call."""

    def __init__(self, store: Store, daily_cap: float, per_post_cap: float) -> None:
        self.store = store
        self.daily_cap = daily_cap
        self.per_post_cap = per_post_cap

    def remaining_today(self) -> float:
        return max(0.0, self.daily_cap - self.store.spent_on())

    def can_start_post(self) -> bool:
        return self.remaining_today() >= self.per_post_cap

    def check(self, estimated_usd: float, post_spent: float = 0.0) -> None:
        if estimated_usd > self.remaining_today():
            raise BudgetExceeded(
                f"estimated ${estimated_usd:.4f} exceeds today's remaining ${self.remaining_today():.4f}"
            )
        if post_spent + estimated_usd > self.per_post_cap:
            raise BudgetExceeded(
                f"post would cost ${post_spent + estimated_usd:.4f} > per-post cap ${self.per_post_cap:.2f}"
            )

    def charge(self, kind: str, usd: float, post_id: str | None, detail: str = "") -> None:
        self.store.add_spend(kind, usd, post_id, detail)


@dataclass(frozen=True)
class SubmitPermission:
    allowed: bool
    mode: SubmissionMode
    reason: str


def submission_permission(
    settings: Settings,
    secrets: Secrets,
    kill: KillSwitch,
    env: dict[str, str] | None = None,
) -> SubmitPermission:
    environ = dict(os.environ) if env is None else env
    mode = settings.submission.mode
    if mode is SubmissionMode.dry_run:
        return SubmitPermission(False, mode, "dry_run (default): drafts are logged, never posted")
    if settings.config_path is None:
        return SubmitPermission(False, mode, "submission needs an owner config file")
    ack = environ.get("MCNW_SUBMIT_ACK", "")
    if ack != SUBMIT_ACK[mode]:
        return SubmitPermission(False, mode, f"MCNW_SUBMIT_ACK must equal '{SUBMIT_ACK[mode]}' for mode {mode.value}")
    if kill.engaged():
        return SubmitPermission(False, mode, "kill switch engaged")
    if not secrets.has_x:
        return SubmitPermission(False, mode, "X API credentials missing")
    return SubmitPermission(True, mode, "owner enabled")
