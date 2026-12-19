"""Prove that a note cannot reach POST /2/notes unless the owner unlocked it."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest

from mcnw.config import SUBMIT_ACK, Secrets, Settings, SubmissionMode, load_settings
from mcnw.models import Decision, DraftNote, PostOutcome
from mcnw.ops.guards import KillSwitch, submission_permission
from mcnw.ops.store import Store
from mcnw.submit import Submitter

SRC = Path(__file__).resolve().parents[1] / "src" / "mcnw"
CREDS = Secrets.model_validate(
    {"x_api_key": "a", "x_api_key_secret": "b", "x_access_token": "c", "x_access_token_secret": "d"}
)


class FakeX:
    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []

    def create_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.posted.append(payload)
        return {"data": {"note_id": "999"}}

    def quota(self) -> dict[str, Any]:
        return {"can_write_notes": True, "remaining_quota": 5}


def outcome(score: float | None = 0.8) -> PostOutcome:
    return PostOutcome(
        post_id="123",
        decision=Decision.write,
        note=DraftNote(
            post_id="123",
            text="This photo was taken in 2019 https://a.example/x",
            urls=["https://a.example/x"],
            misleading_tags=["outdated_information"],
            claim_opinion_score=score,
        ),
    )


def owner_config(tmp_path: Path, mode: str, perms: int = 0o600) -> Settings:
    p = tmp_path / "owner.toml"
    p.write_text(f'[submission]\nmode = "{mode}"\n[writer]\nkill_switch_file = "{tmp_path / "KILL"}"\n')
    p.chmod(perms)
    return load_settings(p)


def submitter(
    settings: Settings, env: dict[str, str], tmp_path: Path, x: FakeX | None = None, secrets: Secrets = CREDS
) -> tuple[Submitter, FakeX]:
    x = x or FakeX()
    kill = KillSwitch(settings.writer.kill_switch_file, env)
    return Submitter(settings, secrets, kill, Store(":memory:"), x, env), x


def test_default_is_dry_run_and_never_posts(tmp_path: Path) -> None:
    s, x = submitter(Settings(), {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path)
    out = s.handle(outcome())
    assert not out.submitted and x.posted == [] and out.submission_mode == "dry_run"


@pytest.mark.parametrize("mode", ["test", "live"])
def test_mode_without_ack_never_posts(tmp_path: Path, mode: str) -> None:
    s, x = submitter(owner_config(tmp_path, mode), {}, tmp_path)
    assert not s.handle(outcome()).submitted and x.posted == []


def test_wrong_ack_never_posts(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.test]}, tmp_path)
    assert not s.handle(outcome()).submitted and x.posted == []


def test_mode_set_without_config_file_never_posts(tmp_path: Path) -> None:
    settings = Settings()
    settings.submission.mode = SubmissionMode.live  # e.g. set in code or by a test, not by the owner's file
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path)
    assert not s.handle(outcome()).submitted and x.posted == []


def test_group_writable_owner_config_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        owner_config(tmp_path, "live", perms=0o664)


def test_kill_switch_blocks(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    env = {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}
    KillSwitch(settings.writer.kill_switch_file).engage()
    s, x = submitter(settings, env, tmp_path)
    assert not s.handle(outcome()).submitted and x.posted == []
    s, x = submitter(settings, {**env, "MCNW_KILL": "1"}, tmp_path)
    KillSwitch(settings.writer.kill_switch_file).release()
    assert not s.handle(outcome()).submitted and x.posted == []


def test_missing_credentials_block(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path, secrets=Secrets())
    assert not s.handle(outcome()).submitted and x.posted == []


def test_missing_claim_opinion_score_blocks(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    s, _x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path)
    out = s.handle(outcome(score=None))
    assert not out.submitted and "submit_blocked:no_claim_opinion_score" in out.reasons


def test_owner_unlocked_live_posts_once_with_test_mode_false(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path)
    out = s.handle(outcome())
    assert out.submitted and out.note_id == "999"
    assert len(x.posted) == 1
    payload = x.posted[0]
    assert payload["test_mode"] is False and payload["post_id"] == "123"
    assert payload["info"]["classification"] == "misinformed_or_potentially_misleading"
    assert "is_media_note" not in payload["info"]
    # Second attempt on the same post is refused by the store.
    again = s.handle(outcome())
    assert not again.submitted and len(x.posted) == 1


def test_owner_unlocked_test_mode_posts_with_test_mode_true(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "test")
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.test]}, tmp_path)
    assert s.handle(outcome()).submitted and x.posted[0]["test_mode"] is True


def test_abstain_is_never_submitted(tmp_path: Path) -> None:
    settings = owner_config(tmp_path, "live")
    s, x = submitter(settings, {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}, tmp_path)
    o = outcome()
    o.decision = Decision.abstain
    assert not s.handle(o).submitted and x.posted == []


def test_permission_reason_strings() -> None:
    perm = submission_permission(Settings(), CREDS, KillSwitch("/nonexistent/KILL", {}), {})
    assert not perm.allowed and "dry_run" in perm.reason


def test_only_submit_module_can_create_notes() -> None:
    """Static check: the POST to /2/notes is reachable only from mcnw/submit.py."""
    callers = []
    for path in SRC.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if re.search(r"\.create_note\(", text) and path.name != "submit.py":
            callers.append(str(path))
        if re.search(r'"POST",\s*"/2/notes"', text) and path.name != "client.py":
            callers.append(str(path))
    assert callers == []
    assert os.path.exists(SRC / "submit.py")


class FlakyX(FakeX):
    def create_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.posted.append(payload)
        raise TimeoutError("read timed out")


def test_failed_post_is_never_retried_and_post_stays_reserved(tmp_path: Path) -> None:
    """Review #11/#18: an unclear failure must not lead to a second note."""
    settings = owner_config(tmp_path, "live")
    store = Store(tmp_path / "s.sqlite3")
    env = {"MCNW_SUBMIT_ACK": SUBMIT_ACK[SubmissionMode.live]}
    x = FlakyX()
    s = Submitter(settings, CREDS, KillSwitch(settings.writer.kill_switch_file, env), store, x, env)
    out = s.handle(outcome())
    assert not out.submitted and any(r.startswith("submit_failed_unknown_state") for r in out.reasons)
    assert len(x.posted) == 1
    # A second process (or the next run) sharing the store cannot submit again.
    x2 = FakeX()
    s2 = Submitter(
        settings, CREDS, KillSwitch(settings.writer.kill_switch_file, env), Store(tmp_path / "s.sqlite3"), x2, env
    )
    assert not s2.handle(outcome()).submitted and x2.posted == []


def test_x_client_never_resends_note_creation() -> None:
    from mcnw.xapi.client import XApiError, XClient

    class Sess:
        calls = 0

        def request(self, method: str, url: str, **kw: Any) -> Any:
            Sess.calls += 1
            raise TimeoutError("timeout")

    c = XClient(Sess(), sleep=lambda s: None, max_retries=3)
    with pytest.raises(XApiError):
        c.create_note({"post_id": "1"})
    assert Sess.calls == 1


def test_relative_paths_resolve_against_the_config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review #14: `mcnw kill` from another directory must hit the service's kill file."""
    cfg_dir = tmp_path / "etc"
    cfg_dir.mkdir()
    p = cfg_dir / "c.toml"
    p.write_text('[writer]\nstate_dir = "var"\nkill_switch_file = "var/KILL"\n')
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    s = load_settings(p)
    assert s.writer.kill_switch_file == str((cfg_dir / "var" / "KILL").resolve())
    assert s.writer.state_dir == str((cfg_dir / "var").resolve())
