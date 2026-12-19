"""Configuration.

Non-secret settings live in a TOML file (see ``config.example.toml``). Secrets come only
from the environment or from a mode-600 env file, never from the TOML file and never
from the repository.
"""

from __future__ import annotations

import os
import stat
import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class SubmissionMode(StrEnum):
    dry_run = "dry_run"  # never calls POST /2/notes (default)
    test = "test"  # POST with test_mode=true: scored by the evaluator, never shown
    live = "live"  # POST with test_mode=false: shown to raters


# Exact strings the owner must also put in the environment to unlock each mode.
SUBMIT_ACK = {
    SubmissionMode.test: "submit-test-notes",
    SubmissionMode.live: "submit-live-notes-shown-to-raters",
}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WriterConfig(_Section):
    state_dir: str = "var"
    languages: list[str] = Field(default_factory=lambda: ["en"])
    max_posts_per_run: int = Field(default=10, ge=1, le=100)
    poll_interval_s: int = Field(default=900, ge=60)
    feed_size: str = "small"
    kill_switch_file: str = "var/KILL"


class SubmissionConfig(_Section):
    mode: SubmissionMode = SubmissionMode.dry_run
    min_claim_opinion_score: float = Field(default=0.5, ge=0.0, le=1.0)


class BudgetConfig(_Section):
    daily_usd_cap: float = Field(default=5.0, ge=0.0)
    max_usd_per_post: float = Field(default=0.75, gt=0.0)


class GrokConfig(_Section):
    base_url: str = "https://api.x.ai/v1"
    model: str = "grok-4.3"
    verifier_model: str = "grok-4.20-0309-reasoning"  # a different model checks the drafter
    timeout_s: float = Field(default=300.0, gt=0)
    max_retries: int = Field(default=3, ge=0, le=6)
    # Prices per 1M tokens and per 1k tool calls (docs.grok.com, 2026-12-18).
    input_per_m: float = 1.25
    cached_input_per_m: float = 0.20
    output_per_m: float = 2.50
    web_search_per_k: float = 5.0
    x_search_per_k_posts: float = 5.0
    x_search_per_k_profiles: float = 10.0
    # Sent as the Responses API's max_turns when tools are on (bounds the agentic loop);
    # the budget estimate assumes up to 3 parallel tool calls per turn.
    max_turns: int = Field(default=4, ge=1, le=16)
    max_search_tool_calls: int = Field(default=12, ge=1, le=50)
    max_x_posts_fetched: int = Field(default=30, ge=0, le=500)  # for the estimate only


class MediaConfig(_Section):
    max_image_bytes: int = 15 * 1024 * 1024
    max_video_bytes: int = 60 * 1024 * 1024
    max_video_seconds: int = 600
    max_pixels: int = 40_000_000
    max_dimension: int = 12_000
    keyframes: int = Field(default=8, ge=1, le=32)
    max_media_per_post: int = Field(default=4, ge=1, le=4)
    ffmpeg_timeout_s: int = 60
    ocr: bool = True
    ocr_timeout_s: int = 20


class GateConfig(_Section):
    phash_exact: int = Field(default=4, ge=0, le=64)
    phash_near: int = Field(default=10, ge=0, le=64)
    dhash_near: int = Field(default=14, ge=0, le=64)
    min_gap_days: int = Field(default=180, ge=1)
    min_independent_sources: int = Field(default=2, ge=1)
    min_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    max_sources_checked: int = Field(default=8, ge=1, le=30)
    allow_contradictions: list[str] = Field(default_factory=lambda: ["time", "place", "fiction", "ai_generated"])


class ReverseImageConfig(_Section):
    provider: str = "none"  # "none" | "tineye"
    max_results: int = 20


class Settings(_Section):
    writer: WriterConfig = Field(default_factory=WriterConfig)
    submission: SubmissionConfig = Field(default_factory=SubmissionConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    grok: GrokConfig = Field(default_factory=GrokConfig)
    media: MediaConfig = Field(default_factory=MediaConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    reverse_image: ReverseImageConfig = Field(default_factory=ReverseImageConfig)
    config_path: str | None = None


class Secrets(BaseModel):
    """Secrets from the environment. Values are never logged (SecretStr)."""

    xai_api_key: SecretStr | None = None
    x_api_key: SecretStr | None = None
    x_api_key_secret: SecretStr | None = None
    x_access_token: SecretStr | None = None
    x_access_token_secret: SecretStr | None = None
    tineye_api_key: SecretStr | None = None
    x_bearer_token: SecretStr | None = None  # optional read token: lets X posts count as sources

    @property
    def has_x(self) -> bool:
        return all((self.x_api_key, self.x_api_key_secret, self.x_access_token, self.x_access_token_secret))


def load_env_file(path: Path) -> dict[str, str]:
    """Read KEY=VALUE lines from a file that must be private to the current user."""
    st = path.stat()
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise PermissionError(f"{path} must be mode 600 (it holds secrets)")
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def load_secrets(env: dict[str, str] | None = None) -> Secrets:
    env = dict(os.environ if env is None else env)
    env_file = env.get("MCNW_ENV_FILE")
    if env_file:
        for k, v in load_env_file(Path(env_file)).items():
            env.setdefault(k, v)

    def get(name: str) -> SecretStr | None:
        value = env.get(name, "").strip()
        return SecretStr(value) if value else None

    return Secrets(
        xai_api_key=get("XAI_API_KEY"),
        x_api_key=get("X_API_KEY"),
        x_api_key_secret=get("X_API_KEY_SECRET"),
        x_access_token=get("X_ACCESS_TOKEN"),
        x_access_token_secret=get("X_ACCESS_TOKEN_SECRET"),
        tineye_api_key=get("TINEYE_API_KEY"),
        x_bearer_token=get("X_BEARER_TOKEN"),
    )


def _check_owner_only(path: Path) -> None:
    st = path.stat()
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise PermissionError(f"{path} is not owned by the user running the writer")
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise PermissionError(f"{path} is writable by group or others")


def load_settings(path: str | Path | None) -> Settings:
    if path is None:
        return Settings()
    p = Path(path)
    data: dict[str, Any] = tomllib.loads(p.read_text(encoding="utf-8"))
    settings = Settings.model_validate({**data, "config_path": str(p.resolve())})
    # Relative paths are relative to the config file, never to the shell's cwd: a
    # `mcnw kill` run from another directory must hit the same kill file as the service.
    base = p.resolve().parent
    for attr in ("state_dir", "kill_switch_file"):
        value = Path(getattr(settings.writer, attr)).expanduser()
        setattr(settings.writer, attr, str(value if value.is_absolute() else (base / value).resolve()))
    if settings.submission.mode is not SubmissionMode.dry_run:
        # A config that can submit must be the owner's own, unwritable by anyone else.
        _check_owner_only(p)
    return settings
