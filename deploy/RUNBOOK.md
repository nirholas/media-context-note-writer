# Deploy runbook

The writer is one long-running process: `mcnw run --loop`. It polls the eligible-posts
feed every `poll_interval_s`, processes media posts, writes drafts to SQLite, and, only
when the owner has unlocked it, submits notes. Health is on `/healthz`, metrics on
`/metrics`.

## 1. Host

Any Linux host with Python 3.12, ffmpeg and Tesseract, or Docker. 2 vCPU and 3 GB RAM
are enough for the default 10 posts per run. Outbound HTTPS only; the health port should
stay on localhost or a private network.

## 2. Secrets

```bash
install -d -m 700 ~/.config/media-context-note-writer
install -m 600 deploy/keys.env.example ~/.config/media-context-note-writer/keys.env
$EDITOR ~/.config/media-context-note-writer/keys.env      # fill in the keys
install -m 600 config.example.toml ~/.config/media-context-note-writer/config.toml
export MCNW_ENV_FILE=~/.config/media-context-note-writer/keys.env
mcnw --config ~/.config/media-context-note-writer/config.toml doctor
```

Then set absolute state paths in the config (relative paths resolve against the config
file's directory, which is read-only under the systemd unit):

```bash
sed -i 's|^state_dir = .*|state_dir = "/opt/mcnw/var"|; s|^kill_switch_file = .*|kill_switch_file = "/opt/mcnw/var/KILL"|' \
  ~/.config/media-context-note-writer/config.toml          # systemd
# Docker instead: /home/writer/var and /home/writer/var/KILL
```

`doctor` prints which keys are present (never their values), the submission mode, and
whether ffmpeg and Tesseract are found. The keys file is refused if it is readable by
group or others.

## 3. Run (systemd)

```bash
sudo useradd --system --create-home mcnw
sudo mkdir -p /opt/mcnw && sudo chown mcnw /opt/mcnw
sudo -u mcnw git clone https://github.com/nirholas/media-context-note-writer /opt/mcnw
cd /opt/mcnw && sudo -u mcnw uv venv .venv --python 3.12 && sudo -u mcnw uv pip install .
sudo cp deploy/mcnw.service /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl enable --now mcnw
curl -s localhost:8080/healthz | jq .
```

## 3b. Run (Docker)

```bash
docker build -t media-context-note-writer .
docker run -d --name mcnw --restart unless-stopped \
  -v ~/.config/media-context-note-writer/config.toml:/config/config.toml:ro \
  -v ~/.config/media-context-note-writer/keys.env:/config/keys.env:ro \
  -e MCNW_ENV_FILE=/config/keys.env \
  -v mcnw-state:/home/writer/var -p 127.0.0.1:8080:8080 media-context-note-writer
```

The keys file is mounted read-only and must be mode 600 and owned by uid 10001 inside the
container (`chown 10001` on the host copy, or use Docker secrets).

## 4. Kill switch

Any one of these stops the writer before its next post and before any submission:

```bash
mcnw --config ~/.config/media-context-note-writer/config.toml kill --reason "pausing"
touch /opt/mcnw/var/KILL                     # same thing by hand (the path `mcnw kill` prints)
MCNW_KILL=1                                   # in the service environment
docker exec mcnw mcnw --config /config/config.toml kill
```

`mcnw kill` prints the resolved kill-file path; check it is the one in the service's
config (`mcnw doctor` shows `kill_switch_file`). `/healthz` returns 503 with `"status": "killed"` while it is engaged. Release with
`mcnw unkill` (or delete the file). The submitter re-checks the switch immediately
before the only `POST /2/notes` call in the codebase.

## 5. Reviewing dry-run drafts

```bash
mcnw --config ... drafts --days 7 | jq .
```

Each line has the post link, the drafted note, the contradiction type and confidence.
Abstain reasons are in the structured logs (`journalctl -u mcnw -o cat | jq 'select(.msg=="post done")'`).

## 6. Moving to test mode, then live (owner only)

1. Edit the config: `mode = "test"`. Keep it mode 600.
2. Add `MCNW_SUBMIT_ACK=submit-test-notes` to the service environment.
3. Restart. `mcnw doctor` must say `submission_allowed: true`.
4. Admission is decided on the latest 50 test notes (see README). Check scores with
   `GET /2/notes/search/notes_written?test_mode=true`.
5. Only after admission and a reviewed week of drafts: `mode = "live"` and
   `MCNW_SUBMIT_ACK=submit-live-notes-shown-to-raters`.

## 7. Costs

`budget.daily_usd_cap` (default $5) is enforced before every model call from the
spend ledger in SQLite; `/healthz` shows today's spend and what is left. When the cap is
reached the loop idles until the next UTC day.

## 8. Upgrades and rollback

`git pull && uv pip install .` then `systemctl restart mcnw`. State is forward-compatible
SQLite (`CREATE TABLE IF NOT EXISTS`). Roll back with `git checkout <previous tag>`.
