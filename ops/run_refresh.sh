#!/bin/bash
# Refresh wrapper run by launchd (ops/launchd/com.autocall.refresh.plist), Mondays, Tuesdays and Wednesdays at
# 07:30 local time; installation and the meaning of every step: ops/README.md, section 3.
#
#   1. waits for the network (a job missed while the Mac slept starts at wake-up, often before Wi-Fi is back),
#      at most 15 minutes, then runs anyway (the refresh then fails and says why);
#   2. scripts/refresh.py --skip-if-ok-within-days 5 --lock-wait-minutes 15: the Tuesday and Wednesday slots are retries
#      that do nothing (no file written) when the last refresh finished ok less than 5 days ago; a run lock held by a short
#      writer (the daily Eurex fetch of ops/run_health_check.sh, which launchd starts at the same wake-up when both jobs
#      were missed while the Mac slept) is waited for, up to 15 minutes, instead of refusing the slot;
#      /usr/bin/caffeinate -i -w <pid> keeps the Mac from idle sleep while it runs (it does not stop a sleep caused by
#      closing the lid); --timeout-minutes 60 (as the GitHub workflow) bounds each subprocess without a budget of its own
#      (calibration, the earlier analyses, the pytest gate: 1,409 s measured at a 1-minute load of 118-170, 462 s at a load of
#      4 to 7), the analyses of ANALYSIS_TIMEOUT_S in scripts/refresh.py get theirs (run_model_risk.py: 90 minutes, 1,763 s
#      in the refresh of 2026-10-27, about twelve minutes of it at a load above 10 after a sleep, 2,130 s worst), and
#      --deadline-minutes 240 bounds the whole run (3,384 s measured for a full run without fetch or calibration on 2026-10-27;
#      time asleep is not counted; ops/README.md, section 11);
#   3. scripts/backup_raw.py backup, whatever the outcome of the refresh: the Eurex archives, the frozen and rolling raw
#      files (a failed refresh may have fetched Eurex dates and STOXX 3-month files that exist nowhere else), the
#      working-tree state the launchd route never commits (data/processed, results/history, results/timeseries.csv) and a
#      git bundle of the commits; a backup failure notifies and never changes the exit code (ops/README.md, section 9);
#      exit 75 (another writer holds the run lock) is a quiet skip, the next slot backs up;
#   4. scripts/health_check.py --no-network --warnings-exit-code 2;
#   5. a local macOS notification when one of them exits non-zero, and only then;
#   6. an optional dead-man ping (ops/README.md, section 10): a GET on <ping URL>/<exit code> when a URL is configured,
#      nothing otherwise, never any content, never a change of the exit code.
# Arguments are passed on to scripts/refresh.py after the defaults (a later option wins): from a terminal,
# `ops/run_refresh.sh --skip-if-ok-within-days 0` runs a full refresh even after a recent ok run.
# Exit code: the refresh's when it failed, else the health check's (launchd keeps it: `launchctl print`).
# Every command runs frozen (UV_FROZEN=1, `uv run --frozen`): a newer uv never re-locks uv.lock here.
# launchd stops a job (bootout, logout, shutdown) with SIGTERM to this script: bash would die at once and leave the
# refresh orphaned, without its clean-up. The refresh therefore runs in the background and a TERM, INT or HUP is
# forwarded to it (uv passes it on to Python), so that scripts/refresh.py restores the pointer, deletes its staging
# folder and records the interrupt; the wrapper then notifies, backs up what the interrupted run had already fetched
# (best effort: launchd allows about 20 seconds after the SIGTERM, and the backup writes only through renames) and exits
# with the refresh's code (143), without the health check.
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)" || exit 1
cd "$REPO" || exit 1
UV="${UV:-$HOME/.local/bin/uv}"
export UV_FROZEN=1 MPLBACKEND=Agg
NETWORK_WAIT_SECONDS="${NETWORK_WAIT_SECONDS:-900}"
NETWORK_PROBE_URL="${NETWORK_PROBE_URL:-https://www.eurex.com}"
NOTIFY_CMD="${NOTIFY_CMD:-/usr/bin/osascript}"  # tests replace it with a stub
CAFFEINATE_CMD="${CAFFEINATE_CMD:-/usr/bin/caffeinate}"  # tests replace it with a stub
CURL_CMD="${CURL_CMD:-/usr/bin/curl}"  # the optional ping only (the network probe above uses /usr/bin/curl); tests replace it with a stub
SECURITY_CMD="${SECURITY_CMD:-/usr/bin/security}"  # Keychain lookup of the ping URL; tests replace it with a stub
PING_URL_FILE="${PING_URL_FILE:-$HOME/.config/autocall/ping_url}"  # mode 600; read only when the Keychain has no URL

notify() {
  # local notification only; failures to notify never change the exit code
  "$NOTIFY_CMD" -e "display notification \"$1\" with title \"autocall refresh\"" >/dev/null 2>&1 || true
}

ping_url() {
  # The dead-man ping URL, or nothing: $AUTOCALL_PING_URL, else the Keychain item "autocall-ping", else the first line of
  # $PING_URL_FILE (ignored, with a warning, unless only its owner can read it). The URL is never printed or logged,
  # and never stored in the repository.
  local url="${AUTOCALL_PING_URL:-}"
  if [ -z "$url" ]; then
    url="$("$SECURITY_CMD" find-generic-password -s autocall-ping -w 2>/dev/null)" || url=""
  fi
  if [ -z "$url" ] && [ -f "$PING_URL_FILE" ]; then
    if [ "$(ls -ld "$PING_URL_FILE" | cut -c5-10)" = "------" ]; then
      url="$(head -n 1 "$PING_URL_FILE" 2>/dev/null | tr -d '[:space:]')"
    else
      echo "ping: $PING_URL_FILE can be read by others (chmod 600 it): ignored" >&2
    fi
  fi
  printf '%s' "${url%/}"
}

ping() {
  # GET <ping URL>/<exit code> ($1): /0 for success, /N for a failure (the convention of the dead-man services). No content
  # is sent. A failed ping is reported on one line and changes nothing.
  local url
  url="$(ping_url)"
  [ -n "$url" ] || return 0
  "$CURL_CMD" -fsS -m 10 --retry 3 "$url/$1" >/dev/null 2>&1 || echo "ping: not delivered (curl failed); the exit code is unchanged"
  return 0
}

finish() {
  ping "$1"
  exit "$1"
}

backup_step() {
  # off-machine copy of the Eurex archives, the frozen and rolling raw files, the working-tree state git may not hold yet
  # and a git bundle (scripts/backup_raw.py, ops/README.md section 9); a failure notifies and sets $backup_rc, never the exit code of the
  # wrapper; 75 (run lock held by another writer) is a quiet skip
  "$UV" run --frozen python scripts/backup_raw.py backup
  backup_rc=$?
  if [ "$backup_rc" -eq 75 ]; then
    echo "== backup skipped: another writer holds the run lock (exit 75); the next slot backs up"
  elif [ "$backup_rc" -ne 0 ]; then
    echo "== backup exit $backup_rc (the refresh's exit code is unchanged)"
    notify "Backup failed (exit $backup_rc; is AUTOCALL_BACKUP_DIR set and mounted?): uv run python scripts/backup_raw.py backup, ops/README.md section 9"
  fi
}

echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) run_refresh.sh in $REPO"
waited=0
until /usr/bin/curl -s -o /dev/null -I --max-time 10 "$NETWORK_PROBE_URL"; do
  if [ "$waited" -ge "$NETWORK_WAIT_SECONDS" ]; then
    echo "no network after ${waited}s: running anyway (the fetch step will fail and say why)"
    waited=-1
    break
  fi
  sleep 30
  waited=$((waited + 30))
done
[ "$waited" -gt 0 ] && echo "network up after ${waited}s"

child=""
stopping=0
forward() {
  stopping=1
  [ -n "$child" ] && kill -TERM "$child" 2>/dev/null
}
trap forward TERM INT HUP

"$UV" run --frozen python scripts/refresh.py --skip-if-ok-within-days 5 --deadline-minutes 240 --timeout-minutes 60 --lock-wait-minutes 15 "$@" &
child=$!
"$CAFFEINATE_CMD" -i -w "$child" >/dev/null 2>&1 &  # no idle sleep while the refresh runs; exits with it (not lid close)
while :; do
  wait "$child"
  refresh_rc=$?
  kill -0 "$child" 2>/dev/null || break  # `wait` cut short by a forwarded signal: wait for the refresh's clean-up
done
child=""
if [ "$stopping" -eq 1 ]; then
  echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) stopped by a signal: refresh exit $refresh_rc (its status file says so)"
  notify "Refresh interrupted (exit $refresh_rc): the next slot reruns it; results/refresh_status.json"
  backup_step
  finish "$refresh_rc"
fi
backup_step
"$UV" run --frozen python scripts/health_check.py --no-network --warnings-exit-code 2
health_rc=$?
echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) refresh exit $refresh_rc, backup exit $backup_rc, health check exit $health_rc"

if [ "$refresh_rc" -ne 0 ]; then
  notify "Refresh failed (exit $refresh_rc): results/refresh_status.json and ~/Library/Logs/autocall/refresh.out.log"
  finish "$refresh_rc"
fi
if [ "$health_rc" -eq 2 ]; then
  notify "Refresh ok with warnings (stale documents, no backup destination or a step run by hand): uv run python scripts/health_check.py --no-network"
elif [ "$health_rc" -ne 0 ]; then
  notify "Health check failed after the refresh (exit $health_rc): uv run python scripts/health_check.py --no-network"
fi
finish "$health_rc"
