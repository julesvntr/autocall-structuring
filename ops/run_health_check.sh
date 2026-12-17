#!/bin/bash
# Daily wrapper run by launchd (ops/launchd/com.autocall.healthcheck.plist) at 09:00 local time; see
# ops/README.md, section 3. Two steps, after a network wait like the refresh wrapper's (a job missed while the Mac slept
# starts at wake-up, often before Wi-Fi is back: at most NETWORK_WAIT_SECONDS, 300 by default, then it runs anyway):
#
#   1. the daily Eurex fetch, `scripts/fetch_data.py fetch --source eurex` (no build), under the run lock: the API serves
#      about 21 business dates, so one date a day is archived the day it appears instead of waiting for the weekly refresh.
#      Exit 75 means a refresh (or another writer) holds the lock: nothing to do, no notification. Any other non-zero exit
#      is a failure: a local notification, and the health check still runs;
#   2. the health check, `scripts/health_check.py --no-network --warnings-exit-code 2`. It catches what the refresh wrapper
#      cannot report itself: a refresh that never started (Mac powered off on every slot, job not loaded, access refused),
#      a run that died without cleaning up (status "running" with the run lock free), a missing off-machine backup, a
#      failure committed by the GitHub route, stale documents and series older than 10 business days. A local macOS
#      notification when it exits non-zero, and only then. Nothing is written.
#
# Exit code: the health check's when non-zero, else the fetch's when it failed (75 counts as ok), else 0.
# An optional dead-man ping (ops/README.md, section 10) closes the run: a GET on <ping URL>/<exit code> when a URL is
# configured, nothing otherwise, never any content, never a change of the exit code.
set -u

REPO="$(cd "$(dirname "$0")/.." && pwd)" || exit 1
cd "$REPO" || exit 1
UV="${UV:-$HOME/.local/bin/uv}"
export UV_FROZEN=1
NETWORK_WAIT_SECONDS="${NETWORK_WAIT_SECONDS:-300}"
NETWORK_PROBE_URL="${NETWORK_PROBE_URL:-https://www.eurex.com}"
NOTIFY_CMD="${NOTIFY_CMD:-/usr/bin/osascript}"  # tests replace it with a stub
CURL_CMD="${CURL_CMD:-/usr/bin/curl}"  # the optional ping; tests replace it with a stub
SECURITY_CMD="${SECURITY_CMD:-/usr/bin/security}"  # Keychain lookup of the ping URL; tests replace it with a stub
PING_URL_FILE="${PING_URL_FILE:-$HOME/.config/autocall/ping_url}"  # mode 600; read only when the Keychain has no URL

notify() {
  # local notification only; failures to notify never change the exit code
  "$NOTIFY_CMD" -e "display notification \"$1\" with title \"autocall\"" >/dev/null 2>&1 || true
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

echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) run_health_check.sh in $REPO"
waited=0
until /usr/bin/curl -s -o /dev/null -I --max-time 10 "$NETWORK_PROBE_URL"; do
  if [ "$waited" -ge "$NETWORK_WAIT_SECONDS" ]; then
    echo "no network after ${waited}s: fetching anyway (the fetch will fail and notify)"
    waited=-1
    break
  fi
  sleep 30
  waited=$((waited + 30))
done
[ "$waited" -gt 0 ] && echo "network up after ${waited}s"
"$UV" run --frozen python scripts/fetch_data.py fetch --source eurex
fetch_rc=$?
if [ "$fetch_rc" -eq 75 ]; then
  echo "daily fetch skipped: a refresh (or another writer) holds the run lock; it fetches on its own"
  fetch_rc=0
elif [ "$fetch_rc" -ne 0 ]; then
  notify "Daily Eurex fetch failed (exit $fetch_rc): uv run python scripts/fetch_data.py fetch --source eurex"
fi
"$UV" run --frozen python scripts/health_check.py --no-network --warnings-exit-code 2
rc=$?
if [ "$rc" -ne 0 ]; then
  what=$([ "$rc" -eq 2 ] && echo "warnings" || echo "FAIL")
  notify "Health check: $what (exit $rc). uv run python scripts/health_check.py --no-network"
fi
echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) daily fetch exit $fetch_rc, health check exit $rc"
if [ "$rc" -eq 0 ]; then
  rc=$fetch_rc
fi
ping "$rc"
exit "$rc"
