#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT_SHA="$(git -C "$REPO_ROOT" rev-parse HEAD)"
BRANCH_NAME="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)"
SYNC_TS="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
TMP_GEN="$(mktemp)"
trap 'rm -f "$TMP_GEN"' EXIT

cat >"$TMP_GEN" <<EOF
{
  "commit_sha": "${COMMIT_SHA}",
  "branch": "${BRANCH_NAME}",
  "synced_at": "${SYNC_TS}"
}
EOF

modal volume create muat-mission-control 2>/dev/null || true
modal volume put muat-mission-control "$REPO_ROOT/milestones" / --force
modal volume put muat-mission-control "$REPO_ROOT/dashboard/ui.html" /ui.html --force
modal volume put muat-mission-control "$TMP_GEN" /milestones/sync_generation.json --force
echo "Synced milestones + ui.html (gen=${COMMIT_SHA:0:7}) -> modal://muat-mission-control"

LIVE_URL="https://maximus-powers--muat-mission-control-web.us-east.modal.run/api/ops"
if curl -sf "$LIVE_URL" | grep -q "\"commit_sha\":\"${COMMIT_SHA}\""; then
  echo "Verified live /api/ops matches generation ${COMMIT_SHA}"
else
  echo "Note: live /api/ops generation check pending modal deploy or reload (${COMMIT_SHA:0:7})"
fi
