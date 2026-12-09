#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
modal volume create muat-mission-control 2>/dev/null || true
modal volume put muat-mission-control "$REPO_ROOT/milestones" / --force
echo "Synced $REPO_ROOT/milestones -> modal://muat-mission-control/milestones"
