#!/usr/bin/env bash
# ======================================================================
# Zero-guesswork deploy with automatic rollback. Run ON the server
# (the CD pipeline calls it over SSH):
#
#   bash deploy/aws/deploy.sh ghcr.io/<owner>/curriculens-app:sha-1a2b3c4
#
#   1. pull the new image (pinned to one commit, so "what is live" is exact)
#   2. restart only the app container on it
#   3. health-check: API up, index loaded, LLM reachable
#   4. healthy   → record it as the live image, prune old images
#      unhealthy → restart the previous image and exit 1 (pipeline fails)
# ======================================================================
set -euo pipefail

NEW="${1:?usage: deploy.sh <image-ref>}"
DIR="$(cd "$(dirname "$0")" && pwd)"
STATE="$DIR/.deployed_image"
PREV="$(cat "$STATE" 2>/dev/null || echo curriculens-app:latest)"

compose() {   # compose <image> <args...>
  local image="$1"; shift
  sudo env APP_IMAGE="$image" docker compose -f "$DIR/compose.yml" --env-file "$DIR/.env" "$@"
}

healthy() {
  # Inside the app container, so it tests the app itself, not Caddy/DNS.
  sudo docker exec curriculens-app-1 python -c "
import json, sys, urllib.request
h = json.load(urllib.request.urlopen('http://localhost:8000/api/health', timeout=10))
print('health:', h)
sys.exit(0 if h.get('status') == 'ok' and h.get('chunks', 0) > 0 and h.get('llm_available') else 1)"
}

echo "live now : $PREV"
echo "deploying: $NEW"
# registry images are pulled; a locally built tag (setup.sh) is used as-is
sudo docker pull -q "$NEW" 2>/dev/null || sudo docker image inspect "$NEW" >/dev/null

if compose "$NEW" up -d --no-build --wait --wait-timeout 300 app && healthy; then
  echo "$NEW" > "$STATE"
  # Caddyfile may have changed in this commit; reload is graceful (no dropped connections)
  sudo docker exec curriculens-caddy-1 caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile || true
  sudo docker image prune -f >/dev/null
  echo "✅ deployed $NEW"
else
  echo "❌ new image unhealthy, rolling back to $PREV" >&2
  sudo docker logs --tail 40 curriculens-app-1 >&2 || true
  compose "$PREV" up -d --no-build --wait --wait-timeout 300 app
  healthy && echo "↩ rolled back to $PREV" >&2
  exit 1
fi
