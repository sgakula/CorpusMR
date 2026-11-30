#!/usr/bin/env bash
# One-command setup of the CorpusMR hosted demo on any Linux machine with Docker (no AWS account needed).
#   bash scripts/setup_demo.sh
# Asks for the Gemini key and the Qdrant URL + API key the first time (stored in .env, never printed), builds the
# images, reports which videos must be copied into data/videos/, starts the demo and checks that it answers.
# Options (environment variables):
#   VCMR_ENV_FILE=/path/to/file   use an existing secrets file instead of .env (no prompts)
#   VCMR_HTTP_PORT=8080           serve the web UI on another port (default 80)
set -euo pipefail
cd "$(dirname "$0")/.."
export VCMR_ENV_FILE="${VCMR_ENV_FILE:-.env}"
PORT="${VCMR_HTTP_PORT:-80}"
COMPOSE="docker compose -f docker-compose.demo.yml"

command -v docker >/dev/null || { echo "Docker is not installed: https://docs.docker.com/engine/install/"; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 is needed (docker compose ...)"; exit 1; }

set_env() {  # set_env KEY VALUE: replace or append KEY=VALUE in .env without echoing the value
  python3 - "$1" "$2" <<'EOF'
import sys, pathlib
k, v = sys.argv[1], sys.argv[2]
p = pathlib.Path(".env"); lines = p.read_text().splitlines()
lines = [l for l in lines if not l.startswith(k + "=")] + [f"{k}={v}"]
p.write_text("\n".join(lines) + "\n")
EOF
}
needs() { ! grep -qE "^$1=.+" .env || grep -qE "^$1=(your-|https://your-)" .env; }

if [ "$VCMR_ENV_FILE" = ".env" ]; then
  if [ ! -f .env ]; then cp .env.demo.example .env; chmod 600 .env; echo "Created .env from .env.demo.example"; fi
  if needs VCMR_GEMINI_API_KEY; then read -rsp "Gemini API key: " v; echo; set_env VCMR_GEMINI_API_KEY "$v"; fi
  if needs VCMR_QDRANT_URL; then read -rp "Qdrant URL (https://...:6333): " v; set_env VCMR_QDRANT_URL "$v"; fi
  if needs VCMR_QDRANT_API_KEY; then read -rsp "Qdrant API key: " v; echo; set_env VCMR_QDRANT_API_KEY "$v"; fi
else
  [ -f "$VCMR_ENV_FILE" ] || { echo "VCMR_ENV_FILE=$VCMR_ENV_FILE does not exist"; exit 1; }
  echo "Using secrets from $VCMR_ENV_FILE"
fi
for k in VCMR_GEMINI_API_KEY VCMR_QDRANT_URL VCMR_QDRANT_API_KEY; do
  grep -qE "^$k=.+" "$VCMR_ENV_FILE" || { echo "$k is missing in $VCMR_ENV_FILE"; exit 1; }
done

mkdir -p data/videos data/segments
echo "Building images (first time: ~5-10 min)..."
$COMPOSE build

echo "Checking the index and the videos..."
$COMPOSE run --rm --no-deps api python scripts/check_demo_videos.py --dir /data/videos --out /data/segments/missing_videos.txt
if [ -s data/segments/missing_videos.txt ]; then
  echo "WARNING: $(wc -l < data/segments/missing_videos.txt) videos will not play until they are copied into data/videos/"
  echo "         (list: data/segments/missing_videos.txt; search still works without them)."
fi

$COMPOSE up -d
echo -n "Starting (models load on first start)"
for _ in $(seq 1 120); do
  if curl -fsS -m 3 "http://localhost:$PORT/api/health" >/dev/null 2>&1; then
    ip=$(curl -fsS -m 3 https://api.ipify.org 2>/dev/null || hostname -I | awk '{print $1}')
    echo; echo "CorpusMR demo is up: http://${ip}:${PORT}/  (locally: http://localhost:${PORT}/)"
    curl -fsS -m 60 "http://localhost:$PORT/api/corpus/stats" | python3 -c \
      "import sys,json; print('indexed moments:', json.load(sys.stdin)['vcmr_events']['points_count'])" || true
    exit 0
  fi
  echo -n "."; sleep 5
done
echo; echo "The demo did not answer within 10 minutes; see: $COMPOSE logs api"; exit 1
