#!/usr/bin/env bash
# Set up the read-only CorpusMR reviewer demo on a fresh Ubuntu 24.04 server. Run from the unpacked bundle:
#   sudo bash deploy/demo/setup.sh
# Safe to re-run: keeps the saved Gemini key and the spend ledger, rebuilds and restarts.
# First run:  sudo VIDEO_LIST_URL=... bash deploy/demo/setup.sh, a text file with one "name.mp4 bytes url" line per video
# Optional:  sudo DEMO_HOST=demo.example.org bash deploy/demo/setup.sh   (default: <public-ip-with-dashes>.sslip.io)
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo bash $0"; exit 1; }
cd "$(dirname "$(readlink -f "$0")")"
REPO=$(readlink -f ../..)
COMPOSE=(docker compose -f docker-compose.demo.yml)

[ -f "$REPO/Dockerfile" ] || { echo "Run this from the unpacked corpusmr-demo bundle"; exit 1; }
# The 1,000 videos (23 GB): VIDEO_LIST_URL=... downloads them; a re-run skips the ones already there.
mkdir -p "$REPO/data/demo_videos" "$REPO/data/segments_naacl"
if [ -n "${VIDEO_LIST_URL:-}" ]; then
  echo "Downloading the videos (23 GB)..."
  bash ./fetch_videos.sh "$VIDEO_LIST_URL" "$REPO/data/demo_videos"
fi
n=$(find "$REPO/data/demo_videos" -name 'v_*.mp4' | wc -l)
[ "$n" -ge 1000 ] || { echo "$n of 1,000 videos are in $REPO/data/demo_videos: run again with VIDEO_LIST_URL=..."; exit 1; }

if ! docker compose version >/dev/null 2>&1; then
  echo "Installing Docker..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq ca-certificates curl
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -qq
  apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker >/dev/null 2>&1 || true

if ! swapon --show=NAME --noheadings | grep -qx /swapfile; then
  echo "Adding a 2 GB swap file..."
  if [ ! -f /swapfile ]; then
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048 status=none
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
  fi
  swapon /swapfile
fi
grep -qE '^/swapfile\s' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab

umask 077
touch .env
chmod 600 .env
get() { sed -n "s/^$1=//p" .env | tail -1; }
put() {  # put KEY VALUE: values never appear on a command line, so the key stays out of `ps`
  local tmp; tmp=$(mktemp .env.XXXXXX)
  grep -v "^$1=" .env > "$tmp" || true
  printf '%s=%s\n' "$1" "$2" >> "$tmp"
  mv "$tmp" .env
  chmod 600 .env
}

if [ -z "$(get VCMR_GEMINI_API_KEY)" ]; then
  key=""
  while [ -z "$key" ]; do
    read -rsp "Gemini API key for the demo (input hidden): " key </dev/tty; echo
    key=$(printf '%s' "$key" | tr -d '[:space:]')
  done
  put VCMR_GEMINI_API_KEY "$key"
  unset key
fi

for k in VCMR_QDRANT_URL VCMR_QDRANT_API_KEY; do
  while [ -z "$(get $k)" ]; do
    read -rsp "$k (input hidden): " v </dev/tty; echo
    put "$k" "$(printf '%s' "$v" | tr -d '[:space:]')"
  done
done
unset v

public_ip() {
  curl -fsS -4 -m 10 https://checkip.amazonaws.com 2>/dev/null || curl -fsS -4 -m 10 https://api.ipify.org
}
IP=$(public_ip | tr -d '[:space:]')
HOST="${DEMO_HOST:-}"
if [ -z "$HOST" ]; then
  HOST="${IP//./-}.sslip.io"
fi
put DEMO_HOST "$HOST"
# Optional on-demand GPU server (deploy/demo/gpu/README.md): GPU_IP=... GPU_INSTANCE_ID=i-... on the first run.
if [ -n "${GPU_INSTANCE_ID:-}" ] && [ -n "${GPU_IP:-}" ]; then
  put GPU_INSTANCE_ID "$GPU_INSTANCE_ID"
  put GPU_UPSTREAM "$GPU_IP:8000"
  put GPU_HEALTH_URL "http://$GPU_IP:8000/health"
  if [ -z "$(get AWS_SECRET_ACCESS_KEY)" ]; then
    read -rp "Access key ID of the start-only IAM user: " v </dev/tty; put AWS_ACCESS_KEY_ID "$v"
    read -rsp "Secret access key (input hidden): " v </dev/tty; echo; put AWS_SECRET_ACCESS_KEY "$v"
    unset v
  fi
fi
unset GPU_INSTANCE_ID GPU_IP GPU_UPSTREAM GPU_HEALTH_URL
put SITE_ADDRESS "$HOST"   # a re-run tries HTTPS again, even after an HTTP fallback
unset DEMO_HOST SITE_ADDRESS   # compose reads .env; a shell value would win over it
mkdir -p "$REPO/results/demo"

echo "Building and starting (first time: about 10-15 minutes)..."
"${COMPOSE[@]}" up -d --build

echo -n "Waiting for the search service (the first start downloads about 2.4 GB of models)"
ok=""
for _ in $(seq 1 180); do
  if [ "$(docker inspect -f '{{.State.Health.Status}}' "$("${COMPOSE[@]}" ps -q api)" 2>/dev/null)" = healthy ]; then ok=1; break; fi
  echo -n "."; sleep 5
done
echo
if [ -z "$ok" ]; then
  echo "The search service did not become healthy in 15 minutes. Last log lines:"
  "${COMPOSE[@]}" logs --tail 30 api
  exit 1
fi

# Is HTTPS answering with a certificate this machine trusts? (through loopback, so the firewall does not matter here)
https_ok() { curl -fsS -m 10 --resolve "$HOST:443:127.0.0.1" "https://$HOST/api/health" >/dev/null 2>&1; }
URL="https://$HOST/"
if [ "$HOST" = localhost ]; then
  curl -fsSk -m 10 https://localhost/api/health >/dev/null || { echo "Caddy does not answer on https://localhost"; exit 1; }
else
  echo -n "Waiting for the HTTPS certificate"
  ok=""
  for _ in $(seq 1 36); do
    if https_ok; then ok=1; break; fi
    echo -n "."; sleep 5
  done
  echo
  if [ -z "$ok" ]; then
    echo "No HTTPS certificate for $HOST after 3 minutes. What Caddy reported:"
    "${COMPOSE[@]}" logs --tail 200 web 2>&1 | grep -iE '"level":"error"|rateLimited|acme|challenge' | tail -5 || true
    put SITE_ADDRESS ":80"
    "${COMPOSE[@]}" up -d --no-deps web   # --no-deps: do not restart the API, which takes a while to load its models
    ok=""
    for _ in $(seq 1 12); do
      if curl -fsS -m 10 http://127.0.0.1/api/health >/dev/null 2>&1; then ok=1; break; fi
      sleep 5
    done
    [ -n "$ok" ] || { echo "Caddy does not answer on plain HTTP either"; exit 1; }
    URL="http://$IP/"
    echo "FALLBACK: serving plain HTTP. Re-run this script later to try HTTPS again."
  fi
fi

echo
echo "CorpusMR demo is up: $URL"
echo "Inbound TCP 80 and 443 must be open in the Lightsail firewall (443 is closed by default)."
echo "Gemini spend: $REPO/results/demo/llm_spend.jsonl (cap: \$5)"
