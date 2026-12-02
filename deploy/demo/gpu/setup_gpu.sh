#!/usr/bin/env bash
# Set up the on-demand GPU search server on a fresh g4dn.xlarge with an NVIDIA-driver Ubuntu AMI (README.md).
#   sudo bash deploy/demo/gpu/setup_gpu.sh
# Safe to re-run. Runs the API (systemd, port 8000) against the index on Qdrant Cloud; powers off when idle.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }
cd "$(dirname "$(readlink -f "$0")")/../../.."
REPO=$PWD; ENV=/etc/corpusmr-gpu.env
[ -f requirements.txt ] || { echo "Run this from the unpacked corpusmr-demo bundle"; exit 1; }
nvidia-smi >/dev/null || { echo "No NVIDIA driver: use a Deep Learning Base GPU AMI (README.md)"; exit 1; }
install -d /var/lib/corpusmr

( umask 077; touch "$ENV" ); chmod 600 "$ENV"
for k in VCMR_GEMINI_API_KEY VCMR_QDRANT_URL VCMR_QDRANT_API_KEY; do
  if ! grep -q "^$k=." "$ENV"; then
    v=""; while [ -z "$v" ]; do read -rsp "$k (input hidden): " v </dev/tty; echo; v=$(printf %s "$v" | tr -d '[:space:]'); done
    printf '%s=%s\n' "$k" "$v" >> "$ENV"; unset v
  fi
done

export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/opt/uv-cache
command -v /usr/local/bin/uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh
[ -x .venv/bin/python ] || /usr/local/bin/uv venv -q --python 3.11 .venv
/usr/local/bin/uv pip install -q --python .venv/bin/python -r requirements.txt
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot use the GPU (driver too old?)'"

# The paper's settings (scripts/naacl_env.sh), then the demo's own values on top.
{ grep '^export VCMR_' scripts/naacl_env.sh | sed -E "s/^export ([A-Z_0-9]+)='([^']*)'.*/\1=\2/"
  cat <<EOV
VCMR_QDRANT_PATH=
VCMR_ASK_MARGIN_THRESHOLD=0.2
VCMR_PUBLIC_CORPUS=true
VCMR_DEMO_READONLY=true
VCMR_DEMO_UPLOADS=true
VCMR_DEMO_BACKEND=gpu
VCMR_DEMO_ACTIVITY_FILE=/var/lib/corpusmr/last_query
VCMR_LLM_LEDGER_PATH=$REPO/results/demo/llm_spend.jsonl
VCMR_LLM_BUDGET_USD=5
EOV
} > /etc/corpusmr-gpu-settings.env
install -d results/demo
install -m 755 deploy/demo/gpu/idle_shutdown.sh /usr/local/sbin/corpusmr-idle-shutdown

cat > /etc/systemd/system/corpusmr-api.service <<EOV
[Unit]
Description=CorpusMR GPU search API
Wants=network-online.target
After=network-online.target
[Service]
WorkingDirectory=$REPO
EnvironmentFile=/etc/corpusmr-gpu-settings.env
EnvironmentFile=$ENV
Environment=HF_HOME=/opt/hf-cache
ExecStart=$REPO/.venv/bin/uvicorn vcmr.api.app:app --host 0.0.0.0 --port 8000 --workers 1
Restart=always
TimeoutStartSec=300
[Install]
WantedBy=multi-user.target
EOV
cat > /etc/systemd/system/corpusmr-idle.service <<'EOV'
[Unit]
Description=Power off the CorpusMR GPU server when idle
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/corpusmr-idle-shutdown
EOV
cat > /etc/systemd/system/corpusmr-idle.timer <<'EOV'
[Timer]
OnBootSec=5min
OnUnitActiveSec=1min
[Install]
WantedBy=timers.target
EOV
systemctl daemon-reload
systemctl enable corpusmr-api corpusmr-idle.timer
systemctl restart corpusmr-api
echo "Starting (the first start downloads about 2.4 GB of models)..."
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
    # load the models into GPU memory once, so this boot's first visitor does not wait for them
    curl -fsS -m 120 -X POST http://127.0.0.1:8000/query -H 'Content-Type: application/json' -d '{"query":"a person walking"}' >/dev/null
    systemctl start corpusmr-idle.timer
    echo "GPU search server is up on port 8000. It powers off after 30 idle minutes."; exit 0
  fi
  sleep 5
done
echo "The API did not start; see: journalctl -u corpusmr-api"; exit 1
