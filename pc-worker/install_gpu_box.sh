#!/usr/bin/env bash
set -euo pipefail

# One-command setup & systemd user service installer for EasyScanner PC CUDA Worker.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8785}"

# Pick the best available CUDA Python environment (prefers worldmirror/venv which has CUDA torch + gsplat).
if [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
  PY="$PYTHON_BIN"
elif [ -x "$HOME/worldmirror/venv/bin/python" ]; then
  PY="$HOME/worldmirror/venv/bin/python"
elif [ -x "$HOME/da3-venv/bin/python" ]; then
  PY="$HOME/da3-venv/bin/python"
else
  PY="$(command -v python3)"
fi

echo "[install] Using Python: $PY"
"$PY" -c "import torch; print('[install] PyTorch', torch.__version__, 'CUDA=', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "[install] Building libpc_worker_core.so..."
bash "$SCRIPT_DIR/native/build.sh"

SERVICE_DIR="$HOME/.config/systemd/user"
mkdir -p "$SERVICE_DIR"
SERVICE_FILE="$SERVICE_DIR/easyscanner-pc-worker.service"

cat >"$SERVICE_FILE" <<EOF
[Unit]
Description=EasyScanner PC CUDA Reconstruction Worker
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$SCRIPT_DIR
ExecStart=$PY $SCRIPT_DIR/server.py --host 0.0.0.0 --port $PORT --work-dir $SCRIPT_DIR/work --weights-dir $SCRIPT_DIR/weights
Restart=always
RestartSec=3
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now easyscanner-pc-worker.service
loginctl enable-linger "$USER" 2>/dev/null || true

echo "[install] Waiting for health endpoint on port $PORT..."
for _ in $(seq 1 20); do
  if curl -sS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
echo "[install] Service status:"
systemctl --user --no-pager -l status easyscanner-pc-worker.service || true
echo "[install] Health probe:"
curl -sS "http://127.0.0.1:$PORT/health" && echo ""
