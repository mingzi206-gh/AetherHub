#!/usr/bin/env bash
# Rootless Linux / Meta Muse Sandbox / Ubuntu / Debian installer for AetherHub.
# Installs inside a local .venv with zero sudo required.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${AETHERHUB_VENV:-${APP_DIR}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[AetherHub] Installing in ${APP_DIR} (rootless Linux / Meta Muse mode)..."

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[AetherHub] ERROR: python3 (>= 3.11) is required." >&2
  exit 1
fi

"${PYTHON_BIN}" -c "import sys; assert sys.version_info >= (3, 11), f'Need Python 3.11+, got {sys.version}'"

if [ ! -d "${VENV_DIR}" ]; then
  echo "[AetherHub] Creating virtual environment at ${VENV_DIR}..."
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

"${VENV_DIR}/bin/python" -m pip install --upgrade pip wheel >/dev/null
"${VENV_DIR}/bin/pip" install -e "${APP_DIR}"

# Optional: build frontend if web/index.html is missing and npm/bun is available.
if [ ! -f "${APP_DIR}/web/index.html" ]; then
  if command -v npm >/dev/null 2>&1; then
    echo "[AetherHub] Building frontend bundle..."
    (cd "${APP_DIR}/frontend" && npm install --no-audit --no-fund && npm run build)
  else
    echo "[AetherHub] WARNING: web/index.html not found and npm not installed. Control API & /v1 gateway still work headless."
  fi
fi

mkdir -p "${APP_DIR}/private" "${APP_DIR}/logs"
chmod 700 "${APP_DIR}/private"

BIN_DIR="${HOME}/.local/bin"
mkdir -p "${BIN_DIR}"
ln -sf "${VENV_DIR}/bin/aetherhub" "${BIN_DIR}/aetherhub"
ln -sf "${VENV_DIR}/bin/aetherhub-mcp" "${BIN_DIR}/aetherhub-mcp"

echo ""
echo "[AetherHub] Installed successfully!"
echo "  Start background server:  ${VENV_DIR}/bin/aetherhub serve --daemon --port 18090"
echo "  Check status:             ${VENV_DIR}/bin/aetherhub status"
echo "  Stop background server:   ${VENV_DIR}/bin/aetherhub stop"
echo "  Headless Cookie login:    echo 'Cookie: ...' | ${VENV_DIR}/bin/aetherhub login modelscope --cookie-stdin"
echo "  Stdio MCP server (Muse / Claude Code / Codex):"
echo "    command: ${VENV_DIR}/bin/aetherhub-mcp"
echo "    args:    [\"--url\", \"http://127.0.0.1:18090\"]"
