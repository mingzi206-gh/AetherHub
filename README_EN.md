# AetherHub

English | [简体中文](README.md)

**AetherHub** is an open-source, cross-platform AI compute orchestrator and unified inference gateway (Apache-2.0). It unifies local GPUs, your own SSH Linux servers, and cloud GPU platforms (AMD Radeon Cloud, ModelScope, Google Colab, Kaggle) under pluggable inference engines and exposes a single **OpenAI Chat / Responses + Anthropic Messages + Embeddings / Rerank / Images / Videos / Audio + Local Stdio MCP** control plane.

Run AetherHub in three modes:
- **Windows Native Desktop**: Lightweight system WebView2 window + tray icon (zero Electron bloat), with built-in platform login child windows and automatic encrypted cookie sync.
- **Linux / Meta Muse / WSL Headless**: Zero `sudo`, zero X11 required — tailored for **Meta Muse** persistent Linux runtime cells, headless VPS hosts, and autonomous coding agents.
- **Docker**: Multi-stage non-root `Dockerfile` and `docker-compose.yml` with mandatory admin-token protection when bound beyond loopback.

---

## Architecture

```mermaid
flowchart LR
    U["AI Agents & Clients\nClaude Code / Codex CLI / Meta Muse\nOpenClaw / Cursor / Cherry Studio"] --> GW["AetherHub Unified Gateway :18090\n/v1/chat/completions · /v1/responses\n/v1/messages (+ count_tokens)\n/v1/embeddings · /v1/rerank\n/v1/images/* · /v1/videos/* · /v1/audio/*"]
    U <-->|Stdio JSON-RPC| MCP["aetherhub-mcp\n8 Atomic Compute & Deploy Tools\nPaid-GPU Guardrail + Secret Redaction"]
    MCP --> GW
    GW --> GUARD["Agent Context-Overflow Guard\nDynamic max_tokens Clamping · Batch High-Watermark GC\nLoop Breaker · 2-Second Tool Calling Probe"]
    GUARD --> ENG["Pluggable Engine Layer (engines/)\nllama.cpp · Strata · vLLM\nDiffusers/ComfyUI · Whisper/TTS · HF Spaces"]
    ENG --> CMP["Unified Compute Layer (compute/)\nLocal GPU (CUDA/ROCm/Ollama) · SSH Linux\nRadeon Cloud 48G · ModelScope 24G/192G\nGoogle Colab Multi-Account Pool · Kaggle Dual T4"]
```

---

## Key Capabilities

- **Universal Model Inspection & Deployment**: Paste any Hugging Face / ModelScope repo URL or pick a local `.gguf` file. AetherHub automatically parses architecture metadata, multi-shard GGUFs, `mmproj` vision projectors, VRAM budgets, and recommends the best available GPU.
- **Pluggable Engine Matrix**: `llama.cpp` (GGUF / VLM / Embeddings / Rerank), `Strata` (large MoE tiered offload + MTP speculative decoding), `vLLM` (Day-0 Safetensors + auto tool-call parser), `Diffusers / ComfyUI` (images & videos), `Faster-Whisper / Kokoro` (ASR/TTS), and `HF Space Runner`.
- **Hands-Free Cloud GPU Orchestration**:
  - **AMD Radeon Cloud 48GB**: Live pool capacity & credit telemetry, automatic official queue joining, continuous auto-requeue on queue full / `pool_wait_expired`, congestion-aware planner ranking, and one-click instance destruction.
  - **Google Colab Multi-Account Pool**: Free T4 + Pro/Pro+ (`G4 / H100 / A100 / L4`) custom priority ordering, single-GPU pinning, idle auto-release, low-CU circuit breaker, and `unassign()` on stop.
  - **ModelScope (NVIDIA 24G / AMD 192G)**, **Kaggle Dual T4**, **Local CUDA / ROCm / Ollama**, and **SSH Linux GPUs**.
- **Agent-Ready Unified Gateway**:
  - Speaks **OpenAI `/v1/chat/completions`**, **OpenAI `/v1/responses`** (Codex CLI native), and **Anthropic `/v1/messages` + `/v1/messages/count_tokens`** (Claude Code native) simultaneously.
  - Protects smaller/local models from agent prompt bloat with 85% high-watermark batch GC (preserving KV cache and active tool calls), arbitrary-period repetition loop breaking, and a 2-second Tool Calling probe.
- **Zero-Dependency Local Stdio MCP Server (`aetherhub-mcp`)**: Lets Claude Code, Codex CLI, or Meta Muse inspect quotas, plan deployments, spin up free cloud GPUs, probe tool calling, and cleanly stop services — with paid-GPU guardrails and recursive secret redaction.

---

## Quick Start (One Command)

### Option 1: PyPI / `uvx` One-Command Launch (Recommended — Linux / Meta Muse / macOS / Windows)

```bash
# Zero-clone launch (stores runtime data cleanly in ~/.aetherhub)
uvx aetherhub

# Or install persistently
pip install aetherhub
aetherhub up

# Optional: native Windows WebView2 desktop shell + system tray
pip install "aetherhub[desktop]"
aetherhub up

# Diagnose installation, auth readiness, and print MCP config snippet
aetherhub doctor
```

Headless daemon mode (Linux / Meta Muse / WSL):

```bash
aetherhub serve --daemon --port 18090
aetherhub status
aetherhub stop
```

For remote Linux VPS / port-forwarded access (enforces mandatory admin-token auth):

```bash
export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
aetherhub serve --host 0.0.0.0 --port 18090
```

### Option 2: Windows Zero-Python Portable ZIP

Download from **[GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases)**:
- **`AetherHub-vX.Y.Z-Windows-Standalone.zip` (~21 MB)**: Embeds the official signed Python 3.12 runtime and all desktop dependencies (`pywebview`, `pystray`, `aiohttp`, etc.). Extract and double-click `Start-AetherHub.bat` (includes `aetherhub-mcp.cmd`).
- **`AetherHub-vX.Y.Z-Windows-Lite.zip` (~0.6 MB)**: Ultra-lightweight package for developers with Python 3.11+ already installed.

### Option 3: From Source / Docker

```powershell
git clone https://github.com/mingzi206-gh/AetherHub.git
cd AetherHub
python -m venv .venv
.venv\Scripts\pip install -e ".[desktop]"
cd frontend && npm install && npm run build && cd ..
.venv\Scripts\pythonw.exe -B -X utf8 launch.py
```

```bash
docker compose up -d --build
```

---

## Zero-F12 Headless Authentication (Linux & Meta Muse)

No desktop browser or DevTools F12 cookie hunting required in headless containers:

| Platform | Recommended Headless Auth | Command |
| :--- | :--- | :--- |
| **AMD Radeon Cloud (48GB)** | **Official One-Time Device Link (RCC, cookie-free)** | `aetherhub auth radeon` (Non-interactive agents: `--start` then `--poll <TX_ID>`) |
| **ModelScope (24G / 192G)** | **Zero-Tunnel Chat QR (`--qr`)** / Remote Browser (`--web`) / `.ahauth` Sync | Pure Muse (zero tunnel, works behind HTTPS-only proxy): `aetherhub auth modelscope --qr --start` (captures QR PNG, auto-destructs on scan; `--refresh` if expired)<br>Cross-device: `aetherhub sync-import sync.ahauth --passcode XXXX-XXXX` |
| **Google Colab Pool** | **Official Two-Step OAuth** | `uvx --with google-colab-cli aetherhub auth colab --start` → `--code <CODE>` |
| **Kaggle Dual T4** | **Official Two-Step OAuth** (or `kaggle.json`) | `uvx --with kaggle aetherhub auth kaggle --start` → `--code <CODE>` (or `--key-file kaggle.json`) |

> For pure-headless Linux & Meta Muse users with no desktop companion, `aetherhub auth modelscope --web --tunnel --start` lazily bootstraps an isolated rootless Playwright Chromium inside `~/.aetherhub/pw-venv`, streams a live interactive canvas over an ephemeral 256-bit signed HTTPS link (strictly locked to ModelScope/Aliyun login domains), captures `HttpOnly` `m_session_id` automatically on login, and immediately destroys the browser & tunnel. Desktop users can also sync via `aetherhub pair --tunnel` or offline encrypted `.ahauth` bundles (PBKDF2-HMAC-SHA256 + Encrypt-then-MAC). `cat cookie.txt | aetherhub login modelscope --cookie-stdin` remains supported as a fallback.

---

## Connecting AI Agents

### Claude Code

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:18090"
export ANTHROPIC_AUTH_TOKEN="sk-ah-your-gateway-key"
export ANTHROPIC_MODEL="your-model-id"
export ANTHROPIC_SMALL_FAST_MODEL="your-model-id"
claude
```

### OpenAI Codex CLI

```toml
model_provider = "aetherhub"
model = "your-model-id"

[model_providers.aetherhub]
name = "AetherHub"
base_url = "http://127.0.0.1:18090/v1"
env_key = "AETHERHUB_API_KEY"
wire_api = "responses"
```

### Meta Muse / Claude Code / Cursor (MCP)

```json
{
  "mcpServers": {
    "aetherhub": {
      "command": "aetherhub-mcp",
      "args": ["--url", "http://127.0.0.1:18090"]
    }
  }
}
```

---

## Verification

```bash
python -B -X utf8 verify.py
```

## License

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE), [SECURITY.md](SECURITY.md), and [CONTRIBUTING.md](CONTRIBUTING.md).
