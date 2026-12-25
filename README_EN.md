<div align="center">

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/logo.png" alt="AetherHub Logo" width="88" height="88" />

# AetherHub

**Cross-Platform AI Compute Orchestrator & Unified OpenAI / Anthropic / Responses / MCP Inference Gateway**

Unify local GPUs (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, Ollama), self-hosted SSH Linux boxes, and 5 free & paid cloud GPU platforms into a single `http://127.0.0.1:18090/v1` gateway and local stdio MCP server.

[![PyPI version](https://img.shields.io/pypi/v/aetherhub?color=111113&label=PyPI)](https://pypi.org/project/aetherhub/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/aetherhub/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981.svg)](https://github.com/mingzi206-gh/AetherHub/blob/main/LICENSE)
[![CI](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml/badge.svg)](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/mingzi206-gh/AetherHub?color=2563EB)](https://github.com/mingzi206-gh/AetherHub/releases)

**English** | [简体中文](https://github.com/mingzi206-gh/AetherHub/blob/main/README.md) · [Architecture](https://github.com/mingzi206-gh/AetherHub/blob/main/ARCHITECTURE.md) · [xAI Grok Hybrid Workflow](https://github.com/mingzi206-gh/AetherHub/blob/main/docs/GROK-WORKFLOW.md) · [Releases](https://github.com/mingzi206-gh/AetherHub/releases)

<br/>

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-deploy-en.png" alt="AetherHub Deploy Workspace — live VRAM budgeting and ranked free/local/cloud GPU selection" width="100%" />

<sub>AetherHub Desktop & Web UI defaults to <b>English</b> with an instant <code>EN / 中文</code> toggle in the sidebar (also supports <code>?lang=en|zh</code>).</sub>

</div>

---

## Why AetherHub?

- **One Gateway for Every GPU You Own or Borrow**: Pool free cloud GPUs (ModelScope AMD 192GB, AMD Radeon Cloud 48GB, Kaggle Dual T4 30GB, ModelScope NVIDIA 24GB, Google Colab Free T4 15GB), optional Colab Pro/Pro+ pools, macOS Apple Silicon Unified Memory (Metal), local CUDA/ROCm/Ollama, and your own SSH Linux servers behind a single OpenAI + Anthropic + Responses `/v1` API.
- **Paste Any Model Link, Get Exact VRAM & Quant Planning**: Drop any Hugging Face or ModelScope URL (GGUF, multi-shard GGUF + `mmproj` vision projector, Safetensors, Diffusers, or Hugging Face Space) or select a local `.gguf` file. AetherHub computes KV-cache + weight budgets and ranks compatible free nodes first.
- **Built for AI Coding Agents**: Speaks **Anthropic `/v1/messages` + `count_tokens`** (Claude Code native), **OpenAI `/v1/responses`** (Codex CLI native), and **OpenAI `/v1/chat/completions`** simultaneously. Ships with an **Agent Context-Overflow Guard** (dynamic `max_tokens` clamping, 85% high-watermark batch GC preserving KV-cache and active tool calls, arbitrary-period stream loop breaker, and a 2-second Tool Calling probe).
- **Desktop + Headless Linux / Meta Muse Parity**: Runs as a zero-Electron native Windows WebView2 app, a macOS / Linux browser console, a zero-`sudo` headless daemon (`aetherhub serve --daemon`), or a hardened Docker container—with **100% official, zero-F12 headless auth** across all 4 cloud GPU platforms.

---

## Unified Compute Matrix

| Provider / Target | GPU & Memory | Pricing Tier | Auth & Automation |
| :--- | :--- | :--- | :--- |
| **ModelScope AMD** | AMD MI300X (`gfx942`) · **192 GB** | Free Quota | Official Access Token (`--token-stdin`, auto-refresh on expiry) |
| **AMD Radeon Cloud** | AMD ROCm GPU · **48 GB** | Platform Credits | Official RCC device link (cookie-free), live pool telemetry, 5-gate auto-requeue, RCC reconciliation loop |
| **Kaggle** | Dual NVIDIA T4 · **30 GB** (2×15 GB) | Free Weekly Quota | Official two-step OAuth or `kaggle.json`; automatic local gateway bridge |
| **ModelScope NVIDIA** | NVIDIA A10 · **24 GB** | Free Quota | Official Access Token (auto-refresh); supports LLM inference & ComfyUI image generation |
| **Google Colab Free** | NVIDIA T4 · **15 GB** | Free Tier (`0 CU/h`) | Official two-step OAuth; prioritizes free Google accounts with ownership-safe teardown |
| **Google Colab Pro / Pro+** | `G4 96G` / `H100 80G` / `A100 40G` / `L4 24G` | Paid (`CU/h`) | Multi-account pool, custom GPU fallback order, single-GPU pinning, idle auto-release, low-CU floor, `unassign()` on stop |
| **Apple Silicon (macOS)** | Apple M-Series Unified Memory (**Metal**) | Local Free | Native `sysctl` + `MTLDevice.recommendedMaxWorkingSetSize` probing for Ollama / `llama.cpp` |
| **Local GPU (Win / Linux)** | NVIDIA CUDA / AMD ROCm / CPU | Local Free | Direct local Ollama or managed `llama-server` with zero cloud latency |
| **Self-Hosted SSH Linux** | Multi-GPU NVIDIA Servers | Self-Hosted | Passwordless OpenSSH probing (`nvidia-smi`), device pinning, and remote process management |

---

## Architecture & Reliability Control Plane

```text
+-----------------------------------------------------------------------------+
|  AI Agents & Clients                                                        |
|  Claude Code · Codex CLI · Meta Muse · Cursor · OpenClaw · Cherry Studio    |
+--------------------+----------------------------------+---------------------+
                     | HTTP (/v1/*)                     | Stdio JSON-RPC
                     v                                  v
+--------------------------------------------+  +-----------------------------+
|  AetherHub Unified Gateway (:18090)        |  |  aetherhub-mcp (8 Tools)    |
|  - /v1/chat/completions  /v1/models        |  |  - Loopback-only lock       |
|  - /v1/responses         (Codex native)    |  |  - Paid-GPU guardrail       |
|  - /v1/messages + count_tokens (Claude)    |  |  - Recursive redaction      |
|  - /v1/embeddings  /v1/rerank              |  +--------------+--------------+
|  - /v1/images/*  /v1/videos/*  /v1/audio/* |                 |
+--------------------+-----------------------+-----------------+
                     v
+-----------------------------------------------------------------------------+
|  Agent Guard & Reliability Control Plane                                    |
|  - Context-Overflow Guard: dynamic max_tokens clamp, 85% high-watermark GC, |
|    stream loop breaker, 2s Tool Calling probe                               |
|  - Isolated BridgeManager & hardened WebApp Relay (hop-by-hop strip, SSE)   |
|  - Radeon RCC Reconciler: distinguishes reclaimed vs. dead bridge vs. auth  |
|  - 5-Gate Auto-Requeue & Warm-Slot Pre-Check (zero requeue storms)          |
+--------------------+--------------------------------------------------------+
                     v
+-----------------------------------------------------------------------------+
|  Pluggable Inference Engines (engines/)                                     |
|  llama.cpp (GGUF/VLM/Embed/Rerank) · Strata (MoE + MTP) · vLLM (Day-0)      |
|  Diffusers / ComfyUI (Image/Video) · Faster-Whisper / Kokoro · HF Spaces    |
+--------------------+--------------------------------------------------------+
                     v
+-----------------------------------------------------------------------------+
|  Unified Compute Pool (compute/)                                            |
|  Local CUDA/ROCm/Metal/Ollama · SSH Linux · ModelScope 24G/192G             |
|  Radeon Cloud 48G · Kaggle Dual T4 (30G) · Colab Free T4 & Pro/Pro+ Pool    |
+-----------------------------------------------------------------------------+
```

Deep dive into module boundaries and state contracts: [ARCHITECTURE.md](https://github.com/mingzi206-gh/AetherHub/blob/main/ARCHITECTURE.md).

---

## Interface Tour

<table>
  <tr>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-compute-en.png" alt="AetherHub Compute Nodes — Local GPU, SSH hosts, and 5 Cloud GPU providers" />
      <p align="center"><sub><b>Compute Nodes</b> — Local GPU, SSH hosts, multi-account Colab pool, and zero-F12 auth flows</sub></p>
    </td>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-models-en.png" alt="AetherHub Models Catalog — Curated chat, coding, MoE, and image/video models" />
      <p align="center"><sub><b>Model Library</b> — Curated text/MoE/image/video presets + universal HF/ModelScope URL inspector</sub></p>
    </td>
  </tr>
</table>

---

## Quick Start

### Option 1: PyPI / `uvx` One-Command Launch (Linux / Meta Muse / macOS / Windows)

```bash
# Zero-clone launch (stores runtime data cleanly in ~/.aetherhub)
uvx aetherhub

# Persistent install (core gateway + web console + MCP server)
pip install aetherhub

# Install with optional cloud SDK extras (Kaggle, Colab CLI, AMD Radeon SDK)
pip install "aetherhub[kaggle,colab,radeon]"

# Windows native WebView2 desktop shell + system tray
pip install "aetherhub[desktop]"

# Everything (desktop + all cloud SDKs + Playwright webauth)
pip install "aetherhub[all]"

# Launch & diagnose environment / auth readiness / MCP snippet
aetherhub up
aetherhub doctor
```

**Headless Daemon Mode (Linux / Meta Muse / WSL):**

```bash
aetherhub serve --daemon --port 18090
aetherhub status
aetherhub stop
```

**Remote VPS / Non-Loopback Access (Mandatory Admin Token Protection):**

```bash
export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
aetherhub serve --host 0.0.0.0 --port 18090
```

> Whenever `--host` is bound beyond loopback (`127.0.0.1` / `localhost`), AetherHub automatically enforces `X-AetherHub-Admin-Token` authentication (generating a `0600` random token in `~/.aetherhub/private/admin-token` if `AETHERHUB_ADMIN_TOKEN` is not set).

### Option 2: Windows Zero-Python Portable ZIP

Download from [GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases):
- **`AetherHub-vX.Y.Z-Windows-Standalone.zip` (~21 MB)**: Bundles the official signed Python 3.12 embedded runtime and all desktop dependencies (`pywebview`, `pystray`, `aiohttp`). Extract and double-click `Start-AetherHub.bat` (also includes `aetherhub-mcp.cmd`).
- **`AetherHub-vX.Y.Z-Windows-Lite.zip` (~0.6 MB)**: Minimal archive for machines with Python 3.11+ already installed.

### Option 3: From Source or Docker

```bash
git clone https://github.com/mingzi206-gh/AetherHub.git
cd AetherHub
python -m venv .venv
# Windows: .venv\Scripts\pip install -e ".[desktop]"
# macOS/Linux: .venv/bin/pip install -e ".[kaggle,colab,radeon]"
cd frontend && npm install && npm run build && cd ..
python -B -X utf8 desktop.py up
```

```bash
docker compose up -d --build
```

---

## Zero-F12 Headless Authentication

All 4 cloud GPU platforms support **100% official, cookie-free headless auth**—no desktop browser or DevTools cookie hunting needed in Linux containers or Meta Muse:

| Platform | Official Headless Method | Command |
| :--- | :--- | :--- |
| **AMD Radeon Cloud (48GB)** | **Official RCC Device Link** (cookie-free) | `aetherhub auth radeon` (non-interactive: `--start`, then `--poll <TX_ID>`) |
| **ModelScope (24G / 192G)** | **Official Access Token** (auto-refresh) | Grab token at [modelscope.cn/my/access/token](https://modelscope.cn/my/access/token):<br>`echo "<TOKEN>" \| aetherhub auth modelscope --token-stdin` |
| **Google Colab Pool** | **Official Two-Step OAuth** | `aetherhub auth colab --start` → `aetherhub auth colab --code <CODE>` |
| **Kaggle Dual T4 (30GB)** | **Official Two-Step OAuth** (or `kaggle.json`) | `aetherhub auth kaggle --start` → `--code <CODE>` (or `--key-file kaggle.json`) |

Optional cross-device fallbacks are built in: encrypted `.ahauth` sync bundles (`aetherhub sync-export` / `sync-import`), 5-minute online pairing codes (`aetherhub pair`), and ephemeral remote login windows (`--web --tunnel`).

---

## Connecting AI Agents & Clients

Click **Keys & Routing** in the top bar (or inspect `aetherhub status`) to copy your local Gateway Key (`sk-ah-...`) and model ID.

### Claude Code (Native Anthropic `/v1/messages`)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:18090"
export ANTHROPIC_AUTH_TOKEN="sk-ah-your-gateway-key"
export ANTHROPIC_MODEL="your-model-id"
export ANTHROPIC_SMALL_FAST_MODEL="your-model-id"
claude
```

### OpenAI Codex CLI (Native `/v1/responses`)

```toml
# ~/.codex/config.toml
model_provider = "aetherhub"
model = "your-model-id"

[model_providers.aetherhub]
name = "AetherHub"
base_url = "http://127.0.0.1:18090/v1"
env_key = "AETHERHUB_API_KEY"
wire_api = "responses"
```

### Cursor / Cline / Roo Code / Aider / Cherry Studio (OpenAI `/v1/chat/completions`)

- **Base URL**: `http://127.0.0.1:18090/v1`
- **API Key**: `sk-ah-your-gateway-key`
- **Model ID**: Copy from the Services page or `GET http://127.0.0.1:18090/v1/models`

### Pairing with xAI Grok & Frontier Cloud Models

Run AetherHub alongside frontier endpoints like `https://api.x.ai/v1` in the same agent workflow: see [docs/GROK-WORKFLOW.md](https://github.com/mingzi206-gh/AetherHub/blob/main/docs/GROK-WORKFLOW.md).

---

## Local Stdio MCP Server (`aetherhub-mcp`)

Give **Claude Code**, **Codex CLI**, **Cursor**, **Meta Muse**, or **Antigravity** direct autonomous control over your compute pool via zero-dependency local stdio MCP:

```bash
# Claude Code one-liner
claude mcp add aetherhub -- aetherhub-mcp --url "http://127.0.0.1:18090"
```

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

### MCP Tool Reference (8 Atomic Tools)

| Tool | Purpose | Safety Behavior |
| :--- | :--- | :--- |
| `aetherhub_status` | Query gateway URL, live models, routing aliases, context guard mode, active jobs, and reconciled bridge/cloud health | Read-only · secrets stripped |
| `aetherhub_compute_status` | Inspect local GPU (CUDA / ROCm / Apple Silicon Metal unified memory), Ollama, `llama.cpp`, SSH hosts, and cloud quotas | Read-only · optional `refresh=true` |
| `aetherhub_list_models` | List curated presets, saved HF imports, local Ollama models, and image/video apps | Read-only · keyword `query` filter |
| `aetherhub_inspect_and_plan` | Inspect a catalog ID or HF/ModelScope repo URL and compute optimal GPU, quantization, and VRAM/unified-memory plan | Read-only |
| `aetherhub_deploy` | Asynchronously deploy a model to a chosen compute node (`local-gpu`, `radeon`, `modelscope-nvidia`, `modelscope-amd`, `kaggle`, `colab-t4`, `colab-a100`) | **Paid nodes (`colab-a100`) blocked by default** unless human confirms `allow_paid=true` |
| `aetherhub_job_status` | Poll real-time deployment/teardown stages and recent logs by `job_id` | Read-only |
| `aetherhub_test_tools` | Run a 2-second standard Tool Calling probe on a live text model before routing coding agent loops to it | Read-only |
| `aetherhub_stop_service` | Cleanly stop a running service by `service_id` and auto-release cloud GPU instances to prevent idle billing | Releases remote compute cleanly |

**Built-in MCP Security Invariants**:
1. **Loopback-Only Lock**: `aetherhub-mcp` refuses non-loopback `--url` targets so it cannot act as an SSRF proxy.
2. **Paid-GPU Guardrail**: Any deployment targeting paid CU nodes requires explicit `allow_paid=true` after user confirmation.
3. **Recursive Secret Redaction**: Strips API keys, cookies, CSRF tokens, passwords, and credential patterns (`sk-ah-*`, `hf_*`) from every tool response.

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `aetherhub` / `aetherhub up` | Smart launch (native desktop window on Windows, browser/headless on macOS/Linux) |
| `aetherhub serve [--daemon] [--host] [--port]` | Run the headless HTTP API & `/v1` unified gateway |
| `aetherhub status` | Show running gateway URL, active services, and PID status |
| `aetherhub stop` | Gracefully stop background daemon |
| `aetherhub doctor [--json]` | Diagnose Python runtime, optional SDKs, cloud auth readiness, and print MCP config |
| `aetherhub auth <radeon\|modelscope\|colab\|kaggle>` | Zero-F12 official authentication for each cloud GPU provider |
| `aetherhub pair` | Generate or push a 5-minute single-use cross-device credential pairing code |
| `aetherhub sync-export` / `sync-import` | Export or import PBKDF2 + HMAC-SHA256 encrypted `.ahauth` credential bundles |
| `aetherhub --version` | Print installed AetherHub version |

---

## Development & Verification

```bash
# Full check: Python syntax + TypeScript/Vite build + web/ asset freshness + full unit test suite
python -B -X utf8 verify.py

# Backend syntax & unit tests only
python -B -X utf8 verify.py --skip-frontend
```

## License & Community

Licensed under the [Apache License 2.0](https://github.com/mingzi206-gh/AetherHub/blob/main/LICENSE). See [NOTICE](https://github.com/mingzi206-gh/AetherHub/blob/main/NOTICE), [SECURITY.md](https://github.com/mingzi206-gh/AetherHub/blob/main/SECURITY.md), and [CONTRIBUTING.md](https://github.com/mingzi206-gh/AetherHub/blob/main/CONTRIBUTING.md).
