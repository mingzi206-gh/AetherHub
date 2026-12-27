<div align="center">

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/logo.png" alt="AetherHub Logo" width="88" height="88" />

# AetherHub

**Run any open-source AI model on free cloud GPUs (up to 192 GB VRAM) or your own GPU — one command, ready for Claude Code, Codex, Cursor, and chat.**

[![PyPI version](https://img.shields.io/pypi/v/aetherhub?color=111113&label=PyPI)](https://pypi.org/project/aetherhub/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/aetherhub/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981.svg)](https://github.com/mingzi206-gh/AetherHub/blob/main/LICENSE)
[![CI](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml/badge.svg)](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml)

**English** | [简体中文](https://github.com/mingzi206-gh/AetherHub/blob/main/README_ZH.md) · [Releases](https://github.com/mingzi206-gh/AetherHub/releases) · [Architecture](https://github.com/mingzi206-gh/AetherHub/blob/main/ARCHITECTURE.md)

<br/>

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-deploy-en.png" alt="AetherHub Deploy Model workspace" width="100%" />

<sub>Runs as a native desktop app, web UI, or headless CLI. Defaults to English with a one-click <code>EN / 中文</code> toggle in the sidebar.</sub>

</div>

---

## What Does AetherHub Do?

- **Turn Free Cloud GPUs & Your Own Hardware Into One Pool**: Combine free cloud GPUs (**ModelScope 192 GB**, **Radeon Cloud 48 GB**, **Kaggle Dual T4 30 GB**, **ModelScope 24 GB**, **Colab Free T4 15 GB**), optional Colab Pro/Pro+, Apple Silicon Mac, local NVIDIA/AMD GPUs, and SSH servers in one place.
- **Zero-Friction Auth Concierge**: Guided local loopback OAuth for Colab & Kaggle, official device link for Radeon Cloud, and a loopback-only `127.0.0.1` setup vault for ModelScope — zero cookies or tokens pasted into AI chat.
- **Anti-Fragile Cloud Fabric (Warm Lease v2 & Capability-Driven `acquire`)**: Request GPUs by capability (`aetherhub acquire --min-vram 24 --exclude T4`) with warm reuse first, anti-churn cooldown protection, sliding-idle + hard-TTL dead-man's-switch leases, detached tasks with incremental artifact pull, and auto-injected `AETHERHUB_PRECISION_TIER`.
- **Deploy Any Model in One Click**: Pick a built-in preset, paste any Hugging Face or ModelScope link, or choose a local `.gguf` file. AetherHub automatically recommends the right quantization, context length, and best available free GPU.
- **One Local Endpoint for Every AI Tool**: Exposes a single `http://127.0.0.1:18090/v1` gateway (OpenAI + Anthropic + Responses + Embeddings/Images/Audio) plus a local **MCP server** (`aetherhub-mcp`), so **Claude Code**, **Codex CLI**, **Cursor**, **Meta Muse**, and **Cherry Studio** work out of the box.

---

## Get Started in 3 Steps

### Step 1 · Launch AetherHub

```bash
# macOS / Linux / Windows / Meta Muse (no git clone needed)
uvx aetherhub
```

- **Windows no-Python option**: Download `AetherHub-*-Windows-Standalone.zip` (~21 MB) from [GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases), unzip, and double-click `Start-AetherHub.bat`.
- **Persistent install**: `pip install aetherhub` then run `aetherhub up`.

<details>
<summary>More install options (Windows tray, cloud SDKs, headless server, Docker, source)</summary>

```bash
# Windows native desktop window + system tray
pip install "aetherhub[desktop]" && aetherhub up

# Include optional cloud SDKs (Kaggle, Colab, AMD Radeon)
pip install "aetherhub[kaggle,colab,radeon]"

# Headless background daemon (Linux / Meta Muse / WSL)
aetherhub serve --daemon --port 18090
aetherhub status
aetherhub stop

# Remote server access (requires an admin token when binding 0.0.0.0)
export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
aetherhub serve --host 0.0.0.0 --port 18090

# Docker Compose
docker compose up -d --build
```

</details>

### Step 2 · Connect a GPU (Local or Free Cloud)

- **Have a local GPU or Apple Silicon Mac?** No sign-in required — go straight to **Deploy Model** and select **Local GGUF** or your local **Ollama** models.
- **No GPU at home?** Open **Compute Nodes** and sign in to any free cloud GPU (all 4 cloud platforms also support official cookie-free CLI login in headless Linux / Meta Muse):

| Free Cloud GPU | VRAM | One-Line Login (Headless / CLI) |
| :--- | :--- | :--- |
| **ModelScope AMD** | **192 GB** | `echo "<TOKEN>" \| aetherhub auth modelscope --token-stdin` ([get token](https://modelscope.cn/my/access/token)) |
| **AMD Radeon Cloud** | **48 GB** | `aetherhub auth radeon` *(official device link; auto-queues if pool is busy)* |
| **Kaggle** | **30 GB** (2×T4) | `aetherhub auth kaggle --start` *(or `--key-file kaggle.json`)* |
| **ModelScope NVIDIA** | **24 GB** | Same ModelScope token above *(runs both LLMs and ComfyUI image generation)* |
| **Google Colab Free** | **15 GB** (T4) | `aetherhub auth colab --start` *(also supports Pro/Pro+ up to 96 GB with idle auto-release)* |

<sub>Also supports **macOS Apple Silicon (Metal)**, **Local CUDA / ROCm / Ollama**, and **Self-Hosted SSH Linux GPUs**.</sub>

#### Authentication, OAuth Scopes & Privacy

- **ModelScope headless sign-in**: Prefer your official personal center **AccessToken** ([modelscope.cn/my/access/token](https://modelscope.cn/my/access/token)) via `aetherhub auth modelscope --token-stdin` (no slider CAPTCHA, automatic session refresh). Free ModelScope DSW/Notebook GPUs remain subject to ModelScope's Terms of Service and fair-use rules — stop idle instances promptly.
- **Colab & Kaggle local OAuth**: Both use the official installed-app OAuth 2.0 PKCE flows (`google-colab-cli` / `kaggle` SDK) via local `http://localhost` loopback callbacks (or one-time verification code in headless mode):
  - **Google Colab** requests `profile`, `email`, `colaboratory` (quota/runtime management & inference proxy), and `drive.file` (scoped only to app-created model cache files, never full Drive access).
  - **Kaggle** requests `resources.admin:*` (the official Kaggle SDK scope required to check GPU quota, launch/poll notebooks, and cancel sessions).
- **Local-only encrypted storage**: All tokens and sessions stay strictly on your machine (Windows DPAPI on Windows; authenticated local encryption / `0600` private files under `~/.aetherhub/private/`, `~/.config/colab-cli/`, and `~/.kaggle/` on Linux/macOS). Credentials are never uploaded to third-party servers and are redacted from MCP outputs. Paid Colab actions via MCP stay locked unless you explicitly set `AETHERHUB_MCP_ALLOW_PAID=1` on the host.

### Step 3 · Deploy a Model & Connect Your AI App

1. Click **+ Deploy Model**, pick a preset or paste any Hugging Face / ModelScope link, and click **Deploy Now**.
2. Once ready, click **Keys & Routing** to copy your API key (`sk-ah-...`) and model ID, then plug it into your favorite tool:

**Claude Code** (one command — zero env-var copy-paste)
```bash
aetherhub run claude
```

**OpenAI Codex CLI** (one command — zero `config.toml` editing)
```bash
aetherhub run codex
```

**Cursor / Cline / Roo Code / Cherry Studio / Open WebUI**
- **API Type**: OpenAI Compatible · **Base URL**: `http://127.0.0.1:18090/v1` · **API Key**: `sk-ah-...`

**Auto-Connect MCP + Skill to Antigravity / Claude Code / Codex / Cursor**
```bash
# Registers local MCP server + cross-agent SKILL.md (and Antigravity plugin) in one command
aetherhub agent install all
```
<sub>Works with Antigravity, Claude Code, Codex CLI, Cursor, and Meta Muse. Auto-starts AetherHub on demand; paid GPUs are blocked by default unless you explicitly confirm.</sub>

---

## Interface Preview

<table>
  <tr>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-compute-en.png" alt="AetherHub Compute Nodes" />
      <p align="center"><sub><b>Compute Nodes</b> — Connect local GPUs, SSH hosts, and 5 cloud platforms</sub></p>
    </td>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-models-en.png" alt="AetherHub Model Library" />
      <p align="center"><sub><b>Model Library</b> — Curated LLMs, MoE, Image/Video presets, or paste any repo URL</sub></p>
    </td>
  </tr>
</table>

---

## How It Works

```text
  Claude Code · Codex CLI · Cursor · Meta Muse · Cherry Studio
                           │
        OpenAI / Anthropic / Responses (/v1)  &  Local MCP
                           ▼
             ┌────────────────────────────┐
             │   AetherHub (:18090)       │
             │   Context Guard & Router   │
             └─────────────┬──────────────┘
                           │
      llama.cpp · Strata · vLLM · ComfyUI / Diffusers · Whisper
                           ▼
    Free Cloud GPUs (up to 192 GB) · Local GPU / Mac · SSH Linux
```

---

## Reference (Expand as Needed)

<details>
<summary><b>CLI Commands & Cross-Device Auth Sync</b></summary>

| Command | What It Does |
| :--- | :--- |
| `aetherhub` / `aetherhub up` | Start AetherHub (desktop window on Windows, web/headless on macOS & Linux) |
| `aetherhub serve [--daemon] [--port 18090]` | Run headless gateway & API server |
| `aetherhub status` / `aetherhub stop` | Check running status / stop background daemon |
| `aetherhub doctor` | Check environment, cloud auth status, version update notice, and print ready-to-paste MCP config |
| `aetherhub upgrade [--check] [--force] [--json]` | Check for newer releases or safely upgrade (`uv tool` / `pip`), refusing mid-workload unless `--force` |
| `aetherhub auth <modelscope\|radeon\|colab\|kaggle>` | Sign in to cloud GPU providers without browser DevTools |
| `aetherhub agent install <antigravity\|claude\|codex\|cursor\|all>` | Install local MCP server, cross-agent `SKILL.md`, and Antigravity plugin automatically |
| `aetherhub run <claude\|codex> [--model <id>]` | Launch Claude Code or Codex CLI against your deployed model with zero manual config |
| `aetherhub acquire [--min-vram 24] [--exclude T4] [--allow-paid] [--json]` | Capability-driven GPU acquisition (warm reuse first, free-first ladder, Warm Lease v2 & anti-churn guard) |
| `aetherhub colab <list\|adopt\|lease\|unassign>` | Discover browser-opened Colab GPUs, adopt with sliding-idle + hard-TTL Warm Lease v2, or stop CU burn |
| `aetherhub task <submit\|status\|pull\|list\|cancel>` | Run detached cloud scripts, `aria2c -x16 -s16` downloads, server-side token injection & incremental artifact pull |
| `aetherhub pair` / `sync-export` / `sync-import` | Sync credentials securely between desktop and headless Linux / Meta Muse |

</details>

<details>
<summary><b>MCP Tools & Safety Guardrails (13 Tools)</b></summary>

| Tool | Purpose |
| :--- | :--- |
| `aetherhub_status` | Check gateway URL, live models, routing aliases, and active deployments |
| `aetherhub_compute_status` | Check local GPU / Apple Silicon / SSH / cloud login and remaining quotas |
| `aetherhub_compute_acquire` | Acquire or reuse a GPU by VRAM/RAM capability & hardware ladder with Warm Lease v2 *(paid tiers require `AETHERHUB_MCP_ALLOW_PAID=1` + `allow_paid=true`)* |
| `aetherhub_list_models` | Search built-in, imported, local Ollama, and image/video models |
| `aetherhub_inspect_and_plan` | Inspect any model ID or HF/ModelScope URL and recommend best GPU & VRAM plan |
| `aetherhub_deploy` | Deploy a model asynchronously *(paid GPUs blocked unless `AETHERHUB_MCP_ALLOW_PAID=1` and `allow_paid=true`)* |
| `aetherhub_job_status` | Poll deployment progress and live logs |
| `aetherhub_test_tools` | Run a 2-second Tool Calling health check before connecting coding agents |
| `aetherhub_infer` | Offload a text/coding/summarization subtask directly to a live deployed model |
| `aetherhub_auth_flow` | Run zero-friction Auth Concierge (`discover` / loopback OAuth / RCC device link / `127.0.0.1` vault) without secrets in chat |
| `aetherhub_colab_runtimes` | Scan all bound Colab runtimes (including browser GPUs), adopt with Warm Lease v2 (`sliding_idle_minutes` + `hard_ttl_minutes`), or unassign to stop CU burn |
| `aetherhub_cloud_task` | Submit/poll/pull/cancel detached scripts, server-side token injection & incremental artifact downloads on Colab/SSH |
| `aetherhub_stop_service` | Stop a running service and release its cloud GPU to prevent idle billing |

**Built-in safety**: Loopback-only target lock (`127.0.0.1` / `localhost`), host-enforced paid-GPU guardrail (`AETHERHUB_MCP_ALLOW_PAID=1`), and automatic secret redaction on every tool response and error.

</details>

<details>
<summary><b>More Guides & Development</b></summary>

- [Architecture Overview](https://github.com/mingzi206-gh/AetherHub/blob/main/ARCHITECTURE.md)
- [Pairing with xAI Grok & Multi-Provider Agents](https://github.com/mingzi206-gh/AetherHub/blob/main/docs/GROK-WORKFLOW.md)
- [Contributing](https://github.com/mingzi206-gh/AetherHub/blob/main/CONTRIBUTING.md) · [Security Policy](https://github.com/mingzi206-gh/AetherHub/blob/main/SECURITY.md)

Run the full local verification suite:
```bash
python -B -X utf8 verify.py
```

</details>

---

UI/UX theme & shell redesign originally contributed by [@vspcoderz](https://github.com/vspcoderz) ([vspcoderz.tech](https://vspcoderz.tech)).

Licensed under the [Apache License 2.0](https://github.com/mingzi206-gh/AetherHub/blob/main/LICENSE) ([NOTICE](https://github.com/mingzi206-gh/AetherHub/blob/main/NOTICE)).
