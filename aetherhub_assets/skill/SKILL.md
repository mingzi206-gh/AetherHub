---
name: aetherhub
description: >-
  Orchestrate local GPUs (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal, Ollama),
  self-hosted SSH Linux hosts, and free/paid cloud GPUs (ModelScope AMD 192GB,
  AMD Radeon Cloud 48GB, Kaggle Dual T4 30GB, ModelScope NVIDIA 24GB, Google
  Colab Free T4 & Pro/Pro+) through AetherHub's local MCP server and unified
  /v1 gateway. Use when deploying open-source LLMs/VLMs/image/video models,
  checking GPU quotas, running offloaded inference on free cloud GPUs, setting
  up headless cloud auth, or stopping cloud GPUs cleanly.
---

# AetherHub Compute & Model Orchestrator

Use AetherHub to inspect your compute pool, deploy open-weight models on free cloud or local GPUs, offload inference subtasks, and tear down remote instances safely.

## Core Operating Rules

0. **Zero-Friction Onboarding right after install (Agent Auth Concierge)**:
   - Right after installing AetherHub (`aetherhub agent install ...`) or whenever `aetherhub_compute_status` shows 0 authenticated cloud GPU providers, proactively call `aetherhub_auth_flow(action="discover")` first to auto-reuse any existing local credentials and list missing free cloud pools (`radeon` 48G, `colab` 15G, `kaggle` 30G, `modelscope` 192G+24G).
   - Offer to sign in for the user one provider at a time via `aetherhub_auth_flow(provider=..., action="start", open_browser=true)` and poll via `action="poll"` until authenticated:
     - **Radeon 48G**: Opens official AMD device-link page -> user clicks Approve once -> `poll` finishes automatically.
     - **Colab 15G/Pro+ & Kaggle 30G**: On desktop, opens official RFC 8252 `http://localhost` loopback OAuth -> user clicks Allow once (zero code copy-paste!) -> `poll` finishes automatically. On headless/Muse, degrades cleanly to `auth_url` + `action="complete"`.
     - **ModelScope 192G/24G**: On desktop, opens the strictly-loopback `127.0.0.1` setup vault page (auto-submits pasted Access Token for permanent auto-refresh, OR 1-click Desktop QR login window) -> `poll` finishes automatically.
1. **Always inspect before deploying**:
   - Call `aetherhub_status` to check already-running models, active deployments, and gateway health. Reuse a warm, compatible service when one is already online.
   - Call `aetherhub_compute_status` (pass `refresh=true` if stale) to see local GPU/Apple Silicon Metal memory, Ollama models, SSH hosts, Radeon Cloud remaining credits (`radeon_credits`), and cloud login/quota/pool status.
2. **Free & local compute first — never spend paid CU silently**:
   - Prefer `local-gpu`, SSH hosts, or free cloud nodes (`modelscope-amd` 192G, `radeon` 48G, `kaggle` Dual T4 30G, `modelscope-nvidia` 24G, `colab-t4` 15G) before paid Colab tiers (`colab-a100`, `colab-g4`, `colab-h100`, `colab-l4`).
   - All paid Colab MCP operations (`aetherhub_deploy`, `aetherhub_compute_acquire`, paid `adopt`/`lease`/`allocate`, and paid Colab `cloud_task` submit) are blocked by default unless the host explicitly sets `AETHERHUB_MCP_ALLOW_PAID=1`. **Even when enabled, only pass `allow_paid=true` after explicit user confirmation** in the current conversation.
3. **Plan exact VRAM & quantization first**:
   - Call `aetherhub_inspect_and_plan` with a catalog model ID (from `aetherhub_list_models`) or any Hugging Face / ModelScope repo URL.
   - For coding agents (Claude Code, Codex CLI, Cursor, OpenClaw), aim for `context >= 65536` when VRAM allows, and verify tool support with `aetherhub_test_tools` once deployed.
4. **Radeon Cloud 48GB is hands-free**:
   - Do not ask the user to manually spam or babysit Radeon Cloud launches. Submitting `aetherhub_deploy(model=..., machine="radeon")` automatically joins AMD's official queue and keeps requeueing in the background until a 48GB GPU lands or the user cancels.
5. **Never ask for raw passwords, cookies, or API tokens in chat (OAuth & storage transparency)**:
   - Always use `aetherhub_auth_flow` (`discover` / `start` / `poll`) across all 4 providers (`radeon`, `colab`, `kaggle`, `modelscope`) so credentials go straight from the user's browser to `127.0.0.1` or official OAuth endpoints and never touch chat transcripts.
   - For **ModelScope** headless login, recommend the official personal-center **AccessToken** (`echo "<TOKEN>" | aetherhub auth modelscope --token-stdin` — no slider CAPTCHA, auto-refreshes expired sessions) and remind users to respect ModelScope platform Terms of Service and stop idle instances.
   - **Colab & Kaggle OAuth transparency**: Colab requests official `profile`, `email`, `colaboratory`, and app-scoped `drive.file` (model cache only); Kaggle requests official SDK scope `resources.admin:*` (quota/notebook/cancel). All credentials are stored strictly locally (Windows DPAPI or local authenticated encryption / `0600` files) and are never uploaded to third-party servers.
   - In headless SSH / Meta Muse sandboxes where no local browser can open, use the safe remote OAuth link (`action="complete"`), encrypted `aetherhub pair`, or stdin CLI (`echo "<TOKEN>" | aetherhub auth modelscope --token-stdin` / `aetherhub auth kaggle --start`).
6. **Track jobs & stop cloud GPUs when finished**:
   - Poll `aetherhub_job_status(job_id=...)` to monitor download/startup progress. If `manual_boot_hint` is returned (e.g., ModelScope console needs a one-time Start click), share the `boot_url` with the user and continue polling once they confirm.
   - For offloaded batch subtasks (summarization, extraction, private code analysis, creative drafts), call `aetherhub_infer` directly against a live deployed model.
   - Always call `aetherhub_stop_service(service_id=...)` when a temporary cloud GPU job finishes so credits/CU are never wasted.
7. **Run heavy scripts & batch downloads detached — never hit 30s silent disconnects**:
   - For custom scripts, video/image pipelines (e.g., Wan 2.2 / ComfyUI), or large model/shard downloads on Colab or SSH GPUs, always use `aetherhub_cloud_task(action="submit", ...)` instead of synchronous foreground `colab exec`.
   - Pass `inject_tokens=["hf"]` to inject `HF_TOKEN` server-side from AetherHub's encrypted vault (never put raw tokens in chat), `artifact_dir` + `artifact_glob` to track finished outputs atomically, and call `aetherhub_cloud_task(action="pull", task_id=..., dest_dir=...)` to incrementally pull finished files even after restarts or `/handoff`.
   - Remote scripts automatically receive `AETHERHUB_GPU_NAME`, `AETHERHUB_VRAM_GB`, `AETHERHUB_RAM_GB`, `AETHERHUB_PRECISION_TIER` (`bf16_full` / `bf16_offload` / `fp8_layerwise` / `low_vram`), and `AETHERHUB_PROGRESS_FILE`.
8. **Adopt browser-opened Colab GPUs with Warm Lease v2 & anti-churn protection**:
   - Call `aetherhub_colab_runtimes(action="list")` to see ALL live runtimes across bound Google accounts (including browser-opened A100/G4/H100/L4), flag idle high-burn GPUs, and check per-account `account_churn` risk (`elevated` / `cooldown`) to avoid triggering Colab T4 downgrade jail.
   - Use `action="adopt"` or `action="lease"` with `sliding_idle_minutes` (e.g., `20` for post-batch QA & fast warm re-rolls) + `hard_ttl_minutes` (e.g., `105` absolute dead-man's switch ceiling) + `owner_project`, or `action="unassign"` to immediately destroy an unused runtime and stop CU billing.
9. **Capability-driven GPU acquisition (`aetherhub_compute_acquire` / `aetherhub acquire`) & adaptive precision**:
   - Request compute by VRAM/RAM capability instead of hardcoding a single GPU model: call `aetherhub_compute_acquire(min_vram_gb=24, exclude_accelerators=["T4"], sliding_idle_minutes=20, hard_ttl_minutes=105, owner_project=...)` (or CLI `aetherhub acquire --min-vram 24 --exclude T4 --json`).
   - Warm compatible GPUs are reused first (0s cold start, zero churn), followed by free cloud/local pools; paid Colab tiers require `AETHERHUB_MCP_ALLOW_PAID=1` + explicit `allow_paid=true`. If paid Colab returns `status="browser_acquire_required"`, guide the user to `colab_url` with `recommended_account` and then `adopt` instead of spamming CLI assigns.
   - Remote scripts automatically receive `AETHERHUB_PRECISION_TIER` derived from live VRAM so workloads adapt cleanly across cards: `bf16_full` (`>= 75 GB`), `bf16_offload` (`36–74 GB`), `fp8_layerwise` (`20–35 GB`), `low_vram` (`< 20 GB`).

## Quick CLI Reference

- Check install, auth status, and MCP readiness: `aetherhub doctor --json`
- Start/stop background daemon: `aetherhub serve --daemon --port 18090` / `aetherhub stop`
- Capability-driven GPU acquisition (warm reuse + free-first ladder + Warm Lease v2):
  - `aetherhub acquire --min-vram 24 --exclude T4 --sliding-idle 20 --hard-ttl 105 --project <name> --json`
- Manage browser & CLI Colab runtimes (scan / adopt / countdown lease / unassign):
  - `aetherhub colab list` · `aetherhub colab adopt --sliding-idle 20 --hard-ttl 105 --project <name>` · `aetherhub colab unassign`
- Submit, poll & incrementally pull detached cloud tasks with `aria2c` prefetch:
  - `aetherhub task submit --cmd "..." [--inject-tokens hf] [--artifact-dir /content/out --pull-dir ./out]` · `aetherhub task status <task_id>` · `aetherhub task pull <task_id>`
- Zero-config launch for coding CLIs against your deployed model:
  - `aetherhub run claude [--model <id>]`
  - `aetherhub run codex [--model <id>]`
- Register AetherHub MCP + Skill in local agents:
  - `aetherhub agent install <antigravity|claude|codex|cursor|all>`
