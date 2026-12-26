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

1. **Always inspect before deploying**:
   - Call `aetherhub_status` to check already-running models, active deployments, and gateway health. Reuse a warm, compatible service when one is already online.
   - Call `aetherhub_compute_status` (pass `refresh=true` if stale) to see local GPU/Apple Silicon Metal memory, Ollama models, SSH hosts, and cloud login/quota/pool status.
2. **Free & local compute first — never spend paid CU silently**:
   - Prefer `local-gpu`, SSH hosts, or free cloud nodes (`modelscope-amd` 192G, `radeon` 48G, `kaggle` Dual T4 30G, `modelscope-nvidia` 24G, `colab-t4` 15G) before paid `colab-a100`.
   - `aetherhub_deploy` blocks paid nodes (`colab-a100`) by default. **Only pass `allow_paid=true` after explicit user confirmation** in the current conversation.
3. **Plan exact VRAM & quantization first**:
   - Call `aetherhub_inspect_and_plan` with a catalog model ID (from `aetherhub_list_models`) or any Hugging Face / ModelScope repo URL.
   - For coding agents (Claude Code, Codex CLI, Cursor, OpenClaw), aim for `context >= 65536` when VRAM allows, and verify tool support with `aetherhub_test_tools` once deployed.
4. **Radeon Cloud 48GB is hands-free**:
   - Do not ask the user to manually spam or babysit Radeon Cloud launches. Submitting `aetherhub_deploy(model=..., machine="radeon")` automatically joins AMD's official queue and keeps requeueing in the background until a 48GB GPU lands or the user cancels.
5. **Never ask for raw passwords, cookies, or API tokens in chat**:
   - Use `aetherhub_auth_flow` for official zero-F12 device-link / OAuth sign-in (`radeon`, `colab`).
   - For `modelscope` or `kaggle`, instruct the user to run the official stdin/CLI command in their terminal (`echo "<TOKEN>" | aetherhub auth modelscope --token-stdin` or `aetherhub auth kaggle --start`) so secrets never enter chat transcripts.
6. **Track jobs & stop cloud GPUs when finished**:
   - Poll `aetherhub_job_status(job_id=...)` to monitor download/startup progress. If `manual_boot_hint` is returned (e.g., ModelScope console needs a one-time Start click), share the `boot_url` with the user and continue polling once they confirm.
   - For offloaded batch subtasks (summarization, extraction, private code analysis, creative drafts), call `aetherhub_infer` directly against a live deployed model.
   - Always call `aetherhub_stop_service(service_id=...)` when a temporary cloud GPU job finishes so credits/CU are never wasted.
7. **Run heavy scripts & downloads detached — never hit 30s silent disconnects**:
   - For custom scripts, video/image pipelines (e.g., Wan 2.2), or large model/shard downloads on Colab or SSH GPUs, always use `aetherhub_cloud_task(action="submit", ...)` instead of synchronous foreground `colab exec`.
   - Preflight `downloads` automatically use `aria2c -x16 -s16` with resume and Google Drive cache (when mounted), write a 10s heartbeat `status.json`, and return compact log tails via `aetherhub_cloud_task(action="status", task_id=...)`.
8. **Adopt browser-opened Colab GPUs & stop idle CU burn**:
   - Call `aetherhub_colab_runtimes(action="list")` to see ALL live runtimes across bound Google accounts (including browser-opened A100/G4/H100 not launched by AetherHub) and spot high-burn idle GPUs.
   - Use `action="adopt"` or `action="lease"` with `reserve_minutes` (e.g., `30`, plus `owner_project`) to hold a GPU for cross-project handoff with automatic expiry/idle unassign, or `action="unassign"` to immediately destroy an unused runtime and stop CU billing.

## Quick CLI Reference

- Check install, auth status, and MCP readiness: `aetherhub doctor --json`
- Start/stop background daemon: `aetherhub serve --daemon --port 18090` / `aetherhub stop`
- Manage browser & CLI Colab runtimes (scan / adopt / countdown lease / unassign):
  - `aetherhub colab list` · `aetherhub colab adopt --reserve-minutes 30 --project <name>` · `aetherhub colab unassign`
- Submit & poll detached cloud tasks with `aria2c` prefetch:
  - `aetherhub task submit --cmd "..." [--download <url>] [--reserve-minutes 30]` · `aetherhub task status <task_id>`
- Zero-config launch for coding CLIs against your deployed model:
  - `aetherhub run claude [--model <id>]`
  - `aetherhub run codex [--model <id>]`
- Register AetherHub MCP + Skill in local agents:
  - `aetherhub agent install <antigravity|claude|codex|cursor|all>`
