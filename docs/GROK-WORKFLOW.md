# Hybrid xAI Grok + Self-Hosted GPU Workflow

This guide documents how to pair **AetherHub** (`http://127.0.0.1:18090/v1` + `aetherhub-mcp`) alongside **xAI's API** (`https://api.x.ai/v1`) in multi-model coding and agent workflows.

> **Architecture boundary**: AetherHub's built-in `/v1` gateway serves open-weight models deployed on your own compute pool (local CUDA/ROCm/Apple Silicon Metal/Ollama, SSH Linux GPUs, AMD Radeon Cloud 48G, ModelScope 24G/192G, Google Colab, and Kaggle). It does not proxy third-party commercial cloud APIs. Instead, because both xAI (`https://api.x.ai/v1`) and AetherHub (`http://127.0.0.1:18090/v1`) implement the standard OpenAI `/v1/chat/completions` and `/v1/responses` contracts, coding agents and SDKs can switch between them with zero adapter glue.

## 1. Verified Unified Gateway Surface

Running `aetherhub up` or `aetherhub serve --daemon --port 18090` exposes the following endpoints on loopback (`routes/gateway_v1.py`, `routes/responses_compat.py`, `routes/anthropic_compat.py`):

| Protocol / Capability | Endpoints | Notes |
| :--- | :--- | :--- |
| **OpenAI Chat & Models** | `GET /v1/models`, `POST /v1/chat/completions` | Master Key or per-deployment Scoped Key (`Authorization: Bearer <key>` or `x-api-key: <key>`), routing aliases, and failover on upstream `502`/`503`/`504`/`522`/`524`/`530`. |
| **OpenAI Responses** | `POST /v1/responses` | Translates `instructions`, `input`, `tools`, `function_call`/`function_call_output`, and `reasoning` over deployed models for Codex CLI and OpenAI SDK agents. |
| **Anthropic Messages** | `POST /v1/messages`, `POST /v1/messages/count_tokens` | Native compatibility for Claude Code and Anthropic SDK clients. |
| **Multimodal & Retrieval** | `POST /v1/embeddings`, `POST /v1/rerank`, `POST /v1/images/generations`, `POST /v1/images/edits`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`, `POST /v1/videos/generations`, `GET /v1/videos/{job_id}` | Unified access to deployed embedding, rerank, Diffusers/ComfyUI, Whisper/TTS, and video services. |

Agent traffic passing through `/v1` is protected by `routes/context_guard.py`:
- Configurable `context_guard_mode` (`safe`, `clamp_only`, or `off`) with dynamic `max_tokens` clamping, tool-schema compaction under context pressure, and historical tool-output folding (surfaced via the `X-AetherHub-Context-Guard` response header).
- `StreamLoopGuard` repetition detection to break stuck streaming loops on smaller open-weight models.
- 2-second Tool Calling probe (`POST /api/services/test-tools` or `aetherhub_test_tools`) to verify an open model before routing agent loops to it.

## 2. Dual-Endpoint Setup: xAI Cloud Frontier + AetherHub Local / Cloud GPUs

Keep frontier reasoning and architecture reviews on **xAI (`https://api.x.ai/v1`)** while offloading high-volume edits, embeddings/rerank, multimodal generation, or private local repositories to open-weight models served by **AetherHub (`http://127.0.0.1:18090/v1`)**.

### Python OpenAI SDK (Shared Client Pattern)

```python
import os
from openai import OpenAI

# Cloud frontier endpoint (xAI)
grok = OpenAI(
    api_key=os.environ["XAI_API_KEY"],
    base_url="https://api.x.ai/v1",
)

# Self-hosted / cloud-GPU open-weight endpoint (AetherHub)
local_pool = OpenAI(
    api_key=os.environ["AETHERHUB_API_KEY"],
    base_url="http://127.0.0.1:18090/v1",
)

# Example: high-volume open-weight call against AetherHub via /v1/responses
resp = local_pool.responses.create(
    model="your-aetherhub-model-id",
    input="Summarize the test failures in logs/pytest.txt.",
)
print(resp.output_text)
```

### Multi-Provider Codex CLI Configuration (`~/.codex/config.toml`)

Define both providers side-by-side and switch with `--profile` or `model_provider`:

```toml
model_provider = "xai"
model = "grok-4"

[model_providers.xai]
name = "xAI"
base_url = "https://api.x.ai/v1"
env_key = "XAI_API_KEY"
wire_api = "responses"

[model_providers.aetherhub]
name = "AetherHub"
base_url = "http://127.0.0.1:18090/v1"
env_key = "AETHERHUB_API_KEY"
wire_api = "responses"
```

## 3. Controlling Local & Cloud GPUs from a Grok Agent via `aetherhub-mcp`

Any MCP-capable coding agent running Grok models (such as **OpenCode**, **Cursor**, **Codex CLI**, or a custom local MCP host) can attach AetherHub's zero-dependency local stdio MCP server (`mcp_server.py`):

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

Verified tools and safety boundaries in `mcp_server.py`:

1. **Compute & Quota Discovery**: `aetherhub_status`, `aetherhub_compute_status` (including Apple Silicon `unified_memory` and `system_ram_gib` telemetry), `aetherhub_list_models`, and `aetherhub_inspect_and_plan` (VRAM and unified-memory budget planning for catalog IDs or Hugging Face / ModelScope URLs).
2. **Lifecycle & Readiness**: `aetherhub_deploy`, `aetherhub_job_status`, `aetherhub_test_tools` (2-second Tool Calling probe), and `aetherhub_stop_service` (clean shutdown and cloud GPU release).
3. **Loopback Lock**: `validate_loopback_url` restricts `aetherhub-mcp` strictly to `http://127.0.0.1:<port>` or `http://localhost:<port>` so it cannot act as an SSRF proxy.
4. **Paid-GPU Guardrail**: Paid nodes (`colab-a100`) are blocked by default until the human explicitly confirms and passes `allow_paid=true`.
5. **Recursive Secret Redaction**: `redact_secrets` strips sensitive keys (`api_key`, `gateway_key`, `cookie`, `token`, `secret`, `password`, `csrf`) and masks credential patterns before returning tool responses to the model.
