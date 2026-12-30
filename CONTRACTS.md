# AetherHub v2 · API 契约

本机控制面默认监听 `http://127.0.0.1:18090`；所有非 `GET/HEAD` 的 `/api/*` 请求须带本机 `Origin` 与 `X-Workbench-Token`。

## 控制面接口

- `GET /api/state`：`version: 4`，返回 `csrf`、`gateway`（`base_url`、`active_count`、`models`、`settings` 含可选 `auto_requeue_radeon` / `radeon_min_credits_floor`、`lifecycle` 含可选 `remote_status`）、`local`（本机 GPU / Ollama / llama-server 实时快照）、`release`（`machines`、`batches`、`services`）、`health`（各服务附加可选 `remote_status`、`bridge_alive`、`credits_remaining`、`reconciled_at`、`reclaim_reason`）、`alerts`（Radeon 实例回收/授权失效/自动重排结构化告警列表）、`jobs`、`latest_job`、`catalog`、`status_probes_paused`。
- `GET /api/events`：SSE 实时推送任务进度、状态变更、健康刷新与结构化告警事件（`event: update`，`data.type` 含 `state` / `release` / `health` / `job` / `alert`）。
- `GET /api/compute/status[?refresh=1]`：读取或刷新全部算力节点状态（含 `local-gpu` 及云端平台）。
- `GET /api/compute/telemetry?target=<id>[&samples=1..10][&fresh=1]` / `DELETE /api/compute/telemetry[?target=<id>]`：按需只读采集指定在线节点（`local-gpu`、`modelscope-amd`、`modelscope-nvidia`、`radeon`、`ssh:<id>`）的 GPU 利用率、显存、温度/功耗、CPU、系统内存与脱敏活跃进程快照（无后台定时轮询，不启动已关机实例）；`DELETE`（及服务退出 `cleanup_ctx`）立即释放对应的远端复用作探针终端会话。
- `POST /api/compute/pause`：热切换云端状态自动探测暂停开关。
- `POST /api/compute/local`：保存本机 Ollama / `llama-server` 引擎设置并立即重扫。
- `POST /api/compute/login/{modelscope|kaggle|radeon}`：触发对应平台登录/导入流程。
- `POST /api/compute/ssh` / `DELETE /api/compute/ssh/{id}`：检测并增删自有 Linux NVIDIA SSH 机器。
- `POST /api/hf/inspect`：解析 Hugging Face / 魔搭仓库单文件与多分片 GGUF、固定 40 位 revision、64 位 SHA256、架构元数据与可选伴随文件（`mmproj` / `mtp`）。
- `POST /api/deploy/plan`：结合模型架构（精确 KV 与 MoE 识别）与实时算力节点快照，计算一键最优 GPU、量化版本与上下文方案。
- `POST /api/models/custom` / `POST /api/models/custom/delete`：收藏或删除自定义 Hugging Face 模型。
- `POST /api/deployments` / `retry` / `withdraw` / `dismiss`：提交（1–24 项并行）、重试、撤销或清除部署行。
- `POST /api/services/connection` / `stop` / `dismiss` / `chat`：获取单模型凭据、安全停机、本地强制清理失联（502/530）服务记录，或内置流式试聊（支持纯文本与多模态 `image_url` 及 TTFT / tok/s 指标）。
- `POST /api/gateway/key` / `rotate`：读取或轮换统一网关 Master API Key。
- `POST /api/gateway/aliases` / `DELETE /api/gateway/aliases/{alias}`：绑定或删除网关路由别名（支持单目标或逗号分隔的多目标优先级回退链，自动按健康探针、退场排空状态、上下文长度、多模态视觉能力与实时吞吐率择优故障转移）。
- `GET /api/gateway/handover` / `POST /api/gateway/handover` / `DELETE /api/gateway/handover/{alias}` / `POST /api/gateway/handover/tick`：查询、绑定、移除或即时评估云算力生命周期热备接力策略（到期前默认 20 分钟自动在空闲备选平台静默预热新卡，新卡 `ready` 后无缝切流并等待旧卡在途流式请求 `inflight == 0` 后安全停机释放配额）。
- `GET /api/chat/sessions` / `POST /api/chat/sessions` / `DELETE /api/chat/sessions/{session_id}`：服务端持久化对话会话（隔离存于 `private/chat_sessions.json`）。
- `POST /api/shutdown-all` / `POST /api/cancel` / `GET /api/history[?job=<id>]` / `GET /api/workflow/{recipe_id}`。

## 内置统一 OpenAI + Anthropic 兼容网关（`/v1`）

- 鉴权方式：同时支持 `Authorization: Bearer <Key>` 与 `x-api-key: <Key>`。
- `GET /v1/models`：
  - 持 **Master Key**：返回全部健康 `ready` 文字模型（自动剔除连续探针失联/502/530 服务）及已绑定的有效模型别名。
  - 持 **Scoped Service Key**：仅返回该单一部署的模型 ID。
- `POST /v1/chat/completions`：支持非流式与 SSE 流式转发、固定别名解析与多节点 502/530 自动故障转移，原样回显客户端请求的模型 ID 并记录网关调用遥测（请求数、错误数、TTFT、tok/s）。
- `POST /v1/messages`：Anthropic Messages API 兼容端点（适配 Claude Code / Anthropic SDK），支持 `system`、多模态 base64 图片、`tools` / `tool_use` / `tool_result`、`thinking` 块及流式/非流式完整转换。
- `POST /v1/embeddings`：OpenAI Embeddings 透传，支持别名解析与故障转移。
- `POST /v1/images/generations`：OpenAI 文生图兼容端点（打通 Radeon Ideogram 4.6 Studio、ComfyUI Qwen-Image 2.1 等视觉服务，支持 `size`、`quality`、`style="vivid"` / `magic_prompt`、`steps`、`seed`、多节点故障转移及调用遥测）。
- `POST /v1/images/edits`：OpenAI 图生图与多参考一致性兼容端点（支持 `multipart/form-data` 文件上传或 JSON `reference_images` 最多 4 张参考图）。
