# AetherHub · 以太中枢

[English](README_EN.md) | 简体中文

**AetherHub** 是一个跨平台开源 AI 算力编排与统一推理网关（Apache-2.0）：把本机 GPU、自有 SSH Linux 机器以及多家云端 GPU（AMD Radeon Cloud、魔搭 ModelScope、Google Colab、Kaggle）统一纳管，通过可插拔推理引擎一键部署任意开源模型，并对上提供 **OpenAI Chat / Responses + Anthropic Messages + Embeddings / Rerank / Images / Videos / Audio + Local Stdio MCP** 全兼容接口。

支持三种运行形态：
- **Windows 独立桌面端**：复用系统 WebView2 + 系统托盘（零 Electron 体积），内建平台登录子窗与自动 Cookie 同步。
- **Linux / Meta Muse / WSL 无头服务**：零 root、零图形界面依赖，一条命令安装后台守护进程，原生适配 **Meta Muse** 持久化 Linux 容器与自主 Agent。
- **Docker / 云端 VPS**：内置多阶段 `Dockerfile` 与 `docker-compose.yml`，非本机监听自动启用管理员口令鉴权。

---

## 核心架构

```mermaid
flowchart LR
    U["AI Agents & 客户端\nClaude Code / Codex CLI / Meta Muse\nOpenClaw / Cursor / Cherry Studio"] --> GW["AetherHub 统一网关 :18090\n/v1/chat/completions · /v1/responses\n/v1/messages (+ count_tokens)\n/v1/embeddings · /v1/rerank\n/v1/images/* · /v1/videos/* · /v1/audio/*"]
    U <-->|Stdio JSON-RPC| MCP["aetherhub-mcp\n8 个原子算力/部署工具\n付费卡熔断 + 递归脱敏"]
    MCP --> GW
    GW --> GUARD["Agent 防爆上下文网关\n动态 max_tokens 钳制 · 高水位批量回收\n循环输出熔断 · 2秒 Tool Calling 体检"]
    GUARD --> ENG["可插拔推理引擎层 (engines/)\nllama.cpp · Strata · vLLM\nDiffusers/ComfyUI · Whisper/TTS · HF Space"]
    ENG --> CMP["统一算力层 (compute/)\n本机 GPU (CUDA/ROCm/Ollama) · 自有 SSH\nRadeon Cloud 48G · 魔搭 24G/192G\nGoogle Colab 多账号池 · Kaggle 双 T4"]
```

---

## 核心特性

- **任意开源模型一键解析与部署**：粘贴 Hugging Face / ModelScope 仓库链接或本地 `.gguf` 路径即可自动识别架构、多分片 GGUF、`mmproj` 视觉编码器、上下文显存预算与最优算力匹配。
- **多引擎矩阵**：`llama.cpp`（任意 GGUF / VLM / Embed / Rerank）、`Strata`（前沿 MoE 分层卸载与 MTP 投机解码）、`vLLM`（Day-0 Safetensors + 自动 Tool Call Parser）、`Diffusers / ComfyUI`（生图与视频）、`Faster-Whisper / Kokoro`（语音）、`HF Space Runner`。
- **多算力协同与省心自动化**：
  - **AMD Radeon Cloud 48GB**：实时余量与积分探测、免验证码直接加入官方排队、单轮掉队/席位暂满自动持续重排、满池自动避堵推荐、一键释放实例停扣积分。
  - **Google Colab 多账号池**：免费 T4 与付费 Pro/Pro+（G4 / H100 / A100 / L4）自由调序抢卡、指定单卡、60 分钟空闲释放、低余额熔断与 `unassign()` 停扣费。
  - **魔搭 ModelScope（NVIDIA 24G / AMD 192G）** & **Kaggle 双 T4** & **本机 CUDA / ROCm / Ollama** & **自有 SSH Linux GPU**。
- **为 AI Agent 而生的 `/v1` 网关**：
  - 同时兼容 **OpenAI `/v1/chat/completions`**、**OpenAI `/v1/responses`**（Codex CLI 原生协议）与 **Anthropic `/v1/messages` + `/v1/messages/count_tokens`**（Claude Code 原生协议）。
  - **防撑爆上下文守护**：85% 高水位批量清理历史思维链与过期长工具输出（保留当前活跃工具调用与 KV 缓存命中），并内置任意周期重复循环熔断与 2 秒 Tool Calling 兼容性自检。
- **零依赖本地 Stdio MCP Server (`aetherhub-mcp`)**：让 Claude Code、Codex CLI、Meta Muse 等 Agent 直接查询算力、规划模型、部署免费云卡并安全停机，付费云卡默认加锁拦截，返回值递归脱敏。

---

## 快速开始（一条命令启动）

### 方式 1：PyPI / `uvx` 一条命令零克隆启动（推荐，全平台 / Meta Muse / Linux / macOS / Windows）

```bash
# 零克隆直接启动（自动隔离数据到 ~/.aetherhub）
uvx aetherhub

# 或持久化安装
pip install aetherhub
aetherhub up

# Windows 需要原生桌面窗口与系统托盘时：
pip install "aetherhub[desktop]"
aetherhub up

# 一键环境与账号自检（含 MCP 配置代码片段）
aetherhub doctor
```

> **无头 Linux / Meta Muse / Docker 后台启动**：
> ```bash
> aetherhub serve --daemon --port 18090
> aetherhub status
> aetherhub stop
> ```
> 如需跨网络访问，请绑定 `0.0.0.0` 并指定口令：
> ```bash
> export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
> aetherhub serve --host 0.0.0.0 --port 18090
> ```
> 绑定非本机回环地址时，AetherHub 会**强制启用管理员口令保护**（未设置环境变量时自动在 `~/.aetherhub/private/admin-token` 生成 `0600` 权限随机口令），绝不暴露无鉴权控制面。

### 方式 2：Windows 免 Python 一体便携包（解压双击秒开）

从 **[GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases)** 下载：
- **`AetherHub-vX.Y.Z-Windows-Standalone.zip`（约 21 MB）**：内置官方签名版 Python 3.12 嵌入式运行时与全部桌面依赖（`pywebview` / `pystray` / `aiohttp` 等），无需安装 Python 或 Node.js，解压后双击 `Start-AetherHub.bat`（或 `启动工作台.cmd`）即可打开原生 WebView2 桌面窗口，同时附带 `aetherhub-mcp.cmd`。
- **`AetherHub-vX.Y.Z-Windows-Lite.zip`（约 0.6 MB）**：适合已安装 Python 3.11+ 的开发者，首次双击自动建 `.venv` 并拉取依赖。

### 方式 3：源码运行 / Docker

```powershell
git clone https://github.com/mingzi206-gh/AetherHub.git
cd AetherHub
python -m venv .venv
.venv\Scripts\pip install -e ".[desktop]"
cd frontend && npm install && npm run build && cd ..
.venv\Scripts\pythonw.exe -B -X utf8 launch.py
```

```bash
# Docker Compose
docker compose up -d --build
```

---

## 无头环境 / Meta Muse 零 F12 登录指南

在没有桌面窗口的 Linux 服务器、Docker 或 **Meta Muse** 容器里，无需打开 F12 开发者工具抠 Cookie：

| 平台 | 推荐登录方式 | 一行命令 |
| :--- | :--- | :--- |
| **AMD Radeon Cloud (48GB)** | **官方一次性设备授权链接 (RCC · 免 Cookie)** | `aetherhub auth radeon`（Agent 非交互两步：`--start` 后 `--poll <TX_ID>`） |
| **魔搭 ModelScope (24G / 192G)** | **零隧道对话扫码 (`--qr`)** / 远程登录窗 (`--web`) / `.ahauth` 同步 | 纯 Muse（免隧道免改权限）：`aetherhub auth modelscope --qr --start`（生成二维码 PNG，扫完自动落盘，过期跑 `--refresh`）<br>跨设备同步：`aetherhub sync-import sync.ahauth --passcode XXXX-XXXX` |
| **Google Colab 多账号池** | **官方两步 OAuth 链接授权** | `uvx --with google-colab-cli aetherhub auth colab --start` → `--code <授权码>` |
| **Kaggle 双 T4** | **官方两步 OAuth 链接授权**（或 `kaggle.json`） | `uvx --with kaggle aetherhub auth kaggle --start` → `--code <验证码>`（也支持 `--key-file kaggle.json`） |

> **为什么魔搭提供「远程登录窗 + `.ahauth` 加密同步」双通道？** 魔搭未公开官方设备授权 API 且 `m_session_id` 为 `HttpOnly` 无法由页面脚本读取。纯 Meta Muse / 手机用户可直接运行 `aetherhub auth modelscope --web --tunnel --start`（首次按需在 `~/.aetherhub/pw-venv` 免 root 准备独立 Chromium，严格锁定魔搭/阿里云登录域名白名单，扫完二维码捕获 `m_session_id` 后毫秒级销毁浏览器与临时隧道）；已有电脑桌面端的用户也可使用 5 分钟临时隧道配对（`aetherhub pair --tunnel`）或离线加密 `.ahauth` 同步包（PBKDF2-HMAC-SHA256 + Encrypt-then-MAC，零明文）。仍保留 `cat cookie.txt | aetherhub login modelscope --cookie-stdin` 作为高级备用通道。

---

## 接入 AI Agent 与客户端

在 Web 控制台点击顶部 **「连接设置」** 获取你的 Gateway Key（`sk-ah-...`）与模型 ID，或直接按下述方式接入：

### Claude Code（Anthropic `/v1/messages`）

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:18090"
export ANTHROPIC_AUTH_TOKEN="sk-ah-your-gateway-key"
export ANTHROPIC_MODEL="your-model-id"
export ANTHROPIC_SMALL_FAST_MODEL="your-model-id"
claude
```

### OpenAI Codex CLI（OpenAI `/v1/responses`）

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

### Meta Muse / Claude Code / Cursor（Stdio MCP 算力编排）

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

## 开发与验证

```bash
# 完整验收（Python 语法 + TypeScript/Vite 构建 + web/ 同步 + 全部单元测试）
python -B -X utf8 verify.py

# 仅跑后端语法与单元测试
python -B -X utf8 verify.py --skip-frontend
```

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源；详见 [NOTICE](NOTICE)、[SECURITY.md](SECURITY.md) 与 [CONTRIBUTING.md](CONTRIBUTING.md)。
