<div align="center">

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/logo.png" alt="AetherHub Logo" width="88" height="88" />

# AetherHub · 以太中枢

**跨平台开源 AI 算力编排与统一 OpenAI / Anthropic / Responses / MCP 推理网关**

将本机显卡（NVIDIA CUDA / AMD ROCm / Apple Silicon Metal / Ollama）、自有 SSH Linux 机器以及 5 款免费与按需云端 GPU 统一纳管至单一 `http://127.0.0.1:18090/v1` 网关与本地 Stdio MCP 控制面。

[![PyPI version](https://img.shields.io/pypi/v/aetherhub?color=111113&label=PyPI)](https://pypi.org/project/aetherhub/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/aetherhub/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981.svg)](LICENSE)
[![CI](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml/badge.svg)](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml)
[![GitHub Release](https://img.shields.io/github/v/release/mingzi206-gh/AetherHub?color=2563EB)](https://github.com/mingzi206-gh/AetherHub/releases)

[English](README_EN.md) | **简体中文** · [架构文档](ARCHITECTURE.md) · [xAI Grok 协同指南](docs/GROK-WORKFLOW.md) · [下载 Releases](https://github.com/mingzi206-gh/AetherHub/releases)

<br/>

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-deploy-en.png" alt="AetherHub 模型部署台 — 实时显存预算与多算力自动排序" width="100%" />

<sub>Web / 桌面控制台现默认采用<b>英文界面</b>，侧边栏左下角支持一键实时切换 <code>EN / 中文</code>（自动持久化，也支持 <code>?lang=zh|en</code>）。</sub>

</div>

---

## 核心特性

- **任意开源模型一键解析与部署**：粘贴 Hugging Face / 魔搭仓库链接，或直接选择本机 `.gguf` 权重，自动识别架构、多分片 GGUF、`mmproj` 视觉编码器、精确 KV 显存预算并按免费优先排序推荐算力。
- **多引擎矩阵 (`engines/`)**：`llama.cpp`（任意 GGUF / VLM / Embed / Rerank）、`Strata`（前沿 MoE 分层卸载与 MTP 投机解码）、`vLLM`（Day-0 Safetensors + 自动 Tool Call Parser）、`Diffusers / ComfyUI`（生图与视频）、`Faster-Whisper / Kokoro`（语音）、`HF Space Runner`。
- **生产级云卡运维闭环 (`v0.2.5`–`v0.2.7`)**：
  - **独立隧道管理与加固中继**：`BridgeManager` 独立接管本地回环桥接生命周期，WebApp HTTP/SSE 中继自动剔除 hop-by-hop 头部并支持真实流式分块转发。
  - **RCC 实态对账与防雪崩重排**：自动区分「云卡已被平台回收」「本地隧道断开」「登录态过期」三类故障并上报健康态；Radeon Cloud 满池时经 5 门控（含热卡空槽预检）自动排队续接，杜绝重试风暴。
  - **Apple Silicon 统一内存原生感知**：macOS 下自动调用 `sysctl` 与 `MTLDevice.recommendedMaxWorkingSetSize` 准确上报统一内存与 Metal 显存预算。
- **为 AI Agent 而生的 `/v1` 网关**：
  - 同时原生兼容 **Anthropic `/v1/messages` + `count_tokens`**（Claude Code）、**OpenAI `/v1/responses`**（Codex CLI）与 **OpenAI `/v1/chat/completions`**。
  - 内置 **防撑爆上下文守护**：85% 高水位批量清理历史思维链与过期长工具输出（保留活跃工具调用与 KV 缓存命中）、任意周期复读循环熔断、2 秒标准 Tool Calling 兼容性探针。
- **零依赖本地 Stdio MCP Server (`aetherhub-mcp`)**：8 个原子工具让 Claude Code、Codex CLI、Cursor、Meta Muse 直接查算力、规划模型、拉起免费云卡并安全停机；付费卡默认加锁拦截，所有返回值递归脱敏。

---

## 统一算力矩阵

| 算力平台 / 节点 | 显卡与显存规格 | 费用档位 | 登录与自动化能力 |
| :--- | :--- | :--- | :--- |
| **魔搭 AMD** | AMD MI300X (`gfx942`) · **192 GB** | 免费配额 | 官方 Access Token 直登（免 F12 / 免滑块 / 过期自动续登） |
| **AMD Radeon Cloud** | AMD ROCm 显卡 · **48 GB** | 平台免费积分 | 官方 RCC 设备链接授权（免 Cookie），实时余量探测 + 5 门控满池自动排队 + 实态对账 |
| **Kaggle** | 双 NVIDIA T4 · **30 GB** (2×15 GB) | 每周免费配额 | 官方两步 OAuth 或 `kaggle.json`，自动拼显存并桥接至本机网关 |
| **魔搭 NVIDIA** | NVIDIA A10 · **24 GB** | 免费配额 | 官方 Access Token（自动续登），支持大语言模型与 ComfyUI 文生图 |
| **Google Colab 免费卡** | NVIDIA T4 · **15 GB** | 免费档 (`0 CU/h`) | 官方两步 OAuth，自动优先调度免费账号并支持归属安全停机 |
| **Google Colab Pro / Pro+** | `G4 96G` / `H100 80G` / `A100 40G` / `L4 24G` | 按 CU 计费 | 多账号池、自定义卡序抢卡、指定单卡、空闲自动释卡、低 CU 熔断与 `unassign()` 停扣费 |
| **macOS Apple Silicon** | M 系列芯片统一内存 (**Metal**) | 本机免费 | 原生探测物理统一内存与 Metal 推荐显存预算，直连 Ollama / `llama.cpp` |
| **本机 GPU (Win / Linux)** | NVIDIA CUDA / AMD ROCm / CPU | 本机免费 | 直连 Ollama 或托管 `llama-server`，零下载零云端延迟 |
| **自有 SSH Linux 机器** | 多卡 NVIDIA 服务器 | 自有硬件 | 本机 OpenSSH 密钥免密探测显卡与磁盘，支持多卡指定部署 |

---

## 界面预览

<table>
  <tr>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-compute-en.png" alt="AetherHub 算力节点管理面板" />
      <p align="center"><sub><b>算力节点</b> — 本机 GPU、SSH 主机、Colab 多账号池与 4 平台官方免 Cookie 登录</sub></p>
    </td>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-models-en.png" alt="AetherHub 模型库与链接解析" />
      <p align="center"><sub><b>模型库</b> — 精选对话/MoE/文生图/视频模型 + 任意 HF/魔搭链接实时解析</sub></p>
    </td>
  </tr>
</table>

---

## 快速开始（一条命令启动）

### 方式 1：PyPI / `uvx` 一条命令零克隆启动（推荐，Linux / Meta Muse / macOS / Windows）

```bash
# 零克隆直接启动（自动隔离数据到 ~/.aetherhub）
uvx aetherhub

# 持久化安装（核心网关 + Web 控制台 + MCP Server）
pip install aetherhub

# 附带云平台官方 SDK 扩展（Kaggle / Colab / Radeon）
pip install "aetherhub[kaggle,colab,radeon]"

# Windows 需要原生 WebView2 桌面窗口与系统托盘时
pip install "aetherhub[desktop]"

# 完整安装全部可选扩展
pip install "aetherhub[all]"

# 启动与一键环境/账号/MCP 自检
aetherhub up
aetherhub doctor
```

**无头 Linux / Meta Muse / WSL 后台守护模式：**

```bash
aetherhub serve --daemon --port 18090
aetherhub status
aetherhub stop
```

**跨网络 / 远端 VPS 访问（自动强制管理员口令保护）：**

```bash
export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
aetherhub serve --host 0.0.0.0 --port 18090
```

> 绑定非本机回环地址时，AetherHub 会**强制启用管理员口令鉴权**（未配置环境变量时自动在 `~/.aetherhub/private/admin-token` 生成 `0600` 随机口令），绝不暴露无保护控制面。

### 方式 2：Windows 免 Python 一体便携包（解压双击秒开）

从 **[GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases)** 下载：
- **`AetherHub-vX.Y.Z-Windows-Standalone.zip`（约 21 MB）**：内置官方签名版 Python 3.12 嵌入式运行时与全部桌面依赖（`pywebview` / `pystray` / `aiohttp`），解压双击 `Start-AetherHub.bat` 即开原生窗口，附带 `aetherhub-mcp.cmd`。
- **`AetherHub-vX.Y.Z-Windows-Lite.zip`（约 0.6 MB）**：适合已安装 Python 3.11+ 的开发者。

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
docker compose up -d --build
```

---

## 无头环境 / Meta Muse 零 F12 登录指南

4 大云算力平台现已 **100% 全部走官方免 Cookie 通道**，在无桌面 Linux 服务器、Docker 或 **Meta Muse** 容器里无需抠浏览器 Cookie：

| 平台 | 官方免 Cookie 登录方式 | 一行命令 |
| :--- | :--- | :--- |
| **AMD Radeon Cloud (48GB)** | **官方一次性设备授权链接 (RCC)** | `aetherhub auth radeon`（Agent 两步：`--start` 后 `--poll <TX_ID>`） |
| **魔搭 ModelScope (24G / 192G)** | **官方 Access Token（过期静默续登）** | 在 [modelscope.cn/my/access/token](https://modelscope.cn/my/access/token) 复制令牌后执行：<br>`echo "<TOKEN>" \| aetherhub auth modelscope --token-stdin` |
| **Google Colab 多账号池** | **官方两步 OAuth** | `aetherhub auth colab --start` → `aetherhub auth colab --code <授权码>` |
| **Kaggle 双 T4 (30GB)** | **官方两步 OAuth**（或 `kaggle.json`） | `aetherhub auth kaggle --start` → `--code <验证码>`（或 `--key-file kaggle.json`） |

> 仍内置跨设备加密同步包（`aetherhub sync-export` / `sync-import` 生成 `.ahauth`）、5 分钟在线配对码（`aetherhub pair`）与一次性远程登录窗（`--web --tunnel`）作为可选后备。

---

## 接入 AI Agent 与客户端

### Claude Code（原生 Anthropic `/v1/messages`）

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:18090"
export ANTHROPIC_AUTH_TOKEN="sk-ah-your-gateway-key"
export ANTHROPIC_MODEL="your-model-id"
export ANTHROPIC_SMALL_FAST_MODEL="your-model-id"
claude
```

### OpenAI Codex CLI（原生 `/v1/responses`）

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

### Meta Muse / Claude Code / Cursor（本地 Stdio MCP 算力编排）

```bash
# Claude Code 一行注册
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

#### `aetherhub-mcp` 工具一览（8 个原子工具）

| 工具名 | 作用 | 安全边界 |
| :--- | :--- | :--- |
| `aetherhub_status` | 查询网关地址、在线模型、路由别名、防爆模式、活跃任务与对账健康态 | 只读 · 递归脱敏 |
| `aetherhub_compute_status` | 查询本机 GPU（含 macOS Metal 统一内存）、Ollama、`llama.cpp`、SSH 与云平台配额 | 只读 · 支持 `refresh=true` |
| `aetherhub_list_models` | 列出精选预设、HF 收藏导入、本机 Ollama 与图像/视频预设 | 只读 · 关键词过滤 |
| `aetherhub_inspect_and_plan` | 解析模型目录 ID 或任意 HF/魔搭链接并给出最优显卡与显存规划 | 只读 |
| `aetherhub_deploy` | 异步提交模型部署至指定算力节点 | **付费节点（`colab-a100`）默认拦截**，须用户确认并传 `allow_paid=true` |
| `aetherhub_job_status` | 按 `job_id` 查询实时阶段进度与日志 | 只读 |
| `aetherhub_test_tools` | 对在线文字模型执行 2 秒标准 Tool Calling 体检 | 只读 |
| `aetherhub_stop_service` | 按 `service_id` 停止服务并自动释放云卡停扣费 | 安全释放远端算力 |

与 xAI Grok 等云端前沿模型混用指南详见 [docs/GROK-WORKFLOW.md](docs/GROK-WORKFLOW.md)。

---

## CLI 常用命令

| 命令 | 说明 |
| :--- | :--- |
| `aetherhub` / `aetherhub up` | 智能启动（Windows 原生桌面窗；macOS/Linux 浏览器或无头服务） |
| `aetherhub serve [--daemon] [--host] [--port]` | 启动无头 API 与 `/v1` 统一网关 |
| `aetherhub status` / `aetherhub stop` | 查看后台服务状态 / 安全停止后台服务 |
| `aetherhub doctor [--json]` | 自检 Python 运行时、云平台登录态并输出 MCP 配置片段 |
| `aetherhub auth <radeon\|modelscope\|colab\|kaggle>` | 4 大云平台免 Cookie 官方认证 |
| `aetherhub pair` / `sync-export` / `sync-import` | 5 分钟一次性配对码与 `.ahauth` 加密跨设备凭证同步 |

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
