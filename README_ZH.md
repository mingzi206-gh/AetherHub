<div align="center">

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/logo.png" alt="AetherHub Logo" width="88" height="88" />

# AetherHub · 以太中枢

**一行命令，用高达 192 GB 的免费云端显存（或本机显卡）部署任意开源大模型，开箱直连 Claude Code、Codex、Cursor 与聊天客户端。**

[![PyPI version](https://img.shields.io/pypi/v/aetherhub?color=111113&label=PyPI)](https://pypi.org/project/aetherhub/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](https://pypi.org/project/aetherhub/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981.svg)](LICENSE)
[![CI](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml/badge.svg)](https://github.com/mingzi206-gh/AetherHub/actions/workflows/ci.yml)

[English](README.md) | **简体中文** · [下载 Releases](https://github.com/mingzi206-gh/AetherHub/releases) · [架构文档](ARCHITECTURE.md)

<br/>

<img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-deploy-en.png" alt="AetherHub 模型部署台" width="100%" />

<sub>支持桌面端、Web 控制台与无头命令行。界面默认英文，侧边栏左下角支持一键实时切换 <code>EN / 中文</code>。</sub>

</div>

---

## AetherHub 能帮你做什么？

- **把免费云端显卡和本机显卡合成一个算力池**：统一纳管 5 款免费云端 GPU（**魔搭 AMD 192 GB**、**Radeon Cloud 48 GB**、**Kaggle 双 T4 30 GB**、**魔搭 NVIDIA 24 GB**、**Colab 免费 T4 15 GB**），以及可选 Colab Pro/Pro+、Apple Silicon Mac、本机 NVIDIA/AMD 显卡和自有 SSH 服务器。
- **零摩擦引导登录（Auth Concierge）**：Colab / Kaggle 支持本机 `localhost` 回环免粘贴 OAuth，Radeon 走官方设备链接，魔搭走本机 `127.0.0.1` 安全录入页——全程零 Cookie/Token 进入对话记录。
- **反脆弱弹性云算力（Warm Lease v2 与能力驱动 `aetherhub acquire`）**：按显存与内存需求自适应选卡（`aetherhub acquire --min-vram 24 --exclude T4`），优先复用热机并带防高频抢放冷却、滑动空闲 + 硬上限死人开关双轨防烧钱、脱壳任务逐条增量回传及自动注入 `AETHERHUB_PRECISION_TIER`。
- **任意开源模型一键部署**：从内置模型库挑选、直接粘贴 Hugging Face / 魔搭仓库链接，或导入本机 `.gguf` 文件，自动算出最优量化版本、上下文长度并优先匹配免费可用显卡。
- **一个本机地址，直连所有 AI 工具**：对外提供统一的 `http://127.0.0.1:18090/v1`（同时兼容 OpenAI、Anthropic、Responses 与生图/语音接口）以及本地 **MCP Server**（`aetherhub-mcp`），**Claude Code、Codex CLI、Cursor、Meta Muse、Cherry Studio** 开箱即用。

---

## 3 步开始使用

### 第 1 步 · 启动 AetherHub

```bash
# macOS / Linux / Windows / Meta Muse（无需克隆仓库，一行直接跑）
uvx aetherhub
```

- **Windows 免装 Python 便携版**：前往 [GitHub Releases](https://github.com/mingzi206-gh/AetherHub/releases) 下载 `AetherHub-*-Windows-Standalone.zip`（约 21 MB），解压双击 `Start-AetherHub.bat` 即开桌面窗口。
- **长期安装**：`pip install aetherhub`，随后运行 `aetherhub up`。

<details>
<summary>更多安装方式（Windows 托盘桌面、云平台 SDK、无头后台服务、Docker）</summary>

```bash
# Windows 原生 WebView2 桌面窗 + 系统托盘
pip install "aetherhub[desktop]" && aetherhub up

# 附带云平台可选 SDK（Kaggle / Colab / Radeon）
pip install "aetherhub[kaggle,colab,radeon]"

# Linux / Meta Muse / WSL 后台守护模式
aetherhub serve --daemon --port 18090
aetherhub status
aetherhub stop

# 远端服务器开放访问（绑定 0.0.0.0 时自动强制口令保护）
export AETHERHUB_ADMIN_TOKEN="replace-with-a-long-random-secret"
aetherhub serve --host 0.0.0.0 --port 18090

# Docker Compose
docker compose up -d --build
```

</details>

### 第 2 步 · 连接算力（本机显卡或免费云卡）

- **本机有独立显卡或 Apple Silicon Mac？** 无需登录任何账号，直接点 **部署模型** 导入本机 `.gguf` 或调用本机 **Ollama**。
- **没有显卡？** 在 **算力节点** 登录任意 1 个免费云端平台即可开跑（4 大云平台全部支持官方免 F12 命令行登录，无头 Linux / Meta Muse 同样适用）：

| 免费云端显卡 | 免费显存 | 一行命令行登录（免 F12 抓 Cookie） |
| :--- | :--- | :--- |
| **魔搭 AMD** | **192 GB** | `echo "<TOKEN>" \| aetherhub auth modelscope --token-stdin`（[获取令牌](https://modelscope.cn/my/access/token)） |
| **AMD Radeon Cloud** | **48 GB** | `aetherhub auth radeon`（官方一次性链接确认；满员自动后台排队） |
| **Kaggle** | **30 GB**（双 T4） | `aetherhub auth kaggle --start`（或 `--key-file kaggle.json`） |
| **魔搭 NVIDIA** | **24 GB** | 复用上方魔搭令牌（同时支持大模型与 ComfyUI 文生图） |
| **Google Colab 免费卡** | **15 GB**（T4） | `aetherhub auth colab --start`（也支持 Pro/Pro+ 最高 96 GB，带空闲自动释卡防扣费） |

<sub>同时支持 **macOS Apple Silicon (Metal)**、**本机 CUDA / ROCm / Ollama** 与 **自有 SSH Linux 显卡服务器**。</sub>

#### 账号认证、OAuth 权限范围与隐私说明

- **魔搭无头登录与合规提示**：推荐直接使用魔搭官方个人中心 **AccessToken**（[modelscope.cn/my/access/token](https://modelscope.cn/my/access/token)）通过 `aetherhub auth modelscope --token-stdin` 登录，免滑块验证并支持会话过期自动续登。使用魔搭免费 DSW/Notebook 算力时请遵守平台使用条款与公平使用规范，任务完成后及时释放闲置实例。
- **Colab / Kaggle 本地 OAuth 授权用途与范围**：两者均通过官方桌面 OAuth 2.0 PKCE 流程（`google-colab-cli` / `kaggle` 官方 SDK）经本机 `http://localhost` 回环回调（无头环境回退为一次性授权码）完成：
  - **Google Colab** 申请 `profile`、`email`、`colaboratory`（用于查询 CCU 余额、管理运行时与代理推理）以及 `drive.file`（仅限访问本应用创建的模型缓存文件，不读取你的其他网盘文件）。
  - **Kaggle** 申请官方 SDK 所需的 `resources.admin:*` 权限（用于查询 GPU 配额、启动/轮询 Notebook 与取消会话）。
- **仅本机加密存储、零第三方上传**：所有令牌与会话仅保存在本机（Windows 使用 DPAPI，Linux/macOS 使用本机认证加密与 `0600` 私有文件，存放在 `~/.aetherhub/private/`、`~/.config/colab-cli/`、`~/.kaggle/`），绝不上传至任何第三方服务器，且所有 MCP 返回与报错均自动脱敏。MCP 侧付费 Colab 操作默认拦截，仅在宿主机显式设置 `AETHERHUB_MCP_ALLOW_PAID=1` 后放行。

### 第 3 步 · 部署模型并接入你的 AI 客户端

1. 点击右上角 **+ Deploy Model（部署模型）**，选择模型或粘贴 Hugging Face / 魔搭链接，点击 **立即部署**。
2. 服务就绪后点击 **Keys & Routing（密钥与路由）** 复制密钥（`sk-ah-...`）与模型 ID，即可接入任意客户端：

**Claude Code**（一行启动，免手抄环境变量）
```bash
aetherhub run claude
```

**OpenAI Codex CLI**（一行启动，免手改 `config.toml`）
```bash
aetherhub run codex
```

**Cursor / Cline / Roo Code / Cherry Studio / Open WebUI**
- **接口类型**：OpenAI Compatible · **Base URL**：`http://127.0.0.1:18090/v1` · **API Key**：`sk-ah-...`

**一键接入 Antigravity / Claude Code / Codex / Cursor（MCP + Skill）**
```bash
# 自动写入 MCP 配置、跨 Agent SKILL.md 以及 Antigravity 原生插件
aetherhub agent install all
```
<sub>支持 Antigravity、Claude Code、Codex CLI、Cursor 与 Meta Muse；首次调用自动拉起后台网关，付费云卡默认加锁拦截。</sub>

---

## 界面预览

<table>
  <tr>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-compute-en.png" alt="AetherHub 算力节点面板" />
      <p align="center"><sub><b>算力节点</b> — 统一管理本机 GPU、SSH 主机与 5 大云端平台</sub></p>
    </td>
    <td width="50%">
      <img src="https://raw.githubusercontent.com/mingzi206-gh/AetherHub/main/docs/assets/ui-models-en.png" alt="AetherHub 模型库" />
      <p align="center"><sub><b>模型库</b> — 精选文字/MoE/文生图/视频模型，或直接粘贴任意仓库链接</sub></p>
    </td>
  </tr>
</table>

---

## 工作原理一览

```text
   Claude Code · Codex CLI · Cursor · Meta Muse · Cherry Studio
                           │
         OpenAI / Anthropic / Responses (/v1) 与本地 MCP
                           ▼
             ┌────────────────────────────┐
             │   AetherHub (:18090)       │
             │   上下文防爆守护与统一路由  │
             └─────────────┬──────────────┘
                           │
      llama.cpp · Strata · vLLM · ComfyUI / Diffusers · Whisper
                           ▼
       免费云端 GPU（最高 192 GB）· 本机 GPU / Mac · 自有 SSH
```

---

## 进阶参考（按需展开）

<details>
<summary><b>全部 CLI 常用命令与跨设备登录同步</b></summary>

| 命令 | 说明 |
| :--- | :--- |
| `aetherhub` / `aetherhub up` | 智能启动（Windows 桌面窗；macOS / Linux 浏览器或无头服务） |
| `aetherhub serve [--daemon] [--port 18090]` | 启动无头网关与 API 服务 |
| `aetherhub status` / `aetherhub stop` | 查看运行状态 / 停止后台服务 |
| `aetherhub doctor` | 一键自检环境、云平台登录态、版本更新提示并输出 MCP 配置片段 |
| `aetherhub upgrade [--check] [--force] [--json]` | 检查新版本或显式安全升级（`uv tool` / `pip`），有运行中任务时自动拒绝（除非 `--force`） |
| `aetherhub auth <modelscope\|radeon\|colab\|kaggle>` | 4 大云平台免 F12 官方登录 |
| `aetherhub agent install <antigravity\|claude\|codex\|cursor\|all>` | 自动注册本地 MCP、跨 Agent `SKILL.md` 与 Antigravity 插件 |
| `aetherhub run <claude\|codex> [--model <id>]` | 零配置直连已部署模型启动 Claude Code 或 Codex CLI |
| `aetherhub acquire [--min-vram 24] [--exclude T4] [--allow-paid] [--json]` | 按显存/内存能力自适应选卡（热机复用优先、免费优先阶梯、Warm Lease v2 与防降级冷却） |
| `aetherhub colab <list\|adopt\|lease\|unassign>` | 扫描全部绑定账号下的 Colab 显卡（含网页抢到的卡），Warm Lease v2 滑动空闲+硬上限接管或立刻释卡停扣费 |
| `aetherhub task <submit\|status\|pull\|list\|cancel>` | 后台脱壳跑自定义脚本、`aria2c -x16 -s16` 断点下载、服务端密钥注入与逐条产物增量回传 |
| `aetherhub pair` / `sync-export` / `sync-import` | 桌面端与无头 Linux / Meta Muse 之间加密同步登录态 |

</details>

<details>
<summary><b>MCP 工具列表与安全边界（13 个工具）</b></summary>

| 工具名 | 作用 |
| :--- | :--- |
| `aetherhub_status` | 查询网关地址、在线模型、路由别名与活跃部署任务 |
| `aetherhub_compute_status` | 查询本机 GPU / Apple Silicon / SSH / 各云平台登录态与剩余配额 |
| `aetherhub_compute_acquire` | 按显存/内存能力与硬件阶梯自适应选卡或复用热机，附 Warm Lease v2 防烧钱（付费卡须宿主机设 `AETHERHUB_MCP_ALLOW_PAID=1` 且确认 `allow_paid=true`） |
| `aetherhub_list_models` | 检索精选模型、HF 导入模型、本机 Ollama 与图像/视频预设 |
| `aetherhub_inspect_and_plan` | 解析模型 ID 或 HF/魔搭链接，自动规划最优显卡与显存方案 |
| `aetherhub_deploy` | 异步提交模型部署（付费节点默认拦截，须宿主机设 `AETHERHUB_MCP_ALLOW_PAID=1` 并传 `allow_paid=true`） |
| `aetherhub_job_status` | 查询部署任务阶段进度与实时日志 |
| `aetherhub_test_tools` | 执行 2 秒标准 Tool Calling 体检，验证模型是否适合接编程 Agent |
| `aetherhub_infer` | 直接把文本/代码/总结子任务外包给已部署的云端或本机模型（不暴露密钥） |
| `aetherhub_auth_flow` | 通过 Auth Concierge（`discover` / 本机回环 OAuth / RCC 设备链接 / `127.0.0.1` 录入页）零粘贴登录，绝不在对话中接触明文凭据 |
| `aetherhub_colab_runtimes` | 扫描全账号 Colab 运行时（含网页开启的高消耗 A100/G4）、Warm Lease v2（`sliding_idle_minutes` + `hard_ttl_minutes`）接管或立刻销毁停扣费 |
| `aetherhub_cloud_task` | 在 Colab/SSH 上后台脱壳运行脚本、服务端密钥注入、`aria2c -x16 -s16` 续传下载与逐条产物增量回传（`pull`） |
| `aetherhub_stop_service` | 停止运行中服务并自动释放云卡停扣费 |

**内置安全护栏**：仅限本机回环地址（`127.0.0.1` / `localhost`）、宿主机环境变量强制付费卡锁（`AETHERHUB_MCP_ALLOW_PAID=1`）、全部返回值与异常自动脱敏（不回显密钥与 Cookie）。

</details>

<details>
<summary><b>更多文档、xAI Grok 混用与开发验证</b></summary>

- [架构设计文档](ARCHITECTURE.md)
- [与 xAI Grok 等前沿云模型混用指南](docs/GROK-WORKFLOW.md)
- [参与贡献](CONTRIBUTING.md) · [安全策略](SECURITY.md)

本地全量验证：
```bash
python -B -X utf8 verify.py
```

</details>

---

界面深浅双主题与工作台外壳重设计初版由 [@vspcoderz](https://github.com/vspcoderz)（[vspcoderz.tech](https://vspcoderz.tech)）贡献。

基于 [Apache License 2.0](LICENSE) 开源（[NOTICE](NOTICE)）。
