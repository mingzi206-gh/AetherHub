# AetherHub v2 · 架构说明

AetherHub 是运行在 Windows 本机（`127.0.0.1:18090`）的独立桌面 AI 算力与模型控制面，使用 `pywebview`（Windows 系统 WebView2）与系统托盘运行，无需打开外部浏览器。

## 核心职责

1. **统一算力抽象**：支持本机 GPU（Ollama / 托管 `llama-server`）、自有 SSH Linux NVIDIA 主机，以及魔搭（NVIDIA 24G / AMD 192G）、Kaggle 双 T4、Google Colab（T4 / A100）、Radeon Cloud 48G。
2. **单一部署路径**：从模型库（精选预设 + Hugging Face 即时解析 + 本机已拉取 Ollama 模型）与算力节点中直接选择并提交部署，支持多 GPU 并行部署、断点续传 SHA256 校验与逐项撤销。
3. **内置统一 OpenAI `/v1` 网关**：
   - 不再依赖外部 Magpie (`:3425`) 或 SillyTavern 专项绑定。
   - **统一网关密钥（Master Key）**：单一 Base URL + Key 访问全部已部署的文字模型，适配 Cherry Studio、Cursor、Open WebUI、SillyTavern、OpenAI SDK 等任意客户端。
   - **单模型独立密钥（Scoped Key）**：按部署独立签发与校验，互不越权。
4. **文生图工作流**：ComfyUI 部署直接走统一部署通道，部署完成后提供本机访问入口与基础工作流下载。

## 生命周期与安全边界

- 控制面严格绑定 loopback；所有写请求校验 `Host`、`Origin` 与进程级 `X-Workbench-Token`。
- 所有凭据、DPAPI 登录态、API 密钥、本机隧道与部署记录隔离在 `private/`，不进入源码提交。
- 停止单个服务仅终止该部署对应的受管进程/远端 PID，不误杀其他服务或未核实归属的云端会话。
- 关闭桌面窗口默认最小化到 Windows 系统托盘，保持 `/v1` 网关和隧道在线；右键托盘可随时退出。
