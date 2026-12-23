# AetherHub 项目工程协作与验证约定

本文件定义 AetherHub 仓库的模块入口、回归验证标准与安全边界，适用于本机与跨平台贡献者。

- **产品定位与边界**：AetherHub v2 是运行在 Windows 本机（`127.0.0.1:18090`）的独立桌面 AI 算力与开源模型控制面，内建统一 OpenAI `/v1` 网关（Master Key + Scoped Key），不再耦合旧版 Magpie `:3425` 或 SillyTavern 专项绑定。架构与设计规范以 `ARCHITECTURE.md`、`MODULES.md`、`DESIGN.md`、`CONTRACTS.md` 为准。
- **核心代码分布**：
  - 桌面壳与入口：`desktop.py`、`launch.py`、`启动工作台.cmd`
  - 控制面与路由：`app.py`、`routes/`、`jobs.py`、`release.py`、`client_model_ids.py`
  - 算力驱动层：`compute/`（`local.py`、`modelscope.py`、`kaggle.py`、`colab.py`、`colab_apps.py`、`radeon.py`、`radeon_apps.py` 等）、`ssh_compute.py`、`compute_status.py`
  - 模型与权重传输：`model_catalog.py`、`hf_hub.py`、`model_artifacts.py`、`runtime_download.py`、`model-manifests.json`
  - 远端配方与生图：`recipes/`、`services/image/recovery.py`
  - 桌面前端：`frontend/`（Vite + React 19 + TypeScript + Tailwind v4，编译产物输出至 `web/`）
  - 单元测试：`tests/test_*.py`
- **回归验证**：
  - 全量验证（Python AST 语法 + 前端 TS/Vite 构建 + `web/` 产物新鲜度 + 全部本地单元测试）：`python -B -X utf8 verify.py`
  - 仅改后端快速验证：`python -B -X utf8 verify.py --skip-frontend`（或加 `--strict-dist` 校验产物未过期）
  - 局部单测：`python -B -X utf8 -m unittest discover -s tests -t . -p "test_*.py" -v`
  - 严禁把本地 Mock/单元测试结果写成真实云 GPU 实测。
- **安全与隐私红线**：
  - 不将 `private/` 中的凭据、连接密钥、Cookie、平台令牌或用户聊天记录写入源码或文档。
  - 修改代码时默认不重启或打断正在运行的本机 `18090` 服务，也不主动启停真实云 GPU。
- **云 GPU 部署与推理不变式**：
  - **大权重高速下载**：云端下载大型权重优先走原生高速引擎（`aria2c` 16 并发 → `huggingface_hub`/`hf_transfer`），并保留严格字节数 + SHA256 校验；纯 Python Range 下载器仅作兜底。
  - **桌面端 UI 挂载**：通过脚本拉起的模型若需在 AetherHub「对话工作台 / 服务台」显示，必须向 `POST http://127.0.0.1:18090/api/deployments`（带 `Origin` 与 `X-Workbench-Token`）提交复用注册，不能只写 `managed-services.json`。
  - **Colab 运行时核验与保活**：Colab 接管前先清理失效代理环境变量并实测 `nvidia-smi` 显存（区分 A100 40G/80G 与 G4 96G）再定量化档位；付费正 CU 余额实例需配隧道保活心跳，避免 20 分钟无 Jupyter 活动被回收（HTTP 530）。
  - **模型模板与思考参数兼容**：接入新架构模型前核对 `chat_template.jinja` 对 `reasoning_effort` 的枚举限制（如 Muse Glimmer 1.5 禁传 `none` 且默认 `xhigh`，网关需将关/开思考分别映射为 `low`/`high`）。
