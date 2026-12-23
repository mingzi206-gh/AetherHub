# AetherHub v2 · 模块结构

| 模块 | 路径 | 职责 |
| --- | --- | --- |
| 桌面壳与托盘 | `desktop.py`、`launch.py`、`启动工作台.cmd` | 后台启动 `aiohttp`，通过 `pywebview` (WebView2) 渲染独立桌面窗口，关闭最小化至 `pystray` 系统托盘 |
| 桌面前端 | `frontend/src/` → 编译至 `web/` | Vite + React 19 + TypeScript + Tailwind v4（Linear Light 极简工业风），含服务台、算力节点、模型库、运行记录、全屏 `ChatWorkspace` / 流式试聊抽屉、模块化 `DeployDrawer`（`deploy/`）与连接弹窗 |
| 控制面与统一网关 | `app.py`、`gateway_metrics.py`、`lifecycle_guardian.py`、`routes/`（`catalog.py`、`chat_history.py`、`compute.py`、`deployments.py`、`gateway_v1.py`、`anthropic_compat.py`、`images_compat.py`）、`jobs.py`、`release.py`、`client_model_ids.py` | Loopback HTTP API、SSE `/api/events` 实时推送、按卡并发锁、部署热重载、内置统一 `/v1` OpenAI + Anthropic (`/v1/messages`) + Images (`/v1/images/*`) + Embeddings 网关（Master/Scoped Key、多目标优先级别名、上下文/视觉/吞吐智能路由、到期热备接力与在途请求排空退场、调用遥测）、失联服务自愈清理与服务端对话持久化 |
| 算力驱动层 | `compute/`（`local.py`、`modelscope.py`、`kaggle.py`、`colab.py`、`colab_apps.py`、`radeon.py`、`radeon_apps.py`、`radeon_env.py`、`radeon_relay.py`、`radeon_tasks.py`、`radeon_webapp_bridge.py`、`recipe_schema.py`）、`ssh_compute.py`、`compute_status.py`、`colab_adapter.py`、`modelscope_adapter.py` | 本机 GPU（Ollama / llama.cpp）、自有 SSH 机器、多云平台登录/SSO 自动续期、状态探测、部署、WebApp 桥接与归属安全停机 |
| 模型规划与权重传输 | `model_catalog.py`、`hf_hub.py`、`deployment_planner.py`、`model_artifacts.py`、`runtime_download.py`、`model-manifests.json` | 精选预设、HF/ModelScope 单文件与多分片 GGUF + 伴随文件解析、精确 KV/MoE 显存与量化规划、多源 Range 分片下载、CAS 缓存、SHA256 校验与 OOM 有界回退 |
| 远端配方与生图 | `recipes/`（`ideogram46/`、`h3-comfy/`、`h3-comfy-colab/`、`h3-ncnn/`、`kaggle/`、`modelscope/`、`qwen-image/`）、`services/image/recovery.py`、`image-download.py`、`image-setup.py` | Ideogram 4.6 Studio / ComfyUI / MiniMax-H3 / Qwen-Image 等远端部署配方、工作流验证与本机端口桥接 |
| 回归验证 | `verify.py`、`tests/test_*.py` | Python 语法检查、前端 TypeScript/Vite 构建及产物新鲜度检查（`--strict-dist`）与 18 组本地单元测试 |
