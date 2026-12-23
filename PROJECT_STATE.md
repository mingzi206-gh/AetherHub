# 项目状态与接手基线

更新日期：2026-12-14（`refactor/v2-desktop` 分支）。`main` 分支保留 v1 基线（`41f3b06`）。此文件仅保存项目事实与验证边界，不保存账号、令牌及即时云 GPU 状态。

## AetherHub v2 近期演进（2026-11-30 ~ 2026-12-14）

1. **WebApp 生命周期与 H3 配方（2026-11-30）**：落地部署热重载、分离任务状态机、GPU 互斥锁、产物同步校验与配方 schema（`compute/recipe_schema.py`）；新增 Radeon 与 Colab 的 MiniMax-H3 配方（`recipes/h3-comfy`、`recipes/h3-comfy-colab`、`recipes/h3-ncnn`）及 Colab A100/G4/H100 WebApp 运行器。
2. **对话工作台、Radeon 推理加速与多源 GGUF（2026-12-04）**：新增全屏 `ChatWorkspace`、可展开 `ChatDrawer` 及 Markdown/代码/Thinking 流式渲染器（修复流式局部 token 死循环/OOM）；Radeon 启用 rocWMMA FlashAttention、cgroup 线程自适应与 MTP/ngram 投机解码；打通 ModelScope URL、子目录/多分片 GGUF、伴随文件自动匹配与 Colab A100/H100 CUDA `llama-server` 部署。
3. **模块化加固、规划器与下载引擎（2026-12-07）**：
   - 将路由拆分为 `routes/`（`catalog`、`compute`、`deployments`、`gateway_v1`），拆分 `DeployDrawer` 子步骤组件并将全部单测收归 `tests/test_*.py`。
   - 新增 `deployment_planner.py`（精确 KV 与 MoE 显存/量化规划）、多源窗口 Range 下载与 CAS 缓存 + 有界 OOM 回退与预热，以及 Radeon 12h SSO 访问令牌带锁自动刷新与浏览器兜底。
   - 强化 Colab 归属保护与错误/进度透传（支持脱敏命令日志流式回显），补充 Kaggle 心跳保活。
4. **对话推理参数与实时健康探针（2026-12-08）**：网关与试聊支持 Ollama `reasoning_effort=none` 与 `delta.reasoning` 透传，新增语言服务实时健康探针与清晰的 HTTP 502 失联诊断。
5. **网关生态升级、失联自愈与多模态持久化（2026-12-08）**：
   - **失联 502 自愈**：健康探针跟踪连续失败次数与 `unreachable` 状态，`/v1/models` 自动摘除失联节点；新增 `POST /api/services/dismiss` 与服务台「清理失联」一键清理本地僵尸记录（不触碰远端）。
   - **统一网关 v2.1**：新增 `gateway_metrics.py` 轻量调用遥测、固定模型别名（`/api/gateway/aliases`）与多节点 502/530 自动故障转移、Anthropic `/v1/messages` 完整兼容层（`routes/anthropic_compat.py`，适配 Claude Code / Anthropic SDK，含 `thinking` 与工具调用）以及 `/v1/embeddings` 透传。
   - **多模态与会话持久化**：`ChatWorkspace` 支持粘贴/上传图片（打通 `mmproj` 视觉模型）、一键导出 Markdown 与服务端持久化（`routes/chat_history.py` → `private/chat_sessions.json`）；工作流下载升级为数据驱动 `/api/workflow/{recipe_id}`。
6. **Kaggle 双 T4 CUDA / Strata Qwen4-35B-A3B 128K 部署（2026-12-10 ~ 2026-12-13）**：GGUF 部署切换至 CUDA `llama-server`（`/tmp`、双 T4 tensor-split、q4_0 128K KV、MoE 混合卸载）；新增 Strata CUDA（`sm_75+`）Qwen4-35B-A3B Balanced/Compact 预设（含 MTP、128K 与 `/kaggle/input` 自动零下载挂载）。
7. **全模态生图网关、多目标智能路由池与 7×24 热备接力（2026-12-14）**：
   - **Ideogram 4.6 配方纳管**：在 `compute/recipe_schema.py` 与 `compute/radeon_apps.py` 注册 `radeon-ideogram46`（端口 `18205`，AOTriton ROCm 加速、Qwen3-VL Magic Prompt、最多 4 图参考一致性），支持零重启复用与 `/api/webapps/adopt` 认领。
   - **OpenAI `/v1/images/*` 网关破壁**：解锁 Master/Scoped Key 对 `webapp` 与 `image` 服务的鉴权，新增 `routes/images_compat.py` 及 `/v1/images/generations`、`/v1/images/edits`（支持 JSON 与 `multipart/form-data`，打通 Ideogram 4.6 Studio 与无头 ComfyUI Qwen-Image 2.1，含多节点故障转移与遥测）。
   - **智能路由池与热备接力（`lifecycle_guardian.py`）**：网关别名支持逗号分隔多节点回退链，自动按健康探针、排空状态、多模态视觉输入、上下文门槛与实时 `avg_tps` 吞吐择优；新增 `/api/gateway/handover` 生命周期守护，支持到期前 20 分钟自动在空闲备选平台静默预热新卡、就绪无感切流与在途流式请求 `inflight == 0` 排空停机。
   - **本地验证基线（2026-12-14）**：Python 133 个受测文件语法检查、前端 TypeScript/Vite 生产构建及 19 组单元测试（142 个用例，含 `test_multimodal_private_base.py`）全部通过（`cloud_gpu_tested=false`）。

## AetherHub v2 桌面重构（2026-11-26）

1. **脱离浏览器成为独立桌面软件**：新增 `desktop.py`（基于 `pywebview` 复用 Windows 系统 Edge WebView2 + `pystray` 系统托盘），窗口关闭自动最小化至托盘保持 `/v1` 网关与隧道在线；`launch.py` 与 `启动工作台.cmd` 直接无黑窗拉起独立桌面端。
2. **极简浅色工业风前端重做**：在 `frontend/` 采用 Vite + React 19 + TypeScript + Tailwind CSS v4 重写 UI（编译产物输出至 `web/`），收敛为 4 个清爽主视图（服务台 / 算力节点 / 模型库 / 运行记录）+ 右侧 2 步快速部署抽屉 + 内置流式试聊抽屉 + 连接信息与代码片段弹窗 + `/api/events` SSE 实时推送。
3. **新增本机 GPU 算力后端**：新增 `compute/local.py`，支持自动探测本机 GPU、本机 Ollama（列表、按需拉取、预热、显存释放）以及托管 `llama-server`（GGUF SHA256 校验下载、受管端口启停与 PID 归属保护）。全部云算力平台（魔搭 NVIDIA/AMD、Kaggle 双 T4、Colab T4/A100、Radeon Cloud、自有 SSH NVIDIA）完整保留并收口到统一节点视图。
4. **彻底断舍离与内置统一 `/v1` 网关**：
   - 移除 SillyTavern/听雨楼专项耦合（`applications/`、`external_client.py`、`tingyulou.png`）、外部 Magpie `:3425` 强耦合（`routing/`）、三步向导、算力部署台、“一键画只小猫”与专用画图页（`image_recipes.py`、`image-recipe-worker.py`）以及未实测候选包袱（`model-library.json`）。
   - AetherHub 自带 `/v1/models` 与 `/v1/chat/completions` 升级为内置统一网关，支持全局 Master Key（一键接入全部已部署模型 + 密钥轮换）与单模型隔离 Key，修复 SSE 中段异常与停机 `StopIteration` 隐患，改用共享 `ClientSession` 连接池与 `web.AppKey`。

---

## 历史记录（v1 基线归档）

更新日期：2026-11-24。此文件保存项目事实和验证边界，不保存账号、令牌及即时云GPU状态。

2026-11-24 已建立 Git 首次基线提交（`main` 分支 `c201c54`，101 个文件，`.gitignore` 新增 `/dist/` 排除大体积发行包并移除 3 个未引用的空 `untitled*.excalidraw` 画布）。随后按 `MODULES.md` 顺序完成后端首批模块化拆分：新建 `applications/tavern.py`、`routing/magpie.py`、`compute/{kaggle,radeon,modelscope,colab}.py` 与 `services/image/recovery.py`，`providers.py`、`language_options.py` 与 `service_lifecycle.py` 收拢为保留原公开入口的向后兼容门面。同步扩展 `verify.py` 源码清单覆盖上述新包目录、修补 `browser-smoke.mjs` 读取 `DevToolsActivePort` 后的首次连接竞态，并新增 `test_modular_boundaries.py` 5 项边界测试。重构后执行 `python -B -X utf8 verify.py --browser` 通过 **209 项**本地测试、语法及四档隔离浏览器联调（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`）。随后在空闲状态安全重载本机 18090 后台进程（保留原有 `AETHERHUB_PAUSE_STATUS_PROBES=1` 模式，未操作真实云 GPU 或 Magpie），核对首页 HTTP 200 与既有待选模型、主路由、服务列表一致。验证通过后仅更新文档与提交记录。

2026-11-21 隔离源码已修复首页/部署清单状态文案、失败任务的精确只读记录，以及浏览器前进/后退的视图和滚动恢复。`python -B -X utf8 verify.py --browser` 的 201 项本地测试、语法与隔离浏览器通过（`logs/verification/20261121T062947472575Z/report.json`）。另以独立 Orca 浏览器复走。未应用到现用 18090 实例、未操作真实云 GPU 或推理。

首页「一键画只小猫」和模型服务页的 Qwen-Image 2.1 入口使用独立生图任务。首次准备魔搭 NVIDIA 的工作环境和权重，之后可复用。云端返回的图片经过本机校验后可预览和保存。模块交接和验证边界见 `docs/modules/media/README.md`。

2026-11-19 已在魔搭 NVIDIA A10 验证推荐版本 Q4_K_M 的真实试画。工作台接回原云端任务并成功返回 1024 × 1024 的水彩橘猫 PNG。

魔搭 NVIDIA 聊天部署已加入 Ollama 安装包选线和并行续传。该实例对同一固定文件的加速线路单次采样为 14.4 秒收到 3.19 MiB，旧 GitHub 线路单次采样为 13.09 秒收到 32 KiB。采样之后实例停止，整包实机吞吐量仍待复核。

## 产品与代码

- AetherHub · 以太中枢统一管理算力、模型服务和应用。SillyTavern／听雨楼可作为外部客户端接入。
- 本地服务入口为 `app.py`，地址 `http://127.0.0.1:18090/`；桌面启动由 `launch.py` 和 `启动工作台.cmd` 负责。入口信息不等于本轮检查了服务存活。
- 当前运行代码主要在项目根目录与 `web/`。模块地图、七个模块接手文档和协作说明已建立；后端尚未迁入七模块目标代码包。前端已在 `web/js/` 内按请求工具、目录与工作区拆分脚本，`web/app.js`保留事件绑定和启动。
- 已于2026-11-17在本项目目录初始化本地Git仓库，当前分支名为main；首次提交尚未建立，未配置远程仓库，也未创建独立工作树。独立聊天共享同一工作目录时，仍避免同时写同一文件。
- `.gitignore`排除config.json、private/、logs/、本地缓存、环境与模型权重等文件；可提交的config.example.json仅提供示例路径，不覆盖现有配置。

## 上一轮功能基线

- 模型目录共11项，其中8项新GGUF固定了revision、文件大小和SHA256；新增组合仍是候选。
- 魔搭NVIDIA、魔搭AMD、Kaggle各有9个选择；Colab T4有6个选择。Radeon和已有A100保留原Q6专用入口。
- 支持独立部署和部署后绑定听雨楼；模型/上下文使用不同连接、服务标识、目录和端口。
- 原有中文偏好、女掌柜、随机配图60%和轻量酒馆健康检查属于需要保留的应用行为；这些偏好本轮未重新读取用户设置或进行实际聊天复测。
- 视频、语音、向量的登记类型已预留，不能据此宣称其模型已部署。

## 验证证据

- 上一轮报告 [model-catalog-verification.json](logs/model-catalog-verification.json) 记录时间为2026-11-17 17:50（+08:00）：50项测试通过、四种窗口宽度的浏览器测试通过，原应用绑定与设置文件保留。
- 该报告明确 `new_gpu_combinations_tested=false`。新增模型的GPU实机推理未完成，不能把脚本/HTTP/页面验证当成实机通过。
- 模块地图阶段只建立了协作文档并核对入口；之后补充了下述回归能力。代码目录迁移与真实云GPU推理仍未执行。

## 跨模块回归能力（2026-11-17）

- 新增 `verify.py` 统一语法/测试入口、可选隔离浏览器检查、受测源码一致性检查和通过后的源码检查点；现有产品接口未改动。
- `CONTRACTS.md`记录现有字段与行为，`test_contracts.py`补充6项本地HTTP兼容检查。该阶段共56项测试及隔离浏览器流程通过；历史汇总见 [回归验证记录](logs/regression-verification.json)。后续59项结果见下方集成与文档调查记录。
- 在临时源码副本中故意删除前端依赖的catalog字段，检查以非零退出且不创建通过检查点；零测试和验证期间源码变化也被拒绝。演练见 [故障演练记录](logs/contract-mutation-verification.json)。
- 旧Kaggle关闭测试在HTTP响应确认后读取线程标记存在竞态，已改为有界等待；运行关闭逻辑保持原样。
- 使用与回退范围见 [回归说明](docs/REGRESSION.md)。源码检查点不包含用户设置、凭据、权重或云磁盘；已初始化Git，尚未建立提交基线或接入自动发布拦截。

## 核心窗口修复与并行集成（2026-11-17）

- 核心窗口修复历史记录按时间取最新25条，以及Radeon恢复成功后重新登记服务状态；文件为 `jobs.py`、`providers.py`，新增 `test_core_jobs.py`。未修改前端或目录模块，公开字段与任务阶段不变。
- 三项新增隔离回归通过。首次浏览器检查在导航处失败（`logs/verification/20261117T124204881777Z/report.json`），该次受测清单中HTML引用的 `web/js/workspace.js` 尚未存在；检查后该文件已出现。随后重新运行 `python -B -X utf8 verify.py --browser`，59项测试、语法、四种窗口宽度与隔离启停联调均通过，受测源码一致性通过，报告见 [核心集成验证](logs/verification/20261117T124432547702Z/report.json)。此结果覆盖该次受测源码；前端或目录后续修改仍由对应窗口验证，不表示其优化任务已经结束。
- 此次只处理上述两项核心缺陷；Colab归属/关停、应用绑定部分提交、实际上下文核验及取消后路由操作仍未修复。没有执行真实云GPU恢复或停机。

## 模块文档调查与前端交接（2026-11-17）

- 调查报告：[模块文档与交接调查](docs/reports/module-documentation-investigation-20261117.md)。核对了七模块README、共享文件职责及既有验证证据；前端README已补齐拆分记录，catalog专项建议尚未实施。
- 最新已核对的整体验证为 [前端复验报告](logs/verification/20261117T125112467636Z/report.json)：59项本地测试、语法与隔离浏览器检查通过，`cloud_gpu_tested=false`。2026-11-17 12:51:44 UTC核对时，其所列文件SHA256全部与当前文件一致；本次文档调查没有重新运行测试，随后仅新增报告并同步本状态文件。后续源码修改仍需相应验证。
- 调查指出模块地图、核心示例测试命令、应用README参数名及旧记录阶段标注存在文档问题。后续文档收尾已同步前端脚本组职责、补入`test_core_jobs.py`/`test_contracts.py`并纠正`settings_patch(settings, language=None)`；未修改运行接口。原调查报告保留调查时快照，阶段性旧记录仍按对应日期与后续交接解读。

## 本轮agent协作（2026-11-17）

- 用户授权直接联系其他agent并分配任务。查询时没有可联系的其他运行会话，故启动一个会话内catalog子代理；它不代表原独立窗口。文件分工见[本轮协作范围](docs/WORKING_IN_MODULES.md)。
- catalog子代理已完成`model_artifacts.py`的损坏.part隔离恢复、严格Range校验、网络/磁盘/回调错误分类和Ollama最终success判定；新增`test_model_artifacts.py`32项边界测试，并在`test_model_library.py`补充worker分发检查。局部54项通过，随后停止写入，由主会话检查实现并统一验收。AMD/NVIDIA上传及Kaggle内嵌当前helper，无需修改worker源码；已有云端副本不会自动更新，Colab独立下载实现不在本次修复覆盖内。
- 主会话执行`python -B -X utf8 verify.py --browser`，**92项本地测试、Python/前端语法、四种窗口宽度、导航/选择/筛选及隔离三级关闭全部通过**，验证期间受测文件一致；报告见[本轮集成验证](logs/verification/20261117T134748117309Z/report.json)。验证结束后仅补交接文档，未再改运行源码。没有访问真实云资源/生产应用、下载权重或进行GPU实测。
- 下载修复阶段结束时，端口稳定映射、目录集中校验、元数据来源核验和四项原审查问题仍待处理；端口映射已在下方原会话协作阶段完成。坏.part会保留为隔离文件，可能占额外磁盘；同一目标仍要求单worker写入，本次未增加跨进程锁。

## 原Codex与Antigravity协作验收（2026-11-17）

- 通过Orca工作区发现并联系了两个原聊天；此前Claude专用会话查询没有覆盖它们。Codex负责稳定端口实现，Antigravity负责只读前端验收，双方确认分工并在交接后停止写入。
- Codex修改`model_catalog.py`，新增`test_catalog_ports.py`17项测试；固定16行模型/上下文端口分配，并集中检查分配缺失、格式/范围、同平台远端冲突、魔搭NVIDIA/AMD合并本机桥接冲突与旧端口保留。不依赖展示顺序，新增组合必须显式分配；64个公开选择和58个新部署映射与修改前快照零差异，完整public目录保持一致，无需迁移旧连接。局部47项通过，证据见[端口修复报告](logs/catalog-ports-20261117/report.json)。
- Antigravity完成[前端验收报告](docs/reports/frontend-acceptance-20261117.md)，未改运行代码。复用已有92项与浏览器证据，针对缺口补充临时fixture检查，报告3项P1：断线恢复后错误提示残留、403纯文本响应解析失败、目录选卡重绘丢失键盘焦点；另有选择徽标、应用链接、复制/可访问性等问题，仍待修复。登录态/额度和逐服务在线状态是需求建议，尚未增加接口字段；报告优先级是该窗口评估，不代表现有自动化已覆盖这些失败路径。
- 双方停写后，主会话运行`python -B -X utf8 verify.py --browser`，**109项本地测试、语法与隔离浏览器全部通过**；受测文件一致，报告见[稳定端口整体验证](logs/verification/20261117T141524293497Z/report.json)。验证后仅补交接文档；前端新发现问题仍存在，不能用本次通过宣称已修复。没有真实云GPU、生产应用或权重下载操作。
- 上述端口验收时前端三项P1尚未修复；后续Antigravity已完成断线恢复提示、非JSON响应兜底与选卡键盘焦点修复，并补齐“操作错误→连续断线→恢复”保留有效提示、新任务丢弃过时提示的边界。主会话核对后执行`python -B -X utf8 verify.py --browser`，**109项本地测试、语法与隔离浏览器全部通过**；新增P1断言通过，浏览器异常为空，受测文件SHA256一致，报告见[前端P1整体验证](logs/verification/20261117T143130871131Z/report.json)。验证后仅补交接文档；未操作真实云GPU、生产应用或下载权重。
- P1验收阶段尚余前端P2/P3、后端只读状态字段、catalog结构与来源核验及四项原审查问题；后续P2与结构校验进展见下节。任务阶段错误消息空值回退已在P1提示重建中补充。

## 前端P2与catalog结构校验验收（2026-11-17）

- Antigravity完成五项P2：改回已保存选择复位dirty、听雨楼链接使用实际地址并处理空值、复制按钮合法结构/可访问名称与空值禁用、切换视图置顶且轮询保留滚动、部署自动保存后的阶段反馈。主会话要求补强部署测试后，模拟后端独立保存新选择，成功/任务冲突/保存失败三分支均核对后续轮询、当前绑定与POST次数；不自动重试写请求。局部证据：`logs/frontend-p2-report.json`。
- Codex完成`model_catalog.py`集中结构校验，新增`test_catalog_validation.py`30项测试，端口扩展fixture仅补合法manifest。校验模型/平台唯一性、消费字段、上下文与默认值、manifest引用和固定字段、安全文件名；保留旧Ollama/外部Q6入口。manifest按文件元数据缓存并在变化后重检，library仍需重新导入；结构通过不代表引擎或GPU可用。局部77项通过，主会话核对源码哈希及快照：公开目录、64个选择与58个部署映射零差异。证据：`logs/catalog-validation-20261117/report.json`。
- 双方完成文档并停写后，主会话执行`python -B -X utf8 verify.py --browser`，**139项本地测试、语法与隔离浏览器全部通过**，P1/P2断言通过、浏览器异常为空、受测文件SHA256一致。最终报告：[P2与目录校验整体验证](logs/verification/20261117T154824012549Z/report.json)。验证后仅补交接文档；未执行真实云GPU、生产应用、权重下载、来源/许可证在线核验或Git发布。
- 剩余：前端P3三组事项、core/compute只读登录态/额度/服务在线字段、catalog来源与许可证证据，以及此前暂缓的四项核心问题。完整分工与交接见`docs/WORKING_IN_MODULES.md`。

## 前端P3与核心缺陷处理（2026-11-18，已完成本地集成验收）

- Antigravity完成历史选中行与错误详情清理、CSRF未就绪写控件禁用及就绪恢复、40 GiB筛选；局部报告`logs/frontend-p3-report.json`通过。统一浏览器回归确认历史唯一选中、错误后隐藏旧详情、无CSRF零POST、令牌恢复后控件可用及30/40 GiB筛选差异。
- Codex完成四项核心修复：Colab复用要求已有归属证据，关闭核对当前assignment URL哈希、连接runtime_id与marker三方一致；听雨楼绑定读取真实设置/预设基线并在失败后恢复与回读；核对Ollama/llama.cpp运行实例的上下文配置；取消贯穿复用、准备、阻塞验证和后续路由/推理边界。
- 首轮哈希差异、既有未选中预设保护、附属安装前置、HTTP契约与停止脚本执行证据等缺口均已返工。最终局部72项通过，主会话核对10份源码/测试和3份README交接哈希全部一致，随后双方停写。较早63/64/68项交接及不完整runtime身份声明由最终报告取代。审查过程与闭环见[核心交接审查](docs/reports/core-followup-review-20261118.md)。
- 主会话执行`python -B -X utf8 verify.py --browser`，**159项本地测试、Python/前端语法与隔离浏览器全部通过**；四档宽度1440/1024/768/390、P1/P2/P3断言及隔离三级关闭通过，关闭后控制面仍响应，浏览器异常为空，受测源码SHA256一致。最终报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)。验收后仅更新交接文档，不重跑未变化的产品源码。
- 验证仅使用Mock、临时目录、隔离本地HTTP与测试子进程，`cloud_gpu_tested=false`；未操作真实云、生产SillyTavern、用户凭据、权重或Git发布。HTTP多步骤绑定仍非原子，恢复无法确认时为`unknown_partial`；应用已绑定但工作台写盘失败为`application_applied_workbench_uncommitted`；Colab模型停止不等于GPU会话释放。
- 剩余范围：平台只读登录态/额度/逐服务在线字段、catalog来源与许可证证据、真实GPU及生产应用联调。HuggingFace服务本会话连接超时，未完成在线来源核验；这些事项未自动扩展为新任务。

## AetherHub 界面、自定义模型与客户端接入（2026-11-18）

- 前端提供浅色和深色主题、模型服务页的 Hugging Face 量化选择及连接设置页的外部客户端配置。共享 OpenAI 兼容网关地址为 `http://127.0.0.1:3425/v1`。
- `hf_hub.py` 读取公开仓库的根目录单文件 GGUF，记录提交版本、大小和 SHA256。导入记录保存在 `private/custom-models.json`，部署时由云端下载校验。动态目录候选平台为魔搭 NVIDIA／AMD、Kaggle 双 T4 和 Colab T4。
- `app.py` 增加模型解析、添加、移除和外部客户端配置接口。`/api/state` 保留 `app` 兼容字段，并增加 `brand` 和连接摘要。接口约定见 [CONTRACTS.md](CONTRACTS.md)。
- 原会话完成 163 项本地测试、语法检查和隔离浏览器验证，四档宽度为 1440／1024／768／390，1440 宽度另有深色截图。报告见 [AetherHub 原验收](logs/verification/20261118T083750245271Z/report.json)。报告中的 Hub 解析使用测试数据。
- 接手后以公开仓库复现了 LFS 字段兼容问题。解析现兼容 `lfs.sha256` 和旧格式 `lfs.oid`。请求限流时会尝试配置允许的下一个来源，均不可用时保留 HTTP 429 状态和重试提示。
- 接手回归通过 164 项本地测试、语法检查和四档宽度的隔离浏览器联调，浏览器异常为空。验收后仅追加本节的结果记录。报告见 [接手回归](logs/verification/20261118T113215870652Z/report.json)。
- 使用 Hugging Face 官方响应中的真实元数据，在临时工作区复测 `Qwen/Qwen2.5-0.5B-Instruct-GGUF` 的 9 个量化文件并导入 `Q4_K_M`。本机控制后台加载新版后，首页 HTTP 200，原配置、主路由和待部署选择核对一致。在线解析复验因官方直连超时且镜像 HTTP 429 未返回文件，接口提供了两处原因。此轮未下载模型权重或启动云 GPU 部署。
- 随后的联网修复确认共用 HTTP 会话关闭了代理，且仅设置 `NO_PROXY` 时 Python 的默认代理发现会漏掉 Windows 代理。Hugging Face 元数据查询现在单独读取代理配置，连不上代理时尝试直连。新版已加载到本机后台，原配置、目录记录、主路由与部署选择均通过一致性核对。
- 本机工作台通过官方源在线查询 `Qwen/Qwen2.5-0.5B-Instruct-GGUF`，实际返回 9 个量化。Playwright 核对页面列表，在隔离工作台用同一在线查询导入 `Q4_K_M`，刷新后仍能选中，并核对落盘清单。语法、166 项本地测试和隔离浏览器联调通过。见 [在线验证](logs/hf-online-20261118T120848Z/result.json) 和 [完整回归](logs/verification/20261118T120706937626Z/report.json)。
- 使用现有权重下载器在本机临时目录下载固定版本 `SmolLM2-135M-Instruct-IQ3_XS.gguf`，文件大小 88,202,080 字节，GGUF 文件头与 SHA256 校验通过。见 [权重验证](logs/hf-online-20261118T120848Z/artifact.json)。云端 GPU 部署没有在本轮执行。

## 三步部署体验（2026-11-18）

- 概览以「部署模型」和任务进度为主，增加直达已登记服务的入口。三步向导可使用现有选择、从模型库选模型或从 Hugging Face 导入；根据目录筛选适配算力，确认后复用独立部署或设为主路由的任务接口。通过网关验证的部署会显示客户端需要的地址和模型名称。
- 额度与状态沿用已有平台说明和工作台登记信息。Tabler 1.7.5 步骤条和状态样式以本地文件提供。新界面复用 `/api/selection`、`/api/jobs` 和 `/api/state`，没有新增后端接口。
- 166 项本地测试及 1440／1024／768／390 四档隔离浏览器检查通过。验证覆盖确认前零提交、返回保留选择、提交失败保留确认单、成功后显示连接信息。实际工作台走到确认单并返回模型管理，浏览器无异常且无写请求。部署测试使用隔离处理器，未启动真实云 GPU。[回归报告](logs/verification/20261118T134049640809Z/report.json)

## 算力状态、下载进度与并行部署（2026-11-18）

- 三步向导展示全部六个算力选项，标明模型兼容性。`GET /api/compute/status` 在独立进程查询登录、实例和账号额度，区分未知数值、真实零值及上次查询结果。
- 模型运行环境和权重下载支持来自魔搭 worker 的实际字节计数。概览可切换任务、单独取消本机等待，模型库可在部署中查询 Hugging Face 并忽略过时的查询响应。
- `jobs.py` 按算力分配任务并隔离配置与取消事件。共享网关更新串行，同一算力资源及全局启停保留互斥。兼容字段和原有调用入口见 `CONTRACTS.md`。
- `python -B -X utf8 verify.py --browser` 通过 173 项测试、语法与四档隔离浏览器检查。隔离联调验证了第二张 GPU 提交、查看两单的进度、单独取消和并行查询 Hugging Face。报告见 [并行部署回归](logs/verification/20261118T143322451249Z/report.json)。本机后台已重载；实际页面只读核对了 `Qwen2.5-7B-Instruct · Q2_K` 的六张卡、四项兼容选择和平台快照，存量配置与历史保留。本轮没有启动新的真实 GPU 部署。
- 聊天模型导入增加生图权重识别，旧 Qwen-Image 记录保持可见，新语言任务会在访问 GPU 前拒绝这些权重。下载区显示最近一次上报时间。175 项测试、语法和四档浏览器检查通过，实际页面只读核对了下载时间显示。此次核对未修改云端任务。见 [生图权重识别回归](logs/verification/20261118T151456944852Z/report.json)。

## 跨聊天读取顺序

1. `AGENTS.md`。
2. `MODULES.md` 与本文件。
3. 所负责模块的 `docs/modules/<模块>/README.md`。
4. 当前需求涉及的源码、配置结构和测试；具体环境状态需要时再现场核对。

进度留在各模块README中；公共接口、目录迁移和整体基线变更更新本文件。新的验证结果覆盖旧结果时说明范围，不把历史记录写成实时状态。

## 可分发的文字与文生图首版候选（2026-11-19）

批量部署、机器接入、按部署隔离的 OpenAI 接口、ComfyUI 入口与便携首装已接入。Kaggle 双 T4 真实部署 Llama 3.2 3B Q4_K_M 后通过独立 SDK 普通及流式推理，验证记录见 `logs/release-live-text.json`。原 ComfyUI 魔搭报告中的 1024 × 1024 图片已复核 RGB 哈希。当前魔搭实例处于停止状态，平台在点击启动后要求本人滑块验证，新版本端到端生图仍需复验。

- 2026-11-19 最终源码执行 `python -B -X utf8 verify.py --browser`，193 项测试及隔离浏览器回归通过，报告 `logs/verification/20261119T134227902336Z/report.json`。发行候选 ZIP 从干净目录启动，确认独立配置、重复启动复用和未授权请求返回 401。重载本机后台后，现有 Kaggle 文字服务通过 OpenAI SDK 返回 23。魔搭滑块仍需本人完成，新版文生图真实部署未完成验证。

- 2026-11-19 魔搭人工启动验证后，真实提交 Qwen-Image 2.1 Turbo INT8。平台报告既有模型/环境完整，本次权重下载量为零；复用环境启动 ComfyUI，A10 实际生成并验证 1024×1024 PNG，约 51.79 秒。部署行及服务登记均为 success/ready，独立 Kaggle 文字服务仍 ready。隔离的本地 ComfyUI 首页 HTTP 200、系统状态 HTTP 200，13 节点基础工作流下载 HTTP 200。ComfyUI 可在本机打开 `http://127.0.0.1:18189/`。该 URL 属于运行工作台的电脑，其他设备不能直接访问。

- 2026-11-20 修复生图等待任务与云端实际状态不同步：首次开机仍等待平台启动；连接时确认运行后若实例停止，任务检查工作台专属实例状态并结束本机等待，无法确认平台状态时报告需复核。旧画图入口和部署清单页显示魔搭运行/关机/状态待刷新，活动任务不会仅凭本机锁显示成 GPU 正在运行。测试覆盖关机复核、首次等待和三类页面提示。
- 2026-11-20 本轮整体复验通过196项和隔离浏览器检查，报告 `logs/verification/20261119T162813960860Z/report.json`。重载本机后台后魔搭状态为 stopped，`/?draw=Q4_K_M` 浏览器实测显示「GPU 已关机」，提交按钮禁用；旧生图等待任务已结束，原已验证生图服务记录和图片保持可见。


2026-11-20 本机真实走通作品下载、ComfyUI 工作流出图、Kaggle 文字客户端普通与流式请求。部署结果按状态分区并支持单项撤销。`python -B -X utf8 verify.py --browser` 通过 200 项与隔离浏览器，报告 `logs/verification/20261120T124245191500Z/report.json`。后台重载后实际页面显示 2 个不同服务、4 项未成功；当时魔搭 GPU 运行但 ComfyUI 已退出，Kaggle 文字仍能推理。Windows RC2 从干净目录以自带 Python 启动，并验证撤销、刷新及空账号隔离。证据在 `logs/walkthrough-20261120-202129/`。

- 2026-11-21（首页与客户端接入，隔离交付）：首页已部署文字/生图卡打开带类型筛选的结果，最近任务以持久化 ID 打开详情。单模型接口继续使用 `wb-…` 客户端模型 ID；外部客户端默认无选择，统一网关放在独立高级区。此变更只在隔离副本开发和验证，尚未发布到 18090。

- 2026-11-21（#5 控制台视觉样板，隔离）：概览缩短为单标题与单主动作，部署清单分开模型、平台、部署结果、可用性与历史验证，单模型接入弹窗与高级区同步整理。只在隔离副本验证，未发布到 18090；规范见 `docs/modules/frontend/SERVICE_CONSOLE.md`。

- 2026-11-21（#6 单模型 ID，隔离）：文字部署新增持久化可读 ID；连接弹窗、单部署列表与聊天一致，旧 `wb-…` + 原 key 仍兼容，统一网关不变。未发布到 18090。

- #6 后的隔离候选增加可选的状态探测暂停模式，涉及核心、云算力 API 和前端状态展示。默认不变；暂停仅适用于状态探测，不代表断网、GPU 停止或推理可用。依据是候选验收包内的完整默认回归和暂停专项；不代表 18090 已上线。操作步骤见[核心调度与启停](docs/modules/core/README.md)。
