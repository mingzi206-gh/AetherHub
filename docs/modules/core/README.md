# 核心调度与启停

模块标识：`core`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

本地控制接口、任务快照与互斥、取消等待、模型服务登记，以及应用/模型/GPU三级生命周期。

## 当前代码入口

- [app.py](app.py)：本地aiohttp接口及健康检查轮询。
- [jobs.py](jobs.py)：JobManager、任务阶段、结果持久化和取消。
- [managed_services.py](managed_services.py)：独立模型服务登记与公开信息。
- [service_lifecycle.py](service_lifecycle.py)：停止计划、具体停止流程和关闭核对。
- [launch.py](launch.py)：桌面后台启动。
- [启动工作台.cmd](启动工作台.cmd)：现有命令入口。
- [providers.py](providers.py)：尚未拆分的整合实现；暂由核心协调写入。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

JobManager.start(action, selection=None, target=None)、snapshot()、history()、history_job(job_id) 和 stop()。阶段处理函数接收(config, emit, cancel)。managed_services登记模型，应用绑定通过独立配置表达。/api/state中已登记不等于在线。

2026-11-21　隔离修复：任务历史可按确切 ID 读取，不受最近 25 条限制。部署任务保存模型与平台展示名，旧记录仅按可靠任务关联补全。共享 ComfyUI 健康检查注明被探测地址，防止其他地址的探测结果用于当前服务卡。本地 API 回归、201 项全量测试与隔离浏览器通过；未操作真实云服务。

## 共享文件与交叉事项

当前providers.py与service_lifecycle.py包含其他模块的实现，修改时列明函数范围。gateway.py提供公共错误、文件写入和连接能力，其实现暂由compute模块协调。

## 相关验证

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_workbench.py test_service_lifecycle.py test_core_jobs.py test_contracts.py
```

这些检查覆盖本地任务、HTTP和受控子进程/替代实现，不证明真实云端停机与停机后数据保留。关闭应用、模型和GPU的范围必须分别验证。

## 待推进的最小任务

- 从providers.py中分批提取云端、应用和媒体实现，保留旧入口。
- 让service_lifecycle.py负责计划与结果，平台实现由compute执行。
- 记录公共接口变化，保持deploy_language不会隐式更改听雨楼绑定。

## 进度与交接

- 2026-11-18：待部署选择保存和新语言任务提交先检查模型用途，拒绝已识别的生图权重，历史任务仍可读取。
- 2026-11-18：`jobs.py` 按算力资源分配活动任务，分别记录阶段、结果与取消状态。`app.py` 新增算力状态接口和 `jobs` 列表，保留 `job`，支持按 ID 取消本机等待。并行准备、同算力阻挡、共享网关串行与单任务取消由 `test_parallel_deployments.py` 和浏览器回归覆盖。
- 2026-11-17（文档收尾与任务分工）：模块测试示例补入`test_core_jobs.py`及`test_contracts.py`；模块地图同步前端脚本组职责；应用模块文档纠正`settings_patch(settings, language=None)`参数名。用户授权agent协作后，主会话向一个catalog子代理分配损坏.part恢复与Ollama导入流判定修复；本轮文件范围见`docs/WORKING_IN_MODULES.md`。其交接后主会话已执行`python -B -X utf8 verify.py --browser`：92项本地测试、语法、四种宽度及隔离浏览器联调通过，受测文件一致；报告`logs/verification/20261117T134748117309Z/report.json`。验证后仅补交接文档，未操作真实云GPU或生产应用。此前59项报告保留为历史版本证据。

- 2026-11-17（核心修复）：`jobs.py:history` 改为先按任务时间排序再截取最新25条，损坏JSON不占返回名额；`providers.py:recover_language` 在Radeon恢复及路由配置成功后重新登记该部署，清除旧stopped状态。新增 `test_core_jobs.py` 三项隔离回归，覆盖历史乱序/损坏记录、恢复成功、恢复失败，以及其他服务状态与待选模型保留；修改前两项失败，修改后三项通过。未改 `web/`、`browser-smoke.mjs` 或目录模块源码，未更改公开字段和任务阶段；其余四项审查问题暂不处理。`python -B -X utf8 verify.py --browser` 最终通过59项测试、语法、四种窗口宽度及隔离启停联调，受测源码一致性通过；报告 `logs/verification/20261117T124432547702Z/report.json`。前一次浏览器检查撞上前端脚本拆分的中间状态而失败，未计作通过；没有修改前端来绕过断言。没有执行真实云端恢复/停机。

- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 2026-11-17：新增verify.py统一回归和通过后的源码检查点，补充test_contracts.py真实本地HTTP兼容检查。修正旧Kaggle关闭测试在HTTP确认后立即读取线程标记的竞态，改为有界等待；产品关闭实现保持原样。56项测试与隔离浏览器联调已通过，报告位置见PROJECT_STATE。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

- 2026-11-18（四项缺陷处理）：`jobs.py` 先将新 `active_language` 写入工作台配置文件，持久化成功后才更新内存；若听雨楼已完成绑定但该提交失败，任务以 `attention` 标记 `application_applied_workbench_uncommitted`，避免假报成功。新增隔离测试覆盖磁盘写失败，内存绑定保持旧值。共享 `notebook_model_bridge.py` 仅增加固定 GET `/api/ps` Ollama 只读代理路径，保持 Bearer、cookie刷新与错误脱敏；新增 bridge 路径及认证测试。最新返工后局部命令`python -B -X utf8 -m unittest test_model_options test_modelscope_options test_service_lifecycle test_model_library test_core_jobs test_contracts test_colab_ownership` 72项通过；受测源码`py_compile`与生成Colab停止脚本实际隔离分支执行通过。未运行整套verify，由主会话统一验收；未访问真实云、模型端或酒馆。

- 2026-11-18（最终返工收尾）：最终返工：听雨楼提交成功后回读实际绑定及目标预设；失败恢复后依据回读结果报告 restored 或 unknown_partial。工作台配置提交先持久化后更新内存。最终局部72项通过，报告及全部10份源码/测试与3份README的SHA256见 `logs/core-followup-20261118/report.json`，逐项输出见同目录 `local-tests-final.txt`。本窗口完成后停写，由主会话统一验收。

- 2026-11-18（主会话统一验收）：双方停写后执行`python -B -X utf8 verify.py --browser`，159项本地测试、Python/前端语法与隔离浏览器全部通过；隔离三级关闭后控制面仍响应，浏览器异常为空，受测源码哈希一致。报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)。本条取代上述等待统一验收的阶段描述；验收后仅更新文档，局部报告README哈希保留交接时快照。跨模块覆盖frontend/compute/language/applications；未操作真实云或生产应用，`cloud_gpu_tested=false`。应用已绑定但工作台写盘失败仍需按显式attention状态核对，未宣称HTTP多步绑定具备原子性。
- 2026-11-18（AetherHub 核心接口与任务中立化升级）：`app.py` 新增受 loopback Origin 与 `X-Workbench-Token` 保护的 `POST /api/hf/inspect`、`POST /api/models/custom`、`POST /api/models/custom/delete` 与 `POST /api/external-app`，并在 `GET /api/state` 中增补向后兼容的 `brand: 'AetherHub'`、`connections.gateway_url`、`connections.app_url` 与 `connections.external_app`；`jobs.py` 阶段文案去特定应用化，并在提交 `active_language` 时传入 `config=self.config` 支持自定义 HF 模型设为主路由；`managed_services.py` 与 `launch.py` 同步传递 `config` 与新品牌名称。新增 `test_hf_custom_models.py`，整体验证 `python -B -X utf8 verify.py --browser` 163 项测试与隔离浏览器全部通过（`cloud_gpu_tested=false`）。

## 一键试画任务

首页试画调用 `install_image`，与魔搭 NVIDIA 平台任务互斥。任务 ID 用于定位本地 PNG，任务模板在 `image_recipes.py`。等待已停止的实例时，用户可以去平台启动，工作台继续轮询。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：core（核心调度与启停）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/core/README.md。
本次目标：从providers.py提取一块职责清楚的实现，保留原调用入口和行为，并验证受影响路径。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

部署批次带幂等请求 ID、持久化行状态和按机器或显卡的互斥资源。重启后可续接。Windows 首次运行自动生成当前目录专属配置。


2026-11-20　部署申请支持逐项撤销、重复请求、进行中取消与重启后恢复。服务登记与部署成功状态一起写入，保留已经验证的服务和原批次索引。`test_release.py` 与隔离浏览器覆盖跨行隔离、重复提交、拒绝撤销已成功项、持久化和页面分区。

- 2026-11-21（首页与客户端接入，隔离交付）：`latest_job` 从持久化任务按实际开始时间及稳定 ID 得到安全摘要。模型生命周期从隐式酒馆阶段解耦；可管理本机客户端的操作仍分别执行。

- 2026-11-21（隔离 #6）：启动时仅给缺少有效别名的文字服务增加 `client_model_id`，同一部署重新验证保留原别名和 key。不会重写历史关联或改部署内部编号；失败、停机和重试流程沿用原契约。

### 临时暂停状态探测（#6 后的隔离候选）

只有新启动的工作台进程读到 `AETHERHUB_PAUSE_STATUS_PROBES=1` 才暂停；未设置或其他值保持原行为。确认无在途查询及活跃任务、且已获准重载后，先在工作台启动进程的环境中设置该变量，再按原方式启动。PowerShell 当前会话设置：`$env:AETHERHUB_PAUSE_STATUS_PROBES = '1'`；从这个会话启动，避免使用 `setx` 修改用户级环境。桌面启动器发现原进程仍健康会复用它，复用不会读取新值。

暂停时不启动首次及每 8 秒一次的服务探测，保存外部客户端后也不探测；`/api/state` 的 `health` 返回 `paused: true`、`checked_at: null` 和空 `services`。计算状态详见[云算力模块](../compute/README.md)。历史登记和 scoped key、可读 ID、旧 `wb-…` 兼容不受此开关变更。这不是通用网络隔离：显式部署、登录、同步、推理等仍可访问其对应目标，不应在只读验收中执行。

恢复前先确认常规探测允许访问其配置目标，且工作台及查询已空闲；在启动进程的环境中删除变量（PowerShell：`Remove-Item Env:AETHERHUB_PAUSE_STATUS_PROBES`），再按原方式安全重载同一个工作台。清除环境变量不会改变运行中进程；恢复成功后 `health` 不再有 `paused`，状态取决于实际探测。不要恢复旧配置或覆盖部署记录来切换此模式。

- 2026-11-24（后端模块化收拢与 18090 重载）：将 `providers.py` 中的酒馆/Magpie/Radeon/ModelScope/生图恢复实现与 `service_lifecycle.py` 中的 Kaggle/ModelScope/Colab 停机实现分别迁入 `applications/`、`routing/`、`compute/` 与 `services/image/`，原文件保留向后兼容门面。扩展 `verify.py` 覆盖新包目录，修复 `browser-smoke.mjs` 的 DevTools 启动连接竞态，新增 `test_modular_boundaries.py`。执行 `python -B -X utf8 verify.py --browser` 通过 209 项测试与隔离浏览器（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`），并在保留 `AETHERHUB_PAUSE_STATUS_PROBES=1` 下安全重载本机 18090 实例核对一致。
