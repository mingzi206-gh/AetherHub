# 语言模型运行

模块标识：`language`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

将选定模型在选定算力上运行，验证模型身份与实际回答，登记独立接口。应用绑定和模型运行应逐步分开。

## 当前代码入口

- [language_options.py](language_options.py)：候选连接、平台准备编排、回答验证及当前路由/绑定混合逻辑。
- [modelscope-nvidia-worker.py](modelscope-nvidia-worker.py)：NVIDIA Ollama环境、显存检查与模型运行。
- [catalog-amd-worker.py](catalog-amd-worker.py)：AMD HIP/llama.cpp、固定GGUF与独立目录运行。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

prepare、check_candidate、recover_active当前是核心调用入口。verify_connection检查返回模型与实际回答。configure_gateway和apply目前在同文件，分别接入共享路由、应用绑定；独立部署不应更新active_language。

## 共享文件与交叉事项

language_options.py由本模块协调写入。Kaggle平台函数逐步移交compute；configure_gateway/apply的路由和应用行为逐步移交applications。catalog提供模型清单，compute提供实际算力连接。

## 相关验证

魔搭 NVIDIA 的 Ollama 安装包由 `runtime_download.py` 从部署实例测速选线。支持字节区间的线路按六路下载并顺序写入已有断点，备用线路整包响应时先比对已有前缀。只有大小与固定官方 SHA256 都通过的文件才用于安装。在支持硬链接的工作区，其他模型可复用同一安装包。等待超时以最近一次下载量增长或阶段变化计算。对应回归见 `test_runtime_download.py`。

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_model_options.py test_modelscope_options.py test_model_library.py
```

本机测试覆盖参数传递、生成脚本、选中模型身份和本地HTTP，不代替GPU性能/上下文质量/工具调用实测。Linux worker不能直接作为Windows后台服务运行。

## 待推进的最小任务

- 拆出平台提交和应用接入，让语言模块集中处理运行与验证。
- 在选定GPU上对少量候选做速度、中文、上下文与工具调用对比，并保留证据。
- 保持不同模型和上下文的连接、目录、端口及停止目标独立。

## 进度与交接

- 2026-11-18：语言任务提交和准备入口检查已识别的生图 GGUF，遇到此类旧记录时在接触 GPU 前给出使用 ComfyUI 的提示。
- 2026-11-18：`modelscope_adapter.py` 选取实际 worker 报告的运行环境、权重或模型分块计数，通过 `deployment_progress.py` 更新任务阶段。总量未知时保留已下载量。不同算力可独立准备，Radeon 和其他平台复用同一共享网关更新锁。下载续传回归在 `test_model_artifacts.py`，任务状态回归在 `test_parallel_deployments.py`。
- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 本轮只新增协作文档，未迁移本模块运行代码，也未重新执行上述测试。上一轮整体验证以PROJECT_STATE链接的报告为准。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

- 2026-11-18（听雨楼绑定、实际上下文与取消）：`providers.recover_tavern`先预检设置、工作流与扩展目录，使用真实 SillyTavern POST `/api/settings/get` 返回的JSON字符串设置和并行预设名称/内容数组读取基线后才写入。覆写前读取目标预设存在性及原内容；超时失败后恢复原设置与原预设，只有确认不存在的新预设才调用delete；恢复后核验模型路由、context、preset和选中profile。workflow/extension安装失败或取消发生在绑定写入前。`language_options.apply`不提前修改任务快照，JobManager持久化成功后更新内存；磁盘提交失败而应用绑定已应用时为attention。Ollama `/api/ps`与llama.cpp `/props`用于运行实例上下文配置核验，不代表长上下文质量实测。Magpie、连接复用、候选核验和Kaggle检查/提交边界增加取消检查。最新局部命令共72项通过，受测Python文件`py_compile`通过；未连接真实服务或下载权重，整体验收待主会话执行。

- 2026-11-18（最终返工收尾）：最终返工：状态式fixture覆盖正常保存、新预设已接受后超时、已有未选中预设恢复、settings已接受后超时、回滚失败以及context/profile回读不一致；缺少预设清单时拒绝覆写。附属workflow/extension失败与取消均先于绑定写入；部分安装可保留，取消不承诺撤销。prepare与Kaggle验证透传cancel且不吞Stopped，上下文元数据返回后即使chat=False也检查取消。固定GET /api/ps桥接验证错误/缺失Bearer、非Ollama及非法路径/方法均拒绝。最终局部72项通过，报告 `logs/core-followup-20261118/report.json`，整体验证由主会话执行。

- 2026-11-18（主会话统一验收）：双方停写后执行`python -B -X utf8 verify.py --browser`，159项本地测试、语法与隔离浏览器通过，异常为空，受测源码哈希一致。报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)。本条取代上述等待整体验收的阶段描述，验收后仅补文档。涉及core/compute/applications共享绑定、上下文核验与取消边界；测试仅为Mock/临时目录/本地HTTP，未连接真实GPU或生产应用，也不证明长上下文质量。HTTP恢复无法确认仍为unknown_partial，附属安装可能保留；不自动开始实机联调。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：language（语言模型运行）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/language/README.md。
本次目标：优化语言模型运行与验证，先定位选定模型和平台，保留当前应用绑定。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

真实 Kaggle 双 T4 上 Llama 3.2 3B Q4_K_M 通过 8192 上下文检查；使用发给客户端的密钥，通过独立 OpenAI SDK 的模型列表、普通回答、流式回答和错误密钥校验。


2026-11-20　真实 Kaggle 首次提交后出现账号误报，重试复用了账号内的同一 RUNNING 任务。修正回执处理，识别 SDK 的 ref/url，对不确定的回执只查当前账号精确匹配的活动任务。回执分支在隔离测试覆盖，本轮没有再提交一单复测。真实 SDK 普通调用和流式追问均返回；彩笔题返回 15、10，正确值为 47、42。重载后文字接口再次返回「冰块」。

- 2026-11-21（首页与客户端接入，隔离交付）：主路由激活不再同步外部应用。单部署的连接弹窗仍复制原 `wb-…` 接口模型 ID；高级区说明共享网关用于多模型，而不是连接单模型的前置步骤。

- 2026-11-21（隔离 #6，续上条）：单部署的连接弹窗改为显示并复制持久化可读 ID；客户端列表和聊天同用该值，旧 `wb-…` 与原 key 仍可直接聊天。新建及重连不改内部部署 ID；Magpie 已有路由不变。

- 2026-11-24（解耦平台与路由）：将 `language_options.py` 中的 Kaggle 平台函数迁至 `compute/kaggle.py`、Magpie 路由配置迁至 `routing/magpie.py`，原文件保留向后兼容门面并聚焦语言连接校验与编排。整体验证 `verify.py --browser` 209 项通过（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`）。
