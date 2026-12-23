# 云算力接入

模块标识：`compute`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

各平台账号与实例识别、Notebook连接、工作区、桥接/隧道、资源执行与平台停止操作。平台连接和模型选型分别管理。

## 当前代码入口

- [gateway.py](gateway.py)：Notebook、网络会话、公共异常与文件写入。
- [modelscope_adapter.py](modelscope_adapter.py)：魔搭NVIDIA/AMD实例和部署连接。
- [colab_adapter.py](colab_adapter.py)：选定账号、归属明确的T4与部署脚本提交。
- [colab_shutdown.py](colab_shutdown.py)：指定工作台模型目录的停止。
- [notebook_model_bridge.py](notebook_model_bridge.py)：本机到Notebook的鉴权代理。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

gateway.Notebook的request/run/put/read；modelscope_adapter.prepare_modelscope(config, emit, cancel)当前同时编排平台连接和worker提交。连接描述含模型、上下文、端口和所属部署；凭据只留在私有存储。

## 共享文件与交叉事项

Kaggle逻辑仍在language_options.py的kaggle_api/initial_kernel_state/prepare_kaggle等函数，文件由language协调。Radeon连接与登录仍在providers.py，文件由core协调。停止策略在service_lifecycle.py；按实例ID和部署目录定位，不按平台名停止所有实例。

## 相关验证

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_modelscope_options.py test_model_options.py test_service_lifecycle.py
```

多数平台检查使用替代实现和本地HTTP。真实卡型、登录、额度和实例状态需现场核实；不将旧成功记录当作当前可用。真实云GPU停止和数据恢复尚未完整验收。

## 待推进的最小任务

- 把Kaggle和Radeon接入分别迁入平台目录，逐步形成一致的实例/连接接口。
- 将平台身份与语言/生图用途分开，保留已有会话和各部署目录。
- 在有明确任务时实测选定平台，报告下载、推理和停机各自的结果。

## 进度与交接

- 2026-11-18：`compute_status.py` 通过独立、有超时的进程查询各平台现有登录与实例；Colab 返回账号 CU，Kaggle 返回账号 GPU 时数。未确认的字段显示未知。通过 `test_compute_status.py` 和隔离浏览器核对查询合并、结果分别更新、上次结果与零额度；实际平台另做只读查询。
- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 本轮只新增协作文档，未迁移本模块运行代码，也未重新执行上述测试。上一轮整体验证以PROJECT_STATE链接的报告为准。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

- 2026-11-18（Colab归属/关闭缺陷）：复用runtime只在既有`is_owned_runtime`证据通过后才补写归属；标记包含部署ID、runtime标识和远端目录并回读核对。关闭只接受完全匹配的标记，缺失或不匹配返回unknown，由生命周期转为需人工处理；模型进程端口停止证据与GPU会话仍占用分开报告，重复关闭要求runtime内持久停止回执。相关实现位于`colab_adapter.py`、`colab_shutdown.py`与`service_lifecycle.py`，隔离测试在`test_colab_ownership.py`及`test_service_lifecycle.py`。最新返工后局部72项与py_compile通过；生成停止脚本在临时目录执行未知回执、匹配回执、foreign listener及匹配子进程停止分支；未访问Colab或释放真实会话。

- 2026-11-18（最终返工收尾）：最终返工：将当前 assignment proxy URL 去除末尾 slash 后的 SHA256，与连接记录 runtime_id、ownership marker runtime_id 三方严格比较；记录和marker相同但assignment不同返回unknown，不执行停止脚本。尾slash规范化用隔离测试确认。重复停止还要求 model_stopped=true 的匹配部署回执；模型停止后 GPU 会话仍占用。最终局部72项、语法及停止脚本实际隔离执行通过；报告 `logs/core-followup-20261118/report.json`。未进行真实云端验证，停写待主会话统一验收。

- 2026-11-18（主会话统一验收）：`python -B -X utf8 verify.py --browser`通过159项本地测试、语法与隔离浏览器，受测源码哈希一致，异常为空。报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)。本条取代停写待验收描述；验收后仅补文档。Colab三方runtime身份、停止回执及生成脚本执行证据均为隔离验证，未访问真实Colab或释放GPU；模型停止仍报告GPU会话占用，归属/停止结果无法确认仍为unknown。core/language共享调用链已纳入回归，平台登录态、额度和实时在线字段未新增。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：compute（云算力接入）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/compute/README.md。
本次目标：整理Kaggle平台接入，把它从语言编排中解耦，保持旧任务、连接和鉴权兼容。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

发行包支持魔搭免费 NVIDIA 和 Kaggle 双 T4 账号接入，自有机器经 OpenSSH 验证已信任的主机指纹并识别 NVIDIA GPU。魔搭本轮由平台要求人工激活。

2026-11-20 生图流程记住已确认运行的实例，平台仍为 Stopped 时停止本机等待，并明确保留云端状态边界。尚未开机的初次部署继续等待用户启动。

- #6 后隔离候选：状态探测暂停时，普通和 `refresh=1` 的 `/api/compute/status` 同样返回 `paused: true`、`refreshing: false`、空 `platforms`；不启动状态探测子进程，不从未知推断平台可用或关机。默认模式维持既有响应。此开关不限制显式登录、部署或其他云端动作；启停见[核心调度与启停](../core/README.md)。

- 2026-11-24（平台包提取）：新建 `compute/kaggle.py`、`compute/radeon.py`、`compute/modelscope.py`、`compute/colab.py`，分别承接原分散在 `language_options.py`、`providers.py` 与 `service_lifecycle.py` 中的平台登录、连接准备与安全停机逻辑；原文件保留向后兼容门面。整体验证 `verify.py --browser` 209 项通过（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`）。
