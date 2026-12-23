# 应用接入与共享路由

模块标识：`applications`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

应用消费模型接口、保存各自内容和绑定。当前包括听雨楼及Magpie共享模型路由，未来可以增加独立聊天或创作应用。

## 当前代码入口

- [providers.py](providers.py)：settings_patch/recover_tavern/ensure_magpie及健康检查等共享实现。
- [language_options.py](language_options.py)：configure_gateway/apply及应用绑定相关逻辑。
- [ARCHITECTURE.md](ARCHITECTURE.md)：应用、模型和算力的职责约定。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

现有settings_patch(settings, language=None)保留用户配置并调整连接；recover_tavern调用酒馆；configure_gateway先验证共享路由，apply才更新听雨楼绑定。Magpie是共享路由，不应成为酒馆的私有依赖实现。

## 共享文件与交叉事项

providers.py写入由core协调，language_options.py由language协调。真实角色、聊天、世界书和设置属于用户本地数据。公开文档不保存私有内容或API密钥。

## 相关验证

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_workbench.py test_model_options.py test_modelscope_options.py test_service_lifecycle.py
```

现有检查包含设置保留、中文/思考参数、失败不切换、轻量健康检查和应用单独关闭。真实应用聊天及配图需要另做具体联调。历史角色和60%配图偏好是保留要求，本轮未读取或改写用户设置。

## 待推进的最小任务

- 优先提取酒馆设置/启动与Magpie路由，让它们不与GPU下载代码混在一起。
- 保持女掌柜、中文偏好、随机配图60%及原有用户内容。
- 健康检查继续用轻量/csrf-token路径；后台进程隐藏启动，保留已修复的终端反复弹出问题。

## 进度与交接

- 2026-11-17（核心窗口文档纠错）：将接口说明的`settings_patch(settings, selection=None)`修正为源码实际签名`settings_patch(settings, language=None)`；仅修改文档，未修改调用方、绑定行为或用户设置。

- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 本轮只新增协作文档，未迁移本模块运行代码，也未重新执行上述测试。上一轮整体验证以PROJECT_STATE链接的报告为准。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

- 2026-11-18（跨模块绑定修复与统一验收）：core/language协调修改`providers.recover_tavern`、`language_options.apply/configure_gateway`及`jobs.py`。从`settings/get`读取真实格式的设置和独立预设清单，保护已有未选中目标预设；HTTP写入超时按可能提交处理，失败恢复并回读完整绑定及预设，无法确认时报告`unknown_partial`。工作流/扩展安装前置于绑定写入，失败/取消时可能保留部分安装；取消后允许必要恢复。应用已绑定而工作台配置写盘失败报告`application_applied_workbench_uncommitted`，内存保留旧绑定，不能宣称原子成功。路由及新推理操作前检查取消。
- 2026-11-18（验证与边界）：执行方最终72项局部测试通过；双方停写后主会话执行`python -B -X utf8 verify.py --browser`，159项本地测试、语法与隔离浏览器全部通过，异常为空，受测源码哈希一致。报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)；返工细节见[核心交接审查](docs/reports/core-followup-review-20261118.md)。仅Mock、临时目录和本地fixture，未请求真实SillyTavern/Magpie或改写用户内容/凭据，未验证真实聊天和配图；验收后仅补文档。
- 2026-11-18（通用外部客户端解耦与统一网关暴露）：`providers.py` 的 `recover_tavern` 与 `probe` 支持任意外部客户端（`Open WebUI`、`Cherry Studio`、`LobeChat`、`Cursor / Cline`、`Custom`）——非 SillyTavern 客户端仅确保共享 Magpie OpenAI 兼容网关（`http://127.0.0.1:3425/v1`）就绪并探测已配置的 Web URL（桌面客户端留空 URL 时直接标记网关待命），不再强制要求本机安装 SillyTavern 目录；若用户显式选择 `SillyTavern` 则完整保留原有配置同步与异常回滚保护。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：applications（应用接入与共享路由）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/applications/README.md。
本次目标：将听雨楼与Magpie接入从共享文件提取出来，保留用户设置、原调用入口与当前模型绑定。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

新增本工作台 /v1 入口和部署专属密钥，原 Magpie 路由保持兼容。SDK 实测普通/流式返回 23 和 28，错误密钥返回 401。

- 2026-11-21（首页与客户端接入，隔离交付）：随附默认 `tingyulou` 模板不视为用户选择；独立保存 `external_app`，保留旧 `modules`。仅为配置的本机 SillyTavern 显示启动/同步和停止，原同步与回滚继续适用。自管客户端不探测、不启停。批量核心生命周期和模型主路由不启动或停止客户端。

- 2026-11-21（隔离 #6）：独立部署接入的可读 ID 由 `client_model_ids.py` 生成、`release.py` 持久化、`app.py` 按单部署 key 验证；Magpie 统一网关的模型列表、路由和客户端设置逻辑均未调整。见 `CONTRACTS.md` 与 `test_client_model_ids.py`。

- 2026-11-24（模块提取）：已将 `settings_patch`/`recover_tavern` 提取至 `applications/tavern.py`，将 `ensure_magpie`/`configure_gateway` 提取至 `routing/magpie.py`，`providers.py` 与 `language_options.py` 保留向后兼容门面。新增 `test_modular_boundaries.py`，整体验证 `verify.py --browser` 209 项通过（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`）。
