# 生图与后续媒体模型

模块标识：`media`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

生图环境、权重、工作流、任务队列与输出；以后按实际需求增加视频/语音运行模块。听雨楼只是生图接口的一个使用者。

## 当前代码入口

- [image-download.py](image-download.py)：生图权重下载、续传与校验。
- [image-setup.py](image-setup.py)：云端生图环境准备。
- [start-comfy.sh](start-comfy.sh)：ComfyUI启动。
- [extra_model_paths.yaml](extra_model_paths.yaml)：模型路径配置。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

当前核心调用providers.recover_image(config, emit, cancel)，该实现仍在core协调的共享文件中。原恢复能力由config.image_root指向的外部项目提供；ComfyUI接口、工作流与队列属于本模块运行范围。

## 共享文件与交叉事项

providers.py中的load_image_core/recover_image尚未迁出，先与core明确改动范围。共享魔搭GPU由compute识别，应用配图偏好由applications负责。原生图恢复由可配置的外部/内置目录提供，当前恢复脚本为recovery_core.py。

## 相关验证

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_workbench.py test_modelscope_options.py
```

现有检查覆盖下载校验、编排和共享资源保护，不代表完成真实ComfyUI出图。实际测试应确认工作流、模型、队列与新生成图片。视频/语音只有服务登记类型，尚无对应部署实现。原一键恢复入口保持独立。

## 待推进的最小任务

- 将生图恢复从providers.py迁到本模块，保留原入口。
- 把工作流选择、队列检查和真实输出验证整理成独立流程。
- 新增视频/语音时分别明确引擎、权重、资源预算、接口与停止描述，再增加实际模块。

## 进度与交接

- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 本轮只新增协作文档，未迁移本模块运行代码，也未重新执行上述测试。上一轮整体验证以PROJECT_STATE链接的报告为准。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

## 2026-11-19 一键试画

`image_recipes.py` 负责匹配固定仓库、连接魔搭 NVIDIA、接收图片并验证 PNG 尺寸和像素。`image-recipe-worker.py` 在云端准备 ComfyUI、量化加载器、主模型、文字编码器和 VAE，按任务提交工作流。插件与任务输出分别隔离，只结束本次创建的绘图进程。权重缓存支持大小、SHA256 校验和断点续传。`test_image_recipes.py` 覆盖版本、等待实例、工作流提交及结果验证。浏览器回归使用本地图片夹具。

2026-11-19，魔搭 NVIDIA 恢复运行后，工作台接回原 A10 的 Q4_K_M 试画任务，于 12:40（台北时间）收到实际生成的窗边水彩橘猫。已通过工作台图片接口读取并打开 1024 × 1024 PNG，大小 2,010,204 字节。本次确认了默认试画和断线后取回图片。分段续传另有本地测试覆盖。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：media（生图与后续媒体模型）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/media/README.md。
本次目标：优化生图恢复和任务验证，先确认当前工作流与队列，保留原有模型和输出。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

文生图首版适配 Qwen-Image 2.1 Turbo INT8，包含 ComfyUI 图形工作流和真实推理校验；自有主机检查工作流及 PNG。魔搭当前免费实例停止，启动需要本人完成滑块，当前版本尚无该路线的新实机验收。

2026-11-19 部署首版实际工作流复验：魔搭 NVIDIA A10 复用原有 Qwen-Image 2.1 INT8 权重与 ComfyUI 环境，云端无需重下权重；ComfyUI 报告 CUDA A10 就绪。真实恢复流程生成 1024×1024 图像，51.79 秒后由工作台验证通过。基础工作流 API 返回 13 节点。

2026-11-20 修复关机状态检测：生图任务首次等待时允许实例保持关机，曾确认运行的实例若停止则结束本机任务，不再把关机实例等待到十分钟超时。平台状态短暂不可用时以待确认处理。新增 `test_image_recipes.py` 回归，整体浏览器场景验证 GPU 运行、关机与过期状态的不同提示。


2026-11-20　在部署卡下载 13 节点工作流，通过 ComfyUI 的 Ctrl+O 导入后点运行，魔搭 A10 实际生成 1024×1024 橘猫 PNG。随后工作台收到停止请求，远端 ComfyUI 已退出，GPU 仍 Running。本机浏览器已验证服务卡显示当前无法连接，并保留工作流与重连入口。

- 2026-11-24（模块提取）：将 `providers.recover_image` 迁至 `services/image/recovery.py`，`providers.py` 保留向后兼容门面。整体验证 `verify.py --browser` 209 项通过（`logs/verification/20261124T071713233149Z/report.json`，`cloud_gpu_tested=false`）。
