# 模型目录与权重

模块标识：`catalog`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

模型条目、量化与版本、候选平台、上下文和显存估算、权重下载与完整性校验。目录标签不能冒充实际推理能力。

## 当前代码入口

- [model_catalog.py](model_catalog.py)：模型组合校验、稳定标识、目录公开信息及当前路径/路由规则。
- [model-library.json](model-library.json)：新增模型的展示与估算信息。
- [model-manifests.json](model-manifests.json)：固定revision、文件名、字节数、SHA256。
- [model_artifacts.py](model_artifacts.py)：续传、校验及Ollama GGUF导入。
- [docs/reference-uncensored-ai.md](docs/reference-uncensored-ai.md)：参考目录研究和已落地范围。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

validate/details/public提供目录选择；key、deployment和route目前参与跨模块稳定标识。ensure_artifact(client, artifact, destination, report)下载固定文件；import_ollama从该文件导入。

## 共享文件与交叉事项

前端消费公开目录；language消费所选模型和清单；compute检查实际资源。model_catalog.py中的平台/端口/路由混合尚未迁出，调整稳定ID时同步对应模块与历史连接兼容。

## 相关验证

在项目根目录执行：

```powershell
python -B -X utf8 -m unittest -v test_model_artifacts.py test_model_library.py test_model_options.py
```

现有11个目录条目不等于11个实机测试成功。新增8个GGUF已核验来源与固定清单，新增GPU组合尚未实机推理。显存是短上下文估算，不能替代实际空闲量和引擎架构支持检查。

## 待推进的最小任务

- 补充模型家族、用途和中文实测记录，区分作者描述与本机结果。
- 扩展条目时同时核对清单、引擎、上下文及显存；避免只增加名称。
- 与compute/core/applications逐步明确部署标识与路由规则的归属。

## 进度与交接

- 2026-11-18：Hugging Face 聊天模型导入按模型卡的生图管线标记识别用途；针对之前误导入的 Qwen-Image GGUF，目录从仓库名或文件名识别并显示用途提示，保留旧记录和端口分配，拦截新的语言部署。`test_hf_custom_models.py` 覆盖生图、视觉输入聊天模型以及旧记录。
- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 入口建立阶段只新增协作文档，未迁移本模块运行代码，也未重新执行测试。该阶段整体验证以PROJECT_STATE链接的历史报告为准。
- 后续在此记录实际改动、命令结果、未完成事项与跨模块影响；需要执行时再核对实时环境。

## 2026-11-17 catalog专项检查

专项调查阶段目标为检查问题并提出修改建议。该阶段仅更新本README，新增本地调查报告[findings.json](logs/catalog-review-20261117/findings.json)，未修改运行代码、模型清单、前端或核心文件。以下表格保留调查时的问题与建议；后续 `.part` 恢复、Ollama 流结束修复及稳定端口实现见下方实施记录，目录结构集中校验与来源证据仍待推进。

### 已验证的基线

- 执行 `python -B -X utf8 -m unittest -v test_model_library.py test_model_options.py`，21项测试全部通过；覆盖现有模型选择、生成worker、受控HTTP下载/导入、设置保留及失败隔离。
- 本地枚举得到6个平台、11个模型（8个candidate）、64个公开平台/模型/上下文组合；全部可通过validate，模型ID无重复。
- 9份manifest的revision为40位十六进制、SHA256为64位十六进制且bytes为正整数；8个candidate的source与manifest.repository一致。这是本地格式和关联检查，没有重新访问Hub确认文件、许可证或引擎支持。
- 小文件探针只使用临时目录和Mock HTTP客户端；端口探针只修改内存中的目录副本。未下载模型权重、未启停云资源、未写生产API或应用绑定。报告记录了四个catalog源码/数据文件的SHA256。

### 问题、建议和验收方式

| 优先级 | 证据与影响 | 具体修改建议 | 验收与调用方影响 |
| --- | --- | --- | --- |
| P1 | `model_artifacts.py:29`在.part大小等于固定大小时直接退出下载循环，再在循环外校验。完整但哈希错误的3字节.part连续调用两次均失败，GET次数为0，重试无法恢复；现有正式文件保护行为正常。 | 校验失败时保留损坏.part为独立隔离文件，明确报告路径；在有界重试内重新下载到新的.part。正式destination校验失败时仍保留并报错，不自动覆盖；不对磁盘错误和回调异常进行网络重试。 | 增加完整坏.part、等长坏前缀、超长.part、200忽略Range和错误Content-Range的临时小文件用例。保留ensure_artifact签名及返回Path。影响AMD/NVIDIA worker及Kaggle内嵌helper；由核心协调集成，已有云端副本不会自动更新。 |
| P1 | `model_catalog.py:83-87`用模型顺序乘2和上下文序号计算端口。内存中交换前两个candidate使Qwen4/4K端口由18200/18300变为18202/18302；为其增加第三个上下文16K会与Llama8/4K同时得到18202/18302。当前清单同一魔搭平台的模型/上下文端口尚无碰撞。 | 冻结当前全部已发布映射，以独立稳定分配表保存端口；扩展时追加分配，不按展示顺序重算。增加导入期冲突检查。不得直接重排JSON后重新编号。 | 对当前全部映射建立兼容快照；重排展示、追加模型和第三个上下文后既有映射不变，同一实例/本机桥接范围内无端口碰撞。保持模型ID、key、relative、route及既有端口不变；涉及modelscope_adapter、colab_adapter、历史连接文件及停止目标，交核心协调。Kaggle/Colab当前使用隧道，不能将其相同local_port数值当作已发生的本机冲突。 |
| P2 | `model_artifacts.py:83-88`只检查事件中的error，未要求最终success。Mock返回HTTP成功但零事件时helper正常返回。后续worker仍有加载/回答检查，因此尚无“整体部署误报成功”的证据。 | 流结束必须已收到明确success；空流、仅进度后断流或非对象事件均报可定位错误。保留现有函数签名，不改变应用绑定规则。 | 增加空流、仅进度、error、最终success用例；确认后续生成worker包含同一helper，旧正常HTTP用例保持通过。 |
| P2 | `model_catalog.py:54-60`载入JSON后直接使用，仅按静态min_vram_gib与平台容量生成candidate列表，没有结构/引用集中校验或按引擎与上下文的适配依据。当前64个组合可validate只代表目录内部自洽，不证明全部能被引擎加载。 | 先增加内部目录校验：ID/alias唯一性、上下文为正整数且默认值在列表、必需字段类型、manifest关联与固定字段、文件名为相对安全basename；分别处理旧Ollama/外部Q6入口，不强制伪造不存在的GGUF清单。之后整理按模型/平台/引擎/上下文的内部适配证据与显存预算。 | 使用重复ID、缺manifest、错误默认上下文、非法filename等内存样本；现有清单与64个组合保持兼容。若后续限制公开组合或增加公共适配/预算字段，影响app/catalog、前端筛选及prepare路径，先交核心协调，不能单方面删字段或缩减列表。 |
| P2 | 8个新增manifest有固定revision/大小/hash，但缺少deepseek9条目已有的verified_metadata_on与metadata_source。library的verified_at和evidence不能提供完整核验链；`gemma31-heretic-q4`的license为apache-2.0，本轮未核对其来源及上游条款，不能判定正确或错误。 | 在明确开展元数据复核时，保存固定revision的元数据来源、核验日期、选中文件的LFS oid/size及许可证依据；区分量化仓库声明、上游模型条款、脚本验证和GPU实测。保留现有status/evidence/verified_at字段语义。 | 本地校验元数据与manifest一致；在线复核仅获取小型元数据/模型卡，不下载权重。如新增公开字段或调整证据显示，先由核心与前端协调；不得把此次本地检查记成新的来源核验或GPU实测。 |

### 建议实施顺序与交接

1. 优先修复.part损坏后的恢复和Ollama导入流结束判定，保留正式权重保护和helper签名，并增加相应失败用例。
2. 扩展模型或上下文之前，先由核心确认稳定端口表的归属与迁移方式，原部署映射作为不可变基线。
3. 在catalog内部补齐目录/manifest结构校验；按选定模型复核来源、许可证和引擎支持，再考虑协商新增公开证据字段。

本轮未改共享接口，也未运行整套verify.py或浏览器检查；21项相关测试不代表整个项目通过。现有测试未覆盖上述三个已复现失败边界。涉及worker集成、公开目录约定或端口变动的后续实现，交核心执行跨模块回归；前端窗口继续独立维护web/。

## 2026-11-17 下载恢复与 Ollama 导入修复

- 实际修改 [model_artifacts.py](model_artifacts.py)、[test_model_library.py](test_model_library.py)，新增独立边界测试 [test_model_artifacts.py](test_model_artifacts.py)，并更新本README。helper两个公开函数的签名、正常返回值、固定权重与导入请求格式保持兼容；未修改模型目录、清单、共享状态、worker源码或调用方。
- `ensure_artifact`最多发起4次GET。完整但SHA256错误、坏前缀续传后等长、超长的 `.part` 会重命名为同目录 `<filename>.part.bad-<uuid>`，通过 `invalid_model_partial` 事件报告 `reason=sha256/size` 与 `path`，随后从零恢复。连续4次哈希错误会失败并在异常中给出最后隔离文件路径。所有隔离文件保留供检查，不自动清理，重复失败会占用额外磁盘。
- 已有正式destination校验通过则直接复用；校验失败则保留并立即报错。下载完成、提升正式文件前若发现destination已出现，也保留并报错。该检查不提供多进程文件锁，调用方仍需遵守同一目标单worker写入约定。
- 对206严格校验完整 `Content-Range` 的起点、终点及固定总大小；拒绝错误响应后不会追加其内容。服务器以200忽略Range时从零覆盖 `.part`；允许合法短Range；短流/网络中断保留可续传字节，写满后断流也先校验再决定是否GET。超出声明范围的chunk在写入前拒绝。传输重试只包围HTTP请求、HTTP状态检查和流读取；磁盘写入/校验/重命名失败与report回调异常直接抛出，包括伪装成requests异常的回调错误。
- `import_ollama`要求最后一个非空事件对象明确包含 `status=success`。空流、空白流、仅进度、success后又出现进度、error事件、非对象及无效JSON均失败；事件异常包含 `/api/create` 和行号，结束异常包含事件数。不把响应正文或下载签名URL复制进异常。

### worker集成与边界

- AMD `prepare_catalog_amd`会上传当前helper，worker直接导入 `ensure_artifact`；NVIDIA新目录模型的 `prepare_nvidia`会上传当前helper，worker导入 `import_ollama`。测试断言上传文本等于当前helper并编译生成worker。
- Kaggle `kaggle_service_source`读取当前helper文本，内嵌为 `exec(compile(helper_text, "model_artifacts.py", "exec"), globals())` 后调用 `import_ollama`。测试核对内嵌文本完全一致，只执行生成脚本中的helper语句，使用Mock/小文件证明坏 `.part`恢复及空导入流拒绝，不执行服务主体。
- Colab使用独立参考脚本下载实现，不消费本helper；本次未声称覆盖其下载边界。现有Colab生成/编译检查仍通过。上述分发路径无需修改其他worker源码；已运行或已生成的旧云端副本不会自动更新，本次没有重新部署。

### 局部验证

- 命令：`python -B -X utf8 -m unittest -v test_model_artifacts.py test_model_library.py test_model_options.py`。
- 结果：**54项通过**（2.040秒，退出码0；2026-11-17 13:45:32 UTC）。其中独立helper边界32项，library/options合计22项；相对原21项基线新增33项。受测实现及集成文件测试前后SHA256一致。
- 可复查记录：[report.json](logs/catalog-fixes-20261117/report.json)、[unittest.txt](logs/catalog-fixes-20261117/unittest.txt)。仅使用临时小文件、Mock和隔离本地HTTP测试；未访问真实云资源或生产应用、下载权重、核验Hub元数据或进行真实GPU推理。
- 子代理按分工未执行整体`verify.py`或浏览器；交接并停止写入后，主会话已运行`python -B -X utf8 verify.py --browser`，92项本地测试、语法与隔离浏览器检查通过，受测文件一致；报告[整体验证](logs/verification/20261117T134748117309Z/report.json)。验证后仅补交接文档。端口稳定映射、目录结构集中校验、来源与许可证核验仍保持待办；这些本地结果不代表真实云GPU通过。

## 2026-11-17 稳定端口映射与兼容回归

- 由Claude协调会话明确分工后实施。实际写入范围为 `model_catalog.py`、新增 `test_catalog_ports.py`、本README及 `logs/catalog-ports-20261117/`。未修改下载helper、模型JSON清单、适配器、前端、核心文件、旧连接或共享文档；没有新增运行时数据文件。
- 修改前独立冻结[before.json](logs/catalog-ports-20261117/before.json)，记录64个公开平台/模型/上下文组合的key、route、alias和58个新部署映射，以及完整public目录。该文件保留原始快照；[after.json](logs/catalog-ports-20261117/after.json)为修改后结果。逐项比较差异为0，完整公开目录相等。
- `DEPLOYMENT_PORTS`在Python源码中明确保存16行模型/上下文与端口元组，原分配不再依赖模型或上下文展示顺序。`deployment`保留原三个返回字段、relative、所有现有端口；key、route和旧模型选择规则保持原样。NVIDIA/Kaggle/Colab兼容local值仍为18300–18315，AMD为18400–18415，remote为18200–18215。
- `validate_deployments()`集中检查重复模型/上下文分配、分配行格式、端口必须为1–65535整数（拒绝bool）、远端同平台端口重复及本机桥接端口重复。魔搭NVIDIA与AMD共用本机互斥范围，远端按平台分开检查；Kaggle/Colab使用隧道，其相同local返回数值不加入本机互斥集合。分配表内已预留的行也参与检查，避免未来启用时才暴露冲突。
- 核对当前 `modelscope_adapter.SPECS` 后，集中检查保留旧本机桥接18191/18192，以及NVIDIA远端18082和AMD远端18081。未修改旧分配。新模型/上下文或新平台未有显式分配时，导入期、public目录及新模型选择/部署会给出包含provider/model/context的 `Attention` 错误，不自动编号；明确追加合法分配后才可使用。追加分配应保留已发布行，先执行兼容测试。
- 独立测试预期写在 `test_catalog_ports.py`，不从新分配表计算期望端口；同时固定修改前58组完整映射的SHA256。覆盖全部已发布映射、模型/上下文/平台/分配行重排、新模型与第三上下文未分配拒绝及显式追加后兼容、重复分配、同平台远端冲突、跨NVIDIA/AMD本机冲突、旧端口保留、合法边界/非法范围、隧道值复用、返回副本和旧key/route。

### 本次局部验证与交接

- 命令：`python -B -X utf8 -m unittest -v test_catalog_ports.py test_model_library.py test_model_options.py test_modelscope_options.py`。
- 结果：**47项通过**，其中新增端口测试17项；测试记录2.804秒，退出码0。Python AST检查通过；受测 `model_catalog.py` 和 `test_catalog_ports.py` 在测试前后SHA256一致，受保护helper/清单/共享调用文件哈希与本任务开始时一致。
- 报告：[report.json](logs/catalog-ports-20261117/report.json)、[unittest.txt](logs/catalog-ports-20261117/unittest.txt)。未访问生产应用、下载权重、启停云资源或执行Git发布；本机测试不代表GPU实测。
- 无现有接口字段或映射变化，无需迁移历史连接。新增 `validate_deployments` 为catalog内部集中检查入口；新增运行时代码仍在根目录，现有verify源码枚举可覆盖，未修改verify。
- 写入完成后交Claude协调会话；双方停写后主会话执行`python -B -X utf8 verify.py --browser`，109项本地测试、语法与隔离浏览器全部通过，受测文件一致，报告[端口集成验证](logs/verification/20261117T141524293497Z/report.json)。验证后仅补交接文档；本窗口未自行执行整体验证，也不把上一轮92项结果当作覆盖本次最终源码。剩余catalog事项为目录/manifest结构校验和模型来源/许可证证据，未在本次扩展范围。旧调查端口问题已由本节实现取代；前端验收发现的边界问题另见frontend报告，仍未修复。

## 2026-11-17 目录与manifest集中结构校验

- 本批由Claude协调，唯一实际写入为 `model_catalog.py`、新增 `test_catalog_validation.py`、为扩展fixture补结构数据的 `test_catalog_ports.py`、本README及 `logs/catalog-validation-20261117/`。未修改模型JSON、下载helper、适配器、provider/language、前端或共享文档。
- 增加 `validate_catalog(models=None, providers=None, manifests=None)` 内部结构检查。覆盖模型ID与alias唯一、实际消费的文本/数值/用途字段类型、上下文正整数且拒bool/重复、默认上下文必须在列表；平台字段、ID唯一与模型引用；GGUF模型到manifest的引用、未知manifest模型ID、repository与source关联、revision/SHA256完整小写十六进制、bytes正整数。
- manifest文件名须为安全GGUF basename：拒绝POSIX/Windows分隔符、绝对路径、盘符、ADS冒号、点目录、NUL/控制字符、Windows保留设备名、非法字符及尾空格/尾点；允许中文、内部空格、多点文件名和大小写GGUF扩展名。约束对应现有worker以 `root/weights/filename` 落盘及单GGUF导入路径，不增加平台/显存/引擎政策限制。
- 旧 `qwen27-q4` 沿用Ollama来源、`qwen27-q6`沿用外部Q6配置，不要求或伪造GGUF manifest；旧 `deepseek9-q4`继续要求其固定manifest。旧模型误用manifest入口时返回明确Attention。manifest返回副本，避免调用方改动缓存对象。现有模型ID/key/route/alias、端口和公开字段保持兼容。
- 数据源及校验时机：Python内旧模型与 `model-library.json` 合并后先检查，避免平台显存筛选前出现KeyError/类型错误；生成平台候选后再检查完整目录与manifest。运行中 `validate`、`public` 和 `manifest` 消费边界再次检查当前内存目录与manifest，稳定端口检查独立运行且无递归/网络副作用。
- `_read_catalog_json`将文件读取/JSON解析失败转为带文件名的Attention，拒绝重复JSON键，不输出完整JSON正文；目录字段错误包含数据源、模型/平台ID及字段。manifest按路径与 `mtime_ns/ctime_ns/size` 缓存，未变文件只stat不重读；变化后重新解析和校验。该缓存不在每次请求计算内容哈希，也不新增目录热重载：library改动仍须像原来一样重新导入/重启受影响进程，本次未执行重启。
- 端口测试只为新增模型fixture补充独立有效manifest样本，保持其未分配/显式追加场景和全部固定端口预期与修改前58组hash不变。没有为测试绕过集中结构校验。

### 局部验证与兼容证据

- 命令：`python -B -X utf8 -m unittest -v test_catalog_validation.py test_catalog_ports.py test_model_library.py test_model_options.py test_modelscope_options.py`。
- **77项通过**（新增结构30项、既有相关47项；3.026秒，退出码0），Python AST检查通过。新增测试使用独立样本与临时源码/JSON副本，覆盖重复ID/alias、缺字段/manifest、错类型/default/context、危险文件名、旧入口、坏JSON/重复键、导入期拦截、manifest消费期重检、缓存与返回副本；不启动真实worker。
- 修改前冻结[before.json](logs/catalog-validation-20261117/before.json)，修改后为[after.json](logs/catalog-validation-20261117/after.json)。完整public目录相等，64个公开组合key/route/alias及58个deployment差异0；源码测试前后SHA256一致，受保护JSON/helper/共享调用方哈希未变。报告[report.json](logs/catalog-validation-20261117/report.json)、日志[unittest.txt](logs/catalog-validation-20261117/unittest.txt)。
- 本批是本地结构检查，未核验线上来源、许可证、引擎兼容或GPU表现；未访问生产应用、下载权重、启停真实云资源或Git发布。不改变既有公开组合和显存筛选政策，来源/许可证证据仍待单独任务。
- README完成后停止全部写入；主会话核对源码与快照哈希、当前目录兼容性，并在前端最终补测停写后执行`python -B -X utf8 verify.py --browser`：139项本地测试、语法与隔离浏览器全部通过，受测文件SHA256一致，报告：[P2与目录校验整体验证](logs/verification/20261117T154824012549Z/report.json)。验证后仅补交接文档；本窗口未自行运行整套检查，上一轮109项仅为历史基线。

## 2026-11-18 Hugging Face 自定义 GGUF 模型中心（`hf_hub.py`）与动态目录合并

- 新增 [hf_hub.py](hf_hub.py)，支持解析 `owner/repo`、`huggingface.co`、`hf-mirror.com` 及 `/blob/`、`/resolve/` GGUF 链接，查询 `/api/models/{repo}?blobs=true` 并在官方源不可达时自动回退 `hf-mirror.com`；自动过滤 `mmproj` 与分卷 GGUF，提取 40 位提交 `revision`、字节大小与 64 位 LFS `sha256`，估算参数规模与最低显存需求。
- 用户添加的自定义模型持久化于 `private/custom-models.json`（不污染静态 `model-library.json` 与 `model-manifests.json`），从 `(18500, 19000, 19500)` 起自动分配无冲突端口元组并在落盘前通过 `model_catalog.validate_with_entries` 全量结构与端口冲突校验；当前绑定为 `active_language` 的自定义模型禁止误删。
- `model_catalog.py` 扩展可选 `config=None` 参数：未传入含 `workbench_root` 的配置时静态 11 模型、64 选择及 58 端口快照保持零变化；传入运行时 `config` 时透明合并自定义模型，使 Kaggle、魔搭 NVIDIA/AMD 与 Colab T4 worker 脚本可直接拉取校验自定义 HF GGUF 权重。新增 `test_hf_custom_models.py` 验证通过（`cloud_gpu_tested=false`）。
- 接手复验使用公开仓库 `Qwen/Qwen2.5-0.5B-Instruct-GGUF`，确认官方 API 与镜像的实际响应包含 `lfs.sha256`。解析已兼容 `sha256` 和 `oid`，并补充两种字段、HTTP 429 回退及错误提示的回归断言。当前支持公开仓库根目录内带 LFS 校验值的单件 GGUF，部署平台仍按候选组合记录。
- 在线查库修复只在 `hf_hub.py` 的元数据请求中读取环境或 Windows 系统代理，遵守代理排除项，并在连接失败时回退直连。环境只有 `NO_PROXY` 时仍可读取 Windows 的代理设置。接口返回的来源指元数据站点，云端下载仍由各平台运行环境处理。

## 生图仓库

已适配的 Qwen-Image 2.1 量化从 `/api/hf/inspect` 返回独立生图配置。语言模型导入沿用既有校验，旧目录中的生图记录可打开专用绘图表单。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：catalog（模型目录与权重）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/catalog/README.md。
本次目标：完善可选模型目录及兼容信息，保留已有模型ID、清单和真实验证状态。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```
