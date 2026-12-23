# 工作台前端

模块标识：`frontend`。入口建立日期：2026-11-17。先读项目AGENTS、[模块地图](MODULES.md)和[项目状态](PROJECT_STATE.md)。

## 本模块负责什么

页面体验、模型发现与选择、运行状态展示。界面从核心接口读取结果，不直接操作云端资源。

## 当前代码入口

- [web/index.html](web/index.html)：页面结构、全局提示条、部署控制台与入口按钮。
- [web/js/api.js](web/js/api.js)：共享状态、时间格式化、DOM 工具、导航、全局提示与请求/复制封装。
- [web/js/catalog.js](web/js/catalog.js)：模型目录筛选、平台兼容性、部署控制台联动与已登记服务渲染。
- [web/js/workspace.js](web/js/workspace.js)：健康检查、任务阶段与进度条、日志高亮、轮询刷新及双栏部署记录。
- [web/js/deploy.js](web/js/deploy.js)：三步部署向导、兼容平台选择、启动确认单和通过验证后的连接信息。
- [web/app.js](web/app.js)：事件绑定与启动入口。
- [web/style.css](web/style.css)：主题令牌、层次按钮样式、双栏历史布局与响应式样式。
- [browser-smoke.mjs](browser-smoke.mjs)：独立浏览器中的交互、全视图横向溢出与窗口尺寸检查。
- [DESIGN.md](DESIGN.md)：现有设计约定。

这些是当前真实实现位置；目标目录尚未迁移，不能把文档目录当成运行包。

## 当前接口与数据归属

现有接口：GET /api/state、/api/catalog、/api/history；POST /api/selection、/api/jobs、/api/cancel。写请求携带页面获得的CSRF令牌。选择模型与提交部署是两件事；普通浏览和保存选择不能分配GPU。

## 共享文件与交叉事项

API字段调整由核心同步处理；模型元数据由catalog模块负责。前端是web/app.js和browser-smoke.mjs的写入协调模块。本次未修改任何 Python 文件或后端接口。

## 相关验证

在项目根目录执行：

```powershell
node browser-smoke.mjs
```

浏览器脚本需要本地工作台已经运行；普通模式验证页面，不提交真实部署。--actions、--recover和--shutdown-test具有不同执行范围，不能随手在生产入口追加。UI验证不证明云端模型已可用。

## 待推进的最小任务

详细依据与行级定位见 [前端验收与最小问题评估报告](docs/reports/frontend-acceptance-20261117.md)。按优先级划分：

1. **前端独立最小修复（仅 `web/` + `browser-smoke.mjs`）**：
   - **P1（已完成，见下方 2026-11-17 P1 修复记录）**：轮询断线恢复仅清理过期连接提示并恢复任务提示；`api()` 403/非 JSON/成功无效 JSON 兜底（无重试）；目录键盘/点击选卡后焦点可靠移至控制台 `#language-provider`。
   - **P2（已完成，见下方 2026-11-17 P2 修复记录）**：下拉框改回原值后 `#selection-dirty-badge` 同步复位；侧边栏与概览页「进入酒馆」链接同步 `connections.tavern_url`（空值禁用且不回落默认地址）；修正 `<dl>` 中 `.copy-btn` 结构与 `aria-label` 并在连接为空时禁用复制；切换视图重置滚动条到顶部（普通轮询不改滚动）；提交部署自动保存后按结果更新 `#selection-feedback`。
   - **P3（已完成，见下方 2026-11-18 P3 修复记录）**：`.history-row` 唯一 `aria-current="true"` 与 `/api/history` 报错 `.empty.error` 样式及旧详情隐藏；`state.csrf` 缺失/空时禁用全部写操作入口并在就绪后恢复（无令牌拦截 POST）；`#model-vram` 补充 `40` GiB 选项并验证筛选；`s.message` 空值回退已随 P1 修复保留，本次未重复修改。
2. **需要 `core` / `compute` 提供的只读字段（不编造状态，当前未新增后端字段）**：
   - `/api/state` 增补各算力平台只读登录态摘要（`configured`、`login_state`、`updated_at`、可选脱敏 `quota_hint`，不含任何敏感凭据）。
   - `model_services[]` 增补非阻塞探测的只读 `online` / `checked_at` 字段；`language_options.py` 提示文案由 `"准备并切换"` 对齐为 `"部署并绑定听雨楼"`。

## 进度与交接

- 2026-11-18：导入面板明确为聊天模型。错误导入的旧生图权重卡显示使用 ComfyUI 的提示，下载区显示最近一次进度上报时间。相关提示和下载时间在 `browser-smoke.mjs` 中验证。
- 2026-11-18：部署向导显示六个平台、模型适配原因及只读状态，概览可切换各任务并在有真实计数时显示文件下载条。同算力已有任务时，仍可为其他 GPU 提交部署和查询 Hugging Face。切换仓库或来源会清掉过时结果。流程纳入 `browser-smoke.mjs` 隔离联调。
- 2026-11-17：已梳理职责、当前代码、接口和相关验证命令；已建立独立聊天的接手入口。
- 2026-11-17：browser-smoke.mjs支持WORKBENCH_REPORT_PATH与WORKBENCH_SHOT_DIR，可把隔离回归产物与生产页面产物分开。verify.py --browser已验证原有交互、四种窗口尺寸与隔离启停流程；运行页面代码未迁移。
- 2026-11-17（frontend 前端优化与拆分）：
  - **修改范围**：独占修改 `web/index.html`、`web/style.css`、`web/app.js`、新增 `web/js/api.js` / `web/js/catalog.js` / `web/js/workspace.js` 及 `browser-smoke.mjs`；未改动任何 Python 文件与后端 API 契约，保留全部既有元素 ID、`data-view`/`data-action` 属性与部署/绑定语义。
  - **界面与代码改进**：
    1. 将 `web/app.js` 按职责拆分为 `api.js`（请求/导航/通知/剪贴板）、`catalog.js`（目录筛选/选择联动/已登记服务）、`workspace.js`（健康/任务进度/双栏历史）与入口 `app.js`。
    2. 调整「模型服务」信息流，将「部署所选模型」控制台前置到模型目录上方，增加选择状态徽标（`#selection-dirty-badge`：待保存选择 / 已保存待部署 / 与当前绑定一致）、高亮闪烁反馈以及「部署为独立服务」vs「部署并绑定听雨楼」操作边界说明。
    3. 目录卡片增加平台筹码标签（高亮当前平台）与「重置筛选」按钮（`#reset-filters`），兼容筛选标签动态展示所选平台名称。
    4. 将全局通知横幅（`#notice`）移至 `.workspace` 顶部使所有子视图均可见；概览页增加任务阶段进度条（`#job-progress-bar`）、日志关键字着色、危险操作（`关闭全部服务`/`关闭本模块`/`停止此服务`）视觉区分，修复听雨楼语言服务标签长文本换行与 390px 窄屏溢出。
    5. 「部署记录」改为桌面双栏布局（自动高亮并展示当前选中任务阶段徽章与日志），「连接设置」补充本地接口地址一键复制按钮（`[data-copy-target]`）。
  - **验证结果（隔离环境，未操作真实云 GPU）**：执行 `python -B -X utf8 verify.py --browser`，语法检查（Python + `web/` 下所有 `.js`/`.mjs`）、59 项本地单元测试与契约检查、隔离浏览器联调（导航、联动选择、目录筛选/重置、三层隔离关闭、1440/1024/768/390 四档宽度全 4 个视图无横向溢出）全部通过（报告：`logs/verification/20261117T124953320827Z/report.json` 及其后复验）。
  - **剩余问题与跨模块需要**：
    1. 连接设置页中「更新登录」尚未展示各平台当前会话是否有效/过期，因 `/api/state` 暂未提供登录态与额度摘要字段；如需前端展示，需与 `core`/`compute` 窗口协调新增只读状态字段。
    2. 静态资源缓存控制为 `no-cache`，若本机已运行旧版工作台进程且浏览器保留旧脚本缓存，硬刷新（Ctrl+F5）即可加载拆分后的脚本。
    3. 仅在隔离测试服务下完成浏览器验证，未触发真实云端 GPU 部署或重跑生产页面截图。
- 2026-11-17（frontend 只读验收与最小问题评估）：
  - **写入范围**：仅新增 [docs/reports/frontend-acceptance-20261117.md](docs/reports/frontend-acceptance-20261117.md)、更新本文件与写入 `logs/frontend-acceptance-20261117.json` / `logs/frontend-acceptance-shots/*.png`；未修改 `web/`、`browser-smoke.mjs`、Python 代码、API 或共享文档，未操作云端 GPU 或生产服务。
  - **验收方式与覆盖边界**：对照 [logs/verification/20261117T134748117309Z/report.json](logs/verification/20261117T134748117309Z/report.json)（92 项测试 + 隔离浏览器已覆盖，且校验相关代码 SHA-256 与报告一致，未重复跑整套回归），并使用独立临时本地 fixture + 无头 Chrome 补测空态、500 轮询恢复、403 纯文本、键盘焦点、A11y 与 `history`/`connections` 1440/390 截图。真实云端推理、平台登录流程与真实 SillyTavern 联调仍未覆盖。
  - **关键结果**：`390px` 窄屏与常规交互整体通过，但定位到 P1 问题 3 项（轮询恢复后错误横幅不清除、403 纯文本使 `api()` 抛出 `SyntaxError`、目录选卡重绘丢失键盘焦点）、P2 问题 5 项及 P3 项若干，以及 2 类需要 `core`/`compute` 提供的只读状态需求，已全部沉淀至验收报告并交核心协调，当前已停止写入。
- 2026-11-17（frontend 三项 P1 修复与隔离回归）：
  - **写入范围**：仅修改 `web/js/api.js`、`web/js/workspace.js`、`web/js/catalog.js`、`browser-smoke.mjs`、本 README 及局部验证产物 `logs/frontend-p1-fixes-report.json`、`logs/frontend-p1-fixes-shots/`；未改动 `web/index.html`、`web/style.css`、`web/app.js`、Python、后端 API、目录/端口、共享文档或原始验收报告。
  - **修复行为**：
    1. **轮询断线恢复**（`web/js/api.js`、`web/js/workspace.js`）：以 `noticeKind`（`connection` / `job` / `action`）区分提示来源，并在连接错误覆盖前通过 `stashedNotice` 暂存原有非 `connection` 提示（`text`、`error`、`kind`、`jobId`、`jobKey`）；`refresh()` 恢复成功后清除过期的 `connection` 提示——若无前置任务且当前 `job=null`，或与断连前为同一任务且 `jobKey` 未变，则还原仍有效的 `action` 错误提示（其余场景由 `syncJobNotice()` 按当前任务重建提示，新任务或状态变化不会强行恢复过时提示）。
    2. **`api()` 非 JSON 与格式错误处理**（`web/js/api.js`）：改为先读取文本再安全 `JSON.parse`，保留正常 JSON 错误（`data.error`）契约；403 纯文本提示包含刷新与会话令牌的中文指引；其他非 JSON 错误返回带 HTTP 状态码的中文兜底提示，不透出响应正文；2xx 响应体若为无效 JSON 或非对象则抛出带状态码与路径的可定位格式错误，不悄悄当作成功；绝不自动重试 POST/部署/关闭请求，不改变 CSRF 与 Origin 规则。
    3. **目录选卡焦点**（`web/js/catalog.js`）：仅在用户点击或键盘 `Enter` 选择目录卡片的交互后通过 `focusPickerControl()` 将焦点可靠移至控制台首个可用控件 `#language-provider`（不可用时依次回退）；普通轮询或筛选重绘不抢夺焦点；不分配 GPU，不改变 `state.catalog.active`。
  - **局部验证结果与模拟范围**：
    - `node --check` 检查 `web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js`、`browser-smoke.mjs` 全部通过。
    - 启动临时隔离 `test_lifecycle_ui_server.py`（随机端口，结束即通过 `/test/finish` 与 `finally` 终止清理，无常驻服务）执行 `node browser-smoke.mjs --shutdown-test`，全部通过并产出证据：[logs/frontend-p1-fixes-report.json](logs/frontend-p1-fixes-report.json) 与 `logs/frontend-p1-fixes-shots/`。
    - 其中 **403 纯文本**通过临时携带无效 `state.csrf` 直接请求真实隔离后端触发；**502 非 JSON**、**200 无效 JSON**、**409 JSON 冲突**、**POST 无重试计数**与 **`/api/state` 500 断线恢复**（覆盖 `job=null`、相同 `lastJobKey`、`action` 正常轮询保留、`action -> 连续断线 -> job=null 恢复`、`action -> 连续断线 -> 同任务恢复`、`action -> 断线 -> 新任务覆盖过时提示`）在 `browser-smoke.mjs` 内使用局部受控 `window.fetch` 替代并在 `finally` 中恢复验证；键盘选卡使用 CDP `Input.dispatchKeyEvent` 真实派发 `Enter` 与 `Tab` 键验证 `language-provider` -> `language-model` 焦点链。
  - **集成验收**：Antigravity停止写入后，主会话执行`python -B -X utf8 verify.py --browser`，109项本地测试、语法与隔离浏览器全部通过；新增P1断言通过，浏览器异常为空，受测文件SHA256一致。最终报告：[前端P1整体验证](logs/verification/20261117T143130871131Z/report.json)。验证后仅补交接文档。
  - **未覆盖部分与遗留项**：未覆盖真实云 GPU 部署、真实 SillyTavern 页面联动及真实多浏览器手动读屏；P2（5项）仍未处理。P3中的任务阶段错误消息空值回退已随`syncJobNotice()`补充，其余P3事项和后端只读字段需求继续待办。
- 2026-11-17（frontend 五项 P2 修复与隔离回归）：
  - **写入范围**：仅修改 `web/index.html`、`web/style.css`、`web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js`、`browser-smoke.mjs`、本 README 及局部验证产物 `logs/frontend-p2-report.json`、`logs/frontend-p2-shots/`；未改动 Python 文件、后端 API、目录/端口、共享文档（`PROJECT_STATE.md`、`WORKING_IN_MODULES.md`、`CONTRACTS.md`、`MODULES.md`）或原始验收报告。
  - **修复行为**：
    1. **下拉框回改与未保存徽标同步**（`web/js/catalog.js`、`web/app.js`）：`updateSelectionStatePill()` 直接比对当前表单值与已保存组合 `state.catalog.selection` 并同步 `selectionDirty`；手动改回已保存组合时自动复位 `#selection-dirty-badge` 为「与当前绑定一致」并反馈「已回到已保存的算力与模型组合」，仍不同于已保存组合时跨轮询保留未保存状态与提示。
    2. **酒馆入口链接实时同步与空值禁跳**（`web/index.html`、`web/style.css`、`web/js/catalog.js`、`web/app.js`）：侧边栏 `#sidebar-tavern-link` 与概览页 `#overview-tavern-link` 统一标注 `[data-tavern-link]`，初始移除硬编码默认地址 `http://127.0.0.1:8000/`；由 `syncTavernLinks()` 根据 `connections.tavern_url` 更新 `href`、`aria-disabled` 与 `is-disabled`，空值时移除 `href` 并拦截点击事件，避免误跳生产默认端口。
    3. **连接列表语义结构与安全复制**（`web/index.html`、`web/style.css`、`web/js/catalog.js`、`web/app.js`）：将 `.copy-btn` 移入 `<dd class="connection-value">` 内以符合 `<dl>` 合法子元素结构，并补充「复制语言接口地址」「复制生图接口地址」「复制酒馆入口地址」`aria-label`；由 `syncConnectionEndpoint()` 将真实可复制 URL 写入 `code.dataset.copyValue`，连接为空时展示占位文案并禁用对应 `.copy-btn`，点击处理器校验 `disabled` 且只复制 `dataset.copyValue`，不再复制「准备后生成连接」等占位文本。
    4. **切换视图滚动重置**（`web/js/api.js`）：新增 `resetScrollTop()`（同步归零 `window`、`document.scrollingElement`、`documentElement`、`body` 与 `#main` 的 `scrollTop`），仅在用户调用 `showView()` 切换视图时触发置顶；后台轮询 `refresh()` -> `render(true)` 不改动滚动位置。
    5. **部署自动保存后更新反馈**（`web/js/workspace.js`、`web/app.js`）：`deploy_language` / `connect_language` 自动 `POST /api/selection` 成功后立即复位 `selectionDirty = false`、同步 `state.catalog.selection` / `selectionRendered` 与徽标，并在 `#selection-feedback` 中明确反馈阶段结果（提交成功、已保存但部署提交失败、保存失败未发起 `/api/jobs`），消除「尚未保存」残留；保存失败或部署提交失败仍保持 `#notice` 报错，绝不自动重试 POST 且不改变 CSRF/Origin 校验。
  - **局部验证结果与模拟范围**：
    - `node --check` 检查 `web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js`、`browser-smoke.mjs` 全部通过。
    - 启动临时隔离 `test_lifecycle_ui_server.py`（随机端口，结束后通过 `/test/finish` 与 `finally` 退出，未触碰生产入口或云端 GPU）运行 `node browser-smoke.mjs --shutdown-test`，全部断言通过且 `exceptions` 为空，报告与截图位于 [logs/frontend-p2-report.json](logs/frontend-p2-report.json) 与 `logs/frontend-p2-shots/`。
    - 实测项与局部模拟范围：`scrollWidth` 四档窄屏（1440/1024/768/390）、原 P1 断言（含真实隔离后端 403、CDP 键盘选卡焦点）、三级隔离关闭及 `<dl>`/`aria-label`/视图滚动切换均为真实隔离页面渲染与交互；`p2Fixes` 中的自定义非空连接、空 `connections` 兜底与 P2-5 部署三分支在 `browser-smoke.mjs` 内通过带独立可变 `savedSelection` 状态的受控 `window.fetch` 与 `navigator.clipboard.writeText` 桩验证并在 `finally` 中恢复。
    - P2-5 补强断言确认：成功分支与 `/api/jobs` 409 冲突分支中 `POST /api/selection` 与 `POST /api/jobs` 各仅调用 `1` 次（无自动重试）、`readSelection()` 与 `state.catalog.selection` 均等于新保存组合且后续 `refresh()` 仍保持、绑定 `active` 不变；`/api/selection` 409 保存失败分支中 `POST /api/selection` 仅 `1` 次、无 `/api/jobs` 调用、模拟后端 `savedSelection` 未被覆写、且后续 `refresh()` 仍保留用户待选组合与 `selectionDirty=true`。
    - 本批局部验证后停止全部文件写入，主会话审查补测与哈希后执行`python -B -X utf8 verify.py --browser`：139项本地测试、语法与隔离浏览器全部通过，P1/P2断言通过、异常为空、受测文件SHA256一致。报告：[P2与目录校验整体验证](logs/verification/20261117T154824012549Z/report.json)。验证后仅补交接文档，本窗口未自行重复整套验证。
  - **残余限制**：P3 剩余 3 项前端微调、`core`/`compute` 只读状态字段、真实云端 GPU 部署、真实 SillyTavern 页面联动与多浏览器真实读屏工具测试仍不在本批范围内。
- 2026-11-18（frontend 剩余三项 P3 修复与隔离回归）：
  - **写入范围**：仅修改 `web/index.html`、`web/style.css`、`web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js`、`browser-smoke.mjs`、本 README 及局部验证产物 `logs/frontend-p3-report.json`、`logs/frontend-p3-shots/`；未改动 Python 文件、后端接口、目录/端口、Codex 文件或共享文档（`PROJECT_STATE.md`、`WORKING_IN_MODULES.md`、`CONTRACTS.md`、`MODULES.md`）。
  - **修复行为**：
    1. **历史列表唯一 `aria-current` 与 `/api/history` 报错样式/详情清理**（`web/js/workspace.js`、`web/style.css`）：`showHistoryDetail()` 切换选中记录时同步切 `.active` 并仅在当前行设置 `aria-current="true"`（其余行移除 `aria-current`），`row.type='button'`；`loadHistory()` 请求失败时用 `.empty.error` 段落替换 `#history-list` 并同步隐藏 `#history-detail`，避免旧详情与无样式纯文本残留。
    2. **`state.csrf` 缺失或为空时禁用全部写操作入口**（`web/index.html`、`web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js`）：静态 HTML 初始为所有 `[data-action]`、`#save-selection` 与 `#cancel-job` 添加 `disabled`；新增 `hasWriteCsrf()` 与 `syncWriteControls(active)`，并在启动时、`refresh()` 失败兜底、`render()`、`renderSelection()`、`renderModelServices()`（将 `writeDisabled` 纳入 `serviceSignature`）及 `start()` / `#save-selection` / `#cancel-job` 处理器内统一校验，确保无令牌时所有写按钮禁用且点击不发任何 POST 请求，随 `state` 与 `csrf` 就绪自动恢复（`#cancel-job` 仅在 `job.state === 'running'` 且无 `posting` 且令牌就绪时可点）；保留本地模型浏览/筛选及 P1/P2/部署/绑定语义。
    3. **`#model-vram` 补充 `40` GiB 选项**（`web/index.html`）：在 `30` 与 `48` 之间加入 `<option value="40">A100 · 40 GiB</option>`，与 `model_catalog.py` 中 `qwen27-q6` 的 `min_vram_gib=40` 对齐；`s.message` 空值回退已在 P1 保留，未重复修改。
  - **局部验证命令与结果**：
    - 语法检查：`foreach ($f in @('web/app.js','web/js/api.js','web/js/catalog.js','web/js/workspace.js','browser-smoke.mjs')) { node --check $f }` 全部通过（`JS_SYNTAX_OK`）。
    - 隔离浏览器回归：启动临时独立 `test_lifecycle_ui_server.py`（随机端口，结束通过 `/test/finish` 与 `finally` 终止清理，无常驻服务与云端操作），运行 `node browser-smoke.mjs --shutdown-test`，全部通过（`passed: true`，`exceptions: []`，`SMOKE_EXIT: 0`），报告与截图位于 [logs/frontend-p3-report.json](logs/frontend-p3-report.json) 与 `logs/frontend-p3-shots/`。
    - 实测与局部模拟区分：静态 HTML 初始 `disabled` 属性、`#model-vram` `30`/`40` 真实目录筛选（`10` vs `11`、`qwen27-q6` 显隐）、4 档窄屏（1440/1024/768/390）、原 P1/P2 回归及三级隔离关闭在真实隔离页面运行；`p3Fixes` 中的双条历史记录切换、`500 /api/history` 报错、`state.csrf` 为空/缺失/就绪恢复及无令牌零 POST 校验在 `browser-smoke.mjs` 内使用受控 `window.fetch` 模拟并在 `finally` 中恢复。按要求未本地运行整套 `verify.py`（等待集成窗口在双方停写后统一回归）。
  - **主会话集成验收**：双方停写后执行`python -B -X utf8 verify.py --browser`，159项本地测试、语法与隔离浏览器全部通过，P1/P2/P3断言、1440/1024/768/390四档宽度及隔离三级关闭通过，关闭后控制面仍响应，`exceptions=[]`，受测源码哈希一致。报告：[P3与核心整体验证](logs/verification/20261118T065614820511Z/report.json)。本结果取代上方“等待集成”的阶段描述；验收后仅由主会话补交接文档。
  - **残余限制**：`core`/`compute` 只读登录态/额度/服务在线字段需求待后续跨模块排期；真实云 GPU 部署、真实 SillyTavern 页面联动与多浏览器人工读屏未覆盖。
- 2026-11-18（AetherHub 品牌升级、Pure Dual-Theme 双主题重设计、Hugging Face 拉取中心与通用客户端接入）：
  - **修改范围**：重构 `web/index.html`、`web/style.css`、`web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`web/app.js` 与 `browser-smoke.mjs`（跨模块后端配合见 `PROJECT_STATE.md`）。
  - **核心改进**：
    1. **品牌与彻底去特定应用化**：统一升级为 **AetherHub · 以太中枢**，移除默认 UI 中全部“听雨楼”专属文案、印章字样与古风插画引用，替换为通用 OpenAI `/v1` 兼容网关拓扑卡片与动态外部客户端入口。
    2. **现代双主题设计系统（Light Default + Obsidian Dark）**：默认采用明亮纯净浅色卡片风格（毛玻璃侧栏 + 细腻边框阴影），右上角 `#theme-toggle` 支持无闪烁切换浅色/曜石深色主题并持久化至 `localStorage`。
    3. **Hugging Face 自定义模型拉取面板（`#hf-hub-panel`）**：支持输入 `owner/repo` 或 `huggingface.co` / `hf-mirror.com` 链接、镜像源偏好选择、示例仓库一键填入、可选单文件 `.gguf` 量化版本枚举（展示体积、显存估算与兼容云平台）及一键加入模型库并选定；目录支持 `全部 / HF 自定义 / 预置精选` 筛选与自定义模型移除（保留“选择模型”为卡片首个 `<button>` 以兼容既有键盘焦点契约）。
    4. **外部 AI 客户端接入面板（`.connector-panel`）**：提供 Open WebUI、Cherry Studio、LobeChat、Cursor / Cline、SillyTavern 与自定义 Web 应用预设，支持纯桌面端留空 URL，以及统一网关地址一键复制。
  - **原验收结果**：`python -B -X utf8 verify.py --browser` 通过 163 项本地测试、浅色主题 1440／1024／768／390 四档无横向溢出、P1/P2/P3、AetherHub 联调与隔离三级关闭。深色截图覆盖 1440 宽度。Hugging Face 浏览器解析使用测试数据，`cloud_gpu_tested=false`。
  - **接手调整**：来源下拉菜单的无障碍名称改为“模型元数据来源”。云端部署时的权重下载由对应运行环境处理。

## 三步模型部署向导

- 概览以「部署模型」为首要入口。向导依次选择模型、选择算力、确认启动，并共用原有模型库、Hugging Face 导入、部署表单和写请求控制。高级界面通过「打开模型管理」进入。步骤条和结果状态组件改自 Tabler 1.7.5，使用本地 CSS 和原有浅色、深色变量，许可证随源文件保留。
- 算力页展示全部六个平台，标明模型适配与任务占用情况，并读取各平台可确认的登录、实例与账号额度。确认页显示模型版本、平台、预计权重大小、显存建议和上下文。提交前可返回修改。提交失败保留确认页，任务通过网关验证后才展示可复制的连接地址与模型名称。
- 浏览器验收通过隔离后台检查目录选择、平台筛选、返回与确认、提交失败和成功结果。模型准备与推理由隔离测试处理器返回，不申请云 GPU。

## 首页试画

首页「一键画只小猫」使用默认模型和示例提示。模型服务页识别同一生图仓库，显示画面描述与版本选择。成功任务在概览中显示预览、下载与「再画一张」，历史也保留图片入口。浏览器回归覆盖首页默认试画、自定义描述和独立 GPU 的忙碌状态。

模型服务页可直接打开画图工作台。链接 `/?draw=Q4_K_M` 中的版本决定作品列表和实际提交的绘图模型。GPU 忙时仍可进入、编辑提示词和保存已完成的作品。页面通过已有任务、历史和图片接口读取数据。

## 新聊天的任务开场

```text
项目：<repo-root>
负责模块：frontend（工作台前端）
先读AGENTS.md、MODULES.md、PROJECT_STATE.md和docs/modules/frontend/README.md。
本次目标：优化模型目录筛选和选择体验；保持现有API字段及模型绑定行为。
完成后更新本模块的进度与验证记录；跨模块变更说明受影响的文件和接口。
```

## 文字与文生图首版候选（2026-11-19）

首页新增部署清单、按项选择机器、重试与明文密钥的单独交付弹窗。历史画图入口保留在更多工具。

2026-11-20 生图页面基于魔搭实时状态区分 GPU 正在工作、GPU 已关机和状态待刷新。轮询状态时禁用新生图请求，避免过期快照导致错误提示。


2026-11-20　部署结果按已部署、部署中、未部署成功和结束记录分组。同一部署只显示一张服务卡。失败记录可以单独撤销。魔搭生图卡同时检查平台关机状态和近期 ComfyUI 探测结果。隔离浏览器验证去重、撤销后移动分组、运行/关机/失联/过期四种入口显示，实际工作台复核两张服务卡和四项失败任务。

2026-11-21　隔离修复：部署清单将登记、历史验证与当前入口可达性分开展示；未知不等于离线，平台关机作为独立信息。失败卡用任务 ID 打开只读历史，未知关联不显示其他任务。工作台视图与首页两个锚点接入浏览器历史；同页后退/前进恢复视图与滚动，指定任务保留在 URL。201 项本地测试、语法检查和隔离 Chrome 通过，另用独立 Orca 浏览器复走首页 → 服务 → 失败详情 → 后退/前进。未部署到现用实例，未测试真实云端可用性。

- 2026-11-21（首页与客户端接入，隔离交付）：首页摘要卡支持鼠标与键盘、返回位置恢复和重放类型/精确任务导航。单模型连接弹窗显示模型名、兼容接口字段和遮盖密钥。连接设置按未配置、本机可管理酒馆、其他自管客户端分别展示。

- 2026-11-21（#5 视觉样板，隔离）：[中文服务控制台视觉规范](SERVICE_CONSOLE.md)覆盖概览、部署清单、共用单模型接入弹窗与概览高级区；部署记录及连接设置主体留待推广。交接证据见隔离目录同级 `design5-evidence/`。

- 2026-11-21（隔离 #6）：单模型弹窗继续从连接接口原样复制 `model`，现在是持久化可读 ID；样式及遮盖不变。隔离 Chromium 回归从实际剪贴板取 ID 后调用 `/v1/models` 与本地假上游。
- #6 后隔离候选：状态探测暂停时，首页服务显示「未核验」，与「本机服务已连接」并不矛盾。部署清单及部署向导提示探测暂停；历史「已部署」仍是登记结果，当前可用性不据此认定就绪。接入弹窗、可读 ID 原样复制及浏览器返回保持原行为；启动和恢复见[核心调度与启停](../core/README.md#临时暂停状态探测6-后的隔离候选)。
