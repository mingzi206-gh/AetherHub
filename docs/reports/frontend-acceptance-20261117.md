# 工作台前端（frontend）验收与最小问题评估报告

- **评估日期**：2026-11-17
- **评估模块**：`frontend`（只读审查 `web/`、`browser-smoke.mjs` 及当前 [CONTRACTS.md](CONTRACTS.md) / `/api/*` 实现）
- **基线证据**：
  - 既有整体验证报告：[logs/verification/20261117T134748117309Z/report.json](logs/verification/20261117T134748117309Z/report.json)（语法检查通过；92 项单元测试与契约检查通过；隔离浏览器 `browser-smoke.mjs` 在 `1440`/`1024`/`768`/`390` 四个视口通过，无异常抛错）。
  - 文件一致性校验：`web/index.html`、`web/style.css`、`web/app.js`、`web/js/api.js`、`web/js/catalog.js`、`web/js/workspace.js`、`browser-smoke.mjs`、`app.py`、`jobs.py`、`managed_services.py`、`language_options.py`、`providers.py` 与上述验证快照完全一致（SHA-256 哈希无漂移）。
  - 本轮补充隔离检查证据（仅针对已有自动化未覆盖的边界条件，使用独立临时本地 aiohttp fixture + 无头 Chrome，未触碰生产入口或云端 GPU）：
    - 检查结果数据：[logs/frontend-acceptance-20261117.json](logs/frontend-acceptance-20261117.json)
    - 窄屏与常规屏截图：`logs/frontend-acceptance-shots/history-1440.png`、`connections-1440.png`、`history-390.png`、`connections-390.png`

---

## 一、覆盖情况与未覆盖边界

| 评估维度 | 已有自动化覆盖（`verify.py --browser`） | 本轮补充检查（临时本地 fixture / 代码核对） | 仍未覆盖范围 |
| :--- | :--- | :--- | :--- |
| **接口契约与字段对齐** | `test_contracts.py` 校验 `/api/state` v3、`/api/catalog`、`/api/selection`、`/api/jobs`、`/api/history` 字段及不合法组合拒绝 | 逐行核对 `web/`、`app.py`、`model_catalog.py`、`language_options.py`、`managed_services.py` 与 `CONTRACTS.md`；验证非默认 `tavern_url` 渲染 | 真实云平台响应耗时波动、实际模型推理回答流 |
| **部署 / 独立服务 / 应用绑定边界** | `browser-smoke.mjs` 验证浏览/筛选/选择模型不改 `active`；`--shutdown-test` 验证三级隔离停止 | 核对 `save-selection`、`deploy_language`、`connect_language`、`stop_service`、`stop_module`、`shutdown_all` 的按钮语义、边界文案与状态传递 | 真实云 GPU（Radeon/魔搭/Kaggle/Colab）下 `deploy_language` / `connect_language` 全链路执行 |
| **错误与空状态** | 仅覆盖有记录时的常规页面，未覆盖空列表、HTTP 500、403 纯文本与 `/api/history` 失败 | 在本地临时 fixture 上实测：`/api/state` 500 后恢复、403 Forbidden（匹配 `app.py` 真实行为）、空 `model_services`、空 `language_url`、空 `history`、`/api/history` 500 | `navigator.clipboard` 被策略禁用、弱网超时中断 |
| **键盘焦点与可访问名称** | 仅检查侧边栏 `.nav-item` 尺寸与可见性 | 实测目录「选择模型」按钮触发后的 `document.activeElement`；检查 `.copy-btn`、`aria-current`、`<dl>` 内容模型及全页表单控件标签 | 真实读屏软件（NVDA/Narrator）语音朗读与对比度仪器自动扫描 |
| **窄屏与响应式** | `1440`/`1024`/`768`/`390` 全四视图 `scrollWidth <= innerWidth`；保存 `app-*` 和 `models-*` 截图 | 补抓 `history` 与 `connections` 在 `1440px` 和 `390px` 截图并人工目视检查，验证 `390px` 下均为 `scrollWidth: 390` 无重叠遮挡 | 极窄屏（`<360px`）或 200% 浏览器文字缩放下的折行表现 |
| **加载 / 轮询与交互状态** | 覆盖初始连接等待与 `selectionDirty` 正向触发 | 实测轮询断线再恢复后 `#notice` 状态、下拉框改回原值后徽标状态、非概览页切换视图时的滚动位置 | 多标签页同时打开时的状态竞态 |

---

## 二、逐项验收结论

### 1. 界面承诺与既有后端字段一致性
- **总体一致**：`web/` 读取 `health`、`job`、`modules`、`model_services`、`catalog`、`connections`、`csrf` 均严格对应 `CONTRACTS.md` 中的 `/api/state` v3 与 `/api/history` 结构；所有 `data-action`（`recover_all`、`recover_language`、`recover_image`、`configure_tavern`、`verify`、`login_language`、`login_image`、`deploy_language`、`connect_language`、`shutdown_all`、`stop_service`、`stop_module`）和表单校验规则与 `jobs.py` / `model_catalog.py` 一致。
- **发现的不一致（3 处）**：
  1. 侧边栏「听雨楼」入口与概览页「进入酒馆」按钮仍写死 `http://127.0.0.1:8000/`，未跟随 `state.connections.tavern_url` / `state.modules[0].url` 同步更新（而连接设置页 `#tavern-connection-url` 已正确同步为 `http://127.0.0.1:8999/`）。
  2. 显存预算筛选下拉 `#model-vram`（`15`/`24`/`30`/`48`/`192`）缺少后端 `model_catalog.CAPACITY` 中已定义的 `40` GiB（Colab A100）；「连接设置」各平台卡片文案仍仅列举历史默认模型，未提示该平台现已支持目录中的候选模型。
  3. 后端侧提示文案滞后一处（需核心/后端顺手对齐）：[language_options.py](language_options.py#L64) 异常提示仍写作 `请点击“准备并切换”`，而前端主按钮已改为 `部署并绑定听雨楼`。

### 2. 部署 / 独立服务 / 应用绑定边界
- **验收通过**：
  - 「保存选择」仅调用 `POST /api/selection`，明确标注“尚未保存或部署，听雨楼当前绑定不受影响”；目录卡片点击「选择模型」不触发任何写请求或 GPU 分配。
  - 「部署为独立服务」（`deploy_language`）与「部署并绑定听雨楼」（`connect_language`）在控制台旁有明确边界说明；已登记服务列表区分“应用绑定：xxx”与“独立服务，尚未绑定应用”，并明确提示“登记记录不代表当前在线”。
  - 停止操作在界面层级与文案上清晰分离：`关闭本模块`（`stop_module`）、`停止此服务`（`stop_service`）与`关闭全部服务`（`shutdown_all`）含义准确。
- **细节瑕疵**：触发 `deploy_language` 或 `connect_language` 后，系统自动保存 `/api/selection` 并重置 `selectionDirty = false`，但 `#selection-feedback` 仍保留之前“尚未保存或部署”的旧提示文字。

### 3. 错误与空状态
- **空状态表现良好**：`model_services` 为空时展示引导提示；`history` 为空时展示空态文案并隐藏 `#history-detail`。
- **实测发现的缺陷**：
  1. **403 纯文本响应解析崩溃**：`app.py` 的 `local_only` 中间件在 Origin 或 CSRF 校验失败时直接抛出 `web.HTTPForbidden()`（返回 `403: Forbidden` 纯文本而非 JSON），前端 `api()` 无条件调用 `await response.json()`，在实测中抛出原始 `SyntaxError` 而非可理解的中文提示。
  2. **空连接地址仍可复制**：当 `connections.language_url` 为空时，界面回退显示占位符 `'准备后生成连接'`，此时旁边的 `.copy-btn` 未禁用，点击会把占位中文写入剪贴板。
  3. **`loadHistory()` 报错样式与详情残留**：`/api/history` 请求失败时直接把错误文案写入 `#history-list.textContent`，缺少 `.empty` 样式且不会隐藏旧的 `#history-detail`。
  4. **任务异常阶段的边界空值**：`job.state === 'attention' | 'failed'` 拼接错误通知时直接引用 `s.message`，若某阶段尚未写入 `message` 字段会拼出 `"undefined"`。

### 4. 键盘焦点与可访问性（A11y）
- **实测发现的缺陷**：
  1. **目录选卡焦点丢失（高影响）**：在模型目录用键盘或鼠标触发 `.catalog-card button`（`选择模型`）时，`updateModelFields()` 会触发 `renderCatalog()` 执行 `list.replaceChildren()`，把当前获得焦点的 `<button>` 从 DOM 中销毁，实测 `document.activeElement` 退回 `BODY`（`inDomAfter: false`）。
  2. **复制按钮无区分性可访问名称且违反 `<dl>` 内容模型**：`#view-connections` 中 3 个 `.copy-btn` 均只有文本 `"复制"` 且无 `aria-label`（屏幕阅读器无法区分对应哪一条地址）；同时 `<button>` 作为 `<dl><div>` 的直接子元素（与 `<dt>`/`<dd>` 同级），不符合 HTML `<dl>` 内容模型（应放在 `<dd>` 内）。
  3. **历史列表选中态缺少语义属性**：`.history-row` 仅使用 `.active` CSS 类区分当前查看记录，缺少 `aria-current="true"`（或 `aria-pressed="true"`）。

### 5. 窄屏与布局
- **验收通过**：在原有 `app-*`、`models-*` 四档无溢出基础上，本次实测 `history` 与 `connections` 在 `1440px` 和 `390px` 均保持 `scrollWidth === innerWidth`（`390 === 390`），卡片间距、文字换行与按钮排列完整可读。
- **体验瑕疵**：`showView()` 切换视图未重置页面滚动位置。若用户在「模型服务」或「连接设置」底部点击操作按钮切回「概览」（或切换导航），`scrollY` 保持在 `600px` 等底部位置，导致顶部的 `#notice` 全局横幅与任务进度阶段区不在可视区域内。

### 6. 加载 / 轮询与交互状态
- **轮询断线恢复缺陷（高影响）**：实测 `/api/state` 返回 500 时页脚变为 `'本机服务连接中断'` 并弹出红色 `#notice`（`'工作台暂时未连接，请重新打开桌面入口。'`）；当服务恢复、后续轮询重新成功时，页脚恢复为 `'本机服务已连接'`，但若当前 `state.job` 为 `null`（`render()` 在第 44 行提前返回）或 `key === lastJobKey`（旧任务未变化），顶部的红色断连错误横幅**永远不会被清除**。
- **其余细节问题**：
  - 将「部署所选模型」下拉框改回已保存的原始值后，`#selection-dirty-badge` 仍卡在 `'待保存选择'`。
  - 页面刚打开、首次 `/api/state` 尚未返回（或首屏失败无 `state.csrf`）时，带 `[data-action]` 和 `#save-selection` 的按钮仍处于可点击状态。
  - 停留在「部署记录」页期间若有后台任务状态更新或完成，历史列表不会自动刷新（需手动切离再切回）。

---

## 三、可立即修复的前端问题清单（仅限 `web/` 与 `browser-smoke.mjs`）

> 以下全部可在前端模块范围内独立修复，无需修改任何后端 API 契约或 Python 代码。

| 优先级 | 问题摘要 | 现实触发与实测证据 | 文件位置 | 影响 | 最小修复建议 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | **轮询断线恢复后错误横幅卡死不消失** | 后端短暂重启或 `/api/state` 偶发失败一次后恢复；当 `job === null` 或已完成任务未变化时，`#footer-status` 已恢复“本机服务已连接”，但 `#notice` 仍持续显示红色断连错误。实测：`logs/frontend-acceptance-20261117.json` `pollingErrorRecovery` | [web/js/workspace.js](web/js/workspace.js#L25-L45)、[web/js/workspace.js](web/js/workspace.js#L113-L121) | 误导用户认为工作台仍处于断连状态且遮挡正常视图判断 | 增加连接错误状态标记（如 `connectionLost`）；`refresh()` 成功且此前为断连状态时清除断连 `#notice`，并重算当前 `job` 对应提示 |
| **P1** | **非 JSON 错误响应（如 403）导致 `api()` 抛出 `SyntaxError`** | 页面留存过久导致进程重启后 `csrf` 失效，或本地代理触发 `app.py` 返回 `403: Forbidden` 纯文本时，`response.json()` 直接崩溃。实测：`forbidden403Real` 报错 `SyntaxError` | [web/js/api.js](web/js/api.js#L108-L114)（对应 [app.py](app.py#L30-L36)） | 用户看到晦涩 JS 解析错误而非明确的“请刷新页面”指引 | 先 `await response.text()` 再安全 `JSON.parse`；解析失败时按状态码兜底提示（如 `403` 提示刷新页面重新获取会话令牌） |
| **P1** | **目录选卡后键盘焦点跌落至 `BODY`** | 键盘用户 Tab 至目录卡片按 Enter 选择「选择模型」，`updateModelFields()` 重绘目录列表并 `replaceChildren()` 销毁当前按钮。实测：`focusOnCatalogChoose.afterTag === "BODY"` | [web/js/catalog.js](web/js/catalog.js#L133)、[web/js/catalog.js](web/js/catalog.js#L176-L186) | 键盘导航位置完全丢失，需从页面顶部重新 Tab | 选卡触发时记录来源并在重绘后将焦点移至控制台 `#language-provider`（或新生成的对应 `[data-model="..."] button`） |
| **P2** | **改回原选择后「待保存选择」徽标不复位** | 下拉框先切至其他平台再手工选回 `state.catalog.selection` 原值，因 `updateSelectionStatePill()` 判定 `differsFromSaved \|\| selectionDirty` 使前者失效。实测：`dirtyRevert.whenReverted === "待保存选择"` | [web/js/catalog.js](web/js/catalog.js#L38-L46) | 让用户误以为存在未保存改动 | 同步 `selectionDirty = differsFromSaved`（计算实际差异时不依赖旧 `selectionDirty`），当全部字段与 `saved` 一致时清除脏状态与旧提示 |
| **P2** | **「听雨楼」外链未同步 `connections.tavern_url` / `modules`** | 当后端配置使用非 8000 端口（如实测 `http://127.0.0.1:8999/`）时，侧边栏和概览页「进入酒馆」链接仍打开 `http://127.0.0.1:8000/`。实测：`tavernUrlSync` | [web/index.html](web/index.html#L46)、[web/index.html](web/index.html#L108)、[web/js/catalog.js](web/js/catalog.js#L226-L228) | 自定义端口环境下点击入口打不开酒馆 | 为两处 `<a>` 添加统一选择器（如 `[data-tavern-link]`）并在 `renderSelection()` 中同步更新 `href` 为 `conn.tavern_url \|\| state.modules?.[0]?.url` |
| **P2** | **占位连接文本可复制 + `.copy-btn` 缺少无障碍名称与 `<dl>` 结构修正** | 当 `language_url` 为空显示 `'准备后生成连接'` 时点击复制会写入占位中文；3 个复制按钮无 `aria-label` 且直接挂在 `<dl><div>` 下。实测：`connectionsA11y`、`emptyServicesAndUrl` | [web/index.html](web/index.html#L398-L418)、[web/js/catalog.js](web/js/catalog.js#L220-L228) | 读屏器无法分辨复制对象，HTML 语义不合规且可能复制无效占位文本 | 将 `.copy-btn` 移入对应 `<dd>` 内并补全 `aria-label`（如 `复制语言接口地址`）；当连接 URL 为空时禁用对应复制按钮 |
| **P2** | **切换视图不置顶，首屏通知与进度被滚出视野** | 在「模型服务」页底部点击「停止此服务」或从长列表底部切回「概览」，页面保持原滚动位置（实测 `scrollY: 600`）。实测：`scrollPreservedOnViewSwitch` | [web/js/api.js](web/js/api.js#L77-L95) | 任务报错通知 `#notice` 与 `#stages` 在视口上方不可见 | 在 `showView(next)` 切换页面时调用 `window.scrollTo({ top: 0, behavior: 'auto' })` |
| **P2** | **触发部署后 `#selection-feedback` 保留旧未保存提示** | 选择模型后直接点「部署为独立服务」或「部署并绑定听雨楼」，切回「模型服务」时仍显示 `"尚未保存或部署..."`。 | [web/js/workspace.js](web/js/workspace.js#L129-L137) | 已提交部署却仍提示“尚未保存” | `start()` 保存 `/api/selection` 成功后清空或更新 `#selection-feedback` |
| **P3** | **历史列表选中态 A11y、报错样式及详情残留** | `/api/history` 报错时直接覆写 `textContent` 且未隐藏旧详情；`.history-row` 缺少 `aria-current`。实测：`historyPopulated`、`historyError` | [web/js/workspace.js](web/js/workspace.js#L150-L200) | 报错时布局与字体丢失，读屏器无法感知当前高亮记录 | `.history-row` 切换时设置 `aria-current="true"`；`loadHistory()` `catch` 改用 `.empty` 节点并隐藏 `#history-detail` |
| **P3** | **零碎稳健性与筛选补全**：① 首屏未获取到 `state.csrf` 前禁用写操作按钮；② 任务阶段异常提示 `s.message` 缺省回退 `labels[s.state]`；③ `#model-vram` 补充 `40` GiB 选项；④ 补足 `browser-smoke.mjs` 对上述回归点的断言 | 冷启动首包未到前误点按钮会空令牌报错；A100 对应 40 GiB 无法精准筛选 | [web/js/workspace.js](web/js/workspace.js#L29-L31)、[web/js/workspace.js](web/js/workspace.js#L101)、[web/index.html](web/index.html#L265-L272)、[browser-smoke.mjs](browser-smoke.mjs) | 提升边缘场景稳定性与回归覆盖度 | 最小改动补齐回退值、`<option value="40">` 与隔离自动化断言 |

---

## 四、需要后端 / 跨模块支持的只读需求（交核心协调）

当前前端未编造任何平台登录态或实时额度。若下一阶段需要在界面兑现以下真实状态展示，需由 `core` / `compute` 在后端提供对应只读数据（不输出任何 Cookie、Token、API Key 或私有路径）：

1. **各算力平台登录态与会话摘要（用于「连接设置」卡片）**
   - **现状缺口**：`/api/state` 仅提供 `login_language` / `login_image` 触发动作与 `catalog.providers` 静态说明，前端无法得知 Radeon / 魔搭（NVIDIA & AMD）/ Kaggle / Colab 本地加密会话是否已存在、何时更新或是否已过期。
   - **建议扩展只读字段**（可挂在 `/api/state` 的 `provider_auth` 字典或 `catalog.providers[]` 上，仅限快速本地校验或最近一次操作缓存，绝不阻塞 `/api/state` 响应）：
     - `configured`（boolean）：本地加密凭据/登录配置是否存在
     - `login_state`（`"valid" | "expired" | "unconfigured" | "unknown"`）：基于本地可读校验或最近一次操作结果的会话状态
     - `updated_at`（number | string | null）：最近一次更新/登录时间戳
     - `quota_hint`（string，可选）：非敏感的只读额度或状态说明（无真实数据时返回 `""`，绝不伪造）
   - **前端用途**：在 `#view-connections` 各 `.connection-card` 展示会话状态徽标与最近更新时间，在触发部署前提示用户先更新已过期或未配置的登录。

2. **已登记模型服务的实时在线状态（用于「模型服务 -> 已登记的模型服务」）**
   - **现状缺口**：`managed_services.public(config)` 返回的 `state`（`registered` / `stopped` / `needs_attention`）仅代表登记元信息，而非进程/端口/隧道的实时可达性；目前 `health.services` 仅探测听雨楼当前绑定的 `language`/`image`/`magpie`/`tavern` 四项。
   - **建议扩展只读字段**（在后台探测循环中轻量更新缓存，附加于 `model_services[]` 单项）：
     - `online`（boolean | null）：最近一次非阻塞探测是否可达（未知/未测返回 `null`）
     - `checked_at`（number | null）：最近检测时间戳
   - **前端用途**：在 `.model-service-card` 上区分“登记状态”与“当前在线/离线”状态，替代当前静态“登记记录不代表当前在线”的兜底说明。

3. **后端错误文案与提示同步（交 `core` / `compute` 顺手清理）**
   - [language_options.py](language_options.py#L64) 错误信息 `尚无该模型的可用连接，请点击“准备并切换”。` 建议同步更新为与当前界面一致的 `部署并绑定听雨楼`（或 `部署为独立服务`）。
   - `app.py` 中 [local_only](app.py#L30-L36) 若可为带 `/api/` 前缀的 403 请求返回 JSON `{"error": ...}`，可与前端兜底解析形成双保险；若保持 `HTTPForbidden()` 不变，前端也可通过上述 **P1-2** 修复独立兜底。
