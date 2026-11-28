# 前端设计规范 v2 · 票根（STUB）

> 本文取代 2025 年的赛博朋克版本（`docs/FRONTEND_DESIGN.md` 旧稿）。
> 旧稿里的霓虹描边、玻璃卡、发光阴影、渐变文字、全页淡入**一律废止**；
> 若代码与本文冲突，以本文为准，并回头改代码。

- 技术栈：Vue 3.5 + TypeScript + Vite 7 + Naive UI（按需 import）+ ECharts 6（按需注册）+ Pinia。
- 设计方向：**浅色纸面，一墨一朱**。纸负责"这件事发生过"，墨负责"这一行是什么"，朱只负责"这一处命中了"。
- 一句话原则：**界面上的每个数字都必须能指向它的来源**，否则删掉或标成 `—`。

---

## 1. 为什么不是"再换个皮肤"

旧版本的 AI 味来自三件事，配色只排第三：

1. **假数据**：KPI 写死、"系统正常"常绿、遗漏值用 `Math.random()`、0–1 置信度当 0–100。换成什么皮肤都还是"生成感"。
2. **模板语法**：玻璃卡 + 霓虹渐变 + 发光阴影 + hover 抬升 + 全页淡入上移 + 卡片 stagger。这些是模板的指纹。
3. **没有网格**：13 种字号、13 种圆角、142 处硬编码色值、`tabular-nums` 零处——数字不对齐，眼睛就知道"这不是正经台账"。

因此 v2 的第一条规则不是配色，而是**只允许有来源的数字**；第二条是**几何收敛**；第三条才是颜色。

---

## 2. 颜色

唯一允许写色值的文件是 `frontend/src/styles/tokens.css`。组件里出现 `#rrggbb`、`rgba()` 就是 bug（`naive-theme.ts` 例外，它必须把同一批色值以字面量交给 Naive）。

### 2.1 浅色（默认）

| 用途 | Token | 值 | 对比度 |
| --- | --- | --- | --- |
| 桌面（页面外层） | `--desk` | `#D9D7D0` | — |
| 票面（主表面） | `--paper` | `#F6F5F1` | 与 `--text-1` 16:1 |
| 次级纸面（表格行） | `--paper-2` | `#EFECE5` | — |
| 存根（右栏、票根区） | `--stub` | `#EAE8E1` | — |
| 凹槽（输入框） | `--sunken` | `#E2DFD6` | — |
| 反白块 | `--ink-block` | `#191A16` | — |
| 正文 / 标题 | `--text-1` | `#191A16` | 16.0:1 |
| 次级说明 | `--text-2` | `#4A4C43` | 8.0:1 |
| 图注 / 单位 | `--text-3` | `#66685E` | 5.0:1 |
| 禁用 / 装饰 | `--text-4` | `#8E8F86` | 3.0:1（不得用于正文） |
| 主色（链接、选中、主按钮） | `--ink-blue` | `#17356B` | 11.0:1 |
| 印朱（命中、中奖、开始预测） | `--stamp` | `#C0182A` | 5.65:1 |
| 印绿（正常、通过） | `--green` | `#226B47` | 5.9:1 |
| 赭黄（低置信、样本不足） | `--ochre` | `#8A6100` | 5.08:1 |

描边三阶：`--rule-hair #C9C6BC`（表格内线）、`--rule #A8A49A`（分组）、`--rule-strong #191A16`（票框）。

### 2.2 深色

深色不是"反色"，是把纸换成墨：`--paper #191B17`、`--paper-2 #202219`、`--stub #1C1E19`、`--sunken #14160F`，文字提到 `#F2F1EA / #CFCDC2 / #A8A79C`，主色提亮为 `#8FA9DC`，朱色提亮为 `#E4646E`（对深底 4.8:1）。

切换只发生在 `document.documentElement.dataset.theme`，由 `stores/ui.ts` 负责；图表在主题变化时销毁重建（`ChartFrame` 已实现），不做 CSS 滤镜。

### 2.3 铁律

- **朱色只给四件事**：命中、中奖、开始预测、当前期高亮。它不是"强调色"。
- **错误不靠色相**：错误是 1.5px 朱框 + 45° 斜纹（`.error-box`），与"命中"的实心朱章在形态上区分，色盲可读。
- **绿不表示涨跌**：绿=通过/正常。彩票语境里"涨"是误导。
- 任何"准确率"旁边必须能看到随机基线（超几何精确值：前区 ≥3 命中 1.39%，后区 ≥1 命中 31.82%）。

---

## 3. 字体与数字

- 数字与拉丁：**IBM Plex Mono**（自托管，latin 子集，400/500/600，`/public/fonts/*.woff2`，共约 44KB）。等宽字自带对齐，顺便消灭"数字跳舞"。
- 中文：系统黑体栈（`--font-sans`）。
- 11–12px 图注可用系统宋体（`--font-serif`），这是"印刷品"的次级线索。
- 混排一律 `font-family: var(--font-num), var(--font-sans)`：数字用 Plex，汉字回落到系统黑体。
- **所有数字加 `.num`**（= `font-variant-numeric: tabular-nums lining-nums`）。表格、指标、耗时、注数、金额，一个都不能漏。
- 字阶只有 8 级：`11 / 12 / 13 / 14 / 16 / 20 / 28 / 40`。40 每页最多一处。
- 中文标题 `letter-spacing: 0`（加字距是拉丁习惯，中文会散）；≤14px 的中文标题用 500 而不是 600。

---

## 4. 几何

- 圆角只有 `0 / 2px / 4px / 999px`（`--r-0/1/2/full`）。**没有 8/12/16/24**——这一条单独就能去掉大半模板感。
- 阴影只有两种：`--shadow-1: 0 1px 0 #B9B6AC`（纸的厚度）、`--shadow-2: 0 12px 32px -12px rgba(25,26,22,.28)`（浮层）。禁止外发光、彩色阴影、玻璃模糊、渐变文字、hover 位移。
- 栅格：12 列，gutter 16，页边 24，`max-width: 1560`。断点 1180 / 760 只在 `global.css` 定义。
- 骨架：侧栏 216（折叠 56）、顶栏 56、工具条 40；表格行高 28 / 32 / 40。
- 号码球 34×34：前区纸白 + 1.5px 墨边，后区墨底反白——**靠填充区分前后区，不靠色相**。命中 = 朱边 + 朱字 + 右上角 22×22 朱章。
- "撕口"（`.perf`）全页最多 3 处，多了就是装饰噪音。
- **列表 + 侧栏的页面（预测、验证）用"两列顶 + 全宽底"**：左列放参数与算法，右列是 sticky 运行单（`top: 56 + 16`），结果区脱离两列网格占满全宽，小票用 `repeat(auto-fill, minmax(340px, 1fr))`（1440 三列 / 1024·768 两列 / ≤760 单列）。
- **sticky 列必须 `align-self: stretch`**：父网格是 `align-items: start`，不撑开列高时 sticky 没有移动空间，滚到一半就跟着页面走了（这是实际踩过的坑）。
- 页面级断点可以比全局 1180 更早收：预测页在 1280 就改为整行堆叠（左列、运行单、结果依次满宽），因为 1181–1280 区间把 4/12 给侧栏会让运行单只剩 300px。

---

## 5. 动效

| Token | 值 | 用途 |
| --- | --- | --- |
| `--dur-1` | 80ms | 按压、勾选、焦点 |
| `--dur-2` | 160ms | 展开、切换、悬浮 |
| `--dur-3` | 240ms | 面板进出、抽屉 |

缓动：`--ease cubic-bezier(.2,0,0,1)`；进场 `.05,.7,.1,1`；离场 `.3,0,1,1`。

**白名单**（只有这五个）：`fade-in`、`row-in`（结果逐行落下，≤6 行）、`pop-in`、`stamp-in`（朱章盖下，240ms 一次）、`spin`（加载）。

**黑名单**：float 漂浮、呼吸发光、全页淡入上移、卡片 stagger、hover 抬升、状态点 pulse、数字滚动跑马、骨架屏闪烁、视差、3D 倾斜。

`[data-motion='off']` 与 `prefers-reduced-motion: reduce` 下所有动画降为 1ms（已实现，别绕开）。

---

## 6. 信息架构

```
工作台 /            今天该做什么：最新一期、数据台账、最近运行、上次验证
预测   /predict     选算法 → 看预算 → 出号 → 存证
验证   /verify      算法回测（带随机基线） / 单期复盘
数据   /data        记录 / 频率 / 冷热 / 遗漏 / 走势（Tab，URL 即状态）
实验室 /lab         后端测试引擎的 SSE 批量对奖
存证   /run/:id     只读运行记录，可导出 JSON
设置   /settings    外观、预测默认、数据与验证、服务
```

旧路由全部 redirect：`/dashboard→/`、`/history→/data?tab=records`、`/analysis→/data?tab=topic`、`/compare→/verify`、`/testing→/lab`。

URL 即状态：`/predict?m=markov,ensemble&p=500&c=5&bet=single&fc=6&bc=3`、`/data?tab=frequency`。刷新、分享、后退都成立。

布局规则：**页面是"一张票"，不是"一叠卡"**。每页最多一个主面板 + 一个侧栏（`--stub`），侧栏在 1180 以下沉到底部。禁止一屏超过 3 个同权重面板。

---

## 7. 组件契约

`frontend/src/components/ui/`（barrel 导出）：

| 组件 | 关键 props | 用途 |
| --- | --- | --- |
| `AppButton` | `variant: default/primary/stamp/ghost/quiet/danger`、`size`、`block`、`loading`、`to` | 印章按钮。朱色只用于 `stamp`（开始预测） |
| `SurfacePanel` | `title`、`meta`、`tone: paper/stub/inverse/flush`、`framed` | 唯一的面板容器。不要再写玻璃卡 |
| `TicketBall` | `n`、`area: front/back`、`state: idle/hit/miss/dan/tuo`、`size` | 号码球 |
| `MetricBlock` | `label`、`value`、`unit`、`hint`、`size`、`tone` | 指标。空值渲染 `—`，不许编 0 |
| `StateBlock` | `kind: loading/empty/error/offline` | 空/错/离线状态。错误用朱框斜纹 |
| `ChartFrame` | `option`、`height`、`loading`、`error`、`empty` | ECharts 容器：ResizeObserver + 主题重建 + 空态 |
| `SourceTag` | `kind: live/cached/derived/manual/missing` | 数字的来源标签。防造假的第一道闸 |
| `SegmentedControl` | `options`、`modelValue`、`ariaLabel` | 单选段。别用一排裸按钮 |
| `ToggleSwitch` | `modelValue`、`label`、`hint` | 开关。**每个开关必须有消费者**，否则删掉 |
| `DataSheet` | `columns`、`data`、`paginate`、`pageSize` | 表格。行高 28，等宽数字 |
| `AppIcon` | `name`、`size` | 自绘图标（1.5px 方头），不引图标库 |

Naive 组件按需 `import`，风格由 `styles/naive-theme.ts` 覆盖（圆角 2、字号 14、纸面底色）。不要再 `app.use(naive)`。

---

## 8. 写作口吻

- 说事实，不说口号。`已连接 · 25ms`，不是 `系统运行正常 ✨`。
- 给数字必须给口径：`2,946 期` 后面跟 `截至 2026-11-09`。
- 失败要说清失败在哪：`无法连接后端（请确认 API 服务已在 6000 端口运行）`，不是 `请求失败`。
- 不承诺中奖。置信度是"模型自评"，不是"中奖概率"，文案里必须写明。
- 不用感叹号，不用 emoji，不用"智能""赋能""一键"这类填充词。

---

## 9. 验收清单（改任何页面前先过一遍）

- [ ] 页面里没有 `#` 开头的色值、没有 8/12/16/24 圆角、没有 `box-shadow` 发光。
- [ ] 所有数字有 `.num`，所有非实时数字有 `SourceTag`。
- [ ] 空态、错误态、离线态都有真实文案，不是 `--` 或空白。
- [ ] 1440×900 首屏能看到主操作；768 下无横向滚动（`scrollWidth === innerWidth`）。
- [ ] Tab 焦点可见（`outline` 不被清零），`aria-label` 覆盖图标按钮与分区控件。
- [ ] 主题切换后图表重绘、对比度不塌。
- [ ] 动效只用了白名单里的五个，`prefers-reduced-motion` 生效。