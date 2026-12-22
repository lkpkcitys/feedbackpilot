# FeedbackPilot · 电商售后 AI 工单助手

> 把一条电商售后用户反馈，变成结构化结论（意图 / 情绪 / 紧急度 / 是否转人工 / 摘要 / 建议回复），再用可复现的评测看板持续迭代 Prompt 与运营策略。

**在线体验**：`<部署到 Streamlit Community Cloud 后在此填入公开链接>`（无需安装、无需 API key，打开即可点、可输入、可互动）

![单条分析](docs/screenshots/single_analysis.png)
![评测看板](docs/screenshots/eval_dashboard.png)

> 个人作品集项目（非真实公司项目）。数据全部为合成数据，`gold` 标签是模板 + 规则生成的标签，不是真人标注；所有指标只在「本合成测试集」上成立，不代表真实业务效果。

---

## 30 秒看懂

**输入**（合成工单）→ **模型输出**（结构化 JSON）→ **评测看板** → **运营动作**

| 输入（合成工单原文） | 输出（intent / 情绪 / 紧急度 / 转人工） | 摘要 / 建议回复（节选） |
|---|---|---|
| 示例 1：物流好评（T496） | 「物流很快，保温杯昨天下单今天就到了，谢谢。」 | 物流配送 / 满意 / 低 / 否 | 摘要：表扬物流配送很快；回复：感谢您的认可！很高兴保温杯及时送达，祝您使用愉快，欢迎再次光临。 |
| 示例 2：混合诉求（T394） | 「第一次买儿童水杯，有什么推荐的吗？对了，支付的时候能用花呗吗？」 | 售前咨询 / 中性 / 低 / 否 | 摘要：咨询儿童水杯推荐及花呗支付；回复：您好，儿童水杯可按材质和容量挑选，推荐食品级材质款；支付支持花呗，下单时选择即可。 |
| 示例 3：要求转人工（T306） | 「在吗？物流写着本人签收，可我人在家根本没见到数据线。麻烦转人工客服，不要机器人回复，到底能不能解决？」 | 物流配送 / 不满 / 中（gold 为高） / 是 | 摘要：物流显示签收但未收到货；回复：非常抱歉！已为您转接人工专员核实签收情况并跟进处理，请保持电话畅通。 |

> 以上是 `outputs/demo_cache.json` 中缓存的真实 v2 结果（示例 3 模型把紧急度判为「中」，gold 为「高」，但正确给出转人工——失败如实保留，不修饰）。注意：合成 gold 标签不是标准答案，模型与 gold 不一致处均如实展示。

**3 个核心亮点**

1. **完整闭环，不是只调一个 Prompt**：合成数据 → 规则基线 → 两个 Prompt 版本 → 100 条 test 集统一评测 → 失败案例 → 运营手册与 Prompt v3 回流机制。
2. **把「风险」放在「自动化」前面**：`needs_human` 采用「宁可多转人工」规则（高紧急 / 投诉监管 / 人身安全 / 资金安全 / 明确要求人工 / 大额退款纠纷 / 多次未解决）。评测不只看准确率，还模拟了**自动化覆盖率 vs 风险漏放率**的权衡。
3. **可复现、可追溯、诚实**：固定 seed=42 一键重现 500 条数据；所有报告数字都由 `src/run_eval.py` 从 `outputs/*.csv` 计算写入 `outputs/eval_summary.json`；用合成数据是规则标签这一点在 README、数据字典、App 看板里都写清楚。

## 真实评测结果（test 集 100 条，全部来自 `outputs/eval_summary.json`）

运行设置：DeepSeek `deepseek-flash`，temperature=0，thinking 关闭，JSON Output；v1 / v2 各 100 次调用（另有 5 次 smoke test，见 `outputs/smoke_test.json`）。两个 LLM 版本均 **0 次 JSON 解析失败、0 次 schema 非法、0 次 API 错误、0 次重试**；summary ≤25 字 / reply ≤100 字合规率 100%。

| 模型 / 版本 | intent 准确率 | macro-F1 | 高紧急召回 | needs_human 召回 | JSON 失败率 | 平均耗时 | 每千条估算成本 | 自动化覆盖率 | 风险漏放率 |
|---|---|---|---|---|---|---|---|---|---|
| baseline（关键词/正则规则） | 95.0% | 0.9467 | 100.0% | 100.0% | 0.0% | 0.000s | $0.0000 | 61.0% | 0.0%（0/61） |
| v1_basic（zero-shot Prompt） | 85.0% | 0.8433 | 96.3% | 97.3% | 0.0% | 1.040s（P95 1.287s） | $0.2082（≈¥1.50） | 45.0% | 2.2%（1/45） |
| v2_structured（结构化 Prompt + few-shot） | 89.0% | 0.8901 | 85.2% | 91.9% | 0.0% | 0.906s（P95 1.153s） | $0.6640（≈¥4.78） | 64.0% | 4.7%（3/64） |

其他数字：情绪准确率 baseline 84.0% / v1 83.0% / v2 81.0%；紧急度准确率 88.0% / 75.0% / 87.0%；needs_human 精确率 94.9% / 65.5% / 94.4%；平均 tokens 0 / 400 / 1923；v2 的 P95 1.153s。成本按官方定价页（日期 2026-12-22）高峰、输入缓存未命中估算，**不是真实账单**；按人民币汇率 7.2 近似折算仅供参考。

### 3 条最重要的发现

1. **v2 明显优于 v1，但在合成 test 集上仍没有打赢规则基线**：v2 相比 v1 把 intent 准确率从 85.0% 提到 89.0%、macro-F1 从 0.8433 提到 0.8901、紧急度准确率从 75.0% 提到 87.0%、needs_human 精确率从 65.5% 提到 94.4%；但 baseline 的 intent 95.0%、转人工召回 100% 仍更高。原因是**合成数据 + 规则标签的同源优势**：`gold_needs_human` 由关键词规则定义、`gold_*` 来自模板，规则基线又是在同一分布的 dev 集上调过的，而大模型只能从 Prompt 猜合成口径；合成集的「不满/中性」「中/低」「中/高」边界和常识并不完全一致（例如「优惠券用不了」gold 记不满，模型更倾向读作中性询问）。这不代表规则基线在真实工单上更强——恰恰说明需要真实数据和人工标注来验证。
2. **风险优先：自动化覆盖率越高，越要盯住「风险漏放率」**：baseline 自动处理 61 条、漏放 0 条；v1 自动处理 45 条、漏放 1 条（2.2%）；v2 自动处理 64 条、漏放 3 条（4.7%，其中 2 条是 699/899 元退款「一直不退、拖了 6 天」被模型认为“未拒绝/未升级”，1 条是售前急用被正确判为高紧急却填了不需要人工，违反 Prompt 里的 R1 规则）。
3. **LLM 的价值边界在于「结构化 + 草稿 + 泛化」，不是替代规则**：v2 零 JSON 失败、摘要/回复/理由可直接阅读，结构化 Prompt 让 v1 的过度转人工（19 个 FP）降到 2 个 FP；但 few-shot 让平均输入从 302 涨到 1826 tokens，每千条估算成本从 $0.2082 涨到 $0.6640（3.2 倍，绝对值仍低）。落地应采用**规则硬兜底（高风险强制转人工）+ AI 摘要/草稿 + 人工确认**，并在真实数据上再做 v3 与成本优化（如精简 few-shot、利用缓存定价）。

### 错误分析（详见 `outputs/error_cases_v2.md` 与 `reports/evaluation_report.md`）

- v2 在 100 条中有 45 条至少错 1 项；其中 3 条为高风险漏放（见上）。
- 意图错 11 条：价格优惠 → 其他 3 条（多为「很划算/满意」的表扬被归入其他）、售前 / 物流 / 支付账号三者边界（如「花呗分期用不了」被归到售前咨询）、商品质量 → 退换退款 1 条。
- 情绪错 19 条（多为 gold 不满 vs 预测中性，如支付失败、优惠券用不了、物流 8 天没更新）；紧急度错 13 条（商品质量瑕疵 gold 中 vs 预测低、要求负责人 gold 高 vs 预测中）。
- 逐类 F1（v2，详见看板）：商品质量 0.960、发票报销 1.000、退换退款 0.929、支付账号 0.909、物流配送 0.889、价格优惠 0.870、其他 0.815、售前咨询 0.750。

### 运营含义

- **不能直接拿 64% 的自动化覆盖去放自动回复**：在本合成 test 集上，每 64 条被自动处理的工单里就有 3 条本应转人工（3/64 = 4.7%），必须加规则白名单（投诉/12315/安全/资金/明确要求人工/大额退款拖延 → 一律人工）与「愤怒但判否」全量复核。这是示意性风险说明，不是业务预测。
- 评测看板要**同时看质量、风险、成本、延迟**：只看 intent 准确率会忽略漏放；只看成本会忽略 few-shot 带来的 3.2 倍单价。
- 下一步（v3 计划，尚未在 test 上调参）：把「urgency=高 ⇒ needs_human=是」「≥500 元且退款拖延/不给退 ⇒ 是」写成硬约束并补 2 条 few-shot；补充「价格优惠/表扬」边界示例；这些改动应在 dev / 影子流量上验证后再上线。

---

## 项目定位与边界（先说清楚）

- **这是什么**：个人作品集项目，用来演示「AI 应用落地 + 运营思维」的完整方法：数据 → Prompt/模型 → 评测 → 错误分析 → 运营动作。
- **这不是什么**：不是真实公司的生产系统，不是真实客户数据，不是真人标注数据集，也不是真实商业成果。
- **合成数据**：`data/tickets.csv` 的 500 条工单由 `src/generate_data.py` 用固定种子 42 生成（20 种商品、情境模板 + 同义改写、口语化、错别字、多诉求混杂、情绪/催促升级）。不来自任何真实用户或平台。
- **gold 标签**：`gold_intent / gold_sentiment / gold_urgency` 是模板标签；`gold_needs_human` 由显式规则函数 `rule_needs_human(text, urgency)` 计算（R1–R7，见 `data/data_dictionary.md`）。**不是真人标注**。
- **局限**：dev / test 同分布导致结果偏乐观；规则基线在 `needs_human` 上天然占优（因为 gold 也是规则）；没有标注者一致性数据；类别边界是人为约定。因此本项目的指标只用于**版本对比与方法演示**。

---

## 我是怎么做的

### 1) 数据：500 条可复现的合成售后工单

| 项目 | 说明 |
|---|---|
| 文件 | `data/tickets.csv`（字段见 `data/data_dictionary.md`） |
| 规模 | 500 条（唯一文本 500 条）；`dev` 400 条（每类 intent 50 条）+ `test` 100 条（8 类 intent 各 12–13 条，按 intent 分层） |
| 标签 | intent（8 类）、sentiment（4 类）、urgency（3 类）、needs_human（是/否） |
| 让数据不模板化 | 每个 intent 6–8 个情境组、共约 130 个同义改写模板；场景专属商品池；口语化替换；错别字替换；约 10% 混入一句其他意图的小诉求；约 22% 的「不满」情境追加投诉/转人工/找负责人/多次未反馈升级句 |
| 转人工规则 | R1 高紧急；R2 投诉/监管/法律/媒体；R3 人身/健康安全；R4 资金安全；R5 明确要求人工；R6 ≥500 元大额退款纠纷；R7 多次反馈未解决 → 满足任一即为「是」 |

### 2) Prompt 版本（可比较）

| 版本 | 说明 |
|---|---|
| `baseline` | 不用大模型的关键词/正则规则基线（`src/baseline.py`）：intent 用 8 组加权关键词（只看主句，遇到「另外/对了/顺便」等连接词截断）；情绪用三组情绪词；紧急度用高/中关键词 + “N天”正则 + 组合规则；转人工用高紧急/风险关键词/大额退款纠纷；摘要与回复用模板 |
| `v1_basic` | 简单 zero-shot：只给标签列表 + JSON 输出要求，不给定义、优先级、示例和转人工细则 |
| `v2_structured` | 结构化 Prompt：8 类标签定义 + 判定优先级 + 5 个 few-shot 示例 + 高风险转人工规则 + summary/reply 长度要求 + 只输出 JSON |

模型：DeepSeek `deepseek-flash`（OpenAI 兼容接口 `https://api.deepseek.com`），`temperature=0`，`response_format={"type":"json_object"}`，并在请求里关闭 thinking（`extra_body={"thinking":{"type":"disabled"}}`）以保证更快更省。JSON 解析、字段校验、重试、耗时与 token 记录都在 `src/ai_client.py`。

### 3) 评测方法

- 只在 `test` 100 条上报告最终结果；调关键词和 Prompt 只看 `dev` 失败案例。
- 指标：intent 准确率、macro-F1（8 类 F1 平均）、逐类 P/R/F1、混淆矩阵；情绪/紧急度准确率；高紧急召回率；needs_human 精确率/召回率；JSON 解析失败率；平均/P95 耗时；token 与每千条估算成本；**自动化覆盖率 vs 风险漏放率**、长度合规率。
- **自动化策略模拟**：预测 `needs_human=否` 视为「可自动处理」。自动化覆盖率 = 预测否占比；风险漏放率 = 被预测否的工单中 gold 实际为「是」的比例（越高越危险）。
- **成本估算**：按 DeepSeek 官方定价页（`https://api-docs.deepseek.com/quick_start/pricing`，抓取日期 2026-12-22）`deepseek-flash` 高峰时段、输入缓存未命中 $0.30/百万 tokens、输出 $1.20/百万 tokens 估算；不是真实账单（真实有缓存命中折扣和非高峰半价）。

### 4) 模型输出 JSON 字段

`intent`, `sentiment`, `urgency`, `needs_human`, `summary`（≤25 字符）, `suggested_reply`（≤100 字符）, `reason`（简短）。解析时去掉 markdown 代码围栏；校验必填字段、枚举取值、`needs_human` 布尔归一化；长度超限只记 warning 不篡改原文。

---

## 如何运行（本地）

```bash
cd feedbackpilot
python -m pip install -r requirements.txt -r requirements-dev.txt

# 1) 配置 key（三选一，优先级 st.secrets > 环境变量 > .env）
#    a. 复制 .env.example 为 .env，填入 DEEPSEEK_API_KEY=sk-...
#    b. 或设置系统环境变量 DEEPSEEK_API_KEY
#    c. 或复制 .streamlit/secrets.toml.example 为 .streamlit/secrets.toml 并填入

# 2) 生成 500 条合成数据（seed=42，可复现）
python src/generate_data.py

# 3) 只跑规则基线（不需要 key）
python src/run_eval.py --versions baseline

# 4) API smoke test（5 次调用：4 条 dev × v2 + 1 条 × v1）
python src/smoke_test.py

# 5) 完整评测（100 条 test × baseline/v1/v2，约 200 次模型调用）
python src/run_eval.py

# 6) 生成公网演示用的预生成缓存（复用 eval_v2.csv，不再额外调用）
python src/make_demo_cache.py

# 7) 启动 Web App
streamlit run app.py
# 浏览器打开 http://localhost:8501

# 8) 单元测试（不需要 API key；有 demo_cache 后全部用例都会执行）
python -m pytest tests -q
```

> 没有 key 也能启动 App：自动进入**演示模式**，3 条示例工单展示 `outputs/demo_cache.json` 里的真实缓存结果；其他输入会明确提示「实时分析需要配置 DeepSeek API key」，不会假装是模型结果。

### 部署到 Streamlit Community Cloud（公网可交互）

1. 把本目录推送到你的 GitHub 仓库（`.env` 已被 `.gitignore` 忽略，不会被提交）。
2. 打开 https://share.streamlit.io → New app → 选择仓库、分支，Main file path 填 `app.py`。
3. 在 App 的 **Settings → Secrets** 粘贴（替换成你自己的 key）：
   ```toml
   DEEPSEEK_API_KEY = "sk-你的key"
   ```
4. Deploy。公网演示页不需要访问者提供 key：
   - 默认单条分析会**实时调用** DeepSeek（每次消耗少量 token，建议分享时留意额度）；
   - 批量页默认使用已保存的 `outputs/eval_v2.csv` 缓存，不烧钱；「实时分析前 10 条」按钮才会计费；
   - 如果想完全零成本演示，可以不填 Secret：App 进入演示模式，3 条示例可用缓存，其余输入明确提示需要 key。
5. 部署后把公开链接填到本 README 顶部的「在线体验」。

> 部署网络环境说明：Streamlit Community Cloud 需要仓库公开或授权访问；`requirements.txt` 已包含运行所需依赖（`streamlit`, `openai`, `python-dotenv`, `pandas`, `altair`）。

---

## 项目结构

```
feedbackpilot/
├── app.py                      # Streamlit 前端入口（三个 Tab：单条分析 / 批量工单 / 评测看板）
├── requirements.txt            # 运行时依赖（含 altair）
├── requirements-dev.txt        # 本地测试依赖（pytest）
├── .env.example                # DEEPSEEK_API_KEY 占位符（.env 不提交）
├── .gitignore
├── README.md
├── data/
│   ├── tickets.csv             # 500 条合成工单（含 gold 与 split）
│   └── data_dictionary.md      # 字段、标签定义、转人工规则、合成方法、局限
├── src/
│   ├── config.py               # 路径、模型、标签、单价、演示工单等配置
│   ├── generate_data.py        # 合成数据 + gold_needs_human 规则
│   ├── prompts.py              # baseline 说明 / v1_basic / v2_structured / few-shot
│   ├── ai_client.py            # DeepSeek 调用、重试、JSON 解析与校验、脱敏
│   ├── baseline.py             # 关键词/正则规则基线
│   ├── run_eval.py             # test 集评测、指标汇总、失败案例生成
│   ├── smoke_test.py           # 真实 API smoke test（5 次调用）
│   ├── make_demo_cache.py      # 生成演示缓存（只接受真实 v2 结果）
│   └── take_screenshots.py     # 本地启动 + Edge 无头截图
├── outputs/
│   ├── eval_baseline.csv / eval_v1.csv / eval_v2.csv
│   ├── eval_summary.json       # 所有指标的唯一数据源
│   ├── eval_results.csv        # 对比表草表
│   ├── error_cases_v2.md       # v2 失败案例（10–15 条）
│   ├── demo_cache.json         # 演示模式缓存（3 条示例的真实 v2 结果）
│   └── smoke_test.json
├── reports/
│   ├── evaluation_report.md    # 评测报告
│   └── ops_playbook.md         # 一页运营落地手册
├── docs/screenshots/           # 单条分析 / 批量工单 / 评测看板截图
├── tests/                      # 不依赖 API 的单元测试
└── .streamlit/
    ├── config.toml
    └── secrets.toml.example    # 部署 secret 占位符（secrets.toml 不提交）
```

---

## 诚实声明（Limitations）

- **不是真实企业项目**：这是我的个人作品集项目，用于证明我理解「AI 应用落地 + 运营指标闭环」，不代表任何真实公司的产线或商业成果。
- **不是真实数据**：500 条工单和「用户回复」全部是合成的；`gold` 标签是模板 + 规则生成的标签，**不是真人标注**，因此不存在标注者一致性（Kappa）这类指标。
- **不能从准确率推导人力节省**：本报告不会写「accuracy XX% 所以能省 XX% 人力」；所有结论都限定在「本合成 test 集上」。
- **规则基线在 needs_human 上偏强**：因为 `gold_needs_human` 本身由关键词规则定义，规则基线命中关键词是「同源优势」，这不代表它在真实非结构化工单上也有同样表现。
- **成本是估算值**：按 DeepSeek 官方定价页高峰、缓存未命中价格估算，不是真实账单。
- **dev / test 同分布**：结果偏乐观，没有外部真实测试集。

## 简历描述（3 条，写实版本，可直接放入简历）

- 独立设计并实现「FeedbackPilot」电商售后 AI 工单助手（个人项目）：构造 500 条可复现合成工单（8 类意图 / 4 类情绪 / 3 级紧急度 / 7 条转人工规则），实现关键词规则基线与两版 Prompt（zero-shot、结构化定义 + 5 个 few-shot），在 100 条分层 test 集上统一评测；v2_structured 的 intent 准确率 89.0%、macro-F1 0.8901、JSON 解析失败率 0%、平均耗时 0.91s，较 v1 zero-shot（85.0% / 0.8433）明显提升。
- 搭建「质量 + 风险 + 成本」评测看板：统计高紧急召回（v2 85.2%）、needs_human 召回（91.9%）、自动化覆盖率（64.0%）与风险漏放率（4.7%），发现合成数据/规则标签下规则基线更强（intent 95.0%、转人工召回 100%），据此提出「规则硬兜底 + AI 摘要草稿 + 人工确认」落地策略；输出失败案例、一页运营手册（分流规则、人工兜底、4 个试点 KPI 口径、Prompt v3 回流流程），所有数字可由脚本从 outputs 复现。
- 完成可公网演示的 Streamlit 三 Tab 应用（单条分析 / 批量工单 / 评测看板）：无 API key 时进入演示模式（3 条真实缓存示例 + 新输入明确提示需配置 key），有 key 时实时调用；配套 DeepSeek 客户端（JSON 模式、关闭 thinking、429/5xx 重试、字段校验、密钥仅服务端、错误脱敏）、单元测试与 AppTest 验证。

---

## 面试/作品集亮点（给面试官看）

1. **AI 应用落地闭环**：不是「调个 API 就完事」，而是从合成数据设计（含标签规则与边界案例）、Prompt 迭代（规则基线 → zero-shot → 结构化 few-shot）、JSON 约束与失败重试、到评测看板与运营分流策略的完整闭环。
2. **运营视角的指标设计**：除了准确率/F1，还关注**高紧急召回、转人工召回、自动化覆盖率、风险漏放率、JSON 失败率、延迟与每千条成本**，并在报告与 `ops_playbook.md` 里明确「自动化覆盖 vs 高风险漏放」的取舍与 KPI 口径。
3. **可解释、可追溯、诚实**：所有数字由脚本从 `outputs/` 生成、可复现（seed=42）；失败案例按风险优先展示；合成数据与规则标签的局限在 README / 数据字典 / App 看板中明确标注，不夸大成果。

