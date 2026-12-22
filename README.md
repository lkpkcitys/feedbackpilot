# FeedbackPilot · 电商售后 AI 工单助手

把一条电商售后用户反馈，转成可落地的结构化结论：**意图 / 情绪 / 紧急度 / 是否转人工 / 摘要 / 建议回复**，再用评测看板持续迭代 Prompt 和运营策略。

**在线体验：** https://feedbackpilot-ops.streamlit.app/ （无需安装、无需 API key，打开即可输入、点击、查看结果）

[评测报告](reports/evaluation_report.md) · [运营手册](reports/ops_playbook.md) · [错误案例](outputs/error_cases_v2.md) · [数据字典](data/data_dictionary.md)

<img src="docs/screenshots/single_analysis.png" alt="单条分析" width="720">

## 项目亮点

- **完整的 AI 应用闭环**：500 条合成工单 → 规则基线与两版 Prompt → 100 条 test 集统一评测 → 错误分析 → 运营分流策略，而不是只调一次 API。
- **用数据决定 Prompt 迭代**：v1_basic（zero-shot）→ v2_structured（标签定义 + 判定优先级 + 5 个 few-shot + 转人工规则），两项 LLM 版本均 100 条实测。
- **运营视角的评测**：除了准确率 / macro-F1，还看**高紧急召回、转人工召回、自动化覆盖率、风险漏放率、平均耗时、每千条成本**。
- **可直接操作的 Web App**：单条分析、批量工单、评测看板三个 Tab，手机上也能打开。
- **可复现**：固定 seed=42；所有指标由脚本从 `outputs/eval_*.csv` 生成，`outputs/eval_summary.json` 是唯一数据源。

## 在线体验

| Tab | 可以做什么 |
|---|---|
| 单条分析 | 输入一段售后反馈（或点示例）→ 查看 intent / 情绪 / 紧急度 / 是否转人工 / 摘要 / 建议回复 |
| 批量工单 | 查看 100 条 test 的模型结果，按意图、情绪、是否转人工筛选，下载 CSV |
| 评测看板 | 对比 baseline / v1_basic / v2_structured、看混淆矩阵与失败案例 |

公网演示页把 DeepSeek API key 放在 Streamlit Secrets 里，访客不需要自己配置 key。没有 key 时会自动进入演示模式，只展示预生成缓存，不会把新输入伪装成模型结果。

## 评测结果（合成 test 集，100 条）

数据集：500 条合成工单（`dev` 400 / `test` 100）。`gold` 标签由模板和显式规则生成，**不是真人标注**，数据与标签说明见 [data/data_dictionary.md](data/data_dictionary.md)。

模型：DeepSeek `deepseek-flash`，temperature=0，关闭 thinking，JSON Output；v1 / v2 各 100 次调用，JSON 解析失败率均为 0%。

| 版本 | intent 准确率 | macro-F1 | 高紧急召回 | needs_human 召回 | 平均耗时 | 每千条估算成本 | 自动化覆盖率 | 风险漏放率 |
|---|---|---|---|---|---|---|---|---|
| baseline（关键词/正则规则） | 95.0% | 0.9467 | 100.0% | 100.0% | 0s | $0 | 61.0% | 0.0%（0/61） |
| v1_basic（zero-shot） | 85.0% | 0.8433 | 96.3% | 97.3% | 1.04s | $0.21 | 45.0% | 2.2%（1/45） |
| v2_structured（结构化 + few-shot） | 89.0% | 0.8901 | 85.2% | 91.9% | 0.91s | $0.66 | 64.0% | 4.7%（3/64） |

**怎么读这张表**

- **v2 的分类与转人工精确率更高，但不是全面胜出**：intent 准确率 85.0% → 89.0%，macro-F1 0.8433 → 0.8901，紧急度准确率 75.0% → 87.0%，needs_human 精确率 65.5% → 94.4%，转人工误报从 19 个降到 2 个。代价是每千条成本从 $0.21 涨到 $0.66，高紧急召回从 96.3% 降到 85.2%，情绪准确率从 83.0% 降到 81.0%。
- **规则基线在本合成集上更强**（intent 95.0%）：这是合成数据与规则标签的“同源优势”——gold 本身就是由模板和关键词规则生成的。它提示的是**合成集的评测边界**，不代表真实工单上规则一定更强；真实场景需要人工标注集验证。
- **风险优先于自动化**：v2 自动化覆盖 64% 的工单中有 3 条其实应转人工（风险漏放率 4.7%）。上线时应采用「规则硬兜底（高风险一律人工）+ AI 摘要/草稿 + 人工确认」，而不是直接自动回复。

更多内容见 [评测报告](reports/evaluation_report.md) 与 [错误案例](outputs/error_cases_v2.md)。

<img src="docs/screenshots/eval_dashboard.png" alt="评测看板" width="720">

## 方案设计

### 1. 数据与标注规则

- 500 条合成电商售后工单，唯一文本 500 条：`dev` 400 条 + `test` 100 条（按 intent 分层，8 类各 12–13 条）。
- 四个标签：**intent**（8 类：物流配送、商品质量、退换退款、价格优惠、发票报销、支付账号、售前咨询、其他）、**sentiment**（4 类）、**urgency**（3 类）、**needs_human**（是/否）。
- `needs_human` 规则：高紧急 / 投诉监管 / 人身安全 / 资金安全 / 明确要求人工 / ≥500 元大额退款纠纷 / 多次反馈未解决，满足任一即转人工（R1–R7）。
- 数据生成包括同义改写、口语化、错别字、多诉求混杂与情绪升级，seed=42 可复现。

### 2. Prompt 版本

| 版本 | 说明 |
|---|---|
| `baseline` | 不用大模型的关键词/正则基线，用于对照 |
| `v1_basic` | 简单 zero-shot，只给标签列表与 JSON 要求 |
| `v2_structured` | 8 类标签定义 + 判定优先级 + 5 个 few-shot + 高风险转人工规则 + 输出长度与 JSON 约束 |

模型输出字段：`intent`, `sentiment`, `urgency`, `needs_human`, `summary`, `suggested_reply`, `reason`。客户端带超时、429/5xx 重试、JSON 解析与字段校验；密钥只走服务端，不进入代码或日志。

### 3. 评测与运营指标

- 只在 `test` 集报告最终结果；用 dev 失败案例做 Prompt 迭代。
- 指标：intent 准确率、macro-F1、逐类 P/R/F1、混淆矩阵；情绪/紧急度准确率；高紧急召回；needs_human 精确率/召回率；JSON 失败率；平均/P95 耗时；token 与成本。
- **自动化覆盖率** = 预测 `needs_human=否` 的占比；
  **风险漏放率** = 被预测为无需人工的工单中，gold 实际应转人工的比例。
- 成本按 DeepSeek 官方定价页（2026-12-22）高峰时段估算，不是实际账单。

### 4. Web App

Streamlit 三 Tab 应用，原生组件 + 少量自定义 CSS。无 API key 时进入演示模式；有 key 时单条分析实时调用 DeepSeek。批量页使用已保存的评测结果缓存，避免公网演示重复消耗 token。

## 本地运行

```bash
python -m pip install -r requirements.txt -r requirements-dev.txt
# 配置 key：复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY=sk-xxxx
python src/generate_data.py          # 生成 500 条合成工单
python src/run_eval.py               # 在 100 条 test 上跑 baseline / v1 / v2
python src/make_demo_cache.py        # 生成演示缓存
streamlit run app.py                 # 打开 http://localhost:8501
python -m pytest tests -q            # 27 个单元测试 / AppTest
```

## 项目结构

```
feedbackpilot/
├── app.py                  # Streamlit 入口（单条分析 / 批量工单 / 评测看板）
├── src/                    # 数据生成、Prompt、API 客户端、评测、演示缓存、截图
├── data/                   # tickets.csv + data_dictionary.md
├── outputs/                # eval_*.csv、eval_summary.json、错误案例、演示缓存
├── reports/                # evaluation_report.md、ops_playbook.md
├── docs/screenshots/       # 单条分析、批量、评测看板截图
└── tests/                  # 27 个测试（不依赖 API）
```

## 边界与局限

- 500 条工单是合成数据；gold 是模板 + 规则标签，不是真人标注，也不代表真实公司的业务效果。
- dev / test 同分布，结果偏乐观；规则基线在 needs_human 上因标签同源而占优。
- 成本是按官方定价的估算，不是实际账单。
- 本项目的所有数字只用于版本对比和方法演示；真实落地需要在人工标注的真实工单上复测。
