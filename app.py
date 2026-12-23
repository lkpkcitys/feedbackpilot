"""FeedbackPilot —— 电商售后 AI 工单助手（Streamlit 前端）。

三个 Tab：
1. 单条分析：输入工单 → 结构化结果卡片（intent / sentiment / urgency / 是否转人工 + 摘要 / 建议回复 / 理由）
   - 有 API key：实时调用 DeepSeek v2_structured
   - 无 API key：演示模式，仅对 3 条示例工单展示 outputs/demo_cache.json 里的真实缓存结果，
     其他输入明确提示「实时分析需要配置 DeepSeek API key」，绝不假装是实时模型结果
2. 批量工单：展示 test 集 100 条合成工单的 v2 预生成结果，支持筛选、图表、下载 CSV；
   有 key 时可额外点按钮实时分析前 10 条（会消耗 token）
3. 评测看板：读取 outputs/eval_summary.json，对比 baseline / v1 / v2 指标、混淆矩阵、失败案例与评测方法

安全：所有访问 key 的代码都在服务端（本脚本 + src/ai_client.py），页面任何位置都不显示 key。
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import ai_client, budget, config as cfg

# altair 随 streamlit 安装；若缺失则退化为 st.bar_chart / 表格，保证页面不崩
try:
    import altair as alt
except Exception:  # pragma: no cover
    alt = None

st.set_page_config(
    page_title="FeedbackPilot · 电商售后 AI 工单助手",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# 样式（少量自定义 CSS，干净的产品风格）
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root { --fp-blue:#2563eb; --fp-deep:#0f172a; --fp-muted:#64748b; --fp-border:#e2e8f0; }
.block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1320px; }
.fp-hero {
  background: linear-gradient(120deg, #0f172a 0%, #1d4ed8 100%);
  color: #fff; border-radius: 16px; padding: 22px 26px; margin-bottom: 14px;
}
.fp-hero h1 { font-size: 1.85rem; margin: 0 0 6px 0; font-weight: 700; letter-spacing: .3px; }
.fp-hero p { margin: 0; color: #dbeafe; font-size: .98rem; }
.fp-status { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; }
.fp-status span {
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  color: #fff; border-radius: 999px; padding: 3px 11px; font-size: .82rem;
}
.fp-card {
  background: #fff; border: 1px solid var(--fp-border); border-radius: 12px;
  padding: 14px 16px; height: 100%; box-shadow: 0 1px 2px rgba(15,23,42,.04);
}
.fp-card-title { color: var(--fp-muted); font-size: .82rem; margin-bottom: 8px; letter-spacing: .3px; }
.fp-pill { display: inline-block; border-radius: 999px; padding: 4px 14px; font-weight: 700; font-size: 1.02rem; }
.fp-blue { background:#dbeafe; color:#1d4ed8; }
.fp-green { background:#dcfce7; color:#15803d; }
.fp-gray { background:#e2e8f0; color:#475569; }
.fp-orange { background:#ffedd5; color:#c2410c; }
.fp-red { background:#fee2e2; color:#b91c1c; }
.fp-box { background:#fff; border:1px solid var(--fp-border); border-radius:12px; padding:14px 16px; margin-bottom:10px; }
.fp-quote { background:#f1f5f9; border-left:3px solid var(--fp-blue); border-radius:8px; padding:10px 14px; color:#0f172a; }
.fp-note { color: var(--fp-muted); font-size: .84rem; }
.fp-disclaimer { background:#fffbeb; border:1px solid #fde68a; color:#92400e; border-radius:10px; padding:10px 14px; font-size:.86rem; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--fp-border); border-radius:12px; padding:12px 14px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
# ---------------------------------------------------------------------------
# 数据加载（带缓存，避免重复读取文件）
# ---------------------------------------------------------------------------
@st.cache_data(ttl=120, show_spinner=False)
def load_tickets() -> pd.DataFrame:
    if not cfg.TICKETS_CSV.exists():
        return pd.DataFrame()
    return pd.read_csv(cfg.TICKETS_CSV)


@st.cache_data(ttl=120, show_spinner=False)
def load_eval_v2() -> pd.DataFrame:
    path = cfg.VERSION_FILES["v2_structured"]
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=120, show_spinner=False)
def load_eval_summary() -> dict | None:
    if not cfg.EVAL_SUMMARY_JSON.exists():
        return None
    try:
        return json.loads(cfg.EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def load_demo_cache() -> dict | None:
    if not cfg.DEMO_CACHE_JSON.exists():
        return None
    try:
        return json.loads(cfg.DEMO_CACHE_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=120, show_spinner=False)
def load_error_cases_md() -> str:
    if not cfg.ERROR_CASES_MD.exists():
        return ""
    return cfg.ERROR_CASES_MD.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
SENTIMENT_TONE = {"满意": "green", "中性": "gray", "不满": "orange", "愤怒": "red"}
URGENCY_TONE = {"低": "green", "中": "orange", "高": "red"}
EXAMPLE_LABELS = ["示例 1：物流好评", "示例 2：混合诉求", "示例 3：要求转人工"]
ALLOWED_PILL_VALUES = set(cfg.INTENTS) | set(cfg.SENTIMENTS) | set(cfg.URGENCIES) | {"是", "否"}


def badge_card(title: str, value: str, tone: str) -> str:
    """返回一张彩色标签结果卡片（只接受枚举值，避免不可信 HTML）。"""
    safe_value = value if value in ALLOWED_PILL_VALUES else "—"
    return (
        f'<div class="fp-card"><div class="fp-card-title">{title}</div>'
        f'<div class="fp-pill fp-{tone}">{safe_value}</div></div>'
    )


def tone_for_needs_human(value: str) -> str:
    return "red" if value == "是" else "green"


def get_demo_examples() -> list[dict]:
    """取 3 条示例工单：优先用 demo_cache（含真实缓存结果），否则退回 tickets.csv 原文。"""
    cache = load_demo_cache()
    if cache and cache.get("examples"):
        return cache["examples"]
    tickets = load_tickets()
    examples = []
    for tid in cfg.DEMO_TICKET_IDS:
        rows = tickets[tickets["ticket_id"] == tid] if not tickets.empty else pd.DataFrame()
        if not rows.empty:
            row = rows.iloc[0]
            examples.append({"ticket_id": tid, "text": row["text"], "gold": {
                "intent": row["gold_intent"], "sentiment": row["gold_sentiment"],
                "urgency": row["gold_urgency"], "needs_human": row["gold_needs_human"],
            }})
    return examples


def _set_example(text: str) -> None:
    st.session_state["ticket_input"] = text
    st.session_state.pop("last_result", None)  # 换示例后不展示上一条的旧结果，避免误解


# 顶部状态（只显示是否可用和模型名，不显示 key）
_api_key, _key_source = ai_client.get_api_key()
_model_name = ai_client.get_model_name()
_live_mode = bool(_api_key)
_mode_text = f"实时模式：已配置 API key（来源：{_key_source}）" if _live_mode else "演示模式：预生成结果（未配置 API key）"

st.markdown(
    f"""
    <div class="fp-hero">
      <h1>🛠️ FeedbackPilot · 电商售后 AI 工单助手</h1>
      <p>把一条用户售后反馈变成结构化结论（意图 / 情绪 / 紧急度 / 是否转人工 / 摘要 / 建议回复），并用评测看板持续迭代运营策略。</p>
      <div class="fp-status">
        <span>模型：{_model_name}</span>
        <span>Prompt：v2_structured</span>
        <span>{_mode_text}</span>
        <span>数据：合成工单（非真实用户数据）</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _budget_text(status: dict) -> str:
    return (
        f"每日实时调用预算（估算）：已用 ¥{status['spent_cny']:.3f} / ¥{status['budget_cny']:.2f}"
        f"　｜　剩余 ¥{status['remaining_cny']:.3f}　｜　北京时间 00:00 重置"
    )


def _refresh_budget(slot) -> None:
    """刷新顶部预算状态；没有实时模式或账本异常时不打断页面。"""
    if not _live_mode:
        return
    if not budget.is_enabled():
        slot.caption("每日实时调用预算限制：已关闭")
        return
    try:
        slot.caption(_budget_text(budget.get_status()))
    except budget.BudgetLedgerError as exc:
        slot.warning(str(exc))


budget_slot = st.empty()
_refresh_budget(budget_slot)

tab_single, tab_batch, tab_eval = st.tabs(["🔍 单条分析", "📦 批量工单", "📊 评测看板"])
def render_result(result: dict, meta: dict, gold: dict | None = None) -> None:
    """渲染一条分析结果：4 个彩色标签卡 + 摘要/理由 + 建议回复 + 元信息。"""
    cols = st.columns(4)
    cols[0].markdown(badge_card("意图 intent", result.get("intent", ""), "blue"), unsafe_allow_html=True)
    cols[1].markdown(
        badge_card("情绪 sentiment", result.get("sentiment", ""), SENTIMENT_TONE.get(result.get("sentiment", ""), "gray")),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        badge_card("紧急度 urgency", result.get("urgency", ""), URGENCY_TONE.get(result.get("urgency", ""), "gray")),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        badge_card("是否转人工 needs_human", result.get("needs_human", ""), tone_for_needs_human(result.get("needs_human", ""))),
        unsafe_allow_html=True,
    )
    st.write("")
    left, right = st.columns([1, 2])
    with left:
        st.markdown('<div class="fp-card-title">摘要 summary</div>', unsafe_allow_html=True)
        st.write(result.get("summary", "—"))
        st.markdown('<div class="fp-card-title" style="margin-top:14px">判断理由 reason</div>', unsafe_allow_html=True)
        st.write(result.get("reason", "—"))
    with right:
        st.markdown('<div class="fp-card-title">建议回复 suggested_reply（需人工确认后再发送）</div>', unsafe_allow_html=True)
        reply_html = html.escape(str(result.get("suggested_reply", "—")))
        st.markdown(f'<div class="fp-quote">{reply_html}</div>', unsafe_allow_html=True)

    meta_bits = [
        f"模型：{meta.get('model', '—')}",
        f"Prompt：{meta.get('prompt_version', '—')}",
        f"来源：{meta.get('source', '—')}",
    ]
    if meta.get("latency_s") is not None:
        meta_bits.append(f"耗时：{meta['latency_s']}s")
    if meta.get("prompt_tokens") is not None or meta.get("completion_tokens") is not None:
        meta_bits.append(f"tokens：{meta.get('prompt_tokens', '—')} 输入 + {meta.get('completion_tokens', '—')} 输出")
    st.caption(" ｜ ".join(meta_bits))

    if gold:
        with st.expander("查看合成标签（gold，仅用于演示对比）"):
            st.write(
                f"intent = {gold.get('intent')}；sentiment = {gold.get('sentiment')}；"
                f"urgency = {gold.get('urgency')}；needs_human = {gold.get('needs_human')}"
            )
            st.caption("gold 由合成数据的模板 + 规则生成，不是真人标注。")
# ---------------------------------------------------------------------------
# Tab 1：单条分析
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("单条工单分析")
    st.caption("输入一条用户售后反馈，点击「开始分析」查看结构化结论；也可以一键填入示例工单。")

    examples = get_demo_examples()
    if examples:
        st.markdown("**一键填入示例工单：**")
        btn_cols = st.columns(len(examples))
        for i, ex in enumerate(examples):
            label = EXAMPLE_LABELS[i] if i < len(EXAMPLE_LABELS) else f"示例 {i + 1}"
            btn_cols[i].button(
                label, width='stretch', key=f"example_btn_{i}",
                on_click=_set_example, args=(ex["text"],),
            )

    if not _live_mode:
        st.markdown(
            '<div class="fp-disclaimer">当前为 <b>演示模式（预生成结果）</b>：未配置 DeepSeek API key。'
            '下方 3 条示例工单展示的是真实模型调用结果的缓存（outputs/demo_cache.json）；'
            '任意其他新输入需要配置 key 才能实时分析。</div>',
            unsafe_allow_html=True,
        )

    text = st.text_area(
        "工单原文（真实工单可能更口语化、有错别字或多诉求）",
        key="ticket_input",
        height=130,
        max_chars=cfg.MAX_INPUT_CHARS,
        placeholder="例如：买的保温杯用了两天就漏水了，申请退款一直没人处理，麻烦尽快处理！",
    )
    analyse_clicked = st.button("开始分析", type="primary")

    if analyse_clicked:
        clean = (text or "").strip()
        if not clean:
            st.warning("请先输入一条工单，或点击上方的示例按钮。")
        elif len(clean) > cfg.MAX_INPUT_CHARS:
            st.warning(f"单条工单最多输入 {cfg.MAX_INPUT_CHARS} 字。")
        elif _live_mode:
            with st.spinner("正在调用 DeepSeek 模型（v2_structured）…"):
                res = budget.call_llm_budgeted("v2_structured", clean)
            if res.get("budget_blocked"):
                st.session_state.pop("last_result", None)
                st.warning(res["error"])
            elif res["parsed"] is None:
                st.session_state.pop("last_result", None)
                st.error(f"实时分析失败（{res['error_type']}）：{res['error']}")
            else:
                st.session_state["last_result"] = {
                    "text": clean,
                    "result": res["parsed"],
                    "meta": {
                        "model": res["model"],
                        "prompt_version": "v2_structured",
                        "source": "实时调用 DeepSeek",
                        "latency_s": res["latency_s"],
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                    },
                    "gold": None,
                }
        else:
            cache = load_demo_cache() or {}
            entry = cache.get("by_text", {}).get(clean)
            if entry:
                st.session_state["last_result"] = {
                    "text": clean,
                    "result": entry["result"],
                    "meta": {
                        "model": entry.get("model", _model_name),
                        "prompt_version": entry.get("prompt_version", "v2_structured"),
                        "source": f"演示模式（预生成缓存：{entry.get('source', '真实 API 结果')}）",
                        "latency_s": entry.get("latency_s"),
                        "prompt_tokens": entry.get("prompt_tokens"),
                        "completion_tokens": entry.get("completion_tokens"),
                    },
                    "gold": entry.get("gold"),
                }
            else:
                st.session_state.pop("last_result", None)
                st.warning(
                    "实时分析需要配置 DeepSeek API key：请把 DEEPSEEK_API_KEY 填到项目根目录 .env（本地运行）"
                    "或 Streamlit Cloud 的 App Secrets（公网部署），然后刷新页面。\n\n"
                    "当前演示模式只提供上方 3 条示例工单的预生成结果，不会把其他输入伪装成模型分析。"
                )
        _refresh_budget(budget_slot)

    last_result = st.session_state.get("last_result")
    if last_result:
        st.markdown("---")
        st.markdown("#### 分析结果")
        render_result(last_result["result"], last_result["meta"], last_result.get("gold"))

    st.markdown(
        '<div class="fp-disclaimer">AI 结果仅供参考，高风险 / 高紧急会自动建议转人工，不能替代人工判断；'
        '本项目使用合成数据演示，不代表真实业务效果。</div>',
        unsafe_allow_html=True,
    )
# ---------------------------------------------------------------------------
# Tab 2：批量工单
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("批量工单分析（合成 test 集 100 条）")
    v2_df = load_eval_v2()

    if v2_df.empty:
        st.info(
            "批量分析结果尚未生成。请先配置 DeepSeek API key 并运行 `python src/run_eval.py`"
            "（会生成 outputs/eval_v2.csv），然后刷新本页。下面先展示合成工单原始数据。"
        )
        tickets = load_tickets()
        if not tickets.empty:
            show_cols = ["ticket_id", "text", "channel", "split", "gold_intent", "gold_sentiment", "gold_urgency", "gold_needs_human"]
            st.dataframe(tickets[show_cols].head(100), width='stretch', hide_index=True)
    else:
        st.markdown(
            '<div class="fp-note">结果来源：outputs/eval_v2.csv —— DeepSeek v2_structured 在 100 条合成 test 工单上的'
            '真实预生成结果（缓存，避免公网演示重复消耗 token）。gold 为合成规则标签，不是真人标注。</div>',
            unsafe_allow_html=True,
        )

        # ---- 筛选器 ----
        f1, f2, f3 = st.columns([1.2, 1.2, 1])
        intent_options = [i for i in cfg.INTENTS if i in set(v2_df["pred_intent"].dropna())]
        sentiment_options = [s for s in cfg.SENTIMENTS if s in set(v2_df["pred_sentiment"].dropna())]
        sel_intents = f1.multiselect("意图（预测）", intent_options, default=[], key="flt_intent")
        sel_sentiments = f2.multiselect("情绪（预测）", sentiment_options, default=[], key="flt_sentiment")
        human_choice = f3.radio("是否转人工", ["全部", "是", "否"], horizontal=True, key="flt_human")

        filtered = v2_df.copy()
        if sel_intents:
            filtered = filtered[filtered["pred_intent"].isin(sel_intents)]
        if sel_sentiments:
            filtered = filtered[filtered["pred_sentiment"].isin(sel_sentiments)]
        if human_choice != "全部":
            filtered = filtered[filtered["pred_needs_human"] == human_choice]

        st.caption(f"当前筛选：{len(filtered)} / {len(v2_df)} 条")

        if filtered.empty:
            st.warning("当前筛选条件下没有工单，请放宽筛选。")
        else:
            # ---- 图表（随筛选联动）----
            def bar_chart(data: pd.DataFrame, col: str, title: str, order: list[str]) -> None:
                group = data[col].value_counts().reindex(order).fillna(0).astype(int).reset_index()
                group.columns = ["类别", "数量"]
                if alt is None:
                    st.markdown(f"**{title}**")
                    st.bar_chart(group.set_index("类别"))
                    return
                chart = (
                    alt.Chart(group)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563eb")
                    .encode(
                        x=alt.X("类别:N", title=None, sort=order),
                        y=alt.Y("数量:Q", title=None),
                        tooltip=["类别", "数量"],
                    )
                    .properties(title=title, height=240)
                )
                st.altair_chart(chart, width='stretch')

            c1, c2, c3 = st.columns(3)
            with c1:
                bar_chart(filtered, "pred_intent", "问题分类分布（预测 intent）", cfg.INTENTS)
            with c2:
                bar_chart(filtered, "pred_sentiment", "情绪分布（预测 sentiment）", cfg.SENTIMENTS)
            with c3:
                human_group = filtered["pred_needs_human"].value_counts().reindex(["是", "否"]).fillna(0).astype(int).reset_index()
                human_group.columns = ["是否转人工", "数量"]
                if alt is None:
                    st.markdown("**转人工占比（预测 needs_human）**")
                    st.bar_chart(human_group.set_index("是否转人工"))
                else:
                    donut = (
                        alt.Chart(human_group)
                        .mark_arc(innerRadius=55, outerRadius=95)
                        .encode(
                            theta=alt.Theta("数量:Q"),
                            color=alt.Color(
                                "是否转人工:N",
                                scale=alt.Scale(domain=["是", "否"], range=["#dc2626", "#16a34a"]),
                                legend=alt.Legend(title=None),
                            ),
                            tooltip=["是否转人工", "数量"],
                        )
                        .properties(title="转人工占比（预测 needs_human）", height=240)
                    )
                    st.altair_chart(donut, width='stretch')
            # ---- 结果表格 ----
            display_cols = {
                "ticket_id": "工单ID", "text": "原文", "channel": "渠道",
                "pred_intent": "意图", "pred_sentiment": "情绪", "pred_urgency": "紧急度",
                "pred_needs_human": "转人工", "summary": "摘要", "suggested_reply": "建议回复",
            }
            table_df = filtered[list(display_cols.keys())].rename(columns=display_cols)
            st.dataframe(table_df, width='stretch', hide_index=True, height=420)

            dl_csv = filtered.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ 下载当前筛选结果 CSV（含 gold 与模型元信息）",
                data=dl_csv,
                file_name="feedbackpilot_filtered_results.csv",
                mime="text/csv",
            )

            # ---- 可选：实时分析前 10 条 ----
            st.markdown("#### 实时分析（可选）")
            if _live_mode:
                st.caption("默认使用缓存不消耗 token；下面按钮会实时调用 DeepSeek v2_structured 分析当前筛选结果的前 10 条，约消耗 10 次调用。")
                if st.button("实时分析前 10 条（消耗 token）", key="live_batch_btn"):
                    head10 = filtered.head(10)
                    live_rows = []
                    budget_blocked = False
                    budget_message = ""
                    with st.spinner("正在实时分析前 10 条，请稍候…"):
                        for r in head10.itertuples(index=False):
                            res = budget.call_llm_budgeted("v2_structured", r.text)
                            if res.get("budget_blocked"):
                                budget_blocked = True
                                budget_message = res["error"]
                                break
                            p = res["parsed"] or {}
                            live_rows.append({
                                "工单ID": r.ticket_id,
                                "意图": p.get("intent", "失败"),
                                "情绪": p.get("sentiment", "失败"),
                                "紧急度": p.get("urgency", "失败"),
                                "转人工": p.get("needs_human", "失败"),
                                "摘要": p.get("summary", res["error"] or ""),
                                "耗时s": res["latency_s"],
                                "tokens": res["total_tokens"],
                            })
                    _refresh_budget(budget_slot)
                    if budget_blocked:
                        st.warning(
                            f"本次只实时分析了 {len(live_rows)} / {len(head10)} 条，"
                            f"剩余事项未调用模型。{budget_message}"
                        )
                    else:
                        st.success("实时分析完成（结果仅本次展示，不覆盖缓存文件）。")
                    if live_rows:
                        st.dataframe(pd.DataFrame(live_rows), width='stretch', hide_index=True)
            else:
                st.caption("提示：配置 DeepSeek API key 后，这里会出现「实时分析前 10 条」按钮（默认仍使用缓存，不额外消耗 token）。")
# ---------------------------------------------------------------------------
# Tab 3：评测看板
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("评测看板（合成 test 集 100 条）")
    summary = load_eval_summary()

    if not summary or not summary.get("versions"):
        st.info("尚未生成评测结果。请在配置 API key 后运行 `python src/run_eval.py` 生成 outputs/eval_summary.json，然后刷新本页。")
    else:
        versions = summary["versions"]
        available = [v for v in cfg.EVAL_VERSIONS if v in versions]
        dataset = summary.get("dataset", {})
        pricing = summary.get("pricing", {})
        model_info = summary.get("model", {})

        st.markdown(
            '<div class="fp-disclaimer">⚠️ <b>合成数据 + 模板规则标签</b>：以下所有指标只在本合成 test 集上成立，'
            '不代表真实业务准确率、人力节省或商业效果；成本为按 DeepSeek 官方单价估算，不是真实账单。</div>',
            unsafe_allow_html=True,
        )

        with st.expander("📘 评测方法与指标口径（点击展开）", expanded=False):
            st.markdown(
                f"""
- **数据**：`data/tickets.csv`，共 {dataset.get('total', 500)} 条合成工单（seed={dataset.get('seed', 42)}），
  其中 dev 400 条用于看失败案例、调 Prompt；**test {dataset.get('n', 100)} 条只用于最终评测**（按 8 类意图分层）。
- **标签**：`gold_intent / gold_sentiment / gold_urgency` 来自合成模板；`gold_needs_human` 由明确规则函数计算
  （高紧急、投诉/监管/法律/曝光、人身安全、资金安全、明确要求人工、大额退款纠纷、多次未解决 → 是）。
  **全部是合成规则标签，不是真人标注**，因此指标衡量的是「与合成规则的一致程度」。
- **模型**：`{model_info.get('name', 'deepseek-flash')}`（base_url `{model_info.get('base_url', 'https://api.deepseek.com')}`，
  temperature={model_info.get('temperature', 0)}，thinking={model_info.get('thinking', 'disabled')}，JSON Output 模式）。
- **版本**：baseline 为关键词/正则规则；v1_basic 为简单 zero-shot；v2_structured 为标签定义 + 判定优先级 + 5 个 few-shot + 转人工规则。
- **指标**：
  - intent 准确率 / macro-F1（8 类 F1 平均，解析失败按错误计）；
  - 情绪准确率、紧急度准确率；高紧急召回率（gold=高 中被预测为高的比例）；
  - needs_human 精确率 / 召回率（正类=是，宁可多转人工）；
  - JSON 解析失败率、平均 / P95 耗时、token 与估算成本（每 1000 条）；
  - **自动化覆盖率** = 预测「不需要人工」的占比；**风险漏放率** = 被预测不需要人工的工单里 gold 实际需要人工的比例（越高越危险）。
- **成本估算口径**：DeepSeek 官方定价页（{pricing.get('source_url', '')}，抓取日期 {pricing.get('source_date', '')}），
  按高峰时段、输入缓存未命中 ${pricing.get('input_usd_per_1m_tokens', 0.3)}/百万 tokens、输出 ${pricing.get('output_usd_per_1m_tokens', 1.2)}/百万 tokens 估算；
  汇率按 {pricing.get('usd_to_cny_rate', 7.2)} 折算人民币仅作参考。**不是真实账单**。
- **声明**：合成数据与模板规则标签使结果偏乐观；dev/test 同分布；仅用于方法演示与版本对比。
                """
            )

        # ---- 对比表 ----
        st.markdown("#### 版本对比（同一套 test 集）")
        comp = pd.DataFrame(summary.get("comparison_table", []))
        if not comp.empty:
            table = pd.DataFrame({
                "版本": comp["display"],
                "intent 准确率": comp["intent_accuracy"].map(lambda x: f"{x * 100:.1f}%"),
                "macro-F1": comp["intent_macro_f1"].map(lambda x: f"{x:.3f}"),
                "情绪准确率": comp["sentiment_accuracy"].map(lambda x: f"{x * 100:.1f}%"),
                "紧急度准确率": comp["urgency_accuracy"].map(lambda x: f"{x * 100:.1f}%"),
                "高紧急召回": comp["high_urgency_recall"].map(lambda x: f"{x * 100:.1f}%"),
                "转人工精确率": comp["needs_human_precision"].map(lambda x: f"{x * 100:.1f}%"),
                "转人工召回": comp["needs_human_recall"].map(lambda x: f"{x * 100:.1f}%"),
                "JSON 失败率": comp["json_parse_failure_rate"].map(lambda x: f"{x * 100:.1f}%"),
                "平均耗时": comp["avg_latency_s"].map(lambda x: f"{x:.2f}s"),
                "每千条估算成本": comp["cost_per_1000_tickets_usd"].map(lambda x: f"${x:.2f}"),
                "自动化覆盖": comp["automation_coverage"].map(lambda x: f"{x * 100:.1f}%"),
                "风险漏放率": comp["risk_leak_rate"].map(lambda x: f"{x * 100:.1f}%"),
            })
            st.dataframe(table, width='stretch', hide_index=True)

        # ---- 单版本指标卡 ----
        default_index = available.index("v2_structured") if "v2_structured" in available else len(available) - 1
        selected_version = st.selectbox(
            "查看某个版本的详情", available, index=default_index,
            format_func=lambda v: versions[v]["display"], key="eval_version_select",
        )
        m = versions[selected_version]["metrics"]

        st.markdown(f"#### 指标卡：{versions[selected_version]['display']}")
        row1 = st.columns(4)
        row1[0].metric("intent 准确率", f"{m['intent_accuracy'] * 100:.1f}%")
        row1[1].metric("intent macro-F1", f"{m['intent_macro_f1']:.3f}")
        row1[2].metric("高紧急召回率", f"{m['high_urgency_recall'] * 100:.1f}%")
        row1[3].metric("转人工召回率", f"{m['needs_human_recall'] * 100:.1f}%")
        row2 = st.columns(4)
        row2[0].metric("自动化覆盖率", f"{m['automation_coverage'] * 100:.1f}%")
        row2[1].metric("风险漏放率", f"{m['risk_leak_rate'] * 100:.1f}%")
        row2[2].metric("平均耗时（每条）", f"{m['avg_latency_s']:.2f}s")
        row2[3].metric("每 1000 条估算成本", f"${m['cost_per_1000_tickets_usd']:.2f}（≈¥{m['cost_per_1000_tickets_cny']:.1f}）")
        st.caption(
            f"其他指标：情绪准确率 {m['sentiment_accuracy'] * 100:.1f}%；紧急度准确率 {m['urgency_accuracy'] * 100:.1f}%；"
            f"JSON 解析失败率 {m['json_parse_failure_rate'] * 100:.1f}%；P95 耗时 {m['p95_latency_s']:.2f}s；"
            f"平均 tokens {m['avg_total_tokens']:.0f}/条；转人工精确率 {m['needs_human_precision'] * 100:.1f}%；"
            f"风险漏放 {m['risk_leak_count']} / 自动处理 {m['auto_handled_count']} 条（gold 需人工共 {m['gold_needs_human_count']} 条）。"
        )
        if "baseline" in versions and selected_version != "baseline":
            bm = versions["baseline"]["metrics"]
            st.caption(
                f"baseline 对照：intent 准确率 {bm['intent_accuracy'] * 100:.1f}% ｜ macro-F1 {bm['intent_macro_f1']:.3f} ｜ "
                f"高紧急召回 {bm['high_urgency_recall'] * 100:.1f}% ｜ 转人工召回 {bm['needs_human_recall'] * 100:.1f}% ｜ "
                f"自动化覆盖 {bm['automation_coverage'] * 100:.1f}% ｜ 风险漏放率 {bm['risk_leak_rate'] * 100:.1f}%。"
            )
        # ---- 混淆矩阵 + 逐类 F1 ----
        chart_left, chart_right = st.columns([1.5, 1])
        cm = m["intent_confusion_matrix"]
        labels = cm["labels"]
        matrix = cm["matrix"]

        with chart_left:
            st.markdown("#### 混淆矩阵（真实 intent × 预测 intent）")
            records = [
                {"真实": labels[i], "预测": labels[j], "数量": int(matrix[i][j])}
                for i in range(len(labels))
                for j in range(len(labels))
            ]
            cm_df = pd.DataFrame(records)
            if alt is None:
                pivot = cm_df.pivot(index="真实", columns="预测", values="数量").reindex(index=labels, columns=labels).fillna(0).astype(int)
                st.dataframe(pivot, width='stretch')
            else:
                max_count = max(1, cm_df["数量"].max())
                base = alt.Chart(cm_df).encode(
                    x=alt.X("预测:N", sort=labels, title="预测 intent"),
                    y=alt.Y("真实:N", sort=labels, title="真实 intent"),
                )
                rects = base.mark_rect().encode(
                    color=alt.Color("数量:Q", scale=alt.Scale(scheme="blues"), legend=alt.Legend(title="工单数")),
                    tooltip=["真实", "预测", "数量"],
                )
                text = base.mark_text(baseline="middle", fontSize=12).encode(
                    text=alt.Text("数量:Q"),
                    color=alt.condition(alt.datum["数量"] > max_count * 0.55, alt.value("white"), alt.value("#1e293b")),
                )
                st.altair_chart((rects + text).properties(height=430), width='stretch')

        with chart_right:
            st.markdown("#### 逐类 F1（intent）")
            pc = m["intent_per_class"]
            f1_df = pd.DataFrame(
                [{"意图": k, "F1": v["f1"], "精确率": v["precision"], "召回率": v["recall"], "样本数": v["support"]} for k, v in pc.items()]
            )
            if alt is None:
                st.dataframe(f1_df, width='stretch', hide_index=True)
            else:
                f1_chart = (
                    alt.Chart(f1_df)
                    .mark_bar(color="#2563eb", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        y=alt.Y("意图:N", sort=cfg.INTENTS, title=None),
                        x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
                        tooltip=["意图", alt.Tooltip("F1:Q", format=".3f"), alt.Tooltip("精确率:Q", format=".3f"),
                                 alt.Tooltip("召回率:Q", format=".3f"), "样本数"],
                    )
                    .properties(height=430)
                )
                st.altair_chart(f1_chart, width='stretch')

        # ---- 失败案例 ----
        st.markdown("#### 失败案例")
        error_md = load_error_cases_md()
        if error_md.strip():
            with st.expander("🧪 查看 v2 失败案例（10–15 条，来自 outputs/error_cases_v2.md）", expanded=False):
                st.markdown(error_md)
        else:
            st.caption("尚无失败案例文件 outputs/error_cases_v2.md（需要先跑完整评测）。")

        st.caption(
            f"评测生成时间：{summary.get('generated_at', '—')} ｜ 逐条结果见 outputs/eval_baseline.csv / eval_v1.csv / eval_v2.csv ｜ "
            f"汇总见 outputs/eval_summary.json。"
        )

st.markdown("---")
st.caption(
    "FeedbackPilot 是个人作品集项目：使用合成售后工单演示「输入 → 结构化输出 → 评测 → 运营动作」闭环，"
    "不是真实公司项目，也不代表任何真实客户数据或商业成果。"
)





