"""在 test 集（100 条合成工单）上评测 baseline / v1_basic / v2_structured。

产出：
- outputs/eval_baseline.csv、outputs/eval_v1.csv、outputs/eval_v2.csv（逐条 gold / 预测 / 耗时 / token / 错误信息）
- outputs/eval_summary.json（全量指标 + 成本估算 + 自动化策略模拟）
- outputs/eval_results.csv（各版本关键指标对比草表）
- outputs/error_cases_v2.md（v2 错误最多的 10–15 条案例）

用法：
    python src/run_eval.py                          # 跑 baseline + v1 + v2（v1/v2 需要 API key）
    python src/run_eval.py --versions baseline      # 只跑不需要 key 的基线（调试用，不写入最终结论前请跑全量）
    python src/run_eval.py --versions v2_structured # 只重跑 v2，summary 会合并已有的其他版本结果

说明：
- 只用 test 集做最终报告；调 Prompt / 调 baseline 关键词只看 dev。
- 没有 API key 时，请求大模型版本会直接报错退出，不会伪造结果。
- 成本是按 config 中单价估算的「假设成本」，不是真实账单。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import ai_client, baseline, config as cfg, prompts

EVAL_COLUMNS = [
    "ticket_id", "text", "channel",
    "gold_intent", "gold_sentiment", "gold_urgency", "gold_needs_human",
    "pred_intent", "pred_sentiment", "pred_urgency", "pred_needs_human",
    "summary", "suggested_reply", "reason",
    "correct_intent", "correct_sentiment", "correct_urgency", "correct_needs_human",
    "latency_s", "prompt_tokens", "completion_tokens", "total_tokens", "attempts",
    "json_parse_failed", "schema_invalid", "api_error", "error_type", "error", "quality_warnings",
]


def _make_row(
    ticket,
    pred: dict | None,
    latency_s: float,
    prompt_tokens,
    completion_tokens,
    total_tokens,
    attempts: int,
    error_type: str | None,
    error: str | None,
    warnings: list[str],
) -> dict:
    """拼一行评测记录（解析失败时 pred 为空，所有预测列为空字符串、正确性记 0）。"""
    p = pred or {}
    pred_intent = p.get("intent", "")
    pred_sentiment = p.get("sentiment", "")
    pred_urgency = p.get("urgency", "")
    pred_needs_human = p.get("needs_human", "")
    return {
        "ticket_id": ticket.ticket_id,
        "text": ticket.text,
        "channel": ticket.channel,
        "gold_intent": ticket.gold_intent,
        "gold_sentiment": ticket.gold_sentiment,
        "gold_urgency": ticket.gold_urgency,
        "gold_needs_human": ticket.gold_needs_human,
        "pred_intent": pred_intent,
        "pred_sentiment": pred_sentiment,
        "pred_urgency": pred_urgency,
        "pred_needs_human": pred_needs_human,
        "summary": p.get("summary", ""),
        "suggested_reply": p.get("suggested_reply", ""),
        "reason": p.get("reason", ""),
        "correct_intent": int(pred_intent == ticket.gold_intent),
        "correct_sentiment": int(pred_sentiment == ticket.gold_sentiment),
        "correct_urgency": int(pred_urgency == ticket.gold_urgency),
        "correct_needs_human": int(pred_needs_human == ticket.gold_needs_human),
        "latency_s": round(float(latency_s), 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "attempts": attempts,
        "json_parse_failed": int(error_type == "json"),
        "schema_invalid": int(error_type == "schema"),
        "api_error": int(error_type == "api"),
        "error_type": error_type or "",
        "error": error or "",
        "quality_warnings": "；".join(warnings) if warnings else "",
    }


def run_baseline(test_df: pd.DataFrame) -> pd.DataFrame:
    """在 test 集上跑规则基线（不调用 API）。"""
    rows = []
    for r in test_df.itertuples(index=False):
        started = time.perf_counter()
        pred = baseline.predict_ticket(r.text)
        latency = time.perf_counter() - started
        rows.append(
            _make_row(r, pred, latency, None, None, None, 1, None, None, [])
        )
    return pd.DataFrame(rows, columns=EVAL_COLUMNS)


def run_llm_version(version: str, test_df: pd.DataFrame) -> pd.DataFrame:
    """在 test 集上跑某个 Prompt 版本（调用 DeepSeek）。"""
    key, _source = ai_client.get_api_key()
    if not key:
        raise ai_client.MissingAPIKeyError(
            f"未配置 {cfg.ENV_KEY_NAME}：请把 key 填到 {cfg.DOTENV_PATH}（或环境变量 / st.secrets）后再跑 {version}。"
        )
    model = ai_client.get_model_name()
    client = ai_client._make_client(key)  # 复用同一个 client，减少连接开销
    rows = []
    total = len(test_df)
    for i, r in enumerate(test_df.itertuples(index=False), start=1):
        result = ai_client.call_llm(version, r.text, client=client, model=model)
        if i == 1 and result["error_type"] == "api":
            # 第一条就 API 失败（key 错、模型名错、网络不通等），直接终止，避免白跑 100 条
            raise RuntimeError(f"[{version}] 首条调用即 API 失败，已终止评测：{result['error']}")
        rows.append(
            _make_row(
                r,
                result["parsed"],
                result["latency_s"],
                result["prompt_tokens"],
                result["completion_tokens"],
                result["total_tokens"],
                result["attempts"],
                result["error_type"],
                result["error"],
                result["warnings"],
            )
        )
        if i % 10 == 0 or i == total or result["parsed"] is None:
            ok = result["parsed"] is not None
            print(
                f"  [{version}] {i}/{total} {r.ticket_id} {'OK' if ok else 'FAIL'} "
                f"latency={result['latency_s']}s tokens={result['prompt_tokens']}+{result['completion_tokens']}"
                + ("" if ok else f" error={result['error']}")
            )
    return pd.DataFrame(rows, columns=EVAL_COLUMNS)
# ---------------------------------------------------------------------------
# 指标计算（所有报告里的数字都来自这里，保证可追溯）
# ---------------------------------------------------------------------------
def _r(value: float, nd: int = 4) -> float:
    return round(float(value), nd)


def _compute_quality_metrics(df: pd.DataFrame) -> dict:
    """分类质量指标：intent / sentiment / urgency / needs_human / 高紧急召回。"""
    n = len(df)
    gold_i = df["gold_intent"].astype(str).str.strip()
    pred_i = df["pred_intent"].fillna("").astype(str).str.strip()
    gold_s = df["gold_sentiment"].astype(str).str.strip()
    pred_s = df["pred_sentiment"].fillna("").astype(str).str.strip()
    gold_u = df["gold_urgency"].astype(str).str.strip()
    pred_u = df["pred_urgency"].fillna("").astype(str).str.strip()
    gold_h = df["gold_needs_human"].astype(str).str.strip()
    pred_h = df["pred_needs_human"].fillna("").astype(str).str.strip()

    # ---- intent：准确率、macro-F1、逐类 P/R/F1 ----
    per_class: dict[str, dict] = {}
    for label in cfg.INTENTS:
        tp = int(((pred_i == label) & (gold_i == label)).sum())
        fp = int(((pred_i == label) & (gold_i != label)).sum())
        fn = int(((pred_i != label) & (gold_i == label)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
        }
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(cfg.INTENTS)
    invalid_pred = int((~pred_i.isin(cfg.INTENTS)).sum())

    # 混淆矩阵（预测无效时额外加一列「无效/解析失败」，避免悄悄丢样本）
    pred_i_for_matrix = pred_i.where(pred_i.isin(cfg.INTENTS), "无效/解析失败")
    labels = cfg.INTENTS + (["无效/解析失败"] if invalid_pred > 0 else [])
    matrix = []
    for g in cfg.INTENTS:
        matrix.append([int(((gold_i == g) & (pred_i_for_matrix == p)).sum()) for p in labels])

    # ---- sentiment / urgency 准确率 ----
    sentiment_accuracy = (pred_s == gold_s).mean() if n else 0.0
    urgency_accuracy = (pred_u == gold_u).mean() if n else 0.0
    urgency_per_class: dict[str, dict] = {}
    for label in cfg.URGENCIES:
        tp = int(((pred_u == label) & (gold_u == label)).sum())
        fp = int(((pred_u == label) & (gold_u != label)).sum())
        fn = int(((pred_u != label) & (gold_u == label)).sum())
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        urgency_per_class[label] = {"precision": _r(precision), "recall": _r(recall), "support": tp + fn}

    # ---- needs_human：precision / recall / F1（正类 = 是） ----
    nh_tp = int(((pred_h == "是") & (gold_h == "是")).sum())
    nh_fp = int(((pred_h == "是") & (gold_h == "否")).sum())
    nh_fn = int(((pred_h == "否") & (gold_h == "是")).sum())
    nh_tn = int(((pred_h == "否") & (gold_h == "否")).sum())
    nh_precision = nh_tp / (nh_tp + nh_fp) if (nh_tp + nh_fp) else 0.0
    nh_recall = nh_tp / (nh_tp + nh_fn) if (nh_tp + nh_fn) else 0.0
    nh_f1 = 2 * nh_precision * nh_recall / (nh_precision + nh_recall) if (nh_precision + nh_recall) else 0.0

    # ---- 高紧急工单召回率：gold=高 中被预测为高 的比例 ----
    high_mask = gold_u == "高"
    high_count = int(high_mask.sum())
    high_recall = (pred_u[high_mask] == "高").mean() if high_count else 0.0

    return {
        "n": n,
        "intent_accuracy": _r((pred_i == gold_i).mean() if n else 0.0),
        "intent_macro_f1": _r(macro_f1),
        "intent_per_class": per_class,
        "intent_confusion_matrix": {"labels": labels, "matrix": matrix},
        "sentiment_accuracy": _r(sentiment_accuracy),
        "urgency_accuracy": _r(urgency_accuracy),
        "urgency_per_class": urgency_per_class,
        "needs_human_precision": _r(nh_precision),
        "needs_human_recall": _r(nh_recall),
        "needs_human_f1": _r(nh_f1),
        "needs_human_confusion": {"tp": nh_tp, "fp": nh_fp, "fn": nh_fn, "tn": nh_tn},
        "high_urgency_recall": _r(high_recall),
        "high_urgency_count": high_count,
        "invalid_prediction_count": invalid_pred,
    }
def _compute_ops_metrics(df: pd.DataFrame) -> dict:
    """工程与运营指标：解析失败率、耗时、token、估算成本、自动化覆盖与风险漏放。"""
    n = len(df)
    gold_h = df["gold_needs_human"].astype(str).str.strip()
    pred_h = df["pred_needs_human"].fillna("").astype(str).str.strip()

    json_failed = int(df["json_parse_failed"].fillna(0).astype(float).sum())
    schema_invalid = int(df["schema_invalid"].fillna(0).astype(float).sum())
    api_errors = int(df["api_error"].fillna(0).astype(float).sum())

    latency = pd.to_numeric(df["latency_s"], errors="coerce").fillna(0.0)
    prompt_tokens = int(pd.to_numeric(df["prompt_tokens"], errors="coerce").fillna(0).sum())
    completion_tokens = int(pd.to_numeric(df["completion_tokens"], errors="coerce").fillna(0).sum())
    total_tokens = int(pd.to_numeric(df["total_tokens"], errors="coerce").fillna(0).sum())

    # 成本估算：按 config 中 DeepSeek 官方单价（高峰 + 缓存未命中）估算，不是真实账单
    cost_usd = (
        prompt_tokens / 1_000_000 * cfg.PRICE_INPUT_USD_PER_1M
        + completion_tokens / 1_000_000 * cfg.PRICE_OUTPUT_USD_PER_1M
    )
    cost_per_1000_usd = cost_usd / n * 1000 if n else 0.0

    # 自动化策略模拟：「预测不需要人工」视为可自动处理
    auto_mask = pred_h == "否"
    auto_count = int(auto_mask.sum())
    leaked_count = int((auto_mask & (gold_h == "是")).sum())
    gold_human_count = int((gold_h == "是").sum())
    automation_coverage = auto_count / n if n else 0.0
    risk_leak_rate = leaked_count / auto_count if auto_count else 0.0
    risk_leak_share = leaked_count / gold_human_count if gold_human_count else 0.0

    # 文本长度合规（summary ≤25 字符、suggested_reply ≤100 字符）
    summary_len = df["summary"].fillna("").astype(str).str.len()
    reply_len = df["suggested_reply"].fillna("").astype(str).str.len()
    length_violation_rate = (
        ((summary_len > cfg.SUMMARY_MAX_CHARS) | (reply_len > cfg.REPLY_MAX_CHARS)).mean() if n else 0.0
    )

    return {
        "json_parse_failure_count": json_failed,
        "json_parse_failure_rate": _r(json_failed / n if n else 0.0),
        "schema_invalid_count": schema_invalid,
        "schema_invalid_rate": _r(schema_invalid / n if n else 0.0),
        "api_error_count": api_errors,
        "api_error_rate": _r(api_errors / n if n else 0.0),
        "avg_latency_s": _r(latency.mean() if n else 0.0, 3),
        "p95_latency_s": _r(np.percentile(latency, 95) if n else 0.0, 3),
        "max_latency_s": _r(latency.max() if n else 0.0, 3),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "avg_prompt_tokens": _r(prompt_tokens / n if n else 0.0, 1),
        "avg_completion_tokens": _r(completion_tokens / n if n else 0.0, 1),
        "avg_total_tokens": _r(total_tokens / n if n else 0.0, 1),
        "cost_usd_total": _r(cost_usd, 6),
        "cost_per_1000_tickets_usd": _r(cost_per_1000_usd, 4),
        "cost_per_1000_tickets_cny": _r(cost_per_1000_usd * cfg.USD_TO_CNY, 2),
        "automation_coverage": _r(automation_coverage),
        "auto_handled_count": auto_count,
        "risk_leak_count": leaked_count,
        "risk_leak_rate": _r(risk_leak_rate),
        "risk_leak_share_of_gold_human": _r(risk_leak_share),
        "gold_needs_human_count": gold_human_count,
        "length_violation_rate": _r(length_violation_rate),
        "avg_attempts": _r(pd.to_numeric(df["attempts"], errors="coerce").fillna(1).mean() if n else 0.0, 3),
    }


def compute_metrics(df: pd.DataFrame) -> dict:
    """合并分类质量指标与工程/运营指标。"""
    return {**_compute_quality_metrics(df), **_compute_ops_metrics(df)}


def _comparison_row(version: str, metrics: dict) -> dict:
    """取对比表需要的字段（也写入 outputs/eval_results.csv）。"""
    return {
        "version": version,
        "display": prompts.get_version_display(version),
        "intent_accuracy": metrics["intent_accuracy"],
        "intent_macro_f1": metrics["intent_macro_f1"],
        "sentiment_accuracy": metrics["sentiment_accuracy"],
        "urgency_accuracy": metrics["urgency_accuracy"],
        "high_urgency_recall": metrics["high_urgency_recall"],
        "needs_human_precision": metrics["needs_human_precision"],
        "needs_human_recall": metrics["needs_human_recall"],
        "json_parse_failure_rate": metrics["json_parse_failure_rate"],
        "avg_latency_s": metrics["avg_latency_s"],
        "p95_latency_s": metrics["p95_latency_s"],
        "total_tokens": metrics["total_tokens"],
        "avg_total_tokens": metrics["avg_total_tokens"],
        "cost_per_1000_tickets_usd": metrics["cost_per_1000_tickets_usd"],
        "automation_coverage": metrics["automation_coverage"],
        "risk_leak_rate": metrics["risk_leak_rate"],
    }
# ---------------------------------------------------------------------------
# 错误案例（v2）
# ---------------------------------------------------------------------------
TYPO_HINTS = ["客福", "退宽", "快弟", "发飘", "优惠卷", "帐号", "以经", "一只", "收道", "定单", "支拂", "质亮", "地止", "清问", "麻饭", "退或", "换或", "活洞", "物留"]
MIXED_HINTS = ["另外", "对了", "顺便", "还有个订单"]


def _row_error_count(row) -> int:
    """一条工单错了几个字段（转人工错会单独加权排序，优先展示）。"""
    return (
        int(str(row.gold_intent) != str(row.pred_intent))
        + int(str(row.gold_sentiment) != str(row.pred_sentiment))
        + int(str(row.gold_urgency) != str(row.pred_urgency))
        + int(str(row.gold_needs_human) != str(row.pred_needs_human))
    )


def _guess_reasons(row) -> list[str]:
    """按错误类型自动给出「可能原因」提示（人工分析写在 reports/evaluation_report.md）。"""
    reasons: list[str] = []
    text = str(row.text)
    if row.gold_needs_human == "是" and row.pred_needs_human == "否":
        reasons.append("**高风险漏放**：gold 需要人工，但模型预测不需要，这是自动化最危险的错误类型")
    elif row.gold_needs_human == "否" and row.pred_needs_human == "是":
        reasons.append("过度转人工：模型偏保守（合成 gold 规则下算误报，但运营上通常比漏放安全）")
    if row.gold_intent != row.pred_intent:
        reason = f"意图混淆：gold「{row.gold_intent}」→ pred「{row.pred_intent or '无效'}」"
        if any(h in text for h in MIXED_HINTS):
            reason += "；文本含补充诉求（另外/对了/顺便），可能被次要诉求带偏"
        reasons.append(reason)
    if row.gold_sentiment != row.pred_sentiment:
        reasons.append(f"情绪强度判断偏差：gold「{row.gold_sentiment}」→ pred「{row.pred_sentiment or '无效'}」")
    if row.gold_urgency != row.pred_urgency:
        severity = "低估紧急度（有风险）" if row.gold_urgency == "高" else "紧急度判断偏差"
        reasons.append(f"{severity}：gold「{row.gold_urgency}」→ pred「{row.pred_urgency or '无效'}」")
    if any(t in text for t in TYPO_HINTS):
        reasons.append("文本含错别字或口语表达，可能影响理解")
    # 注意：pandas 读 CSV 后，正常行的 error_type 是 NaN，不能直接 if row.error_type（bool(nan) 为 True）
    if isinstance(row.error_type, str) and row.error_type.strip():
        reasons.append(f"模型输出异常（{row.error_type}）：{row.error}")
    if not reasons:
        reasons.append("未发现明显模式，需结合原文人工复核")
    return reasons


def write_error_cases(eval_df: pd.DataFrame, out_path: Path, max_cases: int = 15) -> int:
    """挑出 v2 错得最多的 10–15 条，写成 markdown 案例文件。"""
    df = eval_df.copy()
    df["err_cnt"] = df.apply(_row_error_count, axis=1)
    df["risk_leak"] = ((df["gold_needs_human"] == "是") & (df["pred_needs_human"] == "否")).astype(int)
    bad = df[df["err_cnt"] > 0].sort_values(by=["risk_leak", "err_cnt"], ascending=[False, False])
    picked = bad.head(max_cases)

    lines = [
        "# v2_structured 失败案例（自动生成）",
        "",
        f"- 数据来源：`outputs/eval_v2.csv`（test 集 {len(df)} 条，其中至少错 1 项的有 {len(bad)} 条）",
        f"- 选取规则：按「是否高风险漏放 → 错项数量」排序，取前 {len(picked)} 条；「可能原因」为程序按错误类型生成的提示，人工分析见 `reports/evaluation_report.md`",
        "- 说明：gold 标签是合成数据的模板规则标签，不是真人标注；以下分析仅针对本合成测试集。",
        "",
    ]
    if picked.empty:
        lines.append("v2_structured 在本合成 test 集上没有出现错误字段（这不代表真实业务效果）。")
    for i, row in enumerate(picked.itertuples(index=False), start=1):
        errs = []
        if row.gold_intent != row.pred_intent:
            errs.append("意图")
        if row.gold_sentiment != row.pred_sentiment:
            errs.append("情绪")
        if row.gold_urgency != row.pred_urgency:
            errs.append("紧急度")
        if row.gold_needs_human != row.pred_needs_human:
            errs.append("转人工")
        lines.extend(
            [
                f"## 案例 {i}：{row.ticket_id}（错误项：{'、'.join(errs) if errs else '无'}）",
                "",
                f"- **原文**：{row.text}",
                f"- **Gold**：intent={row.gold_intent}；sentiment={row.gold_sentiment}；urgency={row.gold_urgency}；needs_human={row.gold_needs_human}",
                f"- **v2 预测**：intent={row.pred_intent or '无效'}；sentiment={row.pred_sentiment or '无效'}；urgency={row.pred_urgency or '无效'}；needs_human={row.pred_needs_human or '无效'}",
                f"- **模型摘要 / 回复**：{row.summary or '（无）'} / {row.suggested_reply or '（无）'}",
                f"- **模型理由**：{row.reason or '（无）'}",
                f"- **可能原因**：{'；'.join(_guess_reasons(row))}",
                "",
            ]
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return len(picked)
# ---------------------------------------------------------------------------
# 汇总（eval_summary.json 的结构）
# ---------------------------------------------------------------------------
def build_summary(version_dfs: dict[str, pd.DataFrame], test_df: pd.DataFrame) -> dict:
    """把各版本结果汇总成 eval_summary.json 的结构。"""
    versions: dict[str, dict] = {}
    comparison: list[dict] = []
    for version in cfg.EVAL_VERSIONS:
        if version not in version_dfs:
            continue
        df = version_dfs[version]
        metrics = compute_metrics(df)
        versions[version] = {
            "display": prompts.get_version_display(version),
            "description": prompts.VERSION_META.get(version, {}).get("description", ""),
            "eval_file": str(cfg.VERSION_FILES[version].relative_to(cfg.ROOT)).replace("\\", "/"),
            "metrics": metrics,
        }
        comparison.append(_comparison_row(version, metrics))

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "file": "data/tickets.csv",
            "split": "test",
            "n": int(len(test_df)),
            "total": int(cfg.N_TOTAL),
            "seed": cfg.SEED,
            "note": "全部为合成数据；gold 标签是模板 + 规则生成的标签，不是真人标注。",
        },
        "model": {
            "name": ai_client.get_model_name(),
            "base_url": cfg.DEEPSEEK_BASE_URL,
            "temperature": cfg.TEMPERATURE,
            "thinking": "disabled" if cfg.DISABLE_THINKING else "default",
            "response_format": "json_object",
            "max_output_tokens": cfg.MAX_OUTPUT_TOKENS,
        },
        "prompt_versions": {v: prompts.VERSION_META[v] for v in cfg.EVAL_VERSIONS if v in prompts.VERSION_META},
        "pricing": {
            "source_url": cfg.PRICE_SOURCE_URL,
            "source_date": cfg.PRICE_SOURCE_DATE,
            "input_usd_per_1m_tokens": cfg.PRICE_INPUT_USD_PER_1M,
            "output_usd_per_1m_tokens": cfg.PRICE_OUTPUT_USD_PER_1M,
            "usd_to_cny_rate": cfg.USD_TO_CNY,
            "note": "按 DeepSeek 官方定价页高峰时段、输入缓存未命中价格估算；成本是估算值，不是真实账单。",
        },
        "metric_definitions": {
            "intent_accuracy": "test 集 100 条中 intent 预测正确占比（解析失败按错误计）",
            "intent_macro_f1": "8 类 intent 的 F1 算术平均（每类同等权重）",
            "high_urgency_recall": "gold_urgency=高 的工单中被预测为高 的比例",
            "needs_human_precision": "预测需要人工的工单中 gold 确实需要人工的比例（正类=是）",
            "needs_human_recall": "gold 需要人工的工单中被预测为需要人工的比例",
            "json_parse_failure_rate": "模型返回内容无法解析为 JSON 对象（或为空）的比例",
            "automation_coverage": "预测 needs_human=否（视为可自动处理）的工单占比",
            "risk_leak_rate": "被预测不需要人工的工单里，gold 实际需要人工的比例（越高越危险）",
            "risk_leak_share_of_gold_human": "所有 gold 需要人工的工单中，被漏放（预测不需要人工）的比例",
        },
        "disclaimer": "合成数据 + 模板规则标签；指标仅用于方法演示与版本对比，不代表真实业务准确率、人力节省或商业效果。",
        "versions": versions,
        "comparison_table": comparison,
    }
# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="在 test 集上评测 FeedbackPilot 各版本")
    parser.add_argument(
        "--versions",
        default="baseline,v1_basic,v2_structured",
        help="逗号分隔的版本列表：baseline,v1_basic,v2_structured",
    )
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument(
        "--from-existing", action="store_true",
        help="不调用 API，仅用已有的 eval_*.csv 重新生成 summary / 对比表 / 失败案例（用于修输出文件或报告）",
    )
    args = parser.parse_args()
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    for v in versions:
        if v not in cfg.VERSION_FILES:
            print(f"[ERROR] 未知版本：{v}（可选：{', '.join(cfg.VERSION_FILES)}）")
            return 2

    tickets = pd.read_csv(cfg.TICKETS_CSV)
    eval_df_all = tickets[tickets["split"] == args.split].reset_index(drop=True)
    print(f"[INFO] 评测集：split={args.split}，n={len(eval_df_all)}；本次运行版本：{', '.join(versions)}")
    print(f"[INFO] 模型：{ai_client.get_model_name()}（base_url={cfg.DEEPSEEK_BASE_URL}，thinking={'disabled' if cfg.DISABLE_THINKING else 'default'}）")

    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.from_existing:
        print("[INFO] --from-existing：跳过 API 运行，仅重建 summary / 对比表 / 失败案例")
    for version in ([] if args.from_existing else versions):
        started = time.perf_counter()
        print(f"\n[RUN] {version} ...")
        try:
            if version == "baseline":
                result_df = run_baseline(eval_df_all)
            else:
                result_df = run_llm_version(version, eval_df_all)
        except ai_client.MissingAPIKeyError as exc:
            print(f"[STOP] {exc}")
            return 2
        except RuntimeError as exc:
            print(f"[ERROR] {exc}")
            return 1
        out_file = cfg.VERSION_FILES[version]
        result_df.to_csv(out_file, index=False, encoding="utf-8")
        m = compute_metrics(result_df)
        elapsed = time.perf_counter() - started
        print(
            f"[DONE] {version} -> {out_file.name} | intent_acc={m['intent_accuracy']} macro_f1={m['intent_macro_f1']} "
            f"high_recall={m['high_urgency_recall']} nh_recall={m['needs_human_recall']} "
            f"json_fail={m['json_parse_failure_rate']} avg_latency={m['avg_latency_s']}s "
            f"cost/1000=${m['cost_per_1000_tickets_usd']}（本次运行 {elapsed:.1f}s）"
        )

    # 读取所有已存在的版本结果（便于只重跑某个版本时合并），并校验与当前评测集一致
    version_dfs: dict[str, pd.DataFrame] = {}
    expected_ids = set(eval_df_all["ticket_id"].astype(str))
    for version, path in cfg.VERSION_FILES.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if set(df["ticket_id"].astype(str)) != expected_ids:
            print(f"[WARN] {path.name} 与当前 {args.split} 集不一致，已忽略（请重新跑该版本）")
            continue
        version_dfs[version] = df

    if not version_dfs:
        print("[ERROR] 没有任何可用的评测结果")
        return 1

    summary = build_summary(version_dfs, eval_df_all)
    cfg.EVAL_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    comparison_df = pd.DataFrame(summary["comparison_table"])
    comparison_df.to_csv(cfg.EVAL_RESULTS_CSV, index=False, encoding="utf-8")

    n_cases = 0
    if "v2_structured" in version_dfs:
        n_cases = write_error_cases(version_dfs["v2_structured"], cfg.ERROR_CASES_MD, max_cases=15)

    # 控制台对比表
    print("\n================ 评测对比（test 集，合成数据） ================")
    show = comparison_df[
        [
            "version", "intent_accuracy", "intent_macro_f1", "sentiment_accuracy", "urgency_accuracy",
            "high_urgency_recall", "needs_human_recall", "json_parse_failure_rate",
            "avg_latency_s", "avg_total_tokens", "cost_per_1000_tickets_usd",
            "automation_coverage", "risk_leak_rate",
        ]
    ].copy()
    show.columns = [
        "版本", "intent_acc", "macro_F1", "sent_acc", "urg_acc", "高紧急召回", "转人工召回",
        "JSON失败率", "平均耗时s", "平均tokens", "千条成本$", "自动化覆盖", "风险漏放率",
    ]
    print(show.to_string(index=False))
    print(f"\n[OK] 已写入：{cfg.EVAL_SUMMARY_JSON.name} / {cfg.EVAL_RESULTS_CSV.name} / {cfg.ERROR_CASES_MD.name}（{n_cases} 条案例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())





