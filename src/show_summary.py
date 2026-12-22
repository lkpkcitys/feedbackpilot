"""读取 outputs/eval_summary.json，输出 markdown 格式的对比表与关键指标（方便写报告时核对数字）。

用法：
    python src/show_summary.py                  # 打印到终端
    python src/show_summary.py --out tmp/summary_view.md   # 写入 UTF-8 文件
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as cfg


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_lines() -> list[str]:
    summary = json.loads(cfg.EVAL_SUMMARY_JSON.read_text(encoding="utf-8"))
    versions = summary.get("versions", {})
    lines: list[str] = []

    lines.append("## 版本对比\n")
    lines.append(
        "| 版本 | intent 准确率 | macro-F1 | 情绪准确率 | 紧急度准确率 | 高紧急召回 | 转人工精确率 | 转人工召回 "
        "| JSON 失败率 | 平均耗时 | P95 耗时 | 平均 tokens | 每千条估算成本(USD) | 每千条估算成本(CNY) | 自动化覆盖 | 风险漏放率 |"
    )
    lines.append("|" + "---|" * 16)
    for v in cfg.EVAL_VERSIONS:
        if v not in versions:
            continue
        m = versions[v]["metrics"]
        lines.append(
            f"| {versions[v]['display']} | {_pct(m['intent_accuracy'])} | {m['intent_macro_f1']:.4f} "
            f"| {_pct(m['sentiment_accuracy'])} | {_pct(m['urgency_accuracy'])} | {_pct(m['high_urgency_recall'])} "
            f"| {_pct(m['needs_human_precision'])} | {_pct(m['needs_human_recall'])} | {_pct(m['json_parse_failure_rate'])} "
            f"| {m['avg_latency_s']:.3f}s | {m['p95_latency_s']:.3f}s | {m['avg_total_tokens']:.0f} "
            f"| ${m['cost_per_1000_tickets_usd']:.4f} | ¥{m['cost_per_1000_tickets_cny']:.2f} "
            f"| {_pct(m['automation_coverage'])} | {_pct(m['risk_leak_rate'])} |"
        )

    lines.append("\n## 逐类 intent F1\n")
    lines.append("| 版本 | " + " | ".join(cfg.INTENTS) + " |")
    lines.append("|" + "---|" * (len(cfg.INTENTS) + 1))
    for v in cfg.EVAL_VERSIONS:
        if v not in versions:
            continue
        pc = versions[v]["metrics"]["intent_per_class"]
        lines.append(f"| {versions[v]['display']} | " + " | ".join(f"{pc[label]['f1']:.3f}" for label in cfg.INTENTS) + " |")

    lines.append("\n## 自动化模拟与错误\n")
    for v in cfg.EVAL_VERSIONS:
        if v not in versions:
            continue
        m = versions[v]["metrics"]
        lines.append(
            f"- {versions[v]['display']}: 自动处理 {m['auto_handled_count']} / {m['n']} 条；"
            f"gold 需人工 {m['gold_needs_human_count']} 条；漏放 {m['risk_leak_count']} 条；"
            f"漏放率(占自动处理) {_pct(m['risk_leak_rate'])}；漏放占 gold 需人工 {_pct(m['risk_leak_share_of_gold_human'])}；"
            f"JSON 解析失败 {m['json_parse_failure_count']}；schema 非法 {m['schema_invalid_count']}；API 错误 {m['api_error_count']}；"
            f"长度不合规率 {_pct(m['length_violation_rate'])}"
        )

    lines.append("\n## 关键计数\n")
    for v in cfg.EVAL_VERSIONS:
        if v not in versions:
            continue
        m = versions[v]["metrics"]
        cm = m["needs_human_confusion"]
        lines.append(
            f"- {versions[v]['display']}: needs_human TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}；"
            f"高紧急样本 {m['high_urgency_count']} 条；无效预测 {m['invalid_prediction_count']} 条"
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="把输出写入指定 UTF-8 文件（不填则打印到终端）")
    args = parser.parse_args()
    if not cfg.EVAL_SUMMARY_JSON.exists():
        print("缺少 outputs/eval_summary.json，请先运行 python src/run_eval.py")
        return 1
    text = "\n".join(build_lines()) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
