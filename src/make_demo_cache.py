"""生成公网演示用的「预生成结果缓存」outputs/demo_cache.json。

原则：
- 只用真实的 v2_structured 模型结果，绝不手写/编造模型输出。
- 优先复用 outputs/eval_v2.csv 里已有的真实调用结果（零额外成本）；
  如果 eval_v2.csv 还没有对应样例，则调用 DeepSeek 实时生成（3 次调用）并标注来源。
- 缓存覆盖 config.DEMO_TICKET_IDS 中的 3 条 test 工单（「单条分析」页的 3 个可一键填入示例）。

运行：
    python src/make_demo_cache.py
    python src/make_demo_cache.py --live   # 强制实时调用 API 重新生成
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import ai_client, config as cfg

FIELDS = ["intent", "sentiment", "urgency", "needs_human", "summary", "suggested_reply", "reason"]


def _extract_from_eval(eval_v2: pd.DataFrame, ticket_id: str) -> dict | None:
    """从 eval_v2.csv 中取一条已解析成功的真实结果。"""
    rows = eval_v2[eval_v2["ticket_id"] == ticket_id]
    if rows.empty:
        return None
    row = rows.iloc[0]
    if pd.isna(row.get("pred_intent")) or str(row.get("pred_intent")).strip() == "":
        return None
    # 评测 CSV 的预测列名是 pred_intent / pred_sentiment / pred_urgency / pred_needs_human，
    # 其余字段（summary / suggested_reply / reason）没有前缀，这里统一兼容。
    result: dict[str, str] = {}
    for f in FIELDS:
        col = f"pred_{f}" if f"pred_{f}" in eval_v2.columns else f
        value = row.get(col)
        result[f] = "" if pd.isna(value) else str(value).strip()
    if result["intent"] not in cfg.INTENTS:
        return None
    return {
        "result": result,
        "latency_s": float(row.get("latency_s") or 0.0),
        "prompt_tokens": int(row["prompt_tokens"]) if pd.notna(row.get("prompt_tokens")) else None,
        "completion_tokens": int(row["completion_tokens"]) if pd.notna(row.get("completion_tokens")) else None,
        "source": "eval_v2.csv（真实 API 评测缓存）",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="忽略 eval_v2.csv，强制实时调用 API")
    args = parser.parse_args()

    tickets = pd.read_csv(cfg.TICKETS_CSV)
    demo_ids = list(cfg.DEMO_TICKET_IDS)
    if not demo_ids:
        print("[ERROR] config.DEMO_TICKET_IDS 为空，无法生成演示缓存")
        return 1
    demo_df = tickets[tickets["ticket_id"].isin(demo_ids)]
    missing_ids = [tid for tid in demo_ids if tid not in set(demo_df["ticket_id"])]
    if missing_ids:
        print(f"[ERROR] 以下演示工单不存在：{missing_ids}")
        return 1

    eval_v2 = None
    if not args.live and cfg.VERSION_FILES["v2_structured"].exists():
        eval_v2 = pd.read_csv(cfg.VERSION_FILES["v2_structured"])

    model = ai_client.get_model_name()
    examples = []
    for tid in demo_ids:
        row = demo_df[demo_df["ticket_id"] == tid].iloc[0]
        entry = _extract_from_eval(eval_v2, tid) if eval_v2 is not None else None
        if entry is None:
            # 默认路径（未加 --live）必须复用 eval_v2.csv 的真实评测结果，不额外花钱调用 API
            if not args.live:
                print(
                    f"[STOP] {tid} 在 outputs/eval_v2.csv 中没有可用结果。"
                    "请先跑完整评测；如确实要重新调用 API，请显式加 --live。"
                )
                return 2
            if not ai_client.has_api_key():
                print(f"[STOP] 未配置 {cfg.ENV_KEY_NAME}；请先跑评测或配置 key。")
                return 2
            call = ai_client.call_llm("v2_structured", row["text"])
            if call["parsed"] is None:
                print(f"[ERROR] {tid} 实时调用失败：{call['error_type']} {call['error']}")
                return 1
            entry = {
                "result": {f: call["parsed"][f] for f in FIELDS},
                "latency_s": call["latency_s"],
                "prompt_tokens": call["prompt_tokens"],
                "completion_tokens": call["completion_tokens"],
                "source": "实时 API 调用",
            }
        # 用与评测相同的校验函数再兜底一次，确保缓存字段合法
        normalized, errors, warnings = ai_client.validate_prediction(entry["result"])
        if normalized is None:
            print(f"[ERROR] {tid} 缓存结果校验失败：{errors}")
            return 1
        examples.append(
            {
                "ticket_id": tid,
                "text": row["text"],
                "channel": row["channel"],
                "gold": {
                    "intent": row["gold_intent"],
                    "sentiment": row["gold_sentiment"],
                    "urgency": row["gold_urgency"],
                    "needs_human": row["gold_needs_human"],
                },
                "result": normalized,
                "model": model,
                "prompt_version": "v2_structured",
                "source": entry["source"],
                "latency_s": entry["latency_s"],
                "prompt_tokens": entry["prompt_tokens"],
                "completion_tokens": entry["completion_tokens"],
                "warnings": warnings,
            }
        )
        print(f"[OK] {tid} <- {entry['source']} | intent={normalized['intent']} needs_human={normalized['needs_human']}")

    cache = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt_version": "v2_structured",
        "note": "全部为真实调用 DeepSeek v2_structured 的结果缓存（合成工单输入），用于无 API key 的公网演示模式；不是编造结果。",
        "examples": examples,
        # 以原文（去首尾空白）为 key，方便 App 在演示模式下按输入文本精确匹配
        "by_text": {e["text"].strip(): e for e in examples},
    }
    cfg.DEMO_CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 已写入 {cfg.DEMO_CACHE_JSON}（{len(examples)} 条示例）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
