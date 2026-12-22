"""真实 API smoke test（有 key 才跑）。

目的：花很少的钱（4 条 dev × v2 + 1 条 dev × v1 = 5 次调用）确认：
1) DeepSeek 接口能连通、模型名正确；
2) JSON 输出模式能稳定返回可解析、通过 schema 校验的 JSON；
3) 记录耗时与 token，便于估算完整评测成本。

运行：
    python src/smoke_test.py
输出：
    outputs/smoke_test.json
注意：本脚本从不打印 API key；没有 key 时直接失败（退出码 1），不会伪造通过。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config as cfg
from src import ai_client


def main() -> int:
    if not ai_client.has_api_key():
        print(f"[FAIL] 未配置 {cfg.ENV_KEY_NAME}：请把 key 填到项目根目录 .env（参考 .env.example）后重试。")
        return 1

    key, source = ai_client.get_api_key()
    model = ai_client.get_model_name()
    print(f"[INFO] 检测到 API key（来源：{source}），模型：{model}，base_url：{cfg.DEEPSEEK_BASE_URL}")

    df = pd.read_csv(cfg.TICKETS_CSV)
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    picks = [dev.iloc[i] for i in (0, 60, 150, 260)]

    calls: list[dict] = []
    jobs = [(row, "v2_structured") for row in picks] + [(picks[0], "v1_basic")]
    for row, version in jobs:
        result = ai_client.call_llm(version, row["text"])
        calls.append(
            {
                "ticket_id": row["ticket_id"],
                "version": version,
                "gold": {
                    "intent": row["gold_intent"],
                    "sentiment": row["gold_sentiment"],
                    "urgency": row["gold_urgency"],
                    "needs_human": row["gold_needs_human"],
                },
                "text": row["text"],
                "parsed": result["parsed"],
                "error_type": result["error_type"],
                "error": result["error"],
                "latency_s": result["latency_s"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["total_tokens"],
                "attempts": result["attempts"],
                "warnings": result["warnings"],
            }
        )
        ok = result["parsed"] is not None
        print(
            f"  {'[OK]' if ok else '[FAIL]'} {version:13s} {row['ticket_id']} "
            f"latency={result['latency_s']}s tokens={result['prompt_tokens']}+{result['completion_tokens']} "
            f"attempts={result['attempts']} error={result['error']}"
        )
        if ok:
            p = result["parsed"]
            print(f"        parsed: intent={p['intent']} sentiment={p['sentiment']} urgency={p['urgency']} needs_human={p['needs_human']}")
            print(f"        summary={p['summary']} | reply_len={len(p['suggested_reply'])}")
        key = None  # 不需要再持有 key 引用

    cfg.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = cfg.OUTPUTS_DIR / "smoke_test.json"
    summary = {
        "model": model,
        "base_url": cfg.DEEPSEEK_BASE_URL,
        "n_calls": len(calls),
        "n_success": sum(1 for c in calls if c["parsed"] is not None),
        "total_prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "total_completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
        "calls": calls,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    all_ok = summary["n_success"] == summary["n_calls"]
    print(f"\n{'[PASS]' if all_ok else '[FAIL]'} smoke test: {summary['n_success']}/{summary['n_calls']} 次调用解析并校验成功 -> {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
