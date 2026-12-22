"""演示缓存测试：outputs/demo_cache.json 必须覆盖 3 个示例工单，且是合法真实结果。"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src import ai_client, config as cfg


def test_demo_cache_covers_example_tickets():
    if not cfg.DEMO_CACHE_JSON.exists():
        pytest.skip("outputs/demo_cache.json 尚未生成（需要先跑真实评测并执行 src/make_demo_cache.py）")

    cache = json.loads(cfg.DEMO_CACHE_JSON.read_text(encoding="utf-8"))
    tickets = pd.read_csv(cfg.TICKETS_CSV)
    assert cfg.DEMO_TICKET_IDS, "config.DEMO_TICKET_IDS 不能为空"

    for ticket_id in cfg.DEMO_TICKET_IDS:
        rows = tickets[tickets["ticket_id"] == ticket_id]
        assert not rows.empty, ticket_id
        text = rows.iloc[0]["text"].strip()
        assert text in cache["by_text"], f"演示缓存缺少示例工单 {ticket_id}"
        entry = cache["by_text"][text]
        assert entry["ticket_id"] == ticket_id
        assert entry["prompt_version"] == "v2_structured"
        assert entry["model"]
        assert entry["source"], "必须标注结果来源（真实 API 评测缓存或实时调用）"
        normalized, errors, _ = ai_client.validate_prediction(entry["result"])
        assert errors == [] and normalized is not None, errors


def test_no_secret_like_strings_in_cache():
    if not cfg.DEMO_CACHE_JSON.exists():
        pytest.skip("outputs/demo_cache.json 尚未生成")
    raw = cfg.DEMO_CACHE_JSON.read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY" not in raw
    assert "sk-" not in raw
