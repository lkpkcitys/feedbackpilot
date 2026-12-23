"""每日实时调用预算护栏测试（不调用真实 API）。"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import ai_client, budget, config as cfg
from tests.test_ai_client import VALID, FakeClient, make_response


@pytest.fixture(autouse=True)
def isolated_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "BUDGET_LEDGER_PATH", tmp_path / "daily_budget.json")
    monkeypatch.setattr(cfg, "DAILY_BUDGET_CNY", 1.0)
    monkeypatch.setattr(cfg, "BUDGET_RESERVE_PER_CALL_CNY", 0.05)


def test_cost_formula_matches_eval_pricing():
    assert budget.estimated_cost_cny(1_000_000, 0) == pytest.approx(0.30 * 7.2)
    assert budget.estimated_cost_cny(0, 1_000_000) == pytest.approx(1.20 * 7.2)
    assert budget.estimated_cost_cny(1000, 500) == pytest.approx(0.00648)
    assert budget.estimated_cost_cny(None, None) == 0.0


def test_reserve_then_settle_records_usage_and_releases_reservation():
    first = budget.reserve_call()
    assert first["allowed"] and first["reserve_cny"] == pytest.approx(0.05)
    in_flight = budget.get_status()
    assert in_flight["reserved_cny"] == pytest.approx(0.05)
    assert in_flight["remaining_cny"] == pytest.approx(0.95)

    done = budget.settle_call(0.05, 1000, 500)
    assert done["spent_cny"] == pytest.approx(0.00648)
    assert done["reserved_cny"] == pytest.approx(0.0)
    assert done["calls"] == 1
    assert done["input_tokens"] == 1000 and done["output_tokens"] == 500
    assert done["remaining_cny"] == pytest.approx(1.0 - 0.00648)


def test_reservation_blocks_when_remaining_is_insufficient(monkeypatch):
    monkeypatch.setattr(cfg, "DAILY_BUDGET_CNY", 0.08)
    assert budget.reserve_call()["allowed"] is True
    blocked = budget.reserve_call()
    assert blocked["allowed"] is False
    assert "今日实时调用预算已到保护线" in blocked["reason"]
    assert budget.get_status()["spent_cny"] == 0.0  # 还没结算过


def test_concurrent_reservations_cannot_overcommit():
    # 预算 0.12，每次预留 0.05：最多只能同时通过 2 个，第 3 个必须被挡。
    cfg.DAILY_BUDGET_CNY = 0.12
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: budget.reserve_call()["allowed"], range(8)))
    assert sum(results) == 2


def test_ledger_resets_on_next_day(monkeypatch):
    monkeypatch.setattr(budget, "_today", lambda: "2026-12-23")
    first = budget.reserve_call()
    budget.settle_call(first["reserve_cny"], 100_000, 0)
    assert budget.get_status()["spent_cny"] > 0

    monkeypatch.setattr(budget, "_today", lambda: "2026-12-24")
    status = budget.get_status()
    assert status["date"] == "2026-12-24"
    assert status["spent_cny"] == 0.0
    assert status["reserved_cny"] == 0.0 and status["calls"] == 0


def test_corrupt_ledger_fails_closed(tmp_path, monkeypatch):
    ledger = tmp_path / "daily_budget.json"
    ledger.write_text("{not-json", encoding="utf-8")
    out = budget.reserve_call()
    assert out["allowed"] is False
    assert "账本不可读" in out["reason"]


def test_budgeted_call_uses_fake_client_and_records_usage():
    content = json.dumps(VALID, ensure_ascii=False)
    fake = FakeClient([make_response(content, prompt_tokens=1000, completion_tokens=500)])
    res = budget.call_llm_budgeted("v2_structured", "物流三天没更新", client=fake)
    assert res["parsed"] == VALID
    assert res["budget_blocked"] is False
    status = budget.get_status()
    assert status["calls"] == 1
    assert status["spent_cny"] == pytest.approx(0.00648)
    assert status["reserved_cny"] == 0.0


def test_budgeted_call_blocks_without_touching_model_when_budget_is_used_up():
    # 模拟当天已经消耗超过 1 元（例如异常/历史账本），下一次调用应直接返回预算拦截。
    first = budget.reserve_call()
    budget.settle_call(first["reserve_cny"], 1_000_000, 0)
    assert budget.get_status()["spent_cny"] > cfg.DAILY_BUDGET_CNY

    class MustNotBeCalled:
        def __getattr__(self, name):
            raise AssertionError(f"预算耗尽时不应访问模型 client：{name}")

    res = budget.call_llm_budgeted("v2_structured", "测试工单", client=MustNotBeCalled())
    assert res["budget_blocked"] is True
    assert res["error_type"] == "budget"
    assert res["parsed"] is None and res["attempts"] == 0
    assert "今日实时调用预算已到保护线" in res["error"]


def test_exception_from_call_llm_releases_reservation(monkeypatch):
    def boom(*args, **kwargs):
        raise ai_client.MissingAPIKeyError("test boom")

    monkeypatch.setattr(ai_client, "call_llm", boom)
    with pytest.raises(ai_client.MissingAPIKeyError):
        budget.call_llm_budgeted("v2_structured", "测试")
    status = budget.get_status()
    assert status["reserved_cny"] == 0.0
    assert status["spent_cny"] == 0.0


def test_app_single_analysis_is_blocked_when_daily_budget_is_used(monkeypatch):
    """集成检查：app.py 的实时单条分析走 budgeted 包装，预算用尽时不再调用模型。"""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(ai_client, "get_api_key", lambda: ("fake-test-key", "st.secrets"))
    monkeypatch.setattr(ai_client, "has_api_key", lambda: True)

    def must_not_call(*args, **kwargs):  # pragma: no cover - 不应被执行
        raise AssertionError("预算用尽时仍然调用了真实 ai_client.call_llm")

    monkeypatch.setattr(ai_client, "call_llm", must_not_call)
    first = budget.reserve_call()
    budget.settle_call(first["reserve_cny"], 1_000_000, 0)
    assert budget.get_status()["spent_cny"] > cfg.DAILY_BUDGET_CNY

    app_file = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_file, default_timeout=90).run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    caption_text = " ".join(c.value for c in at.caption)
    assert "每日实时调用预算" in caption_text
    at.text_area(key="ticket_input").set_value("这是一条预算耗尽后不再调用模型的测试工单").run()
    [b for b in at.button if b.label == "开始分析"][0].click().run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    warning_text = " ".join(w.value for w in at.warning)
    assert "今日实时调用预算已到保护线" in warning_text
    # 预算拦截的结果不应当被当作模型结果显示
    assert "分析结果" not in " ".join(m.value for m in at.markdown)


def test_switch_off_bypasses_guard_and_keeps_ledger(monkeypatch):
    """总开关关闭：即使当天已到额度也直接放行，且不改动已记录账本。"""
    first = budget.reserve_call()
    budget.settle_call(first["reserve_cny"], 1_000_000, 0)
    spent_before = budget.get_status()["spent_cny"]
    assert spent_before > cfg.DAILY_BUDGET_CNY

    monkeypatch.setattr(cfg, "DAILY_BUDGET_ENABLED", False)
    assert budget.is_enabled() is False
    reservation = budget.reserve_call()
    assert reservation["allowed"] is True and reservation["reserve_cny"] == 0.0

    content = json.dumps(VALID, ensure_ascii=False)
    fake = FakeClient([make_response(content, prompt_tokens=100, completion_tokens=50)])
    res = budget.call_llm_budgeted("v2_structured", "开关关闭后直接放行", client=fake)
    assert res["parsed"] == VALID
    assert res["budget_blocked"] is False and res["budget_status"] is None
    assert budget.get_status()["spent_cny"] == pytest.approx(spent_before)

    # 重新打开开关：原来的已用金额还在，所以仍会被拦。
    monkeypatch.setattr(cfg, "DAILY_BUDGET_ENABLED", True)
    assert budget.is_enabled() is True
    blocked = budget.call_llm_budgeted("v2_structured", "重新打开后应被拦", client=fake)
    assert blocked["budget_blocked"] is True
