"""公网演示的每日实时调用预算护栏（仅 app.py 的实时调用使用）。

个人用途：控制 DeepSeek API 每日消耗，最多 1 元人民币（按估算成本计）。
- 账本：.runtime/daily_budget.json（不进 Git；同一部署实例内跨会话共享）。
- 以北京时间（UTC+8）自然日重置。
- 每次调用前先按 BUDGET_RESERVE_PER_CALL_CNY 预留额度，调用结束后按实际
  prompt/completion tokens 估算人民币成本并结算、释放剩余预留。
- 估算口径与评测一致：输入按高峰缓存未命中 $0.30/百万、输出 $1.20/百万，
  再乘近似汇率 7.2；是偏保守的估算，不是 DeepSeek 实际账单。
- 账本在应用重启、重新部署或容器重建后可能丢失（Streamlit Cloud 的文件系统是临时的）。
- 总开关：cfg.DAILY_BUDGET_ENABLED（True 启用 / False 关闭）。关闭时不预占、
  不记账、不拦截；账本保留，重新打开当天仍接着已用金额计算。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src import ai_client, config as cfg

_LOCK = threading.Lock()
_CN_TZ = timezone(timedelta(hours=8))


class BudgetLedgerError(RuntimeError):
    """预算账本不可读/不可写：为保证不超支，实时调用应当暂停。"""


def is_enabled() -> bool:
    """个人预算护栏总开关。"""
    return bool(cfg.DAILY_BUDGET_ENABLED)


def _today() -> str:
    """北京时间自然日，格式 YYYY-MM-DD。"""
    return datetime.now(_CN_TZ).date().isoformat()


def _new_state(today: str) -> dict:
    return {
        "date": today,
        "spent_cny": 0.0,
        "reserved_cny": 0.0,
        "input_tokens": 0,
        "output_tokens": 0,
        "calls": 0,
        "updated_at": None,
    }


def estimated_cost_cny(prompt_tokens: int | None, completion_tokens: int | None) -> float:
    """按评测同口径估算本次调用的成本（元，偏保守）。"""
    input_tokens = max(0, int(prompt_tokens or 0))
    output_tokens = max(0, int(completion_tokens or 0))
    usd = (
        input_tokens / 1_000_000 * cfg.PRICE_INPUT_USD_PER_1M
        + output_tokens / 1_000_000 * cfg.PRICE_OUTPUT_USD_PER_1M
    )
    return usd * cfg.USD_TO_CNY


def _ledger_path() -> Path:
    return Path(cfg.BUDGET_LEDGER_PATH)


def _read_state(today: str) -> dict:
    """读取账本；新的一天返回空账本，损坏或不可读时抛 BudgetLedgerError。"""
    path = _ledger_path()
    if not path.exists():
        return _new_state(today)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:  # 包括 JSON 损坏、权限问题
        raise BudgetLedgerError("每日预算账本不可读，已暂停实时分析。") from exc
    if not isinstance(data, dict):
        raise BudgetLedgerError("每日预算账本格式异常，已暂停实时分析。")
    if data.get("date") != today:
        return _new_state(today)
    state = _new_state(today)
    try:
        for key in ("spent_cny", "reserved_cny"):
            value = float(data.get(key, 0.0) or 0.0)
            if value < 0:
                raise ValueError(key)
            state[key] = value
        for key in ("input_tokens", "output_tokens", "calls"):
            value = int(data.get(key, 0) or 0)
            if value < 0:
                raise ValueError(key)
            state[key] = value
        state["updated_at"] = data.get("updated_at")
    except (TypeError, ValueError) as exc:
        raise BudgetLedgerError("每日预算账本数值异常，已暂停实时分析。") from exc
    return state


def _write_state(state: dict) -> None:
    """原子写入账本，避免写一半被下一个读请求读到。"""
    path = _ledger_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = datetime.now(_CN_TZ).isoformat(timespec="seconds")
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        raise BudgetLedgerError("每日预算账本无法写入，已暂停实时分析。") from exc


def _view(state: dict) -> dict:
    budget = float(cfg.DAILY_BUDGET_CNY)
    remaining = max(0.0, budget - state["spent_cny"] - state["reserved_cny"])
    return {
        "date": state["date"],
        "budget_cny": budget,
        "spent_cny": round(state["spent_cny"], 8),
        "reserved_cny": round(state["reserved_cny"], 8),
        "remaining_cny": round(remaining, 8),
        "input_tokens": state["input_tokens"],
        "output_tokens": state["output_tokens"],
        "calls": state["calls"],
    }


def get_status() -> dict:
    """返回今日预算状态（剩余额度已扣除正在预留中的金额）。"""
    with _LOCK:
        return _view(_read_state(_today()))


def reserve_call(reserve_cny: float | None = None) -> dict:
    """调用前预留额度。

    返回 {"allowed": bool, "reason": str, "reserve_cny": float, "status": dict | None}。
    预算不足、账本损坏或无法写入时一律 not allowed（宁可暂停实时调用，不冒险超支）。
    """
    amount = float(cfg.BUDGET_RESERVE_PER_CALL_CNY if reserve_cny is None else reserve_cny)
    if amount <= 0:
        raise ValueError("reserve_cny must be positive")
    with _LOCK:
        if not is_enabled():
            return {"allowed": True, "reason": "", "reserve_cny": 0.0, "status": None}
        today = _today()
        try:
            state = _read_state(today)
            budget = float(cfg.DAILY_BUDGET_CNY)
            if state["spent_cny"] + state["reserved_cny"] + amount > budget + 1e-9:
                return {
                    "allowed": False,
                    "reason": (
                        f"今日实时调用预算已到保护线（¥{budget:.2f}），"
                        "已暂停实时分析，明天自动恢复；示例缓存与评测看板仍可使用。"
                    ),
                    "reserve_cny": 0.0,
                    "status": _view(state),
                }
            state["reserved_cny"] = round(state["reserved_cny"] + amount, 8)
            _write_state(state)
        except BudgetLedgerError as exc:
            return {"allowed": False, "reason": str(exc), "reserve_cny": 0.0, "status": None}
        return {"allowed": True, "reason": "", "reserve_cny": amount, "status": _view(state)}


def settle_call(
    reserve_cny: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> dict:
    """调用结束后结算：释放预留，并按返回的 usage 计入今日消耗。"""
    with _LOCK:
        if not is_enabled():
            return _view(_read_state(_today()))
        state = _read_state(_today())
        state["reserved_cny"] = max(0.0, state["reserved_cny"] - float(reserve_cny))
        if prompt_tokens is not None or completion_tokens is not None:
            state["spent_cny"] += estimated_cost_cny(prompt_tokens, completion_tokens)
            state["input_tokens"] += max(0, int(prompt_tokens or 0))
            state["output_tokens"] += max(0, int(completion_tokens or 0))
            state["calls"] += 1
        _write_state(state)
        return _view(state)


def _blocked_result(reason: str, status: dict | None) -> dict:
    return {
        "parsed": None,
        "raw_text": "",
        "error": reason,
        "error_type": "budget",
        "latency_s": 0.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "model": ai_client.get_model_name(),
        "attempts": 0,
        "warnings": [],
        "budget_blocked": True,
        "budget_status": status,
    }


def call_llm_budgeted(version: str, text: str, client=None, model: str | None = None) -> dict:
    """带每日预算护栏的一层 call_llm 包装；返回结构与 ai_client.call_llm 一致。"""
    if not is_enabled():
        result = ai_client.call_llm(version, text, client=client, model=model)
        result["budget_blocked"] = False
        result["budget_status"] = None
        return result

    reservation = reserve_call()
    if not reservation["allowed"]:
        return _blocked_result(reservation["reason"], reservation.get("status"))

    reserved = reservation["reserve_cny"]
    try:
        result = ai_client.call_llm(version, text, client=client, model=model)
    except BaseException:
        # API 客户端抛异常也要释放预留；按未知用量处理，不扣已用额度。
        try:
            settle_call(reserved, None, None)
        except Exception:
            pass
        raise

    try:
        status = settle_call(reserved, result.get("prompt_tokens"), result.get("completion_tokens"))
        result["budget_status"] = status
    except Exception as exc:  # 已拿到模型结果，不因账本结算失败让页面崩溃
        result["budget_status"] = None
        result["budget_warning"] = str(exc)[:200]
    result["budget_blocked"] = False
    return result
