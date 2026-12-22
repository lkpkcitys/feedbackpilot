"""ai_client 测试：用假 client 模拟模型响应，不发起真实网络请求。"""
from __future__ import annotations

import json
from types import SimpleNamespace

from src import ai_client, config as cfg

VALID = {
    "intent": "物流配送",
    "sentiment": "不满",
    "urgency": "中",
    "needs_human": "否",
    "summary": "物流停滞三天未更新",
    "suggested_reply": "非常抱歉让您久等，我们已为您联系快递核实，请留意物流更新。",
    "reason": "物流停滞，情绪不满，非高风险。",
}


class FakeStatusError(Exception):
    """模拟 OpenAI SDK 的 HTTP 状态异常。"""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def make_response(content: str, prompt_tokens: int = 100, completion_tokens: int = 50):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class FakeCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, responses):
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def test_call_llm_success_with_fenced_json_and_request_options():
    content = "```json\n" + json.dumps(VALID, ensure_ascii=False) + "\n```"
    fake = FakeClient([make_response(content)])
    result = ai_client.call_llm("v2_structured", "物流三天没更新", client=fake)

    assert result["parsed"] == VALID
    assert result["error"] is None and result["error_type"] is None
    assert result["attempts"] == 1
    assert result["prompt_tokens"] == 100 and result["completion_tokens"] == 50
    assert result["total_tokens"] == 150
    assert result["latency_s"] >= 0
    assert result["warnings"] == []

    kwargs = fake.completions.calls[0]
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["temperature"] == cfg.TEMPERATURE == 0
    assert kwargs["model"] == cfg.DEFAULT_MODEL  # 未设置 DEEPSEEK_MODEL 时默认 deepseek-flash
    assert kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    # v2 带 few-shot：1 条 system + 10 条示例消息（5 组 user/assistant）+ 1 条用户工单
    from src import prompts

    assert len(kwargs["messages"]) == 1 + len(prompts.FEW_SHOT_EXAMPLES_V2) + 1 == 12
    assert kwargs["messages"][-1]["role"] == "user" and "物流三天没更新" in kwargs["messages"][-1]["content"]


def test_call_llm_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setattr(cfg, "RETRY_BACKOFF_SECONDS", 0.0)  # 避免测试真的 sleep
    fake = FakeClient([FakeStatusError(429, "rate limit"), make_response(json.dumps(VALID, ensure_ascii=False))])
    result = ai_client.call_llm("v1_basic", "测试工单", client=fake)
    assert result["parsed"] == VALID
    assert result["attempts"] == 2
    assert result["error_type"] is None


def test_call_llm_does_not_retry_on_401_and_sanitizes_key(monkeypatch):
    monkeypatch.setattr(cfg, "RETRY_BACKOFF_SECONDS", 0.0)
    fake = FakeClient([FakeStatusError(401, "invalid key sk-testsecret123456789")])
    result = ai_client.call_llm("v1_basic", "测试工单", client=fake)
    assert result["parsed"] is None
    assert result["error_type"] == "api"
    assert result["attempts"] == 1
    assert "sk-testsecret123456789" not in result["error"]
    assert "sk-***" in result["error"]


def test_call_llm_empty_or_broken_json_marks_parse_failure():
    fake_empty = FakeClient([make_response("")])
    r1 = ai_client.call_llm("v1_basic", "测试", client=fake_empty)
    assert r1["parsed"] is None and r1["error_type"] == "json" and r1["attempts"] == 1

    fake_bad = FakeClient([make_response("not a json")])
    r2 = ai_client.call_llm("v1_basic", "测试", client=fake_bad)
    assert r2["parsed"] is None and r2["error_type"] == "json"
    assert "JSON" in r2["error"]


def test_call_llm_schema_error_is_reported():
    broken = {"intent": "物流配送", "sentiment": "不满"}  # 缺字段
    fake = FakeClient([make_response(json.dumps(broken, ensure_ascii=False))])
    result = ai_client.call_llm("v1_basic", "测试", client=fake)
    assert result["parsed"] is None
    assert result["error_type"] == "schema"
    assert "缺少字段" in result["error"]


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(ai_client, "get_api_key", lambda: (None, "未配置"))
    try:
        ai_client.call_llm("v1_basic", "测试")
    except ai_client.MissingAPIKeyError:
        pass
    else:  # pragma: no cover
        raise AssertionError("没有 API key 时应抛出 MissingAPIKeyError")
