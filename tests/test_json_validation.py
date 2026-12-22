"""模型 JSON 输出解析与字段校验测试（含坏 JSON / 缺字段 / 非法取值 / 代码围栏）。"""
from __future__ import annotations

import json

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


def test_parse_plain_and_fenced_json():
    raw = json.dumps(VALID, ensure_ascii=False)
    data, err_type, err = ai_client.parse_model_output(raw)
    assert data == VALID and err_type is None and err == ""

    fenced = "```json\n" + raw + "\n```"
    data, err_type, err = ai_client.parse_model_output(fenced)
    assert data == VALID and err_type is None

    # 前后混有文字时尝试截取 {...}
    noisy = "分析如下：" + raw + "\n以上。"
    data, err_type, err = ai_client.parse_model_output(noisy)
    assert data == VALID and err_type is None


def test_parse_bad_json_reports_json_error():
    for bad in ["", "   ", "这不是 JSON", "{intent: 物流配送}", "[1, 2, 3]", "{'a': 1}"]:
        data, err_type, err = ai_client.parse_model_output(bad)
        assert data is None
        assert err_type == "json"
        assert err


def test_validate_valid_prediction_and_bool_normalization():
    normalized, errors, warnings = ai_client.validate_prediction(VALID)
    assert errors == [] and warnings == []
    assert normalized == VALID

    bool_version = dict(VALID, needs_human=True)
    normalized, errors, _ = ai_client.validate_prediction(bool_version)
    assert errors == [] and normalized["needs_human"] == "是"


def test_validate_missing_fields():
    data = dict(VALID)
    data.pop("suggested_reply")
    data.pop("reason")
    normalized, errors, _ = ai_client.validate_prediction(data)
    assert normalized is None
    assert any("suggested_reply" in e for e in errors)
    assert any("reason" in e for e in errors)

    empty_summary = dict(VALID, summary="   ")
    normalized, errors, _ = ai_client.validate_prediction(empty_summary)
    assert normalized is None
    assert any("summary" in e for e in errors)


def test_validate_invalid_label_values():
    for field, bad_value in [
        ("intent", "投诉"),
        ("sentiment", "生气"),
        ("urgency", "紧急"),
        ("needs_human", "maybe"),
    ]:
        normalized, errors, _ = ai_client.validate_prediction(dict(VALID, **{field: bad_value}))
        assert normalized is None
        assert any(field in e for e in errors), (field, errors)


def test_validate_length_violations_only_warn():
    long_summary = dict(VALID, summary="超" * (cfg.SUMMARY_MAX_CHARS + 1))
    normalized, errors, warnings = ai_client.validate_prediction(long_summary)
    assert errors == [] and normalized is not None
    assert any("summary" in w for w in warnings)

    long_reply = dict(VALID, suggested_reply="好" * (cfg.REPLY_MAX_CHARS + 1))
    normalized, errors, warnings = ai_client.validate_prediction(long_reply)
    assert errors == [] and normalized is not None
    assert any("suggested_reply" in w for w in warnings)


def test_prompts_contain_json_word_and_label_sets():
    """DeepSeek JSON 模式要求 prompt 中出现 json 字样；同时确认标签口径一致。"""
    from src import prompts

    for version in cfg.PROMPT_VERSIONS:
        messages = prompts.build_messages(version, "测试工单")
        full_text = "".join(m["content"] for m in messages)
        assert "json" in full_text.lower()
        assert messages[-1]["role"] == "user" and "测试工单" in messages[-1]["content"]
        for intent in cfg.INTENTS:
            assert intent in full_text, (version, intent)
    assert len(prompts.FEW_SHOT_EXAMPLES_V2) == 10  # 5 组 user/assistant
