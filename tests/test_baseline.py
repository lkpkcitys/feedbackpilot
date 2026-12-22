"""baseline 规则基线测试（不依赖 API）。"""
from __future__ import annotations

import json

from src import baseline, config as cfg

REQUIRED = set(cfg.REQUIRED_FIELDS)


def _assert_valid_output(pred: dict):
    assert REQUIRED.issubset(pred.keys())
    assert pred["intent"] in cfg.INTENTS
    assert pred["sentiment"] in cfg.SENTIMENTS
    assert pred["urgency"] in cfg.URGENCIES
    assert pred["needs_human"] in cfg.NEEDS_HUMAN
    assert 0 < len(pred["summary"]) <= cfg.SUMMARY_MAX_CHARS
    assert 0 < len(pred["suggested_reply"]) <= cfg.REPLY_MAX_CHARS
    assert isinstance(pred["reason"], str) and pred["reason"]
    json.dumps(pred, ensure_ascii=False)  # 可序列化


def test_baseline_outputs_are_valid_on_samples():
    samples = [
        "急！买的耳机用了两天就坏了，我要投诉12315，麻烦尽快处理！",
        "物流很快，保温杯昨天下单今天就到了，谢谢。",
        "请问运动鞋有没有大一号的，什么材质？",
        "退款申请提交3天了还没到账",
        "899元的手机壳退货商家已签收，退款一直不退，拖了6天。",
        "发票抬头开错了，能重新开一张吗？",
        "账号被盗了，有人用我的账号下了好几单。",
        "会员积分怎么兑换，在哪里看？",
    ]
    for text in samples:
        _assert_valid_output(baseline.predict_ticket(text))


def test_baseline_keyword_decisions():
    angry = baseline.predict_ticket("急！买的耳机用了两天就坏了，我要投诉12315，麻烦尽快处理！")
    assert angry["intent"] == "商品质量"
    assert angry["sentiment"] == "愤怒"
    assert angry["urgency"] == "高"
    assert angry["needs_human"] == "是"

    happy = baseline.predict_ticket("物流很快，保温杯昨天下单今天就到了，谢谢。")
    assert happy["intent"] == "物流配送"
    assert happy["sentiment"] == "满意"
    assert happy["urgency"] == "低"
    assert happy["needs_human"] == "否"

    presale = baseline.predict_ticket("请问运动鞋有没有大一号的，什么材质？")
    assert presale["intent"] == "售前咨询"
    assert presale["sentiment"] == "中性"
    assert presale["urgency"] == "低"

    large_dispute = baseline.predict_ticket("899元的手机壳退货商家已签收，退款一直不退，拖了6天。")
    assert large_dispute["intent"] == "退换退款"
    assert large_dispute["needs_human"] == "是"  # 大额退款纠纷 / 风险关键词

    payment_security = baseline.predict_ticket("账号被盗了，有人用我的账号下了好几单。")
    assert payment_security["intent"] == "支付账号"
    assert payment_security["needs_human"] == "是"


def test_baseline_uses_primary_segment_for_mixed_requests():
    # 主诉求是物流，末尾顺带问发票：基线只看主句，不应被发票带偏
    text = "物流很快，保温杯昨天下单今天就到了，谢谢。另外想问下发票怎么开？"
    assert baseline._primary_segment(text).find("发票") == -1
    assert baseline.predict_ticket(text)["intent"] == "物流配送"


def test_baseline_handles_typos_without_crashing():
    pred = baseline.predict_ticket("客福你好，退宽一直没到账，快弟也查不到，麻烦看下")
    _assert_valid_output(pred)
    assert pred["intent"] in ("退换退款", "物流配送")
