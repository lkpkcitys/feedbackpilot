"""合成数据生成测试：规模、切分、标签合法性、规则一致性、可复现性。"""
from __future__ import annotations

import pandas as pd

from src import config as cfg
from src.generate_data import generate_data, rule_needs_human


def test_generate_data_shape_and_columns():
    df = generate_data(cfg.SEED)
    assert len(df) == cfg.N_TOTAL == 500
    assert list(df.columns) == [
        "ticket_id", "text", "channel", "split",
        "gold_intent", "gold_sentiment", "gold_urgency", "gold_needs_human",
    ]
    assert df["ticket_id"].is_unique
    assert list(df["ticket_id"]) == [f"T{i:03d}" for i in range(1, 501)]
    assert df["text"].notna().all() and (df["text"].str.len() >= 8).all()
    assert df["text"].nunique() == 500  # 无重复文本


def test_generate_data_splits_are_stratified():
    df = generate_data(cfg.SEED)
    assert (df["split"] == "dev").sum() == 400
    assert (df["split"] == "test").sum() == 100
    dev_counts = df[df["split"] == "dev"]["gold_intent"].value_counts()
    test_counts = df[df["split"] == "test"]["gold_intent"].value_counts()
    assert set(dev_counts.index) == set(cfg.INTENTS)
    assert set(test_counts.index) == set(cfg.INTENTS)
    # 每类 intent：dev 恰好 50 条；test 为 12 或 13 条，覆盖全部 8 类
    assert (dev_counts.reindex(cfg.INTENTS) == 50).all()
    test_counts = test_counts.reindex(cfg.INTENTS).fillna(0).astype(int)
    assert ((test_counts >= 12) & (test_counts <= 13)).all()
    assert test_counts.sum() == 100


def test_labels_are_in_allowed_sets():
    df = generate_data(cfg.SEED)
    assert set(df["gold_intent"]).issubset(set(cfg.INTENTS))
    assert set(df["gold_sentiment"]).issubset(set(cfg.SENTIMENTS))
    assert set(df["gold_urgency"]).issubset(set(cfg.URGENCIES))
    assert set(df["gold_needs_human"]).issubset(set(cfg.NEEDS_HUMAN))
    assert set(df["channel"]).issubset(set(cfg.CHANNELS))
    assert set(df["split"]).issubset({"dev", "test"})
    # 每个标签都应该在 500 条里出现过（否则说明数据覆盖不足）
    assert set(df["gold_urgency"]) == set(cfg.URGENCIES)
    assert set(df["gold_sentiment"]) == set(cfg.SENTIMENTS)


def test_gold_needs_human_matches_rule_function():
    df = generate_data(cfg.SEED)
    for row in df.itertuples(index=False):
        assert rule_needs_human(row.text, row.gold_urgency) == row.gold_needs_human, row.ticket_id
    # 规则函数的关键分支各有覆盖
    assert rule_needs_human("今天必须拿到，等不了", "高") == "是"  # R1
    assert rule_needs_human("我要投诉到12315", "中") == "是"  # R2
    assert rule_needs_human("用了以后皮肤过敏", "中") == "是"  # R3
    assert rule_needs_human("账号被盗了", "中") == "是"  # R4
    assert rule_needs_human("麻烦转人工客服", "中") == "是"  # R5
    assert rule_needs_human("799元的退款商家一直不退", "中") == "是"  # R6
    assert rule_needs_human("已经第三次来问了，至今没解决", "中") == "是"  # R7
    assert rule_needs_human("请问大概几天能到，不着急", "低") == "否"


def test_generate_data_is_reproducible_and_matches_saved_csv():
    df1 = generate_data(cfg.SEED)
    df2 = generate_data(cfg.SEED)
    pd.testing.assert_frame_equal(df1, df2)
    df_other = generate_data(cfg.SEED + 1)
    assert not df1["text"].equals(df_other["text"])

    saved = pd.read_csv(cfg.TICKETS_CSV)
    pd.testing.assert_frame_equal(saved, df1)
