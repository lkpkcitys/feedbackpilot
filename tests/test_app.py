"""Streamlit App 测试：用 AppTest 检查 app.py 能加载、三个 Tab 存在、演示模式行为正确（不调用真实 API）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from src import ai_client, config as cfg

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def no_api_key(monkeypatch):
    """强制进入演示模式，避免开发机 .env 里的 key 让测试触发真实 API 调用。"""
    monkeypatch.setattr(ai_client, "get_api_key", lambda: (None, "未配置"))
    monkeypatch.setattr(ai_client, "has_api_key", lambda: False)


def test_app_loads_with_three_tabs_without_exception(no_api_key):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    tab_labels = [t.label for t in at.tabs]
    assert any("单条分析" in label for label in tab_labels)
    assert any("批量工单" in label for label in tab_labels)
    assert any("评测看板" in label for label in tab_labels)
    button_labels = [b.label for b in at.button]
    assert "开始分析" in button_labels
    # 无 key → 页面顶部应显示演示模式提示
    hero_text = " ".join(m.value for m in at.markdown)
    assert "演示模式" in hero_text


def test_demo_mode_rejects_new_input_honestly(no_api_key):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    at.text_area(key="ticket_input").set_value("这是一条全新的、不在缓存里的测试工单，请告诉我怎么处理").run()
    analyse_btn = [b for b in at.button if b.label == "开始分析"][0]
    analyse_btn.click().run()

    assert len(at.exception) == 0, [e.value for e in at.exception]
    warnings = " ".join(w.value for w in at.warning)
    assert "实时分析需要配置 DeepSeek API key" in warnings
    assert "不会把其他输入伪装成模型分析" in warnings


def test_demo_mode_shows_cached_result_for_example(no_api_key):
    if not cfg.DEMO_CACHE_JSON.exists():
        pytest.skip("outputs/demo_cache.json 尚未生成（需要真实 API 评测后生成）")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP_FILE, default_timeout=90).run()
    example_btn = [b for b in at.button if b.label.startswith("示例 1")][0]
    example_btn.click().run()
    analyse_btn = [b for b in at.button if b.label == "开始分析"][0]
    analyse_btn.click().run()

    assert len(at.exception) == 0, [e.value for e in at.exception]
    assert len(at.warning) == 0, [w.value for w in at.warning]
    markdown_text = " ".join(m.value for m in at.markdown)
    assert "分析结果" in markdown_text
    # 来源说明用 st.caption 渲染（不是 st.markdown）
    caption_text = " ".join(c.value for c in at.caption)
    assert "演示模式（预生成缓存" in caption_text
    # 评测看板应能读到真实的 eval_summary.json
    assert len(at.selectbox) >= 1
