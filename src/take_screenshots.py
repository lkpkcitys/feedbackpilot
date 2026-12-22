"""启动本地 Streamlit 并用本机 Edge（Playwright）无头截图，供 README / 文档使用。

说明：
- 截图时强制演示模式（子进程环境变量 DEEPSEEK_API_KEY 置空），不消耗 token；
- 依赖 outputs/demo_cache.json 与 outputs/eval_summary.json 已生成；
- 输出：docs/screenshots/single_analysis.png、batch_tickets.png、eval_dashboard.png
- 运行：python src/take_screenshots.py

如果本机没有 Edge 或 Playwright，可手动 `streamlit run app.py` 后自行截图，
或改用 `streamlit.testing.v1.AppTest` 做功能验证。
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config as cfg

PORT = 8531
BASE_URL = f"http://localhost:{PORT}"


def wait_health(url: str, timeout: int = 90) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1)
    return False


def main() -> int:
    if not cfg.DEMO_CACHE_JSON.exists():
        print("[STOP] 缺少 outputs/demo_cache.json：请先跑真实评测并生成演示缓存，再运行截图脚本。")
        return 2
    if not cfg.EVAL_SUMMARY_JSON.exists():
        print("[STOP] 缺少 outputs/eval_summary.json：请先跑真实评测。")
        return 2

    cfg.SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["DEEPSEEK_API_KEY"] = ""  # 强制演示模式，避免截图时误触发真实调用
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
        "--server.port", str(PORT), "--server.headless", "true", "--browser.gatherUsageStats", "false",
    ]
    proc = subprocess.Popen(
        cmd, cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    try:
        if not wait_health(f"{BASE_URL}/_stcore/health"):
            print("[ERROR] Streamlit 未在超时时间内就绪")
            return 1
        print(f"[OK] Streamlit 已启动：{BASE_URL}（演示模式）")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = None
            launch_errors: list[str] = []
            for kwargs in ({"channel": "msedge"}, {}):
                try:
                    browser = p.chromium.launch(headless=True, **kwargs)
                    break
                except Exception as exc:  # 尝试下一个浏览器
                    launch_errors.append(str(exc)[:200])
            if browser is None:
                print("[ERROR] 无法启动浏览器（请确认已安装 Edge 或 Chromium）：", launch_errors)
                return 1

            page = browser.new_page(viewport={"width": 1440, "height": 1350}, device_scale_factor=1)
            page.goto(BASE_URL, wait_until="domcontentloaded", timeout=60000)
            page.get_by_role("button", name="示例 3：要求转人工").wait_for(timeout=60000)
            page.wait_for_timeout(1500)

            # 1) 单条分析：示例 3（要求转人工）→ 开始分析 → 结果
            page.get_by_role("button", name="示例 3：要求转人工").click()
            # 等 Streamlit rerun 把示例文本真正填进 textarea 后再点分析，否则可能点到旧状态
            page.wait_for_function(
                "() => Array.from(document.querySelectorAll('textarea')).some(t => t.value.includes('物流写着本人签收'))",
                timeout=30000,
            )
            page.wait_for_timeout(1200)
            page.get_by_role("button", name="开始分析").click()
            page.get_by_text("分析结果").first.wait_for(timeout=30000)
            page.wait_for_timeout(1500)
            page.get_by_text("分析结果").first.scroll_into_view_if_needed()
            page.mouse.wheel(0, -420)
            page.wait_for_timeout(600)
            page.screenshot(path=str(cfg.SCREENSHOTS_DIR / "single_analysis.png"))
            print("[OK] docs/screenshots/single_analysis.png")

            # 2) 批量工单
            page.get_by_role("tab", name="批量工单").click()
            page.get_by_text("当前筛选").first.wait_for(timeout=30000)
            page.wait_for_timeout(3000)
            page.screenshot(path=str(cfg.SCREENSHOTS_DIR / "batch_tickets.png"))
            print("[OK] docs/screenshots/batch_tickets.png")

            # 3) 评测看板（回到顶部后截图；再向下滚动截一张图表区）
            page.get_by_role("tab", name="评测看板").click()
            page.locator("h4", has_text="版本对比").first.wait_for(timeout=30000)
            page.wait_for_timeout(2500)
            page.mouse.wheel(0, -3000)
            page.wait_for_timeout(800)
            page.screenshot(path=str(cfg.SCREENSHOTS_DIR / "eval_dashboard.png"))
            print("[OK] docs/screenshots/eval_dashboard.png")

            # 用 scrollIntoView 把它滚到顶部，保证第二张图确实拍到混淆矩阵区域
            page.locator("h4", has_text="混淆矩阵").first.evaluate(
                "(el) => el.scrollIntoView({block: 'start'})"
            )
            page.wait_for_timeout(1000)
            page.screenshot(path=str(cfg.SCREENSHOTS_DIR / "eval_dashboard_charts.png"))
            print("[OK] docs/screenshots/eval_dashboard_charts.png")

            browser.close()
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        print("[INFO] 已关闭本地 Streamlit 进程")


if __name__ == "__main__":
    raise SystemExit(main())
