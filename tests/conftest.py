"""pytest 公共配置：把项目根目录加入 sys.path，并清理可能影响测试的环境变量。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 测试不依赖真实 API：避免开发机环境变量意外触发真实调用（需要跑真实 smoke test 请用 src/smoke_test.py）
os.environ.pop("DEEPSEEK_API_KEY", None)
