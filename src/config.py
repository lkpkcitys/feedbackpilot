"""FeedbackPilot 全局配置：路径、模型、标签集合、成本单价。

所有脚本和 App 都从这里读取配置，改一处即可全局生效。
注意：这里不放任何密钥，密钥只在环境变量 / .env / st.secrets 里读取。
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = ROOT / "reports"
DOCS_DIR = ROOT / "docs"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"

TICKETS_CSV = DATA_DIR / "tickets.csv"
DATA_DICTIONARY_MD = DATA_DIR / "data_dictionary.md"
EVAL_SUMMARY_JSON = OUTPUTS_DIR / "eval_summary.json"
EVAL_RESULTS_CSV = OUTPUTS_DIR / "eval_results.csv"
ERROR_CASES_MD = OUTPUTS_DIR / "error_cases_v2.md"
DEMO_CACHE_JSON = OUTPUTS_DIR / "demo_cache.json"
DOTENV_PATH = ROOT / ".env"

# ---------------------------------------------------------------------------
# 大模型（DeepSeek，OpenAI 兼容接口）
# ---------------------------------------------------------------------------
DEEPSEEK_BASE_URL = "https://api.deepseek.com"  # 官方 OpenAI 兼容地址（不要带 /v1）
DEFAULT_MODEL = "deepseek-flash"  # DeepSeek 官方模型名，可用环境变量 DEEPSEEK_MODEL 覆盖
MODEL = os.getenv("DEEPSEEK_MODEL", "").strip() or DEFAULT_MODEL
REQUEST_TIMEOUT_SECONDS = 60  # 单次请求超时（秒）
MAX_RETRIES = 3  # 429 / 5xx / 网络错误时的最大重试次数（含首次）
RETRY_BACKOFF_SECONDS = 2.0  # 重试退避基数（秒），指数退避
TEMPERATURE = 0  # 评测要求可复现，温度设为 0
DISABLE_THINKING = True  # deepseek-flash 默认开启 thinking，本任务只需分类+短文本，关闭更省更快
MAX_OUTPUT_TOKENS = 900  # 给 JSON 输出留足空间，避免被截断
ENV_KEY_NAME = "DEEPSEEK_API_KEY"

# ---------------------------------------------------------------------------
# 标签集合（与数据字典、Prompt、校验逻辑保持一致）
# ---------------------------------------------------------------------------
INTENTS = ["物流配送", "商品质量", "退换退款", "价格优惠", "发票报销", "支付账号", "售前咨询", "其他"]
SENTIMENTS = ["满意", "中性", "不满", "愤怒"]
URGENCIES = ["低", "中", "高"]
NEEDS_HUMAN = ["是", "否"]
REQUIRED_FIELDS = ["intent", "sentiment", "urgency", "needs_human", "summary", "suggested_reply", "reason"]

SUMMARY_MAX_CHARS = 25  # summary 最多 25 个字符（含标点，按字符数校验）
REPLY_MAX_CHARS = 100  # suggested_reply 最多 100 个字符（含标点，按字符数校验）

# ---------------------------------------------------------------------------
# 合成数据参数
# ---------------------------------------------------------------------------
SEED = 42
N_TOTAL = 500
N_TEST = 100
N_DEV = 400
CHANNELS = ["在线客服", "商品评价", "工单"]

# ---------------------------------------------------------------------------
# 评测版本
# ---------------------------------------------------------------------------
PROMPT_VERSIONS = ["v1_basic", "v2_structured"]  # 使用大模型的 Prompt 版本
EVAL_VERSIONS = ["baseline", "v1_basic", "v2_structured"]
VERSION_FILES = {
    "baseline": OUTPUTS_DIR / "eval_baseline.csv",
    "v1_basic": OUTPUTS_DIR / "eval_v1.csv",
    "v2_structured": OUTPUTS_DIR / "eval_v2.csv",
}
VERSION_DISPLAY = {
    "baseline": "baseline（关键词/正则规则）",
    "v1_basic": "v1_basic（zero-shot Prompt）",
    "v2_structured": "v2_structured（结构化 Prompt + few-shot）",
}

# ---------------------------------------------------------------------------
# 成本估算单价（美元 / 每百万 tokens）
# 来源：DeepSeek 官方定价页 https://api-docs.deepseek.com/quick_start/pricing
# 抓取日期：2026-12-22。页面型号 deepseek-flash（DeepSeek-V4.1-Flash-1214）：
#   输入（缓存未命中）高峰 $0.30 / 百万 tokens，非高峰 $0.15
#   输入（缓存命中）  高峰 $0.006 / 百万 tokens，非高峰 $0.003
#   输出              高峰 $1.20 / 百万 tokens，非高峰 $0.60
# 说明：为保守（不低估成本），统一按「高峰 + 缓存未命中」价格估算；
#       这是估算，不是真实账单。DeepSeek 可能调价，以官方页面为准。
# ---------------------------------------------------------------------------
PRICE_SOURCE_URL = "https://api-docs.deepseek.com/quick_start/pricing"
PRICE_SOURCE_DATE = "2026-12-22"
PRICE_INPUT_USD_PER_1M = 0.30  # 高峰、缓存未命中
PRICE_OUTPUT_USD_PER_1M = 1.20  # 高峰
USD_TO_CNY = 7.2  # 仅用于把美元估算换算成人民币展示，汇率为近似值

# ---------------------------------------------------------------------------
# 公网演示的每日 API 预算护栏（仅 app.py 的实时调用使用，离线评测不经过）
# 这是个人用量限制，不写入 README / 简历；按北京时间自然日重置。
# 开关：True = 启用每日预算限制；False = 关闭限制（实时调用直接放行）
# ---------------------------------------------------------------------------
DAILY_BUDGET_ENABLED = True
DAILY_BUDGET_CNY = 1.0
BUDGET_RESERVE_PER_CALL_CNY = 0.05
BUDGET_LEDGER_PATH = ROOT / ".runtime" / "daily_budget.json"
MAX_INPUT_CHARS = 2000

# ---------------------------------------------------------------------------
# 演示模式示例工单（从 test 集中挑选，真实 v2 结果会写入 outputs/demo_cache.json）
# 具体 ID 在数据生成后确定，见 DEMO_TICKET_IDS
# ---------------------------------------------------------------------------
DEMO_TICKET_IDS: list[str] = ["T496", "T394", "T306"]  # 生成数据后填 3 个 test 集 ticket_id
