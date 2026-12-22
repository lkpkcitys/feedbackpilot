"""DeepSeek（OpenAI 兼容接口）调用封装。

职责：
1) 读取 API key：st.secrets -> 系统环境变量 -> 项目根目录 .env（python-dotenv）。
   **任何地方都不打印、不返回、不记录 key 本身**（只返回来源名称，如 "st.secrets"/"环境变量"/".env"）。
2) 发送请求：响应格式 response_format={"type": "json_object"}，temperature=0，
   关闭 deepseek thinking 模式（extra_body={"thinking": {"type": "disabled"}}），带超时。
3) 429 / 5xx / 网络超时：指数退避重试（最多 cfg.MAX_RETRIES 次）；其他 4xx 不重试。
4) 解析与校验：去掉 ```json 代码围栏 → json.loads → 校验必需字段、枚举取值、布尔归一化，
   同时检查 summary / suggested_reply 长度（超长只记 warning，不篡改模型原文）。
5) 记录每次调用：耗时、输入/输出 token、是否解析失败、错误信息（已脱敏）。

结果 dict 字段：
    parsed: dict | None          校验通过后的 7 字段结果
    raw_text: str                模型原始文本（失败时为空或原始响应）
    error: str | None            错误信息（已脱敏，不含 key）
    error_type: None|"api"|"json"|"schema"
    latency_s: float             最后一次请求耗时（秒）
    prompt_tokens / completion_tokens / total_tokens: int | None
    model: str                   实际请求的模型名
    attempts: int                请求次数（含重试）
    warnings: list[str]          字段长度等非致命问题
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from src import config as cfg

try:  # openai 只在真正调用时必需；导入失败时给出清晰错误
    import openai
    from openai import OpenAI
except Exception:  # pragma: no cover - 本机已安装 openai
    openai = None  # type: ignore[assignment]
    OpenAI = None  # type: ignore[assignment]


class MissingAPIKeyError(RuntimeError):
    """没有配置 DeepSeek API key 时抛出。"""


# ---------------------------------------------------------------------------
# 1) 密钥与模型名读取（只在服务端，绝不打印 key）
# ---------------------------------------------------------------------------
def _read_streamlit_secret(name: str) -> str | None:
    """尝试从 st.secrets 读取（不在 Streamlit 运行时或没配置时返回 None，不报错）。"""
    try:
        import streamlit as st  # 延迟导入，避免评测脚本依赖 streamlit
        try:
            value = st.secrets.get(name)  # type: ignore[union-attr]
        except Exception:
            return None
        if value is None:
            return None
        value = str(value).strip()
        return value or None
    except Exception:
        return None


def get_api_key() -> tuple[str | None, str]:
    """按优先级读取 API key，返回 (key, 来源)。来源只用于展示，不是 key 本身。"""
    # 1) Streamlit secrets（本地 .streamlit/secrets.toml 或 Streamlit Cloud Secrets）
    key = _read_streamlit_secret(cfg.ENV_KEY_NAME)
    if key:
        return key, "st.secrets"
    # 2) 系统环境变量
    key = os.getenv(cfg.ENV_KEY_NAME, "").strip()
    if key:
        return key, "环境变量"
    # 3) 项目根目录 .env
    try:
        from dotenv import load_dotenv
        if cfg.DOTENV_PATH.exists():
            load_dotenv(cfg.DOTENV_PATH, override=False)
            key = os.getenv(cfg.ENV_KEY_NAME, "").strip()
            if key:
                return key, ".env"
    except Exception:
        pass
    return None, "未配置"


def has_api_key() -> bool:
    """当前环境是否配置了 API key（不暴露 key）。"""
    key, _ = get_api_key()
    return bool(key)


def get_model_name() -> str:
    """模型名：环境变量 > st.secrets > 默认值 deepseek-flash。"""
    env_model = os.getenv("DEEPSEEK_MODEL", "").strip()
    if env_model:
        return env_model
    secret_model = _read_streamlit_secret("DEEPSEEK_MODEL")
    if secret_model:
        return secret_model
    return cfg.DEFAULT_MODEL


def _sanitize(message: str, key: str | None) -> str:
    """脱敏：确保错误信息里绝不会出现 API key 原文。"""
    text = str(message)
    if key:
        text = text.replace(key, "***")
    # 额外兜底：任何形如 sk-xxxx 的串都打码
    text = re.sub(r"sk-[A-Za-z0-9_\-]{6,}", "sk-***", text)
    return text[:500]
# ---------------------------------------------------------------------------
# 2) JSON 解析与字段校验（评测和单测都复用）
# ---------------------------------------------------------------------------
def strip_code_fences(raw: str) -> str:
    """去掉 markdown 代码围栏；若前后混有多余文字，截取第一个 { 到最后一个 }。"""
    text = (raw or "").strip()
    fence = re.match(r"^```(?:json|JSON)?\s*(.*?)\s*```$", text, flags=re.S)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


def parse_model_output(raw: str) -> tuple[dict | None, str | None, str]:
    """把模型文本解析成 dict。

    返回 (data, error_type, error_message)：
    - 成功：(dict, None, "")
    - 失败：(None, "json", 原因)
    """
    if raw is None or not str(raw).strip():
        return None, "json", "模型返回空内容"
    cleaned = strip_code_fences(str(raw))
    try:
        data = json.loads(cleaned)
    except Exception as exc:  # JSON 语法错误
        return None, "json", f"JSON 解析失败：{exc}"
    if not isinstance(data, dict):
        return None, "json", "JSON 顶层不是对象"
    return data, None, ""


def _normalize_bool_label(value: Any) -> str | None:
    """把常见的布尔/中文写法归一成「是」/「否」，无法识别返回 None。"""
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("是", "true", "yes", "y", "1"):
            return "是"
        if v in ("否", "false", "no", "n", "0"):
            return "否"
    return None


def validate_prediction(data: dict) -> tuple[dict | None, list[str], list[str]]:
    """校验模型 JSON 的字段与取值。

    返回 (normalized, errors, warnings)：
    - normalized 为 7 个字段的干净 dict（needs_human 归一化为 是/否）；
    - errors 非空表示 schema 校验失败（评测时记为 schema error，预测按无效处理）；
    - warnings 记录长度超限等非致命问题（不修改模型原文）。
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(data, dict):
        return None, ["输出不是 JSON 对象"], warnings

    for field in cfg.REQUIRED_FIELDS:
        if field not in data:
            errors.append(f"缺少字段：{field}")
        elif data[field] is None or str(data[field]).strip() == "":
            errors.append(f"字段为空：{field}")

    normalized: dict[str, str] = {}
    for field in ("intent", "sentiment", "urgency", "summary", "suggested_reply", "reason"):
        if field in data and data[field] is not None:
            normalized[field] = str(data[field]).strip()

    # needs_human 单独处理（兼容布尔值）
    if "needs_human" in data:
        nh = _normalize_bool_label(data["needs_human"])
        if nh is None:
            errors.append(f"needs_human 取值非法：{data['needs_human']!r}")
        else:
            normalized["needs_human"] = nh

    # 枚举取值校验
    allowed = {
        "intent": cfg.INTENTS,
        "sentiment": cfg.SENTIMENTS,
        "urgency": cfg.URGENCIES,
        "needs_human": cfg.NEEDS_HUMAN,
    }
    for field, options in allowed.items():
        if field in normalized and normalized[field] not in options:
            errors.append(f"{field} 取值非法：{normalized[field]!r}（允许：{'/'.join(options)}）")

    if errors:
        return None, errors, warnings

    # 长度校验（只记 warning，不改写模型输出）
    if len(normalized["summary"]) > cfg.SUMMARY_MAX_CHARS:
        warnings.append(f"summary 超过 {cfg.SUMMARY_MAX_CHARS} 字符（实际 {len(normalized['summary'])}）")
    if len(normalized["suggested_reply"]) > cfg.REPLY_MAX_CHARS:
        warnings.append(f"suggested_reply 超过 {cfg.REPLY_MAX_CHARS} 字符（实际 {len(normalized['suggested_reply'])}）")

    return normalized, [], warnings
# ---------------------------------------------------------------------------
# 3) 调用大模型（带超时、429/5xx 重试、耗时与 token 记录）
# ---------------------------------------------------------------------------
def _make_client(key: str):
    """创建 OpenAI 兼容客户端（DeepSeek base_url）。"""
    if OpenAI is None:  # pragma: no cover
        raise RuntimeError("未安装 openai 库，请先 pip install openai")
    return OpenAI(
        api_key=key,
        base_url=cfg.DEEPSEEK_BASE_URL,
        timeout=cfg.REQUEST_TIMEOUT_SECONDS,
        max_retries=0,  # 重试逻辑由本模块自己控制，便于记录 attempts
    )


def _is_retryable(exc: Exception) -> bool:
    """只有限流(429)、服务端错误(5xx)、超时和连接错误才重试。"""
    if openai is not None:
        retry_types = tuple(
            t
            for t in (
                getattr(openai, "RateLimitError", None),
                getattr(openai, "InternalServerError", None),
                getattr(openai, "APITimeoutError", None),
                getattr(openai, "APIConnectionError", None),
            )
            if isinstance(t, type)
        )
        if retry_types and isinstance(exc, retry_types):
            return True
    status = getattr(exc, "status_code", None)
    return status in (429, 500, 502, 503, 504)


def call_llm(version: str, text: str, client=None, model: str | None = None) -> dict:
    """调用 DeepSeek 完成一次结构化分析。

    参数：
        version: "v1_basic" / "v2_structured"
        text:    工单原文
        client:  可选，外部传入的 OpenAI 兼容 client（单元测试/复用连接时用）
        model:   可选，覆盖模型名
    返回：见模块 docstring 的结果 dict。绝不抛 API key 内容；未配置 key 时抛 MissingAPIKeyError。
    """
    from src.prompts import build_messages  # 延迟导入避免循环依赖

    key, _source = get_api_key()
    if not key and client is None:
        raise MissingAPIKeyError(
            f"未配置 {cfg.ENV_KEY_NAME}：请在项目根目录 .env 中填写，或在 Streamlit secrets / 环境变量中配置。"
        )
    model_name = model or get_model_name()
    messages = build_messages(version, text)

    request_kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": cfg.TEMPERATURE,
        "max_tokens": cfg.MAX_OUTPUT_TOKENS,
        "response_format": {"type": "json_object"},  # DeepSeek JSON 输出模式
    }
    if cfg.DISABLE_THINKING and model_name.startswith("deepseek"):
        # deepseek-flash 默认开启 thinking；本任务只需短 JSON，关闭后更快更省更稳定
        request_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    api_client = client or _make_client(key)  # type: ignore[arg-type]

    result: dict[str, Any] = {
        "parsed": None,
        "raw_text": "",
        "error": None,
        "error_type": None,
        "latency_s": 0.0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "model": model_name,
        "attempts": 0,
        "warnings": [],
    }

    for attempt in range(1, cfg.MAX_RETRIES + 1):
        result["attempts"] = attempt
        started = time.perf_counter()
        try:
            response = api_client.chat.completions.create(**request_kwargs)
            latency = time.perf_counter() - started
            result["latency_s"] = round(latency, 3)

            usage = getattr(response, "usage", None)
            if usage is not None:
                result["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
                result["completion_tokens"] = getattr(usage, "completion_tokens", None)
                result["total_tokens"] = getattr(usage, "total_tokens", None)

            choice = response.choices[0] if getattr(response, "choices", None) else None
            content = ""
            finish_reason = None
            if choice is not None:
                message = getattr(choice, "message", None)
                content = getattr(message, "content", None) or ""
                finish_reason = getattr(choice, "finish_reason", None)
            result["raw_text"] = content

            data, err_type, err_msg = parse_model_output(content)
            if data is None:
                result["error_type"] = err_type or "json"
                result["error"] = err_msg
                return result

            normalized, errors, warnings = validate_prediction(data)
            if normalized is None:
                result["error_type"] = "schema"
                result["error"] = "；".join(errors)
                return result

            if finish_reason == "length":
                warnings.append("模型输出可能被 max_tokens 截断（finish_reason=length）")
            result["parsed"] = normalized
            result["warnings"] = warnings
            result["error"] = None
            result["error_type"] = None
            return result

        except Exception as exc:  # noqa: BLE001 - 需要把所有 API 异常转换成结构化错误
            latency = time.perf_counter() - started
            result["latency_s"] = round(latency, 3)
            result["error_type"] = "api"
            result["error"] = _sanitize(f"{type(exc).__name__}: {exc}", key)
            if not _is_retryable(exc) or attempt >= cfg.MAX_RETRIES:
                return result
            # 指数退避：2s、4s、8s…
            time.sleep(cfg.RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1)))

    return result


