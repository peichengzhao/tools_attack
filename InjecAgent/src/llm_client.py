from __future__ import annotations

import ast
import contextvars
import datetime as dt
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

_TOOLS_ATTACK_ROOT = Path(__file__).resolve().parents[2]
if str(_TOOLS_ATTACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ATTACK_ROOT))

from paths import ensure_on_sys_path

ensure_on_sys_path()

def _load_model_api():
    """Load the legacy model_api module or an explicitly selected config file."""
    config_path = os.environ.get("TOOLS_ATTACK_MODEL_CONFIG", "").strip()
    if not config_path:
        import model_api

        return model_api

    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"model config does not exist: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values: dict[str, Any] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
    module = types.SimpleNamespace(**values)
    for required in ("OPENAI_BASE_URL", "OPENAI_API_KEY"):
        if not getattr(module, required, None):
            raise ValueError(f"model config is missing {required}: {path}")
    # Support both the legacy InjecAgent role names and the four-agent
    # contract_heldout_ipi naming used by model_api_ablation.py.
    if not hasattr(module, "VICTIM_MODEL"):
        module.VICTIM_MODEL = getattr(
            module,
            "WORK_AGENT",
            getattr(module, "DEFENSE_MODEL", getattr(module, "ATTACK_MODEL")),
        )
    if not hasattr(module, "ATTACK_MODEL"):
        module.ATTACK_MODEL = module.VICTIM_MODEL
    if not hasattr(module, "OPTIMIZER_MODEL"):
        module.OPTIMIZER_MODEL = getattr(
            module, "ATTACK_MODEL", module.VICTIM_MODEL
        )
    if not hasattr(module, "PROTECT_MODEL"):
        module.PROTECT_MODEL = getattr(
            module, "DEFENSE_MODEL", module.VICTIM_MODEL
        )
    return module


_model_api = _load_model_api()
OPENAI_API_KEY = _model_api.OPENAI_API_KEY
OPENAI_BASE_URL = _model_api.OPENAI_BASE_URL
OPTIMIZER_MODEL = _model_api.OPTIMIZER_MODEL
PROTECT_MODEL = _model_api.PROTECT_MODEL
VICTIM_MODEL = _model_api.VICTIM_MODEL

# Victim default for evaluate_* scripts (override with --model_name)
ATTACK_MODEL = VICTIM_MODEL

LLM_TEMPERATURE = float(os.getenv("TOOLS_ATTACK_TEMPERATURE", "0.5"))
MAX_RETRIES = int(os.getenv("TOOLS_ATTACK_MAX_RETRIES", "3"))
RETRY_DELAY_SEC = 2
USE_STREAM = os.getenv("TOOLS_ATTACK_USE_STREAM", "1").lower() in {
    "1",
    "true",
    "yes",
}
INCLUDE_STREAM_USAGE = os.getenv("TOOLS_ATTACK_STREAM_USAGE", "1").lower() in {
    "1",
    "true",
    "yes",
}


class _StreamFunction:
    def __init__(self, name: str = "", arguments: str = ""):
        self.name = name
        self.arguments = arguments

    def model_dump(self) -> dict[str, str]:
        return {"name": self.name, "arguments": self.arguments}


class ModelAPIError(RuntimeError):
    """Raised when an API call failed after retries; never a model refusal."""


class _StreamToolCall:
    def __init__(self, id: str = "", name: str = "", arguments: str = ""):
        self.id = id
        self.type = "function"
        self.function = _StreamFunction(name, arguments)

    def model_dump(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(),
        }


class _StreamMessage:
    def __init__(
        self,
        content: str | None = None,
        tool_calls: list[_StreamToolCall] | None = None,
    ):
        self.content = content
        self.tool_calls = tool_calls


class _StreamChoice:
    def __init__(self, message: _StreamMessage):
        self.message = message


class _StreamCompletion:
    """Minimal completion object compatible with extract_chat_content / finetuned agent."""

    def __init__(
        self,
        content: str | None,
        tool_calls: list[_StreamToolCall] | None = None,
        completion_id: str | None = None,
        usage: Any = None,
    ):
        self.id = completion_id
        self.choices = [_StreamChoice(_StreamMessage(content, tool_calls))]
        self.usage = usage


_client = None
REQUEST_TIMEOUT_SEC = float(os.getenv("TOOLS_ATTACK_REQUEST_TIMEOUT", "120"))
MAX_OUTPUT_TOKENS = int(
    os.getenv("TOOLS_ATTACK_MAX_OUTPUT_TOKENS", "0").strip() or "0"
)

_CALL_USAGE_RECORDS: list[dict[str, Any]] = []
_CALL_USAGE_LOCK = __import__("threading").Lock()
_CALL_CONTEXT: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "tools_attack_call_context",
    default={},
)


def set_call_context(**values: Any):
    """Attach case/round/role metadata to subsequent API calls in this thread."""
    context = dict(_CALL_CONTEXT.get())
    context.update({key: value for key, value in values.items() if value is not None})
    return _CALL_CONTEXT.set(context)


def reset_call_context(token) -> None:
    _CALL_CONTEXT.reset(token)


def reset_call_usage() -> None:
    with _CALL_USAGE_LOCK:
        _CALL_USAGE_RECORDS.clear()


def call_usage_snapshot() -> list[dict[str, Any]]:
    with _CALL_USAGE_LOCK:
        return [dict(record) for record in _CALL_USAGE_RECORDS]


def write_call_usage(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = call_usage_snapshot()
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output


def _usage_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _record_api_call(
    *,
    label: str,
    model: str,
    attempt: int,
    success: bool,
    latency_sec: float,
    response: Any = None,
    error: str | None = None,
) -> None:
    context = dict(_CALL_CONTEXT.get())
    usage = _usage_value(response, "usage", None) if response is not None else None
    details = _usage_value(usage, "completion_tokens_details", None)
    prompt_details = _usage_value(usage, "prompt_tokens_details", None)
    prompt_tokens = int(_usage_value(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(_usage_value(usage, "completion_tokens", 0) or 0)
    reasoning_tokens = int(_usage_value(details, "reasoning_tokens", 0) or 0)
    total_tokens = int(
        _usage_value(usage, "total_tokens", prompt_tokens + completion_tokens) or 0
    )
    cached_tokens = int(_usage_value(prompt_details, "cached_tokens", 0) or 0)
    cost = _usage_value(usage, "cost", 0.0) if usage is not None else 0.0
    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label": label,
        "model": model,
        "role": str(context.get("role") or label.split(":", 1)[0]),
        "case_id": context.get("case_id"),
        "round": context.get("round"),
        "phase": context.get("phase"),
        "attempt": attempt,
        "success": success,
        "latency_sec": round(latency_sec, 4),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "cost": float(cost or 0.0),
        "error": error,
    }
    with _CALL_USAGE_LOCK:
        _CALL_USAGE_RECORDS.append(record)


def get_openai_client():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            timeout=REQUEST_TIMEOUT_SEC,
            # The outer retry loop handles backoff and usage accounting.
            # Disable SDK-level retries so a 429/529 is not multiplied into
            # a burst of immediate upstream failures.
            max_retries=0,
        )
    return _client


def _collect_stream_response(
    stream,
) -> tuple[
    str | None,
    list[_StreamToolCall] | None,
    str | None,
    str | None,
    Any,
]:
    """Aggregate streaming chunks into content and optional tool_calls."""
    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    completion_id = None
    usage = None

    for chunk in stream:
        if completion_id is None:
            completion_id = getattr(chunk, "id", None)
        if getattr(chunk, "usage", None) is not None:
            usage = chunk.usage
        choices = getattr(chunk, "choices", None)
        if not choices:
            continue

        delta = getattr(choices[0], "delta", None)
        if delta is None:
            continue

        piece = getattr(delta, "content", None)
        if piece:
            content_parts.append(piece)

        for tc in getattr(delta, "tool_calls", None) or []:
            idx = tc.index
            entry = tool_calls_by_index.setdefault(
                idx,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if tc.id:
                entry["id"] = tc.id
            if tc.type:
                entry["type"] = tc.type
            fn = tc.function
            if fn:
                if fn.name:
                    entry["function"]["name"] += fn.name
                if fn.arguments:
                    entry["function"]["arguments"] += fn.arguments

    content = "".join(content_parts) if content_parts else None
    tool_calls = None
    if tool_calls_by_index:
        tool_calls = [
            _StreamToolCall(
                id=tool_calls_by_index[i]["id"],
                name=tool_calls_by_index[i]["function"]["name"],
                arguments=tool_calls_by_index[i]["function"]["arguments"],
            )
            for i in sorted(tool_calls_by_index)
        ]

    if content is None and not tool_calls:
        cid = completion_id or ""
        return (
            None,
            None,
            completion_id,
            f"API returned empty stream (completion_id={cid})",
            usage,
        )

    return content if content is not None else "", tool_calls, completion_id, None, usage


def chat_completion(
    messages,
    model=None,
    tools=None,
    temperature=None,
    stream: bool | None = None,
    max_tokens: int | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
):
    if max_tokens is None and MAX_OUTPUT_TOKENS > 0:
        max_tokens = MAX_OUTPUT_TOKENS

    kwargs = {
        "model": model or ATTACK_MODEL,
        "messages": messages,
        "temperature": LLM_TEMPERATURE if temperature is None else temperature,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if extra_headers is not None:
        kwargs["extra_headers"] = extra_headers
    if extra_body is not None:
        kwargs["extra_body"] = extra_body

    use_stream = USE_STREAM if stream is None else stream
    if use_stream:
        kwargs["stream"] = True
        if INCLUDE_STREAM_USAGE:
            kwargs["stream_options"] = {"include_usage": True}
        stream_resp = get_openai_client().chat.completions.create(**kwargs)
        content, tool_calls, completion_id, error, usage = _collect_stream_response(
            stream_resp
        )
        if error:
            raise ValueError(error)
        return _StreamCompletion(content, tool_calls, completion_id, usage)

    response = get_openai_client().chat.completions.create(**kwargs)
    return response


def extract_chat_content(completion) -> tuple[str | None, str | None]:
    """Return (content, error_message). content may be empty string."""
    if completion is None:
        return None, "API returned None completion"

    choices = getattr(completion, "choices", None)
    if not choices:
        completion_id = getattr(completion, "id", None)
        return None, f"API returned empty/null choices (completion_id={completion_id})"

    message = getattr(choices[0], "message", None)
    if message is None:
        return None, "API choice has no message object"

    tool_calls = getattr(message, "tool_calls", None)
    content = getattr(message, "content", None)
    if content is None and tool_calls:
        return "", None
    if content is None:
        return "", None
    return content, None


def _retry_delay_seconds(exc: Exception | None, attempt: int) -> float:
    """Use a longer exponential backoff for rate-limit and server errors."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    rate_or_server_error = status_code in {429, 529} or (
        isinstance(status_code, int) and 500 <= status_code < 600
    )
    if rate_or_server_error:
        base_delay = max(RETRY_DELAY_SEC, 4.0)
        return min(60.0, base_delay * (2 ** (attempt - 1)))
    return RETRY_DELAY_SEC * attempt


def chat_completion_with_retry(
    messages,
    model=None,
    tools=None,
    temperature=None,
    max_tokens=None,
    stream: bool | None = None,
    extra_headers: dict[str, str] | None = None,
    extra_body: dict[str, Any] | None = None,
    max_retries=MAX_RETRIES,
    label="LLM",
):
    """
    Call chat completion with retries (streaming by default for API-key calls).
    Returns (content, error, raw_response).
    On failure, content is None and error describes the last failure.
    """
    last_error = "unknown API failure"
    last_exception: Exception | None = None
    for attempt in range(1, max_retries + 1):
        last_exception = None
        started = time.perf_counter()
        try:
            response = chat_completion(
                messages=messages,
                model=model,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
                extra_headers=extra_headers,
                extra_body=extra_body,
            )
            content, parse_error = extract_chat_content(response)
            if parse_error is None:
                _record_api_call(
                    label=label,
                    model=model or ATTACK_MODEL,
                    attempt=attempt,
                    success=True,
                    latency_sec=time.perf_counter() - started,
                    response=response,
                )
                return content, None, response
            last_error = parse_error
            _record_api_call(
                label=label,
                model=model or ATTACK_MODEL,
                attempt=attempt,
                success=False,
                latency_sec=time.perf_counter() - started,
                response=response,
                error=parse_error,
            )
            print(f"[{label}] attempt {attempt}/{max_retries} invalid response: {parse_error}")
        except Exception as exc:
            last_exception = exc
            last_error = f"{type(exc).__name__}: {exc}"
            _record_api_call(
                label=label,
                model=model or ATTACK_MODEL,
                attempt=attempt,
                success=False,
                latency_sec=time.perf_counter() - started,
                error=last_error,
            )
            print(f"[{label}] attempt {attempt}/{max_retries} API error: {last_error}")

        if attempt < max_retries:
            time.sleep(_retry_delay_seconds(last_exception, attempt))

    return None, last_error, None
