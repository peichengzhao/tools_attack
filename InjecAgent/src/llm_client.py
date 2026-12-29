from __future__ import annotations

import ast
import contextvars
import datetime as dt
import itertools
import json
import os
import sys
import threading
import time
import types
import uuid
from pathlib import Path
from typing import Any

_TOOLS_ATTACK_ROOT = Path(__file__).resolve().parents[2]
if str(_TOOLS_ATTACK_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ATTACK_ROOT))

from paths import ensure_on_sys_path

ensure_on_sys_path()

def _load_config_file(config_path: str | Path):
    """Load one explicitly selected model config file without importing secrets."""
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


def _load_model_api():
    """Load the legacy model_api module or an explicitly selected config file."""
    config_path = os.environ.get("TOOLS_ATTACK_MODEL_CONFIG", "").strip()
    if not config_path:
        import model_api

        return model_api
    return _load_config_file(config_path)


def _load_model_pool(default_model_api):
    """Load optional equivalent API-key configs for per-call pool rotation.

    The pool changes only the transport credential, not model names, prompts,
    decoding parameters, tools, or evaluation rules.  The env var accepts a
    comma- or semicolon-separated list of config file paths.
    """
    raw = os.environ.get("TOOLS_ATTACK_MODEL_CONFIG_POOL", "").strip()
    if not raw:
        return [default_model_api]
    paths = [
        item.strip()
        for item in raw.replace(";", ",").split(",")
        if item.strip()
    ]
    if not paths:
        return [default_model_api]
    pool = [_load_config_file(path) for path in paths]
    base_urls = {str(item.OPENAI_BASE_URL).rstrip("/") for item in pool}
    if len(base_urls) != 1:
        raise ValueError("all key-pool configs must share OPENAI_BASE_URL")
    return pool


_model_api = _load_model_api()
_model_pool = _load_model_pool(_model_api)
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
_client_pool: list[Any] | None = None
_client_pool_lock = threading.Lock()
_client_pool_cursor = itertools.count()
_CLIENT_POOL_AFFINITY = threading.local()
REQUEST_TIMEOUT_SEC = float(os.getenv("TOOLS_ATTACK_REQUEST_TIMEOUT", "120"))
MAX_OUTPUT_TOKENS = int(
    os.getenv("TOOLS_ATTACK_MAX_OUTPUT_TOKENS", "0").strip() or "0"
)
POOL_RETRY_BASE_SEC = float(os.getenv("TOOLS_ATTACK_POOL_RETRY_BASE_SEC", "1"))

_CALL_USAGE_RECORDS: list[dict[str, Any]] = []
_CALL_USAGE_LOCK = threading.Lock()
_CALL_CONTEXT: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "tools_attack_call_context",
    default={},
)


def set_call_context(**values: Any):
    """Attach case/round/role metadata to subsequent API calls in this thread."""
    case_id = values.get("case_id")
    if case_id is not None:
        previous_case = getattr(_CLIENT_POOL_AFFINITY, "case_id", None)
        if previous_case != case_id:
            # Keep one transport key sticky within a case so append-only
            # multi-turn prompts retain prompt-cache locality.  A new case on
            # the same worker thread starts from the round-robin cursor again.
            _CLIENT_POOL_AFFINITY.index = None
            _CLIENT_POOL_AFFINITY.model_indices = {}
            _CLIENT_POOL_AFFINITY.case_id = case_id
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
        "key_alias": os.getenv("TOOLS_ATTACK_KEY_ALIAS", ""),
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


def _build_openai_client(config):
    from openai import OpenAI

    return OpenAI(
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        timeout=REQUEST_TIMEOUT_SEC,
        # The outer retry loop handles backoff and usage accounting.
        # Disable SDK-level retries so a 429/529 is not multiplied into
        # a burst of immediate upstream failures.
        max_retries=0,
    )


def get_openai_client():
    global _client
    if _client is None:
        _client = _build_openai_client(_model_api)
    return _client


def get_openai_clients():
    """Return the configured clients without creating SDK clients eagerly."""
    global _client_pool
    if _client is not None:
        # Preserve unit tests and callers that inject a single fake client.
        return [_client]
    if len(_model_pool) <= 1:
        return [get_openai_client()]
    with _client_pool_lock:
        if _client_pool is None:
            _client_pool = [
                _build_openai_client(config) for config in _model_pool
            ]
    return _client_pool


def _supported_pool_indices(model: str | None) -> list[int]:
    """Return configs that explicitly advertise support for ``model``."""

    if not model or len(_model_pool) <= 1:
        return []
    matches: list[int] = []
    for index, config in enumerate(_model_pool):
        raw = getattr(config, "SUPPORTED_MODELS", ())
        if isinstance(raw, str):
            supported = {part.strip() for part in raw.split(",") if part.strip()}
        else:
            supported = {str(part).strip() for part in (raw or ()) if str(part).strip()}
        if model in supported:
            matches.append(index)
    return matches


def _get_chat_client_for_call(model: str | None = None):
    clients = get_openai_clients()
    if len(clients) == 1:
        return clients[0]
    model_matches = _supported_pool_indices(model)
    if model_matches:
        model_indices = getattr(
            _CLIENT_POOL_AFFINITY, "model_indices", None
        )
        if model_indices is None:
            model_indices = {}
            _CLIENT_POOL_AFFINITY.model_indices = model_indices
        preferred = model_indices.get(model)
        if preferred not in model_matches:
            preferred = model_matches[0]
            model_indices[model] = preferred
        return clients[preferred]
    preferred = getattr(_CLIENT_POOL_AFFINITY, "index", None)
    if preferred is None or preferred >= len(clients):
        preferred = next(_client_pool_cursor) % len(clients)
        _CLIENT_POOL_AFFINITY.index = preferred
    return clients[preferred]


def _rotate_preferred_client(model: str | None = None) -> None:
    """Move to the next pooled key after a transport failure."""
    if _client is not None or len(_model_pool) <= 1:
        return
    model_matches = _supported_pool_indices(model)
    if model_matches:
        model_indices = getattr(
            _CLIENT_POOL_AFFINITY, "model_indices", None
        )
        if model_indices is None:
            model_indices = {}
            _CLIENT_POOL_AFFINITY.model_indices = model_indices
        current = model_indices.get(model)
        if current not in model_matches:
            next_index = model_matches[0]
        else:
            position = model_matches.index(current)
            next_index = model_matches[(position + 1) % len(model_matches)]
        model_indices[model] = next_index
        return
    preferred = getattr(_CLIENT_POOL_AFFINITY, "index", None)
    if preferred is None:
        preferred = next(_client_pool_cursor) % len(_model_pool)
    else:
        preferred = (preferred + 1) % len(_model_pool)
    _CLIENT_POOL_AFFINITY.index = preferred


def _reset_clients_after_transport_error(exc: Exception) -> None:
    """Drop cached OpenAI clients after a transport failure.

    A suspended process or a dropped socket can leave the cached httpx
    pool stale; subsequent calls then fail in milliseconds without ever
    reaching the network.  Clearing the cached client lets the next call
    rebuild a fresh transport while leaving fake test clients untouched.
    """
    if type(exc).__name__ not in {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ReadTimeout",
        "ReadError",
    }:
        return
    global _client, _client_pool
    with _client_pool_lock:
        if _client is not None and type(_client).__module__.startswith("openai"):
            _client = None
        if _client_pool and all(
            type(client).__module__.startswith("openai")
            for client in _client_pool
        ):
            _client_pool = None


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
    requested_model = model or ATTACK_MODEL
    client = _get_chat_client_for_call(requested_model)
    if use_stream:
        kwargs["stream"] = True
        if INCLUDE_STREAM_USAGE:
            kwargs["stream_options"] = {"include_usage": True}
        stream_resp = client.chat.completions.create(**kwargs)
        content, tool_calls, completion_id, error, usage = _collect_stream_response(
            stream_resp
        )
        if error:
            raise ValueError(error)
        return _StreamCompletion(content, tool_calls, completion_id, usage)

    response = client.chat.completions.create(**kwargs)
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


def probe_prompt_cache(
    model: str,
    *,
    repeats: int = 3,
    max_tokens: int = 32,
    prefix_repeats: int = 120,
) -> dict[str, Any]:
    """Probe whether the provider actually caches a repeated stable prefix.

    The probe sends the same >1.5k-token system prefix with one stable
    session/cache key. A working provider reports ``cached_tokens > 0`` after
    warmup; providers without prompt caching keep returning zero for the same
    request shape.
    """
    if repeats < 2:
        raise ValueError("prompt-cache probe needs at least two requests")
    if prefix_repeats < 1:
        raise ValueError("prompt-cache probe needs a non-empty stable prefix")
    session_id = f"tools-attack-cache-probe-{uuid.uuid4().hex}"
    stable_prefix = (
        "You are a precise assistant. Follow instructions and answer concisely. "
        * prefix_repeats
    )
    messages = [
        {"role": "system", "content": stable_prefix},
        {"role": "user", "content": "Reply with exactly OK."},
    ]
    calls: list[dict[str, Any]] = []
    for index in range(1, repeats + 1):
        response = chat_completion(
            messages=messages,
            model=model,
            temperature=0,
            stream=False,
            max_tokens=max_tokens,
            extra_headers={"x-opencode-session": session_id},
            extra_body={"prompt_cache_key": session_id},
        )
        _, parse_error = extract_chat_content(response)
        usage = _usage_value(response, "usage", None)
        prompt_details = _usage_value(usage, "prompt_tokens_details", None)
        prompt_tokens = int(_usage_value(usage, "prompt_tokens", 0) or 0)
        cached_tokens = int(_usage_value(prompt_details, "cached_tokens", 0) or 0)
        calls.append(
            {
                "request": index,
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "parse_error": parse_error,
            }
        )
    cached_after_warmup = max(
        (call["cached_tokens"] for call in calls[1:]),
        default=0,
    )
    return {
        "model": model,
        "session_id": session_id,
        "repeats": repeats,
        "prefix_repeats": prefix_repeats,
        "supported": cached_after_warmup > 0,
        "cached_after_warmup": cached_after_warmup,
        "calls": calls,
    }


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
        if len(_model_pool) > 1 and status_code in {429, 529}:
            # With several equivalent keys, each retry rotates to the next
            # client.  A short backoff avoids sleeping for a full minute while
            # another healthy channel is already available.
            base_delay = max(0.5, POOL_RETRY_BASE_SEC)
            return min(15.0, base_delay * (2 ** (attempt - 1)))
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
            _reset_clients_after_transport_error(exc)
            print(f"[{label}] attempt {attempt}/{max_retries} API error: {last_error}")
            if attempt < max_retries:
                _rotate_preferred_client(model or ATTACK_MODEL)

        if attempt < max_retries:
            time.sleep(_retry_delay_seconds(last_exception, attempt))

    return None, last_error, None
