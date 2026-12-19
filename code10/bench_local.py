#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qw-probe: детерминированный локальный прогон /v1/chat/completions.

Жёсткая привязка целей (только loopback, stdlib HTTPConnection,
без прокси, редиректы не выполняются и считаются ошибкой):

    basalt    -> 127.0.0.1:8080    проверка GET /health:
                                   service == "basalt", loaded is True
    qwengine  -> 127.0.0.1:18084   GET /v1/models -> взять текущий ID

Запуск:
    python3 -B bench_local.py basalt
    python3 -B bench_local.py qwengine

Ключ API читается РОВНО одной строкой из stdin: sys.stdin.readline().strip().
Ключ не логируется, не пишется в файлы, используется исключительно
в заголовке "Authorization: Bearer" к указанному loopback-адресу.

stdout: один JSON-документ (для сохранения). stderr не используется.
Коды выхода: 0 — все проверки успешны; 1 — проба выполнена, но есть
неудачные проверки; 2 — фатальная ошибка (fail closed), детали в JSON.

Импорт модуля не выполняет сетевых вызовов и не читает stdin.
"""

from __future__ import annotations

import json
import sys
import time
from http.client import HTTPConnection

TICKET = "qw-probe"
USER_AGENT = "qw-probe/1.0"
TIMEOUT_S = 600.0

TARGETS = {
    "basalt": {"host": "127.0.0.1", "port": 8080},
    "qwengine": {"host": "127.0.0.1", "port": 18084},
}

# Одинаковые детерминированные параметры для всех /v1/chat/completions.
CHAT_PARAMS = {
    "temperature": 0,
    "stream": False,
    "chat_template_kwargs": {"enable_thinking": False},
}

EXPECTED_MATH = "437"  # 19*23
RU_SENTENCE = "Проверка локальной модели прошла успешно"
TOOL_NAME = "project_search"
TOOL_QUERY = "recall AI Tools"

# Синтетическая тестовая функция; вызовы НЕ исполняются.
TOOL_PROJECT_SEARCH = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Синтетическая тестовая функция поиска по проектам. "
            "Ничего не исполняет."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Поисковый запрос.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

CODE_PROMPT = (
    "Напиши на Python реализацию класса LRUCache с аннотациями типов, "
    "документацией (docstrings) и тестами. Только код, без пояснений."
)


class ProbeError(RuntimeError):
    """Фатальная ошибка пробы (fail closed)."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _sanitize(message: str, secret: str) -> str:
    """Убирает секрет из текста ошибки; заголовки сюда никогда не попадают."""
    if secret and secret in message:
        message = message.replace(secret, "***")
    return message[:300]


class ApiClient:
    """Минимальный loopback-клиент: HTTPConnection, без прокси, без редиректов."""

    def __init__(self, host: str, port: int, api_key: str) -> None:
        self._host = host
        self._port = port
        self._api_key = api_key

    def request_json(self, method: str, path: str, body=None):
        """Возвращает (status, parsed_json_or_None). Бросает ProbeError."""
        headers = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": "Bearer " + self._api_key,
        }
        payload = None
        if body is not None:
            payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"

        conn = HTTPConnection(self._host, self._port, timeout=TIMEOUT_S)
        try:
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            raw = resp.read()
        finally:
            try:
                conn.close()
            except Exception:
                pass

        if 300 <= status < 400:
            raise ProbeError("редирект HTTP %d не допускается" % status)

        parsed = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8", "replace"))
            except ValueError:
                parsed = None

        if not (200 <= status < 300):
            detail = ""
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict) and isinstance(err.get("message"), str):
                    detail = err["message"][:200]
                elif isinstance(err, str):
                    detail = err[:200]
            raise ProbeError(("HTTP %d %s" % (status, detail)).strip())
        return status, parsed


def _require_object(parsed, what: str) -> dict:
    if not isinstance(parsed, dict):
        raise ProbeError("%s: ответ не JSON-объект" % what)
    return parsed


def check_basalt_health(client: ApiClient) -> None:
    status, parsed = client.request_json("GET", "/health")
    if status != 200:
        raise ProbeError("health: HTTP %d" % status)
    data = _require_object(parsed, "health")
    if data.get("service") != "basalt":
        raise ProbeError('health: service != "basalt"')
    if data.get("loaded") is not True:
        raise ProbeError("health: loaded != true")


def current_model_id(client: ApiClient) -> str:
    status, parsed = client.request_json("GET", "/v1/models")
    if status != 200:
        raise ProbeError("models: HTTP %d" % status)
    data = _require_object(parsed, "models")
    items = data.get("data")
    if not isinstance(items, list) or not items:
        raise ProbeError("models: пустой или некорректный список data")
    first = items[0]
    model_id = first.get("id") if isinstance(first, dict) else None
    if not isinstance(model_id, str) or not model_id.strip():
        raise ProbeError("models: отсутствует id модели")
    return model_id


def chat_completion(
    client: ApiClient,
    model,
    messages,
    max_tokens: int,
    tools=None,
    tool_choice=None,
):
    body = dict(CHAT_PARAMS)
    body["messages"] = messages
    body["max_tokens"] = max_tokens
    if model is not None:
        body["model"] = model
    if tools is not None:
        body["tools"] = tools
        body["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    return client.request_json("POST", "/v1/chat/completions", body)


def measure(wall_s: float, status: int, parsed) -> dict:
    """Метрики одного запроса: wall clock, usage, tps, native timings."""
    out = {
        "http_status": status,
        "wall_seconds": round(wall_s, 3),
        "prompt_tokens": None,
        "completion_tokens": None,
    }
    usage = parsed.get("usage") if isinstance(parsed, dict) else None
    completion_tokens = None
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if _is_number(pt):
            out["prompt_tokens"] = pt
        if _is_number(ct):
            out["completion_tokens"] = ct
            completion_tokens = ct
    if _is_number(completion_tokens) and wall_s > 0:
        out["completion_tokens_per_second"] = round(completion_tokens / wall_s, 3)
    # Native timings: только если поле есть и значения чисто числовые.
    timings = parsed.get("timings") if isinstance(parsed, dict) else None
    if isinstance(timings, dict):
        numeric = {k: v for k, v in timings.items() if _is_number(v)}
        if numeric:
            out["native_timings"] = numeric
    return out


def first_message(parsed):
    if not isinstance(parsed, dict):
        raise ProbeError("chat: ответ не JSON-объект")
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProbeError("chat: пустой choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ProbeError("chat: некорректный choice")
    msg = choice.get("message")
    if not isinstance(msg, dict):
        raise ProbeError("chat: отсутствует message")
    return msg, choice.get("finish_reason")


def message_text(msg) -> str:
    content = msg.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text")
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        return "\n".join(parts)
    raise ProbeError("chat: content unexpectedного типа")


def check_tool_call(msg) -> dict:
    """Структурная проверка tool_calls; ничего не исполняет."""
    result = {
        "tool_calls_count": None,
        "name_match": False,
        "args_json_valid": False,
        "query_match": False,
        "no_extra_fields": False,
        "success": False,
    }
    calls = msg.get("tool_calls")
    if not isinstance(calls, list):
        return result
    result["tool_calls_count"] = len(calls)
    if len(calls) != 1:
        return result
    call = calls[0]
    if not isinstance(call, dict):
        return result
    fn = call.get("function")
    if not isinstance(fn, dict):
        return result
    if fn.get("name") != TOOL_NAME:
        return result
    result["name_match"] = True
    args_raw = fn.get("arguments")
    if not isinstance(args_raw, str):
        return result
    try:
        args = json.loads(args_raw)
    except ValueError:
        return result
    result["args_json_valid"] = True
    if not isinstance(args, dict):
        return result
    result["query_match"] = args.get("query") == TOOL_QUERY
    result["no_extra_fields"] = set(args.keys()) <= {"query"}
    result["success"] = (
        result["name_match"]
        and result["args_json_valid"]
        and result["query_match"]
        and result["no_extra_fields"]
    )
    return result


def run_probe(target: str, api_key: str) -> dict:
    host_spec = TARGETS[target]
    client = ApiClient(host_spec["host"], host_spec["port"], api_key)

    model = None
    if target == "basalt":
        check_basalt_health(client)
    else:
        model = current_model_id(client)

    tests = []

    def chat_once(messages, max_tokens, tools=None, tool_choice=None):
        t0 = time.perf_counter()
        status, parsed = chat_completion(
            client, model, messages, max_tokens, tools, tool_choice
        )
        wall = time.perf_counter() - t0
        if status != 200:
            raise ProbeError("chat: HTTP %d" % status)
        msg, finish_reason = first_message(parsed)
        return msg, finish_reason, message_text(msg), measure(wall, status, parsed)

    # 1. Короткий прогрев: 19*23, только цифры.
    msg, finish, text, metrics = chat_once(
        [
            {
                "role": "user",
                "content": "Сколько будет 19*23? "
                "Ответь только цифрами, без пояснений и пробелов.",
            }
        ],
        128,
    )
    answer = text.strip()
    tests.append(
        {
            "name": "warmup_19x23",
            "max_tokens": 128,
            "success": answer == EXPECTED_MATH,
            "exact_match": answer == EXPECTED_MATH,
            "contains_expected": EXPECTED_MATH in answer,
            "finish_reason": finish,
            "content_chars": len(text),
            "answer": answer[:120],
            "metrics": metrics,
        }
    )

    # 2. Русский: ровно одна строка без кавычек.
    msg, finish, text, metrics = chat_once(
        [{"role": "user", "content": "Выведи ровно одну строку без кавычек: "
          + RU_SENTENCE}],
        128,
    )
    answer = text.strip()
    tests.append(
        {
            "name": "russian_single_line",
            "max_tokens": 128,
            "success": RU_SENTENCE in text,
            "finish_reason": finish,
            "content_chars": len(text),
            "answer": answer[:120],
            "metrics": metrics,
        }
    )

    # 3. Синтетическая функция project_search; структурная проверка,
    #    ничего не исполняется.
    msg, finish, text, metrics = chat_once(
        [
            {
                "role": "user",
                "content": "Вызови функцию project_search ровно один раз "
                "с аргументом query, равным '" + TOOL_QUERY + "'. "
                "Не пиши текст, только вызов функции.",
            }
        ],
        256,
        tools=[TOOL_PROJECT_SEARCH],
        tool_choice="auto",
    )
    tool_check = check_tool_call(msg)
    tests.append(
        {
            "name": "tool_call_project_search",
            "max_tokens": 256,
            "finish_reason": finish,
            "content_chars": len(text),
            "tool_check": tool_check,
            "success": tool_check["success"],
            "metrics": metrics,
        }
    )

    # 4. Дважды идентичный запрос (холодный/тёплый). Код не исполняется
    #    и не сохраняется; только длины и успешность.
    walls = []
    code_results = []
    for i in (1, 2):
        msg, finish, text, metrics = chat_once(
            [{"role": "user", "content": CODE_PROMPT}], 512
        )
        walls.append(metrics["wall_seconds"])
        code_results.append(
            {
                "name": "lru_cache_cold" if i == 1 else "lru_cache_warm",
                "max_tokens": 512,
                "finish_reason": finish,
                "content_chars": len(text),
                "mentions_lru_cache": "LRUCache" in text,
                "success": len(text.strip()) > 0,
                "metrics": metrics,
            }
        )
    tests.extend(code_results)
    delta = round(walls[1] - walls[0], 3)
    cold_warm = {
        "first_wall_seconds": walls[0],
        "second_wall_seconds": walls[1],
        "delta_wall_seconds": delta,
        "warm_faster": walls[1] < walls[0],
    }

    return {"tests": tests, "cold_warm": cold_warm, "model": model}


def main(argv) -> int:
    result = {"ticket": TICKET, "ok": False}
    api_key = ""
    try:
        if len(argv) != 2 or argv[1] not in TARGETS:
            raise ProbeError(
                "использование: python3 -B bench_local.py basalt|qwengine"
            )
        target = argv[1]
        result["target"] = target
        result["host"] = TARGETS[target]["host"]
        result["port"] = TARGETS[target]["port"]

        # Ключ: исключительно одна строка stdin. Не логировать, не сохранять.
        try:
            api_key = sys.stdin.readline().strip()
        except (OSError, ValueError) as exc:
            raise ProbeError("не удалось прочитать ключ из stdin: %s"
                             % type(exc).__name__)
        if not api_key:
            raise ProbeError("пустой ключ: ожидается одна строка в stdin")

        outcome = run_probe(target, api_key)
        result["model"] = outcome["model"]
        result["tests"] = outcome["tests"]
        result["cold_warm"] = outcome["cold_warm"]
        result["ok"] = all(t.get("success") for t in outcome["tests"])
        return 0 if result["ok"] else 1
    except ProbeError as exc:
        result["error"] = _sanitize(str(exc), api_key)
        return 2
    except Exception as exc:  # fail closed: без трейсбеков и секретов
        result["error"] = _sanitize(
            "%s: %s" % (type(exc).__name__, exc), api_key
        )
        return 2
    finally:
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
