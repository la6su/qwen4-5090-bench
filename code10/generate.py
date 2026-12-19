#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тикет G10: промпты из tasksA/tasksB и стриминговый прогон 10 задач.

CLI:
    python3 -B generate.py prepare
        создаёт prompts.json (10 промптов: 01..05 из tasksA.json,
        06..10 из tasksB.json, по порядку записей в файлах).

    python3 -B generate.py basalt <fresh_outdir>
    python3 -B generate.py qwengine <fresh_outdir>
        каталог создаётся только через os.mkdir (без exist_ok);
        ключ API читается РОВНО одной строкой из stdin
        (sys.stdin.readline().strip()), не логируется и не сохраняется;
        цели: 127.0.0.1:8080 basalt (проверка GET /health) или
        127.0.0.1:18084 qwengine; model id берётся и проверяется
        по API (GET /v1/models).
        Перед задачами — один одинаковый незачётный warmup «19*23».
        Каждый запрос — отдельный HTTPConnection (без прокси, без
        редиректов, без повторов) на /v1/chat/completions, SSE-поток;
        результаты: NN.txt (ровно delta.content), NN.reasoning.txt
        (только если был reasoning), NN.json (метрики).
        Явная ошибка без повторов — при обрыве, HTTP-ошибке/редиректе,
        finish_reason=length, отсутствии [DONE] или отсутствии
        finish_reason=stop; частичный ответ при этом сохраняется.

Только stdlib и code10/bench_local.py (ApiClient, current_model_id,
check_basalt_health). Импорт модуля не выполняет сетевых вызовов
и не читает stdin. Ответы модели не исполняются; в логах нет
секретов и заголовков, ошибки — только тип/код.

Коды выхода: 0 — все запросы успешны; 1 — прогон выполнен, но есть
явные ошибки отдельных запросов; 2 — фатальная ошибка (fail closed).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from http.client import HTTPConnection

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from bench_local import ApiClient, check_basalt_health, current_model_id

TICKET = "G10"
USER_AGENT = "qw-g10/1.0"
TIMEOUT_S = 900.0
CHAT_PATH = "/v1/chat/completions"

TARGETS = {
    "basalt": {"host": "127.0.0.1", "port": 8080},
    "qwengine": {"host": "127.0.0.1", "port": 18084},
}

TASK_FILES = ("tasksA.json", "tasksB.json")
PROMPTS_FILE = os.path.join(_SCRIPT_DIR, "prompts.json")

# Дословный префикс каждого промпта (строки 1-5 — фиксированные).
PROMPT_HEADER = (
    "Реализуй решение задачи на Python 3.11.\n"
    "Используй только стандартную библиотеку.\n"
    "Верни один полный файл решения, без Markdown и пояснений.\n"
    "Соблюдай указанный интерфейс. Не добавляй чтение stdin,\n"
    "печать или запуск примеров при импорте."
)

# Одинаковый незачётный warmup перед задачами.
WARMUP_PROMPT = (
    "Сколько будет 19*23? "
    "Ответь только цифрами, без пояснений и пробелов."
)

CHAT_PARAMS = {
    "max_tokens": 4096,
    "temperature": 0,
    "top_p": 1,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "chat_template_kwargs": {"enable_thinking": False},
    "stream": True,
    "stream_options": {"include_usage": True},
}


class GenError(RuntimeError):
    """Фатальная ошибка (fail closed); сообщение не содержит секретов."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _sanitize(message: str, secret: str) -> str:
    if secret and secret in message:
        message = message.replace(secret, "***")
    return message[:300]


def _now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------------
# prepare: tasksA.json + tasksB.json -> prompts.json
# ---------------------------------------------------------------------------

def build_prompt(task: dict) -> str:
    task_text = task.get("task")
    interface = task.get("interface")
    requirements = task.get("requirements")
    if not isinstance(task_text, str) or not task_text:
        raise GenError("задача %r: поле task отсутствует" % task.get("id"))
    if not isinstance(interface, str) or not interface:
        raise GenError("задача %r: поле interface отсутствует" % task.get("id"))
    if (
        not isinstance(requirements, list)
        or not requirements
        or not all(isinstance(r, str) and r for r in requirements)
    ):
        raise GenError(
            "задача %r: поле requirements должно быть непустым списком строк"
            % task.get("id")
        )
    lines = [
        PROMPT_HEADER,
        "Задача:",
        task_text,
        "Интерфейс:",
        interface,
        "Требования и граничные случаи:",
    ]
    lines.extend(requirements)
    return "\n".join(lines)


def load_tasks() -> list:
    tasks = []
    seen_ids = set()
    for fname in TASK_FILES:
        path = os.path.join(_SCRIPT_DIR, fname)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError as exc:
            raise GenError("не удалось прочитать %s: %s" % (fname, type(exc).__name__))
        except ValueError as exc:
            raise GenError("%s: некорректный JSON: %s" % (fname, type(exc).__name__))
        if not isinstance(data, list):
            raise GenError("%s: ожидается список задач" % fname)
        for task in data:
            if not isinstance(task, dict):
                raise GenError("%s: элемент не является объектом" % fname)
            task_id = task.get("id")
            if not isinstance(task_id, str) or not task_id:
                raise GenError("%s: элемент без поля id" % fname)
            if task_id in seen_ids:
                raise GenError("%s: дубликат id %s" % (fname, task_id))
            seen_ids.add(task_id)
            tasks.append(task)
    return tasks


def cmd_prepare() -> int:
    tasks = load_tasks()
    prompts = [build_prompt(t) for t in tasks]
    if len(prompts) != 10:
        raise GenError("ожидалось 10 задач, получено %d" % len(prompts))
    with open(PROMPTS_FILE, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.write("prepare: %s, промптов: %d\n" % (PROMPTS_FILE, len(prompts)))
    return 0


def load_prompts() -> list:
    try:
        with open(PROMPTS_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError:
        raise GenError("prompts.json отсутствует; сначала выполните prepare")
    except ValueError as exc:
        raise GenError("prompts.json: некорректный JSON: %s" % type(exc).__name__)
    if not isinstance(data, list) or len(data) != 10 or not all(
        isinstance(p, str) and p for p in data
    ):
        raise GenError("prompts.json: ожидается список из 10 непустых строк")
    return data


# ---------------------------------------------------------------------------
# SSE-парсер и аккумулятор потока (отделим от сокета для offline-проверок)
# ---------------------------------------------------------------------------

class StreamProtocolError(Exception):
    """Нарушение протокола SSE/JSON в потоке; сообщение — только тип."""


class Accumulator:
    """Накапливает SSE-поток: ровно delta.content, reasoning, метаданные."""

    def __init__(self) -> None:
        self.raw = bytearray()          # точные байты ответа для sha256
        self.content_parts = []
        self.reasoning_parts = []
        self.usage = None
        self.timings = {}
        self.finish_reason = None
        self.saw_done = False
        self.ttft_monotonic = None
        self.protocol_error = None      # тип нарушения протокола

    @property
    def content(self) -> str:
        return "".join(self.content_parts)

    @property
    def reasoning(self) -> str:
        return "".join(self.reasoning_parts)

    def feed_line(self, raw_line: bytes) -> str | None:
        """Одна строка SSE с завершающим переводом строки.

        Возвращает 'done' после [DONE], иначе None. Бросает
        StreamProtocolError (сообщение — только код/тип, без данных).
        """
        self.raw.extend(raw_line)
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError:
            self.protocol_error = "utf8"
            return None
        stripped = line.rstrip("\r\n")
        if not stripped:
            return None                      # разделитель событий
        if stripped.startswith(":"):
            return None                      # комментарий SSE
        if not stripped.startswith("data:"):
            return None                      # прочие поля SSE игнорируются
        payload = stripped[len("data:"):]
        if payload.startswith(" "):
            payload = payload[1:]
        if payload == "[DONE]":
            self.saw_done = True
            return "done"
        try:
            chunk = json.loads(payload)
        except ValueError:
            self.protocol_error = "json"
            return None
        self._apply_chunk(chunk)
        return None

    def _apply_chunk(self, chunk) -> None:
        if not isinstance(chunk, dict):
            self.protocol_error = "chunk_not_object"
            return
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            self.usage = usage
        timings = chunk.get("timings")
        if isinstance(timings, dict):
            for key, value in timings.items():
                if _is_number(value):
                    self.timings.setdefault(key, value)
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict):
            return
        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if isinstance(content, str) and content != "":
                if self.ttft_monotonic is None:
                    self.ttft_monotonic = time.perf_counter()
                self.content_parts.append(content)
            reasoning = delta.get("reasoning_content")
            if not isinstance(reasoning, str):
                reasoning = delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning != "":
                self.reasoning_parts.append(reasoning)
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish != "":
            self.finish_reason = finish


def build_request_body(model: str, prompt: str) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    body.update(CHAT_PARAMS)
    return body


def request_body_sha256(body: dict) -> str:
    """sha256 тела запроса без поля model (детерминированная сериализация)."""
    without_model = {k: v for k, v in body.items() if k != "model"}
    raw = json.dumps(without_model, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# один запрос: отдельный HTTPConnection, SSE, без повторов
# ---------------------------------------------------------------------------

def run_stream_request(target: str, host: str, port: int, api_key: str,
                       model: str, prompt: str) -> dict:
    body = build_request_body(model, prompt)
    req_sha = request_body_sha256(body)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        "Authorization": "Bearer " + api_key,
    }

    acc = Accumulator()
    status = None
    error = None
    started_at_utc = _now_utc_iso()
    t0 = time.perf_counter()

    conn = HTTPConnection(host, port, timeout=TIMEOUT_S)
    try:
        conn.request("POST", CHAT_PATH, body=payload, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if 300 <= status < 400:
            # Редиректы не выполняются.
            error = "редирект HTTP %d" % status
            resp.read()
        elif not (200 <= status < 300):
            error = "HTTP %d" % status
            try:
                err_raw = resp.read()
            except Exception:
                err_raw = b""
            acc.raw.extend(err_raw)
        else:
            while True:
                line = resp.readline()
                if not line:
                    break
                acc.feed_line(line)
                if acc.saw_done:
                    break
    except Exception as exc:
        # Обрыв/сетевая ошибка: только тип, без сообщения и трейсбека.
        error = "обрыв: %s" % type(exc).__name__
    finally:
        try:
            conn.close()
        except Exception:
            pass

    wall_ms = (time.perf_counter() - t0) * 1000.0

    if error is None:
        if acc.protocol_error is not None:
            error = "протокол SSE: %s" % acc.protocol_error
        elif not acc.saw_done:
            error = "поток завершился без [DONE]"
        elif acc.finish_reason == "length":
            error = "finish_reason=length"
        elif acc.finish_reason != "stop":
            error = "finish_reason=%s" % (acc.finish_reason or "отсутствует")

    ttft_ms = None
    if acc.ttft_monotonic is not None:
        ttft_ms = (acc.ttft_monotonic - t0) * 1000.0

    completion_tokens = None
    prompt_tokens = None
    if isinstance(acc.usage, dict):
        pt = acc.usage.get("prompt_tokens")
        ct = acc.usage.get("completion_tokens")
        if _is_number(pt):
            prompt_tokens = pt
        if _is_number(ct):
            completion_tokens = ct

    effective_tps = None
    if completion_tokens is not None and wall_ms > 0:
        effective_tps = round(completion_tokens / (wall_ms / 1000.0), 3)

    return {
        "started_at_utc": started_at_utc,
        "model": model,
        "http_status": status,
        "finish_reason": acc.finish_reason,
        "error": error,
        "wall_ms": round(wall_ms, 3),
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "usage": acc.usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "effective_tps": effective_tps,
        "timings": acc.timings if acc.timings else None,
        "sha256_request_body_without_model": req_sha,
        "sha256_response": hashlib.sha256(bytes(acc.raw)).hexdigest(),
        "content": acc.content,
        "reasoning": acc.reasoning,
    }


def save_result(outdir: str, name: str, result: dict, save_files: bool) -> dict:
    """Сохраняет NN.txt / NN.reasoning.txt / NN.json; возвращает краткое резюме."""
    meta = {
        "ticket": TICKET,
        "name": name,
        "started_at_utc": result["started_at_utc"],
        "model": result["model"],
        "http_status": result["http_status"],
        "finish_reason": result["finish_reason"],
        "error": result["error"],
        "wall_ms": result["wall_ms"],
        "ttft_ms": result["ttft_ms"],
        "usage": result["usage"],
        "prompt_tokens": result["prompt_tokens"],
        "completion_tokens": result["completion_tokens"],
        "effective_tps": result["effective_tps"],
        "timings": result["timings"],
        "sha256_request_body_without_model": result["sha256_request_body_without_model"],
        "sha256_response": result["sha256_response"],
        "content_chars": len(result["content"]),
        "reasoning_chars": len(result["reasoning"]),
    }
    files = {}
    if save_files:
        txt_path = os.path.join(outdir, name + ".txt")
        with open(txt_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(result["content"])
        files["txt"] = name + ".txt"
        if result["reasoning"]:
            r_path = os.path.join(outdir, name + ".reasoning.txt")
            with open(r_path, "w", encoding="utf-8", newline="") as fh:
                fh.write(result["reasoning"])
            files["reasoning"] = name + ".reasoning.txt"
        json_path = os.path.join(outdir, name + ".json")
        with open(json_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
        files["json"] = name + ".json"
    meta["files"] = files
    return meta


def _summary_line(meta: dict) -> str:
    return (
        "%s: status=%s finish=%s error=%s wall_ms=%s ttft_ms=%s "
        "prompt_tokens=%s completion_tokens=%s effective_tps=%s "
        "sha256_req=%s sha256_resp=%s"
        % (
            meta["name"],
            meta["http_status"],
            meta["finish_reason"],
            meta["error"] if meta["error"] is not None else "нет",
            meta["wall_ms"],
            meta["ttft_ms"],
            meta["prompt_tokens"],
            meta["completion_tokens"],
            meta["effective_tps"],
            meta["sha256_request_body_without_model"][:12],
            meta["sha256_response"][:12],
        )
    )


# ---------------------------------------------------------------------------
# прогон цели
# ---------------------------------------------------------------------------

def cmd_run(target: str, outdir: str, api_key: str) -> int:
    if target not in TARGETS:
        raise GenError("неизвестная цель: %s" % target)
    host_spec = TARGETS[target]
    host, port = host_spec["host"], host_spec["port"]

    os.mkdir(outdir)  # только создание; существующий каталог — ошибка

    prompts = load_prompts()
    client = ApiClient(host, port, api_key)
    if target == "basalt":
        check_basalt_health(client)
    model = current_model_id(client)

    metas = []

    # Одинаковый незачётный warmup 19*23 (файлы не сохраняются).
    warm = run_stream_request(target, host, port, api_key, model, WARMUP_PROMPT)
    metas.append(save_result(outdir, "warmup", warm, save_files=False))

    for index, prompt in enumerate(prompts, start=1):
        name = "%02d" % index
        result = run_stream_request(target, host, port, api_key, model, prompt)
        metas.append(save_result(outdir, name, result, save_files=True))

    for meta in metas:
        sys.stdout.write(_summary_line(meta) + "\n")
    sys.stdout.write(
        "итог: target=%s model=%s запросов=%d ошибок=%d outdir=%s\n"
        % (
            target,
            model,
            len(metas),
            sum(1 for m in metas if m["error"] is not None),
            outdir,
        )
    )
    sys.stdout.flush()
    task_metas = metas[1:]
    return 0 if all(m["error"] is None for m in task_metas) else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv) -> int:
    api_key = ""
    try:
        if len(argv) == 2 and argv[1] == "prepare":
            return cmd_prepare()
        if len(argv) == 3 and argv[1] in TARGETS:
            try:
                api_key = sys.stdin.readline().strip()
            except (OSError, ValueError) as exc:
                raise GenError(
                    "не удалось прочитать ключ из stdin: %s" % type(exc).__name__
                )
            if not api_key:
                raise GenError("пустой ключ: ожидается одна строка в stdin")
            return cmd_run(argv[1], argv[2], api_key)
        raise GenError(
            "использование: python3 -B generate.py prepare | "
            "basalt|qwengine <fresh_outdir>"
        )
    except GenError as exc:
        sys.stderr.write("ошибка: %s\n" % _sanitize(str(exc), api_key))
        return 2
    except Exception as exc:
        # Fail closed: только тип и код, без трейсбеков и секретов.
        sys.stderr.write(
            "фатальная ошибка: %s\n" % _sanitize(type(exc).__name__, api_key)
        )
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))