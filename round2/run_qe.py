#!/usr/bin/env python3
"""Раунд 2: кодовая серия (соседний ../code10) + русская серия.

CLI: python3 -B run_qe.py <новый_outdir>
Ключ API — одна непустая строка из stdin, читается только внутри main;
не печатается, нигде не сохраняется, не передаётся в argv.
Только стандартная библиотека. Сеть — только 127.0.0.1:18084.
Ошибки — фатальны: выход без повторов и корректировок.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_CODE10_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, "..", "code10"))
if _CODE10_DIR not in sys.path:
    sys.path.insert(0, _CODE10_DIR)

import generate as g

HOST = "127.0.0.1"
PORT = 18084
PROMPTS_SHA256 = "b0674a292e523164b2ea42ea94d8fe2fa75be25bea5849f0dfcb456c646fe67c"
MIN_CONTEXT = 262144
RU_FILE = os.path.join(_SCRIPT_DIR, "russian.json")
DESC_NAME = "model_description.json"


class RunError(RuntimeError):
    """Фатальная ошибка прогона; сообщение не содержит секретов."""


def fail(message: str):
    raise RunError(message)


def _find_max_model_len(node):
    """max_model_len на верхнем уровне, иначе рекурсивный поиск по вложенным."""
    if isinstance(node, dict):
        value = node.get("max_model_len")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        for child in node.values():
            found = _find_max_model_len(child)
            if found is not None:
                return found
    elif isinstance(node, list):
        for child in node:
            found = _find_max_model_len(child)
            if found is not None:
                return found
    return None


def check_target(client) -> tuple:
    """Предстартовая проверка: GET /v1/models, owned_by, контекст.

    Возвращает (model_id, max_model_len); полный payload не сохраняется.
    """
    status, parsed = client.request_json("GET", "/v1/models")
    if status != 200:
        fail("GET /v1/models: HTTP %d" % status)
    if not isinstance(parsed, dict):
        fail("GET /v1/models: ответ не JSON-объект")
    items = parsed.get("data")
    if not isinstance(items, list) or not items:
        fail("GET /v1/models: пустой или некорректный список data")
    first = items[0]
    if not isinstance(first, dict):
        fail("GET /v1/models: data[0] не JSON-объект")
    if first.get("owned_by") != "qengine":
        fail('GET /v1/models: data[0].owned_by != "qengine"')
    model_len = _find_max_model_len(first)
    if model_len is None or model_len < MIN_CONTEXT:
        fail("GET /v1/models: max_model_len отсутствует или меньше %d" % MIN_CONTEXT)
    model_id = first.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        fail("GET /v1/models: отсутствует id модели")
    return model_id, model_len


def check_prompts():
    """prompts.json из соседнего ../code10: только реальный запуск, SHA256 не меняется."""
    path = g.PROMPTS_FILE
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError:
        fail("prompts.json недоступен: сначала подготовьте его в ../code10")
    if hashlib.sha256(raw).hexdigest() != PROMPTS_SHA256:
        fail("prompts.json: SHA256 не совпадает с ожидаемым; запуск запрещён")


def load_russian_tasks() -> list:
    try:
        with open(RU_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError:
        fail("russian.json недоступен")
    except ValueError:
        fail("russian.json: некорректный JSON")
    if not isinstance(data, list) or len(data) != 6 or not all(
        isinstance(s, str) and s.strip() for s in data
    ):
        fail("russian.json: ожидается список из 6 непустых строк")
    first_words = [s.split()[0] for s in data]
    if len(set(first_words)) != 6:
        fail("russian.json: первые слова шести заданий должны различаться")
    return data


def main(argv) -> int:
    if len(argv) != 2:
        fail("использование: python3 -B run_qe.py <новый_outdir>")
    outdir = os.path.abspath(argv[1])
    if os.path.exists(outdir):
        fail("каталог уже существует; нужен новый outdir: %s" % outdir)

    # 1. Ключ: одна непустая строка из stdin; не печатать, не сохранять, не в argv.
    try:
        api_key = sys.stdin.readline().strip()
    except (OSError, ValueError) as exc:
        fail("не удалось прочитать ключ из stdin: %s" % type(exc).__name__)
    if not api_key:
        fail("пустой ключ: ожидается одна непустая строка в stdin")

    # 2. Входы до сети: промпты (SHA256) и русские задания; менять запрещено.
    check_prompts()
    tasks = load_russian_tasks()

    # 3. Цель и предстартовая проверка (сетевой запрос только к 127.0.0.1:18084).
    g.TARGETS["qengine"] = {"host": HOST, "port": PORT}
    client = g.ApiClient(HOST, PORT, api_key)
    model_id, model_len = check_target(client)

    # 4. Каталог и описание модели: только создание, без перезаписи;
    #    запись — внутри outdir, только id модели и max_model_len.
    os.mkdir(outdir)
    desc_path = os.path.join(outdir, DESC_NAME)
    try:
        with open(desc_path, "x", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {"id": model_id, "max_model_len": model_len},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
    except OSError:
        fail("не удалось сохранить описание модели: %s" % desc_path)

    # 5. Кодовая серия: ровно один штатный прогон (1 прогрев + 10 задач).
    code_dir = os.path.join(outdir, "code10")
    rc = g.cmd_run("qengine", code_dir, api_key)
    if rc != 0:
        fail("код-серия завершилась с ошибками; повторы и корректировки запрещены")

    # 6. Русская серия: те же параметры, штатные функции без изменений.
    ru_dir = os.path.join(outdir, "russian")
    os.mkdir(ru_dir)
    errors = 0
    for index, prompt in enumerate(tasks, start=1):
        name = "%02d" % index
        result = g.run_stream_request("qengine", HOST, PORT, api_key, model_id, prompt)
        meta = g.save_result(ru_dir, name, result, save_files=True)
        if meta["error"] is not None:
            errors += 1
    if errors:
        fail("русская серия: ошибок %d; повторы запрещены" % errors)

    sys.stdout.write(
        "итог: модель=%s каталог=%s описание_модели=%s\n"
        % (model_id, outdir, desc_path)
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except RunError as exc:
        sys.stderr.write("ошибка: %s\n" % exc)
        sys.exit(1)
    except Exception as exc:
        # Fail closed: только тип, без трейсбеков и без ключа.
        sys.stderr.write("фатальная ошибка: %s\n" % type(exc).__name__)
        sys.exit(2)
