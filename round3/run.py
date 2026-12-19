#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run.py: MODE <outdir>. Ключ — ровно одна строка из stdin;
цель фиксирована: 127.0.0.1:18084. Ответы модели не исполняются;
секреты в логах/ошибках не раскрываются."""

from __future__ import annotations

import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE10 = os.path.normpath(os.path.join(_HERE, "..", "code10"))
if _CODE10 not in sys.path:
    sys.path.insert(0, _CODE10)

import generate as g
import quality

HOST = "127.0.0.1"
PORT = 18084
RUSSIAN_FILE = os.path.join(_HERE, "..", "round2", "russian.json")
MODES = ("old", "stock", "stock2", "ru", "ru2", "qw", "qe")
# Проверка id только для Basalt и qe; id qw берётся из API без сверки.
EXPECTED = {
    "old": "qwen4-35b-a3b-nvfp4-mlfix",
    "stock": "qwen4-35b-a3b-nvfp4-mlfix",
    "stock2": "qwen4-35b-a3b-nvfp4-mlfix",
    "ru": "qwen4-35b-a3b-nvfp4-mlfix",
    "ru2": "qwen4-35b-a3b-nvfp4-mlfix",
    "qe": "qwen4-35b-a3b-qengine",
}


def main(argv) -> int:
    key = ""
    try:
        if len(argv) != 3 or argv[1] not in MODES:
            raise g.GenError(
                "использование: run.py <old|stock|stock2|ru|ru2|qw|qe> <outdir>"
            )
        mode, out = argv[1], argv[2]
        try:
            key = sys.stdin.readline().strip()
        except (OSError, ValueError) as exc:
            raise g.GenError(
                "не удалось прочитать ключ из stdin: %s" % type(exc).__name__
            )
        if not key:
            raise g.GenError("пустой ключ: ожидается одна строка в stdin")

        # Фиксированный loopback для всех режимов.
        g.TARGETS[mode] = {"host": HOST, "port": PORT}
        client = g.ApiClient(HOST, PORT, key)
        model = g.current_model_id(client)
        expected = EXPECTED.get(mode)
        if expected is not None and model != expected:
            raise g.GenError("модель %r не совпала с ожидаемой %r" % (model, expected))

        # Прогрев и 10 задач; при ошибке запроса результат сохраняется, без повтора.
        rc = g.cmd_run(mode, os.path.join(out, "code10"), key)

        # 6 строк из russian.json; те же метрики, каталог out/russian/01..06.
        with open(RUSSIAN_FILE, encoding="utf-8") as fh:
            prompts = json.load(fh)
        if (
            not isinstance(prompts, list)
            or len(prompts) != 6
            or not all(isinstance(p, str) and p for p in prompts)
        ):
            raise g.GenError("russian.json: ожидается список из 6 непустых строк")
        rdir = os.path.join(out, "russian")
        os.mkdir(rdir)
        for index, prompt in enumerate(prompts, start=1):
            result = g.run_stream_request(mode, HOST, PORT, key, model, prompt)
            meta = g.save_result(rdir, "%02d" % index, result, save_files=True)
            sys.stdout.write(g._summary_line(meta) + "\n")

        quality.run(model, PORT, key, out)
        sys.stdout.flush()
        return 0 if rc == 0 else 1
    except g.GenError as exc:
        sys.stderr.write("ошибка: %s\n" % g._sanitize(str(exc), key))
        return 2
    except Exception as exc:
        # Fail closed: только тип, без трейсбеков и секретов.
        sys.stderr.write("фатальная ошибка: %s\n" % g._sanitize(type(exc).__name__, key))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
