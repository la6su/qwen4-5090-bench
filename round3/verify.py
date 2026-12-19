#!/usr/bin/env python3
"""verify.py — офлайн-проверка опубликованных generation.jsonl и quality.jsonl.

Запуск: python3 -B verify.py (каталог со скриптом должен содержать
generation.jsonl, quality.jsonl и ru.bin; путь относительно __file__).
Только чтение и печать: без сети, субпроцессов, eval, исполнения ответов,
генерации и записи. Качество пересчитывается заново через
quality.build_tasks() / _check_call() / _check_text(); полю passed веры нет.
ru.bin ищется только рядом со скриптом, других путей поиска нет.
Дополнительно считается сумма времени и доля принятых черновиков по каждому
профилю, сверяется попарное превосходство ru над stock на 18 парах, проверяется
отсутствие лишних вызовов и равенство message у всех серий Basalt по id.
При любом несовпадении — явная ошибка и ненулевой выход.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path

import quality

BASE = Path(__file__).resolve().parent
SERIES = ("matrix_old", "matrix_stock", "matrix_ru", "matrix_qw", "matrix_qe",
          "repeat_stock", "repeat_ru", "repeat_ru2", "repeat_stock2")
BASALT = frozenset({"matrix_old", "matrix_stock", "matrix_ru",
                    "repeat_stock", "repeat_ru", "repeat_ru2", "repeat_stock2"})
SUITES = {"code10": 10, "russian": 6}
QUALITY_COUNT = 30
PROFILES = {"stock": ("matrix_stock", "repeat_stock", "repeat_stock2"),
            "ru": ("matrix_ru", "repeat_ru", "repeat_ru2")}
GEN_KEYS = {"run", "suite", "name", "model", "prompt_tokens", "completion_tokens",
            "wall_ms", "ttft_ms", "effective_tps", "http_status", "finish_reason",
            "sha256_request_body_without_model", "sha256_text", "cached_tokens",
            "draft_n", "draft_n_accepted"}
QUAL_KEYS = {"run", "id", "category", "variant", "status", "wall_ms", "passed",
             "n_calls", "message"}
HEX64 = re.compile(r"[0-9a-f]{64}")
RU_BIN_SHA = "8b6e6f22cf8cb18c93c135547fb70b82294465aeffd33e0fa6a7b50bac0dac0c"
# Сколько вызовов допустимо в категории. "лишние" — это любое отличие от нормы.
CALL_WANT = {"call": 1, "none": 0, "format": 0}
RU_SUITE = "russian"
PROFILE_ORDER = ("stock", "ru")
PAIRS_EXPECT = SUITES["russian"] * len(PROFILES["stock"])  # 6 фраз по 3 серии


def need(cond, msg):
    if not cond:
        raise SystemExit(f"verify: {msg}")


def read_jsonl(path):
    need(path.is_file(), f"нет файла {path}")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            need(isinstance(rec, dict), f"{path}: запись не JSON-объект")
            out.append(rec)
    return out


def published_dir(run):
    if run in BASALT:
        return BASE.parent / "code10" / "basalt"
    if run == "matrix_qw":
        return BASE.parent / "code10" / "qwengine"
    if run == "matrix_qe":
        return BASE.parent / "round2" / "ru" / "answers" / "code10"
    return None


def tps_vals(gens, runs, suite):
    vals = []
    for rec in gens:
        if rec["run"] in runs and rec["suite"] == suite:
            v = rec["effective_tps"]
            need(type(v) in (int, float) and v > 0,
                 f"{rec['run']}/{rec['suite']}/{rec['name']}: effective_tps не положительное число")
            vals.append(v)
    return vals


def profile_rows(gens, runs, suite):
    """Ответы набора по сериям профиля, порядок серий как в runs, name отсортирован."""
    per_series = []
    for run in runs:
        rows = [r for r in gens if r["run"] == run and r["suite"] == suite]
        need(len(rows) == SUITES[suite],
             f"{run}/{suite}: {len(rows)} ответов, нужно {SUITES[suite]}")
        rows.sort(key=lambda r: r["name"])
        for r in rows:
            need(type(r["wall_ms"]) in (int, float) and r["wall_ms"] > 0,
                 f"{run}/{suite}/{r['name']}: wall_ms не положительное число")
            need(type(r["draft_n"]) is int and r["draft_n"] > 0,
                 f"{run}/{suite}/{r['name']}: draft_n не положительное целое")
            acc = r["draft_n_accepted"]
            need(type(acc) is int and 0 <= acc <= r["draft_n"],
                 f"{run}/{suite}/{r['name']}: draft_n_accepted={acc} вне [0, {r['draft_n']}]")
        per_series.append(rows)
    return per_series


def count_rows(rows):
    """Сумма секунд и доля принятых черновиков по готовым строкам набора."""
    flat = [r for series in rows for r in series]
    draft_n = sum(r["draft_n"] for r in flat)
    accepted = sum(r["draft_n_accepted"] for r in flat)
    return {"n": len(flat), "wall_s": sum(r["wall_ms"] for r in flat) / 1000.0,
            "draft_n": draft_n, "accepted": accepted, "share": accepted / draft_n}


def main():
    gens = read_jsonl(BASE / "generation.jsonl")
    quals = read_jsonl(BASE / "quality.jsonl")
    per_series = sum(SUITES.values())

    # 9 полных серий: ровно 16 генераций и 30 записей качества в каждой.
    need(len(gens) == len(SERIES) * per_series,
         f"генераций {len(gens)}, нужно {len(SERIES) * per_series}")
    need(len(quals) == len(SERIES) * QUALITY_COUNT,
         f"записей качества {len(quals)}, нужно {len(SERIES) * QUALITY_COUNT}")
    gen_by_run, qual_by_run = {}, {}
    for rec in gens:
        need(GEN_KEYS <= rec.keys(),
             f"генерация {rec.get('run', '?')}: не хватает полей {sorted(GEN_KEYS - rec.keys())}")
        gen_by_run.setdefault(rec["run"], []).append(rec)
    for rec in quals:
        need(QUAL_KEYS <= rec.keys(),
             f"качество {rec.get('run', '?')}: не хватает полей {sorted(QUAL_KEYS - rec.keys())}")
        qual_by_run.setdefault(rec["run"], []).append(rec)
    need(set(gen_by_run) == set(SERIES),
         f"серии генераций расходятся с ожидаемыми 9: {sorted(set(gen_by_run) ^ set(SERIES))}")
    need(set(qual_by_run) == set(SERIES),
         f"серии качества расходятся с ожидаемыми 9: {sorted(set(qual_by_run) ^ set(SERIES))}")

    tasks = {t["id"]: t for t in quality.build_tasks()}
    need(len(tasks) == QUALITY_COUNT, f"quality.build_tasks(): {len(tasks)} задач, нужно {QUALITY_COUNT}")
    expected_names = {(suite, f"{i:02d}") for suite, count in SUITES.items()
                      for i in range(1, count + 1)}
    for series in SERIES:
        greps = gen_by_run[series]
        need(len(greps) == per_series,
             f"{series}: {len(greps)} генераций, нужно {per_series}")
        need({(r["suite"], r["name"]) for r in greps} == expected_names,
             f"{series}: набор задач (suite, name) неполон или лишний")
        qrecs = qual_by_run[series]
        need(len(qrecs) == QUALITY_COUNT,
             f"{series}: {len(qrecs)} записей качества, нужно {QUALITY_COUNT}")
        need({r["id"] for r in qrecs} == set(tasks),
             f"{series}: набор id не совпадает с quality.build_tasks()")

    # Уникальность (run, suite, name) и (run, id).
    need(len({(r["run"], r["suite"], r["name"]) for r in gens}) == len(gens),
         "не уникальны пары (run, suite, name)")
    need(len({(r["run"], r["id"]) for r in quals}) == len(quals),
         "не уникальны пары (run, id)")

    # HTTP, кэш, форматы хэшей.
    for rec in gens:
        need(rec["http_status"] == 200,
             f"{rec['run']}/{rec['suite']}/{rec['name']}: http_status != 200")
        need(type(rec["cached_tokens"]) is int and rec["cached_tokens"] == 0,
             f"{rec['run']}/{rec['suite']}/{rec['name']}: кэшированный ввод != 0")
        need(HEX64.fullmatch(rec["sha256_request_body_without_model"]),
             f"{rec['run']}/{rec['suite']}/{rec['name']}: хэш запроса не 64 hex")
        need(HEX64.fullmatch(rec["sha256_text"]),
             f"{rec['run']}/{rec['suite']}/{rec['name']}: sha256_text не 64 hex")

    # Хэши запросов одинаковы по задаче (между всеми сериями).
    by_task = {}
    for rec in gens:
        by_task.setdefault((rec["suite"], rec["name"]), set()).add(
            rec["sha256_request_body_without_model"])
    for task, shas in sorted(by_task.items()):
        need(len(shas) == 1, f"хэши запросов различаются по серии для задачи {task}")

    # SHA текстов прозы и Python совпадают у семи серий Basalt.
    basalt_texts = {}
    for rec in gens:
        if rec["run"] in BASALT:
            basalt_texts.setdefault((rec["suite"], rec["name"]), set()).add(rec["sha256_text"])
    for task, shas in sorted(basalt_texts.items()):
        need(len(shas) == 1, f"SHA256 текстов расходятся у семи Basalt для задачи {task}")

    # Кодовые ответы побайчно совпадают с опубликованными каталогами.
    for rec in gens:
        if rec["suite"] != "code10":
            continue
        d = published_dir(rec["run"])
        need(d is not None, f"{rec['run']}: неизвестная серия для сверки кода")
        p = d / f"{rec['name']}.txt"
        need(p.is_file(), f"нет опубликованного ответа {p}")
        real = hashlib.sha256(p.read_bytes()).hexdigest()
        need(real == rec["sha256_text"],
             f"{p}: SHA256 {real} != {rec['sha256_text']} в generation.jsonl")

    # Качество: пересчёт компараторами, сверка passed и числа вызовов.
    for rec in quals:
        need(rec["status"] == 200, f"{rec['run']}/{rec['id']}: status != 200")
        task = tasks[rec["id"]]
        need(rec["category"] == task["category"] and rec["variant"] == task["variant"],
             f"{rec['run']}/{rec['id']}: category/variant не совпадают с задачей")
        msg = rec["message"]
        need(isinstance(msg, dict), f"{rec['run']}/{rec['id']}: message не JSON-объект")
        if task["category"] == "call":
            ok, why = quality._check_call(msg, task["expected"])
        else:
            ok, why = quality._check_text(msg, task["expected"])
        need(type(rec["passed"]) is bool and rec["passed"] == ok,
             f"{rec['run']}/{rec['id']}: passed={rec['passed']}, пересчёт: {ok} ({why})")
        tcs = msg.get("tool_calls")
        n = len(tcs) if isinstance(tcs, list) else 0
        need(rec["n_calls"] == n,
             f"{rec['run']}/{rec['id']}: n_calls={rec['n_calls']}, в сообщении {n}")
        # Лишних вызовов быть не должно: норма задана категорией задачи.
        want = CALL_WANT.get(task["category"])
        need(want is not None,
             f"{rec['run']}/{rec['id']}: неизвестная категория {task['category']!r}")
        need(rec["n_calls"] == want,
             f"{rec['run']}/{rec['id']}: вызовов {rec['n_calls']}, в категории "
             f"{task['category']} нужно {want}")

    # Message у всех серий Basalt совпадает по каждому id.
    basalt_msgs: dict = {}
    for rec in quals:
        if rec["run"] in BASALT:
            basalt_msgs.setdefault(rec["id"], []).append((rec["run"], rec["message"]))
    for tid in sorted(basalt_msgs):
        pairs = basalt_msgs[tid]
        need(len(pairs) == len(BASALT),
             f"id {tid}: message в {len(pairs)} сериях Basalt, нужно {len(BASALT)}")
        first_run, first_msg = pairs[0]
        for run, msg in pairs[1:]:
            need(msg == first_msg,
                 f"id {tid}: message серии {run} != message серии {first_run}")

    # Печать: медианы по сериям и итог по трём сериям каждого профиля.
    for series in SERIES:
        ru = statistics.median(tps_vals(gens, (series,), "russian"))
        py = statistics.median(tps_vals(gens, (series,), "code10"))
        ok = sum(1 for q in quals if q["run"] == series and q["passed"])
        print(f"{series}: русские — медиана {ru:.1f} т/с, Python — медиана {py:.1f} т/с, "
              f"успешных {ok}/{QUALITY_COUNT}")
    for profile, runs in PROFILES.items():
        ru = statistics.median(tps_vals(gens, runs, "russian"))
        py = statistics.median(tps_vals(gens, runs, "code10"))
        ok = sum(1 for q in quals if q["run"] in runs and q["passed"])
        print(f"профиль {profile} (три серии): русские — медиана {ru:.3f} т/с, "
              f"Python — медиана {py:.3f} т/с, успешных {ok}/{3 * QUALITY_COUNT}")

    # Компактный подсчёт по профилям и попарные выигрыши ru над stock.
    need(tuple(PROFILES) == PROFILE_ORDER,
         f"PROFILES: порядок {tuple(PROFILES)}, ожидается {PROFILE_ORDER}")
    rows_by_profile = {p: profile_rows(gens, runs, RU_SUITE) for p, runs in PROFILES.items()}
    wins = 0
    for stock_rows, ru_rows in zip(rows_by_profile[PROFILE_ORDER[0]],
                                   rows_by_profile[PROFILE_ORDER[1]]):
        for s, r in zip(stock_rows, ru_rows):
            need(s["name"] == r["name"],
                 f"пары расходятся по name: {s['name']} и {r['name']}")
            wins += r["effective_tps"] > s["effective_tps"]
    need(wins == PAIRS_EXPECT,
         f"ru быстрее в {wins} парах из {PAIRS_EXPECT}, нужно {PAIRS_EXPECT}/{PAIRS_EXPECT}")
    for profile in PROFILE_ORDER:
        c = count_rows(rows_by_profile[profile])
        need(c["n"] == PAIRS_EXPECT, f"профиль {profile}: {c['n']} ответов, нужно {PAIRS_EXPECT}")
        print(f"профиль {profile}: {c['n']} ответов {RU_SUITE}, сумма {c['wall_s']:.3f} с, "
              f"черновики {c['accepted']}/{c['draft_n']} = {c['share'] * 100:.1f}%")
    print(f"пары по {RU_SUITE}: ru быстрее в {wins}/{PAIRS_EXPECT}")

    # Хэш профиля ru.bin, только рядом со скриптом.
    cand = BASE / "ru.bin"
    need(cand.is_file(), f"нет файла {cand}")
    need(hashlib.sha256(cand.read_bytes()).hexdigest() == RU_BIN_SHA,
         f"{cand}: SHA256 не совпал с {RU_BIN_SHA}")
    print(f"verify: OK — 9 серий, {len(gens)} генераций, {len(quals)} записей качества, "
          f"хэши и кэш совпали, message Basalt совпал, лишних вызовов нет, "
          f"ru быстрее в {wins}/{PAIRS_EXPECT}, ru.bin {RU_BIN_SHA}")


if __name__ == "__main__":
    main()
