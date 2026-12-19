"""worker10: run untrusted solution code inside a one-shot, network-less
docker with cwd /tmp. Reads a JSON job from stdin, executes payload["code"]
as module `solution`, calls payload["name"](*args) per case in a fresh
/tmp/caseN cwd, verifies fixtures unchanged and args not mutated for
merge_clips/trim_dialog, prints one JSON line."""
import ast
import copy
import io
import json
import os
import shutil
import sys
import importlib.util
from contextlib import redirect_stdout, redirect_stderr


class _BlockedStdin:
    def _deny(self, *a):
        raise OSError("stdin is blocked")

    read = readline = readlines = __next__ = _deny

    def __iter__(self):
        raise OSError("stdin is blocked")


def _snapshot(d):
    return {n: open(os.path.join(d, n), "rb").read() for n in os.listdir(d) if os.path.isfile(os.path.join(d, n))}


def _check_json(v):
    if isinstance(v, tuple):
        raise TypeError("tuple result is not allowed")
    if isinstance(v, dict):
        for x in v.values():
            _check_json(x)
    elif isinstance(v, list):
        for x in v:
            _check_json(x)


def _run_case(i, case, fn, name):
    entry = {"error": None, "actual": None}
    try:
        d = "/tmp/case%d" % i
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for fname, text in (case.get("files") or {}).items():
            if fname in ("", ".", "..") or os.path.basename(fname) != fname:
                raise ValueError("fixture name must be simple")
            with open(os.path.join(d, fname), "w", encoding="utf-8") as f:
                f.write(text)
        args = case.get("args") or []
        watched = name in ("merge_clips", "trim_dialog")
        keep = copy.deepcopy(args) if watched else None
        before = _snapshot(d)
        os.chdir(d)
        try:
            actual = fn(*args)
        finally:
            os.chdir("/tmp")
        if watched and args != keep:
            raise ValueError("args were mutated")
        if _snapshot(d) != before:
            raise ValueError("files were changed")
        _check_json(actual)
        json.dumps(actual)
        entry["actual"] = actual
    except Exception as e:
        entry["error"] = type(e).__name__
    return entry


def main():
    payload = json.load(sys.stdin)
    code = payload["code"]
    name = payload["name"]
    out = {"error": None, "results": []}
    try:
        sys.stdin = _BlockedStdin()
        os.chdir("/tmp")
        with open("/tmp/solution.py", "w", encoding="utf-8") as f:
            f.write(code)
        ast.parse(code)
        spec = importlib.util.spec_from_file_location("solution", "/tmp/solution.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["solution"] = mod
        cap = io.StringIO()
        with redirect_stdout(cap), redirect_stderr(cap):
            spec.loader.exec_module(mod)
            if cap.tell() > 0:
                raise ValueError("solution printed on import")
            fn = getattr(mod, name)
            for i, case in enumerate(payload["cases"]):
                cap.seek(0)
                cap.truncate(0)
                out["results"].append(_run_case(i, case, fn, name))
                if cap.tell() > 0:
                    raise ValueError("case %d printed output" % i)
    except Exception as e:
        out["error"] = type(e).__name__
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
