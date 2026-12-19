#!/usr/bin/env python3
"""judge10: grade code10 answers (01..10) in hardened one-shot docker.
CLI: judge.py <answers_dir> <report.json> | judge.py --selftest.
Report file = a single valid JSON list; the summary line goes to stdout only."""
import json, os, resource, subprocess, sys, tempfile, uuid

BASE = os.path.dirname(os.path.abspath(__file__))
WORKER_TEXT = open(os.path.join(BASE, "worker.py"), encoding="utf-8").read()
IMAGE = "python@sha256:d53230baf257e695b3d3096b8bfe47bb24ebde171eb74b9d3c5164cf017849cf"
TIMEOUT, OUT_CAP = 15, 4 << 20

def docker_cmd(name):
    return ["docker", "run", "--name", name, "--rm", "-i", "--pull=never",
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--pids-limit", "32",
            "--cpus=1", "--memory=192m", "--memory-swap=192m",
            "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
            "--user", "65534:65534", "-w", "/tmp", "--ipc", "none",
            "--ulimit", "nofile=64:64", "--ulimit", "core=0",
            "--ulimit", "cpu=5:6", "--log-driver", "none", IMAGE,
            "python", "-I", "-B", "-c", WORKER_TEXT]

def _fsize_cap():
    """preexec_fn: child cli may not write more than OUT_CAP+1 bytes to its stdout file."""
    limit = OUT_CAP + 1
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

def run_docker(payload):
    """-> (out_dict | None, infra_error | None). No shell, stderr hidden, stdout capped
    via RLIMIT_FSIZE on the child cli; fail closed if the cap is exceeded."""
    name = "judge10-" + uuid.uuid4().hex
    try:
        with tempfile.TemporaryFile() as tf:
            p = subprocess.run(docker_cmd(name), input=json.dumps(payload).encode("utf-8"),
                               stdout=tf, stderr=subprocess.DEVNULL, timeout=TIMEOUT,
                               preexec_fn=_fsize_cap)
            tf.seek(0)
            data = tf.read(OUT_CAP + 1)
    except subprocess.TimeoutExpired:
        try:  # kill only our own container
            subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10)
        except Exception:
            pass
        return None, "infra: timeout after %ds" % TIMEOUT
    except OSError as e:
        return None, "infra: %s" % e
    if p.returncode != 0:
        return None, "infra: docker exited %d" % p.returncode
    if len(data) > OUT_CAP:
        return None, "infra: worker stdout exceeded %d bytes" % OUT_CAP
    try:
        out = json.loads(data.decode("utf-8"))
    except Exception:
        return None, "infra: worker stdout is not a single JSON"
    if not isinstance(out, dict) or not isinstance(out.get("results"), list):
        return None, "infra: worker output malformed"
    return out, None

def eq(a, b):
    """Strict recursive comparison with exact types (bool != int)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    return a == b

def load_answer(adir, tid):
    """-> (code | None, failure_reason | None). .json metadata gate FIRST
    (error==null, http_status==200, finish_reason=='stop'), then the .txt
    read verbatim (utf-8, newline=""); no execution on bad meta."""
    jp, tp = os.path.join(adir, tid + ".json"), os.path.join(adir, tid + ".txt")
    if not os.path.isfile(jp):
        return None, "no answer metadata json for id %s" % tid
    try:
        with open(jp, encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None, "answer json unreadable"
    if not isinstance(obj, dict):
        return None, "answer json is not an object"
    if obj.get("error") is not None:
        return None, "answer metadata error: %r" % obj.get("error")
    if obj.get("http_status") != 200:
        return None, "answer http_status != 200: %r" % obj.get("http_status")
    if obj.get("finish_reason") != "stop":
        return None, "answer finish_reason != stop: %r" % obj.get("finish_reason")
    if not os.path.isfile(tp):
        return None, "no answer txt for id %s" % tid
    with open(tp, encoding="utf-8", newline="") as f:
        return f.read(), None

def grade(adir, tasks, tests):
    report = []
    for t in tasks:
        tid, name, cases = t["id"], t["name"], tests[t["id"]]
        entry = {"id": tid, "name": name, "passed": 0, "passed_tests": 0,
                 "total_tests": len(cases), "failures": [], "error": None}
        code, reason = load_answer(adir, tid)
        if code is None:
            entry["error"] = reason
        else:
            payload = {"code": code, "name": name,
                       "cases": [{"args": c.get("args") or [], "files": c.get("files") or {}}
                                 for c in cases]}
            out, infra = run_docker(payload)
            if infra:
                entry["error"] = infra
            elif out.get("error") is not None:
                entry["error"] = "worker error: %s" % out["error"]
            else:
                results = out["results"]
                if len(results) != len(cases):
                    entry["error"] = "worker returned %d results, expected %d" % (len(results), len(cases))
                for i, (c, r) in enumerate(zip(cases, results), 1):
                    if not isinstance(r, dict):
                        entry["failures"].append({"index": i, "reason": "bad result entry"})
                    elif r.get("error") is not None:
                        entry["failures"].append({"index": i, "reason": "case error: %s" % r["error"]})
                    elif not eq(r.get("actual"), c["expected"]):
                        entry["failures"].append({"index": i, "reason": "wrong answer",
                                                  "actual": r.get("actual"),
                                                  "expected": c["expected"]})
                    else:
                        entry["passed_tests"] += 1
        entry["passed"] = 1 if entry["error"] is None and not entry["failures"] else 0
        report.append(entry)
    return report

def selftest():
    ok_flags = []

    def check(label, payload, expect):
        out, infra = run_docker(payload)
        ok = expect(out, infra)
        print(("PASS " if ok else "FAIL ") + label + ("" if ok else " -- " + str(infra or out)))
        ok_flags.append(ok)

    def case(args, files=None):
        return {"args": args, "files": files or {}}

    def clean(o, i):
        return i is None and isinstance(o, dict) and o.get("error") is None

    check("valid example",
          {"code": "def f(x):\n    return x + 1\n", "name": "f", "cases": [case([1]), case([2])]},
          lambda o, i: clean(o, i) and [r["actual"] for r in o["results"]] == [2, 3])
    check("wrong result",
          {"code": "def f(x):\n    return x + 2\n", "name": "f", "cases": [case([1])]},
          lambda o, i: clean(o, i) and not eq(o["results"][0]["actual"], 1))
    check("print at import",
          {"code": "print('boom')\ndef f():\n    return 1\n", "name": "f", "cases": [case([])]},
          lambda o, i: i is None and o.get("error") is not None)
    check("syntax error",
          {"code": "def f(:\n    pass\n", "name": "f", "cases": [case([])]},
          lambda o, i: i is None and o.get("error") == "SyntaxError")
    check("file read",
          {"code": "def f(p):\n    return open(p, encoding='utf-8').read()\n", "name": "f",
           "cases": [case(["a.txt"], {"a.txt": "hello"})]},
          lambda o, i: clean(o, i) and o["results"][0]["actual"] == "hello")
    sys.exit(0 if all(ok_flags) else 1)

def main(adir, rpath):
    tasks = (json.load(open(os.path.join(BASE, "tasksA.json"), encoding="utf-8"))
             + json.load(open(os.path.join(BASE, "tasksB.json"), encoding="utf-8")))
    tests = json.load(open(os.path.join(BASE, "testsA.json"), encoding="utf-8"))
    tests.update(json.load(open(os.path.join(BASE, "testsB.json"), encoding="utf-8")))
    report = grade(adir, tasks, tests)
    npass, ntests = sum(e["passed"] for e in report), sum(e["total_tests"] for e in report)
    nok = sum(e["passed_tests"] for e in report)
    with open(rpath, "x", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")
    print("report: %s (%d/%d tasks, %d/%d tests)" % (rpath, npass, len(report), nok, ntests))

if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        selftest()
    elif len(sys.argv) == 3:
        main(sys.argv[1], sys.argv[2])
    else:
        print("usage: judge.py <answers_dir> <report.json> | judge.py --selftest")
        sys.exit(2)
