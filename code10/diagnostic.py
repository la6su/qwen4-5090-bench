#!/usr/bin/env python3
"""diag10: secondary diagnosis of existing code10 answers (no generation).
Regades only entries with error "worker error: SyntaxError" whose .txt is
wrapped in exactly one clean ```python fence pair (two fence lines stripped
in a temp copy, .json untouched). Inputs never modified; answers never
run/parsed as code here. CLI: diagnostic.py <adir> <official.json> <new.json>"""
import json, os, shutil, sys, tempfile
import judge
TARGET = "worker error: SyntaxError"

def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

def fence_strip(text):
    """-> text without the two fence lines, or None unless exactly one
    clean outer pair: line0 '```python', last '```', no '```' inside."""
    lines = text.splitlines(keepends=True)
    if len(lines) < 2 or lines[0].rstrip("\r\n") != "```python" or lines[-1].rstrip("\r\n") != "```":
        return None
    if any(ln.lstrip().startswith("```") for ln in lines[1:-1]):
        return None
    return "".join(lines[1:-1])

def main(adir, inpath, outpath):
    tasks = (load_json(os.path.join(judge.BASE, "tasksA.json"))
             + load_json(os.path.join(judge.BASE, "tasksB.json")))
    tests = load_json(os.path.join(judge.BASE, "testsA.json"))
    tests.update(load_json(os.path.join(judge.BASE, "testsB.json")))
    official = load_json(inpath)
    byid = {t["id"]: t for t in tasks}
    strip, subset = {}, []
    for entry in official:
        tid = entry.get("id")
        if entry.get("error") != TARGET or tid not in byid:
            continue
        jp, tp = os.path.join(adir, tid + ".json"), os.path.join(adir, tid + ".txt")
        if not os.path.isfile(jp) or not os.path.isfile(tp):
            continue
        with open(tp, encoding="utf-8", newline="") as f:
            s = fence_strip(f.read())
        if s is not None:
            strip[tid] = s
            subset.append(byid[tid])
    newrec = {}
    if subset:
        with tempfile.TemporaryDirectory() as td:
            for tid, txt in strip.items():
                with open(os.path.join(td, tid + ".txt"), "w", encoding="utf-8",
                          newline="") as f:
                    f.write(txt)
                shutil.copyfile(os.path.join(adir, tid + ".json"),
                                os.path.join(td, tid + ".json"))
            for rec in judge.grade(td, subset, tests):
                newrec[rec["id"]] = rec
    report = []
    for entry in official:
        rec = dict(newrec.get(entry["id"], entry))
        rec["stripped"] = entry.get("id") in newrec
        report.append(rec)
    with open(outpath, "x", encoding="utf-8") as f:
        f.write(json.dumps(report, ensure_ascii=False) + "\n")
    print("diag: stripped=%d tasks=%d/%d tests=%d/%d" % (len(strip),
          sum(e["passed"] for e in report), len(report),
          sum(e["passed_tests"] for e in report), sum(e["total_tests"] for e in report)))

if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: diagnostic.py <answers_dir> <official.json> <new.json>")
    main(*sys.argv[1:4])