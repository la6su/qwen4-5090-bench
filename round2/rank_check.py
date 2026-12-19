"""rank_check.py: read-only verification of the Qwen4 Russian draft ranking."""
import hashlib
import json
import re
import sys
from array import array
from pathlib import Path

import neith_rank
from tokenizers import Tokenizer

CYR = re.compile("[А-Яа-яЁё]")
N, HEAD, HEAD2 = 248077, 32768, 65536


def main():
    model = Path(sys.argv[1])
    stock_raw = (model / "token_rank.bin").read_bytes()
    tok_raw = (model / "tokenizer.json").read_bytes()
    folder = neith_rank.prepare(str(model), "ru")
    try:
        ru_raw = (Path(folder.name) / "token_rank.bin").read_bytes()
    finally:
        folder.cleanup()
    sh = {"stock": hashlib.sha256(stock_raw).hexdigest(),
          "tokenizer": hashlib.sha256(tok_raw).hexdigest(),
          "ru": hashlib.sha256(ru_raw).hexdigest()}
    res = {"n_ids": N,
           "size_ok": len(stock_raw) == N * 4 and len(ru_raw) == N * 4,
           "endian_ok": sys.byteorder == "little" and array("i").itemsize == 4,
           "stock_sha_ok": sh["stock"] == neith_rank.STOCK,
           "tokenizer_sha_ok": sh["tokenizer"] == neith_rank.TOKENIZER,
           "ru_sha_ok": sh["ru"] == neith_rank.RU,
           "hashes": [{"file": "stock/token_rank.bin", "sha256": sh["stock"]},
                      {"file": "tokenizer.json", "sha256": sh["tokenizer"]},
                      {"file": "ru/token_rank.bin", "sha256": sh["ru"]}]}
    if not res["size_ok"]:
        return res
    def load(raw):
        a = array("i"); a.frombytes(raw); return a
    stock, ru = load(stock_raw), load(ru_raw)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    cache = {}
    def has_cyr(i):
        if i not in cache:
            cache[i] = bool(CYR.search(tok.decode([i])))
        return cache[i]
    def counts(ids):
        c = [0, 0, 0]
        for pos, i in enumerate(ids):
            if has_cyr(i):
                c[0] += pos < HEAD
                c[1] += pos < HEAD2
                c[2] += 1
        return c
    stock_c, ru_c = counts(stock), counts(ru)
    res["permutation_ok"] = sorted(stock) == sorted(ru)
    res["head_identical_ok"] = stock[:HEAD] == ru[:HEAD]
    res["cyr_counts"] = {"stock": stock_c, "ru": ru_c, "match": stock_c == ru_c}
    return res


if __name__ == "__main__":
    try:
        report = main()
    except Exception as err:
        report = {"error": type(err).__name__}
    print(json.dumps(report, ensure_ascii=False))