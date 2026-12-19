#!/usr/bin/env python3
"""Fold ordinary Russian tokens into the Qwen4 Basalt draft base layer.
Russian ids: tokenizer.json model.vocab minus special tokens, each cross-checked as
vocab[piece] == tid; merged into the stock base layer of the model's mtp/draft_vocab
section, extra only loses ids moved into base. uint32-LE, output "xb". Usage:
python make_vocab.py MODEL.basalt TOKENIZER.json [OUTPUT.bin]
(no third arg = verify only, writes nothing). The Basalt release root providing
tools.model_file.ModelFile must be on PYTHONPATH."""
import hashlib, json, re, sys
from array import array
from pathlib import Path

DRAFT_SECTION = "mtp/draft_vocab"
VOCAB_SECTION = "tokenizer/vocab.json"
SECTION_SIZES = {DRAFT_SECTION: 424224, VOCAB_SECTION: 5740407}
TOKENIZER_BYTES = 13305274
HF_FILE = "tokenizer.json"
EXPECTED_SHA256 = {
    DRAFT_SECTION: "abf73ea2085b82c1df846868c2e98dcd659ebf6103de694edbc544f6a43a4fbe",
    VOCAB_SECTION: "3b55d58d96265be9c2aa771957fd1006901a0efa1f72caa2b6f281a2db1122f9",
    HF_FILE: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
}
VOCAB_LIMIT, BASE_EXPECTED, EXTRA_EXPECTED, MODEL_VOCAB_EXPECTED, RU_EXPECTED, MIN_FREE_SLOTS = 248320, 40282, 65774, 248044, 18519, 1024
RU_LETTERS = re.compile("[А-Яа-яЁё]")

def need(cond, msg):
    if not cond:
        raise SystemExit(f"make_vocab: {msg}")

def read_inputs(model_path, tokenizer_path):
    """Two sections from the model file plus tokenizer.json from disk."""
    from tools.model_file import ModelFile
    m = ModelFile(str(model_path))
    raw = {}
    for name, want_size in SECTION_SIZES.items():
        size = m.section(name)[1]
        need(size == want_size, f"{name} section size {size} != {want_size}")
        need(m.verify(name) is True, f"{name}: section verify failed")
        data = m.read(name)
        need(hashlib.sha256(data).hexdigest() == EXPECTED_SHA256[name], f"sha256 mismatch for {name}")
        raw[name] = data
    data = Path(tokenizer_path).read_bytes()
    need(len(data) == TOKENIZER_BYTES, f"tokenizer.json size {len(data)} != {TOKENIZER_BYTES}")
    need(hashlib.sha256(data).hexdigest() == EXPECTED_SHA256[HF_FILE], "sha256 mismatch for tokenizer.json")
    raw[HF_FILE] = data
    return raw

def parse_draft(data):
    """Split the stock draft at its first decrease; validate both layers."""
    need(sys.byteorder == "little" and len(data) % 4 == 0, "need little-endian host, 4-byte-multiple size")
    ids = array("I"); ids.frombytes(data)
    need(ids.itemsize == 4, "uint32 items expected")
    cut = next((i for i in range(1, len(ids)) if ids[i] <= ids[i - 1]), None)
    need(cut is not None, "draft list never decreases")
    base, extra = list(ids[:cut]), list(ids[cut:])
    need((len(base), len(extra)) == (BASE_EXPECTED, EXTRA_EXPECTED) and not set(base) & set(extra), f"bad layer sizes {len(base)}/{len(extra)}, or stock layers intersect")
    for layer in (base, extra):
        need(all(layer[i] > layer[i - 1] for i in range(1, len(layer))), f"{layer[0]}.. layer not strictly increasing")
        need(len(set(layer)) == len(layer) and all(0 <= x < VOCAB_LIMIT for x in layer), f"layer has duplicates or ids outside [0, {VOCAB_LIMIT})")
    return base, extra

def russian_ids(pack, meta, tok):
    """Ordinary (non-special) Russian tokens from model.vocab, cross-checked via vocab."""
    vocab = meta["model"]["vocab"]
    need(len(vocab) == MODEL_VOCAB_EXPECTED, f"model.vocab size {len(vocab)} != {MODEL_VOCAB_EXPECTED}")
    added = {t["id"] for t in meta.get("added_tokens") or [] if isinstance(t, dict) and "id" in t}
    ru = set()
    for piece, tid in vocab.items():
        if tid in added or not 0 <= tid < VOCAB_LIMIT or not RU_LETTERS.search(tok.decode([tid])): continue
        need(pack.get(piece) == tid, f"vocab id mismatch for russian token (tid={tid})")
        ru.add(tid)
    need(len(ru) == RU_EXPECTED, f"expected {RU_EXPECTED} russian tokens, got {len(ru)}")
    return ru

def main(argv):
    need(len(argv) in (3, 4), "usage: python make_vocab.py MODEL.basalt TOKENIZER.json [OUTPUT.bin]")
    raw = read_inputs(argv[1], argv[2])
    base, extra = parse_draft(raw[DRAFT_SECTION])
    pack = json.loads(raw[VOCAB_SECTION].decode("utf-8"))
    need(isinstance(pack, dict) and len(pack) == VOCAB_LIMIT, f"vocab section must hold exactly {VOCAB_LIMIT} entries")
    meta = json.loads(raw[HF_FILE].decode("utf-8"))  # dict, never raw bytes
    from tokenizers import Tokenizer
    tok = Tokenizer.from_str(raw[HF_FILE].decode("utf-8"))
    ru = russian_ids(pack, meta, tok)
    base_set, extra_set = set(base), set(extra)
    new_base, new_extra = sorted(base_set | ru), sorted(extra_set - ru)
    nb, ne = set(new_base), set(new_extra)
    need(base_set <= nb and (base_set | extra_set) <= nb | ne, "merge lost stock ids")
    need(all(new_base[i] > new_base[i - 1] for i in range(1, len(new_base)))
         and all(new_extra[i] > new_extra[i - 1] for i in range(1, len(new_extra))),
         "merged layers are not strictly increasing")
    need(new_base[-1] > new_extra[0] and not nb & ne, "no decrease at boundary, or layers intersect")
    free = VOCAB_LIMIT - len(new_base) - len(new_extra)
    need(free >= MIN_FREE_SLOTS, f"only {free} free slots remain, need >= {MIN_FREE_SLOTS}")
    data = array("I", new_base + new_extra).tobytes()  # uint32-LE, same format as input
    check = array("I"); check.frombytes(data)
    cut = next((i for i in range(1, len(check)) if check[i] <= check[i - 1]), -1)
    need(cut == len(new_base) and len(check) == len(new_base) + len(new_extra), "output boundary/length mismatch")
    if len(argv) == 4:
        try:
            with Path(argv[3]).open("xb") as fh:  # exclusive create, never overwrite
                fh.write(data)
        except FileExistsError:
            raise SystemExit("make_vocab: refusing to overwrite an existing output file")
    print(json.dumps({"sizes": {"input_draft_bytes": len(raw[DRAFT_SECTION]), "output_bytes": len(data),
                                "base_before": len(base), "base_after": len(new_base), "extra_before": len(extra),
                                "extra_after": len(new_extra), "total_tokens": len(new_base) + len(new_extra),
                                "free_slots": free},
                      "ru": {"total": len(ru), "base_and_ru_before": len(base_set & ru),
                             "new_base_and_ru_after": len(nb & ru), "moved_from_extra": len(ru & extra_set)},
                      "checksums": [{"file": name, "sha256": digest} for name, digest in EXPECTED_SHA256.items()]
                                    + [{"file": "ru.bin", "sha256": hashlib.sha256(data).hexdigest()}]},
                     ensure_ascii=False))

if __name__ == "__main__":
    main(sys.argv)
