#!/usr/bin/env python3
import argparse, collections, json, os, sys

sys.path.insert(0, os.environ.get("GGUF_PY", "/home/alice/wt-llama-dflash2/gguf-py"))
from gguf import GGUFReader

N_VOCAB, N_SPECIAL, ROWS = 248044, 33, 248320

BLOCKS = {
    "ascii": (0x0000, 0x007F), "latin1": (0x0080, 0x00FF), "latin_ext_a": (0x0100, 0x017F),
    "general_punct": (0x2000, 0x206F), "currency": (0x20A0, 0x20CF), "letterlike": (0x2100, 0x214F), "number_forms": (0x2150, 0x218F), "arrows": (0x2190, 0x21FF),
    "math_ops": (0x2200, 0x22FF), "super_sub": (0x2070, 0x209F), "box_drawing": (0x2500, 0x257F), "block_elements": (0x2580, 0x259F), "geometric": (0x25A0, 0x25FF),
    "misc_symbols": (0x2600, 0x26FF), "dingbats": (0x2700, 0x27BF), "combining": (0x0300, 0x036F),
    "ligatures": (0xFB00, 0xFB06),
}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_vocab(gguf):
    f = GGUFReader(gguf).fields
    tok = f["tokenizer.ggml.tokens"]
    toks = [bytes(tok.parts[i]).decode("utf-8", "replace") for i in tok.data]
    tt = f["tokenizer.ggml.token_type"]
    types = [int(tt.parts[i][0]) for i in tt.data]
    mg = f["tokenizer.ggml.merges"]
    merges = [bytes(mg.parts[i]).decode("utf-8", "replace") for i in mg.data]
    return toks, types, merges


def classify(toks, allowed):
    u2b = {c: b for b, c in bytes_to_unicode().items()}
    kind = []
    for i in range(N_VOCAB):
        try:
            raw = bytes(u2b[ch] for ch in toks[i])
        except KeyError:
            kind.append(("frag", b""))
            continue
        try:
            kind.append(("text", raw.decode("utf-8")))
        except UnicodeDecodeError:
            kind.append(("frag", raw))
    ranges = [BLOCKS[k] for k in allowed]
    ok = lambda c: any(a <= ord(c) <= b for a, b in ranges)
    keep = [i for i, (k, s) in enumerate(kind) if k == "frag" or all(ok(c) for c in s)]
    return keep, kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    toks, types, merges = load_vocab(a.gguf)
    assert len(toks) == ROWS and sum(1 for t in types if t == 1) == N_VOCAB, "this tokenizer is not the 248,044 + 33 + 243 layout"
    specials = [i for i in range(N_VOCAB, ROWS) if types[i] in (3, 4)]
    assert len(specials) == N_SPECIAL and specials[0] == N_VOCAB and specials[-1] == N_VOCAB + N_SPECIAL - 1, "specials are not 248,044..248,076"
    print("layout: %d vocab ids + %d specials (%d..%d) + %d pad rows; <think>/</think> = %s / %s" % (N_VOCAB, N_SPECIAL, specials[0], specials[-1], ROWS - N_VOCAB - N_SPECIAL, toks[248068], toks[248069]))
    keep, kind = classify(toks, ["ascii"])
    print("ASCII-only (+fragments): %d kept   (the HF P1M recipe the 27B started from reports 129,272 incl. its own definitions)" % len(keep))
    keep, kind = classify(toks, list(BLOCKS))
    n = len(keep)
    print("P2 policy as described: %d kept vocab ids  (27B: 141,115; difference %+d)" % (n, n - 141115))
    new_rows = n + N_SPECIAL
    padded = -(-new_rows // 256) * 256
    print("+ %d specials = %d rows, padded to %d (27B: 141,312)  -> %.1f %% fewer rows than %d" % (N_SPECIAL, new_rows, padded, 100 * (1 - padded / ROWS), ROWS))
    old2new = {o: i for i, o in enumerate(keep)}
    for j, s in enumerate(specials):
        old2new[s] = n + j
    print("<think> -> new id %d, </think> -> %d (27B artifact: 141139 / 141140)" % (old2new[248068], old2new[248069]))
    kept = set(keep)
    ms = 0
    tokset = {t: i for i, t in enumerate(toks[:N_VOCAB])}
    for m in merges:
        a_, _, b_ = m.partition(" ")
        r_ = a_ + b_
        if tokset.get(a_) in kept and tokset.get(b_) in kept and tokset.get(r_) in kept:
            ms += 1
    print("BPE merges kept: %d of %d" % (ms, len(merges)))
    gone = collections.Counter()
    for i, (k, s) in enumerate(kind):
        if i not in kept:
            c = next((ch for ch in s if ord(ch) > 0x2FFF or ord(ch) in range(0x370, 0x2000)), "")
            gone["cjk/other" if c and 0x2E80 <= ord(c) else "cyrillic/greek/arabic/other"] += 1
    print("dropped:", dict(gone))
    if a.out:
        json.dump({"policy": "P2", "n_vocab": N_VOCAB, "kept_vocab_ids": keep, "specials": specials, "rows": padded, "old2new_specials": {str(s): old2new[s] for s in specials}}, open(a.out, "w"))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
