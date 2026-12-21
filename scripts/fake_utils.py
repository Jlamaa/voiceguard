"""Shared by gen_fakes_*.py: reading references/texts and the output layout."""
import csv
import os
import random


def norm(t):
    """The Uzbek TTS models expect a plain ' in o', g', ma'no."""
    for c in "ʻʼ‘’`":
        t = t.replace(c, "'")
    return t.strip()


def jobs(refs_csv, texts_path, out, n):
    """Yield (index, ref_path, ref_text, text, out_wav), skipping files that already exist."""
    root = os.path.dirname(os.path.abspath(refs_csv))
    refs = []
    with open(refs_csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2 or not row[1].strip():
                continue
            p = os.path.join(root, row[0].strip().replace("\\", "/"))    # relative to refs.csv
            if not os.path.exists(p):
                raise SystemExit(f"{refs_csv}: file not found: {p}")
            refs.append((os.path.abspath(p), norm(row[1])))
    if not refs:
        raise SystemExit(f"{refs_csv}: no 'path,transcript' rows")
    with open(texts_path, encoding="utf-8") as f:
        texts = [norm(t) for t in f if t.strip()]
    rnd = random.Random(0)
    for i in range(n):
        ref, ref_text = refs[i % len(refs)]
        text = rnd.choice(texts)
        # must equal the folder in data/real/<speaker>, otherwise speaker splits leak
        d = os.path.join(out, os.path.basename(os.path.dirname(ref)))
        os.makedirs(d, exist_ok=True)
        wav = os.path.join(d, f"{i:05d}.wav")
        if not os.path.exists(wav):
            yield i, ref, ref_text, text, wav
