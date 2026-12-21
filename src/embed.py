"""Extract embeddings ONCE and cache them, so training/evaluation runs in seconds.

Data layout (see PLAN.md):
  data/real/<speaker>/*.wav|ogg|mp3...
  data/fake/<generator>/<speaker>/*.wav          generator in {f5, chatterbox, ...}

Each file -> MP3 (unless it already is one) -> Opus round-trip (random bitrate, like Telegram) -> up to 3 windows of 4 s -> embedding.

  python src/embed.py --data data --backbone xlsr --out models/emb_xlsr.npz
"""
import argparse
import glob
import os
import random

import numpy as np
from tqdm import tqdm

from audio_utils import chunks, mp3_telegram_roundtrip, trim_silence

EXT = ("wav", "mp3", "ogg", "flac", "opus", "m4a")


def collect(data):
    """-> list of (path, label, generator, speaker). label 0 = real, 1 = fake."""
    items = []
    for f in glob.glob(os.path.join(data, "real", "**", "*"), recursive=True):
        if f.split(".")[-1].lower() in EXT:
            spk = os.path.relpath(f, os.path.join(data, "real")).split(os.sep)[0]
            items.append((f, 0, "real", spk))
    fake_root = os.path.join(data, "fake")
    for gen in sorted(os.listdir(fake_root)) if os.path.isdir(fake_root) else []:
        for f in glob.glob(os.path.join(fake_root, gen, "**", "*"), recursive=True):
            if f.split(".")[-1].lower() in EXT:
                spk = os.path.relpath(f, os.path.join(fake_root, gen)).split(os.sep)[0]
                items.append((f, 1, gen, spk))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--backbone", default=os.getenv("BACKBONE", "xlsr"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_per_group", type=int, default=1500, help="cap per (label, generator)")
    ap.add_argument("--windows", type=int, default=3)
    a = ap.parse_args()
    out = a.out or f"models/emb_{a.backbone}.npz"

    from detector import make_embedder
    emb = make_embedder(a.backbone)

    items = collect(a.data)
    random.seed(0); random.shuffle(items)
    counts, keep = {}, []
    for it in items:
        k = it[2]
        if counts.get(k, 0) < a.max_per_group:
            counts[k] = counts.get(k, 0) + 1; keep.append(it)
    print("files per group:", counts)

    X, y, gen, spk, src = [], [], [], [], []
    for f, lab, g, s in tqdm(keep):
        try:
            w = trim_silence(mp3_telegram_roundtrip(f, bitrate=random.choice(["24k", "32k", "48k"])))
        except Exception as ex:
            print("skip", f, ex); continue
        for c in chunks(w)[: a.windows]:
            X.append(emb(c)); y.append(lab); gen.append(g); spk.append(s); src.append(f)
    np.savez_compressed(out, X=np.array(X), y=np.array(y), gen=np.array(gen),
                        spk=np.array(spk), src=np.array(src))
    print("saved", out, np.array(X).shape)


if __name__ == "__main__":
    main()
