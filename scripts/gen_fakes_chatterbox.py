"""Generate Uzbek fakes with Chatterbox (Abduqayum/uzbek-tts-natural-speech-chatterbox) - needs a GPU.

Needs its own environment (torch 2.6) and a clone of the toolkit the model was trained with;
notebooks/voiceguard_kaggle.ipynb sets both up.

  python scripts/gen_fakes_chatterbox.py --toolkit <clone> --refs data/real/refs.csv \
      --texts scripts/texts_uz.txt --out data/fake/chatterbox

Same refs.csv and output layout as gen_fakes_f5.py. Re-running continues where it stopped.
Note: the toolkit puts an inaudible Perth watermark into every file, which other cloning tools don't.
"""
import argparse
import os
import shutil
import sys

import soundfile as sf
from huggingface_hub import hf_hub_download

from fake_utils import jobs

REPO, BASE = "Abduqayum/uzbek-tts-natural-speech-chatterbox", "ResembleAI/chatterbox"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toolkit", required=True, help="clone of gokhaneraslan/chatterbox-finetuning")
    ap.add_argument("--refs", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", default="data/fake/chatterbox")
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    todo = list(jobs(a.refs, a.texts, os.path.abspath(a.out), a.n))

    # Not the toolkit's setup.py: by default it downloads the Turbo model, these weights are Standard.
    base = os.path.join(os.path.abspath(a.toolkit), "pretrained_models")
    os.makedirs(base, exist_ok=True)
    for repo, name in [(BASE, "ve.safetensors"), (BASE, "t3_cfg.safetensors"),
                            (BASE, "s3gen.safetensors"), (BASE, "conds.pt"),
                            (REPO, "tokenizer.json")]:
        shutil.copy(hf_hub_download(repo, name), os.path.join(base, name))
    weights = hf_hub_download(REPO, "t3_finetuned_merged.safetensors")
    # the model's own inference.py, renamed so it does not overwrite the toolkit's
    shutil.copy(hf_hub_download(REPO, "inference.py"), os.path.join(a.toolkit, "uz_inference.py"))

    sys.path.insert(0, os.path.abspath(a.toolkit))
    from uz_inference import load_engine, synthesize
    engine = load_engine(base, weights, "cuda")
    for k, (i, ref, _, text, wav) in enumerate(todo):
        audio, sr = synthesize(engine, text, ref, seed=i)
        sf.write(wav, audio, sr)
        if k % 20 == 0:
            print(f"chatterbox {k + 1}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
