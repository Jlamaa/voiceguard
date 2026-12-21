"""Generate Uzbek fakes with F5-TTS (mrmuminov/f5-tts-uzbek) - needs a GPU (Kaggle / Colab T4).

  pip install f5-tts
  python scripts/gen_fakes_f5.py --refs data/real/refs.csv --texts scripts/texts_uz.txt --out data/fake/f5

refs.csv : path,transcript - path is relative to refs.csv: <speaker>/<clip>. Short (3-10 s) REAL clips with
           their exact text, ONLY of people who agreed to be cloned.
Re-running continues where it stopped.
"""
import argparse
import random

from f5_tts.api import F5TTS
from huggingface_hub import hf_hub_download

from fake_utils import jobs

REPO = "mrmuminov/f5-tts-uzbek"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--out", default="data/fake/f5")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--nfe", type=int, default=32)
    a = ap.parse_args()

    todo = list(jobs(a.refs, a.texts, a.out, a.n))
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=a.ckpt or hf_hub_download(REPO, "model.safetensors"),
                vocab_file=a.vocab or hf_hub_download(REPO, "vocab.txt"))
    for k, (i, ref, ref_text, text, wav) in enumerate(todo):
        tts.infer(ref_file=ref, ref_text=ref_text, gen_text=text, file_wave=wav, nfe_step=a.nfe, seed=i,
                  speed=random.Random(i).uniform(0.9, 1.1), show_info=lambda *_: None)
        if k % 20 == 0:
            print(f"f5 {k + 1}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
