"""Say one text in the voice of a person who AGREED to be cloned (demo messages). Needs an NVIDIA GPU, ~6 GB.

  .venv-tts/Scripts/python.exe scripts/clone_say.py --ref data/real/person2/1.ogg data/real/person2/3.ogg \
      --text-file data/demo/text.txt --out data/demo/clone_person2_new --takes 4

Writes <out>_1.ogg, <out>_2.ogg ... in Telegram voice format; every take sounds a bit different.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import librosa
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from fake_utils import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLKIT = os.path.join(ROOT, ".venv-tts", "toolkit")
BASE, UZ = "ResembleAI/chatterbox", "Abduqayum/uzbek-tts-natural-speech-chatterbox"


def load_engine():
    """Like the model's own load_engine, but straight to the GPU and without the unused English T3 (saves RAM)."""
    from src.chatterbox_.models.s3gen import S3Gen
    from src.chatterbox_.models.t3 import T3
    from src.chatterbox_.models.t3.modules.t3_config import T3Config
    from src.chatterbox_.models.tokenizers import EnTokenizer
    from src.chatterbox_.models.voice_encoder import VoiceEncoder
    from src.chatterbox_.tts import ChatterboxTTS

    def fill(model, repo, name, strict=True):
        model.load_state_dict(load_file(hf_hub_download(repo, name)), strict=strict)
        return model.to("cuda").eval()

    ve = fill(VoiceEncoder(), BASE, "ve.safetensors")
    s3gen = fill(S3Gen(), BASE, "s3gen.safetensors", strict=False)
    with torch.device("cuda"):
        t3 = T3(T3Config(text_tokens_dict_size=2454))
    state = load_file(hf_hub_download(UZ, "t3_finetuned_merged.safetensors"), device="cuda")
    missing, _ = t3.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"T3 weights do not fit: {missing[:5]}")
    del state
    torch.cuda.empty_cache()
    return ChatterboxTTS(t3.eval(), s3gen, ve, EnTokenizer(hf_hub_download(UZ, "tokenizer.json")), "cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", nargs="+", required=True, help="clean clips of ONE person, joined together (10 s are used)")
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--takes", type=int, default=4)
    a = ap.parse_args()
    with open(a.text_file, encoding="utf-8-sig") as f:
        text = norm(" ".join(f.read().split()))

    sys.path.insert(0, TOOLKIT)
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("uz_inference", hf_hub_download(UZ, "inference.py"))
    uz = module_from_spec(spec); spec.loader.exec_module(uz)
    engine = load_engine()
    with tempfile.TemporaryDirectory() as d:
        ref = os.path.join(d, "ref.wav")
        sf.write(ref, np.concatenate([librosa.load(p, sr=24000)[0] for p in a.ref]), 24000)
        for k in range(1, a.takes + 1):
            audio, sr = uz.synthesize(engine, text, ref, seed=1000 * k)
            wav = os.path.join(d, "x.wav"); sf.write(wav, audio, sr)
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", wav, "-ac", "1", "-ar", "48000",
                            "-c:a", "libopus", "-b:a", "32k", f"{a.out}_{k}.ogg"], check=True)
            print(f"{a.out}_{k}.ogg  {len(audio) / sr:.1f} s", flush=True)
    print(f"GPU memory peak: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    main()
