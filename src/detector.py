"""Synthetic-voice detector. Contract used by the bot (DO NOT CHANGE the signature):

    Detector().predict(path: str) -> {"fake_prob": float 0..1, "chunk_probs": [...],
                                      "duration": float, "mode": str}

Backend is chosen with env BACKBONE (feature extractor) + presence of models/head.joblib:
  - models/head.joblib exists -> BACKBONE embeddings + our LogisticRegression  (main mode)
  - otherwise                 -> FALLBACK off-the-shelf HF classifier (demo stub)

BACKBONE values:
  xlsr  (default) facebook/wav2vec2-xls-r-300m via transformers
  nii             NII AntiDeepfake MMS-300M via fairseq  (TODO, see CLAUDE.md, task T2)
"""
import os

import joblib
import numpy as np
import torch

from audio_utils import SR, chunks, load_audio, trim_silence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKBONE = os.getenv("BACKBONE", "xlsr")
HEAD_PATH = os.getenv("HEAD_PATH", os.path.join(ROOT, "models", f"head_{BACKBONE}.joblib"))
FALLBACK = os.getenv("FALLBACK_MODEL", "MelodyMachine/Deepfake-audio-detection")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class XLSREmbedder:
    """Mean+std pooled hidden states of middle layers (middle layers carry most spoofing cues)."""

    def __init__(self, name="facebook/wav2vec2-xls-r-300m", layers=(6, 9, 12)):
        from transformers import AutoFeatureExtractor, AutoModel
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, output_hidden_states=True).to(DEVICE).eval()
        self.layers = layers

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> np.ndarray:
        x = self.fe(wav, sampling_rate=SR, return_tensors="pt").input_values.to(DEVICE)
        hs = self.model(x).hidden_states
        return torch.cat([t for l in self.layers for t in (hs[l][0].mean(0), hs[l][0].std(0))]).cpu().numpy()


class NIIEmbedder:
    """TODO (task T2): load nii-yamagishilab/mms-300m-anti-deepfake (fairseq==0.12.2, separate
    Python 3.10 env / Colab), follow the inference snippet on its HF model card, and return the
    pooled SSL features BEFORE its final Linear layer as a 1-D numpy vector.
    Its own score (= real logit) can also be logged as a zero-shot baseline."""

    def __init__(self):
        raise NotImplementedError("NII backend not wired yet - see CLAUDE.md task T2")

    def __call__(self, wav: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def make_embedder(name: str = BACKBONE):
    return {"xlsr": XLSREmbedder, "nii": NIIEmbedder}[name]()


class Detector:
    def __init__(self):
        self.mode = f"trained:{BACKBONE}" if os.path.exists(HEAD_PATH) else "fallback"
        if self.mode != "fallback":
            self.emb = make_embedder()
            self.head = joblib.load(HEAD_PATH)            # sklearn pipeline, class 1 = fake
        else:
            from transformers import pipeline
            self.pipe = pipeline("audio-classification", model=FALLBACK,
                                 device=0 if DEVICE == "cuda" else -1)

    def _fallback_prob(self, w):
        out = self.pipe({"raw": w, "sampling_rate": SR}, top_k=None)
        for o in out:
            if any(k in o["label"].lower() for k in ("fake", "spoof", "synthetic")):
                return o["score"]
        for o in out:
            if any(k in o["label"].lower() for k in ("real", "bonafide", "bona-fide", "human")):
                return 1 - o["score"]
        raise ValueError(f"{FALLBACK}: can't tell which label is fake: {[o['label'] for o in out]}")

    def predict(self, path: str) -> dict:
        wav = trim_silence(load_audio(path))
        ws = chunks(wav)
        if self.mode != "fallback":
            probs = self.head.predict_proba(np.stack([self.emb(w) for w in ws]))[:, 1]
        else:
            probs = np.array([self._fallback_prob(w) for w in ws])
        p = float(0.7 * probs.mean() + 0.3 * probs.max())   # max catches partially synthetic audio
        return {"fake_prob": p, "chunk_probs": probs.round(3).tolist(),
                "duration": round(len(wav) / SR, 1), "mode": self.mode}


class SpeakerMatcher:
    """Optional /enroll feature (SpeechBrain ECAPA). A good clone WILL match the relative -
    similarity is context only, the verdict always comes from Detector."""

    def __init__(self):
        from speechbrain.inference.speaker import EncoderClassifier
        self.enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                  run_opts={"device": DEVICE})

    @torch.no_grad()
    def embed(self, path: str) -> np.ndarray:
        wav = torch.tensor(trim_silence(load_audio(path))).unsqueeze(0)
        e = self.enc.encode_batch(wav).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)

    @staticmethod
    def similarity(a, b) -> float:
        return float(np.dot(a, b))
