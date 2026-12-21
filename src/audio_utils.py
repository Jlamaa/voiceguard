"""Audio helpers: Telegram OGG/Opus -> 16 kHz mono float32, Opus round-trip augmentation, chunking."""
import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    """Decode any format (ogg/opus, mp3, wav...) via ffmpeg to mono float32 at `sr`."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def telegram_roundtrip(path: str, bitrate: str = "32k") -> np.ndarray:
    """Pass a file through the same codec Telegram uses for voice messages (Opus in OGG).
    IMPORTANT: train on audio after this, otherwise the model learns 'wav vs opus'
    instead of 'real vs synthetic' and fails on real Telegram voices."""
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "v.ogg")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path,
                        "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", bitrate, out],
                       check=True)
        return load_audio(out)


def mp3_telegram_roundtrip(path: str, bitrate: str = "32k") -> np.ndarray:
    """Training only: MP3 first, then the Telegram codec. The public real voices (UzbekVoice) are MP3
    16 kHz mono 48 kbps while clones are clean WAV, so without this the model could learn 'MP3 = real'.
    Files that already are MP3 skip the first step: every sample gets exactly one MP3 pass."""
    if path.lower().endswith(".mp3"):
        return telegram_roundtrip(path, bitrate)
    with tempfile.TemporaryDirectory() as d:
        mp3 = os.path.join(d, "v.mp3")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path,
                        "-ac", "1", "-ar", str(SR), "-c:a", "libmp3lame", "-b:a", "48k", mp3], check=True)
        return telegram_roundtrip(mp3, bitrate)


def trim_silence(wav: np.ndarray, thr: float = 0.01) -> np.ndarray:
    idx = np.where(np.abs(wav) > thr)[0]
    return wav[idx[0]:idx[-1] + 1] if len(idx) else wav


def chunks(wav: np.ndarray, sec: float = 4.0, hop: float = 2.0, sr: int = SR):
    """Split into overlapping windows; short audio is returned as one shorter window.
    Not padded to 4 s: clones are often short, and the model would learn 'silence at the end = fake'."""
    n, h = int(sec * sr), int(hop * sr)
    if len(wav) <= n:
        return [np.pad(wav, (0, max(0, sr - len(wav))))]      # the backbone needs some minimum: 1 s
    starts = list(range(0, len(wav) - n + 1, h))
    if starts[-1] + n < len(wav):          # last window aligned to the end, so the tail is not lost
        starts.append(len(wav) - n)
    return [wav[i:i + n] for i in starts]


def aggregate(probs) -> float:
    """Window probabilities -> one score per message. Used by the bot AND by train_eval.py, so that the
    tuned thresholds fit what the bot computes. Max catches partially synthetic audio."""
    probs = np.asarray(probs)
    return float(0.7 * probs.mean() + 0.3 * probs.max())


def save_wav(path: str, wav: np.ndarray, sr: int = SR):
    sf.write(path, wav, sr)
