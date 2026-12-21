"""VoiceGuard LIVE: browser mic (or a played file) -> rolling 4 s windows -> verdict updated every second.

  python src/live_server.py          # then open http://localhost:8000
Demo: talk (green) -> play a clone on the speaker/file button (gauge swings to red).
"""
import asyncio
import os
import sys
import tempfile
import time

import numpy as np
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvicorn  # noqa: E402
from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402

from audio_utils import SR, save_wav, telegram_roundtrip, trim_silence  # noqa: E402
from detector import Detector  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESH_FAKE = float(os.getenv("THRESH_FAKE", 0.65))
THRESH_REAL = float(os.getenv("THRESH_REAL", 0.35))
WIN = 4 * SR              # analysed window
BUF = 8 * SR              # rolling buffer; silence is trimmed out of it like predict() does
STEP = 1.0                # seconds between verdicts
MIN_RMS = 0.008           # below this we call it silence

app = FastAPI()
detector = Detector()
print(f"mode={detector.mode}")


def score(wav: np.ndarray) -> float:
    """Opus round-trip first (like all training data), then the detector."""
    wav = trim_silence(wav)                                  # same as predict(): pauses are not speech
    if len(wav) < 3 * SR:
        return None
    d = tempfile.mkdtemp()
    p = os.path.join(d, "w.wav")
    save_wav(p, wav)
    try:
        wav = telegram_roundtrip(p)
    finally:
        try:
            os.remove(p); os.rmdir(d)
        except OSError:
            pass
    return detector.predict_window(wav[-WIN:])


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "live.html"))


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    await sock.send_json({"type": "hello", "fake": THRESH_FAKE, "real": THRESH_REAL, "mode": detector.mode})
    buf = np.zeros(0, dtype=np.float32)
    last = 0.0
    loop = asyncio.get_running_loop()
    try:
        while True:
            data = await sock.receive_bytes()                       # int16 PCM @ 16 kHz
            buf = np.concatenate([buf, np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768])[-BUF:]
            if len(buf) < WIN or time.time() - last < STEP:
                continue
            last = time.time()
            w = buf.copy()
            rms = float(np.sqrt(np.mean(w[-SR:] ** 2)))
            if rms < MIN_RMS:
                await sock.send_json({"type": "silence", "rms": rms})
                continue
            p = await loop.run_in_executor(None, score, w)
            if p is None:                                           # not enough actual speech yet
                await sock.send_json({"type": "silence", "rms": rms})
                continue
            print(f"score={p:.3f} rms={rms:.3f}", flush=True)
            await sock.send_json({"type": "score", "p": p, "rms": rms})
    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
