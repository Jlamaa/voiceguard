# CLAUDE.md — context for Claude Code

Hackathon project **VoiceGuard**: Telegram bot that tells whether a forwarded voice message is a real
human voice or an AI voice clone (Uzbek). Full requirements and decisions: **PLAN.md** — read it first.
Deadline is tight: prefer working, simple code over elegant code. Team talks in Russian.

## Layout
- `src/audio_utils.py` — ffmpeg decode to 16 kHz mono, Opus round-trip (Telegram codec), chunking
- `src/detector.py` — `Detector.predict(path)` (CONTRACT, don't change the signature), backbones, SpeakerMatcher
- `src/embed.py` — cache embeddings to `models/emb_<backbone>.npz`
- `src/train_eval.py` — speaker-split / leave-one-generator-out eval, EER, recall@FPR → `docs/results.md`; `--fit_all` saves the head
- `src/bot.py` — aiogram 3 bot (`python src/bot.py`, token in `.env`); auto modes: Telegram Business (`business_message`, verdict goes to the account owner) and group replies; shared logic in `analyze()`
- `src/live_server.py` + `web/live.html` — live demo: browser mic/file -> WebSocket -> rolling 4 s windows -> `Detector.predict_window` (python src/live_server.py, http://localhost:8000)
- `scripts/gen_fakes_f5.py` — generate F5-TTS Uzbek fakes (GPU / Colab)

Run scripts from the repo root; `src/` modules import each other by plain name (run as `python src/x.py`).

## Rules
- Every training sample (real AND fake) goes through `telegram_roundtrip` — never remove this.
- Splits are by speaker; held-out generator protocol must stay.
- Never commit `.env`, `data/`, `models/*.joblib|*.npz`.
- Don't print probabilities as calibrated truth in user-facing text; keep 🟢🟡🔴 bands + "call back yourself".

## Open tasks
- **T1** Smoke-test end to end: install requirements, run bot on fallback, forward a real voice note. Verify the
  fallback model's `id2label` and fix `_fallback_prob` if 'fake' is not detected by name.
- **T2** Implement `NIIEmbedder` in `src/detector.py` for `nii-yamagishilab/mms-300m-anti-deepfake`: follow the
  inference snippet on the HF model card (fairseq==0.12.2, likely needs a separate Python 3.10 env/Colab).
  Return pooled features before the final Linear layer; also expose its own score for a zero-shot baseline row.
- **T3** Chatterbox Uzbek generation script (`scripts/gen_fakes_chatterbox.py`), same output layout as F5.
- **T4** Pick THRESH_FAKE / THRESH_REAL from eval: THRESH_FAKE so false alarms on real ≤ 2%.
- **T5** Demo polish: bot message text in Uzbek + Russian; handle audio > 60 s (cap windows), errors → friendly reply.
- **T6** Pitch numbers: script that prints the docs/results.md table nicely + a ROC plot per held-out generator.

## Status
- Live demo + Business/group auto modes added (merged to main). Tested only with stub/tone; NOT yet tested with a real mic, real voices/clones, or a real bot token.
- Real trained head (`models/head_xlsr.joblib/.json`, from a teammate) loads and runs; quality on live mic audio unknown (domain shift vs Telegram voices is the main risk).
- Code compiles; Opus round-trip tested with ffmpeg. XLS-R backbone + trained head load and run on this machine.
