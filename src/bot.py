"""Telegram bot: forward a voice message -> verdict 'real / AI-generated'.

  cp .env.example .env   # put BOT_TOKEN there
  python src/bot.py

Commands:
  /start                 - help
  /enroll <name>         - then send a REAL voice note of the relative (optional speaker context)
  (any voice / audio)    - check it
"""
import asyncio
import json
import logging
import os
import shutil
import tempfile

import numpy as np
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandObject
from aiogram.types import Message
from dotenv import load_dotenv

load_dotenv()
from detector import Detector  # noqa: E402  (after load_dotenv so BACKBONE etc. are read)

THRESH_FAKE = float(os.getenv("THRESH_FAKE", 0.65))
THRESH_REAL = float(os.getenv("THRESH_REAL", 0.35))
ENROLL_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "enrolled.json")

bot = Bot(os.environ["BOT_TOKEN"])
dp = Dispatcher()
detector = Detector()
try:
    from detector import SpeakerMatcher
    matcher = SpeakerMatcher()
except Exception as e:                       # speechbrain not installed -> skip the feature
    print("SpeakerMatcher disabled:", e)
    matcher = None

pending_enroll: dict[int, str] = {}          # user_id -> name waiting for a voice


def load_db():
    return json.load(open(ENROLL_DB)) if os.path.exists(ENROLL_DB) else {}


def save_db(db):
    json.dump(db, open(ENROLL_DB, "w"))


@dp.message(Command("start"))
async def start(m: Message):
    await m.answer(
        "🛡 Ovoz tekshiruvchi / Проверка голоса\n\n"
        "Перешлите сюда голосовое сообщение — я оценю, похоже ли оно на голос, "
        "сгенерированный нейросетью.\n\n"
        "/enroll Mama — затем отправьте НАСТОЯЩЕЕ голосовое родственника, чтобы я сравнивал тембр.\n\n"
        "⚠️ Это подсказка, а не гарантия. При любой просьбе о деньгах перезвоните родственнику сами "
        "по известному вам номеру.")


@dp.message(Command("enroll"))
async def enroll(m: Message, command: CommandObject):
    if matcher is None:
        return await m.answer("Сравнение голосов отключено на сервере.")
    name = (command.args or "").strip() or "Relative"
    pending_enroll[m.from_user.id] = name
    await m.answer(f"Отправьте настоящее голосовое: {name}")


async def download(m: Message) -> str:
    media = m.voice or m.audio
    f = await bot.get_file(media.file_id)
    path = os.path.join(tempfile.mkdtemp(), "in.ogg")
    try:
        await bot.download_file(f.file_path, path)
    except Exception:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        raise
    return path


def verdict_text(p: float) -> str:
    if p >= THRESH_FAKE:
        return f"🔴 Скорее всего СГЕНЕРИРОВАНО ИИ ({p:.0%})"
    if p <= THRESH_REAL:
        return f"🟢 Похоже на живой голос (вероятность синтеза {p:.0%})"
    return f"🟡 Не уверен ({p:.0%}). Перезвоните человеку сами."


@dp.message(F.voice | F.audio)
async def on_voice(m: Message):
    status = await m.answer("⏳ Анализирую…")
    path = None
    try:
        path = await download(m)
        await process(m, status, path)
    except Exception:
        logging.exception("voice check failed")
        await status.edit_text("⚠️ Не удалось проверить это сообщение. Попробуйте отправить его ещё раз.\n"
                               "Если просят деньги — перезвоните человеку сами по известному вам номеру.")
    finally:
        if path:                             # don't keep people's voices on disk
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


async def process(m: Message, status: Message, path: str):
    uid = m.from_user.id
    loop = asyncio.get_running_loop()

    if uid in pending_enroll and matcher is not None:
        name = pending_enroll[uid]
        e = await loop.run_in_executor(None, matcher.embed, path)
        db = load_db(); db.setdefault(str(uid), {})[name] = e.tolist(); save_db(db)
        pending_enroll.pop(uid, None)        # only after success, so a failed voice can be re-sent
        return await status.edit_text(f"✅ Голос «{name}» сохранён.")

    r = await loop.run_in_executor(None, detector.predict, path)
    lines = [verdict_text(r["fake_prob"]),
             f"Длительность: {r['duration']} с · окна: {r['chunk_probs']}"]

    if matcher is not None:
        refs = load_db().get(str(uid), {})
        if refs:
            e = await loop.run_in_executor(None, matcher.embed, path)
            name, sim = max(((n, matcher.similarity(e, np.array(v))) for n, v in refs.items()),
                            key=lambda t: t[1])
            lines.append(f"Тембр похож на «{name}»: {sim:.2f}")
            if sim > 0.5 and r["fake_prob"] >= THRESH_FAKE:
                lines.append("‼️ Голос похож на родственника, но имеет признаки синтеза — "
                             "типичная схема мошенников. Не переводите деньги!")
    if r["mode"] == "fallback":
        lines.append("(демо-режим: базовая модель, не дообучена на узбекском)")
    await status.edit_text("\n".join(lines))


if __name__ == "__main__":
    asyncio.run(dp.start_polling(bot))
