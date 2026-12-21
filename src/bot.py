"""Telegram bot: forward a voice message -> verdict 'real / AI-generated'.

  cp .env.example .env   # put BOT_TOKEN there
  python src/bot.py

Commands:
  /start                 - help
  /enroll <name>         - then send a REAL voice note of the relative (optional speaker context)
  (any voice / audio / video note) - check it

Automatic modes (no forwarding):
  * Telegram Business: Settings > Telegram Business > Chatbots > add this bot. Every incoming voice in
    your private chats is checked and the verdict is sent to YOU privately (the sender sees nothing).
  * Groups: add the bot to a family group (make it admin so it sees voices) - it replies under each voice.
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
from aiogram.types import BusinessConnection, Message
from dotenv import load_dotenv

load_dotenv()
from detector import Detector  # noqa: E402  (after load_dotenv so BACKBONE etc. are read)

THRESH_FAKE = float(os.getenv("THRESH_FAKE", 0.65))
THRESH_REAL = float(os.getenv("THRESH_REAL", 0.35))
ENROLL_DB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "enrolled.json")

bot = Bot(os.environ["BOT_TOKEN"])
dp = Dispatcher()
detector = Detector()
print(f"mode={detector.mode}  tuned limits={detector.thresholds}")
try:
    from detector import SpeakerMatcher
    matcher = SpeakerMatcher()
except Exception as e:                       # speechbrain not installed -> skip the feature
    print("SpeakerMatcher disabled:", e)
    matcher = None

MAX_FILE = 20 * 1024 * 1024                  # Telegram does not let bots download more
MIN_SEC = 1.0
SAME_VOICE = 0.5

pending_enroll: dict[int, str] = {}          # user_id -> name waiting for a voice


def both(uz: str, ru: str) -> str:
    return f"🇺🇿 {uz}\n\n🇷🇺 {ru}"


START = both(
    "Ovozli xabarni shu yerga yuboring — u jonli odam ovozimi yoki sun'iy intellekt yasaganmi, tekshirib beraman.\n"
    "/enroll Onam — yaqiningizning haqiqiy ovozini saqlash (keyin ovozli xabarini yuboring).\n"
    "⚠️ Bu maslahat, kafolat emas. Pul so'rashsa, o'zingiz bilgan raqamga qo'ng'iroq qiling.",
    "Перешлите сюда голосовое — я оценю, живой это голос или сделанный нейросетью.\n"
    "/enroll Мама — сохранить настоящий голос близкого (затем отправьте его голосовое).\n"
    "⚠️ Это подсказка, а не гарантия. Если просят деньги, перезвоните сами по известному вам номеру.")
WAIT = "⏳ Tekshiryapman… / Проверяю…"
FAILED = both("⚠️ Bu xabarni tekshirib bo'lmadi. Yana bir bor yuborib ko'ring. Pul so'rashsa, o'zingiz qo'ng'iroq qiling.",
              "⚠️ Не удалось проверить это сообщение. Попробуйте отправить ещё раз. Если просят деньги, перезвоните сами.")
TOO_BIG = both("Fayl juda katta (20 MB dan ko'p). Qisqaroq qismini yuboring.",
               "Файл слишком большой (больше 20 МБ). Отправьте фрагмент покороче.")
TOO_SHORT = both("Xabar juda qisqa. Kamida 3 soniyali ovoz yuboring.",
                 "Сообщение слишком короткое. Отправьте голос хотя бы на 3 секунды.")
NOT_VOICE = both("Menga ovozli xabar yuboring. Yordam: /start", "Отправьте мне голосовое сообщение. Помощь: /start")
NO_ENROLL = both("Ovozlarni solishtirish hozir o'chirilgan.", "Сравнение голосов сейчас отключено.")
RED = both("🔴 Sun'iy intellekt yasagan ovozga o'xshaydi.\nPul yubormang! O'zingiz bilgan raqamga qo'ng'iroq qiling.",
           "🔴 Похоже на голос, сделанный нейросетью.\nНе переводите деньги! Перезвоните сами по известному вам номеру.")
YELLOW = both("🟡 Ishonchim komil emas.\nO'zingiz bilgan raqamga qo'ng'iroq qilib, tekshiring.",
              "🟡 Не уверен.\nПерезвоните сами по известному вам номеру и проверьте.")
GREEN = both("🟢 Jonli ovozga o'xshaydi.\nLekin pul so'rashsa, baribir o'zingiz qo'ng'iroq qiling.",
             "🟢 Похоже на живой голос.\nНо если просят деньги, всё равно перезвоните сами.")
DEMO = "ℹ️ Demo rejim, xato bo'lishi mumkin / Демо-режим, возможны ошибки"


def load_db():
    if not os.path.exists(ENROLL_DB):
        return {}
    with open(ENROLL_DB, encoding="utf-8") as f:
        return json.load(f)


def save_db(db):
    with open(ENROLL_DB, "w", encoding="utf-8") as f:
        json.dump(db, f)


@dp.message(Command("start", "help"))
async def start(m: Message):
    await m.answer("🛡 VoiceGuard\n\n" + START)


@dp.message(Command("enroll"))
async def enroll(m: Message, command: CommandObject):
    if matcher is None:
        return await m.answer(NO_ENROLL)
    name = (command.args or "").strip()[:40] or "Yaqinim"
    pending_enroll[m.from_user.id] = name
    await m.answer(both(f"Endi «{name}»ning haqiqiy ovozli xabarini yuboring.",
                        f"Теперь отправьте настоящее голосовое: «{name}»."))


async def download(media) -> str:
    f = await bot.get_file(media.file_id)
    path = os.path.join(tempfile.mkdtemp(), "in.ogg")
    try:
        await bot.download_file(f.file_path, path)
    except Exception:
        shutil.rmtree(os.path.dirname(path), ignore_errors=True)
        raise
    return path


def verdict_text(p: float) -> str:
    """Bands only: the score is not a calibrated probability, so no percentages for users."""
    return RED if p >= THRESH_FAKE else GREEN if p <= THRESH_REAL else YELLOW


@dp.message(F.voice | F.audio | F.video_note)
async def on_voice(m: Message):
    media = m.voice or m.audio or m.video_note
    if (media.file_size or 0) > MAX_FILE:
        return await m.answer(TOO_BIG)
    if media.duration < MIN_SEC:
        return await m.answer(TOO_SHORT)
    status = await m.answer(WAIT)
    path = None
    try:
        path = await download(media)
        await process(m, status, path)
    except Exception:
        logging.exception("voice check failed")
        await status.edit_text(FAILED)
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
        return await status.edit_text(both(f"✅ «{name}» ovozi saqlandi.", f"✅ Голос «{name}» сохранён."))

    await status.edit_text(await analyze(uid, path))


async def analyze(uid: int, path: str) -> str:
    """Run the detector (+ speaker context) and return the user-facing text."""
    loop = asyncio.get_running_loop()
    r = await loop.run_in_executor(None, detector.predict, path)
    if r["duration"] < MIN_SEC:              # nothing left after trimming silence
        return TOO_SHORT
    logging.info("score=%.3f windows=%s mode=%s", r["fake_prob"], r["chunk_probs"], r["mode"])
    lines = [verdict_text(r["fake_prob"])]

    refs = load_db().get(str(uid), {}) if matcher is not None else {}
    if refs:
        e = await loop.run_in_executor(None, matcher.embed, path)
        name, sim = max(((n, matcher.similarity(e, np.array(v))) for n, v in refs.items()),
                        key=lambda t: t[1])
        if sim > SAME_VOICE and r["fake_prob"] >= THRESH_FAKE:
            lines.append(both(f"‼️ Ovoz «{name}»ga o'xshaydi, lekin sun'iylik belgilari bor. Firibgarlar aynan shunday qiladi!",
                              f"‼️ Голос похож на «{name}», но есть признаки синтеза. Именно так действуют мошенники!"))
        elif sim > SAME_VOICE:
            lines.append(both(f"👤 Ovoz «{name}»ga o'xshaydi. Bu uning o'zi ekanini isbotlamaydi.",
                              f"👤 Голос похож на «{name}». Это не доказывает, что говорит именно этот человек."))
        else:
            lines.append(both("👤 Saqlangan ovozlarga o'xshamaydi.", "👤 Не похож на сохранённые голоса."))
    if r["mode"] == "fallback":
        lines.append(DEMO)
    return "\n\n".join(lines)


async def check_media(media, uid: int) -> str:
    """Download + analyze + cleanup; always returns text (errors become friendly replies)."""
    if (media.file_size or 0) > MAX_FILE:
        return TOO_BIG
    if media.duration < MIN_SEC:
        return TOO_SHORT
    path = None
    try:
        path = await download(media)
        return await analyze(uid, path)
    except Exception:
        logging.exception("auto check failed")
        return FAILED
    finally:
        if path:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


# ---- automatic mode 1: Telegram Business (bot sits inside the user's own account) ----
owners: dict[str, int] = {}                  # business_connection_id -> owner chat id


@dp.business_connection()
async def on_connection(c: BusinessConnection):
    if c.is_enabled:
        owners[c.id] = c.user_chat_id
        await bot.send_message(c.user_chat_id, "🛡 VoiceGuard ulandi / подключён.\n\n" + both(
            "Endi sizga kelgan har bir ovozli xabar avtomatik tekshiriladi. Natija faqat sizga keladi.",
            "Теперь каждое входящее голосовое автоматически проверяется. Результат приходит только вам."))
    else:
        owners.pop(c.id, None)


@dp.business_message(F.voice | F.audio | F.video_note)
async def on_business_voice(m: Message):
    cid = m.business_connection_id
    if cid not in owners:
        owners[cid] = (await bot.get_business_connection(cid)).user_chat_id
    owner = owners[cid]
    if m.from_user and m.from_user.id == owner:          # our own outgoing voice
        return
    text = await check_media(m.voice or m.audio or m.video_note, owner)
    who = m.chat.full_name or "?"
    quiet = text.startswith("🇺🇿 🟢")                      # green: silent notification, red/yellow: loud
    await bot.send_message(owner, f"📩 {who}\n\n{text}", disable_notification=quiet)


# ---- automatic mode 2: group chats (reply under each voice) ----
@dp.message(F.chat.type.in_({"group", "supergroup"}), F.voice | F.audio | F.video_note)
async def on_group_voice(m: Message):
    text = await check_media(m.voice or m.audio or m.video_note, m.from_user.id)
    await m.reply(text)


@dp.message(F.chat.type == "private")
async def other(m: Message):
    await m.answer(NOT_VOICE)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types()))
