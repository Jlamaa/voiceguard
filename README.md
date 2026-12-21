# VoiceGuard 🛡

Telegram-бот, который проверяет, не клон ли голос в голосовом сообщении (узбекский язык).
Подробный план и требования — [PLAN.md](PLAN.md). Контекст для Claude Code — [CLAUDE.md](CLAUDE.md).

## Быстрый старт
```bash
py -3.11 -m venv .venv; .venv\Scripts\activate         # Linux: python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                         # + ffmpeg в системе
cp .env.example .env                                    # вписать BOT_TOKEN от @BotFather
python src/bot.py                                       # работает сразу (fallback-модель)
```

## Обучение на своих данных
```bash
python src/embed.py --data data --backbone xlsr
python src/train_eval.py --emb models/emb_xlsr.npz --protocol logo     # метрики на невиданном генераторе
python src/train_eval.py --emb models/emb_xlsr.npz --protocol speaker
python src/train_eval.py --emb models/emb_xlsr.npz --fit_all           # подбор C и порогов -> models/head_xlsr.joblib + .json, бот подхватит
```
## Генерация и обучение на Kaggle
1. Положить голоса согласившихся людей в `data/real/<имя>/*.ogg` (по 10+ голосовых от каждого; чем больше людей, тем честнее тест).
2. Создать `data/real/refs.csv`: 1–3 чистых клипа по 3–10 с на человека и их точный текст, без заголовка:
   `Muhammad/1.ogg,"Assalomu alaykum, bugun havo juda yaxshi."`
3. Собрать архив (PowerShell, из корня проекта):
   `tar.exe -a -c -f kaggle_upload.zip --exclude=__pycache__ src scripts data/real`
4. Загрузить его на Kaggle как **приватный** Dataset, импортировать `notebooks/voiceguard_kaggle.ipynb` и запустить ячейки по порядку.
