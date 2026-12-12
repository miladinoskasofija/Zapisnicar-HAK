# Записничар

Снимка од седница или рочиште на македонски станува официјален записник и анонимизирана верзија. Користи ги моделите на VEZILKA, локално. AI HACK · VEZILKA 2026.

## Како работи (архитектура по предлог на професорот)
1. **pyannote** (дијаризација): кој зборува и кога → „Говорник 1“, „Говорник 2“ (`app/diarize.py`)
2. **Whisper**: секој дел од говорникот → текст (`MODEL_STT`, резерва Moonshine)
3. **Qwen4**: транскрипт → официјален записник (`/api/minutes`)
4. **GLiNER**: имиња, адреси, места, датуми, суми, **прекршоци** (`app/ner.py`). Имињата и адресите се маскираат, прекршоците и датумите се прикажуваат како факти.
5. **Word**: `/api/export`

Ако pyannote не е вклучен, апликацијата сече на делови од 25 s и говорниците се внесуваат рачно.
Ако GLiNER не е достапен, се користи Qwen4 за истата работа.

## Локално
```bash
pip install -r requirements.txt      # треба и ffmpeg на системот
cp .env.example .env                 # пополни ги вредностите
set -a; . ./.env; set +a
python scripts/test_stt.py --models  # точните имиња на моделите
uvicorn app.main:app --reload --port 8000
```
Отвори http://localhost:8000

## pyannote (кој зборува): вклучување
1. Направете профил на **huggingface.co**.
2. Отворете ги страниците на моделите **pyannote/speaker-diarization-3.1** и **pyannote/segmentation-3.0** и кликнете **Agree / Access repository**.
3. Settings → **Access Tokens** → **Create new token** (тип *Read*). Копирајте го.
4. Во `.env` внесете `HF_TOKEN=клучот`.
5. Инсталирајте: `python -m pip install -r requirements-ml.txt` (голема инсталација, околу 1 GB).
6. Рестартирајте ја апликацијата. На http://localhost:8000/health треба да пишува `"diarization": "вклучена"`.

Прашајте ги организаторите дали pyannote веќе работи на нивните сервери. Ако да, тоа е побрзо од локално.

## GLiNER
Ако организаторите го нудат GLiNER преку endpoint, внесете ја адресата во `GLINER_URL`. Ако го инсталиравте `requirements-ml.txt`, GLiNER работи и локално. Инаку, Qwen4 ја врши истата работа.

## Тест на точноста
```bash
python scripts/test_stt.py snimka.m4a tekst.txt
```
`tekst.txt` е точниот текст (на пример пасус од стенографските белешки на sobranie.mk). Скриптата ја печати грешката (WER) и точноста.

## Деплој (RepoRun)
1. Во RepoRun внеси environment values: `LLM_BASE_URL`, `LLM_API_KEY`, `MODEL_CHAT`, `MODEL_STT` (и `HF_TOKEN`, `ENABLE_ML=1` ако сакате pyannote на серверот; бара повеќе меморија).
2. Push, па **Redeploy**, па отвори го endpoint-от и провери.

## Правила за coding агентот
- Моделите се на OpenAI-компатибилен LiteLLM endpoint (`LLM_BASE_URL`). Клучот е само во env, **никогаш во код или Git**.
- Qwen4 размислува долго: max_tokens е висок, streaming е вклучен, timeout-ите се долги. Тимскиот клуч може да праќа само **едно Qwen барање истовремено**.
- RepoRun: секој сервис мора да има `cpus` и `mem_limit`. Не користи `ports` и `env_file`. Слуша на `0.0.0.0:8000`.
