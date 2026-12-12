"""Записничар: македонски говор → официјален записник + анонимизирана верзија."""
import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

from . import diarize, ner


def _load_dotenv():
    """Ги чита вредностите од .env (во папката на проектот), за да не мора рачно да се внесуваат."""
    from pathlib import Path as _P
    for p in (_P.cwd() / ".env", _P(__file__).resolve().parent.parent / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break


_load_dotenv()

BASE_URL = os.environ.get("LLM_BASE_URL") or os.environ.get("LITELLM_BASE_URL") or "https://litellm.vezilka.ai/v1"
API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("LITELLM_API_KEY") or ""
MODEL_CHAT = (os.environ.get("MODEL_CHAT") or os.environ.get("QWEN_MODEL") or "qwen4-4").strip()
MODEL_STT = os.environ.get("MODEL_STT", "whisper").strip()
# На серверот на VEZILKA моделот се вика qwen4-4, а Moonshine е само за англиски.
if MODEL_CHAT == "qwen4":
    MODEL_CHAT = "qwen4-4"
if MODEL_STT.startswith("moonshine"):
    MODEL_STT = "whisper"
print(f"[Записничар] говор: {MODEL_STT} · записник: {MODEL_CHAT}")
CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "25"))
MAX_UPLOAD_MINUTES = int(os.environ.get("MAX_UPLOAD_MINUTES", "20"))

STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="Записничар")
client = AsyncOpenAI(base_url=BASE_URL or None, api_key=API_KEY or "missing", timeout=900)


# ---------------------------------------------------------------- аудио помошни
def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "ffmpeg грешка")


def duration_seconds(path: str) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nw=1:nk=1", path], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def silence_cuts(wav: str, dur: float, target: float, max_len: float = 29.0):
    """Точки за сечење на паузите во говорот, околу target секунди, никогаш подолго од max_len."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", wav, "-af", "silencedetect=noise=-32dB:d=0.35",
                        "-f", "null", "-"], capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    mids = [(a + b) / 2 for a, b in zip(starts, ends)]
    cuts, pos = [], 0.0
    while dur - pos > max_len:
        window = [m for m in mids if pos + target * 0.5 <= m <= pos + max_len]
        # паузата најблиску до target; ако нема пауза, сечи на max_len
        cut = min(window, key=lambda m: abs(m - (pos + target))) if window else pos + max_len
        cuts.append(cut)
        pos = cut
    edges = [0.0] + cuts + [dur]
    return list(zip(edges[:-1], edges[1:]))


JUNK = re.compile(r"^[\s\W]*(\[[^\]]*\]|\([^)]*\))?[\s\W]*$")


def clean_text(t: str) -> str:
    """Ги отстранува ознаките што Whisper ги измислува во тишина, на пример [музика]."""
    t = re.sub(r"\[(музика|music|смеа|аплауз|тишина)[^\]]*\]", "", t, flags=re.I)
    t = re.sub(r"[^\u0400-\u04FFA-Za-z0-9\s.,!?;:\-–„“\"'()%/]", "", t)  # само кирилица и латиница
    t = re.sub(r"\s{2,}", " ", t).strip()
    return "" if JUNK.match(t) or len(re.findall(r"\w", t)) < 2 else t


async def stt_wav(path: str) -> str:
    data = Path(path).read_bytes()
    models = [MODEL_STT] + (["whisper"] if MODEL_STT != "whisper" else [])
    last = None
    for model in models:
        for attempt in range(3):
            try:
                r = await client.audio.transcriptions.create(
                    model=model, file=("audio.wav", data, "audio/wav"), language="mk")
                return (r.text or "").strip()
            except Exception as e:
                last = e
                if "en-only" in str(e) or "model" in str(e).lower() and "not" in str(e).lower():
                    break  # овој модел не може, пробај го следниот
                await asyncio.sleep(3 * (attempt + 1))
    raise last


# ---------------------------------------------------------------- страници
@app.get("/")
async def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    return {"ok": True, "stt": MODEL_STT, "diarization": diarize.status()}


# ---------------------------------------------------------------- 1. говор во текст
@app.post("/api/segment")
async def segment(audio: UploadFile = File(...)):
    """Еден краток дел снимен во живо (за еден говорник) → текст."""
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "in")
        Path(src).write_bytes(await audio.read())
        wav = os.path.join(d, "a.wav")
        try:
            ffmpeg("-i", src, "-ac", "1", "-ar", "16000", wav)
            return {"text": clean_text(await stt_wav(wav))}
        except Exception as e:
            raise HTTPException(502, f"Транскрипцијата не успеа: {e}")


@app.post("/api/upload")
async def upload(audio: UploadFile = File(...), speakers: int = Form(0)):
    """Цела снимка → (pyannote: кој зборува кога) → Whisper по делови → транскрипт, со напредок во живо."""
    d = tempfile.mkdtemp()
    src = os.path.join(d, "in")
    Path(src).write_bytes(await audio.read())

    async def gen():
        try:
            dur = duration_seconds(src)
            if dur > MAX_UPLOAD_MINUTES * 60:
                yield json.dumps({"type": "error", "message": f"Снимката е подолга од {MAX_UPLOAD_MINUTES} минути. Исечете дел за демото."}, ensure_ascii=False) + "\n"
                return
            wav = os.path.join(d, "full.wav")
            ffmpeg("-i", src, "-ac", "1", "-ar", "16000", wav)

            parts = []  # (почеток, крај, говорник, патека)
            if diarize.available():
                yield json.dumps({"type": "stage", "message": "Препознавам кој зборува (pyannote)…"}, ensure_ascii=False) + "\n"
                turns = await asyncio.to_thread(diarize.turns, wav, speakers or None)
                for i, (s0, e0, spk) in enumerate(turns):
                    p = os.path.join(d, f"t{i:04d}.wav")
                    ffmpeg("-ss", str(s0), "-to", str(e0), "-i", wav, p)
                    parts.append((s0, e0, spk, p))
            else:
                for i, (s0, e0) in enumerate(silence_cuts(wav, dur, CHUNK_SECONDS)):
                    p = os.path.join(d, f"c{i:04d}.wav")
                    ffmpeg("-ss", f"{s0:.2f}", "-to", f"{e0:.2f}", "-i", wav, p)
                    parts.append((round(s0, 2), round(e0, 2), "", p))

            yield json.dumps({"type": "start", "chunks": len(parts), "duration": dur,
                              "diarization": diarize.available()}) + "\n"
            for i, (s0, e0, spk, p) in enumerate(parts):
                text = clean_text(await stt_wav(p))
                yield json.dumps({"type": "chunk", "index": i, "start": s0, "end": e0, "speaker": spk,
                                  "text": text}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n"
        finally:
            shutil.rmtree(d, ignore_errors=True)

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ---------------------------------------------------------------- 2. записник
class Seg(BaseModel):
    speaker: str = ""
    text: str


class MinutesBody(BaseModel):
    meta: dict = {}
    segments: list[Seg]


MINUTES_PROMPT = """Ти си искусен записничар во македонска институција (суд, општина, Собрание, нотар).
Од транскриптот правиш ОФИЦИЈАЛЕН ЗАПИСНИК на стандарден македонски јазик.

ПРАВИЛА:
- Користи САМО информации од транскриптот и од податоците за седницата. Ништо не измислувај.
- Поправи ги правописните и граматичките грешки од автоматската транскрипција, без да ја менуваш содржината.
- Ако говорникот не е означен, обиди се да го препознаеш од контекстот (на пример „Има збор пратеникот X“). Ако не можеш, напиши „Говорник“.
- Ако нешто не е јасно од аудиото, означи го со [нејасно].
- Пиши во трето лице, формално („Судијата констатира дека...“, „Сведокот изјави дека...“).

ФОРМАТ (markdown):
# ЗАПИСНИК
**Институција:** ... **Предмет/седница:** ... **Датум:** ...
**Присутни:** ...

## Тек на рочиштето/седницата
Нумерирани точки, хронолошки, со говорникот подебелен.

## Заклучоци и одлуки
Точки. Ако нема донесени одлуки, напиши „Не се донесени одлуки.“

## Забелешки
Делови означени како [нејасно] или други напомени за проверка од записничарот.
"""


def format_transcript(segs):
    lines = []
    for s in segs:
        who = s.speaker.strip() or "Говорник"
        if s.text.strip():
            lines.append(f"{who}: {s.text.strip()}")
    return "\n".join(lines)


@app.post("/api/minutes")
async def minutes(body: MinutesBody):
    transcript = format_transcript(body.segments)
    if not transcript:
        raise HTTPException(400, "Нема транскрипт")
    meta = "\n".join(f"{k}: {v}" for k, v in body.meta.items() if str(v).strip())

    async def gen():
        try:
            stream = await client.chat.completions.create(
                model=MODEL_CHAT, stream=True, max_tokens=32768,
                messages=[{"role": "system", "content": MINUTES_PROMPT},
                          {"role": "user", "content": f"ПОДАТОЦИ ЗА СЕДНИЦАТА:\n{meta or '(нема)'}\n\nТРАНСКРИПТ:\n{transcript}"}])
            thinking = False
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if not thinking and (getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)):
                    thinking = True
                    yield json.dumps({"type": "thinking"}) + "\n"
                if delta.content:
                    yield json.dumps({"type": "token", "text": delta.content}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "message": str(e)}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


# ---------------------------------------------------------------- 3. анонимизација
class TextBody(BaseModel):
    text: str


# Правила што не зависат од модел (сигурни и брзи)
REGEX_RULES = [
    (re.compile(r"\b\d{13}\b"), "[ЕМБГ]", "ЕМБГ"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[е-пошта]", "е-пошта"),
    (re.compile(r"(?:\+389[\s/-]?|\b0)7\d[\s/-]?\d{3}[\s/-]?\d{3}\b"), "[телефон]", "телефон"),
    (re.compile(r"\bMK\d{2}\s?(?:\d{3}\s?){5}\b|\b\d{3}-\d{10}-\d{2}\b"), "[сметка]", "сметка"),
]

def initials(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    return "".join(p[0].upper() + "." for p in parts) or "[лице]"


def mask_for(ent):
    t = ent.get("type", "")
    if t == "лице":
        return initials(ent["text"])
    return {"адреса": "[адреса]", "место": "[место]"}.get(t, "[податок]")


@app.post("/api/anonymize")
async def anonymize(body: TextBody):
    text = body.text
    found = []
    for rx, repl, kind in REGEX_RULES:
        for m in rx.finditer(text):
            found.append({"text": m.group(0), "mask": repl, "type": kind})
    facts = []
    for e in await ner.find_entities(text, client, MODEL_CHAT):
        if not e.get("text") or e["text"] not in text:
            continue
        if e.get("type") in ner.MASKED:
            found.append({"text": e["text"], "mask": mask_for(e), "type": e["type"]})
        else:
            facts.append({"text": e["text"], "type": e.get("type", "")})
    # подолгите прво, за „Марко Петровски“ да се замени пред „Марко“
    uniq = {}
    for f in sorted(found, key=lambda f: -len(f["text"])):
        uniq.setdefault(f["text"], f)
    # имињата на институциите (суд, фирма) остануваат цели: „Скопје“ во „Основен суд Скопје“ не се маскира
    protected = sorted({f["text"] for f in facts if f["type"] == "организација"}, key=len, reverse=True)
    out = text
    for i, p in enumerate(protected):
        out = out.replace(p, f"\x00{i}\x00")
    for t, f in uniq.items():
        if any(t in p for p in protected) and t not in out:
            continue
        out = out.replace(t, f["mask"])
    for i, p in enumerate(protected):
        out = out.replace(f"\x00{i}\x00", p)
    uniq = {t: f for t, f in uniq.items() if f["mask"] in out}
    seen, uniq_facts = set(), []
    for f in facts:
        if (f["text"], f["type"]) not in seen:
            seen.add((f["text"], f["type"])); uniq_facts.append(f)
    return {"text": out, "entities": list(uniq.values()), "facts": uniq_facts, "engine": ner.engine_used}


# ---------------------------------------------------------------- 4. Word документ
class ExportBody(BaseModel):
    text: str
    filename: str = "zapisnik"


@app.post("/api/export")
async def export(body: ExportBody):
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    def add_runs(par, line):
        for i, part in enumerate(re.split(r"\*\*", line)):
            if part:
                par.add_run(part).bold = (i % 2 == 1)

    for line in body.text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("# "):
            doc.add_heading(s[2:], level=0)
        elif s.startswith("## "):
            doc.add_heading(s[3:], level=1)
        elif re.match(r"^[-*•]\s+", s):
            add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^[-*•]\s+", "", s))
        elif re.match(r"^\d+[.)]\s+", s):
            add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+[.)]\s+", "", s))
        else:
            add_runs(doc.add_paragraph(), s)
    doc.add_paragraph()
    doc.add_paragraph("Записничар: ________________          Претседавач/судија: ________________")

    buf = io.BytesIO()
    doc.save(buf)
    safe = re.sub(r"[^\w\- ]", "", body.filename) or "zapisnik"
    return Response(buf.getvalue(),
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="{safe}.docx"'})
