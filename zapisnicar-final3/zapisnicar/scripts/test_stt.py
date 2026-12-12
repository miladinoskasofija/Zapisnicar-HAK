"""
Брз тест: колку добро моделите на VEZILKA го читаат македонскиот говор.

Употреба:
    pip install openai
    export LLM_BASE_URL=https://...   # од #ресурси
    export LLM_API_KEY=...            # тимскиот клуч
    python test_stt.py snimka.m4a                 # само транскрипција
    python test_stt.py snimka.m4a tekst.txt       # + точност во споредба со точниот текст

Пробува повеќе модели (Moonshine, Whisper). Ако имињата се различни, сменете ги во MODELS
или погледнете ги точните имиња со:  python test_stt.py --models
"""
import os
import re
import subprocess
import sys
import tempfile
import time

from openai import OpenAI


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

MODELS = os.environ.get("STT_MODELS", "whisper").split(",")

client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"], timeout=900)


def to_wav(path):
    """Ако имате ffmpeg, го претвораме во 16 kHz mono WAV. Ако немате, ја праќаме датотеката како што е."""
    try:
        out = os.path.join(tempfile.mkdtemp(), "a.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000", out],
                       check=True)
        return out
    except Exception:
        return path


def words(t):
    t = t.lower().replace("ѐ", "е").replace("ѝ", "и")
    return re.findall(r"[\wѓќѕјљњџ]+", t)


def wer(ref, hyp):
    """Word Error Rate: колкав дел од зборовите е погрешен (0% = совршено)."""
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--models":
        for m in client.models.list().data:
            print(m.id)
        return
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    audio = to_wav(sys.argv[1])
    ref = open(sys.argv[2], encoding="utf-8").read() if len(sys.argv) > 2 else None
    data = open(audio, "rb").read()

    for model in MODELS:
        model = model.strip()
        print(f"\n===== {model} =====")
        t0 = time.time()
        try:
            r = client.audio.transcriptions.create(model=model, file=(os.path.basename(audio), data), language="mk")
        except Exception as e:
            print(f"  ✗ не работи: {e}")
            continue
        print(f"  време: {time.time() - t0:.1f} s")
        print(f"  текст: {r.text}")
        if ref:
            e = wer(ref, r.text)
            print(f"  грешка (WER): {e:.0%}   →   точност ≈ {1 - e:.0%}")
            print("  " + ("✅ одлично" if e < 0.15 else "🟡 употребливо, Qwen4 ќе поправи дел" if e < 0.35 else "🔴 слабо"))


if __name__ == "__main__":
    main()
