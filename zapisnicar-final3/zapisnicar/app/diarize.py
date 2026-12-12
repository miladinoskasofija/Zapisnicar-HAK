"""
Дијаризација со pyannote: кој зборува и кога.

Работи ако:
  1. е инсталиран pyannote.audio (requirements-ml.txt), и
  2. е поставен HF_TOKEN (Hugging Face клуч), со прифатени услови за моделот
     pyannote/speaker-diarization-3.1 на huggingface.co.
Ако нешто од ова недостасува, apps продолжува без дијаризација (обично сечење на делови).
"""
import os

PIPELINE_NAME = os.environ.get("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
MAX_TURN = float(os.environ.get("MAX_TURN_SECONDS", "25"))  # Whisper најдобро работи до ~30 s
MIN_TURN = 0.6

_pipeline = None
_error = None


def available() -> bool:
    return _load() is not None


def status() -> str:
    _load()
    return "вклучена" if _pipeline is not None else f"исклучена ({_error})"


def _load():
    global _pipeline, _error
    if _pipeline is not None or _error is not None:
        return _pipeline
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        _error = "нема HF_TOKEN"
        return None
    try:
        from pyannote.audio import Pipeline
    except Exception:
        _error = "pyannote.audio не е инсталиран"
        return None
    try:
        try:
            _pipeline = Pipeline.from_pretrained(PIPELINE_NAME, token=token)          # pyannote 4.x
        except TypeError:
            _pipeline = Pipeline.from_pretrained(PIPELINE_NAME, use_auth_token=token)  # pyannote 3.x
        if _pipeline is None:
            _error = "моделот не се вчита (прифатете ги условите на huggingface.co)"
    except Exception as e:
        _pipeline, _error = None, f"грешка при вчитување: {e}"
    return _pipeline


def turns(wav_path: str, num_speakers: int | None = None):
    """Враќа листа (почеток, крај, говорник) во секунди, споени и исечени за Whisper."""
    pipe = _load()
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    out = pipe(wav_path, **kwargs)
    ann = getattr(out, "speaker_diarization", out)   # pyannote 4.x враќа објект, 3.x Annotation
    raw = [(t.start, t.end, spk) for t, _, spk in ann.itertracks(yield_label=True)]
    return postprocess(raw)


def postprocess(raw):
    """Ги спојува соседните делови од ист говорник и ги сече предолгите на делови до MAX_TURN."""
    raw = sorted(raw)
    merged = []
    for s, e, spk in raw:
        if merged and merged[-1][2] == spk and s - merged[-1][1] < 1.0:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, spk])
    # говорниците по редослед на појавување: SPEAKER_03 → Говорник 1
    names = {}
    for _, _, spk in merged:
        names.setdefault(spk, f"Говорник {len(names) + 1}")
    out = []
    for s, e, spk in merged:
        if e - s < MIN_TURN:
            continue
        t = s
        while t < e:
            end = min(t + MAX_TURN, e)
            out.append((round(t, 2), round(end, 2), names[spk]))
            t = end
    return out
