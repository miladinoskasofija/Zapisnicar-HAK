"""
GLiNER (gliner-ner на серверот на VEZILKA): наоѓа лични податоци во текстот.
Се повикува преку /v1/chat/completions со текстот како порака од корисникот;
одговорот е JSON {"entities":[{"text","label","start","end","score"}]}.
Qwen4 паралелно го вади видот на прекршокот/спорот, суми и датуми.
Ако GLiNER не одговори, Qwen4 ја врши целата работа.
"""
import asyncio
import json
import os
import re

GLINER_MODEL = os.environ.get("GLINER_MODEL", "gliner-ner")
THRESHOLD = float(os.environ.get("GLINER_THRESHOLD", "0.35"))
MASKED = {"лице", "адреса", "место"}  # овие се маскираат; другите се прикажуваат како факти
engine_used = "Qwen4"

_RULES = [
    ("лице", ("person", "лице", "name", "име", "per")),
    ("адреса", ("address", "адреса", "street", "улица")),
    ("место", ("location", "city", "place", "loc", "gpe", "место", "град")),
    ("организација", ("organization", "organisation", "org", "company", "организација", "фирма")),
    ("датум", ("date", "датум", "time")),
    ("сума", ("money", "amount", "сума", "износ")),
    ("прекршок", ("crime", "offense", "offence", "прекршок", "дело")),
]


def map_label(label: str) -> str:
    l = (label or "").lower()
    for kind, keys in _RULES:
        if any(k == l or k in l for k in keys):
            return kind
    return "друго"


def _chunks(text, size=1500):
    parts, cur = [], ""
    for para in re.split(r"(\n+)", text):
        if len(cur) + len(para) > size and cur:
            parts.append(cur); cur = ""
        cur += para
    if cur.strip():
        parts.append(cur)
    return parts


async def _gliner(client, text):
    out = []
    for part in _chunks(text):
        r = await client.chat.completions.create(model=GLINER_MODEL,
                                                 messages=[{"role": "user", "content": part}])
        raw = r.choices[0].message.content or ""
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else {}
        for e in data.get("entities", []):
            if e.get("text") and float(e.get("score", 1)) >= THRESHOLD:
                out.append({"text": e["text"].strip(), "type": map_label(e.get("label", ""))})
    return out


QWEN_ALL = """Најди ги следниве податоци во текстот на судски/официјален документ.
Врати САМО JSON, без друг текст:
{"entities": [{"text": "точно како во текстот", "type": "лице|адреса|место|организација|датум|сума|прекршок"}]}
- "лице": имиња и презимиња на физички лица (НЕ функции како „судијата“, НЕ службени лица во улога).
- "адреса": улица и број. "место": место на живеење на лице, не седиштето на судот.
- "прекршок": видот на прекршокот, кривичното дело или спорот (на пример „надомест на штета од сообраќајна незгода“).
"""

QWEN_FACTS = """Од текстот на судскиот документ извади ги само: видот на прекршокот/спорот, сумите и датумите.
Врати САМО JSON, без друг текст:
{"entities": [{"text": "точно како во текстот", "type": "прекршок|сума|датум"}]}
"""


async def _qwen(client, model, text, prompt):
    r = await client.chat.completions.create(
        model=model, max_tokens=32768,
        messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text[:20000]}])
    raw = r.choices[0].message.content or ""
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)).get("entities", []) if m else []


async def find_entities(text, client, chat_model):
    """Враќа листа {text, type}. GLiNER за лични податоци + Qwen4 за факти; резерва: само Qwen4."""
    global engine_used
    gl, facts = await asyncio.gather(_gliner(client, text), _qwen(client, chat_model, text, QWEN_FACTS),
                                     return_exceptions=True)
    if isinstance(gl, Exception):
        engine_used = "Qwen4"
        try:
            return await _qwen(client, chat_model, text, QWEN_ALL)
        except Exception:
            return []
    engine_used = "GLiNER + Qwen4"
    return gl + ([] if isinstance(facts, Exception) else facts)
