"""Genel dil yeteneği için kısa soru-cevap seti (sıkıştırma sonrası ne kadar korunuyor?).

    python train/gen_qa.py gen       # Qwen3-14B ile aday sorular -> data/commands/qa_raw.jsonl
    python train/gen_qa.py finalize  # elle inceleme sonucu (DROP listesi) -> data/commands/qa.jsonl

Cevaplar tek kelime / kısa ifade; değerlendirmede model cevabında `answer`
ya da `aliases`'tan biri (küçük harf, noktalama atılmış) geçiyorsa doğru sayılır.
DROP: elle incelemede yanlış, belirsiz, zamana bağlı ya da çok zor bulunan
soruların id'leri (gerekçeleri yanında).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_data import ollama_chat  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "commands" / "qa_raw.jsonl"
OUT = ROOT / "data" / "commands" / "qa.jsonl"

CATEGORIES = [
    ("geography", "capitals, continents, oceans, famous rivers/mountains, countries"),
    ("science", "basic physics, chemistry, biology, astronomy facts a high-school student knows"),
    ("math", "very simple arithmetic and counting (answer is a number)"),
    ("language", "opposites, plurals, synonyms, simple English grammar or word facts"),
    ("everyday", "common-sense everyday knowledge (colors, animals, days, months, body, food)"),
    ("history_culture", "very famous historical/cultural facts (who wrote/painted/invented, famous years)"),
]
PER_CAT = 20

SYSTEM = """You write quiz questions for testing a very small language model.
Each question must be simple, unambiguous, timeless (no facts that change over time) and have ONE short, verifiable
answer (a single word, number or short name). Provide a few acceptable alternative spellings in "aliases"
(e.g. "4" and "four"). Do not repeat questions."""


def cmd_gen():
    fmt = {"type": "object", "properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"},
                                         "aliases": {"type": "array", "items": {"type": "string"}}},
        "required": ["question", "answer", "aliases"]}}}, "required": ["items"]}
    rows = []
    for cat, desc in CATEGORIES:
        content, _ = ollama_chat([{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": f"Write {PER_CAT} questions. Topic: {desc}. "
                                                              "Return JSON {\"items\": [...]}"}],
                                 fmt, temperature=0.7, num_predict=3000)
        items = json.loads(content)["items"]
        for it in items:
            rows.append({"id": len(rows), "category": cat, "question": it["question"].strip(),
                         "answer": it["answer"].strip(), "aliases": [a.strip() for a in it["aliases"]]})
        print(cat, len(items))
    with open(RAW, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("toplam", len(rows), "->", RAW)


# Elle inceleme sonucu atılanlar: {id: gerekçe}
DROP: dict[int, str] = {
    3: "en uzun nehir tartışmalı (Nil / Amazon)",
    14: "Güney Afrika'nın üç başkenti var",
    19: "'mexico' alias'ı fazla gevşek",
    20: "alias listesinde yanlış cevap ('gold')",
    32: "yanlış: yapı+işlev = anatomi+fizyoloji",
    62: "eş anlamlı sorusu açık uçlu", 65: "eş anlamlı sorusu açık uçlu",
    68: "eş anlamlı sorusu açık uçlu", 71: "eş anlamlı sorusu açık uçlu",
    74: "eş anlamlı sorusu açık uçlu", 77: "eş anlamlı sorusu açık uçlu",
    75: "belirsiz (dark / heavy)",
    86: "29 ile aynı soru", 90: "2 ile aynı soru",
    89: "belirsiz (elma kırmızı/yeşil)",
    92: "belirsiz (çekirdekli birçok meyve var)",
    93: "yanlış: 'summer' en uzun günün adı değil (yaz gündönümü)",
    95: "belirsiz (cyan/teal/turquoise)",
    97: "belirsiz (cream/milk)",
    110: "tartışmalı (Newcomen / Watt)",
    118: "yanlış: Babbage'ın makinesi stored-program değildi",
}
# Elle düzeltilen alias listeleri (gevşek/yanlış alias'lar çıkarıldı, eksikler eklendi)
FIX_ALIASES: dict[int, list[str]] = {
    21: ["nitrogen gas", "n2"],
    60: [],
    72: ["young"],
    78: ["incorrect"],
    109: ["eliot", "t.s. eliot"],
    117: ["salinger", "jd salinger"],
}


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t.lower())).strip()


def cmd_finalize():
    rows = [json.loads(l) for l in open(RAW, encoding="utf-8")]
    seen, out = set(), []
    for r in rows:
        if r["id"] in DROP:
            continue
        q = norm(r["question"])
        if q in seen:
            continue
        seen.add(q)
        aliases = FIX_ALIASES.get(r["id"], r["aliases"])
        aliases = sorted({a.lower() for a in aliases if a and a.lower() != r["answer"].lower()})
        out.append({"question": r["question"], "answer": r["answer"], "aliases": aliases,
                    "category": r["category"]})
    with open(OUT, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"ham {len(rows)}, atılan (DROP) {len(DROP)}, tekrar {len(rows) - len(DROP) - len(out)}, "
          f"kalan {len(out)} -> {OUT}")


if __name__ == "__main__":
    {"gen": cmd_gen, "finalize": cmd_finalize}[sys.argv[1]]()
