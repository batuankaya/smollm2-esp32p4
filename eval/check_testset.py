"""Test setindeki her beklenen JSON'un train/command_schema.md (v1.1) kurallarına uyduğunu kontrol eder (şema v2).

Kullanım: python eval/check_testset.py [data/commands/test_draft.jsonl]
train/schema.py varsa onun validate() fonksiyonu da çalıştırılır; reddettikleri yalnızca
UYARI olarak yazılır (başarısızlık sayılmaz) — karar verici kontrol bu dosyadaki v2 kontrolüdür.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
DAYS = {"today", "tomorrow", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

def is_int(v): return isinstance(v, int) and not isinstance(v, bool)
def is_num(v): return isinstance(v, (int, float)) and not isinstance(v, bool)
def is_lstr(v): return isinstance(v, str) and v != "" and v == v.lower()
def pct(v): return is_int(v) and 0 <= v <= 100

def pos_int(v): return is_int(v) and v > 0
def ampm(v): return v is False  # v1.1: yalnızca false yazılır
def stripped(v): return is_lstr(v) and not v.startswith(("to ", "the ", "my "))  # text/label

# Şema v2 (süreler bileşenlerle). intent -> (slot -> kontrol fonksiyonu, kanonik sırada),
# zorunlu gruplar: (grup, missing'e yazılacak ad) — gruptan biri yeterli
SCHEMA = {
    "set_alarm": ({"time": TIME_RE.match, "ampm": ampm, "in_hours": pos_int, "in_minutes": pos_int,
                   "repeat": lambda v: v in {"once", "daily", "weekdays", "weekends"},
                   "label": stripped}, [(["time", "in_hours", "in_minutes"], "time")]),
    "set_timer": ({"hours": pos_int, "minutes": pos_int, "seconds": pos_int, "label": stripped},
                  [(["hours", "minutes", "seconds"], "duration")]),
    "cancel": ({"target": lambda v: v in {"alarm", "timer", "reminder", "all"}, "label": stripped},
               [(["target"], "target")]),
    "light": ({"action": lambda v: v in {"on", "off", "dim", "brighten", "set"}, "room": is_lstr,
               "brightness": pct, "color": is_lstr}, [(["action"], "action")]),
    "thermostat": ({"action": lambda v: v in {"on", "off"}, "celsius": is_num, "delta": is_num,
                    "room": is_lstr}, [(["action", "celsius", "delta"], "celsius")]),
    "media": ({"action": lambda v: v in {"play", "pause", "resume", "stop", "next", "previous",
                                         "volume_up", "volume_down", "set_volume"},
               "query": is_lstr, "volume": pct}, [(["action"], "action")]),  # query: baştaki "the" serbest
    "reminder": ({"text": stripped, "time": TIME_RE.match, "ampm": ampm, "in_hours": pos_int, "in_minutes": pos_int,
                  "day": lambda v: v in DAYS}, [(["text"], "text")]),
    "weather": ({"location": is_lstr, "day": lambda v: v in DAYS}, []),
    "unknown": ({}, []),
}


def check(obj):
    errs = []
    if not isinstance(obj, dict):
        return ["nesne değil"]
    keys = list(obj)
    if keys not in (["intent", "slots"], ["intent", "slots", "missing"]):
        errs.append(f"anahtar sırası/kümesi hatalı: {keys}")
    intent = obj.get("intent")
    if intent not in SCHEMA:
        return errs + [f"bilinmeyen intent: {intent}"]
    spec, required = SCHEMA[intent]
    slots = obj.get("slots")
    if not isinstance(slots, dict):
        return errs + ["slots sözlük değil"]
    for k, v in slots.items():
        if k not in spec:
            errs.append(f"izinsiz slot: {k}")
        elif v is None or not spec[k](v):
            errs.append(f"geçersiz değer {k}={v!r}")
    order = [k for k in spec if k in slots]
    if list(slots) != order:
        errs.append(f"slot sırası şema sırasından farklı: {list(slots)} (beklenen {order})")
    if intent == "thermostat" and "celsius" in slots and "delta" in slots:
        errs.append("celsius ve delta birlikte")
    rel = "in_hours" in slots or "in_minutes" in slots
    if "time" in slots and rel:
        errs.append("time ve in_hours/in_minutes birlikte")
    if "day" in slots and rel:
        errs.append("day ve in_hours/in_minutes birlikte")
    # v2: üst birim varken alt birim < 60 (söylendiği gibi ama "1 hour 75 minutes" yazımı yok)
    for big, small in (("hours", "minutes"), ("minutes", "seconds"), ("in_hours", "in_minutes")):
        if big in slots and small in slots and is_int(slots[small]) and slots[small] >= 60:
            errs.append(f"{big} varken {small} >= 60")
    if "ampm" in slots:
        if "time" not in slots:
            errs.append("ampm var ama time yok")
        elif not 1 <= int(slots["time"][:2]) <= 12:
            errs.append(f"ampm:false ama saat 1–12 aralığında değil: {slots['time']}")
    missing = obj.get("missing", [])
    if "missing" in obj and (not isinstance(missing, list) or not missing):
        errs.append("missing boş olmayan liste olmalı")
    for grp, name in required:
        present = any(s in slots for s in grp)
        named = name in missing
        if not present and not named:
            errs.append(f"zorunlu slot yok ve missing'de '{name}' yok: {grp}")
        if present and named:
            errs.append(f"slot hem dolu hem missing: {grp}")
    allowed_missing = {name for _, name in required}
    for m in missing:
        if m not in allowed_missing:
            errs.append(f"missing'de zorunlu olmayan slot: {m}")
    return errs


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/commands/test_draft.jsonl"
    ext_validate = None
    try:
        sys.path.insert(0, str(ROOT / "train"))
        from schema import validate as ext_validate  # type: ignore
        print("train/schema.py validate() da kullanılıyor")
    except Exception:
        pass

    n_bad, intents, diffs, n_missing = 0, Counter(), Counter(), 0
    seen_text, seen_id, warns = set(), set(), []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        errs = []
        try:
            obj = json.loads(r["json"])
        except json.JSONDecodeError as e:
            obj, errs = None, [f"JSON çözülemedi: {e}"]
        if obj is not None:
            errs += check(obj)
            if r["json"] != json.dumps(obj, separators=(",", ":"), ensure_ascii=False):
                errs.append("json compact değil")
            if obj.get("intent") != r["intent"]:
                errs.append("intent alanı JSON ile uyuşmuyor")
            if ext_validate is not None:
                try:
                    ok, reason = ext_validate(obj)  # (bool, str)
                    if not ok:
                        warns.append(f"{r['id']} {r['text']!r}: {reason}")
                except Exception as e:
                    warns.append(f"{r['id']} {r['text']!r}: {e}")
            n_missing += "missing" in obj
        if r["difficulty"] not in {"easy", "medium", "hard"}:
            errs.append(f"zorluk hatalı: {r['difficulty']}")
        if r["text"].lower() in seen_text:
            errs.append("tekrar eden cümle")
        if r["id"] in seen_id:
            errs.append("tekrar eden id")
        seen_text.add(r["text"].lower()); seen_id.add(r["id"])
        intents[r["intent"]] += 1; diffs[r["difficulty"]] += 1
        if errs:
            n_bad += 1
            print(f"HATA {r['id']} {r['text']!r}: {'; '.join(errs)}")

    if warns:  # schema.py ile ayrışma → başarısızlık sayılmaz ama gösterilir
        print(f"\nUYARI: train/schema.py {len(warns)} örneği reddetti (başarısızlık sayılmadı):")
        for w in warns:
            print("  " + w)
    n_ampm = sum('"ampm":false' in r["json"] for r in rows)
    print(f"\n{len(rows)} örnek, {n_bad} hatalı, {n_missing} tanesi 'missing', "
          f"{n_ampm} tanesi 'ampm:false' içeriyor")
    print("intent dağılımı:")
    for k in SCHEMA:
        print(f"  {k:<11} {intents[k]}")
    print("zorluk dağılımı:")
    for k in ("easy", "medium", "hard"):
        print(f"  {k:<7} {diffs[k]}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
