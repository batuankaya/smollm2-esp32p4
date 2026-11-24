"""Komut şeması v2'nin (train/command_schema.md) makine-okunur karşılığı.

Kullanım:
    from schema import validate, dumps
    ok, reason = validate(obj)          # obj: dict (json.loads sonrası)
    ok, reason = validate_str(s)         # s: modelin ürettiği ham string
    s = dumps(obj)                       # compact, kanonik serileştirme

Hem veri üretiminde (gen_data.py) hem değerlendirmede kullanılır.

Şema belgesinde açıkça yazmayan noktalar için verilen kararlar (README'de değil,
burada belgeleniyor; değiştirmek için yalnızca bu dosyayı güncellemek yeter):
  1. `slots` içindeki anahtar sırası da sabittir: tablodaki sıra (SLOT_ORDER).
     Belgedeki bütün örnekler bu sıraya uyuyor; model için tek bir kanonik
     yazım olması öğrenmeyi kolaylaştırır.
  2. `thermostat`: `celsius` ve `delta` aynı anda olamaz. `action`,
     `celsius`, `delta`'dan hiçbiri yoksa `missing` = ["celsius"].
     `action:"off"` ile `celsius`/`delta` birlikte olamaz (kapatıp derece
     ayarlamak çelişkili); `action:"on"` + derece olabilir.
  3. `reminder`/`set_alarm`: `time` ile göreli `in_hours`/`in_minutes`
     aynı anda olamaz; `reminder.day` `in_*` ile birlikte olamaz ("in 20
     minutes tomorrow" anlamsız). `ampm` yalnızca `false` olabilir, yalnızca
     `time`'dan hemen sonra gelir ve o durumda saat 01..12 aralığındadır.
     `set_alarm` için zaman yoksa `missing` = ["time"].
  4. `light`: `brightness` yalnızca `action == "set"` ile gelir; `set`
     eyleminde `brightness` ya da `color`'dan en az biri olmalı ("make the
     lights blue" -> set + color). `color` yalnızca `on` / `set` ile gelir.
  5. `media`: `volume` yalnızca `set_volume` ile, `set_volume` ise `volume`
     ile gelir; `query` yalnızca `play` ile gelir.
  6. `missing` yalnızca zorunlu slot adlarını içerebilir, boş liste yazılmaz,
     tekrar içermez; eksik her zorunlu slot `missing`'de olmak zorundadır.
  7. Değer aralıkları (şemada yok, makul sınırlar): celsius 5..35,
     delta -10..10 ve 0 değil, brightness/volume 0..100.
     v2 süre bileşenleri pozitif int: hours/in_hours 1..24,
     minutes/in_minutes 1..1440, seconds 1..3600 ("söylendiği gibi" kuralı
     yüzünden "90 minutes" -> minutes:90 geçerli). Üst birim varken alt birim
     < 60 olmalı ("1 hour 75 minutes" gibi karışık yazım reddedilir):
     hours varsa minutes < 60, minutes varsa seconds < 60,
     in_hours varsa in_minutes < 60.
  8. String değerler: boş olmayan, küçük harf, baş/son boşluksuz.
     text/label "to "/"the "/"my " ile başlamaz; room/color/location "to "/"the "
     ile başlamaz; `query` istisna (v1.1: baştaki "the" korunur).
  9. v2: `set_timer` en az bir süre bileşeni (hours/minutes/seconds) ister;
     hiçbiri yoksa `missing` = ["duration"] ("duration" gerçek bir slot adı
     değil, sanal addır).
"""
from __future__ import annotations

import json
import re

INTENTS = ["set_alarm", "set_timer", "cancel", "light", "thermostat",
           "media", "reminder", "weather", "unknown"]

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday",
            "saturday", "sunday"]
DAYS = ["today", "tomorrow"] + WEEKDAYS

# Her intent için izinli slotlar (kanonik sırada).
SLOT_ORDER = {
    "set_alarm": ["time", "ampm", "in_hours", "in_minutes", "repeat", "label"],
    "set_timer": ["hours", "minutes", "seconds", "label"],
    "cancel": ["target", "label"],
    "light": ["action", "room", "brightness", "color"],
    "thermostat": ["action", "celsius", "delta", "room"],
    "media": ["action", "query", "volume"],
    "reminder": ["text", "time", "ampm", "in_hours", "in_minutes", "day"],
    "weather": ["location", "day"],
    "unknown": [],
}

# Zorunlu slotlar. thermostat için "celsius ya da delta" -> özel durum.
REQUIRED = {
    "set_alarm": ["time"],       # in_hours/in_minutes varsa karşılanmış sayılır
    "set_timer": ["duration"],   # sanal ad: hours/minutes/seconds'tan biri varsa karşılanmış
    "cancel": ["target"],
    "light": ["action"],
    "thermostat": ["celsius"],   # action ya da delta varsa karşılanmış sayılır
    "media": ["action"],
    "reminder": ["text"],
    "weather": [],
    "unknown": [],
}

ENUMS = {
    ("set_alarm", "repeat"): ["once", "daily", "weekdays", "weekends"],
    ("cancel", "target"): ["alarm", "timer", "reminder", "all"],
    ("thermostat", "action"): ["on", "off"],
    ("light", "action"): ["on", "off", "dim", "brighten", "set"],
    ("media", "action"): ["play", "pause", "resume", "stop", "next", "previous",
                          "volume_up", "volume_down", "set_volume"],
    ("reminder", "day"): DAYS,
    ("weather", "day"): DAYS,
}

# (min, max) -- int alanlar
INT_RANGES = {
    ("set_timer", "hours"): (1, 24),
    ("set_timer", "minutes"): (1, 1440),
    ("set_timer", "seconds"): (1, 3600),
    ("light", "brightness"): (0, 100),
    ("media", "volume"): (0, 100),
    ("reminder", "in_hours"): (1, 24),
    ("reminder", "in_minutes"): (1, 1440),
    ("set_alarm", "in_hours"): (1, 24),
    ("set_alarm", "in_minutes"): (1, 1440),
}
DURATION_SLOTS = ("hours", "minutes", "seconds")      # set_timer
REL_SLOTS = ("in_hours", "in_minutes")                # set_alarm / reminder
# sayı (int ya da float) alanlar
NUM_RANGES = {
    ("thermostat", "celsius"): (5, 35),
    ("thermostat", "delta"): (-10, 10),
}
TIME_FIELDS = {("set_alarm", "time"), ("reminder", "time")}
FREE_STR = {("set_alarm", "label"), ("set_timer", "label"), ("cancel", "label"),
            ("light", "room"), ("light", "color"), ("thermostat", "room"),
            ("media", "query"), ("reminder", "text"), ("weather", "location")}

TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def dumps(obj) -> str:
    """Compact serileştirme (eğitim hedefi ve karşılaştırma için)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool))


def _check_value(intent, key, v):
    k = (intent, key)
    if k in ENUMS:
        if v not in ENUMS[k]:
            return f"{key}: '{v}' izinli değerlerde değil"
    elif key == "ampm":
        if v is not False:
            return f"ampm: yalnızca false olabilir ({v!r})"
    elif k in TIME_FIELDS:
        if not isinstance(v, str) or not TIME_RE.match(v):
            return f"{key}: 'HH:MM' biçiminde değil ({v!r})"
    elif k in INT_RANGES:
        lo, hi = INT_RANGES[k]
        if not _is_int(v):
            return f"{key}: int değil ({v!r})"
        if not lo <= v <= hi:
            return f"{key}: aralık dışı ({v})"
    elif k in NUM_RANGES:
        lo, hi = NUM_RANGES[k]
        if not _is_num(v):
            return f"{key}: sayı değil ({v!r})"
        if not lo <= v <= hi:
            return f"{key}: aralık dışı ({v})"
        if key == "delta" and v == 0:
            return "delta: 0 olamaz"
    elif k in FREE_STR:
        if not isinstance(v, str) or not v.strip():
            return f"{key}: boş/str olmayan değer"
        if v != v.strip() or v != v.lower():
            return f"{key}: küçük harf/boşluksuz değil ({v!r})"
        bad_prefix = {"text": ("to ", "the ", "my "), "label": ("to ", "the ", "my "),
                      "query": ()}.get(key, ("to ", "the "))
        if v.startswith(bad_prefix):
            return f"{key}: baştaki bağlaç atılmamış ({v!r})"
    else:
        return f"{key}: bilinmeyen slot"
    return None


def validate(obj):
    """(ok, reason) döndürür. reason ok ise 'ok'."""
    if not isinstance(obj, dict):
        return False, "kök nesne dict değil"
    keys = list(obj.keys())
    if keys not in (["intent", "slots"], ["intent", "slots", "missing"]):
        return False, f"üst anahtarlar/sıra hatalı: {keys}"
    intent = obj["intent"]
    if intent not in SLOT_ORDER:
        return False, f"bilinmeyen intent: {intent!r}"
    slots = obj["slots"]
    if not isinstance(slots, dict):
        return False, "slots dict değil"
    allowed = SLOT_ORDER[intent]
    for k in slots:
        if k not in allowed:
            return False, f"{intent} için izinsiz slot: {k}"
    order = [k for k in allowed if k in slots]
    if list(slots.keys()) != order:
        return False, f"slot sırası kanonik değil: {list(slots.keys())} != {order}"
    for k, v in slots.items():
        err = _check_value(intent, k, v)
        if err:
            return False, err

    # intent'e özel tutarlılık kuralları
    if intent == "thermostat":
        if "celsius" in slots and "delta" in slots:
            return False, "thermostat: celsius ve delta birlikte"
        if slots.get("action") == "off" and ("celsius" in slots or "delta" in slots):
            return False, "thermostat: action=off ile derece birlikte"
    if intent in ("reminder", "set_alarm"):
        rel = any(k in slots for k in REL_SLOTS)
        if "time" in slots and rel:
            return False, f"{intent}: time ve in_hours/in_minutes birlikte"
        if rel and "day" in slots:
            return False, f"{intent}: in_hours/in_minutes ve day birlikte"
        if "in_hours" in slots and slots.get("in_minutes", 0) >= 60:
            return False, f"{intent}: in_hours varken in_minutes < 60 olmalı"
        if "ampm" in slots:
            if "time" not in slots:
                return False, "ampm var ama time yok"
            if not 1 <= int(slots["time"][:2]) <= 12:
                return False, "ampm:false iken saat 01..12 olmalı"
    if intent == "set_timer":
        if "hours" in slots and slots.get("minutes", 0) >= 60:
            return False, "set_timer: hours varken minutes < 60 olmalı"
        if "minutes" in slots and slots.get("seconds", 0) >= 60:
            return False, "set_timer: minutes varken seconds < 60 olmalı"
    if intent == "light":
        a = slots.get("action")
        if "brightness" in slots and a != "set":
            return False, "light: brightness yalnızca action=set ile"
        if a == "set" and "brightness" not in slots and "color" not in slots:
            return False, "light: set için brightness ya da color gerekli"
        if "color" in slots and a not in ("on", "set"):
            return False, "light: color yalnızca on/set ile"
    if intent == "media":
        a = slots.get("action")
        if ("volume" in slots) != (a == "set_volume") and a is not None:
            return False, "media: volume <-> set_volume tutarsız"
        if "volume" in slots and a is None:
            return False, "media: volume var ama action yok"
        if "query" in slots and a != "play":
            return False, "media: query yalnızca play ile"

    # missing tutarlılığı
    req = REQUIRED[intent]
    if intent == "thermostat":
        absent = [] if any(k in slots for k in ("action", "celsius", "delta")) else ["celsius"]
    elif intent == "set_alarm":
        absent = [] if ("time" in slots or any(k in slots for k in REL_SLOTS)) else ["time"]
    elif intent == "set_timer":
        absent = [] if any(k in slots for k in DURATION_SLOTS) else ["duration"]
    else:
        absent = [r for r in req if r not in slots]
    if "missing" in obj:
        m = obj["missing"]
        if not isinstance(m, list) or not m:
            return False, "missing boş olmayan liste olmalı"
        if len(set(m)) != len(m):
            return False, "missing tekrar içeriyor"
        for x in m:
            if x not in req:
                return False, f"missing'de zorunlu olmayan slot: {x!r}"
            if x in slots:
                return False, f"missing'deki slot slots'ta da var: {x}"
        if sorted(m, key=req.index) != m:
            return False, "missing sırası kanonik değil"
        if m != absent:
            return False, f"missing {m} != eksik zorunlular {absent}"
    elif absent:
        return False, f"eksik zorunlu slot missing'e yazılmamış: {absent}"

    if intent == "unknown" and slots:
        return False, "unknown'da slot olamaz"
    return True, "ok"


def validate_str(s: str):
    """Ham string için: JSON parse + validate + compact yazım kontrolü."""
    try:
        obj = json.loads(s)
    except Exception as e:  # noqa: BLE001
        return False, f"json parse hatası: {e}"
    ok, reason = validate(obj)
    if not ok:
        return ok, reason
    if dumps(obj) != s.strip():
        return False, "compact/kanonik serileştirme değil"
    return True, "ok"


if __name__ == "__main__":
    # Şema belgesindeki (v2) örnekler + ek geçerli örnekler.
    examples = [
        '{"intent":"set_alarm","slots":{"time":"06:30","repeat":"weekdays"}}',
        '{"intent":"set_alarm","slots":{},"missing":["time"]}',
        '{"intent":"set_timer","slots":{"hours":1,"minutes":30}}',
        '{"intent":"set_timer","slots":{"minutes":12,"label":"pasta"}}',
        '{"intent":"set_timer","slots":{},"missing":["duration"]}',
        '{"intent":"set_timer","slots":{"label":"laundry"},"missing":["duration"]}',
        '{"intent":"set_timer","slots":{"minutes":90}}',
        '{"intent":"set_timer","slots":{"seconds":90}}',
        '{"intent":"set_timer","slots":{"minutes":2,"seconds":30}}',
        '{"intent":"set_timer","slots":{"hours":3,"minutes":20,"label":"roast"}}',
        '{"intent":"set_timer","slots":{"hours":1,"minutes":5,"seconds":10}}',
        '{"intent":"reminder","slots":{"text":"stretch","in_hours":2}}',
        '{"intent":"reminder","slots":{"text":"take the bread out","in_hours":1,"in_minutes":30}}',
        '{"intent":"light","slots":{"action":"off","room":"kitchen"}}',
        '{"intent":"light","slots":{"action":"set","room":"bedroom","brightness":30}}',
        '{"intent":"thermostat","slots":{"delta":1}}',
        '{"intent":"thermostat","slots":{"celsius":22}}',
        '{"intent":"media","slots":{"action":"next"}}',
        '{"intent":"reminder","slots":{"text":"call mom","in_minutes":20}}',
        '{"intent":"reminder","slots":{"time":"05:00","ampm":false},"missing":["text"]}',
        '{"intent":"set_alarm","slots":{"in_minutes":20}}',
        '{"intent":"set_alarm","slots":{"in_hours":1,"in_minutes":30}}',
        '{"intent":"set_alarm","slots":{"in_hours":8,"label":"nap"}}',
        '{"intent":"thermostat","slots":{"action":"off"}}',
        '{"intent":"media","slots":{"action":"play","query":"the beatles"}}',
        '{"intent":"set_alarm","slots":{"time":"02:30","ampm":false,"repeat":"daily"}}',
        '{"intent":"thermostat","slots":{"action":"on","celsius":22,"room":"kitchen"}}',
        '{"intent":"weather","slots":{"location":"izmir","day":"tomorrow"}}',
        '{"intent":"cancel","slots":{"target":"alarm"}}',
        '{"intent":"unknown","slots":{}}',
    ]
    bad = [
        '{"slots":{},"intent":"unknown"}',
        '{"intent":"set_alarm","slots":{"time":"7:00"}}',
        '{"intent":"set_alarm","slots":{}}',
        '{"intent":"set_timer","slots":{"seconds":"60"}}',
        '{"intent":"light","slots":{"room":"kitchen","action":"off"}}',
        '{"intent":"light","slots":{"action":"off","brightness":30}}',
        '{"intent":"thermostat","slots":{"celsius":22,"delta":1}}',
        '{"intent":"thermostat","slots":{"celsius":22},"missing":["celsius"]}',
        '{"intent":"media","slots":{"action":"set_volume"}}',
        '{"intent":"weather","slots":{"location":"Izmir"}}',
        '{"intent":"unknown","slots":{"x":1}}',
        '{"intent":"set_alarm","slots":{"time":"07:00","label":null}}',
        '{"intent": "unknown", "slots": {}}',
        '{"intent":"set_alarm","slots":{"time":"19:00","ampm":false}}',
        '{"intent":"set_alarm","slots":{"ampm":false,"time":"07:00"}}',
        '{"intent":"set_alarm","slots":{"time":"07:00","ampm":true}}',
        '{"intent":"set_alarm","slots":{"time":"07:00","in_minutes":5}}',
        '{"intent":"thermostat","slots":{"action":"off","celsius":20}}',
        '{"intent":"thermostat","slots":{"room":"kitchen"}}',
        '{"intent":"reminder","slots":{"text":"the trash"}}',
        # v2'ye özgü redler
        '{"intent":"set_timer","slots":{}}',                                    # missing yazılmamış
        '{"intent":"set_timer","slots":{},"missing":["seconds"]}',              # v1 adı
        '{"intent":"set_timer","slots":{"minutes":5},"missing":["duration"]}',  # hem dolu hem missing
        '{"intent":"set_timer","slots":{"minutes":0}}',                         # pozitif değil
        '{"intent":"set_timer","slots":{"minutes":-5}}',
        '{"intent":"set_timer","slots":{"minutes":2.5}}',                       # int değil
        '{"intent":"set_timer","slots":{"seconds":5400}}',                      # üst sınır 3600
        '{"intent":"set_timer","slots":{"hours":30}}',                          # üst sınır 24
        '{"intent":"set_timer","slots":{"minutes":30,"hours":1}}',              # sıra
        '{"intent":"set_timer","slots":{"label":"tea","minutes":3}}',           # sıra
        '{"intent":"set_timer","slots":{"hours":1,"minutes":75}}',              # alt birim >= 60
        '{"intent":"set_timer","slots":{"minutes":1,"seconds":90}}',
        '{"intent":"set_alarm","slots":{"time":"07:00","in_hours":1}}',         # time + in_*
        '{"intent":"set_alarm","slots":{"in_minutes":30,"in_hours":1}}',        # sıra
        '{"intent":"set_alarm","slots":{"in_hours":1,"in_minutes":90}}',
        '{"intent":"set_alarm","slots":{"hours":1}}',                           # timer slotu alarmda
        '{"intent":"reminder","slots":{"text":"stretch","in_hours":2,"day":"today"}}',  # in_* + day
        '{"intent":"reminder","slots":{"text":"stretch","time":"07:00","in_minutes":5}}',
        '{"intent":"reminder","slots":{"text":"stretch","seconds":30}}',
        '{"intent":"set_timer","slots":{"in_minutes":5}}',
    ]
    n_fail = 0
    for s in examples:
        ok, r = validate_str(s)
        if not ok:
            n_fail += 1
            print("BEKLENMEDİK RED:", s, r)
    for s in bad:
        ok, r = validate_str(s)
        if ok:
            n_fail += 1
            print("BEKLENMEDİK KABUL:", s)
        else:
            print(f"red (beklenen): {s:75s} -> {r}")
    print(f"{len(examples)} geçerli + {len(bad)} geçersiz örnek, hata: {n_fail}")
    raise SystemExit(1 if n_fail else 0)
