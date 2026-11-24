"""Qwen3-14B (Ollama) ile "cümle -> JSON" eğitim verisi üretimi.

Yön: JSON -> cümle. Önce hedef JSON'lar programatik olarak örneklenir
(intent x slot kombinasyonu x üslup x sayı yazımı), sonra LLM'e "bu JSON'a
tam karşılık gelen bir kullanıcı cümlesi yaz" denir. Böylece etiket bizim
elimizde olur ve doğruluğu yüksektir. Ardından ikinci bir LLM çağrısı
(doğrulayıcı, temperature=0) her (cümle, JSON) çiftinin birebir uyuşup
uyuşmadığına evet/hayır der; uyuşmayanlar atılır (çift kontrol).

Adımlar:
    python train/gen_data.py gen --n 50 --out data/commands/raw_trial.jsonl   # deneme
    python train/gen_data.py gen --n 7600                                       # tam üretim (devam ettirilebilir)
    python train/gen_data.py finalize                                           # filtre + train/val + istatistik

Ham çıktı (raw.jsonl) her spesifikasyon için bir satırdır; betik yarıda
kesilirse aynı komutla kaldığı yerden devam eder (spec_id'ye göre).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import random
import re
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import dumps, validate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "commands"
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3:14b"
# Ölçüm: prompt en fazla ~2260 token, çıktı en fazla ~305 token -> slot başına 3072 yeter.
# Sunucu OLLAMA_CONTEXT_LENGTH ile aynı değerde başlatılmalı (yoksa model yeniden yüklenir).
NUM_CTX = 3072

# ----------------------------------------------------------------------------
# Değer havuzları
# ----------------------------------------------------------------------------
ALARM_LABELS = ["work", "gym", "school", "medicine", "meeting", "flight", "yoga",
                "running", "nap", "class", "dentist", "bus", "interview", "exam",
                "church", "swimming", "breakfast", "standup"]
TIMER_LABELS = ["pasta", "eggs", "rice", "tea", "pizza", "laundry", "cookies",
                "workout", "plank", "meditation", "homework", "bread", "oven",
                "steak", "study", "break", "coffee", "potatoes", "soup", "cake",
                "chicken", "noodles", "pomodoro", "reading", "nap", "face mask"]
ROOMS = ["kitchen", "bedroom", "living room", "bathroom", "office", "hallway",
         "garage", "dining room", "basement", "kids room", "guest room",
         "porch", "balcony", "attic", "nursery", "study", "master bedroom",
         "laundry room", "garden", "upstairs", "downstairs"]
COLORS = ["red", "blue", "green", "warm white", "yellow", "purple", "orange",
          "pink", "cool white", "white", "teal", "soft white"]
QUERIES = ["taylor swift", "the beatles", "the weeknd", "the rolling stones", "the killers",
           "the cure", "the doors", "the eagles", "the white stripes", "the police", "queen", "coldplay", "adele", "miles davis",
           "daft punk", "bob marley", "eminem", "bts", "metallica", "ed sheeran",
           "jazz", "classical music", "lo-fi", "rock", "relaxing music",
           "80s hits", "bohemian rhapsody", "hotel california", "imagine",
           "shape of you", "billie eilish", "drake", "beethoven", "hip hop",
           "country music", "rain sounds", "white noise", "my workout playlist",
           "sezen aksu", "tarkan", "frank sinatra", "nirvana", "pink floyd",
           "piano music", "christmas songs", "blinding lights", "kids songs",
           "chill playlist", "arctic monkeys", "dua lipa", "news podcast"]
REMINDER_TEXTS = ["call mom", "take out the trash", "buy milk", "water the plants",
                  "pay the electricity bill", "pick up the kids", "take my medicine",
                  "feed the cat", "send the report", "book a dentist appointment",
                  "check the oven", "move the car", "call the bank",
                  "submit my homework", "charge my phone", "walk the dog",
                  "drink water", "finish the slides", "email john",
                  "buy a birthday gift for sarah", "stretch", "renew my passport",
                  "start the dishwasher", "call grandma", "pick up the dry cleaning",
                  "go to the post office", "study for the exam", "clean the fridge",
                  "text alex", "order more coffee", "change the bedsheets",
                  "pay rent", "return the library books", "get gas",
                  "check my email", "turn off the oven", "bring the umbrella",
                  "prepare dinner", "join the zoom call", "buy bread and eggs"]
LOCATIONS = ["izmir", "istanbul", "ankara", "london", "paris", "new york", "berlin",
             "tokyo", "antalya", "madrid", "rome", "chicago", "amsterdam", "seoul",
             "cairo", "afyon", "bursa", "dubai", "sydney", "toronto", "boston",
             "barcelona", "trabzon", "los angeles", "vienna", "eskisehir", "oslo",
             "san francisco", "athens", "moscow"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

STYLES = {
    "short": "very short and direct, 2-6 words",
    "long": "long and chatty (15-30 words), adds some harmless context about why, "
            "but no extra details that would change the command",
    "polite": "very polite (please / could you / would you mind)",
    "imperative": "blunt imperative command",
    "typo": "contains 1-2 realistic typing mistakes in ordinary words "
            "(NOT in the names/values that appear in the JSON); just make the mistakes, NEVER mention "
            "or comment on them",
    "lower_nopunct": "all lowercase with no punctuation at all (do not mention this)",
    "filler": "spoken style with filler/hesitation words, e.g. 'uh', 'um', 'hey', "
              "'so', 'okay so can you...'",
    "question": "phrased as a question ('can you...', 'could you...', 'will you...')",
    "fragment": "terse fragment without a full sentence, like a note "
                "(e.g. 'kitchen lights off', 'timer 5 min')",
    "casual": "casual/slangy, like talking to a friend",
    "indirect": "INDIRECT: describe the situation or need without explicitly naming "
                "the action (e.g. 'it's too dark in here' -> lights on)",
}
BASE_STYLES = [s for s in STYLES if s != "indirect"]

NUM_STYLES = {
    "digits": "write numbers with digits (e.g. '7', '20', '6:30'); durations in natural units "
              "('1 hour 45 minutes', '90 seconds'), never a huge raw count of seconds",
    "words": "write numbers as English words (e.g. 'seven', 'twenty', 'six thirty')",
    "colloquial": "use colloquial expressions where natural (e.g. 'half past six', "
                  "'quarter to eight', 'noon', 'an hour and a half', 'a couple of "
                  "minutes', 'half an hour'); otherwise words or digits",
}

# ----------------------------------------------------------------------------
# Hedef JSON örnekleme
# ----------------------------------------------------------------------------

def fmt_time(h, m):
    return f"{h:02d}:{m:02d}"


def time_gloss(h, m, wake_ok=False):
    if h == 0 and m == 0:
        return "midnight (say 'midnight' or '12 am')"
    if h == 12 and m == 0:
        return "noon (say 'noon', 'midday' or '12 pm')"
    h12 = h % 12 or 12
    ampm = "AM" if h < 12 else "PM"
    s = f"{h12}:{m:02d} {ampm}"
    if h < 12:
        return s + (" (the sentence MUST make clear it is morning: 'am', 'in the morning', 'this morning'"
                    + (", or a wake-up verb like 'wake me up at %d:%02d' / 'get me up at ...'" % (h12, m) if wake_ok else "")
                    + ")")
    return s + (" (the sentence MUST make clear it is PM: 'pm', 'in the afternoon/evening', 'tonight', "
                "or 24-hour time like '%d:%02d')" % (h, m))


def time_slots(rng, ambig_p=0.4, wake_ok=False):
    """time (+ ampm:false) slotlarını ve açıklamasını döndürür (v1.1)."""
    h, m = sample_time(rng)
    if rng.random() < ambig_p:
        h = h % 12 or 12
        note = (f"time {fmt_time(h, m)} + ampm false = the user says {h}:{m:02d} WITHOUT saying am/pm and "
                "WITHOUT any context word (no morning/afternoon/evening/tonight/night/noon/midnight, "
                "no 24-hour time, and NO wake-up verbs like 'wake me up'/'get me up'/'get up' because those imply "
                "morning); e.g. 'set an alarm for %d', 'alarm at %d:%02d'" % (h, h, m))
        return {"time": fmt_time(h, m), "ampm": False}, note
    return {"time": fmt_time(h, m)}, f"time {fmt_time(h, m)} = {time_gloss(h, m, wake_ok)}"


def sample_time(rng):
    h = rng.choices(range(24), weights=[2, 1, 1, 1, 2, 5, 8, 9, 8, 6, 5, 4,
                                        4, 3, 3, 4, 4, 4, 5, 5, 4, 4, 3, 2])[0]
    m = rng.choices([0, 30, 15, 45, 5, 10, 20, 25, 35, 40, 50, 55],
                    weights=[30, 15, 8, 8, 3, 4, 4, 2, 2, 3, 3, 2])[0]
    return h, m


def dur_gloss(sec):
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    parts = []
    if h:
        parts.append(f"{h} hour{'s' if h > 1 else ''}")
    if m:
        parts.append(f"{m} minute{'s' if m > 1 else ''}")
    if s:
        parts.append(f"{s} second{'s' if s > 1 else ''}")
    return " ".join(parts)


def sample_seconds(rng):
    kind = rng.choices(["min", "hour", "sec", "mixed"], weights=[60, 15, 12, 13])[0]
    if kind == "min":
        m = rng.choice([1, 2, 3, 4, 5, 5, 7, 8, 10, 10, 12, 15, 15, 20, 20, 25, 30, 30,
                        35, 40, 45, 50, 55, 6, 9, 11, 18])
        return m * 60
    if kind == "hour":
        return rng.choice([3600, 3600, 5400, 7200, 9000, 10800, 4500, 6300])
    if kind == "sec":
        return rng.choice([10, 15, 20, 30, 30, 40, 45, 50, 90, 75])
    m = rng.choice([1, 2, 3, 4, 5, 7, 10, 12])
    s = rng.choice([15, 20, 30, 30, 45])
    return m * 60 + s


def sample_in_minutes(rng):
    return rng.choice([2, 5, 5, 10, 10, 15, 15, 20, 20, 25, 30, 30, 40, 45, 60, 60,
                       90, 120, 120, 180, 240, 35, 50, 75, 150, 300])


def in_min_gloss(n):
    return "in " + dur_gloss(n * 60) + " from now"


# ---------------------------------------------------------------- v2 süreleri
# Şema v2: süre bileşenleri SÖYLENDİĞİ GİBİ yazılır. Bu yüzden her spesifikasyon, LLM'e
# süreyi tam olarak nasıl söyleyeceğini (birimleriyle) verir; etiket o ifadenin bileşenleridir.
# Kesirli ifadeler (half an hour ...) alt birime açılır.
NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve"]
FRACTION_PHRASES = [  # (ifade, bileşenler, göreli (in_*) için de uygun mu)
    ("half an hour", {"minutes": 30}, True),
    ("a half hour", {"minutes": 30}, True),
    ("a quarter of an hour", {"minutes": 15}, True),
    ("three quarters of an hour", {"minutes": 45}, True),
    ("an hour and a half", {"hours": 1, "minutes": 30}, True),
    ("one and a half hours", {"hours": 1, "minutes": 30}, True),
    ("two and a half hours", {"hours": 2, "minutes": 30}, True),
    ("three and a half hours", {"hours": 3, "minutes": 30}, True),
    ("two hours and a half", {"hours": 2, "minutes": 30}, True),
    ("an hour and a quarter", {"hours": 1, "minutes": 15}, True),
    ("a minute and a half", {"minutes": 1, "seconds": 30}, False),
    ("two and a half minutes", {"minutes": 2, "seconds": 30}, False),
    ("three and a half minutes", {"minutes": 3, "seconds": 30}, False),
    ("four and a half minutes", {"minutes": 4, "seconds": 30}, False),
    ("five and a half minutes", {"minutes": 5, "seconds": 30}, False),
    ("seven and a half minutes", {"minutes": 7, "seconds": 30}, False),
    ("half a minute", {"seconds": 30}, False),
]


def comp_gloss(c, rel=False):
    """Bileşenleri kelimeyle açıkla: {'hours':1,'minutes':15} -> '1 hour 15 minutes'."""
    parts = []
    for u in ("hours", "minutes", "seconds"):
        v = c.get(u)
        if v:
            parts.append(f"{v} {u[:-1]}{'s' if v > 1 else ''}")
    return " ".join(parts)


def sample_duration_v2(rng, rel=False, frac_p=0.0):
    """(bileşenler, söyleniş notu). rel=True: alarm/reminder göreli süresi (saniye yok)."""
    if rng.random() < frac_p:
        ph, c, ok_rel = rng.choice([f for f in FRACTION_PHRASES if f[2] or not rel])
        return dict(c), (f"say the duration exactly as '{ph}' (this fractional phrase; do not rephrase it "
                         "as plain minutes/seconds)")
    if rel:
        kind = rng.choices(["min", "hour", "hm", "bigmin"], [55, 25, 10, 10])[0]
    else:
        kind = rng.choices(["min", "hour", "sec", "hm", "ms", "bigmin", "bigsec"], [50, 12, 10, 8, 10, 5, 5])[0]
    if kind == "min":
        c = {"minutes": rng.choice([1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10, 10, 11, 12, 14, 15, 15, 18, 20, 20,
                                    25, 30, 35, 40, 45, 50, 55])}
    elif kind == "hour":
        c = {"hours": rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8])}
    elif kind == "sec":
        c = {"seconds": rng.choice([10, 15, 20, 30, 30, 40, 45, 50])}
    elif kind == "hm":
        c = {"hours": rng.choice([1, 1, 2, 3]), "minutes": rng.choice([5, 10, 15, 20, 30, 40, 45])}
    elif kind == "ms":
        c = {"minutes": rng.choice([1, 2, 3, 4, 5, 7, 10, 12]), "seconds": rng.choice([10, 15, 20, 30, 45])}
    elif kind == "bigmin":
        c = {"minutes": rng.choice([60, 75, 90, 90, 100, 120])}
    else:
        c = {"seconds": rng.choice([60, 75, 90, 90, 100, 120])}
    return c,(f"say the duration as {comp_gloss(c)} -- keep exactly these units "
               "(e.g. '90 minutes' must stay '90 minutes', never 'an hour and a half'; "
               "'1 hour 15 minutes' may be written '1h 15m' or 'one hour fifteen minutes')")


def rel_slots(c):
    return {("in_" + k): v for k, v in c.items()}


class Spec(dict):
    """{"obj": dict, "notes": [str], "indirect_ok": bool, "category": str|None}"""


def spec(obj, notes, indirect_ok=False, has_num=False):
    return {"obj": obj, "notes": notes, "indirect_ok": indirect_ok,
            "has_num": has_num, "category": None}


def gen_set_alarm(rng, missing):
    slots, notes = {}, []
    rel = False
    if not missing:
        if rng.random() < 0.25:
            c, how = sample_duration_v2(rng, rel=True, frac_p=0.2)
            slots.update(rel_slots(c))
            notes.append(f"relative alarm: wake-up/alarm in {comp_gloss(c)} from now (e.g. 'wake me up in ...'); {how}")
            rel = True
        else:
            ts, note = time_slots(rng, 0.4, wake_ok=True)
            slots.update(ts)
            notes.append(note)
    if not rel and rng.random() < 0.35:
        r = rng.choices(["once", "daily", "weekdays", "weekends"], [10, 35, 35, 20])[0]
        slots["repeat"] = r
        notes.append({"once": "repeat once = a one-time alarm (user says e.g. 'just once', 'only this time', 'one-time')",
                      "daily": "repeat daily = every day",
                      "weekdays": "repeat weekdays = every weekday / monday to friday / workdays",
                      "weekends": "repeat weekends = saturdays and sundays / weekends"}[r])
    if rng.random() < 0.25:
        slots["label"] = rng.choice(ALARM_LABELS)
        notes.append(f"label '{slots['label']}' = what the alarm is for; use the exact word '{slots['label']}'")
    obj = {"intent": "set_alarm", "slots": slots}
    if missing:
        obj["missing"] = ["time"]
        notes.append("the user does NOT give any time; the sentence must not contain any clock time or duration")
    return spec(obj, notes, has_num=not missing)


def gen_set_timer(rng, missing):
    slots, notes = {}, []
    if not missing:
        c, how = sample_duration_v2(rng, frac_p=0.2)
        slots.update(c)
        notes.append(f"timer duration {comp_gloss(c)}; {how}")
    if rng.random() < (0.6 if missing else 0.35):
        slots["label"] = rng.choice(TIMER_LABELS)
        notes.append(f"label '{slots['label']}' = what the timer is for; use the exact word(s) '{slots['label']}'")
    obj = {"intent": "set_timer", "slots": slots}
    if missing:
        obj["missing"] = ["duration"]
        notes.append("the user does NOT say how long; the sentence must not contain any duration or number")
    return spec(obj, notes, has_num=not missing)


def gen_cancel(rng, missing):
    slots, notes = {}, []
    if not missing:
        t = rng.choices(["alarm", "timer", "reminder", "all"], [30, 30, 20, 20])[0]
        slots["target"] = t
        if t == "all":
            notes.append("target all = cancel ALL alarms, timers and reminders (e.g. 'cancel everything', 'clear all my alarms and timers')")
        else:
            notes.append(f"target {t} = cancel/delete/stop/turn off a {t}")
    if rng.random() < (0.5 if missing else 0.3) and slots.get("target") != "all":
        pool = {"alarm": ALARM_LABELS, "timer": TIMER_LABELS,
                "reminder": ["call mom", "dentist", "pay rent", "medicine", "trash"]}
        slots["label"] = rng.choice(pool.get(slots.get("target"), TIMER_LABELS + ALARM_LABELS))
        notes.append(f"label '{slots['label']}' = which one; use the exact word(s) '{slots['label']}'")
    obj = {"intent": "cancel", "slots": slots}
    if missing:
        obj["missing"] = ["target"]
        notes.append("the user does NOT say whether it is an alarm, a timer or a reminder (e.g. 'cancel it', 'never mind, cancel that')")
    return spec(obj, notes)


def gen_light(rng, missing):
    slots, notes = {}, []
    a = rng.choices(["on", "off", "dim", "brighten", "set"], [25, 25, 12, 12, 26])[0]
    slots["action"] = a
    notes.append({"on": "action on = turn lights on", "off": "action off = turn lights off",
                  "dim": "action dim = make lights dimmer/darker (no specific level)",
                  "brighten": "action brighten = make lights brighter (no specific level)",
                  "set": "action set = set lights to a specific brightness level and/or color"}[a])
    if rng.random() < 0.65:
        slots["room"] = rng.choice(ROOMS)
        notes.append(f"room '{slots['room']}'; use the exact word(s) '{slots['room']}'")
    else:
        notes.append("no room is mentioned")
    has_num = False
    if a == "set":
        r = rng.random()
        if r < 0.6:
            slots["brightness"] = rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100, 5, 15, 35, 45, 65, 85, 0])
            notes.append(f"brightness {slots['brightness']} percent")
            has_num = True
        if r >= 0.6 or rng.random() < 0.15:
            slots["color"] = rng.choice(COLORS)
            notes.append(f"color '{slots['color']}'")
    elif a == "on" and rng.random() < 0.12:
        slots["color"] = rng.choice(COLORS)
        notes.append(f"color '{slots['color']}' (turn on in this color)")
    obj = {"intent": "light", "slots": slots}
    return spec(obj, notes, indirect_ok=(a in ("on", "off", "dim", "brighten") and "color" not in slots),
                has_num=has_num)


def gen_thermostat(rng, missing):
    slots, notes = {}, []
    indirect = False
    has_num = False
    onoff = False
    if not missing and rng.random() < 0.22:
        a = rng.choice(["on", "off"])
        slots["action"] = a
        dev = rng.choice(["the heating", "the heater", "the air conditioning", "the AC", "the thermostat", "the heat"])
        notes.append(f"action {a} = turn {dev} {a} (no temperature mentioned)")
        if a == "on" and rng.random() < 0.3:
            c = rng.choice([20, 21, 22, 23, 24, 19])
            slots["celsius"] = c
            notes[-1] = f"action on = turn {dev} on, AND celsius {c} = set it to {c} degrees"
            has_num = True
        onoff = True
    if not missing and not onoff:
        if rng.random() < 0.6:
            c = rng.choice([16, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 24, 25, 26, 27, 19.5, 21.5, 22.5])
            slots["celsius"] = c
            notes.append(f"celsius {c} = set temperature to {c} degrees (absolute)")
            has_num = True
        else:
            d = rng.choices([1, -1, 2, -2, 3, -3], [32, 32, 12, 12, 6, 6])[0]
            slots["delta"] = d
            if abs(d) == 1:
                notes.append(f"delta {d} = make it a bit {'warmer' if d > 0 else 'cooler'} "
                             f"(e.g. '{'a bit warmer' if d > 0 else 'a little cooler'}', "
                             f"'turn the heat {'up' if d > 0 else 'down'} a little', or 'by one degree'); "
                             "no absolute temperature")
                indirect = True
            else:
                notes.append(f"delta {d} = {'raise' if d > 0 else 'lower'} the temperature BY exactly {abs(d)} degrees "
                             "(the sentence must state the amount)")
                has_num = True
    if rng.random() < 0.3:
        slots["room"] = rng.choice(ROOMS[:12])
        notes.append(f"room '{slots['room']}'; use the exact word(s) '{slots['room']}'")
    else:
        notes.append("no room is mentioned")
    obj = {"intent": "thermostat", "slots": slots}
    if missing:
        obj["missing"] = ["celsius"]
        notes.append("the user wants to change the thermostat/temperature but does NOT say on/off, to what value or which direction; do NOT hint a direction "
                     "(no cold/chilly/hot/warmer/cooler words), e.g. 'change the thermostat', 'adjust the temperature'")
    return spec(obj, notes, indirect_ok=indirect, has_num=has_num)


def gen_media(rng, missing):
    slots, notes = {}, []
    a = rng.choices(["play", "pause", "resume", "stop", "next", "previous",
                     "volume_up", "volume_down", "set_volume"],
                    [30, 8, 7, 7, 10, 7, 10, 9, 12])[0]
    slots["action"] = a
    notes.append({"play": "action play = play music/audio",
                  "pause": "action pause = pause playback (temporarily)",
                  "resume": "action resume = continue/unpause playback",
                  "stop": "action stop = stop the music completely",
                  "next": "action next = skip to the next song/track",
                  "previous": "action previous = go back to the previous song/track",
                  "volume_up": "action volume_up = louder (no specific level)",
                  "volume_down": "action volume_down = quieter (no specific level)",
                  "set_volume": "action set_volume = set volume to a specific level"}[a])
    has_num = False
    if a == "play":
        if rng.random() < 0.8:
            slots["query"] = rng.choice([q for q in QUERIES if q.startswith("the ")] if rng.random() < 0.3 else QUERIES)
            notes.append(f"query '{slots['query']}' = what to play; use the exact words '{slots['query']}'")
        else:
            notes.append("no specific song/artist/genre is mentioned")
    if a == "set_volume":
        slots["volume"] = rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100, 15, 35, 45, 65, 5])
        notes.append(f"volume {slots['volume']} (percent or level out of 100)")
        has_num = True
    obj = {"intent": "media", "slots": slots}
    return spec(obj, notes, indirect_ok=a in ("volume_up", "volume_down", "next", "pause"), has_num=has_num)


def gen_reminder(rng, missing):
    slots, notes = {}, []
    if not missing:
        slots["text"] = rng.choice(REMINDER_TEXTS)
        notes.append(f"text '{slots['text']}' = what to be reminded of; the sentence must contain the exact words '{slots['text']}'")
    r = rng.random()
    has_num = False
    if r < 0.4:
        ts, note = time_slots(rng, 0.4)
        slots.update(ts)
        notes.append(note)
        has_num = True
    elif r < 0.75:
        c, how = sample_duration_v2(rng, rel=True, frac_p=0.2)
        slots.update(rel_slots(c))
        notes.append(f"relative time: in {comp_gloss(c)} from now; {how}")
        has_num = True
    rel = "in_hours" in slots or "in_minutes" in slots
    if not rel and (rng.random() < 0.4 or (missing and not slots)):
        d = rng.choices(["today", "tomorrow"] + WEEKDAYS, [15, 40] + [6] * 7)[0]
        slots["day"] = d
        notes.append(f"day '{d}'" + (" (e.g. 'today', 'later today', 'this evening')" if d == "today" else ""))
    else:
        if not rel:
            notes.append("no day is mentioned")
    order = ["text", "time", "ampm", "in_hours", "in_minutes", "day"]
    slots = {k: slots[k] for k in order if k in slots}
    obj = {"intent": "reminder", "slots": slots}
    if missing:
        obj["missing"] = ["text"]
        notes.append("the user asks for a reminder but does NOT say what it is about")
    return spec(obj, notes, has_num=has_num)


def gen_weather(rng, missing):
    slots, notes = {}, []
    if rng.random() < 0.55:
        slots["location"] = rng.choice(LOCATIONS)
        notes.append(f"location '{slots['location']}'")
    else:
        notes.append("no location is mentioned")
    if rng.random() < 0.5:
        d = rng.choices(["today", "tomorrow"] + WEEKDAYS, [25, 40] + [5] * 7)[0]
        slots["day"] = d
        notes.append(f"day '{d}'")
    else:
        notes.append("no day is mentioned")
    obj = {"intent": "weather", "slots": slots}
    notes.append("can be any weather question: rain, temperature, umbrella, forecast, snow, sunny...")
    return spec(obj, notes)


UNKNOWN_CATS = [
    ("chit-chat", "small talk / greeting / thanks / feelings, e.g. 'how are you', 'good morning', 'thanks a lot', 'I'm bored'"),
    ("joke_story", "asks for a joke, a story, a poem, a fun fact or a song lyric (not to play music)"),
    ("general_knowledge", "a general knowledge / trivia question (history, science, geography, people)"),
    ("math_conversion", "a math problem or unit conversion question"),
    ("time_date", "asks what time or date it is, how many days until something, what day of the week it is (NOT setting anything)"),
    ("unsupported_device", "a command for an UNSUPPORTED device: door lock, garage door, blinds/curtains, vacuum robot, TV channel, washing machine, dishwasher, oven/stove, coffee machine, fan, sprinkler, security camera, doorbell (NOT lights, thermostat, music, alarms, timers)"),
    ("unsupported_service", "a request for an UNSUPPORTED service: order food/pizza, call or text someone, send an email, add to shopping list, add a calendar meeting, book a taxi/flight, navigation/directions, translation, search the web, check stock prices or sports scores, buy something online"),
    ("tricky_out_of_scope", "sounds like a command but is out of scope: uses words like set/turn/play/remind/light/alarm in an unrelated meaning, e.g. 'set the table for dinner', 'play a game with me', 'what's a light year', 'my alarm clock is broken, how do I fix it', 'how do timers work'"),
    ("opinion_advice", "asks for advice, an opinion, a recommendation or a definition (cooking tips, health, what movie to watch)"),
    ("assistant_meta", "asks about the assistant itself or random requests: 'what's your name', 'who made you', 'can you sing', 'stop talking' "),
]


def gen_unknown(rng, missing):
    name, desc = rng.choice(UNKNOWN_CATS)
    s = spec({"intent": "unknown", "slots": {}},
             [f"category: {desc}",
              "it must NOT be a request to set an alarm/timer, cancel one, control lights, the thermostat or music, "
              "create a reminder, or ask about the weather",
              f"be creative, pick a random topic (seed word: '{rng.choice(SEED_WORDS)}')"])
    s["category"] = name
    return s


SEED_WORDS = ["ocean", "football", "grandma", "pizza", "mars", "piano", "taxes", "volcano",
              "birthday", "dinosaur", "coffee", "exam", "car", "cat", "bank", "museum",
              "train", "summer", "chess", "garden", "moon", "phone", "doctor", "movie",
              "turkey", "egypt", "computer", "money", "wedding", "snow", "book", "shoes",
              "dog", "rice", "bridge", "olympics", "guitar", "airport", "neighbor", "spider"]

GENERATORS = {
    "set_alarm": gen_set_alarm, "set_timer": gen_set_timer, "cancel": gen_cancel,
    "light": gen_light, "thermostat": gen_thermostat, "media": gen_media,
    "reminder": gen_reminder, "weather": gen_weather, "unknown": gen_unknown,
}
# (intent ağırlığı, missing olasılığı) -- missing toplamda ~%9 olacak şekilde
INTENT_WEIGHTS = {
    "set_alarm": (11, 0.2), "set_timer": (11, 0.18), "cancel": (8, 0.15),
    "light": (13, 0.0), "thermostat": (9, 0.18), "media": (13, 0.0),
    "reminder": (12, 0.2), "weather": (9, 0.0), "unknown": (13, 0.0),
}


def build_specs(n, seed=1234):
    rng = random.Random(seed)
    intents = list(INTENT_WEIGHTS)
    w = [INTENT_WEIGHTS[i][0] for i in intents]
    specs = []
    for sid in range(n):
        intent = rng.choices(intents, w)[0]
        missing = rng.random() < INTENT_WEIGHTS[intent][1]
        s = GENERATORS[intent](rng, missing)
        ok, reason = validate(s["obj"])
        assert ok, (s, reason)
        styles = BASE_STYLES + (["indirect"] * 3 if s["indirect_ok"] else [])
        s["style"] = rng.choice(styles)
        s["num_style"] = rng.choices(list(NUM_STYLES), [45, 30, 25])[0] if s["has_num"] else None
        s["spec_id"] = sid
        s["intent"] = intent
        specs.append(s)
    return specs


# ----------------------------------------------------------------------------
# v2 ek üretim ("extra" modu): test setinde olup eğitim verisinde az temsil edilen ÜSLUPLAR.
# Test setinden cümle kopyalanmaz; yalnızca üslup kategorileri hedeflenir (hata analizi:
# results/error_analysis_v1.csv -> clock_time, duration_arith, direction_reversed,
# schema_invalid/action_other (eş anlamlı fiiller), missing_handling, intent_unknown_as_cmd).
# ----------------------------------------------------------------------------
HOURW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
PAST = {5: "five past", 10: "ten past", 15: "quarter past", 20: "twenty past", 25: "twenty-five past",
        30: "half past"}
TO = {35: "twenty-five to", 40: "twenty to", 45: "quarter to", 50: "ten to", 55: "five to"}
MINW = {5: "oh five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty-five", 30: "thirty",
        35: "thirty-five", 40: "forty", 45: "forty-five", 50: "fifty", 55: "fifty-five"}
EXTRA_STYLES = ["typo"] * 25 + ["lower_nopunct"] * 20 + ["filler"] * 20 + \
               ["short", "polite", "question", "casual", "imperative", "long", "fragment"] * 5


def clock_phrase(rng, intent):
    """Konuşma dilinde saat: (slots, not, day). quarter to / half past / twenty to / noon / midnight /
    tonight / saatin yazıyla söylenmesi. "X to H" ifadesinde gösterilen saat bir sonraki saattir:
    "quarter to eight" = 7:45."""
    kind = rng.choices(["past", "to", "words", "noon", "midnight"], [32, 28, 26, 7, 7])[0]
    if kind in ("noon", "midnight"):
        word = rng.choice(["noon", "midday", "12 noon"]) if kind == "noon" else rng.choice(["midnight", "12 midnight"])
        t = "12:00" if kind == "noon" else "00:00"
        return {"time": t}, f"time {t}: say the time as '{word}' (no am/pm needed)", None
    ctx = rng.choices(["none", "am", "pm"], [40, 25, 35])[0]
    h12 = rng.randint(1, 12) if ctx == "none" else (rng.randint(5, 11) if ctx == "am" else rng.randint(1, 11))
    if kind == "past":
        m = rng.choice(list(PAST))
        phrase = f"{PAST[m]} {HOURW[h12]}"
    elif kind == "to":
        m = rng.choice(list(TO))
        phrase = f"{TO[m]} {HOURW[h12 % 12 + 1]}"
    else:
        m = rng.choice([0, 0] + list(MINW))
        phrase = f"{HOURW[h12]} o'clock" if m == 0 else f"{HOURW[h12]} {MINW[m]}"
    if ctx == "none":
        note = (f"time {h12:02d}:{m:02d} + ampm false: say the time as '{phrase}' WITHOUT am/pm and WITHOUT any "
                "morning/evening/tonight/night word"
                + (" and WITHOUT wake-up verbs (say 'set an alarm', 'alarm for')" if intent == "set_alarm" else ""))
        return {"time": f"{h12:02d}:{m:02d}", "ampm": False}, note, None
    day = None
    if ctx == "am":
        hh = h12
        cue = rng.choice(["in the morning", "am", "this morning"]
                         + (["a wake-up verb ('wake me up', 'get me up')"] * 2 if intent == "set_alarm" else []))
    else:
        hh = h12 + 12
        if hh >= 18:
            cue = rng.choice(["tonight", "in the evening", "pm", "this evening", "at night" if hh >= 21 else "pm"])
        else:
            cue = rng.choice(["pm", "in the afternoon", "this afternoon"])
        if cue == "tonight" and intent == "reminder":
            day = "today"
    t = f"{hh:02d}:{m:02d}"
    note = f"time {t}: say the time as '{phrase}' together with the context {cue!r}"
    if day:
        note += "; 'tonight' in a reminder also means day today (no other day word)"
    return {"time": t}, note, day


def x_clock(rng):
    intent = rng.choice(["set_alarm", "set_alarm", "reminder"])
    slots, note, day = clock_phrase(rng, intent)
    notes = [note]
    if intent == "set_alarm":
        if rng.random() < 0.3:
            r = rng.choice(["daily", "weekdays", "weekends"])
            slots["repeat"] = r
            notes.append(f"repeat {r}")
        if rng.random() < 0.15:
            slots["label"] = rng.choice(ALARM_LABELS)
            notes.append(f"label '{slots['label']}'; use the exact word(s)")
        notes.append("an alarm has no day; do not mention any day")
    else:
        text = rng.choice(REMINDER_TEXTS)
        slots = {"text": text, **slots}
        notes.insert(0, f"text '{text}' = what to be reminded of; exact words '{text}'")
        if day:
            slots["day"] = day
        elif rng.random() < 0.3:
            d = rng.choice(["tomorrow", "friday", "monday", "saturday"])
            slots["day"] = d
            notes.append(f"day '{d}'")
        else:
            notes.append("no day is mentioned")
    return spec({"intent": intent, "slots": reorder_slots(intent, slots)}, notes)


def reorder_slots(intent, slots):
    from schema import SLOT_ORDER
    return {k: slots[k] for k in SLOT_ORDER[intent] if k in slots}


def x_fraction(rng):
    intent = rng.choices(["set_timer", "set_alarm", "reminder"], [55, 20, 25])[0]
    rel = intent != "set_timer"
    c, how = sample_duration_v2(rng, rel=rel, frac_p=0.75)
    notes = [f"duration {comp_gloss(c)}; {how}"]
    if intent == "set_timer":
        slots = dict(c)
        if rng.random() < 0.35:
            slots["label"] = rng.choice(TIMER_LABELS)
            notes.append(f"label '{slots['label']}' = what the timer is for; exact word(s)")
    elif intent == "set_alarm":
        slots = rel_slots(c)
        notes.append("relative alarm: wake me up / alarm IN that much time from now")
    else:
        text = rng.choice(REMINDER_TEXTS)
        slots = {"text": text, **rel_slots(c)}
        notes.insert(0, f"text '{text}' = what to be reminded of; exact words '{text}'")
        notes.append("relative reminder: IN that much time from now")
    return spec({"intent": intent, "slots": reorder_slots(intent, slots)}, notes)


INDIRECT = {
    # (intent, slots, durum açıklaması) -- etiket her zaman durumu GİDEREN eylem
    "light_on": ("light", {"action": "on"}, "the room is dark / they can't see / it's pitch black (lights are off)"),
    "light_brighten": ("light", {"action": "brighten"}, "the light is on but too weak: dim in here, hard to read, not bright enough"),
    "light_dim": ("light", {"action": "dim"}, "the light is too bright / blinding / hurts their eyes"),
    "light_off": ("light", {"action": "off"}, "they are leaving the room or going to sleep and the lights are not needed anymore (say so without the word 'off')"),
    "heat_up": ("thermostat", {"delta": 1}, "they feel cold: chilly, freezing, cold, shivering"),
    "heat_down": ("thermostat", {"delta": -1}, "they feel hot: too warm, stuffy, boiling, sweating"),
    "heat_on": ("thermostat", {"action": "on"}, "they are cold and want the heating started (e.g. 'brr, get the heating going')"),
    "vol_up": ("media", {"action": "volume_up"}, "they can't hear the music / it is too quiet"),
    "vol_down": ("media", {"action": "volume_down"}, "the music is too loud / the baby is sleeping / neighbors complain"),
    "next": ("media", {"action": "next"}, "they dislike the current song (boring, terrible, heard it too often)"),
    "pause": ("media", {"action": "pause"}, "something interrupts them briefly (phone call, someone at the door) and they want the music held"),
}


def x_indirect(rng):
    key = rng.choices(list(INDIRECT), [12, 8, 8, 6, 12, 12, 4, 10, 8, 6, 4])[0]
    intent, slots, desc = INDIRECT[key]
    slots = dict(slots)
    notes = [f"INDIRECT: the user only describes the situation: {desc}; do not name the action verb explicitly"]
    if intent in ("light", "thermostat") and rng.random() < 0.4:
        slots["room"] = rng.choice(ROOMS[:12])
        notes.append(f"room '{slots['room']}'; use the exact word(s)")
    else:
        notes.append("no room is mentioned")
    return spec({"intent": intent, "slots": reorder_slots(intent, slots)}, notes)


def x_light_multi(rng):
    room = rng.choice(ROOMS)
    r = rng.random()
    if r < 0.55:
        slots = {"action": "set", "room": room, "brightness": rng.choice([10, 20, 30, 40, 50, 60, 70, 80, 25, 75]),
                 "color": rng.choice(COLORS)}
        notes = [f"set the {room} lights to {slots['brightness']} percent AND color '{slots['color']}' in one request"]
    elif r < 0.8:
        slots = {"action": "set", "room": room, "brightness": rng.choice([20, 30, 40, 50, 60, 70, 80]),
                 "color": rng.choice(COLORS)}
        notes = [f"phrase it as 'turn on the {room} lights and make them {slots['color']} at {slots['brightness']} percent' "
                 "(a brightness level is given, so the action is set, not on)"]
    else:
        slots = {"action": "on", "room": room, "color": rng.choice(COLORS)}
        notes = [f"switch the {room} lights on and make them {slots['color']} (no brightness level -> action on)"]
    notes.append("use the exact room and color words")
    return spec({"intent": "light", "slots": slots}, notes, has_num="brightness" in slots)


def x_missing(rng):
    k = rng.choices(["alarm", "alarm_morning", "timer", "timer_label", "reminder", "cancel", "thermo", "light"],
                    [12, 8, 10, 12, 14, 10, 10, 14])[0]
    if k in ("alarm", "alarm_morning"):
        obj = {"intent": "set_alarm", "slots": {}, "missing": ["time"]}
        notes = ["the user wants an alarm but gives no clock time and no duration"]
        if k == "alarm_morning":
            notes.append("they may say a vague part of day like 'tomorrow morning' or 'early' (not a time, alarm has no day slot)")
        elif rng.random() < 0.3:
            obj["slots"]["repeat"] = rng.choice(["daily", "weekdays", "weekends"])
            notes.append(f"repeat {obj['slots']['repeat']}")
    elif k in ("timer", "timer_label"):
        obj = {"intent": "set_timer", "slots": {}, "missing": ["duration"]}
        notes = ["the user wants a timer but does NOT say how long; no number, no duration"]
        if k == "timer_label":
            obj["slots"]["label"] = rng.choice(TIMER_LABELS)
            notes.append(f"label '{obj['slots']['label']}' = what the timer is for (e.g. 'a timer for the {obj['slots']['label']}')")
    elif k == "reminder":
        obj = {"intent": "reminder", "slots": {}, "missing": ["text"]}
        notes = ["the user asks for a reminder but does NOT say what it is about"]
        r = rng.random()
        if r < 0.4:
            ts, note = time_slots(rng, 0.4)
            obj["slots"].update(ts)
            notes.append(note)
        elif r < 0.7:
            d = rng.choice(["tomorrow", "today", "friday", "monday"])
            obj["slots"]["day"] = d
            notes.append(f"day '{d}'")
    elif k == "cancel":
        obj = {"intent": "cancel", "slots": {}, "missing": ["target"]}
        notes = ["the user wants to cancel something but does not say if it is an alarm, timer or reminder ('cancel that', 'scrap it')"]
    elif k == "thermo":
        obj = {"intent": "thermostat", "slots": {}, "missing": ["celsius"]}
        notes = ["the user wants to change the temperature/thermostat but gives no value, no direction and no on/off"]
    else:
        room = rng.choice(ROOMS)
        obj = {"intent": "light", "slots": {"room": room}, "missing": ["action"]}
        notes = [f"the user mentions the {room} light but does NOT say what to do with it (on? off? dim?), "
                 "e.g. a bare fragment like 'the <room> light' or 'do the <room> lights'; use the exact room words"]
    return spec(obj, notes)


UNKNOWN_LOOKALIKE = [
    "a STATUS question about a supported device (is the X light on? what temperature is it inside the house? "
    "is my alarm set? how much time is left on the timer? what song is this?) -- questions are not commands",
    "a command for an UNSUPPORTED device that sounds like a light/thermostat/music command: fan, TV, vacuum cleaner, "
    "door lock, garage door, blinds, coffee machine, washing machine, humidifier; may mention a room",
    "a messaging / calling / shopping request: send a message to someone, call someone, text someone, "
    "add something to the shopping list, email someone",
    "a knowledge question that mentions alarms, timers, music, weather words or temperatures but asks for facts "
    "(who sang a song, how do alarms work, how long to boil pasta, how many minutes in a day, what is a thermostat)",
    "a greeting or social phrase that sounds like a routine trigger: good night, good morning, I'm home, "
    "I'm leaving, thanks, see you later",
]


def x_unknown(rng):
    s = spec({"intent": "unknown", "slots": {}},
             [f"category: {rng.choice(UNKNOWN_LOOKALIKE)}",
              "it must NOT be a request to set an alarm/timer, cancel one, control lights, the thermostat or music, "
              "create a reminder, or ask about the weather forecast",
              f"pick a random topic (seed word: '{rng.choice(SEED_WORDS)}')"])
    s["category"] = "lookalike"
    return s


def x_rules(rng):
    """Eş anlamlı fiiller ve küçük kural farkları (schema_invalid / action_other / slot_value_span)."""
    k = rng.choice(["light_off_slang", "light_up_slang", "light_down_slang", "put_on", "resume", "mute", "skip",
                    "query_by", "query_genre", "alarm_label_multi", "reminder_text_long", "cancel_about",
                    "half_degree", "weather_indirect", "alarm_tomorrow"])
    room = rng.choice(ROOMS) if rng.random() < 0.6 else None
    rs = {"room": room} if room else {}
    rn = [f"room '{room}'; exact words"] if room else ["no room is mentioned"]
    if k == "light_off_slang":
        return spec({"intent": "light", "slots": {"action": "off", **rs}},
                    ["lights off, using an informal verb such as 'kill', 'cut', 'shut off', 'douse', 'switch off'"] + rn)
    if k == "light_up_slang":
        return spec({"intent": "light", "slots": {"action": "brighten", **rs}},
                    ["make the lights brighter using an informal phrase like 'way up', 'crank up', 'turn up', 'bump up' (no level)"] + rn)
    if k == "light_down_slang":
        return spec({"intent": "light", "slots": {"action": "dim", **rs}},
                    ["make the lights dimmer using a phrase like 'turn down', 'lower', 'tone down', 'take down a notch' (no level)"] + rn)
    if k == "put_on":
        q = rng.choice(QUERIES + QUERIES_EXTRA)
        return spec({"intent": "media", "slots": {"action": "play", "query": q}},
                    [f"play '{q}' using the phrase 'put on' / 'throw on' / 'queue up' / 'blast'; exact words '{q}'"])
    if k == "resume":
        return spec({"intent": "media", "slots": {"action": "resume"}},
                    ["continue the paused music: 'keep playing', 'carry on', 'unpause', 'go on with the song', 'start it again'"])
    if k == "mute":
        return spec({"intent": "media", "slots": {"action": "set_volume", "volume": 0}},
                    ["mute / silence the speaker or music (volume 0); use 'mute' or 'silence' rather than the number"])
    if k == "skip":
        return spec({"intent": "media", "slots": {"action": "next"}},
                    ["skip to the next track; may be a single word like 'skip' or 'skip it' or 'next one'"])
    if k == "query_by":
        q = rng.choice(QUERIES_BY)
        return spec({"intent": "media", "slots": {"action": "play", "query": q}},
                    [f"play the song with exactly the words '{q}' (song title + 'by' + artist; keep the whole phrase)"])
    if k == "query_genre":
        q = rng.choice(["rock music", "pop music", "jazz music", "country music", "classical music", "reggae music",
                        "hip hop music", "metal music", "blues music", "dance music"])
        return spec({"intent": "media", "slots": {"action": "play", "query": q}},
                    [f"play '{q}' (keep the word 'music'; e.g. 'play some {q}')"])
    if k == "alarm_label_multi":
        lab = rng.choice(["take medicine", "pick up kids", "morning run", "team meeting", "feed the dog",
                          "catch the train", "water plants", "school run"])
        ts, note = time_slots(rng, 0.4, wake_ok=True)
        return spec({"intent": "set_alarm", "slots": {**ts, "label": lab}},
                    [note, f"label '{lab}' (multi-word; e.g. 'labeled {lab}', 'called {lab}'); exact words"], has_num=True)
    if k == "reminder_text_long":
        txt = rng.choice(["buy flowers for anna", "take the bread out", "call the plumber about the sink",
                          "bring the laptop charger", "send the invoice to mark", "pick up the cake from the bakery",
                          "return the keys to the landlord", "book tickets for the concert"])
        d = rng.choice(["tomorrow", "saturday", "monday", "friday", None])
        sl = {"text": txt, **({"day": d} if d else {})}
        return spec({"intent": "reminder", "slots": sl},
                    [f"text '{txt}' = the full thing to remember, exact words (keep every word of it)"]
                    + ([f"day '{d}'"] if d else ["no day or time is mentioned"]))
    if k == "cancel_about":
        lab = rng.choice(["dentist", "pay rent", "medicine", "call mom", "buy milk", "gym", "meeting"])
        tgt = rng.choice(["reminder", "alarm"])
        return spec({"intent": "cancel", "slots": {"target": tgt, "label": lab}},
                    [f"cancel/delete the {tgt} about '{lab}' (e.g. 'my {tgt} about {lab}', 'the {lab} {tgt}'); "
                     f"label exact words '{lab}'"])
    if k == "half_degree":
        d = rng.choice([0.5, -0.5])
        return spec({"intent": "thermostat", "slots": {"delta": d}},
                    [f"{'raise' if d > 0 else 'lower'} the temperature by half a degree"])
    if k == "weather_indirect":
        day = rng.choice(["today", "tomorrow", "saturday", "friday"])
        loc = rng.choice(LOCATIONS) if rng.random() < 0.4 else None
        sl = {**({"location": loc} if loc else {}), "day": day}
        return spec({"intent": "weather", "slots": sl},
                    [f"indirect weather question for day '{day}': do I need an umbrella / a jacket / sunscreen / "
                     "should I wear a coat"] + ([f"location '{loc}'"] if loc else ["no location is mentioned"]))
    # alarm_tomorrow: alarmın gün slotu yok -> "tomorrow" atılır
    ts, note = time_slots(rng, 0.0, wake_ok=True)
    return spec({"intent": "set_alarm", "slots": ts},
                [note, "the user also says 'tomorrow' (an alarm has no day slot, so it is simply not in the JSON)"],
                has_num=True)


QUERIES_EXTRA = ["the cranberries", "the strokes", "the smiths", "the clash", "lana del rey", "kendrick lamar",
                 "ambient music", "workout music", "sleep sounds", "fleetwood mac"]
QUERIES_BY = ["yesterday by the beatles", "thriller by michael jackson", "hello by adele", "yellow by coldplay",
              "wonderwall by oasis", "halo by beyonce", "roar by katy perry", "creep by radiohead",
              "zombie by the cranberries", "believer by imagine dragons", "levitating by dua lipa",
              "smells like teen spirit by nirvana", "hey jude by the beatles", "lose yourself by eminem"]

EXTRA_MIX = {"clock": (x_clock, 450), "fraction": (x_fraction, 400), "indirect": (x_indirect, 450),
             "light_multi": (x_light_multi, 200), "missing": (x_missing, 300), "unknown": (x_unknown, 300),
             "rules": (x_rules, 400)}


def build_specs_extra(n, seed=4321):
    """Kategori payları EXTRA_MIX'e göre; üslup typo/küçük harf/dolgu ağırlıklı."""
    rng = random.Random(seed)
    cats = list(EXTRA_MIX)
    w = [EXTRA_MIX[c][1] for c in cats]
    specs = []
    for sid in range(n):
        cat = rng.choices(cats, w)[0]
        s = EXTRA_MIX[cat][0](rng)
        ok, reason = validate(s["obj"])
        assert ok, (cat, s, reason)
        s["style"] = rng.choice(EXTRA_STYLES)
        s["num_style"] = (rng.choices(list(NUM_STYLES), [40, 40, 20])[0]
                          if s["has_num"] and cat not in ("clock", "fraction") else None)
        s["spec_id"] = sid
        s["intent"] = s["obj"]["intent"]
        s["category"] = s.get("category") or cat
        specs.append(s)
    return specs


# ----------------------------------------------------------------------------
# LLM çağrıları
# ----------------------------------------------------------------------------
SCHEMA_SUMMARY = """A small voice assistant converts an English user command into JSON.
Intents and slots:
- set_alarm: time ("HH:MM", 24h) OR in_hours/in_minutes (relative: "wake me up in 20 minutes" -> in_minutes 20), repeat (once|daily|weekdays|weekends), label
- set_timer: hours, minutes, seconds (duration COMPONENTS exactly as said, no unit conversion), label
- cancel: target (alarm|timer|reminder|all), label
- light: action (on|off|dim|brighten|set), room, brightness (0-100, only with set), color
- thermostat: action (on|off: turn heating/AC on or off), celsius (absolute target) OR delta (relative change; "a bit warmer" = 1, "a bit cooler" = -1), room
- media: action (play|pause|resume|stop|next|previous|volume_up|volume_down|set_volume), query (what to play, the user's words; a leading "the" is kept: "the beatles"), volume (0-100)
- reminder: text (what to remember), time ("HH:MM") OR in_hours/in_minutes (relative), day (today|tomorrow|weekday)
- weather: location, day
- unknown: anything else (chit-chat, questions, status questions, unsupported devices like door locks/TV/fan, unsupported services like ordering food or messaging someone)
Rules: only information the user actually said becomes a slot. If a required slot (set_alarm time, set_timer duration,
cancel.target, light action, thermostat action/value, reminder.text) is not said, it is listed in "missing"
(timer without duration -> "missing":["duration"]).
Durations are written as the components the user said, without converting units: "90 minutes" -> minutes 90,
"ninety seconds" -> seconds 90, "1 hour 15 minutes" -> hours 1, minutes 15, "an hour and a half" -> hours 1, minutes 30.
Only fractions expand to the next smaller unit: "half an hour" -> minutes 30, "a quarter of an hour" -> minutes 15,
"two and a half minutes" -> minutes 2, seconds 30. Relative alarm/reminder times use in_hours/in_minutes the same way.
Clock times: 7 am = "07:00", 7 pm = "19:00", "quarter to eight" = 7:45, "twenty past six" = 6:20, "half past five" = 5:30,
wake-up verbs mean morning ("wake me up at 6:30" = "06:30", no flag), tonight at 8 = "20:00", noon = "12:00",
midnight = "00:00". If a clock time has NO am/pm and no context word (morning/evening/tonight/wake me up...), it is
written as heard (1-12) plus "ampm":false: "at 7" -> "time":"07:00","ampm":false; "half past two" -> "time":"02:30","ampm":false.
A reminder "tonight" also gets day "today". Alarms have no day slot ("tomorrow" for an alarm is dropped).
Relative times ("in 20 minutes") are NOT converted to clock times."""

GEN_SYSTEM = SCHEMA_SUMMARY + """

Your job: for each target JSON you are given, write ONE realistic thing a user might say (or type) to the assistant
that maps EXACTLY to that JSON. Requirements:
- Every slot value in the JSON must be expressed in the sentence; NOTHING else that would become a slot may be added
  (no extra room, time, day, label, song, location, etc. unless it is in the JSON).
- Follow the given style and number-writing instructions.
- Text slot values (label, room, text, query, location, color) must appear with the same words (any capitalization
  is fine). The reminder "text" must appear as a complete phrase with NOTHING appended to it (if text is
  'pick up the kids', do not write 'pick up the kids from school').
- Never write JSON keys, slot names or technical words (no 'delta', 'in_minutes', 'set_volume', 'label', 'ampm').
- When the item says how to say a duration or a clock time, say it exactly that way (same units/phrase).
- The intent must be clear from the words themselves (a reminder asks to be reminded / not to forget; an alarm
  mentions an alarm or waking up; a timer mentions a timer or countdown; etc.).
- Any extra context (reasons, feelings) must NOT mention rooms, foods, activities, songs, places, days or times
  that are not in the JSON, because those would become slots.
- Vary the wording a lot; do not start every sentence the same way. Avoid starting with "Hey assistant".
- Output only the user's words, in English. No quotes, no explanations."""

JUDGE_SYSTEM = SCHEMA_SUMMARY + """

You are a strict annotator. For each numbered item you get a user sentence and a candidate JSON. Answer true only if the
JSON is EXACTLY the correct annotation of the sentence: right intent, every slot value correct (times, numbers,
duration components as said, actions; for indirect sentences the action must FIX the described situation:
too dark -> lights on/brighter, too cold -> warmer, can't hear -> louder), no slot missing that the sentence mentions, no slot present that the sentence does not
mention, and "missing" correct. Check carefully: if the sentence mentions a room, label/purpose, day, time,
am/pm or morning/evening context, song/artist or location that is NOT reflected exactly in the JSON -> false.
A sentence that is unclear, unnatural, not English, or ambiguous between intents -> false.
Remember the ampm rule: "set an alarm for 5:05" (no am/pm, no morning/evening word, no wake-up verb) is CORRECTLY
{"time":"05:05","ampm":false}; "wake me up at 6:30" is correctly {"time":"06:30"} without ampm."""


def ollama_chat(messages, fmt, temperature, num_predict=1024, timeout=600):
    body = {
        "model": MODEL, "messages": messages, "stream": False, "think": False,
        "format": fmt, "keep_alive": "30m",
        "options": {"temperature": temperature, "top_p": 0.95, "num_ctx": NUM_CTX,
                    "num_predict": num_predict, "seed": random.randint(0, 2**31)},
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    return out["message"]["content"], out.get("eval_count", 0)


def describe(s):
    lines = [f"target JSON: {dumps(s['obj'])}"]
    lines += [f"  meaning: {n}" for n in s["notes"]]
    lines.append(f"  style: {STYLES[s['style']]}")
    if s["num_style"]:
        lines.append(f"  numbers: {NUM_STYLES[s['num_style']]}")
    return "\n".join(lines)


def gen_batch(batch):
    user = "\n\n".join(f"Item {i + 1}:\n{describe(s)}" for i, s in enumerate(batch))
    user += f"\n\nReturn JSON: {{\"sentences\": [ ... exactly {len(batch)} strings, item 1 first ... ]}}"
    fmt = {"type": "object", "properties": {"sentences": {"type": "array", "items": {"type": "string"},
                                                          "minItems": len(batch), "maxItems": len(batch)}},
           "required": ["sentences"]}
    content, ntok = ollama_chat([{"role": "system", "content": GEN_SYSTEM},
                                 {"role": "user", "content": user}], fmt, temperature=0.9)
    sents = json.loads(content)["sentences"]
    return sents, ntok


def judge_batch(pairs):
    user = "\n".join(f"{i + 1}. sentence: {t!r}\n   JSON: {j}" for i, (t, j) in enumerate(pairs))
    user += f"\n\nReturn JSON: {{\"verdicts\": [ ... exactly {len(pairs)} booleans ... ]}}"
    fmt = {"type": "object", "properties": {"verdicts": {"type": "array", "items": {"type": "boolean"},
                                                         "minItems": len(pairs), "maxItems": len(pairs)}},
           "required": ["verdicts"]}
    content, ntok = ollama_chat([{"role": "system", "content": JUDGE_SYSTEM},
                                 {"role": "user", "content": user}], fmt, temperature=0.0, num_predict=256)
    return json.loads(content)["verdicts"], ntok


def process(batch):
    try:
        sents, t1 = gen_batch(batch)
    except Exception as e:  # noqa: BLE001
        return [dict(spec_id=s["spec_id"], error=f"gen: {e}") for s in batch], 0
    if len(sents) != len(batch):
        return [dict(spec_id=s["spec_id"], error="gen: sayı uyuşmadı") for s in batch], t1
    pairs = [(t, dumps(s["obj"])) for t, s in zip(sents, batch)]
    try:
        verdicts, t2 = judge_batch(pairs)
        if len(verdicts) != len(batch):
            verdicts = [None] * len(batch)
    except Exception:  # noqa: BLE001
        verdicts, t2 = [None] * len(batch), 0
    recs = []
    for s, t, v in zip(batch, sents, verdicts):
        recs.append(dict(spec_id=s["spec_id"], text=t.strip(), json=dumps(s["obj"]), intent=s["intent"],
                         style=s["style"], num_style=s["num_style"], category=s["category"], judge=v))
    return recs, t1 + t2


def cmd_gen(args):
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = (build_specs_extra(args.n, seed=args.seed) if args.mode == "extra"
             else build_specs(args.n, seed=args.seed))
    done = set()
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # yarıda kesilmiş satır: o spec yeniden üretilir
            if "error" not in r:
                done.add(r["spec_id"])
    todo = [s for s in specs if s["spec_id"] not in done]
    # batch içinde intent karışık olsun diye karıştır (deterministik)
    random.Random(args.seed + 1).shuffle(todo)
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    log = open(args.log, "a", encoding="utf-8")
    lock = threading.Lock()
    t0 = time.time()
    n_done, n_tok = 0, 0

    def logp(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    logp(f"başla: toplam spec {len(specs)}, zaten yapılmış {len(done)}, kalan {len(todo)}, "
         f"batch {args.batch}, worker {args.workers}")
    with open(out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, b) for b in batches]
        for k, fut in enumerate(cf.as_completed(futs)):
            recs, ntok = fut.result()
            with lock:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                n_done += len(recs)
                n_tok += ntok
            if (k + 1) % 5 == 0 or k + 1 == len(batches):
                el = time.time() - t0
                rate = n_done / el
                eta = (len(todo) - n_done) / rate if rate else 0
                logp(f"{n_done}/{len(todo)} örnek, {el / 60:.1f} dk, {rate * 60:.0f} örnek/dk, "
                     f"{n_tok / el:.0f} tok/s, kalan ~{eta / 60:.1f} dk")
    logp(f"bitti: {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------
# Filtreleme, bölme, istatistik
# ----------------------------------------------------------------------------

def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", t.lower())).strip()


# am/pm bağlamı: "7am", "7 pm", "a.m.", morning/evening/tonight/noon/midnight, uyanma fiilleri
AMPM_CTX = re.compile(r"(?<![a-z])(a\.?m\.?|p\.?m\.?)(?![a-z])|\b(morning|afternoon|evening|tonight|night|noon|"
                      r"midnight|midday|wake|waking|woke|woken|get up|get me up|getting up)\b", re.I)
# 24 saat biçimi: 13:00-23:59, 00:xx, "0700", "1800", ya da "thirteen".."twenty-three" ile başlayan saat
H24 = re.compile(r"\b(1[3-9]|2[0-3]|00)[:.]?[0-5]\d\b|\b0\d[:.]?[0-5]\d\b|\b(thirteen|fourteen|fifteen|sixteen|"
                 r"seventeen|eighteen|nineteen|twenty)\b", re.I)


def ampm_issue(text, obj):
    """v1.1 ampm kuralının cümleyle kural tabanlı tutarlılık kontrolü.
    - ampm:false ama cümlede am/pm ya da bağlam kelimesi var -> 'ampm_flag_but_context'
    - time var, bayrak yok, saat 1-11 / 13-23 ama cümlede hiç bağlam ya da 24 saat biçimi yok
      -> 'ampm_missing_flag' (ör. "alarm for three o'clock" -> 15:00 yanlış)."""
    sl = obj.get("slots", {})
    if "time" not in sl:
        return None
    ctx = AMPM_CTX.search(text)
    if sl.get("ampm") is False:
        return "ampm_flag_but_context" if ctx else None
    hh = int(sl["time"][:2])
    if sl["time"] in ("00:00", "12:00"):
        return None  # noon / midnight -> bağlam kelimesi zaten aranır
    if not ctx and not H24.search(text):
        return "ampm_missing_flag"
    return None


def cmd_finalize(args):
    raw = []
    for l in open(args.raw, encoding="utf-8"):
        try:
            raw.append(json.loads(l))
        except json.JSONDecodeError:
            pass  # yarıda kesilmiş satır (süreç öldürüldüyse)
    # aynı spec_id birden çok kez varsa (hatalı + sonra başarılı) son başarılıyı al
    by_id = {}
    for r in raw:
        if "error" in r and r["spec_id"] in by_id and "error" not in by_id[r["spec_id"]]:
            continue
        by_id[r["spec_id"]] = r
    drops = Counter()
    seen = set()
    # Test sızıntısını önle: test setindeki cümlelerle (normalize edilmiş) birebir aynı olanları at.
    # Test dosyalarına yalnızca OKUMA amaçlı bakılır.
    test_texts = set()
    import glob
    for fn in glob.glob(str(DATA / "test*.jsonl")):
        for l in open(fn, encoding="utf-8"):
            try:
                test_texts.add(norm(json.loads(l).get("text", "")))
            except json.JSONDecodeError:
                pass
    clean = []
    for sid in sorted(by_id):
        r = by_id[sid]
        if "error" in r:
            drops["llm_error"] += 1
            continue
        t = r["text"].strip().strip('"').strip()
        if not t:
            drops["empty"] += 1
            continue
        ok, reason = validate(json.loads(r["json"]))
        if not ok:
            drops["schema_invalid"] += 1
            continue
        nw = len(t.split())
        if nw > 40:
            drops["too_long_gt40w"] += 1
            continue
        nt = norm(t)
        obj = json.loads(r["json"])
        bad_str = [v for k, v in obj["slots"].items()
                   if k in ("label", "room", "text", "query", "location", "color")
                   and f" {norm(v)} " not in f" {nt} "]
        if bad_str:
            drops["slot_value_not_in_text"] += 1
            continue
        iss = ampm_issue(t, obj)
        if iss:
            drops[iss] += 1
            continue
        if r["judge"] is not True:
            drops["judge_rejected" if r["judge"] is False else "judge_error"] += 1
            continue
        if nt in seen:
            drops["duplicate"] += 1
            continue
        if nt in test_texts:
            drops["test_overlap"] += 1
            continue
        seen.add(nt)
        clean.append(dict(text=t, json=r["json"], intent=r["intent"],
                          _style=r["style"], _missing="missing" in obj))
    rng = random.Random(args.seed)
    # unknown hiç reddedilmediği için payı hedefin (~%12) üstüne çıkıyor -> rastgele seyrelt
    unk = [r for r in clean if r["intent"] == "unknown"]
    other = [r for r in clean if r["intent"] != "unknown"]
    max_unk = int(round(args.unknown_frac * len(other) / (1 - args.unknown_frac)))
    if len(unk) > max_unk:
        rng.shuffle(unk)
        drops["unknown_downsampled"] += len(unk) - max_unk
        unk = unk[:max_unk]
    clean = other + unk
    rng.shuffle(clean)
    n_val = round(len(clean) * 0.05)
    val, train = clean[:n_val], clean[n_val:]
    for name, rows in (("train", train), ("val", val)):
        with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"text": r["text"], "json": r["json"], "intent": r["intent"]},
                                   ensure_ascii=False) + "\n")
    # istatistik
    rows = []
    add = lambda sec, k, v: rows.append((sec, k, v))  # noqa: E731
    add("total", "specs_generated", len(by_id))
    add("total", "clean", len(clean))
    add("total", "dropped", sum(drops.values()))
    add("total", "train", len(train))
    add("total", "val", len(val))
    for k, v in drops.most_common():
        add("dropped_reason", k, v)
    ic = Counter(r["intent"] for r in clean)
    for k in GENERATORS:
        add("intent_count", k, ic.get(k, 0))
        add("intent_pct", k, round(100 * ic.get(k, 0) / max(1, len(clean)), 2))
    nm = sum(r["_missing"] for r in clean)
    add("missing", "count", nm)
    add("missing", "pct", round(100 * nm / max(1, len(clean)), 2))
    mc = Counter(r["intent"] for r in clean if r["_missing"])
    for k, v in sorted(mc.items()):
        add("missing_by_intent", k, v)
    wc = [len(r["text"].split()) for r in clean]
    add("words", "mean", round(sum(wc) / max(1, len(wc)), 2))
    add("words", "min", min(wc) if wc else 0)
    add("words", "max", max(wc) if wc else 0)
    sc = Counter(r["_style"] for r in clean)
    for k, v in sorted(sc.items()):
        add("style_count", k, v)
    # judge'ın intent bazında red oranı (bilgi amaçlı)
    jr = Counter(); jt = Counter()
    for r in by_id.values():
        if "error" not in r:
            jt[r["intent"]] += 1
            jr[r["intent"]] += r["judge"] is False
    for k in GENERATORS:
        if jt[k]:
            add("judge_reject_pct_by_intent", k, round(100 * jr[k] / jt[k], 2))
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerows(rows)
    for r in rows:
        print(*r, sep=",")


def cmd_finalize_v2(args):
    """Şema v2 eğitim verisi: eski temizlenmiş (convert_v2.py çıktısı) + yeni ek üretim.
    Yeni örneklere v1 filtreleri (hakem, slot değeri cümlede, ampm, uzunluk) + convert_v2.clean_v2
    (süre/saat/yön/küçük harf) + tekrar + test seti birebir çakışma filtresi uygulanır.
    Sonra tamamı karıştırılıp %95/%5 bölünür."""
    from convert_v2 import clean_v2
    test_texts = set()
    import glob
    for fn in glob.glob(str(DATA / "test*.jsonl")):
        for l in open(fn, encoding="utf-8"):
            try:
                test_texts.add(norm(json.loads(l).get("text", "")))
            except json.JSONDecodeError:
                pass
    seen, pool = set(), []
    drops_old, drops = Counter(), Counter()
    for l in open(args.old, encoding="utf-8"):
        r = json.loads(l)
        nt = norm(r["text"])
        if nt in seen:
            drops_old["duplicate"] += 1
            continue
        if nt in test_texts:
            drops_old["test_overlap"] += 1
            continue
        seen.add(nt)
        pool.append(dict(text=r["text"], json=r["json"], intent=r["intent"], _src="v1_converted",
                         _cat=None, _style=None))
    by_id = {}
    for l in open(args.raw, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if "error" in r and r["spec_id"] in by_id and "error" not in by_id[r["spec_id"]]:
            continue
        by_id[r["spec_id"]] = r
    n_lc = 0
    for sid in sorted(by_id):
        r = by_id[sid]
        if "error" in r:
            drops["llm_error"] += 1
            continue
        t = r["text"].strip().strip('"').strip()
        obj = json.loads(r["json"])
        if not t:
            drops["empty"] += 1
            continue
        if len(t.split()) > 40:
            drops["too_long_gt40w"] += 1
            continue
        nt = norm(t)
        if [v for k, v in obj["slots"].items() if k in ("label", "room", "text", "query", "location", "color")
                and f" {norm(v)} " not in f" {nt} "]:
            drops["slot_value_not_in_text"] += 1
            continue
        iss = ampm_issue(t, obj)
        if iss:
            drops[iss] += 1
            continue
        if r["judge"] is not True:
            drops["judge_rejected" if r["judge"] is False else "judge_error"] += 1
            continue
        new, why, lc = clean_v2(t, obj, from_v1=False)
        if why:
            drops[why] += 1
            continue
        n_lc += lc
        if nt in seen:
            drops["duplicate"] += 1
            continue
        if nt in test_texts:
            drops["test_overlap"] += 1
            continue
        seen.add(nt)
        pool.append(dict(text=t, json=dumps(new), intent=new["intent"], _src="v2_extra",
                         _cat=r.get("category"), _style=r.get("style")))
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    n_val = round(len(pool) * 0.05)
    val, train = pool[:n_val], pool[n_val:]
    (DATA / "v2").mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(DATA / "v2" / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps({"text": r["text"], "json": r["json"], "intent": r["intent"]},
                                   ensure_ascii=False) + "\n")
    rows = []
    add = lambda sec, k, v: rows.append((sec, k, v))  # noqa: E731
    new_rows = [r for r in pool if r["_src"] == "v2_extra"]
    add("total", "v1_converted_in", sum(1 for r in pool if r["_src"] == "v1_converted") + sum(drops_old.values()))
    add("total", "v1_converted_kept", sum(1 for r in pool if r["_src"] == "v1_converted"))
    add("total", "extra_specs_generated", len(by_id))
    add("total", "extra_kept", len(new_rows))
    add("total", "extra_dropped", sum(drops.values()))
    add("total", "extra_lowercased", n_lc)
    add("total", "all", len(pool))
    add("total", "train", len(train))
    add("total", "val", len(val))
    for k, v in drops_old.most_common():
        add("v1_dropped_reason", k, v)
    for k, v in drops.most_common():
        add("extra_dropped_reason", k, v)
    gen_cat = Counter(r.get("category") for r in by_id.values() if "error" not in r)
    kept_cat = Counter(r["_cat"] for r in new_rows)
    for k in sorted(gen_cat, key=str):
        add("extra_category_generated", k, gen_cat[k])
        add("extra_category_kept", k, kept_cat.get(k, 0))
    ic = Counter(r["intent"] for r in pool)
    for k in GENERATORS:
        add("intent_count", k, ic.get(k, 0))
        add("intent_pct", k, round(100 * ic.get(k, 0) / max(1, len(pool)), 2))
    nm = sum('"missing"' in r["json"] for r in pool)
    add("missing", "count", nm)
    add("missing", "pct", round(100 * nm / max(1, len(pool)), 2))
    mc = Counter(r["intent"] for r in pool if '"missing"' in r["json"])
    for k, v in sorted(mc.items()):
        add("missing_by_intent", k, v)
    dc = Counter()
    for r in pool:
        sl = json.loads(r["json"])["slots"]
        for k in ("hours", "minutes", "seconds", "in_hours", "in_minutes"):
            if k in sl:
                dc[f"{r['intent']}.{k}"] += 1
    for k, v in sorted(dc.items()):
        add("duration_slot_count", k, v)
    wc = [len(r["text"].split()) for r in pool]
    add("words", "mean", round(sum(wc) / max(1, len(wc)), 2))
    add("words", "min", min(wc))
    add("words", "max", max(wc))
    sc = Counter(r["_style"] for r in new_rows)
    for k, v in sorted(sc.items(), key=lambda x: str(x[0])):
        add("extra_style_count", k, v)
    jr, jt = Counter(), Counter()
    for r in by_id.values():
        if "error" not in r:
            jt[r.get("category")] += 1
            jr[r.get("category")] += r["judge"] is False
    for k in sorted(jt, key=str):
        add("extra_judge_reject_pct_by_category", k, round(100 * jr[k] / jt[k], 2))
    with open(args.stats, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerows(rows)
    for r in rows:
        print(*r, sep=",")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=7600)
    g.add_argument("--out", default=str(DATA / "raw.jsonl"))
    g.add_argument("--log", default=str(DATA / "gen_data.log"))
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--seed", type=int, default=1234)
    g.add_argument("--mode", choices=["base", "extra"], default="base",
                   help="extra: v2 hedefli üslup kategorileri (build_specs_extra)")
    f2 = sub.add_parser("finalize_v2")
    f2.add_argument("--raw", default=str(DATA / "v2" / "raw_extra.jsonl"))
    f2.add_argument("--old", default=str(DATA / "v2" / "converted.jsonl"))
    f2.add_argument("--stats", default=str(ROOT / "results" / "data_stats_v2.csv"))
    f2.add_argument("--seed", type=int, default=0)
    f = sub.add_parser("finalize")
    f.add_argument("--raw", default=str(DATA / "raw.jsonl"))
    f.add_argument("--stats", default=str(ROOT / "results" / "data_stats.csv"))
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--unknown_frac", type=float, default=0.12)
    a = ap.parse_args()
    {"gen": cmd_gen, "finalize": cmd_finalize, "finalize_v2": cmd_finalize_v2}[a.cmd](a)


if __name__ == "__main__":
    main()
