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
            "(NOT in the names/values that appear in the JSON)",
    "lower_nopunct": "all lowercase with no punctuation at all",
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
            n = sample_in_minutes(rng)
            slots["in_minutes"] = n
            notes.append(f"in_minutes {n} = alarm/wake-up {in_min_gloss(n)} (relative time, e.g. 'wake me up in ...')")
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
        s = sample_seconds(rng)
        slots["seconds"] = s
        notes.append(f"seconds {s} = total duration {dur_gloss(s)}")
    if rng.random() < (0.6 if missing else 0.35):
        slots["label"] = rng.choice(TIMER_LABELS)
        notes.append(f"label '{slots['label']}' = what the timer is for; use the exact word(s) '{slots['label']}'")
    obj = {"intent": "set_timer", "slots": slots}
    if missing:
        obj["missing"] = ["seconds"]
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
        n = sample_in_minutes(rng)
        slots["in_minutes"] = n
        notes.append(f"in_minutes {n} = {in_min_gloss(n)} (relative time)")
        has_num = True
    if "in_minutes" not in slots and (rng.random() < 0.4 or (missing and not slots)):
        d = rng.choices(["today", "tomorrow"] + WEEKDAYS, [15, 40] + [6] * 7)[0]
        slots["day"] = d
        notes.append(f"day '{d}'" + (" (e.g. 'today', 'later today', 'this evening')" if d == "today" else ""))
    else:
        if "in_minutes" not in slots:
            notes.append("no day is mentioned")
    order = ["text", "time", "ampm", "in_minutes", "day"]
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
# LLM çağrıları
# ----------------------------------------------------------------------------
SCHEMA_SUMMARY = """A small voice assistant converts an English user command into JSON.
Intents and slots:
- set_alarm: time ("HH:MM", 24h) OR in_minutes (relative: "wake me up in 20 minutes"), repeat (once|daily|weekdays|weekends), label
- set_timer: seconds (total duration as integer), label
- cancel: target (alarm|timer|reminder|all), label
- light: action (on|off|dim|brighten|set), room, brightness (0-100, only with set), color
- thermostat: action (on|off: turn heating/AC on or off), celsius (absolute target) OR delta (relative change; "a bit warmer" = 1, "a bit cooler" = -1), room
- media: action (play|pause|resume|stop|next|previous|volume_up|volume_down|set_volume), query (what to play; a leading "the" is kept: "the beatles"), volume (0-100)
- reminder: text (what to remember), time ("HH:MM") OR in_minutes (relative), day (today|tomorrow|weekday)
- weather: location, day
- unknown: anything else (chit-chat, questions, unsupported devices like door locks/TV/oven, unsupported services like ordering food or calling someone)
Rules: only information the user actually said becomes a slot. If a required slot (set_alarm time, set_timer.seconds,
cancel.target, thermostat action/value, reminder.text) is not said, it is listed in "missing". 7 am = "07:00",
7 pm = "19:00", wake-up verbs mean morning ("wake me up at 6:30" = "06:30", no flag), tonight at 8 = "20:00", noon = "12:00", midnight = "00:00". If a clock time has NO am/pm and no context
word (morning/evening/tonight/wake me up...), it is written as heard (1-12) plus "ampm":false: "at 7" -> "time":"07:00","ampm":false;
"half past two" -> "time":"02:30","ampm":false. Relative times ("in 20 minutes") are NOT converted to clock times."""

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
- The intent must be clear from the words themselves (a reminder asks to be reminded / not to forget; an alarm
  mentions an alarm or waking up; a timer mentions a timer or countdown; etc.).
- Any extra context (reasons, feelings) must NOT mention rooms, foods, activities, songs, places, days or times
  that are not in the JSON, because those would become slots.
- Vary the wording a lot; do not start every sentence the same way. Avoid starting with "Hey assistant".
- Output only the user's words, in English. No quotes, no explanations."""

JUDGE_SYSTEM = SCHEMA_SUMMARY + """

You are a strict annotator. For each numbered item you get a user sentence and a candidate JSON. Answer true only if the
JSON is EXACTLY the correct annotation of the sentence: right intent, every slot value correct (times, numbers,
durations in seconds, actions), no slot missing that the sentence mentions, no slot present that the sentence does not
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
    specs = build_specs(args.n, seed=args.seed)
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
    f = sub.add_parser("finalize")
    f.add_argument("--raw", default=str(DATA / "raw.jsonl"))
    f.add_argument("--stats", default=str(ROOT / "results" / "data_stats.csv"))
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--unknown_frac", type=float, default=0.12)
    a = ap.parse_args()
    {"gen": cmd_gen, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    main()
