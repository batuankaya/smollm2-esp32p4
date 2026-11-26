"""Akıllı ev demo sunucusu (yalnızca standart kütüphane).

ESP32-P4 kartı (ya da PC'deki aynı model) doğal dil komutunu JSON'a çevirir ve
POST /api/command ile buraya yollar. Sunucu JSON'u ayrıştırır, ev durumunu
(ışıklar, termostat, alarmlar, zamanlayıcılar, hatırlatıcılar, hoparlör, hava
durumu kartı) günceller ve tarayıcıdaki three.js sahnesine Server-Sent Events
ile yayınlar.

Uç noktalar
  POST /api/command   {"source","text","json","stats"} -> {"ok","reply"}
  POST /api/simulate  {"text"}  -> modeli PC'de (runt.exe) çalıştırır, sonra /api/command gibi
  GET  /api/events    SSE: {"command","state","reply"[,"alert"]}
  GET  /api/state     tüm ev durumu
  GET  /api/history   son komutlar
  POST /api/reset     evi başlangıç durumuna döndürür
  GET  /              demo/web/ altındaki sayfa

Çalıştırma:  python demo/server.py  [--port 8000]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import itertools
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(HERE, "web")
EXE = ".exe" if os.name == "nt" else ""

SYSTEM = "Convert the command to JSON."
IM_END = "<|im_end|>"

# ------------------------------------------------------------------ ev modeli
# İki katlı ev. Zemin kat: living room, kitchen, hallway (merdiven), downstairs bathroom (WC), garage.
# Üst kat: bedroom, kids room, office, bathroom. Yalın "bathroom" = üst kattaki ana banyo.
GROUND_ROOMS = ["living room", "kitchen", "hallway", "downstairs bathroom", "garage"]
UPPER_ROOMS = ["bedroom", "kids room", "office", "bathroom"]
ROOMS = GROUND_ROOMS + UPPER_ROOMS
FLOOR_OF = {**{r: "ground" for r in GROUND_ROOMS}, **{r: "upper" for r in UPPER_ROOMS}}
# Odası söylenmeyen ışık/termostat komutu TÜM odalara uygulanır (README'de belgelendi).
ROOM_SYNONYMS = {
    "living room": ["living room", "livingroom", "living", "lounge", "family room", "sitting room",
                    "den", "front room", "main room", "tv room", "salon"],
    "kitchen": ["kitchen", "kitchenette", "dining room", "dining area", "pantry", "kitchen area"],
    "hallway": ["hallway", "hall", "corridor", "entrance", "entryway", "entry", "foyer", "stairs",
                "staircase", "stairway", "landing", "porch", "front door"],
    "downstairs bathroom": ["downstairs bathroom", "downstairs bath", "downstairs toilet", "downstairs wc",
                            "ground floor bathroom", "guest bathroom", "guest toilet", "toilet", "wc",
                            "restroom", "powder room", "half bath", "cloakroom", "loo", "lavatory"],
    "garage": ["garage", "carport", "workshop", "car park"],
    "bedroom": ["bedroom", "bed room", "master bedroom", "main bedroom", "guest room", "guest bedroom",
                "my room", "sleeping room", "parents room", "parents' room", "master"],
    "kids room": ["kids room", "kid's room", "kids' room", "kids bedroom", "children's room",
                  "childrens room", "child's room", "nursery", "playroom", "play room", "baby room",
                  "baby's room", "kids"],
    "office": ["office", "study", "workspace", "work room", "home office", "studio", "library"],
    "bathroom": ["bathroom", "bath room", "bath", "upstairs bathroom", "upstairs bath", "main bathroom",
                 "shower", "washroom", "shower room", "upstairs toilet", "en suite", "ensuite"],
}
_SYN = {s: r for r, ss in ROOM_SYNONYMS.items() for s in ss}
# Kat grupları: "turn off the lights upstairs" -> üst kattaki bütün odalar.
# "first floor" İngiliz/Türk kullanımıyla üst kat (zemin kat = ground floor).
FLOOR_GROUPS = {
    "upper": ["upstairs", "upper floor", "first floor", "second floor", "top floor", "upper level",
              "upstairs rooms", "upper"],
    "ground": ["downstairs", "ground floor", "main floor", "lower floor", "ground level", "downstairs rooms",
               "ground"],
}
_GROUP = {s: g for g, ss in FLOOR_GROUPS.items() for s in ss}
_EVERYWHERE = {"all", "all rooms", "every room", "everywhere", "whole house", "house", "entire house",
               "all the rooms", "home", "the house"}
# "bathroom downstairs" gibi kat niteleyicisi + oda: banyo/tuvalet doğru kata yönlendirilir.
_FLOOR_VARIANT = {("bathroom", "ground"): "downstairs bathroom", ("downstairs bathroom", "upper"): "bathroom"}

COLORS = {
    "white": "#ffffff", "warm white": "#ffd9a0", "warm": "#ffd9a0", "cool white": "#dbe8ff",
    "cold white": "#dbe8ff", "daylight": "#f4f8ff", "soft white": "#ffe7c2", "yellow": "#ffe14d",
    "orange": "#ff9a3c", "red": "#ff4040", "pink": "#ff7ac8", "purple": "#a66bff",
    "violet": "#9f5bff", "magenta": "#ff40ff", "blue": "#4d7dff", "light blue": "#7cc4ff",
    "cyan": "#40e0ff", "turquoise": "#40e0d0", "teal": "#30c0b0", "green": "#4dff7a",
    "lime": "#b6ff40", "gold": "#ffc940", "amber": "#ffb000", "lavender": "#c3a6ff",
    "romantic": "#ff5a8a", "cozy": "#ffb870", "relax": "#ffc890", "night": "#5560ff",
}
DEFAULT_COLOR = "warm white"
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
INTENTS = {"set_alarm", "set_timer", "cancel", "light", "thermostat", "media", "reminder",
           "weather", "unknown"}

QUESTIONS = {
    ("set_alarm", "time"): "What time should I set the alarm for?",
    ("set_timer", "duration"): "How long should the timer be?",
    ("reminder", "text"): "What should I remind you about?",
    ("reminder", "time"): "When should I remind you?",
    ("thermostat", "celsius"): "What temperature would you like?",
    ("cancel", "target"): "What should I cancel: an alarm, a timer or a reminder?",
    ("light", "action"): "What should I do with the lights?",
    ("media", "action"): "What should I do with the music?",
}


def initial_state() -> dict:
    return {
        "rooms": {r: {"light": {"on": r in ("living room", "hallway"), "brightness": 70,
                                "color": DEFAULT_COLOR, "hex": COLORS[DEFAULT_COLOR]},
                      "temp": 21.0} for r in ROOMS},
        "thermostat": {"on": True, "target": 21.0},
        "alarms": [], "timers": [], "reminders": [],
        "media": {"status": "stopped", "query": "", "track": 1, "volume": 40},
        "weather": None,
        "question": None,       # missing slotu olan son komutun geri sorusu
        "ringing": [],          # çalan alarm/zamanlayıcı/hatırlatıcı uyarıları
        "server_time": 0.0,
    }


def _clean_room(r) -> str:
    s = str(r).strip().lower()
    s = re.sub(r"^(the|my|our|in the|in)\s+", "", s)
    s = re.sub(r"\s+(lights?|lamps?|rooms?)$", "", s) if s not in _SYN else s
    return s


def _floor_hint(s: str):
    for syn, g in sorted(_GROUP.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(syn) + r"\b", s):
            return g
    return None


def norm_room(r):
    """Tek oda adı, None (oda yok) ya da evde olmayan oda için "?ad". Kat grupları için room_targets."""
    if r is None:
        return None
    s = _clean_room(r)
    if s in _SYN:
        return _SYN[s]
    for syn, room in sorted(_SYN.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"\b" + re.escape(syn) + r"\b", s):
            return _FLOOR_VARIANT.get((room, _floor_hint(s)), room)
    return "?" + s  # evde olmayan oda


def room_targets(r):
    """Modelin `room` değeri -> (hedef oda listesi, açıklama). Oda yoksa tüm odalar.
    Evde olmayan oda için ([], "?ad")."""
    if r is None or str(r).strip() == "":
        return list(ROOMS), "all rooms"
    s = _clean_room(r)
    if s in _EVERYWHERE:
        return list(ROOMS), "all rooms"
    room = norm_room(r)
    if not room.startswith("?"):
        return [room], f"the {room}"
    g = _GROUP.get(s) or _floor_hint(s)
    if g:
        return (list(UPPER_ROOMS), "upstairs") if g == "upper" else (list(GROUND_ROOMS), "downstairs")
    return [], room


def color_hex(name: str):
    n = name.strip().lower()
    if n in COLORS:
        return COLORS[n]
    for k in sorted(COLORS, key=len, reverse=True):
        if k in n:
            return COLORS[k]
    return None


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def as_int(v, default=0):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return default


def parse_hhmm(t):
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(t or ""))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h, mi


def resolve_time(slots: dict, now: dt.datetime, day: str | None = None):
    """time [+ampm:false] | in_hours/in_minutes [+day] -> datetime ya da None."""
    if "in_hours" in slots or "in_minutes" in slots:
        return now + dt.timedelta(hours=as_int(slots.get("in_hours")),
                                  minutes=as_int(slots.get("in_minutes")))
    hm = parse_hhmm(slots.get("time"))
    if hm is None:
        return None
    h, mi = hm
    base = now.date()
    if day:
        d = day.lower()
        if d == "tomorrow":
            base = base + dt.timedelta(days=1)
        elif d in WEEKDAYS:
            ahead = (WEEKDAYS.index(d) - now.weekday()) % 7
            base = base + dt.timedelta(days=ahead)
    cands = [h]
    if slots.get("ampm") is False and 1 <= h <= 12:
        cands = [h % 12, h % 12 + 12]          # sabah ya da akşam
    best = None
    for hh in cands:
        t = dt.datetime.combine(base, dt.time(hh, mi))
        if t <= now:
            if day and day.lower() not in ("today",):
                t = t + dt.timedelta(days=7 if day.lower() in WEEKDAYS else 1)
            else:
                t = t + dt.timedelta(days=1)
        if best is None or t < best:
            best = t
    return best


def fmt_dur(sec: int) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    parts = [f"{h} hour{'s' * (h != 1)}" if h else "", f"{m} minute{'s' * (m != 1)}" if m else "",
             f"{s} second{'s' * (s != 1)}" if s else ""]
    parts = [p for p in parts if p]
    return " and ".join(parts) if parts else "0 seconds"


def fmt_when(t: dt.datetime, now: dt.datetime) -> str:
    hm = t.strftime("%H:%M")
    if t.date() == now.date():
        return f"{hm} today"
    if t.date() == now.date() + dt.timedelta(days=1):
        return f"{hm} tomorrow"
    return f"{hm} on {t.strftime('%A')}"


class House:
    def __init__(self):
        self.lock = threading.RLock()
        self.state = initial_state()
        self.history: list[dict] = []
        self.ids = itertools.count(1)
        self.subs: list[queue.Queue] = []

    # ---------------------------------------------------------- yayın
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def snapshot(self) -> dict:
        with self.lock:
            s = copy.deepcopy(self.state)
        s["server_time"] = time.time()
        return s

    def broadcast(self, event: dict):
        event["state"] = self.snapshot()
        data = json.dumps(event, ensure_ascii=False)
        with self.lock:
            subs = list(self.subs)
        for q in subs:
            try:
                q.put_nowait(data)
            except queue.Full:
                pass

    def reset(self):
        with self.lock:
            self.state = initial_state()
            self.history.clear()
        self.broadcast({"command": None, "reply": "House reset.", "reset": True})

    # ---------------------------------------------------------- komut
    def handle(self, body: dict) -> dict:
        now = dt.datetime.now()
        raw = body.get("json")
        if not isinstance(raw, str):
            raw = json.dumps(raw, ensure_ascii=False) if raw is not None else ""
        cmd = {
            "id": next(self.ids), "ts": time.time(),
            "source": str(body.get("source") or "unknown")[:20],
            "text": str(body.get("text") or "")[:500],
            "json": raw[:2000],
            "stats": body.get("stats") if isinstance(body.get("stats"), dict) else {},
            "parsed": None, "error": None, "affected": {"rooms": [], "devices": []},
        }
        clean = raw.split(IM_END)[0].strip()
        try:
            parsed = json.loads(clean)
            if not isinstance(parsed, dict) or parsed.get("intent") not in INTENTS:
                raise ValueError(f"unknown intent {parsed.get('intent') if isinstance(parsed, dict) else parsed!r}")
            if not isinstance(parsed.get("slots", {}), dict):
                raise ValueError("slots is not an object")
            cmd["parsed"] = parsed
        except (ValueError, json.JSONDecodeError) as e:
            cmd["error"] = f"invalid JSON: {e}"
        with self.lock:
            if cmd["parsed"] is None:
                reply = "Sorry, I didn't understand that."
            else:
                try:
                    reply = self.apply(cmd["parsed"], cmd["affected"], now)
                except Exception as e:  # noqa: BLE001 — demo asla çökmemeli
                    cmd["error"] = f"server error: {e}"
                    reply = "Sorry, something went wrong."
            cmd["reply"] = reply
            self.history.append(cmd)
            del self.history[:-100]
        self.broadcast({"command": cmd, "reply": reply})
        return cmd

    def apply(self, p: dict, aff: dict, now: dt.datetime) -> str:
        st = self.state
        intent = p["intent"]
        slots = p.get("slots") or {}
        missing = p.get("missing") or []
        st["question"] = None
        if intent == "unknown":
            aff["devices"].append("unknown")
            return "Sorry, I can't do that yet."
        if missing:
            q = QUESTIONS.get((intent, missing[0])) or f"Could you tell me the {missing[0]}?"
            st["question"] = {"text": q, "intent": intent, "missing": missing, "ts": time.time()}
            aff["devices"].append("question")
            return q
        fn = getattr(self, "do_" + intent)
        return fn(slots, aff, now)

    # ---- ışık
    def do_light(self, s, aff, now):
        action = str(s.get("action") or "on").lower()
        targets, where = room_targets(s.get("room"))
        if not targets:
            return f"There is no {where[1:]} in this house."
        cname = str(s["color"]).lower() if s.get("color") else None
        chex = color_hex(cname) if cname else None
        if cname and chex is None:
            return f"Sorry, I don't know the color {cname}."
        for r in targets:
            L = self.state["rooms"][r]["light"]
            if action == "off":
                L["on"] = False
            elif action == "on":
                L["on"] = True
                if L["brightness"] < 5:
                    L["brightness"] = 70
            elif action == "dim":
                base = L["brightness"] if L["on"] else 50
                L["brightness"] = clamp(base - 25, 5, 100)
                L["on"] = True
            elif action == "brighten":
                base = L["brightness"] if L["on"] else 0
                L["brightness"] = clamp(base + 25, 5, 100)
                L["on"] = True
            elif action == "set":
                if "brightness" in s:
                    b = clamp(as_int(s["brightness"]), 0, 100)
                    L["brightness"] = max(b, 5) if b else L["brightness"]
                    L["on"] = b > 0
                else:
                    L["on"] = True
            if cname:
                L["color"], L["hex"] = cname, chex
                if action != "off":
                    L["on"] = True
        aff["rooms"] += targets
        aff["devices"].append("light")
        L = self.state["rooms"][targets[0]]["light"]
        where = where if where in ("upstairs", "downstairs") else "in " + where
        if action == "off":
            return f"Lights off {where}."
        extra = f", {cname}" if cname else ""
        return f"Lights {where} at {L['brightness']}%{extra}."

    # ---- termostat
    def do_thermostat(self, s, aff, now):
        th = self.state["thermostat"]
        targets, where_s = room_targets(s.get("room"))
        if not targets:
            return f"There is no {where_s[1:]} in this house."
        whole = len(targets) == len(ROOMS)
        action = str(s.get("action") or "").lower()
        if action == "off":
            th["on"] = False
        elif action == "on" or "celsius" in s or "delta" in s:
            th["on"] = True
        for r in targets:
            R = self.state["rooms"][r]
            if "celsius" in s:
                R["temp"] = clamp(round(float(s["celsius"]) * 2) / 2, 10, 32)
            elif "delta" in s:
                R["temp"] = clamp(R["temp"] + float(s["delta"]), 10, 32)
        if whole or "living room" in targets:
            th["target"] = self.state["rooms"]["living room"]["temp"]
        aff["rooms"] += targets
        aff["devices"].append("thermostat")
        where = "" if whole else (f" {where_s}" if where_s in ("upstairs", "downstairs") else f" in {where_s}")
        if not th["on"]:
            return "Heating turned off."
        t = self.state["rooms"][targets[0]]["temp"]
        return f"Thermostat set to {t:g} degrees{where}."

    # ---- alarm
    def do_set_alarm(self, s, aff, now):
        when = resolve_time(s, now)
        if when is None:
            self.state["question"] = {"text": QUESTIONS[("set_alarm", "time")], "intent": "set_alarm",
                                      "missing": ["time"], "ts": time.time()}
            return QUESTIONS[("set_alarm", "time")]
        a = {"id": next(self.ids), "time": when.strftime("%H:%M"), "fire_at": when.timestamp(),
             "repeat": str(s.get("repeat") or "once").lower(), "label": str(s.get("label") or ""),
             "relative": "in_hours" in s or "in_minutes" in s}
        self.state["alarms"].append(a)
        self.state["alarms"].sort(key=lambda x: x["fire_at"])
        aff["rooms"].append("bedroom")
        aff["devices"].append("alarm")
        rep = "" if a["repeat"] == "once" else f", {a['repeat']}"
        return f"Alarm set for {fmt_when(when, now)}{rep}."

    # ---- zamanlayıcı
    def do_set_timer(self, s, aff, now):
        total = as_int(s.get("hours")) * 3600 + as_int(s.get("minutes")) * 60 + as_int(s.get("seconds"))
        if total <= 0:
            self.state["question"] = {"text": QUESTIONS[("set_timer", "duration")], "intent": "set_timer",
                                      "missing": ["duration"], "ts": time.time()}
            return QUESTIONS[("set_timer", "duration")]
        t = {"id": next(self.ids), "label": str(s.get("label") or ""), "total": total,
             "end_at": time.time() + total}
        self.state["timers"].append(t)
        aff["rooms"].append("kitchen")
        aff["devices"].append("timer")
        lab = f"{t['label']} timer" if t["label"] else "Timer"
        return f"{lab} set for {fmt_dur(total)}."

    # ---- hatırlatıcı
    def do_reminder(self, s, aff, now):
        day = str(s["day"]).lower() if s.get("day") else None
        when = resolve_time(s, now, day)
        r = {"id": next(self.ids), "text": str(s.get("text") or ""), "day": day or "",
             "time": when.strftime("%H:%M") if when else "",
             "fire_at": when.timestamp() if when else None,
             "when": fmt_when(when, now) if when else (day or "")}
        self.state["reminders"].append(r)
        self.state["reminders"].sort(key=lambda x: x["fire_at"] or 9e18)
        aff["rooms"].append("office")
        aff["devices"].append("reminder")
        tail = f" at {fmt_when(when, now)}" if when else (f" {day}" if day else "")
        return f"I'll remind you to {r['text']}{tail}."

    # ---- iptal
    def do_cancel(self, s, aff, now):
        target = str(s.get("target") or "all").lower()
        label = str(s.get("label") or "").lower()
        kinds = {"alarm": ["alarms"], "timer": ["timers"], "reminder": ["reminders"],
                 "all": ["alarms", "timers", "reminders"]}.get(target, ["alarms", "timers", "reminders"])
        n = 0
        for k in kinds:
            keep = []
            for it in self.state[k]:
                hay = (it.get("label", "") + " " + it.get("text", "")).lower()
                if label and label not in hay:
                    keep.append(it)
                else:
                    n += 1
            self.state[k] = keep
        self.state["ringing"] = [x for x in self.state["ringing"]
                                 if not (target == "all" or x["kind"] == target)]
        aff["devices"] += [k[:-1] for k in kinds]
        what = "items" if target == "all" else target + "s"
        if n == 0:
            return f"There was nothing to cancel."
        if n == 1 and target != "all":
            return f"Cancelled the {(label + ' ') if label else ''}{target}."
        return f"Cancelled {n} {what}."

    # ---- medya
    def do_media(self, s, aff, now):
        m = self.state["media"]
        a = str(s.get("action") or "play").lower()
        if a == "play":
            if s.get("query"):
                m["query"] = str(s["query"])
                m["track"] = 1
            elif not m["query"]:
                m["query"] = "your playlist"
            m["status"] = "playing"
        elif a == "resume":
            if not m["query"]:
                m["query"] = "your playlist"
            m["status"] = "playing"
        elif a == "pause":
            m["status"] = "paused"
        elif a == "stop":
            m["status"] = "stopped"
        elif a == "next":
            m["track"] += 1
            m["status"] = "playing"
            m["query"] = m["query"] or "your playlist"
        elif a == "previous":
            m["track"] = max(1, m["track"] - 1)
            m["status"] = "playing"
            m["query"] = m["query"] or "your playlist"
        elif a == "volume_up":
            m["volume"] = clamp(m["volume"] + 10, 0, 100)
        elif a == "volume_down":
            m["volume"] = clamp(m["volume"] - 10, 0, 100)
        elif a == "set_volume":
            m["volume"] = clamp(as_int(s.get("volume"), m["volume"]), 0, 100)
        aff["rooms"].append("living room")
        aff["devices"].append("media")
        return {
            "play": f"Playing {m['query']}.", "resume": f"Resuming {m['query']}.", "pause": "Paused.",
            "stop": "Music stopped.", "next": "Next track.", "previous": "Previous track.",
        }.get(a, f"Volume {m['volume']}%.")

    # ---- hava durumu (çevrimdışı yer tutucu)
    def do_weather(self, s, aff, now):
        loc = str(s.get("location") or "").strip()
        day = str(s.get("day") or "today").lower()
        self.state["weather"] = {"location": loc or "here", "day": day, "ts": time.time(),
                                 "note": "Offline demo: no forecast data, this is a placeholder."}
        aff["devices"].append("weather")
        return f"Weather for {loc.title() if loc else 'here'} {day}: I'm offline, so this is just a placeholder."

    # ---------------------------------------------------------- zaman olayları
    def tick(self):
        now_ts = time.time()
        alerts = []
        with self.lock:
            st = self.state
            for t in list(st["timers"]):
                if t["end_at"] <= now_ts:
                    st["timers"].remove(t)
                    lab = f"{t['label']} timer" if t["label"] else "Timer"
                    alerts.append({"kind": "timer", "text": f"{lab} is done!", "ts": now_ts})
            for a in list(st["alarms"]):
                if a["fire_at"] <= now_ts:
                    st["alarms"].remove(a)
                    alerts.append({"kind": "alarm", "text": f"Alarm {a['time']}"
                                   + (f" ({a['label']})" if a["label"] else "") + "!", "ts": now_ts})
                    rep = a["repeat"]
                    if rep != "once":
                        nxt = dt.datetime.fromtimestamp(a["fire_at"])
                        while True:
                            nxt += dt.timedelta(days=1)
                            wd = nxt.weekday()
                            if rep == "daily" or (rep == "weekdays" and wd < 5) or (rep == "weekends" and wd >= 5):
                                break
                        a = dict(a, fire_at=nxt.timestamp())
                        st["alarms"].append(a)
                        st["alarms"].sort(key=lambda x: x["fire_at"])
            for r in list(st["reminders"]):
                if r["fire_at"] is not None and r["fire_at"] <= now_ts:
                    st["reminders"].remove(r)
                    alerts.append({"kind": "reminder", "text": f"Reminder: {r['text']}", "ts": now_ts})
            if alerts:
                st["ringing"] = (st["ringing"] + alerts)[-5:]
            # 60 sn sonra uyarıyı kendiliğinden sustur
            old = len(st["ringing"])
            st["ringing"] = [x for x in st["ringing"] if now_ts - x["ts"] < 60]
            changed = bool(alerts) or old != len(st["ringing"])
        for al in alerts:
            self.broadcast({"command": None, "reply": al["text"], "alert": al})
        if changed and not alerts:
            self.broadcast({"command": None, "reply": ""})


# ------------------------------------------------------------------ PC modeli
class PCModel:
    """Aynı ternary modeli export/c_ref/runt.exe ile PC'de çalıştırır (greedy + JSON grameri)."""

    def __init__(self, args):
        self.exe = args.runt
        self.model = args.model
        self.tok_bin = args.tokenizer_bin
        self.grammar = args.grammar
        self.hf_tok_path = args.hf_tokenizer
        self.threads = args.threads
        self.lock = threading.Lock()
        self.tok = None
        self.error = None
        missing = [p for p in (self.exe, self.model, self.tok_bin, self.grammar, self.hf_tok_path)
                   if not os.path.isfile(p)]
        if missing:
            self.error = "missing files: " + ", ".join(missing)
            if not os.path.isfile(self.exe):
                self.error += ("  | build runt.exe:  export PATH=/c/Users/user/tools/w64devkit/bin:$PATH "
                               "&& make -C export/c_ref runt.exe")
            return
        try:
            from tokenizers import Tokenizer  # transformers ile birlikte kurulu
            self.tok = Tokenizer.from_file(self.hf_tok_path)
            self.eos = self.tok.token_to_id(IM_END)
        except Exception as e:  # noqa: BLE001
            self.error = f"tokenizer could not be loaded ({e}); /api/simulate disabled"

    def encode(self, text: str) -> list[int]:
        prompt = (f"<|im_start|>system\n{SYSTEM}{IM_END}\n"
                  f"<|im_start|>user\n{text}{IM_END}\n"
                  f"<|im_start|>assistant\n")
        return self.tok.encode(prompt, add_special_tokens=False).ids

    def run(self, text: str) -> dict:
        if self.error:
            raise RuntimeError(self.error)
        ids = self.encode(text)
        cmd = [self.exe, self.model, "-z", self.tok_bin, "-i", ",".join(map(str, ids)), "-n", "96",
               "-s", "-e", str(self.eos), "-g", self.grammar]
        env = dict(os.environ, OMP_NUM_THREADS=str(self.threads))
        with self.lock:
            t0 = time.perf_counter()
            r = subprocess.run(cmd, capture_output=True, timeout=120, env=env)
            ms = (time.perf_counter() - t0) * 1000
        if r.returncode != 0:
            raise RuntimeError(r.stderr.decode(errors="replace")[-500:])
        out = r.stdout
        a, b = out.find(b"TEXT_BEGIN\n"), out.rfind(b"\nTEXT_END")
        gen_text = out[a + 11:b].decode("utf-8", errors="replace") if a >= 0 and b > a else ""
        gen_text = gen_text.split(IM_END)[0].strip()
        n_gen = 0
        for line in out.split(b"\n"):
            if line.startswith(b"GEN_IDS:"):
                n_gen = len(line.split()[1:])
        err = r.stderr.decode(errors="replace")
        m = re.search(r"([\d.]+) tok/s", err)
        pf = re.search(r"prefill ([\d.]+) s", err)
        return {"json": gen_text,
                "stats": {"n_tokens": n_gen, "ms": round(ms, 1), "tok_s": float(m.group(1)) if m else None,
                          "cores": self.threads, "prompt_tokens": len(ids),
                          "prefill_ms": round(float(pf.group(1)) * 1000, 1) if pf else None,
                          "engine": "runt.exe (PC)"}}


# ------------------------------------------------------------------ HTTP
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml",
        ".png": "image/png", ".ico": "image/x-icon"}


def make_handler(house: House, model: PCModel, verbose: bool):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "SmartHouseDemo/1.0"

        def log_message(self, fmt, *a):
            if verbose:
                sys.stderr.write("%s %s\n" % (self.address_string(), fmt % a))

        def send_json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def read_body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 64 * 1024:
                raise ValueError("body too large")
            raw = self.rfile.read(n) if n else b""
            if not raw:
                return {}
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            if not isinstance(obj, dict):
                raise ValueError("body must be a JSON object")
            return obj

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                body = self.read_body()
            except (ValueError, json.JSONDecodeError) as e:
                return self.send_json({"ok": False, "reply": "Bad request.", "error": str(e)}, 400)
            if path == "/api/command":
                cmd = house.handle(body)
                print(f"[{cmd['source']}] {cmd['text']!r} -> {cmd['json']} | {cmd['reply']}", flush=True)
                return self.send_json({"ok": True, "reply": cmd["reply"], "id": cmd["id"],
                                       "error": cmd["error"]})
            if path == "/api/simulate":
                text = str(body.get("text") or "").strip()
                if not text:
                    return self.send_json({"ok": False, "reply": "Empty text."}, 400)
                try:
                    res = model.run(text[:300])
                except Exception as e:  # noqa: BLE001
                    return self.send_json({"ok": False, "reply": "PC model failed.", "error": str(e)}, 500)
                cmd = house.handle({"source": "pc", "text": text, "json": res["json"], "stats": res["stats"]})
                print(f"[pc] {text!r} -> {cmd['json']} ({res['stats']['tok_s']} tok/s) | {cmd['reply']}",
                      flush=True)
                return self.send_json({"ok": True, "reply": cmd["reply"], "id": cmd["id"], "json": cmd["json"],
                                       "parsed": cmd["parsed"], "stats": cmd["stats"], "error": cmd["error"]})
            if path == "/api/reset":
                house.reset()
                return self.send_json({"ok": True, "reply": "House reset."})
            if path == "/api/dismiss":
                with house.lock:
                    house.state["ringing"] = []
                    house.state["question"] = None
                house.broadcast({"command": None, "reply": ""})
                return self.send_json({"ok": True})
            self.send_json({"ok": False, "reply": "Not found."}, 404)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/state":
                return self.send_json(house.snapshot())
            if path == "/api/history":
                with house.lock:
                    h = copy.deepcopy(house.history[-50:])
                return self.send_json({"history": h, "model_ready": model.error is None,
                                       "model_error": model.error})
            if path == "/api/events":
                return self.sse()
            if path == "/":
                path = "/index.html"
            full = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
            if not full.startswith(WEB + os.sep) or not os.path.isfile(full):
                return self.send_json({"ok": False, "reply": "Not found."}, 404)
            with open(full, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", MIME.get(os.path.splitext(full)[1], "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def sse(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True
            q = house.subscribe()
            try:
                first = json.dumps({"command": None, "reply": "", "state": house.snapshot(), "hello": True})
                self.wfile.write(f"data: {first}\n\n".encode("utf-8"))
                self.wfile.flush()
                while True:
                    try:
                        data = q.get(timeout=15)
                        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            finally:
                house.unsubscribe(q)

    return H


def lan_ips() -> list[str]:
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca yönlendirme seçimi
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except OSError:
        pass
    return ips or ["127.0.0.1"]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(description="Smart house demo server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--runt", default=os.path.join(ROOT, "export", "c_ref", "runt" + EXE))
    ap.add_argument("--model", default=os.path.join(ROOT, "checkpoints", "export", "QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints", "export", "vocab8192_v4",
                                                            "tokenizer.bin"))
    ap.add_argument("--hf_tokenizer", default=os.path.join(ROOT, "checkpoints", "qat_v4", "QA4_v8k_L24_e16", "best",
                                                           "tokenizer.json"),
                    help="prompt'u token id'lerine çeviren HF tokenizer.json (modelin kendi klasörü)")
    ap.add_argument("--grammar", default=os.path.join(ROOT, "checkpoints", "constrained", "grammar_v2.bin"))
    ap.add_argument("--threads", type=int, default=4, help="runt.exe OpenMP iş parçacığı")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    house = House()
    model = PCModel(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(house, model, args.verbose))
    srv.daemon_threads = True

    def ticker():
        while True:
            time.sleep(0.5)
            try:
                house.tick()
            except Exception as e:  # noqa: BLE001
                print("tick error:", e, file=sys.stderr)

    threading.Thread(target=ticker, daemon=True).start()

    print("=" * 64)
    print(f" Smart house demo  ->  http://localhost:{args.port}/")
    for ip in lan_ips():
        print(f"   LAN: http://{ip}:{args.port}/   (ESP32-P4 menuconfig: server {ip}, port {args.port})")
    print(f"   ESP endpoint: POST http://<ip>:{args.port}/api/command")
    if model.error:
        print(f"   PC model (/api/simulate) DISABLED: {model.error}")
    else:
        print(f"   PC model: {os.path.basename(args.model)} via {os.path.basename(args.runt)}")
    print("=" * 64, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
