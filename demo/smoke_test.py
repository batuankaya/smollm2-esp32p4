"""Demo sunucusu duman testi.

Sunucuyu ayrı bir portta başlatır (ya da --url ile çalışan sunucuyu kullanır),
test setinden çeşitli cümleleri /api/simulate ile PC modelinde çalıştırır, ESP32-P4
gibi elle bir /api/command (ve bozuk JSON'lu bir tane) yollar; her komuttan sonra
/api/state'i okuyup ev durumunun modelin JSON'una göre doğru değiştiğini, SSE
akışında olayın geldiğini ve web dosyalarının 200 döndüğünü kontrol eder.
Sonuçlar results/demo_smoke.csv'ye eklenir.

  python demo/smoke_test.py            # kendi sunucusunu 8765'te başlatır
  python demo/smoke_test.py --url http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import server as S  # noqa: E402  (norm_room, COLORS, ROOMS)

TEST = os.path.join(ROOT, "data", "commands", "test_draft.jsonl")
OUT = os.path.join(ROOT, "results", "demo_smoke.csv")
# Sıra önemli: iptal komutları, önce kurulan zamanlayıcı/alarmlara bakar.
IDS = ["t054", "t060", "t069", "t063", "t058", "t086", "t081", "t199", "t002", "t033", "t045", "t130",
       "t098", "t106", "t151", "t172", "t020", "t163", "t165"]
EXTRA_SIM = [  # test setinde olmayan birkaç demo cümlesi (beklenen JSON yok)
    "Pasta timer, 10 minutes",
    "Remind me to call mom in 20 minutes",
    "Tell me a joke",
]
ESP_CMDS = [
    {"source": "esp32p4", "text": "turn on the kitchen lights and make them green",
     "json": '{"intent":"light","slots":{"action":"on","room":"kitchen","color":"green"}}<|im_end|>',
     "stats": {"n_tokens": 24, "ms": 2150.0, "tok_s": 11.2, "cores": 2}},
    {"source": "esp32p4", "text": "garbled output test", "json": '{"intent":"light","slots":{"act',
     "stats": {"n_tokens": 9, "ms": 800.0, "tok_s": 11.0, "cores": 2}},
]


def http_json(base, method, path, body=None, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


class SSEListener(threading.Thread):
    def __init__(self, base):
        super().__init__(daemon=True)
        u = urlparse(base)
        self.host, self.port = u.hostname, u.port or 80
        self.ids: set[int] = set()
        self.n_events = 0
        self.hello = False
        self.ready = threading.Event()

    def run(self):
        try:
            self._run()
        except OSError:  # sunucu kapanınca bağlantı kopar
            pass

    def _run(self):
        c = http.client.HTTPConnection(self.host, self.port, timeout=600)
        c.request("GET", "/api/events")
        r = c.getresponse()
        self.ctype = r.getheader("Content-Type")
        self.ready.set()
        while True:
            line = r.fp.readline()
            if not line:
                break
            if line.startswith(b"data: "):
                d = json.loads(line[6:])
                self.n_events += 1
                if d.get("hello"):
                    self.hello = True
                if d.get("command"):
                    self.ids.add(d["command"]["id"])


# ------------------------------------------------------------ durum kontrolleri
def check(parsed, before, after, reply):
    """Ev durumunun modelin çıkardığı JSON'a göre değişip değişmediği. (ok, açıklama)"""
    if parsed is None:
        return ("didn't understand" in reply, "invalid JSON -> error reply")
    intent, s, missing = parsed["intent"], parsed.get("slots", {}), parsed.get("missing")
    if intent == "unknown":
        same = before["rooms"] == after["rooms"] and before["media"] == after["media"]
        return (same and "can't" in reply, "unknown -> no change + can't reply")
    if missing:
        q = after.get("question") or {}
        return (q.get("text") == reply and reply.endswith("?"), f"missing {missing} -> question '{reply}'")
    if intent == "light":
        room = S.norm_room(s.get("room"))
        if room and room.startswith("?"):
            return (before["rooms"] == after["rooms"] and "no " in reply, f"room {room[1:]} not in house")
        targets = [room] if room else S.ROOMS
        a = s.get("action")
        for r in targets:
            L0, L = before["rooms"][r]["light"], after["rooms"][r]["light"]
            if a == "off" and L["on"]:
                return (False, f"{r} still on")
            if a in ("on", "dim", "brighten") and not L["on"]:
                return (False, f"{r} not on")
            if a == "set" and "brightness" in s and s["brightness"] > 0 and L["brightness"] != s["brightness"]:
                return (False, f"{r} brightness {L['brightness']}")
            if a == "dim" and L0["on"] and not (L["brightness"] < L0["brightness"] or L["brightness"] == 5):
                return (False, f"{r} not dimmer")
            if s.get("color") and L["hex"] != S.color_hex(s["color"]):
                return (False, f"{r} color {L['hex']}")
        return (True, f"light {a} in {', '.join(targets) if room else 'all rooms'}")
    if intent == "thermostat":
        room = S.norm_room(s.get("room"))
        targets = [room] if room else S.ROOMS
        if s.get("action") == "off":
            return (not after["thermostat"]["on"], "heating off")
        for r in targets:
            t0, t1 = before["rooms"][r]["temp"], after["rooms"][r]["temp"]
            if "celsius" in s and abs(t1 - S.clamp(round(s["celsius"] * 2) / 2, 10, 32)) > 1e-6:
                return (False, f"{r} temp {t1}")
            if "delta" in s and abs(t1 - S.clamp(t0 + s["delta"], 10, 32)) > 1e-6:
                return (False, f"{r} temp {t0}->{t1}")
        return (after["thermostat"]["on"], f"thermostat {s} on {len(targets)} room(s)")
    if intent == "set_alarm":
        ok = len(after["alarms"]) == len(before["alarms"]) + 1
        new = [a for a in after["alarms"] if a not in before["alarms"]]
        if ok and s.get("time") and s.get("ampm") is not False:
            ok = new and new[0]["time"] == s["time"]
        return (bool(ok), f"alarms {len(before['alarms'])}->{len(after['alarms'])}"
                + (f" ({new[0]['time']}, fires {dt.datetime.fromtimestamp(new[0]['fire_at']):%a %H:%M})" if new else ""))
    if intent == "set_timer":
        total = s.get("hours", 0) * 3600 + s.get("minutes", 0) * 60 + s.get("seconds", 0)
        new = [t for t in after["timers"] if t not in before["timers"]]
        return (len(new) == 1 and new[0]["total"] == total, f"timer {total}s")
    if intent == "reminder":
        ok = len(after["reminders"]) == len(before["reminders"]) + 1
        return (ok, f"reminders {len(before['reminders'])}->{len(after['reminders'])}")
    if intent == "cancel":
        kinds = {"alarm": ["alarms"], "timer": ["timers"], "reminder": ["reminders"]}.get(
            s.get("target"), ["alarms", "timers", "reminders"])
        lab = (s.get("label") or "").lower()
        left = [i for k in kinds for i in after[k]
                if not lab or lab in (i.get("label", "") + " " + i.get("text", "")).lower()]
        n0 = sum(len(before[k]) for k in kinds)
        return (not left, f"cancel {s.get('target')}: {n0} -> {sum(len(after[k]) for k in kinds)}")
    if intent == "media":
        m, a = after["media"], s.get("action")
        exp = {"play": m["status"] == "playing" and (not s.get("query") or m["query"] == s["query"]),
               "pause": m["status"] == "paused", "stop": m["status"] == "stopped",
               "resume": m["status"] == "playing", "next": m["track"] == before["media"]["track"] + 1,
               "previous": m["track"] == max(1, before["media"]["track"] - 1),
               "set_volume": m["volume"] == s.get("volume"),
               "volume_up": m["volume"] >= before["media"]["volume"],
               "volume_down": m["volume"] <= before["media"]["volume"]}.get(a, False)
        return (exp, f"media {a}: {m['status']} '{m['query']}' vol {m['volume']}")
    if intent == "weather":
        w = after.get("weather") or {}
        return (w.get("location") == (s.get("location") or "here") and "placeholder" in reply,
                f"weather card {w.get('location')} {w.get('day')}")
    return (False, "unhandled intent")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="", help="çalışan sunucu; boşsa 8765'te yenisi başlatılır")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    proc = None
    base = args.url.rstrip("/")
    if not base:
        base = f"http://127.0.0.1:{args.port}"
        proc = subprocess.Popen([sys.executable, os.path.join(HERE, "server.py"), "--host", "127.0.0.1",
                                 "--port", str(args.port)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(50):
            try:
                http_json(base, "GET", "/api/state", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
    rows, n_ok = [], 0
    try:
        # web dosyaları
        files = ["/", "/style.css", "/app.js", "/vendor/three.module.min.js", "/vendor/OrbitControls.js",
                 "/vendor/CSS2DRenderer.js"]
        static_ok = True
        for f in files:
            with urllib.request.urlopen(base + f, timeout=10) as r:
                print(f"GET {f:32s} {r.status} {r.headers.get('Content-Type')} {len(r.read())} B")
                static_ok &= r.status == 200
        http_json(base, "POST", "/api/reset", {})
        sse = SSEListener(base)
        sse.start()
        sse.ready.wait(5)
        time.sleep(0.3)

        tests = {json.loads(l)["id"]: json.loads(l) for l in open(TEST, encoding="utf-8")}
        jobs = [("pc", tests[i]["text"], tests[i]["json"], None) for i in IDS]
        jobs += [("pc", t, "", None) for t in EXTRA_SIM]
        jobs += [("esp32p4", c["text"], "", c) for c in ESP_CMDS]
        for src, text, expected, esp in jobs:
            _, before = http_json(base, "GET", "/api/state")
            if esp is None:
                code, res = http_json(base, "POST", "/api/simulate", {"text": text})
            else:
                code, res = http_json(base, "POST", "/api/command", esp)
                res.setdefault("json", esp["json"])
                res.setdefault("stats", esp["stats"])
            _, after = http_json(base, "GET", "/api/state")
            if code != 200 or not res.get("ok"):
                print(f"FAIL {text!r}: {code} {res}")
                rows.append(dict(source=src, text=text, state_ok=False, detail=str(res)[:200]))
                continue
            model_json = res.get("json") or ""
            try:
                parsed = json.loads(model_json.split(S.IM_END)[0])
            except ValueError:
                parsed = None
            ok, detail = check(parsed, before, after, res["reply"])
            n_ok += ok
            st = res.get("stats") or {}
            exact = "" if not expected else (model_json.split(S.IM_END)[0] == expected)
            rows.append(dict(source=src, id=res.get("id"), text=text, expected_json=expected,
                             model_json=model_json.split(S.IM_END)[0], exact_match=exact,
                             intent=parsed["intent"] if parsed else "invalid", n_tokens=st.get("n_tokens"),
                             tok_s=st.get("tok_s"), ms=st.get("ms"), cores=st.get("cores"),
                             reply=res["reply"], state_ok=ok, detail=detail))
            mark = "OK " if ok else "BAD"
            print(f"{mark} [{src:7s}] {text[:48]:48s} -> {model_json.split(S.IM_END)[0][:70]:70s} "
                  f"{st.get('tok_s')} tok/s | {res['reply']}")
        time.sleep(1.0)
        for r in rows:
            r["sse_received"] = r.get("id") in sse.ids
        n_sse = sum(r["sse_received"] for r in rows)
        print(f"\nstate ok: {n_ok}/{len(rows)}   SSE: {n_sse}/{len(rows)} command events "
              f"(content-type {sse.ctype}, hello={sse.hello}, total events {sse.n_events})   static files ok: {static_ok}")
        n_exact = [r["exact_match"] for r in rows if r.get("exact_match") != "" and "exact_match" in r]
        print(f"exact JSON match vs test set: {sum(n_exact)}/{len(n_exact)}")
        tok = [r["tok_s"] for r in rows if r.get("source") == "pc" and r.get("tok_s")]
        if tok:
            print(f"PC tok/s: mean {sum(tok) / len(tok):.1f}, min {min(tok):.1f}, max {max(tok):.1f}")
    finally:
        if proc:
            proc.terminate()
            proc.wait(10)

    ts = dt.datetime.now().isoformat(timespec="seconds")
    fields = ["timestamp", "source", "text", "expected_json", "model_json", "exact_match", "intent",
              "n_tokens", "tok_s", "ms", "cores", "reply", "state_ok", "sse_received", "static_ok", "detail"]
    new = not os.path.exists(args.out)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(dict(r, timestamp=ts, static_ok=static_ok))
    print(f"-> {args.out} ({len(rows)} rows)")
    sys.exit(0 if n_ok == len(rows) and static_ok and all(r.get("sse_received") for r in rows) else 1)


if __name__ == "__main__":
    main()
