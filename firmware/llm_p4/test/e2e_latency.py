"""Uçtan uca gecikme ölçümü (PLAN hafta 12): konsola komut -> kart üretimi -> sunucuya POST -> sunucu uygular.

Kart demo modunda (WiFi bağlı) ve demo/server.py çalışıyor olmalı. send_cmd.py'deki gibi seri konsola
satır yazılır; kartın "CMD:" / "JSON:" / "STATS:" / "REPLY:" satırları PC saatiyle damgalanır, sunucunun
komutu aldığı zaman /api/history'deki "ts" alanından (aynı PC, aynı saat) okunur.

Kullanım: python firmware/llm_p4/test/e2e_latency.py [--port COM4] [--server http://127.0.0.1:8000] [--reps 1]
Çıktı: results/e2e_latency.csv (komut başına satır + MEDIAN/MIN/MAX özet satırları)
"""
import argparse
import csv
import json
import os
import re
import statistics
import time
import urllib.request

import serial

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
# Test setinden (data/commands/test_draft.jsonl) seçilen kimlikler: alarm, zamanlayıcı, ışık, termostat,
# müzik, hatırlatıcı, hava, iptal, unknown, eksik slot
IDS = ["t002", "t027", "t037", "t054", "t058", "t079", "t098", "t106", "t122", "t147", "t163", "t176", "t183", "t044"]

NOTE = ("Tek saat: send/satir varis zamanlari PC time.time(); sunucu alis zamani server.py history 'ts' (ayni PC). "
        "serial_to_start=CMD satiri varisi-Enter; prefill/decode kartin STATS'indan turetilir "
        "(prefill=ms-(n_tokens-1)/tok_s*1000, decode=(n_tokens-1)/tok_s*1000); first_token=serial_to_start+prefill; "
        "post_up=sunucu ts-STATS satiri varisi; post_down=REPLY satiri varisi-sunucu ts; total=sunucu ts-Enter "
        "(ts uygulamadan hemen once atilir, uygulama <1 ms). total/to_reply seri okumadan bagimsizdir. "
        "Bilesen ayrimi (serial_to_start/post_up/post_down) ~+-30 ms belirsiz: kartin JSON+STATS satirlari (~160 bayt) "
        "115200 baud'da ~14 ms tel suresi tutar ve kart WiFi POST'una UART aktarimi bitmeden baslar; eski okuma "
        "(read(4096), timeout 10 ms) satir zamanina ~10-16 ms ekler. prefill/decode, STATS'taki tok_s (%.2f yuvarlama, "
        "+-0.005 tok/s) uzerinden turetildigi icin ~+-25 ms belirsiz. prefill_ms prefix_len=14 onbellekli degerdir "
        "(ortak istem oneki KV onbellekte tutulur; prefill yalniz onek disi tokenlari kapsar).")


def http_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Console:
    def __init__(self, port):
        self.s = serial.Serial(port, 115200, timeout=0.001)
        self.buf = b""
        self.lines = []  # (t, satir)

    def pump(self):
        d = self.s.read(self.s.in_waiting or 1)
        if d:
            t = time.time()
            self.buf += d
            while b"\n" in self.buf:
                ln, self.buf = self.buf.split(b"\n", 1)
                self.lines.append((t, ln.decode("utf-8", "replace").rstrip("\r")))

    def wait_prompt(self, timeout=15):
        t0 = time.time()
        while time.time() - t0 < timeout:
            self.pump()
            if self.buf.endswith(b"> "):
                return True
        return False

    def send(self, text):
        self.lines.clear()
        t = time.time()
        self.s.write((text + "\r\n").encode())
        self.s.flush()
        return t

    def find(self, prefix):
        for t, ln in self.lines:
            if ln.startswith(prefix):
                return t, ln
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e2e_latency.csv"))
    a = ap.parse_args()

    gold = {}
    for ln in open(os.path.join(ROOT, "data", "commands", "test_draft.jsonl"), encoding="utf-8"):
        r = json.loads(ln)
        gold[r["id"]] = r
    con = Console(a.port)
    con.s.read(65536)
    con.buf = b""
    con.s.write(b"\r\n")  # bos satir: istemi yeniden yazdirir
    if not con.wait_prompt(20):
        raise SystemExit("ERROR: kart istemi ('> ') gorulmedi")
    http_json(a.server + "/api/state")  # sunucu ayakta mi

    cols = ["run", "id", "intent", "text", "n_tokens", "n_prompt", "serial_to_start_ms", "prefill_ms", "decode_ms",
            "gen_ms", "tok_s", "first_token_ms", "post_up_ms", "post_down_ms", "post_rtt_ms", "total_ms",
            "to_reply_ms", "json_gold_ok", "server_applied", "server_reply", "card_json", "note"]
    rows = []
    for rep in range(a.reps):
        for cid in IDS:
            g = gold[cid]
            last = http_json(a.server + "/api/history")["history"]
            last_id = max([h["id"] for h in last], default=0)
            if not con.wait_prompt(15):
                raise SystemExit("ERROR: istem donmedi")
            t_send = con.send(g["text"])
            t_reply = None
            t0 = time.time()
            while time.time() - t0 < 60:
                con.pump()
                t_reply, _ = con.find("REPLY:")
                if t_reply is None:
                    t_reply, _ = con.find("SUNUCU:")
                if t_reply:
                    break
            t_cmd, _ = con.find("CMD:")
            t_st, st = con.find("STATS:")
            _, js = con.find("JSON:")
            row = {"run": rep, "id": cid, "intent": g["intent"], "text": g["text"], "note": NOTE}
            if not (t_cmd and t_st and t_reply and js):
                row["server_applied"] = "no_card_output"
                rows.append(row)
                continue
            kv = dict(re.findall(r"(\w+)=([\d.]+)", st))
            n, ms, tok_s = int(kv["n_tokens"]), float(kv["ms"]), float(kv["tok_s"])
            dec = (n - 1) / tok_s * 1000 if tok_s > 0 else 0.0
            # sunucu kaydi (POST islendikten sonra gecmise yazilir)
            ent = None
            for _ in range(50):
                hist = http_json(a.server + "/api/history")["history"]
                ent = next((h for h in hist if h["id"] > last_id and h["source"] == "esp32p4" and h["text"] == g["text"]), None)
                if ent:
                    break
                time.sleep(0.05)
            card_json = js[len("JSON:"):].strip()
            row.update({
                "n_tokens": n, "n_prompt": int(kv["n_prompt"]),
                "serial_to_start_ms": round((t_cmd - t_send) * 1000, 1),
                "prefill_ms": round(ms - dec, 1), "decode_ms": round(dec, 1), "gen_ms": ms, "tok_s": tok_s,
                "first_token_ms": round((t_cmd - t_send) * 1000 + ms - dec, 1),
                "post_rtt_ms": round((t_reply - t_st) * 1000, 1),
                "to_reply_ms": round((t_reply - t_send) * 1000, 1),
                "json_gold_ok": int(card_json.split("<|im_end|>")[0].strip() == g["json"]),
                "card_json": card_json,
            })
            if ent:
                row.update({
                    "post_up_ms": round((ent["ts"] - t_st) * 1000, 1),
                    "post_down_ms": round((t_reply - ent["ts"]) * 1000, 1),
                    "total_ms": round((ent["ts"] - t_send) * 1000, 1),
                    "server_applied": int(ent["parsed"] is not None and not ent["error"]),
                    "server_reply": ent.get("reply", ""),
                })
            else:
                row["server_applied"] = "no_server_entry"
            rows.append(row)
            print(f"{cid} total={row.get('total_ms')} gen={ms} ok={row['json_gold_ok']} srv={row['server_applied']}", flush=True)

    num = ["n_tokens", "n_prompt", "serial_to_start_ms", "prefill_ms", "decode_ms", "gen_ms", "tok_s", "first_token_ms",
           "post_up_ms", "post_down_ms", "post_rtt_ms", "total_ms", "to_reply_ms"]
    summ = []
    for name, fn in (("MEDIAN", statistics.median), ("MIN", min), ("MAX", max)):
        r = {"run": "all", "id": name, "text": f"n={len(rows)}", "note": NOTE}
        for c in num:
            v = [x[c] for x in rows if isinstance(x.get(c), (int, float))]
            if v:
                r[c] = round(fn(v), 2)
        r["json_gold_ok"] = sum(1 for x in rows if x.get("json_gold_ok") == 1)
        r["server_applied"] = sum(1 for x in rows if x.get("server_applied") == 1)
        summ.append(r)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows + summ)
    print("yazildi:", a.out)


if __name__ == "__main__":
    main()
