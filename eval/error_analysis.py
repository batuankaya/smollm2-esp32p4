"""SFT tahmin dosyalarındaki hataları (exact match olmayan örnekleri) kategorilere ayırır.

Kullanım:
    python eval/error_analysis.py results/preds/sft__smol135.jsonl results/preds/sft__smol360.jsonl \
        --out results/error_analysis_v1.csv

Çok etiketli: bir hatalı örnek birden fazla kategoriye girebilir (ör. hem süre hem eksik slot).
"_total_errors" satırı model başına hatalı örnek sayısıdır.

Kategoriler:
  intent_unknown_as_cmd   gold unknown, model bir komut intent'i üretti
  intent_cmd_as_unknown   gold komut, model unknown dedi
  intent_cmd_confusion    iki komut intent'i karıştı (ör. reminder <-> set_alarm)
  schema_invalid          tahmin şemaya uymuyor (şema dışı enum "kill"/"way_up", izinsiz slot "day" ...)
                          -- preds dosyasındaki schema_valid alanı kullanılır (o anki şema)
  duration_arith          aynı intent, süre değeri yanlış (seconds / in_minutes / hours / minutes)
  clock_time              aynı intent, saat (time) ya da ampm bayrağı yanlış
  direction_reversed      aynı intent, yön ters: light on/brighten <-> off/dim, thermostat delta işareti
                          ya da on<->off, media volume_up/resume/play <-> volume_down/pause/stop
  action_other            aynı intent, action farklı ama yön tersliği değil (set<->on, set_volume<->pause)
  missing_handling        missing listesi farklı (eksik bilgi yanlış işaretlendi / uyduruldu)
  slot_value_case         string slot yalnızca büyük/küçük harf farkı ("Sarah")
  slot_value_span         string slot farklı (kısaltılmış/uzatılmış: "rock music" -> "rock")
  numeric_other           brightness/volume/celsius/delta büyüklüğü farklı (aynı işaret)
  extra_slot              gold'da olmayan slot üretildi
  dropped_slot            gold'daki slot üretilmedi
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

STR_SLOTS = {"label", "room", "text", "query", "location", "color"}
DUR_SLOTS = {"seconds", "in_minutes", "hours", "minutes", "in_hours"}
POLARITY = {
    "light": {"on": 1, "brighten": 1, "off": -1, "dim": -1},
    "thermostat": {"on": 1, "off": -1},
    "media": {"volume_up": 1, "resume": 1, "play": 1, "volume_down": -1, "pause": -1, "stop": -1},
}
CATS = ["intent_unknown_as_cmd", "intent_cmd_as_unknown", "intent_cmd_confusion", "schema_invalid",
        "duration_arith", "clock_time", "direction_reversed", "action_other", "missing_handling",
        "slot_value_case", "slot_value_span", "numeric_other", "extra_slot", "dropped_slot"]


def sign(x):
    return (x > 0) - (x < 0)


def categorize(r):
    cats = set()
    g = json.loads(r["gold"])
    try:
        p = json.loads(r["pred"])
        if not isinstance(p, dict):
            raise ValueError
    except Exception:  # noqa: BLE001
        return {"schema_invalid"}
    gi, pi = g["intent"], p.get("intent")
    if gi != pi:
        if gi == "unknown":
            cats.add("intent_unknown_as_cmd")
        elif pi == "unknown":
            cats.add("intent_cmd_as_unknown")
        else:
            cats.add("intent_cmd_confusion")
        return cats
    if not r.get("schema_valid", True):
        cats.add("schema_invalid")
    gs, ps = g.get("slots", {}), p.get("slots", {}) or {}
    if not isinstance(ps, dict):
        return cats | {"schema_invalid"}
    # süre
    gd = {k: gs[k] for k in DUR_SLOTS if k in gs}
    pd = {k: ps[k] for k in DUR_SLOTS if k in ps}
    if (gd or pd) and gd != pd:
        cats.add("duration_arith")
    if gs.get("time") != ps.get("time") or gs.get("ampm") != ps.get("ampm"):
        if "time" in gs or "time" in ps:
            cats.add("clock_time")
    # yön / action
    ga, pa = gs.get("action"), ps.get("action")
    pol = POLARITY.get(gi, {})
    rev = False
    if gi == "thermostat":
        gsig = sign(gs["delta"]) if "delta" in gs else pol.get(ga, 0)
        psig = sign(ps["delta"]) if isinstance(ps.get("delta"), (int, float)) else pol.get(pa, 0)
        rev = gsig * psig < 0
    elif ga in pol and pa in pol:
        rev = pol[ga] * pol[pa] < 0
    if rev:
        cats.add("direction_reversed")
    elif ga is not None and pa is not None and ga != pa:
        cats.add("action_other")
    if g.get("missing") != p.get("missing"):
        cats.add("missing_handling")
    for k in STR_SLOTS:
        if k in gs and k in ps and gs[k] != ps[k]:
            if isinstance(ps[k], str) and ps[k].lower() == gs[k]:
                cats.add("slot_value_case")
            else:
                cats.add("slot_value_span")
    for k in ("brightness", "volume", "celsius", "delta"):
        if k in gs and k in ps and gs[k] != ps[k] and "direction_reversed" not in cats:
            cats.add("numeric_other")
    if set(ps) - set(gs):
        cats.add("extra_slot")
    if set(gs) - set(ps):
        cats.add("dropped_slot")
    return cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for fn in a.preds:
        model = Path(fn).stem
        recs = [json.loads(l) for l in open(fn, encoding="utf-8") if l.strip()]
        errs = [r for r in recs if not r["exact_match"]]
        by = defaultdict(list)
        for r in errs:
            for c in categorize(r):
                by[c].append(r["id"])
        rows.append((model, "_n_examples", len(recs), ""))
        rows.append((model, "_total_errors", len(errs), " ".join(r["id"] for r in errs)))
        for c in CATS:
            rows.append((model, c, len(by[c]), " ".join(by[c])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "category", "count", "ids"])
        w.writerows(rows)
    for r in rows:
        print(*r, sep=",")


if __name__ == "__main__":
    main()
