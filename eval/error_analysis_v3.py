"""test_v3 (ve benzeri) tahmin dosyalari icin ayrintili hata analizi.

Kullanim:
    python eval/error_analysis_v3.py --test data/commands/test_v3.jsonl \
        --train data/commands/v2/train.jsonl --preds results/preds/X.jsonl ... \
        --out results/error_analysis_v3.csv --items_out results/error_analysis_v3_items.csv

(eval/error_analysis.py v1 analizi icin oldugu gibi duruyor; bu dosya yeni.)
Cok etiketli: hatali ornek birden fazla kategoriye girer. items csv'de ayrica
`category` = oncelik sirasina gore ilk (birincil) kategori.
Kategoriler: invalid_json, intent_unknown_as_cmd, intent_cmd_as_unknown,
 intent_cmd_confusion (+ confusion:A>B satirlari), missing_handling, missing_slot,
 extra_slot, val_<slot>_new_vocab / val_<slot>_known (room/location/query/label/text/color),
 val_action / val_day / val_repeat / val_target, time_ampm / time_24h / time_british /
 time_military / time_other, duration_value, num_other (brightness/volume/celsius/delta),
 tag_number_words, tag_typo (ek etiketler: metinde sayi sozcugu / notta yazim hatasi),
 item_new_vocab (gold'daki acik-sozluk degerlerinden biri egitimde hic yok) /
 item_known_values (hepsi egitimde var -> yeni soyleyis).
Not: "egitimde goruldu" = gold string degeri train.jsonl JSON'larinda herhangi bir slotta geciyor.
"""
import argparse, csv, json, os, re, collections

OPEN = ["room", "location", "query", "label", "text", "color"]
ENUM = ["action", "day", "repeat", "target"]
DUR = ["hours", "minutes", "seconds", "in_hours", "in_minutes"]
NUM = ["brightness", "volume", "celsius", "delta"]
NUMWORDS = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|half|quarter|couple|point|zero|oh)\b", re.I)
PRIO = ["invalid_json", "intent_unknown_as_cmd", "intent_cmd_as_unknown", "intent_cmd_confusion",
        "missing_handling", "missing_slot", "extra_slot", "time_ampm", "time_military", "time_british",
        "time_24h", "time_other", "duration_value", "num_other", "val_action", "val_day", "val_repeat",
        "val_target"] + [f"val_{s}_{k}" for s in OPEN for k in ("new_vocab", "known")]


def parse(s):
    try:
        o = json.loads(s)
        if isinstance(o, dict) and isinstance(o.get("slots", {}), dict) and "intent" in o:
            o.setdefault("slots", {})
            return o
    except Exception:
        pass
    return None


def train_strings(path):
    seen = set()
    for l in open(path, encoding="utf8"):
        o = parse(json.loads(l)["json"])
        if o:
            for v in o["slots"].values():
                if isinstance(v, str):
                    seen.add(v)
    return seen


def time_kind(text, gs, ps):
    t = text.lower()
    if gs.get("ampm") != ps.get("ampm") and ("ampm" in gs or "ampm" in ps):
        return "time_ampm"
    if re.search(r"hundred|\bhours\b|\bzulu\b|\b\d{4}\b", t) and not re.search(r"\d:\d", t):
        return "time_military"
    if re.search(r"half (past )?\w+|quarter (to|past)|\b(past|to) (one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b|\d+ (past|to)\b", t):
        return "time_british"
    if re.search(r"\b(am|pm|a\.m\.|p\.m\.|morning|afternoon|evening|night|tonight|tonite)\b", t):
        return "time_ampm"
    g = gs.get("time")
    if re.search(r"\b(1[3-9]|2[0-3])\b", t) or (isinstance(g, str) and g[:2].isdigit() and int(g[:2]) >= 13):
        return "time_24h"
    return "time_other"


def analyse(item, pred, seen):
    """-> (kategoriler listesi, ayrintilar); hata yoksa ([], '')"""
    g = parse(item["json"])
    p = parse(pred)
    text = item["text"]
    cats, det = [], []
    if p is None:
        cats.append("invalid_json")
    else:
        gi, pi = g["intent"], p["intent"]
        if gi != pi:
            if gi == "unknown":
                cats.append("intent_unknown_as_cmd")
            elif pi == "unknown":
                cats.append("intent_cmd_as_unknown")
            else:
                cats.append("intent_cmd_confusion")
            cats.append(f"confusion:{gi}>{pi}")
        else:
            gm, pm = sorted(g.get("missing", [])), sorted(p.get("missing", []))
            if gm != pm:
                cats.append("missing_handling")
                det.append(f"missing {gm}->{pm}")
            gs, ps = g["slots"], p["slots"]
            for k in gs:
                if k not in ps:
                    cats.append("missing_slot"); det.append(f"-{k}")
            for k in ps:
                if k not in gs:
                    cats.append("extra_slot"); det.append(f"+{k}")
            numwrong = False
            for k in [k for k in gs if k in ps and gs[k] != ps[k]]:
                if k in OPEN:
                    cats.append(f"val_{k}_" + ("known" if gs[k] in seen else "new_vocab"))
                elif k in ENUM:
                    cats.append(f"val_{k}")
                elif k in ("time", "ampm"):
                    cats.append(time_kind(text, gs, ps))
                elif k in DUR:
                    cats.append("duration_value"); numwrong = True
                elif k in NUM:
                    cats.append("num_other"); numwrong = True
                det.append(f"{k}: {gs[k]!r}->{ps[k]!r}")
            if numwrong and NUMWORDS.search(text):
                cats.append("tag_number_words")
    if cats and "yaz" in item.get("note", "") and "hata" in item.get("note", ""):
        cats.append("tag_typo")
    if cats:
        sl = g["slots"]
        newv = any(isinstance(sl.get(s), str) and sl[s] not in seen for s in OPEN)
        cats.append("item_new_vocab" if newv else "item_known_values")
    return cats, "; ".join(det)


def model_name(path):
    return os.path.basename(path).split("__v3")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/commands/test_v3.jsonl")
    ap.add_argument("--train", default="data/commands/v2/train.jsonl")
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--out", default="results/error_analysis_v3.csv")
    ap.add_argument("--items_out", default="results/error_analysis_v3_items.csv")
    a = ap.parse_args()
    seen = train_strings(a.train)
    test = [json.loads(l) for l in open(a.test, encoding="utf8")]
    newv_all = {}
    for t in test:
        sl = parse(t["json"])["slots"]
        newv_all[t["id"]] = any(isinstance(sl.get(s), str) and sl[s] not in seen for s in OPEN)
    counts, rows = {}, []
    for pf in a.preds:
        m = model_name(pf)
        c = collections.Counter()
        preds = {}
        for l in open(pf, encoding="utf8"):
            d = json.loads(l); preds[d["id"]] = d["pred"]
        for t in test:
            nv = "new_vocab" if newv_all[t["id"]] else "known"
            c["n_total"] += 1
            c[f"n_diff_{t['difficulty']}"] += 1
            c[f"n_intent_{t['intent']}"] += 1
            c[f"n_items_{nv}"] += 1
            pr = preds.get(t["id"], "")
            cats, det = analyse(t, pr, seen)
            if not cats:
                c["em"] += 1; c[f"em_diff_{t['difficulty']}"] += 1
                c[f"em_intent_{t['intent']}"] += 1; c[f"em_items_{nv}"] += 1
                continue
            c["_total_errors"] += 1
            for x in set(cats):
                c[x] += 1
            prim = next((x for x in PRIO if x in cats), cats[0])
            rows.append({"model": m, "id": t["id"], "difficulty": t["difficulty"], "intent": t["intent"],
                         "text": t["text"], "gold": t["json"], "pred": pr, "category": prim,
                         "all_categories": ";".join(sorted(set(cats))), "detail": det})
        counts[m] = c
    keys = sorted({k for c in counts.values() for k in c})
    with open(a.out, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f); w.writerow(["category"] + list(counts))
        for k in keys:
            w.writerow([k] + [counts[m].get(k, 0) for m in counts])
    with open(a.items_out, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("yazildi", a.out, a.items_out)


if __name__ == "__main__":
    main()
