"""Test setinin eğitim/val/eski test setiyle benzerliğini ölçer (sızıntı denetimi).

Her test örneği için, her referans kümede (train, val, eski test) en yüksek benzerlik:
  - tam eşleşme (küçük harf, noktalama/boşluk atılmış)
  - karakter 5-gram Jaccard
  - kelime (token) Jaccard
Çıktı: results/testset_v3_leakage.csv (örnek başına satır + özet satırı), en benzer 15 çift ekrana.
Kullanım: python eval/check_leakage.py --test data/commands/test_v3.jsonl
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = {"train": "data/commands/v2/train.jsonl", "val": "data/commands/v2/val.jsonl",
        "old_test": "data/commands/test_draft.jsonl"}


def norm(s):
    return re.sub(r"[\W_]+", "", s.lower())


def words(s):
    return frozenset(re.findall(r"\w+", s.lower()))


def grams(s, n=5):
    s = norm(s)
    return frozenset(s[i:i + n] for i in range(max(1, len(s) - n + 1)))


def jac(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Ref:
    def __init__(self, rows):
        self.rows = rows
        self.norm = [norm(r["text"]) for r in rows]
        self.exact = defaultdict(list)
        for i, n in enumerate(self.norm):
            self.exact[n].append(i)
        self.g = [grams(r["text"]) for r in rows]
        self.w = [words(r["text"]) for r in rows]
        self.inv = defaultdict(list)           # 5-gram -> satır listesi (aday süzme)
        for i, gs in enumerate(self.g):
            for x in gs:
                self.inv[x].append(i)

    def best(self, text):
        n, g, w = norm(text), grams(text), words(text)
        cnt = defaultdict(int)
        for x in g:
            for i in self.inv.get(x, ()):
                cnt[i] += 1
        best_g = (0.0, -1)
        for i in cnt:
            j = jac(g, self.g[i])
            if j > best_g[0]:
                best_g = (j, i)
        best_w = (0.0, -1)
        for i in cnt:                          # kelime benzerliği de aynı adaylar içinde
            j = jac(w, self.w[i])
            if j > best_w[0]:
                best_w = (j, i)
        ex = self.exact.get(n, [])
        return {"exact": bool(ex), "g5": best_g, "tok": best_w, "idx": ex[0] if ex else best_g[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/testset_v3_leakage.csv"))
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    test = load(args.test)
    refs = {k: Ref(load(ROOT / v)) for k, v in REFS.items()}
    test_rel = str(Path(args.test).as_posix())

    fields = ["id", "text", "difficulty"]
    for k in refs:
        fields += [f"{k}_exact", f"{k}_g5", f"{k}_tok", f"{k}_nearest"]
    fields += ["max_g5", "max_tok", "any_exact"]
    out_rows, pairs = [], []
    for r in test:
        row = {"id": r["id"], "text": r["text"], "difficulty": r.get("difficulty", "")}
        mg = mt = 0.0
        anyex = False
        for k, ref in refs.items():
            b = ref.best(r["text"])
            row[f"{k}_exact"] = int(b["exact"])
            row[f"{k}_g5"] = f"{b['g5'][0]:.3f}"
            row[f"{k}_tok"] = f"{b['tok'][0]:.3f}"
            near = ref.rows[b["idx"]]["text"] if b["idx"] >= 0 else ""
            row[f"{k}_nearest"] = near
            mg, mt, anyex = max(mg, b["g5"][0]), max(mt, b["tok"][0]), anyex or b["exact"]
            pairs.append((1.0 if b["exact"] else b["g5"][0], b["tok"][0], r["id"], k, r["text"], near))
        row["max_g5"], row["max_tok"], row["any_exact"] = f"{mg:.3f}", f"{mt:.3f}", int(anyex)
        out_rows.append(row)

    def cnt(f):
        return sum(1 for r in out_rows if f(r))
    summ = {"id": "SUMMARY", "text": f"n={len(out_rows)} test={test_rel}",
            "difficulty": f"exact_dups={cnt(lambda r: r['any_exact'])};"
                          f"g5>0.8={cnt(lambda r: float(r['max_g5']) > 0.8)};"
                          f"g5>0.6={cnt(lambda r: float(r['max_g5']) > 0.6)};"
                          f"tok>0.8={cnt(lambda r: float(r['max_tok']) > 0.8)};"
                          f"tok>0.6={cnt(lambda r: float(r['max_tok']) > 0.6)}"}
    for k in refs:
        summ[f"{k}_exact"] = cnt(lambda r: r[f"{k}_exact"])
        summ[f"{k}_g5"] = cnt(lambda r: float(r[f"{k}_g5"]) > 0.8)
        summ[f"{k}_tok"] = cnt(lambda r: float(r[f"{k}_tok"]) > 0.8)
    summ["max_g5"] = cnt(lambda r: float(r["max_g5"]) > 0.6)
    summ["any_exact"] = cnt(lambda r: r["any_exact"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows + [summ])

    print(f"{len(out_rows)} örnek | {summ['difficulty']}")
    print("(özet satırında <küme>_g5/_tok sütunları = >0.8 olan örnek sayısı, max_g5 = >0.6 sayısı)")
    print(f"en benzer {args.top} çift (5-gram Jaccard; tam eşleşme = 1.0):")
    for sim, tk, i, k, a, b in sorted(pairs, key=lambda p: (-p[0], -p[1]))[:args.top]:
        print(f"  {sim:.2f} tok={tk:.2f} {i} ~ {k}\n      T: {a}\n      R: {b}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
