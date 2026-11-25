#!/usr/bin/env python3
"""Seri log (ya da herhangi bir log) icindeki 'LLM_TOKENS:' satirini beklenen token
listesiyle karsilastirir. Cikis kodu: 0 = birebir ayni, 1 = fark var, 2 = satir bulunamadi.

Kullanim:
  python compare_tokens.py <log_dosyasi> [expected_260k.txt]
  idf.py monitor | tee serial.log   ->  python compare_tokens.py serial.log

Log'da birden fazla LLM_TOKENS satiri varsa (CONFIG_LLM_RUNS > 1) hepsi kontrol edilir.
Beklenen dosyada da birden fazla LLM_TOKENS satiri varsa (ternary prompt seti:
test/expected_ternary.txt, her prompt icin plain + grammar) satirlar SIRAYLA eslestirilir:
gelen i. dizi beklenen i. dizi ile karsilastirilir; eksik gelen durumlar FARK sayilir.
LLM_STATS satirlari varsa tok/s degerleri de yazdirilir (sadece bilgi; olcum CSV'ye
yazilmak istenirse --csv kullanin).
"""
import argparse
import csv
import os
import re
import sys
from datetime import datetime, timezone

TOK_RE = re.compile(r"LLM_TOKENS:((?:\s+-?\d+)*)")
STATS_RE = re.compile(r"LLM_STATS:(.*)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def read_token_lines(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = ANSI_RE.sub("", f.read())
    runs = [[int(x) for x in m.group(1).split()] for m in TOK_RE.finditer(text)]
    stats = []
    for m in STATS_RE.finditer(text):
        kv = dict(p.split("=", 1) for p in m.group(1).split() if "=" in p)
        stats.append(kv)
    return runs, stats


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("expected", nargs="?", default=os.path.join(here, "expected_260k.txt"))
    ap.add_argument("--csv", help="tok/s ve sonucu bu CSV'ye ekle (orn. ../../../results/esp_260k.csv)")
    args = ap.parse_args()

    exp_runs, _ = read_token_lines(args.expected)
    if not exp_runs:
        print(f"HATA: {args.expected} icinde LLM_TOKENS satiri yok")
        return 2
    expected = exp_runs[0]
    multi = len(exp_runs) > 1
    got_runs, stats = read_token_lines(args.log)
    if not got_runs:
        print(f"HATA: {args.log} icinde LLM_TOKENS satiri yok (cihaz uretimi bitirdi mi?)")
        return 2

    all_ok = True
    if multi and len(got_runs) != len(exp_runs):
        all_ok = False
        print(f"UYARI: beklenen {len(exp_runs)} durum, gelen {len(got_runs)} (kart bitirmedi mi / prompt siniri?)")
    for r, got in enumerate(got_runs):
        if multi:
            if r >= len(exp_runs):
                print(f"run {r}: beklenen dosyada karsiligi yok")
                all_ok = False
                continue
            expected = exp_runs[r]
        n = min(len(got), len(expected))
        first_diff = next((i for i in range(n) if got[i] != expected[i]), None)
        if first_diff is None and len(got) == len(expected):
            print(f"run {r}: AYNI ({len(got)} token)")
            continue
        all_ok = False
        if first_diff is None:
            first_diff = n
        print(f"run {r}: FARKLI - ilk fark pozisyon {first_diff}; "
              f"beklenen {len(expected)} token, gelen {len(got)} token")
        lo = max(0, first_diff - 3)
        print(f"  beklenen[{lo}:{first_diff + 5}] = {expected[lo:first_diff + 5]}")
        print(f"  gelen   [{lo}:{first_diff + 5}] = {got[lo:first_diff + 5]}")
    for r, s in enumerate(stats):
        print(f"run {r}: tok/s={s.get('tok_per_s', '?')} n_tokens={s.get('n_tokens', '?')}")
    if multi:
        n_same = sum(1 for r, g in enumerate(got_runs) if r < len(exp_runs) and g == exp_runs[r])
        print(f"TOPLAM: {n_same}/{len(exp_runs)} durum birebir ayni")

    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp_utc", "log", "run", "match", "n_tokens", "tok_per_s", "forward_ms"])
            for r, got in enumerate(got_runs):
                s = stats[r] if r < len(stats) else {}
                exp_r = exp_runs[r] if multi and r < len(exp_runs) else expected
                w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), os.path.basename(args.log),
                            r, got == exp_r, len(got), s.get("tok_per_s", ""), s.get("forward_ms", "")])
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
