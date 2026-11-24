"""PC'de C referans hizi (bilgi amacli): runq (v2 Q8_0) vs runt (v3 ternary), AYNI model.

Tek cekirdek (OMP_NUM_THREADS=1), ayni prompt token'lari, greedy, EOS'ta durmadan --n token.
Her olcum --repeat kez; tok/s (uretim, prefill haric; common.h'nin bastigi deger) medyani.
-> results/ternary_c_speed.csv

  python eval/ternary_c_speed.py --pair checkpoints/export/ptq_A2_v8k_L20_row_q80.bin \
      checkpoints/export/ptq_A2_v8k_L20_row_t2.bin checkpoints/export/vocab8192/tokenizer.bin
"""
import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""
# "set an alarm for 7 am" sohbet sablonuyla, 8k vocab tokenizer'i ile (27 token). Tum id'ler < 8192,
# yani 16k vocab'li modelde de gecerli (orada anlami farkli olabilir; burada yalnizca hiz olculur).
PROMPT = "1,7055,198,8126,260,3446,288,7895,30,2,198,1,3879,198,1594,353,7601,327,216,39,739,2,198,1,517,7018,198"


def run(exe, model, tok, n, ids):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run([exe, model, "-z", tok, "-i", ids, "-n", str(n)], capture_output=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="replace"))
    err = r.stderr.decode(errors="replace")
    m = re.search(r"prefill ([\d.]+) s\), uretim (\d+) token, ([\d.]+) tok/s", err)
    return float(m.group(3)), float(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", nargs=3, action="append", required=True, metavar=("Q80_BIN", "T2_BIN", "TOKENIZER"))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--runt", default="runt", help="runt varyanti (export/c_ref altinda exe adi, or. runt_lut)")
    ap.add_argument("--variant", default="RUNT_MATMUL=1 (satiri int8'e ac + nokta carpim)")
    ap.add_argument("--skip_q80", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ternary_c_speed.csv"))
    args = ap.parse_args()
    c_dir = os.path.join(ROOT, "export/c_ref")
    rows, stamp = [], datetime.now().isoformat(timespec="seconds")
    for q80, t2, tok in args.pair:
        ids = PROMPT
        jobs = ([] if args.skip_q80 else [("v2_q80", "runq", q80, "Q8_0 GS=64")]) + [("v3_ternary", args.runt, t2, args.variant)]
        for fmt, exe, model, variant in jobs:
            res = [run(os.path.join(c_dir, exe + EXE), model, tok, args.n, ids) for _ in range(args.repeat)]
            tps = [r[0] for r in res]
            row = dict(timestamp=stamp, format=fmt, program=exe, variant=variant, model_bin=os.path.basename(model),
                       file_MiB=round(os.path.getsize(model) / 2 ** 20, 2), threads=1,
                       n_prompt=len(ids.split(",")), n_gen=res[0][2], repeat=args.repeat,
                       tok_s_median=f"{statistics.median(tps):.2f}", tok_s_all=" ".join(f"{t:.2f}" for t in tps),
                       prefill_s_median=f"{statistics.median(r[1] for r in res):.3f}",
                       cpu=platform.processor())
            rows.append(row)
            print(row)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"yazildi: {args.out}")


if __name__ == "__main__":
    main()
