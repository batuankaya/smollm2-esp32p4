"""Bir test jsonl'ini model listesinde değerlendirir (normal + kısıtlı) ve özet tablo basar.

Kullanım:
  python eval/eval_testset_all.py --test data/commands/test_v3.jsonl --suffix v3 [--models A2_v8k,QA_] [--dry_run]
Etiketler: <ad>_normal__<suffix>  (eval_commands.py, bf16 GPU; QAT'lerde fp32)
           <ad>_constrained__<suffix> (eval_constrained.py, şema grameri, CPU fp32)
Sonuçlar results/task_eval.csv'ye eklenir; sonda tablo CSV'den okunur.
"""
import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
MODELS = (["sft/smol135_v2", "sft/smol360_v2"]
          + [f"distill/A2_{v}_L{l}/best" for v in ("v16k", "v8k") for l in (30, 24, 20)]
          + [f"qat/QA_{v}_L{l}/best" for v in ("v16k", "v8k") for l in (30, 24, 20)])


def short(m):
    p = m.split("/")
    return p[-2] if p[-1] == "best" else p[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/commands/test_draft.jsonl")
    ap.add_argument("--suffix", default="v3")
    ap.add_argument("--models", default="", help="virgülle ayrılmış alt dizgiler; yalnızca eşleşenler")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--schema", default="train/schema.py")
    ap.add_argument("--skip_constrained", action="store_true")
    ap.add_argument("--skip_normal", action="store_true")
    ap.add_argument("--out", default="results/task_eval.csv")
    args = ap.parse_args()

    filt = [s for s in args.models.split(",") if s]
    models = [m for m in MODELS if not filt or any(f in m for f in filt)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    tags = []
    for m in models:
        path = f"checkpoints/{m}"
        name = short(m)
        qat = m.startswith("qat/")
        dt = ["--dtype", "fp32"] if qat else []
        jobs = []
        if not args.skip_normal:
            tag = f"{name}_normal__{args.suffix}"
            jobs.append((tag, [PY, "eval/eval_commands.py", "--model", path, "--tag", tag,
                               "--test", args.test, "--out", args.out] + dt))
        if not args.skip_constrained:
            tag = f"{name}_constrained__{args.suffix}"
            jobs.append((tag, [PY, "eval/eval_constrained.py", "--model", path, "--tag", tag,
                               "--schema", args.schema, "--test", args.test, "--out", args.out]))
        for tag, cmd in jobs:
            tags.append((name, tag))
            print(("[dry] " if args.dry_run else "[run] ") + " ".join(cmd), flush=True)
            if not args.dry_run:
                if not (ROOT / path).exists():
                    print(f"  ATLANDI: {path} yok")
                    continue
                r = subprocess.run(cmd, cwd=ROOT, env=env)
                if r.returncode:
                    print(f"  HATA (kod {r.returncode}): {tag}")
    if args.dry_run:
        return

    rows = {}
    with open(ROOT / args.out, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[r["tag"]] = r      # aynı etiket tekrarlanırsa sonuncusu
    print(f"\n== Özet ({args.test}, suffix={args.suffix})")
    print(f"{'model':<24}{'n':>5}{'EM normal':>11}{'EM kısıtlı':>12}{'schema_valid(n)':>17}{'schema_valid(k)':>17}")
    for name in dict.fromkeys(n for n, _ in tags):
        a, b = rows.get(f"{name}_normal__{args.suffix}"), rows.get(f"{name}_constrained__{args.suffix}")
        g = lambda r, k: r[k] if r else "-"
        print(f"{name:<24}{g(a or b, 'n'):>5}{g(a, 'exact_match'):>11}{g(b, 'exact_match'):>12}"
              f"{g(a, 'schema_valid'):>17}{g(b, 'schema_valid'):>17}")


if __name__ == "__main__":
    main()
