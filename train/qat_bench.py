"""QAT hız ölçümü: aynı öğrenci/ayar ile distillation (transform none) vs ternary QAT.

    python train/qat_bench.py [--steps 30] [--gpu_mem_frac 0.25]

Her hat için iki kısa koşu (--no_eval, --bench_csv results/qat_throughput.csv), sonra
results/qat_speed.csv: adım başı yavaşlama oranı ve gerçek kuyruk ayarı için 100M token
süre TAHMİNİ = (results/distill_throughput.csv'deki ölçülmüş distillation hızı) × oran.
GPU paylaşımlıyken (başka eğitim çalışıyorsa) mutlak hızlar düşük çıkar; ORAN daha
anlamlıdır (iki koşu aynı koşullarda, art arda).
Küçük bellek için en küçük öğrenci (v8k, 20 katman) ve küçük batch kullanılır.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
TP = os.path.join(ROOT, "results", "qat_throughput.csv")
OUT = os.path.join(ROOT, "results", "qat_speed.csv")

CFG = {
    "A": ["--line", "A", "--student", "checkpoints/distill/A2_v8k_L20/best", "--teacher", "checkpoints/sft/smol360_v2",
          "--batch_size", "16", "--grad_accum", "1", "--train", "data/commands/v2/train.jsonl",
          "--val", "data/commands/v2/val.jsonl"],
    "B": ["--line", "B", "--student", "checkpoints/pruned/v8192_base135_L20", "--teacher", "HuggingFaceTB/SmolLM2-360M",
          "--batch_size", "1", "--grad_accum", "8", "--seq_len", "512"],
}


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--gpu_mem_frac", type=float, default=0.25)
    ap.add_argument("--lines", default="A,B")
    a = ap.parse_args()
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    res = {}
    for line in a.lines.split(","):
        for tr in ("none", "ternary"):
            out = os.path.join(ROOT, "checkpoints", "_qat_bench", f"{line}_{tr}")
            shutil.rmtree(out, ignore_errors=True)
            n0 = len(rows(TP))
            cmd = [PY, os.path.join(ROOT, "train/distill.py")] + CFG[line] + [
                "--out", out, "--max_steps", str(a.steps), "--no_eval", "--save_every", "100000",
                "--log_every", "10", "--bench_csv", TP, "--student_transform", tr,
                "--gpu_mem_frac", str(a.gpu_mem_frac)]
            print("$ " + " ".join(cmd[1:]), flush=True)
            t = time.time()
            p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
            if p.returncode != 0:
                print(p.stdout[-3000:], p.stderr[-3000:])
                raise SystemExit(f"{line}/{tr} rc={p.returncode}")
            r = rows(TP)[n0]
            res[(line, tr)] = r
            print(f"  {line}/{tr}: {r['tok_per_s']} tok/s, {r['s_per_step']} s/adım, gpu_peak {r['gpu_peak_gb']} GB "
                  f"({time.time() - t:.0f}s)", flush=True)
            shutil.rmtree(out, ignore_errors=True)
    # gerçek kuyruk ayarında ölçülmüş distillation hızı (results/distill_throughput.csv, GPU boşken)
    dt = rows(os.path.join(ROOT, "results", "distill_throughput.csv"))
    ref = {"A": [r for r in dt if r["line"] == "A"][-1:],
           "B": [r for r in dt if r["line"] == "B" and r["batch_size"] == "4" and r["grad_accum"] == "8"][-1:]}
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "line", "bench_student", "steps", "distill_tok_per_s",
                                          "qat_tok_per_s", "slowdown", "distill_gpu_peak_gb", "qat_gpu_peak_gb",
                                          "ref_distill_tok_per_s", "ref_config", "est_qat_hours_100M_tok",
                                          "note"])
        if new:
            w.writeheader()
        for line in a.lines.split(","):
            d, q = res[(line, "none")], res[(line, "ternary")]
            slow = float(d["tok_per_s"]) / float(q["tok_per_s"])
            rr = ref[line][0] if ref[line] else None
            est = 100e6 / (float(rr["tok_per_s"]) / slow) / 3600 if rr else float("nan")
            row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "line": line, "bench_student": d["student"],
                   "steps": a.steps, "distill_tok_per_s": d["tok_per_s"], "qat_tok_per_s": q["tok_per_s"],
                   "slowdown": f"{slow:.3f}", "distill_gpu_peak_gb": d["gpu_peak_gb"],
                   "qat_gpu_peak_gb": q["gpu_peak_gb"],
                   "ref_distill_tok_per_s": rr["tok_per_s"] if rr else "",
                   "ref_config": (f"{rr['student']} bs{rr['batch_size']}x{rr['grad_accum']} seq{rr['seq_len']}"
                                  if rr else ""),
                   "est_qat_hours_100M_tok": f"{est:.2f}",
                   "note": "GPU paylaşımlı (başka eğitim çalışıyor); oran art arda iki koşudan"}
            w.writerow(row)
            print(row, flush=True)


if __name__ == "__main__":
    main()
