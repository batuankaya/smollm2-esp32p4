#!/usr/bin/env python3
"""Firmware'in llm.c'sini (PC'de, host_ternary.c) test/expected_ternary.txt ile karsilastirir.

check_ternary_pc.py her kosuda runt.exe'yi yeniden calistirip bayt bayt karsilastirir (yavas);
bu script ise YALNIZCA kayitli beklenen ciktiyi (kartin karsilastirdigi dosya) referans alir:
40 durum (20 prompt x plain/grammar) x cekirdek/cekirdek-sayisi/onek-onbellegi varyantlari.
Her varyantta [prompt + uretilen token'lar] beklenenle ayni olmali.

Varyantlar: lut4 / tmac / pie (PC'de skaler referans), 1 ve 2 cekirdek, kismi kopya (hybrid),
okuyucu yolu (read), calisma zamani gecisi (-K), PIE sinamasi basarisiz -> LUT4 (-F),
sabit onek KV onbellegi (-P: tum prompt'larin ortak basi; -W: arada baska prompt isinmasi).
Sonuc: results/esp_expected_pc_check.csv (her satir bir varyant x durum).

Kullanim: python firmware/llm_p4/test/check_expected_pc.py [--variants a,b,..] [--limit N]
"""
import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(FW))
EXE = ".exe" if os.name == "nt" else ""
W64 = "C:/Users/user/tools/w64devkit/bin"


def build(cc, kernel, cores, threads, out):
    src = [os.path.join(HERE, "host_ternary.c"), os.path.join(FW, "main/llm.c"), os.path.join(FW, "main/constrained.c")]
    cmd = [cc, "-O2", "-ffp-contract=off", "-std=gnu11", "-Wall", "-Wextra", f"-DLLM_TERNARY_KERNEL={kernel}",
           f"-DLLM_CORES={cores}", f"-DLLM_HOST_THREADS={threads}"] + (["-pthread"] if cores > 1 and threads else []) \
        + ["-o", out] + src + ["-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or r.stderr.strip():
        print(r.stderr)
        raise SystemExit("derleme basarisiz ya da uyari var: " + " ".join(cmd))


def parse_expected(path):
    cases, cur = [], None
    for line in open(path, encoding="utf-8"):
        if line.startswith("LLM_CASE:"):
            _, idx, mode = line.split()
            cur = [int(idx), mode]
        elif line.startswith("LLM_TOKENS:") and cur:
            cases.append((cur[0], cur[1], [int(x) for x in line.split()[1:]]))
            cur = None
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QA4_v8k_L24_e16_t2.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_v4/tokenizer.bin"))
    ap.add_argument("--grammar_bin", default=os.path.join(ROOT, "checkpoints/constrained/grammar_v2.bin"))
    ap.add_argument("--prompts", default=os.path.join(FW, "models/prompts_v8k.txt"))
    ap.add_argument("--expected", default=os.path.join(HERE, "expected_ternary.txt"))
    ap.add_argument("--work_dir", default=os.path.join(HERE, "out"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_expected_pc_check.csv"))
    ap.add_argument("--seq_cap", type=int, default=128)
    ap.add_argument("--eos", type=int, default=2)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--variants", default="", help="virgulle ayrilmis varyant adlari (bos: hepsi)")
    ap.add_argument("--limit", type=int, default=0, help="yalnizca ilk N durum")
    args = ap.parse_args()

    prompts = []
    for line in open(args.prompts, encoding="ascii"):
        if line.strip() and not line.startswith("#"):
            prompts.append([int(x) for x in line.replace(",", " ").split()])
    cases = parse_expected(args.expected)
    if args.limit:
        cases = cases[:args.limit]
    pre_n = len(os.path.commonprefix(prompts))
    print(f"{len(prompts)} prompt, {len(cases)} durum, ortak onek {pre_n} token")

    cc = os.path.join(W64, "gcc" + EXE) if os.path.exists(os.path.join(W64, "gcc" + EXE)) else "gcc"
    os.makedirs(args.work_dir, exist_ok=True)
    h = {}
    for name, k, c, th in (("lut4", 0, 1, 1), ("tmac", 1, 1, 1), ("pie", 2, 1, 1), ("lut4_2c", 0, 2, 1),
                           ("tmac_2c", 1, 2, 1), ("pie_2c", 2, 2, 1), ("pie_2c_seq", 2, 2, 0)):
        h[name] = os.path.join(args.work_dir, f"exp_{name}{EXE}")
        build(cc, k, c, th, h[name])
    half = os.path.getsize(args.bin) // 2
    cap = ["-S", str(args.seq_cap)]
    variants = {  # ad: (exe, ek arguman, onek?)
        "lut4": ("lut4", [], False), "tmac": ("tmac", [], False), "pie": ("pie", [], False),
        "lut4_2c": ("lut4_2c", [], False), "tmac_2c": ("tmac_2c", [], False), "pie_2c": ("pie_2c", [], False),
        "pie_2c_seq": ("pie_2c_seq", [], False),
        "tmac_hybrid_2c": ("tmac_2c", ["-c", str(half)] + cap, False),
        "pie_hybrid_2c": ("pie_2c", ["-c", str(half)] + cap, False),
        "tmac_read_2c": ("tmac_2c", ["-R", "1"] + cap, False),
        "pie_read_2c": ("pie_2c", ["-R", "1"] + cap, False),
        "tmac_to_pie_2c": ("tmac_2c", ["-K", "2"], False),
        "pie_to_tmac_2c": ("pie_2c", ["-K", "1"], False),
        "pie_selftest_fail_2c": ("pie_2c", ["-F", "1"], False),
        "tmac_prefix": ("tmac", [], True), "tmac_prefix_2c": ("tmac_2c", [], True),
        "pie_prefix_2c": ("pie_2c", [], True), "lut4_prefix": ("lut4", [], True),
        "pie_prefix_diverge_2c": ("pie_2c", [], True), "tmac_prefix_diverge": ("tmac", [], True),
        "pie_prefix_read_2c": ("pie_2c", ["-R", "1"] + cap, True),
    }
    want = [v for v in args.variants.split(",") if v] or list(variants)
    stamp = datetime.now().isoformat(timespec="seconds")
    rows = []
    for vname in want:
        exe_key, extra, use_prefix = variants[vname]
        n_ok = 0
        for idx, mode, toks in cases:
            ids = prompts[idx]
            assert toks[:len(ids)] == ids, f"prompt #{idx} beklenen dosyayla uyusmuyor"
            cmd = [h[exe_key], args.bin, "-z", args.tokenizer_bin, "-i", ",".join(map(str, ids)), "-n", str(args.n),
                   "-s", "-e", str(args.eos)] + extra
            if mode == "grammar":
                cmd += ["-g", args.grammar_bin]
            if use_prefix:
                warm = ",".join(map(str, prompts[(idx + 1) % len(prompts)]))
                cmd += ["-P", str(pre_n), "-V", "5"] if "diverge" in vname else ["-P", str(pre_n), "-W", warm]
            env = dict(os.environ, OMP_NUM_THREADS="1")
            r = subprocess.run(cmd, capture_output=True, env=env)
            gen = None
            for line in r.stdout.split(b"\n"):
                if line.startswith(b"GEN_IDS:"):
                    gen = [int(x) for x in line.split()[1:]]
            ok = r.returncode == 0 and gen is not None and ids + gen == toks
            n_ok += ok
            rows.append(dict(timestamp=stamp, variant=vname, prompt_idx=idx, mode=mode, n_expected=len(toks),
                             n_got=len(ids) + len(gen) if gen is not None else -1, identical=ok,
                             prefix_len=pre_n if use_prefix else 0))
            if not ok:
                print(f"FARK {vname} #{idx} {mode} rc={r.returncode}")
        print(f"{vname:22s}: {n_ok}/{len(cases)} beklenenle ayni", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"yazildi: {args.out}")
    return 0 if all(r["identical"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
