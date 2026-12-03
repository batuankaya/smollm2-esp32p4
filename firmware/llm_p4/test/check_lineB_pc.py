#!/usr/bin/env python3
"""Hat B (base, sohbet sablonsuz, serbest metin) ternary modelinin PC dogrulamasi + kart dosyalari.

check_ternary_pc.py'nin hat B surumu: sohbet sablonu ve gramer YOK, duz prompt -> greedy devam.
1) 12 Ingilizce duz prompt HF tokenizer ile id'lere cevrilir (BOS/sablon eklenmez).
2) Referans: export/c_ref/runt.exe (-n N -s -e <eos>, EOS'ta durur; kartin yaptigi gibi).
   Firmware'in main/llm.c'si (test/host_ternary.c ile) birden cok cekirdek varyantiyla ayni
   argumanlarla calistirilir; stdout ve logit dosyalari BAYT BAYT karsilastirilir.
3) models/tok_lineB.bin, models/prompts_lineB.txt, test/expected_lineB.txt (kart karsilastirmasi)
   ve results/lineB_samples.txt (sunum icin metin ornekleri) yazilir.

Kullanim (proje kokunden):  python firmware/llm_p4/test/check_lineB_pc.py
"""
import argparse
import csv
import os
import shutil
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_ternary_pc as C  # noqa: E402  (build_host, run, parse, sha256, find_cc)

ROOT, FW, EXE = C.ROOT, C.FW, C.EXE
PROMPTS = [
    "The capital of France is",
    "Once upon a time,",
    "Water boils at",
    "The theory of relativity",
    "The Roman Empire was",
    "In the beginning, there was",
    "The quick brown fox",
    "Photosynthesis is the process by which",
    "One day, a little girl named Lily",
    "The largest planet in the solar system is",
    "Albert Einstein was born in",
    "To make a good cup of tea, you",
]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(ROOT, "checkpoints/export/QB_v8k_L24_1B_ramp_t2.bin"))
    ap.add_argument("--hf", default=os.path.join(ROOT, "checkpoints/qat_v4/QB_v8k_L24_1B_ramp/best"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/vocab8192_lineB/tokenizer.bin"))
    ap.add_argument("--n", type=int, default=64, help="uretilecek en fazla token")
    ap.add_argument("--seq_cap", type=int, default=128)
    ap.add_argument("--runt", default=os.path.join(ROOT, "export/c_ref/runt" + EXE))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/esp_lineB_pc_check.csv"))
    ap.add_argument("--samples", default=os.path.join(ROOT, "results/lineB_samples.txt"))
    ap.add_argument("--expected", default=os.path.join(HERE, "expected_lineB.txt"))
    ap.add_argument("--models_dir", default=os.path.join(FW, "models"))
    ap.add_argument("--work_dir", default=os.path.join(HERE, "out_lineB"))
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.hf)
    eos = tok.eos_token_id  # <|endoftext|>
    prompts = [tok.encode(t, add_special_tokens=False) for t in PROMPTS]
    print(f"{len(prompts)} prompt, uzunluk {min(map(len, prompts))}..{max(map(len, prompts))} token, eos={eos}")
    assert max(map(len, prompts)) + args.n - 1 <= args.seq_cap

    os.makedirs(args.work_dir, exist_ok=True)
    cc = C.find_cc()
    hosts = {}
    for name, k, cores, th in (("tmac", 1, 1, 1), ("lut4", 0, 1, 1), ("tmac_2c", 1, 2, 1), ("pie", 2, 1, 1),
                               ("pie_2c", 2, 2, 1), ("pie_2c_seq", 2, 2, 0)):
        hosts[name] = os.path.join(args.work_dir, f"host_ternary_{name}{EXE}")
        C.build_host(cc, k, hosts[name], cores, th)
    half = os.path.getsize(args.bin) // 2
    cap = ["-S", str(args.seq_cap)]
    variants = [("tmac", hosts["tmac"], []), ("lut4", hosts["lut4"], []), ("tmac_2c", hosts["tmac_2c"], []),
                ("pie", hosts["pie"], []), ("pie_2c", hosts["pie_2c"], []), ("pie_2c_seq", hosts["pie_2c_seq"], []),
                ("pie_hybrid_2c", hosts["pie_2c"], ["-c", str(half)] + cap),
                ("tmac_read_2c", hosts["tmac_2c"], ["-R", "1"] + cap),
                ("pie_read_2c", hosts["pie_2c"], ["-R", "1"] + cap),
                ("pie_selftest_fail_2c", hosts["pie_2c"], ["-F", "1"])]

    lr, lh = os.path.join(args.work_dir, "logits_runt.bin"), os.path.join(args.work_dir, "logits_host.bin")
    rows, expected, samples = [], [], []
    stamp = datetime.now().isoformat(timespec="seconds")
    for i, (text, ids) in enumerate(zip(PROMPTS, prompts)):
        base = [args.bin, "-z", args.tokenizer_bin, "-i", ",".join(map(str, ids)), "-n", str(args.n),
                "-s", "-e", str(eos)]
        ref = C.run([args.runt] + base + ["-l", lr])
        gen = C.parse(ref)["GEN_IDS"]
        expected.append((i, ids + gen))
        txt = ref.split(b"TEXT_BEGIN\n", 1)[1].rsplit(b"\nTEXT_END", 1)[0].decode("utf-8", errors="replace")
        samples.append((text, len(gen), txt))
        for vname, exe, vargs in variants:
            out = C.run([exe] + base + vargs + ["-l", lh])
            hp = C.parse(out)["GEN_IDS"]
            n = min(len(gen), len(hp))
            mism = next((k for k in range(n) if gen[k] != hp[k]), -1)
            if mism < 0 and len(gen) != len(hp):
                mism = n
            with open(lr, "rb") as a, open(lh, "rb") as b:
                leq = a.read() == b.read()
            ok = out == ref and leq
            rows.append(dict(timestamp=stamp, model_bin=os.path.basename(args.bin), prompt_idx=i, prompt=text,
                             variant=vname, n_prompt=len(ids), n_gen_runt=len(gen), n_gen_host=len(hp),
                             first_mismatch=mism, stdout_identical=out == ref, logits_identical=leq,
                             compiler=os.path.basename(cc), cflags="-O2 -ffp-contract=off", identical=ok))
            print(f"{'OK  ' if ok else 'FARK'} #{i:2d} {vname:20s} gen={len(gen):2d} {text[:36]!r}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    new = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    for vname, _, _ in variants:
        rr = [r for r in rows if r["variant"] == vname]
        print(f"{vname:20s}: {sum(r['identical'] for r in rr)}/{len(rr)} bayt bayt ayni")
    all_ok = all(r["identical"] for r in rows)
    print(f"yazildi: {args.out}  (hepsi ayni: {all_ok})")

    if all_ok:  # kart dosyalari yalniz PC testi tamamen gecince yazilir (bozuk referans uretilmesin)
        os.makedirs(args.models_dir, exist_ok=True)
        shutil.copyfile(args.tokenizer_bin, os.path.join(args.models_dir, "tok_lineB.bin"))
        with open(os.path.join(args.models_dir, "prompts_lineB.txt"), "w", encoding="ascii", newline="\n") as f:
            for ids in prompts:
                f.write(",".join(map(str, ids)) + "\n")
        with open(args.expected, "w", encoding="utf-8", newline="\n") as f:
            f.write("# PC referansi (hat B, base, duz prompt): export/c_ref/runt.exe greedy, EOS'ta durur\n")
            f.write(f"# model={os.path.basename(args.bin)} sha256={C.sha256(args.bin)}\n")
            f.write(f"# tokenizer={os.path.basename(args.tokenizer_bin)} sha256={C.sha256(args.tokenizer_bin)}\n")
            f.write(f"# prompts=models/prompts_lineB.txt ({len(prompts)} prompt) n={args.n} eos={eos} stop_eos=1 "
                    f"mod=plain gramer=yok seq_cap={args.seq_cap}\n")
            f.write(f"# uretim: python firmware/llm_p4/test/check_lineB_pc.py ({stamp})\n")
            for i, seq in expected:
                f.write(f"LLM_CASE: {i} plain\nLLM_TOKENS: " + " ".join(map(str, seq)) + "\n")
        with open(os.path.join(HERE, "prompts_lineB_text.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(PROMPTS) + "\n")  # eval/compare_ternary_c.py --plain_prompts icin
        with open(args.samples, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# Hat B (base, ternary QAT 8k x 24) PC ornekleri: runt.exe greedy, en fazla {args.n} token, "
                    f"EOS (id {eos}) ya da sinirda durur\n# model={os.path.basename(args.bin)}\n")
            for text, ng, txt in samples:
                f.write(f"\n### [{text}] ({ng} token)\n{text}{txt}\n")
        print(f"kart dosyalari: models/tok_lineB.bin, models/prompts_lineB.txt; beklenen: {args.expected}; "
              f"ornekler: {args.samples}")
    else:
        print("UYARI: PC testi basarisiz; kart dosyalari (tok_lineB.bin, prompts_lineB.txt, expected_lineB.txt) YAZILMADI")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
