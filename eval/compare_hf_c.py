"""HF modeli ile C referans cikarimini (export/c_ref) token token karsilastirir.

Her prompt sohbet sablonuyla (add_generation_prompt=True) PC'de tokenize edilir,
ayni token id listesi hem HF modeline hem C programina verilir. Iki taraf da
greedy (argmax) ile tam --n token uretir (EOS'ta durmadan; daha uzun dizi daha
siki bir test). HF modeli CPU'da fp32 ve eager attention ile calisir.

Olculenler (results/export_check.csv):
  n_tokens          : uretilen token sayisi
  n_match           : ortak onek uzunlugu (ilk farkliliga kadar ayni token sayisi)
  first_mismatch    : ilk farkli konum (0 tabanli), yoksa -1
  max_abs_logit_diff_first_step : prompt sonrasi ilk adimin logit'lerinde
                      max |HF - C|
  max_abs_logit_diff_matched    : girdilerin ayni oldugu tum adimlarda
                      (0..first_mismatch dahil) max |HF - C|
  hf_top2_margin_at_mismatch    : ilk farklilik adiminda HF'nin 1. ve 2.
                      logit'i arasindaki fark (kucukse "neredeyse esitlik")
  reference         : hf_fp32 (HF modeli, fp32) veya hf_q80sim (HF modeli +
                      runq.c'nin Q8_0 agirlik ve aktivasyon quantization'inin
                      PyTorch taklidi; runq.c'nin dogrulugunu ayirmak icin)
  ref_fp32_vs_fp64_first_step : referans modelin AYNI algoritmayla fp32 ve
                      fp64'te calistirilmasi arasindaki ilk adim max |dlogit|.
                      Bu, o referans icin "gurultu tabani"dir: C ile fark bu
                      mertebedeyse fark yalnizca kayan nokta yuvarlamasindan
                      gelir. (int8'de aktivasyon quantization'i yuvarlama
                      sinirindaki minik farklari buyuttugu icin taban yuksektir.)
  c_text_ok         : C'nin tokenizer.bin ile basdigi metin ==
                      HF tokenizer.decode(C'nin urettigi id'ler)

Kullanim:
  python eval/compare_hf_c.py            (v0 fp32 ve v2 int8, varsayilan yollar)
"""
import argparse
import copy
import csv
import os
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = ".exe" if os.name == "nt" else ""

PROMPTS = [
    "Set an alarm for 7 am",
    "Turn off the living room lights",
    "Start a 10 minute timer for the pasta",
    "What is the capital of France?",
]


@torch.no_grad()
def hf_greedy(model, ids, n):
    """KV cache ile greedy; her adimin fp32 logit'lerini dondurur."""
    out = model(input_ids=torch.tensor([ids]), use_cache=True)
    past, logits = out.past_key_values, out.logits[0, -1].float()
    gen, all_logits = [], []
    for _ in range(n):
        all_logits.append(logits.numpy().copy())
        nxt = int(torch.argmax(logits))
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1].float()
    return gen, np.stack(all_logits)


def make_q80_sim(model, group_size):
    """runq.c'nin sayisal davranisini PyTorch'ta taklit eden model kopyasi.

    * Tum Linear agirliklari ve embedding (tied -> lm_head de) export ile ayni
      Q8_0 fonksiyonuyla quantize edilip geri acilir.
    * Her Linear'in girdisi runq.c'deki quantize() gibi 64'luk gruplarla
      int8'e yuvarlanip geri acilir (C roundf: yarimda sifirdan uzaga).
    Bu referans ile runq.c arasindaki fark kucukse, HF fp32'den sapma C
    kodundaki bir hatadan degil quantization'dan kaynaklanir.
    """
    import sys
    sys.path.insert(0, os.path.join(ROOT, "export"))
    from export_llama2c import quantize_q80

    sim = copy.deepcopy(model)
    with torch.no_grad():
        for mod in list(sim.modules()):
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                w = mod.weight
                q, s, _ = quantize_q80(w, group_size)
                w.copy_((q.float() * s[:, None]).view_as(w))

    def act_quant(mod, inp):
        x = inp[0]
        xs = x.reshape(-1, group_size)
        scale = xs.abs().amax(dim=1, keepdim=True) / 127.0
        v = xs / scale
        qv = torch.sign(v) * torch.floor(v.abs() + 0.5)
        return ((qv * scale).view_as(x),)

    for mod in sim.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.register_forward_pre_hook(act_quant)
    return sim


def run_c(exe, model_bin, tok_bin, ids, n, logits_path):
    cmd = [exe, model_bin, "-z", tok_bin, "-i", ",".join(map(str, ids)), "-n", str(n), "-l", logits_path]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True)
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:2])} hata: {r.stderr.decode(errors='replace')}")
    out = r.stdout
    gen_line = [l for l in out.split(b"\n") if l.startswith(b"GEN_IDS:")][0]
    gen = [int(x) for x in gen_line[len(b"GEN_IDS:"):].split()]
    text = out.split(b"TEXT_BEGIN\n", 1)[1].rsplit(b"\nTEXT_END", 1)[0]
    logits = np.fromfile(logits_path, dtype="<f4")
    os.remove(logits_path)
    return gen, text, logits, r.stderr.decode(errors="replace").strip(), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--v0", default=os.path.join(ROOT, "checkpoints/export/smollm2_135m_v0.bin"))
    ap.add_argument("--q80", default=os.path.join(ROOT, "checkpoints/export/smollm2_135m_q80.bin"))
    ap.add_argument("--tokenizer_bin", default=os.path.join(ROOT, "checkpoints/export/tokenizer.bin"))
    ap.add_argument("--c_dir", default=os.path.join(ROOT, "export/c_ref"))
    ap.add_argument("--group_size", type=int, default=64, help="Q8_0 simulasyonu icin (export ile ayni)")
    ap.add_argument("--no_sim", action="store_true", help="hf_q80sim referansini atla")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/export_check.csv"))
    args = ap.parse_args()

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.hf)
    model = AutoModelForCausalLM.from_pretrained(args.hf, dtype=torch.float32, attn_implementation="eager")
    model.eval()

    refs = {"hf_fp32": model}
    if not args.no_sim:
        refs["hf_q80sim"] = make_q80_sim(model, args.group_size)
    # (format adi, C programi, .bin, hangi referanslarla karsilastirilacak)
    formats = [("v0_fp32", os.path.join(args.c_dir, "run" + EXE), args.v0, ["hf_fp32"]),
               ("v2_q80", os.path.join(args.c_dir, "runq" + EXE), args.q80, list(refs))]
    tmp = os.path.join(ROOT, "checkpoints/export/tmp")
    os.makedirs(tmp, exist_ok=True)

    rows = []
    stamp = datetime.now().isoformat(timespec="seconds")
    for prompt in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      tokenize=True, return_dict=False)
        ref_out = {name: hf_greedy(m, ids, args.n) for name, m in refs.items()}
        floor = {}
        for name, m in refs.items():
            with torch.no_grad():
                l64 = copy.deepcopy(m).double()(input_ids=torch.tensor([ids])).logits[0, -1].numpy()
            floor[name] = float(np.abs(ref_out[name][1][0].astype(np.float64) - l64).max())
        print(f"\n=== {prompt!r} ({len(ids)} prompt token)")
        for name, (g, _) in ref_out.items():
            print(f"{name:9s}: {tok.decode(g)!r}")
        for fmt, exe, model_bin, ref_names in formats:
            c_gen, c_text, c_logits, c_err, dt = run_c(exe, model_bin, args.tokenizer_bin, ids, args.n,
                                                       os.path.join(tmp, f"logits_{fmt}.bin"))
            c_text_ok = c_text.decode("utf-8", errors="replace") == tok.decode(c_gen)
            print(f"{fmt:9s}: {c_text.decode('utf-8', errors='replace')!r}")
            print(f"           c_text_ok={c_text_ok} ({c_err.splitlines()[-1]})")
            for ref in ref_names:
                hf_gen, hf_logits = ref_out[ref]
                c_l = c_logits.reshape(-1, hf_logits.shape[1])
                n = min(len(c_gen), len(hf_gen))
                mism = next((i for i in range(n) if c_gen[i] != hf_gen[i]), -1)
                n_match = n if mism < 0 else mism
                upto = n if mism < 0 else mism + 1   # girdinin ayni oldugu adimlar
                diffs = np.abs(hf_logits[:upto] - c_l[:upto]).max(axis=1)
                margin = ""
                if mism >= 0:
                    top2 = np.sort(hf_logits[mism])[-2:]
                    margin = f"{top2[1] - top2[0]:.6g}"
                print(f"   vs {ref:9s}: n_match={n_match}/{n} first_mismatch={mism} "
                      f"max|dlogit| ilk adim={diffs[0]:.6g}, eslesen adimlar={diffs.max():.6g}, ref fp32-fp64 tabani={floor[ref]:.6g}")
                rows.append(dict(
                    timestamp=stamp, prompt=prompt, format=fmt, reference=ref,
                    model_bin=os.path.basename(model_bin),
                    n_prompt_tokens=len(ids), n_tokens=n, n_match=n_match, first_mismatch=mism,
                    max_abs_logit_diff_first_step=f"{diffs[0]:.6g}",
                    max_abs_logit_diff_matched=f"{diffs.max():.6g}",
                    hf_top2_margin_at_mismatch=margin,
                    ref_fp32_vs_fp64_first_step=f"{floor[ref]:.6g}",
                    c_text_ok=c_text_ok,
                ))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nyazildi: {args.out}")


if __name__ == "__main__":
    main()
