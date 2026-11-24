"""train/distill.py için testler. Sonuçlar results/distill_tests.csv'ye yazılır.

    python train/test_distill.py align                 # hizalama + yeniden normalizasyon (CPU)
    python train/test_distill.py resume  --line A      # TEST 1: kesintisiz vs. zorla öldür + --resume
    python train/test_distill.py savecrash --line A    # TEST 2: kaydetme sırasında ölüm -> önceki sağlam durum

resume/savecrash: aynı ayarlarla (--deterministic 1) iki koşu yapılır, son durum
dosyalarındaki öğrenci ağırlıkları, optimizer durumu ve son loss karşılaştırılır.
Test klasörleri (checkpoints/_test_distill/...) iş bitince silinir (--keep ile tutulur).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
PY = sys.executable
TEST_DIR = os.path.join(ROOT, "checkpoints", "_test_distill")
CSV_PATH = os.path.join(ROOT, "results", "distill_tests.csv")
FIELDS = ["timestamp", "test", "line", "item", "value", "pass", "detail"]


def record(test, line, item, value, ok, detail=""):
    new = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "test": test, "line": line,
                    "item": item, "value": value, "pass": int(bool(ok)), "detail": detail})
    print(f"  [{'OK' if ok else 'FAIL'}] {test}/{line} {item} = {value} {detail}", flush=True)


# ====================================================================== align
def test_align(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import distill as D
    from datasets import load_dataset
    sys.path.insert(0, os.path.join(ROOT, "eval"))
    from eval_commands import IM_END, prompt_text

    torch.manual_seed(0)
    teacher_dir = os.path.join(ROOT, "checkpoints/sft/smol360")
    ttok = AutoTokenizer.from_pretrained(teacher_dir)
    cmds = D.load_jsonl(os.path.join(ROOT, "data/commands/val.jsonl"))[:200]
    texts = [prompt_text(e["text"]) + e["json"] + IM_END for e in cmds]
    wt = [t for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"]
          if len(t) > 50][:300]
    for V in (8192, 16384, 32768):
        sdir = os.path.join(ROOT, f"checkpoints/vocab{V}/SmolLM2-135M-Instruct")
        stok = AutoTokenizer.from_pretrained(sdir)
        new2old, _ = D.find_vocab_map(sdir)
        n = D.check_vocab_alignment(stok, ttok, new2old)
        record("align", "-", f"vocab{V}_token_strings_equal", n, True, "student id i == teacher id new2old[i] (string)")
        for name, corpus in (("commands", texts), ("wikitext_valid", wt)):
            ok_dec, diff_tok, len_s, len_t = 0, 0, 0, 0
            for t in corpus:
                ids_s = stok(t, add_special_tokens=False).input_ids
                ids_t = [new2old[i] for i in ids_s]
                ok_dec += ttok.decode(ids_t) == t
                own = ttok(t, add_special_tokens=False).input_ids
                diff_tok += own != ids_t
                len_s += len(ids_s)
                len_t += len(own)
            record("align", "-", f"vocab{V}_{name}_decode_teacher(new2old[ids_s])==text", f"{ok_dec}/{len(corpus)}",
                   ok_dec == len(corpus))
            record("align", "-", f"vocab{V}_{name}_teacher_own_tokenization_differs", f"{diff_tok}/{len(corpus)}",
                   True, f"token: öğrenci {len_s} / öğretmen kendi {len_t} (fark varsa ayrı tokenize etmek hizalamayı bozardı)")

    # --- yeniden normalizasyon: parçalı distill_loss == başvuru (logit[..., new2old] -> softmax)
    sdir = os.path.join(ROOT, "checkpoints/vocab8192/SmolLM2-135M-Instruct")
    stok = AutoTokenizer.from_pretrained(sdir)
    new2old, _ = D.find_vocab_map(sdir)
    n2o = torch.tensor(new2old)
    student = AutoModelForCausalLM.from_pretrained(sdir, dtype=torch.float32).eval()
    batch = [stok(t, add_special_tokens=False).input_ids for t in texts[:4] + wt[:2]]
    L = min(len(b) for b in batch)
    ids = torch.tensor([b[:L] for b in batch])
    att = torch.ones_like(ids)
    for tname, T, alpha in (("smol360_sft", 2.0, 0.5), ("SmolLM2-135M-Instruct(self)", 1.0, 1.0)):
        tdir = teacher_dir if tname.startswith("smol360") else "HuggingFaceTB/SmolLM2-135M-Instruct"
        teacher = AutoModelForCausalLM.from_pretrained(tdir, dtype=torch.float32).eval()
        w_t = teacher.lm_head.weight.detach()[n2o]
        with torch.no_grad():
            loss, kl, ce, n = D.distill_loss(student, teacher, w_t, ids, n2o[ids], att, ids, T, alpha, chunk=37)
            s_logits = student(ids).logits[:, :-1].reshape(-1, len(new2old))
            t_full = teacher(n2o[ids]).logits[:, :-1].reshape(-1, teacher.config.vocab_size)
            rl, rkl, rce = D.kd_loss_reference(s_logits, t_full, n2o, ids[:, 1:].reshape(-1), T, alpha)
        d = max(abs(loss.item() - rl.item()), abs(kl.item() - rkl.item()), abs(ce.item() - rce.item()))
        record("align", "-", f"chunked_vs_reference_{tname}", f"{d:.2e}", d < 1e-4,
               f"loss {loss.item():.6f} ref {rl.item():.6f} kl {kl.item():.6f} ref {rkl.item():.6f} n={n}")
        if "self" in tname:
            # öğrenci = öğretmenin vocab8192'ye indirilmiş hali: logit_S == logit_T[..., new2old]
            # -> yeniden normalize edilmiş öğretmen dağılımı öğrenciyle AYNI, KL ~ 0 olmalı
            record("align", "-", "self_distill_KL(renormalized)", f"{kl.item():.2e}", kl.item() < 1e-4,
                   "öğrenci = öğretmen[new2old]; yeniden normalizasyon doğruysa KL=0")
            # karşı örnek: normalize ETMEDEN (49k üzerinden softmax alıp seçmek) -> toplam < 1
            with torch.no_grad():
                p_sel = torch.softmax(t_full, -1)[:, n2o]
            mass = p_sel.sum(-1).mean().item()
            record("align", "-", "teacher_mass_kept_by_vocab8192", f"{mass:.4f}", True,
                   "seçip normalize etmeden önceki ortalama olasılık kütlesi (atılan = 1 - bu)")
        del teacher


# ====================================================================== resume / savecrash
DEVICE = "cuda"


def base_cmd(line, out, n_steps, save_every, extra=()):
    cpu = DEVICE == "cpu"   # CPU: aynı testin küçültülmüş hali (GPU başka işle doluyken)
    if line == "A":
        c = ["--line", "A", "--student", "checkpoints/vocab16384/SmolLM2-135M-Instruct",
             "--teacher", "checkpoints/sft/smol360", "--batch_size", "4" if cpu else "16", "--grad_accum", "2",
             "--eval_every", str(n_steps // 2), "--val_max", "8" if cpu else "48", "--val_em", "4" if cpu else "16"]
    else:
        c = ["--line", "B", "--student", "checkpoints/vocab16384/SmolLM2-135M-Instruct",
             "--teacher", "HuggingFaceTB/SmolLM2-360M", "--batch_size", "1" if cpu else "4", "--grad_accum", "2",
             "--seq_len", "128" if cpu else "512", "--eval_every", str(n_steps // 2),
             "--val_bpb_tokens", "512" if cpu else "4096", "--val_ctx", "128" if cpu else "512"]
    if cpu:
        c += ["--device", "cpu", "--amp", "fp32"]
    return [PY, os.path.join(ROOT, "train/distill.py")] + c + [
        "--out", out, "--max_steps", str(n_steps), "--save_every", str(save_every),
        "--log_every", "1", "--deterministic", "1", "--seed", "0"] + list(extra)


def run(cmd, log_name):
    print("$ " + " ".join(os.path.relpath(x, ROOT) if os.path.isabs(x) else x for x in cmd[1:]), flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(log_name, "a", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


def run_and_kill(cmd, train_log, kill_at_step, log_name):
    """Süreci başlat, train.log'da 'step {kill_at_step}/' görülünce taskkill /F ile öldür."""
    print("$ " + " ".join(os.path.relpath(x, ROOT) if os.path.isabs(x) else x for x in cmd[1:])
          + f"   (step {kill_at_step}'te ZORLA öldürülecek)", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    f = open(log_name, "a", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
    pat = f"] step {kill_at_step}/"
    while p.poll() is None:
        if os.path.exists(train_log):
            with open(train_log, encoding="utf-8") as g:
                if pat in g.read():
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/F", "/PID", str(p.pid)], capture_output=True)
                    else:
                        os.kill(p.pid, 9)
                    break
        time.sleep(0.05)
    rc = p.wait()
    f.close()
    return rc


def last_state(out):
    import torch
    paths = sorted(glob.glob(os.path.join(out, "state", "step_*.pt")))
    return torch.load(paths[-1], map_location="cpu", weights_only=False), paths[-1]


def compare(test, line, ref_out, out):
    import torch
    a, pa = last_state(ref_out)
    b, pb = last_state(out)
    record(test, line, "final_step", f"{a['step']} vs {b['step']}", a["step"] == b["step"])
    md = max((a["model"][k].float() - b["model"][k].float()).abs().max().item() for k in a["model"])
    record(test, line, "max_abs_weight_diff", f"{md:.3e}", md <= 1e-5, "0 = bit-bit aynı")
    od = 0.0
    for k, s in a["opt"]["state"].items():
        for kk in ("exp_avg", "exp_avg_sq"):
            od = max(od, (s[kk] - b["opt"]["state"][k][kk]).abs().max().item())
    record(test, line, "max_abs_adam_state_diff", f"{od:.3e}", od <= 1e-5)
    record(test, line, "data_state_equal", str(a["data"] == b["data"]), a["data"] == b["data"],
           json.dumps(b["data"])[:150] if line.startswith("A") else f"docs {b['data']['docs']}")

    def rows(o):
        with open(os.path.join(o, "train_log.csv"), encoding="utf-8") as f:
            return list(csv.DictReader(f))
    ra, rb = rows(ref_out), rows(out)
    la = [r for r in ra if r["kind"] == "train"][-1]
    lb = [r for r in rb if r["kind"] == "train"][-1]
    record(test, line, "last_loss", f"{la['loss']} vs {lb['loss']}", abs(float(la["loss"]) - float(lb["loss"])) <= 1e-4,
           f"kl {la['kl']}/{lb['kl']} ce {la['ce']}/{lb['ce']}")
    steps_b = [(r["kind"], r["step"]) for r in rb]
    record(test, line, "csv_rows_no_duplicates", f"{len(rb)} rows (ref {len(ra)})",
           len(steps_b) == len(set(steps_b)) and len(rb) == len(ra))
    ev_a = [(r["step"], r["val_loss"], r["val_em"], r["val_bpb"]) for r in ra if r["kind"] == "eval"]
    ev_b = [(r["step"], r["val_loss"], r["val_em"], r["val_bpb"]) for r in rb if r["kind"] == "eval"]
    record(test, line, "eval_rows_equal", str(ev_a == ev_b), ev_a == ev_b, str(ev_b))


def test_resume(args, crash_mode=False):
    line, N, S = args.line, args.steps, args.save_every
    test = "savecrash" if crash_mode else "resume"
    os.makedirs(TEST_DIR, exist_ok=True)
    ref = os.path.join(TEST_DIR, f"{line}_{DEVICE}_ref")
    out = os.path.join(TEST_DIR, f"{line}_{DEVICE}_{test}")
    sub_log = os.path.join(TEST_DIR, f"{line}_{DEVICE}_{test}_stdout.log")
    line_tag = f"{line}/{DEVICE}"
    shutil.rmtree(out, ignore_errors=True)
    if not os.path.exists(os.path.join(ref, "DONE.json")):
        shutil.rmtree(ref, ignore_errors=True)
        t = time.time()
        rc = run(base_cmd(line, ref, N, S), sub_log)
        print(f"  ref koşu rc={rc} ({time.time() - t:.0f}s)")
        assert rc == 0
    if not crash_mode:
        kill_at = N // 2
        rc = run_and_kill(base_cmd(line, out, N, S), os.path.join(out, "train.log"), kill_at, sub_log)
        states = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, "state", "*")))
        record(test, line_tag, "killed", f"rc={rc}", rc != 0, f"step {kill_at}'te taskkill /F; kalan durumlar {states}")
    else:
        crash_at = (N // 2 // S + 1) * S if (N // 2) % S else N // 2   # N/2 civarındaki kayıt adımı
        rc = run(base_cmd(line, out, N, S, ["--test_crash_save_at", str(crash_at)]), sub_log)
        sd = os.path.join(out, "state")
        tmp = [p for p in os.listdir(sd) if p.endswith(".tmp")]
        record(test, line_tag, "crashed_during_save", f"rc={rc}", rc == 137 and len(tmp) == 1,
               f"step {crash_at} kaydında öldü; state/: {sorted(os.listdir(sd))}")
        # Ayrıca: yarım dosyanın bir kopyasını SON durum adıyla koy (atomikliği aşan bozulma simülasyonu)
        shutil.copy(os.path.join(sd, tmp[0]), os.path.join(sd, tmp[0][:-4]))
        record(test, line_tag, "corrupt_final_file_planted", tmp[0][:-4], True,
               f"{os.path.getsize(os.path.join(sd, tmp[0]))} bayt (geçerli torch.save değil)")
    rc = run(base_cmd(line, out, N, S, ["--resume"]), sub_log)
    with open(os.path.join(out, "train.log"), encoding="utf-8") as f:
        lg = f.read()
    resume_lines = [l for l in lg.splitlines() if "RESUME" in l or "bozuk" in l or "yarım kalmış" in l]
    record(test, line_tag, "resume_rc", rc, rc == 0, " | ".join(l[11:140] for l in resume_lines))
    compare(test, line_tag, ref, out)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["align", "resume", "savecrash", "clean"])
    ap.add_argument("--line", choices=["A", "B"], default="A")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--save_every", type=int, default=8)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()
    global DEVICE
    DEVICE = args.device
    if args.test == "align":
        test_align(args)
    elif args.test == "resume":
        test_resume(args)
    elif args.test == "savecrash":
        test_resume(args, crash_mode=True)
    else:
        shutil.rmtree(TEST_DIR, ignore_errors=True)
        print("silindi:", TEST_DIR)


if __name__ == "__main__":
    main()
