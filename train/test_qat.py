"""Ternary QAT (train/ternary.py + distill.py --student_transform ternary) testleri.
Sonuçlar results/qat_tests.csv'ye yazılır. Hepsi CPU'da çalışır (GPU başka işle dolu olabilir).

    python train/test_qat.py values      # 1) kuantize ağırlıklar yalnızca {-1,0,1}·s; aktivasyonlar int8
    python train/test_qat.py ste         # 2) STE gradyanı akıyor + kayıp birkaç adımda düşüyor (hat A)
    python train/test_qat.py resume      # 3) kısa QAT koşusu ZORLA öldür + --resume == kesintisiz (bit-bit)
    python train/test_qat.py resume --ramp 10   #    aynısı, yumuşak geçiş (lam) açıkken
    python train/test_qat.py evalcons    # 4) best/'dan yüklenen model == eğitimdeki kuantize forward
    python train/test_qat.py all
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import test_distill as TD  # noqa: E402

TD.CSV_PATH = os.path.join(ROOT, "results", "qat_tests.csv")
record = TD.record

STUDENT = "checkpoints/distill/A2_v8k_L20/best"      # en küçük hat A adayı (CPU testleri hızlı)
STUDENT_BIG = "checkpoints/distill/A2_v16k_L30/best"
TEACHER = "checkpoints/sft/smol360_v2"


def _load(path, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return (AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, path), dtype=dtype),
            AutoTokenizer.from_pretrained(os.path.join(ROOT, path)))


# ====================================================================== 1) değerler
def test_values(args):
    import ternary as TQ
    for mode in ("row", "tensor"):
        model, tok = _load(STUDENT_BIG)
        TQ.apply_ternary(model, mode, "int8")
        bad, n, zeros, tot, scales_ok = 0, 0, 0, 0, True
        for name, m in TQ.bitlinears(model):
            w = m.weight.detach().float()
            t, s = TQ.ternarize(w, mode)
            vals = set(t.unique().tolist())
            bad += not vals <= {-1.0, 0.0, 1.0}
            wq = m.quantized_weight()
            # Wq / s yine tam olarak t olmalı ve s = absmean(gölge)
            bad += not torch.equal(wq / s, t)
            ref_s = w.abs().mean(1, keepdim=True) if mode == "row" else w.abs().mean().reshape(1, 1)
            scales_ok &= torch.allclose(s, ref_s.clamp(min=TQ.EPS))
            zeros += int((t == 0).sum())
            tot += t.numel()
            n += 1
        record("values", "A", f"weights_ternary_{mode}", f"{n - bad}/{n} katman", bad == 0,
               f"Wq/s ∈ {{-1,0,1}}; sıfır oranı {zeros / tot:.4f}; {tot} ağırlık")
        record("values", "A", f"scale_is_absmean_{mode}", str(scales_ok), scales_ok,
               "s == mean(|W|) (" + ("satır başı" if mode == "row" else "matris başı") + ")")
        ok, k = TQ.check_ternary_weights(model)
        record("values", "A", f"check_ternary_weights_{mode}", f"{k} katman", ok)
        if mode == "row":
            # aktivasyonlar: gerçek bir girdi üzerinde her BitLinear girdisi token başı int8 mi?
            caught = []
            hooks = [m.register_forward_pre_hook(lambda mod, inp: caught.append(inp[0].detach()))
                     for _, m in TQ.bitlinears(model)]
            ids = tok("<|im_start|>user\nwake me up at 7<|im_end|>\n", return_tensors="pt").input_ids
            with torch.no_grad():
                model(ids)
            for h in hooks:
                h.remove()
            ok_int = ok_max = True
            for x in caught:
                q, s = TQ.act_quant_int8(x.float())
                ok_int &= bool((q == q.round()).all() and q.min() >= -128 and q.max() <= 127)
                ok_max &= bool((q.abs().amax(-1) == 127).all())
                # BitLinear'ın kullandığı dequant x = q*s; tekrar kuantize edince aynı q (sabit nokta)
                q2, _ = TQ.act_quant_int8(q * s)
                ok_int &= torch.equal(q2, q)
            record("values", "A", "act_int8_per_token", f"{len(caught)} girdi", ok_int and ok_max,
                   f"q tamsayı ∈[-128,127], her token max|q|=127: {ok_max}, yeniden kuantize sabit: {ok_int}")


# ====================================================================== 2) STE
def test_ste(args):
    import ternary as TQ
    import distill as D
    torch.manual_seed(0)
    # (a) tek katman: STE gradyanı == kuantize ağırlığa göre gradyan (tanım)
    lin = torch.nn.Linear(64, 32, bias=False)
    bl = TQ.BitLinear(64, 32, scale_mode="row", act_quant="int8")
    bl.weight = torch.nn.Parameter(lin.weight.detach().clone())
    x = torch.randn(5, 64, requires_grad=True)
    g = torch.randn(5, 32)
    (bl(x) * g).sum().backward()
    t, s = TQ.ternarize(bl.weight.detach(), "row")
    q, sx = TQ.act_quant_int8(x.detach())
    wq = (t * s).requires_grad_()
    xq = (q * sx).requires_grad_()
    (torch.nn.functional.linear(xq, wq) * g).sum().backward()
    dw = (bl.weight.grad - wq.grad).abs().max().item()
    dx = (x.grad - xq.grad).abs().max().item()
    record("ste", "-", "ste_grad_equals_grad_wrt_quantized", f"dW {dw:.1e} dx {dx:.1e}", dw < 1e-6 and dx < 1e-6,
           "dL/dW_gölge == dL/dW_q ve dL/dx == dL/dx_q (straight-through)")
    # round() türevi 0'dır: STE OLMADAN gölge ağırlığa gradyan gelmez (karşı örnek)
    w0 = lin.weight.detach().clone().requires_grad_()
    tt, ss = TQ.ternarize(w0, "row")
    (torch.nn.functional.linear(x.detach(), tt * ss.detach()) * g).sum().backward()
    nz = (w0.grad.abs() > 0).float().mean().item()
    record("ste", "-", "without_ste_grad_nonzero_frac", f"{nz:.3f}", nz == 0.0,
           "karşı örnek: STE'siz W->round->W_q (ölçek sabit) yolunda gradyan tamamen 0 (round türevi 0) -> öğrenemez")

    # (b) gerçek model, hat A, distillation kaybı, CPU
    from transformers import AutoModelForCausalLM, AutoTokenizer
    stok = AutoTokenizer.from_pretrained(os.path.join(ROOT, STUDENT))
    student = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, STUDENT), dtype=torch.float32)
    student.config.use_cache = False
    TQ.apply_ternary(student, "row", "int8")
    student.train()
    teacher = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, TEACHER), dtype=torch.float32).eval()
    teacher.requires_grad_(False)
    new2old, _ = D.find_vocab_map(os.path.join(ROOT, STUDENT))
    n2o = torch.tensor(new2old)
    w_t = teacher.lm_head.weight.detach()[n2o]
    pad = stok.convert_tokens_to_ids("<|im_end|>")
    data = D.CommandData(stok, os.path.join(ROOT, "data/commands/v2/train.jsonl"), 128, args.bs, 0)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    losses = []
    for i in range(args.ste_steps):
        ids, lab, att = D.collate(data.next_batch(), pad)
        loss, kl, ce, n = D.distill_loss(student, teacher, w_t, ids, n2o[ids], att, lab, 2.0, 0.5, 2048)
        loss.backward()
        if i == 0:
            bls = TQ.bitlinears(student)
            nzl = sum(int(m.weight.grad is not None and m.weight.grad.abs().sum() > 0) for _, m in bls)
            frac = sum(int((m.weight.grad != 0).sum()) for _, m in bls) / sum(m.weight.numel() for _, m in bls)
            record("ste", "A", "shadow_weights_receive_grad", f"{nzl}/{len(bls)} katman", nzl == len(bls),
                   f"sıfır olmayan gradyanlı gölge ağırlık oranı {frac:.4f}")
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
        print(f"  adım {i + 1}: loss {loss.item():.4f} kl {kl.item():.4f} ce {ce.item():.4f}", flush=True)
    k = max(1, len(losses) // 4)
    first, last = sum(losses[:k]) / k, sum(losses[-k:]) / k
    record("ste", "A", "loss_decreases", f"{first:.4f} -> {last:.4f}", last < first,
           f"{args.ste_steps} adım, batch {args.bs}, lr {args.lr}, ilk/son {k} adım ortalaması; "
           f"tüm: {[round(x, 3) for x in losses]}")


# ====================================================================== 3) resume
def test_resume(args):
    TD.DEVICE = "cpu"
    tag = f"ramp{args.ramp}" if args.ramp else "default"
    TD.TEST_DIR = os.path.join(ROOT, "checkpoints", "_test_qat", tag)
    orig = TD.base_cmd

    def cmd(line, out, n, s, extra=()):
        c = orig(line, out, n, s, extra)
        c[c.index("--student") + 1] = STUDENT
        c[c.index("--teacher") + 1] = TEACHER
        c += ["--student_transform", "ternary", "--train", "data/commands/v2/train.jsonl",
              "--val", "data/commands/v2/val.jsonl", "--lr", "5e-4"]
        if args.ramp:
            c += ["--qat_ramp_steps", str(args.ramp)]
        return c
    TD.base_cmd = cmd
    a = argparse.Namespace(line="A", steps=args.steps, save_every=args.save_every)
    old_record = TD.record

    def rec(test, line, item, value, ok, detail=""):
        old_record(f"resume_{tag}", line, item, value, ok, detail)
    TD.record = rec
    try:
        TD.test_resume(a)
    finally:
        TD.record = old_record
        TD.base_cmd = orig
    # ref koşusunun best/'ı ternary biçiminde mi?
    best = os.path.join(TD.TEST_DIR, "A_cpu_ref", "best")
    ok = os.path.exists(os.path.join(best, "qat_config.json"))
    record(f"resume_{tag}", "A/cpu", "best_has_qat_config", str(ok), ok, best)
    if not args.keep:
        shutil.rmtree(TD.TEST_DIR, ignore_errors=True)


# ====================================================================== 4) eval tutarlılığı
def test_evalcons(args):
    import ternary as TQ
    import distill as D
    from eval_commands import generate
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    model, tok = _load(STUDENT)
    model.config.use_cache = False
    TQ.apply_ternary(model, "row", "int8")
    model.train()
    # gölge ağırlıkları kuantizasyon ızgarasından uzaklaştır (birkaç gerçek adım)
    pad = tok.convert_tokens_to_ids("<|im_end|>")
    data = D.CommandData(tok, os.path.join(ROOT, "data/commands/v2/train.jsonl"), 128, 8, 0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        ids, lab, att = D.collate(data.next_batch(), pad)
        out = model(input_ids=ids, attention_mask=att, labels=lab)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
    val = D.load_jsonl(os.path.join(ROOT, "data/commands/v2/val.jsonl"))[:16]
    enc = [D.encode_example(tok, e, 128)[:2] for e in val]
    ids, lab, att = D.collate(enc, pad)
    model.eval()
    with torch.no_grad():
        ref = model(input_ids=ids, attention_mask=att).logits
    model.config.use_cache = True
    texts = [e["text"] for e in val]
    gen_ref = generate(model, tok, texts, batch_size=8, max_new_tokens=48)
    model.config.use_cache = False
    tmp = tempfile.mkdtemp(prefix="qat_evalcons_", dir=os.path.join(ROOT, "checkpoints"))
    try:
        vmap = D.find_vocab_map(os.path.join(ROOT, STUDENT))[1]
        D.save_best(tmp, model, tok, {"src": STUDENT, "test": "evalcons"}, vmap)
        best = os.path.join(tmp, "best")
        # eval scriptlerinin yolu: from_pretrained + load_qat_if_any
        m2 = AutoModelForCausalLM.from_pretrained(best, dtype=torch.float32)
        m2 = TQ.load_qat_if_any(m2, best).eval()
        with torch.no_grad():
            got = m2(input_ids=ids, attention_mask=att).logits
        d = (got - ref).abs().max().item()
        record("evalcons", "A", "logits_best_reload_vs_train_forward", f"{d:.3e}", d < 1e-4,
               f"fp32 CPU, {ids.shape[0]} val örneği, max|Δlogit| (eval yükleyicisi vs eğitimdeki kuantize forward)")
        gen = generate(m2, tok, texts, batch_size=8, max_new_tokens=48)
        same = sum(a == b for a, b in zip(gen, gen_ref))
        record("evalcons", "A", "greedy_outputs_equal", f"{same}/{len(gen)}", same == len(gen))
        # gölge ağırlıklarla (kuantizasyonsuz) forward: farkın büyüklüğü (kuantizasyon gerçekten etkili)
        with torch.no_grad():
            for _, m in TQ.bitlinears(model):
                m.prequantized, m.act_quant = True, "none"   # = düz fp gölge model
            shadow = model(input_ids=ids, attention_mask=att).logits
        record("evalcons", "A", "shadow_fp_vs_quantized_logit_diff", f"{(shadow - ref).abs().max().item():.3e}", True,
               "bilgi: gölge fp ağırlıklarla ölçülseydi ne kadar farklı olurdu")
        # yükleyicisiz (naif) yükleme: ağırlık ternary ama aktivasyon kuantizasyonu yok
        m3 = AutoModelForCausalLM.from_pretrained(best, dtype=torch.float32).eval()
        with torch.no_grad():
            naive = m3(input_ids=ids, attention_mask=att).logits
        record("evalcons", "A", "naive_load_without_hook_diff", f"{(naive - ref).abs().max().item():.3e}", True,
               "bilgi: load_qat_if_any çağrılmazsa (int8 aktivasyon yok) fark; eval scriptleri bu yüzden hook çağırır")
        # dışa aktarma: tamsayı matris * ölçek == kaydedilen (kuantize) ağırlık, == eğitimdeki W_q
        info = TQ.export_ternary(best, os.path.join(tmp, "tern.safetensors"))
        from safetensors.torch import load_file
        tens = load_file(os.path.join(tmp, "tern.safetensors"))
        ok = True
        for name, m in TQ.bitlinears(m2):
            t, s = tens[name + ".t"], tens[name + ".s"]
            ok &= t.dtype == torch.int8 and set(t.unique().tolist()) <= {-1, 0, 1}
            ok &= torch.equal(t.float() * s[:, None], m.weight.detach())
        wq_train = dict(TQ.bitlinears(model))
        ok_tr = all(torch.equal(tens[n + ".t"].float() * tens[n + ".s"][:, None],
                                TQ.ternarize(wq_train[n].weight.detach().float(), "row")[0]
                                * TQ.ternarize(wq_train[n].weight.detach().float(), "row")[1])
                    for n in wq_train)
        record("evalcons", "A", "export_int8_times_scale_exact", f"{info['n_linear']} lineer", ok and ok_tr,
               f"t∈{{-1,0,1}} int8, t*s == best/ ağırlığı == eğitimdeki W_q (bit-bit); sıfır oranı {info['zero_frac']:.4f}")
        # PTQ yolu: make_ptq klasörü, eval yükleyicisiyle == bellekte apply_ternary
        ptq = TQ.make_ptq(os.path.join(ROOT, STUDENT), os.path.join(tmp, "ptq"))
        a = AutoModelForCausalLM.from_pretrained(ptq, dtype=torch.float32)
        a = TQ.load_qat_if_any(a, ptq).eval()
        b, _ = _load(STUDENT)
        TQ.apply_ternary(b, "row", "int8")
        b.eval()
        with torch.no_grad():
            dd = (a(input_ids=ids, attention_mask=att).logits - b(input_ids=ids, attention_mask=att).logits).abs().max().item()
        record("evalcons", "A", "ptq_dir_reload_vs_inmemory", f"{dd:.3e}", dd < 1e-4)
    finally:
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["values", "ste", "resume", "evalcons", "all"])
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=4)
    ap.add_argument("--ramp", type=int, default=0)
    ap.add_argument("--ste_steps", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    tests = ["values", "ste", "evalcons", "resume"] if args.test == "all" else [args.test]
    for t in tests:
        print(f"== {t}", flush=True)
        globals()[f"test_{t}"](args)


if __name__ == "__main__":
    main()
