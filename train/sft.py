"""Komut -> JSON SFT'si (tam ince ayar, saf PyTorch döngüsü).

Örnek (135M, deneme):
    python train/sft.py --model HuggingFaceTB/SmolLM2-135M-Instruct --out checkpoints/sft/smol135 \\
        --log logs/sft_135.log --max_steps 50

Tasarım
-------
* Her örnek sohbet şablonuna yerleştirilir (train/command_schema.md):
      PROMPT = <|im_start|>system\\nConvert the command to JSON.<|im_end|>\\n
               <|im_start|>user\\n{cümle}<|im_end|>\\n<|im_start|>assistant\\n
      CEVAP  = {json}<|im_end|>
  PROMPT ve CEVAP ayrı tokenize edilip uç uca eklenir (çıkarımda da prompt tek
  başına tokenize ediliyor -> eğitim ve çıkarımda sınırdaki token'lar aynı).
* Kayıp maskeleme: labels = [-100]*len(PROMPT) + CEVAP_ids. PyTorch'un
  cross_entropy'si -100 etiketli konumları yok sayar; yani model yalnızca
  JSON'u ve <|im_end|>'i üretmeyi öğrenir, kullanıcının cümlesini tahmin etmeye
  kapasite harcamaz. <|im_end|> öğretilir ki model JSON'dan sonra dursun.
  Konum t'deki logit t+1'deki token'ı tahmin eder (etiketler bir sola
  kaydırılır). Bellek için logitler yalnızca cevap konumlarında hesaplanır
  (answer_loss; model(labels=...) ile aynı kayıp).
* Batch'ler sağdan pad'lenir (pad konumlarının label'ı -100, attention 0).
* AdamW + lineer warmup + cosine azalma; fp32 ana ağırlıklar, ileri/geri geçiş
  bf16 autocast (12GB GPU'ya sığar, fp32 kadar kararlı).
* Her --eval_every adımda: val loss (tüm val ya da --val_max örnek) ve val'in
  ilk --val_em örneğinde (--select_val verilirse o dosyada) greedy exact-match (eval/eval_commands.py ile aynı
  üretim kodu). En iyi checkpoint (önce EM, eşitlikte düşük val loss)
  --out klasörüne safetensors + tokenizer olarak kaydedilir.
* Log satırları hem stdout'a hem --log dosyasına yazılır (satır satır flush);
  her log satırında süreç RAM'i ve tepe RAM (psutil) ile GPU tepe belleği var.
* DataLoader yok (num_workers=0 eşdeğeri): veri bir kez token id listesine
  çevrilip bellekte tutulur, batch'ler ana süreçte oluşturulur.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          get_cosine_schedule_with_warmup)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from eval_commands import IM_END, encode_prompt, evaluate  # noqa: E402


# ---------------------------------------------------------------- log
class Logger:
    def __init__(self, path):
        self.f = None
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


def ram_gb():
    """(şu anki, tepe) süreç RAM'i GB. Windows'ta peak_wset, Linux'ta ru_maxrss."""
    try:
        import psutil
        m = psutil.Process().memory_info()
        peak = getattr(m, "peak_wset", None)
        if peak is None:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return m.rss / 2**30, peak / 2**30
    except Exception:  # noqa: BLE001
        return float("nan"), float("nan")


def hms(s):
    s = int(s)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


# ---------------------------------------------------------------- veri
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def encode_example(tok, ex, max_len):
    """(input_ids, labels). Prompt token'ları -100 ile maskelenir."""
    p = encode_prompt(tok, ex["text"])
    a = tok(ex["json"] + IM_END, add_special_tokens=False).input_ids
    ids = p + a
    labels = [-100] * len(p) + a
    truncated = len(ids) > max_len
    return ids[:max_len], labels[:max_len], truncated


def collate(batch, pad_id):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, lab, att


def batches(data, bs, shuffle, rng):
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [data[j] for j in idx[i:i + bs]]


# ---------------------------------------------------------------- kayıp
def answer_loss(model, ids, lab, att, reduction="mean"):
    """Yalnızca cevap konumlarında logit hesaplayan CE kaybı.

    model(..., labels=lab) ile matematiksel olarak aynı sonucu verir, ama
    (B, L, 49152) boyutlu tam logit tensörünü oluşturmaz: önce gövdeden gizli
    durumları alır, kaydırılmış etiketi -100 olmayan (cevap) konumları seçer
    ve lm_head'i yalnızca onlara uygular. Prompt cevaptan uzun olduğu için
    bu, logit belleğini ~3 kat azaltır (12GB GPU'da önemli).
    """
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    h, tgt = h[:, :-1], lab[:, 1:]          # konum t, token t+1'i tahmin eder
    m = tgt != -100
    logits = model.lm_head(h[m]).float()    # (n_cevap_token, vocab)
    return torch.nn.functional.cross_entropy(logits, tgt[m], reduction=reduction), int(m.sum())


# ---------------------------------------------------------------- değerlendirme
@torch.no_grad()
def val_loss(model, data, bs, pad_id, device, use_bf16):
    """Token başına ortalama CE (yalnızca cevap token'ları)."""
    model.eval()
    tot, n = 0.0, 0
    for b in batches(data, bs, False, None):
        ids, lab, att = (t.to(device) for t in collate(b, pad_id))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss, k = answer_loss(model, ids, lab, att, reduction="sum")
        tot += loss.item()
        n += k
    model.train()
    return tot / max(n, 1)


def val_em(model, tok, examples, bs, use_bf16):
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        summary, _, _ = evaluate(model, tok, examples, batch_size=bs, max_new_tokens=64)
    model.train()
    return summary


# ---------------------------------------------------------------- ana
def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--train", default=os.path.join(ROOT, "data/commands/train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/commands/val.jsonl"))
    ap.add_argument("--out", required=True, help="checkpoints/sft/<ad>")
    ap.add_argument("--log", default="", help="logs/<ad>.log")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup oranı (toplam adımın)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--bf16", type=int, default=1, help="1: bf16 autocast (CUDA)")
    ap.add_argument("--max_steps", type=int, default=0, help=">0 ise bu kadar optimizer adımında dur (deneme)")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--val_max", type=int, default=1000, help="val loss için en çok örnek")
    ap.add_argument("--val_em", type=int, default=100, help="exact-match için val örnek sayısı")
    ap.add_argument("--select_val", default="",
                    help="boş değilse en iyi checkpoint / early stopping EM'i bu jsonl'in ilk --val_em "
                         "örneğinde ölçülür (ör. dağılım dışı dev_v3); val loss yine --val'de")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_save", action="store_true", help="checkpoint kaydetme (hız ölçümü)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: art arda bu kadar eval'de en iyi (val_em, val_loss) "
                         "iyileşmezse dur; 0 = kapalı")
    args = ap.parse_args()

    log = Logger(args.log)
    log("args " + json.dumps(vars(args), ensure_ascii=False))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device
    use_bf16 = bool(args.bf16) and device.startswith("cuda")

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids(IM_END)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.train()

    train_raw, val_raw = load_jsonl(args.train), load_jsonl(args.val)
    sel_raw = load_jsonl(args.select_val) if args.select_val else val_raw   # EM (seçim) kümesi
    train = [encode_example(tok, e, args.max_len) for e in train_raw]
    val = [encode_example(tok, e, args.max_len) for e in val_raw[:args.val_max]]
    n_trunc = sum(t for *_, t in train)
    train = [(x, y) for x, y, _ in train]
    val = [(x, y) for x, y, _ in val]
    lens = sorted(len(x) for x, _ in train)
    log(f"veri: train {len(train)} (kesilen {n_trunc}), val {len(val)}, "
        f"uzunluk medyan {lens[len(lens) // 2]} max {lens[-1]}, "
        f"cevap token/örnek {sum(sum(l != -100 for l in y) for _, y in train) / len(train):.1f}"
        + (f", seçim EM kümesi {args.select_val} ({min(args.val_em, len(sel_raw))})" if args.select_val else ""))

    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total = math.ceil(steps_per_epoch * args.epochs)
    if args.max_steps > 0:  # deneme: epoch sayısından bağımsız tam bu kadar adım
        total = args.max_steps
    warm = max(1, int(args.warmup * total))
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
                            fused=device.startswith("cuda"))
    sched = get_cosine_schedule_with_warmup(opt, warm, total)
    log(f"adım: {steps_per_epoch}/epoch, toplam {total}, warmup {warm}, "
        f"etkin batch {args.batch_size * args.grad_accum}, "
        f"param {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    best = (-1.0, float("inf"))  # (em, -) ; büyük em, küçük loss iyi
    step, micro, t0 = 0, 0, time.time()
    run_loss, run_tok, run_n = 0.0, 0, 0
    tok_seen = 0
    epoch = 0
    done = False
    bad_evals = 0  # early stopping: en iyi sonucun üstüne çıkılamayan ardışık eval sayısı

    def do_eval():
        """Eval yapar; en iyi sonuç iyileştiyse True döner."""
        nonlocal best
        te = time.time()
        vl = val_loss(model, val, args.batch_size, pad_id, device, use_bf16)
        s = val_em(model, tok, sel_raw[:args.val_em], args.batch_size, use_bf16)
        msg = (f"EVAL step {step} val_loss {vl:.4f} {'dev_em' if args.select_val else 'val_em'} {s['exact_match']:.3f} "
               f"json_valid {s['json_valid']:.3f} intent_acc {s['intent_acc']:.3f} "
               f"slot_f1 {fmt(s['slot_f1'])} (n={s['n']}, {time.time() - te:.1f}s)")
        key = (s["exact_match"], vl)
        improved = key[0] > best[0] or (key[0] == best[0] and key[1] < best[1])
        if improved:
            best = key
            if not args.no_save:
                os.makedirs(args.out, exist_ok=True)
                model.save_pretrained(args.out, safe_serialization=True)
                tok.save_pretrained(args.out)
                with open(os.path.join(args.out, "sft_meta.json"), "w", encoding="utf-8") as f:
                    json.dump({"step": step, "val_loss": vl, "val_em": s["exact_match"],
                               "em_set": args.select_val or args.val, "args": vars(args)}, f, indent=1, ensure_ascii=False)
            msg += "  * en iyi, kaydedildi" if not args.no_save else "  * en iyi"
        log(msg)
        return improved

    while not done:
        epoch += 1
        for b in batches(train, args.batch_size, True, rng):
            ids, lab, att = (t.to(device, non_blocking=True) for t in collate(b, pad_id))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss, ntok = answer_loss(model, ids, lab, att)
            (loss / args.grad_accum).backward()
            run_loss += loss.item()
            run_n += 1
            run_tok += ntok
            tok_seen += int(att.sum().item())
            micro += 1
            if micro % args.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.log_every == 0 or step == 1 or step == total:
                el = time.time() - t0
                eta = el / step * (total - step)
                log(f"step {step}/{total} ep {epoch} loss {run_loss / run_n:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} elapsed {hms(el)} eta {hms(eta)} "
                    f"{el / step:.3f}s/step {tok_seen / el:.0f} tok/s"
                    + (f" gpu_peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
                       if device.startswith("cuda") else "")
                    + " ram {:.2f}GB ram_peak {:.2f}GB".format(*ram_gb()))
                run_loss, run_n, run_tok = 0.0, 0, 0
            if step % args.eval_every == 0 or step == total:
                bad_evals = 0 if do_eval() else bad_evals + 1
                if args.patience > 0 and bad_evals >= args.patience:
                    log(f"early stopping: {bad_evals} eval boyunca iyileşme yok (step {step})")
                    done = True
                    break
            if step >= total:
                done = True
                break
        if args.max_steps <= 0 and epoch >= math.ceil(args.epochs):
            done = True

    log(f"bitti: {step} adım, {hms(time.time() - t0)}, en iyi {'dev_em' if args.select_val else 'val_em'} {best[0]:.3f} "
        f"val_loss {best[1]:.4f} -> {args.out}; ram_peak {ram_gb()[1]:.2f}GB"
        + (f", gpu_peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
           if device.startswith("cuda") else ""))


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else (v if v != "" else "-")


if __name__ == "__main__":
    main()
