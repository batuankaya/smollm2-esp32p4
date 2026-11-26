"""Katman budama: Block Influence (BI) skoru ile en az etkili k katmani silme.

Ornek:
    # Hat A (komut modeli), kalibrasyon = komut egitim verisi (sohbet sablonlu)
    python train/prune.py --src checkpoints/sft/smol135 --calib commands --k 6 --strategy bi
    # Hat B (base), kalibrasyon = WikiText-2 TRAIN
    python train/prune.py --src HuggingFaceTB/SmolLM2-135M --calib wikitext --k 6 --strategy bi

Cikti: checkpoints/pruned/<ad>_L<kalan>[_<strateji>]/ (+ prune_meta.json)
       results/bi_scores.csv'ye (model, katman, BI) satirlari (--bi_csv).

=====================================================================
BLOCK INFLUENCE (ShortGPT, Men et al. 2024)
=====================================================================
Transformer blogu residual bicimindedir: h_out = h_in + Attn(.) + MLP(.).
Blok gizli durumu ne kadar degistiriyorsa o kadar onemlidir. Olcu:
    BI_i = 1 - E_token[ cos(h_in_i, h_out_i) ]
h_in_i: i. katmana giren, h_out_i: ondan cikan gizli durum (token basina vektor,
boyut 576). cos ~ 1 ise blok girdiyi neredeyse degistirmiyor -> BI ~ 0 -> silmek
ucuz. Ortalama, kalibrasyon verisindeki tum (padding olmayan) tokenlar uzerinden.
BI orijinal modelde TEK SEFERDE hesaplanir (iteratif degil); en dusuk k katman silinir.
Not: h_in/h_out katmanin ham girisi/cikisi (forward hook); HF'nin hidden_states
listesinin son elemani final norm'dan gectigi icin hook kullaniyoruz.

Silme: model.model.layers'dan secilen indeksler cikarilir, kalan katmanlarin
self_attn.layer_idx'i 0..n-1 yeniden numaralanir (KV cache indeksi icin sart),
config.num_hidden_layers (ve varsa layer_types) guncellenir.
Karsilastirma stratejileri: last (son k katman), random (--seed ile rastgele k).
"""
import argparse
import csv
import json
import os
import random
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = "Convert the command to JSON."
IM_END = "<|im_end|>"


def commands_calib(tok, n, seed, path=None):
    """Egitim verisinden n ornek: sohbet sablonu (prompt + cevap + <|im_end|>)."""
    with open(path or os.path.join(ROOT, "data/commands/train.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    random.Random(seed).shuffle(rows)
    seqs = []
    for r in rows[:n]:
        p = (f"<|im_start|>system\n{SYSTEM}{IM_END}\n<|im_start|>user\n{r['text']}{IM_END}\n"
             f"<|im_start|>assistant\n")
        ids = tok(p, add_special_tokens=False).input_ids + \
            tok(r["json"] + IM_END, add_special_tokens=False).input_ids
        seqs.append(ids)
    return seqs


def wikitext_calib(tok, n_seq, seq_len):
    """WikiText-2 TRAIN'den ardisik n_seq x seq_len token."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n".join(ds["text"][:20000]), add_special_tokens=False).input_ids
    assert len(ids) >= n_seq * seq_len
    return [ids[i * seq_len:(i + 1) * seq_len] for i in range(n_seq)]


@torch.no_grad()
def block_influence(model, seqs, pad_id, device, bs=16):
    layers = model.model.layers
    L = len(layers)
    cos_sum = torch.zeros(L, dtype=torch.float64)
    count = 0
    cur = {}
    hooks = []
    for i, layer in enumerate(layers):
        def hook(mod, args, kwargs, out, i=i):
            h_in = args[0] if args else kwargs["hidden_states"]
            h_out = out[0] if isinstance(out, tuple) else out
            # token basina kosinus, [B, T]; padding tokenlari maskelenir
            cos = torch.nn.functional.cosine_similarity(h_in.float(), h_out.float(), dim=-1)
            cos_sum[i] += (cos * cur["mask"]).sum().item()
        hooks.append(layer.register_forward_hook(hook, with_kwargs=True))
    for b in range(0, len(seqs), bs):
        chunk = seqs[b:b + bs]
        T = max(len(s) for s in chunk)
        ids = torch.tensor([s + [pad_id] * (T - len(s)) for s in chunk], device=device)
        mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in chunk], device=device)
        cur["mask"] = mask.float()
        model(input_ids=ids, attention_mask=mask)  # sag pad: gercek tokenlar etkilenmez
        count += int(mask.sum().item())
    for h in hooks:
        h.remove()
    return (1.0 - cos_sum / count).tolist(), count


def remove_layers(model, drop):
    drop = set(drop)
    keep = [i for i in range(len(model.model.layers)) if i not in drop]
    model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
    for new_i, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = new_i      # KV cache icin yeniden numara
    model.config.num_hidden_layers = len(keep)
    lt = getattr(model.config, "layer_types", None)
    if lt:
        model.config.layer_types = [lt[i] for i in keep]
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--calib", choices=["commands", "wikitext"], required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--calib_data", default=os.path.join(ROOT, "data/commands/train.jsonl"),
                    help="--calib commands icin egitim jsonl'i (test seti verilmez)")
    ap.add_argument("--strategy", choices=["bi", "last", "random"], default="bi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_calib", type=int, default=None, help="commands: 256; wikitext: 64")
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bi_csv", default=os.path.join(ROOT, "results/bi_scores.csv"))
    ap.add_argument("--out_root", default=os.path.join(ROOT, "checkpoints/pruned"))
    ap.add_argument("--name", default=None, help="BI csv'sindeki model adi / cikti oneki")
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()

    name = args.name or os.path.basename(os.path.normpath(args.src))
    tok = AutoTokenizer.from_pretrained(args.src)
    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.float32)
    model.to(args.device).eval()
    L = model.config.num_hidden_layers
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    if args.calib == "commands":
        seqs = commands_calib(tok, args.n_calib or 256, args.seed, args.calib_data)
    else:
        seqs = wikitext_calib(tok, args.n_calib or 64, args.seq_len)
    bi, n_tok = block_influence(model, seqs, pad, args.device)
    print(f"kalibrasyon: {len(seqs)} dizi, {n_tok} token")
    for i, v in enumerate(bi):
        print(f"  katman {i:2d}  BI={v:.5f}")

    if args.strategy == "bi":
        drop = sorted(sorted(range(L), key=lambda i: bi[i])[:args.k])
    elif args.strategy == "last":
        drop = list(range(L - args.k, L))
    else:
        drop = sorted(random.Random(args.seed).sample(range(L), args.k))
    print("silinen katmanlar:", drop)

    # BI skorlarini CSV'ye yaz (model basina bir kez)
    done = False
    if os.path.exists(args.bi_csv):
        with open(args.bi_csv, encoding="utf-8") as f:
            done = any(r["model"] == name for r in csv.DictReader(f))
    if not done:
        new = not os.path.exists(args.bi_csv)
        with open(args.bi_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["model", "calib", "n_tokens", "layer", "BI"])
            for i, v in enumerate(bi):
                w.writerow([name, args.calib, n_tok, i, f"{v:.6f}"])

    keep = remove_layers(model, drop)
    n_params = sum(p.numel() for p in model.parameters())
    out = f"{name}_L{len(keep)}" + ("" if args.strategy == "bi" else f"_{args.strategy}")
    out_dir = os.path.join(args.out_root, out)
    meta = {"src": args.src, "name": name, "calib": args.calib,
            "calib_data": args.calib_data if args.calib == "commands" else "", "calib_n_seq": len(seqs),
            "calib_n_tokens": n_tok, "strategy": args.strategy, "seed": args.seed,
            "k": args.k, "dropped": drop, "kept": keep, "n_params": n_params,
            "bi": bi, "timestamp": datetime.now().isoformat(timespec="seconds")}
    if not args.no_save:
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        with open(os.path.join(out_dir, "prune_meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print("->", out_dir)
    print("n_params:", n_params)


if __name__ == "__main__":
    main()
