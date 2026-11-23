"""Katman katman parametre dökümü (SmolLM2-135M-Instruct ve 360M-Instruct).

Çıktı: results/param_breakdown.csv
Her satır modeldeki bir ağırlık tensörüdür. Bağlı (tied) ağırlıklar iki kez sayılmaz:
lm_head.weight, embed_tokens.weight ile aynı belleği paylaşıyorsa lm_head satırı
tied=True ve num_params=0 olarak yazılır (shape yine gösterilir).

Kullanım:
    python eval/param_breakdown.py
"""
import argparse
import csv
import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM

MODELS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def kind_of(module: str) -> str:
    if "embed_tokens" in module:
        return "embedding"
    if "lm_head" in module:
        return "head"
    if "norm" in module:
        return "norm"
    if "self_attn" in module:
        return "attn"
    if "mlp" in module:
        return "mlp"
    return "other"


def clean_name(name: str) -> str:
    # "model.layers.3.self_attn.q_proj.weight" -> "layers.3.self_attn.q_proj"
    if name.startswith("model."):
        name = name[len("model."):]
    if name.endswith(".weight"):
        name = name[: -len(".weight")]
    return name


def expected_total(cfg) -> int:
    """Config'ten beklenen parametre sayısı (bias yok, Llama mimarisi). Çapraz kontrol için."""
    h, i, L, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers, cfg.vocab_size
    hd = getattr(cfg, "head_dim", None) or h // cfg.num_attention_heads
    q = h * cfg.num_attention_heads * hd
    kv = 2 * h * cfg.num_key_value_heads * hd
    o = cfg.num_attention_heads * hd * h
    mlp = 3 * h * i
    norms = 2 * h
    per_layer = q + kv + o + mlp + norms
    emb = V * h
    head = 0 if cfg.tie_word_embeddings else V * h
    return emb + L * per_layer + h + head


def breakdown(model_id: str):
    cfg = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    print(f"\n=== {model_id} ===")
    print(f"layers={cfg.num_hidden_layers} hidden={cfg.hidden_size} intermediate={cfg.intermediate_size} "
          f"heads={cfg.num_attention_heads} kv_heads={cfg.num_key_value_heads} head_dim={hd} "
          f"vocab={cfg.vocab_size} tie_word_embeddings={cfg.tie_word_embeddings}")

    rows = []
    seen = {}  # data_ptr -> ilk görülen modül adı
    for name, p in model.named_parameters(remove_duplicate=False):
        mod = clean_name(name)
        ptr = p.data_ptr()
        tied = ptr in seen
        rows.append({
            "model": model_id.split("/")[-1],
            "module": mod,
            "kind": kind_of(mod),
            "shape": "x".join(str(s) for s in p.shape),
            "num_params": 0 if tied else p.numel(),
            "tied": tied,
            "tied_to": seen[ptr] if tied else "",
        })
        if not tied:
            seen[ptr] = mod

    # lm_head named_parameters'ta hiç görünmediyse (bazı sürümler) yine de açıkça ekle
    if not any(r["module"] == "lm_head" for r in rows):
        w = model.get_output_embeddings().weight
        tied = w.data_ptr() == model.get_input_embeddings().weight.data_ptr()
        rows.append({
            "model": model_id.split("/")[-1], "module": "lm_head", "kind": "head",
            "shape": "x".join(str(s) for s in w.shape),
            "num_params": 0 if tied else w.numel(), "tied": tied,
            "tied_to": "embed_tokens" if tied else "",
        })

    total = sum(r["num_params"] for r in rows)
    torch_unique = sum(p.numel() for p in model.parameters())
    exp = expected_total(cfg)
    assert total == torch_unique, (total, torch_unique)
    assert total == exp, (total, exp)

    emb = sum(r["num_params"] for r in rows if r["kind"] == "embedding")
    head = sum(r["num_params"] for r in rows if r["kind"] == "head")
    body = sum(r["num_params"] for r in rows if r["kind"] in ("attn", "mlp"))
    norm = sum(r["num_params"] for r in rows if r["kind"] == "norm")
    attn = sum(r["num_params"] for r in rows if r["kind"] == "attn")
    mlp = sum(r["num_params"] for r in rows if r["kind"] == "mlp")
    print(f"toplam (tekil) param   : {total:,}  (torch={torch_unique:,}, config formülü={exp:,})")
    print(f"embedding              : {emb:,}  ({100*emb/total:.2f}%)")
    print(f"lm_head (ayrı sayılan) : {head:,}")
    print(f"gövde (attn+mlp)       : {body:,}  ({100*body/total:.2f}%)  [attn={attn:,}, mlp={mlp:,}]")
    print(f"norm                   : {norm:,}  ({100*norm/total:.4f}%)")
    print(f"katman başına gövde    : {body // cfg.num_hidden_layers:,}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "param_breakdown.csv"))
    args = ap.parse_args()
    all_rows = []
    for m in MODELS:
        all_rows += breakdown(m)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n{len(all_rows)} satır yazıldı -> {args.out}")


if __name__ == "__main__":
    main()
