"""Final QAT modellerinin (Hat A ve Hat B) eğitim hiperparametrelerini CSV'ye döker.

Çıktı: results/hparams_final.csv
Kullanım:
    python eval/hparams_final.py
"""
import argparse
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_TARGETS = [
    ("QA4_v8k_L24_e16", os.path.join(ROOT, "checkpoints", "qat_v4", "QA4_v8k_L24_e16", "best")),
    ("QB_v8k_L24_1B_ramp", os.path.join(ROOT, "checkpoints", "qat_v4", "QB_v8k_L24_1B_ramp", "best")),
]

COLUMNS = [
    "model_name",
    "line",
    "ckpt_dir",
    "student",
    "teacher",
    "lr",
    "epochs",
    "max_tokens",
    "max_steps",
    "best_step",
    "batch_size",
    "grad_accum",
    "effective_batch_size",
    "seq_len",
    "max_len",
    "chunk",
    "alpha",
    "temperature",
    "qat_ramp_steps",
    "patience",
    "warmup",
    "weight_decay",
    "amp",
    "train_data",
    "val_data",
    "stream_data",
    "best_metric",
    "metric_name",
    "qat_format",
    "qat_scale",
    "act_quant",
    "n_linear",
    "source_files",
]


def extract_row(name: str, ckpt_dir: str):
    """Tek bir checkpoint klasöründen distill_meta.json ve varsa qat_config.json okur."""
    meta_path = os.path.join(ckpt_dir, "distill_meta.json")
    if not os.path.isfile(meta_path):
        print(f"[ATLANDI] {name}: distill_meta.json bulunamadı ({meta_path})")
        return None

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    args = meta.get("args", {})

    sources = [os.path.relpath(meta_path, ROOT).replace("\\", "/")]
    qat_cfg = {}
    qat_path = os.path.join(ckpt_dir, "qat_config.json")
    if os.path.isfile(qat_path):
        with open(qat_path, encoding="utf-8") as f:
            qat_cfg = json.load(f)
        sources.append(os.path.relpath(qat_path, ROOT).replace("\\", "/"))

    bs = args.get("batch_size")
    ga = args.get("grad_accum", 1)
    eff_bs = bs * ga if bs is not None and ga is not None else ""

    line = meta.get("line", args.get("line", ""))

    max_tok = args.get("max_tokens")
    if isinstance(max_tok, float) and max_tok.is_integer():
        max_tok = int(max_tok)
    epochs = args.get("epochs")
    if isinstance(epochs, float) and epochs.is_integer():
        epochs = int(epochs)

    if line == "A":
        epochs_val = epochs if epochs is not None else ""
        max_tokens_val = "n/a"
        seq_len_val = "n/a"
        max_len_val = args.get("max_len", "")
        train_data_val = args.get("train", "")
        val_data_val = args.get("val", "")
        stream_data_val = "n/a"
        metric_name = "val_em, val_loss"
    elif line == "B":
        epochs_val = "n/a"
        max_tokens_val = max_tok if max_tok is not None else ""
        seq_len_val = args.get("seq_len", "")
        max_len_val = "n/a"
        train_data_val = "n/a"
        val_data_val = "n/a"
        stream_data_val = args.get("stream", "")
        val_bpb_tokens = args.get("val_bpb_tokens", 65536)
        val_ctx = args.get("val_ctx", 1024)
        metric_name = f"val_bpb (WikiText-2 valid {val_bpb_tokens} token, val_ctx {val_ctx})"
    else:
        epochs_val = epochs if epochs is not None else ""
        max_tokens_val = max_tok if max_tok is not None else ""
        seq_len_val = args.get("seq_len", "")
        max_len_val = args.get("max_len", "")
        train_data_val = args.get("train", "")
        val_data_val = args.get("val", "")
        stream_data_val = args.get("stream", "")
        metric_name = ""

    return {
        "model_name": name,
        "line": line,
        "ckpt_dir": os.path.relpath(ckpt_dir, ROOT).replace("\\", "/"),
        "student": meta.get("src", args.get("student", "")),
        "teacher": meta.get("teacher", args.get("teacher", "")),
        "lr": args.get("lr", ""),
        "epochs": epochs_val,
        "max_tokens": max_tokens_val,
        "max_steps": args.get("max_steps", ""),
        "best_step": meta.get("step", ""),
        "batch_size": bs if bs is not None else "",
        "grad_accum": ga if ga is not None else "",
        "effective_batch_size": eff_bs,
        "seq_len": seq_len_val,
        "max_len": max_len_val,
        "chunk": args.get("chunk", ""),
        "alpha": args.get("alpha", ""),
        "temperature": args.get("temperature", ""),
        "qat_ramp_steps": args.get("qat_ramp_steps", ""),
        "patience": args.get("patience", ""),
        "warmup": args.get("warmup", ""),
        "weight_decay": args.get("weight_decay", ""),
        "amp": args.get("amp", ""),
        "train_data": train_data_val,
        "val_data": val_data_val,
        "stream_data": stream_data_val,
        "best_metric": json.dumps(meta.get("metric", "")),
        "metric_name": metric_name,
        "qat_format": qat_cfg.get("format", args.get("student_transform", "")),
        "qat_scale": qat_cfg.get("scale", args.get("ternary_scale", "")),
        "act_quant": qat_cfg.get("act_quant", args.get("act_quant", "")),
        "n_linear": qat_cfg.get("n_linear", ""),
        "source_files": "; ".join(sources),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "hparams_final.csv"))
    args = ap.parse_args()

    rows = []
    for name, ckpt_dir in DEFAULT_TARGETS:
        row = extract_row(name, ckpt_dir)
        if row is not None:
            rows.append(row)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} satır yazıldı -> {args.out}")


if __name__ == "__main__":
    main()
