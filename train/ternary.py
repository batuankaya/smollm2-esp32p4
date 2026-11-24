"""Ternary (BitNet b1.58) quantization-aware training yardımcıları.

Kullanım:
  * Eğitim: train/distill.py --student_transform ternary [--ternary_scale row|tensor]
            [--act_quant int8|none] [--qat_ramp_steps N]
  * Değerlendirme: eval/eval_commands.py, eval/bpb.py, eval/eval_constrained.py modeli
    yükledikten sonra load_qat_if_any(model, klasör) çağırır; klasörde qat_config.json
    varsa kayıtlı ternary ağırlıklar + aktivasyon kuantizasyonu ile çalışılır.
  * PTQ (eğitimsiz ternary) checkpoint:
        python train/ternary.py ptq --src <fp HF klasörü> --out <klasör> [--scale row] [--act_quant int8]
  * Ternary dışa aktarma (C/ESP tarafı için tamsayı matrisler + ölçekler):
        python train/ternary.py export --model <qat best klasörü> --out <dosya.safetensors>

Ayrıntılı tasarım açıklaması: train/distill.py başındaki TASARIM 7 (QAT).

Kısaca:
  w_s  = mean(|W|)            (absmean; satır başı -> her çıkış kanalı için bir ölçek)
  T    = clamp(round(W / w_s), -1, 1)      ∈ {-1, 0, +1}
  W_q  = T · w_s
  x_s  = max(|x|) / 127       (token başı absmax)
  X_q  = clamp(round(x / x_s), -128, 127)  ∈ int8
  y    = (X_q · x_s) @ (T · w_s)ᵀ  =  x_s · w_s · (X_q @ Tᵀ)   <- C çekirdeği: tamsayı toplama + 1 çarpma
  STE  : ileri geçişte W_q, geri geçişte dL/dW := dL/dW_q   (W + (W_q - W).detach())
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ternary yapılan lineer katmanlar (LLaMA bloğu). Embedding ve (ona bağlı) lm_head HARİÇ.
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
QAT_CONFIG = "qat_config.json"
EPS = 1e-5


# ====================================================================== kuantizasyon fonksiyonları
def weight_scale(w: torch.Tensor, mode: str) -> torch.Tensor:
    """absmean ölçek. mode='row': her çıkış kanalı (W'nin satırı) için ayrı -> (out, 1);
    mode='tensor': tüm matris için tek ölçek -> (1, 1)."""
    a = w.abs()
    s = a.mean(dim=1, keepdim=True) if mode == "row" else a.mean().reshape(1, 1)
    return s.clamp(min=EPS)


def ternarize(w: torch.Tensor, mode: str):
    """-> (T, s): T ∈ {-1,0,1} (float tensörü), s ölçek. W_q = T * s."""
    s = weight_scale(w, mode)
    t = (w / s).round().clamp(-1, 1)
    return t, s


def act_quant_int8(x: torch.Tensor):
    """Token başı (son boyut üzerinde) absmax int8. -> (q, s): q ∈ [-128,127] tamsayı değerli, x ≈ q*s."""
    s = (x.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=EPS)
    q = (x / s).round().clamp(-128, 127)
    return q, s


def _ste(v, vq, lam=1.0):
    """Straight-through estimator: ileri geçişte değer vq, geri geçişte dL/dv := dL/dvq.
    BitNet makalesindeki yazım  v + (vq - v).detach()  ile matematiksel olarak aynı; ama
    fp32'de v + (vq - v) != vq olabilir (1 ulp). O küçük fark sonraki katmanın int8
    yuvarlamasında büyüyebilir, bu yüzden değeri TAM vq olan biçimi kullanıyoruz:
        vq.detach() + (v - v.detach())      # (v - v.detach()) tam 0, türevi 1
    lam < 1 (yumuşak geçiş, yalnızca eğitimde): ileri = v + lam·(vq - v)."""
    if lam >= 1.0:
        return vq.detach() + (v - v.detach())
    return v + lam * (vq - v).detach()


# ====================================================================== katman
class BitLinear(nn.Linear):
    """nn.Linear'ın yerine geçer; parametre adı (weight) ve şekli aynı -> state_dict,
    optimizer, resume ve HF kaydı değişmeden çalışır. self.weight = fp32 GÖLGE ağırlık.

    prequantized=True: ağırlık zaten T*s (best/ ya da PTQ klasöründen yüklendi);
    yeniden kuantize edilmez (absmean(T*s) != s olduğu için yeniden kuantize etmek
    ölçeği değiştirirdi), yalnızca aktivasyon kuantizasyonu uygulanır.
    lam: yumuşak geçiş katsayısı (yalnızca eğitim modunda; eval'de her zaman 1)."""

    def __init__(self, in_features, out_features, bias=False, scale_mode="row", act_quant="int8",
                 prequantized=False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.scale_mode, self.act_quant, self.prequantized = scale_mode, act_quant, prequantized
        self.lam = 1.0

    def quantized_weight(self) -> torch.Tensor:
        """Gerçek (kuantize) ağırlık W_q = T*s, fp32, gradyansız."""
        with torch.no_grad():
            if self.prequantized:
                return self.weight.detach().float()
            t, s = ternarize(self.weight.detach().float(), self.scale_mode)
            return t * s

    def forward(self, x):
        lam = self.lam if self.training else 1.0
        w = self.weight
        if not self.prequantized:
            t, s = ternarize(w.float(), self.scale_mode)
            wq = (t * s).to(w.dtype)
            w = _ste(w, wq, lam)
        if self.act_quant == "int8":
            q, s = act_quant_int8(x.float())
            x = _ste(x, (q * s).to(x.dtype), lam)
        return F.linear(x, w, self.bias)

    def extra_repr(self):
        return (super().extra_repr() + f", ternary(scale={self.scale_mode}, act={self.act_quant}, "
                f"prequantized={self.prequantized})")


# ====================================================================== model düzeyi
def _target_linears(model):
    """(ad, ebeveyn, alt_ad, modül) — yalnızca model.model.layers içindeki hedef lineerler."""
    out = []
    for name, mod in model.named_modules():
        for child_name, child in mod.named_children():
            if child_name in TARGETS and isinstance(child, nn.Linear) and ".layers." in f".{name}.":
                out.append((f"{name}.{child_name}", mod, child_name, child))
    return out


def apply_ternary(model, scale_mode="row", act_quant="int8", prequantized=False):
    """Hedef nn.Linear'ları BitLinear ile değiştirir. Aynı Parameter nesnesi taşınır
    (kopya yok), yani optimizer bu fonksiyondan SONRA kurulmalı (distill.py böyle yapar)."""
    assert scale_mode in ("row", "tensor") and act_quant in ("int8", "none")
    n = 0
    for full, parent, cname, lin in _target_linears(model):
        if isinstance(lin, BitLinear):
            continue
        bl = BitLinear(lin.in_features, lin.out_features, bias=lin.bias is not None,
                       scale_mode=scale_mode, act_quant=act_quant, prequantized=prequantized,
                       device="meta")
        bl.weight = lin.weight
        if lin.bias is not None:
            bl.bias = lin.bias
        bl.train(lin.training)
        setattr(parent, cname, bl)
        n += 1
    model.qat_config = {"format": "ternary_b158", "scale": scale_mode, "act_quant": act_quant,
                        "targets": list(TARGETS), "n_linear": n}
    return model


def bitlinears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, BitLinear)]


def set_lambda(model, lam):
    for _, m in bitlinears(model):
        m.lam = float(lam)


def quantized_state_dict(model):
    """state_dict, ama BitLinear ağırlıkları gölge yerine kuantize (T*s) değerleriyle."""
    sd = dict(model.state_dict())
    for name, m in bitlinears(model):
        sd[name + ".weight"] = m.quantized_weight().to(sd[name + ".weight"].dtype)
    return sd


def save_quantized(model, out_dir):
    """HF klasörüne kuantize ağırlıkları + qat_config.json yazar (tokenizer'ı çağıran yazar)."""
    model.save_pretrained(out_dir, state_dict=quantized_state_dict(model), safe_serialization=True)
    cfg = dict(model.qat_config, weights="quantized (T*s, fp32)")
    with open(os.path.join(out_dir, QAT_CONFIG), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)


def check_ternary_weights(model):
    """Her BitLinear ağırlığında, satırdaki (row) / matristeki (tensor) sıfır olmayan
    |w| değerleri tek bir sayı (ölçek) olmalı. -> (geçti mi, kontrol edilen katman sayısı)."""
    ok = True
    for _, m in bitlinears(model):
        a = m.quantized_weight().abs()
        mx = a.amax(dim=1, keepdim=True) if m.scale_mode == "row" else a.amax().reshape(1, 1)
        nz = a > 0
        ok &= bool((a[nz] == mx.expand_as(a)[nz]).all())
    return ok, len(bitlinears(model))


def load_qat_if_any(model, model_dir, log=print):
    """Değerlendirme yükleyicisi: <model_dir>/qat_config.json varsa modeli ternary
    (prequantized) BitLinear'larla sarar ve ağırlıkların gerçekten ternary olduğunu doğrular."""
    p = os.path.join(model_dir, QAT_CONFIG) if model_dir and os.path.isdir(model_dir) else ""
    if not p or not os.path.exists(p):
        return model
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    training = model.training
    apply_ternary(model, cfg["scale"], cfg["act_quant"], prequantized=True)
    model.train(training)
    ok, n = check_ternary_weights(model)
    if not ok:
        raise SystemExit(f"{p}: ağırlıklar ternary değil (T*s biçiminde değil)")
    log(f"[qat] {model_dir}: ternary model ({n} lineer, ölçek {cfg['scale']}, aktivasyon {cfg['act_quant']})")
    return model


# ====================================================================== dışa aktarma
def export_ternary(model_dir, out_path):
    """qat best/ (ya da PTQ) klasörü -> safetensors: her hedef lineer için
       <ad>.t  int8 (out, in) ∈ {-1,0,1}
       <ad>.s  float32 (out,) satır başı ya da (1,) tensör başı ölçek
    W_q = t * s[:, None] bire bir (doğrulanır). Metadata: qat_config."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM
    with open(os.path.join(model_dir, QAT_CONFIG), encoding="utf-8") as f:
        cfg = json.load(f)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    tensors, n_zero, n_all = {}, 0, 0
    for full, _, _, lin in _target_linears(model):
        w = lin.weight.detach().float()
        a = w.abs()
        s = a.amax(dim=1) if cfg["scale"] == "row" else a.amax().reshape(1)
        s = torch.where(s > 0, s, torch.ones_like(s))
        t = (w / s[:, None] if cfg["scale"] == "row" else w / s).round()
        assert set(t.unique().tolist()) <= {-1.0, 0.0, 1.0}, full
        recon = t * (s[:, None] if cfg["scale"] == "row" else s)
        assert torch.equal(recon, w), f"{full}: t*s != ağırlık"
        tensors[full + ".t"] = t.to(torch.int8).contiguous()
        tensors[full + ".s"] = s.contiguous()
        n_zero += int((t == 0).sum())
        n_all += t.numel()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(tensors, out_path, metadata={"qat_config": json.dumps(cfg), "src": model_dir})
    return {"n_linear": len(tensors) // 2, "n_weights": n_all, "zero_frac": n_zero / max(n_all, 1),
            "out": out_path}


def make_ptq(src, out, scale="row", act_quant="int8"):
    """Eğitimsiz ternary: fp modeli kuantize edip best/ ile aynı biçimde kaydeder."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    apply_ternary(model, scale, act_quant)
    shutil.rmtree(out, ignore_errors=True)
    save_quantized(model, out)
    AutoTokenizer.from_pretrained(src).save_pretrained(out)
    sys.path.insert(0, os.path.join(ROOT, "train"))
    from distill import find_vocab_map
    _, vmap = find_vocab_map(src)
    if vmap:
        shutil.copy(vmap, os.path.join(out, "vocab_map.json"))
    with open(os.path.join(out, "ptq_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"src": src, "scale": scale, "act_quant": act_quant}, f, indent=1)
    return out


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ptq", help="eğitimsiz ternary checkpoint üret")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scale", choices=["row", "tensor"], default="row")
    p.add_argument("--act_quant", choices=["int8", "none"], default="int8")
    e = sub.add_parser("export", help="ternary tamsayı matrisler + ölçekler (.safetensors)")
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "ptq":
        print("yazıldı:", make_ptq(a.src, a.out, a.scale, a.act_quant))
    else:
        print(json.dumps(export_ternary(a.model, a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
