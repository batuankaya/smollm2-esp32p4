"""Ternary (BitNet b1.58) quantization-aware training yardımcıları.

Kullanım:
  * Eğitim: train/distill.py --student_transform ternary [--ternary_scale row|tensor|group]
            [--ternary_group G] [--keep_int8_layers "0,23"] [--int8_lm_head]
            [--act_quant int8|none] [--qat_ramp_steps N]
  * Değerlendirme: eval/eval_commands.py, eval/bpb.py, eval/eval_constrained.py modeli
    yükledikten sonra load_qat_if_any(model, klasör) çağırır; klasörde qat_config.json
    varsa kayıtlı ternary ağırlıklar + aktivasyon kuantizasyonu ile çalışılır.
  * PTQ (eğitimsiz ternary) checkpoint:
        python train/ternary.py ptq --src <fp HF klasörü> --out <klasör> [--scale row|tensor|group]
            [--group G] [--keep_int8_layers "0,23"] [--act_quant int8]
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

Seçenekler (varsayılan kapalı; kapalıyken davranış öncekiyle bit-bit aynı):
  * Grup ölçeği (--ternary_scale group --ternary_group G): giriş boyutu boyunca ardışık G'lik
    gruplar, her (satır, grup) için ayrı absmean ölçek  w_s[i,g] = mean(|W[i, gG:(g+1)G]|).
    in % G != 0 ise son grup kısa (ör. 576 = 4·128 + 64); ölçek o grubun gerçek elemanlarıyla.
    C/ESP çekirdeği SABİT TOPLAMA SIRASI kullanır (runt.c ve firmware aynı; Python tamsayı
    referansı eval/test_ternary_kernel.py aynı sırayla fp32'de hesaplar):
        acc[i,g] = Σ_{j∈g} X_q[j]·T[i,j]                               (int32, tam)
        sum = 0;  g = 0,1,..,ng-1 sırasıyla:  sum = sum + (float)acc[i,g] · w_s[i,g]   (fp32)
        y_i = sum · x_s
    Python QAT forward'ı float F.linear'dır (C ile bit-bit aynı olması gerekmez).
  * Karışık hassasiyet (--keep_int8_layers "0,23"): bu bloklardaki 7 lineer ternary DEĞİL,
    satır başı absmax int8:  w_s = max|W_i|/127,  Q = clamp(round(W/w_s), -127, 127);
    aktivasyon yine token başı int8, STE aynı. C: y_i = (float)Σ_j X_q[j]·Q[i,j] · (x_s·w_s[i]).
  * --ternary_scale_fp16 (yalnızca group): grup ölçekleri forward'da fp16'ya yuvarlanır
    (fp16_round); export v4 bunları fp16 saklar (ölçek bloğu yarıya iner), C/ESP fp16->fp32 TAM
    dönüştürür -> eğitim ve cihaz aynı ölçeği görür.
  * --int8_lm_head: yalnızca BAĞLI OLMAYAN lm_head için (int8 sahte kuantizasyon, fp32 aktivasyon
    = C sınıflandırıcısı). SmolLM2'de tie_word_embeddings=True: lm_head = embedding, dışa
    aktarmada zaten int8 (satır başı) -> bu modellerde bayrak hata verir.
  int8 ölçeği W_q'dan birebir geri elde edilemeyebilir (q·s fp32 yuvarlaması), bu yüzden
  kayıtta qat_scales.safetensors'a da yazılır (export bunu kullanır).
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
QAT_SCALES = "qat_scales.safetensors"   # int8 katmanların satır ölçekleri (yalnızca varsa)
EPS = 1e-5


# ====================================================================== kuantizasyon fonksiyonları
def _group_view(a: torch.Tensor, group: int):
    """(out, in) -> ((out, ng, G) sıfır dolgulu görünüm, (ng,) grup başı gerçek eleman sayısı).
    ng = ceil(in / G); in % G != 0 ise son grup kısa (dolgu sıfırları toplamı değiştirmez)."""
    out_f, in_f = a.shape
    ng = -(-in_f // group)
    pad = ng * group - in_f
    ap = F.pad(a, (0, pad)) if pad else a
    cnt = torch.full((ng,), float(group), dtype=a.dtype, device=a.device)
    if pad:
        cnt[-1] = group - pad
    return ap.reshape(out_f, ng, group), cnt


def expand_group_scale(sg: torch.Tensor, group: int, in_f: int) -> torch.Tensor:
    """(out, ng) grup ölçeği -> (out, in): her sütun kendi grubunun ölçeği."""
    return sg.repeat_interleave(group, dim=1)[:, :in_f]


def group_scales(s_full: torch.Tensor, group: int) -> torch.Tensor:
    """(out, in) genişletilmiş grup ölçeği -> (out, ng) (her grubun ilk sütunu)."""
    return s_full[:, ::group].contiguous()


def fp16_round(s: torch.Tensor) -> torch.Tensor:
    """fp32 -> fp16 (en yakına, eşitlikte çifte) -> fp32. C/ESP'de fp16 -> fp32 dönüşümü TAM
    olduğu için çekirdeğin gördüğü ölçek bu değerle bit-bit aynı. EPS (1e-5) fp16'da alt-normal
    ama sıfır değil (~1.0014e-5)."""
    return s.to(torch.float16).to(s.dtype)


def weight_scale(w: torch.Tensor, mode: str, group: int = 0, fp16: bool = False) -> torch.Tensor:
    """absmean ölçek. mode='row': her çıkış kanalı (W'nin satırı) için ayrı -> (out, 1);
    mode='tensor': tüm matris için tek ölçek -> (1, 1);
    mode='group': her (satır, G'lik giriş grubu) için ayrı -> (out, in) (gruba yayılmış).
    fp16=True (yalnızca group): grup ölçekleri fp16'ya yuvarlanır (dışa aktarmada fp16 saklanır)."""
    a = w.abs()
    if mode == "group":
        ag, cnt = _group_view(a, group)
        sg = (ag.sum(dim=-1) / cnt).clamp(min=EPS)              # (out, ng)
        if fp16:
            sg = fp16_round(sg)
        return expand_group_scale(sg, group, a.shape[1])
    s = a.mean(dim=1, keepdim=True) if mode == "row" else a.mean().reshape(1, 1)
    return s.clamp(min=EPS)


def ternarize(w: torch.Tensor, mode: str, group: int = 0, fp16: bool = False):
    """-> (T, s): T ∈ {-1,0,1} (float tensörü), s ölçek. W_q = T * s."""
    s = weight_scale(w, mode, group, fp16)
    t = (w / s).round().clamp(-1, 1)
    return t, s


def int8_weight(w: torch.Tensor):
    """Karışık hassasiyet katmanı: satır başı absmax int8. -> (Q, s): Q ∈ [-127,127] tamsayı
    değerli float, s (out, 1). W_q = Q * s."""
    s = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=EPS)
    q = (w / s).round().clamp(-127, 127)
    return q, s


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
                 prequantized=False, device=None, dtype=None, group=0, weight_format="ternary",
                 scale_fp16=False):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.scale_mode, self.act_quant, self.prequantized = scale_mode, act_quant, prequantized
        self.group, self.weight_format = group, weight_format   # weight_format: ternary | int8
        self.scale_fp16 = scale_fp16   # grup ölçekleri fp16'ya yuvarlanır (dışa aktarma fp16 saklar)
        self.qscale = None   # prequantized int8: kayıtlı satır ölçeği (out, 1) (load_qat_if_any)
        self.lam = 1.0

    def _quant(self, w):
        """-> (T ya da Q, s);  W_q = T * s."""
        if self.weight_format == "int8":
            return int8_weight(w)
        return ternarize(w, self.scale_mode, self.group, self.scale_fp16)

    def quant_parts(self):
        """(tamsayı değerli matris, (out,in)'e yayınlanabilir ölçek), gradyansız. prequantized'da
        ağırlıktan geri elde edilir (ternary: grup/satır/matris max|w| = s; int8: kayıtlı qscale)."""
        with torch.no_grad():
            w = self.weight.detach().float()
            if not self.prequantized:
                return self._quant(w)
            if self.weight_format == "int8":
                s = self.qscale if self.qscale is not None else \
                    (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=EPS)
                return (w / s).round().clamp(-127, 127), s
            a = w.abs()
            if self.scale_mode == "group":
                sg = _group_view(a, self.group)[0].amax(dim=-1)
                s = expand_group_scale(torch.where(sg > 0, sg, torch.ones_like(sg)), self.group, a.shape[1])
            else:
                s = a.amax(dim=1, keepdim=True) if self.scale_mode == "row" else a.amax().reshape(1, 1)
                s = torch.where(s > 0, s, torch.ones_like(s))
            return (w / s).round(), s

    def quantized_weight(self) -> torch.Tensor:
        """Gerçek (kuantize) ağırlık W_q = T*s, fp32, gradyansız."""
        with torch.no_grad():
            if self.prequantized:
                return self.weight.detach().float()
            t, s = self._quant(self.weight.detach().float())
            return t * s

    def forward(self, x):
        lam = self.lam if self.training else 1.0
        w = self.weight
        if not self.prequantized:
            t, s = self._quant(w.float())
            wq = (t * s).to(w.dtype)
            w = _ste(w, wq, lam)
        if self.act_quant == "int8":
            q, s = act_quant_int8(x.float())
            x = _ste(x, (q * s).to(x.dtype), lam)
        return F.linear(x, w, self.bias)

    def extra_repr(self):
        if self.weight_format == "int8":
            return super().extra_repr() + f", int8(act={self.act_quant}, prequantized={self.prequantized})"
        g = f", group={self.group}" if self.scale_mode == "group" else ""
        return (super().extra_repr() + f", ternary(scale={self.scale_mode}{g}, act={self.act_quant}, "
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


def layer_index(full_name):
    """'model.layers.12.self_attn.q_proj' -> 12."""
    parts = full_name.split(".")
    return int(parts[parts.index("layers") + 1])


def parse_layer_list(s):
    """'0,23' / '' / [0, 23] -> sıralı tekil int listesi."""
    if isinstance(s, (list, tuple)):
        return sorted({int(x) for x in s})
    return sorted({int(x) for x in str(s).replace(" ", "").split(",") if x != ""})


def lm_head_tied(model):
    head, emb = model.get_output_embeddings(), model.get_input_embeddings()
    return bool(getattr(model.config, "tie_word_embeddings", False)) or \
        head.weight.data_ptr() == emb.weight.data_ptr()


def _wrap(parent, cname, lin, **kw):
    bl = BitLinear(lin.in_features, lin.out_features, bias=lin.bias is not None, device="meta", **kw)
    bl.weight = lin.weight
    if lin.bias is not None:
        bl.bias = lin.bias
    bl.train(lin.training)
    setattr(parent, cname, bl)
    return bl


def apply_ternary(model, scale_mode="row", act_quant="int8", prequantized=False, group=0,
                  int8_layers=(), int8_lm_head=False, scale_fp16=False):
    """Hedef nn.Linear'ları BitLinear ile değiştirir. Aynı Parameter nesnesi taşınır
    (kopya yok), yani optimizer bu fonksiyondan SONRA kurulmalı (distill.py böyle yapar).
    group: scale_mode='group' için G (16'nın katı: C çekirdeği 16 ağırlık = 4 bayt adımlar).
    int8_layers: bu bloklardaki lineerler ternary yerine satır başı int8 (karışık hassasiyet).
    int8_lm_head: bağlı olmayan lm_head'i int8 sahte kuantize et (fp32 aktivasyon).
    scale_fp16: grup ölçeklerini fp16'ya yuvarla (yalnızca group; export v4 fp16 saklar)."""
    assert scale_mode in ("row", "tensor", "group") and act_quant in ("int8", "none")
    if scale_mode == "group":
        if group <= 0 or group % 16:
            raise ValueError(f"--ternary_group {group}: 16'nın pozitif katı olmalı (ör. 64, 128)")
    elif group:
        raise ValueError(f"--ternary_group {group} yalnızca --ternary_scale group ile anlamlı "
                         f"(şu an --ternary_scale {scale_mode})")
    if scale_fp16 and scale_mode != "group":
        raise ValueError("--ternary_scale_fp16 yalnızca --ternary_scale group ile (grup ölçekleri)")
    int8_layers = parse_layer_list(int8_layers)
    n_layers = len(model.model.layers)
    bad = [i for i in int8_layers if not 0 <= i < n_layers]
    if bad:
        raise ValueError(f"--keep_int8_layers {bad}: model {n_layers} katmanlı")
    if int8_lm_head and lm_head_tied(model):
        raise ValueError("--int8_lm_head: lm_head embedding'e BAĞLI (tie_word_embeddings=True, SmolLM2); "
                         "export zaten embedding'i (= lm_head) satır başı int8 yazar, bayrak gereksiz")
    n = 0
    for full, parent, cname, lin in _target_linears(model):
        if isinstance(lin, BitLinear):
            continue
        if layer_index(full) in int8_layers:
            _wrap(parent, cname, lin, scale_mode="row", act_quant=act_quant, prequantized=prequantized,
                  weight_format="int8")
        else:
            _wrap(parent, cname, lin, scale_mode=scale_mode, act_quant=act_quant, prequantized=prequantized,
                  group=group, scale_fp16=scale_fp16)
        n += 1
    if int8_lm_head and not isinstance(model.lm_head, BitLinear):
        _wrap(model, "lm_head", model.lm_head, scale_mode="row", act_quant="none", prequantized=prequantized,
              weight_format="int8")
    model.qat_config = {"format": "ternary_b158", "scale": scale_mode, "act_quant": act_quant,
                        "targets": list(TARGETS), "n_linear": n}
    # yeni anahtarlar yalnızca seçenek açıksa (varsayılan qat_config.json öncekiyle aynı)
    if group:
        model.qat_config["group"] = group
    if scale_fp16:
        model.qat_config["scale_fp16"] = True
    if int8_layers:
        model.qat_config["int8_layers"] = int8_layers
    if int8_lm_head:
        model.qat_config["int8_lm_head"] = True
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
    i8 = {n + ".s": m.quant_parts()[1].reshape(-1).contiguous()
          for n, m in bitlinears(model) if m.weight_format == "int8"}
    if i8:   # int8 satır ölçekleri (W_q = Q*s'den birebir geri elde edilemeyebilir)
        from safetensors.torch import save_file
        save_file(i8, os.path.join(out_dir, QAT_SCALES))


def check_ternary_weights(model):
    """Her BitLinear ağırlığında, satırdaki (row) / matristeki (tensor) sıfır olmayan
    |w| değerleri tek bir sayı (ölçek) olmalı. -> (geçti mi, kontrol edilen katman sayısı).
    group: her (satır, grup) için aynı kural; int8: W == Q*s birebir, Q ∈ [-127,127] tamsayı."""
    ok = True
    for _, m in bitlinears(model):
        if m.weight_format == "int8" or m.scale_mode == "group":
            q, s = m.quant_parts()
            lim = 127 if m.weight_format == "int8" else 1
            ok &= bool(q.abs().max() <= lim) and torch.equal(q * s, m.quantized_weight())
            continue
        a = m.quantized_weight().abs()
        mx = a.amax(dim=1, keepdim=True) if m.scale_mode == "row" else a.amax().reshape(1, 1)
        nz = a > 0
        ok &= bool((a[nz] == mx.expand_as(a)[nz]).all())
    return ok, len(bitlinears(model))


def qat_options(cfg):
    """qat_config sözlüğü -> apply_ternary anahtar argümanları (eski config'lerde varsayılanlar)."""
    return dict(group=int(cfg.get("group", 0)), int8_layers=cfg.get("int8_layers", []),
                int8_lm_head=bool(cfg.get("int8_lm_head", False)), scale_fp16=bool(cfg.get("scale_fp16", False)))


def load_qat_if_any(model, model_dir, log=print):
    """Değerlendirme yükleyicisi: <model_dir>/qat_config.json varsa modeli ternary
    (prequantized) BitLinear'larla sarar ve ağırlıkların gerçekten ternary olduğunu doğrular."""
    p = os.path.join(model_dir, QAT_CONFIG) if model_dir and os.path.isdir(model_dir) else ""
    if not p or not os.path.exists(p):
        return model
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    training = model.training
    opts = qat_options(cfg)
    apply_ternary(model, cfg["scale"], cfg["act_quant"], prequantized=True, **opts)
    model.train(training)
    sp = os.path.join(model_dir, QAT_SCALES)
    if os.path.exists(sp):
        from safetensors.torch import load_file
        sc = load_file(sp)
        for name, m in bitlinears(model):
            if m.weight_format == "int8":
                m.qscale = sc[name + ".s"].float().reshape(-1, 1)
    ok, n = check_ternary_weights(model)
    if not ok:
        raise SystemExit(f"{p}: ağırlıklar ternary değil (T*s biçiminde değil)")
    extra = ""
    if opts["group"]:
        extra += f", grup {opts['group']}" + (" (fp16 ölçek)" if opts["scale_fp16"] else "")
    if opts["int8_layers"]:
        extra += f", int8 katmanlar {opts['int8_layers']}"
    if opts["int8_lm_head"]:
        extra += ", int8 lm_head"
    log(f"[qat] {model_dir}: ternary model ({n} lineer, ölçek {cfg['scale']}, aktivasyon {cfg['act_quant']}{extra})")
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
    if any(qat_options(cfg).values()):
        return _export_mixed(model, model_dir, cfg, out_path)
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


def _export_mixed(model, model_dir, cfg, out_path):
    """export_ternary, grup ölçeği / int8 katman / int8 lm_head açıkken:
       <ad>.t int8 (out, in): ternary {-1,0,1} ya da int8 katmanda [-127,127]
       <ad>.s float32: satır (out,), matris (1,), grup (out, ng); int8 katmanda (out,)
       <ad>.fmt int8 (1,): 0 ternary, 1 int8.   Q*s == best/ ağırlığı birebir doğrulanır."""
    from safetensors.torch import save_file
    load_qat_if_any(model, model_dir, log=lambda *a: None)
    tensors, n_zero, n_all = {}, 0, 0
    for name, m in bitlinears(model):
        q, s = m.quant_parts()
        assert torch.equal(q * s, m.weight.detach().float()), f"{name}: Q*s != ağırlık"
        if m.weight_format == "int8":
            sv, fmt = s.reshape(-1), 1
        elif m.scale_mode == "group":
            sv, fmt = group_scales(s, m.group), 0
        else:
            sv, fmt = (s.reshape(-1) if m.scale_mode == "row" else s.reshape(1)), 0
        tensors[name + ".t"] = q.to(torch.int8).contiguous()
        tensors[name + ".s"] = sv.contiguous()
        tensors[name + ".fmt"] = torch.tensor([fmt], dtype=torch.int8)
        if fmt == 0:
            n_zero += int((q == 0).sum())
            n_all += q.numel()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_file(tensors, out_path, metadata={"qat_config": json.dumps(cfg), "src": model_dir})
    return {"n_linear": len(tensors) // 3, "n_weights_ternary": n_all, "zero_frac": n_zero / max(n_all, 1),
            "out": out_path}


def make_ptq(src, out, scale="row", act_quant="int8", group=0, int8_layers=(), int8_lm_head=False,
             scale_fp16=False):
    """Eğitimsiz ternary: fp modeli kuantize edip best/ ile aynı biçimde kaydeder."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    apply_ternary(model, scale, act_quant, group=group, int8_layers=int8_layers, int8_lm_head=int8_lm_head,
                  scale_fp16=scale_fp16)
    shutil.rmtree(out, ignore_errors=True)
    save_quantized(model, out)
    AutoTokenizer.from_pretrained(src).save_pretrained(out)
    sys.path.insert(0, os.path.join(ROOT, "train"))
    from distill import find_vocab_map
    _, vmap = find_vocab_map(src)
    if vmap:
        shutil.copy(vmap, os.path.join(out, "vocab_map.json"))
    meta = {"src": src, "scale": scale, "act_quant": act_quant}
    meta.update({k: v for k, v in model.qat_config.items() if k in ("group", "scale_fp16", "int8_layers", "int8_lm_head")})
    with open(os.path.join(out, "ptq_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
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
    p.add_argument("--scale", choices=["row", "tensor", "group"], default="row")
    p.add_argument("--group", type=int, default=0, help="--scale group: G (16'nın katı; 64/128)")
    p.add_argument("--keep_int8_layers", default="", help='int8 kalacak bloklar, ör. "0,23"')
    p.add_argument("--int8_lm_head", action="store_true", help="yalnızca bağlı olmayan lm_head")
    p.add_argument("--scale_fp16", action="store_true", help="--scale group: grup ölçekleri fp16'ya yuvarlanır")
    p.add_argument("--act_quant", choices=["int8", "none"], default="int8")
    e = sub.add_parser("export", help="ternary tamsayı matrisler + ölçekler (.safetensors)")
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "ptq":
        try:
            print("yazıldı:", make_ptq(a.src, a.out, a.scale, a.act_quant, a.group, a.keep_int8_layers,
                                       a.int8_lm_head, a.scale_fp16))
        except ValueError as e:
            raise SystemExit(f"hata: {e}")
    else:
        print(json.dumps(export_ternary(a.model, a.out), ensure_ascii=False))


if __name__ == "__main__":
    main()
