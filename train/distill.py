"""Bilgi damıtma (knowledge distillation): öğretmen -> sıkıştırılmış öğrenci.

İki hat:
  A) komut -> JSON   : öğretmen checkpoints/sft/smol360, veri data/commands/*.jsonl
                       (sohbet şablonu, kayıp yalnızca cevap token'larında, sft.py gibi)
  B) görevsiz base   : öğretmen HuggingFaceTB/SmolLM2-360M, veri genel İngilizce metin
                       (smollm-corpus cosmopedia-v2 + fineweb-edu-dedup, akışla);
                       doğrulama WikiText-2 VALIDATION bpb (test seti yalnızca son ölçüm).

Örnekler (deneme, birkaç dakika):
    python train/distill.py --line A --student checkpoints/vocab16384/SmolLM2-135M-Instruct \\
        --teacher checkpoints/sft/smol360 --out checkpoints/distill/_tryA --max_steps 50
    python train/distill.py --line B --student checkpoints/vocab16384/SmolLM2-135M \\
        --teacher HuggingFaceTB/SmolLM2-360M --out checkpoints/distill/_tryB --max_steps 50
Kesintiden sonra AYNI komut + --resume (train/run_queue.py bunu otomatik yapar).

=====================================================================
TASARIM (sunum için)
=====================================================================
1) KAYIP
       L = α · T² · KL(p_öğretmen^T || p_öğrenci^T) + (1-α) · CE(öğrenci, etiket)
   p^T = softmax(logit / T). T>1 dağılımı yumuşatır: öğretmenin "ikinci, üçüncü
   tercihleri" (karanlık bilgi) görünür olur. KL'nin T'ye göre gradyanı 1/T²
   ölçeklendiği için T² ile çarpılır (Hinton 2015), böylece α'nın anlamı T'den
   bağımsız kalır. KL ve CE token başına ortalamadır (kayıp konumları üzerinde).

2) VOCAB YENİDEN NORMALİZASYONU (öğrencinin vocab'ı küçültülmüşse)
   Öğrencinin N (ör. 16384) token'ı var, öğretmenin 49152. vocab_reduce.py
   new2old[yeni_id] = eski_id eşlemesini yazdı. Öğretmenin olasılıklarından
   yalnızca öğrencide de VAR OLAN token'ları alırız:
       z_T  = teacher_logits[..., new2old]        # (.., N)  sütun seçimi
       p_T  = softmax(z_T / T)                    # N token üzerinde yeniden normalize
   Yani düşen ~33k token'ın olasılık kütlesi ATILIR ve kalan kütle 1'e
   ölçeklenir (softmax bunu kendiliğinden yapar). Neden önce softmax alıp sonra
   seçmiyoruz? O zaman p_T toplamı < 1 olur, KL bir olasılık dağılımına göre
   tanımlı olmaz ve öğrenci (toplamı 1 olan) var olmayan kütleyi asla
   eşleyemez. Önce seçip sonra normalize etmek = "öğretmen, öğrencinin
   vocab'ıyla koşullandırılmış" dağılım.
   Uygulamada logit sütunlarını seçmek ile lm_head ağırlığının SATIRLARINI
   seçmek aynıdır (logit = h · Wᵀ, sütun j = h · W[j]):
       teacher_logits[..., new2old] == h_T @ W_T[new2old].T
   Biz ikincisini yapıyoruz: 49152'lik logit tensörü hiç oluşmuyor (bellek, hız).
   kd_loss_reference() birebir "logit[..., new2old] -> softmax" yolunu izler;
   train/test_distill.py ikisinin aynı sonucu verdiğini doğrular.

3) TOKEN HİZALAMA
   KL token-token karşılaştırma ister: öğretmen ve öğrenci AYNI konumlarda AYNI
   token dizisini görmeli. Küçük vocab'lı tokenizer aynı metni farklı
   (daha çok parçaya) bölebilir: ör. " distillation" eskide tek token iken
   8k vocab'da " dist"+"ill"+"ation" olabilir. Öğretmene metni kendi
   tokenizer'ıyla verirsek diziler farklı uzunlukta olur, hizalanmaz.
   Çözüm: metni ÖĞRENCİ tokenizer'ıyla tokenize et, aynı id dizisini
   new2old ile öğretmen id'lerine çevirip öğretmene ver:
       ids_T = new2old[ids_S]
   Bu geçerlidir çünkü her yeni token eski vocab'da AYNI bayt dizisiyle vardır
   (check_vocab_alignment başlangıçta bunu token-token doğrular) ve öğretmen
   herhangi bir id dizisini işleyebilir (BPE'nin "kanonik" bölmesi olmasa da
   metin aynıdır; öğretmen ön-eğitimde de bu alt-parçaları görmüştür).
   Böylece konum t'de iki model aynı öneki görür ve aynı sonraki token'ı tahmin
   eder -> KL anlamlı. test_distill.py: decode_T(new2old[ids_S]) == metin.

4) BELLEK (12 GB)
   * Öğretmen bf16, eval(), requires_grad=False, torch.no_grad(): aktivasyon
     saklanmaz, ~0.7 GB.
   * Öğrenci fp32 ana ağırlık + AdamW (~2.2 GB) + bf16 autocast.
   * Logit'ler yalnızca kayıp konumlarında hesaplanır (hat A: cevap token'ları;
     prompt konumları hiç lm_head'e girmez).
   * Logit'ler parça parça (--chunk satır) hesaplanır ve her parça
     torch.utils.checkpoint ile sarılır: ileri geçişte parçanın logit'leri
     kayıp hesaplanır hesaplanmaz atılır, geri geçişte yeniden hesaplanır.
     Tepe bellek O(chunk × vocab), toplam konum sayısından bağımsız.

5) DAYANIKLILIK (gece kuyruğu için)
   * Her --save_every adımda (ve her eval'de) TAM durum: öğrenci ağırlıkları,
     optimizer, scheduler, GradScaler, RNG'ler (python/numpy/torch/cuda),
     adım, en iyi metrik, early-stopping sayacı, veri konumu (hat A: epoch +
     permütasyondaki konum; hat B: her kaynak için dosya/row-group/satır,
     karıştırma sayaçları ve paketleme tamponundaki artık token'lar).
   * Atomik yazma: state/step_XXXXXXX.pt.tmp -> flush + fsync -> os.replace.
     Yarım yazılmış dosya asla "step_*.pt" adını almaz. Son 2 durum tutulur;
     açılışta en yenisi yüklenemezse (bozuk) .corrupt diye kenara konur ve bir
     öncekine dönülür.
   * Log ve CSV satırları anında flush + fsync. Resume'da CSV'deki, geri
     dönülen adımdan sonraki satırlar silinir (çift satır kalmaz).
   * Veri sırası RNG zincirine değil (seed, epoch)'a bağlı: aynı konumdan aynı
     batch'ler gelir -> kesintisiz koşu ile kes+devam koşusu aynı sonuç verir.

6) GENİŞLETİLEBİLİRLİK (QAT)
   Öğrenci, kayıpta yalnızca student.model(...) (gövde) ve student.lm_head(...)
   üzerinden kullanılır. --student_transform ile kayıtlı bir dönüşüm modeli
   sarar/değiştirir (hafta 8: "ternary", aşağıda 7). Yeni dönüşüm:
   @register_transform("ad") ile bir fonksiyon ekle.

7) TERNARY QAT (hafta 8; kod: train/ternary.py, --student_transform ternary)
   Hedef: gövdedeki her lineer katman (q,k,v,o, gate,up,down) ağırlıkları yalnızca
   {-1, 0, +1} × ölçek olsun (log2(3) = 1.58 bit/ağırlık, BitNet b1.58).
   Embedding ve ona BAĞLI (tied) lm_head ternary yapılmaz (int8, dışa aktarmada).

   a) absmean ağırlık kuantizasyonu
        s = mean(|W|)                         (W'nin her SATIRI = her çıkış kanalı için)
        T = clamp(round(W / s), -1, 1)        ∈ {-1, 0, +1}
        W_q = T · s
      |W| ortalamanın yarısından küçük ağırlıklar 0 olur (sıfır oranı ~%30), büyükler
      ±s. Ortalama (max değil) kullanılır: max'a göre ölçeklemek çoğu ağırlığı 0'a
      yuvarlardı; tek bir aykırı değer ölçeği bozmaz.
      Ölçek SATIR başı (--ternary_scale row, varsayılan): her çıkış kanalının kendi
      ölçeği. Maliyet: matris başına out_features tane float (ör. 576×4 B = 2.3 KB,
      q_proj 576×576 ternary 2 bit/ağırlık paketle ~83 KB; ihmal edilebilir). C çekirdeğinde
      maliyet tensör başı ile AYNI: y_i = (s_i · x_s) · Σ_j T_ij · X_q,j  -> çıkış
      başına bir çarpma, ölçek yalnızca s yerine s[i]. Makaledeki tensör başı ölçek
      (--ternary_scale tensor) seçenek olarak duruyor; PTQ karşılaştırması
      results/qat.csv'de.

   b) STE (straight-through estimator) neden gerekli?
      round() basamak fonksiyonudur: türevi neredeyse her yerde 0. W_q = round(..)·s
      üzerinden geri yayılan gradyan W'ye hiç ulaşmaz -> ağırlıklar öğrenemez
      (test_qat.py ste: STE'siz gradyan tamamen 0). STE: ileri geçişte W_q kullan,
      geri geçişte kuantizasyonu birim fonksiyon say:  dL/dW := dL/dW_q.
      Kodda:  W_q.detach() + (W - W.detach())   (değeri tam W_q, türevi 1).
      (Makaledeki W + (W_q - W).detach() ile aynı; ama fp32'de W + (W_q - W) bazen
      W_q'dan 1 ulp farklı çıkar ve int8 aktivasyon yuvarlamasında büyür —
      eğitimdeki forward ile kaydedilen modelin forward'ı bit-bit aynı olsun diye.)

   c) Gölge (shadow) ağırlık
      Optimizer'ın gördüğü parametre fp32 W'dir; her forward'da W_q yeniden
      hesaplanır. Küçük güncellemeler W'de birikir; W bir yuvarlama eşiğini
      (±s/2) geçince W_q'da 0 <-> ±1 değişimi olur. Doğrudan T'yi güncelleseydik
      lr·grad gibi küçük adımlar hep aynı değere geri yuvarlanırdı.
      BitLinear nn.Linear'dan türer ve parametre adı yine "weight" -> state/
      (resume) gölge ağırlıkları + AdamW durumunu aynen saklar; resume bit-bit aynı.

   d) Aktivasyon kuantizasyonu (--act_quant int8, varsayılan)
      Her lineerin girdisi token başı absmax ile int8:
        x_s = max_j |x_j| / 127,  X_q = clamp(round(x / x_s), -128, 127)
      ESP çekirdeği int8 aktivasyon × ternary ağırlık olacak (iç döngüde yalnızca
      tamsayı toplama/çıkarma, çarpma yok). Eğitim bu yuvarlamayı görmezse model
      kartta görmediği bir gürültüyle karşılaşır; QAT bu gürültüye de uyum sağlar.
      Token başı: decode'da her adımda tek vektör kuantize edilir, ölçek başka
      token'lara bağlı değil -> batch/KV-cache üretimi ile birebir aynı sonuç.
      STE burada da kullanılır (x için). --act_quant none: yalnızca ağırlık.

   e) Yumuşak geçiş (--qat_ramp_steps N, varsayılan 0 = kapalı)
      İlk N adımda ileri = W + λ(W_q - W), λ: 0 -> 1 (aktivasyon için de).
      λ yalnızca adım sayısından türetilir (resume'da aynı). Varsayılan kapalı:
      zaten iyi eğitilmiş bir fp checkpoint'ten başlıyoruz ve eval (λ=1, gerçek
      ternary) ile eğitim (λ<1) arasında uyumsuzluk olur; rampa sırasında early
      stopping yanıltıcı sayar. Eval her zaman λ=1 kullanır.

   f) Kayıt ve değerlendirme: GERÇEK kuantize çıktı
      * state/: gölge fp32 ağırlıklar (resume için).
      * best/: gölge değil, W_q = T·s ağırlıkları (fp32 HF formatında) +
        qat_config.json. Düz from_pretrained bile ternary ağırlıkları yükler.
      * eval_commands.py, bpb.py, eval_constrained.py yükledikten sonra
        ternary.load_qat_if_any() çağırır: qat_config.json varsa BitLinear'ları
        "prequantized" kipte (ağırlık yeniden kuantize EDİLMEZ, absmean(T·s) != s)
        kurar, int8 aktivasyonu açar ve ağırlıkların gerçekten T·s olduğunu doğrular.
      * Eğitim içi eval de aynı kuantize forward'ı kullanır (BitLinear her zaman
        kuantize eder). test_qat.py evalcons: best/'dan yüklenen model ile
        eğitimdeki kuantize forward'ın logit'leri birebir aynı (fp32).
      * Tamsayı dışa aktarma: python train/ternary.py export --model <best> --out x.safetensors
        (<ad>.t int8 ∈{-1,0,1}, <ad>.s fp32 ölçek; t·s == best/ ağırlığı doğrulanır).

   g) Seçenekler (varsayılan kapalı; ayrıntı train/ternary.py başında):
      --ternary_scale group --ternary_group G : (satır, G'lik giriş grubu) başı absmean ölçek.
      --keep_int8_layers "0,23" : bu bloklar ternary değil satır başı absmax int8 (STE aynı).
      --int8_lm_head : yalnızca bağlı olmayan lm_head (SmolLM2'de bağlı -> hata).
      --ternary_scale_fp16 : grup ölçekleri forward'da fp16'ya yuvarlanır (export v4 fp16 saklar).
      --resume: kayıtlı durumdaki kuantizasyon argümanları (QUANT_ARGS) şimdikiyle aynı olmalı.
      Dışa aktarma: export_llama2c.py --version 4 (katman başı biçim + grup boyu başlıkta).
"""
from __future__ import annotations

import os

# cuBLAS'ın deterministik çalışabilmesi için CUDA başlamadan ayarlanmalı (zararsız).
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer,  # noqa: E402
                          get_cosine_schedule_with_warmup)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "eval"))
from sft import (collate, encode_example, fmt, hms, load_jsonl,  # noqa: E402
                 ram_gb, val_em, val_loss)
from bpb import sliding_window_nll  # noqa: E402

EOT_ID = 0  # <|endoftext|>: belge ayırıcı (her iki vocab'da id 0)


# ====================================================================== log
def _fsync(f):
    f.flush()
    try:
        os.fsync(f.fileno())
    except OSError:
        pass


class Logger:
    """sft.py Logger'ı ile aynı biçim; her satır flush + fsync (elektrik kesintisi)."""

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
            _fsync(self.f)


CSV_FIELDS = ["kind", "step", "epoch", "loss", "kl", "ce", "lr", "s_per_step", "tok_per_s",
              "tokens_seen", "train_time_s", "gpu_peak_gb", "ram_peak_gb",
              "val_loss", "val_em", "val_bpb", "best", "time"]


class CsvLog:
    def __init__(self, path):
        self.path = path

    def truncate_after(self, step):
        """Resume: geri dönülen adımdan sonra yazılmış satırları sil (atomik)."""
        if not os.path.exists(self.path):
            return 0
        with open(self.path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows if r.get("step") and int(r["step"]) <= step]
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
            _fsync(f)
        _replace(tmp, self.path)
        return len(rows) - len(keep)

    def write(self, row):
        new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
        row = dict(row, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
            _fsync(f)


def _replace(src, dst, tries=20):
    """os.replace; Windows'ta dosyayı anlık tutan süreç (OneDrive, antivirüs) varsa yeniden dene."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.5)


# ====================================================================== vocab eşleme
def find_vocab_map(model_dir, explicit=""):
    """new2old listesini bulur. Sıra: --vocab_map; <öğrenci>/vocab_map.json;
    prune_meta.json / distill_meta.json içindeki 'src' zinciri (budanmış ya da
    distill edilmiş bir vocab modeli). Bulunamazsa None (vocab küçültülmemiş)."""
    if explicit:
        with open(explicit, encoding="utf-8") as f:
            return json.load(f)["new2old"], explicit
    d, seen = model_dir, set()
    while d and os.path.isdir(d) and d not in seen:
        seen.add(d)
        p = os.path.join(d, "vocab_map.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f)["new2old"], p
        nxt = None
        for meta in ("prune_meta.json", "distill_meta.json"):
            mp = os.path.join(d, meta)
            if os.path.exists(mp):
                with open(mp, encoding="utf-8") as f:
                    src = json.load(f).get("src", "")
                cand = src if os.path.isabs(src) else os.path.join(ROOT, src)
                if os.path.isdir(cand):
                    nxt = cand
                    break
        d = nxt
    return None, ""


def check_vocab_alignment(stok, ttok, new2old):
    """Her öğrenci token'ı öğretmende new2old[i] id'sinde AYNI string (bayt dizisi)
    olmalı; yoksa ids_T = new2old[ids_S] hizalaması yanlış olur."""
    s = stok.convert_ids_to_tokens(list(range(len(new2old))))
    t = ttok.convert_ids_to_tokens(list(new2old))
    bad = [i for i, (a, b) in enumerate(zip(s, t)) if a != b]
    if bad:
        raise SystemExit(f"vocab eşleme tutarsız: {len(bad)} token farklı, ilk: "
                         f"{[(i, s[i], t[i]) for i in bad[:5]]}")
    return len(new2old)


# ====================================================================== öğrenci dönüşümleri (QAT kancası)
STUDENT_TRANSFORMS = {}


def register_transform(name):
    def deco(fn):
        STUDENT_TRANSFORMS[name] = fn
        return fn
    return deco


@register_transform("none")
def _identity(model, args):
    return model


@register_transform("ternary")
def _ternary(model, args):
    """Hafta 8 QAT: gövdedeki q/k/v/o/gate/up/down nn.Linear -> BitLinear (absmean + STE,
    train/ternary.py). Embedding ve bağlı lm_head dokunulmaz (int8, dışa aktarmada)."""
    import ternary
    try:
        return ternary.apply_ternary(model, scale_mode=getattr(args, "ternary_scale", "row"),
                                     act_quant=getattr(args, "act_quant", "int8"),
                                     group=getattr(args, "ternary_group", 0),
                                     int8_layers=getattr(args, "keep_int8_layers", ""),
                                     int8_lm_head=getattr(args, "int8_lm_head", False),
                                     scale_fp16=getattr(args, "ternary_scale_fp16", False))
    except ValueError as e:
        raise SystemExit(str(e))


# ====================================================================== kayıp
def _kd_chunk(hs, ht, tgt, w_t, T, head_s):
    """Bir parça konum için (KL toplamı, CE toplamı).

    hs: öğrenci gizli durumları (n, d_S)    ht: öğretmen gizli durumları (n, d_T)
    w_t: öğretmen lm_head ağırlığının new2old SATIRLARI (N, d_T)
         -> ht @ w_t.T == teacher_logits[..., new2old]  (bkz. TASARIM 2)
    """
    zs = head_s(hs).float()                               # (n, N) öğrenci logit'leri
    with torch.no_grad():
        zt = (ht @ w_t.t()).float()                       # (n, N) seçilmiş öğretmen logit'leri
        logp_t = F.log_softmax(zt / T, dim=-1)            # N üzerinde YENİDEN NORMALİZE
        p_t = logp_t.exp()
    logp_s = F.log_softmax(zs / T, dim=-1)
    kl = (p_t * (logp_t - logp_s)).sum()                  # Σ_konum KL(p_T || p_S)
    ce = F.cross_entropy(zs, tgt, reduction="sum")        # T=1, gerçek etiket
    return kl, ce


def distill_loss(student, teacher, w_t, ids_s, ids_t, att, lab, T, alpha, chunk):
    """Döndürür: (kayıp, kl_ort, ce_ort, n_konum). lab = -100 olan konumlar kayba girmez.
    Hat A'da lab prompt'ta -100 (yalnızca cevap), hat B'de tüm konumlar."""
    hs = student.model(input_ids=ids_s, attention_mask=att).last_hidden_state
    with torch.no_grad():
        ht = teacher.model(input_ids=ids_t, attention_mask=att).last_hidden_state
    # konum t, token t+1'i tahmin eder
    tgt = lab[:, 1:]
    m = tgt != -100
    hs, ht, tgt = hs[:, :-1][m], ht[:, :-1][m], tgt[m]   # yalnızca kayıp konumları
    n = tgt.numel()
    kl_sum = hs.new_zeros((), dtype=torch.float32)
    ce_sum = hs.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk):
        # checkpoint: parçanın (n, N) logit'leri geri geçişe kadar SAKLANMAZ, yeniden hesaplanır
        kl, ce = checkpoint(_kd_chunk, hs[i:i + chunk], ht[i:i + chunk], tgt[i:i + chunk],
                            w_t, T, student.lm_head, use_reentrant=False)
        kl_sum = kl_sum + kl
        ce_sum = ce_sum + ce
    kl_m, ce_m = kl_sum / max(n, 1), ce_sum / max(n, 1)
    loss = alpha * T * T * kl_m + (1 - alpha) * ce_m
    return loss, kl_m.detach(), ce_m.detach(), n


def kd_loss_reference(student_logits, teacher_logits_full, new2old, labels, T, alpha):
    """Okunabilir başvuru (test için): tam öğretmen logit'lerinden new2old sütunlarını
    seç, SONRA softmax. distill_loss ile aynı sonucu vermeli."""
    zt = teacher_logits_full[..., new2old].float()         # düşen token'lar burada atılır
    p_t = F.softmax(zt / T, dim=-1)                         # kalan N token üzerinde yeniden normalize
    logp_s = F.log_softmax(student_logits.float() / T, dim=-1)
    kl = (p_t * (torch.log(p_t) - logp_s)).sum(-1).mean()
    ce = F.cross_entropy(student_logits.float(), labels)
    return alpha * T * T * kl + (1 - alpha) * ce, kl, ce


# ====================================================================== veri: hat A
class CommandData:
    """Komut verisi bellekte; epoch permütasyonu Random(seed*100003 + epoch)'tan
    türetilir -> durum yalnızca (epoch, pos). Resume'da aynı batch'ler gelir."""

    def __init__(self, tok, path, max_len, bs, seed):
        raw = load_jsonl(path)
        self.data = [encode_example(tok, e, max_len)[:2] for e in raw]
        self.bs, self.seed = bs, seed
        self.epoch, self.pos = 1, 0
        self._perm = None

    def perm(self):
        if self._perm is None or self._perm[0] != self.epoch:
            idx = list(range(len(self.data)))
            random.Random(self.seed * 100003 + self.epoch).shuffle(idx)
            self._perm = (self.epoch, idx)
        return self._perm[1]

    def next_batch(self):
        if self.pos >= len(self.data):
            self.epoch += 1
            self.pos = 0
        p = self.perm()
        b = [self.data[j] for j in p[self.pos:self.pos + self.bs]]
        self.pos += len(b)
        return b

    def epoch_float(self):
        return self.epoch - 1 + self.pos / len(self.data)

    def state_dict(self):
        return {"epoch": self.epoch, "pos": self.pos}

    def load_state_dict(self, s):
        self.epoch, self.pos = s["epoch"], s["pos"]


# ====================================================================== veri: hat B (akış)
HF_CORPUS = "HuggingFaceTB/smollm-corpus"


class HFParquetSource:
    """smollm-corpus'un bir alt kümesini (ör. cosmopedia-v2) parquet row-group'ları
    halinde AKIŞLA okur (diske indirmez; row-group ~1000 belge, ~5 MB).
    Konum = (dosya sırası, row-group sırası, satır). Dosya ve row-group sırası
    seed ile karıştırılır, row-group içindeki belgeler de (deterministik).
    Veri seti sürümü (commit sha) ilk açılışta sabitlenir ve durumda saklanır.
    Ağ hatasında üstel bekleme ile sonsuza kadar yeniden dener (gece kesintisi)."""

    def __init__(self, config, tok, seed, log, revision=None):
        self.config, self.tok, self.seed, self.log = config, tok, seed, log
        from huggingface_hub import HfApi, HfFileSystem
        self.fs = HfFileSystem()
        self.revision = revision or self._retry(lambda: HfApi().dataset_info(HF_CORPUS).sha)
        files = self._retry(lambda: sorted(
            f for f in HfApi().list_repo_files(HF_CORPUS, repo_type="dataset", revision=self.revision)
            if f.startswith(config + "/") and f.endswith(".parquet")))
        random.Random(f"{seed}-{config}").shuffle(files)
        self.files = files
        self.file_pos, self.rg_pos, self.row = 0, 0, 0
        self._pf = None          # (file_pos, ParquetFile, rg_order)
        self._docs = None        # ((file_pos, rg_pos), [token dizileri])

    def _retry(self, fn):
        wait = 5
        while True:
            try:
                return fn()
            except Exception as e:  # noqa: BLE001  (ağ hataları çeşitli)
                self.log(f"[veri] {self.config}: {type(e).__name__}: {str(e)[:200]} -> {wait}s sonra tekrar")
                time.sleep(wait)
                wait = min(wait * 2, 300)
                self._pf = None

    def _open(self):
        if self._pf is None or self._pf[0] != self.file_pos:
            import pyarrow.parquet as pq
            path = f"datasets/{HF_CORPUS}@{self.revision}/{self.files[self.file_pos]}"
            pf = pq.ParquetFile(self.fs.open(path, "rb", block_size=8 * 2**20))
            order = list(range(pf.metadata.num_row_groups))
            random.Random(f"{self.seed}-{self.files[self.file_pos]}").shuffle(order)
            self._pf = (self.file_pos, pf, order)
        return self._pf

    def _read_tokenize(self, file_pos, rg_pos):
        def go():
            _, pf, order = self._open()
            assert self._pf[0] == file_pos
            texts = pf.read_row_group(order[rg_pos], columns=["text"]).column("text").to_pylist()
            random.Random(f"{self.seed}-{file_pos}-{rg_pos}").shuffle(texts)
            return texts
        texts = self._retry(go)
        ids = self.tok(texts, add_special_tokens=False).input_ids
        return [np.asarray(x, dtype=np.int32) for x in ids]

    def _load_rg(self):
        key = (self.file_pos, self.rg_pos)
        fut = getattr(self, "_prefetch", None)
        docs = None
        if fut is not None:
            k, f = fut
            res = f.result()          # bekleyen okuma bitsin (aynı dosya nesnesi paylaşılıyor)
            if k == key:
                docs = res
            self._prefetch = None
        if docs is None:
            docs = self._read_tokenize(*key)
        self._docs = (key, docs)
        # bir sonraki row-group'u arka planda oku + tokenize et (yalnızca aynı dosya içinde).
        # Konum/durum değişmez: içerik yalnızca (dosya, row-group) anahtarına bağlı.
        if self.rg_pos + 1 < len(self._open()[2]):
            if not hasattr(self, "_pool"):
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(1)
            nk = (self.file_pos, self.rg_pos + 1)
            self._prefetch = (nk, self._pool.submit(self._read_tokenize, *nk))

    def next_doc(self):
        while True:
            if self._docs is None or self._docs[0] != (self.file_pos, self.rg_pos):
                self._load_rg()
            docs = self._docs[1]
            if self.row < len(docs):
                d = docs[self.row]
                self.row += 1
                return d
            # row-group bitti -> sonraki row-group / dosya
            self.row = 0
            self.rg_pos += 1
            if self.rg_pos >= len(self._open()[2]):
                self.rg_pos = 0
                self.file_pos = (self.file_pos + 1) % len(self.files)

    def state_dict(self):
        return {"type": "hf", "config": self.config, "revision": self.revision,
                "file_pos": self.file_pos, "rg_pos": self.rg_pos, "row": self.row,
                "file": self.files[self.file_pos]}

    def load_state_dict(self, s):
        assert s["config"] == self.config and s["revision"] == self.revision
        self.file_pos, self.rg_pos, self.row = s["file_pos"], s["rg_pos"], s["row"]
        assert self.files[self.file_pos] == s["file"], "dosya listesi değişmiş"


class JsonlSource:
    """Yerel jsonl (her satır bir metin ya da {"text":..}); çevrimdışı deneme/test için.
    Konum = (geçiş, satır)."""

    def __init__(self, path, tok):
        self.path = path
        with open(path, encoding="utf-8") as f:
            lines = [json.loads(l) for l in f if l.strip()]
        texts = [x["text"] if isinstance(x, dict) else x for x in lines]
        self.docs = [np.asarray(x, dtype=np.int32) for x in tok(texts, add_special_tokens=False).input_ids]
        self.row, self.passes = 0, 0
        self.revision = None

    def next_doc(self):
        if self.row >= len(self.docs):
            self.row, self.passes = 0, self.passes + 1
        d = self.docs[self.row]
        self.row += 1
        return d

    def state_dict(self):
        return {"type": "jsonl", "path": self.path, "row": self.row, "passes": self.passes}

    def load_state_dict(self, s):
        self.row, self.passes = s["row"], s["passes"]


class PackedStream:
    """Kaynakları ağırlıklı karıştırır (belge sayısına göre 'smooth weighted
    round-robin': deterministik, durumu birkaç sayı), belgeleri <|endoftext|>
    ile ayırıp uç uca ekler ve seq_len'lik bloklara böler (paketleme).
    Bloğa sığmayan artık token'lar tamponda kalır ve durumda saklanır."""

    def __init__(self, sources, weights, seq_len):
        self.sources, self.w = sources, [float(x) for x in weights]
        self.cw = [0.0] * len(sources)
        self.seq_len = seq_len
        self.buf = np.zeros(0, dtype=np.int32)
        self.docs = 0

    def _pick(self):
        for i, w in enumerate(self.w):
            self.cw[i] += w
        k = max(range(len(self.w)), key=lambda i: self.cw[i])
        self.cw[k] -= sum(self.w)
        return k

    def next_block(self):
        parts, n = [self.buf], len(self.buf)
        while n < self.seq_len:
            d = self.sources[self._pick()].next_doc()
            parts += [np.array([EOT_ID], dtype=np.int32), d]
            n += 1 + len(d)
            self.docs += 1
        buf = np.concatenate(parts)
        self.buf = buf[self.seq_len:].copy()
        return buf[:self.seq_len]

    def next_batch(self, bs):
        return torch.from_numpy(np.stack([self.next_block() for _ in range(bs)]).astype(np.int64))

    def state_dict(self):
        return {"sources": [s.state_dict() for s in self.sources], "cw": list(self.cw),
                "buf": self.buf.tolist(), "docs": self.docs}

    def load_state_dict(self, s):
        for src, st in zip(self.sources, s["sources"]):
            src.load_state_dict(st)
        self.cw = list(s["cw"])
        self.buf = np.asarray(s["buf"], dtype=np.int32)
        self.docs = s["docs"]


def build_stream(spec, tok, seed, seq_len, log, saved=None):
    """spec: "hf:cosmopedia-v2=0.5,hf:fineweb-edu-dedup=0.5" ya da "jsonl:yol=1"."""
    srcs, ws = [], []
    saved_src = (saved or {}).get("sources", [])
    for i, item in enumerate(spec.split(",")):
        name, _, w = item.partition("=")
        kind, _, val = name.partition(":")
        if kind == "hf":
            rev = saved_src[i]["revision"] if i < len(saved_src) else None
            srcs.append(HFParquetSource(val, tok, seed, log, revision=rev))
        elif kind == "jsonl":
            srcs.append(JsonlSource(val if os.path.isabs(val) else os.path.join(ROOT, val), tok))
        else:
            raise SystemExit(f"bilinmeyen kaynak: {item}")
        ws.append(float(w or 1))
    return PackedStream(srcs, ws, seq_len)


# ====================================================================== değerlendirme: hat B
def load_wikitext_valid_ids(tok, max_tokens):
    from datasets import load_dataset
    text = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    ids = tok(text, add_special_tokens=False).input_ids[:max_tokens]
    return ids


@torch.no_grad()
def val_bpb(model, tok, text_ids, ctx, device):
    """WikiText-2 VALIDATION alt kümesinde bpb (eval/bpb.py ile aynı formül:
    önek <|endoftext|>, her token bir kez puanlanır, bpb = NLL / (ln2 · bayt)).
    Hızlı vekil metrik: stride = ctx-1 (pratikte örtüşmesiz: her pencerenin ilk token'ı
    yalnızca koşul), fp32. Not: bpb.py'deki sliding_window_nll stride == ctx ile
    ikinci pencerede boş tahmin dilimi üretir; bu yüzden ctx-1."""
    model.eval()
    ids = torch.tensor([EOT_ID] + text_ids, dtype=torch.long)
    nll, n_tok, end, _ = sliding_window_nll(model, ids, ctx, ctx - 1, device)
    n_bytes = len(tok.decode(text_ids[:end - 1]).encode("utf-8"))
    model.train()
    return nll / (math.log(2) * n_bytes), n_tok, n_bytes


# ====================================================================== tam durum (resume)
class StateManager:
    """state/step_XXXXXXX.pt: atomik yazma (tmp + fsync + os.replace), son `keep` tanesi tutulur."""

    def __init__(self, out, log, keep=2):
        self.dir = os.path.join(out, "state")
        self.log, self.keep = log, keep
        os.makedirs(self.dir, exist_ok=True)

    def paths(self):
        return sorted(glob.glob(os.path.join(self.dir, "step_*.pt")))

    def save(self, obj, step, crash_after_bytes=0):
        final = os.path.join(self.dir, f"step_{step:07d}.pt")
        tmp = final + ".tmp"
        t0 = time.time()
        if crash_after_bytes:  # TEST 2: kaydetme sırasında ölüm simülasyonu
            import io
            b = io.BytesIO()
            torch.save(obj, b)
            with open(tmp, "wb") as f:
                f.write(b.getbuffer()[:crash_after_bytes])
                _fsync(f)
            self.log(f"[test] kaydetme sırasında öldürülüyor: {tmp} yarım "
                     f"({crash_after_bytes}/{b.getbuffer().nbytes} bayt)")
            os._exit(137)
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            _fsync(f)
        _replace(tmp, final)
        for old in self.paths()[:-self.keep]:
            try:
                os.remove(old)
            except OSError:
                pass
        return final, time.time() - t0

    def load_latest(self):
        for p in glob.glob(os.path.join(self.dir, "*.tmp")):
            self.log(f"yarım kalmış geçici dosya siliniyor: {os.path.basename(p)}")
            os.remove(p)
        for p in reversed(self.paths()):
            try:
                obj = torch.load(p, map_location="cpu", weights_only=False)
                if not obj.get("complete") or "model" not in obj:
                    raise ValueError("eksik anahtar")
                return obj, p
            except Exception as e:  # noqa: BLE001
                self.log(f"durum bozuk, atlanıyor: {os.path.basename(p)} ({type(e).__name__}: {str(e)[:120]})")
                _replace(p, p + ".corrupt")
        return None, None


def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# resume'da değişmemesi gereken kuantizasyon argümanları ve (eski durumlarda yoksa) varsayılanları
QUANT_ARGS = {"student_transform": "none", "ternary_scale": "row", "ternary_group": 0, "keep_int8_layers": "",
              "act_quant": "int8", "int8_lm_head": False, "ternary_scale_fp16": False}


def check_resume_quant_args(saved_args, cur_args, path):
    """Kayıtlı durumun kuantizasyon argümanları şimdikiyle aynı değilse açık mesajla çık
    (gölge ağırlıklar farklı bir kuantizasyonla eğitilmiş olurdu)."""
    def norm(k, v):
        if k == "keep_int8_layers":
            return ",".join(str(i) for i in sorted({int(x) for x in str(v).replace(" ", "").split(",") if x}))
        return v
    diff = [(k, norm(k, saved_args.get(k, d)), norm(k, cur_args.get(k, d))) for k, d in QUANT_ARGS.items()
            if norm(k, saved_args.get(k, d)) != norm(k, cur_args.get(k, d))]
    if diff:
        raise SystemExit(f"--resume: {os.path.basename(str(path))} farklı kuantizasyon argümanlarıyla kaydedilmiş: "
                         + "; ".join(f"--{k} kayıtlı={a!r} şimdi={b!r}" for k, a, b in diff)
                         + " -> aynı argümanlarla devam edin ya da yeni klasör kullanın")


def save_best(out, student, tok, meta, vocab_map_path):
    """En iyi model -> <out>/best (HF klasörü). best.tmp'ye yaz, sonra yer değiştir."""
    best, tmp, old = (os.path.join(out, x) for x in ("best", "best.tmp", "best.old"))
    shutil.rmtree(tmp, ignore_errors=True)
    import ternary
    if ternary.bitlinears(student):
        # QAT: best/ GÖLGE ağırlıkları değil, gerçek kuantize ağırlıkları (T*s) +
        # qat_config.json içerir; eval scriptleri load_qat_if_any ile aktivasyon
        # kuantizasyonunu da uygular (TASARIM 7e). Gölge ağırlıklar state/ içinde.
        ternary.save_quantized(student, tmp)
    else:
        student.save_pretrained(tmp, safe_serialization=True)
    tok.save_pretrained(tmp)
    if vocab_map_path:
        shutil.copy(vocab_map_path, os.path.join(tmp, "vocab_map.json"))
    with open(os.path.join(tmp, "distill_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    if os.path.isdir(best):
        shutil.rmtree(old, ignore_errors=True)
        _replace(best, old)
    _replace(tmp, best)
    shutil.rmtree(old, ignore_errors=True)


def recover_best_dir(out):
    best, old = os.path.join(out, "best"), os.path.join(out, "best.old")
    if not os.path.isdir(best) and os.path.isdir(old):
        _replace(old, best)
    shutil.rmtree(os.path.join(out, "best.tmp"), ignore_errors=True)


# ====================================================================== ana
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", choices=["A", "B"], required=True, help="A: komut->JSON, B: görevsiz base")
    ap.add_argument("--student", required=True, help="öğrenci HF klasörü (vocab/pruned checkpoint)")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--vocab_map", default="", help="boşsa öğrenci klasöründen bulunur")
    ap.add_argument("--student_transform", default="none", help=f"{list(STUDENT_TRANSFORMS)}")
    ap.add_argument("--ternary_scale", choices=["row", "tensor", "group"], default="row",
                    help="ternary: absmean ölçeği satır (çıkış kanalı) başı, matris başı ya da (satır, G'lik giriş grubu) başı")
    ap.add_argument("--ternary_group", type=int, default=0,
                    help="--ternary_scale group: G (giriş boyutu boyunca; 16'nın katı, ör. 64/128)")
    ap.add_argument("--keep_int8_layers", default="",
                    help='ternary: bu blokların lineerleri satır başı int8 kalır (karışık hassasiyet), ör. "0,23"')
    ap.add_argument("--ternary_scale_fp16", action="store_true",
                    help="--ternary_scale group: grup ölçeklerini forward'da fp16'ya yuvarla (cihazda fp16 saklanır)")
    ap.add_argument("--int8_lm_head", action="store_true",
                    help="ternary: bağlı OLMAYAN lm_head'i int8 sahte kuantize et (SmolLM2'de bağlı -> hata)")
    ap.add_argument("--act_quant", choices=["int8", "none"], default="int8",
                    help="ternary: lineer girdileri token başı absmax int8")
    ap.add_argument("--qat_ramp_steps", type=int, default=0,
                    help="ternary: >0 ise ilk N adımda lam 0->1 (tam hassasiyetten ternary'ye yumuşak geçiş)")
    ap.add_argument("--out", required=True, help="checkpoints/distill/<ad>")
    ap.add_argument("--log", default="", help="boşsa <out>/train.log")
    ap.add_argument("--resume", action="store_true", help="<out>/state'teki son sağlam durumdan devam")
    # kayıp
    ap.add_argument("--alpha", type=float, default=0.5, help="KL ağırlığı; 1-alpha CE")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--chunk", type=int, default=2048, help="logit parçası (konum sayısı)")
    # optimizasyon
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.03, help="warmup oranı (toplam adımın)")
    ap.add_argument("--batch_size", type=int, default=0, help="0: hat A 32, hat B 4 (ölçüm: B 8x1024 checkpointing'siz 10.8 GB -> 12 GB kartta sınırda)")
    ap.add_argument("--grad_accum", type=int, default=0, help="0: hat A 1, hat B 8 (adım başı 32k token)")
    ap.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--grad_ckpt", type=int, default=0, help="1: öğrenci gövdesinde gradient checkpointing")
    ap.add_argument("--max_steps", type=int, default=0, help=">0: tam bu kadar optimizer adımı")
    ap.add_argument("--epochs", type=float, default=3, help="hat A")
    ap.add_argument("--max_tokens", type=float, default=100e6, help="hat B: öğrenci girdi token'ı")
    # veri
    ap.add_argument("--train", default=os.path.join(ROOT, "data/commands/train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/commands/val.jsonl"))
    ap.add_argument("--max_len", type=int, default=128, help="hat A")
    ap.add_argument("--seq_len", type=int, default=1024, help="hat B paket uzunluğu")
    ap.add_argument("--stream", default="hf:cosmopedia-v2=0.5,hf:fineweb-edu-dedup=0.5", help="hat B kaynakları")
    # değerlendirme / kayıt
    ap.add_argument("--eval_every", type=int, default=0, help="0: hat A 200, hat B 500")
    ap.add_argument("--save_every", type=int, default=0, help="0: eval_every ile aynı")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--val_max", type=int, default=300, help="hat A val loss örnek sayısı")
    ap.add_argument("--val_em", type=int, default=100, help="hat A exact-match örnek sayısı")
    ap.add_argument("--val_bpb_tokens", type=int, default=65536, help="hat B: WikiText-2 valid alt kümesi")
    ap.add_argument("--val_ctx", type=int, default=1024)
    ap.add_argument("--patience", type=int, default=0, help="early stopping (sft.py ile aynı); 0 kapalı")
    ap.add_argument("--keep_states", type=int, default=2)
    ap.add_argument("--no_eval", action="store_true", help="eval/en iyi kaydı yok (hız ölçümü)")
    ap.add_argument("--bench_csv", default="", help="bitince token/s satırı (results/...)")
    ap.add_argument("--bench_skip", type=int, default=5, help="token/s ölçümünde atlanan ilk adım")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deterministic", type=int, default=0, help="1: deterministik CUDA kernel'leri (test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--gpu_mem_frac", type=float, default=0.0,
                    help=">0: bu süreç GPU belleğinin en fazla bu oranını kullanır (GPU paylaşımı; aşarsa OOM bu süreçte olur)")
    ap.add_argument("--test_crash_save_at", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    A = args.line == "A"
    args.batch_size = args.batch_size or (32 if A else 4)
    args.grad_accum = args.grad_accum or (1 if A else 8)
    args.eval_every = args.eval_every or (200 if A else 500)
    args.save_every = args.save_every or args.eval_every
    args.log = args.log or os.path.join(args.out, "train.log")
    return args


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    args = parse_args(argv)
    A = args.line == "A"
    os.makedirs(args.out, exist_ok=True)
    log = Logger(args.log)
    done_path = os.path.join(args.out, "DONE.json")
    if os.path.exists(done_path):
        if args.resume:
            log(f"zaten bitmiş ({done_path}); çıkılıyor")
            return 0
        raise SystemExit(f"{done_path} var; yeni koşu için klasörü sil")
    mgr = StateManager(args.out, log, keep=args.keep_states)
    if not args.resume and mgr.paths():
        raise SystemExit(f"{mgr.dir} içinde durum var: devam için --resume ver ya da klasörü sil")
    log("args " + json.dumps(vars(args), ensure_ascii=False))

    device = args.device
    cuda = device.startswith("cuda")
    if cuda and args.gpu_mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.amp)
    use_amp = amp_dtype is not None and cuda
    scaler = torch.amp.GradScaler("cuda") if (args.amp == "fp16" and cuda) else None

    # ---------------- modeller
    stok = AutoTokenizer.from_pretrained(args.student)
    ttok = AutoTokenizer.from_pretrained(args.teacher)
    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).to(device)
    student.config.use_cache = False
    if args.grad_ckpt:
        student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = STUDENT_TRANSFORMS[args.student_transform](student, args)
    student.train()
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=torch.bfloat16).to(device)
    teacher.eval()
    teacher.requires_grad_(False)

    V_s = student.get_input_embeddings().weight.shape[0]
    V_t = teacher.get_input_embeddings().weight.shape[0]
    new2old, vmap_path = find_vocab_map(args.student, args.vocab_map)
    if new2old is None:
        if V_s != V_t:
            raise SystemExit(f"öğrenci vocab {V_s} != öğretmen {V_t} ve vocab_map.json bulunamadı")
        new2old = list(range(V_s))
    assert len(new2old) == V_s and max(new2old) < V_t, (len(new2old), V_s, V_t)
    check_vocab_alignment(stok, ttok, new2old)
    n2o = torch.tensor(new2old, dtype=torch.long, device=device)
    # öğretmen lm_head'inin yalnızca öğrencide var olan satırları (TASARIM 2)
    w_t = teacher.lm_head.weight.detach()
    if V_s != V_t:
        w_t = w_t[n2o].contiguous()
    log(f"öğrenci {args.student}: vocab {V_s}, {sum(p.numel() for p in student.parameters()) / 1e6:.1f}M param, "
        f"{student.config.num_hidden_layers} katman | öğretmen {args.teacher}: vocab {V_t}, "
        f"{sum(p.numel() for p in teacher.parameters()) / 1e6:.1f}M param | vocab_map: {vmap_path or 'yok (aynı vocab)'}")

    # ---------------- veri
    pad_id = stok.pad_token_id if stok.pad_token_id is not None else stok.convert_tokens_to_ids("<|im_end|>")
    saved, saved_path = (mgr.load_latest() if args.resume else (None, None))
    if saved is not None:
        check_resume_quant_args(saved.get("args") or {}, vars(args), saved_path)
    if A:
        data = CommandData(stok, args.train, args.max_len, args.batch_size, args.seed)
        val_raw = load_jsonl(args.val)
        val_enc = [encode_example(stok, e, args.max_len)[:2] for e in val_raw[:args.val_max]]
        steps_per_epoch = math.ceil(len(data.data) / (args.batch_size * args.grad_accum))
        total = math.ceil(steps_per_epoch * args.epochs)
        log(f"veri A: train {len(data.data)}, val {len(val_enc)} (EM {min(args.val_em, len(val_raw))}), "
            f"{steps_per_epoch} adım/epoch")
    else:
        data = build_stream(args.stream, stok, args.seed, args.seq_len, log,
                            saved["data"] if saved else None)
        wt_ids = load_wikitext_valid_ids(stok, args.val_bpb_tokens) if not args.no_eval else None
        tok_per_step = args.batch_size * args.grad_accum * args.seq_len
        total = math.ceil(args.max_tokens / tok_per_step)
        log(f"veri B: {args.stream}, seq_len {args.seq_len}, {tok_per_step} token/adım, "
            f"val WikiText-2 valid {len(wt_ids) if wt_ids else 0} token")
    if args.max_steps > 0:
        total = args.max_steps

    # ---------------- optimizer
    warm = max(1, int(args.warmup * total))
    decay, no_decay = [], []
    for n, p in student.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=cuda)
    sched = get_cosine_schedule_with_warmup(opt, warm, total)
    log(f"adım: toplam {total}, warmup {warm}, batch {args.batch_size} x accum {args.grad_accum}, "
        f"alpha {args.alpha}, T {args.temperature}")

    # ---------------- durum
    step, best, bad_evals, tokens_seen, train_time = 0, None, 0, 0, 0.0
    csvlog = CsvLog(os.path.join(args.out, "train_log.csv"))
    recover_best_dir(args.out)
    if saved is not None:
        student.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        sched.load_state_dict(saved["sched"])
        if scaler is not None and saved.get("scaler"):
            scaler.load_state_dict(saved["scaler"])
        data.load_state_dict(saved["data"])
        set_rng_state(saved["rng"])
        step, best, bad_evals = saved["step"], saved["best"], saved["bad_evals"]
        tokens_seen, train_time = saved["tokens_seen"], saved["train_time"]
        dropped = csvlog.truncate_after(step)
        log(f"RESUME {os.path.basename(saved_path)}: adım {step}, en iyi {best}, bad_evals {bad_evals}, "
            f"veri {json.dumps(data.state_dict()) if A else _brief(data.state_dict())}, "
            f"CSV'den {dropped} satır silindi")
        del saved
    elif args.resume:
        log("resume: kayıtlı durum yok, baştan başlanıyor")

    def full_state():
        return {"version": 1, "step": step, "model": student.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                "rng": rng_state(), "data": data.state_dict(), "best": best, "bad_evals": bad_evals,
                "tokens_seen": tokens_seen, "train_time": train_time, "args": vars(args),
                "complete": True}

    def save_state():
        crash = args.test_crash_save_at and step == args.test_crash_save_at
        path, secs = mgr.save(full_state(), step, crash_after_bytes=(4096 if crash else 0))
        log(f"durum kaydedildi: {os.path.relpath(path, args.out)} ({secs:.1f}s)")

    def is_better(key):
        if best is None:
            return True
        if A:   # sft.py: önce EM büyük, eşitlikte val_loss küçük
            return key[0] > best[0] or (key[0] == best[0] and key[1] < best[1])
        return key[0] < best[0]   # B: bpb küçük

    def do_eval():
        nonlocal best
        te = time.time()
        row = {"kind": "eval", "step": step}
        if A:
            vl = val_loss(student, val_enc, args.batch_size, pad_id, device, use_amp)
            student.config.use_cache = True      # üretimde KV önbelleği (eğitimde kapalı)
            s = val_em(student, stok, val_raw[:args.val_em], args.batch_size, use_amp)
            student.config.use_cache = False
            key = [s["exact_match"], vl]
            msg = (f"EVAL step {step} val_loss {vl:.4f} val_em {s['exact_match']:.3f} "
                   f"json_valid {s['json_valid']:.3f} intent_acc {s['intent_acc']:.3f} "
                   f"slot_f1 {fmt(s['slot_f1'])} (n={s['n']}, {time.time() - te:.1f}s)")
            row.update(val_loss=f"{vl:.5f}", val_em=f"{s['exact_match']:.4f}")
        else:
            bpb, n_tok, n_bytes = val_bpb(student, stok, wt_ids, args.val_ctx, device)
            key = [bpb]
            msg = f"EVAL step {step} val_bpb {bpb:.4f} (WikiText-2 valid {n_tok} token, {n_bytes} bayt, {time.time() - te:.1f}s)"
            row.update(val_bpb=f"{bpb:.5f}")
        improved = is_better(key)
        if improved:
            best = key
            save_best(args.out, student, stok,
                      {"src": args.student, "teacher": args.teacher, "line": args.line, "step": step,
                       "metric": key, "args": vars(args)}, vmap_path)
            msg += "  * en iyi, kaydedildi"
        row["best"] = int(improved)
        log(msg)
        csvlog.write(row)
        return improved

    # ---------------- döngü
    log(f"başlıyor: adım {step} -> {total}")
    win_t, win_tok, win_steps = 0.0, 0, 0
    run = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "n": 0}
    bench_t, bench_tok, bench_steps = 0.0, 0, 0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    stop_reason = "max_steps" if args.max_steps > 0 else ("epochs" if A else "max_tokens")
    ramp = args.qat_ramp_steps if args.student_transform == "ternary" else 0
    while step < total:
        t0 = time.time()
        step_tok = 0
        if ramp:   # lam yalnızca adım sayısından türetilir -> resume'da aynı değer
            import ternary
            ternary.set_lambda(student, min(1.0, (step + 1) / ramp))
        for _ in range(args.grad_accum):
            if A:
                ids, lab, att = collate(data.next_batch(), pad_id)
            else:
                ids = data.next_batch(args.batch_size)
                lab, att = ids, torch.ones_like(ids)
            ids, lab, att = ids.to(device), lab.to(device), att.to(device)
            ids_t = n2o[ids]                 # TASARIM 3: aynı dizi, öğretmen id'leriyle
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, kl, ce, _ = distill_loss(student, teacher, w_t, ids, ids_t, att, lab,
                                               args.temperature, args.alpha, args.chunk)
            loss = loss / args.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            run["loss"] += loss.item() * args.grad_accum
            run["kl"] += kl.item()
            run["ce"] += ce.item()
            run["n"] += 1
            step_tok += int(att.sum())
        if scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t0
        train_time += dt
        tokens_seen += step_tok
        win_t, win_tok, win_steps = win_t + dt, win_tok + step_tok, win_steps + 1
        if step > args.bench_skip:
            bench_t, bench_tok, bench_steps = bench_t + dt, bench_tok + step_tok, bench_steps + 1

        if step % args.log_every == 0 or step == 1 or step == total:
            sps, tps = win_t / win_steps, win_tok / win_t
            gpu = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
            ram, ram_peak = ram_gb()
            ep = data.epoch_float() if A else tokens_seen / 1e6
            r = {k: run[k] / max(run["n"], 1) for k in ("loss", "kl", "ce")}
            log(f"step {step}/{total} {'ep' if A else 'Mtok'} {ep:.2f} loss {r['loss']:.4f} "
                f"kl {r['kl']:.4f} ce {r['ce']:.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"elapsed {hms(train_time)} eta {hms(sps * (total - step))} {sps:.3f}s/step "
                f"{tps:.0f} tok/s" + (f" gpu_peak {gpu:.2f}GB" if cuda else "")
                + f" ram {ram:.2f}GB ram_peak {ram_peak:.2f}GB")
            csvlog.write({"kind": "train", "step": step, "epoch": f"{ep:.4f}", "loss": f"{r['loss']:.6f}",
                          "kl": f"{r['kl']:.6f}", "ce": f"{r['ce']:.6f}", "lr": f"{sched.get_last_lr()[0]:.3e}",
                          "s_per_step": f"{sps:.4f}", "tok_per_s": f"{tps:.1f}", "tokens_seen": tokens_seen,
                          "train_time_s": f"{train_time:.1f}", "gpu_peak_gb": f"{gpu:.3f}",
                          "ram_peak_gb": f"{ram_peak:.3f}"})
            run = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "n": 0}
            win_t, win_tok, win_steps = 0.0, 0, 0

        evaled = False
        if not args.no_eval and (step % args.eval_every == 0 or step == total):
            bad_evals = 0 if do_eval() else bad_evals + 1
            evaled = True
            if args.patience > 0 and bad_evals >= args.patience:
                log(f"early stopping: {bad_evals} eval boyunca iyileşme yok (step {step})")
                stop_reason = "early_stopping"
                save_state()
                break
        if step % args.save_every == 0 or evaled or step == total:
            save_state()

    gpu = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
    summary = {"step": step, "total": total, "reason": stop_reason, "best": best,
               "tokens_seen": tokens_seen, "train_time_s": round(train_time, 1),
               "best_dir": os.path.join(args.out, "best") if best is not None else ""}
    if args.bench_csv and bench_steps:
        bench_row(args, bench_t, bench_tok, bench_steps, gpu, ram_gb()[1], V_s,
                  student.config.num_hidden_layers)
    with open(done_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
        _fsync(f)
    _replace(done_path + ".tmp", done_path)
    log(f"bitti ({stop_reason}): {step} adım, eğitim süresi {hms(train_time)}, en iyi {best} -> "
        f"{summary['best_dir']}; ram_peak {ram_gb()[1]:.2f}GB" + (f", gpu_peak {gpu:.2f}GB" if cuda else ""))
    return 0


def _brief(s):
    return json.dumps({"docs": s["docs"], "buf": len(s["buf"]),
                       "sources": [{k: v for k, v in x.items() if k not in ("revision",)} for x in s["sources"]]},
                      ensure_ascii=False)


BENCH_FIELDS = ["timestamp", "line", "student", "teacher", "vocab", "layers", "batch_size", "grad_accum",
                "seq_len", "grad_ckpt", "chunk", "steps_measured", "tok_per_s", "s_per_step",
                "gpu_peak_gb", "ram_peak_gb", "hours_100M_tok", "hours_300M_tok", "transform"]


def bench_row(args, t, tok, steps, gpu, ram_peak, vocab, layers):
    tps = tok / t
    row = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "line": args.line, "student": args.student,
           "teacher": args.teacher, "vocab": vocab, "layers": layers, "batch_size": args.batch_size,
           "grad_accum": args.grad_accum, "seq_len": args.seq_len if args.line == "B" else args.max_len,
           "grad_ckpt": args.grad_ckpt, "chunk": args.chunk, "steps_measured": steps,
           "tok_per_s": f"{tps:.0f}", "s_per_step": f"{t / steps:.3f}", "gpu_peak_gb": f"{gpu:.2f}",
           "ram_peak_gb": f"{ram_peak:.2f}", "hours_100M_tok": f"{100e6 / tps / 3600:.2f}",
           "hours_300M_tok": f"{300e6 / tps / 3600:.2f}", "transform": args.student_transform}
    path = args.bench_csv if os.path.isabs(args.bench_csv) else os.path.join(ROOT, args.bench_csv)
    new = not os.path.exists(path)
    fields = BENCH_FIELDS
    if not new:   # eski başlıklı dosya (transform sütunu yok) bozulmasın
        with open(path, encoding="utf-8") as f:
            fields = next(csv.reader(f))
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
        _fsync(f)
    print("BENCH " + json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(main())
