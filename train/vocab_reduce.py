"""Vocab küçültme: SmolLM2'nin 49152'lik byte-level BPE vocab'ını ~16k'ya indirir.

Örnek:
    python train/vocab_reduce.py --src HuggingFaceTB/SmolLM2-135M-Instruct --vocab_size 16384
    python train/vocab_reduce.py --src checkpoints/sft/smol135 --vocab_size 16384      (SFT sonrası)

Çıktı: checkpoints/vocab<N>/<kaynak_adı>/
    model.safetensors, config.json, generation_config.json   (save_pretrained)
    tokenizer.json, tokenizer_config.json, chat_template.jinja (AutoTokenizer ile yüklenir)
    vocab_map.json   : new2old (N uzunluk), old2new (eski vocab uzunluğu, düşen = -1),
                       her yeni id'nin seçilme nedeni (reason)
    selection_meta.json : argümanlar, korpus boyutları, küme sayıları, doğrulama sonuçları
results/vocab.csv'ye bir satır eklenir.

=====================================================================
TASARIM (sunum için)
=====================================================================
1) Byte-level BPE nasıl çalışır?
   Metin önce bir regex ile parçalara (kelime, boşluk+kelime, rakam, noktalama
   dizisi...) bölünür. Her parça UTF-8 baytlarına çevrilir; her bayt 256'lık
   temel alfabeden bir token'dır. Sonra merge listesi SIRAYLA uygulanır: her
   adımda parçadaki komşu çiftlerden merge listesinde EN ÖNDE olanı birleştirilir.
   Yani vocab'daki her (bayt olmayan) token tam olarak bir merge'ün sonucudur:
       "Ġthe" = merge("Ġth", "e"),  "Ġth" = merge("Ġt", "h"), "Ġt" = merge("Ġ", "t")
   (Ġ = boşluk baytının GPT-2 gösterimi.)

2) KAPANIŞ KURALI (closure)
   Bir token'ı tutup ebeveynlerinden birini atarsak, o token'ı üreten merge
   hiç uygulanamaz: token vocab'da durur ama tokenizer ona asla ulaşamaz (ölü
   satır, boşa bellek). Bu yüzden korunan küme "ebeveyn kapanışlı" olmalı:
       t korunuyorsa  ->  parent_a(t) ve parent_b(t) de korunur (özyinelemeli).
   Bir token eklerken maliyeti = kendisi + henüz korunmayan TÜM ataları.
   Hedef boyut N bu maliyetler DAHİL hiç aşılmaz.
   Bonus özellik (merge listesi alt kümesi, sıra korunur): eski tokenizer'ın bir
   metin için ürettiği token'ların hepsi korunuyorsa, yeni tokenizer AYNI
   token dizisini üretir (eski süreçteki her ara token, korunan bir token'ın
   atası olduğundan korunmuştur; yeni listede olup eskide daha önce
   seçilmeyecek bir merge de yoktur). Bu yüzden JSON çıktıları birebir aynı
   tokenize edilir; doğrulamada assert ediliyor.

3) Korunan küme, öncelik sırasıyla:
   a) Özel token'lar (added_tokens, id 0..16): <|endoftext|> (belge ayırıcı,
      bpb önek token'ı, unk), <|im_start|>, <|im_end|> (sohbet şablonu, eos/pad)
      ve 14 kod/Jupyter token'ı (<repo_name>, <filename>, <jupyter_code> ...).
      Kod token'larının görevde işi yok ama hepsini tutuyoruz: maliyeti 14 satır
      (int8'de ~8 KiB) ve böylece id 0..16 ile bayt token'larının id'leri
      orijinalle BİREBİR aynı kalıyor (C tarafı ve hata ayıklama basitleşir).
      --drop_code_specials ile yalnızca ilk 3'ü tutulur.
   b) Bayt token'ları: orijinal vocab'da bulunan bayt alfabesinin tamamı.
      (Not: SmolLM2 vocab'ında 256 baytın 235'i var; eksik 21'i ya UTF-8'de hiç
      geçmeyen baytlar (0xC0, 0xC1, 0xF5-0xFF) ya da bazı kontrol karakterleri
      ve 0xF1/0xF2. Orijinal tokenizer de bunları kodlayamaz; satırları olmadığı
      için ekleyemeyiz -> encode edilebilir metin kümesi orijinalle aynı.)
   c) Sohbet şablonu metni: SFT/eval prompt'u ve varsayılan sistem prompt'u.
   d) JSON/şema token'ları: train/schema.py'den programatik üretilen sentetik
      JSON'lar (her intent, her slot alt kümesi, tüm enum değerleri, saat,
      sayılar, negatif/ondalık sayılar, missing), command_schema.md'deki örnek
      JSON'lar ve görev EĞİTİM verisinin (asla test değil) JSON'ları.
      Bunlar SFT'deki gibi tokenize edilir (JSON + "<|im_end|>"), çıkan TÜM
      token'lar zorunludur ('{"', '":"', '","', '":', '"]', '}' ...).
   e) Kalan bütçe frekansla: skor = w * p_görev(t) + (1-w) * p_genel(t)
      p = korpusta token'ın göreli frekansı (eski tokenizer ile sayılır);
      p_genel = genel kaynakların (WikiText-2 train, cosmopedia-v2, fineweb-edu)
      frekanslarının ortalaması. Skora göre azalan sırada açgözlü ekleme,
      her ekleme kapanış maliyetiyle; sığmayan atlanır, sonrakilere bakılır.

4) Yeni id düzeni
   Korunan token'lar ORİJİNAL id sırasıyla yeniden numaralanır (0,1,2...).
   Özel token'lar orijinalde zaten başta olduğundan id 0,1,2... aynı kalır;
   sonra bayt token'ları, sonra merge token'ları (merge sırasıyla).
       new2old[new_id] = old_id     (artan bir dizi)
       old2new[old_id] = new_id ya da -1 (düşen token)
   Model: embedding'in yeni satırı i = eski satır new2old[i]. lm_head embedding'e
   bağlı (tied) olduğu için çıkış katmanı da aynı satırları alır: yeni modelin
   logit[i] = eski modelin logit[new2old[i]] (yalnızca kesilen satırlar düşer).
   Distillation'da öğretmen logit'leri teacher_logits[..., new2old] ile seçilip
   softmax ile yeniden normalize edilir.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "export"))
import schema as S  # noqa: E402  (train/schema.py)
from export_tokenizer import bytes_to_unicode  # noqa: E402

SYSTEM = "Convert the command to JSON."   # eval/eval_commands.py ve sft.py ile aynı
IM_START, IM_END, EOT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"
CHAT_SPECIALS = [EOT, IM_START, IM_END]
TEST_FILE = os.path.join(ROOT, "data/commands/test_draft.jsonl")   # yalnızca doğrulama
CORPUS_DIR = os.path.join(ROOT, "data/vocab_corpus")
MiB = 1024 * 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def prompt_text(text):
    return f"{IM_START}system\n{SYSTEM}{IM_END}\n{IM_START}user\n{text}{IM_END}\n{IM_START}assistant\n"


def read_jsonl(path):
    """Başka bir süreç dosyayı hâlâ yazıyor olabilir: yarım son satırı atla."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# =====================================================================
# 1) Kaynak tokenizer'ın yapısı
# =====================================================================
class BPEInfo:
    """tokenizer.json'dan: vocab, merge'ler ve her token'ın iki ebeveyni."""

    def __init__(self, tok):
        self.tok = tok
        self.backend = tok.backend_tokenizer
        self.j = json.loads(self.backend.to_str())
        m = self.j["model"]
        assert m["type"] == "BPE" and not m.get("byte_fallback")
        self.vocab = m["vocab"]                                  # str -> id
        self.V = len(self.vocab)
        self.id2str = [None] * self.V
        for s, i in self.vocab.items():
            self.id2str[i] = s
        self.merges = [tuple(x.split(" ", 1)) if isinstance(x, str) else tuple(x) for x in m["merges"]]
        # parents[t] = (a, b): t = merge(a, b). SmolLM2'de her token tek bir merge'ün sonucu.
        self.parents = {}
        for a, b in self.merges:
            t = self.vocab[a + b]
            assert t not in self.parents, "aynı token'ı üreten ikinci merge (kapanış kuralı genişletilmeli)"
            self.parents[t] = (self.vocab[a], self.vocab[b])
        self.special_ids = sorted(a["id"] for a in self.j["added_tokens"])
        alphabet = set(bytes_to_unicode().values())
        self.byte_ids = sorted(i for s, i in self.vocab.items() if s in alphabet)
        # Bayt ya da özel olmayan her token bir merge ile üretilebilmeli
        for i in range(self.V):
            if i not in self.special_ids and i not in self.byte_ids:
                assert i in self.parents, f"ulaşılamaz token {i}"

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.backend.encode_batch(texts, add_special_tokens=False)]


# =====================================================================
# 2) Zorunlu metinler: sohbet şablonu ve şema JSON'ları
# =====================================================================
def chat_texts(tok):
    msgs = [{"role": "user", "content": "x"}]
    texts = [prompt_text(""), f"{IM_END}\n{IM_START}assistant\n"]
    # Base modelin tokenizer'ında chat_template yok; o durumda yalnızca kendi şablon metnimiz korunur.
    if tok.chat_template:
        texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return texts


def schema_jsons():
    """train/schema.py'deki intent/slot/enum tanımlarından sentetik JSON'lar.

    Amaç token kapsaması (şema geçerliliği değil): her anahtar, her enum
    değeri, her anahtar komşuluğu ("{" sonrası ilk slot, "," sonrası slot,
    son slot + "}"), missing listesi ve sayı biçimleri tokenize edilsin.
    """
    str_vals = {"label": ["pasta", "work"], "room": ["kitchen", "living room"],
                "color": ["blue"], "query": ["the beatles", "jazz"],
                "text": ["call mom"], "location": ["izmir", "new york"]}
    num_vals = {"seconds": [5, 60, 720, 5400, 86400], "in_minutes": [1, 20, 1440],
                "hours": [1, 2, 24], "minutes": [1, 30, 90, 1440], "in_hours": [1, 2, 24],  # şema v2
                "brightness": [0, 30, 100], "volume": [0, 45, 100],
                "celsius": [5, 22, 21.5, 35], "delta": [1, -1, 2.5, -10]}
    time_vals = ["06:30", "07:00", "19:00", "12:00", "00:00", "23:59", "02:30", "10:15"]

    def values(intent, slot):
        if (intent, slot) in S.ENUMS:
            return S.ENUMS[(intent, slot)]
        if slot == "ampm":
            return [False]
        if slot == "time":
            return time_vals
        if slot in num_vals:
            return num_vals[slot]
        return str_vals[slot]

    out = []
    for intent in S.INTENTS:
        slots = S.SLOT_ORDER[intent]
        for r in range(len(slots) + 1):
            for sub in itertools.combinations(slots, r):
                base = {s: values(intent, s)[0] for s in sub}
                variants = [base]
                for s in sub:                       # her slotun her değeri bir kez
                    for v in values(intent, s)[1:]:
                        variants.append({**base, s: v})
                for slots_obj in variants:
                    out.append(S.dumps({"intent": intent, "slots": slots_obj}))
                    for k in range(1, len(S.REQUIRED[intent]) + 1):
                        out.append(S.dumps({"intent": intent, "slots": slots_obj,
                                            "missing": S.REQUIRED[intent][:k]}))
    # Şema belgesindeki örnekler
    with open(os.path.join(ROOT, "train/command_schema.md"), encoding="utf-8") as f:
        for line in f:
            m = re.search(r'\{"intent".*\}', line)
            if m:
                try:                      # şablon satırları ('<intent>', '{...}') atlanır
                    json.loads(m.group(0))
                    out.append(m.group(0))
                except json.JSONDecodeError:
                    pass
    return sorted(set(out))


# =====================================================================
# 3) Frekans sayımı (akış halinde; metnin tamamı belleğe alınmaz)
# =====================================================================
def count_texts(bpe, text_iter, chunk_chars=1_000_000):
    """Metin parçalarını ~1M karakterlik gruplarla tokenize edip sayar."""
    counts = np.zeros(bpe.V, dtype=np.int64)
    buf, n = [], 0
    for t in text_iter:
        buf.append(t)
        n += len(t)
        if n >= chunk_chars:
            counts += _bincount(bpe, buf)
            buf, n = [], 0
    if buf:
        counts += _bincount(bpe, buf)
    return counts


def _bincount(bpe, texts):
    ids = np.fromiter(itertools.chain.from_iterable(bpe.encode_batch(texts)), dtype=np.int64)
    return np.bincount(ids, minlength=bpe.V)


def general_source_iter(name, mb):
    """Genel İngilizce kaynak; ilk çalıştırmada akışla indirilip
    data/vocab_corpus/<name>.txt'ye yazılır (belge başına bir JSON satırı),
    sonraki çalıştırmalarda diskten okunur."""
    path = os.path.join(CORPUS_DIR, f"{name}_{mb}mb.jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
        return
    from datasets import load_dataset
    os.makedirs(CORPUS_DIR, exist_ok=True)
    if name == "wikitext2_train":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        it = (ex["text"] for ex in ds)
    else:
        cfg = {"cosmopedia_v2": "cosmopedia-v2", "fineweb_edu": "fineweb-edu-dedup"}[name]
        ds = load_dataset("HuggingFaceTB/smollm-corpus", cfg, split="train", streaming=True)
        ds = ds.shuffle(seed=0, buffer_size=1000)
        it = (ex["text"] for ex in ds)
    tmp, nbytes = path + ".part", 0
    with open(tmp, "w", encoding="utf-8") as f:
        for text in it:
            f.write(json.dumps(text, ensure_ascii=False) + "\n")
            nbytes += len(text.encode("utf-8"))
            yield text
            if mb > 0 and nbytes >= mb * MiB:
                break
    os.replace(tmp, path)


def general_counts(bpe, sources):
    """Her kaynak için sayım; data/vocab_corpus/counts_*.npy'de önbelleklenir."""
    res = {}
    for name, mb in sources:
        cpath = os.path.join(CORPUS_DIR, f"counts_{name}_{mb}mb_V{bpe.V}.npy")
        if os.path.exists(cpath):
            c = np.load(cpath)
        else:
            log(f"genel korpus sayımı: {name} ({mb} MB)")
            c = count_texts(bpe, general_source_iter(name, mb))
            os.makedirs(CORPUS_DIR, exist_ok=True)
            np.save(cpath, c)
        res[name] = c
        log(f"  {name}: {int(c.sum())} token")
    return res


# =====================================================================
# 4) Seçim: zorunlu küme + kapanış + frekansla doldurma
# =====================================================================
class Selection:
    def __init__(self, bpe, budget):
        self.bpe, self.budget = bpe, budget
        self.kept = {}               # old_id -> neden

    def missing_ancestors(self, t):
        """t'yi eklemek için gereken, henüz korunmayan token'lar (t dahil).
        KAPANIŞ KURALI: ebeveyn ağacında korunan bir düğüme gelince durulur
        (korunan düğümün ataları zaten korunuyor)."""
        need, stack = [], [t]
        seen = set()
        while stack:
            u = stack.pop()
            if u in self.kept or u in seen:
                continue
            seen.add(u)
            need.append(u)
            if u in self.bpe.parents:
                stack.extend(self.bpe.parents[u])
        return need

    def add(self, t, reason, force=False):
        """t'yi ve eksik atalarını ekler. Bütçeyi aşacaksa (force değilse) eklemez."""
        need = self.missing_ancestors(t)
        if not need:
            return True
        if not force and len(self.kept) + len(need) > self.budget:
            return False
        for u in need:
            self.kept[u] = reason if u == t else "closure"
        return True


def select(bpe, budget, mandatory, score, strategy="score"):
    """mandatory: [(neden, [old_id...])], score: np.array(V).

    strategy="score": skora göre azalan sırada ekle (kapanış maliyeti ne olursa olsun).
    strategy="ratio": skor / kapanış maliyeti oranına göre ekle (sırt çantası
        sezgiseli). Maliyet, başka token'lar eklendikçe düşer; bu yüzden "tembel"
        öncelik kuyruğu: en iyiyi çek, maliyetini yeniden hesapla, değiştiyse
        geri koy.
    """
    import heapq
    sel = Selection(bpe, budget)
    for reason, ids in mandatory:
        for t in ids:
            sel.add(t, reason, force=True)
    n_mand = len(sel.kept)
    if n_mand > budget:
        raise SystemExit(f"zorunlu küme (+kapanış) {n_mand} > hedef {budget}")
    if strategy == "score":
        # Skora göre azalan (eşitlikte küçük id önce); skoru 0 olanlar en sonda id sırasıyla
        order = np.lexsort((np.arange(bpe.V), -score))
        for t in order:
            if len(sel.kept) >= budget:
                break
            sel.add(int(t), "frequency" if score[t] > 0 else "fill")
    else:
        children = {}
        for t, (a, b) in bpe.parents.items():
            children.setdefault(a, []).append(t)
            children.setdefault(b, []).append(t)
        heap = [(-score[t] / len(sel.missing_ancestors(t)), t) for t in range(bpe.V)
                if t not in sel.kept and score[t] > 0]
        heapq.heapify(heap)
        while heap and len(sel.kept) < budget:
            key, t = heapq.heappop(heap)
            need = sel.missing_ancestors(t)
            if not need or -score[t] / len(need) != key:
                continue                 # eskimiş kayıt (güncel olanı kuyrukta)
            if not sel.add(t, "frequency"):
                continue                 # bütçeye sığmıyor
            # Yeni eklenenlerin korunmayan torunlarının maliyeti düştü: güncel kayıt ekle
            stack, seen = list(need), set()
            while stack:
                for c in children.get(stack.pop(), []):
                    if c not in sel.kept and c not in seen:
                        seen.add(c)
                        stack.append(c)
                        if score[c] > 0:
                            heapq.heappush(heap, (-score[c] / len(sel.missing_ancestors(c)), c))
        for t in range(bpe.V):           # skoru 0 olanlarla doldur (gerekirse)
            if len(sel.kept) >= budget:
                break
            sel.add(t, "fill")
    assert len(sel.kept) == budget, f"{len(sel.kept)} != {budget}"
    return sel.kept, n_mand


# =====================================================================
# 5) Yeni tokenizer ve model
# =====================================================================
def build_tokenizer_json(bpe, new2old):
    j = json.loads(bpe.backend.to_str())
    old2new = {o: n for n, o in enumerate(new2old)}
    m = j["model"]
    m["vocab"] = {bpe.id2str[o]: n for n, o in enumerate(new2old)}
    # Yalnızca iki ebeveyni VE sonucu korunan merge'ler, orijinal sırasıyla
    keep = []
    for a, b in bpe.merges:
        if all(bpe.vocab[x] in old2new for x in (a, b, a + b)):
            keep.append([a, b])
    m["merges"] = keep
    added = []
    for a in j["added_tokens"]:
        if a["id"] in old2new:
            added.append({**a, "id": old2new[a["id"]]})
    j["added_tokens"] = added
    return j, len(keep)


def save_tokenizer(src_tok, tok_json, out_dir, N):
    src_tok.save_pretrained(out_dir)              # tokenizer_config + chat_template
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok_json, f, ensure_ascii=False, indent=2)
    cfg_path = os.path.join(out_dir, "tokenizer_config.json")
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["vocab_size"] = N
    for k in ("is_local", "local_files_only"):
        cfg.pop(k, None)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    for fn in ("vocab.json", "merges.txt"):       # eski boyutlu kopya kalmasın
        p = os.path.join(out_dir, fn)
        if os.path.exists(p):
            os.remove(p)


def remap_model(src, new2old, old2new, out_dir):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(src, dtype="auto")
    emb = model.get_input_embeddings().weight
    assert model.config.tie_word_embeddings and model.get_output_embeddings().weight.data_ptr() == emb.data_ptr()
    N = len(new2old)
    idx = torch.tensor(new2old, dtype=torch.long)
    with torch.no_grad():
        # ID EŞLEME: yeni satır i = eski satır new2old[i]. new2old artan olduğu
        # için satırları ilk N konuma topla, sonra resize ile kuyruğu kes.
        emb[:N] = emb[idx].clone()
    model.resize_token_embeddings(N, mean_resizing=False)
    assert model.config.vocab_size == N
    assert model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    for cfg in (model.config, model.generation_config):
        for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
            v = getattr(cfg, k, None)
            if v is None:
                continue
            nv = [old2new[x] for x in v] if isinstance(v, list) else old2new[v]
            assert (min(nv) if isinstance(nv, list) else nv) >= 0, f"{k} düşmüş"
            setattr(cfg, k, nv)
    model.save_pretrained(out_dir)
    n_emb = model.get_input_embeddings().weight.numel()
    n_params = sum(p.numel() for p in model.parameters())
    del model
    return n_emb, n_params


# =====================================================================
# 6) Doğrulama
# =====================================================================
def validate(args, bpe, new_dir, new2old, old2new, mand_strings, src_task_jsons):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    new_tok = AutoTokenizer.from_pretrained(new_dir)
    N = len(new2old)
    rep = {}

    # (0) AutoTokenizer ile yüklenen tokenizer, ham tokenizer.json ile aynı mı?
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(os.path.join(new_dir, "tokenizer.json"))
    assert len(new_tok) == N == raw.get_vocab_size(), (len(new_tok), N)
    for i, s in enumerate(CHAT_SPECIALS):
        assert new_tok.convert_tokens_to_ids(s) == i == old2new[bpe.vocab[s]], s
    # eos ve sohbet şablonu kaynakla aynı kalmalı (Instruct: <|im_end|>, base: <|endoftext|>, şablon yok)
    assert new_tok.eos_token == bpe.tok.eos_token and new_tok.chat_template == bpe.tok.chat_template

    wiki = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    wiki_valid = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")["text"])
    test = read_jsonl(TEST_FILE) if os.path.exists(TEST_FILE) else []
    test_texts = [r["text"] for r in test]
    test_jsons = [r["json"] for r in test]
    schema_ex = schema_jsons()
    sets = {"wikitext2_test": [wiki], "wikitext2_valid": [wiki_valid], "schema_json": schema_ex, "test_text": test_texts,
            "test_json": test_jsons, "test_prompt": [prompt_text(t) for t in test_texts],
            "chat": chat_texts(bpe.tok),
            "misc": ["Işığı kapat 🙂 中文 naïve café \t\r\n  x", "<|im_start|>user\nhi<|im_end|>"]}

    # (1) round-trip decode(encode(x)) == x
    for name, texts in sets.items():
        bad = 0
        for x in texts:
            ids = new_tok(x, add_special_tokens=False).input_ids
            assert raw.encode(x, add_special_tokens=False).ids == ids
            bad += new_tok.decode(ids) != x
        log(f"round-trip {name}: {len(texts) - bad}/{len(texts)} doğru")
        rep[f"roundtrip_{name}"] = f"{len(texts) - bad}/{len(texts)}"
        assert bad == 0, f"round-trip hatası: {name}"

    # (2) zorunlu token'lar yeni vocab'da; JSON'lar birebir aynı tokenize ediliyor
    new_vocab = new_tok.get_vocab()
    miss = [s for s in mand_strings if s not in new_vocab]
    assert not miss, f"korunmayan zorunlu token: {miss[:20]}"
    log(f"zorunlu token'ların hepsi yeni vocab'da: {len(mand_strings)}")
    rep["n_mandatory_strings_present"] = len(mand_strings)

    def same_tokens(texts):
        n = 0
        for x in texts:
            old = bpe.encode(x)
            new = new_tok(x, add_special_tokens=False).input_ids
            n += [new2old[i] for i in new] == old
        return n
    for name, texts in [("schema_json", schema_ex), ("train_json", src_task_jsons),
                        ("chat", chat_texts(bpe.tok))]:
        n = same_tokens([t + (IM_END if "json" in name else "") for t in texts])
        log(f"eski ile aynı token dizisi {name}: {n}/{len(texts)}")
        rep[f"same_tokens_{name}"] = f"{n}/{len(texts)}"
        assert n == len(texts), name
    if test_jsons:   # test seçimde kullanılmadı: kapsamı bilgi amaçlı ölçülür
        n = same_tokens([t + IM_END for t in test_jsons])
        log(f"eski ile aynı token dizisi test_json (bilgi, assert yok): {n}/{len(test_jsons)}")
        rep["same_tokens_test_json"] = f"{n}/{len(test_jsons)}"

    # (3) token/bayt oranı
    def tpb(texts, enc):
        nt = sum(len(enc(x)) for x in texts)
        nb = sum(len(x.encode("utf-8")) for x in texts)
        return nt / nb
    enc_new = lambda x: new_tok(x, add_special_tokens=False).input_ids
    for name in ["wikitext2_test", "wikitext2_valid", "test_text", "test_json"]:
        if not sets[name]:
            continue
        o, n = tpb(sets[name], bpe.encode), tpb(sets[name], enc_new)
        rep[f"tpb_old_{name}"], rep[f"tpb_new_{name}"] = round(o, 6), round(n, 6)
        rep[f"tpb_increase_pct_{name}"] = round(100 * (n / o - 1), 3)
        log(f"token/bayt {name}: eski {o:.4f}  yeni {n:.4f}  artış {100 * (n / o - 1):+.2f}%")

    # (4) model: yeni_logit == eski_logit[..., new2old]
    #     Bellek: önce eski modelin logit'leri hesaplanıp saklanır, model silinir,
    #     sonra yeni model yüklenir (aynı anda tek model).
    probes = [prompt_text("Remind me to call mom in 20 minutes") +
              '{"intent":"reminder","slots":{"text":"call mom","in_minutes":20}}' + IM_END,
              wiki[:1500],
              "The thermostat's hysteresis, photosynthesis and Kierkegaard's epistemology."]
    probe_ids = [new_tok(p, add_special_tokens=False).input_ids for p in probes]
    torch.set_grad_enabled(False)
    old = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.float32).eval()
    idx = torch.tensor(new2old)
    old_logits = [old(torch.tensor([[new2old[i] for i in ids]])).logits[0][:, idx].clone() for ids in probe_ids]
    del old
    new = AutoModelForCausalLM.from_pretrained(new_dir, dtype=torch.float32).eval()
    assert new.get_input_embeddings().weight.shape[0] == N
    max_diff, exact = 0.0, True
    for ids, ol in zip(probe_ids, old_logits):
        nl = new(torch.tensor([ids])).logits[0]
        max_diff = max(max_diff, (nl - ol).abs().max().item())
        exact &= torch.equal(nl, ol)
    del new
    log(f"logit testi ({len(probes)} metin, {sum(map(len, probe_ids))} konum): "
        f"max|yeni - eski[new2old]| = {max_diff:.3g}, bit-bit aynı: {exact}")
    rep["logit_max_abs_diff"], rep["logit_bit_exact"] = max_diff, exact
    assert max_diff < 1e-4, "yeniden eşlenmiş model eski modelle tutarsız"
    return rep


# =====================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="HuggingFaceTB/SmolLM2-135M-Instruct", help="HF id veya yerel checkpoint")
    ap.add_argument("--vocab_size", type=int, default=16384)
    ap.add_argument("--task_data", nargs="*", default=[os.path.join(ROOT, "data/commands/train.jsonl")],
                    help="görev EĞİTİM verisi (jsonl, text/json alanları). Test seti verilemez.")
    ap.add_argument("--task_weight", type=float, default=0.5, help="skor = w*p_görev + (1-w)*p_genel")
    ap.add_argument("--general", nargs="*", default=["wikitext2_train:0", "cosmopedia_v2:5", "fineweb_edu:4"],
                    help="ad:MB (0 = tamamı). Adlar: wikitext2_train, cosmopedia_v2, fineweb_edu")
    ap.add_argument("--strategy", choices=["score", "ratio"], default="score",
                    help="frekansla doldurma: skor sırası ya da skor/kapanış-maliyeti oranı")
    ap.add_argument("--drop_code_specials", action="store_true",
                    help="yalnızca <|endoftext|>, <|im_start|>, <|im_end|> tutulur")
    ap.add_argument("--out", default=None, help="varsayılan checkpoints/vocab<N>/<kaynak_adı>")
    ap.add_argument("--csv", default=os.path.join(ROOT, "results/vocab.csv"))
    ap.add_argument("--no_validate", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    src_name = os.path.basename(os.path.normpath(args.src))
    out_dir = args.out or os.path.join(ROOT, f"checkpoints/vocab{args.vocab_size}/{src_name}")
    os.makedirs(out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.src)
    bpe = BPEInfo(tok)
    log(f"kaynak: {args.src}  V={bpe.V}  merge={len(bpe.merges)}  özel={len(bpe.special_ids)}  "
        f"bayt={len(bpe.byte_ids)}/256")

    # --- görev verisi (test seti yasak) ---
    task = []
    for p in args.task_data:
        if os.path.abspath(p) == os.path.abspath(TEST_FILE) or "test" in os.path.basename(p):
            raise SystemExit(f"test seti seçimde kullanılamaz: {p}")
        if os.path.exists(p):
            task += read_jsonl(p)
        else:
            log(f"UYARI: görev verisi yok: {p}")
    task_jsons = [r["json"] for r in task]
    log(f"görev verisi: {len(task)} örnek ({', '.join(map(os.path.basename, args.task_data))})")

    # --- zorunlu küme ---
    specials = bpe.special_ids if not args.drop_code_specials else [bpe.vocab[s] for s in CHAT_SPECIALS]
    json_chars = list('{}[]":,.-') + [str(d) for d in range(10)] + ["true", "false"]
    s_json = schema_jsons()
    mandatory = [
        ("special", specials),
        ("byte", bpe.byte_ids),
        ("chat_template", sorted({i for t in chat_texts(tok) for i in bpe.encode(t)})),
        ("json_schema", sorted({i for t in s_json + json_chars for i in bpe.encode(t + IM_END)}
                               | {i for t in json_chars for i in bpe.encode(t)})),
        ("json_task", sorted({i for t in task_jsons for i in bpe.encode(t + IM_END)})),
    ]
    mand_strings = sorted({bpe.id2str[i] for _, ids in mandatory for i in ids})

    # --- frekanslar ---
    sources = [(s.split(":")[0], int(s.split(":")[1])) for s in args.general]
    gen = general_counts(bpe, sources)
    p_gen = np.mean([c / c.sum() for c in gen.values()], axis=0)
    # görev metni SFT'deki gibi: prompt ve cevap ayrı tokenize edilir
    c_task = count_texts(bpe, itertools.chain((prompt_text(r["text"]) for r in task),
                                             (r["json"] + IM_END for r in task)))
    p_task = c_task / max(c_task.sum(), 1)
    w = args.task_weight if c_task.sum() else 0.0
    score = w * p_task + (1 - w) * p_gen
    score[bpe.special_ids] = 0          # atılan özel token'lar frekansla geri gelmesin

    kept, n_mand = select(bpe, args.vocab_size, mandatory, score, args.strategy)
    reasons = {}
    for r in kept.values():
        reasons[r] = reasons.get(r, 0) + 1
    log(f"seçim: {len(kept)} token, zorunlu(+kapanış)={n_mand}, nedenler={reasons}")

    # --- yeni id'ler: korunanlar ORİJİNAL id sırasıyla ---
    new2old = sorted(kept)
    old2new = [-1] * bpe.V
    for n, o in enumerate(new2old):
        old2new[o] = n
    assert all(old2new[s] == s for s in specials if s < len(specials)), "özel token id'leri kaydı"

    tok_json, n_merges = build_tokenizer_json(bpe, new2old)
    save_tokenizer(tok, tok_json, out_dir, len(new2old))
    log(f"tokenizer: {len(new2old)} token, {n_merges} merge -> {out_dir}")
    n_emb, n_params = remap_model(args.src, new2old, old2new, out_dir)
    with open(os.path.join(out_dir, "vocab_map.json"), "w", encoding="utf-8") as f:
        json.dump({"src": args.src, "old_vocab_size": bpe.V, "new_vocab_size": len(new2old),
                   "new2old": new2old, "old2new": old2new,
                   "reason": [kept[o] for o in new2old]}, f)

    rep = {} if args.no_validate else validate(args, bpe, out_dir, new2old, old2new, mand_strings, task_jsons)

    d = n_emb // len(new2old)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "src": args.src,
        "vocab_size": len(new2old), "n_merges": n_merges,
        "n_special": reasons.get("special", 0), "n_bytes_base": reasons.get("byte", 0),
        "n_chat_template": reasons.get("chat_template", 0), "n_json_schema": reasons.get("json_schema", 0),
        "n_json_task": reasons.get("json_task", 0), "n_frequency": reasons.get("frequency", 0) + reasons.get("fill", 0),
        "n_closure_added": reasons.get("closure", 0), "n_mandatory_with_closure": n_mand,
        "strategy": args.strategy, "n_task_examples": len(task), "task_weight": w, "general": " ".join(args.general),
        **{k: rep.get(k, "") for k in [
            "tpb_old_wikitext2_test", "tpb_new_wikitext2_test", "tpb_increase_pct_wikitext2_test",
            "tpb_increase_pct_wikitext2_valid",
            "tpb_old_test_text", "tpb_new_test_text", "tpb_increase_pct_test_text",
            "tpb_old_test_json", "tpb_new_test_json", "tpb_increase_pct_test_json",
            "same_tokens_test_json", "logit_max_abs_diff", "logit_bit_exact"]},
        "embedding_params": n_emb, "n_params": n_params,
        # memory_budget.py ile aynı: int8 + satır başına fp16 ölçek
        "embedding_int8_MiB": round((len(new2old) * d + 2 * len(new2old)) / MiB, 3),
        "out": os.path.relpath(out_dir, ROOT),
    }
    with open(os.path.join(out_dir, "selection_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "reasons": reasons, "validation": rep, "csv_row": row}, f, indent=2)
    if not args.no_validate:
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        new_file = not os.path.exists(args.csv) or os.path.getsize(args.csv) == 0
        with open(args.csv, "a", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                wr.writeheader()
            wr.writerow(row)
        log(f"-> {args.csv}")
    for k, v in row.items():
        print(f"{k:>34}: {v}")


if __name__ == "__main__":
    main()
