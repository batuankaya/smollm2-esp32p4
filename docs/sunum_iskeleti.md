# Sunum İskeleti (15 Slayt)

Tez metninden ayrı tutulan sunum taslağıdır. Sayılar `docs/tez.md` ile uyumlu hâle getirilmiştir (2026-12-18 denetim düzeltmeleri); bölüm ve tablo numaraları için `docs/tez.md`'ye bakınız.
1. **Başlık ve Problem Tanımı**
   - Mikrodenetleyicide internetsiz LLM çalıştırma hedefi: SmolLM2-135M → ESP32-P4.
   - `256.634` MiB FP16 modelin `[results/memory_budget.csv, satır 2]` `32 MiB` PSRAM'e `[results/esp_mem_budget.csv, satır 9]` sığdırılması ve yerel akıllı ev asistanı görevi.
2. **Proje Mimarisi: İki Hatlı Yaklaşım**
   - Hat A (Komut → JSON, akıllı ev kontrolü) ve Hat B (Base metin, genel dil kalitesi/bpb).
   - Öğretmen (`SmolLM2-360M`) → sıkıştırılmış öğrenci (`SmolLM2-135M`) boru hattı özeti.
3. **Veri Kümeleri ve Sızıntısız Değerlendirme**
   - v2 (`7378` train `[results/data_stats_v2.csv, satır 9]`) → v4 (`21404` train, geniş slot sözlükleri, `16` üslup, gürültü artırımı `[results/v4_colab/data_stats_v4.csv]`).
   - `dev_v3` (`n = 200`, seçim) vs `test_v3` (`n = 223`, kalıcı held-out): v2 train/val'e karşı `exact_dups = 0` `[results/testset_v3_leakage.csv, satır 225]`; v4 derlemesinde `leak_ref_texts = 629` referansına karşı `28` tam (`new_leak_exact`), `9` yakın (`new_leak_near`) ve `6` v2 yakın (`v2_train_leak_near`) eşleşme elendi `[results/v4_colab/data_stats_v4.csv, satır 12, 34-36]`.
4. **Sözlük (Vocab) Küçültme: `49152 → 8k / 16k`**
   - Byte-level BPE'de ebeveyn kapanışı (closure) ve şema/sohbet token'larının korunması (`same_tokens_test_json`: 8k A `203/206`, 16k base `204/206`, 8k base `202/206`; WikiText-2 `tpb` artışı `16k` `%10.37–10.57`, `8k` `%22.23–22.56` `[results/vocab.csv, satır 7-9, 11]`).
   - `0.0` logit farkıyla `[results/vocab.csv, logit_bit_exact=True]` gömme boyutunun `56623104` bayttan (`49152` vocab FP16 `[results/memory_budget.csv, satır 2]`) gerçek `fp32` ölçekli `int8` dışa aktarımda `16k` için `9502720` B (`9.0625` MiB) ve `8k` için **`4751360` B (`4.531` MiB)** düzeyine düşürülmesi `[results/ternary_size.csv, satır 2-7]` (`vocab.csv` `fp16` ölçek tahmini: `9.031` / `4.516` MiB).
5. **Block Influence (BI) ile Katman Budama**
   - ShortGPT metriğiyle en düşük BI'lı orta katmanların belirlenmesi (`30 → 24`: Hat A v2 8k modelinde `12..17` (13170 kalibrasyon tokenı, `bi_scores.csv` satır 92–121); Hat B `12..17`; 49k sözlüklü ilk denemede `5, 12, 13, 14, 15, 17`). Final v4 zincirinin budama kaydı doğrulanamamıştır.
   - Budama sonrası düşüşün (`0.4612` EM `[results/task_eval.csv, satır 42]`) distillation ile geri kazanılması (`0.9126` v2 `test_draft` `[satır 38]` / `0.9148` v4 `test_v3` `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 29]`).
6. **Vocab Uyumlu Bilgi Damıtma (Distillation)**
   - $\alpha \cdot T^2 \cdot \mathrm{KL} + (1 - \alpha) \cdot \mathrm{CE}$ kaybı ve öğretmen logit'lerinin öğrenci sözlüğüne yeniden normalizasyonu.
   - Öğrenci tokenizer'ı + `new2old` ile token-token hizalama ve 12 GB GPU için parça kontrol noktası.
7. **PTQ vs QAT: Neden Ternary QAT Gerekli?**
   - Aynı `8k × 24` modelde eğitimsiz PTQ karşılaştırması (`results/ptq_bits.csv`, satır 2-24):
     - Hat A (`A2_v8k_L24`, `test_draft` / `test_v3` EM): `fp` `0.9175` / `0.5964` → `int8_row` `0.9223` / `0.5964` → `int4_g64` `0.9029` / `0.5605` → `t_row` & `t_row_a8` **`0.0000` / `0.0000`** (incelenen absmean PTQ yapılandırmalarında çöküş).
     - Hat B (`B_v8k_L24`, `ctx = 1024, stride = 512` `bpb`): `fp` `1.1681` → `int8_row` `1.1682` (bpb yalnız 0.0001 arttı) → `int4_g64` `1.2850` → `int4_row` `1.4794` → `t_row` `6.9497` / `t_row_a8` **`7.0681`** (çöküş).
   - `absmean` + STE + gölge FP32 ağırlıklar + `int8` aktivasyon ile QAT geri kazanımı: Hat A v4 `QA4_v8k_L24_e16` `test_v3` EM **`0.8565`** (HF, fp32 gömme; kartta çalışan int8 gömmeli `.bin` PC C motorunda gramerli `0.8520`, `results/c_task_eval.csv`), Hat B `QB_v8k_L24` `1.4467` ve 1B ramp **`1.253621`** `[results/lineB_bpb_ctx1024.csv, satır 5]`.
8. **Dışa Aktarma Formatı (llama2.c v3 / v4) ve Bellek Bütçesi**
   - Gövdede 2 bit/trit paketleme (4 trit/bayt) + satır ölçeği, `int8` gömme, RoPE ters permütasyonu.
   - `256.634` MiB → **`25.364` MiB** `[results/ternary_size.csv, satır 6]`; `32 MiB` PSRAM'de `seq_len = 128` (`4.500` MiB KV) + ağ rezervi ile hesaplanan yükleme marjı `667136` bayt (≈ `0.64` MiB) `[results/esp_mem_budget.csv, satır 15]`.
9. **ESP32-P4 Çıkarım Motoru ve Hızlandırma**
   - 16 MiB mmap sınırının (model bölümünden mmap edilebilen kısım `14614528` bayt ≈ `13.94` MiB) PSRAM tam kopya ile aşılması `[results/esp_mem_budget.csv, satır 9]`.
   - TMAC (`1.561` tok/s) → önek KV önbelleği (`1.7695` tok/s) → PIE SIMD + 2 çekirdek (`2.834` → `2.902` tok/s); hepsi 40 koşu medyanı `[results/esp_compare.csv]`. İlk iki adım eski v2 modeliyle yapıldı (kontrollü ablasyon değil); aynı v2 modeli güncel firmware ile `2.885` tok/s verdi, yani fark firmware'den.
   - Final model, güncel firmware (2026-12-18, `serial_20261218_035658.log`): gramerli **`2.878`**, gramersiz `2.890` tok/s (20'şer koşu medyanı). PC (`runt.exe`, 1 thread): `77.40` tok/s.
10. **PC ↔ Kart Bit-Bit Eşleşme, Deterministik Matematik ve Kod Denetimleri**
    - `newlib` vs `mingw` `libm` (`expf/sinf/cosf/powf`) ULP farkının Hat B'de ayrışmaya yol açması (`6/12` `[results/esp_compare.csv, satır 122-133]`).
    - `llm_math.h` (commit `b985e8e`) ile Hat A `40/40` ve Hat B `12/12` tam eşleşme; denetim düzeltmelerinden (commit `95c9d55`, `f13c2fa`) sonra güncel kaynaktan derlenen firmware ile 2026-12-18'de dört `.bin` kartta yeniden koşuldu: final Hat A `40/40`, v2 Hat A `40/40`, Hat B 1B `12/12`, Hat B eski `12/12` `[results/esp_compare.csv, satır 266-369; results/esp_run_models.csv]`.
    - Ayrışma anındaki logit izi kaydedilmediği için ULP farkı olası mekanizmadır; kesin olan, `llm_math.h` sonrası eşleşmedir.
11. **Kısıtlı Çözümleme: Bayt DFA JSON Grameri**
    - `train/schema.py` kurallarından `1970` durumlu (`175.4` KiB) deterministik bayt otomatı `[results/constrained_timing.csv, satır 6]`.
    - Final modelde değerlendirilen tüm kümelerde **`schema_valid = 1.0000`** ölçüldü (garanti değil: DFA geçerli önek sağlar, tamamlanma uzunluk sınırına bağlı; karşı örnek: `ptq_A2_v8k_L24_g128_i8L0_23_v4.bin` 20 durumun 15'inde şemaya uymadı). `QA4_v8k_L24_e16` `test_draft` EM `0.9515 → 0.9612`, `test_v3` EM `0.8520` (normal `0.8565`) `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90-93]`.
    - Kartta çalışan `.bin` PC C motorunda: `test_v3` gramerli `0.8520`, gramersiz `0.8520`; en uzun üretim 37 token, kartın 48 token sınırı etkilemez `[results/c_task_eval.csv]`.
12. **Hat A Ana Sonuçları (v4 Sıkıştırma Yolculuğu)**
    - `test_v3` (`n = 223`) EM: SFT 360M `0.9327` / SFT 135M `0.9058` → distill `A4_v8k_L24` `0.9148` → ternary QAT `QA4_v8k_L24` `0.8251` → 16-epoch `QA4_v8k_L24_e16` `0.8565` (gramerli `0.8520`, `schema_valid = 1.0000`) `[results/v4_colab/lineA_v4_task_eval_v4.csv]`.
    - v2 (`0.3946`) → v4 (`0.8251` aynı epoch / `0.8565` `e16`) sıçraması: verinin önemli etken olduğuna işaret eden bulgular var (SFT öğrencisi `0.7489 → 0.9058`, distill `0.6009 → 0.9148`), ancak öğretmen, seçim ölçütü ve eğitim süresi de değiştiği için bu bir hipotez.
    - Kontrol noktası seçimi `dev_v3` ile; ancak v2'nin `test_v3` hata analizi v4 veri tasarımına geri bildirim verdi, `test_v3` tamamen görülmemiş test değil.
13. **Hat B Hız–Kalite Eğrisi (`ctx = 1024` vs `ctx = 2048`)**
    - Tüm 6 `vocab × katman` adayı (`results/lineB_bpb_ctx1024.csv`, `results/main_table_B_sub.csv`):
      - Boyut / aynı şekilli Hat A `.bin` PC hızı (2026-12-18, `runt`, 1 thread): `16k×30` `35.10` MiB (`55.07` tok/s) → `8k×24` `25.36` MiB (`79.35` tok/s) → `8k×20` `21.89` MiB (`87.14` tok/s); şekil referansıdır, tekrarlar arası sapma birkaç tok/s.
      - Kalite (`bpb`, `ctx = 1024`): `base135` `0.915076` → `distill_B_v8k_L24` `1.168405` → ilk QAT `1.446729` → 1B kademeli QAT **`1.253621`** (kartta `12/12`, güncel firmware ile `2.891` tok/s); `B_v16k_L24_CEonly` (`1.080603`) > KD (`1.096337`).
    - Uzun bağlam: `QB_v8k_L24_1B_ramp` `ctx = 2048`'de `1.491683` ile eski QAT'tan (`1.453300`) geride; iki model de `seq_len = 1024` ile eğitildiğinden nedeni ayrıştırılmadı `[results/qat_bpb.csv, satır 5, 8]`; açık uçlu üretim sınırları (tekrar, olgusal hata).
14. **Uçtan Uca Süre Ölçümü ve 3B Akıllı Ev Demosu**
    - Mimari: ESP32-P4 + ESP32-C6 (`esp_hosted`) → HTTP `POST /api/command` → Python sunucu + SSE + Three.js 3B ev (MQTT yerine HTTP seçimi).
    - Gerçek kart ölçümü (`results/e2e_latency.csv`, `14` komut × `3` = `42/42` doğru JSON, satır 44-46):
      - Medyan toplam (`total_ms`): **`10131.25` ms** (min `5702.0`, max `14434.6`); `to_reply_ms` `10216.75` ms.
      - Bileşen medyanları (ayrı hesaplandı, toplanmaz): model üretimi `gen_ms` **`10064.75` ms** (`prefill` `4115.75` + `decode` `6260.3`, medyan `2.94` tok/s), seri `29.0` ms, Wi-Fi `post_rtt_ms` **`255.9` ms** (`post_up` `48.9` + `post_down` `165.8`).
      - Sonuç: sürenin neredeyse tamamı model üretimi; Wi-Fi ağ yükü ihmal edilebilir.
15. **Sınırlılıklar, Gelecek İş ve Sonuç**
    - Kart `2.878` tok/s (gramerli, 20 koşu medyanı) ile `2.94` (demo, e2e) tok/s hız (medyan `10131.25` ms toplam gecikme `[results/e2e_latency.csv, satır 44]`), `seq_len = 128` sınırı (`demo` hesaplanan yükleme marjı `667136` bayt ≈ `0.64` MiB `[results/esp_mem_budget.csv, satır 15]`); gelecek iş olarak PIE/bellek hız optimizasyonu, `seq_len = 2048` uzun bağlam kademeli QAT eğitimi ve cihaz üstü ses (WakeNet + ASR/TTS).
    - Benzer çalışma PFor [18] (sıfırdan 180.9M PLE-MoE, bildirilen ~9 tok/s, protokol ve nicel kalite yok) ile görev ve protokol farklı olduğundan doğrudan sıralama yapılamaz; eğitim maliyeti de karşılaştırılamaz (Bölüm 6.7).
    - İnternetsiz mikrodenetleyicide çalışan, PC ile bit-bit doğrulanmış tam sıkıştırma ve demo hattının özeti.

