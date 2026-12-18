# 5. BULGULAR

Bu bölümde önce iki hattın ana karşılaştırma tabloları verilmiş, ardından her aşamanın sonuçları ayrıntılandırılmıştır. Ana tablolar `eval/main_table.py` betiği tarafından doğrudan `results/*.csv` dosyalarından üretilmiştir. CSV'de karşılığı olmayan hücreler "ölçülmedi" olarak bırakılmış, karta sığmayan modellerin kart hücrelerine "sığmaz" yazılmıştır. Ana tabloların tüm sütunlarını içeren tam hâli ve her hücrenin kaynağı Ek B'de verilmiştir.

## 5.1 Ana Karşılaştırma Tabloları

### 5.1.1 Hat A: Komut → JSON

Tablo 5.1, Hat A'daki sıkıştırma aşamalarını sırasıyla göstermektedir. v4 zincirinde ayrı sözlük-yalnız ve budama-yalnız ölçümü yapılmamıştır; bu aşamalar yalnız v2 zincirinden gösterilmiştir. Aşama sırası: orijinal model → SFT → sözlük → budama → damıtma → PTQ → ternary QAT → gramer → kart. "Veri" sütununda v2 ilk veri zincirini, v4 Colab'da yeniden eğitilen zinciri gösterir. Final model v4 zincirindendir. "draft" sütunları test_draft (n = 206), "v3 EM" sütunu ise kalıcı held-out test_v3 (n = 223) sonuçlarıdır. İki kümenin büyüklüğü ve zorluğu farklıdır. v4 zincirinde ayrı bir sözlük-yalnız veya budama-yalnız ölçümü yoktur, bu aşamalar v2 zincirinden gösterilmiştir.

**Tablo 5.1.** Hat A ana karşılaştırması (özet görünüm).

| # | Aşama | Veri | Vocab × katman | Boyut (MiB) | draft EM | draft slot F1 | v3 EM | PC tok/s | Kart tok/s | Kart = PC |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Orijinal (SFT öncesi) | – | 49152 × 30 | 256.6 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 2 | SFT 135M | v2 | 49152 × 30 | 256.6 | 0.9223 | 0.9623 | 0.7489 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | SFT 135M | v4 | 49152 × 30 | 256.6 | 0.9612 | 0.9760 | 0.9058 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | SFT öğretmen 360M | v2 | 49152 × 32 | ölçülmedi | 0.9223 | 0.9576 | 0.8296 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | SFT öğretmen 360M | v4 | 49152 × 32 | ölçülmedi | 0.9417 | 0.9660 | 0.9327 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | Sözlük küçültme | v2 | 16384 × 30 | 220.6 | 0.9223 | 0.9640 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | Sözlük küçültme | v2 | 8192 × 30 | 211.6 | 0.9126 | 0.9538 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | Budama (damıtmasız) | v2 | 8192 × 24 | 171.1 | 0.4612 | 0.6104 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | Damıtma | v2 | 8192 × 24 | 171.1 | 0.9126 | 0.9448 | 0.6009 | ölçülmedi | sığmaz | uygulanamaz |
| 10 | Damıtma | v4 | 8192 × 24 | 171.1 | 0.9709 | 0.9829 | 0.9148 | ölçülmedi | sığmaz | uygulanamaz |
| 11 | PTQ ternary (eğitimsiz) | v2 | 16384 × 30 | 35.10 | 0.0000 | 0.0000 | ölçülmedi | 54.40 | sığmaz | uygulanamaz |
| 12 | PTQ int8_row | v2 | 8192 × 24 | 85.9 | 0.9223 | 0.9501 | 0.5964 | ölçülmedi | sığmaz | uygulanamaz |
| 13 | PTQ int4_row | v2 | 8192 × 24 | 48.2 | 0.9029 | 0.9432 | 0.5022 | ölçülmedi | sığmaz | uygulanamaz |
| 14 | PTQ int4_g64 | v2 | 8192 × 24 | 48.2 | 0.9029 | 0.9468 | 0.5605 | ölçülmedi | sığmaz | uygulanamaz |
| 15 | PTQ t_row | v2 | 8192 × 24 | 38.83 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 16 | PTQ t_row_a8 | v2 | 8192 × 24 | 38.83 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 17 | Ternary QAT | v2 | 8192 × 24 | 25.36 | 0.8689 | 0.9107 | 0.3946 | 79.35 | 2.887 | 20/20 |
| 18 | Ternary QAT | v4 | 8192 × 24 | 25.36 | 0.9466 | 0.9677 | 0.8251 | ölçülmedi | ölçülmedi | ölçülmedi |
| 19 | Ternary QAT, e16 (FINAL) | v4 | 8192 × 24 | 25.36 | 0.9515 | 0.9694 | 0.8565 | 77.40 | kart satırında | kart satırında |
| 20 | Kısıtlı çözümleme (gramer) | v4 | 8192 × 24 | 25.36 | 0.9612 | 0.9744 | 0.8520 | 77.40 | kart satırında | kart satırında |
| 21 | ESP32-P4 kartı (gramerli) | v4 | 8192 × 24 | 25.36 | 0.9563ᵇ | 0.9710ᵇ | 0.8520ᵇ | 77.40 | 2.878 | 20/20 |
| 22 | ESP32-P4 kartı (gramersiz) | v4 | 8192 × 24 | 25.36 | 0.9515ᵇ | 0.9694ᵇ | 0.8520ᵇ | 77.40 | 2.890 | 20/20 |

*Kaynak:* `results/main_table.md`, `results/main_table_A.csv` (tam tablo ve hücre kaynakları: Ek B, Tablo B.1).

ᵇ Kart satırlarının kalite sütunları HF değil, kartta çalışan `.bin` dosyasının (int8 gömme) kartla token düzeyinde aynı çıktıyı veren PC C motorundaki (`runt.exe`) ölçümüdür (`results/c_task_eval.csv`). Satır 20 ile 21 arasında draft EM'de fark gözlenmiştir (0.9612 / 0.9563); gömme biçimi ile değerlendirme motoru birlikte değiştiğinden fark ayrıştırılmamıştır. test_v3 EM ikisinde de 0.8520'dir.

Hız ve "kart = PC" sütunları yalnızca o satırın kendi `.bin` dosyası ölçülmüşse doludur; aynı şekilli başka bir modelin değeri yazılmamıştır (Ek B.4, B.5). PC hızı `runt.exe` ile 1 iş parçacığında, 64 token üretimde ölçülmüştür. Kart hızı EOS'ta duran üretimde ölçüldüğünden üretim uzunluğuna bağlıdır. Final QAT ve gramer satırlarında "kart satırında" yazar; bu `.bin`'in kart ölçümü satır 21–22'dedir. Satır 17'deki v2 QAT modeli, karşılaştırma için 2026-12-18'de güncel donanım yazılımıyla kartta koşturulmuştur. Koşu ile model eşlemesi `results/esp_run_models.csv` dosyasındadır.

"sığmaz": mevcut yükleme yöntemi modelin tamamını PSRAM'e kopyaladığından, ağırlıkları tek başına kartın 32 MiB'lık PSRAM'inden (33554432 bayt, `esp_mem_budget.csv`) büyük olan model kartta çalışamaz; bu satırlarda "kart = PC" uygulanamaz. PTQ t_row satırları: kart motorunda fp32 aktivasyon yolu vardır, ancak bu yapılandırmalarda gömme fp32'dir ve `.bin` olarak dışa aktarılmamıştır. Boyutları, ternary gövdeye fp32 gömme eklenerek hesaplanmıştır (teorik); 8k × 24'te bile PSRAM'i aştıkları için kart hücreleri "sığmaz"dır, PC hızı ölçülmemiştir.

Kart değerleri, ilgili `.bin` dosyasının tüm denemeleri eşleşen en yeni kart koşusundandır. Final model için bu koşu, kart güncel donanım yazılımıyla yeniden yüklendikten sonra yapılan `serial_20261218_035658.log`'dur: gramerli 20 denemenin medyanı 2.8785 (tabloda 2.878), gramersiz 20 denemenin medyanı 2.89. Bu değerler 2026-12-03 koşusuyla (`serial_20261203_165346.log`) aynıdır (Ek D.5).

### 5.1.2 Hat B: Genel Metin

Tablo 5.2, temel modelin aynı sıkıştırma adımlarından geçtikten sonraki genel dil modelleme kalitesini gösterir. bpb değerlerinde düşük değer daha iyidir.

**Tablo 5.2.** Hat B ana karşılaştırması (özet görünüm).

| # | Aşama | Vocab × katman | Boyut (MiB) | bpb ctx1024 | bpb ctx2048 | PC tok/s | Kart tok/s | Kart = PC |
|---|---|---|---|---|---|---|---|---|
| 1 | Orijinal temel model | 49152 × 30 | 256.6 | 0.9151 | 0.8906 | ölçülmedi | sığmaz | uygulanamaz |
| 2 | Sözlük küçültme | 16384 × 30 | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | Sözlük küçültme | 8192 × 30 | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | Budama (damıtmasız) | 49152 × 24 | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | Damıtma | 8192 × 24 | 171.1 | 1.1684 | 1.1393 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | PTQ int8_row | 8192 × 24 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | PTQ int4_row | 8192 × 24 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | PTQ int4_g64 | 8192 × 24 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | PTQ t_row | 8192 × 24 | 38.83 | 6.9497 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 10 | PTQ t_row_a8 | 8192 × 24 | 38.83 | 7.0681 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 11 | PTQ int8_row | 16384 × 30 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 12 | PTQ int4_row | 16384 × 30 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 13 | PTQ int4_g64 | 16384 × 30 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 14 | PTQ t_row | 16384 × 30 | 62.04 | 5.5828 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 15 | PTQ t_row_a8 | 16384 × 30 | 62.04 | 5.6158 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 16 | Ternary QAT (eski, 100M token) | 8192 × 24 | 25.36 | 1.4467 | 1.4533 | 78.85 | 2.895 | 12/12 |
| 17 | Ternary QAT (yeni, 1B token, kademeli) | 8192 × 24 | 25.36 | 1.2536 | 1.4917 | 79.15 | kart satırında | kart satırında |
| 18 | ESP32-P4 kartı | 8192 × 24 | 25.36 | ölçülmedi | ölçülmedi | 79.15 | 2.891 | 12/12 |

*Kaynak:* `results/main_table.md`, `results/main_table_B.csv` (tam tablo: Ek B, Tablo B.2). bpb ctx1024 = ctx 1024 / stride 512, bpb ctx2048 = ctx 2048 / stride 1024 protokolü. Tüm bpb ölçümleri `fp32` ile yapılmıştır.

Kart satırında (18) bpb kartta ya da C motorunda ölçülmemiştir; HF değeri satır 17'dedir. Satır 16'daki eski 100M QAT modeli de 2026-12-18'de dışa aktarılıp kartta koşturulmuştur. Hız sütunları, "ölçülmedi", "sığmaz" ve t_row için Tablo 5.1'in altındaki açıklamalar geçerlidir.

## 5.2 Hat A: Aşamalı Sıkıştırma Sonuçları

**SFT öncesi ve sonrası.** İnce ayar yapılmamış SmolLM2-135M-Instruct, test_draft üzerinde yalnızca 0.0049 json_valid ve 0.0000 EM almıştır. Model görevi hiç bilmemektedir. v2 verisiyle yapılan SFT sonrasında test_draft EM 0.9223 (intent 0.9854, slot F1 0.9623), test_v3 EM 0.7489 olmuştur. v4 verisiyle yeniden eğitilen `smol135_v4` ise test_draft'ta 0.9612, test_v3'te 0.9058 EM almıştır (schema_valid 1.0000). v4 öğretmeni `smol360_v4`, test_v3'te 0.9327 EM elde etmiştir.

**Sözlük küçültme (eğitimsiz).** v2 SFT modelinde yalnızca sözlük 49152'den 16384'e indirildiğinde test_draft EM 0.9223 olarak aynen korunmuştur. 8192'de EM 0.9126 olmuştur (intent 0.9806, slot F1 0.9538).

**Katman budama ve damıtma.** 8192 sözlüklü v2 modelden 6 katman silindiğinde, damıtma yapılmadan test_draft EM 0.4612'ye düşmüştür. 10 katman silindiğinde (L20) EM 0.0340'a çökmüştür. Damıtma sonrasında (`A2_v8k_L24`) test_draft EM 0.9126'ya geri kazanılmıştır. v4 zincirinde damıtılan `A4_v8k_L24` modeli test_draft'ta 0.9709, test_v3'te 0.9148 EM almıştır.

Şekil 5.1, test_v3 üzerindeki EM'in iki veri zincirinde aşamalara göre değişimini gösterir.

![Şekil 5.1. Hat A'da test_v3 (n = 223) tam eşleşme oranının sıkıştırma aşamalarına göre değişimi. v2 zincirinde 16 epoch'luk QAT yapılmamıştır; v2 QAT'ın gramerli test_v3 değerlendirmesi (EM 0.3901, `task_eval.csv`, satır 93) şekilde gösterilmemiştir. Kaynak: task_eval.csv, v4_colab/lineA_v4_task_eval_v4.csv.](figures/sekil_5_1_hatA_em.png)

## 5.3 Eğitim Sonrası Kuantizasyon (PTQ) ile Ternary QAT'ın Karşılaştırılması

Aynı 8k × 24 FP32 checkpoint'ine eğitimsiz PTQ uygulanmış ve sonuç aynı mimarideki ternary QAT modelleriyle karşılaştırılmıştır. PTQ yalnızca bloklardaki doğrusal ağırlıklara uygulanmış, gömme FP32 bırakılmıştır.

**Tablo 5.3.** Hat A'da PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (`A2_v8k_L24`).

| Yapılandırma | Ağırlık | Aktivasyon | Küme (n) | EM | json_valid | intent_acc | slot_f1 | answer_ce |
|---|---|---|---|---|---|---|---|---|
| fp | fp32 | fp32 | test_draft (206) | 0.9175 | 1.0000 | 0.9757 | 0.9483 | 0.0223 |
| fp | fp32 | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8969 | 0.7399 | 0.1575 |
| int8_row | int8, satır | fp32 | test_draft (206) | 0.9223 | 1.0000 | 0.9806 | 0.9501 | 0.0224 |
| int8_row | int8, satır | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8924 | 0.7352 | 0.1565 |
| int4_row | int4, satır | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9709 | 0.9432 | 0.0292 |
| int4_row | int4, satır | fp32 | test_v3 (223) | 0.5022 | 1.0000 | 0.9013 | 0.6926 | 0.2069 |
| int4_g64 | int4, g64 | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9757 | 0.9468 | 0.0239 |
| int4_g64 | int4, g64 | fp32 | test_v3 (223) | 0.5605 | 1.0000 | 0.9148 | 0.7228 | 0.1911 |
| t_row | ternary, satır | fp32 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2473 |
| t_row | ternary, satır | fp32 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2612 |
| t_row_a8 | ternary, satır | int8 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0171 |
| t_row_a8 | ternary, satır | int8 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0456 |
| QAT (`QA_v8k_L24`, v2) | ternary QAT | int8 | test_draft (206) | 0.8689 | 1.0000 | 0.9660 | 0.9107 | 0.0748 |
| QAT (`QA_v8k_L24`, v2) | ternary QAT | int8 | test_v3 (223) | 0.3946 | 0.9776 | 0.8117 | 0.5814 | 0.7518 |
| QAT (`QA4_v8k_L24_e16`, v4) | ternary QAT | int8 | test_draft (206) | 0.9563 | 1.0000 | 0.9951 | 0.9728 | 0.0132 |
| QAT (`QA4_v8k_L24_e16`, v4) | ternary QAT | int8 | test_v3 (223) | 0.8520 | 1.0000 | 0.9641 | 0.9073 | 0.0395 |

*Kaynak:* `results/ptq_bits.csv`, satır 2–17. Tüm satırlarda gömme FP32'dir ve ölçüm `fp32` ile yapılmıştır.

int8 PTQ, FP32 ile neredeyse aynı sonucu vermiştir. int4 PTQ yalnızca sınırlı bir kayba yol açmıştır. Buna karşılık eğitimsiz ternary PTQ her iki kümede de 0.0000 json_valid ve 0.0000 EM ile tamamen çökmüştür. Cevap üzerindeki çapraz entropi (answer_ce) 0.0223'ten 14.2473–15.0171 aralığına çıkmıştır. Aynı çöküş 16k × 30 modelinde (`A2_v16k_L30`) de gözlenmiştir: EM 0.0000, answer_ce 0.0148'den 16.4128–18.7741 aralığına.

**Tablo 5.4.** Hat B'de PTQ bit genişliği ile ternary QAT'ın karşılaştırılması (WikiText-2 test, ctx 1024 / stride 512).

| Model | Yapılandırma | Ağırlık | Aktivasyon | n_tokens | bpb | token_ppl |
|---|---|---|---|---|---|---|
| B_v8k_L24 | fp | fp32 | fp32 | 370693 | 1.1681 | 16.8108 |
| B_v8k_L24 | int8_row | int8 | fp32 | 370693 | 1.1682 | 16.8162 |
| B_v8k_L24 | int4_row | int4 | fp32 | 370693 | 1.4794 | 35.6629 |
| B_v8k_L24 | int4_g64 | int4 | fp32 | 370693 | 1.2850 | 22.2965 |
| B_v8k_L24 | t_row | ternary | fp32 | 370693 | 6.9497 | 19573164.1690 |
| B_v8k_L24 | t_row_a8 | ternary | int8 | 370693 | 7.0681 | 26056009.8972 |
| B_v8k_L24 (`QB_v8k_L24`) | QAT | ternary QAT | int8 | 370693 | 1.4467 | 32.9551 |
| B_v16k_L30 | fp | fp32 | fp32 | 334717 | 1.0161 | 15.1591 |
| B_v16k_L30 | int8_row | int8 | fp32 | 334717 | 1.0164 | 15.1731 |
| B_v16k_L30 | int4_row | int4 | fp32 | 334717 | 1.2903 | 31.5679 |
| B_v16k_L30 | int4_g64 | int4 | fp32 | 334717 | 1.1255 | 20.3131 |
| B_v16k_L30 | t_row | ternary | fp32 | 334717 | 5.5828 | 3069784.1501 |
| B_v16k_L30 | t_row_a8 | ternary | int8 | 334717 | 5.6158 | 3352904.7674 |
| B_v16k_L30 (`QB_v16k_L30`) | QAT | ternary QAT | int8 | 334717 | 1.3401 | 36.0719 |

*Kaynak:* `results/ptq_bits.csv`, satır 18–31 (gömme FP32).

Hat B'de de benzer bir örüntü görülmüştür: int8 bpb'yi yalnızca 0.0001–0.0003 artırmıştır (1.1681 → 1.1682, 1.0161 → 1.0164), int4 belirgin kayıp vermiştir (8k × 24'te satır ölçekle 1.4794, g64 ile 1.2850), ternary PTQ ise bpb'yi 5.58–7.07 aralığına çıkararak modeli kullanılamaz hâle getirmiştir. Bu sonuçlar, incelenen absmean tabanlı ternary PTQ yapılandırmalarının yetersiz kaldığını ve QAT'ın kaliteyi büyük ölçüde geri kazandırdığını göstermektedir (Bölüm 6.1); tüm olası ternary PTQ yöntemleri denenmemiştir.

## 5.4 Hat A: Ternary QAT ve Kısıtlı Çözümleme

**v2 QAT.** v2 verisiyle eğitilen `QA_v8k_L24`, test_draft'ta 0.8689 EM almasına karşın test_v3'te yalnızca 0.3946 EM'de kalmıştır. Hata analizinde test_v3'te eğitimde görülmemiş slot değeri içeren 90 örnek bulunmuştur. Gramerli `QA_v8k_L24` bu örneklerin yalnızca 2'sinde (2/90) tam eşleşme sağlayabilmiştir. Bu bulgu v4 verisinin üretilmesine yol açmıştır (Bölüm 3.2.2). Dolayısıyla test_v3, yöntem geliştirmeye geri bildirim vermiş bir kümedir (Bölüm 3.2.3).

**v4 QAT adayları.** Tablo 5.5, v4 verisiyle eğitilen QAT adaylarının dev_v3 (seçim kümesi, n = 200) ve test_v3 sonuçlarını göstermektedir. dev_v3'te en yüksek EM final modele aittir (0.8150).

**Tablo 5.5.** v4 ternary QAT adaylarının dev_v3 (n = 200) ve test_v3 (n = 223) sonuçları (normal çözümleme).

| Aday | Vocab × katman | Ölçek | Eğitim bütçesi | dev_v3 EM | test_v3 EM |
|---|---|---|---|---|---|
| `QA4_v8k_L24` | 8192 × 24 | satır | standart (6690 adım) | 0.7950 | 0.8251 |
| `QA4_v8k_L24_e16` (FINAL) | 8192 × 24 | satır | en fazla 16 epoch, erken durdurma | 0.8150 | 0.8565 |
| `QA4_v16k_L24` | 16384 × 24 | satır | standart | 0.7700 | 0.8610 |
| `QA4_v16k_L20` | 16384 × 20 | satır | standart | 0.7600 | 0.8341 |
| `QA4_v16k_L30` | 16384 × 30 | satır | standart | 0.7500 | 0.8206 |
| `QA4_v8k_L30` | 8192 × 30 | satır | standart | 0.7450 | 0.7892 |
| `QA4g128_v8k_L24` | 8192 × 24 | grup 128, FP16 | standart | 0.7700 | 0.8341 |
| `QA4g128_v16k_L24` | 16384 × 24 | grup 128, FP16 | standart | 0.7850 | 0.8565 |

*Kaynak:* test_v3: `results/v4_colab/lineA_v4_task_eval_v4.csv` (satır 60, 90, 66, 84, 72, 78, 96, 102); dev_v3: `results/v4_colab/lineA_v4_v4_summary.csv` (`normal_em__dev3`, satır 9–16). Final modelin en iyi adımı 7705, durma adımı 10385'tir (Ek C).

Final model olarak `QA4_v8k_L24_e16` seçilmiştir. Seçimde dev_v3 EM'i 0.8150'dir. Model Colab FP32 değerlendirmesinde test_v3'te 0.8565, test_draft'ta 0.9515 EM almıştır. Yerel PC'deki FP32 değerlendirmede (Tablo 5.3) değerler test_draft için 0.9563, test_v3 için 0.8520'dir. İki ölçüm arasında her kümede birer örneklik fark vardır (1/206 = 0.0049, 1/223 = 0.0045). Bu farkın nedeni doğrulanmamıştır (Ek D). 8k × 24 mimarisinin seçilme gerekçesi Bölüm 6.2'de tartışılmıştır.

**Kısıtlı çözümleme.** Final modelde gramer maskesi açıldığında schema_valid test_draft'ta 0.9951'den 1.0000'a, test_v3'te 0.9955'ten 1.0000'a çıkmıştır. Gramerli çözümlemede EM test_draft'ta 0.9515'ten 0.9612'ye yükselmiş, test_v3'te 0.8565'ten 0.8520'ye düşmüştür. test_v3'teki bu tek örneklik fark (0.0045), nedeni doğrulanmamış ölçüm farkıyla aynı büyüklüktedir. Bu nedenle anlamlı bir kalite kaybı olarak yorumlanmamıştır. Kısıtlı çözümlemenin asıl kazanımı, final modelde değerlendirilen kümelerde schema_valid'in 1.0000 ölçülmesidir. Bu bir garanti değildir: DFA her adımda geçerli bir önek üretilmesini sağlar, ancak çıktı uzunluk sınırına ulaşmadan tamamlanmazsa JSON yarım kalabilir. Nitekim karışık hassasiyetli bir PTQ modelinde (`ptq_A2_v8k_L24_g128_i8L0_23_v4.bin`) 20 örneğin 15'inde çıktı şemaya uymamıştır; Python ve C çıktıları aynı olduğu hâlde JSON 48 token sınırında tamamlanmamıştır (`ternary_constrained_check.csv`, satır 142–161).

## 5.5 Hat B: Genel Dil Modelleme Sonuçları

Tablo 5.6, tüm Hat B adaylarını ana protokolde (ctx 1024 / stride 512) bpb'ye göre sıralar.

**Tablo 5.6.** Tüm Hat B adaylarının WikiText-2 test bpb değerleri (ctx 1024 / stride 512).

| Model | Vocab | Parametre | n_tokens | bpb | token_ppl |
|---|---|---|---|---|---|
| Orijinal SmolLM2-135M | 49152 | 134515008 | 303268 | 0.915076 | 14.9130 |
| Damıtma `B_v16k_L30` | 16384 | 115640640 | 334717 | 1.016088 | 15.1591 |
| Damıtma `B_v16k_L24_CEonly` | 16384 | 94400064 | 334717 | 1.080603 | 18.0152 |
| Damıtma `B_v8k_L30` | 8192 | 110922048 | 370693 | 1.085572 | 13.7719 |
| Damıtma `B_v16k_L24` | 16384 | 94400064 | 334717 | 1.096337 | 18.7898 |
| Damıtma `B_v8k_L24` | 8192 | 89681472 | 370693 | 1.168405 | 16.8229 |
| Damıtma `B_v16k_L20` | 16384 | 80239680 | 334717 | 1.181277 | 23.5842 |
| Damıtma `B_v8k_L20` | 8192 | 75521088 | 370693 | 1.250550 | 20.5158 |
| QAT `QB_v8k_L24_1B_ramp` | 8192 | 89681472 | 370693 | 1.253621 | 20.6686 |
| QAT `QB_v16k_L30` | 16384 | 115640640 | 334717 | 1.340099 | 36.0719 |
| QAT `QB_v16k_L24` | 16384 | 94400064 | 334717 | 1.388535 | 41.0630 |
| QAT `QB_v8k_L30` | 8192 | 110922048 | 370693 | 1.413087 | 30.3826 |
| QAT `QB_v16k_L20` | 16384 | 80239680 | 334717 | 1.431177 | 46.0257 |
| QAT `QB_v8k_L24` (eski) | 8192 | 89681472 | 370693 | 1.446729 | 32.9551 |
| QAT `QB_v8k_L20` | 8192 | 75521088 | 370693 | 1.481030 | 35.8023 |

*Kaynak:* `results/lineB_bpb_ctx1024.csv`, satır 2–16 (`fp32`, n_bytes = 1292013).

**Tablo 5.7.** Hat B adaylarının vocab × katman hız–kalite karşılaştırması.

| Vocab × katman | Parametre | Damıtma bpb (1024) | QAT bpb (1024) | QAT-1B bpb (1024) | Damıtma bpb (2048) | QAT bpb (2048) | QAT-1B bpb (2048) | Boyut (MiB) | Hat A şekil ref. PC tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 8192 × 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | ölçülmedi | 30.57 | 64.68 |
| 8192 × 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 1.4917 | 25.36 | 79.35 |
| 8192 × 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | ölçülmedi | 21.89 | 87.14 |
| 16384 × 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | ölçülmedi | 35.10 | 55.07 |
| 16384 × 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | ölçülmedi | 29.89 | 64.95 |
| 16384 × 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | ölçülmedi | 26.42 | 72.83 |

*Kaynak:* `results/main_table.md`, `results/main_table_B_sub.csv`. "QAT" sütunları ilk QAT kuyruğudur (her biri yaklaşık 100M token). Boyut, v3 `.bin` dosyasının boyutudur. Son sütun, aynı şekildeki Hat A `.bin` dosyasının (`QA_<vocab>_L<katman>_t2.bin`) PC hızıdır. 8k × 24 dışındaki Hat B adaylarının `.bin` dosyası yoktur; tutarlılık için tüm satırlarda bu referans verilmiştir (8k × 24 Hat B `.bin` dosyalarının kendi hızları Tablo 5.2'dedir) (`runt`, tek iş parçacığı, 2026-12-18); ölçülen modelin hızı değil, şeklin kaba bir referansıdır (Ek B.4).

![Şekil 5.2. Hat B'de altı vocab × katman mimarisi için FP damıtma ve ternary QAT bpb değerleri (ctx 1024 / stride 512). Düşük değer daha iyidir. Kesikli çizgi orijinal modeldir. Kaynak: lineB_bpb_ctx1024.csv.](figures/sekil_5_2_hatB_bpb.png)

Hat B'nin özet bulguları şunlardır:

- **ctx 2048 protokolünde başlangıç adımları:** Orijinal model 0.890559 bpb almıştır. Eğitimsiz sözlük küçültme bu değeri 16384'te 1.061947'ye, 8192'de 1.258128'e çıkarmıştır. Damıtmasız budama (49152 sözlük) L24'te 1.318305, L20'de 2.009835, L15'te 3.183828 bpb vermiştir.
- **100M token damıtma (ctx 2048):** Sözlük ve budama sonrasında 100007936 token damıtma ile bpb değerleri şöyle olmuştur: `B_v16k_L30` 0.986273, `B_v16k_L24` 1.070771, `B_v8k_L30` 1.051780, `B_v8k_L24` 1.139313, `B_v16k_L20` 1.157498, `B_v8k_L20` 1.223929. Öğretmensiz, yalnızca CE ile eğitilen `B_v16k_L24_CEonly` 1.054176 bpb ile aynı bütçedeki KD'li `B_v16k_L24`'ün (1.070771) biraz önünde kalmıştır. Aynı eğilim ctx 1024'te de görülmüştür (1.080603'e karşı 1.096337).
- **1B token kademeli QAT:** ctx 1024 protokolünde 8k × 24 modeli 1.253621 bpb'ye inmiş ve FP damıtma modeline (1.168405) belirgin biçimde yaklaşmıştır. Eski QAT'ın değeri 1.446729'dur. Ancak ctx 2048 protokolünde aynı model 1.491683 bpb (token_ppl 36.7357) vermiştir ve eski QAT'tan (1.453300) daha kötüdür. Eski QAT da seq_len = 1024 ile eğitildiğinden bu bozulmanın nedeni yalnızca eğitim bağlamı olamaz; token bütçesi ve kademeli geçişin etkisi ayrıştırılmamıştır.
- **Ternary PTQ:** Eğitimsiz ternary PTQ, `B_v8k_L24`'te 6.9497 (t_row) ve 7.0681 (t_row_a8) bpb, damıtılmış `B_v16k_L30`'da 5.5828 ve 5.6158 bpb vermiştir (hepsi ctx 1024 / stride 512). Ayrı bir protokolde (ctx 2048 / stride 1024) ve farklı bir modelde, damıtmasız 16k temel modelde ternary PTQ 7.4399 bpb vermiştir (`qat.csv`, satır 8). Bu değerlerle model tamamen bozulmuştur.

## 5.6 Bellek Bütçesi

8k × 24 ternary v3 dosyası 25.364 MiB'tır (26595840 bayt). Bu boyutun dağılımı şöyledir: 4751360 bayt int8 gömme, 21731328 bayt ternary gövde, 112896 bayt norm ağırlıkları ve 256 bayt başlık. Aynı model Q8_0 biçiminde 90.952 MiB tutmaktadır. Tablo 5.8, adayların 32 MiB PSRAM'e sığıp sığmadığını göstermektedir.

**Tablo 5.8.** Ternary v3 adaylarının boyutu ve 32 MiB PSRAM'e sığma durumu (seq_len = 128).

| Vocab × katman | Dosya (MiB) | Q8_0 (MiB) | KV önbelleği (MiB) | Ağırlık sığar mı | KV ile toplam sığar mı |
|---|---|---|---|---|---|
| 16384 × 30 | 35.103 | 117.275 | 5.625 | Hayır | Hayır |
| 16384 × 24 | 29.895 | 95.733 | 4.5 | Evet | Hayır |
| 16384 × 20 | 26.423 | 81.372 | 3.75 | Evet | Evet |
| 8192 × 30 | 30.571 | 112.494 | 5.625 | Evet | Hayır |
| 8192 × 24 | 25.364 | 90.952 | 4.5 | Evet | Evet |
| 8192 × 20 | 21.892 | 76.59 | 3.75 | Evet | Evet |

*Kaynak:* `results/ternary_size.csv`, satır 2–7.

`esp_mem_budget.py` ile hesaplanan bütçeye göre (kartta ölçülmüş tüketim değildir), 8k × 24 modeli seq_len = 128 ile (4.500 MiB KV önbelleği dahil) toplam 30.244 MiB (31712967 bayt) PSRAM kullanmaktadır. "ternary" yapılandırmasında yükleme sonrası 1841465 bayt boş kalır, 524288 bayt rezerv vardır. Ağ tamponları içeren "demo" yapılandırmasında toplam rezerv 1572864 bayttır (524288 bayt LLM + 1048576 bayt ağ; LLM rezervi tokenizer ve gramer tablolarını kapsar, `llm_reserve_covers_tok_grammar = True`). Betiğin yükleme koşuluna göre teorik marj 33554432 − 4718592 (KV) − 1572864 (rezerv) − 26595840 (model) = 667136 bayttır (≈ 0.64 MiB) ve model yüklenir (`load_ok = True`). Bütçe satırındaki model `QA_v8k_L24_t2.bin`'dir; final model aynı boyuttadır (26595840 bayt). Buna karşılık v4 grup-128 FP16 ölçekli model (26.260 MiB ağırlık), "ternary" yapılandırmasında sığmakta (31.140 MiB kullanım, 901433 bayt boş), ancak "demo" yapılandırmasında sığmamaktadır (`load_ok = False`).

## 5.7 Doğrulama Sonuçları

**Çekirdek testi.** Python referansı ile C ternary çekirdeği 130/130 durumda bit düzeyinde aynı sonucu vermiştir: kuantize değerler, ölçekler ve tamsayı çıktılar eşittir.

**Kart ile PC eşleşmesi.** Hat B serbest metin testinde ilk denemede yalnızca 6/12 eşleşme alınmıştır. `llm_math.h` düzeltmesinden sonra (commit `b985e8e`) Hat B'de 12/12, Hat A v4'te 40/40 eşleşme sağlanmıştır. Denetim düzeltmeleri döneminde yapılan kart yeniden koşusunda da Hat A v4 için 40/40 eşleşme alınmıştır. Bu koşunun hangi donanım yazılımı derlemesiyle yapıldığı kayıtlı değildir.

**Kartta çalışan dosyanın görev kalitesi.** HF değerlendirmeleri fp32 gömmeyle yapılır, oysa kart int8 gömmeli `.bin` dosyasını çalıştırır. Bu farkı ölçmek için kartla token düzeyinde aynı çıktıyı veren PC C motoru (`runt.exe`), final `.bin` dosyasıyla test kümelerinin tamamında koşturulmuştur (`eval/c_task_eval.py`). Tablo 5.9 sonuçları verir.

**Tablo 5.9.** Final `.bin` dosyasının PC C motorundaki görev kalitesi (int8 gömme, 64 token sınırı).

| Küme | Kip | n | json_valid | schema_valid | EM | intent | slot F1 |
|---|---|---|---|---|---|---|---|
| test_draft | gramersiz | 206 | 1.0000 | 0.9951 | 0.9515 | 0.9951 | 0.9694 |
| test_draft | gramerli | 206 | 1.0000 | 1.0000 | 0.9563 | 0.9951 | 0.9710 |
| test_v3 | gramersiz | 223 | 1.0000 | 0.9910 | 0.8520 | 0.9641 | 0.9073 |
| test_v3 | gramerli | 223 | 1.0000 | 1.0000 | 0.8520 | 0.9641 | 0.9098 |

*Kaynak:* `results/c_task_eval.csv` (model SHA-256 `f18e5097…`). Tahminler `results/preds/c_task_eval_*.jsonl` dosyalarındadır.

En uzun üretim 37 token olduğundan kartın 48 token sınırı bu kümelerde sonucu etkilemez. test_v3'te C motoru gramerli kipte 0.8520 EM almıştır; HF fp32 gömmeyle ölçülen gramersiz değer 0.8565'tir. Kart, bu motorla Hat A'nın 20 istemi × 2 kipinde birebir aynı token dizisini ürettiğinden (40/40), bu değerler kartta beklenen kaliteyi gösterir; ancak tüm kümeler kartın kendisinde koşturulmamıştır.

**PC host derlemesi ile PC referansı.** Tablo 5.10, donanım yazılımının PC'de derlenmiş hâlinin `runt.exe` ile karşılaştırmasını gösterir. Her test, `95c9d55` commit'inden (2026-12-03 16:06:04 +0300) önce ve sonra birer kez koşulmuştur. Tüm koşularda tüm durumlar özdeş çıkmıştır.

**Tablo 5.10.** PC host derlemesi ile PC referansının eşleşme testleri (2026-12-03).

| CSV | Koşu zamanı | Sonuç | Commit'e göre |
|---|---|---|---|
| `esp_ternary_pc_check.csv` | 15:39:42 | 80/80 | önce |
| `esp_ternary_pc_check.csv` | 16:40:11 | 80/80 | sonra |
| `esp_lineB_pc_check.csv` | 15:45:32 | 120/120 | önce |
| `esp_lineB_pc_check.csv` | 16:42:21 | 120/120 | sonra |
| `esp_interactive_pc_check.csv` | 15:50:18 | 8002/8002 (tokenizer 7986, uçtan uca 15, cevap ayrıştırma 1) | önce |
| `esp_interactive_pc_check.csv` | 16:46:25 | 8002/8002 (tokenizer 7986, uçtan uca 15, cevap ayrıştırma 1) | sonra |

*Kaynak:* belirtilen CSV dosyaları (satır aralıkları Ek A'da). Zaman damgaları yerel saattir.

Bu koşular sırasında çalışma ağacında commit'lenmemiş değişiklikler bulunmaktadır (`runt.c`, `llm.c`, `llm_math.h`, `Kconfig.projbuild` ve test dosyaları). Bu nedenle commit sonrası koşular, `95c9d55` sonrasındaki ek düzeltmeleri içeriyor olabilir ya da içermiyor olabilir. Daha önceki tekil kontrollerde önek önbelleği için 160/160, v4 modeli için 200/200 ve beklenen çıktı kontrolü için 120/120 eşleşme alınmıştır.

## 5.8 Çıkarım Hızı

**PC.** `runt.exe` (tek iş parçacığı, `RUNT_MATMUL=1`, 64 token, 3 tekrarın medyanı) ile 2026-12-18'de güncel derlemeyle ölçülen hızlar şöyledir: final model (8k × 24) 77.40 tok/s, Hat B 1B modeli 79.15 tok/s, 8k × 20 modelleri 87.14 ve 91.97 tok/s, 16k × 30 modelleri 54.40 ve 55.07 tok/s (`ternary_c_speed.csv`). Aynı .bin'in tekrarları arasında da 67.02–78.16 aralığında sapma görülmüştür; bu PC ölçümleri kaba bir karşılaştırma içindir. Önceki derlemeyle Kasım 2026'da ölçülen değerler (8k × 24'te 67.96, 8k × 20'de 79.25, 16k × 30'da 48.31 tok/s; LUT4 kipinde 8k × 20'de 29.67 tok/s) aynı dosyadadır.

**ESP32-P4.** Kart hızının optimizasyon adımlarına göre değişimi Şekil 5.3'te verilmiştir. Tüm adımlarda kart çıktıları o adımın PC referansıyla 40/40 eşleşmiştir. Seri loglar modelin adını yazmadığından her koşunun modeli, log tokenları eski ve yeni PC referanslarıyla karşılaştırılarak belirlenmiştir (`results/esp_run_models.csv`): ilk iki adım eski v2 modeliyle (`QA_v8k_L24_t2.bin`), sonrakiler final modelle yapılmıştır. İki model aynı şekle (8192 × 24) sahiptir, ancak adımlar arasında model, tokenizer ve istem token dizileri de değiştiği için bu bir kontrollü ablasyon değildir:

- TMAC, 2 çekirdek, öneksiz: medyan 1.561 tok/s (min 1.547, max 1.575).
- TMAC ve önek KV önbelleği: medyan 1.7695 tok/s (min 1.751, max 1.787).
- PIE SIMD ve önek KV önbelleği: medyan 2.834 tok/s (min 2.787, max 2.879).
- `llm_math.h` sonrası Hat A v4: medyan 2.902 tok/s (min 2.854, max 2.947).
- 2026-12-03 koşusu (`serial_20261203_155105.log`), Hat A v4: 40 koşunun medyanı 2.885 tok/s (min 2.838, max 2.929).
- 2026-12-03 ikinci koşu (`serial_20261203_165346.log`): 40 koşunun medyanı 2.8855; gramerli 20 koşunun medyanı 2.8785, gramersiz 20 koşunun medyanı 2.89 tok/s.
- 2026-12-18, güncel kaynaktan derlenmiş donanım yazılımı (`serial_20261218_035658.log`, ana tablonun kaynağı): 40 koşunun medyanı 2.886; gramerli 2.8785 (tabloda 2.878), gramersiz 2.89 tok/s.

Hat B (`QB_v8k_L24_1B_ramp`) ilk olarak 2026-11-27'de `llm_math.h` sonrası derlemeyle 12/12 eşleşme ve medyan 2.904 tok/s (min 2.876, max 2.913) vermiştir (`serial_20261127_003449.log`). 2026-12-18'de güncel kaynaktan derlenen donanım yazılımıyla yeniden koşturulmuş, yine 12/12 eşleşmiş ve medyan 2.891 tok/s (min 2.862, max 2.9) ölçülmüştür (`serial_20261218_023703.log`); ana tablo bu koşuyu kullanır.

Aynı gün, eski v2 Hat A modeli (`QA_v8k_L24_t2.bin`) de güncel donanım yazılımıyla kartta koşturulmuş, 40/40 eşleşmiş ve 40 koşunun medyanı 2.885 tok/s olmuştur (gramerli 20 koşu 2.8755, gramersiz 20 koşu 2.887; `serial_20261218_015331.log`). Bu değer final modelin aynı günkü 40 koşu medyanına (2.886) çok yakındır. Aynı model eski donanım yazılımıyla 1.561 ve 1.7695 tok/s verdiği için Şekil 5.3'teki ilk iki adımın düşük hızı büyük ölçüde model farkından değil, donanım yazılımı farkından gelmektedir.

![Şekil 5.3. ESP32-P4 kartında Hat A çıkarım hızının optimizasyon adımlarına göre değişimi (her çubuk 40 koşunun medyanı, tüm adımlarda kart = PC 40/40; ilk iki adım eski v2 modeliyle yapılmıştır, kontrollü ablasyon değildir). Kaynak: esp_compare.csv, esp_run_models.csv.](figures/sekil_5_3_esp_hiz.png)

Tablo 5.11, kart üzerindeki yalıtılmış `LLM_BENCH` ölçümlerini verir. Bu ölçümlerde çekirdek sayısının ve çekirdek türünün etkisi ayrı ayrı görülebilir.

**Tablo 5.11.** Kart üzerinde 1 ve 2 çekirdek ile TMAC ve PIE karşılaştırması.

| Kart koşusu | Hat | Çekirdek | 1 çekirdek (tok/s) | 2 çekirdek (tok/s) | 2/1 hızlanma | PIE/TMAC (2 çekirdek) |
|---|---|---|---|---|---|---|
| `serial_20261203_155105` | A | PIE | 1.815 | 2.879 | 1.586× | 1.615× |
| `serial_20261203_155105` | A | TMAC | 1.077 | 1.783 | 1.655× | |
| `serial_20261127_004659` | A | PIE | 1.820 | 2.896 | 1.591× | 1.618× |
| `serial_20261127_004659` | A | TMAC | 1.079 | 1.790 | 1.660× | |
| `serial_20261127_003449` | B | PIE | 1.898 | 3.006 | 1.584× | 1.631× |
| `serial_20261127_003449` | B | TMAC | 1.105 | 1.843 | 1.667× | |

*Kaynak:* `results/esp_bench.csv`, satır 9–14. Tüm satırlarda 1 ve 2 çekirdek çıktıları token düzeyinde aynıdır (`tokens_identical = 1`).

## 5.9 Uçtan Uca Demo ve Gecikme

Demo sunucusunun duman testinin son koşusunda 60/60 senaryo geçmiştir. Bu senaryoların 22'si PC modeli simülasyonu, 27'si oda haritası testidir. Kalan 11'i, `demo/smoke_test.py` betiğinin sabit istatistiklerle gönderdiği simüle ESP POST istekleridir. Bu 11 istek gerçek karttan gelmemektedir. Gerçek kartla Wi-Fi ve HTTP üzerinden ölçülen uçtan uca süreler Tablo 5.11'de verilmiştir.

**Tablo 5.12.** ESP32-P4 uçtan uca gecikme özeti (14 komut × 3 tekrar, n = 42).

| Bileşen | CSV sütunu | Medyan | Min | Max | Birim |
|---|---|---|---|---|---|
| İstem uzunluğu | `n_prompt` | 26.5 | 21 | 31 | token |
| Üretilen çıktı uzunluğu | `n_tokens` | 19.5 | 11 | 26 | token |
| Seri → kart başlangıcı | `serial_to_start_ms` | 29.0 | 15.5 | 33.3 | ms |
| Prefill süresi | `prefill_ms` | 4115.75 | 2293.4 | 5623.1 | ms |
| Decode süresi | `decode_ms` | 6260.3 | 3344.5 | 8620.7 | ms |
| Model üretimi (prefill + decode) | `gen_ms` | 10064.75 | 5637.9 | 14243.8 | ms |
| İlk token gecikmesi | `first_token_ms` | 4144.7 | 2310.6 | 5655.4 | ms |
| Model üretim hızı | `tok_s` | 2.94 | 2.9 | 2.99 | tok/s |
| HTTP POST gidiş (kart → sunucu) | `post_up_ms` | 48.9 | 17.5 | 155.2 | ms |
| HTTP POST dönüş (sunucu → kart) | `post_down_ms` | 165.8 | 32.8 | 264.7 | ms |
| HTTP POST gidiş-dönüş | `post_rtt_ms` | 255.9 | 77.9 | 382.1 | ms |
| Toplam (Enter → sunucu alış) | `total_ms` | 10131.25 | 5702.0 | 14434.6 | ms |
| Cevaba kadar toplam (Enter → kart REPLY) | `to_reply_ms` | 10216.75 | 5962.7 | 14483.3 | ms |
| Altın JSON doğruluğu | `json_gold_ok` | 42/42 | – | – | doğru / toplam |
| Sunucuda uygulanma | `server_applied` | 42/42 | – | – | uygulandı / toplam |

*Kaynak:* `results/e2e_latency.csv`, satır 44 (medyan), 45 (min), 46 (max).

![Şekil 5.4. Uçtan uca sürenin bileşenleri (medyan, n = 42). Her bileşenin medyanı ayrı hesaplanmıştır; medyanlar toplanamaz. Model üretimi medyanı (10064.75 ms), toplam süre medyanına (10131.25 ms) yakındır. Kaynak: e2e_latency.csv.](figures/sekil_5_4_e2e.png)
