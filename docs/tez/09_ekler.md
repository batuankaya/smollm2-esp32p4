# EKLER {.on}

## Ek A. Sayıların Veri Kaynakları

Bu tezdeki her sayısal değer, proje deposundaki ölçüm betiklerinin `results/` klasörüne yazdığı CSV dosyalarından alınmıştır. Aşağıda değerler bölüm sırasıyla kaynak dosya ve satırlarıyla listelenmiştir. Tablo altlarında verilen kaynaklar burada tekrarlanmamıştır. Satır numaraları başlık satırı 1 olacak şekilde sayılmıştır.

**Bölüm 1 ve Özet**

- 32 MiB PSRAM (33554432 bayt), 32 MiB flash, TMAC tablosu 196608 bayt: `esp_mem_budget.csv`, satır 9.
- SmolLM2-135M: 49152 sözlük, 30 katman, 134515008 parametre: `baseline.csv`, satır 2 ve 5. FP16 boyut 256.634 MiB, gömme 56623104 bayt: `memory_budget.csv`, satır 2.
- 25.364 MiB: `ternary_size.csv`, satır 6.

**Bölüm 3**

- Öğretmen 361821120 parametre: `baseline.csv`, satır 3. Hat B öğretmen yapılandırması: `env_info.csv`, satır 15–16.
- 9 niyet: `data_stats.csv`, satır 15–31. v1 sayıları: `data_stats.csv`, satır 2–6. v2 sayıları: `data_stats_v2.csv`, satır 8–10. v2 sözlük genişlikleri: `v4_colab/data_stats_v4.csv`, satır 109–113. v4: aynı dosya, satır 3, 8, 10–11, 74–89, 117–122.
- test_draft n = 206: `task_eval.csv`, satır 4 ve 7. dev_v3 n = 200: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 2. test_v3 n = 223: `task_eval.csv`, satır 68.
- Sızıntı özeti (exact_dups = 0; g5 > 0.8 = 0; tok > 0.8 = 0): `testset_v3_leakage.csv`, satır 225. v4 sızıntı filtresi (629 / 28 / 9 / 6): `v4_colab/data_stats_v4.csv`, satır 12, 34–36.
- Sözlük küçültme: token eşleşmeleri, tpb artışları, parametre sayıları, zorunlu tokenlar ve logit farkı 0.0: `vocab.csv`, satır 2–11. Gerçek int8 gömme boyutları: `ternary_size.csv`, satır 2–7 (`vocab.csv`'deki 9.031 / 4.516 MiB değerleri FP16 ölçek varsayımıyla hesaplanmış ön tahminlerdir).
- BI kalibrasyonu ve seçilen katmanlar: `bi_scores.csv`, satır 2–31 (Hat A) ve 32–61 (Hat B); `pruning.csv`, satır 3 ve 9; son katman stratejisi satır 6–7.
- Hat B ilk QAT kuyruğu, her biri 100007936 token: `qat_queue.csv`, satır 8–13.
- Önek 14 token: `esp_expected_pc_check.csv`, satır 82.
- Flash/PSRAM yerleşimi (14614528 bayt mmap penceresi, 26595840 bayt model, KV 4718592 bayt, çalışma durumu 258944 bayt): `esp_mem_budget.csv`, satır 9.
- 6/12 ilk eşleşme: `esp_compare.csv`, satır 122–133. `b985e8e` sonrası 12/12 ve 40/40: satır 134–185.
- DFA 1970 durum, 175.4 KiB: `constrained_timing.csv`, satır 6; `v4_colab/constrained_timing_v4.csv`, satır 2.

**Bölüm 4**

- Donanım: `env_info.csv`, satır 2–14; CPU: `ternary_c_speed.csv`, satır 2.
- Token sayıları (303268 / 334717 / 370693): `lineB_bpb_ctx1024.csv`, satır 3–7.
- Çekirdek testi 130 durum: `ternary_kernel_test.csv`.

**Bölüm 5**

- SFT öncesi (0.0049 json_valid): `task_eval.csv`, satır 7. v2 SFT: satır 25 ve 68. v4 SFT ve öğretmen: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 17, 19, 23.
- Sözlük küçültme sonrası EM: `task_eval.csv`, satır 31 ve 33. Budama (0.4612, L20 0.0340): satır 42 ve 44. Damıtma `A2_v8k_L24`: satır 38. `A4_v8k_L24`: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 29 ve 32.
- 16k × 30 PTQ çöküşü (answer_ce 0.0148 → 16.4128–18.7741): `qat.csv`, satır 2–6.
- v2 QAT: `task_eval.csv`, satır 58 ve 92. Görülmemiş değerler 2/90: `error_analysis_v3.csv`, satır 45 ve 67.
- Final model seçimi dev_v3 EM 0.8150: `v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7. Colab değerlendirmesi ve gramer: `v4_colab/lineA_v4_task_eval_v4.csv`, satır 90–93.
- Hat B ctx 2048: `baseline.csv`, satır 5, 14, 15; `pruning_bpb.csv`, satır 9–11; `distill_bpb.csv`, satır 2–8; `distill_queue.csv`, satır 8–14 (100007936 token); `qat_bpb.csv`, satır 5 ve 8. 16k temel ternary PTQ 7.4399: `qat.csv`, satır 8.
- Bellek bütçesi (30.244 MiB, boş ve rezerv baytlar, `load_ok`): `esp_mem_budget.csv`, satır 9 ve 15. Grup-128 FP16 model: satır 34 ve 40. Dosya bileşenleri: `ternary_size.csv`, satır 6.
- Kart hızları: `esp_compare.csv`, satır 2–41 (TMAC), 42–81 (+önek), 82–121 (PIE), 134–145 (Hat B), 146–185 (Hat A v4), 186–225 ve 226–265 (2026-12-03), 266–305 (v2 Hat A, 2026-12-18), 306–317 (Hat B 1B, 2026-12-18), 318–329 (Hat B eski 100M, 2026-12-18), 330–369 (Hat A final, 2026-12-18; ana tablo her `.bin` için en yeni tam eşleşen koşuyu kullanır). Koşu → model eşlemesi: `results/esp_run_models.csv`.
- PC eşleşme testleri: `esp_ternary_pc_check.csv`, satır 2002–2081 ve 2082–2161; `esp_lineB_pc_check.csv`, satır 242–361 ve 362–481; `esp_interactive_pc_check.csv`, satır 32010–40011 ve 40012–48013. Önceki tekil kontroller: `esp_ternary_pc_check_prefix.csv` (2026-11-26T17:45:20), `esp_ternary_pc_check_v4model.csv` (2026-11-27T00:18:44), `esp_expected_pc_check.csv` (2026-11-27T00:27:01).
- PC hızları: `ternary_c_speed.csv`, satır 3, 5, 6, 8.
- Duman testi 60/60: `demo_smoke.csv`, satır 50–109.

**Bölüm 6**

- Sıfıra düşen ağırlık oranı (0.3180 / 0.3181): `qat.csv`, satır 3 ve 8.
- Öğrenme oranı taraması: `qat_lr_probe.csv`, satır 2–5.
- 1B QAT eğitim ayarları (seq_len 1024, 2000 kademeli adım, en iyi adım 30518): `hparams_final.csv`, satır 3.
- Örnek çıktılar: `lineB_samples.txt`.
- PFor karşılaştırmasındaki final QAT maliyeti (18209082 token, 3336.7 s): `v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7; `hparams_final.csv`, satır 2.

**Bölüm 7**

- v2 → v4 karşılaştırması: `task_eval.csv`, satır 68 ve 80; `v4_colab/lineA_v4_task_eval_v4.csv`, satır 17, 29, 60, 90.

<!-- landscape -->

## Ek B. Ana Karşılaştırma Tablolarının Tam Hâli

Bu ekteki tablolar `eval/main_table.py` tarafından `results/*.csv` dosyalarından üretilen `results/main_table_{A,B,B_sub}.csv` dosyalarından betikle aktarılmıştır (elle hücre yazılmamıştır). Her hücrenin kaynağı `results/main_table.md` dipnotlarındadır. Bölüm 5'teki Tablo 5.1, 5.2 ve 5.7 bu tabloların özet görünümleridir.

### B.1 Hat A tam tablosu

**Tablo B.1.** Hat A: komut → JSON ana karşılaştırma (tam).

| # | aşama | model/yol | veri | vocab | katman | parametre | format | boyut_MiB | draft_json_valid | draft_EM | draft_intent | draft_slot_f1 | v3_EM | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal (SFT öncesi) | SmolLM2-135M-Instruct | - | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 0.0049 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 2 | 2 SFT 135M | checkpoints/sft/smol135_v2 | v2 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9223 | 0.9854 | 0.9623 | 0.7489 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | 2 SFT 135M | sft/smol135_v4 | v4 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9612 | 1.0000 | 0.9760 | 0.9058 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | 2 SFT öğretmen 360M | checkpoints/sft/smol360_v2 (SmolLM2-360M-Instruct) | v2 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9223 | 0.9854 | 0.9576 | 0.8296 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | 2 SFT öğretmen 360M | sft/smol360_v4 (SmolLM2-360M-Instruct) | v4 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9417 | 1.0000 | 0.9660 | 0.9327 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | 3 vocab küçültme | checkpoints/vocab16384/smol135_v2 | v2 | 16384 | 30 | 115640640 | bf16 ölçüm / fp16 boyut | 220.6 | 1.0000 | 0.9223 | 0.9854 | 0.9640 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | 3 vocab küçültme | checkpoints/vocab8192/smol135_v2 | v2 | 8192 | 30 | 110922048 | bf16 ölçüm / fp16 boyut | 211.6 | 1.0000 | 0.9126 | 0.9806 | 0.9538 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | 4 budama (distillation yok) | checkpoints/pruned/v8192_smol135v2_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 0.9709 | 0.4612 | 0.9223 | 0.6104 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | 5 distillation | checkpoints/distill/A2_v8k_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9126 | 0.9757 | 0.9448 | 0.6009 | ölçülmedi | sığmaz | uygulanamaz |
| 10 | 5 distillation | distill/A4_v8k_L24 | v4 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9709 | 1.0000 | 0.9829 | 0.9148 | ölçülmedi | sığmaz | uygulanamaz |
| 11 | 6 PTQ ternary (eğitimsiz) | distill/A2_v16k_L30 -> ptq_A2_v16k_L30_row_t2.bin | v2 | 16384 | 30 | 115640640 | ternary t2 (satır ölçek) + int8 aktivasyon, ölçüm fp32 | 35.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | 54.40 | sığmaz | uygulanamaz |
| 12 | 6 PTQ int8_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.0000 | 0.9223 | 0.9806 | 0.9501 | 0.5964 | ölçülmedi | sığmaz | uygulanamaz |
| 13 | 6 PTQ int4_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9709 | 0.9432 | 0.5022 | ölçülmedi | sığmaz | uygulanamaz |
| 14 | 6 PTQ int4_g64 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9757 | 0.9468 | 0.5605 | ölçülmedi | sığmaz | uygulanamaz |
| 15 | 6 PTQ t_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 38.83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 16 | 6 PTQ t_row_a8 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 38.83 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | sığmaz | uygulanamaz |
| 17 | 7 ternary QAT | checkpoints/qat/QA_v8k_L24 | v2 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.8689 | 0.9660 | 0.9107 | 0.3946 | 79.35 | 2.887 | 20/20 |
| 18 | 7 ternary QAT | qat/QA4_v8k_L24 | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9466 | 0.9903 | 0.9677 | 0.8251 | ölçülmedi | ölçülmedi | ölçülmedi |
| 19 | 7 ternary QAT | qat/QA4_v8k_L24_e16 (FINAL) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8565 | 77.40 | kart satırında | kart satırında |
| 20 | 8 kısıtlı çözümleme (gramer) | qat/QA4_v8k_L24_e16 + grammar_v2 | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer maskesi, ölçüm fp32 | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 77.40 | kart satırında | kart satırında |
| 21 | 9 ESP32-P4 kartı (gramerli) | QA4_v8k_L24_e16_t2.bin + grammar_v2 (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb + gramer, kart; kalite: PC C motoru runt.exe (fp32 hesap) | 25.36 | 1.0000 | 0.9563 | 0.9951 | 0.9710 | 0.8520 | 77.40 | 2.878 | 20/20 |
| 22 | 9 ESP32-P4 kartı (gramersiz) | QA4_v8k_L24_e16_t2.bin (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, kart; kalite: PC C motoru runt.exe (fp32 hesap) | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8520 | 77.40 | 2.890 | 20/20 |

*Kaynak:* `results/main_table.md`, `results/main_table_A.csv`.

**Ölçüm notları (Tablo B.1).**

- **`dtype` ayrımı ve çift ölçüm:** Satır 1–10 (orijinal/SFT/vocab/budama/distill) `results/task_eval.csv` ve `results/v4_colab/lineA_v4_task_eval_v4.csv`'de **`dtype=bf16`** ile; satır 11–20 (PTQ, QAT ve gramer) ise **`dtype=fp32`** ile ölçülmüştür. Aynı model farklı `dtype` ile küçük farklılık gösterebilmektedir: örneğin `A2_v8k_L24` modeli `task_eval.csv`'de `bf16` ile `test_draft` EM `0.9126` (satır 38) ve `test_v3` EM `0.6009` (satır 80) verirken, `results/ptq_bits.csv`'de `fp32` ile `test_draft` EM `0.9175` (satır 2) ve `test_v3` EM `0.5964` (satır 3) vermektedir.
- **Kalite = HF (`fp32` gömme) vs kart (`int8` gömme):** QAT ve gramer satırlarının kalite metrikleri HF üzerinde `fp32` gömmeyle ölçülmüştür (QAT'te gömme fakequant edilmemektedir). Dışa aktarılan `.bin` ve kart ise `int8` gömme kullanır. Bu nedenle iki kart satırının kalitesi HF'den değil, aynı `.bin`'in PC C motorundaki ölçümünden alınmıştır (`results/c_task_eval.csv`); HF↔C farkı ayrıca `results/ternary_c_check_A_new.csv` dosyasındadır.

**Hücre kaynakları (Tablo B.1).** Her hücrenin kaynağı (CSV dosyası ve satır etiketi) `results/main_table_A.csv` `kaynak` sütununda ve `results/main_table.md` dipnotlarındadır.

### B.2 Hat B tam tablosu

**Tablo B.2.** Hat B: genel metin ana karşılaştırma (tam).

| # | aşama | model/yol | vocab | katman | parametre | format | boyut_MiB | bpb_ctx1024 | bpb_ctx2048 | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal base | HuggingFaceTB/SmolLM2-135M | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 0.9151 | 0.8906 | ölçülmedi | sığmaz | uygulanamaz |
| 2 | 2 vocab küçültme | checkpoints/vocab16384/base135 | 16384 | 30 | 115640640 | fp32 ölçüm / fp16 boyut | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | sığmaz | uygulanamaz |
| 3 | 2 vocab küçültme | checkpoints/vocab8192/base135 | 8192 | 30 | 110922048 | fp32 ölçüm / fp16 boyut | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | sığmaz | uygulanamaz |
| 4 | 3 budama (distillation yok) | checkpoints/pruned/base135 L24 (49k vocab) | 49152 | 24 | 113274432 | fp32 ölçüm / fp16 boyut | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | sığmaz | uygulanamaz |
| 5 | 4 distillation | checkpoints/distill/B_v8k_L24 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.1684 | 1.1393 | ölçülmedi | sığmaz | uygulanamaz |
| 6 | 4b PTQ int8_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 7 | 4b PTQ int4_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 8 | 4b PTQ int4_g64 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 9 | 4b PTQ t_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 38.83 | 6.9497 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 10 | 4b PTQ t_row_a8 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 38.83 | 7.0681 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 11 | 4b PTQ int8_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 12 | 4b PTQ int4_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 13 | 4b PTQ int4_g64 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 14 | 4b PTQ t_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 62.04 | 5.5828 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 15 | 4b PTQ t_row_a8 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 62.04 | 5.6158 | ölçülmedi | ölçülmedi | sığmaz | uygulanamaz |
| 16 | 5 ternary QAT (eski, 100M token) | checkpoints/qat/QB_v8k_L24 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.4467 | 1.4533 | 78.85 | 2.895 | 12/12 |
| 17 | 5 ternary QAT (yeni, 1B token ramp) | checkpoints/qat/QB_v8k_L24_1B_ramp | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.2536 | 1.4917 | 79.15 | kart satırında | kart satırında |
| 18 | 6 ESP32-P4 kartı | QB_v8k_L24_1B_ramp_t2.bin (kartta) | 8192 | 24 | 89681472 | ternary t2 + int8 emb, kart | 25.36 | ölçülmedi | ölçülmedi | 79.15 | 2.891 | 12/12 |

*Kaynak:* `results/main_table.md`, `results/main_table_B.csv`.

*Protokol farkı ve kalite notu (Tablo B.2):* `bpb_ctx1024` sütunu **`ctx = 1024, stride = 512`** (`results/lineB_bpb_ctx1024.csv` ve `results/ptq_bits.csv`), `bpb_ctx2048` sütunu ise **`ctx = 2048, stride = 1024`** (`results/baseline.csv`, `results/pruning_bpb.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) penceresiyle ve `dtype=fp32` ile ölçülmüştür. Aynı WikiText-2 test metni (`n_bytes = 1292013`) kullanılsa da bağlam ve kayma farkı nedeniyle iki sütun birbirinin yerine konulmamalıdır. Satır 17 (`QB_v8k_L24_1B_ramp`) `seq_len = 1024` ile eğitildiği için `[results/hparams_final.csv, satır 3]` `ctx = 1024`'te `1.2536` (`1.253621`) ile eski QAT koşusundan (`1.4467`) belirgin biçimde iyiyken, eğitim dışı uzun bağlamda (`ctx = 2048`) `1.4917` (`1.491683`) ile eski QAT koşusundan (`1.4533`, `1.453300`) kötüdür `[results/qat_bpb.csv, satır 5, 8]`. Satır 16–17 kalite değerleri HF `fp32` gömmeyle ölçülmüştür. Kart satırında (satır 18) bpb kartta ya da C motorunda ölçülmediği için `ölçülmedi` yazılmıştır; kart (`int8` gömme) ile PC C motoru token eşleşmesi `kart=PC` sütunundadır, HF↔C farkı `results/ternary_c_check_B_new.csv` (`qat_fp32emb` ve `qat_emb8`) dosyasındadır. *(Satır 16'daki `checkpoints/qat/QB_v8k_L24` ana tabloda "eski, 100M token" etiketiyle geçer ve `results/qat_queue.csv` satır 11'de `tokens_seen = 100007936` olarak kayıtlıdır. `train/queues/qat_lineB_long.json` kuyruğundaki 300M tokenlık `QB_v8k_L24_300M` koşusu bu tablolarda yer almaz.)*

**Hücre kaynakları (Tablo B.2).** Her hücrenin kaynağı `results/main_table_B.csv` `kaynak` sütununda ve `results/main_table.md` dipnotlarındadır.

### B.3 Hat B vocab × katman alt tablosu

**Tablo B.3.** Hat B adayları: vocab × katman hız–kalite alt tablosu (tam).

| # | vocab | katman | parametre | distill_bpb_ctx1024 | qat_bpb_ctx1024 | qat1B_bpb_ctx1024 | distill_bpb_ctx2048 | qat_bpb_ctx2048 | qat1B_bpb_ctx2048 | boyut_MiB | PC_tok_s_hatA_ref |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | ölçülmedi | 30.57 | 64.68 |
| 2 | 8192 | 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 1.4917 | 25.36 | 79.35 |
| 3 | 8192 | 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | ölçülmedi | 21.89 | 87.14 |
| 4 | 16384 | 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | ölçülmedi | 35.10 | 55.07 |
| 5 | 16384 | 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | ölçülmedi | 29.89 | 64.95 |
| 6 | 16384 | 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | ölçülmedi | 26.42 | 72.83 |

*Kaynak:* `results/main_table.md`, `results/main_table_B_sub.csv`.

`bpb_ctx1024` = ana protokol (`ctx = 1024, stride = 512`); `bpb_ctx2048` = ayrı protokol (`ctx = 2048, stride = 1024`). `qat_*` = eski QAT kuyruğu (`results/qat_queue.csv` satır 8-13'te her biri `100007936` ≈ 100M token); `qat1B` = yeni 1B kademeli QAT (yalnız `8k × 24`). Boyut = `results/ternary_size.csv` v3 `.bin`. `PC_tok_s_hatA_ref` = aynı şekilli Hat A `.bin`'inin (`QA_<vocab>_L<katman>_t2.bin`) PC hızıdır (`results/ternary_c_speed.csv`, `runt`, 1 thread); 8k × 24 dışındaki Hat B adaylarının `.bin`'i olmadığından tüm satırlarda verilen şekil referansıdır (Ek B.4).

*Protokol farkı notu (Tablo B.3):* `*_ctx1024` sütunları `ctx = 1024, stride = 512` (`results/lineB_bpb_ctx1024.csv`), `*_ctx2048` sütunları `ctx = 2048, stride = 1024` (`results/distill_bpb.csv`, `results/qat_bpb.csv`) protokolündedir; iki grup sütun doğrudan birbirinin yerine kullanılmamalıdır. `qat1B_bpb_ctx2048` hücresindeki `1.4917` (`1.491683`) değeri uzun bağlamda eski QAT koşusundan (`1.4533`) kötüdür; iki model de `seq_len = 1024` ile eğitildiğinden nedeni ayrıştırılmamıştır `[results/qat_bpb.csv, satır 5, 8]`.

**Hücre kaynakları (Tablo B.3).** Her hücrenin kaynağı `results/main_table_B_sub.csv` `kaynak` sütunundadır.

### B.4 PC hızı (PC_tok_s) notu

`PC_tok_s`, yalnız o satırın kendi `.bin` dosyası `export/c_ref/runt.exe` ile (1 iş parçacığı, `RUNT_MATMUL=1`, 64 token, EOS'ta durmadan, 3 tekrarın medyanı) ölçülmüşse doludur (`results/ternary_c_speed.csv`, en son satır). Şekil eşleşmesi kullanılmaz: aynı `8192 × 20` şeklindeki iki `.bin` (`ptq_A2_v8k_L20_row_t2.bin` 91.97, `QA_v8k_L20_t2.bin` 87.14 tok/s) arasındaki fark, aynı `.bin`'in tekrarları arasındaki sapmayla (ör. 67.02–78.16) karşılaştırılabilir düzeydedir; bu nedenle ölçülmemiş bir `.bin`'e başka bir dosyanın değeri yazılmamıştır. `runt.exe` 2026-12-03'te yeniden derlendiği için tüm Hat A/B `.bin` dosyaları 2026-12-18'de aynı makinede yeniden ölçülmüştür; Bölüm 5.8'de ayrıca verilen 67.96 / 79.25 / 48.31 tok/s değerleri önceki derlemeye aittir. Kendi `.bin` dosyası olmayan satırlar `ölçülmedi`dir. Tablo B.3'teki `PC_tok_s_hatA_ref` sütunu, aynı şekilli Hat A `.bin`'inin hızını verir (8k × 24 dışındaki Hat B adaylarının `.bin`'i yoktur); ölçülen modelin hızı değildir, yalnız şekil referansıdır.

### B.5 Kart hızı (kart_tok_s) notu

Seri loglar yüklenen modelin adını yazmaz. Her kart koşusunun hangi `.bin` ile yapıldığı, log tokenlarının modellerin PC referanslarıyla karşılaştırılmasıyla belirlenmiş ve `results/esp_run_models.csv` dosyasına yazılmıştır. Kart sütunları yalnız o satırın kendi `.bin`'i kartta çalıştırılmışsa doludur; şekil eşleşmesi kullanılmaz, çünkü kart motoru EOS'ta durur ve hız üretim uzunluğuna bağlıdır. Kartta dört `.bin` çalıştırılmıştır: Hat A v2 QAT (`QA_v8k_L24_t2.bin`), Hat A final (`QA4_v8k_L24_e16_t2.bin`), Hat B eski 100M (`QB_v8k_L24_t2.bin`) ve Hat B 1B (`QB_v8k_L24_1B_ramp_t2.bin`). v2 QAT ile Hat B eski model 2026-12-18'de güncel donanım yazılımıyla bu amaçla koşturulmuştur. Her satırda hız ve `kart=PC` aynı koşu alt kümesindendir (gramerli ya da gramersiz). HF aşaması satırları (final QAT, gramer) "kart satırında" yazar; aynı `.bin`'in kart ölçümü kart satırındadır.

`sığmaz`: mevcut yükleme yöntemi modelin tamamını PSRAM'e kopyaladığından, ağırlıklar tek başına 32 MiB PSRAM'den (33554432 bayt) büyükse model kartta çalışamaz; bu hücrelerde `kart=PC` `uygulanamaz`dır. Boyutlar `memory_budget.csv` (fp16/int8/int4, teorik), `ternary_size.csv` (`file_t2`) ya da 360M öğretmen için `parametre × 2` bayttan (fp16 alt sınırı) hesaplanmıştır. Sığması, çalışacağı anlamına gelmez (KV önbelleği, tamponlar ve rezerv ayrıca gerekir, Tablo 5.8). `t_row` PTQ satırları: motorda fp32 aktivasyon yolu (`matmul_ternary_f32`) vardır; ancak bu yapılandırmalarda gömme fp32'dir (`ptq_bits.csv` `embed=fp32`), `.bin` biçimi yalnız int8 gömme kabul eder ve bu yapılandırmalar `.bin` olarak dışa aktarılmamıştır. Boyutları `file_t2 − emb_int8 + vocab × 576 × 4` bayt olarak hesaplanmıştır (teorik); PSRAM'i aştıklarından kart hücreleri `sığmaz`, PC hızı `ölçülmedi`dir.

Kart satırlarının kalite sütunları HF değil, karttaki `.bin`'in (int8 gömme) PC C motorundaki (`runt.exe`) ölçümüdür (`results/c_task_eval.csv`). Bu motor kartla 40/40 (Hat A) token düzeyinde aynı çıktıyı verir. En uzun üretim 37 token olduğundan kartın 48 token sınırı bu kümelerde sonucu etkilemez.

<!-- /landscape -->

## Ek C. Final Modellerin Hiperparametreleri

**Tablo C.1.** Final modellerin eğitim hiperparametreleri.

| Parametre | QA4_v8k_L24_e16 | QB_v8k_L24_1B_ramp |
|---|---|---|
| `line` | A | B |
| `ckpt_dir` | checkpoints/qat_v4/QA4_v8k_L24_e16/best | checkpoints/qat_v4/QB_v8k_L24_1B_ramp/best |
| `student` | /content/out/lineA_v4/distill/A4_v8k_L24/best | checkpoints/distill/B_v8k_L24/best |
| `teacher` | /content/out/lineA_v4/sft/smol360_v4 | HuggingFaceTB/SmolLM2-360M |
| `lr` | 0.0005 | 0.0005 |
| `epochs` | 16 | n/a |
| `max_tokens` | n/a | 1000000000 |
| `max_steps` | 0 | 0 |
| `best_step` | 7705 | 30518 |
| `batch_size` | 32 | 8 |
| `grad_accum` | 1 | 4 |
| `effective_batch_size` | 32 | 32 |
| `seq_len` | n/a | 1024 |
| `max_len` | 128 | n/a |
| `chunk` | 2048 | 2048 |
| `alpha` | 0.5 | 0.5 |
| `temperature` | 2.0 | 2.0 |
| `qat_ramp_steps` | 0 | 2000 |
| `patience` | 8 | 10 |
| `warmup` | 0.03 | 0.03 |
| `weight_decay` | 0.01 | 0.01 |
| `amp` | bf16 | bf16 |
| `train_data` | /content/proj/data/commands/v4/train.jsonl | n/a |
| `val_data` | /content/proj/data/commands/dev_v3.jsonl | n/a |
| `stream_data` | n/a | hf:cosmopedia-v2=0.5,hf:fineweb-edu-dedup=0.5 |
| `best_metric` | [0.815, 0.08744081822330108] | [1.3120569347515016] |
| `metric_name` | val_em, val_loss | val_bpb (WikiText-2 valid 65536 token, val_ctx 1024) |
| `qat_format` | ternary_b158 | ternary_b158 |
| `qat_scale` | row | row |
| `act_quant` | int8 | int8 |
| `n_linear` | 168 | 168 |

*Kaynak:* `results/hparams_final.csv`, satır 2–3. "n/a" değerleri o koşu için geçerli olmayan parametrelerdir. Ek olarak `QA4_v8k_L24_e16` için toplam 10385 adım ve 18209082 token: `results/v4_colab/lineA_v4_qat_queue_v4.csv`, satır 7.
## Ek D. Ölçüm Notları

**D.1 Ölçüm hassasiyeti (`dtype`).** Tablo B.1'in 1–10. satırları `bf16`, 11–20. satırları `fp32` ile ölçülmüştür. Aynı model farklı `dtype` ile küçük fark gösterebilir. Örneğin `A2_v8k_L24`, `bf16` ile test_draft'ta 0.9126 ve test_v3'te 0.6009 EM alırken (`task_eval.csv`, satır 38 ve 80), `fp32` ile 0.9175 ve 0.5964 EM almıştır (`ptq_bits.csv`, satır 2 ve 3).

**D.2 HF ile C motoru farkı.** HF QAT değerlendirmesinde gömme FP32'dir. Dışa aktarılan `.bin` dosyası ve kart ise int8 gömme kullanır. HF ile C motorunun tam eşleşmesi şöyledir: Hat A'da `qat_fp32emb` referansıyla 15/20, `qat_emb8` referansıyla 13/20 tam 48 tokenlık eşleşme, 20/20 geçerli C metni (`ternary_c_check_A_new.csv`). Hat B'de `qat_fp32emb` ile 5/12, `qat_emb8` ile 8/12 tam 32 tokenlık eşleşme, 12/12 geçerli C metni (`ternary_c_check_B_new.csv`). int8 aktivasyonda HF ile C arasında birebir eşleşme beklenmez. Kart ile PC C motoru ise birebir eşleşir (Hat A 40/40, Hat B 12/12).

**D.3 İki FP32 değerlendirme arasındaki tek örneklik fark.** `QA4_v8k_L24_e16`, Colab'daki değerlendirmede (`lineA_v4_task_eval_v4.csv`, satır 90 ve 92) test_draft'ta 0.9515, test_v3'te 0.8565 EM almıştır. Yerel PC'deki değerlendirmede (`ptq_bits.csv`, satır 16–17) değerler 0.9563 ve 0.8520'dir. Fark her kümede tek örnektir. Nedeni doğrulanmamıştır. Olası nedenler (hiçbiri test edilmemiştir): Colab GPU'su ile yerel RTX 4070 arasındaki FP32 sayısal farklar, batch ve dolgu farkı ya da `ptq_bits.py` ile `eval_testset_all.py` değerlendirme yollarının farklılığı.

**D.4 Donanım yazılımı durumu.** 2026-12-03 tarihli PC eşleşme koşuları sırasında çalışma ağacında commit'lenmemiş değişiklikler vardır (`export/c_ref/runt.c`, `firmware/llm_p4/main/{Kconfig.projbuild, llm.c, llm_math.h}`, `firmware/llm_p4/test/` altındaki kontrol betikleri ve beklenen çıktılar). Commit öncesi koşuların çalışma ağacı durumu kayıtlı değildir. Kart yeniden koşusunun (`serial_20261203_155105.log`) hangi derlemeyle yapıldığı da kayıtlı değildir.

**D.5 Kart hızının değerleri.** Denetim döneminde Hat A için iki kart koşusu vardır: `serial_20261203_155105.log` (`esp_compare.csv`, satır 186–225) ve `serial_20261203_165346.log` (satır 226–265); ikisi de 40/40 eşleşmiştir. Metinde geçen 2.885 tok/s, ilk koşunun 40 denemesinin (20 düz + 20 gramerli) medyanıdır. Ana tablo, tüm denemeleri eşleşen en yeni koşuyu kullanır: bu koşunun gramerli 20 denemesinin medyanı 2.8785 tok/s (tabloda 2.878), gramersiz 20 denemesinin medyanı 2.89 tok/s, 40 denemenin medyanı 2.8855 tok/s'dir. İlk koşunun gramerli medyanı da 2.8785'tir. Koşu saatleri (yerel 15:51 ve 16:53) iki denetim düzeltmesi commit'inin (`95c9d55` 16:06, `f13c2fa` 17:08) zamanlarıyla karşılaştırıldığında, ilk koşu birinci düzeltmeden önce, ikinci koşu iki düzeltme arasında yapılmıştır; hangi derlemenin karta yüklendiği ise log'da yazmaz. 2026-12-18'de kart güncel kaynaktan derlenen donanım yazılımıyla yeniden yüklenmiş ve final model 40/40 eşleşmiştir (`serial_20261218_035658.log`, satır 330–369): gramerli medyan 2.8785, gramersiz 2.89, 40 koşu medyanı 2.886 tok/s. Gramerli ve gramersiz medyanlar 2026-12-03 koşusuyla aynıdır (o koşunun 40 koşu medyanı 2.8855); ana tablo bu en yeni koşuyu kullanır.

**D.6 Gizlilik.** Wi-Fi ağ adı ve parolası tezde ve ölçüm kayıtlarında yer almaz.

<!-- pagebreak -->

# ÖZGEÇMİŞ {.on}

{{Ad Soyad, doğum yeri ve yılı, eğitim bilgileri, iletişim adresi (üniversite kılavuzuna göre).}}
