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
- Kart hızları: `esp_compare.csv`, satır 2–41 (TMAC), 42–81 (+önek), 82–121 (PIE), 134–145 (Hat B), 146–185 (Hat A v4), 186–225 (denetim dönemi).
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

Bu ekteki tablolar `eval/main_table.py` tarafından `results/*.csv` dosyalarından üretilen `results/main_table.md` ile hücre hücre aynıdır. Bölüm 5'teki Tablo 5.1, 5.2 ve 5.7 bu tabloların özet görünümleridir.

### B.1 Hat A tam tablosu

**Tablo B.1.** Hat A: komut → JSON ana karşılaştırma (tam).

| # | aşama | model/yol | veri | vocab | katman | parametre | format | boyut_MiB | draft_json_valid | draft_EM | draft_intent | draft_slot_f1 | v3_EM | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal (SFT öncesi) | SmolLM2-135M-Instruct | - | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 0.0049 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 2 | 2 SFT 135M | checkpoints/sft/smol135_v2 | v2 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9223 | 0.9854 | 0.9623 | 0.7489 | ölçülmedi | ölçülmedi | ölçülmedi |
| 3 | 2 SFT 135M | sft/smol135_v4 | v4 | 49152 | 30 | 134515008 | bf16 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9612 | 1.0000 | 0.9760 | 0.9058 | ölçülmedi | ölçülmedi | ölçülmedi |
| 4 | 2 SFT öğretmen 360M | checkpoints/sft/smol360_v2 (SmolLM2-360M-Instruct) | v2 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9223 | 0.9854 | 0.9576 | 0.8296 | ölçülmedi | ölçülmedi | ölçülmedi |
| 5 | 2 SFT öğretmen 360M | sft/smol360_v4 (SmolLM2-360M-Instruct) | v4 | 49152 | 32 | 361821120 | bf16 ölçüm | ölçülmedi | 1.0000 | 0.9417 | 1.0000 | 0.9660 | 0.9327 | ölçülmedi | ölçülmedi | ölçülmedi |
| 6 | 3 vocab küçültme | checkpoints/vocab16384/smol135_v2 | v2 | 16384 | 30 | 115640640 | bf16 ölçüm / fp16 boyut | 220.6 | 1.0000 | 0.9223 | 0.9854 | 0.9640 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 7 | 3 vocab küçültme | checkpoints/vocab8192/smol135_v2 | v2 | 8192 | 30 | 110922048 | bf16 ölçüm / fp16 boyut | 211.6 | 1.0000 | 0.9126 | 0.9806 | 0.9538 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 8 | 4 budama (distillation yok) | checkpoints/pruned/v8192_smol135v2_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 0.9709 | 0.4612 | 0.9223 | 0.6104 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 9 | 5 distillation | checkpoints/distill/A2_v8k_L24 | v2 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9126 | 0.9757 | 0.9448 | 0.6009 | ölçülmedi | ölçülmedi | ölçülmedi |
| 10 | 5 distillation | distill/A4_v8k_L24 | v4 | 8192 | 24 | 89681472 | bf16 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9709 | 1.0000 | 0.9829 | 0.9148 | ölçülmedi | ölçülmedi | ölçülmedi |
| 11 | 6 PTQ ternary (eğitimsiz) | distill/A2_v16k_L30 -> ptq_A2_v16k_L30_row_t2.bin | v2 | 16384 | 30 | 115640640 | ternary t2 (satır ölçek) + int8 aktivasyon, ölçüm fp32 | 35.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | 48.31 | ölçülmedi | ölçülmedi |
| 12 | 6 PTQ int8_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.0000 | 0.9223 | 0.9806 | 0.9501 | 0.5964 | ölçülmedi | ölçülmedi | ölçülmedi |
| 13 | 6 PTQ int4_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9709 | 0.9432 | 0.5022 | ölçülmedi | ölçülmedi | ölçülmedi |
| 14 | 6 PTQ int4_g64 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.0000 | 0.9029 | 0.9757 | 0.9468 | 0.5605 | ölçülmedi | ölçülmedi | ölçülmedi |
| 15 | 6 PTQ t_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 25.36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | ölçülmedi |
| 16 | 6 PTQ t_row_a8 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 25.36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 67.96 | ölçülmedi | ölçülmedi |
| 17 | 7 ternary QAT | checkpoints/qat/QA_v8k_L24 | v2 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.8689 | 0.9660 | 0.9107 | 0.3946 | 67.96 | ölçülmedi | ölçülmedi |
| 18 | 7 ternary QAT | qat/QA4_v8k_L24 | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9466 | 0.9903 | 0.9677 | 0.8251 | 67.96 | ölçülmedi | ölçülmedi |
| 19 | 7 ternary QAT | qat/QA4_v8k_L24_e16 (FINAL) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon, ölçüm fp32 | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8565 | 67.96 | ölçülmedi | ölçülmedi |
| 20 | 8 kısıtlı çözümleme (gramer) | qat/QA4_v8k_L24_e16 + grammar_v2 | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer maskesi, ölçüm fp32 | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 67.96 | ölçülmedi | ölçülmedi |
| 21 | 9 ESP32-P4 kartı | QA4_v8k_L24_e16_t2.bin + grammar_v2 (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer, kart, ölçüm fp32 | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 67.96 | 2.878 | 40/40 |

*Kaynak:* `results/main_table.md`, `results/main_table_A.csv`.

**Ölçüm notları (Tablo B.1).**

- **`dtype` ayrımı ve çift ölçüm:** Satır 1–10 (orijinal/SFT/vocab/budama/distill) `results/task_eval.csv` ve `results/v4_colab/lineA_v4_task_eval_v4.csv`'de **`dtype=bf16`** ile; satır 11–20 (PTQ ve QAT) ise **`dtype=fp32`** ile ölçülmüştür. Aynı model farklı `dtype` ile küçük farklılık gösterebilmektedir: örneğin `A2_v8k_L24` modeli `task_eval.csv`'de `bf16` ile `test_draft` EM `0.9126` (satır 38) ve `test_v3` EM `0.6009` (satır 80) verirken, `results/ptq_bits.csv`'de `fp32` ile `test_draft` EM `0.9175` (satır 2) ve `test_v3` EM `0.5964` (satır 3) vermektedir.
- **Kalite = HF (`fp32` gömme) vs kart (`int8` gömme):** Satır 17–20'deki kalite metrikleri HF üzerinde `fp32` gömmeyle ölçülmüştür (QAT'te gömme fakequant edilmemektedir); dışa aktarılan `.bin` ve ESP32-P4 kartı ise `int8` gömme kullanır. Kart satırının (satır 21) kalite sütunları HF satırından (satır 20) alınmıştır. Kart ile PC C motoru token eşleşmesi ayrıca doğrulandı (`results/esp_compare.csv`: Hat A `40/40`, Hat B `12/12`); HF↔C farkı ise `results/ternary_c_check_A_new.csv` (`qat_fp32emb`: `15/20`, `qat_emb8`: `13/20` tam 48-token eşleşmesi, `20/20` `c_text_ok=True`) ve `results/ternary_c_check_B_new.csv` (`qat_fp32emb`: `5/12`, `qat_emb8`: `8/12` tam 32-token eşleşmesi, `12/12` `c_text_ok=True`) dosyalarında (`qat_fp32emb` ve `qat_emb8` referanslarıyla) ölçülmüştür.

**Hücre kaynakları (Tablo B.1; `results/main_table.md`, satır 35–55).**

1. `parametre<-baseline.csv:baseline` (aynı vocab×katman) | `draft_*<-task_eval.csv:pre_sft` (`n=206`) | `boyut_MiB<-memory_budget.csv:fp16 49152x30` (teorik, fp16).
2. `parametre<-baseline.csv:baseline` | `draft_*<-task_eval.csv:sft_v2` (`n=206`) | `v3_EM<-task_eval.csv:smol135_v2_normal__v3` (`n=223`) | `boyut_MiB<-memory_budget.csv:fp16 49152x30`.
3. `parametre<-baseline.csv:baseline` | `draft_*<-v4_colab/lineA_v4_task_eval_v4.csv:smol135_v4_normal__draft` (`n=206`) | `v3_EM<-v4_colab/lineA_v4_task_eval_v4.csv:smol135_v4_normal__test3` (`n=223`) | `boyut_MiB<-memory_budget.csv:fp16 49152x30`.
4. `parametre<-baseline.csv:baseline[HuggingFaceTB/SmolLM2-360M-Instruct]` | `draft_*<-task_eval.csv:sft_v2` (`n=206`) | `v3_EM<-task_eval.csv:smol360_v2_normal__v3` (`n=223`).
5. `parametre<-baseline.csv:baseline[HuggingFaceTB/SmolLM2-360M-Instruct]` | `draft_*<-v4_colab/lineA_v4_task_eval_v4.csv:smol360_v4_normal__draft` (`n=206`) | `v3_EM<-v4_colab/lineA_v4_task_eval_v4.csv:smol360_v4_normal__test3` (`n=223`).
6. `parametre<-baseline.csv:vocab16k` | `draft_*<-task_eval.csv:sft_v2_vocab16384` (`n=206`) | `boyut_MiB<-memory_budget.csv:fp16 16384x30`.
7. `parametre<-baseline.csv:vocab8k` | `draft_*<-task_eval.csv:sft_v2_vocab8192` (`n=206`) | `boyut_MiB<-memory_budget.csv:fp16 8192x30`.
8. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*<-task_eval.csv:pruned_nodistill_v2` (`n=206`) | `boyut_MiB<-memory_budget.csv:fp16 8192x24`.
9. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*<-task_eval.csv:distill_A2_v8k_L24` (`n=206`) | `v3_EM<-task_eval.csv:A2_v8k_L24_normal__v3` (`n=223`) | `boyut_MiB<-memory_budget.csv:fp16 8192x24`.
10. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*<-v4_colab/lineA_v4_task_eval_v4.csv:A4_v8k_L24_normal__draft` (`n=206`) | `v3_EM<-v4_colab/lineA_v4_task_eval_v4.csv:A4_v8k_L24_normal__test3` (`n=223`) | `boyut_MiB<-memory_budget.csv:fp16 8192x24`.
11. `parametre<-baseline.csv:vocab16k` | `draft_*<-qat.csv:kind=ptq,line=A,scale=row,act=int8` (`n=206`) | `boyut_MiB<-ternary_size.csv:16384x30 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v16k_L30_row_t2.bin` (`runt`, 1 thread).
12–14. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*` ve `v3_EM<-ptq_bits.csv:A2_v8k_L24/{int8_row,int4_row,int4_g64}` (`n=206` / `n=223`) | `boyut_MiB<-memory_budget.csv:{int8,int4} 8192x24` (teorik).
15–16. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*` ve `v3_EM<-ptq_bits.csv:A2_v8k_L24/{t_row,t_row_a8}` (`n=206` / `n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s`: yalnız satır 16'da (`t_row_a8`, int8 aktivasyon) dolu: `ternary_c_speed.csv:QA_v8k_L24_t2.bin` (`runt`, 1 thread) şekil eşleşmesiyle, bu PTQ modelinin kendi `.bin`'i ölçülmedi (satır 15 `t_row`: `ölçülmedi`); bkz. Ek B.4.
17. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*<-task_eval.csv:qat_QA_v8k_L24` (`n=206`) | `v3_EM<-task_eval.csv:QA_v8k_L24_normal__v3` (`n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
18–20. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*` ve `v3_EM<-v4_colab/lineA_v4_task_eval_v4.csv:{QA4_v8k_L24_normal,QA4_v8k_L24_e16_normal,QA4_v8k_L24_e16_constrained}` (`n=206` / `n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (satır 18-20 ve 21'de başka bir modelin `.bin`'i ile şekil eşleşmesi; bkz. Ek B.4).
21. Kalite sütunları HF satır 20'den (`fp32` gömme) alınmıştır; kart (`int8` gömme) ile PC C motoru token eşleşmesi ayrıca doğrulanmıştır (`kart=PC` = `40/40`, tüm koşular), HF↔C farkı `results/ternary_c_check_A_new.csv` (`qat_fp32emb` ve `qat_emb8`) dosyasındadır | `kart_tok_s<-esp_compare.csv:serial_20261203_155105.log`: **yalnız 20 gramerli koşunun medyanı `2.8785`** (tabloda 3 ondalıkla `2.878`; min `2.838`, max `2.917`; gramerli satır olduğundan `main_table.py` yalnız gramerli koşuları seçer) | tez metninde (Bölüm 5.8, 6.7, 7.1) geçen **`2.885`** ise aynı logun **40 koşu (20 düz + 20 gramerli) medyanıdır** (min `2.838`, max `2.929`; 20 düz koşu medyanı `2.8905`): iki değer aynı koşunun farklı alt kümeleridir `[results/esp_compare.csv, satır 186-225]`. Önceki kart koşusu `serial_20261127_004659.log` (40 koşu medyanı `2.902`, satır 146-185) `main_table.py` tarafından artık seçilmez; hat için tüm koşuları eşleşen en yeni kart koşusu kullanılır.

### B.2 Hat B tam tablosu

**Tablo B.2.** Hat B: genel metin ana karşılaştırma (tam).

| # | aşama | model/yol | vocab | katman | parametre | format | boyut_MiB | bpb_ctx1024 | bpb_ctx2048 | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal base | HuggingFaceTB/SmolLM2-135M | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 0.9151 | 0.8906 | ölçülmedi | ölçülmedi | ölçülmedi |
| 2 | 2 vocab küçültme | checkpoints/vocab16384/base135 | 16384 | 30 | 115640640 | fp32 ölçüm / fp16 boyut | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | ölçülmedi | ölçülmedi |
| 3 | 2 vocab küçültme | checkpoints/vocab8192/base135 | 8192 | 30 | 110922048 | fp32 ölçüm / fp16 boyut | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | ölçülmedi | ölçülmedi |
| 4 | 3 budama (distillation yok) | checkpoints/pruned/base135 L24 (49k vocab) | 49152 | 24 | 113274432 | fp32 ölçüm / fp16 boyut | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | ölçülmedi | ölçülmedi |
| 5 | 4 distillation | checkpoints/distill/B_v8k_L24 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.1684 | 1.1393 | ölçülmedi | ölçülmedi | ölçülmedi |
| 6 | 4b PTQ int8_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 7 | 4b PTQ int4_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 8 | 4b PTQ int4_g64 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 9 | 4b PTQ t_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 25.36 | 6.9497 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 10 | 4b PTQ t_row_a8 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 25.36 | 7.0681 | ölçülmedi | 67.96 | ölçülmedi | ölçülmedi |
| 11 | 4b PTQ int8_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int8 (row), akt=fp32, emb=fp32, ölçüm fp32 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 12 | 4b PTQ int4_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (row), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 13 | 4b PTQ int4_g64 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (g64), akt=fp32, emb=fp32, ölçüm fp32 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 14 | 4b PTQ t_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=fp32, emb=fp32, ölçüm fp32 | 35.10 | 5.5828 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 15 | 4b PTQ t_row_a8 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=int8, emb=fp32, ölçüm fp32 | 35.10 | 5.6158 | ölçülmedi | 48.31 | ölçülmedi | ölçülmedi |
| 16 | 5 ternary QAT (eski, 100M token) | checkpoints/qat/QB_v8k_L24 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.4467 | 1.4533 | 67.96 | ölçülmedi | ölçülmedi |
| 17 | 5 ternary QAT (yeni, 1B token ramp) | checkpoints/qat/QB_v8k_L24_1B_ramp | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.2536 | 1.4917 | 67.96 | ölçülmedi | ölçülmedi |
| 18 | 6 ESP32-P4 kartı | QB_v8k_L24_1B_ramp_t2.bin (kartta) | 8192 | 24 | 89681472 | ternary t2, kart | 25.36 | 1.2536 | 1.4917 | 67.96 | 2.904 | 12/12 |

*Kaynak:* `results/main_table.md`, `results/main_table_B.csv`.

*Protokol farkı ve kalite notu (Tablo B.2):* `bpb_ctx1024` sütunu **`ctx = 1024, stride = 512`** (`results/lineB_bpb_ctx1024.csv` ve `results/ptq_bits.csv`), `bpb_ctx2048` sütunu ise **`ctx = 2048, stride = 1024`** (`results/baseline.csv`, `results/pruning_bpb.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) penceresiyle ve `dtype=fp32` ile ölçülmüştür. Aynı WikiText-2 test metni (`n_bytes = 1292013`) kullanılsa da bağlam ve kayma farkı nedeniyle iki sütun birbirinin yerine konulmamalıdır. Satır 17 (`QB_v8k_L24_1B_ramp`) `seq_len = 1024` ile eğitildiği için `[results/hparams_final.csv, satır 3]` `ctx = 1024`'te `1.2536` (`1.253621`) ile eski QAT koşusundan (`1.4467`) belirgin biçimde iyiyken, eğitim dışı uzun bağlamda (`ctx = 2048`) `1.4917` (`1.491683`) ile eski QAT koşusundan (`1.4533`, `1.453300`) kötüdür `[results/qat_bpb.csv, satır 5, 8]`. Satır 16–17 kalite değerleri HF `fp32` gömmeyle ölçülmüş, kart satırının (satır 18) kalite sütunları satır 17'den alınmıştır; kart (`int8` gömme) ile PC C motoru token eşleşmesi `12/12` olarak doğrulanmıştır (`results/esp_compare.csv`), HF↔C farkı ise `results/ternary_c_check_B_new.csv` (`qat_fp32emb` ve `qat_emb8`) dosyasındadır. *(Satır 16'daki `checkpoints/qat/QB_v8k_L24` ana tabloda "eski, 100M token" etiketiyle geçer ve `results/qat_queue.csv` satır 11'de `tokens_seen = 100007936` olarak kayıtlıdır. `train/queues/qat_lineB_long.json` kuyruğundaki 300M tokenlık `QB_v8k_L24_300M` koşusu bu tablolarda yer almaz.)*

**Hücre kaynakları (Tablo B.2; `results/main_table.md`, satır 84–101).**

1. `parametre<-baseline.csv:baseline` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:base135_ctx1024` | `bpb_ctx2048<-baseline.csv:baseline` | `boyut_MiB<-memory_budget.csv:fp16 49152x30`.
2–3. `parametre<-baseline.csv:{vocab16k,vocab8k}` | `bpb_ctx2048<-baseline.csv:{base_vocab16384,base_vocab8192}` | `boyut_MiB<-memory_budget.csv:fp16 {16384,8192}x30`.
4. `parametre<-pruning_bpb.csv:pruned_L24_bi` | `bpb_ctx2048<-pruning_bpb.csv:base_pruned_L24_bi` | `boyut_MiB<-memory_budget.csv:fp16 49152x24`.
5. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L24_ctx1024` | `bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L24` | `boyut_MiB<-memory_budget.csv:fp16 8192x24`.
6–10. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-ptq_bits.csv:B_v8k_L24/{int8_row,int4_row,int4_g64,t_row,t_row_a8}` (`ctx=1024, stride=512`) | `boyut_MiB<-memory_budget.csv:{int8,int4} 8192x24` veya `ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s`: yalnız satır 10'da (`t_row_a8`) dolu, `ternary_c_speed.csv:QA_v8k_L24_t2.bin` şekil eşleşmesiyle; satır 6-9 `ölçülmedi` (bkz. Ek B.4).
11–15. `parametre<-baseline.csv:vocab16k` | `bpb_ctx1024<-ptq_bits.csv:B_v16k_L30/{int8_row,int4_row,int4_g64,t_row,t_row_a8}` (`ctx=1024, stride=512`) | `boyut_MiB<-memory_budget.csv:{int8,int4} 16384x30` veya `ternary_size.csv:16384x30 file_t2_MiB` | `PC_tok_s`: yalnız satır 15'te (`t_row_a8`) dolu, `ternary_c_speed.csv:ptq_A2_v16k_L30_row_t2.bin` şekil eşleşmesiyle (Hat A PTQ `.bin`'i); satır 11-14 `ölçülmedi` (bkz. Ek B.4).
16. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_old_ctx1024` | `bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L24` | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (şekil eşleşmesi, bkz. Ek B.4).
17. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_1B_ramp_ctx1024` | `bpb_ctx2048<-qat_bpb.csv:QB_v8k_L24_1B_ramp_ctx2048` (`1.491683`, satır 8) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (şekil eşleşmesi).
18. Kalite sütunları HF satır 17'den (`fp32` gömme) alınmıştır (HF↔C farkı `results/ternary_c_check_B_new.csv`) | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (şekil eşleşmesi) | `kart_tok_s<-esp_compare.csv:serial_20261127_003449.log` medyan 12 koşu (`esp_compare_lineB_v2.log`) | `kart=PC<-esp_compare.csv:serial_20261127_003449.log` `match` sütunu.

### B.3 Hat B vocab × katman alt tablosu

**Tablo B.3.** Hat B adayları: vocab × katman hız–kalite alt tablosu (tam).

| # | vocab | katman | parametre | distill_bpb_ctx1024 | qat_bpb_ctx1024 | qat1B_bpb_ctx1024 | distill_bpb_ctx2048 | qat_bpb_ctx2048 | qat1B_bpb_ctx2048 | boyut_MiB | PC_tok_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | ölçülmedi | 30.57 | ölçülmedi |
| 2 | 8192 | 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 1.4917 | 25.36 | 67.96 |
| 3 | 8192 | 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | ölçülmedi | 21.89 | 79.25 |
| 4 | 16384 | 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | ölçülmedi | 35.10 | 48.31 |
| 5 | 16384 | 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | ölçülmedi | 29.89 | ölçülmedi |
| 6 | 16384 | 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | ölçülmedi | 26.42 | ölçülmedi |

*Kaynak:* `results/main_table.md`, `results/main_table_B_sub.csv`.

`bpb_ctx1024` = ana protokol (`ctx = 1024, stride = 512`); `bpb_ctx2048` = ayrı protokol (`ctx = 2048, stride = 1024`). `qat_*` = eski QAT kuyruğu (`results/qat_queue.csv` satır 8-13'te her biri `100007936` ≈ 100M token); `qat1B` = yeni 1B kademeli QAT (yalnız `8k × 24`). Boyut = `results/ternary_size.csv` v3 `.bin`; PC tok/s = `results/ternary_c_speed.csv` (`runt`, 1 thread, `RUNT_MATMUL=1`); yalnız ölçülmüş şekiller doldurulmuş, bunlar başka modellerin `.bin`'i ile şekil eşleşmesiyle alınmıştır (bkz. Ek B.4).

*Protokol farkı notu (Tablo B.3):* `*_ctx1024` sütunları `ctx = 1024, stride = 512` (`results/lineB_bpb_ctx1024.csv`), `*_ctx2048` sütunları `ctx = 2048, stride = 1024` (`results/distill_bpb.csv`, `results/qat_bpb.csv`) protokolündedir; iki grup sütun doğrudan birbirinin yerine kullanılmamalıdır. `qat1B_bpb_ctx2048` hücresindeki `1.4917` (`1.491683`) değeri `seq_len = 1024` eğitimi nedeniyle uzun bağlamda eski QAT koşusundan (`1.4533`) kötüdür `[results/qat_bpb.csv, satır 5, 8]`.

**Hücre kaynakları (Tablo B.3).** `results/main_table.md`, satır 118-123. Ek sütun `qat1B_bpb_ctx2048` `main_table.md`'de yoktur: yalnız satır 2'deki değer (`1.4917`) `results/qat_bpb.csv` satır 8'den (`QB_v8k_L24_1B_ramp_ctx2048`, `1.491683`) eklenmiştir, bu sütunun diğer hücreleri `ölçülmedi`dir; diğer tüm sütunlar `main_table.md`'dendir:

1. `parametre<-baseline.csv:vocab8k` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L30_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L30_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L30` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L30` | `boyut_MiB<-ternary_size.csv:8192x30 file_t2_MiB`.
2. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L24_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_old_ctx1024` | `qat1B_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_1B_ramp_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L24` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L24` | `qat1B_bpb_ctx2048<-qat_bpb.csv:QB_v8k_L24_1B_ramp_ctx2048` (`1.491683`, satır 8) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
3. `parametre<-distill_bpb.csv:distill_B_v8k_L20` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L20_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L20_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L20` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L20` | `boyut_MiB<-ternary_size.csv:8192x20 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v8k_L20_row_t2.bin`.
4. `parametre<-baseline.csv:vocab16k` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L30_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L30_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L30` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L30` | `boyut_MiB<-ternary_size.csv:16384x30 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v16k_L30_row_t2.bin`.
5. `parametre<-distill_bpb.csv:distill_B_v16k_L24` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L24_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L24_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L24` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L24` | `boyut_MiB<-ternary_size.csv:16384x24 file_t2_MiB`.
6. `parametre<-distill_bpb.csv:distill_B_v16k_L20` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L20_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L20_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L20` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L20` | `boyut_MiB<-ternary_size.csv:16384x20 file_t2_MiB`.

### B.4 PC hızı (PC_tok_s) notu

`PC_tok_s`, `results/ternary_c_speed.csv`'de ölçülmüş yalnız üç `.bin` için doğrudan ölçümdür: `QA_v8k_L24_t2.bin` (`8k × 24`, `67.96` tok/s), `ptq_A2_v8k_L20_row_t2.bin` (`8k × 20`, `79.25`) ve `ptq_A2_v16k_L30_row_t2.bin` (`16k × 30`, `48.31`). Başka bir modelin `.bin`'i ile aynı `vocab × katman` şekline sahip hücrelere (Tablo B.1 satır 16 ve 18-21, Tablo B.2 satır 10, 15, 16-18, Tablo B.3 satır 2-4 [satır 2'nin ölçüm kaynağı Hat A `QA_v8k_L24` `.bin`'idir]) bu değer **şekil eşleşmesiyle** yazılmıştır; o modellerin kendi `.bin` dosyasında ayrıca PC hızı ölçülmemiştir. Gerekçe (kod okumasıyla; ölçümle değil): hız yalnız şekle bağlıdır, ağırlık değerlerine değil — `export/c_ref/runt.c` içindeki `matmul_ternary` iç döngüleri (hem `RUNT_MATMUL=0` LUT hem `RUNT_MATMUL=1` kipi) yalnız `n`, `d` ve `n/4` ile sınırlı sabit uzunluklu döngülerdir ve ağırlık ya da aktivasyon değerine bağlı dallanma içermez (yalnız `1 KiB`'lık `TRIT_LUT`'ta değer-bağımlı adresleme vardır, tablo önbellekte kalır). Bu çıkarım bir **varsayımdır**: aynı şekilli farklı ağırlıklarla ayrı bir hız ölçümü yapılmamıştır. `t_row` (fp32 aktivasyon) PTQ satırlarında `runt` int8 aktivasyonlu olduğundan PC hızı yazılmaz (`ölçülmedi`). Karttaki `llm.c` çekirdekleri (TMAC/PIE) bu PC hücrelerinde kullanılmaz.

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

**D.5 Kart hızının iki değeri.** Aynı kart koşusu (`serial_20261203_155105.log`) için iki medyan raporlanmıştır. 2.885 tok/s, 40 koşunun (20 düz + 20 gramerli) medyanıdır. 2.8785 tok/s (tabloda 2.878) ise yalnızca 20 gramerli koşunun medyanıdır. Ana tablo gramerli satırı gösterdiği için ikincisini kullanır (`esp_compare.csv`, satır 186–225).

**D.6 Gizlilik.** Wi-Fi ağ adı ve parolası tezde ve ölçüm kayıtlarında yer almaz.

<!-- pagebreak -->

# ÖZGEÇMİŞ {.on}

{{Ad Soyad, doğum yeri ve yılı, eğitim bilgileri, iletişim adresi (üniversite kılavuzuna göre).}}
