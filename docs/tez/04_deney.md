# 4. DENEY DÜZENİ

## 4.1 Donanım ve Yazılım Ortamı

Deneylerde kullanılan donanım ve yazılım Tablo 4.1'de özetlenmiştir.

**Tablo 4.1.** Donanım ve yazılım ortamı.

| Ortam | Bileşen | Değer |
|---|---|---|
| Yerel PC | GPU | NVIDIA GeForce RTX 4070, 11.99 GiB (12282 MiB) VRAM |
| | CPU | AMD Ryzen 5 7600 6-Core, 12 mantıksal çekirdek |
| | Yazılım | CUDA 12.6, PyTorch 2.14.1+cu126, Transformers 5.24.0, Python 3.11.9 |
| | C derleyicisi | w64devkit GCC |
| Google Colab | Hat A v4 hattı | A100 GPU (proje notlarından; ölçüm CSV'lerinde kayıtlı değil) |
| | Veri v4 üretimi | T4 GPU + Ollama `qwen3:14b` (proje notlarından; CSV'de kayıtlı değil) |
| | Hat B 1B kademeli QAT | Colab GPU (GPU adı kayıtlı değil) |
| Hedef kart | Kart | Waveshare ESP32-P4-WIFI6 |
| | Çip, saat | ESP32-P4 revizyon v3.2, 400 MHz |
| | Bellek | 32 MiB PSRAM (200 MHz), 32 MiB flash |
| | Yazılım | ESP-IDF v5.5.6 |

*Kaynak:* `results/env_info.csv`, `results/ternary_c_speed.csv`, `results/esp_mem_budget.csv`. Yerel PC GPU bilgisi `results/env_info.csv` satır 2–3'tendir. Colab GPU adları `README.md` ve `CLAUDE.md` proje notlarından alınmıştır; Colab GPU'larının VRAM ve sürücü bilgisi kayıtlı değildir.

## 4.2 Hat A Değerlendirme Protokolü

Tüm modeller `max_new_tokens = 64` ve greedy çözümleme ile değerlendirilmiştir. Kullanılan metrikler şunlardır:

- **json_valid:** Çıktının geçerli JSON olma oranı.
- **schema_valid:** Çıktının `train/schema.py` doğrulamasından geçme oranı.
- **exact_match (EM):** Çıktının altın kanonik dizeyle birebir aynı olma oranı. Ana kalite ölçütüdür.
- **intent_acc:** Niyetin doğru bulunma oranı.
- **slot_f1:** Slot ve `missing` çiftleri üzerinde hesaplanan mikro F1.

SFT, sözlük, budama ve damıtma satırları `bf16` ile, PTQ, QAT ve kısıtlı çözümleme satırları `fp32` ile ölçülmüştür. HuggingFace (HF) üzerindeki QAT değerlendirmesinde gömme katmanı FP32 kalır, çünkü QAT sırasında gömme kuantize edilmemektedir. Dışa aktarılan `.bin` dosyası ve kart ise int8 gömme kullanır. Bu nedenle iki ayrı doğrulama yapılmıştır: kart ile PC C motorunun token eşleşmesi ve HF ile C motoru arasındaki fark (Bölüm 4.4, Ek D).

## 4.3 Hat B Değerlendirme Protokolü (bpb)

Sözlük değiştiğinde aynı metnin token sayısı da değişir. WikiText-2 test metni 49152 sözlükte 303268, 16384 sözlükte 334717, 8192 sözlükte 370693 tokendır. Bu nedenle perplexity yerine bits-per-byte (bpb, Denklem 2.1) raporlanmıştır. Metnin uzunluğu n_bytes = 1292013 bayttır.

İki kayan pencere protokolü kullanılmıştır:

- **Ana protokol (ctx = 1024, stride = 512):** Tüm Hat B adaylarının ortak karşılaştırması, 1B kademeli QAT koşusu ve PTQ bit deneyi bu protokolle ölçülmüştür. 1B koşusunun eğitim bağlamı da 1024'tür (seq_len = 1024).
- **Başlangıç protokolü (ctx = 2048, stride = 1024):** Orijinal model, sözlük, budama, 100M token damıtma ve ilk QAT ölçümleri bu protokolle alınmıştır.

İki protokolde aynı metin kullanılmıştır. Ancak bağlam uzunluğu ve kayma adımı farklı olduğu için iki protokolün değerleri birbirinin yerine kullanılmamalıdır. Tablolarda iki protokol her zaman ayrı sütunlarda verilmiştir.

## 4.4 C ve ESP32-P4 Doğrulama Protokolü

- **Çekirdek birim testi:** Python referansı ile C ternary çekirdeği 130 durumda karşılaştırılmıştır.
- **PC ↔ kart referans testi:** Hat A için 20 istem × 2 kip (düz ve gramerli) = 40 durum, Hat B için 12 serbest metin istemi kullanılmıştır. Kart çıktıları seri porttan yakalanmış ve PC çıktılarıyla token token karşılaştırılmıştır.
- **PC host ↔ PC referans testi:** Donanım yazılımı `llm.c` PC'de derlenmiş ve `runt.exe` ile karşılaştırılmıştır. Bu testler ternary çekirdek, Hat B ve etkileşimli kip (tokenizer, uçtan uca, cevap ayrıştırma) için ayrı ayrı yapılmıştır.

## 4.5 Uçtan Uca Süre Ölçümü

Gerçek kartla Wi-Fi ve HTTP üzerinden 14 komut 3'er kez çalıştırılmıştır (toplam 42 koşu). Ölçümde tek saat yaklaşımı kullanılmıştır: seri gönderim ve satır varış zamanları PC'de `time.time()` ile, sunucu alış zamanı aynı PC'deki `server.py` geçmişinden alınmıştır. Prefill ve decode süreleri kartın `STATS` çıktısından türetilmiştir. Her koşuda üretilen JSON'un altın çıktıyla aynı olup olmadığı ve sunucuda uygulanıp uygulanmadığı da kaydedilmiştir.
