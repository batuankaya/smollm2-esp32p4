# SmolLM2-135M → ESP32-P4: Mikrodenetleyicide Çevrimdışı Dil Modeli

Hazır bir dil modelini (**SmolLM2-135M**) sözlük (vocab) küçültme, katman budama, bilgi damıtma (distillation) ve **ternary (1.58-bit) quantization** adımlarıyla sıkıştırarak **ESP32-P4** mikrodenetleyicisi üzerinde tamamen çevrimdışı (internetsiz) çalıştıran derin öğrenme dersi projesidir.

---

## 1. Proje Özeti

Proje aynı sıkıştırma ve çıkarım altyapısını kullanan iki ayrı model hattından oluşur:

- **Hat A — Doğal Dil Komutu → JSON Asistanı:**
  - **Öğrenci:** `HuggingFaceTB/SmolLM2-135M-Instruct`
  - **Öğretmen:** `HuggingFaceTB/SmolLM2-360M-Instruct`
  - **Görev:** Doğal dildeki akıllı ev ve asistan komutlarını (ışık, termostat, alarm, zamanlayıcı, müzik vb.) şemaya tam uyumlu JSON nesnelerine çevirmek ve yerel ağdaki 3B akıllı ev simülasyonunu yönetmek.
- **Hat B — Genel Metin Üretimi (Base Model):**
  - **Öğrenci:** `HuggingFaceTB/SmolLM2-135M`
  - **Öğretmen:** `HuggingFaceTB/SmolLM2-360M`
  - **Görev:** İnce ayar (SFT) yapılmaksızın genel İngilizce metin devam ettirme yeteneğini koruyarak farklı sözlük boyutu, katman sayısı ve niceleme biçimlerinde hız–kalite (WikiText-2 `bits-per-byte` ve üretim hızı) dengesini incelemek.
- **Hedef Donanım:** **Waveshare ESP32-P4-WIFI6** (çift çekirdekli RISC-V uygulama işlemcisi, PIE SIMD vektör komut seti, 32 MB PSRAM, 32 MB Flash, microSD yuvası ve kart üzerindeki yardımcı ESP32-C6 üzerinden yerel Wi-Fi bağlantısı).

---

## 2. Sıkıştırma ve Uygulama Hattı

Modelin eğitimden mikrodenetleyici üzerindeki uçtan uca demoya kadar izlediği adımlar ve ilgili kod dosyaları:

1. **Görev Verisi ve İnce Ayar — SFT *(Yalnız Hat A)*:** Komut şemasının tanımlanması, sentetik eğitim verisinin üretilmesi ve öğrenci/öğretmen modellerin komut → JSON görevine uyarlanması (`train/schema.py`, `train/gen_data.py`, `train/gen_data_v4.py`, `train/sft.py`).
2. **Sözlük (Vocab) Küçültme:** Sohbet şablonu özel token'ları (`<|im_start|>`, `<|im_end|>`) ve JSON karakterleri zorunlu tutularak BPE sözlüğünün ve gömme (embedding) matrisinin daraltılması (`train/vocab_reduce.py`).
3. **Katman Budama (Block Influence — BI):** Kalibrasyon verisi üzerinde her transformer bloğunun giriş-çıkış benzerliğinden BI skorunun hesaplanması ve etkisi en düşük blokların çıkarılması (`train/prune.py`).
4. **Bilgi Damıtma (Distillation):** Öğretmen modelin logitlerinin küçültülmüş sözlüğe göre yeniden normalize edilerek KL ıraksaması + çapraz entropi (CE) kaybıyla budanmış öğrenciye aktarılması (`train/distill.py`, toplu kuyruk: `train/run_queue.py`).
5. **Ternary QAT (1.58-bit Niceleme Farkındalıklı Eğitim):** Gövde ağırlıklarının `{-1, 0, +1}` değerlerine **absmean** ölçekleme ve **STE (Straight-Through Estimator)** ile nicelenmesi, aktivasyonların token başı `int8` ve gömme tablosunun `int8` tutulması (`train/ternary.py`, `train/distill.py --student_transform ternary`; uçtan uca Hat A otomasyonu: `train/pipeline_v4.py`).
6. **İkili Dışa Aktarma (2 bit/trit Export):** Ternary ağırlıkların her bayta 4 trit (2 bit/trit) düşecek biçimde paketlenerek ölçekler, `int8` gömme tablosu ve BPE sözlüğüyle birlikte `llama2.c` tabanlı formata aktarılması (`export/export_llama2c.py`, `export/export_tokenizer.py`, `export/export_bpe_merges.py`).
7. **C Çıkarım Motoru (TMAC / PIE SIMD, Çift Çekirdek):** PC'de doğrulama amaçlı C çıkarımı (`export/c_ref/runt.c`, `export/c_ref/runq.c`, `export/c_ref/run.c`) ve ESP32-P4 üzerinde TMAC tablo aramalı / PIE SIMD vektör çekirdekleri, sabit önek KV önbelleği ve iki RISC-V çekirdeğine satır bölme ile hızlandırılmış çıkarım (`firmware/llm_p4/main/llm.c`, `firmware/llm_p4/main/app_main.c`).
8. **JSON Grameriyle Kısıtlı Çözümleme (Constrained Decoding):** Komut şemasından derlenen bayt düzeyinde deterministik sonlu otomat (DFA) ile her adımda şemayı bozacak token'ların maskelenmesi (`eval/constrained.py`, PC C: `export/c_ref/constrained.c`, ESP: `firmware/llm_p4/main/constrained.c`).
9. **Wi-Fi ile HTTP POST ve 3B Akıllı Ev Demosu:** ESP32-P4 üzerindeki interaktif asistanın ürettiği JSON komutunu yerel ağ üzerinden Python sunucusuna `POST` etmesi ve sunucunun SSE ile Three.js tabanlı 3B ev sahnesini canlı güncellemesi (`firmware/llm_p4/main/app_interactive.c`, `firmware/llm_p4/main/assistant.c`, `demo/server.py`, `demo/web/app.js`).

---

## 3. Kurulum ve Komutlar

### 3.1. Python Ortamı
Sanal ortam proje dizini dışında tutulur (Python 3.11 + PyTorch CUDA):

```powershell
# Kurulum (uv ile)
uv venv ~/venvs/smollm-esp --python 3.11
uv pip install --python ~/venvs/smollm-esp/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python ~/venvs/smollm-esp/Scripts/python.exe transformers datasets accelerate safetensors pandas

# Etkinleştirme (PowerShell / CMD)
C:\Users\user\venvs\smollm-esp\Scripts\activate
```

### 3.2. Eğitim Hattı

```bash
# 1) SFT (Hat A, öğrenci ve öğretmen için)
python train/sft.py --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --train data/commands/v2/train.jsonl --val data/commands/v2/val.jsonl \
  --out checkpoints/sft/smol135 --log logs/smol135.log --epochs 3 --patience 4

# 2) Sözlük küçültme (Hat B base model için --task_weight 0 verilir)
python train/vocab_reduce.py --src checkpoints/sft/smol135 --vocab_size 16384 \
  --task_data data/commands/v2/train.jsonl --out checkpoints/vocab16384/lineA
python train/vocab_reduce.py --src HuggingFaceTB/SmolLM2-135M --vocab_size 8192 \
  --task_weight 0 --out checkpoints/vocab8192/base135

# 3) BI katman budama (calib: commands | wikitext)
python train/prune.py --src checkpoints/vocab16384/lineA --calib commands --k 6 --strategy bi --name lineA
python train/prune.py --src checkpoints/vocab8192/base135 --calib wikitext --k 6 --strategy bi --name v8192_base135

# 4) Distillation
# Hat A (distill.py varsayılanı eski v1 data/commands/train.jsonl olduğu için v2 yolları açıkça verilir)
python train/distill.py --line A --student <ogrenci_ckpt> --teacher <ogretmen_ckpt> \
  --train data/commands/v2/train.jsonl --val data/commands/v2/val.jsonl --out checkpoints/distill/<ad>
python train/run_queue.py train/queues/lineA_v2.json

# Hat B (genel metin akışı + WikiText-2 valid bpb doğrulaması)
python train/distill.py --line B --student <ogrenci_ckpt> --teacher HuggingFaceTB/SmolLM2-360M \
  --stream "hf:cosmopedia-v2=0.5,hf:fineweb-edu-dedup=0.5" --seq_len 1024 --max_tokens 100000000 \
  --out checkpoints/distill/<ad>
python train/run_queue.py train/queues/lineB_base.json

# 5) Ternary QAT (absmean + STE, int8 aktivasyon; opsiyonel grup ölçeği için --ternary_scale group)
python train/distill.py --line A --student <distill_ckpt> --teacher <ogretmen_ckpt> \
  --train data/commands/v2/train.jsonl --val data/commands/v2/val.jsonl \
  --student_transform ternary --out checkpoints/qat/<ad>
python train/run_queue.py train/queues/qat_lineA.json
python train/run_queue.py train/queues/qat_lineB.json        # Hat B 100M token QAT (lineB_base sonrası)
python train/run_queue.py train/queues/qat_lineB_long.json   # Hat B 300M token uzun QAT (8k×24)
```

**Veri v4 Üretimi ve Uçtan Uca Hat A v4 (`pipeline_v4.py`):**
`pipeline_v4.py` **Colab A100** için tasarlanmıştır (kesintiden devam edilebilir) ve çalışması için `data/commands/v4/train.jsonl`, `data/commands/v4/val.jsonl` ile `data/commands/dev_v3.jsonl` dosyalarının hazır olması gerekir (`V4_OUT` çıktı kökünü belirler; Colab Drive bağlıysa varsayılan `/content/drive/MyDrive/smollm_esp/lineA_v4`, yerelde `checkpoints/lineA_v4`). Önce `gen_data_v4.py` ile v4 verisi üretilip sonlandırılır:

```bash
# 1) Birim testi (sahte LLM)
python train/gen_data_v4.py selftest

# 2) Colab T4 + Ollama (qwen3:14b) üzerinde üretim (kesilirse aynı komut kaldığı yerden sürer)
python train/gen_data_v4.py gen --n 14000 --out_dir <drive_veya_cikti_klasoru>

# 3) PC'de filtreleme, sızıntı denetimi, gürültü artırımı ve v2 ile birleştirme
python train/gen_data_v4.py finalize --raw data/commands/v4/raw_v4.jsonl --leak_ref data/commands/test_v3.jsonl

# 4) Uçtan uca Hat A v4 (SFT → vocab 8k/16k → BI budama → distill → QAT → dev_v3/test_v3/draft eval)
V4_OUT=/content/drive/MyDrive/smollm_esp/lineA_v4 python train/pipeline_v4.py
python train/pipeline_v4.py --status
python train/pipeline_v4.py --only <asama> --group_qat
```

### 3.3. Değerlendirme ve Doğrulama

```bash
# WikiText-2 bits-per-byte (bpb) ölçümü (QAT modelleri için --dtype fp32)
# Hat B ana protokolü (ctx=1024, stride=512) ve tam bağlam protokolü (ctx=2048, stride=1024)
# Not: İki protokol ayrı sütunlarda raporlanır, birbirinin yerine kullanılmaz.
python eval/bpb.py --model <hf_id_veya_yol> --dtype fp32 --ctx 1024 --stride 512 --tag <etiket> --out results/lineB_bpb_ctx1024.csv
python eval/bpb.py --model <hf_id_veya_yol> --dtype fp32 --ctx 2048 --stride 1024 --tag <etiket> --out results/qat_bpb.csv  # taban modeller için --out vermeyin (varsayılan results/baseline.csv)

# Hat A görev değerlendirmesi (normal ve JSON gramer kısıtlı)
python eval/eval_commands.py --model <ckpt> --tag <etiket>
python eval/constrained.py --schema train/schema.py --out checkpoints/constrained/grammar_v2.bin --selftest
python eval/eval_constrained.py --model <ckpt> --tag <etiket> --schema train/schema.py

# Kalıcı test seti derleme, veri sızıntısı kontrolü ve toplu model değerlendirmesi
python eval/build_testset.py --src data/commands/test_v3_part1_src.txt data/commands/test_v3_part2_src.txt \
  --out data/commands/test_v3.jsonl --review data/commands/test_v3_review.md --id_prefix u
python eval/check_leakage.py --test data/commands/test_v3.jsonl
python eval/eval_testset_all.py --test data/commands/test_v3.jsonl --suffix v3

# PTQ referans ölçümü (Hat A veya Hat B) ve QAT birim testleri
python eval/qat_ptq.py --line A --src <ckpt>
python eval/qat_ptq.py --line B --src <ckpt>
python train/test_qat.py all
```

### 3.4. Dışa Aktarma (Export) ve PC C Çıkarımı

> **Tokenizer Uyarısı:** Sözlük küçültme her hat ve veri seti için farklı token alt kümesi seçtiğinden tek bir ortak `tokenizer.bin` yoktur; her model kendi vocab/hat klasöründeki `checkpoints/export/<vocab>/tokenizer.bin` dosyasıyla eşleştirilmelidir (`checkpoints/export/` altında `vocab16384_lineA`: Hat A v2 16k, `vocab8192_v4`: Hat A v4 8k, `vocab8192_lineB`: Hat B 8k; base ve hat tokenizer'ları birbirinin yerine kullanılamaz).

```bash
# Tokenizer ve model dışa aktarma (v0: fp32, v2: Q8_0, v3: satır ölçekli ternary, v4: grup ölçekli ternary)
python export/export_tokenizer.py --hf <model_klasoru> --out checkpoints/export/<vocab>/tokenizer.bin
python export/export_llama2c.py --version 3 --hf <qat_veya_ptq_klasoru> --out checkpoints/export/<ad>_t2.bin

# PC C referans motorlarını derleme (w64devkit ile)
export PATH=/c/Users/user/tools/w64devkit/bin:$PATH
make -C export/c_ref

# Çekirdek, çıktı eşleşmesi (HF ↔ C), boyut ve hız kontrolleri
python eval/test_ternary_kernel.py
python eval/compare_ternary_c.py --hf <klasor> --bin checkpoints/export/<ad>_t2.bin --tokenizer_bin checkpoints/export/<vocab>/tokenizer.bin --constrained
python eval/compare_constrained_c.py --schema train/schema.py --grammar_bin checkpoints/constrained/grammar_v2.bin --test data/commands/test_draft.jsonl
python eval/ternary_size.py --verify checkpoints/export/<ad>_t2.bin
python eval/ternary_c_speed.py --pair <q80_bin> <t2_bin> checkpoints/export/<vocab>/tokenizer.bin
```

### 3.5. ESP-IDF Derleme, Yükleme ve Kart Karşılaştırması
ESP-IDF v5.5.3+ gereklidir. PC doğrulama ve bellek bütçesi betikleri depo kökünden (`C:\dl_proje`), `idf.py` ve `.\idf.ps1` komutları ise `firmware/llm_p4` içinden çalıştırılır.

> **Windows Yol Sınırı Notu:** `esp_hosted` bileşen önbelleği varsayılan `%LOCALAPPDATA%\Espressif\ComponentManager\Cache\...` altında Windows'un 260 karakter yol sınırını aşıp `Missing kconfig option` / `FileNotFoundError` hatasına yol açabildiğinden, her yeni PowerShell oturumunda `idf.py` çağrılarından önce `$env:IDF_COMPONENT_CACHE_PATH="C:\idfc"` ayarlanmalıdır (`build_t` ve `build_b` bu ayardan etkilenmez).

```powershell
# 1) PC beklenen çıktıları ve bellek bütçesi (depo kökü C:\dl_proje içinden)
bash firmware/llm_p4/test/make_expected.sh ternary       # Hat A
python firmware/llm_p4/test/esp_mem_budget.py
python firmware/llm_p4/test/check_lineB_pc.py             # Hat B (models/tok_lineB.bin, prompts_lineB.txt, expected_lineB.txt)
python firmware/llm_p4/test/check_interactive_pc.py       # İnteraktif demo (models/bpe_v8k.bin)

# 2) ESP-IDF ortamını yükleme ve firmware klasörüne geçme (PowerShell)
$env:IDF_TOOLS_PATH="C:\Users\user\.espressif"
$env:IDF_COMPONENT_CACHE_PATH="C:\idfc"
. C:\Users\user\esp\esp-idf-v5.5.6\export.ps1
cd C:\dl_proje\firmware\llm_p4

# 3) Hat A ternary doğrulama derlemesi (build_t), flash ve kart karşılaştırması
idf.py -B build_t -D SDKCONFIG=sdkconfig.ternary -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary" build
idf.py -B build_t -p COMx model-flash
idf.py -B build_t -p COMx flash
.\idf.ps1 compare -Port COMx -Expected test\expected_ternary.txt -Timeout 3600

# 4) Hat B serbest metin derlemesi (build_b), flash ve kart karşılaştırması
idf.py -B build_b -D SDKCONFIG=sdkconfig.lineB -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary;sdkconfig.defaults.lineB" build
idf.py -B build_b -p COMx model-flash
idf.py -B build_b -p COMx flash
.\idf.ps1 compare -Port COMx -Expected test\expected_lineB.txt -Timeout 3600
```

**İnteraktif Asistan ve Wi-Fi Yapılandırması (`build_demo`):**
`firmware/llm_p4/sdkconfig.defaults.demo` dosyasında yalnızca yer tutucu bir sunucu adresi bulunur; gerçek hedef sunucu adresi ile Wi-Fi ağ adı (SSID) ve parolası depoda tutulmaz, kullanıcı tarafından `menuconfig` üzerinden git dışı bırakılmış `firmware/llm_p4/sdkconfig.demo` dosyasına yazılır (`firmware/llm_p4` içinde, `$env:IDF_COMPONENT_CACHE_PATH="C:\idfc"` ayarlıyken):

```powershell
idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary;sdkconfig.defaults.demo" menuconfig
idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary;sdkconfig.defaults.demo" build
idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo -p COMx flash monitor
```

### 3.6. 3B Akıllı Ev Demo Sunucusu

```powershell
# Yerel HTTP + SSE sunucusunu ve Three.js arayüzünü başlatma (varsayılan port: 8000)
C:\Users\user\venvs\smollm-esp\Scripts\python.exe demo/server.py

# Kart olmadan PC modeliyle uçtan uca duman testi
C:\Users\user\venvs\smollm-esp\Scripts\python.exe demo/smoke_test.py
```

---

## 4. Sonuçlar

Ana tablo: `results/main_table.md`

Tüm deneysel çıktılar ilgili değerlendirme betikleri tarafından doğrudan `results/` altındaki CSV dosyalarına yazılır:

- `results/main_table_A.csv` ve `results/main_table_B.csv`: Hat A ve Hat B modellerinin sıkıştırma aşamalarına göre parametre sayısı, dosya boyutu, kalite metrikleri, PC/kart üretim hızları ve kart–PC çıktı eşleşmesi özeti (`eval/main_table.py`).
- `results/baseline.csv`, `results/distill_bpb.csv`, `results/pruning_bpb.csv`, `results/qat_bpb.csv`, `results/lineB_bpb_ctx1024.csv`: Modellerin WikiText-2 veri seti üzerindeki `bits-per-byte` (`bpb`), token perplexity ve değerlendirme süresi ölçümleri.
- `results/param_breakdown.csv` ve `results/memory_budget.csv`: Modül bazında parametre dökümü ile farklı niceleme formatlarında teorik ağırlık ve KV önbellek bellek bütçesi.
- `results/task_eval.csv` ve `results/task_eval_breakdown.csv`: Hat A modellerinin JSON geçerliliği, şema uyumu, tam eşleşme (`exact_match`), niyet doğruluğu (`intent_acc`) ve slot F1 skorları.
- `results/vocab.csv`: Sözlük küçültme sonrası korunan token grupları, metin/JSON üzerinde bayt başına token (`tpb`) değişimi ve gömme tablosu boyutu.
- `results/bi_scores.csv` ve `results/pruning.csv`: Katmanların Block Influence (`BI`) skorları ve silinen katman sayısına göre `bpb` ile görev başarısı değişimi.
- `results/distill_queue.csv` ve `results/distill_throughput.csv`: Distillation eğitim kuyruğu özetleri (adım, işlenen token, en iyi doğrulama skoru) ve GPU/RAM eğitim hızı ölçümleri.
- `results/ptq_bits.csv`, `results/qat.csv`, `results/qat_queue.csv`, `results/qat_speed.csv`: Farklı ölçekleme ve aktivasyon ayarlarında PTQ ve Ternary QAT kalite metrikleri, ağırlık sıfır oranı ve eğitim hızı karşılaştırmaları.
- `results/constrained_timing.csv` ve `results/constrained_check.csv`: JSON gramer otomatının durum/tablo boyutu, adım başı maskeleme süresi, şema uyumu ve Python ↔ C maske eşleşmesi.
- `results/export_check.csv`, `results/ternary_c_check.csv`, `results/ternary_constrained_check.csv`, `results/ternary_kernel_test.csv`: HuggingFace modeli ile C çıkarım motoru arasındaki logit farkları, ilk ayrışma noktası ve ternary çekirdek bit-bit doğruluk testleri.
- `results/ternary_size.csv` ve `results/ternary_c_speed.csv`: Paketlenmiş ternary model boyutları ve PC C çıkarım motorunun (`runt.exe`) medyan üretim hızı.
- `results/esp_mem_budget.csv`, `results/esp_ternary_pc_check.csv`, `results/esp_compare.csv`: ESP32-P4 Flash/PSRAM yerleşim hesabı, firmware kodunun PC referansıyla bayt-bayt doğrulaması ve gerçek kart ile PC arasındaki token eşleşmesi ve üretim hızı.
- `results/testset_v3_leakage.csv` ve `results/error_analysis_v3.csv`: Kalıcı test setinin eğitim/doğrulama verisiyle benzerlik (sızıntı) denetimi ve model hata kategorileri dökümü.
- `results/v4_colab/lineA_v4_v4_summary.csv` ve `results/demo_smoke.csv`: Hat A v4 modellerinin normal/kısıtlı değerlendirme özeti ve 3B akıllı ev demosu uçtan uca doğrulama sonuçları.

---

## 5. Klasör Yapısı

```text
C:\dl_proje\
├── train/             # Veri üretimi, şema, SFT, vocab küçültme, BI budama, distillation ve ternary QAT betikleri
├── eval/              # bpb, görev başarısı, kısıtlı çözümleme (DFA), PTQ/QAT, sızıntı ve HF↔C karşılaştırma araçları
├── export/            # llama2.c / ternary dışa aktarma betikleri ve PC C referans motorları (export/c_ref/)
├── firmware/llm_p4/   # ESP-IDF v5.5+ projesi (TMAC/PIE çekirdekleri, çift çekirdek çıkarım, Wi-Fi istemcisi, testler)
├── demo/              # Yerel HTTP + SSE Python sunucusu ve çevrimdışı Three.js 3B akıllı ev arayüzü
├── results/           # Deney sonuç CSV'leri ve ana özet tablosu (results/main_table.md)
├── data/              # Eğitim, doğrulama ve test veri setleri (git dışı)
├── checkpoints/       # Eğitilmiş model kontrol noktaları, gramer ve dışa aktarılmış .bin dosyaları (git dışı)
├── .githooks/         # Büyük dosya ve ağırlık kontrolü yapan pre-commit kancası
└── PLAN.md            # Haftalık proje ilerleme planı
```

---

## 6. Git Kuralları

- **Ağırlık, veri ve yerel sırlar git dışıdır:** `data/` ve `checkpoints/` klasörleri, model ağırlık uzantıları (`.safetensors`, `.bin`, `.pt`, `.pth`, `.gguf` vb.) ve kullanıcının yerel Wi-Fi bilgisini tutan `firmware/llm_p4/sdkconfig.demo` dosyası (`.gitignore` ve `firmware/llm_p4/.gitignore` ile) sürüm kontrolü dışında bırakılmıştır.
- **Pre-commit koruması:** `.githooks/pre-commit` kancası; `data/` ve `checkpoints/` altındaki dosyaların, model ağırlık dosyalarının ve boyut sınırını aşan büyük dosyaların yanlışlıkla commit edilmesini engeller.
- **Yeni bir klonda kancayı etkinleştirme (bir kez çalıştırılır):**

```bash
git config core.hooksPath .githooks
```
