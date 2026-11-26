# ESP32-P4 firmware (firmware/llm_p4)

Kök CLAUDE.md'deki kurallar geçerli (özellikle: her ESP değişikliğinden sonra PC karşılaştırma testi).

## Komutlar
- ESP-IDF v5.5.6: `C:\Users\user\esp\esp-idf-v5.5.6`, araçlar `C:\Users\user\.espressif`. Ortam (PowerShell): `$env:IDF_TOOLS_PATH="C:\Users\user\.espressif"; . C:\Users\user\esp\esp-idf-v5.5.6\export.ps1`
- Proje 2026-11-24'te `C:\dl_proje`'ye taşındı (ASCII yol): `firmware/llm_p4` içinde normal `idf.py set-target esp32p4`, `idf.py build`, `idf.py -p COMx flash monitor` çalışıyor (doğrulandı). Eski OneDrive klasöründe yalnızca `firmware/llm_p4/idf.ps1` sarmalayıcısı çalışır.
- Kart karşılaştırması: `.\idf.ps1 compare -Port COMx` (reset + log + PC beklenen çıktısıyla token farkı) ya da `python test/capture_serial.py` + `python test/compare_tokens.py`
- SD kart modu: `idf.py -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.defaults.sdcard" build`; çip v1.x çıkarsa `sdkconfig.defaults.rev1` ile temiz derleme
- PC beklenen çıktısı: `bash firmware/llm_p4/test/make_expected.sh`
- İnteraktif asistan (demo, konsol + WiFi/HTTP POST): önce `python firmware/llm_p4/test/check_interactive_pc.py` (models/bpe_v8k.bin + PC kontrolü, `results/esp_interactive_pc_check.csv`), sonra `$env:IDF_COMPONENT_CACHE_PATH="C:\idfc"` (esp_hosted zip'i Windows yol sınırını aşıyor) ve `idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary;sdkconfig.defaults.demo" build`; yükleme `idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo -p COMx flash monitor` (model bölümü aynı, `model-flash` bir kez yeter).
- WiFi/sunucu: `idf.py -B build_demo -D SDKCONFIG=sdkconfig.demo menuconfig` → LLM ayarları → İnteraktif mod ayarları (SSID boş = yalnızca konsol; sunucu URL; POST /cmd ucu). SSID/şifre yalnızca git dışı `sdkconfig.demo`'da kalır. Test seti derlemesi (`sdkconfig.ternary`) değişmeden compare akışı için kalır.
- Çekirdek sayısı: menuconfig `CONFIG_LLM_CORES` (1/2, varsayılan 2; ternary matvec/sınıflandırıcı/attention satırları çekirdek 1 işçisine bölünür, çıktı bit-bit aynı); `LLM_BENCH` satırları 1↔2 çekirdek hızını gösterir, PC'de `check_ternary_pc.py` `*_2c` varyantları.
- Ternary v3 (hat A 8k×24) kartta — model flash'taki `model` bölümünde (0x210000, mmap; sığdığı kadar PSRAM'e kopyalanır), tokenizer/gramer/prompt id'leri imaja gömülü, seq_len üst sınırı 128:
  1. PC kontrolü + kart dosyaları: `bash firmware/llm_p4/test/make_expected.sh ternary` (= `test/check_ternary_pc.py`; firmware llm.c'si runt.exe ile bayt bayt → `results/esp_ternary_pc_check.csv`, `models/` + `test/expected_ternary.txt` yazar). Bellek: `python firmware/llm_p4/test/esp_mem_budget.py` → `results/esp_mem_budget.csv`
  2. Derle (`firmware/llm_p4`): `idf.py -B build_t -D SDKCONFIG=sdkconfig.ternary -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.defaults.ternary" build`
  3. Modeli bölüme yaz (model değişince, ~25 MB): `idf.py -B build_t -p COMx model-flash`
  4. Uygulama + bölüm tablosu: `idf.py -B build_t -p COMx flash` (bölüm tablosu değişti: factory 2M + model; ilk seferde şart)
  5. Karşılaştır: `.\idf.ps1 compare -Port COMx -Expected test\expected_ternary.txt -Timeout 3600` (20 prompt × plain/grammar = 40 durum; `results/esp_compare.csv`). Kısa deneme: menuconfig `LLM_PROMPT_LIMIT`.
- v4 modeller (grup ölçeği / int8 katmanlar, `export_llama2c.py --version 4`): llm.c v3 ve v4'ü okur (TMAC grup çekirdeği, int8×int8 matvec; ikisi de 2 çekirdeğe satır bölmeli). PC kontrolü kart dosyalarına dokunmadan: `python firmware/llm_p4/test/check_ternary_pc.py --bin <_v4.bin> --hf <ptq/qat klasörü> --no_board_files`. Bellek: `esp_mem_budget.py --bin <_v4.bin> --label <ad>`; 8k×24'te g128 fp32 ölçek (27.6 MiB) yalnızca seq ≤ 96'da; g128 fp16 ölçek (26.3 MiB) seq 128'de sığıyor (ternary yapılandırma, 880 KiB boş; demo yapılandırmada değil); g128 fp16 + int8 {23} (28.8 MiB) ve int8 {0,23} (30.4 MiB) sığmıyor.
