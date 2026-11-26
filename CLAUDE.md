# Proje: SmolLM2-135M'i sıkıştırıp ESP32-P4'te çalıştırma

Derin öğrenme dersi projesi. Hazır bir dil modelini (SmolLM2-135M-Instruct) vocab küçültme, katman budama, distillation ve quantization ile küçültüp ESP32-P4'te internetsiz çalıştırıyoruz. Görev: doğal dildeki komutları (alarm, zamanlayıcı, ışık…) JSON'a çevirip sunucuya iletmek. Haftalık plan PLAN.md'de; o gün çalıştığımız haftanın bölümünü oku.

## Temel kararlar
- Öğrenci model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Öğretmen model: `HuggingFaceTB/SmolLM2-360M-Instruct` (aynı tokenizer; komut verisiyle o da ince ayarlanacak)
- Hedef format: gövde ternary (1.58-bit, BitNet b1.58 absmean + STE), embedding int8
- Vocab hedefi: 49152 → ~16k
- Donanım: Waveshare ESP32-P4-WIFI6 (32MB PSRAM, 32MB flash, microSD). Çip v3.x olabilir, bu yüzden ESP-IDF v5.5.3 veya üstü gerekli
- Çıkarım motoru: llama2.c tabanlı (run.c / runq.c), ESP-IDF ile derlenecek
- Eğitim donanımı: tek bir 12GB GPU; batch boyutu ve bellek kullanımını buna göre seç

## Komutlar
- Python ortamı (OneDrive senkronu yüzünden proje dışında): `C:/Users/user/venvs/smollm-esp` (Python 3.11, torch cu126). Etkinleştirme: `C:\Users\user\venvs\smollm-esp\Scripts\activate`
  - Yeniden kurulum: `uv venv ~/venvs/smollm-esp --python 3.11` → `uv pip install --python ~/venvs/smollm-esp/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126` → `uv pip install --python ... transformers datasets accelerate safetensors pandas`
- Modeller ve WikiText HF önbelleğinde (`~/.cache/huggingface/hub`).
- bpb ölçümü: `python eval/bpb.py --model <hf id|yol> --dtype fp32 --tag <adım>` → `results/baseline.csv`'ye satır ekler
- SFT: `python train/sft.py --model <hf id> --train data/commands/v2/train.jsonl --val data/commands/v2/val.jsonl --out checkpoints/sft/<ad> --log logs/<ad>.log --epochs 3 --patience 4 ...` (135M ~2.5 dk, 360M ~5 dk)
- Görev değerlendirmesi: `python eval/eval_commands.py --model <ckpt> --tag <tag>` → `results/task_eval.csv`
- Veri v4 (geniş sözlük + üslup, Colab T4 + Ollama qwen3:14b): `python train/gen_data_v4.py selftest` (sahte LLM) → Colab'da `colab_bundle.py` hücresi, sonra `gen --n 14000 --out_dir <drive>` (aynı komut kaldığı yerden sürer) → PC'de `python train/gen_data_v4.py finalize --raw data/commands/v4/raw_v4.jsonl --leak_ref <held-out jsonl>` → `data/commands/v4/{train,val}.jsonl`, `results/data_stats_v4.csv`
- Vocab küçültme: `python train/vocab_reduce.py --src <ckpt> --vocab_size 16384 --task_data data/commands/v2/train.jsonl --out checkpoints/vocab16384/<ad>` (base için `--task_weight 0`)
- Budama: `python train/prune.py --src <ckpt> --calib commands|wikitext --k 6 --strategy bi --name <ad>` → `checkpoints/pruned/<ad>_L<kalan>`
- Distillation kuyruğu: `python train/run_queue.py train/queues/<kuyruk>.json` (kesintiden sonra aynı komut; `--status` durum). Tek koşu: `python train/distill.py --line A|B --student ... --teacher ... --out checkpoints/distill/<ad>`
- Hat A v4 hattı (Colab A100, tek komut, devam edilebilir): `V4_OUT=/content/drive/MyDrive/smollm_esp/lineA_v4 python train/pipeline_v4.py` (SFT 135/360 → vocab 8k/16k → BI budama → distill → ternary QAT → dev_v3/test_v3/test_draft eval; `--status`, `--only <aşama>`, `--group_qat`). Seçim (early stopping/en iyi) dev_v3 EM ile (`sft.py --select_val`, distill `--val dev_v3`); test_v3 yalnızca son eval. Sonuç `<V4_OUT>/results/v4_summary.csv`
- Ternary QAT: `python train/distill.py ... --student_transform ternary` (varsayılan satır başı absmean ölçek + token başı int8 aktivasyon, lr 5e-4); kuyruklar `train/queues/qat_lineA.json`, `qat_lineB.json` (B, distillation bitmeden başlamaz). PTQ referansı: `python eval/qat_ptq.py --line A|B --src <ckpt>` → `results/qat.csv`; testler `python train/test_qat.py all`; export `python train/ternary.py export ...`. QAT modellerini elle değerlendirirken `--dtype fp32`.
  - QAT seçenekleri (varsayılan kapalı): `--ternary_scale group --ternary_group 128` (satır×128'lik giriş grubu başı absmean ölçek), `--keep_int8_layers "0,23"` (bu bloklar satır başı int8 ağırlık + int8 aktivasyon), `--int8_lm_head` (yalnızca bağlı olmayan lm_head; SmolLM2'de bağlı → hata), `--ternary_scale_fp16` (grup ölçekleri forward'da fp16'ya yuvarlanır; export fp16 saklar). PTQ'da aynıları: `ternary.py ptq --scale group --group 128 [--scale_fp16] --keep_int8_layers 0,23`; `qat_ptq.py --configs group128h:int8:i8=23` (h = fp16). `--resume` farklı kuantizasyon argümanlarıyla açık hata verir. Bu modeller yalnızca `--version 4` ile dışa aktarılır.
- Test seti: `data/commands/test_draft_src.txt` düzenle → `python eval/build_testset.py` → `python eval/check_testset.py data/commands/test_draft.jsonl`
- Test seti v3 (kalıcı held-out): kaynaklar `data/commands/test_v3_part{1,2}_src.txt` → `python eval/build_testset.py --src data/commands/test_v3_part1_src.txt data/commands/test_v3_part2_src.txt --out data/commands/test_v3.jsonl --review data/commands/test_v3_review.md --id_prefix u` → sızıntı: `python eval/check_leakage.py --test data/commands/test_v3.jsonl` (→ `results/testset_v3_leakage.csv`)
  - Tüm modellerde değerlendirme: `python eval/eval_testset_all.py --test data/commands/test_v3.jsonl --suffix v3 [--models A2_v8k,QA_] [--dry_run]` (etiketler `<ad>_normal__v3`, `<ad>_constrained__v3`; sonda özet tablo)
- PC C derleyicisi: w64devkit, `C:/Users/user/tools/w64devkit/bin` (PATH'te değil; `export PATH=/c/Users/user/tools/w64devkit/bin:$PATH` sonra `make -C export/c_ref`)
- Dışa aktarma (llama2.c formatı, çıktılar `checkpoints/export/`):
  - `python export/export_tokenizer.py --out checkpoints/export/tokenizer.bin`
  - `python export/export_llama2c.py --version 0 --out checkpoints/export/<ad>_v0.bin` (fp32) / `--version 2 --out ..._q80.bin` (Q8_0)
  - HF ↔ C karşılaştırma: `python eval/compare_hf_c.py` → `results/export_check.csv`. fp32'de token'lar birebir aynı olmalı; int8'de birebir eşleşme beklenmez (quantization), ilk farklılaşma ve logit farkına bakılır.
- Ternary export (v3, 2 bit/trit + satır başı ölçek, embedding int8): `python export/export_llama2c.py --version 3 --hf <qat best/|ptq klasörü> --out checkpoints/export/<ad>_t2.bin` → C: `runt.exe`. Tokenizer modelin kendi klasöründen: `python export/export_tokenizer.py --hf <model> --out checkpoints/export/<vocab>/tokenizer.bin` (hat A 16k için `vocab16384_lineA`; base 16k ile farklı!). Kontroller: `python eval/test_ternary_kernel.py` (bit-bit aynı olmalı), `python eval/compare_ternary_c.py --hf <klasör> --bin <_t2.bin> --tokenizer_bin <...> [--constrained]` (int8 aktivasyonda birebir beklenmez; fp32↔fp64 tabanı ve top-2 farkıyla yorumla), boyut `python eval/ternary_size.py --verify <bin>`, hız `python eval/ternary_c_speed.py --pair <q80> <t2> <tok>`. PTQ test modeli: `python train/ternary.py ptq --src <best> --out checkpoints/ptq/<ad>`.
- Ternary export v4 (grup ölçeği / int8 katmanlar; başlıkta katman başı biçim + grup boyu, v3 dosyaları aynen okunur): `python export/export_llama2c.py --version 4 --hf <klasör> --out checkpoints/export/<ad>_v4.bin` → aynı `runt.exe` ve firmware. Grup çekirdeğinin toplama sırası sabit (g=0..ng-1: sum += acc_g·w_s[g]; y = sum·x_s), `eval/test_ternary_kernel.py` bunu da bit-bit sınar. fp32 grup ölçekleri G=128'de ~+2.3 MiB (8k×24); `--scale_dtype auto|fp32|fp16` (auto: qat_config scale_fp16) ile fp16 ölçek ~+0.9 MiB (başlık baytı 41; C/ESP fp16→fp32'yi tam, aynı kodla çevirir).
- Kısıtlı çözümleme (JSON grameri): `python eval/constrained.py --schema train/schema.py --out checkpoints/constrained/grammar_v2.bin --selftest` (şemadan bayt-DFA üretir) → `python eval/eval_constrained.py --model <ckpt> --tag <tag> --schema train/schema.py [--no_constrain]` → C: `run.exe/runq.exe -g grammar.bin`; Python↔C eşleşme: `python eval/compare_constrained_c.py --schema ... --grammar_bin ... --test data/commands/test_draft.jsonl`
- ESP-IDF derleme/flash/kart karşılaştırma komutları: `firmware/llm_p4/CLAUDE.md` (firmware dosyalarıyla çalışınca otomatik yüklenir).

## Kurallar
- Her ölçümü bir script `results/` altındaki bir CSV'ye yazar. Sonuç rakamlarını asla elle yazma ya da tahmin etme; her sonucu çalıştırdığın komut ve çıktısıyla göster.
- Perplexity'yi bits-per-byte olarak raporla; vocab değişince token sayısı da değişiyor.
- Vocab küçültürken sohbet şablonu token'larını (`<|im_start|>`, `<|im_end|>`) ve JSON karakterlerini her zaman koru.
- 10 dakikadan uzun sürecek eğitimleri kendin başlatma. Önce birkaç adımlık bir deneme çalıştır, sonra tam eğitim komutunu bana ver; ben ayrı bir terminalde başlatırım. Eğitimi log dosyasını okuyarak takip et.
- ESP tarafında her değişiklikten sonra PC ile karşılaştırma testini çalıştır: aynı prompt, greedy decoding, aynı token'lar çıkmalı.
- Önemli bir parçayı (STE, vocab yeniden eşleme, ternary paketleme gibi) yazdıktan sonra bana kısaca açıkla. Bu bir ders projesi; kodu sunumda açıklayabilmem gerekiyor.
- Model ağırlıklarını ve veri setlerini git'e ekleme.
- Her çalışan adımdan sonra açıklayıcı bir mesajla commit at.

## Subagent iş akışı
`.claude/agents/` altındaki ajanlar (kod-yazici, kod-denetleyici, egitim-takipci, veri-denetleyici; açıklamaları kendi dosyalarında).

Akış: görev → `kod-yazici` → `kod-denetleyici` → bulgular varsa düzelt (gerekirse tekrar denetle) → kullanıcıya kısa açıklama → commit. Yeni/değişen veri seti → `veri-denetleyici` → temizlik → eğitim. Küçük, mekanik değişikliklerde (yorum, CLAUDE.md, tek satırlık düzeltme) ajan kullanmaya gerek yok.

## Git hook
`.githooks/pre-commit` dosyası `data/`, `checkpoints/` altındaki dosyaları, ağırlık uzantılarını (.safetensors, .bin, .pt…) ve 5 MiB üstü dosyaları commit'ten engeller. Yeni bir klonda bir kez etkinleştir: `git config core.hooksPath .githooks`
