# SmolLM2-135M Dil Modelinin Sıkıştırılarak ESP32-P4 Mikrodenetleyicisinde Çevrimdışı Çalıştırılması

> **Not:** Bu belge bir proje raporu taslağıdır. Rapordaki tüm sayısal değerler yalnızca `results/` altındaki doğrulanmış CSV dosyalarından alınmıştır; CSV kaydı bulunmayan donanım/yapılandırma ayrıntıları `{{TODO: ...}}`, doğrulanması gereken literatür atıfları ise `{{KAYNAK?}}` yer tutucularıyla işaretlenmiştir.

---

## 1. Giriş ve Motivasyon

Büyük dil modellerinin (LLM) doğal dil anlama ve yapılandırılmış çıktı üretme yetenekleri, akıllı ev otomasyonu ve sesli/metinsel arayüzler gibi gömülü sistem uygulamaları için yüksek potansiyel sunmaktadır. Ancak günümüzde bu modellerin büyük çoğunluğu bulut sunucuları üzerinden çalışmakta; bu durum sürekli internet bağlantısı gereksinimi, ağ gecikmesi, gizlilik riski ve sunucu maliyeti gibi sorunları beraberinde getirmektedir.

Bu çalışmanın temel motivasyonu, modern bir küçük dil modelini (SmolLM2-135M-Instruct ve temel sürümü SmolLM2-135M) sıkıştırarak **ESP32-P4** mikrodenetleyicisi üzerinde tamamen **internetsiz (çevrimdışı)** biçimde çalıştırmaktır. Hedef donanım olan Waveshare ESP32-P4-WIFI6 kartı, çift çekirdekli RISC-V işlemciye, PIE (Processor Instruction Extensions) SIMD komut setine, **32 MiB** (`33554432` bayt) harici PSRAM belleğe ve **32 MiB** (`33554432` bayt) flash belleğe sahiptir `[results/esp_mem_budget.csv, satır 9]`. Orijinal SmolLM2-135M modeli `49152` sözcük dağarcığı (vocab) ve `30` dönüştürücü (transformer) katmanıyla `134515008` parametreye sahip olup, FP16 biçiminde bile teorik olarak `256.634` MiB ağırlık belleği gerektirmektedir `[results/baseline.csv, tag baseline, satır 2 ve 5; results/memory_budget.csv, satır 2]`. Bu boyut, `32` MiB'lık PSRAM sınırını büyük ölçüde aşmakta (`256.634` MiB vs `32` MiB) ve KV önbelleği ile çalışma zamanı tamponları hesaba katılmadan dahi karta sığması imkânsızdır.

Bu darboğazı aşmak için projede çok aşamalı bir model sıkıştırma hattı tasarlanmıştır:
1. Görev odaklı denetimli ince ayar (**SFT**),
2. Kapanış (closure) kuralını koruyan **sözlük (vocab) küçültme** (`49152 → 16384 / 8192`),
3. **Block Influence (BI)** tabanlı katman budama (`30 → 24 / 20` katman),
4. Küçültülmüş vocab üzerinde yeniden normalize edilmiş **bilgi damıtma (knowledge distillation)**,
5. Satır başı `absmean` ve Straight-Through Estimator (STE) ile **ternary (1.58-bit) kuantizasyon farkındalıklı eğitim (QAT)**,
6. **2 bit/trit** paketleme + `int8` gömme (embedding) biçiminde dışa aktarma,
7. ESP32-P4 üzerinde TMAC/PIE çekirdekleri, çift çekirdek paralelleştirme, sabit önek KV önbelleği ve **bayt düzeyinde deterministik sonlu otomat (DFA) ile kısıtlı JSON çözümleme**.

Ayrıca sıkıştırma yönteminin genel dil modelleme üzerindeki etkisini ayrı bir eksende ölçebilmek için iki paralel hat izlenmiştir: **Hat A** (doğal dil komutundan akıllı ev JSON'una çeviri) ve **Hat B** (görev ince ayarı olmayan temel *base* İngilizce metin tamamlama). Hat A sonunda model, ESP32-P4 üzerinde yerel Wi-Fi ağı üzerinden çalışan bir Python sunucusu ve Three.js tabanlı 3B akıllı ev görselleştirme arayüzüyle uçtan uca bütünleştirilmiştir.

---

## 2. İlgili Çalışmalar

- **BitNet b1.58 (Ternary Ağırlıklı LLM'ler):** Ağırlıkları $\{-1, 0, +1\}$ kümesine kısıtlayarak parametre başına bilgi kuramsal olarak $\log_2(3) \approx 1.58$ bit kullanan ve ölçekleme için `absmean` yaklaşımını, geri yayılımda ise Straight-Through Estimator (STE) yöntemini benimseyen ağırlık kuantizasyonu yaklaşımıdır (Ma vd., 2024 `{{KAYNAK?}}`). Bu yaklaşım, matris-vektör çarpımındaki kayan noktalı çarpma işlemlerini tamsayı toplama/çıkarma işlemlerine indirgeyerek bellek bant genişliği kısıtlı donanımlarda önemli avantaj sağlar.
- **llama2.c:** Llama mimarili dil modellerini bağımlılıksız, tek/az dosyalı saf C koduyla CPU üzerinde çalıştırmayı hedefleyen minimalist çıkarım motoru ve ikili model formatıdır (Karpathy, 2023 `{{KAYNAK?}}`). Çalışmamızda PC referans motoru ve ESP32-P4 C çıkarım portu doğrudan `llama2.c` (`run.c`/`runq.c`) üzerine inşa edilmiştir.
- **Bilgi Damıtma (Knowledge Distillation):** Büyük bir öğretmen modelin yumuşatılmış çıkış olasılık dağılımından ("karanlık bilgi") küçük bir öğrenci modele bilgi aktarımını sıcaklık $T$ ile ölçeklenmiş Kullback-Leibler (KL) ıraksaması ve etiket çapraz entropisi (CE) birleşimiyle gerçekleştiren klasik çerçevedir (Hinton vd., 2015 `{{KAYNAK?}}`).
- **Block Influence ile Katman Budama (ShortGPT):** Dönüştürücü katmanlarının artık (residual) akıştaki gizli durumu ne kadar değiştirdiğini kosinüs benzerliği üzerinden ölçen Block Influence (BI) metriğiyle en düşük etkiye sahip katmanların budanmasını öneren yöntemdir (Men vd., 2024 `{{KAYNAK?}}`).
- **Sözlük (Vocab) Küçültme:** Küçük/orta ölçekli dil modellerinde parametrelerin önemli bir bölümünü oluşturan gömme (embedding) ve çıkış katmanı matrislerini, yalnızca hedef alan ve sık kullanılan alt sözcükleri (subword) koruyarak küçültme yaklaşımıdır `{{KAYNAK?}}`. Byte-level BPE sözlüklerinde birleştirme (merge) ağacının bütünlüğünü korumak için ebeveyn kapanışı gereklidir.
- **Kısıtlı Çözümleme (Constrained Decoding) ve Gramer Maskeleme:** Çıkarım sırasında her adımda bir biçimsel gramer veya sonlu durum makinesi üzerinden yalnızca geçerli sonraki token'lara izin verip diğerlerinin logit'lerini $-\infty$'a maskeleyerek sözdizimsel/şemasal geçerliliği garanti altına alan yöntemlerdir (Willard & Louf, 2023; Geng vd., 2023 `{{KAYNAK?}}`).
- **SmolLM2 Ailesi:** Kenar ve cihaz üstü uygulamalar için eğitilmiş 135M ve 360M parametreli açık ağırlıklı dil modeli ailesidir (Allal vd., 2025 `{{KAYNAK?}}`).

---

## 3. Yöntem

### 3.1 İki Hatlı Tasarım (Hat A ve Hat B)
Projede sıkıştırma tekniklerinin hem dar alanlı yapılandırılmış bir görevde hem de genel metin üretiminde nasıl davrandığını incelemek için iki ayrı hat yürütülmüştür:
- **Hat A (Komut → JSON):** Başlangıç modeli `HuggingFaceTB/SmolLM2-135M-Instruct` (`134515008` parametre) `[results/baseline.csv, tag baseline, satır 2]`, öğretmen modeli `HuggingFaceTB/SmolLM2-360M-Instruct` (`361821120` parametre) `[results/baseline.csv, tag baseline, satır 3]`. Model, doğal dilde gelen akıllı ev komutlarını kanonik bir JSON şemasına dönüştürür.
- **Hat B (Base Metin Tamamlama):** Başlangıç modeli `HuggingFaceTB/SmolLM2-135M` (`134515008` parametre) `[results/baseline.csv, tag baseline, satır 5]`, öğretmen modeli `HuggingFaceTB/SmolLM2-360M` (`{{TODO: SmolLM2-360M base parametre sayısı için CSV satırı; yalnızca Instruct 361821120 baseline.csv'de kayıtlı}}`). Görev ince ayarı (SFT) yapılmaz; model genel İngilizce metin tamamlama üzerine sıkıştırılarak WikiText-2 test *bits-per-byte* (`bpb`) ve ESP32-P4 hız–kalite eğrisi çıkarılır.

### 3.2 Veri Kümeleri, Şema ve Sızıntı Kontrolü
Hat A'da `9` niyet (intent) tanımlanmıştır (`set_alarm`, `set_timer`, `cancel`, `light`, `thermostat`, `media`, `reminder`, `weather`, `unknown`) `[results/data_stats.csv, intent_count, satır 15-31]`. Her niyet için sabit slot sırası, zorunlu slotlar için `missing` listesi ve değer aralıkları makine-okunur biçimde tanımlanmıştır. İlk iterasyonlarda (`v1` ve `v2`) süre ve saat temsilleri iyileştirilmiştir:
- **Veri v1:** Yerel büyük model (`qwen3:14b`) ile `8400` taslak üretilmiş, kural ve hakem filtrelerinden sonra `6155` örnek korunmuş (`5847` train, `308` val) `[results/data_stats.csv, total, satır 2-6]`.
- **Veri v2:** Süre ifadeleri bileşenlere (`hours`, `minutes`, `seconds`, `in_hours`, `in_minutes`) ayrılmış, kural tabanlı etiket temizliği ve hedefli ek üretimle toplam `7766` örneğe (`7378` train, `388` val) ulaşılmıştır `[results/data_stats_v2.csv, total, satır 8-10]`. Ancak v2 sözlüğü dar kalmıştır (örneğin `21` oda, `30` konum, `47` hatırlatma metni, `12` renk) `[results/v4_colab/data_stats_v4.csv, unique_values_v2, satır 109-113]`.
- **Veri v4:** Dar sözlük nedeniyle görülmemiş slot değerlerinde yaşanan düşüşü gidermek amacıyla Colab T4 üzerinde Ollama `qwen3:14b` ile geniş slot sözlükleri (`151` oda, `219` konum, `208` hatırlatma metni, `67` renk, `237` etiket, `280` medya sorgusu) ve `16` üslup ekseni (`style_kept`, satır 74-89) kullanılarak `14000` yeni örnek (`specs_in_raw`) üretilmiş; doğrulayıcı ve gürültü artırımı (`2623` artırılmış örnek, `new_train_aug`) sonrası temizlenmiş v2 ile birleştirilerek **`21404` eğitim (`v4_train`) ve `988` doğrulama (`v4_val`)** örneği elde edilmiştir `[results/v4_colab/data_stats_v4.csv, total, style_kept, unique_values_new, satır 3, 8, 10-11, 74-89, 117-122]`.

**Test Kümeleri ve Seçim Disiplini:**
- `test_draft` (`n = 206`) `[results/task_eval.csv, satır 4 ve 7]`: Geliştirme sürecindeki hızlı kontrol setidir.
- `dev_v3` (`n = 200`) `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 2]`: v4 hattında SFT, distillation ve QAT aşamalarında *early stopping* ve en iyi checkpoint seçimi için kullanılan geliştirme kümesidir.
- `test_v3` (`n = 223`) `[results/task_eval.csv, satır 68; results/v4_colab/lineA_v4_task_eval_v4.csv, satır 17]`: Kalıcı *held-out* değerlendirme kümesidir; hiçbir eğitim, vocab seçimi, budama kalibrasyonu veya model seçimi adımında kullanılmamıştır. Sızıntı denetiminde `test_v3` ile eğitim/doğrulama/eski test kümeleri arasında tam eşleşme sayısı **`0`** olarak doğrulanmıştır (`exact_dups=0;g5>0.8=0;tok>0.8=0`) `[results/testset_v3_leakage.csv, SUMMARY, satır 225]`.

### 3.3 Denetimli İnce Ayar (SFT)
Hat A'da hem öğrenci (`SmolLM2-135M-Instruct`) hem de öğretmen (`SmolLM2-360M-Instruct`) ChatML sohbet şablonu (`<|im_start|>system\nConvert the command to JSON.<|im_end|>\n<|im_start|>user\n{cümle}<|im_end|>\n<|im_start|>assistant\n`) ile ince ayarlanmıştır. Kayıp maskelemede kullanıcı cümlesi ve sistem öneki `-100` ile maskelenerek çapraz entropi yalnızca JSON cevabı ve durdurma token'ı `<|im_end|>` üzerinde hesaplanır. Eğitimde FP32 ana ağırlıklar üzerinde `bf16` autocast, AdamW, kosinüs öğrenme oranı çizelgesi ve `--patience` tabanlı *early stopping* uygulanmıştır.

### 3.4 Sözlük (Vocab) Küçültme (`49152 → 8k / 16k`)
SmolLM2 modellerinde gömme matrisi (`lm_head` ile ağırlık paylaşımlı / *tied*) toplam parametre sayısının önemli bir kısmını oluşturur (`49152` vocab ve `30` katmanda FP16 model boyutu `256.634` MiB iken gömme tek başına `56623104` bayttır) `[results/memory_budget.csv, satır 2]`. Byte-level BPE sözlüğünü `49152`'den `16384` veya `8192` tokene indirirken:
1. **Ebeveyn Kapanışı (Closure):** Birleştirme (merge) ağacındaki herhangi bir alt sözcük korunuyorsa, onu oluşturan iki ebeveyn token da özyinelemeli olarak korunur. Böylece sözlükte erişilemeyen "ölü" satır oluşmaz ve kalan token'ların tokenize çıktısı orijinalle birebir uyumlu kalır.
2. **Zorunlu Token'lar:** `17` özel token (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>` vb.), orijinal sözlükteki `235` temel bayt token'ı, sohbet şablonu token'ları ve `train/schema.py` + eğitim JSON'larından çıkarılan tüm şema/JSON sözdizimi token'ları (`102` şema + `343` görev JSON token'ı, kapanışla toplam `1129` zorunlu token, v2 SFT 8k/16k koşularında) öncelikli olarak korunur `[results/vocab.csv, satır 7-8]`.
3. **Frekans Seçimi:** Kalan bütçe Hat A'da görev + genel metin karışımı (`task_weight = 0.5`), Hat B'de ise yalnızca genel metin frekanslarıyla (`task_weight = 0.0`, WikiText-2 train + Cosmopedia-v2 + FineWeb-Edu) doldurulur `[results/vocab.csv, satır 6-11]`.
4. **Yeniden İndeksleme:** Korunan token'lar orijinal ID sırasıyla `0..N-1` aralığına eşlenir (`new2old` ve `old2new` haritaları); yeni gömme matrisi eski satırların alt kümesi olarak oluşturulur ve böylece budama anında görev/metin logit farkı `0.0` (bit-bit eşdeğer) korunur `[results/vocab.csv, logit_max_abs_diff=0.0, logit_bit_exact=True, satır 2-11]`.

`49152 → 16384` küçültmesiyle 30 katmanlı modelin toplam parametresi `115640640`'a (int8 gömme boyutu `9.031` MiB), `8192`'de ise `110922048`'e (int8 gömme boyutu `4.516` MiB) düşmektedir `[results/vocab.csv, satır 2, 4, 7-9, 11]`.

### 3.5 Block Influence (BI) ile Katman Budama
Katman sayısını `30`'dan `24` (`k=6`), `20` (`k=10`) veya `15` (`k=15`) katmana indirmek için ShortGPT'deki **Block Influence** metriği kullanılmıştır:
$$\mathrm{BI}_i = 1 - \mathbb{E}_{\text{token}}\left[\cos\left(h_{\text{in}, i}, h_{\text{out}, i}\right)\right]$$
Her dönüştürücü bloğunun giriş ($h_{\text{in},i}$) ve çıkış ($h_{\text{out},i}$) gizli durumları arasındaki kosinüs benzerliği ortalaması 1'e yakınsa, katman temsili neredeyse değiştirmiyor demektir ve budama maliyeti düşüktür. Kalibrasyon, Hat A için sohbet şablonlu komut eğitim verisi (`13116` token) `[results/bi_scores.csv, satır 2-31]`, Hat B için WikiText-2 eğitim kesiti (`32768` token) `[results/bi_scores.csv, satır 32-61]` üzerinde gerçekleştirilmiştir. Ölçümler orta katmanların en düşük BI skorlarına sahip olduğunu göstermiştir: `k=6` budamada Hat A'da `5, 12, 13, 14, 15, 17` katmanları `[results/bi_scores.csv, satır 7, 14-17, 19; results/pruning.csv, satır 3]`, Hat B'de ise `12, 13, 14, 15, 16, 17` katmanları `[results/bi_scores.csv, satır 44-49; results/pruning.csv, satır 9]` seçilmiştir. Karşılaştırma amaçlı son katmanları silme (`last`) stratejisi de denenmiştir (`pruning.csv`, satır 6-7).

### 3.6 Bilgi Damıtma (Knowledge Distillation)
Vocab küçültme ve katman budama sonrası oluşan kapasite/uyum kaybını gidermek için 360M öğretmen modelden sıkıştırılmış 135M öğrenciye bilgi damıtma uygulanmıştır:
- **Kayıp Fonksiyonu:**
  $$\mathcal{L} = \alpha \cdot T^2 \cdot \mathrm{KL}\left(p_{\text{öğretmen}}^T \,\|\, p_{\text{öğrenci}}^T\right) + (1 - \alpha) \cdot \mathrm{CE}(\text{öğrenci}, \text{etiket})$$
  Varsayılan olarak $\alpha = 0.5$ ve sıcaklık $T = 2.0$ seçilmiştir (`B_v16k_L24_CEonly` ablasyonunda $\alpha = 0.0$ kullanılarak yalnızca CE ile karşılaştırılmıştır).
- **Öğretmen Vocab'ının Yeniden Normalizasyonu:** Öğretmenin `49152` boyutlu çıkış katmanından yalnızca öğrencide korunan `N` token'a karşılık gelen satırlar `W_T[new2old]` seçilir ve `softmax(z_T / T)` bu `N` token üzerinde hesaplanır. Böylece düşen token'ların olasılık kütlesi elenir ve öğretmenin dağılımı öğrencinin sözlüğü üzerinde geçerli bir olasılık dağılımı olarak yeniden normalize edilir.
- **Token Hizalama:** Küçük vocab aynı metni daha fazla alt parçaya bölebileceğinden, metin önce öğrenci tokenizer'ı ile tokenize edilir (`ids_S`) ve `ids_T = new2old[ids_S]` dönüşümüyle öğretmene verilir; böylece iki model her zaman adımında birebir aynı bağlamı ve sonraki token hedefini görür.
- **Bellek Verimliliği:** 12 GB GPU bütçesine sığmak amacıyla öğretmen `bf16` modunda gradyansız çalıştırılır, öğrenci logit'leri yalnızca kayıp konumlarında parça parça (`chunk`) ve `torch.utils.checkpoint` ile hesaplanır.

### 3.7 Ternary QAT (BitNet b1.58 Yaklaşımı)
Distill edilmiş FP modeller, ağırlıkları $\{-1, 0, +1\}$ kümesine indirmek için ternary QAT aşamasına alınır. Embedding (ve ona bağlı `lm_head`) ternary yapılmaz; dışa aktarmada satır başı `int8` olarak saklanır. Gövdedeki 7 lineer katman (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) için:
- **Satır Başı `absmean` Ağırlık Kuantizasyonu:** Her çıkış kanalı (satır $i$) için $w_s[i] = \max(\operatorname{mean}(|W_i|), 10^{-5})$, $T_i = \operatorname{clamp}(\operatorname{round}(W_i / w_s[i]), -1, 1) \in \{-1, 0, +1\}$ ve $W_{q,i} = T_i \cdot w_s[i]$ hesaplanır.
- **Token Başı `int8` Aktivasyon Kuantizasyonu:** Her lineer katman girdisi için token başına $x_s = \max_j |x_j| / 127$, $X_q = \operatorname{clamp}(\operatorname{round}(x / x_s), -128, 127)$ uygulanır. Böylece çıkarımda iç döngü tamamen tamsayı toplama/çıkarma işlemine dönüşür.
- **Straight-Through Estimator (STE) ve Gölge Ağırlıklar:** Optimizer güncellemeleri FP32 gölge ağırlıklarda birikir; ileri geçişte kuantize değerler (`W_q.detach() + (W - W.detach())`) kullanılırken geri geçişte türev birim fonksiyon gibi geçirilir.
- **Kademeli QAT (Ramp) ve İleri Seçenekler:** İleri geçişi $W + \lambda (W_q - W)$ şeklinde adım adım sertleştiren `--qat_ramp_steps` mekanizması desteklenmiştir (Hat A'da `0` yani doğrudan sert geçiş kullanılmış; Hat B'de `results/qat_queue.csv` satır 8-13'te `100007936` token olarak kayıtlı ilk `QB_*` kuyruğunun — ana tabloda "eski, 300M token" etiketiyle anılan `QB_v8k_L24` dahil — yanında 1B token'lık kademeli `QB_v8k_L24_1B_ramp` koşusu gerçekleştirilmiştir). Ayrıca **v4** formatı için grup ölçekli ternary (`--ternary_scale group --ternary_group 128`, isteğe bağlı `fp16` ölçek yuvarlama `--ternary_scale_fp16`) ve seçili katmanları `int8` bırakan karışık hassasiyet (`--keep_int8_layers`) desteklenmiştir.

### 3.8 Dışa Aktarma Formatı (`llama2.c` v0 / v2 / v3 / v4)
Eğitilen HuggingFace checkpoint'leri C ve ESP32-P4 çıkarım motoruna taşınmak üzere ikili `.bin` dosyalarına dönüştürülür:
- **v0 / v2:** Standart FP32 (`v0`) ve grup bazlı `Q8_0` (`v2`, `group_size=64`) formatları. SmolLM2'nin `rope_theta = 100000` ve `rms_norm_eps` parametrelerini aktarabilmek için `v2` başlığının dolgu alanına özel `"smx1"` uzantısı eklenmiştir.
- **v3 (Ternary):** Gövde lineer ağırlıkları **2 bit/trit** (bayt başına 4 trit) biçiminde paketlenir ve her çıkış satırı için FP32 `absmean` ölçeği saklanır. Gömme matrisi satır başı `int8` + FP32 ölçek, RMSNorm ağırlıkları ise FP32 olarak yazılır.
- **v4 (Grup Ölçeği / Karışık Hassasiyet):** Başlıkta katman başına biçim ve grup boyutu (`G=128`) ile `fp16`/`fp32` ölçek tipini taşır; `v3` dosyalarıyla geriye dönük tam uyumludur.
- **RoPE Permütasyonu:** HuggingFace Llama modellerindeki *rotate-half* $(j, j + d/2)$ düzeni, `llama2.c`'nin ardışık çiftler $(2j, 2j+1)$ düzenine uyumlu olacak şekilde $W_q$ (`n_heads`) ve $W_k$ (`n_kv_heads`, GQA uyumlu) satırlarında ters permüte edilir.

### 3.9 C Çıkarım Motoru ve ESP32-P4 Çekirdekleri
`llama2.c` tabanlı C motoru PC referansı (`export/c_ref/runt.c`) ve ESP32-P4 firmware (`firmware/llm_p4/main/llm.c`) için ortak matematik ve çekirdek sırasıyla tasarlanmıştır:
- **Üç Eşdeğer Ternary Çekirdek:** Tümü tamsayı birikimini bit-bit aynı sırada yaptığı için matematiksel çıktıları özdeştir:
  1. **LUT4:** Paketlenmiş bayttan 4 trit açıp 4 çarp-topla yapan skaler/referans çekirdek.
  2. **TMAC:** 4 trit'lik paketleri doğrudan aktivasyon dörtlülerinin önceden hesaplanmış toplamlarıyla eşleyen tablo tabanlı çekirdek (dahili RAM'de `196608` bayt TMAC tablosu `[results/esp_mem_budget.csv, satır 9]`).
  3. **PIE (SIMD):** ESP32-P4'ün 128-bit vektör eklentisini (`esp.vld.128.ip`, `esp.vmulas.s8.xacc`) kullanan hızlandırılmış çekirdek. Açılışta kendi kendini sınar; başarısız olması halinde otomatik olarak LUT4'e düşer.
- **İki Çekirdek Paralelleştirme:** Ternary matris-vektör çarpımları, sınıflandırıcı (classifier) ve dikkat (attention) satırları CPU0 ve kalıcı işçi görevi çalışan CPU1 arasında satır bazında bölünür; çıktı tek çekirdekle bit-bit aynıdır.
- **Sabit Önek KV Önbelleği (`CONFIG_LLM_PREFIX_CACHE`):** Hat A'da her komut aynı sistem ve kullanıcı başlangıç şablonuyla (`14` token) `[results/esp_expected_pc_check.csv, satır 82]` başladığından, bu önek açılışta bir kez işlenip KV önbelleği saklanır; sonraki her istekte yalnızca değişen kullanıcı komutu hesaplanır.
- **Flash ve PSRAM Yerleşimi:** ESP32-P4'ün `esp_partition_mmap` mekanizması 16 MiB (24-bit MMU penceresi: `14614528` bayt) sınırına sahip olduğu ve 8k×24 v3 modeli `26595840` bayt (`25.364` MiB) tuttuğu için `[results/esp_mem_budget.csv, satır 9]`, model açılışta `esp_partition_read` ile flash'taki `model` bölümünden parça parça okunarak tamamen 32 MiB PSRAM'e kopyalanır; KV önbelleği (`seq_len = 128` için `4718592` bayt = `4.500` MiB) PSRAM'de, aktivasyonlar ve TMAC tablosu hızlı dahili SRAM'de tutulur `[results/esp_mem_budget.csv, satır 9]`.

### 3.10 Kart/PC Bit-Bit Eşleşme Testi, `libm` Determinizm Düzeltmesi ve Denetim Sağlamlaştırması
ESP32-P4 üzerindeki her değişikliğin ardından PC referans motoru (`runt.exe`) ile aynı prompt ve greedy decoding altında birebir aynı token dizisinin üretildiği doğrulanmıştır. Hat B serbest metin testlerinde başlangıçta kart ve PC arasında `6/12` eşleşme görülmüştür (`serial_20261127_000906.log`) `[results/esp_compare.csv, satır 122-133]`. Kök nedenin, ESP-IDF (`newlib`) ve PC (`mingw/msvcrt`) `libm` kütüphanelerindeki `expf`, `sinf`, `cosf` ve `powf` fonksiyonlarının son bit (ULP) farkları olduğu ve gramer maskesi olmayan serbest metinde yakın olasılıklı token'larda bu 1 ULP farkın dallanmaya yol açtığı tespit edilmiştir. Bunun üzerine commit `b985e8e` ile `firmware/llm_p4/main/llm_math.h` içinde yalnızca temel IEEE kayan nokta işlemlerini ve bit kopyalamayı kullanan, FMA birleştirme kapalı (`-ffp-contract=off`) deterministik `llm_expf`, `llm_sinf`, `llm_cosf` ve `llm_inv_pow` fonksiyonları yazılmış; düzeltme sonrası hem Hat A (`40/40`, `serial_20261127_004659.log`) hem de Hat B (`12/12`, `serial_20261127_003449.log`) kart üzerinde PC ile **%100 bit-bit / token-token eşleşmeye** ulaşmıştır `[results/esp_compare.csv, satır 134-185]`.

Ardından yapılan iki bağımsız kod denetimi (opus ve Gemini Neon) sonrasında commit `95c9d55` ile deterministik sayısal hattı korumaya yönelik ek düzeltmeler uygulanmıştır: ESP32-P4'te `double` işlemlerinin ROM `rvfplib` yerine IEEE uyumlu `libgcc`'ye yönlendirilmesi, `STRICT_FP` kapalıysa derleme zamanı `#error` zorlaması, PC `Makefile`'ında `-ffp-contract=off` bayrağının ezilememesi, `llm_math.h` içinde NaN/büyük giriş UB korumaları ve geçersiz `rope_theta` reddi. Bu düzeltmelerden sonra kart yeniden test edilerek Hat A v4'te **`40/40` eşleşme** (`serial_20261203_155105.log`, medyan `2.885` tok/s) yeniden doğrulanmıştır `[results/esp_compare.csv, satır 186-225]`.

### 3.11 JSON Grameri ile Kısıtlı Çözümleme (Bayt DFA)
Çıkarım sırasında modelin şema dışı veya bozuk JSON üretmesini engellemek için `train/schema.py` içindeki tüm kurallardan programatik olarak bir **bayt düzeyinde deterministik sonlu otomat (DFA)** üretilir. Tüm geçerli slot alt kümeleri, enum değerleri, sayı/saat aralıkları ve serbest string karakter kısıtları (`MAX_STR = 48` bayt) önce bir trie ve NFA üzerinden küçültülmüş DFA'ya dönüştürülür; bayt sınıflarıyla sıkıştırılan tablo (`grammar_v2.bin`) `1970` durum ve `175.4` KiB boyutundadır `[results/constrained_timing.csv, satır 6; results/v4_colab/constrained_timing_v4.csv, satır 2]`. Her çözümleme adımında mevcut DFA durumundan ölü duruma düşmeyen token'lar geçerli sayılır; kabul durumuna ulaşıldığında yalnızca `<|im_end|>` token'ına izin verilir. Hem Python değerlendirme hattı hem de C/ESP firmware aynı `grammar_v2.bin` dosyasını kullanır.

### 3.12 Wi-Fi, HTTP Sunucusu ve 3B Akıllı Ev Demosu
ESP32-P4 yongasında yerleşik radyo bulunmadığından, kart üzerindeki ESP32-C6 yardımcı modülüyle SDIO üzerinden `esp_hosted` / `esp_wifi_remote` katmanı aracılığıyla yerel Wi-Fi ağına bağlanılır. Etkileşimli asistan modunda cihaz üstü BPE tokenizer kullanıcı komutunu sohbet şablonuna sarar; model gramer kısıtlı greedy çözümleme ile JSON üretir ve sonucu yerel ağdaki Python demo sunucusuna (`demo/server.py`) `POST /api/command` isteğiyle gönderir. Python sunucusu (yalnızca standart kütüphane) komutu 2 katlı, 9 odalı sanal ev durumuna uygular (oda eşanlamlıları, kat grupları, eksik slot soruları, alarm/zamanlayıcı sayımı) ve durumu Server-Sent Events (`GET /api/events`) üzerinden tarayıcıdaki internetsiz Three.js (v0.160.0) 3B akıllı ev sahnesine canlı yansıtır.

---

## 4. Deney Düzeni

### 4.1 Donanım ve Yazılım Ortamı
- **Yerel Eğitim ve Test Sunucusu (PC):** Tek bir 12 GB VRAM'li GPU (`{{TODO: 12 GB yerel GPU tam model adı CSV/logda kayıtlı değil}}`), C referans ölçümlerinde AMD64 CPU (`AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD`) `[results/ternary_c_speed.csv, satır 2]` ve `w64devkit` GCC derleyicisi.
- **Bulut Eğitim Ortamı:** Hat A v4 boru hattı ve Hat B 1B kademeli QAT koşusu için Google Colab A100 GPU (`{{TODO: Colab A100 tam VRAM/sürücü bilgisi için CSV satırı}}`); veri v4 üretimi için Colab T4 + Ollama (`qwen3:14b`).
- **Hedef Mikrodenetleyici:** Waveshare ESP32-P4-WIFI6 (`32` MiB PSRAM = `33554432` bayt, `32` MiB flash = `33554432` bayt `[results/esp_mem_budget.csv, satır 9]`; çip revizyonu ve ESP-IDF sürüm bilgisi için `{{TODO: kart revizyonu ve ESP-IDF sürümü CSV kaydı}}`).

### 4.2 Ölçüm Protokolleri
- **Hat A (Görev Değerlendirmesi):** Tüm modeller `max_new_tokens=64`, greedy decoding ile değerlendirilmiştir. Raporlanan metrikler: `json_valid` (geçerli JSON oranı), `schema_valid` (`train/schema.py` doğrulama oranı), `exact_match` (EM, altın kanonik string ile birebir eşleşme), `intent_acc` (niyet doğruluğu) ve `slot_f1` (slot + missing çiftleri üzerinde mikro F1). QAT modelleri değerlendirmede `--dtype fp32` ile çalıştırılmıştır. Değerlendirme `test_draft` (`n = 206`), `dev_v3` (`n = 200`) ve held-out `test_v3` (`n = 223`) üzerinde yapılmıştır `[results/v4_colab/lineA_v4_task_eval_v4.csv]`.
- **Hat B (WikiText-2 `bpb` Protokolü):** Vocab boyutu değiştiğinde token sayısı da değiştiği için (`49152` vocab'da `303268` token, `16384`'te `334717` token, `8192`'de `370693` token) `[results/lineB_bpb_ctx1024.csv, satır 3-7]`, perplexity yerine tokenizasyondan bağımsız **bits-per-byte (`bpb`)** raporlanmıştır ($\mathrm{bpb} = \text{NLL}_{\text{nats}} / (\ln 2 \cdot n_{\text{bytes}})$, WikiText-2 test `n_bytes = 1292013` bayt).
  - **Protokol Farkı (`ctx 1024, stride 512` vs `ctx 2048, stride 1024`):** Başlangıç, vocab, budama, 100M distillation ve ilk QAT ölçümleri `ctx = 2048, stride = 1024` penceresiyle (`results/baseline.csv`, `results/pruning_bpb.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`); eğitim bağlamı `seq_len = 1024` olan 1B kademeli QAT koşusu, tüm Hat B adaylarının ortak karşılaştırması ve Hat B PTQ bit deneyi ise **`ctx = 1024, stride = 512`** penceresiyle (`results/lineB_bpb_ctx1024.csv`, `results/ptq_bits.csv`) ölçülmüştür. Aynı WikiText-2 test metni (`n_bytes = 1292013`) kullanılsa da bağlam uzunluğu ve kayma adımı farkı nedeniyle bu iki protokolün değerleri birbirinin yerine konulmamalıdır.
- **C / ESP32-P4 Doğrulama Protokolü:**
  - Çekirdek birim testi: `results/ternary_kernel_test.csv` (`130` durum).
  - PC↔ESP firmware referans testi: Hat A için 20 prompt × 2 kip (plain/grammar) = `40` durum; Hat B için `12` serbest metin prompt'u. Kart çıktıları seri porttan yakalanıp PC çıktılarıyla token-token karşılaştırılmıştır (`results/esp_compare.csv`).
  - Uçtan uca Wi-Fi + HTTP süre ölçümü: `14` komut × `3` tekrar = `42` koşu, tek saat (PC `time.time()` ve `server.py` alış zamanı) ile ölçülmüştür (`results/e2e_latency.csv`).

---

## 5. Sonuçlar

### 5.1 Ana Karşılaştırma Tabloları

Projenin tüm aşamalarını özetleyen ana karşılaştırma tabloları `eval/main_table.py` tarafından doğrudan `results/*.csv` dosyalarından üretilmiştir `[results/main_table.md; results/main_table_A.csv; results/main_table_B.csv]`. CSV'de karşılığı olmayan hücreler `ölçülmedi` olarak bırakılmıştır.

#### Tablo 1 — Hat A: Komut → JSON Ana Karşılaştırma (`results/main_table.md`, `results/main_table_A.csv`)

Sıkıştırma sırası: orijinal → SFT → vocab → budama → distillation → PTQ → ternary QAT → gramer → kart. `veri` sütunu: `v2` = ilk veri seti zinciri, `v4` = Colab'da yeniden eğitilen zincir (final model v4). `draft_*` = `test_draft` (`n=206`), `v3_EM` = `test_v3` (`n=223`, kalıcı held-out); iki test setinin `n`'si ve zorluğu farklıdır. v4 zincirinde ayrı vocab/budama-yalnız ölçümü yok (boru hattı yalnızca distill/QAT çıktılarını değerlendirir), bu aşamalar v2 zincirinden gösterilir.

| # | aşama | model/yol | veri | vocab | katman | parametre | format | boyut_MiB | draft_json_valid | draft_EM | draft_intent | draft_slot_f1 | v3_EM | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal (SFT öncesi) | SmolLM2-135M-Instruct | - | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 0.0049 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 2 | 2 SFT 135M | checkpoints/sft/smol135_v2 | v2 | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9223 | 0.9854 | 0.9623 | 0.7489 | ölçülmedi | ölçülmedi | ölçülmedi |
| 3 | 2 SFT 135M | sft/smol135_v4 | v4 | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 1.0000 | 0.9612 | 1.0000 | 0.9760 | 0.9058 | ölçülmedi | ölçülmedi | ölçülmedi |
| 4 | 2 SFT öğretmen 360M | checkpoints/sft/smol360_v2 (SmolLM2-360M-Instruct) | v2 | 49152 | 32 | 361821120 | fp32 ölçüm | ölçülmedi | 1.0000 | 0.9223 | 0.9854 | 0.9576 | 0.8296 | ölçülmedi | ölçülmedi | ölçülmedi |
| 5 | 2 SFT öğretmen 360M | sft/smol360_v4 (SmolLM2-360M-Instruct) | v4 | 49152 | 32 | 361821120 | fp32 ölçüm | ölçülmedi | 1.0000 | 0.9417 | 1.0000 | 0.9660 | 0.9327 | ölçülmedi | ölçülmedi | ölçülmedi |
| 6 | 3 vocab küçültme | checkpoints/vocab16384/smol135_v2 | v2 | 16384 | 30 | 115640640 | fp32 ölçüm / fp16 boyut | 220.6 | 1.0000 | 0.9223 | 0.9854 | 0.9640 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 7 | 3 vocab küçültme | checkpoints/vocab8192/smol135_v2 | v2 | 8192 | 30 | 110922048 | fp32 ölçüm / fp16 boyut | 211.6 | 1.0000 | 0.9126 | 0.9806 | 0.9538 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 8 | 4 budama (distillation yok) | checkpoints/pruned/v8192_smol135v2_L24 | v2 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 0.9709 | 0.4612 | 0.9223 | 0.6104 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 9 | 5 distillation | checkpoints/distill/A2_v8k_L24 | v2 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9126 | 0.9757 | 0.9448 | 0.6009 | ölçülmedi | ölçülmedi | ölçülmedi |
| 10 | 5 distillation | distill/A4_v8k_L24 | v4 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.0000 | 0.9709 | 1.0000 | 0.9829 | 0.9148 | ölçülmedi | ölçülmedi | ölçülmedi |
| 11 | 6 PTQ ternary (eğitimsiz) | distill/A2_v16k_L30 -> ptq_A2_v16k_L30_row_t2.bin | v2 | 16384 | 30 | 115640640 | ternary t2 (satır ölçek) + int8 aktivasyon | 35.10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | ölçülmedi | 48.31 | ölçülmedi | ölçülmedi |
| 12 | 6 PTQ int8_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32 | 85.9 | 1.0000 | 0.9223 | 0.9806 | 0.9501 | 0.5964 | ölçülmedi | ölçülmedi | ölçülmedi |
| 13 | 6 PTQ int4_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32 | 48.2 | 1.0000 | 0.9029 | 0.9709 | 0.9432 | 0.5022 | ölçülmedi | ölçülmedi | ölçülmedi |
| 14 | 6 PTQ int4_g64 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32 | 48.2 | 1.0000 | 0.9029 | 0.9757 | 0.9468 | 0.5605 | ölçülmedi | ölçülmedi | ölçülmedi |
| 15 | 6 PTQ t_row | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32 | 25.36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 67.96 | ölçülmedi | ölçülmedi |
| 16 | 6 PTQ t_row_a8 | checkpoints/distill/A2_v8k_L24/best | v2 | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32 | 25.36 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 67.96 | ölçülmedi | ölçülmedi |
| 17 | 7 ternary QAT | checkpoints/qat/QA_v8k_L24 | v2 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.0000 | 0.8689 | 0.9660 | 0.9107 | 0.3946 | 67.96 | ölçülmedi | ölçülmedi |
| 18 | 7 ternary QAT | qat/QA4_v8k_L24 | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.0000 | 0.9466 | 0.9903 | 0.9677 | 0.8251 | 67.96 | ölçülmedi | ölçülmedi |
| 19 | 7 ternary QAT | qat/QA4_v8k_L24_e16 (FINAL) | v4 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.0000 | 0.9515 | 0.9951 | 0.9694 | 0.8565 | 67.96 | ölçülmedi | ölçülmedi |
| 20 | 8 kısıtlı çözümleme (gramer) | qat/QA4_v8k_L24_e16 + grammar_v2 | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer maskesi | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 67.96 | ölçülmedi | ölçülmedi |
| 21 | 9 ESP32-P4 kartı | QA4_v8k_L24_e16_t2.bin + grammar_v2 (kartta) | v4 | 8192 | 24 | 89681472 | ternary t2 + gramer, kart | 25.36 | 1.0000 | 0.9612 | 0.9951 | 0.9744 | 0.8520 | 67.96 | 2.902 | 40/40 |

*Tablo 1 kaynakları ve dipnotları (`results/main_table.md`, satır 33-55):*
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
15–16. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*` ve `v3_EM<-ptq_bits.csv:A2_v8k_L24/{t_row,t_row_a8}` (`n=206` / `n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (`runt`, 1 thread).
17. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*<-task_eval.csv:qat_QA_v8k_L24` (`n=206`) | `v3_EM<-task_eval.csv:QA_v8k_L24_normal__v3` (`n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
18–20. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `draft_*` ve `v3_EM<-v4_colab/lineA_v4_task_eval_v4.csv:{QA4_v8k_L24_normal,QA4_v8k_L24_e16_normal,QA4_v8k_L24_e16_constrained}` (`n=206` / `n=223`) | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (şekil eşleşmesi).
21. Kalite sütunları satır 20 ile aynıdır (kart=PC `40/40` aynı çıktı doğrulaması) | `kart_tok_s<-esp_compare.csv:serial_20261127_004659.log` medyan 40 koşu (`esp_compare_lineA_v4_math.log`) | `kart=PC<-esp_compare.csv:serial_20261127_004659.log` `match` sütunu. *(Not: Commit `95c9d55` denetim düzeltmeleri sonrası yinelenen kart koşusu `serial_20261203_155105.log` da `40/40` eşleşme ve medyan `2.885` tok/s vermiştir `[results/esp_compare.csv, satır 186-225]`.)*

#### Tablo 2 — Hat B: Genel Metin (`base SmolLM2-135M`) Ana Karşılaştırma (`results/main_table.md`, `results/main_table_B.csv`)

| # | aşama | model/yol | vocab | katman | parametre | format | boyut_MiB | bpb_ctx1024 | bpb_ctx2048 | PC_tok_s | kart_tok_s | kart=PC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 orijinal base | HuggingFaceTB/SmolLM2-135M | 49152 | 30 | 134515008 | fp32 ölçüm / fp16 boyut | 256.6 | 0.9151 | 0.8906 | ölçülmedi | ölçülmedi | ölçülmedi |
| 2 | 2 vocab küçültme | checkpoints/vocab16384/base135 | 16384 | 30 | 115640640 | fp32 ölçüm / fp16 boyut | 220.6 | ölçülmedi | 1.0619 | ölçülmedi | ölçülmedi | ölçülmedi |
| 3 | 2 vocab küçültme | checkpoints/vocab8192/base135 | 8192 | 30 | 110922048 | fp32 ölçüm / fp16 boyut | 211.6 | ölçülmedi | 1.2581 | ölçülmedi | ölçülmedi | ölçülmedi |
| 4 | 3 budama (distillation yok) | checkpoints/pruned/base135 L24 (49k vocab) | 49152 | 24 | 113274432 | fp32 ölçüm / fp16 boyut | 216.1 | ölçülmedi | 1.3183 | ölçülmedi | ölçülmedi | ölçülmedi |
| 5 | 4 distillation | checkpoints/distill/B_v8k_L24 | 8192 | 24 | 89681472 | fp32 ölçüm / fp16 boyut | 171.1 | 1.1684 | 1.1393 | ölçülmedi | ölçülmedi | ölçülmedi |
| 6 | 4b PTQ int8_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int8 (row), akt=fp32, emb=fp32 | 85.9 | 1.1682 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 7 | 4b PTQ int4_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (row), akt=fp32, emb=fp32 | 48.2 | 1.4794 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 8 | 4b PTQ int4_g64 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ int4 (g64), akt=fp32, emb=fp32 | 48.2 | 1.2850 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 9 | 4b PTQ t_row | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=fp32, emb=fp32 | 25.36 | 6.9497 | ölçülmedi | 67.96 | ölçülmedi | ölçülmedi |
| 10 | 4b PTQ t_row_a8 | checkpoints/distill/B_v8k_L24/best | 8192 | 24 | 89681472 | PTQ ternary (row), akt=int8, emb=fp32 | 25.36 | 7.0681 | ölçülmedi | 67.96 | ölçülmedi | ölçülmedi |
| 11 | 4b PTQ int8_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int8 (row), akt=fp32, emb=fp32 | 110.7 | 1.0164 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 12 | 4b PTQ int4_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (row), akt=fp32, emb=fp32 | 62.1 | 1.2903 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 13 | 4b PTQ int4_g64 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ int4 (g64), akt=fp32, emb=fp32 | 62.1 | 1.1255 | ölçülmedi | ölçülmedi | ölçülmedi | ölçülmedi |
| 14 | 4b PTQ t_row | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=fp32, emb=fp32 | 35.10 | 5.5828 | ölçülmedi | 48.31 | ölçülmedi | ölçülmedi |
| 15 | 4b PTQ t_row_a8 | checkpoints/distill/B_v16k_L30/best | 16384 | 30 | 115640640 | PTQ ternary (row), akt=int8, emb=fp32 | 35.10 | 5.6158 | ölçülmedi | 48.31 | ölçülmedi | ölçülmedi |
| 16 | 5 ternary QAT (eski, 300M token) | checkpoints/qat/QB_v8k_L24 | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.4467 | 1.4533 | 67.96 | ölçülmedi | ölçülmedi |
| 17 | 5 ternary QAT (yeni, 1B token ramp) | checkpoints/qat/QB_v8k_L24_1B_ramp | 8192 | 24 | 89681472 | ternary t2 + int8 emb, int8 aktivasyon | 25.36 | 1.2536 | ölçülmedi | 67.96 | ölçülmedi | ölçülmedi |
| 18 | 6 ESP32-P4 kartı | QB_v8k_L24_1B_ramp_t2.bin (kartta) | 8192 | 24 | 89681472 | ternary t2, kart | 25.36 | 1.2536 | ölçülmedi | 67.96 | 2.904 | 12/12 |

*Protokol farkı notu (Tablo 2):* `bpb_ctx1024` sütunu **`ctx = 1024, stride = 512`** (`results/lineB_bpb_ctx1024.csv` ve `results/ptq_bits.csv`), `bpb_ctx2048` sütunu ise **`ctx = 2048, stride = 1024`** (`results/baseline.csv`, `results/pruning_bpb.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) penceresiyle ölçülmüştür. Aynı WikiText-2 test metni (`n_bytes = 1292013`) kullanılsa da bağlam ve kayma farkı nedeniyle iki sütun birbirinin yerine konulmamalıdır. *(Ayrıca satır 16'daki `checkpoints/qat/QB_v8k_L24` ana tabloda "eski, 300M token" etiketiyle geçmekle birlikte `results/qat_queue.csv` satır 11'de `tokens_seen = 100007936` olarak kayıtlıdır.)*

*Tablo 2 kaynakları (`results/main_table.md`, satır 82-101):*
1. `parametre<-baseline.csv:baseline` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:base135_ctx1024` | `bpb_ctx2048<-baseline.csv:baseline` | `boyut_MiB<-memory_budget.csv:fp16 49152x30`.
2–3. `parametre<-baseline.csv:{vocab16k,vocab8k}` | `bpb_ctx2048<-baseline.csv:{base_vocab16384,base_vocab8192}` | `boyut_MiB<-memory_budget.csv:fp16 {16384,8192}x30`.
4. `parametre<-pruning_bpb.csv:pruned_L24_bi` | `bpb_ctx2048<-pruning_bpb.csv:base_pruned_L24_bi` | `boyut_MiB<-memory_budget.csv:fp16 49152x24`.
5. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L24_ctx1024` | `bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L24` | `boyut_MiB<-memory_budget.csv:fp16 8192x24`.
6–10. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-ptq_bits.csv:B_v8k_L24/{int8_row,int4_row,int4_g64,t_row,t_row_a8}` (`ctx=1024, stride=512`) | `boyut_MiB<-memory_budget.csv:{int8,int4} 8192x24` veya `ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin` (satır 9-10).
11–15. `parametre<-baseline.csv:vocab16k` | `bpb_ctx1024<-ptq_bits.csv:B_v16k_L30/{int8_row,int4_row,int4_g64,t_row,t_row_a8}` (`ctx=1024, stride=512`) | `boyut_MiB<-memory_budget.csv:{int8,int4} 16384x30` veya `ternary_size.csv:16384x30 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v16k_L30_row_t2.bin` (satır 14-15).
16. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_old_ctx1024` | `bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L24` | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
17. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_1B_ramp_ctx1024` | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
18. Satır 17 kaynakları + `kart_tok_s<-esp_compare.csv:serial_20261127_003449.log` medyan 12 koşu (`esp_compare_lineB_v2.log`) | `kart=PC<-esp_compare.csv:serial_20261127_003449.log` `match` sütunu.

### 5.2 Hat A (Komut → JSON) Aşamalı Sıkıştırma Sonuçları

1. **SFT Öncesi ve SFT:** SFT öncesi `SmolLM2-135M-Instruct`, `test_draft` (`n = 206`) üzerinde `0.0049` `json_valid` ve `0.0000` EM alırken `[results/task_eval.csv, tag pre_sft, satır 7]`, v2 SFT sonrası `smol135_v2` `test_draft`'ta `0.9223` EM (`0.9854` intent, `0.9623` slot F1) `[results/task_eval.csv, tag sft_v2, satır 25]` ve `test_v3`'te (`n = 223`) `0.7489` EM elde etmiştir `[results/task_eval.csv, tag smol135_v2_normal__v3, satır 68]`. v4 verisiyle yeniden eğitildiğinde `smol135_v4` `test_draft`'ta `0.9612` EM `[results/v4_colab/lineA_v4_task_eval_v4.csv, tag smol135_v4_normal__draft, satır 19]` ve `test_v3`'te **`0.9058` EM**'e (`1.0000` `schema_valid`), öğretmen `smol360_v4` ise `test_v3`'te **`0.9327` EM**'e yükselmiştir `[results/v4_colab/lineA_v4_task_eval_v4.csv, tag smol135_v4_normal__test3, satır 17 ve tag smol360_v4_normal__test3, satır 23]`.
2. **Vocab Küçültme (Eğitimsiz):** v2 SFT modeli üzerinde yalnızca sözlük `49152 → 16384` indirildiğinde `test_draft` EM `0.9223` olarak korunmuş; `8192`'de ise `0.9126` (`intent_acc = 0.9806`, `slot_f1 = 0.9538`) olmuştur `[results/task_eval.csv, tag sft_v2_vocab16384, satır 31 ve tag sft_v2_vocab8192, satır 33]`.
3. **Katman Budama (Distillation Öncesi vs Sonrası):** `8192` vocab'lı v2 modelden `6` katman silindiğinde (`v8192_smol135v2_L24`) distillation olmadan `test_draft` EM `0.4612`'ye (`0.6104` slot F1) düşmüş; `10` katman silindiğinde (`L20`) `0.0340`'a çökmüştür `[results/task_eval.csv, tag pruned_nodistill_v2, satır 42 ve 44]`. Distillation (`A2_v8k_L24`) sonrası `test_draft` EM **`0.9126`** seviyesine geri kazanılmıştır `[results/task_eval.csv, tag distill_A2_v8k_L24, satır 38]`. v4 zincirinde `A4_v8k_L24` modeli `test_draft`'ta `0.9709` EM, `test_v3`'te **`0.9148` EM** elde etmiştir `[results/v4_colab/lineA_v4_task_eval_v4.csv, tag A4_v8k_L24_normal__draft, satır 32 ve tag A4_v8k_L24_normal__test3, satır 29]`.
4. **PTQ Bit Karşılaştırması ve PTQ Ternary (`results/ptq_bits.csv`):**

#### Tablo 3a — Hat A PTQ Bit Genişliği vs Ternary QAT (`results/ptq_bits.csv`, satır 2-17)

Aynı `8k × 24` FP32 checkpoint (`checkpoints/distill/A2_v8k_L24/best`) üzerinde yalnızca blok içi lineer ağırlıklara eğitimsiz PTQ uygulanmış, embedding FP32 bırakılmış ve aynı mimarideki ternary QAT checkpoint'leriyle karşılaştırılmıştır.

| CSV satır | model (`name`) | yapılandırma (`config`) | ağırlık | granülarite | akt | test kümesi (`n`) | exact_match | json_valid | intent_acc | slot_f1 | answer_ce |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | A2_v8k_L24 | fp | fp32 | - | fp32 | test_draft (206) | 0.9175 | 1.0000 | 0.9757 | 0.9483 | 0.0223 |
| 3 | A2_v8k_L24 | fp | fp32 | - | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8969 | 0.7399 | 0.1575 |
| 4 | A2_v8k_L24 | int8_row | int8 | row | fp32 | test_draft (206) | 0.9223 | 1.0000 | 0.9806 | 0.9501 | 0.0224 |
| 5 | A2_v8k_L24 | int8_row | int8 | row | fp32 | test_v3 (223) | 0.5964 | 1.0000 | 0.8924 | 0.7352 | 0.1565 |
| 6 | A2_v8k_L24 | int4_row | int4 | row | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9709 | 0.9432 | 0.0292 |
| 7 | A2_v8k_L24 | int4_row | int4 | row | fp32 | test_v3 (223) | 0.5022 | 1.0000 | 0.9013 | 0.6926 | 0.2069 |
| 8 | A2_v8k_L24 | int4_g64 | int4 | g64 | fp32 | test_draft (206) | 0.9029 | 1.0000 | 0.9757 | 0.9468 | 0.0239 |
| 9 | A2_v8k_L24 | int4_g64 | int4 | g64 | fp32 | test_v3 (223) | 0.5605 | 1.0000 | 0.9148 | 0.7228 | 0.1911 |
| 10 | A2_v8k_L24 | t_row | ternary | row | fp32 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2473 |
| 11 | A2_v8k_L24 | t_row | ternary | row | fp32 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14.2612 |
| 12 | A2_v8k_L24 | t_row_a8 | ternary | row | int8 | test_draft (206) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0171 |
| 13 | A2_v8k_L24 | t_row_a8 | ternary | row | int8 | test_v3 (223) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15.0456 |
| 14 | A2_v8k_L24 (`QA_v8k_L24`) | qat | ternary_qat | row | int8 | test_draft (206) | 0.8689 | 1.0000 | 0.9660 | 0.9107 | 0.0748 |
| 15 | A2_v8k_L24 (`QA_v8k_L24`) | qat | ternary_qat | row | int8 | test_v3 (223) | 0.3946 | 0.9776 | 0.8117 | 0.5814 | 0.7518 |
| 16 | A4_final_QA4_v8k_L24_e16 | qat | ternary_qat | row | int8 | test_draft (206) | 0.9563 | 1.0000 | 0.9951 | 0.9728 | 0.0132 |
| 17 | A4_final_QA4_v8k_L24_e16 | qat | ternary_qat | row | int8 | test_v3 (223) | 0.8520 | 1.0000 | 0.9641 | 0.9073 | 0.0395 |

*Kaynak:* `results/ptq_bits.csv`, satır 2-17 (tüm satırlarda `embed = fp32`).

#### Tablo 3b — Hat B PTQ Bit Genişliği vs Ternary QAT (`results/ptq_bits.csv`, satır 18-31)

| CSV satır | model (`name`) | yapılandırma (`config`) | ağırlık | granülarite | akt | `n_tokens` | `bpb` | `token_ppl` |
|---|---|---|---|---|---|---|---|---|
| 18 | B_v8k_L24 | fp | fp32 | - | fp32 | 370693 | 1.1681 | 16.8108 |
| 19 | B_v8k_L24 | int8_row | int8 | row | fp32 | 370693 | 1.1682 | 16.8162 |
| 20 | B_v8k_L24 | int4_row | int4 | row | fp32 | 370693 | 1.4794 | 35.6629 |
| 21 | B_v8k_L24 | int4_g64 | int4 | g64 | fp32 | 370693 | 1.2850 | 22.2965 |
| 22 | B_v8k_L24 | t_row | ternary | row | fp32 | 370693 | 6.9497 | 19573164.1690 |
| 23 | B_v8k_L24 | t_row_a8 | ternary | row | int8 | 370693 | 7.0681 | 26056009.8972 |
| 24 | B_v8k_L24 (`QB_v8k_L24`) | qat | ternary_qat | row | int8 | 370693 | 1.4467 | 32.9551 |
| 25 | B_v16k_L30 | fp | fp32 | - | fp32 | 334717 | 1.0161 | 15.1591 |
| 26 | B_v16k_L30 | int8_row | int8 | row | fp32 | 334717 | 1.0164 | 15.1731 |
| 27 | B_v16k_L30 | int4_row | int4 | row | fp32 | 334717 | 1.2903 | 31.5679 |
| 28 | B_v16k_L30 | int4_g64 | int4 | g64 | fp32 | 334717 | 1.1255 | 20.3131 |
| 29 | B_v16k_L30 | t_row | ternary | row | fp32 | 334717 | 5.5828 | 3069784.1501 |
| 30 | B_v16k_L30 | t_row_a8 | ternary | row | int8 | 334717 | 5.6158 | 3352904.7674 |
| 31 | B_v16k_L30 (`QB_v16k_L30`) | qat | ternary_qat | row | int8 | 334717 | 1.3401 | 36.0719 |

*Kaynak ve protokol farkı notu (Tablo 3b):* `results/ptq_bits.csv`, satır 18-31 (`test_set = wikitext2_test`, `embed = fp32`). `eval/ptq_bits.py` WikiText-2 test `bpb` ölçümünü **`ctx = 1024, stride = 512`** penceresiyle yapar; bu değerler `ctx = 2048, stride = 1024` protokolündeki (`results/baseline.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) `bpb` değerleriyle doğrudan birleştirilmemelidir.

   `A2_v8k_L24` üzerinde eğitimsiz PTQ uygulandığında, `fp32` tabanı `test_draft`'ta `0.9175` EM ve `test_v3`'te `0.5964` EM verirken; `int8_row` sırasıyla `0.9223` ve `0.5964` EM ile neredeyse kayıpsız kalmış, `int4_row` `0.9029` / `0.5022` EM'e, `int4_g64` ise `0.9029` / `0.5605` EM'e düşmüştür `[results/ptq_bits.csv, satır 2-9]`. Buna karşılık aynı modelde eğitimsiz **ternary PTQ** (`t_row` ve `t_row_a8`) hem `test_draft`'ta hem `test_v3`'te **`0.0000` `json_valid` ve `0.0000` EM** üreterek tamamen çökmüştür (`answer_ce` `0.0223`'ten `14.2473–15.0171`'e, `test_v3`'te `0.1575`'ten `14.2612–15.0456`'ya fırlamıştır) `[results/ptq_bits.csv, satır 10-13]`. Benzer çöküş `A2_v16k_L30` üzerinde de (`0.0000` EM, `answer_ce` `0.0148`'den `16.4128–18.7741`'e) doğrulanmıştır `[results/qat.csv, satır 2-6]`.

5. **Ternary QAT (v2, v4 ve Grup Ölçekli v4):**
   - v2 QAT kuyruğunda (`QA_v8k_L24`) `test_draft` EM `0.8689` olmasına karşın `test_v3` EM **`0.3946`** seviyesinde kalmıştır `[results/task_eval.csv, tag qat_QA_v8k_L24, satır 58 ve tag QA_v8k_L24_normal__v3, satır 92]`. Hata analizi, eğitimde görülmemiş slot değerleri içeren `n_items_new_vocab = 90` örnekte `QA_v8k_L24_constrained`'in yalnızca `2` (`2/90`) tam eşleşme alabildiğini göstermiştir `[results/error_analysis_v3.csv, em_items_new_vocab=2, satır 45; n_items_new_vocab=90, satır 67]`.
   - v4 verisiyle eğitilen `QA4` adaylarında seçilen en iyi model (erken durdurma kriteri `dev_v3` EM = `0.8150` `[results/v4_colab/lineA_v4_qat_queue_v4.csv, satır 7]`) olan **`QA4_v8k_L24_e16`**, normal kipte `test_v3` EM **`0.8565`**, `test_draft` EM **`0.9515`** elde etmiştir `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90, 92]` (yerel `ptq_bits.csv` değerlendirmesinde `test_draft` `0.9563`, `test_v3` `0.8520` `[results/ptq_bits.csv, satır 16-17]`). (Not: `QA4_v8k_L24_e16` adayının 10 epoch yerine uzatılmış/16-epoch ayar detayları `{{TODO: QA4_v8k_L24_e16 tam epoch/hiperparametre farkı için v4 queue CSV/config kaydı; lineA_v4_qat_queue_v4.csv'de steps=10385, tokens_seen=18209082, early_stopping olarak kayıtlı}}`.)
   - Diğer v4 QAT adayları (`test_v3` normal EM): `QA4_v8k_L24` `0.8251` (satır 60), `QA4_v16k_L24` `0.8610` (satır 66), `QA4_v16k_L20` `0.8341` (satır 84), `QA4_v16k_L30` `0.8206` (satır 72), `QA4_v8k_L30` `0.7892` (satır 78); grup ölçekli (`G=128`, `fp16` ölçek) `QA4g128_v8k_L24` `0.8341` (satır 96) ve `QA4g128_v16k_L24` `0.8565` (satır 102) `[results/v4_colab/lineA_v4_task_eval_v4.csv]`.
6. **JSON Grameri ile Kısıtlı Çözümleme:** `QA4_v8k_L24_e16` üzerinde gramer maskesi açıldığında `schema_valid` `test_draft`'ta `0.9951`'den **`1.0000`**'a (`EM`: `0.9515 → 0.9612`), `test_v3`'te ise `0.9955`'ten **`1.0000`**'a (`EM`: `0.8565 → 0.8520`) çıkmıştır `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90-93]`. Tüm modellerde kısıtlı çözümleme `schema_valid = 1.0000` garantilemiştir.

### 5.3 Hat B (Base Metin) Sonuçları ve Hız–Kalite Eğrisi

#### Tablo 4 — Tüm Hat B Adayları: WikiText-2 Test `bpb` (`ctx = 1024, stride = 512`) (`results/lineB_bpb_ctx1024.csv`)

| CSV satır | tag | model | vocab | parametre | `n_tokens` | `bpb` | `token_ppl` |
|---|---|---|---|---|---|---|---|
| 3 | base135_ctx1024 | HuggingFaceTB/SmolLM2-135M | 49152 | 134515008 | 303268 | 0.915076 | 14.9130 |
| 11 | distill_B_v16k_L30_ctx1024 | checkpoints/distill/B_v16k_L30/best | 16384 | 115640640 | 334717 | 1.016088 | 15.1591 |
| 16 | distill_B_v16k_L24_CEonly_ctx1024 | checkpoints/distill/B_v16k_L24_CEonly/best | 16384 | 94400064 | 334717 | 1.080603 | 18.0152 |
| 13 | distill_B_v8k_L30_ctx1024 | checkpoints/distill/B_v8k_L30/best | 8192 | 110922048 | 370693 | 1.085572 | 13.7719 |
| 12 | distill_B_v16k_L24_ctx1024 | checkpoints/distill/B_v16k_L24/best | 16384 | 94400064 | 334717 | 1.096337 | 18.7898 |
| 4 | distill_B_v8k_L24_ctx1024 | checkpoints/distill/B_v8k_L24/best | 8192 | 89681472 | 370693 | 1.168405 | 16.8229 |
| 14 | distill_B_v16k_L20_ctx1024 | checkpoints/distill/B_v16k_L20/best | 16384 | 80239680 | 334717 | 1.181277 | 23.5842 |
| 15 | distill_B_v8k_L20_ctx1024 | checkpoints/distill/B_v8k_L20/best | 8192 | 75521088 | 370693 | 1.250550 | 20.5158 |
| 5 | QB_v8k_L24_1B_ramp_ctx1024 | checkpoints/qat/QB_v8k_L24_1B_ramp/best | 8192 | 89681472 | 370693 | 1.253621 | 20.6686 |
| 6 | QB_v16k_L30_ctx1024 | checkpoints/qat/QB_v16k_L30/best | 16384 | 115640640 | 334717 | 1.340099 | 36.0719 |
| 7 | QB_v16k_L24_ctx1024 | checkpoints/qat/QB_v16k_L24/best | 16384 | 94400064 | 334717 | 1.388535 | 41.0630 |
| 8 | QB_v8k_L30_ctx1024 | checkpoints/qat/QB_v8k_L30/best | 8192 | 110922048 | 370693 | 1.413087 | 30.3826 |
| 9 | QB_v16k_L20_ctx1024 | checkpoints/qat/QB_v16k_L20/best | 16384 | 80239680 | 334717 | 1.431177 | 46.0257 |
| 2 | QB_v8k_L24_old_ctx1024 | checkpoints/qat/QB_v8k_L24/best | 8192 | 89681472 | 370693 | 1.446729 | 32.9551 |
| 10 | QB_v8k_L20_ctx1024 | checkpoints/qat/QB_v8k_L20/best | 8192 | 75521088 | 370693 | 1.481030 | 35.8023 |

*Kaynak ve protokol farkı notu (Tablo 4):* `results/lineB_bpb_ctx1024.csv`, satır 2-16 (tüm satırlar `dtype = fp32`, `ctx = 1024`, `stride = 512`, `n_bytes = 1292013`). Bu değerler `ctx = 1024, stride = 512` protokolündedir ve `ctx = 2048, stride = 1024` protokolüyle (`results/baseline.csv`, `results/distill_bpb.csv`, `results/qat_bpb.csv`) doğrudan karşılaştırılmamalıdır.

#### Tablo 5 — Hat B Adayları: `vocab × katman` Hız–Kalite Alt Tablosu (`results/main_table.md`, `results/main_table_B_sub.csv`)

`bpb_ctx1024` = ana protokol (`ctx = 1024, stride = 512`); `bpb_ctx2048` = ayrı protokol (`ctx = 2048, stride = 1024`). `qat_*` = eski QAT kuyruğu (`results/main_table.md`'de "eski 300M token QAT" etiketi; `results/qat_queue.csv` satır 8-13'te `100007936` token); `qat1B` = yeni 1B kademeli QAT (yalnız `8k × 24`). Boyut = `results/ternary_size.csv` v3 `.bin`; PC tok/s = `results/ternary_c_speed.csv` (`runt`, 1 thread, `RUNT_MATMUL=1`) şekil eşleşmesiyle yalnızca ölçülmüş şekiller doldurulmuştur.

| # | vocab | katman | parametre | distill_bpb_ctx1024 | qat_bpb_ctx1024 | qat1B_bpb_ctx1024 | distill_bpb_ctx2048 | qat_bpb_ctx2048 | boyut_MiB | PC_tok_s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8192 | 30 | 110922048 | 1.0856 | 1.4131 | ölçülmedi | 1.0518 | 1.4171 | 30.57 | ölçülmedi |
| 2 | 8192 | 24 | 89681472 | 1.1684 | 1.4467 | 1.2536 | 1.1393 | 1.4533 | 25.36 | 67.96 |
| 3 | 8192 | 20 | 75521088 | 1.2506 | 1.4810 | ölçülmedi | 1.2239 | 1.4914 | 21.89 | 79.25 |
| 4 | 16384 | 30 | 115640640 | 1.0161 | 1.3401 | ölçülmedi | 0.9863 | 1.3416 | 35.10 | 48.31 |
| 5 | 16384 | 24 | 94400064 | 1.0963 | 1.3885 | ölçülmedi | 1.0708 | 1.4003 | 29.89 | ölçülmedi |
| 6 | 16384 | 20 | 80239680 | 1.1813 | 1.4312 | ölçülmedi | 1.1575 | 1.4434 | 26.42 | ölçülmedi |

*Protokol farkı notu (Tablo 5):* `*_ctx1024` sütunları `ctx = 1024, stride = 512` (`results/lineB_bpb_ctx1024.csv`), `*_ctx2048` sütunları `ctx = 2048, stride = 1024` (`results/distill_bpb.csv`, `results/qat_bpb.csv`) protokolündedir; iki grup sütun doğrudan birbirinin yerine kullanılmamalıdır.

*Tablo 5 kaynakları (`results/main_table.md`, satır 116-123):*
1. `parametre<-baseline.csv:vocab8k` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L30_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L30_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L30` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L30` | `boyut_MiB<-ternary_size.csv:8192x30 file_t2_MiB`.
2. `parametre<-distill_bpb.csv:distill_B_v8k_L24` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L24_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_old_ctx1024` | `qat1B_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L24_1B_ramp_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L24` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L24` | `boyut_MiB<-ternary_size.csv:8192x24 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:QA_v8k_L24_t2.bin`.
3. `parametre<-distill_bpb.csv:distill_B_v8k_L20` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v8k_L20_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v8k_L20_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v8k_L20` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v8k_L20` | `boyut_MiB<-ternary_size.csv:8192x20 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v8k_L20_row_t2.bin`.
4. `parametre<-baseline.csv:vocab16k` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L30_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L30_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L30` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L30` | `boyut_MiB<-ternary_size.csv:16384x30 file_t2_MiB` | `PC_tok_s<-ternary_c_speed.csv:ptq_A2_v16k_L30_row_t2.bin`.
5. `parametre<-distill_bpb.csv:distill_B_v16k_L24` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L24_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L24_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L24` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L24` | `boyut_MiB<-ternary_size.csv:16384x24 file_t2_MiB`.
6. `parametre<-distill_bpb.csv:distill_B_v16k_L20` | `distill_bpb_ctx1024<-lineB_bpb_ctx1024.csv:distill_B_v16k_L20_ctx1024` | `qat_bpb_ctx1024<-lineB_bpb_ctx1024.csv:QB_v16k_L20_ctx1024` | `distill_bpb_ctx2048<-distill_bpb.csv:distill_B_v16k_L20` | `qat_bpb_ctx2048<-qat_bpb.csv:qat_QB_v16k_L20` | `boyut_MiB<-ternary_size.csv:16384x20 file_t2_MiB`.

**Özet bulgular:**
- **Protokol `ctx = 2048, stride = 1024`:** Orijinal `SmolLM2-135M` `bpb = 0.890559` iken `[results/baseline.csv, tag baseline, satır 5]`, eğitimsiz vocab küçültme `16384`'te `1.061947` (satır 14), `8192`'de `1.258128` (satır 15) vermiştir `[results/baseline.csv, tag base_vocab16384 ve base_vocab8192]`. Budama (49k vocab, distillation yok) `L24`'te `1.318305` (satır 9), `L20`'de `2.009835` (satır 10), `L15`'te `3.183828` (satır 11) olmuştur `[results/pruning_bpb.csv, satır 9-11]`.
- **100M Token Distillation (`ctx = 2048, stride = 1024`):** Vocab + budama sonrası 100M token (`100007936` token `[results/distill_queue.csv, satır 8-14]`) distillation ile `B_v16k_L30` `0.986273` (satır 2), `B_v16k_L24` `1.070771` (satır 3), `B_v8k_L30` `1.051780` (satır 5), `B_v8k_L24` `1.139313` (satır 6), `B_v16k_L20` `1.157498` (satır 7), `B_v8k_L20` `1.223929` (satır 8) `bpb`'ye inmiştir `[results/distill_bpb.csv, satır 2-8]` (4 ondalık yuvarlanmış değerler `results/main_table_B_sub.csv`'de yer alır). Öğretmensiz yalnızca CE ablasyonu `B_v16k_L24_CEonly` `1.054176` `bpb` ile aynı 100M token bütçesinde `B_v16k_L24`'ün (`1.070771`) biraz önünde yer almıştır `[results/distill_bpb.csv, satır 3-4]`; aynı eğilim `ctx = 1024` protokolünde de korunmuştur (`1.080603` vs `1.096337`) `[results/lineB_bpb_ctx1024.csv, satır 12, 16]`.
- **İlk QAT vs 1B Kademeli Ternary QAT (`ctx = 1024, stride = 512`):**
  - Aynı `ctx = 1024, stride = 512` protokolünde orijinal `SmolLM2-135M` `bpb = 0.915076` (satır 3), `distill_B_v8k_L24` `bpb = 1.168405` (satır 4), ilk QAT koşusu `QB_v8k_L24` `bpb = 1.446729` (satır 2) ölçülürken; **1B token kademeli QAT (`QB_v8k_L24_1B_ramp`)** ile `8k × 24` modeli **`bpb = 1.253621`** (satır 5) değerine gerileyerek FP distill modeline belirgin biçimde yaklaşmıştır `[results/lineB_bpb_ctx1024.csv, satır 2-5]`. (`{{TODO: QB_v8k_L24_1B_ramp için ctx=2048 bpb CSV satırı (results/qat_bpb.csv içinde kayıtlı değil)}}`).
  - Eğitimsiz ternary PTQ ise `B_v8k_L24`'te `bpb = 6.9497` (`t_row`) ve `7.0681` (`t_row_a8`) `[results/ptq_bits.csv, satır 22-23]`, `base135` 16k üzerinde ise `bpb = 7.4399` (satır ölçek + int8 aktivasyon) `[results/qat.csv, satır 8]` değerleriyle tamamen bozulmuştur.

### 5.4 Bellek Bütçesi, C/ESP32-P4 Hız, Bit-Bit Eşleşme ve Demo Doğrulaması
- **Model Boyutu ve PSRAM Sığması:** `8k × 24` ternary v3 `.bin` dosyası **`25.364` MiB** (`26595840` bayt: `4751360` bayt int8 gömme + `21731328` bayt ternary gövde + `112896` bayt norm; Q8_0'daki `90.952` MiB'a kıyasla) boyutundadır `[results/ternary_size.csv, satır 6; results/esp_mem_budget.csv, satır 9]`. ESP32-P4 `32 MiB` PSRAM'inde `seq_len = 128` ile (`4.500` MiB KV cache dahil) toplam PSRAM kullanımı **`30.244` MiB** (`31712967` bayt) olup hem `ternary` yapılandırmada (`1841465` bayt boş) hem `demo` yapılandırmada (`1048576` bayt ağ rezervi dahil `load_ok=True`) PSRAM'e tamamen sığmaktadır `[results/esp_mem_budget.csv, satır 9, 15]`. Buna karşın `v4` grup-128 FP16 ölçek (`26.260` MiB ağırlık) `ternary` yapılandırmada `seq_len=128`'e sığarken (`31.140` MiB kullanım, `901433` bayt boş), ağ rezervi olan `demo` yapılandırmada sığmamaktadır (`load_ok=False`) `[results/esp_mem_budget.csv, satır 34, 40]`.
- **Çekirdek ve Platform Eşleşmeleri:**
  - Python referansı vs C çekirdeği: `130/130` testte `q_equal=True, xs_equal=True, y_int_bitexact=True` `[results/ternary_kernel_test.csv]`.
  - PC `runt.exe` vs firmware `llm.c` PC testi: v3 varyantlarında `2080/2080`, prefix önbellek varyantlarında `304/304`, v4 modellerde `560/560`, Hat B'de `360/360` ve güncel beklenen kontrolünde `120/120` birebir eşleşme (`identical=True`) `[results/esp_ternary_pc_check.csv; results/esp_ternary_pc_check_prefix.csv; results/esp_ternary_pc_check_v4model.csv; results/esp_lineB_pc_check.csv; results/esp_expected_pc_check.csv]`.
  - Etkileşimli asistan PC doğrulaması (son koşu 2026-12-03T15:50): `tokenizer` `7986/7986`, `e2e` `15/15`, `reply_parse` `1/1` `[results/esp_interactive_pc_check.csv, timestamp 2026-12-03T15:50:18]`.
- **PC ve ESP32-P4 Hızları:**
  - PC (`runt.exe`, 1 thread, `RUNT_MATMUL=1`): `8k × 24` (`QA_v8k_L24_t2.bin`) **`67.96` tok/s** (medyan), `8k × 20` `79.25` tok/s, `16k × 30` `48.31` tok/s (LUT4 modunda `8k × 20` `29.67` tok/s) `[results/ternary_c_speed.csv, satır 3, 5, 6, 8]`.
  - ESP32-P4 kartı (`results/esp_compare.csv`):
    - TMAC (2 çekirdek, öneksiz): `40/40` eşleşme, medyan **`1.561` tok/s** (min `1.547`, max `1.575`) `[results/esp_compare.csv, log serial_20261126_163401.log, satır 2-41]`.
    - TMAC + önek KV önbelleği (2 çekirdek): `40/40` eşleşme, medyan **`1.7695` tok/s** (min `1.751`, max `1.787`) `[results/esp_compare.csv, log serial_20261126_173947.log, satır 42-81]`.
    - PIE (SIMD) + önek KV önbelleği (2 çekirdek): `40/40` eşleşme, medyan **`2.834` tok/s** (min `2.787`, max `2.879`) `[results/esp_compare.csv, log serial_20261126_184706.log, satır 82-121]`.
    - `llm_math.h` düzeltmesi (commit `b985e8e`) sonrası **Hat A v4 (`QA4_v8k_L24_e16_t2.bin`)**: **`40/40` eşleşme**, medyan **`2.902` tok/s** (min `2.854`, max `2.947`) `[results/esp_compare.csv, log serial_20261127_004659.log, satır 146-185]`.
    - `llm_math.h` düzeltmesi (commit `b985e8e`) sonrası **Hat B (`QB_v8k_L24_1B_ramp_t2.bin`)**: **`12/12` eşleşme**, medyan **`2.904` tok/s** (min `2.876`, max `2.913`) `[results/esp_compare.csv, log serial_20261127_003449.log, satır 134-145]`.
    - İki bağımsız denetim sonrası düzeltmeler (commit `95c9d55`: IEEE `libgcc`, `STRICT_FP` koruması) ile **Hat A v4**: **`40/40` eşleşme**, medyan **`2.885` tok/s** (min `2.838`, max `2.929`) `[results/esp_compare.csv, log serial_20261203_155105.log, satır 186-225]`.
    - `{{TODO: 1 çekirdek vs 2 çekirdek ve TMAC vs PIE yalıtılmış LLM_BENCH hızlanma sayıları için CSV satırı (şu an yalnızca results/esp_compare*.log dosyalarında)}}`.
- **Uçtan Uca Demo ve Gecikme (`results/e2e_latency.csv`):**
  Demo duman testinde toplam `108/108` satırda (`66` PC, `15` ESP32-P4, `27` oda haritası; son koşu `60/60`) `state_ok=True, sse_received=True, static_ok=True` geçmiştir `[results/demo_smoke.csv]`. ESP32-P4 kartı üzerinde Wi-Fi + HTTP sunucusuyla ölçülen gerçek uçtan uca süre dağılımı (`14` komut × `3` tekrar, `n = 42`) Tablo 6'da özetlenmiştir:

#### Tablo 6 — ESP32-P4 Uçtan Uca Gecikme Özeti (`results/e2e_latency.csv`, satır 44-46, `n = 42`)

| bileşen / metrik | CSV sütunu | medyan (satır 44) | min (satır 45) | max (satır 46) | birim |
|---|---|---|---|---|---|
| Prompt uzunluğu | `n_prompt` | 26.5 | 21 | 31 | token |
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
| Toplam süre (Enter → sunucu alış) | `total_ms` | 10131.25 | 5702.0 | 14434.6 | ms |
| Cevaba kadar toplam (Enter → kart REPLY) | `to_reply_ms` | 10216.75 | 5962.7 | 14483.3 | ms |
| Altın JSON doğruluğu | `json_gold_ok` | 42/42 | — | — | doğru / toplam |
| Sunucuda uygulanma | `server_applied` | 42/42 | — | — | uygulandı / toplam |

*Kaynak ve ölçüm notu:* `results/e2e_latency.csv`, satır 44 (`MEDIAN`), satır 45 (`MIN`), satır 46 (`MAX`). Tek saat yaklaşımıyla seri gönderim/satır varış zamanları PC `time.time()`, sunucu alış zamanı ise aynı PC'deki `server.py` geçmişi (`ts`) üzerinden alınmıştır; `prefill_ms` ve `decode_ms` kartın `STATS` çıktısından türetilmiştir. Tüm `42/42` koşuda hem üretilen JSON altın çıktıyla birebir eşleşmiş (`json_gold_ok = 42`) hem de sunucu tarafından uygulanmıştır (`server_applied = 42`).

---

## 6. Tartışma

### 6.1 Neden PTQ Ternary Başarısız Oldu ve QAT Gerekliydi?
Aynı `8k × 24` mimari üzerinde yapılan bit genişliği deneyi (`results/ptq_bits.csv`), kuantizasyon eşiğinin nerede kırıldığını net biçimde göstermektedir:
- **Hat A (`A2_v8k_L24`, satır 2-15):** FP32 taban (`test_draft` EM `0.9175`, `test_v3` EM `0.5964`) üzerine eğitimsiz `int8_row` PTQ uygulandığında sonuç FP32 ile neredeyse özdeş kalmış (`0.9223` / `0.5964`); `int4_g64` (`0.9029` / `0.5605`) ve `int4_row` (`0.9029` / `0.5022`) yalnızca küçük bir kalite kaybına yol açmıştır. Buna karşın aynı checkpoint'e eğitimsiz **ternary PTQ** (`t_row` ve `t_row_a8`) uygulandığında model hem `test_draft` hem `test_v3`'te **`0.0000` EM ve `0.0000` `json_valid`** değerine çökmüş (`answer_ce`: `0.0223 → 14.2473 / 15.0171` ve `0.1575 → 14.2612 / 15.0456`) `[results/ptq_bits.csv, satır 2-13]`.
- **Hat B (`B_v8k_L24`, satır 18-24 ve `B_v16k_L30`, satır 25-31; `ctx = 1024, stride = 512`):** `B_v8k_L24`'te `fp` `bpb = 1.1681` iken `int8_row` `1.1682` ile kayıpsız kalmış, `int4_g64` `1.2850` ve `int4_row` `1.4794` ile sınırlı artış göstermiş; buna karşılık ternary PTQ `t_row`'da **`6.9497`** ve `t_row_a8`'de **`7.0681`** `bpb`'ye fırlayarak anlamsız çıktı üretmiştir. Aynı örüntü `B_v16k_L30`'da da tekrarlanmıştır (`fp` `1.0161` → `int8_row` `1.0164` → `int4_g64` `1.1255` → `int4_row` `1.2903` → `t_row` `5.5828` / `t_row_a8` `5.6158`) `[results/ptq_bits.csv, satır 18-31]`.

Bunun temel nedeni, FP/distill edilmiş ağırlık dağılımının yalnızca 3 ayrık seviyeye (`{-s, 0, +s}`) aniden yuvarlanmasının çok büyük nicemleme gürültüsü yaratmasıdır; `absmean` altında ağırlıkların `0.3180` (`A2_v16k_L30`) ila `0.3181` (`base135` 16k) kadarı sıfıra düşmekte `[results/qat.csv, satır 3, 8]` ve kalan ağırlıkların yön/büyüklük dengesi geri dönüşsüz bozulmaktadır. **QAT** sırasında gölge FP32 ağırlıklar STE üzerinden gradyan alarak hem ağırlık işaretlerini hem de `int8` aktivasyon ölçeklemesine uyumu yeniden düzenler; böylece `ptq_bits.csv` üzerinde Hat A'da EM `0.0000`'dan v2 verisiyle `0.8689` / `0.3946`'ya (`QA_v8k_L24`, satır 14-15), v4 verisiyle `0.9563` / `0.8520`'ye (`QA4_v8k_L24_e16`, satır 16-17; Colab değerlendirmesinde `0.9515` / `0.8565` `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90, 92]`), Hat B `8k × 24`'te ise `bpb` `7.0681`'den `1.4467`'ye (`QB_v8k_L24`, satır 24) ve 1B kademeli QAT ile `1.253621`'e `[results/lineB_bpb_ctx1024.csv, satır 5]` geri getirilmiştir. QAT öğrenme oranı taraması (`results/qat_lr_probe.csv`) da QAT'ın optimizasyona duyarlı olduğunu doğrulamıştır: 200 adımda `lr=5e-4` (`0.4029` EM) hem `1e-4`'ten (`0.0825`) hem `1e-3`'ten (`0.1068`) ve tensör başı ölçekten (`0.3058`) açık ara üstündür `[results/qat_lr_probe.csv, satır 2-5]`.

### 6.2 Vocab ve Katman Ödünleşimleri
Model boyutunun `32 MiB` PSRAM + KV önbelleği bütçesine sığması, mimari seçimde belirleyici kısıttır:
- `16k × 30` ternary dosya `35.103` MiB ile zaten 32 MiB PSRAM'e hiç sığmamaktadır; `16k × 24` (`29.895` MiB) ağırlıkları sığdırsa da `seq_len=128` KV önbelleği (`4.5` MiB) eklendiğinde toplamda taşmaktadır (`fits_32MiB_total_128=False`) `[results/ternary_size.csv, satır 2-3]`.
- `8k × 24` (`25.364` MiB) ve `16k × 20` (`26.423` MiB) ise `seq_len=128` ile PSRAM'e sığan başlıca adaylardır (`fits_32MiB_total_128=True`) `[results/ternary_size.csv, satır 4, 6]`.
- Kalite açısından `v4` testlerinde `QA4_v16k_L24` (`0.8610` `test_v3` EM) ve `QA4_v8k_L24_e16` (`0.8565` `test_v3` EM) çok yakın sonuçlar verirken `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 66, 90]`, `8k × 24` daha küçük dosya boyutu ve Wi-Fi/demo ağ tamponlarıyla birlikte dahi PSRAM'e rahatça sığması (`load_ok=True`) nedeniyle nihai kart adayı seçilmiştir `[results/esp_mem_budget.csv, satır 15]`.
- Hat B'de ise katman sayısı düşüşü (`L30 → L24 → L20`) ve vocab küçülmesi (`16k → 8k`) `bpb`'yi kademeli artırırken PC hızını yükseltmektedir (`16k×30` `48.31` tok/s → `8k×24` `67.96` tok/s → `8k×20` `79.25` tok/s) `[results/main_table_B_sub.csv, satır 3-5; results/ternary_c_speed.csv, satır 3, 5, 8]`.

### 6.3 Hat B: Uzun Kademeli QAT, Ternary Bedeli ve Kalite Sınırları
Tüm Hat B adaylarının ortak **`ctx = 1024, stride = 512`** protokolündeki ölçümleri (`results/lineB_bpb_ctx1024.csv`), ternary kuantizasyonun genel dil modellemedeki bedelini ve eğitim süresinin etkisini açıkça ortaya koymaktadır:
- **Uzun Kademeli QAT Kazancı:** `8k × 24` mimarisinde 1B token kademeli QAT (`QB_v8k_L24_1B_ramp_ctx1024`, `bpb = 1.253621`, satır 5), eski QAT koşusuna (`QB_v8k_L24_old_ctx1024`, `bpb = 1.446729`, satır 2; ana tabloda "eski, 300M token" etiketiyle, `results/qat_queue.csv` satır 11'de `100007936` token kayıtlı) kıyasla `bpb`'yi belirgin biçimde düşürmüştür `[results/lineB_bpb_ctx1024.csv, satır 2, 5]`.
- **FP Distill'e Göre Ternary Bedeli:** İlk QAT koşularında her 6 mimaride FP distill'den ternary QAT'a geçiş belirgin bir `bpb` artışı yaratmıştır (`16k×30`: `1.016088 → 1.340099`, `16k×24`: `1.096337 → 1.388535`, `8k×30`: `1.085572 → 1.413087`, `8k×24`: `1.168405 → 1.446729`, `16k×20`: `1.181277 → 1.431177`, `8k×20`: `1.250550 → 1.481030`) `[results/lineB_bpb_ctx1024.csv, satır 2, 4, 6-15]`. Buna karşılık 1B kademeli QAT, `8k × 24` modelde ternary bedelini büyük ölçüde daraltarak FP distill (`1.168405`) ile 1B ternary (`1.253621`) arasındaki açığı oldukça küçültmüştür (orijinal `base135` tabanı `0.915076`) `[results/lineB_bpb_ctx1024.csv, satır 3-5]`.

Bununla birlikte `1.253621` `bpb` değerine rağmen `[results/lineB_bpb_ctx1024.csv, satır 5]`, `8k × 24` ternary temel modelin `results/lineB_samples.txt` çıktıları belirgin niteliksel sınırlar göstermektedir:
1. **Tekrar Döngüleri (Repetition Loops):** Greedy decoding altında model aynı cümleyi art arda tekrarlama eğilimindedir (ör. *"The Roman Empire was a great power that had a great impact on the world."*, *"The process of photosynthesis is called photosynthesis."*).
2. **Olgusal Hatalar (Hallucinations):** Sıkıştırılmış `89681472` parametreli `[results/lineB_bpb_ctx1024.csv, satır 5]` ve 1.58-bit gövdeli modelde ansiklopedik doğruluk zayıflamıştır (ör. *"The capital of France is the capital of the United Kingdom."*, *"The largest planet in the solar system is the Sun."*, *"Albert Einstein was born in 1890 in the United States."*).
3. **Bağlam Penceresi Sınırı:** Model `seq_len = 1024` ile eğitildiği için `ctx = 1024` protokolünde `1.253621` `bpb` verirken, `ctx = 2048` gibi eğitim dışı uzun bağlamlarda RoPE/uzun bağlam genellemesi bozulmaktadır (`{{TODO: QB_v8k_L24_1B_ramp için ctx=2048 bpb CSV satırı (results/qat_bpb.csv içinde kayıtlı değil)}}`). Bu bulgular, ternary 135M ölçeğindeki sıkıştırmanın açık uçlu ansiklopedik metin üretimi yerine Hat A gibi **dar alanlı ve şema kısıtlı görevlerde** çok daha güvenilir sonuç verdiğini göstermektedir.

### 6.4 Uçtan Uca Süre Dağılımı: Model Üretimi vs Wi-Fi / HTTP
`results/e2e_latency.csv` (`14` komut × `3` tekrar = `42` ölçüm; `42/42` `json_gold_ok` ve `42/42` `server_applied`) uçtan uca gecikmenin bileşenlerini net biçimde ayırmaktadır `[results/e2e_latency.csv, satır 44-46]`:
- Medyan toplam süre (`total_ms`, Enter → sunucu alış) **`10131.25` ms** (min `5702.0`, max `14434.6`), yanıtın karta dönüşü dahil (`to_reply_ms`) **`10216.75` ms** (min `5962.7`, max `14483.3`) olmuştur.
- Bu sürenin neredeyse tamamı kart üzerindeki LLM çıkarımına aittir: **`gen_ms` medyan `10064.75` ms** (min `5637.9`, max `14243.8`), bunun dağılımı `prefill_ms` medyan `4115.75` ms ve `decode_ms` medyan `6260.3` ms şeklindedir (`tok_s` medyan `2.94` tok/s).
- Buna karşılık seri aktarım (`serial_to_start_ms` medyan `29.0` ms) ve yerel Wi-Fi ağı üzerinden HTTP POST iletişimi (`post_up_ms` medyan `48.9` ms, `post_down_ms` medyan `165.8` ms, `post_rtt_ms` medyan `255.9` ms, min `77.9`, max `382.1`) toplam süre içinde ihmal edilebilir bir paya sahiptir. Bu sonuç, ESP32-P4 + ESP32-C6 yerel Wi-Fi mimarisinin darboğaz olmadığını; uçtan uca tepki süresini kısaltmak için doğrudan cihaz üstü prefill ve decode hızının iyileştirilmesi gerektiğini kanıtlamaktadır.

### 6.5 Kart/PC Bit-Bit Eşleşme, Deterministik Matematik ve Denetim Düzeltmeleri
Gömülü cihazda model doğruluğunu güvence altına almak için kart çıktılarının PC referans motoruyla (`runt.exe`) birebir eşleşmesi zorunlu bir doğrulama kapısı olarak uygulanmıştır:
- Hat B serbest metin testinde başlangıçta `6/12` eşleşme alınması (`serial_20261127_000906.log`, `[results/esp_compare.csv, satır 122-133]`), ESP-IDF `newlib` ile PC `mingw` `libm` kütüphanelerindeki `expf`/`sinf`/`cosf`/`powf` fonksiyonlarının son bit (ULP) farklarından kaynaklanmıştır. Gramer maskesi olmayan serbest metinde en olası iki token'ın logit farkı çok küçük olduğunda, 1 ULP sapma argmax seçimini değiştirip sonraki tüm token'ları ayrıştırmaktadır.
- Commit `b985e8e` ile `firmware/llm_p4/main/llm_math.h` yazılarak hem `llm.c` hem `runt.c` aynı deterministik temel IEEE kayan nokta uygulamasına geçirilmiş; böylece kart üzerinde Hat B **`12/12`** (`serial_20261127_003449.log`, medyan `2.904` tok/s, satır 134-145) ve Hat A v4 **`40/40`** (`serial_20261127_004659.log`, medyan `2.902` tok/s, satır 146-185) tam eşleşme elde edilmiştir `[results/esp_compare.csv]`.
- İki bağımsız kod denetiminin (opus ve Gemini Neon) ardından commit `95c9d55` ile kalan sayısal/güvenlik riskleri kapatılmıştır: ESP32-P4'te `double` işlemlerinin ROM `rvfplib` yerine IEEE `libgcc` ile yürütülmesi, `STRICT_FP` kapalıysa derleme zamanı `#error` zorunlu kılınması, `Makefile`'da `-ffp-contract=off` bayrağının ezilememesi, `llm_math.h`'da NaN ve büyük giriş UB koruması, geçersiz `rope_theta` reddi ve etkileşimli modda gramerin otomatik seçilmesi. Düzeltmeler sonrasında tüm PC eşleşme testleri (`2080/2080`, `360/360`, `40010/40010`) ve kart testi (`serial_20261203_155105.log`, **`40/40` eşleşme**, medyan `2.885` tok/s, min `2.838`, max `2.929` `[results/esp_compare.csv, satır 186-225]`) tam başarıyla doğrulanmıştır.

### 6.6 MQTT Yerine HTTP Seçimi
Başlangıç planında (`PLAN.md` Hafta 12) MQTT düşünülmüş olsa da uygulamada **HTTP (`POST /api/command`)** tercih edilmiştir. Bunun başlıca nedenleri şunlardır:
1. **Doğrudan İstek–Yanıt Semantiği:** Kullanıcı bir komut verdiğinde yalnızca durumu değiştirmek değil, sunucudan sesli/metinsel geri bildirim (`{"ok":true,"reply":"..."}` — örneğin eksik slot sorusu veya onay cevabı) almak gerekir; HTTP `POST` tek gidiş-dönüşte bu cevabı doğal olarak döndürür.
2. **Altyapı Sadeliği ve Çevrimdışı Bağımsızlık:** MQTT ayrı bir broker (ör. Mosquitto) kurulumu ve yönetimi gerektirirken, standart Python kütüphanesiyle yazılan `ThreadingHTTPServer` sıfır dış bağımlılıkla hem ESP32-P4'ün `POST /api/command` çağrılarını hem de tarayıcıdaki 3B demo istemcisinin (`GET /` ve SSE `GET /api/events`) tek süreçten yönetilmesini sağlamıştır.
3. **Gömülü İstemci Maliyeti:** ESP-IDF içinde standart `esp_http_client` tek seferlik kısa gövdeli JSON gönderimi için hafif ve kararlıdır; kalıcı MQTT bağlantı/keepalive yüküne ihtiyaç duyulmaz.

---

## 7. Sınırlılıklar ve Gelecek İş

- **Donanım Hızı ve Uçtan Uca Gecikme:** PIE SIMD ve 2 çekirdekle ulaşılan `2.902` tok/s (`serial_20261127_004659.log`) / denetim sonrası `2.885` tok/s (`serial_20261203_155105.log`) `[results/esp_compare.csv]` ve Wi-Fi demo koşusundaki `2.94` tok/s hızı, uçtan uca medyan **`10131.25` ms** (`gen_ms = 10064.75` ms, `post_rtt_ms = 255.9` ms) gecikmeye karşılık gelmektedir `[results/e2e_latency.csv, satır 44]`. Etkileşimli gerçek zamanlı sesli asistan için bu bekleme süresini düşürmek amacıyla daha agresif katman budama, 4-bit/ternary hibrit veya PIE çekirdeğinde önbellek/döngü optimizasyonu gereklidir.
- **Bağlam Uzunluğu:** PSRAM'in (`32 MiB`) büyük kısmı `25.364` MiB'lık model ağırlıklarıyla dolduğundan `seq_len = 128` sınırı konmuştur `[results/esp_mem_budget.csv, satır 9]`; bu değer akıllı ev komutları için yeterli olsa da uzun çok-turlu sohbetler için yetersizdir.
- **Süreklilik ve Görülmemiş Değerler:** v4 verisi `test_v3` EM'ini `0.3946`'dan `0.8565`'e çıkarsa da `[results/task_eval.csv, satır 92; results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90]`, serbest metin alanlarında (`text`, `label`) eğitimde hiç görülmemiş kelimelerin kopyalanması hâlâ en zor alt kümedir.
- **Gelecek İş:**
  1. `QB_v8k_L24_1B_ramp` için `ctx=2048` `bpb` karşılaştırmasının (ve diğer Hat B adaylarında uzun kademeli QAT koşularının) CSV'ye işlenmesi,
  2. PIE SIMD çekirdeği ve bellek erişim düzeninde ek hız optimizasyonları ile uçtan uca `gen_ms` süresinin düşürülmesi,
  3. Cihaz üstü uyandırma kelimesi (ESP-SR WakeNet) ve yerel mikrofon/hoparlör (ASR+TTS) entegrasyonu.

---

## 8. Sonuç

Bu projede, orijinal olarak `256.634` MiB (FP16) boyutundaki `SmolLM2-135M-Instruct` modeli, vocab küçültme (`49152 → 8192`), BI katman budama (`30 → 24`), yeniden normalize edilmiş bilgi damıtma ve ternary QAT (`2 bit/trit` gövde + `int8` gömme) yöntemlerinin birleştirilmesiyle **`25.364` MiB** boyutuna indirilmiştir `[results/memory_budget.csv, satır 2; results/ternary_size.csv, satır 6]`. Geliştirilen veri v4 boru hattıyla `QA4_v8k_L24_e16` modeli held-out `test_v3` kümesinde **`0.8565` EM** (`0.9641` intent doğruluğu, `0.9129` slot F1) elde etmiş; bayt DFA tabanlı kısıtlı çözümleme ile tüm testlerde **`1.0000` `schema_valid`** garanti altına alınmıştır `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90-91]`. Model, ESP32-P4 donanımında PIE SIMD, 2 çekirdek, sabit önek KV önbelleği, deterministik `llm_math.h` ve iki bağımsız denetim sonrası sayısal düzeltmeler sayesinde PC referansıyla Hat A'da **`40/40`** (medyan `2.902` tok/s ve denetim sonrası `2.885` tok/s) ve Hat B'de **`12/12`** (medyan `2.904` tok/s) birebir eşleşerek internetsiz çalıştırılmış `[results/esp_compare.csv]`; Wi-Fi + HTTP + Three.js 3B akıllı ev demosuyla `42/42` doğru JSON ve medyan `10131.25` ms toplam gecikmeyle (`gen_ms = 10064.75` ms, `post_rtt_ms = 255.9` ms) uçtan uca doğrulanmıştır `[results/e2e_latency.csv, satır 44]`.

---

## 9. Kaynakça

1. Ma, S., Wang, H., Ma, L., Wang, L., Wang, W., Huang, S., Dong, L., Wang, R., Xue, J., & Wei, F. (2024). *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*. arXiv:2402.17764. `{{KAYNAK?}}`
2. Karpathy, A. (2023). *llama2.c: Inference Llama 2 in one file of pure C*. GitHub repository. `{{KAYNAK?}}`
3. Hinton, G., Vinyals, O., & Dean, J. (2015). *Distilling the Knowledge in a Neural Network*. arXiv:1503.02531. `{{KAYNAK?}}`
4. Men, X., Xu, M., Zhang, Q., Wang, B., Lin, H., Lu, Y., Han, X., & Chen, W. (2024). *ShortGPT: Layers in Large Language Models are More Redundant Than You Expect*. arXiv:2403.03853. `{{KAYNAK?}}`
5. Allal, L. B., Lozhkov, A., Bakouch, E., Blázquez, G. M., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Lajarín, A. P., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Fourrier, C., Burtenshaw, B., Larcher, H., Zhao, H., Zakka, C., Morlon, M., Raffel, C., von Werra, L., & Wolf, T. (2025). *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model*. arXiv:2502.02737. `{{KAYNAK?}}`
6. Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models*. arXiv:2307.09702. `{{KAYNAK?}}`
7. Geng, S., Josifoski, M., Peyrard, M., & West, R. (2023). *Grammar-Constrained Decoding for Structured NLP Tasks without Finetuning*. EMNLP 2023. `{{KAYNAK?}}`

---

## 10. Sunum İskeleti (15 Slayt)

1. **Başlık ve Problem Tanımı**
   - Mikrodenetleyicide internetsiz LLM çalıştırma hedefi: SmolLM2-135M → ESP32-P4.
   - `256.634` MiB FP16 modelin `[results/memory_budget.csv, satır 2]` `32 MiB` PSRAM'e `[results/esp_mem_budget.csv, satır 9]` sığdırılması ve yerel akıllı ev asistanı görevi.
2. **Proje Mimarisi: İki Hatlı Yaklaşım**
   - Hat A (Komut → JSON, akıllı ev kontrolü) ve Hat B (Base metin, genel dil kalitesi/bpb).
   - Öğretmen (`SmolLM2-360M`) → sıkıştırılmış öğrenci (`SmolLM2-135M`) boru hattı özeti.
3. **Veri Kümeleri ve Sızıntısız Değerlendirme**
   - v2 (`7378` train `[results/data_stats_v2.csv, satır 9]`) → v4 (`21404` train, geniş slot sözlükleri, `16` üslup, gürültü artırımı `[results/v4_colab/data_stats_v4.csv]`).
   - `dev_v3` (`n = 200`, seçim) vs `test_v3` (`n = 223`, `exact_dups = 0`, kalıcı held-out `[results/testset_v3_leakage.csv, satır 225]`).
4. **Sözlük (Vocab) Küçültme: `49152 → 8k / 16k`**
   - Byte-level BPE'de ebeveyn kapanışı (closure) ve şema/sohbet token'larının korunması.
   - `0.0` logit farkıyla `[results/vocab.csv, logit_bit_exact=True]` gömme boyutunun `56623104` bayttan (`49152` vocab FP16 `[results/memory_budget.csv, satır 2]`) `4.516` MiB (`8192` vocab `int8` `[results/vocab.csv, satır 4]`) düzeyine düşürülmesi.
5. **Block Influence (BI) ile Katman Budama**
   - ShortGPT metriğiyle en düşük BI'lı orta katmanların belirlenmesi (`30 → 24`: Hat A `5, 12, 13, 14, 15, 17`; Hat B `12..17` `[results/pruning.csv, satır 3, 9]`).
   - Budama sonrası düşüşün (`0.4612` EM `[results/task_eval.csv, satır 42]`) distillation ile geri kazanılması (`0.9126` v2 `test_draft` `[satır 38]` / `0.9148` v4 `test_v3` `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 29]`).
6. **Vocab Uyumlu Bilgi Damıtma (Distillation)**
   - $\alpha \cdot T^2 \cdot \mathrm{KL} + (1 - \alpha) \cdot \mathrm{CE}$ kaybı ve öğretmen logit'lerinin öğrenci sözlüğüne yeniden normalizasyonu.
   - Öğrenci tokenizer'ı + `new2old` ile token-token hizalama ve 12 GB GPU için parça kontrol noktası.
7. **PTQ vs QAT: Neden Ternary QAT Gerekli?**
   - Aynı `8k × 24` modelde eğitimsiz PTQ karşılaştırması (`results/ptq_bits.csv`, satır 2-24):
     - Hat A (`A2_v8k_L24`, `test_draft` / `test_v3` EM): `fp` `0.9175` / `0.5964` → `int8_row` `0.9223` / `0.5964` (kayıpsız) → `int4_g64` `0.9029` / `0.5605` (küçük kayıp) → `t_row` & `t_row_a8` **`0.0000` / `0.0000`** (tam çöküş).
     - Hat B (`B_v8k_L24`, `ctx = 1024, stride = 512` `bpb`): `fp` `1.1681` → `int8_row` `1.1682` → `int4_g64` `1.2850` → `int4_row` `1.4794` → `t_row` `6.9497` / `t_row_a8` **`7.0681`** (tam çöküş).
   - `absmean` + STE + gölge FP32 ağırlıklar + `int8` aktivasyon ile QAT geri kazanımı: Hat A v4 `QA4_v8k_L24_e16` `test_v3` EM **`0.8565`** (`ptq_bits.csv`: `0.8520`), Hat B `QB_v8k_L24` `1.4467` ve 1B ramp **`1.253621`** `[results/lineB_bpb_ctx1024.csv, satır 5]`.
8. **Dışa Aktarma Formatı (llama2.c v3 / v4) ve Bellek Bütçesi**
   - Gövdede 2 bit/trit paketleme (4 trit/bayt) + satır ölçeği, `int8` gömme, RoPE ters permütasyonu.
   - `256.634` MiB → **`25.364` MiB** `[results/ternary_size.csv, satır 6]`; `32 MiB` PSRAM'de `seq_len = 128` (`4.500` MiB KV) + ağ rezervi (`1048576` bayt) ile `load_ok = True` `[results/esp_mem_budget.csv, satır 15]`.
9. **ESP32-P4 Çıkarım Motoru ve Hızlandırma**
   - 16 MiB mmap sınırının (`14614528` bayt) PSRAM tam kopya ile aşılması `[results/esp_mem_budget.csv, satır 9]`.
   - LUT4 → TMAC (`1.561` tok/s) → önek KV önbelleği (`1.7695` tok/s) → PIE SIMD + 2 çekirdek (`2.834` → `2.902` tok/s; denetim sonrası `2.885` tok/s) `[results/esp_compare.csv]`.
10. **PC ↔ Kart Bit-Bit Eşleşme, Deterministik Matematik ve Kod Denetimleri**
    - `newlib` vs `mingw` `libm` (`expf/sinf/cosf/powf`) ULP farkının Hat B'de ayrışmaya yol açması (`6/12` `[results/esp_compare.csv, satır 122-133]`).
    - `llm_math.h` (commit `b985e8e`) ile Hat A `40/40` ve Hat B `12/12` tam eşleşme; iki bağımsız denetim (opus + Gemini Neon, commit `95c9d55`: IEEE `libgcc`, `STRICT_FP` `#error`, UB korumaları) sonrası kartta yeniden **`40/40`** doğrulama (`2.885` tok/s) `[results/esp_compare.csv, satır 134-225]`.
11. **Kısıtlı Çözümleme: Bayt DFA JSON Grameri**
    - `train/schema.py` kurallarından `1970` durumlu (`175.4` KiB) deterministik bayt otomatı `[results/constrained_timing.csv, satır 6]`.
    - Tüm modellerde `schema_valid = 1.0000` garantisi; `QA4_v8k_L24_e16` `test_draft` EM `0.9515 → 0.9612`, `test_v3` EM `0.8565 → 0.8520` `[results/v4_colab/lineA_v4_task_eval_v4.csv, satır 90-93]`.
12. **Hat A Ana Sonuçları (v4 Sıkıştırma Yolculuğu)**
    - `test_v3` (`n = 223`) EM: SFT 360M `0.9327` / SFT 135M `0.9058` → distill `A4_v8k_L24` `0.9148` → ternary QAT `QA4_v8k_L24_e16` `0.8565` → gramerli `0.8520` (`schema_valid = 1.0000`) `[results/v4_colab/lineA_v4_task_eval_v4.csv]`.
    - v2 (`0.3946`) → v4 (`0.8565`) veri genişletmesinin görülmemiş slot değerlerindeki büyük kazanımı.
13. **Hat B Hız–Kalite Eğrisi (`ctx = 1024, stride = 512`)**
    - Tüm 6 `vocab × katman` adayı (`results/lineB_bpb_ctx1024.csv`, `results/main_table_B_sub.csv`):
      - Boyut / PC hızı: `16k×30` `35.10` MiB (`48.31` tok/s) → `8k×24` `25.36` MiB (`67.96` tok/s) → `8k×20` `21.89` MiB (`79.25` tok/s).
      - Kalite (`bpb`, `ctx 1024`): `base135` `0.915076` → `distill_B_v8k_L24` `1.168405` → ilk QAT `1.446729` → 1B kademeli QAT **`1.253621`** (kartta `12/12`, `2.904` tok/s).
    - Protokol farkı (`ctx 1024, stride 512` vs `ctx 2048, stride 1024`) ve açık uçlu üretim sınırları (tekrar, olgusal hata).
14. **Uçtan Uca Süre Ölçümü ve 3B Akıllı Ev Demosu**
    - Mimari: ESP32-P4 + ESP32-C6 (`esp_hosted`) → HTTP `POST /api/command` → Python sunucu + SSE + Three.js 3B ev (MQTT yerine HTTP seçimi).
    - Gerçek kart ölçümü (`results/e2e_latency.csv`, `14` komut × `3` = `42/42` doğru JSON, satır 44-46):
      - Medyan toplam (`total_ms`): **`10131.25` ms** (min `5702.0`, max `14434.6`); `to_reply_ms` `10216.75` ms.
      - Bileşenler: model üretimi `gen_ms` **`10064.75` ms** (`prefill` `4115.75` + `decode` `6260.3`, medyan `2.94` tok/s), seri `29.0` ms, Wi-Fi `post_rtt_ms` **`255.9` ms** (`post_up` `48.9` + `post_down` `165.8`).
      - Sonuç: sürenin neredeyse tamamı model üretimi; Wi-Fi ağ yükü ihmal edilebilir.
15. **Sınırlılıklar, Gelecek İş ve Sonuç**
    - `2.885–2.94` tok/s hız (medyan `10131.25` ms toplam gecikme `[results/e2e_latency.csv, satır 44]`) ve `seq_len = 128` sınırı `[results/esp_mem_budget.csv, satır 9]`; gelecek iş olarak PIE/bellek hız optimizasyonu, 1B ramp `ctx=2048` CSV ölçümü ve cihaz üstü ses (WakeNet + ASR/TTS).
    - İnternetsiz mikrodenetleyicide çalışan, PC ile bit-bit doğrulanmış tam sıkıştırma ve demo hattının özeti.
