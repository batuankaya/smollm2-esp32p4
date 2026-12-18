# 3. MATERYAL VE YÖNTEM

## 3.1 Genel Yaklaşım

Sıkıştırma hattının genel akışı Şekil 3.1'de verilmiştir. Hat, orijinal modelden başlar ve kart üzerinde çalışan, gramerle kısıtlanmış çıkarım motoruyla biter. Her adımın çıktısı bir sonraki adımın girdisidir. Her adımdan sonra kalite yeniden ölçülmüştür.

![Şekil 3.1. Sıkıştırma ve dağıtım hattı. Turuncu kutular başlangıç ve hedefi, mavi kutular sıkıştırma adımlarını gösterir. Boyut etiketleri memory_budget.csv ve ternary_size.csv dosyalarından okunmuştur.](figures/sekil_3_1_hat.png)

İki hattın başlangıç ve öğretmen modelleri şunlardır:

- **Hat A:** Öğrenci `HuggingFaceTB/SmolLM2-135M-Instruct` (134515008 parametre), öğretmen `HuggingFaceTB/SmolLM2-360M-Instruct` (361821120 parametre). Öğrenci ve öğretmen, komut verisiyle ayrı ayrı ince ayarlanmıştır.
- **Hat B:** Öğrenci `HuggingFaceTB/SmolLM2-135M` (134515008 parametre), öğretmen `HuggingFaceTB/SmolLM2-360M` (361821120 parametre; 32 katman, gizli boyut 960, ara boyut 2560, 15 dikkat başlığı, 5 KV başlığı, 49152 sözlük). SFT yapılmaz. Model genel İngilizce metin tamamlama üzerinde sıkıştırılır.

## 3.2 Veri Kümeleri, Şema ve Sızıntı Denetimi

### 3.2.1 Görev şeması

Hat A'da dokuz niyet tanımlanmıştır: `set_alarm`, `set_timer`, `cancel`, `light`, `thermostat`, `media`, `reminder`, `weather` ve `unknown`. Her niyetin slot sırası sabittir. Zorunlu slotlar için bir `missing` listesi ve her slot için değer aralıkları makine tarafından okunabilir biçimde (`train/schema.py`) tanımlanmıştır. Örneğin "set an alarm for 7 am" cümlesinin kanonik çıktısı `{"intent":"set_alarm","slots":{"time":"07:00"}}` biçimindedir.

### 3.2.2 Eğitim verisi sürümleri

Eğitim verisi üç sürümde geliştirilmiştir (Tablo 3.1).

**Tablo 3.1.** Hat A eğitim verisi sürümleri.

| Sürüm | Üretim yöntemi | Eğitim | Doğrulama | Not |
|---|---|---|---|---|
| v1 | Yerel `qwen3:14b` ile 8400 taslak; kural ve hakem filtresi | 5847 | 308 | 6155 örnek korunmuş |
| v2 | Süre ifadelerinin bileşenlere ayrılması, kural tabanlı temizlik, hedefli ek üretim | 7378 | 388 | Sözlük dar: 21 oda, 30 konum, 47 hatırlatma metni, 12 renk |
| v4 | Colab'da `qwen3:14b`; geniş slot sözlükleri ve 16 üslup ekseni, 14000 yeni örnek, 2623 gürültü artırımı; temizlenmiş v2 ile birleştirme | 21404 | 988 | 151 oda, 219 konum, 208 hatırlatma metni, 67 renk, 237 etiket, 280 medya sorgusu |

*Kaynak:* `results/data_stats.csv`, `results/data_stats_v2.csv`, `results/v4_colab/data_stats_v4.csv`.

v4 sürümünün üretilme nedeni şudur: v2 verisiyle eğitilen modeller, eğitimde görülmemiş slot değerlerinde (yeni oda adları, hatırlatma metinleri) belirgin biçimde başarısız oluyordu (Bölüm 5.4). v4'te slot sözlükleri genişletilmiş, üslup çeşitliliği artırılmıştır.

### 3.2.3 Test kümeleri ve seçim disiplini

Üç değerlendirme kümesi kullanılmıştır:

- **test_draft (n = 206):** Geliştirme sırasında hızlı kontrol için kullanılan küme.
- **dev_v3 (n = 200):** v4 hattında SFT, damıtma ve QAT aşamalarında erken durdurma ve en iyi checkpoint seçimi için kullanılan geliştirme kümesi.
- **test_v3 (n = 223):** Eğitimde, sözlük seçiminde ve budama kalibrasyonunda kullanılmayan kalıcı held-out küme. Kontrol noktası seçimi dev_v3 ile yapılmıştır (`hparams_final.csv`, satır 2; `lineA_v4_qat_queue_v4.csv`, satır 7). Ancak test_v3 yöntem geliştirme sırasında görülmüştür: v2 modelinin test_v3 hata analizi v4 veri tasarımına geri bildirim vermiştir (Bölüm 5.4).

Bu nedenle test_v3 bu tezde "yöntem geliştirmede görülmüş bir değerlendirme kümesi" olarak ele alınmalıdır; bağımsız genelleme iddiası için yeni ve dondurulmuş bir test kümesi gerekir. Ara adayların test_v3 sonuçları da tablolarda görünmektedir; uzatma kararının bu sonuçlara bakılarak verilip verilmediği kayıtlardan doğrulanamamıştır (Bölüm 7.2).

Sızıntı denetiminde test_v3 ile v2 eğitim/doğrulama kümeleri ve test_draft arasında tam eşleşme sayısı 0 bulunmuştur. 5-gram ve token benzerliği 0.8'i aşan çift de bulunmamıştır. Final modelin eğitildiği v4 verisi oluşturulurken 629 referans metne karşı sızıntı filtresi uygulanmıştır. Bu filtreyle yeni üretimden 28 tam ve 9 yakın eşleşme, v2 eğitim verisinden de 6 yakın eşleşme çıkarılmıştır.

## 3.3 Denetimli İnce Ayar (SFT)

Hat A'da hem öğrenci hem öğretmen ChatML sohbet şablonuyla ince ayarlanmıştır:

```
<|im_start|>system\nConvert the command to JSON.<|im_end|>\n
<|im_start|>user\n{cümle}<|im_end|>\n<|im_start|>assistant\n
```

Kayıp maskelemede sistem öneki ve kullanıcı cümlesi `-100` ile maskelenmiştir. Çapraz entropi yalnızca JSON cevabı ve durdurma tokenı `<|im_end|>` üzerinde hesaplanır. Böylece model girdiyi tekrar etmeyi değil, yalnızca cevabı üretmeyi öğrenir. Eğitimde FP32 ana ağırlıklar üzerinde `bf16` autocast, AdamW, kosinüs öğrenme oranı çizelgesi ve sabır (patience) tabanlı erken durdurma kullanılmıştır.

## 3.4 Sözlük Küçültme (49152 → 16384 / 8192)

SmolLM2'de gömme matrisi `lm_head` ile ağırlık paylaşır ve toplam parametrenin önemli bir kısmını oluşturur. 49152 sözlüklü, 30 katmanlı modelin FP16 boyutu 256.634 MiB'tır. Bunun 56623104 baytı yalnızca gömme matrisine aittir. Sözlük dört adımda küçültülmüştür:

1. **Zorunlu tokenlar:** 17 özel token (`<|endoftext|>`, `<|im_start|>`, `<|im_end|>` vb.), 235 temel bayt tokenı, sohbet şablonu tokenları ve şema ile eğitim JSON'larında geçen tüm tokenlar önce korunur. v2 SFT koşularında bunlar 102 şema ve 343 görev JSON tokenıdır. Kapanışla birlikte toplam 1129 zorunlu token korunmuştur.
2. **Frekans seçimi:** Kalan bütçe, Hat A'da görev ve genel metin karışımının frekanslarıyla doldurulur (görev ağırlığı 0.5). Hat B'de yalnızca genel metin frekansları kullanılır: WikiText-2 train, Cosmopedia-v2 ve FineWeb-Edu (görev ağırlığı 0.0).
3. **Ebeveyn kapanışı:** BPE birleştirme ağacında korunan her tokenın iki ebeveyni de özyinelemeli olarak korunur. Böylece sözlükte tokenizer'ın hiç ulaşamayacağı "ölü" satır kalmaz. Çıkarılan tokenları içeren metinler daha kısa alt parçalara bölünür.
4. **Yeniden indeksleme:** Korunan tokenlar orijinal ID sırasıyla 0..N−1 aralığına eşlenir (`new2old` ve `old2new` haritaları). Yeni gömme matrisi eski satırların bir alt kümesidir. Bu nedenle küçültme anında, korunan tokenlar üzerindeki logit'ler orijinal modelle bit düzeyinde aynıdır (en büyük mutlak fark 0.0).

Görev JSON çıktılarının orijinal tokenizasyonla birebir aynı tokenlara bölünme oranı şöyledir: Hat A'da 16k için 206/206 ve 8k için 203/206, Hat B'de 16k için 204/206 ve 8k için 202/206. Genel İngilizce metinde (WikiText-2 test) bayt başına token sayısı 16k'da %10.572 (Hat A) / %10.37 (Hat B), 8k'da %22.557 (Hat A) / %22.233 (Hat B) artmıştır.

Küçültme sonunda 30 katmanlı modelin parametresi 16384 sözlükte 115640640'a, 8192 sözlükte 110922048'e iner. Dışa aktarım biçimi gömme matrisinde satır başına bir FP32 ölçek (4 bayt) sakladığı için gerçek int8 gömme boyutu 16384 sözlükte 9502720 bayt (9.0625 MiB), 8192 sözlükte 4751360 bayttır (4.531 MiB).

## 3.5 Block Influence ile Katman Budama

Katman sayısı 30'dan 24'e (k = 6), 20'ye (k = 10) veya 15'e (k = 15) indirilmiştir. Katmanların önemi ShortGPT'deki Block Influence ölçütüyle hesaplanmıştır:

```denklem
BI_i = 1 − E_token[ cos(h_in,i , h_out,i) ]        (3.1)
```

Bir bloğun giriş ve çıkış gizli durumları arasındaki kosinüs benzerliği 1'e yakınsa (BI küçükse), blok temsili neredeyse değiştirmiyor demektir. Böyle bir bloğu budamanın maliyeti düşüktür. Kalibrasyon Hat A'da sohbet şablonlu komut eğitim verisinin 13170 tokenı (v2 zincirindeki 8k sözlüklü model, `checkpoints/pruned/v8192_smol135v2_L24/prune_meta.json`), Hat B'de WikiText-2 eğitim kesitinin 32768 tokenı üzerinde yapılmıştır.

En düşük BI değerleri orta katmanlarda çıkmıştır. k = 6 budamada Hat A'nın v2 8k modelinde 12–17. katmanlar (`bi_scores.csv`, satır 92–121), Hat B'de 12–17. katmanlar seçilmiştir. 49k sözlüklü ilk denemede (`bi_scores.csv`, satır 2–31; 13116 token) ise 5, 12, 13, 14, 15 ve 17. katmanlar çıkmıştı. Final v4 zincirinin budama kaydı sonuç dosyalarında bulunmadığından v4'te silinen katmanlar doğrulanamamıştır. Karşılaştırma için son katmanları silme stratejisi de denenmiştir.

## 3.6 Sözlüğe Uyumlu Bilgi Damıtma

Sözlük küçültme ve budama sonrasında kaybedilen kalite, 360M öğretmenden damıtma ile geri kazanılmıştır. Kayıp fonksiyonu şöyledir:

```denklem
L = α · T² · KL( p_öğretmen^T ‖ p_öğrenci^T ) + (1 − α) · CE(öğrenci, etiket)        (3.2)
```

Varsayılan değerler α = 0.5 ve T = 2.0'dır. Karşılaştırma için Hat B'de α = 0.0 ile yalnızca CE kullanan bir ablasyon (`B_v16k_L24_CEonly`) da eğitilmiştir. Yöntemin üç ayrıntısı önemlidir:

- **Öğretmen dağılımının yeniden normalize edilmesi:** Öğretmenin 49152 boyutlu çıkış katmanından yalnızca öğrencide korunan N tokena karşılık gelen satırlar (`W_T[new2old]`) seçilir. softmax(z_T / T) bu N token üzerinde hesaplanır. Böylece silinen tokenların olasılık kütlesi atılır ve öğretmen dağılımı öğrencinin sözlüğü üzerinde geçerli bir olasılık dağılımına dönüşür.
- **Token hizalama:** Küçük sözlük aynı metni daha fazla parçaya bölebilir. Bu nedenle metin önce öğrenci tokenizer'ı ile bölünür (`ids_S`). Öğretmene `ids_T = new2old[ids_S]` verilir. Böylece iki model her adımda birebir aynı bağlamı ve aynı sonraki token hedefini görür.
- **Bellek verimliliği:** Eğitimin 12 GB GPU'ya sığması için öğretmen `bf16` ve gradyansız çalıştırılmıştır. Öğrenci logit'leri yalnızca kayıp hesaplanan konumlarda, parçalar (chunk) hâlinde ve `torch.utils.checkpoint` ile hesaplanmıştır.

## 3.7 Ternary Kuantizasyon Farkındalıklı Eğitim

Damıtılmış modellerin ağırlıkları QAT ile {−1, 0, +1} kümesine indirilmiştir. Gömme matrisi (ve ona bağlı `lm_head`) ternary yapılmaz, dışa aktarmada satır başı int8 olarak saklanır. Her bloktaki yedi doğrusal katmana (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) şu işlemler uygulanır:

- **Satır başı absmean ağırlık kuantizasyonu:** Her çıkış satırı i için

```denklem
w_s[i] = max( mean(|W_i|), 10⁻⁵ )
T_i    = clamp( round(W_i / w_s[i]), −1, 1 ) ∈ {−1, 0, +1}
W_q,i  = T_i · w_s[i]        (3.3)
```

- **Token başı int8 aktivasyon kuantizasyonu:** Her doğrusal katman girdisi için

```denklem
x_s = max( max_j |x_j| / 127 , 10⁻⁵ )
X_q = clamp( round(x / x_s), −128, 127 )        (3.4)
```

  Bu sayede çıkarımda ağırlık çarpımları ortadan kalkar: iç döngü LUT4 ve TMAC'ta tamsayı toplama/çıkarmaya, PIE'da int8 çarp-topla işlemlerine dönüşür.

- **STE ve gölge ağırlıklar:** Optimizer güncellemeleri FP32 gölge ağırlıklarda birikir. İleri geçişte `W_q.detach() + (W − W.detach())` ifadesi kullanılır. Bu ifadenin değeri W_q'ya eşittir, ancak gradyanı doğrudan W'ye akar.
- **Kademeli QAT:** İleri geçiş, W + λ(W_q − W) biçiminde adım adım sertleştirilebilir (`--qat_ramp_steps`). Hat A'da doğrudan sert geçiş (0 adım) kullanılmıştır. Hat B'de ilk QAT kuyruğu her mimari için yaklaşık 100M token ile eğitilmiştir. Buna ek olarak 8k × 24 mimarisinde 1B tokenlık, 2000 adım kademeli bir koşu (`QB_v8k_L24_1B_ramp`) yapılmıştır.
- **Ek seçenekler:** v4 dışa aktarma biçimi için grup ölçekli ternary (G = 128, isteğe bağlı FP16 ölçek) ve seçili blokları int8 bırakan karışık hassasiyet de desteklenmiştir.

## 3.8 Dışa Aktarma Biçimi

Eğitilen HuggingFace checkpoint'leri, C ve ESP32-P4 motorunun okuyabileceği ikili `.bin` dosyalarına dönüştürülmüştür:

- **v0 / v2:** Standart FP32 (v0) ve grup bazlı Q8_0 (v2, grup boyu 64). SmolLM2'nin `rope_theta = 100000` ve `rms_norm_eps` değerlerini taşımak için v2 başlığının dolgu alanına `"smx1"` adlı bir uzantı eklenmiştir.
- **v3 (ternary):** Gövdedeki doğrusal ağırlıklar 2 bit/trit (bayt başına 4 trit) olarak paketlenir. Her çıkış satırı için bir FP32 absmean ölçeği saklanır. Gömme matrisi satır başı int8 ve FP32 ölçekle, RMSNorm ağırlıkları FP32 olarak yazılır.
- **v4 (grup ölçeği / karışık hassasiyet):** Başlıkta katman başına biçim, grup boyu (G = 128) ve ölçek tipi (FP16/FP32) bulunur. v3 dosyaları v4 okuyucusuyla aynen okunur.
- **RoPE permütasyonu:** HuggingFace Llama modelleri döndürmede (j, j + d/2) eşlemesini kullanır (*rotate-half*). llama2.c ise ardışık (2j, 2j + 1) çiftlerini kullanır. Bu fark, W_q (`n_heads`) ve W_k (`n_kv_heads`, GQA uyumlu) satırları dışa aktarmada ters permüte edilerek giderilmiştir.

## 3.9 C Çıkarım Motoru ve ESP32-P4 Çekirdekleri

llama2.c tabanlı motorun iki kopyası vardır: PC referansı (`export/c_ref/runt.c`) ve ESP32-P4 donanım yazılımı (`firmware/llm_p4/main/llm.c`). İki kopya aynı matematiği kullanır ve token düzeyinde aynı çıktıyı verir (Bölüm 5.7).

**Üç eşdeğer ternary çekirdek.** Çekirdeklerin toplama sırası farklıdır (TMAC dört ayrı birikimci, PIE SIMD çarp-topla kullanır). Ancak birikim tamsayıdır ve taşma oluşmadığı sürece toplama sırası sonucu değiştirmez; bu yüzden üçü de aynı sonucu verir:

1. **LUT4:** Paketlenmiş bayttan 4 trit açıp 4 çarp-topla işlemi yapan skaler referans çekirdek.
2. **TMAC:** 4 tritlik paketleri, aktivasyon dörtlülerinin önceden hesaplanmış toplamlarına eşleyen tablo tabanlı çekirdek. Tablo 196608 bayt yer kaplar ve kart açılış logunda "TMAC tablosu dahili RAM'de" olarak bildirilir (`serial_20261203_165346.log`, satır 87).
3. **PIE (SIMD):** ESP32-P4'ün 128 bitlik vektör eklentisini (`esp.vld.128.ip`, `esp.vmulas.s8.xacc`) kullanan hızlandırılmış çekirdek. Açılışta kendini sınar, sınav başarısız olursa otomatik olarak LUT4'e döner.

**İki çekirdekli paralel çalışma.** Ternary matris–vektör çarpımları, sınıflandırıcı ve dikkat satırları, CPU0 ile CPU1'de sürekli çalışan bir işçi görevi arasında satır bazında bölünür. Her satırın sonucu tek bir çekirdekte hesaplandığı için çıktı, tek çekirdekli çalışmayla bit düzeyinde aynıdır.

**Sabit önek KV önbelleği.** Hat A'daki her istek aynı sistem ve kullanıcı başlangıç şablonuyla (14 token) başlar. Bu önek açılışta bir kez işlenir ve KV önbelleği saklanır. Sonraki her istekte yalnızca değişen kullanıcı komutu hesaplanır.

## 3.10 Flash ve PSRAM Yerleşimi

ESP-IDF'te `esp_partition_mmap` ile eşlenebilen adres penceresi 16 MiB ile sınırlıdır. `model` bölümü 2162688 bayt (0x210000) ofsetinden başladığı için bu bölümden eşlenebilen kısım 14614528 bayttır (≈ 13.94 MiB). Oysa 8k × 24 v3 modeli 26595840 bayttır (25.364 MiB) ve 16 MiB sınırını aşar. Bu nedenle model, açılışta `esp_partition_read` ile parça parça okunup tamamen PSRAM'e kopyalanır. seq_len = 128 için KV önbelleği 4718592 bayttır (4.500 MiB) ve PSRAM'de tutulur. Çalışma durumu için dahili bellekte 258944 bayt ayrılmıştır. TMAC tablosunun hangi bellekte tutulduğu ölçüm kayıtlarında belirtilmemiştir.

## 3.11 Deterministik Matematik ve Kart–PC Eşleşme Testi

ESP32-P4'teki her değişiklikten sonra kartın, aynı istem ve greedy çözümleme altında PC referans motoruyla (`runt.exe`) birebir aynı token dizisini ürettiği sınanmıştır.

İlk denemede Hat B'nin serbest metin testlerinde kart ile PC yalnızca 6/12 istemde eşleşmiştir. Olası neden, ESP-IDF'in `newlib` ve PC'nin `mingw/msvcrt` `libm` kütüphanelerindeki `expf`, `sinf`, `cosf` ve `powf` fonksiyonlarının son bitte (ULP) farklı sonuç verebilmesidir. Ayrışma anındaki logit izleri kaydedilmediği için bu mekanizma doğrudan gösterilmemiştir; kesin olan, deterministik matematiğe geçildikten sonra eşleşmenin sağlanmasıdır. Gramer maskesi olmayan serbest metinde en olası iki tokenın olasılıkları çok yakın olabilir. Bu durumda 1 ULP'lik fark argmax seçimini değiştirir ve sonraki tüm tokenlar farklılaşır.

Sorun, `firmware/llm_p4/main/llm_math.h` dosyasıyla çözülmüştür. Bu dosyada yalnızca temel IEEE kayan nokta işlemlerini ve bit kopyalamayı kullanan deterministik `llm_expf`, `llm_sinf`, `llm_cosf` ve `llm_inv_pow` fonksiyonları yazılmıştır (commit `b985e8e`). FMA birleştirme `-ffp-contract=off` ile kapatılmıştır. Hem `llm.c` hem `runt.c` bu ortak uygulamaya geçirilmiştir.

Ardından opus ve Gemini Neon modelleriyle iki bağımsız kod denetimi yapılmıştır. Bu denetimlerin bulgularına göre şu ek düzeltmeler uygulanmıştır (commit `95c9d55`):

- ESP32-P4'te `double` işlemleri ROM'daki `rvfplib` yerine IEEE uyumlu `libgcc`'ye yönlendirilmiştir.
- `STRICT_FP` kapalıyken derleme zamanında `#error` verilmesi zorunlu kılınmıştır.
- PC `Makefile`'ında `-ffp-contract=off` bayrağının ezilmesi engellenmiştir.
- `llm_math.h` içine NaN ve büyük girişler için tanımsız davranış korumaları eklenmiştir.
- Geçersiz `rope_theta` değerleri reddedilmiştir.

## 3.12 JSON Grameri ile Kısıtlı Çözümleme

Modelin şema dışı veya bozuk JSON üretmesini önlemek için `train/schema.py` içindeki kurallardan programatik olarak bir bayt düzeyinde DFA üretilmiştir. Bu kurallar; geçerli slot alt kümeleri, enum değerleri, sayı ve saat aralıkları ile serbest metin alanlarının karakter kısıtlarıdır (`MAX_STR = 48` bayt). Kurallar önce bir trie ve NFA'ya, ardından küçültülmüş bir DFA'ya dönüştürülür. Bayt sınıflarıyla sıkıştırılmış tablo (`grammar_v2.bin`) 1970 durumlu ve 175.4 KiB boyutundadır.

Her çözümleme adımında, mevcut DFA durumundan başlayıp ölü duruma düşmeyen tokenlar geçerli sayılır. Diğer tokenların logit'leri −∞ yapılır. Kabul durumuna ulaşıldığında yalnızca `<|im_end|>` tokenına izin verilir. Python değerlendirme hattı ile C/ESP donanım yazılımı aynı `grammar_v2.bin` dosyasını kullanır.

## 3.13 Wi-Fi, HTTP Sunucusu ve 3B Akıllı Ev Demosu

ESP32-P4 yongasında yerleşik radyo yoktur. Kart, üzerindeki ESP32-C6 yardımcı modülüne SDIO üzerinden bağlanır ve `esp_hosted` / `esp_wifi_remote` katmanı aracılığıyla yerel Wi-Fi ağına katılır.

Etkileşimli asistan kipinde akış şöyledir:

1. Cihaz üstündeki BPE tokenizer, kullanıcı komutunu sohbet şablonuna sarar.
2. Model, gramerle kısıtlanmış greedy çözümleme ile JSON üretir.
3. Kart, sonucu yerel ağdaki Python demo sunucusuna (`demo/server.py`) `POST /api/command` isteğiyle gönderir.
4. Sunucu yalnızca standart kütüphane kullanır. Komutu iki katlı, dokuz odalı sanal ev durumuna uygular. Bu adımda oda eşanlamlılarını, kat gruplarını, eksik slot sorularını ve alarm/zamanlayıcı sayımlarını işler.
5. Sunucu, güncel durumu Server-Sent Events (`GET /api/events`) ile tarayıcıdaki internetsiz Three.js (v0.160.0) 3B ev sahnesine canlı olarak iletir.
