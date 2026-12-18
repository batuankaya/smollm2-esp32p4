<!-- kapak -->
T.C.
AFYON KOCATEPE ÜNİVERSİTESİ
{{FAKÜLTE ADI}}
{{BÖLÜM ADI}}

BİTİRME TEZİ

SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI

{{AD SOYAD}}
{{ÖĞRENCİ NO}}

Danışman
{{UNVAN AD SOYAD}}

AFYONKARAHİSAR
{{AY YIL}}
<!-- /kapak -->

<!-- pagebreak -->

<!-- ickapak -->
T.C.
AFYON KOCATEPE ÜNİVERSİTESİ
{{FAKÜLTE ADI}}
{{BÖLÜM ADI}}

SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI

{{AD SOYAD}}

BİTİRME TEZİ

Danışman
{{UNVAN AD SOYAD}}

AFYONKARAHİSAR
{{AY YIL}}
<!-- /ickapak -->

<!-- pagebreak -->

# ONAY SAYFASI {.on}

{{AD SOYAD}} tarafından hazırlanan "SmolLM2-135M Dil Modelinin Sıkıştırılarak ESP32-P4 Mikrodenetleyicisinde Çevrimdışı Çalıştırılması" başlıklı bu çalışma, {{TARİH}} tarihinde yapılan sınav sonucunda oy birliği / oy çokluğu ile {{BÖLÜM ADI}} bitirme tezi olarak kabul edilmiştir.

Danışman: {{UNVAN AD SOYAD}}

| Jüri | Unvan, Ad Soyad | Kurum | İmza |
|---|---|---|---|
| Başkan | {{...}} | {{...}} | |
| Üye | {{...}} | {{...}} | |
| Üye | {{...}} | {{...}} | |

<!-- pagebreak -->

# BİLİMSEL ETİK BİLDİRİM SAYFASI {.on}

Bu tezin yazımında bilimsel etik kurallarına uyulduğunu; başkalarının eserlerinden yararlanılması durumunda bilimsel normlara uygun olarak atıfta bulunulduğunu; kullanılan verilerde herhangi bir tahrifat yapılmadığını; tezin herhangi bir kısmının bu üniversite veya başka bir üniversitedeki başka bir tez çalışması olarak sunulmadığını beyan ederim.

Tezde raporlanan tüm sayısal sonuçlar, proje deposundaki ölçüm betiklerinin `results/` klasörüne yazdığı CSV dosyalarından alınmıştır. Her sayının kaynağı Ek A'da listelenmiştir.

{{Yapay zekâ destekli araçların (kod yazımı, kod denetimi, metin düzenleme) kullanımına ilişkin beyan: üniversitenin ve danışmanın kuralına göre doldurunuz.}}

{{TARİH}}

{{AD SOYAD}}

<!-- pagebreak -->

# ÖNSÖZ {.on}

Bu çalışmada, hazır bir küçük dil modelinin hangi sıkıştırma adımlarıyla bir mikrodenetleyiciye sığdırılabileceği ve sığdırıldıktan sonra ne kadar doğru ve ne kadar hızlı çalıştığı uçtan uca incelenmiştir. Çalışmanın her aşamasında sonuçların ölçülebilir, yeniden üretilebilir ve kaynağıyla gösterilebilir olmasına özen gösterilmiştir.

{{Teşekkür metni: danışman, aile, destek veren kişi ve kurumlar.}}

{{AY YIL}}

{{AD SOYAD}}

<!-- pagebreak -->

# ÖZET {.on}

**SmolLM2-135M DİL MODELİNİN SIKIŞTIRILARAK ESP32-P4 MİKRODENETLEYİCİSİNDE ÇEVRİMDIŞI ÇALIŞTIRILMASI**

{{AD SOYAD}}

Afyon Kocatepe Üniversitesi, {{BÖLÜM ADI}}, Bitirme Tezi

Danışman: {{UNVAN AD SOYAD}}

Bu tezde, 134.5 milyon parametreli SmolLM2-135M dil modeli sıkıştırılarak 32 MiB PSRAM belleğe sahip ESP32-P4 mikrodenetleyicisinde internet bağlantısı olmadan çalıştırılmıştır. Modelin FP16 ağırlıkları 256.634 MiB tuttuğu için karta doğrudan sığmamaktadır. Bu sorunu çözmek için altı aşamalı bir sıkıştırma hattı kurulmuştur: görev odaklı ince ayar (SFT), BPE birleştirme ağacını koruyan sözlük küçültme (49152 → 8192 token), Block Influence ölçütüyle katman budama (30 → 24 katman), 360M parametreli öğretmenden sözlüğe göre yeniden normalize edilmiş bilgi damıtma, satır başı absmean ölçekli ternary (1.58-bit) kuantizasyon farkındalıklı eğitim (QAT) ve 2 bit/trit paketli dışa aktarma. Sonuçta model 25.364 MiB'a indirilmiştir.

Çalışmada iki hat izlenmiştir. Hat A'da model, doğal dildeki akıllı ev komutlarını şemaya uygun JSON'a çevirir. Final model, eğitim ve model seçiminde kullanılmayan test_v3 kümesinde (n = 223) 0.8565 tam eşleşme oranına ulaşmıştır; kartta çalışan int8 gömmeli dosya, kartla birebir aynı çıktıyı veren PC C motorunda gramerli kipte 0.8520 almıştır. Şemadan üretilen bayt düzeyinde bir sonlu otomatla kısıtlı çözümleme yapıldığında final modelde değerlendirilen kümelerin tamamında şemaya uygunluk oranı 1.0000 ölçülmüştür. Hat B'de görev ince ayarı yapılmamış temel model aynı yöntemle sıkıştırılmıştır. Bu modelin WikiText-2 test kümesindeki bits-per-byte değeri, 1 milyar tokenlık kademeli QAT ile 1.2536 olarak ölçülmüştür (bağlam 1024). Orijinal modelin aynı protokoldeki değeri 0.9151'dir.

ESP32-P4 üzerinde llama2.c tabanlı bir C çıkarım motoru yazılmıştır. Motor; PIE SIMD komutları, iki çekirdekli paralel çalışma ve sabit önek KV önbelleği kullanır ve gramerli kipte 2.878 token/s hıza ulaşmıştır. Kayan nokta fonksiyonlarındaki platform farkları deterministik bir matematik kütüphanesiyle giderilmiş, böylece kart çıktıları PC referansıyla token düzeyinde birebir eşleşmiştir (Hat A 40/40, Hat B 12/12). Model, Wi-Fi ve HTTP üzerinden Three.js tabanlı bir 3B akıllı ev demosuna bağlanmıştır. Bu demoda seçilmiş 14 komutun üçer tekrarında (42 deneme) 42 doğru JSON üretilmiş ve uçtan uca medyan süre 10131.25 ms olarak ölçülmüştür. Gecikmenin büyük kısmı modelin çıktı üretmesinden gelmektedir.

**Anahtar kelimeler:** Küçük dil modeli, model sıkıştırma, ternary kuantizasyon, bilgi damıtma, katman budama, kısıtlı çözümleme, ESP32-P4, gömülü yapay zekâ.

<!-- pagebreak -->

# ABSTRACT {.on}

**OFFLINE EXECUTION OF THE SmolLM2-135M LANGUAGE MODEL ON THE ESP32-P4 MICROCONTROLLER THROUGH COMPRESSION**

{{NAME SURNAME}}

Afyon Kocatepe University, {{DEPARTMENT}}, Graduation Thesis

Supervisor: {{TITLE NAME SURNAME}}

In this thesis, the 134.5-million-parameter SmolLM2-135M language model was compressed and run fully offline on an ESP32-P4 microcontroller with 32 MiB of PSRAM. In FP16 the weights alone take 256.634 MiB, so the model does not fit on the board as is. To make it fit, a six-stage compression pipeline was built: task-oriented supervised fine-tuning (SFT), vocabulary trimming that preserves the BPE merge tree (49,152 → 8,192 tokens), layer pruning by Block Influence (30 → 24 layers), knowledge distillation from a 360M teacher with probabilities renormalized over the reduced vocabulary, ternary (1.58-bit) quantization-aware training (QAT) with per-row absmean scaling, and export with 2 bits per trit. The final model is 25.364 MiB.

The work follows two lines. In Line A, the model translates natural-language smart-home commands into schema-valid JSON. On the held-out test_v3 set (n = 223), which was used neither for training nor for model selection, the final model reaches an exact-match score of 0.8565; the int8-embedding file that runs on the board scores 0.8520 with grammar on the PC C engine, whose output matches the board token for token. With constrained decoding through a byte-level automaton generated from the schema, schema validity measured 1.0000 on every set evaluated for the final model. In Line B, the base model without task fine-tuning is compressed in the same way. With 1 billion tokens of ramped QAT it reaches 1.2536 bits per byte on WikiText-2 test (context 1024). The original model scores 0.9151 under the same protocol.

A C inference engine based on llama2.c was written for the ESP32-P4. Using PIE SIMD instructions, both CPU cores and a fixed-prefix KV cache, it reaches 2.878 tokens/s with grammar enabled. Platform differences in floating-point library functions were removed with a deterministic math library, so the board's output matches the PC reference token for token (Line A 40/40, Line B 12/12). The model is connected over Wi-Fi and HTTP to a Three.js 3D smart-home demo. In the demo, three repetitions of 14 selected commands (42 trials) all produced the correct JSON, with a median end-to-end time of 10,131.25 ms. Most of the latency comes from generation by the model itself.

**Keywords:** Small language model, model compression, ternary quantization, knowledge distillation, layer pruning, constrained decoding, ESP32-P4, embedded AI.

<!-- pagebreak -->

<!-- icindekiler -->

<!-- pagebreak -->

<!-- sekil_listesi -->

<!-- pagebreak -->

<!-- tablo_listesi -->

<!-- pagebreak -->

# SİMGELER VE KISALTMALAR DİZİNİ {.on}

**Simgeler**

| Simge | Açıklama |
|---|---|
| α | Damıtma kaybında KL teriminin ağırlığı |
| T | Damıtma sıcaklığı |
| w_s | Satır başı absmean ağırlık ölçeği |
| x_s | Token başı int8 aktivasyon ölçeği |
| h_in, h_out | Bir dönüştürücü bloğunun giriş ve çıkış gizli durumu |
| {−1, 0, +1} | Ternary (üçlü) ağırlık kümesi |

**Kısaltmalar**

| Kısaltma | Açıklama |
|---|---|
| BI | Block Influence (blok etkisi) |
| BPE | Byte Pair Encoding (bayt çifti kodlaması) |
| bpb | bits-per-byte (bayt başına bit) |
| CE | Cross Entropy (çapraz entropi) |
| DFA | Deterministic Finite Automaton (deterministik sonlu otomat) |
| EM | Exact Match (tam eşleşme) |
| FP16 / FP32 | 16 / 32 bit kayan nokta |
| GQA | Grouped-Query Attention |
| KD | Knowledge Distillation (bilgi damıtma) |
| KL | Kullback–Leibler ıraksaması |
| KV | Key–Value (anahtar–değer) önbelleği |
| LLM | Large Language Model (büyük dil modeli) |
| LUT | Look-Up Table (arama tablosu) |
| PIE | Processor Instruction Extensions (ESP32-P4 SIMD eklentisi) |
| PSRAM | Pseudo-Static RAM (kart üzerindeki harici bellek) |
| PTQ | Post-Training Quantization (eğitim sonrası kuantizasyon) |
| QAT | Quantization-Aware Training (kuantizasyon farkındalıklı eğitim) |
| RoPE | Rotary Position Embedding |
| SFT | Supervised Fine-Tuning (denetimli ince ayar) |
| SIMD | Single Instruction, Multiple Data |
| SSE | Server-Sent Events |
| STE | Straight-Through Estimator |
| ULP | Unit in the Last Place (son basamak birimi) |

*Not:* Bu tezde ondalık ayırıcı olarak nokta kullanılmıştır. Böylece sayılar kaynak CSV dosyalarıyla birebir karşılaştırılabilir. MiB = 2²⁰ bayt.

<!-- bolum_baslangic -->
