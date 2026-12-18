# 2. KURAMSAL TEMEL VE İLGİLİ ÇALIŞMALAR

Bu bölümde, sıkıştırma hattının her adımının dayandığı yöntemler ve aynı donanım ailesindeki benzer bir çalışma özetlenmiştir.

## 2.1 SmolLM2 Model Ailesi

SmolLM2, veri merkezli bir eğitim yaklaşımıyla kenar ve cihaz üstü uygulamalar için geliştirilmiş, tamamen açık ağırlıklı bir dil modeli ailesidir. Aile; 135M (2T token), 360M (4T token) ve 1.7B (11T token) olmak üzere üç ölçekten oluşur [15]. Llama benzeri bir mimariye sahiptir: RMSNorm, döner konum gömmesi (RoPE), gruplanmış sorgu dikkati (GQA) ve SwiGLU ileri besleme katmanları kullanır. Giriş gömmesi ile çıkış katmanı (`lm_head`) aynı ağırlığı paylaşır. Bu çalışmada öğrenci olarak SmolLM2-135M, öğretmen olarak SmolLM2-360M kullanılmıştır. İki model aynı tokenizer'ı kullandığı için damıtma sırasında token hizalaması kolaydır.

## 2.2 Kuantizasyon, BitNet b1.58 ve Straight-Through Estimator

Kuantizasyon, ağırlıkların ve aktivasyonların daha az bitle gösterilmesidir. Eğitim sonrası kuantizasyon (PTQ) hazır modele ek eğitim yapmadan uygulanır. Kuantizasyon farkındalıklı eğitim (QAT) ise kuantizasyonu eğitimin ileri geçişine katar ve modelin bu gürültüye uyum sağlamasına izin verir.

BitNet [1], 1-bit ağırlıklı `BitLinear` katmanlarını 8-bit aktivasyon kuantizasyonu ile birleştirip sıfırdan eğitilen bir dönüştürücü mimarisidir. BitNet b1.58 [2] ağırlık kümesini {−1, 0, +1} olarak genişletir. Her parametre bilgi kuramsal olarak log₂3 ≈ 1.58 bit taşır. Ağırlık ölçeği matris düzeyinde `absmean` (mutlak değerlerin ortalaması) ile hesaplanır. Aktivasyonlar token başına ölçeklenen 8-bit tamsayılarla gösterilir. Bu tasarımda matris–vektör çarpımındaki kayan noktalı çarpmalar tamsayı toplama ve çıkarmaya dönüşür. Bellek bant genişliği kısıtlı donanımlarda bu önemli bir avantaj sağlar [2].

Yuvarlama işlemi türevlenemez. Bu nedenle QAT'ta gradyan, Straight-Through Estimator (STE) [3] ile geçirilir: ileri geçişte kuantize değer kullanılır, geri geçişte yuvarlama birim fonksiyon gibi davranır. Bu tezde BitNet b1.58 yaklaşımı sıfırdan eğitim yerine önceden eğitilmiş bir modele uygulanmıştır. Matris düzeyi yerine satır başı `absmean` ölçek kullanılmıştır.

## 2.3 Tablo Tabanlı Düşük Bitli Çıkarım (T-MAC)

T-MAC [4], düşük bitli ağırlıklarla daha yüksek hassasiyetli aktivasyonların çarpımını (mpGEMM) arama tablosu (LUT) üzerinden hesaplar. Bu yöntemde ağırlıkları geri nicemleme (dequantization) ve çarpma maliyeti ortadan kalkar. Aktivasyon gruplarının olası tüm ağırlık kombinasyonlarıyla toplamları önceden hesaplanır. Çarpma işlemi, paketlenmiş ağırlık baytının tabloya indis olarak kullanılmasına indirgenir. Bu tezdeki TMAC çekirdeği, aynı fikri 4 tritlik paketler üzerinde uygular.

## 2.4 Bilgi Damıtma

Bilgi damıtma (knowledge distillation, KD) [6], büyük bir öğretmen modelin çıkış dağılımını küçük bir öğrenciye aktaran bir sıkıştırma çerçevesidir. Öğretmenin logit'leri T sıcaklığıyla yumuşatılır. Böylece öğrenci yalnızca doğru sınıfı değil, öğretmenin yanlış sınıflar arasındaki göreli tercihlerini de öğrenir. Kayıp, T² ile ölçeklenmiş yumuşak hedef terimi ile gerçek etiketin çapraz entropisinin ağırlıklı toplamıdır. Öğretmen dağılımı sabit tutulduğunda yumuşak hedef çapraz entropisi, KL ıraksamasıyla aynı gradyanı verir.

## 2.5 Block Influence ile Katman Budama

ShortGPT [7], büyük dil modellerindeki katmanların beklenenden daha fazla tekrar içerdiğini gösterir. Bir katmanın önemini Block Influence (BI) ölçütüyle hesaplar. BI, bloğun giriş ve çıkış gizli durumları arasındaki kosinüs benzerliğinin 1'den farkıdır. Giriş ile çıkış neredeyse aynıysa katman artık akışı (residual stream) pek değiştirmiyor demektir ve budanabilir. Yöntem eğitim gerektirmez ve kuantizasyonla birlikte kullanılabilir.

## 2.6 Sözlük Küçültme

Küçük dil modellerinde gömme ve çıkış matrisleri toplam parametrenin büyük bir bölümünü oluşturur. Bu nedenle hedef alanda kullanılmayan tokenları çıkarıp bu matrisleri küçültmek etkili bir sıkıştırma yoludur [8, 9, 10]. Ancak BPE sözlüklerinde yalnızca frekans eşiğine dayanan kaba budamanın başarımı düşürebildiği gösterilmiştir [11]. Bayt düzeyinde BPE'de bir token, iki "ebeveyn" tokenın birleştirilmesiyle oluşur. Ebeveyni silinen bir tokena tokenizer hiçbir zaman ulaşamaz. Bu tezde bu sorun, ebeveyn kapanışı (closure) kuralıyla çözülmüştür (Bölüm 3.4).

## 2.7 Kısıtlı Çözümleme

Kısıtlı çözümleme (constrained decoding), her üretim adımında biçimsel bir gramere veya sonlu durum makinesine göre geçersiz tokenların logit'lerini −∞ yapar. Böylece üretilen her önek gramere uygun kalır. Çıktının tamamlanmış ve şemaya uygun olması ise üretimin uzunluk sınırına ulaşmadan bitmesine bağlıdır. Outlines [12], sözlük indeksleme ile düşük ek yükte sonlu otomat yönlendirmesi sunar. GCD [13], ince ayar gerektirmeden girdiye bağımlı gramerlerle yapılandırılmış çıktı üretir. `llama.cpp` ise yerel C/C++ çıkarımında GBNF gramerleriyle örneklemeyi kısıtlar [14]. Bu tezde aynı fikir, şemadan otomatik üretilen bayt düzeyinde bir DFA ile mikrodenetleyiciye taşınmıştır.

## 2.8 Dil Modelleme Değerlendirmesi: WikiText ve Bits-per-Byte

WikiText-2 ve WikiText-103 derlemleri, Pointer Sentinel Mixture Models çalışmasıyla tanıtılmıştır [16]. Perplexity değeri token başına hesaplandığı için sözlüğü farklı iki modeli karşılaştırmaya uygun değildir. Sözlük küçüldükçe aynı metin daha fazla tokena bölünür ve token başına kayıp yapay olarak değişir. Bits-per-byte (bpb) ölçütü toplam kaybı ham UTF-8 bayt sayısına böler. Bu sayede tokenizasyondan bağımsız hâle gelir [17]:

```denklem
bpb = NLL_nats / (ln 2 · n_bytes)        (2.1)
```

Burada NLL_nats metnin toplam negatif log-olabilirliği (nat cinsinden), n_bytes ise metnin bayt sayısıdır.

## 2.9 llama2.c

llama2.c [5], Llama 2 mimarili modelleri harici bağımlılık olmadan tek dosyalık saf C koduyla çalıştıran minimalist bir çıkarım motoru ve ikili model biçimidir. `run.c` FP32, `runq.c` ise Q8_0 kuantize çıkarım yapar. Bu tezde hem PC referans motoru hem de ESP32-P4 çıkarım portu llama2.c üzerine kurulmuştur.

## 2.10 ESP32-P4 Üzerindeki Benzer Çalışma: PFor

Aynı mikrodenetleyici ailesinde açık kaynaklı PFor projesi [18], ESP32-P4 için sıfırdan eğitilmiş bir model sunar. Model 180.9M parametreli ve 12 katmanlıdır. Mimarisi PLE-MoE'dir, W1.58A8 kuantizasyon ve 32768'lik sözlük kullanır. Proje kendi kartında (WT9932P4-Tiny, çip v1.3, 360 MHz) yaklaşık 9 tok/s hız bildirir. Ancak ölçüm protokolünü ve nicel bir kalite sonucunu paylaşmaz. Yazar, model çıktılarının çoğu zaman anlamsız olduğunu da belirtir [18].

Bu tez ise hazır bir modeli sıkıştırır ve dar bir komut → JSON görevine odaklanır. Ölçülmüş doğruluk, bpb ve kart–PC token eşleşmesi raporlar. Görev, mimari, donanım revizyonu ve ölçüm protokolü farklı olduğu için iki çalışma doğrudan sıralanamaz. Ayrıntılı karşılaştırma Bölüm 6.7'de verilmiştir.
