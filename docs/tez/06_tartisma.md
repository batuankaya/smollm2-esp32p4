# 6. TARTIŞMA

## 6.1 Ternary PTQ Neden Başarısız Oldu ve QAT Neden Gerekliydi?

Bit genişliği deneyi (Tablo 5.3 ve 5.4), kuantizasyonun hangi noktada kırıldığını açıkça göstermektedir. 8 bit ve 4 bit PTQ'da modelin ağırlık dağılımı hâlâ yeterince ince temsil edilir. Bu nedenle kalite ya hiç düşmez (int8) ya da sınırlı ölçüde düşer (int4). Ternary düzeyde ise her satırın ağırlıkları yalnızca üç değere ({−s, 0, +s}) yuvarlanır. absmean ölçeği altında ağırlıkların yaklaşık üçte biri sıfıra düşer. Bu oran `A2_v16k_L30` için 0.3180, 16k temel model için 0.3181'dir. Geri kalan ağırlıkların göreli büyüklük bilgisi de kaybolur. Bu gürültü, eğitim olmadan geri alınamayacak kadar büyüktür. Sonuçta Hat A'da EM 0.0000'a düşer, Hat B'de bpb 5.58–7.07 aralığına çıkar.

QAT'ta ise FP32 gölge ağırlıklar, STE üzerinden gradyan almaya devam eder. Model hem ağırlık işaretlerini hem de int8 aktivasyon ölçeklemesine uyumunu yeniden düzenler. Bu sayede `ptq_bits.csv` ölçümlerinde şu iyileşmeler elde edilmiştir:

- Hat A'da EM 0.0000'dan v2 QAT ile 0.8689 / 0.3946'ya (test_draft / test_v3), v4 QAT ile 0.9563 / 0.8520'ye çıkmıştır.
- Hat B 8k × 24'te bpb, ilk QAT ile 7.0681'den 1.4467'ye, 1B tokenlık kademeli QAT ile 1.253621'e inmiştir.

QAT'ın optimizasyona duyarlı olduğu öğrenme oranı taramasında da görülmüştür. 200 adımlık kısa denemelerde lr = 5e-4 (0.4029 EM), hem 1e-4'ten (0.0825) hem 1e-3'ten (0.1068) hem de tensör başı ölçekten (0.3058) açıkça daha iyi sonuç vermiştir.

## 6.2 Sözlük ve Katman Ödünleşimleri

Mimari seçimdeki belirleyici kısıt, modelin 32 MiB PSRAM'e KV önbelleği ve ağ tamponlarıyla birlikte sığmasıdır (Tablo 5.8):

- 16k × 30 ternary dosya (35.103 MiB) 32 MiB'a hiç sığmaz. 16k × 24 (29.895 MiB) ağırlık olarak sığar, ancak seq_len = 128 KV önbelleği (4.5 MiB) eklenince toplam bütçeyi aşar.
- 8k × 24 (25.364 MiB) ve 16k × 20 (26.423 MiB), seq_len = 128 ile PSRAM'e sığan başlıca adaylardır.
- Kalite açısından v4 adaylarından `QA4_v16k_L24` (0.8610) ile `QA4_v8k_L24_e16` (0.8565) çok yakındır. 16k × 24 kalitede biraz önde olsa da karta sığmamaktadır. 8k × 24 ise hem daha küçüktür hem de Wi-Fi/demo ağ tamponlarıyla birlikte PSRAM'e sığmaktadır. Bu nedenle 8k × 24 final kart modeli seçilmiştir.
- Demo yapılandırmasında marj dardır: rezervler düşüldükten sonra yalnızca 268601 bayt (≈ 0.26 MiB) boş kalmaktadır. Daha büyük bir model veya daha uzun bağlam için yer yoktur.

Hat B'de katman sayısının ve sözlüğün azalması bpb'yi kademeli olarak artırır, PC hızını ise yükseltir: 16k × 30 için 48.31 tok/s, 8k × 24 için 67.96 tok/s, 8k × 20 için 79.25 tok/s.

## 6.3 Hat B: Uzun Kademeli QAT, Yalnız CE Ablasyonu ve Kalite Sınırları

**Uzun kademeli QAT'ın kazancı.** 8k × 24 mimarisinde 1B tokenlık kademeli QAT, ctx 1024 protokolünde bpb'yi eski QAT'a göre 1.446729'dan 1.253621'e düşürmüştür. Bu değer FP damıtma modeline (1.168405) oldukça yakındır. İlk QAT kuyruğunda altı mimarinin hepsinde FP'den ternary'ye geçiş belirgin bir kayıp yaratmıştır. Örneğin 16k × 30'da bpb 1.016088'den 1.340099'a, 8k × 20'de 1.250550'den 1.481030'a çıkmıştır. 1B kademeli koşu, bu kaybın büyük kısmının eğitim bütçesinden kaynaklandığını göstermektedir.

**KD ile yalnız CE.** Aynı 16k × 24 mimaride ve aynı 100M token bütçesinde, öğretmensiz yalnız CE eğitimi her iki protokolde de KD'li eğitimden biraz daha iyi bpb vermiştir: ctx 2048'de 1.054176'ya karşı 1.070771, ctx 1024'te 1.080603'e karşı 1.096337. Bu sonuç, genel metin tarafında sabit α = 0.5 ve T = 2.0 ağırlıklandırmasının ve küçültülmüş sözlüğe yeniden normalize edilmiş yumuşak hedeflerin, sınırlı bütçede doğrudan CE yakınsamasını yavaşlatabildiğine işaret etmektedir. Genel metin sıkıştırmasında KD hiperparametrelerinin ayrıca ayarlanması gerekir. Bu ablasyon yalnızca Hat B'de yapılmıştır. Hat A için aynı sonuç çıkarılamaz.

**Kalite sınırları.** ctx 1024'teki 1.253621 bpb değerine rağmen, ternary temel modelin örnek çıktıları (`results/lineB_samples.txt`) belirgin sınırlar göstermektedir:

1. **Tekrar döngüleri:** Greedy çözümlemede model aynı cümleyi art arda tekrarlama eğilimindedir. Örnek çıktılar: *"The Roman Empire was a great power that had a great impact on the world."* ve *"The process of photosynthesis is called photosynthesis."*
2. **Olgusal hatalar:** 89681472 parametreli ve 1.58-bit gövdeli modelde ansiklopedik doğruluk zayıflamıştır. Örnek çıktılar: *"The capital of France is the capital of the United Kingdom."*, *"The largest planet in the solar system is the Sun."* ve *"Albert Einstein was born in 1890 in the United States."*
3. **Bağlam penceresi sınırı:** Model seq_len = 1024 ile eğitildiği için ctx 2048 protokolünde 1.491683 bpb vermiştir. Bu değer eski QAT'ın 1.453300 değerinden kötüdür. 1B kademeli QAT'ın sağladığı iyileşme yalnızca eğitim bağlamı için geçerlidir.

Bu bulgular, 135M ölçeğinde ternary sıkıştırmanın açık uçlu uzun metin üretimi için uygun olmadığını göstermektedir. Buna karşılık Hat A gibi dar alanlı, kısa bağlamlı ve şemayla kısıtlanmış görevlerde çok daha güvenilir sonuç verir.

## 6.4 Uçtan Uca Süre: Model mi, Ağ mı?

Uçtan uca ölçüm (Tablo 5.11, Şekil 5.4) gecikmenin kaynağını açıkça ortaya koymaktadır. Medyan toplam süre 10131.25 ms'dir. Bunun 10064.75 ms'si kart üzerindeki model üretimidir. Bu süre 4115.75 ms prefill ve 6260.3 ms decode'dan oluşur. Seri aktarım (29.0 ms) ve Wi-Fi üzerinden HTTP gidiş-dönüşü (255.9 ms) toplam süre içinde küçük bir paya sahiptir.

Dolayısıyla ESP32-P4 + ESP32-C6 yerel Wi-Fi mimarisi darboğaz değildir. Tepki süresini kısaltmanın yolu, cihaz üstü prefill ve decode hızını artırmaktır. Prefill süresinin toplamın yaklaşık %40'ı olması dikkat çekicidir. llama2.c tabanlı motorda prefill de konum konum, her token için ayrı bir ileri geçişle yapılmaktadır. Sabit önek önbelleği yalnızca ortak şablonu atlar, komutun kendisi hâlâ token token işlenir. Prefill'in birden çok konumu birlikte işleyen toplu (batched) matris çarpımıyla hızlandırılması bu nedenle önemli bir iyileştirme fırsatıdır.

## 6.5 Kart–PC Eşleşmesi ve Deterministik Matematik

Gömülü cihazda doğruluğu güvence altına almak için kart çıktılarının PC referansıyla birebir eşleşmesi zorunlu bir doğrulama kapısı olarak kullanılmıştır. Bu kapı olmasaydı, Hat B'deki 6/12 eşleşme bir model hatası mı yoksa platform farkı mı, bunu ayırt etmek mümkün olmazdı.

Ayrışmanın nedeni ilginçtir. `libm` fonksiyonlarındaki 1 ULP'lik farklar Hat A testlerinde (düz ve gramerli) görünmemiş, yalnızca Hat B'nin serbest metin testlerinde ortaya çıkmıştır. Serbest metinde iki aday tokenın olasılıkları neredeyse eşit olduğunda bu küçük fark argmax'ı değiştirir. Ardından sonraki tüm tokenlar farklılaşır. Deterministik `llm_math.h` ile iki platform aynı IEEE işlem dizisini kullanmaya başlamıştır. Sonuçta Hat B'de 12/12, Hat A'da 40/40 eşleşme elde edilmiştir.

İki bağımsız kod denetiminden sonra yapılan düzeltmeler (`double` işlemlerinin IEEE `libgcc`'ye yönlendirilmesi, `STRICT_FP` zorlaması, `-ffp-contract=off` koruması ve UB korumaları) bu determinizmin yanlışlıkla bozulmasını önler. Düzeltmelerden önce ve sonra yapılan PC eşleşme testlerinin hepsi özdeş çıkmıştır (Tablo 5.9). Kart yeniden koşusunda da 40/40 eşleşme alınmıştır.

## 6.6 MQTT Yerine HTTP Seçimi

Başlangıç planında MQTT düşünülmüş, ancak uygulamada HTTP (`POST /api/command`) tercih edilmiştir. Bunun üç nedeni vardır:

1. **İstek–yanıt semantiği:** Kullanıcı bir komut verdiğinde yalnızca durum değişmez, sunucudan bir geri bildirim de gelmesi gerekir. Bu geri bildirim bir eksik slot sorusu veya onay cevabı olabilir (`{"ok":true,"reply":"..."}`). HTTP POST bu cevabı tek gidiş-dönüşte doğal olarak döndürür.
2. **Altyapı sadeliği:** MQTT ayrı bir broker kurulumu gerektirir. Standart Python kütüphanesiyle yazılan `ThreadingHTTPServer` ise hiçbir dış bağımlılık olmadan hem kartın POST isteklerini hem de tarayıcı istemcisini (`GET /` ve SSE) tek süreçten yönetir.
3. **Gömülü istemci maliyeti:** ESP-IDF'teki `esp_http_client`, kısa gövdeli tek seferlik JSON gönderimi için hafif ve kararlıdır. Kalıcı MQTT bağlantısı ve keepalive yükü gerekmez.

## 6.7 Benzer Çalışmayla Karşılaştırma: PFor

Aynı çip ailesinde çalışan açık kaynaklı PFor [18] ile karşılaştırma Tablo 6.1'de verilmiştir. PFor değerleri projenin kendi deposundan (`README.md`, kaynak dosyalar, v1.0.1 sürümü), bu tezin değerleri `results/*.csv` dosyalarından alınmıştır. Ayrıntılı karşılaştırma proje deposunda `docs/pfor_comparison.md` dosyasındadır.

**Tablo 6.1.** PFor ile bu tezin karşılaştırılması.

| Özellik | PFor (v1.0.1) | Bu tez, Hat A (`QA4_v8k_L24_e16`) | Bu tez, Hat B (`QB_v8k_L24_1B_ramp`) |
|---|---|---|---|
| Yaklaşım | Sıfırdan eğitim (PLE-MoE-W1.58A8) | Hazır model sıkıştırma | Hazır model sıkıştırma |
| Toplam parametre | 180920432 | 89681472 | 89681472 |
| Mimari | Seyrek: 29 uzman/katman, Top-1; 12 katman, gizli 192 | Yoğun; 24 katman, gizli 576 | Yoğun; 24 katman, gizli 576 |
| Sözlük / kart bağlamı | 32768 / 1024 | 8192 / 128 | 8192 / 128 |
| Model dosyası | 41972973 bayt | 26595840 bayt (25.364 MiB) | 26595840 bayt |
| Kart, çip, saat | WT9932P4-Tiny, v1.3, 360 MHz, 16 MB flash | Waveshare ESP32-P4-WIFI6, v3.2, 400 MHz, 32 MB flash | aynı |
| Kart hızı | ~9 tok/s (protokol belirtilmemiş) | 2.885 tok/s (40 koşu medyanı); `LLM_BENCH` 2.879 | 2.904 tok/s (12 koşu medyanı); `LLM_BENCH` 3.006 |
| Görev doğruluğu | Bildirilmemiş (nitel: çoğu zaman anlamsız) | test_v3 (gramerli) EM 0.8520; test_draft EM 0.9612 | Uygulanamaz |
| WikiText-2 bpb | Bildirilmemiş | ölçülmedi | 1.253621 (ctx 1024 / stride 512) |
| Kart ↔ PC doğrulama | Bildirilmemiş | 40/40; PC host ↔ `runt` 80/80 + 80/80 | 12/12; PC host ↔ `runt` 120/120 + 120/120 |
| Uçtan uca demo | Bildirilmemiş | medyan 10131.25 ms; 42/42 doğru | Uygulanamaz |

*Kaynak:* PFor sütunu [18]; bu tezin sütunları `esp_compare.csv`, `esp_bench.csv`, `ternary_size.csv`, `lineB_bpb_ctx1024.csv`, `e2e_latency.csv`, `v4_colab/lineA_v4_task_eval_v4.csv`, `esp_ternary_pc_check.csv`, `esp_lineB_pc_check.csv`.

Karşılaştırmayı adil okumak için dört uyarı gereklidir:

1. **Ölçüm protokolü:** PFor'un ~9 tok/s değerinin hangi koşullarda ölçüldüğü belgelenmemiştir: istem uzunluğu, KV önbelleği doluluğu, ön-doldurmanın dahil olup olmadığı, greedy veya örnekleme ve tekrar sayısı. Bu tezin değerleri greedy çözümleme ve medyan koşulardır.
2. **Görev ve kalite:** PFor genel sohbet ve sabit araç istemli ajan hedefler ve nicel kalite sonucu vermez. Hat A ise dar alanlı bir komut → JSON görevidir. Genel metin açısından PFor'a daha yakın karşılık Hat B'dir.
3. **Donanım:** PFor v1.3 çip, 360 MHz ve 16 MB flash kullanır. Bu tezde v3.2 çip, 400 MHz ve 32 MB flash kullanılmıştır. Saat farkı bu tezin lehinedir. Bağlam uzunlukları da farklıdır (1024'e karşı 128).
4. **Eğitim maliyeti karşılaştırılamaz:** PFor yaklaşık 12B token ile sıfırdan eğitilmiştir. Bu tez ise 2T token görmüş hazır SmolLM2-135M'den başlar [15]. Hat A için raporlanan 18209082 token / 3336.7 s yalnızca final QAT aşamasının maliyetidir.

**Hız farkının olası nedeni (nitel yorum).** PFor, toplam parametrede bu tezdeki modelin iki katından fazla olmasına rağmen yaklaşık üç kat hız bildirmektedir. Olası başlıca açıklama, token başına okunan ağırlık miktarıdır. PFor'da Top-1 yönlendirme nedeniyle her katmanda token başına tek uzman çalışır ve gizli boyut küçüktür (192'ye karşı 576). Bu tezdeki yoğun modelde ise her token için 21731328 baytlık gövdenin ve 4751360 baytlık int8 sınıflandırıcının tamamı PSRAM'den okunur. Çip saati bu tezin lehine olduğundan farkın mimari ve bellek trafiğinden geldiği düşünülmektedir. Ancak bu bir hipotezdir: profilleme veya ablasyon yapılmamış, PFor kendi kartımızda ölçülmemiştir.
