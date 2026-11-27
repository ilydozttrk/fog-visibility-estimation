# Danışman Geri Bildirimlerinin Teknik Analizi ve Genişletilmiş Deney Tasarımı

**Proje:** Transfer Öğrenme Temelli CNN Mimarilerinin Görüş Mesafesi Tahmininde Karşılaştırmalı Analizi (TÜBİTAK 2209-A)
**Hazırlanma tarihi:** 24.10.2026 — **Revizyon:** 27.10.2026
**Dayanaklar:** Araştırma önerisi formu (`TUBITAK2209_Ilayda_OZTURK.pdf`), sonuç raporu taslağı (`2209A_Sonuc_Raporu_Guncellenmis_Taslak(copy).docx`), FRIDA/FRIDA2 arşivi (`frida.zip`), bu depodaki kod, sonuç dosyaları ve `docs/MODEL_SELECTION_PROTOCOL.md`.

### Kanıt düzeyi etiketleri

Her önemli ifadenin yanında kanıt türü belirtilmiştir:

| Etiket | Anlamı |
|---|---|
| **[D]** | Doğrulandı: bu incelemede dosya, kod veya veri üzerinde ölçüldü ya da okundu |
| **[L]** | Literatür: hakemli yayın veya resmî teknik dokümantasyon |
| **[T]** | Teorik çıkarım: fizik veya mimariden türetilen akıl yürütme, henüz ölçülmedi |
| **[H]** | Hipotez: deneyle sınanması gereken öngörü. Sonuç iddiası değildir |

Bu belgede **hiçbir yeni deney sonucu uydurulmamıştır**. Verilen tüm MAE değerleri depodaki mevcut sonuç dosyalarından alınmıştır. Yeni deneyler için yalnızca tasarım ve hipotez sunulur.

### 27.10.2026 revizyonu: amaç açık model karşılaştırmasıdır

Proje önerisindeki tüm zorunlu çıktılar tamamlanmıştır. Kalan hedef, önerinin "Yaygın Etki" bölümündeki **akademik bildiri/makale** çıktısıdır ve makale 30.11.2026'ya kadar gönderilecektir. Bu nedenle genişletilmiş çalışmanın amacı, eski "VGG16 daha iyi" sonucunu açıklamak veya korumak değil, **tüm aday modelleri ve mekanizmaları aynı protokolle yeniden yarıştırmaktır**:

- 10 omurga (VGG11/13/16/19, VGG16-GAP, ResNet18/34/50-V1/50-V2/101), her birinde SE, CBAM ve CA (geç yerleşim) ve VGG16 ile ResNet50'de yerleşim çalışması: toplam **47 aday**.
- Kazanan, test kümesine bakmayan **iç içe seçim** kuralıyla belirlenir; birincil sonuç bu seçim yönteminin yansız hatasıdır.
- Sentetik yarışmanın ilk 3 adayı ve iki resmî model FVEI'de ince ayarlanır; **makale modeli** FVEI doğrulama MAE'si ile seçilir ve seçim commit edildikten sonra kilitli testte değerlendirilir.
- Sonuç VGG16 lehine çıkmayabilir; bu da olduğu gibi raporlanır.

Bağlayıcı ayrıntılar [`docs/EXTENDED_STUDY_PROTOCOL.md`](../EXTENDED_STUDY_PROTOCOL.md) (sürüm 2) içindedir. Bölüm 7, 9, 10 ve 11 bu revizyona göre güncellenmiştir. Bölüm 3–5'teki teknik analiz geçerliliğini korur; ancak oradaki "birincil öneri" ifadeleri artık yarışmadaki **hipotezler** olarak okunmalıdır.

---

## Yönetici Özeti: Danışman Görüşmesinden Önce Bilmeniz Gereken Altı Bulgu

Bu incelemede, danışmanın üç önerisinin (attention, derinlik, çapraz doğrulama) nasıl uygulanacağını doğrudan değiştiren altı bulgu ortaya çıktı:

1. **VGG16–ResNet50 karşılaştırması iki karıştırıcı faktör içeriyor [D].**
   (a) *Regresyon başlığı:* VGG16 başlığı 512×7×7 uzamsal haritayı düzleştirir (25 088 girdi, **12,9 M** eğitilebilir parametre). ResNet50 başlığı ise Global Average Pooling uygular (2 048 girdi, **1,1 M** parametre). VGG16 başlığı konum bilgisini korur, ResNet50 başlığı bu bilgiyi atar.
   (b) *Ön eğitim tarifi:* `ResNet50_Weights.DEFAULT` = `IMAGENET1K_V2`, ağır augmentasyon ve label smoothing ile eğitilmiştir. VGG16 ise `IMAGENET1K_V1` kullanır.
   Dolayısıyla "VGG16 daha iyi" bulgusu yalnızca *derinlik* ya da *residual bağlantı* farkına bağlanamaz.
2. **Hipotezdeki mekanizma mevcut protokolde devrede değil [T].** Hipotez, ResNet50'nin üstünlüğünü residual bağlantıların gradyan akışını iyileştirmesine dayandırıyor. Ancak sentetik protokolde omurga dondurulmuştur ve omurga içinde hiçbir parametre güncellenmez. Bu nedenle residual bağlantıların optimizasyon avantajı bu deneyde zaten ortaya çıkamaz; karşılaştırılan şey ön eğitimli **temsil kalitesidir**.
3. **FRIDA2'de "farklı sahne" sayılan bazı görüntüler, aynı sanal yolun neredeyse aynı bakış açılarıdır [D].** 84 sahne, görüntü ve derinlik benzerliği birlikte > 0,95 eşiğiyle yalnızca **70** bağımsız gruba iner. Mevcut 14 test sahnesinden **4'ünün** eğitim ya da doğrulama tarafında neredeyse aynı bir eşi vardır; örneğin `frida2_000061` (test) ile `frida2_000062` (doğrulama) arasındaki korelasyon 0,999'dur. Sahne bazlı bölme gereklidir, ancak yeterli değildir.
4. **Sentetik etiketler fiziksel olarak tutarlıdır, ama meteorolojik standarttan farklı bir eşik kullanır [D].** Proje Koschmieder'in %2 kontrast eşiğini kullanır. FRIDA yazarlarının kendi sisli görüntüleri ise WMO/CIE standardındaki %5 eşiğiyle (MOR) üretilmiştir. Bu incelemede FRIDA `U080` görüntülerinden β ≈ 0,0375 m⁻¹ ölçüldü; bu değer MOR = 80 m'ye karşılık gelir. Proje etiketlerinin MOR karşılığı **0,766 × etiket** olarak hesaplanır. FVEI ise MOR ölçen PWD22 cihazıyla etiketlenmiştir; iki veri setinin metre değerleri doğrudan aynı ölçekte değildir.
5. **FVEI yalnızca 3 sabit otoyol kamerasından oluşur [L, kaynak yayın].** 500 m sınıfı kaynak yayında "500 ≤ V" olarak tanımlanmıştır; yani bu etiket sağdan sansürlüdür (üst sınır). Projedeki rastgele tabakalı bölme, aynı üç kamerayı hem eğitim hem test kümesine koyar. Kilitli test bu nedenle *kamera içi* genellemeyi ölçer; *yeni kameraya* genelleme ölçülmemiştir. Dosya adlarında kamera veya zaman bilgisi yoktur [D]. **Ancak görüntülerin üst köşesinde ekrana gömülü bir tarih-saat damgası vardır** (ör. "2019-09-19 16:13:52") [D]. Bu damga hem aynı sis olayına ait karelerin eğitim ve test arasında bölünmüş olabileceğini gösterir, hem de (kamera, gün) gruplaması yapılmasını mümkün kılar (protokol Bölüm 8.5).
6. **"ResNet60" standart bir mimari değildir [L].** He ve ark. (2016) ImageNet için 18/34/50/101/152, CIFAR için 20/32/44/56/110/1202 katmanlı ağlar tanımlar. "60" bu ailelerin hiçbirine uymaz ve ImageNet ön eğitimli ağırlığı yoktur. Muhtemelen ResNet-56 (CIFAR) veya ResNet-50 kastedilmiştir. Bu nokta danışmanla nazikçe netleştirilmelidir.

Bu altı bulgu, önerilen birleşik tasarımın (Bölüm 7) omurgasını oluşturur. Üç önemli sonuç çıkar:
- Önce karıştırıcı faktörler kontrol edilmelidir: başlık türü ve ağırlık sürümü.
- Derinlik etkisi yalnızca **aynı aile ve aynı ağırlık tarifi** içinde ölçülmelidir.
- Çapraz doğrulama, sahne yerine **neredeyse-kopya sahne grupları** (FRIDA) ve **kamera** (FVEI) düzeyinde yapılmalıdır.

**Takvim:** Proje için 30.11.2026'ya kadar süre vardır ve makale bu tarihe kadar gönderilecektir. Plan: kod geliştirme 28.10–07.11; sentetik yarışma 02.11–12.11; FVEI finalistleri 13.11–19.11; analiz 16.11–22.11; makale yazımı 02.11'den itibaren paralel, gönderim en geç 30.11 (bkz. Bölüm 9.1). Süre yetmezse hangi blokların bırakılacağı, sonuçlar görülmeden önce protokolde sabitlenmiştir.

---

## Bölüm 1 — Projenin Mevcut Bilimsel ve Teknik Durumu

### 1.1 Onaylanan hedefler (araştırma önerisi)

| Bileşen | Önerideki ifade | Durum |
|---|---|---|
| Temel modeller | VGG16 ve ResNet50, ImageNet ön eğitimli, TL | Tamamlandı [D] |
| Strateji | Derin katmanlar dondurulur, yalnızca regresyon başlığı eğitilir, kayıp MAE | Sentetikte uygulandı [D] |
| Birincil ölçüt | Test MAE, hedef < 100 m | Sentetik ve FVEI'de karşılandı [D] |
| Hipotez | ResNet50, VGG16'dan anlamlı düzeyde düşük MAE üretir | Desteklenmedi; anlamlı fark ters yönde [D] |
| Attention | "Seçilen en iyi mimariye" entegrasyon; B planı SE-Net | VGG16 + CBAM / SE yapıldı (tek split, tek seed) [D] |
| Veri | FRIDA/FRIDA2 → FVEI/FHVI | FRIDA/FRIDA2 + FVEI kullanıldı, FHVI'ye erişilemedi [D] |
| Prototip | Flask API + HTML/CSS | Nihai FVEI checkpoint'i ile çalışıyor; API testleri 6/6 [D] |

### 1.2 Doğrulanmış sonuçlar (depodaki dosyalardan)

**Sentetik, çoklu seed, 14 test sahnesi** (`docs/reports/statistical_analysis.md`):

| Grup | Test MAE ort. ± SS (m) | Bütçe içinde yakınsayan seed |
|---|---:|---:|
| `vgg16_e200_p20` | 53,87 ± 0,81 | 5/5 |
| `resnet50_e200_p20` | 81,41 ± 1,94 | 3/5 |
| `vgg16_e20` / `resnet50_e20` | 63,99 ± 1,31 / 127,64 ± 3,71 | 2/5 / 0/5 |

- Ön kayıtlı protokol kararı: **"VGG16 anlamlı düzeyde daha iyi"**. Fark 27,53 m, %95 GA [7,94; 48,91], Holm p = 0,0419, 14 sahnenin 10'unda VGG16 daha iyi. İki ResNet50 seed'i 200 epoch bütçesinde durmadığı için karar bir uyarı taşır.
- Koşullu ResNet50 + CBAM/SE deneyi, tetikleme koşulu sağlanmadığı için çalıştırılmadı.
- **VGG16 + CBAM/SE** (tek split, seed 42): CBAM farkı +0,90 m (anlamsız), SE farkı +5,72 m (VGG16 lehine, Holm p = 0,0024).

**FVEI kilitli test (482 görüntü):**

| Model | MAE (m) | Not |
|---|---:|---|
| VGG16 FVEI Block5 (nihai) | 25,13 | Validation ile seçildi; nihai model değişmez |
| ResNet50 sentetik→FVEI layer4 | 27,48 | Fark +2,34 m, Holm p = 0,064 (anlamsız) |
| VGG16 ImageNet→FVEI Block5 | 24,33 | Fark −0,80 m, Holm p = 0,070 (anlamsız) |

### 1.3 Danışman önerileri açısından eksikler

| Konu | Mevcut durum | Eksik |
|---|---|---|
| Attention | Tek konum (VGG16 son blok, pool5 öncesi), iki mekanizma, tek seed | Yerleşim ablasyonu yok; mekanizma seçiminin veriye dayalı gerekçesi yok; çok seed/CV yok |
| Derinlik | Yalnızca VGG16 ve ResNet50 | Aile içi derinlik merdiveni yok; başlık ve ağırlık karıştırıcıları kontrol edilmemiş |
| Çapraz doğrulama | Tek sabit sahne bölmesi + 5 eğitim seed'i | Grup K-katlı CV yok; FVEI'de kamera düzeyinde değerlendirme yok |

---

## Bölüm 2 — Veri Setlerinin Ayrıntılı İncelenmesi

### 2.1 Beş kategorili sınıflandırma

| Veri seti | (1) Fiziksel metre etiketi | (2) Seviye/sınıf | (3) Derinlik haritası | (4) Sentetik sis parametresi | (5) Dehazing amaçlı | Bu projede doğru kullanım |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **FRIDA** (18 sahne, 90 görüntü) | – | – | ✔ | ✔ (tek MOR = 80 m) [D] | ✔ (asıl amaç) | Derinlik + açık görüntüden kontrollü sis üretimi |
| **FRIDA2** (66 sahne, 330 görüntü) | – | – | ✔ | ✔ (tek MOR = 80 m) | ✔ | Aynı |
| **Proje sentetik seti** (672) | ✔ (üretim parametresi, %2 eşiği) [D] | – | ✔ | ✔ (8 düzey) | – | Kontrollü mimari / derinlik / attention karşılaştırması |
| **FVEI** (kısmi paylaşım 4 500 → 3 209 kesin + 900 sansürlü) | ✔ (PWD22, MOR) [L] | ✔ (GB/T 31445-2015, 5 sınıf) | – | – | – | Gerçek dünya ince ayar + kilitli test |
| **FHVI** | – (yalnızca seviye) [L] | ✔ | – | – | – | Metre regresyonuna uygun değil; ordinal görev |
| **CIDET VO3** (1 000, tek kamera) | ✔ (elle + meteoroloji) | – | – | – | – | Yardımcı domain-shift deneyi |
| **Benchmark-Visibility** (1 856, 112–20 000 m) | ✔ | – | – | – | – | Yalnızca stres testi |
| Foggy Cityscapes, RESIDE, O-HAZE | – | – | (tahmini) | ✔ | ✔ | Kapsam dışı |

Notlar:
- FRIDA README'si veri setini açıkça kontrast restorasyonu ve görünürlük iyileştirme algoritmalarının değerlendirilmesi için tanımlar [D]. Yani FRIDA bir görüş mesafesi regresyon veri seti **değildir**. Regresyon etiketini proje kendi sis üretim sürecinde oluşturur.
- FHVI, VISOR-NET makalesinde (Xun ve ark., 2022) tanıtılmıştır ve **ayrık seviye etiketleri** ile sınıflandırma görevi olarak kullanılmıştır [L]. FHVI'ye erişilseydi bile metre cinsinden MAE için doğrudan uygun olmayacaktı. Bu, erişilememesinin bilimsel etkisini azaltan bir gerekçe olarak raporlanabilir.

### 2.2 "Derinlik haritası tek başına görüş mesafesi etiketi üretir mi?" — Hayır

**Fiziksel model [L]** (Koschmieder 1924; Middleton 1952; Narasimhan ve Nayar 2002):

$$I(\mathbf{x}) = J(\mathbf{x})\,t(\mathbf{x}) + A\,(1 - t(\mathbf{x})), \qquad t(\mathbf{x}) = e^{-\beta\, d(\mathbf{x})}$$

$$V = \frac{-\ln C_t}{\beta}, \qquad C_t = 0{,}05 \;\Rightarrow\; V_{\text{MOR}} \approx \frac{3{,}0}{\beta}, \qquad C_t = 0{,}02 \;\Rightarrow\; V_{2\%} \approx \frac{3{,}912}{\beta}$$

- $d(\mathbf{x})$ **sahnenin geometrisidir**. $\beta$ ise **atmosferin** özelliğidir. Görüş mesafesi yalnızca $\beta$'ya bağlıdır; derinlik haritası $V$ hakkında bilgi içermez.
- Projede yapılan işlem doğrudur [D, `src/data/generate_visibility_dataset.py`]:
  1. Hedef $V$ seçilir.
  2. $\beta = -\ln(0{,}02)/V$ hesaplanır.
  3. Derinlik haritası yalnızca bu $\beta$ ile sisi **çizmek** için kullanılır.
  Etiket, üretim parametresidir; derinlikten "türetilmemiştir". Önerideki "derinlik haritalarından etiket türetme" ifadesi bu şekilde düzeltilmelidir: *"Derinlik haritaları, bilinen β ile fiziksel sis sentezi için kullanılmış; etiket, sentezde kullanılan görüş mesafesidir."*

**Bu etiketlerin geçerlilik koşulları [T]:**

| Varsayım | Projedeki durum | Sonuç |
|---|---|---|
| Homojen sis (sabit β) | Evet | Heterojen gerçek sise genelleme garanti değil |
| Tekli saçılım, sabit atmosferik ışık $A$ | $A = (1,1,1)$, beyaz gökyüzü | Gece/alacakaranlık ve renkli aydınlatma temsil edilmez |
| Derinlik doğru | Sentetik (simülatör) derinlik, kesin | Gerçekte monoküler derinlik belirsizdir |
| Gökyüzü derinliği | **Sınırlanmış: FRIDA 1 000 m, FRIDA2 500 m** [D]; sınırdaki piksel oranı FRIDA sahne 1'de %27, FRIDA2'de %16–48 | Açık görüntüde gökyüzü zaten beyaz ($J \approx A$) olduğundan etkisi küçüktür; uzak sınır nesneler için kontrol edilmelidir |
| Kamera gürültüsü, sıkıştırma, ton eğrisi | Yok | Gerçek CCTV ile alan farkı büyür (CIDET sıfır-atış MAE 2 259 m) [D] |

**Eşik farkı [D]:**
- FRIDA'nın kendi `U080` (homojen sis) görüntülerinden, açık görüntü ve derinlik haritası kullanılarak üç sahnede β ≈ 0,0375 m⁻¹ kestirildi. Bu değer $V_{\text{MOR}}$ = 79,9 m'ye karşılık gelir. Dolayısıyla "080" adı MOR = 80 m demektir ve FRIDA yazarları %5 eşiğini kullanır.
- Proje etiketleri ise %2 eşiğine göredir: $V_{\text{MOR}} = 0{,}766 \times V_{\text{proje}}$.

| Proje etiketi (m) | 50 | 80 | 100 | 150 | 200 | 300 | 500 | 800 |
|---|---|---|---|---|---|---|---|---|
| MOR karşılığı (m) | 38,3 | 61,3 | 76,6 | 114,9 | 153,2 | 229,7 | 382,9 | 612,7 |

Pratik sonuçlar:
- MAE doğrusal ölçeklenir: sentetik VGG16 MAE'si 53,87 m (%2), MOR ölçeğinde **41,3 m**'dir.
- "MAE < 100 m" hedefinin hangi eşikte ölçüldüğü raporda yazılmalıdır.
- Mevcut etiketler değiştirilmemelidir. `labels.csv`'ye yalnızca ek bir `visibility_mor_m` sütunu eklenebilir; görüntüler aynı kalır, çünkü sisi çizen şey β'dır.

### 2.3 FRIDA/FRIDA2'de sahne bağımsızlığı ve veri sızıntısı [D]

84 açık görüntü (`LIma-*`) ve log-derinlik haritaları 64×48'e indirildi; normalize korelasyonlar hesaplandı. Ön kayıtlı nihai kural `src/data/scene_groups.py` dosyasındadır: iki sahne, görüntü **ve** derinlik korelasyonu birlikte 0,95'i aşarsa bağlanır. Derinlik benzerliği tek başına ayırt edici değildir, çünkü çoğu yol sahnesi benzer bir zemin düzlemi derinliğine sahiptir.

- Tek bağlantılı kümeleme ile 84 sahne **70 gruba** iner (`data/generated/scene_groups.csv`). Çok üyeli gruplar:
  - {frida2 1, 2, 3, 4, 7, 8, 10, 12, 13}
  - {16, 17, 19}
  - {30, 47}
  - {50, 51}
  - {54, 55}
  - {61, 62}
- Görsel kontrolde bu grupların aynı sanal mekânın aynı ya da çok yakın bakış açıları olduğu görüldü (yalnızca araç konumları değişiyor).
- Mevcut bölmede (split seed 42) eğitim veya doğrulama tarafında neredeyse aynı eşi olan test sahneleri:

| Test sahnesi | En benzer eğitim/doğrulama sahnesi | Korelasyon |
|---|---|---:|
| frida2_000061 | frida2_000062 (doğrulama) | 0,999 |
| frida2_000054 | frida2_000055 (doğrulama) | 0,976 |
| frida2_000012 | frida2_000007 (doğrulama), 000013 (eğitim) | 0,975 |
| frida2_000004 | grup {1, 2, 7, 8, 10, 13} | 0,953 |

**Betimleyici gözlem (karar için kullanılmaz):** Mevcut `e200_p20` tahmin dosyalarında, bu 4 sahnedeki ortalama MAE şöyledir:
- VGG16: 45,4 m (diğer 10 sahnede 57,3 m)
- ResNet50: 93,8 m (diğer 10 sahnede 76,4 m)

Örneklem çok küçüktür (4'e karşı 10), dolayısıyla bu bir bulgu değil, yalnızca bir işarettir. Yine de aşağıdaki hipotezle uyumludur:

**[H-Sızıntı]** Uzamsal düzleştirme başlığına sahip VGG16, sahne geometrisini kısmen ezberleyerek neredeyse-kopya test sahnelerinden daha fazla yararlanır. Bu hipotez grup tabanlı CV ile sınanır (Bölüm 6).

**Neden önemli [T]:** Sis görüntüsünde β'yı kestirmek için model, kontrast kaybını **derinliğe göre** yorumlamak zorundadır. Neredeyse aynı derinlik haritasına sahip bir sahneyi eğitimde görmek, modelin "bu sahnede şu satır şu kadar soluk ise V şudur" eşlemesini doğrudan ezberlemesine izin verir. Bu, klasik görüntü tekrarından daha ince bir sızıntıdır.

### 2.4 FVEI: kaynak yayından doğrulanan özellikler [L]

Kaynak: Yang ve ark., *Expert Systems with Applications* 234 (2023) 121151.

| Özellik | Yayındaki bilgi | Bu projeye etkisi |
|---|---|---|
| Kaynak | 3 gerçek otoyol izleme sahnesi | Bağımsız sahne sayısı 3'tür; görüntü sayısı değildir |
| Kamera | Dome kamera (DH-SD6A82C-HN), 1920×1080 | Proje 224×224'e küçültüyor; uzak nesne detayı kaybolur [T] |
| Etiket | PWD22 görüş ölçer, kameraya 50 cm'den yakın; zaman damgası eşleştirmesi | Etiket MOR (%5) cinsinden noktasal ölçümdür; görüntünün tamamındaki sis homojen olmayabilir |
| Seviyeler | GB/T 31445-2015: açık V ≥ 500, düşük 200–500, orta 100–200, yüksek 50–100, yoğun ≤ 50 | **500 m etiketi "≥ 500" anlamındadır (sağdan sansürlü).** Yayın, regresyon aralığını 0–500 m olarak verir. Projedeki "ayrı analiz grubu" yaklaşımı doğrudur; açık soru büyük ölçüde kapanmıştır |
| Ayıklama | Uzmanlar, seviyeyle tutarsız ve sınırda belirsiz görüntüleri silmiş veya düzeltmiş | Veri seti küratörlüdür; gerçek saha başarımı test MAE'sinden kötü olabilir [T] |
| Kapsam | 4 mevsim, 06:00–19:00, farklı hava koşulları | Zaman ve hava, kamera ile birlikte karıştırıcıdır |
| Yazarların bölmesi | %70 / 10 / 20 (yöntemi belirtilmemiş) | Projeyle aynı sınırlılık |

**Bu incelemede doğrulananlar [D]:**
- Kısmi arşivde dosya adı yapısı `seviye-indeks-görüş.jpg` biçimindedir; kamera kimliği ve zaman damgası yoktur.
- Her seviye içinde indeks sırasına göre ardışık etiketlerin korelasyonu 0,01–0,07'dir; karıştırılmış sırayla aynı düzeydedir. Yani indeks zaman sırası değildir ve zaman bloklarıyla gruplama yapılamaz.
- İndeks sırasındaki komşu çiftlerin yaklaşık %46–47'si farklı bölmelere düşmüştür.

**Sonuç:** Kilitli test MAE'si (25,13 m), **aynı 3 kamera içindeki** genellemeyi ölçer. Yeni bir kameraya genelleme, ancak kamera kimliği kurtarılırsa Leave-One-Camera-Out ile ölçülebilir (Bölüm 6.4). Bu sınırlılık sonuç raporunda zaten "sahne/kamera kimliği yok" diye geçiyor; yayın bilgisiyle **"3 kamera"** olarak somutlaştırılmalıdır.

### 2.5 Veri setleri ortak bir regresyon problemi altında birleştirilebilir mi? — Hayır

Gerekçeler [D/L]:
1. **Farklı eşikler:** Proje sentetik seti %2, FVEI ve PWD22 MOR (%5) kullanır.
2. **Farklı aralıklar:** Sentetik 50–800, FVEI 12–499 (+ ≥ 500 sansürlü), Benchmark 112–20 000 m.
3. **Farklı etiket türleri:** sansürlü ve seviye etiketleri metre etiketiyle karıştırılamaz.
4. **Farklı ölçüm süreçleri:** sentetik parametre, noktasal ölçer, elle etiket.

**Önerilen çözüm (projenin amacını korur):** Her veri seti kendi görevinde kalır.

| Görev | Veri | Soru | Ölçüt |
|---|---|---|---|
| G1 — Kontrollü karşılaştırma | Proje sentetik seti, grup CV | Mimari, derinlik ve attention etkisi | MAE (%2 ve MOR ölçeğinde) |
| G2 — Gerçek dünya uyarlaması | FVEI (kesin etiketli) | Seçilen modelin gerçek performansı | Kilitli test MAE (tek sefer, mevcut) |
| G3 — Dış geçerlilik | CIDET, Benchmark, FRIDA `U/K/L/M080` | Sıralama ve monotonluk korunuyor mu? | Spearman ρ, sınıf içi sapma; ham MAE karşılaştırılmaz |

**Ek ve ucuz bir fizik testi [T]:** FRIDA'nın orijinal `U080` (homojen), `K080` (heterojen), `L080` (bulutlu) ve `M080` (bulutlu heterojen) görüntülerinin MOR değeri 80 m olarak bilinir; proje ölçeğinde bu 104,4 m'ye karşılık gelir. Sentetikte eğitilmiş modellerin bu 4 × 84 görüntüdeki tahmin dağılımı, **sis heterojenliğine dayanıklılığın** kontrollü bir ölçüsüdür. Bu test için yeniden etiketleme gerekmez.

---

## Bölüm 3 — Attention Mekanizmalarının Teknik Karşılaştırması

### 3.1 Temel kavramlar

**Özellik haritası:** Bir CNN katmanının çıktısı $X \in \mathbb{R}^{C \times H \times W}$'dır. $C$ kanal sayısı, yani öğrenilmiş filtre sayısıdır. $H \times W$ ise uzamsal çözünürlüktür. Her kanal bir "özellik dedektörünün" görüntü üzerindeki yanıt haritasıdır.

**Attention (CNN'de):** Girdiye bağlı ağırlıklarla özellikleri yeniden ölçeklendirme işlemidir. Genel biçim:

$$Y = g(X) \odot X$$

Burada $g(X) \in (0,1)$ bir kapı (gate) işlevi görür.

| Tür | Ağırlık tensörünün şekli | Ne seçer? |
|---|---|---|
| Kanal attention | $C \times 1 \times 1$ | *Hangi özellik* önemli |
| Uzamsal attention | $1 \times H \times W$ | *Nerede* önemli |
| Koordinat (eksen) attention | $C \times H \times 1$ ve $C \times 1 \times W$ | Hangi özellik, *hangi satır / sütunda* |
| Self-attention (non-local) | $HW \times HW$ ilişki matrisi | Her konumun diğer tüm konumlarla etkileşimi (global) |

- **Global ve yerel attention:** SE ve ECA gibi kanal yöntemleri GAP ile *global* bir özet çıkarır. CBAM'ın uzamsal kolu 7×7 evrişimle *yereldir*. Non-local yöntem *tam global* ilişki kurar.
- **Feature recalibration (Hu ve ark., 2018):** Kanal yanıtlarının, bütün görüntüden elde edilen bağlama göre yeniden ölçeklenmesidir.

**Gradyan akışı [T]:** $Y = s \odot X$ için

$$\frac{\partial L}{\partial X} = s \odot \frac{\partial L}{\partial Y} + \Big(\frac{\partial s}{\partial X}\Big)^{\!\top}\Big(X \odot \frac{\partial L}{\partial Y}\Big)$$

İlk terim $s \in (0,1)$ ile ölçeklenir. Bunun üç sonucu vardır:
1. Sigmoid kapıları başlangıçta ≈ 0,5 değerindedir; aktivasyonları ve gradyanı yaklaşık yarıya indirir.
2. Residual olmayan (VGG) bir ağda birden çok kapı üst üste konursa sinyal katlanarak zayıflar.
3. ResNet'te SE ve CBAM, *residual dalda ve toplamadan önce* uygulanır: $x_{l+1} = x_l + s \odot F(x_l)$. Böylece kimlik yolu korunur ve gradyan $x_l$'ye kapıdan geçmeden ulaşır (Hu ve ark., 2018; Woo ve ark., 2018).

**Dondurulmuş omurga için kritik pratik nokta [T]:** Bu projede omurga dondurulmuştur. Ağın *ortasına* eklenen bir kapı, sonraki dondurulmuş katmanların girdi dağılımını değiştirir (ölçek ≈ 0,5). Bu katmanlar ve ResNet'teki BatchNorm istatistikleri böyle bir girdiye göre eğitilmemiştir. Çözüm, **sıfır başlatmalı artık kapıdır** (DANet'teki γ = 0 başlatmasının benzeri; Fu ve ark., 2019):

$$Y = (1-\gamma)\,X + \gamma\,(g(X) \odot X), \qquad \gamma_{\text{başlangıç}} = 0$$

γ = 0'da çıktı girdinin aynısıdır; γ = 1'de standart attention modülü elde edilir.

Başlangıçta model önceden eğitilmiş ağla birebir aynıdır. Kapı yalnızca kayıp azaldıkça devreye girer. Gradyan dondurulmuş katmanlardan geçebilir; bu katmanlar güncellenmez ama geri yayılımı engellemez. Bu nedenle orta katmandaki bir kapı, dondurulmuş protokol içinde de eğitilebilir.

### 3.2 Mekanizmalar

Aşağıdaki parametre sayıları, projedeki uygulamalar ve standart tanımlar için bu incelemede hesaplandı [D]. $r$ indirgeme oranıdır.

#### (a) Squeeze-and-Excitation (SE) — Hu, Shen, Sun (CVPR 2018)

- **Prensip:** GAP → iki katmanlı darboğaz MLP → sigmoid → kanal ağırlıkları.
- **Formül:** $z_c = \frac{1}{HW}\sum_{i,j} x_c(i,j)$, $\; s = \sigma(W_2\,\delta(W_1 z))$, $\; y_c = s_c\, x_c$. Burada $W_1 \in \mathbb{R}^{C/r \times C}$ ve $W_2 \in \mathbb{R}^{C \times C/r}$'dir.
- **Maliyet:** $2C^2/r$ parametre. C = 512 için 32 768, C = 2 048 için 524 288. FLOPs ihmal edilebilir.
- **VGG16:** Blok çıkışında (pool öncesi) uygulanır.
- **ResNet:** Bottleneck'in son BN'sinden sonra, toplamadan önce. Hu ve ark.'nın ablasyonunda (TPAMI sürümü) toplama sonrası yerleşim (SE-POST) standart yerleşimden kötü, PRE ve Identity varyantları ise benzer çıkmıştır.
- **Görüş mesafesi açısından:** Sis global bir olgudur; GAP, homojen sisin genel kontrast ve parlaklık düzeyini iyi özetler [T].
- **Zayıflık:** GAP **konum bilgisini tamamen siler**. Sisin derinlikle, yani görüntü satırıyla artan etkisini ayırt edemez [T]. Projede VGG16 son bloğunda test MAE'sini 5,72 m kötüleştirdi (tek split) [D].

#### (b) CBAM — Woo ve ark. (ECCV 2018)

- **Prensip:** Ardışık iki adım: önce kanal, sonra uzamsal attention.
- **Formül:**
  - $M_c = \sigma(\text{MLP}(\text{AvgPool}(F)) + \text{MLP}(\text{MaxPool}(F)))$, $\; F' = M_c \odot F$
  - $M_s = \sigma(f^{7\times7}([\text{AvgPool}_c(F'); \text{MaxPool}_c(F')]))$, $\; F'' = M_s \odot F'$
- **Maliyet:** $2C^2/r + 98$. C = 512 için 32 866.
- **Görüş mesafesi açısından:** MaxPool kolu, sis altında hâlâ görünen güçlü kenarlara (uzak nesnelere) duyarlıdır. Uzamsal kol "nerede" sorusunu yanıtlar [T].
- **Zayıflık:** Uzamsal haritayı kanal ortalamasından 7×7 *yerel* evrişimle üretir; açık bir konum (satır) sinyali yoktur. VGG16 blok 5'te (14×14) alıcı alan zaten 196 piksel, yani görüntünün neredeyse tamamıdır [D]. Bu ölçekte "yerel uzamsal seçim" anlamını büyük ölçüde yitirir [T]. Projede anlamlı fark üretmedi [D].

#### (c) ECA — Wang ve ark. (CVPR 2020)

- **Prensip:** SE'deki darboğaz MLP yerine, GAP vektörü üzerinde $k$ boyutlu 1B evrişim kullanır. Boyut indirgemesi yoktur.
- **Formül:** $\omega = \sigma(\text{C1D}_k(\text{GAP}(X)))$, $\; k = \left|\frac{\log_2 C}{\gamma} + \frac{b}{\gamma}\right|_{\text{tek}}$, $\gamma = 2$, $b = 1$.
- **Maliyet:** Yalnızca $k$ parametre (C = 512 için 5, C = 2 048 için 7).
- **Değerlendirme:** Bilgi kaynağı SE ile aynıdır (GAP), yani konumsuzdur. SE'den farklı bir hipotez sınamaz; yalnızca daha ucuzdur. **Ana deneye alınması önerilmez.** Kaynak kalırsa SE'nin "parametre kontrollü" eşi olarak eklenebilir.

#### (d) Coordinate Attention (CA) — Hou, Zhou, Feng (CVPR 2021)

- **Prensip:** GAP yerine **iki eksen boyunca ayrı** havuzlama yapar ve konum bilgisini kanal attention'a gömer.
- **Formül:**
  - $z^h_c(h) = \frac{1}{W}\sum_{w} x_c(h,w)$ (her satırın ortalaması → $C \times H \times 1$)
  - $z^w_c(w) = \frac{1}{H}\sum_{h} x_c(h,w)$ (her sütunun ortalaması → $C \times 1 \times W$)
  - $f = \delta(\text{BN}(F_1([z^h; z^w]))) \in \mathbb{R}^{C/r \times (H+W)}$
  - $g^h = \sigma(F_h(f^h))$, $\; g^w = \sigma(F_w(f^w))$
  - $y_c(i,j) = x_c(i,j)\; g^h_c(i)\; g^w_c(j)$
  - Orijinal makalede $r = 32$ ve ara boyut $\max(8, C/r)$.
- **Maliyet:** C = 512 için ≈ 24,6 bin, C = 2 048 için ≈ 393 bin parametre [D]. Yani SE'den daha hafiftir.
- **Görüş mesafesi açısından — fiziksel gerekçe [T/L]:**
  - Düz bir yol sahnesinde ufkun altındaki satırlarda derinlik yaklaşık $d(v) \approx \lambda / (v - v_h)$ ilişkisini izler. Burada $v_h$ ufuk satırıdır (Hautière ve ark., 2006).
  - Dolayısıyla geçirgenlik $t(v) = e^{-\beta d(v)}$ **ağırlıklı olarak satırın fonksiyonudur**.
  - Hautière ve ark. bu ilişkiden kapalı bir formül türetir: parlaklık profilinin büküm noktası $v_i$'den $V = 3\lambda / (2(v_i - v_h))$.
  - CA'nın satır havuzlaması $z^h$, tam olarak bu **satır profilini** her kanal için oluşturur. Yani mekanizmanın endüktif yanlılığı, problemin fiziğiyle örtüşür.
  - SE, ECA ve GAP başlığı bu bilgiyi atar.
- **Zayıflık:** Heterojen sis, yani yatay yönde değişen sis, ve eğimli kamera açısı satır varsayımını bozar. Sütun kolu $g^w$ bunu kısmen telafi eder. Yalnızca 7 satırlık haritalarda (ResNet layer4) satır çözünürlüğü kabadır.

#### (e) BAM — Park ve ark. (BMVC 2018)

- **Prensip:** Kanal ve uzamsal attention **paralel** çalışır ve toplanır: $F' = F + F \odot \sigma(M_c(F) + M_s(F))$. Uzamsal kol 1×1 indirgeme, iki 3×3 genişletilmiş (dilation = 4) evrişim ve 1×1'den oluşur.
- **Yerleşim:** Orijinal makalede aşama geçişlerinde (pooling noktaları, "bottleneck of the network") kullanılır.
- **Maliyet:** C = 512, r = 16 için ≈ 68 bin (yaklaşık) [T].
- **Değerlendirme:** Artık biçimi ($F + F\odot M$) dondurulmuş omurga için avantajlıdır. Ancak CBAM ile aynı bilgi kaynaklarını kullanır ve ek bir hipotez getirmez. Yerleşim fikri (aşama geçişleri) Bölüm 4'te dikkate alınmıştır. **Ana deneye alınmaz.**

#### (f) Non-local (self-attention) — Wang, Girshick, Gupta, He (CVPR 2018)

- **Formül:** $y_i = \frac{1}{\mathcal{C}(x)}\sum_j f(x_i, x_j)\, g(x_j)$, $\; z_i = W_z y_i + x_i$. Gömülü Gauss biçiminde $f = e^{\theta(x_i)^\top \phi(x_j)}$ (softmax).
- **Maliyet:** Parametre ≈ $2C^2$ (C = 512 için 524 bin, C = 2 048 için 8,4 M) [T]. Hesap $\mathcal{O}((HW)^2 C')$ büyür. 14×14'te (196 konum) önemsizdir. 56×56'da (3 136 konum) görüntü başına 9,8 M elemanlı ilişki matrisi oluşur; 4 GB VRAM ve batch 16 için risklidir.
- **Değerlendirme:** Global bağlamı açıkça modeller. Ancak 70 bağımsız sahne grubu (FRIDA) ve 3 kamera (FVEI) ile çok veri gerektiren ve ezberlemeye açık bir yapıdır [T]. **Önerilmez.** Gerekirse yalnızca 14×14 aşamasında tek modül olarak "üst sınır" deneyi yapılabilir.

### 3.3 Özet karşılaştırma tablosu

| Mekanizma | Bilgi | Konum bilgisi | Parametre (C = 512) | Parametre (C = 2 048) | VGG16 uyumu | ResNet50 uyumu | Bu problem için beklenti |
|---|---|---|---:|---:|---|---|---|
| SE | Kanal (GAP) | Yok | 32,8 bin | 524 bin | Blok çıkışı | Bottleneck içi (standart) | Global sis düzeyi; konum kaybı |
| CBAM | Kanal + yerel uzamsal | Örtük | 32,9 bin | 524 bin | Blok çıkışı | Bottleneck içi | Kenar/nesne vurgusu; geç aşamada sınırlı |
| ECA | Kanal (GAP) | Yok | 5 | 7 | Blok çıkışı | Bottleneck içi | SE ile aynı hipotez |
| **CA** | Kanal + **satır/sütun** | **Açık** | ≈ 24,6 bin | ≈ 393 bin | Blok çıkışı | Bottleneck içi veya aşama çıkışı | **Derinlik–satır–geçirgenlik ilişkisiyle uyumlu** |
| BAM | Kanal + genişletilmiş uzamsal (paralel) | Örtük | ≈ 68 bin | – | Aşama geçişi | Aşama geçişi | CBAM'a benzer |
| Non-local | Global ilişkiler | Örtük | ≈ 524 bin | ≈ 8,4 M | Geç aşama | layer3/4 | Veri azlığında ezber riski |

### 3.4 Veriye dayalı seçim: hangi görsel bilgi gerçekten görüş mesafesiyle ilişkili?

| Görsel özellik | Fiziksel ilişki | Sınıf |
|---|---|---|
| Kontrastın derinlikle üstel azalması $C(d) = C_0 e^{-\beta d}$ | Doğrudan $\beta$'yı tanımlar | **Fiziksel** [L] |
| Atmosferik ışığın (airlight) ufka doğru artışı, $A(1-t)$ | Doğrudan | **Fiziksel** [L] |
| Renk doygunluğu kaybı | $t$ ile karışım | **Fiziksel** (sonuç) [T] |
| Uzak kenarların, yani yüksek frekansın kaybolduğu satır | $V$ ile monoton ilişki | **Fiziksel**, geometriye bağlı [L, Hautière 2006] |
| Dark channel ≈ $1 - t$ | Dark channel önsel varsayımı altında | Yarı-fiziksel [L, He ve ark. 2009] |
| Ufuk çizgisi | Ölçek için gerekli (metrik dönüşüm) | Geometrik bağlam |
| Yol işaretleri ve referans nesneleri | Boyutları biliniyorsa metrik ölçek verir | Koşullu ipucu |
| Gökyüzü bölgesi | Homojen siste $A$'yı verir, $\beta$ hakkında bilgi **vermez** | **Kısayol riski** [T] |
| Araçlar ve trafik yoğunluğu | Sisle nedensel ilişki yok | **Karıştırıcı** |
| Gündüz/gece, aydınlatma | FVEI'de kamerayla birlikte değişir | **Karıştırıcı** |
| Düşük frekanslı parlaklık eğimi | Airlight profilini taşır | Fiziksel [T] |

**Sonuç ve seçim:**
- Bu problemde bilgi **satır yönünde düzenlenmiştir**: derinlik satırla, geçirgenlik derinlikle değişir.
- Konumu koruyan ve satır profilini açıkça çıkaran **Coordinate Attention**, mevcut SE ve CBAM'dan farklı ve fiziğe dayalı **sınanabilir** bir hipotez getirir. Ana yeni mekanizma olarak önerilir.
- SE (önerinin B planı) ve CBAM (mevcut) kontrol koşulları olarak kalır.
- Böylece üç mekanizma üç farklı hipotezi temsil eder:
  - global kanal (SE)
  - yerel uzamsal (CBAM)
  - eksen-konumsal (CA)

**[H-CA1]** CA, aynı yerleşimde SE'den daha düşük MAE verir, çünkü SE satır bilgisini atar.

**[H-CA2]** CA'nın katkısı, GAP başlıklı modellerde (ResNet, VGG16-GAP) düzleştirme başlıklı VGG16'ya göre daha büyüktür. Düzleştirme başlığı satır bilgisini zaten korur. Bu hipotez, Bölüm 1'deki başlık karıştırıcısıyla doğrudan bağlantılıdır.

Attention'ın performansı **mutlaka artıracağı varsayılmaz**. Projedeki iki önceki deneyde (CBAM, SE) artış görülmedi [D].

---

## Bölüm 4 — Attention Yerleşim Analizi

### 4.1 VGG16 tensör ve alıcı alan haritası (224×224 girdi) [D]

`features` indeksleri torchvision VGG16'ya göredir. Alıcı alan (RF) bu incelemede hesaplandı.

| Aşama | `features` indeksi | Çıkış (pool öncesi) | Pool sonrası | RF (pool öncesi) | Temsil |
|---|---|---|---|---:|---|
| Blok 1 | 0–3 (+ pool 4) | 64×224×224 | 64×112×112 | 5 px | Kenar, renk |
| Blok 2 | 5–8 (+ pool 9) | 128×112×112 | 128×56×56 | 14 px | Doku |
| Blok 3 | 10–15 (+ pool 16) | 256×56×56 | 256×28×28 | 40 px | Yerel kontrast, desen |
| Blok 4 | 17–22 (+ pool 23) | 512×28×28 | 512×14×14 | 92 px | Nesne parçaları |
| Blok 5 | 24–29 (+ pool 30) | 512×14×14 | 512×7×7 | 196 px | Nesne/sahne düzeyi (ImageNet'e özgü) |
| avgpool + başlık | – | 512×7×7 → düzleştirme 25 088 | – | 212 px | **Konum korunur** |

### 4.2 ResNet50 tensör ve alıcı alan haritası [D]

| Aşama | Yapı | Çıkış | RF | Not |
|---|---|---|---:|---|
| Stem | conv 7×7/2 + BN + ReLU + maxpool | 64×56×56 | 11 | – |
| conv2_x (`layer1`) | 3 bottleneck, [64, 64, 256] | 256×56×56 | 35 | – |
| conv3_x (`layer2`) | 4 bottleneck, [128, 128, 512] | 512×28×28 | 91 | – |
| conv4_x (`layer3`) | 6 bottleneck, [256, 256, 1024] | 1 024×14×14 | 267 | RF görüntüyü aşar |
| conv5_x (`layer4`) | 3 bottleneck, [512, 512, 2048] | 2 048×7×7 | 427 | – |
| GAP + başlık | – | 2 048 | – | **Konum silinir** |

**Bottleneck içi akış:** $x \to$ 1×1 ($C/4$) → BN → ReLU → 3×3 ($C/4$) → BN → ReLU → 1×1 ($C$) → BN → **[attention burada]** → $+\,x$ → ReLU.

### 4.3 Aday yerleşimlerin değerlendirilmesi

Danışmanın sorduğu 10 soru, her aday yerleşim için ayrı ayrı yanıtlanmıştır.

| # | Aday | (1) Giriş/çıkış | (2) Residual öncesi/sonrası | (3–5) Harita | (6) Aşama etkisi | (7–8) Modül ve eğitilen parametre | (9) Ön eğitime etkisi | (10) Maliyet |
|---|---|---|---|---|---|---|---|---|
| V-L | VGG16 Blok 5 çıkışı, pool5 öncesi (**mevcut CBAM/SE konumu**) | Blok çıkışı | – (residual yok) | 512×14×14, RF 196 | Geç: anlamsal özellikler, 14 satır | Tek modül; kapı + başlık | Sonrasında yalnızca pool var; dağılım kayması yok | Çok düşük |
| V-M | VGG16 Blok 4 çıkışı, pool4 öncesi | Blok çıkışı | – | 512×28×28, RF 92 | Orta: nesne parçaları, 28 satır | Tek modül; kapı + γ + başlık | Blok 5 dondurulmuş → **sıfır başlatmalı artık kapı şart** | Düşük; geri yayılım Blok 5'ten geçer |
| V-E | VGG16 Blok 3 çıkışı, pool3 öncesi | Blok çıkışı | – | 256×56×56, RF 40 | Erken: yerel kontrast, 56 satır (en ince satır çözünürlüğü) | Tek modül | Blok 4–5 dondurulmuş → artık kapı şart | Orta (aktivasyon belleği) |
| V-P | Pool katmanından sonra | Pool sonrası | – | Yarı çözünürlük | Pool öncesinin kaba eşdeğeri | – | – | **Önerilmez:** maxpool zaten seçicidir; pool öncesi uygulamak orijinal makalelerle tutarlıdır |
| V-H | Regresyon başlığında (düzleştirme öncesi 7×7) | – | – | 512×7×7 | Yalnızca 7 satır | – | – | V-L'nin daha kaba hâli; **önerilmez** |
| R-L | ResNet50 `layer4` çıkışı, GAP öncesi (**ön kayıtlı koşullu deneydeki konum**) | Aşama çıkışı | Toplama + ReLU sonrası | 2 048×7×7, RF 427 | Geç; 7 satır | Tek modül | Sonrasında yalnızca GAP; kayma yok | 524 bin (SE) / 393 bin (CA) |
| R-M | ResNet50 `layer3` çıkışı | Aşama çıkışı | Toplama sonrası | 1 024×14×14, RF 267 | Orta; 14 satır | Tek modül + γ | `layer4` (BN'li) dondurulmuş → **artık kapı şart** | ≈ 98 bin (CA) |
| R-B | ResNet50 `layer4` içindeki 3 bottleneck'in her birinde, toplama öncesi (SE-ResNet standardı) | Residual dal | **Toplama öncesi** (Hu ve ark. ablasyonu) | 2 048×7×7 | Geç; çoklu | 3 modül | Kimlik yolu korunur; γ = 0 ile başlangıçta özdeş | 3 × modül |
| R-S | Stem / `layer1` | – | – | 256×56×56 | Çok erken | – | – | **Önerilmez:** gürültüye duyarlı, düşük anlamsal içerik, en yüksek bellek; 4 GB için risk |

**Gerekçe özeti [T]:**
- *Erken aşamalar* (V-E) sisin fiziksel imzasını taşır: yerel kontrast ve kenar kaybı. Satır çözünürlüğü en yüksektir (56). Ancak attention'ın yeniden ağırlıklandırdığı özellikler, ardından gelen dondurulmuş ImageNet katmanlarınca nesne odaklı biçimde işlenir.
- *Geç aşamalar* (V-L, R-L) başlığa en yakındır ve dağılım kayması yaratmaz. Ancak ImageNet'e özgü, sisten görece bağımsız anlamsal özellikler içerir (Yosinski ve ark., 2014). RF görüntünün tamamına yaklaştığı için uzamsal seçim zayıflar.
- Hangisinin daha iyi olduğu **ampirik bir sorudur**. Bölüm 7'de tasarlanan V-E / V-M / V-L ablasyonu bu soruyu yanıtlar.

### 4.4 Yerleşim önerisi (danışmana sunulacak net ifade)

> **Birincil öneri:** Coordinate Attention (r = 32), VGG16'nın **Blok 4 çıkışına, pool4'ten önce** (512×28×28 özellik haritası, alıcı alan 92 px) tek modül olarak, sıfır başlatmalı artık biçimde ($Y = (1-\gamma)X + \gamma\,(g^h \odot g^w \odot X)$, γ₀ = 0) yerleştirilir. Omurga dondurulmuş kalır; yalnızca CA parametreleri, γ ve regresyon başlığı eğitilir.
>
> **Gerekçe:** Bu aşama, (i) yerel kontrast kaybını temsil edebilecek kadar sığ (RF 92 px), (ii) Blok 5'e göre iki kat satır çözünürlüğüne sahip (28 satır) ve (iii) ImageNet'in nesne düzeyi özelliklerine yeterince yakın olduğu için fiziksel ve anlamsal bilgi arasında bir denge noktasıdır. CA'nın satır havuzlaması bu haritada her kanal için 28 noktalı bir "satır profili" çıkarır. Düz yol geometrisinde bu profil, derinliğe bağlı geçirgenlik $t(v)$ eğrisinin bir temsilidir.
>
> **Doğrulama:** Bu öneri, Blok 3 (56×56) ve Blok 5 (14×14, mevcut CBAM/SE konumu) ile karşılaştırılan önceden kayıtlı bir yerleşim ablasyonunun **hipotezidir**. Sonuç değildir. Blok 4 deney sonunda daha iyi çıkmazsa bu da olduğu gibi raporlanır.

ResNet50 için (RQ3, mimariler arası tutarlılık) iki aday denenir:
- R-M: `layer3` çıkışı, 14 satır, artık kapı
- R-L: `layer4` çıkışı, mevcut ön kayıtlı konum

Tek modül ilkesi korunur. Çoklu modül (R-B veya V-E + V-M + V-L) yalnızca tek modüllü bir yerleşim anlamlı katkı sağlarsa, ikincil bir deney olarak açılır. 70 grup ve 464 görüntü ölçeğinde her ek modül, ezber riskini artırır [T].

---

## Bölüm 5 — CNN Mimarileri ve Derinlik Analizi

### 5.1 VGG ailesi [D: torchvision 0.28 metadata ve bu incelemedeki parametre sayımı]

| Model | Evrişim katmanı (blok başına) | Toplam ağırlık katmanı | Evrişim gövdesi parametresi | GFLOPs (224) | ImageNet top-1 (V1) | Son harita |
|---|---|---:|---:|---:|---:|---|
| VGG11 | 1-1-2-2-2 = 8 | 11 | 9,22 M | 7,61 | 69,02 | 512×7×7 |
| VGG13 | 2-2-2-2-2 = 10 | 13 | 9,40 M | 11,31 | 69,93 | 512×7×7 |
| VGG16 | 2-2-3-3-3 = 13 | 16 | 14,71 M | 15,47 | 71,59 | 512×7×7 |
| VGG19 | 2-2-4-4-4 = 16 | 19 | 20,02 M | 19,63 | 72,38 | 512×7×7 |

- Tüm VGG'lerde son harita aynıdır (512×7×7). Bu yüzden **aynı başlık birebir kullanılır** ve derinlik aile içinde temiz biçimde izole edilir.
- VGG16 → VGG19 farkı yalnızca Blok 3, 4 ve 5'e eklenen birer evrişimdir. Bu en temiz derinlik karşılaştırmasıdır.
- Hepsi yalnızca `IMAGENET1K_V1` ağırlığıyla gelir; ağırlık tarifi eşittir.

### 5.2 ResNet ailesi [D]

| Model | Blok türü | Blok sayısı (conv2–5) | Omurga parametresi (fc hariç) | GFLOPs | Top-1 V1 / V2 | Özellik boyutu |
|---|---|---|---:|---:|---|---:|
| ResNet18 | Basic (3×3, 3×3) | 2-2-2-2 | 11,18 M | 1,81 | 69,76 / – | 512 |
| ResNet34 | Basic | 3-4-6-3 | 21,28 M | 3,66 | 73,31 / – | 512 |
| ResNet50 | Bottleneck (1×1, 3×3, 1×1) | 3-4-6-3 | 23,51 M | 4,09 | 76,13 / **80,86** | 2 048 |
| ResNet101 | Bottleneck | 3-4-**23**-3 | 42,50 M | 7,80 | 77,37 / 81,89 | 2 048 |
| ResNet152 | Bottleneck | 3-8-36-3 | 58,14 M | 11,51 | 78,31 / 82,28 | 2 048 |

**BasicBlock ve Bottleneck farkı:**
- BasicBlock iki 3×3 evrişimden oluşur; çıkış kanalı girişe eşittir (genişleme 1).
- Bottleneck önce 1×1 ile kanalı dörtte birine indirir, 3×3 ile işler, sonra 1×1 ile 4 katına çıkarır (genişleme 4).
- Böylece ResNet50, ResNet34'ten daha derin olduğu hâlde benzer FLOPs'a sahiptir. Ancak özellik boyutu da değişir (512 → 2 048).
- **Bu yüzden ResNet34 → ResNet50 geçişi yalnızca derinlik değildir; blok türü ve özellik boyutu da değişir [T].**
- **ResNet50 → ResNet101** yalnızca conv4_x'teki blok sayısını (6 → 23) değiştirir: aynı blok türü, aynı özellik boyutu. ResNet ailesindeki **en temiz derinlik karşılaştırmasıdır**.

**"ResNet60" [L]:**
- He ve ark. (2016), ImageNet için 18/34/50/101/152 katmanlı ağlar tanımlar.
- CIFAR-10 için 6n + 2 kuralıyla 20/32/44/56/110/1202 katmanlı ağlar tanımlar. 60 bu kurala uymaz.
- torchvision, timm ve orijinal yayında "ResNet-60" yoktur.
- Özel bir ResNet-60 kurulsa **ImageNet ön eğitimli ağırlığı olmaz**; bu da projenin transfer öğrenme eşitliğini bozar.
- Danışmana önerilecek ifade: *"Standart, ön eğitimli bir ResNet60 bulunmadığı için ResNet ailesinde derinlik etkisini 18–34–50–101 merdiveniyle inceleyeceğiz. ResNet50→101 karşılaştırması, blok türü sabitken yalnızca derinliğin arttığı en kontrollü durumdur."*

### 5.3 Derinliğin etkisi: bu projeye özgü analiz

| Konu | Genel literatür | Bu projedeki durum |
|---|---|---|
| Temsil kapasitesi | Derinlik daha soyut, hiyerarşik özellik üretir (Yosinski ve ark., 2014) | Sis bilgisi düşük/orta düzeyde; derin özellikler daha ImageNet'e özgüdür → derinlik artışı yararlı olmayabilir [H] |
| Kaybolan/patlayan gradyan | Bengio ve ark. (1994); Glorot ve Bengio (2010) | **Dondurulmuş omurgada geri yayılım omurgada parametre güncellemez → konu dışı** [T] |
| Degradation problemi | Düz ağlarda derinlik artınca eğitim hatası da artar (He ve ark., 2016) | Yalnızca uçtan uca eğitimde geçerli; burada omurga eğitilmiyor [T] |
| Residual öğrenme | Kimlik yolu optimizasyonu kolaylaştırır; ağ sığ yolların topluluğu gibi davranır (Veit ve ark., 2016) | Etkisi yalnızca ön eğitim sırasında kalıcı izlerle (temsil kalitesi) görülür |
| Veri büyüklüğü ve kapasite | Küçük veride büyük modeller her zaman daha iyi aktarılmaz (Raghu ve ark., 2019) | Bağımsız birim ≈ 70 grup; eğitilebilir parametre başlıkta (1,1–12,9 M) → kapasiteyi başlık belirler |
| ImageNet doğruluğu ve aktarım | Sabit özellik aktarımında, ImageNet'te başarıyı artıran düzenlileştirmeler (label smoothing vb.) aktarımı zayıflatabilir (Kornblith ve ark., 2019) | **ResNet50 V2 tarifi tam bu türdendir** → V1 ve V2 karşılaştırması gerekli [H] |
| Çıkarım süresi | FLOPs ile kabaca orantılı | VGG19 (19,6 GFLOPs) ile ResNet18 (1,8) arasında yaklaşık 10 kat fark; AUS için ikincil ölçüt |

**Bu projede "derinlik" sorusunun doğru biçimi [T]:**
> "Dondurulmuş, ImageNet ön eğitimli bir özellik çıkarıcının derinliği, aynı aile ve aynı ağırlık tarifi içinde, sabit bir regresyon başlığıyla elde edilen görüş mesafesi MAE'sini nasıl etkiler?"

Bu ifade, residual bağlantıların optimizasyon etkisini değil, **ön eğitimli temsilin** derinlikle değişimini ölçtüğünü açıkça söyler. Danışman sorduğunda bu ayrım bilimsel olarak savunulabilir.

### 5.4 Önerilen model alt kümesi

| Model | Karar | Gerekçe |
|---|---|---|
| VGG11, VGG13, VGG16, VGG19 | **Dahil** | Aynı başlık ve ağırlık tarifi; eğilim için 4 nokta; özellik önbelleğiyle ucuz |
| ResNet18, ResNet34 | **Dahil** | Basic blok; ResNet50'den düşük kapasite; AUS için hafif aday |
| ResNet50 (V1 **ve** V2) | **Dahil** | Resmî model (V2) + derinlik merdiveni için tarif eşitliği (V1) |
| ResNet101 (V1) | **Dahil** | 50 → 101: en temiz derinlik testi; çıkarım için 4 GB'ye sığar, özellik önbelleğiyle eğitim maliyeti düşük |
| ResNet152 | Dışarıda | Getirisi düşük, maliyeti yüksek; 101 eğilimi zaten gösterir |
| "ResNet60" | Dışarıda | Standart değil, ön eğitimli ağırlığı yok |
| VGG16-BN, Wide-ResNet, ResNeXt | Dışarıda | Derinlik değil genişlik veya normalizasyon değişkenleri; kapsam genişlemesi |

**Ağırlık kuralı:** Derinlik merdivenlerinde **tüm ResNet'ler `IMAGENET1K_V1`** kullanır, çünkü ResNet18/34'ün V2 ağırlığı yoktur. Resmî ResNet50 sonucu (V2) ayrıca korunur. V1 ile V2 farkı, ayrı bir karıştırıcı kontrolüdür.

### 5.5 Gösterim ve istatistik

- **Grafik 1:** Aileye göre MAE ve derinlik (katman sayısı). Her nokta CV dışı (out-of-fold) MAE'dir; hata çubuğu grup-bootstrap %95 GA'dır.
- **Grafik 2:** MAE ile log(GFLOPs) ve log(parametre) ilişkisi; karmaşıklık–doğruluk Pareto cephesi (AUS için).
- **Grafik 3:** Grup başına eşleştirilmiş farklar. Her çizgi bir sahne grubunu gösterir; derinlik arttıkça yön tutarlılığı görülür.
- **İstatistik:**
  - Aile içi bitişik derinlik çiftleri (11↔13, 13↔16, 16↔19; 18↔34, 34↔50, 50↔101): grup düzeyinde eşleştirilmiş Wilcoxon, aile içi Holm düzeltmesi, grup-bootstrap GA.
  - Monoton eğilim için **Page'in sıralı alternatif testi** (Page, 1963): bloklar sahne grupları, işlemler sıralı derinliklerdir.
  - Destekleyici olarak doğrusal karma model: `MAE_gd ~ log(derinlik) + (1 | grup)`.

---

## Bölüm 6 — Cross-Validation Tasarımı

### 6.1 Yöntemler

| Yöntem | Prensip | Avantaj | Dezavantaj | Derin öğrenme maliyeti |
|---|---|---|---|---|
| Hold-out | Tek eğitim/doğrulama/test bölmesi | Ucuz; kilitli test için ideal | Varyansı yüksek, tek bölmeye bağımlı | 1× |
| K-Fold | Veri K parçaya bölünür; her parça bir kez test olur | Tüm veri test edilir | Gruplu veride sızıntı yaratır | K× |
| Repeated K-Fold | K-Fold farklı karıştırmalarla R kez tekrarlanır | Bölme varyansını azaltır | Katlar bağımsız değildir | R·K× |
| Stratified K-Fold | Her katta etiket dağılımı korunur | Dengesiz hedefte kararlılık | Grup yapısını görmez | K× |
| **Group K-Fold** | Aynı gruptaki tüm örnekler aynı katta | **Grup sızıntısını önler** | Grup sayısı azsa katlar dengesiz olabilir | K× |
| StratifiedGroupKFold | Grup + etiket dengesi | İkisinin birleşimi | Tam denge her zaman sağlanamaz | K× |
| Leave-One-Group-Out | Her grup bir kez test olur | Yeni sahneye/kameraya genelleme | Grup azsa varyansı yüksek | G× |
| Nested CV | Dış CV tahmin eder, iç CV seçim yapar | Seçim yanlılığını giderir (Varma ve Simon, 2006) | Çok pahalı | K_dış·K_iç× |
| Cross-dataset | Bir veri setinde eğit, diğerinde test et | Alan genellemesi | Etiket tanımları farklıysa MAE anlamsızlaşır | 1× |

### 6.2 Sentetik veri için yanıtlar

1. **Klasik K-Fold yeterli mi?** Hayır. Aynı sahnenin 8 sis düzeyi farklı katlara dağılırsa model, test sahnesinin geometrisini eğitimde görmüş olur.
2. **Aynı sahnenin farklı sis sürümleri farklı katlarda bulunursa sızıntı olur mu?** Evet, doğrudan sızıntıdır. Projede bu zaten önleniyor [D].
3. **Group K-Fold daha uygun mu?** Evet. Ancak grup birimi **sahne değil, neredeyse-kopya sahne grubu** olmalıdır (Bölüm 2.3).
4. **Hangi değişkene göre gruplanmalı?**
   - **Birincil:** Açık görüntü ve derinlik haritası benzerliğiyle elde edilen neredeyse-kopya grupları. Eşik ve kümeleme önceden kaydedilir, gruplar elle görsel olarak doğrulanır. Etiket ve sonuç **kullanılmaz**.
   - **Duyarlılık:** Daha katı "sanal ortam" grupları (kentsel FRIDA, otoyol, kavşak vb.), elle atanır.
5. **Aynı kamera, sahne, sekans veya zaman:** Sentetikte kamera kalibrasyonu tüm sahnelerde aynıdır (yükseklik 1,38 m, odak 6 mm, eğim −2°) [D, `Calibration.txt`]. Dolayısıyla kamera bir grup değişkeni değildir. Grup değişkeni sahnenin konumudur.
6. **Sentetik ve gerçek veri aynı CV düzenine dahil edilmeli mi?** Hayır. Eşik, aralık ve etiket türü farklıdır (Bölüm 2.5). Her veri seti kendi CV'sine sahiptir.
7. **Cross-dataset doğrulama gerekli mi?** Bir genelleme göstergesi olarak evet. Ancak ham MAE yerine sıralama ilişkisi (Spearman ρ) ve FRIDA `*080` sabit-MOR testi kullanılmalıdır.
8. **Nested CV ne zaman anlamlı?** Hiperparametre veya mimari *seçimi* yapılıp seçilen modelin başarımı *aynı veriyle* raporlanacaksa (Cawley ve Talbot, 2010). Bu projede hiperparametreler önceden sabittir (AGENTS kuralı 8), ama 47 aday arasından **en iyi model seçilecektir**. Bu yüzden seçim yanlılığı gerçek bir risktir. Tam nested CV (her dış katta ayrı iç CV) adayların 5 kat fazla eğitilmesini gerektirir. Bunun yerine mevcut kat yapısından yararlanan **iç içe seçim** kullanılır: dış kat $k$ için seçim yalnızca iç doğrulama katı $k+1$ ile yapılır, seçilen adayın kat $k$'daki hatası raporlanır. Bu, ek eğitim olmadan seçim yönteminin yansız hatasını verir (protokol Bölüm 6.1).
9. **Kaç kat?** **K = 6.**
   - 70 grupta her test katı tam 14 sahne (≈ 12 grup, 112 görüntü) içerir. Bu, mevcut 14 sahnelik test ile aynı ölçektir ve 70/15/15 oranını yansıtır.
   - Her dış katta, kalan 5 kattan biri erken durdurma için iç doğrulama katı olarak döngüsel biçimde ayrılır.
   - LOGO (70 kat) maliyetlidir ve her test katında 8–64 görüntü kalır.
   - Stratifikasyon gerekmez: her sahne 8 düzeyin hepsini içerdiği için her katın etiket dağılımı zaten eşittir [D].

### 6.3 Sızıntı önleme protokolü (kontrol listesi)

| Risk | Önlem | Otomatik test |
|---|---|---|
| Aynı sahne veya neredeyse-kopya sahnenin eğitimde ve testte bulunması | Grup kimliği `scene_groups.csv`'de sabitlenir; bölme grup üzerinden yapılır | Kat başına `set(train_groups) ∩ set(test_groups) == ∅` |
| Aynı görüntünün farklı sis sürümlerinin dağılması | Sahne → grup → kat zinciri | Her sahnenin 8 görüntüsünün tek katta olduğu doğrulanır |
| Augmentation sırasında sızıntı | Projede augmentation yok [D]; eklenirse bölmeden **sonra**, yalnızca eğitim katına uygulanır | Dataset sınıfına `split` parametresi ve test |
| Normalizasyonda test bilgisi | ImageNet ortalama/standart sapması sabittir [D]; veriden istatistik hesaplanmaz | – |
| Hedef ölçekleme | Hedef ölçeklenirse ölçekleyici yalnızca eğitim katında öğrenilir | Birim test |
| Hiperparametre seçerken teste bakmak | Tüm hiperparametreler ön kayıtla sabittir; erken durdurma iç doğrulamayla yapılır; dış test katı yalnızca son değerlendirmede açılır | Eğitim betiği dış kat etiketlerini okumaz |
| Benzer kare ve görüntülerin bağımsız sayılması | İstatistiğin birimi grup ortalamasıdır | Analiz betiği görüntü düzeyinde p-değerini "ek" olarak işaretler |
| FVEI kilitli testinin yeniden kullanımı | CV yalnızca eğitim + doğrulama (2 725) üzerinde yapılır; `evaluate_fvei.py --force` yasaktır | Manifest SHA kontrolü; test satırları CV'ye girerse hata verilir |
| Önbellekleme | Özellik önbelleği yalnızca girdiden üretilir, etiket içermez | Önbellek anahtarı = (model, ağırlık, katman, dosya SHA) |

### 6.4 FVEI için CV

- **Kamera kimliğinin kurtarılması** (öncelik sırasıyla):
  1. Yang ve ark.'ndan kamera ve zaman damgası metadata'sı istenir. Bu en güvenilir yoldur.
  2. Sağlanmazsa dondurulmuş bir omurgadan alınan özelliklerle k = 3 kümeleme yapılır. Önce açık ve düşük sisli görüntülerle merkezler belirlenir, ardından yoğun sisli görüntüler en yakın merkeze atanır ve rastgele 100 görüntüyle elle doğrulanır. Kararsız görüntüler "atanmamış" olarak işaretlenir. Kümeleme etiket veya tahmin **kullanmaz**.
- **Tasarım:**
  - Eğitim + doğrulama (2 725 görüntü) üzerinde **Leave-One-Camera-Out (3 kat)**. Yeni kameraya genellemeyi ölçer; varyansın yüksek olması beklenir.
  - Kamera içi karşılaştırma için **StratifiedGroupKFold**. Burada grup, görüntü bazlı neredeyse-kopya (pHash) kümeleridir.
- **Kilitli test:** Değişmez. İstenirse kamera kümelerine göre **betimleyici** kırılım verilir. Bu kırılım hiçbir karara girmez ve nihai model değişmez.

### 6.5 CV ile test kümesinin birlikte kullanımı

| Amaç | Kullanılan veri |
|---|---|
| Erken durdurma | Dış katın eğitim kısmından ayrılan iç doğrulama katı |
| Mimari, derinlik ve attention karşılaştırması (sentetik) | 6 dış katın tamamının CV dışı tahminleri (84 sahne) |
| Eski tek-split sonuçlar | Ön kayıtlı protokolün sonucu olarak **olduğu gibi** korunur; CV yeni ve genişletilmiş bir çalışmadır |
| Gerçek dünya başarımı | FVEI kilitli test (mevcut, tek değerlendirme) |
| Kamera genellemesi | FVEI eğitim + doğrulama üzerinde LOCO |

Not: Sentetik CV, eski 14 test sahnesini de katlara dağıtır. Bu kabul edilebilir, çünkü yeni karşılaştırmalar bu sahnelerde daha önce yapılmadı ve hiçbir hiperparametre bu sahnelerle ayarlanmadı. Bu durum raporda açıkça yazılır.

### 6.6 İstatistiksel analiz

- **Neden kat-düzeyi t-testi yapılmaz [L]:** Katların eğitim kümeleri büyük ölçüde örtüşür. Kat skorları bağımsız değildir ve naif varyans tahmini küçük çıkar. Bu, I. tür hatayı şişirir (Dietterich, 1998; Nadeau ve Bengio, 2003). K-katlı CV varyansı için yansız bir tahminci yoktur (Bengio ve Grandvalet, 2004).
- **Birincil yöntem (mevcut protokolle tutarlı):**
  1. Her görüntü için CV dışı tahminler, seed'ler üzerinden ortalanır.
  2. Grup düzeyinde MAE hesaplanır (70 grup).
  3. Eşleştirilmiş farklara **Wilcoxon işaretli sıralar** testi uygulanır; aile içi **Holm** düzeltmesi yapılır.
  4. **Grup-bootstrap %95 GA** hesaplanır (10 000 yeniden örnekleme).
- **İkincil:** Kat başına MAE ± SS; tutarlılık göstergesi olarak "6 katın kaçında model A daha iyi". Nadeau–Bengio düzeltilmiş t-testi, düzeltme faktörü $\left(\frac{1}{K\cdot R} + \frac{n_{\text{test}}}{n_{\text{train}}}\right)$.
- **Raporlanacak ölçütler:** MAE (birincil), RMSE, R², ortalama işaretli hata, düzey bazında MAE; tüm MAE'ler hem %2 hem MOR ölçeğinde.
- **Etki büyüklüğü eşiği:** İstatistiksel anlamlılığa ek olarak pratik bir eşik önceden kaydedilir. Öneri: farkın GA'sı ±5 m'lik (MOR ölçeğinde ≈ ±3,8 m) eşdeğerlik bandının tamamen dışındaysa "pratik olarak anlamlı" denir (TOST mantığı).
- **Kapsam uyarısı (Bates ve ark., 2023):** CV, *belirli bir eğitilmiş modelin* değil, aynı tarifle eğitilen modellerin ortalama hatasını tahmin eder. Raporda bu ayrım yazılmalıdır.

---

## Bölüm 7 — Birleşik Deney Tasarımı: Açık Model Yarışması

Bağlayıcı ayrıntılar protokolün (sürüm 2) 3–8. bölümlerindedir. Bu bölüm tasarımın mantığını özetler.

### 7.1 Araştırma soruları ve TÜBİTAK amacıyla ilişkisi

| RQ | Soru | Öneriyle ilişkisi |
|---|---|---|
| **RQ-Ana** | 47 aday (omurga × başlık × attention × yerleşim) arasından hangisi en düşük MAE'yi verir ve bu seçim yönteminin yansız hatası nedir? | Önerinin araştırma sorusunun ("hangi mimari daha uygun bir temel oluşturur") genişletilmiş hâli + makale çıktısı |
| RQ0 | VGG–ResNet farkı başlık türü ve ön eğitim tarifinden ne ölçüde etkilenir? | Ana sorunun geçerliliği |
| RQ1 | Aile içinde derinlik MAE'yi nasıl etkiler? | Danışman önerisi 2 |
| RQ2 | Attention türü ve yerleşimi MAE'yi nasıl değiştirir? | Öneri: "en iyi mimariye attention" + danışman önerisi 1 |
| RQ3 | Attention katkısı omurgalar ve başlık türleri arasında tutarlı mıdır? | Danışman önerisi 1 + 2 |
| RQ4 | Sentetik finalistler FVEI'de nasıl sıralanır; sonuçlar yeni ortamlara ve heterojen sise genellenir mi? | Danışman önerisi 3 + öneri: gerçek dünya genellemesi |

### 7.2 Sabit eğitim protokolü (AGENTS kuralı 8 ile uyumlu)

| Ayar | Değer |
|---|---|
| Omurga | Dondurulmuş; ResNet'te BatchNorm eval modunda |
| Eğitilen | Regresyon başlığı (+ varsa attention modülü ve γ) |
| Optimizer | Adam, LR 1e-4, weight decay 1e-5 |
| Kayıp | L1 |
| Batch | 16 |
| Durdurma | En fazla 200 epoch, patience 20, iç doğrulama katı |
| Seed'ler | 42, 7, 123 |
| CV | 6 dış kat (grup), 1 tekrar |

**Neden 3 seed:** Mevcut verilerde seed SS'si VGG16 için 0,81 m, ResNet50 için 1,94 m'dir [D]. Bu değerler sahneler arası farkların çok altındadır. Asıl belirsizlik kaynağı sahne/grup örneklemesidir ve CV bunu ele alır.

**Neden eşit epoch değil:** Sabit 20 epoch'ta ResNet50 seed'lerinin 5/5'i yakınsamadı [D]. Eşit bütçe, hızlı yakınsayan mimariyi kayırır. Bu nedenle eşitlik "aynı durdurma kuralı" olarak tanımlanır.

### 7.3 Aday listesi: üç tur, tek seferde sabitlenmiş

Aday listesi **uyarlamasızdır**: hiçbir tur, önceki turun sonucuna göre daraltılmaz. Bu, "önce en iyi omurgayı seç, sonra ona attention ekle" yaklaşımının yaratacağı aşamalı seçim yanlılığını önler.

| Tur | Adaylar | Sayı | Maliyet |
|---|---|---:|---|
| 1 — Omurgalar | VGG11, VGG13, **VGG16**, VGG19 (flatten); VGG16-GAP; ResNet18, ResNet34, ResNet50-V1, **ResNet50-V2**, ResNet101 (gap) | 10 | Düşük (son aşama çıktısı önbelleğe alınır) |
| 2 — Geç attention | Her omurga × {SE, CBAM, CA}, son evrişim aşamasının çıkışında | 30 | Düşük (aynı önbellek) |
| 3 — Yerleşim | VGG16 + {SE, CBAM, CA} @ Blok 4; VGG16 + CA @ Blok 3; ResNet50-V1 + {SE, CBAM, CA} @ `layer3` | 7 | Yüksek |

Toplam: 47 aday × 6 kat × 3 seed = **846 koşu**. Kalın olanlar önerinin resmî modelleridir.

**Neden bu liste:**
- Tur 2'nin tam faktöriyel olması, hiçbir omurganın attention'dan önce elenmemesini sağlar. Geç yerleşimde dondurulmuş aktivasyonlar önbelleğe alındığı için 30 aday ucuzdur.
- Yerleşim çalışması (Tur 3) pahalı olduğu için önerinin iki resmî mimarisiyle sınırlıdır. ResNet50 için ağırlık tarifi karıştırıcısını dışlamak üzere V1 kullanılır.
- Bölüm 4.4'teki "CA @ Blok 4" önerisi, Tur 3'te diğer mekanizmalar ve yerleşimlerle **eşit koşullarda yarışan bir hipotezdir**.

**Kaba hesap süresi (dry-run ile ölçülmeli) [T]:**
- Projede augmentation yoktur; ön işleme deterministiktir [D]. Bu yüzden attention noktasına kadar olan dondurulmuş aktivasyonlar **bir kez hesaplanıp diske önbelleğe alınabilir**.
- Bellek gereksinimi (fp16, 672 görüntü): Blok 5 ≈ 135 MB, Blok 4 ≈ 540 MB, Blok 3 ≈ 1,1 GB. Bu boyutlar disk ve RAM'e (32 GB) sığar.
- Tur 1–2'deki 720 koşu, önbellekli başlık/attention eğitimidir; koşu başına saniyeler–dakikalar mertebesinde.
- Tur 3'teki 126 koşu, attention noktasından sonraki dondurulmuş katmanlardan geri yayılım gerektirir; GTX 1650'de koşu başına birkaç dakika.
- Toplam kabaca **15–30 GPU saati**. Tahmin 80 saati aşarsa seed sayısı ilk koşudan önce 2'ye iner (protokol 4.1).

### 7.4 Kazanan nasıl belirlenir: iç içe seçim

47 aday arasından en iyisini aynı test verisiyle hem seçip hem raporlamak, kazananın hatasını olduğundan düşük gösterir ("kazananın laneti"; Cawley ve Talbot, 2010; Varma ve Simon, 2006). Bunu ek eğitim maliyeti olmadan önlemek için mevcut kat yapısı kullanılır:

1. Her dış kat $k$'da adaylar 4 katta eğitilir, kat $k+1$'de (iç doğrulama) erken durdurulur, kat $k$'da (dış test) değerlendirilir.
2. **Kat başına seçim:** Kat $k$ için yalnızca iç doğrulama MAE'sine bakılarak en iyi aday $c^*_k$ seçilir. Dış test katı bu seçimi görmez.
3. **Birincil sonuç:** $c^*_k$'lerin dış test hatalarının ortalaması. Bu, "47 aday arasından iç doğrulamayla seçim yapma" yönteminin yeni sahnelerdeki **yansız** hatasıdır.
4. **Sentetik kazanan $W$:** Ortalama iç doğrulama MAE'si en düşük aday. $W$'nin CV dışı MAE'si raporlanır ama iyimser olabileceği belirtilir.
5. **En iyiler kümesi:** $W$'den anlamlı düzeyde kötü olmayan tüm adaylar (Holm düzeltmeli; Model Güven Kümesi mantığı, Hansen ve ark., 2011). Fark bulunamazsa makale tek bir kazanan değil, eşdeğer bir küme sunar ve pratik öneriyi karmaşıklığa göre yapar.

### 7.5 Gerçek dünya aşaması ve makale modeli

| Adım | Kural |
|---|---|
| Finalistler (13.11) | Sentetik iç doğrulamaya göre ilk 3 aday + her durumda VGG16 ve ResNet50-V2 (3–5 finalist) |
| FVEI eğitimi | ImageNet başlangıcı; son evrişim aşaması, attention ve başlık eğitilir; 20 epoch; 3 seed; mevcut kilitli manifest |
| Makale modeli | FVEI **doğrulama** MAE'si en düşük finalist; seçim JSON olarak commit edilir |
| Kilitli test | Seçim commit'inden sonra tüm finalistler bir kez değerlendirilir; test sonucu seçimi değiştirmez |
| TÜBİTAK modeli | `vgg16_fvei_block5_best.pth` silinmez; karşılaştırmada referans olarak kalır |
| Zaman damgası analizi | FVEI'deki tarih-saat damgası okunabilirse (kamera, gün) grupları kurulur; sızıntı ölçümü ve gruplu duyarlılık analizi yapılır |

### 7.6 Karar noktaları

| Nokta | Ne zaman | Kural |
|---|---|---|
| D0 | Hiçbir CV koşusundan önce | Gruplar, katlar, aday listesi, seçim kuralı ve aileler commit edilir |
| D1 | 13.11 | O güne kadar tamamlanmış adaylar arasından FVEI finalistleri belirlenir |
| D2 | FVEI eğitimi bitince | Makale modeli doğrulama MAE'siyle seçilir ve commit edilir |
| D3 | D2'den sonra | Kilitli test değerlendirmesi (tek sefer) |
| D4 | 22.11 | Son koşu günü; bitmeyen bloklar önceden kayıtlı sıraya göre raporlanır |

### 7.7 Attention'ın gerçek katkısını kanıtlama ve yorumlama

1. **Eşleştirilmiş ablasyon:** Aynı katlar, seed'ler ve başlık kullanılır; tek fark attention modülüdür.
2. **Parametre kontrolü:** Kazanç yalnızca ek parametreden mi geliyor? Başlığa aynı sayıda parametre ekleyen bir "boş modül" (attention olmadan 1×1 evrişim) ile karşılaştırma yapılır. Bu ucuz bir ek koşudur ve isteğe bağlıdır.
3. **γ'nın son değeri:** Eğitim sonunda γ ≈ 0 ise kapı öğrenilmemiş demektir. Bu durum raporlanır.
4. **Fiziksel doğrulama (özgün katkı adayı):**
   - Sentetik veride her görüntünün **gerçek geçirgenlik haritası** $t(\mathbf{x}) = e^{-\beta d(\mathbf{x})}$ ve satır profili bilinmektedir [D].
   - CA'nın $g^h$ satır ağırlıkları ve Grad-CAM haritaları, kontrast kaybı haritası $|\partial I / \partial \beta| = d\, t\, |J - A|$ ile karşılaştırılır (Spearman ρ).
   - **Uyarı [L]:** Attention haritası veya Grad-CAM nedensel bir açıklama değildir. Haritalar modelden bağımsız da yanıltıcı olabilir (Adebayo ve ark., 2018). Bu nedenle:
     - (i) model rastgeleleştirme sağlamlık testi uygulanır;
     - (ii) **silme/ekleme testi** yapılır (Petsiuk ve ark., 2018): haritanın en yüksek önem verdiği satırlar maskelendiğinde tahminin değişimi, rastgele satır maskelemesiyle karşılaştırılır.
   - Yalnızca (ii)'de anlamlı fark varsa "model bu bölgeleri kullanıyor" denebilir.
5. **Kısayol testi:** Gökyüzü bölgesi maskelendiğinde MAE'nin değişimi ölçülür. Büyük değişim, gökyüzüne dayalı bir kısayol öğrenildiğine işaret eder [H].

---

## Bölüm 8 — Uygulama ve Kod Mimarisi

Mevcut dosyalar korunur. `results/checkpoints/*_best.pth` dosyalarının üzerine yazılmaz; yeni çıktılar `results/cv/` altına yazılır.

### 8.1 Yeni ve değişecek dosyalar

| Dosya | Durum | İçerik |
|---|---|---|
| `docs/EXTENDED_STUDY_PROTOCOL.md` | **Yeni** (sürüm 2) | Açık yarışmanın ön kaydı (47 aday, iç içe seçim, aileler, FVEI finalistleri, zaman kuralı). `MODEL_SELECTION_PROTOCOL.md` **değiştirilmez** (AGENTS kuralı 7) |
| `src/data/scene_groups.py` | Yeni | Açık görüntü ve derinlik benzerliğiyle grup üretimi → `data/generated/scene_groups.csv` (görüntü içermez, izlenebilir) |
| `src/data/label_conventions.py` | Yeni | `visibility_2pct_to_mor`, `mor_to_2pct`; `labels.csv`'ye ek sütun (eski sütunlara dokunulmaz) |
| `src/training/cv_splits.py` | Yeni | `scene_groups.csv`'deki `cv_fold` sütunundan dış/iç kat seçimi; LOEO bölmeleri |
| `src/training/candidates.py` | Yeni | Protokol Bölüm 5'teki 47 adayın tek kaynaklı tanımı (kimlik → omurga, ağırlık, başlık, mekanizma, yerleşim) |
| `src/models/backbones.py` | Yeni | Kayıt (registry): vgg11/13/16/19, resnet18/34/50/101; açık `weights` enum'u (V1/V2); `head_type ∈ {flatten7x7, gap}`; aşama dokunma noktaları (`block3`, `block4`, `block5`, `layer3`, `layer4`) |
| `src/models/attention.py` | Genişletilir | `CoordinateAttention`, `ResidualGate(module, gamma_init=0)`. Mevcut `CBAM`/`SEBlock` imzaları değişmez |
| `src/models/attention_insertion.py` | Yeni | `insert_attention(model, arch, placement, mechanism)`; VGG'de `features` dizisini bölerek, ResNet'te aşama çıkışına veya bottleneck içine ekleme |
| `src/models/regression_models.py` | Dokunulmaz | Mevcut ön kayıtlı deneylerin yeniden üretilebilirliği için |
| `src/training/feature_cache.py` | Yeni | Dondurulmuş aktivasyon önbelleği (fp16, anahtar: model/ağırlık/katman/dosya SHA) |
| `src/training/train_synthetic_cv.py` | Yeni | `--candidate <kimlik>` veya `--round 1/2/3`, `--cv primary/loeo`, `--dry-run`; çıktı `results/cv/<aday>/fold_k/seed_s/` |
| `src/evaluation/cv_analysis.py` | Yeni | İç içe seçim hatası, kazanan $W$, en iyiler kümesi, aileler (Wilcoxon + Holm, grup-bootstrap, Page testi), Nadeau–Bengio, MOR ölçeği; `docs/reports/cv_analysis.md` üretir |
| `src/training/train_fvei_finalists.py` | Yeni | Finalistlerin FVEI eğitimi (ImageNet başlangıcı, son aşama + attention + başlık); yalnızca eğitim ve doğrulama kümelerini okur |
| `src/evaluation/select_fvei_model.py` | Yeni | Doğrulama MAE'siyle makale modelini seçer, `results/fvei/finalists/selection.json` yazar (test okumaz) |
| `src/evaluation/evaluate_fvei_finalists.py` | Yeni | `selection.json` commit edilmemişse çalışmayı reddeder; finalistleri kilitli testte bir kez değerlendirir; yeni dizine yazar |
| `src/data/fvei_timestamps.py` | Yeni | Ekrana gömülü tarih-saat damgasının okunması; (kamera, gün) grupları. Çıktı **yalnızca yerel** |
| `src/evaluation/probe_layers.py` | Yeni | Blok bazında ridge sondası (grup-CV içinde) |
| `src/evaluation/physics_attention.py` | Yeni | Geçirgenlik/kontrast haritası karşılaştırması, Grad-CAM, silme/ekleme testi |
| `src/evaluation/frida_fixed_mor.py` | Yeni | FRIDA `U/K/L/M080` dış testi (MOR 80 m ≡ 104,4 m proje ölçeği) |
| `src/data/fvei_camera_groups.py` | Yeni (isteğe bağlı) | Kamera kümeleme. Çıktı **yalnızca yerel**, commit edilmez (AGENTS kuralı 5) |

### 8.2 Testler (`tests/`)

| Test | Doğruladığı |
|---|---|
| `test_backbones.py` | Her mimari × başlık için çıkış `[B, 1]`; özellik boyutları (512×7×7, 2 048); ağırlık enum'unun açıkça V1/V2 olduğu |
| `test_attention_shapes.py` | Her mekanizma × yerleşim için şekil korunumu; CA çıkışının $C\times H\times W$ olduğu |
| `test_residual_gate_identity.py` | γ = 0'da attention'lı modelin çıktısının tabanla **birebir aynı** olduğu (`torch.allclose`) |
| `test_gradient_flow.py` | Bir geri yayılımdan sonra attention ve başlık parametrelerinin gradyan aldığı; dondurulmuş omurga parametrelerinin `grad is None` olduğu; BN running stats'in değişmediği |
| `test_cv_splits.py` | Kat başına grup kesişiminin boş olduğu; her sahnenin 8 görüntüsünün tek katta olduğu; aynı seed ile aynı manifest |
| `test_param_counts.py` | SE/CBAM/CA parametre sayılarının Bölüm 3 tablosuyla eşleştiği |
| `test_label_conventions.py` | %2 ↔ MOR dönüşümü ve FRIDA 80 m ↔ 104,4 m |
| `test_feature_cache.py` | Önbellekten ve doğrudan hesaplanan aktivasyonların eşit olduğu |

### 8.3 Flask entegrasyonu

- **Prototipteki model:** Şu an TÜBİTAK modeli `vgg16_fvei_block5_best.pth`. Makale modeli farklı çıkarsa prototipin ona geçirilmesi ayrı ve açık bir karardır; geçilirse model kartı her iki modeli ve seçim yöntemini belirtir.
- **`/health` yanıtına model kartı alanları eklenir:**
  - model sürümü
  - checkpoint SHA256
  - eğitim verisi (FVEI, 3 kamera)
  - **etiket tanımı (MOR, PWD22)**
  - geçerli aralık (12–499 m)
  - 500 m'nin "≥ 500" anlamına geldiği
- **Ön işleme uyumu:** Eğitimle aynı `get_transforms` fonksiyonu kullanılır. Mevcut durumda aynı mı, birim testle doğrulanmalıdır.
- **Çıktı:** ≥ 500 m tahminler "≥ 500 m (açık / ölçüm üst sınırı)" olarak gösterilir.
- **Gecikme:** `scripts/benchmark_latency.py` ile aynı GPU ve CPU'da görüntü başına ortalama ve p95 çıkarım süresi ölçülür; ilk 20 çağrı ısınma için atılır. Bu, protokol Bölüm 5'teki ikincil ölçüt için de kullanılabilir.
- **Uçtan uca test:** Gerçek checkpoint'le yapılan smoke testi mevcuttur [D, rapor]. Model kartı alanları için ek bir test eklenir.

---

## Bölüm 9 — Güncellenmiş Roadmap

**Takvim notu:** Proje için 30.11.2026'ya kadar süre vardır. İP1–İP5 tamamlanmıştır. Kalan hedef açık model yarışması ve 30.11.2026'ya kadar makale gönderimidir. Önceden tamamlanan işler (✔) **tekrarlanmaz**.

### 9.1 Haftalık takvim (27.10–30.11.2026)

| Hafta | Tarih | İş | Teslim |
|---|---|---|---|
| H1 | 27.10–01.11 | Protokolün danışmanla gözden geçirilmesi; dergi/konferans seçimi; **ön kayıt commit'i (28.10)**; model kayıt sistemi, özellik önbelleği, CV eğitim betiği, dry-run | Ön kayıt commit'i, çalışan dry-run |
| H2 | 02.11–08.11 | **Tur 1 ve Tur 2** (40 aday, önbellekli); attention ve yerleşim kodu; makale: giriş, ilgili çalışmalar, yöntem taslağı | Tur 1–2 sonuç dosyaları |
| H3 | 09.11–15.11 | **Tur 3** (7 aday); `cv_analysis.py`; **13.11: FVEI finalistleri**; FVEI finalist eğitimi başlar; FVEI zaman damgası okuma denemesi | Finalist listesi |
| H4 | 16.11–22.11 | FVEI finalistleri, **makale modelinin seçimi ve commit'i**, kilitli test (tek sefer); LOEO; FRIDA *080 ve CIDET testleri; fiziksel attention analizi; karmaşıklık; **22.11 son koşu günü** | Tüm sonuçlar ve otomatik rapor |
| H5 | 23.11–30.11 | Makale: sonuçlar ve tartışma, danışman okuması, düzeltmeler, **gönderim**; README; sonuç raporu (açık istekle) | Gönderilmiş makale |

**Zaman sınırı kuralı** (protokol Bölüm 4.1): Koşu sırası Tur 1 → Tur 2 → Tur 3 → FVEI finalistleri → LOEO → dış testler → yorumlanabilirlik → karmaşıklık. FVEI finalistleri 13.11'de, o güne kadar tamamlanmış adaylar arasından seçilir. 22.11'e kadar bitmeyen bloklar "süre yetersizliği nedeniyle çalıştırılmadı" diye raporlanır.

**Kritik yol:** Kod geliştirme (H1–H2) ve FVEI finalist eğitimi (H3–H4). Makale yazımı H2'den itibaren paralel ilerler; sonuçlar bölümü H4 sonunda yazılır.

### 9.2 Aşama ayrıntıları

| # | Aşama | Görevler | Çıktı | Başarı ölçütü | Risk → Alternatif |
|---|---|---|---|---|---|
| 1 | Veri ve etiket analizi | ✔ envanter, %2/MOR, FRIDA2 grupları, FVEI 3 kamera ve 500 m sansürü; **yeni:** FVEI zaman damgası | `DATASETS.md` güncellemesi | Eşik, sansür ve damga açıkça yazılı | – |
| 2 | CV tasarımı ve ön kayıt | ✔ `scene_groups.py`, `scene_groups.csv`, testler; protokol sürüm 2; **ön kayıt commit'i** | Commit | Sızıntı testleri geçer; commit tüm koşulardan önce | – |
| 3 | Altyapı | Model kayıt sistemi, önbellek, CV eğitim betiği, attention yerleştirme, testler | Kod + testler | Kimlik (γ = 0), gradyan ve önbellek eşitliği testleri geçer | Gecikme → Tur 3 kodu Tur 1–2 koşarken yazılır |
| 4 | Sentetik yarışma | Tur 1–3 (47 aday) | `results/cv/` | Tüm adaylar 6 kat × 3 seed | Süre → seed 2'ye iner (ilk koşudan önce) |
| 5 | Analiz | İç içe seçim, $W$, en iyiler kümesi, aileler, grafikler | `docs/reports/cv_analysis.md` | Otomatik rapor | – |
| 6 | FVEI finalistleri | 3–5 finalist × 3 seed; seçim commit'i; kilitli test | `results/fvei/finalists/` | Seçim testten önce commit edildi | GPU yetmez → Colab |
| 7 | FVEI zaman damgası | OCR / şablon eşleştirme; (kamera, gün) grupları; sızıntı ölçümü; gruplu duyarlılık | Betimleyici tablo | ≥ %95 okuma doğruluğu | Sağlanamazsa sınırlılık olarak raporlanır |
| 8 | Dış geçerlilik ve yorumlanabilirlik | FRIDA *080, CIDET, gelen yeni veriler; CA/Grad-CAM ve geçirgenlik; silme testleri | Tablolar ve şekiller | Kilitli test kullanılmadı | – |
| 9 | Karmaşıklık ve prototip | Parametre, gecikme, Pareto; Flask model kartı | Tablo; `/health` | Testler geçer | Flask modeli ancak açık kararla değişir |
| 10 | Makale | Dergi/konferans seçimi (H1), taslak (H2–H4), gönderim (H5) | Gönderilmiş makale | 30.11'e kadar gönderim | Sonuçlar gecikirse kısmi sonuçlarla ve açık sınırlılıklarla gönderim |

---

## Bölüm 10 — Danışmana Sunulacak Bilimsel Gerekçeler

**1. Neden Coordinate Attention'ı da yarışmaya ekledik?**
Sisli görüntüde bilgi, derinliğe bağlı geçirgenlik $t = e^{-\beta d}$ ile düzenlenir. Düz yol sahnesinde derinlik görüntü satırının fonksiyonudur ($d \approx \lambda/(v - v_h)$). Bu yüzden görüş mesafesi, kontrastın *hangi satırda* kaybolduğuyla ilişkilidir. Hautière ve ark. (2006) bu ilişkiden kapalı bir formül türetir. SE ve ECA, global ortalama havuzlama ile konum bilgisini tamamen siler. CBAM'ın uzamsal kolu yereldir ve açık bir konum sinyali içermez. CA ise her kanal için satır ve sütun profillerini ayrı ayrı çıkarır; yani problemin fiziğiyle örtüşen bir endüktif yanlılık taşır. Ayrıca SE'den daha hafiftir (C = 512'de ≈ 24,6 bine karşı 32,8 bin parametre). Yarışmada SE, CBAM ve CA her omurgada eşit koşullarla denenir; CA'nın üstünlüğü bir sonuç iddiası değil, önceden kayıtlı bir hipotezdir (H2a).

**2. Attention'ı hangi bloklara yerleştiriyoruz ve neden?**
VGG16 Blok 4 çıkışı (512×28×28), yerel kontrastı temsil edecek kadar sığdır (alıcı alan 92 px). Blok 5'e göre iki kat satır çözünürlüğü sunar (28'e karşı 14 satır). ImageNet'in nesne düzeyi özelliklerine de yeterince yakındır. Blok 5'te alıcı alan 196 px'tir, yani neredeyse tüm görüntüdür; uzamsal seçim anlamını yitirir. Blok 3'te ise sonraki iki dondurulmuş blok, yeniden ağırlıklandırılmış özellikleri nesne odaklı biçimde işler. Omurga dondurulmuş olduğu için modül sıfır başlatmalı artık kapı biçimindedir ($\gamma_0 = 0$); başlangıçta ağ önceden eğitilmiş ağla aynıdır. Bu nedenle tüm omurgalarda geç yerleşim (son evrişim aşaması) denenir; VGG16 ve ResNet50'de ayrıca orta (Blok 4 / `layer3`) ve VGG16'da erken (Blok 3) yerleşim yarışır. En iyi yerleşimi önceden iddia etmiyoruz; iç içe seçim belirler.

**3. Kullanılan veri setiyle nasıl ilişkilendirdik?**
Sentetik veri, bilinen derinlik ve β ile homojen sis modelinden üretilmiştir. Bu nedenle her görüntünün gerçek geçirgenlik haritası bilinir. Bu, attention haritasının fiziksel olarak doğru bölgelere bakıp bakmadığını ölçmeye imkân verir; gerçek verili çalışmalarda bu genellikle mümkün değildir. FVEI'de ise üç sabit otoyol kamerası vardır ve yol geometrisi sabittir. Satır profili varsayımı bu kameralar için de geçerlidir.

**4. Başka attention mekanizmalarını neden tercih etmedik?**
- *ECA:* Bilgi kaynağı SE ile aynıdır (konumsuz GAP); yeni bir hipotez sınamaz.
- *BAM:* CBAM ile aynı bilgi türlerini paralel kullanır. Asıl katkısı olan aşama geçişi yerleşimi, yerleşim ablasyonumuzda zaten temsil edilir.
- *Non-local:* Parametre (C = 512'de ≈ 524 bin) ve $\mathcal{O}((HW)^2)$ bellek maliyeti yüksektir. Yalnızca 70 bağımsız sahne grubu ve 3 kamerayla ezber riski taşır.
- SE (önerinin B planı) ve CBAM (mevcut) kontrol olarak korunmuştur.

**5. VGG16 ve ResNet50 neden temel modellerimiz?**
Onaylanmış araştırma önerisi bu iki modeli karşılaştırır. Ayrıca bu ikili, "düz derin ağ" ile "residual ağ" ailelerinin en yaygın ImageNet ön eğitimli temsilcileridir ve görüş mesafesi transfer öğrenme literatüründe sıkça kullanılır (ör. Li ve ark., 2021). Bu iki model yarışmada **referans** olarak kalır ve her durumda FVEI finalistidir. Ancak yarışmanın kazananı başka bir model olabilir; makale bu durumu olduğu gibi raporlar. Önerinin araştırma sorusu ("hangi mimari daha uygun bir temel oluşturur?") böylece daha geniş ve daha güvenilir biçimde yanıtlanır.

**6. Daha derin CNN modellerini neden karşılaştırıyoruz?**
VGG16–ResNet50 farkı birden çok şeyi aynı anda değiştirir: derinlik, blok türü, başlık türü (düzleştirme ve GAP), eğitilebilir parametre sayısı (12,9 M ve 1,1 M) ve ön eğitim tarifi (V1 ve V2). Derinliğin etkisini izole etmenin tek yolu **aile içi** karşılaştırmadır. VGG11→19 aynı başlık ve tarifi kullanır. ResNet50→101 ise blok türü ve özellik boyutu sabitken yalnızca conv4_x derinliğini değiştirir.

**7. Ağ derinleştiğinde başarının arttığını veya azaldığını nasıl göstereceğiz?**
Grup-CV dışı tahminlerle aile başına MAE–derinlik grafiği çizilir (grup-bootstrap GA ile). Bitişik derinlik çiftleri için grup düzeyinde eşleştirilmiş Wilcoxon + Holm uygulanır. Monoton eğilim için Page testi kullanılır (bloklar sahne grupları). Artış, azalış veya "fark yok" sonuçlarının üçü de önceden tanımlanmış yorumlarla raporlanır.

**8. ResNet ailesindeki residual bağlantılar neden önemlidir?**
Kimlik yolu $x_{l+1} = x_l + F(x_l)$, gradyanın sığ katmanlara doğrudan ulaşmasını sağlar. Bu, çok derin ağlarda degradation problemini çözer (He ve ark., 2016a, 2016b). Ancak bu avantaj **eğitim sırasında** ortaya çıkar. Bizim protokolümüzde omurga dondurulmuştur, bu yüzden avantaj yalnızca ön eğitimli temsil kalitesine yansıyabilir. Hipotezin desteklenmemesi, bu bağlamda "residual bağlantılar işe yaramaz" anlamına **gelmez**. Attention eklerken de SE/CA'yı residual dalda, toplamadan önce koymak, kimlik yolunu bozmadığı için önemlidir.

**9. Neden bu cross-validation yöntemini kullanıyoruz?**
Örnekler bağımsız değildir: her sahnenin 8 sis düzeyi vardır ve FRIDA2'de bazı sahneler aynı yerin neredeyse aynı görüntüleridir. Bu yüzden klasik K-Fold sızıntı yaratır. Neredeyse-kopya sahne grupları üzerinde 6 katlı Group K-Fold uygulanır. Hiperparametreler sabit olsa da 47 aday arasından seçim yapıldığı için, her katta seçimi yalnızca iç doğrulama katıyla yapan **iç içe seçim** kullanılır; böylece kazananın hatası ek eğitim maliyeti olmadan yansız tahmin edilir. FVEI'de bağımsız birim kamera (3 kamera) ve sis olayıdır (gün). Görüntülerdeki tarih-saat damgası okunabilirse (kamera, gün) grupları kurulur ve gruplu duyarlılık analizi yapılır.

**10. Veri sızıntısını nasıl önlüyoruz?**
Bölüm 6.3'teki kontrol listesi ve her biri için otomatik testler kullanılır. Öne çıkanlar:
- grup tanımı sonuç görülmeden commit edilir;
- katlar arası grup kesişiminin boş olduğu test edilir;
- normalizasyon sabit ImageNet istatistikleridir;
- augmentation yoktur, eklenirse yalnızca eğitim katına uygulanır;
- erken durdurma iç doğrulama katıyla yapılır;
- FVEI kilitli testi hiçbir karara girmez.

**11. Attention'ın performansa katkısını nasıl kanıtlayacağız?**
- Aynı katlar, seed'ler ve başlıkla eşleştirilmiş ablasyon yapılır.
- Holm-düzeltilmiş anlamlılık, GA'nın sıfırı dışlaması ve 6 katın en az 5'inde iyileşme birlikte aranır.
- Kazancın ek parametreden gelmediği, parametre eşleştirilmiş bir boş modülle gösterilir.
- Mekanizma yorumu, attention haritalarının gerçek geçirgenlik haritasıyla korelasyonu ve silme/ekleme testiyle desteklenir.
- Haritaların tek başına nedensel açıklama olmadığı açıkça belirtilir (Adebayo ve ark., 2018).

**12. Çalışmanın bilimsel özgünlüğü ve katkısı nedir?**
1. **Fiziksel olarak kontrollü bir karşılaştırma ortamı:** Bilinen derinlik ve β ile üretilmiş, eşik tanımı açıkça belgelenmiş (%2 ve MOR) ve grup düzeyinde sızıntıdan arındırılmış bir sentetik benchmark.
2. **Karıştırıcı analizi:** Görüş mesafesi literatüründe sıkça yapılan "VGG mi, ResNet mi" karşılaştırmalarının başlık türü ve ön eğitim tarifiyle karıştığını nicel olarak göstermek.
3. **Aile içi derinlik eğrisi:** Dondurulmuş transfer öğrenme ortamında derinlik etkisinin ölçülmesi.
4. **Fiziksel olarak doğrulanabilir attention:** CA'nın satır profilinin gerçek geçirgenlik profiliyle karşılaştırılması.
5. **Veri setleri için pratik sızıntı denetimi:** FRIDA2'deki neredeyse-kopya sahneler, FVEI'nin 3 kameralık yapısı, ekrana gömülü zaman damgası ve 500 m sansürü.
6. **Geniş ve dürüst bir model karşılaştırması:** 10 omurga × 3 attention × çoklu yerleşim; kazananın iç içe seçimle yansız değerlendirilmesi ve gerçek dünya finalinin test öncesi commit edilen seçimle yapılması.

Bu katkılar, sonuçlar hangi yönde çıkarsa çıksın geçerlidir.

**13. Bu kadar çok model denenince "şans eseri kazanan" riski nasıl önleniyor?**
Aynı veriyle hem seçip hem raporlamak kazananın hatasını küçük gösterir. Bunu üç önlemle engelliyoruz: (i) aday listesi sonuçlar görülmeden sabitlenir ve sonradan genişletilmez; (ii) birincil sonuç, her katta yalnızca iç doğrulamayla seçim yapan iç içe seçim hatasıdır; (iii) kazananla diğer adaylar arasındaki farklar Holm düzeltmesiyle sınanır ve fark bulunamazsa tek kazanan yerine "en iyiler kümesi" raporlanır. Gerçek dünya modelinde ise seçim, kilitli test görülmeden doğrulama MAE'siyle yapılıp commit edilir.

---

## Bölüm 11 — Nihai Teknik Karar Tablosu

| Araştırma bileşeni | İncelenen alternatifler | Önerilen yöntem | Seçim gerekçesi | Veri setiyle ilişkisi | Mimari içindeki konumu | Doğrulama yöntemi | Beklenen katkı | Hesaplama maliyeti | Riskler |
|---|---|---|---|---|---|---|---|---|---|
| Etiket tanımı | Derinlikten etiket; %2; MOR (%5) | Mevcut %2 korunur + MOR sütunu | FRIDA ve PWD22 MOR kullanır [D/L]; geçmiş sonuçlar korunur | Sentetik ↔ FVEI ölçek uyumu | – | Birim test, FRIDA *080 | Karşılaştırılabilirlik | İhmal edilebilir | Rapor karmaşası → çift sütunlu tablolar |
| Veri birleştirme | Ortak havuz; ayrı görevler | Ayrı görevler (G1–G3) | Farklı eşik, aralık ve sansür | Tüm veri setleri | – | Spearman, sabit-MOR testi | Geçerli genelleme iddiası | Düşük | – |
| Sentetik CV | Hold-out, K-Fold, Group K-Fold, LOGO, nested | **Group K-Fold (K = 6), neredeyse-kopya grupları** | Sahne içi ve sahneler arası bağımlılık [D] | 84 sahne → 70 grup | – | Sızıntı testleri; grup-Wilcoxon + Holm + bootstrap | Güvenilir belirsizlik | 6 kat × 3 seed | Grup eşiği → katı gruplama duyarlılığı |
| FVEI değerlendirmesi | Stratified tek bölme; LOCO; (kamera, gün) grupları | Kilitli test (finalistler, tek sefer) + zaman damgasıyla (kamera, gün) gruplu duyarlılık | 3 kamera [L]; ekrana gömülü tarih-saat [D] | FVEI | – | Doğrulamayla seçim; gruplu CV | Sızıntıdan arındırılmış gerçek dünya tahmini | Finalist başına 3 × ince ayar | Damga okunamazsa sınırlılık |
| Model seçimi | Test ile seçim; tek bölme; iç içe seçim | **47 adaylık sabit liste + iç içe seçim + en iyiler kümesi** | Kazananın laneti; makalenin birincil iddiası | Sentetik + FVEI | Tüm mimari | Ön kayıt; seçim commit'i testten önce | Güvenilir "en iyi model" iddiası | 846 sentetik koşu + 9–15 FVEI koşusu | Süre → önceden kayıtlı kesme kuralı |
| Karıştırıcı kontrolü | Yok sayma; başlık eşitleme; tarif eşitleme | VGG16 / VGG16-GAP; ResNet50 V1 / V2 | 12,9 M vs 1,1 M; V1 vs V2 [D] | Sentetik | Başlık, ağırlık | F-A ailesi | Ana bulgunun doğru yorumu | Düşük (önbellek) | Fark küçük çıkabilir (geçerli sonuç) |
| Derinlik | Tüm aile; alt küme; ResNet60 | VGG11/13/16/19, ResNet18/34/50/101 (V1) | Aile içi izolasyon; ResNet60 standart değil [L] | Sentetik | Omurga | Page testi, bitişik Wilcoxon | RQ1 yanıtı | Orta | VGG19/R101 belleği → önbellek |
| Attention mekanizması | SE, CBAM, ECA, CA, BAM, Non-local | **SE, CBAM ve CA yarışır** (CA fiziksel hipotez) | Üç farklı bilgi türü: global kanal, yerel uzamsal, eksen-konumsal | Sentetik (geçirgenlik bilinir) | Her omurgada geç; VGG16/ResNet50'de orta ve erken | F-C, F-P, F-H aileleri; fizik korelasyonu | RQ2 | Çok düşük parametre | Katkı çıkmayabilir |
| Attention yerleşimi | Blok 3/4/5, pool sonrası, başlık; R layer3/layer4/bottleneck içi | Geç (tüm omurgalar); VGG16 Blok 4 ve Blok 3; ResNet50 `layer3`; artık kapı γ₀ = 0 | RF ve satır çözünürlüğü dengesi; dondurulmuş omurga uyumu | Sentetik | 512×14×14 → 256×56×56 | Eşleştirilmiş karşılaştırma (F-P) | Danışman önerisi 1 | Düşük–orta | Orta katmanda dağılım kayması → γ₀ = 0 |
| Yorumlanabilirlik | Grad-CAM; attention haritası; silme/ekleme | Üçü birlikte + gerçek geçirgenlik | Haritalar tek başına nedensel değildir [L] | Sentetik | – | Rastgeleleştirme sağlamlık testi | Fiziksel doğrulama | Düşük | Aşırı yorum → yalnızca silme testiyle iddia |
| İstatistik | Kat t-testi; Wilcoxon; Nadeau–Bengio; Bayes | Grup-Wilcoxon + Holm + grup-bootstrap; Nadeau–Bengio ikincil | Katlar bağımsız değil [L]; mevcut protokolle tutarlı | Tüm CV | – | Ön kayıt | Doğru belirsizlik | – | – |
| Nihai model | Test sonucuna göre seçim; eski modeli koruma; doğrulamayla yeni seçim | **TÜBİTAK modeli korunur; makale modeli FVEI doğrulama MAE'siyle seçilir ve testten önce commit edilir** | Kilitli testin seçimde kullanılmaması | FVEI | – | Seçim commit'i → tek test değerlendirmesi | Bilimsel dürüstlük + güncel en iyi model | – | AGENTS kuralı 1'in güncellenmesi gerekir |
| Prototip | Model değişikliği; model kartı | Model kartı + gecikme ölçümü | Etiket tanımı ve sansürün kullanıcıya gösterilmesi | FVEI | – | Uçtan uca test | AUS uygunluğu | Düşük | – |

---

## Ek A — Bu İncelemede Yapılan Doğrulamalar

| Kontrol | Yöntem | Sonuç |
|---|---|---|
| FRIDA'nın sis eşiği | `U080` görüntüsü, `LIma` ve `Dmap` kullanılarak $\beta = -\ln t / d$ medyanı (5–60 m, $\lvert J-A \rvert > 0{,}15$) | β ≈ 0,0375 → MOR 79,9 m (üç sahnede aynı) |
| Gökyüzü derinlik sınırı | `.fdd` istatistikleri | FRIDA en çok 1 000 m, FRIDA2 en çok 500 m |
| Neredeyse-kopya sahneler | 64×48 normalize görüntü ve log-derinlik korelasyonu (ikisi birlikte > 0,95), tek bağlantı, görsel kontrol | 84 → 70 grup; 4 test sahnesinin eğitim/doğrulamada eşi var |
| Başlık ve parametreler | `build_regression_model` + `freeze_all_but_head` | VGG16 12 911 361, ResNet50 1 114 881 eğitilebilir parametre |
| Ağırlık sürümleri | `torchvision` 0.28 metadata | ResNet50 DEFAULT = IMAGENET1K_V2; VGG16 DEFAULT = IMAGENET1K_V1 |
| Alıcı alanlar | Analitik RF hesabı | VGG16 B3/B4/B5: 40/92/196 px; ResNet50 layer3/4: 267/427 px |
| FVEI dosya adları | Manifest desen analizi | Kamera/zaman yok; indeks zaman sırası değil (lag-1 r ≈ 0,01–0,07) |
| FVEI kaynak yayın | Makale metni | 3 sahne, PWD22, 1920×1080, GB/T 31445-2015, 500 ≤ V "açık" sınıfı |

Bu kontrollerin hiçbiri bir modeli eğitmemiş veya FVEI kilitli testini kullanmamıştır. Neredeyse-kopya sahnelerdeki MAE kırılımı yalnızca betimleyicidir ve hiçbir karara girmez.

---

## Kaynakça

### Görüş mesafesi, atmosfer fiziği, veri setleri

- Koschmieder, H. (1924). Theorie der horizontalen Sichtweite. *Beiträge zur Physik der freien Atmosphäre*, 12, 33–53, 171–181.
- Middleton, W. E. K. (1952). *Vision Through the Atmosphere*. University of Toronto Press.
- WMO (en güncel baskı). *Guide to Instruments and Methods of Observation* (WMO-No. 8), Vol. I, "Measurement of Visibility" (MOR tanımı, %5 eşiği). <https://library.wmo.int/>
- Narasimhan, S. G., Nayar, S. K. (2002). Vision and the atmosphere. *IJCV*, 48(3), 233–254. <https://doi.org/10.1023/A:1016328200723>
- Hautière, N., Tarel, J.-P., Lavenant, J., Aubert, D. (2006). Automatic fog detection and estimation of visibility distance through use of an onboard camera. *Machine Vision and Applications*, 17(1), 8–20. <https://doi.org/10.1007/s00138-005-0011-1>
- Tarel, J.-P., Hautière, N., Cord, A., Gruyer, D., Halmaoui, H. (2010). Improved visibility of road scene images under heterogeneous fog. *IEEE Intelligent Vehicles Symposium (IV'10)*. <http://perso.lcpc.fr/tarel.jean-philippe/publis/iv10.html>
- Tarel, J.-P., Hautière, N., Caraffa, L., Cord, A., Halmaoui, H., Gruyer, D. (2012). Vision enhancement in homogeneous and heterogeneous fog. *IEEE Intelligent Transportation Systems Magazine*, 4(2), 6–20. (FRIDA2)
- He, K., Sun, J., Tang, X. (2009). Single image haze removal using dark channel prior. *CVPR*. (TPAMI 33(12), 2011)
- Yang, W., Zhao, Y., Li, Q., Zhu, F., Su, Y. (2023). Multi visual feature fusion based fog visibility estimation for expressway surveillance using deep learning network. *Expert Systems with Applications*, 234, 121151. <https://doi.org/10.1016/j.eswa.2023.121151> (FVEI)
- Xun, L., Zhang, H., Yan, Q., Wu, Q., Zhang, J. (2022). VISOR-NET: Visibility estimation based on deep ordinal relative learning under discrete-level labels. *Sensors*, 22(16), 6227. <https://www.mdpi.com/1424-8220/22/16/6227> (FHVI)
- Xiao, J. ve ark. (2023). Highway visibility estimation in foggy weather via multi-scale fusion network. *Sensors*, 23(24), 9739. <https://doi.org/10.3390/s23249739>
- Visibility estimation based on weakly supervised learning under discrete label distribution. *Sensors* (2023). <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10708791/>
- Li, J., Lo, W. L., Fu, H., Chung, H. S. H. (2021). A transfer learning method for meteorological visibility estimation based on feature fusion method. *Applied Sciences*, 11(3), 997. <https://www.mdpi.com/2076-3417/11/3/997>
- Palvanov, A., Cho, Y. I. (2019). VisNet: Deep convolutional neural networks for forecasting atmospheric visibility. *Sensors*, 19(6), 1343. <https://doi.org/10.3390/s19061343>
- Kopecká, J., Kopecký, D., Doležel, P., Rácová, Z. CIDET VO3 Visibility Dataset. Zenodo. <https://doi.org/10.5281/zenodo.15494899>
- Wang, Y., Zhou, L., Xu, Z. (2025). Traffic road visibility retrieval in the Internet of Video Things through physical feature based learning network. *IEEE T-ITS*, 26(3), 3629–3642. <https://ieeexplore.ieee.org/document/10817150>
- Sakaridis, C., Dai, D., Van Gool, L. (2018). Semantic foggy scene understanding with synthetic data. *IJCV*, 126, 973–992. <https://arxiv.org/abs/1708.07819>

### Mimariler ve transfer öğrenme

- Simonyan, K., Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. *ICLR*. <https://arxiv.org/abs/1409.1556>
- He, K., Zhang, X., Ren, S., Sun, J. (2016a). Deep residual learning for image recognition. *CVPR*. <https://arxiv.org/abs/1512.03385>
- He, K., Zhang, X., Ren, S., Sun, J. (2016b). Identity mappings in deep residual networks. *ECCV*. <https://arxiv.org/abs/1603.05027>
- Veit, A., Wilber, M., Belongie, S. (2016). Residual networks behave like ensembles of relatively shallow networks. *NeurIPS*. <https://arxiv.org/abs/1605.06431>
- Bengio, Y., Simard, P., Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE TNN*, 5(2), 157–166. <https://doi.org/10.1109/72.279181>
- Glorot, X., Bengio, Y. (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*.
- Yosinski, J., Clune, J., Bengio, Y., Lipson, H. (2014). How transferable are features in deep neural networks? *NeurIPS*. <https://arxiv.org/abs/1411.1792>
- Kornblith, S., Shlens, J., Le, Q. V. (2019). Do better ImageNet models transfer better? *CVPR*. <https://arxiv.org/abs/1805.08974>
- Raghu, M., Zhang, C., Kleinberg, J., Bengio, S. (2019). Transfusion: Understanding transfer learning for medical imaging. *NeurIPS*. <https://arxiv.org/abs/1902.07208>
- Islam, M. A., Jia, S., Bruce, N. D. B. (2020). How much position information do convolutional neural networks encode? *ICLR*. <https://arxiv.org/abs/2001.08248>
- PyTorch / torchvision model belgeleri (parametre, GFLOPs, doğruluk, V1/V2 tarifleri). <https://pytorch.org/vision/stable/models.html>; V2 tarifi: <https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/>

### Attention

- Hu, J., Shen, L., Sun, G. (2018). Squeeze-and-excitation networks. *CVPR* (TPAMI 2020). <https://arxiv.org/abs/1709.01507>
- Woo, S., Park, J., Lee, J.-Y., Kweon, I. S. (2018). CBAM: Convolutional block attention module. *ECCV*. <https://arxiv.org/abs/1807.06521>
- Park, J., Woo, S., Lee, J.-Y., Kweon, I. S. (2018). BAM: Bottleneck attention module. *BMVC*. <https://arxiv.org/abs/1807.06514>
- Wang, Q., Wu, B., Zhu, P., Li, P., Zuo, W., Hu, Q. (2020). ECA-Net: Efficient channel attention for deep convolutional neural networks. *CVPR*. <https://arxiv.org/abs/1910.03151>
- Hou, Q., Zhou, D., Feng, J. (2021). Coordinate attention for efficient mobile network design. *CVPR*. <https://arxiv.org/abs/2103.02907>
- Wang, X., Girshick, R., Gupta, A., He, K. (2018). Non-local neural networks. *CVPR*. <https://arxiv.org/abs/1711.07971>
- Fu, J. ve ark. (2019). Dual attention network for scene segmentation. *CVPR*. <https://arxiv.org/abs/1809.02983>
- Guo, M.-H. ve ark. (2022). Attention mechanisms in computer vision: A survey. *Computational Visual Media*, 8, 331–368. <https://arxiv.org/abs/2111.07624>

### Yorumlanabilirlik

- Selvaraju, R. R. ve ark. (2017). Grad-CAM. *ICCV*. <https://arxiv.org/abs/1610.02391>
- Adebayo, J. ve ark. (2018). Sanity checks for saliency maps. *NeurIPS*. <https://arxiv.org/abs/1810.03292>
- Petsiuk, V., Das, A., Saenko, K. (2018). RISE: Randomized input sampling for explanation of black-box models. *BMVC*. <https://arxiv.org/abs/1806.07421>

### Doğrulama ve istatistik

- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895–1923. <https://doi.org/10.1162/089976698300017197>
- Nadeau, C., Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52, 239–281. <https://doi.org/10.1023/A:1024068626366>
- Bengio, Y., Grandvalet, Y. (2004). No unbiased estimator of the variance of K-fold cross-validation. *JMLR*, 5, 1089–1105. <https://www.jmlr.org/papers/v5/grandvalet04a.html>
- Varma, S., Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91. <https://doi.org/10.1186/1471-2105-7-91>
- Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR*, 11, 2079–2107. <https://www.jmlr.org/papers/v11/cawley10a.html>
- Hansen, P. R., Lunde, A., Nason, J. M. (2011). The model confidence set. *Econometrica*, 79(2), 453–497. <https://doi.org/10.3982/ECTA5771>
- Roberts, D. R. ve ark. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929. <https://doi.org/10.1111/ecog.02881>
- Bates, S., Hastie, T., Tibshirani, R. (2023). Cross-validation: What does it estimate and how well does it do it? *JASA*. <https://arxiv.org/abs/2104.00673>
- Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9). <https://arxiv.org/abs/2207.07048>
- Bouthillier, X. ve ark. (2021). Accounting for variance in machine learning benchmarks. *MLSys*. <https://arxiv.org/abs/2103.03098>
- Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *JMLR*, 7, 1–30.
- Page, E. B. (1963). Ordered hypotheses for multiple treatments: A significance test for linear ranks. *JASA*, 58(301), 216–230.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

> **Not:** Kaynak bilgileri makaleye girmeden önce yayıncı sayfasından son kez kontrol edilmelidir. Özellikle Xiao ve ark. (2023) yazar listesi ve PMC10708791 makalesinin künyesi yalnızca arama sonuçlarından doğrulanmıştır. Literatürdeki hiçbir başarım sonucu bu projede gerçekleşecekmiş gibi sunulmamıştır.
