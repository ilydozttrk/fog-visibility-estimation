# Sisli Görüntülerden Görüş Mesafesi Regresyonunda Omurga ve Dikkat Modülü Seçimi: Ön Kayıtlı İç İçe Gruplu Çapraz Doğrulama ve Gerçek Dünya Aktarımı

**Backbone and Attention Module Selection for Visibility Distance Regression from Foggy Images: Pre-registered Nested Grouped Cross-Validation and Real-World Transfer**

İlayda Öztürk^1^, [Danışman adı]^1^

^1^ [Bölüm, Fakülte, Üniversite, Şehir, Türkiye]

Sorumlu yazar: [e-posta]

> **Taslak notu (gönderimden önce silinecek):** Bu metin hedef dergiden bağımsız hazırlanmıştır. Dergi seçilince kalıba, sözcük sınırına ve kaynak biçimine göre uyarlanacaktır. Köşeli parantez içindeki alanlar doldurulacaktır.

## Öz

Görüntü tabanlı görüş mesafesi kestiriminde mimari karşılaştırmalar çoğunlukla tek bir rastgele bölme, tek bir tohum ve testte seçilen modellerle raporlanmaktadır. Bu çalışmada sisli yol görüntülerinden görüş mesafesi regresyonu için 47 yapılandırma (10 VGG ve ResNet omurgası; SE, CBAM ve koordinat dikkati modülleri; üç yerleşim) önceden kaydedilmiş bir protokolle karşılaştırılmıştır. Omurgalar ImageNet ağırlıklarıyla dondurulmuş, FRIDA ve FRIDA2 derinlik haritalarından Koschmieder modeliyle üretilen 672 sentetik görüntüde, neredeyse aynı sahneleri aynı gruba toplayan 6 katlı gruplu çapraz doğrulama ile 3 tohumda eğitilmiştir (846 koşu). Birincil sonuç olarak, yalnızca iç doğrulamayla seçim yapan yöntemin iç içe seçim hatası 60,47 m (%95 GA 49,69–70,76 m) bulunmuştur. Sentetik kazanan, orta katmanında SE bulunan ResNet-50 modelinin CV dışı hatası (51,05 m) resmî VGG16 tabanından anlamlı düzeyde düşüktür (fark −11,94 m, Holm p = 0,005). Geç katmana eklenen dikkat modülleri 30 karşılaştırmanın hiçbirinde anlamlı iyileşme sağlamamış, 25'inde pratik olarak eşdeğer bulunmuştur. Finalistler gerçek otoyol görüntülerinden oluşan FVEI veri setinde ince ayarlanmış; makale modeli kilitli testten önce doğrulama hatasıyla seçilmiştir. Kilitli testte tüm finalistler 24,4–25,7 m MAE vermiş ve hiçbiri mevcut proje modelinden (25,13 m) Holm düzeltmesinden sonra anlamlı farklı bulunmamıştır. Dış testlerde modeller görüşü orta-yüksek düzeyde sıralayabilmiş (FROSI'de Spearman ρ 0,44–0,86), ancak heterojen siste ve eğitim aralığı dışında ölçeği yanlış kestirmiştir. Sonuçlar, sentetik veride görülen mimari üstünlüğün gerçek veriye taşınmadığını ve değerlendirme tasarımının mimari seçiminden daha belirleyici olduğunu göstermektedir.

**Anahtar kelimeler:** Görüş mesafesi kestirimi, sis, transfer öğrenme, dikkat mekanizması, iç içe çapraz doğrulama, ön kayıt

## Abstract

Architecture comparisons for image-based visibility estimation are usually reported on a single random split, with a single seed and with models selected on the test set. We compared 47 configurations for visibility distance regression from foggy road images (10 VGG and ResNet backbones; SE, CBAM and coordinate attention; three placements) under a pre-registered protocol. Backbones were frozen with ImageNet weights and trained on 672 synthetic images generated with the Koschmieder model from FRIDA and FRIDA2 depth maps, using 6-fold grouped cross-validation that keeps near-duplicate scenes together and three seeds (846 runs). The primary outcome, the nested selection error of choosing a configuration by inner validation only, was 60.47 m (95% CI 49.69–70.76 m). The synthetic winner, a ResNet-50 with mid-level SE attention, had a lower out-of-fold error (51.05 m) than the official VGG16 baseline (difference −11.94 m, Holm p = 0.005). Late attention modules gave no significant improvement in any of 30 comparisons and were practically equivalent in 25. Finalists were fine-tuned on the real expressway dataset FVEI and the paper model was selected by validation error before the locked test. On the locked test all finalists reached 24.4–25.7 m MAE and none differed significantly from the existing project model (25.13 m) after Holm correction. In external tests the models ranked visibility moderately to well (Spearman ρ 0.44–0.86 on FROSI) but misjudged the scale under heterogeneous fog and outside the training range. The architectural advantage observed on synthetic data did not carry over to real data, and evaluation design mattered more than the choice of architecture.

**Keywords:** Visibility estimation, fog, transfer learning, attention mechanism, nested cross-validation, pre-registration

## 1. Giriş

Sis, karayolu ve havacılıkta görüş mesafesini birkaç dakika içinde birkaç yüz metreden birkaç on metreye düşürebilir. Görüş mesafesi meteorolojide meteorolojik optik menzil (MOR) olarak tanımlanır ve %5 kontrast eşiğine karşılık gelir [1]. Görüş ölçerler doğru ancak pahalıdır ve seyrek kurulur. Yol kenarındaki gözetim kameraları ise yaygındır. Bu nedenle görüş mesafesinin kamera görüntülerinden kestirimi uzun süredir çalışılan bir problemdir [2], [3], [4].

Erken yöntemler Koschmieder yasasına [5] dayanarak yol yüzeyindeki parlaklık profilinden veya kontrasttan görüşü hesaplamıştır [2]. Son on yılda bu problem çoğunlukla derin öğrenmeyle ele alınmaktadır. ImageNet ön eğitimli evrişimli ağlar öznitelik çıkarıcı ya da ince ayarlanan omurga olarak kullanılmış [6], [7], [8], sıralı ve etiket dağılımlı kayıplar önerilmiş [9], [10], [11] ve dikkat modülleri mimarilere eklenmiştir [12], [13], [14], [15]. Gerçek etiketli veri az olduğundan, derinlik haritası bilinen sahnelere fiziksel modelle sis eklenerek üretilen sentetik veriler de kullanılmaktadır [16], [17], [18], [19].

Bu literatürde iki yöntemsel sorun dikkat çekmektedir. Birincisi, mimariler çoğunlukla tek bir rastgele bölmede ve tek tohumla karşılaştırılmaktadır. Sabit kameralardan alınan ardışık kareler rastgele bölündüğünde, test görüntülerinin dakikalar önceki ya da sonraki eşleri eğitimde bulunabilir. İkincisi, en iyi model çoğunlukla test kümesindeki sonuca bakılarak seçilmekte ve aynı test sonucuyla raporlanmaktadır. Bu durum, seçim yanlılığı nedeniyle iyimser hata tahminlerine yol açar [20], [21]. Ayrıca SE [22], CBAM [23] ve koordinat dikkati (CA) [24] gibi dikkat modüllerinin aynı protokol altında, farklı omurgalarda ve farklı katmanlarda sistematik olarak karşılaştırıldığı bir çalışmaya rastlanmamıştır.

Bu çalışma, TÜBİTAK 2209-A kapsamında geliştirilen bir VGG16 tabanlı görüş mesafesi regresyon modelinin üzerine kurulmuş ve bu mimari kararın geniş ve yansız bir karşılaştırmada nasıl göründüğünü sorgulamıştır. Çalışmanın katkıları şunlardır:

1. 47 yapılandırma (omurga × başlık × dikkat türü × yerleşim) sonuçlar görülmeden önce kaydedilmiş bir protokolle, neredeyse aynı sahneleri gruplayan 6 katlı çapraz doğrulama ve 3 tohumla karşılaştırılmıştır. Birincil sonuç, kazananın kendi hatası değil, seçim yönteminin iç içe çapraz doğrulamayla ölçülen yansız hatasıdır.
2. Geç katmandaki dikkat modüllerinin katkısı, 10 omurgada tam faktöriyel olarak ve önceden tanımlanmış eşdeğerlik ölçütüyle değerlendirilmiştir.
3. Makale modeli gerçek veride kilitli testten önce yalnızca doğrulama hatasıyla seçilmiş ve seçim kaydı test değerlendirmesinden önce sürüm kontrolüne işlenmiştir. Gerçek veri setindeki zaman sızıntısı, görüntülerdeki tarih-saat damgasından ölçülmüş ve gün gruplu çapraz doğrulamayla etkisi sınanmıştır.
4. Modeller sabit görüşte heterojen sis, iki gerçek veri seti ve bir sentetik dış veri setinde test edilmiş; dikkat haritalarının fiziksel duyarlılıkla ilişkisi rastgele model karşılaştırmasıyla sınanmıştır.

Bölüm 2 ilgili çalışmaları, Bölüm 3 veri ve yöntemi, Bölüm 4 bulguları, Bölüm 5 tartışmayı ve Bölüm 6 sonuçları sunmaktadır.

## 2. İlgili Çalışmalar

**Fiziksel temeller ve sentetik veri.** Homojen siste bir pikselin gözlenen yoğunluğu $I = J\,t + A\,(1-t)$ ile verilir; burada $J$ sissiz parlaklık, $A$ atmosferik ışık ve $t = e^{-\beta d}$ derinliğe ($d$) bağlı geçirgenliktir [25]. Koschmieder yasasına göre görüş mesafesi $V = -\ln(\varepsilon)/\beta$'dır; $\varepsilon = 0{,}05$ MOR'u, $\varepsilon = 0{,}02$ ise klasik görüş tanımını verir [5], [1]. FRIDA ve FRIDA2, derinlik haritası bilinen sentetik yol sahnelerinde homojen ve heterojen sis içerir [16], [17]. FROSI, trafik işaretli yol görüntülerine yedi sis düzeyi ekler [19]. Foggy Cityscapes, gerçek kent görüntülerine derinlik kestirimiyle sis ekler [18]. Sentetik veriyle eğitilen modellerin gerçek kameralara aktarımının zayıf olduğu bildirilmiştir [26]; daha karmaşık sis üretiminin genellemeyi iyileştirdiğine ilişkin bulgular da vardır [27].

**Derin öğrenme ve transfer öğrenme.** Erken çalışmalar ön eğitimli ağlardan alınan öznitelikleri SVR veya yapay sinir ağlarıyla görüşe eşlemiştir [28], [6], [7], [29]. VisNet, farklı ön işlemlerden geçen görüntüleri paralel kollarla sınıflandırmıştır [8]. Sonraki çalışmalar görevi sıralı öğrenme [9], etiket dağılımı öğrenme [11], [10], hiyerarşik regresyon [30] ve piksel düzeyinde regresyon [31] olarak formüle etmiştir. ImageNet doğruluğu yüksek modellerin her zaman daha iyi aktarılmadığı, ağırlık eğitim tarifinin aktarımı etkilediği gösterilmiştir [32].

**Dikkat mekanizmaları.** SE kanal ağırlıklarını küresel bağlamdan türetir [22]; CBAM kanal ve uzamsal dikkati sırayla uygular [23]; CA kanal dikkatini yatay ve dikey konum bilgisiyle birleştirir [24]. Görüş tahmininde çift doğrusal dikkat havuzlama [10], aralığa duyarlı kanal ve uzamsal dikkat [12], çok ölçekli geçirgenlik dikkati [13], Swin Transformer ve CNN kollarının CA ile birleştirilmesi [14] ve EfficientNet'te SE yerine CBAM kullanımı [15] önerilmiştir. Bu çalışmaların her biri tek bir dikkat türünü tek bir mimaride değerlendirmektedir.

**Gerçek veri setleri ve değerlendirme.** Gerçek veri setleri çoğunlukla tek bir kurumdan ya da az sayıda kameradan gelir: FVEI otoyol kameraları [33], HKCHC-VD tek bir sabit kamera [12] ve CIDET tek bir gözetim kamerası [34], [35]. Tam metni okunan çalışmaların çoğunda veri rastgele bölünmüş ya da bölme yöntemi belirtilmemiştir; çoklu tohum ve güven aralığı nadiren raporlanmaktadır [12], [13], [30], [7]. Çok kipli ve zamansal modeller son yıllarda öne çıkmaktadır [34], [36], [37]; bu çalışma yalnızca tek görüntüyle sınırlıdır.

**Seçim yanlılığı.** Aynı veriyle hem model seçmek hem de seçilen modeli değerlendirmek hatayı olduğundan düşük gösterir; iç içe çapraz doğrulama bu yanlılığı giderir [21], [20]. Çok sayıda aday arasında "en iyi" tek bir modeli ilan etmek yerine, ondan anlamlı düzeyde kötü olmayan adaylar kümesini raporlamak da önerilmiştir [38].

## 3. Materyal ve Yöntem

### 3.1. Ön kayıt ve sapma kaydı

Çalışmanın protokolü (araştırma soruları, aday listesi, eğitim ayarları, katlar, karşılaştırma aileleri, etiket kuralları ve gerçek dünya aşaması) hiçbir yeni yapılandırma koşulmadan önce yazılmış ve sürüm kontrolüne işlenmiştir [39]. Protokolden her sapma ve her uygulama ayrıntısı, ilgili hesaplamadan önce tarihli bir sapma kaydı satırı olarak eklenmiştir. Bu satırlarda sonuçların o tarihte görülüp görülmediği de belirtilmiştir. Protokol yazılmadan önce bilinen sonuçlar (önceki tek bölmeli VGG16–ResNet50 karşılaştırması ve FVEI testindeki önceki üç model) protokolde açıkça listelenmiştir. Proje takvimi nedeniyle tüm tarihler bir kez bir ay ileri alınmış ve bu da sapma kaydına işlenmiştir.

### 3.2. Sentetik veri ve etiket tanımı

Sentetik veri, FRIDA'nın 18 ve FRIDA2'nin 66 sahnesinin sissiz görüntüleri ve derinlik haritalarından üretilmiştir [16], [17]. Her sahneye homojen sis, beyaz atmosferik ışık ($A = 1$) ve sekiz görüş düzeyi (50, 80, 100, 150, 200, 300, 500 ve 800 m) uygulanmış; toplam 84 × 8 = 672 görüntü elde edilmiştir. Etiketler %2 kontrast eşiğindedir ($\beta = -\ln 0{,}02 / V$). Tüm hatalar ayrıca MOR (%5) ölçeğinde de raporlanmıştır: $V_{\text{MOR}} = 0{,}7658\,V_{2\%}$. Ölçek doğrusal olduğundan kararlar değişmez. Bu makalede aksi belirtilmedikçe değerler %2 ölçeğindedir.

**Sahne grupları.** FRIDA2'nin bazı sahneleri aynı yolun birbirine çok yakın görüşleridir. İki sahne, 64 × 48 boyutundaki gri tonlamalı görüntülerinin ve log-derinlik haritalarının Pearson korelasyonu birlikte 0,95'i aştığında bağlanmış ve tek bağlantılı bileşenler grup olarak alınmıştır. Etiket veya model çıktısı kullanılmamıştır. Sonuçta 84 sahne 70 gruba toplanmış, en büyük grup dokuz otoyol sahnesini içermiştir. Sahneler ayrıca dört ortama ayrılmıştır: FRIDA kent (18), FRIDA2 otoyol (14), FRIDA2 kırsal (10) ve FRIDA2 kent (42).

### 3.3. Adaylar

Adaylar üç turda tanımlanmıştır (Tablo 1). Tüm omurgalar torchvision ImageNet ağırlıklarıyla başlatılmıştır; her adayda ağırlık sürümü (V1/V2) açıkça belirtilmiştir.

**Tablo 1.** Aday yapılandırmaları (toplam 47).

| Tur | Tanım | Sayı |
|---|---|---:|
| 1: Omurgalar | VGG11, VGG13, VGG16, VGG19 (düzleştirme başlığı); VGG16-GAP; ResNet-18, 34, 50 (V1), 50 (V2), 101 (GAP başlığı) | 10 |
| 2: Geç dikkat | Tur 1'in her omurgası × {SE, CBAM, CA}, son evrişim aşamasının çıkışında (L) | 30 |
| 3: Yerleşim | VGG16 + {SE, CBAM, CA} 4. blokta (P1–P3), VGG16 + CA 3. blokta (P4); ResNet-50 (V1) + {SE, CBAM, CA} `layer3` çıkışında (P5–P7) | 7 |

Düzleştirme başlığı, 7 × 7 havuzlanmış öznitelikleri 512 ve 128 nöronlu iki tam bağlı katmana, GAP başlığı ise küresel ortalama havuzlanmış öznitelikleri aynı katmanlara verir; iki başlıkta da ReLU ve 0,3 bırakma (dropout) kullanılır. SE ve CBAM'de azaltma oranı 16, CBAM'in uzamsal çekirdeği 7'dir. CA, özgün tanımına uygun olarak satır ve sütun ortalama havuzlama, $\max(8, C/32)$ ara boyut ve h-swish etkinleştirmesi kullanır [24]. Tüm dikkat modülleri kapılı bir artık bağlantıyla eklenmiştir: $Y = (1-\gamma)\,X + \gamma\,\mathcal{A}(X)$, $\gamma_0 = 0$. Böylece eğitimin başında her aday kendi dikkatsiz tabanıyla birebir aynıdır ve modülün katkısı yalnızca öğrenilen $\gamma$ üzerinden ortaya çıkar.

### 3.4. Eğitim

Tüm adaylar aynı ayarlarla eğitilmiştir: omurga tamamen dondurulmuş, BatchNorm istatistikleri sabit; yalnızca başlık, dikkat modülü ve $\gamma$ eğitilmiştir. Adam (öğrenme oranı $10^{-4}$, ağırlık sönümü $10^{-5}$), L1 kaybı, 16'lık yığın, en fazla 200 dönem ve iç doğrulama hatası 20 dönem iyileşmezse erken durdurma kullanılmıştır. Girdi 224 × 224'e yeniden boyutlandırılmış ve ImageNet istatistikleriyle normalize edilmiştir; veri artırma yoktur. Hiperparametre ayarlaması yapılmamıştır. Her yapılandırma 6 dış katta ve 3 tohumda (42, 7, 123) eğitilmiş, toplam 846 koşu yapılmıştır. Dondurulmuş aktivasyonlar dikkat noktasına kadar önbelleğe alınmış; önbellekli ve önbelleksiz çıktıların eşitliği birim testlerle doğrulanmıştır. Koşuların tamamı tek bir NVIDIA GeForce GTX 1650 GPU'da yapılmıştır.

### 3.5. Çapraz doğrulama ve iç içe seçim

70 grup 6 kata ayrılmıştır (her katta 14 sahne, 112 görüntü). Dış kat $k$ test, $k+1$ (mod 6) iç doğrulama ve kalan dört kat eğitim olarak kullanılmıştır. İç doğrulama hem erken durdurma hem seçim için kullanılmış, dış test katı hiçbir seçimde görülmemiştir.

$v(c,k)$, aday $c$'nin $k$. dış kattaki iç doğrulama hatasının 3 tohum ortalaması; $t(c,k)$ ise aynı modellerin tahmin ortalamasıyla dış test katındaki hatadır. **Birincil sonuç** iç içe seçim hatasıdır: her kat için $c^*_k = \arg\min_c v(c,k)$ seçilir ve $E_{\text{seçim}} = \frac{1}{6}\sum_k t(c^*_k, k)$ hesaplanır [21], [20]. Bu değer, "47 aday arasından iç doğrulamayla seçim yapma" yönteminin yeni sahnelerdeki yansız hata tahminidir. **Sentetik kazanan** $W$, ortalama iç doğrulama hatası en düşük adaydır; $W$'nin CV dışı hatası seçimle aynı katları paylaştığı için iyimser olabilir.

Duyarlılık analizi olarak ortam-dışarıda-bırakma (LOEO) çapraz doğrulaması yapılmıştır: her seferinde bir ortamın tüm sahneleri test edilmiş, kalan grupların %15'i iç doğrulamaya ayrılmıştır. LOEO, Tur 1'in 10 omurgası ve $W$ için koşulmuştur ve betimleyicidir.

### 3.6. Karşılaştırmalar ve etiketler

Tüm karşılaştırmalar CV dışı tahminlerle 70 grup düzeyinde yapılmıştır: grup MAE farklarına iki yönlü Wilcoxon işaretli sıralar testi, aile içinde Holm düzeltmesi [40] ($\alpha = 0{,}05$), grup bootstrap %95 güven aralığı (GA; 10 000 tekrar) ve kat tutarlılığı. Karşılaştırma aileleri şunlardır: onaylayıcı aile (B-VGG16 → $W$, B-R50v2 → $W$, B-VGG16 → B-R50v2), en iyiler kümesi ($W$ → diğer 46 aday), başlık ve ağırlık tarifi, bitişik derinlik, derinlik eğilimi (Page testi [41]), geç dikkat (30) ve yerleşim (7). Her fark için önceden tanımlanmış bir etiket kullanılmıştır (Tablo 2). Pratik eşdeğerlik sınırı ±5 m (MOR'da ±3,83 m) olarak belirlenmiştir.

**Tablo 2.** Karşılaştırma etiketleri (fark = MAE(karşılaştırılan) − MAE(referans)).

| Koşul | Etiket |
|---|---|
| Holm p < 0,05, GA üst sınırı < 0 ve en az 5/6 katta karşılaştırılan daha iyi | Anlamlı iyileşme |
| Holm p < 0,05, GA alt sınırı > 0 ve en az 5/6 katta referans daha iyi | Anlamlı kötüleşme |
| GA tamamen [−5, +5] m içinde | Pratik eşdeğerlik |
| GA 0'ı dışlıyor ya da Holm p < 0,05, ama ilk iki satır tam sağlanmıyor | Kısmi kanıt |
| Diğer | Belirsiz |

**En iyiler kümesi**, $W$ ve $W$'ye göre "anlamlı kötüleşme" etiketi almayan adaylardan oluşur; model güven kümesi yaklaşımının [38] Holm düzeltmeli basit bir karşılığıdır. Holm'a girmeyen ikincil gösterge olarak Nadeau–Bengio düzeltilmiş t-testi [42] de raporlanmıştır.

### 3.7. Gerçek dünya aşaması: FVEI

FVEI, Çin'deki bir otoyol gözetim sisteminden alınmış, görüş ölçer etiketli gerçek görüntülerden oluşur [33]. Veri sahiplerinden alınan 4 500 görüntülük kısmi paylaşım denetlenmiş; çelişkili ya da yinelenen 359 ve aralık dışı 32 görüntü çıkarılmıştır. Kesin etiketli 3 209 görüntü dört düzeye (0–49, 50–99, 100–199, 200–499 m) göre tabakalı olarak eğitim (2 245), doğrulama (480) ve kilitli test (482) kümelerine ayrılmıştır. "500 m veya üstü" anlamına gelen 900 görüntü kesin etiketli metriklerin dışında, ayrı bir analiz grubu olarak tutulmuştur. Veri sahibinin bildirdiğine göre bu paylaşımdaki tüm görüntüler aynı sahneden gelmektedir ve kamera bilgisi yoktur.

**Finalistler**, ortalama iç doğrulama hatasına göre ilk üç sentetik aday ile iki resmî model (B-VGG16 ve B-R50v2) olarak belirlenmiştir. Her finalist ImageNet ağırlıklarından başlatılmış ve FVEI'de son evrişim aşaması (öğrenme oranı $10^{-5}$), dikkat modülü ve başlık ($10^{-4}$) eğitilerek 20 dönem, 3 tohumla ince ayarlanmıştır. **Makale modeli**, 3 tohum ortalaması FVEI doğrulama hatası en düşük finalist olarak seçilmiş; dağıtım için o finalistin doğrulama hatası en düşük tohumu kullanılmıştır. Seçim kaydı kilitli test değerlendirmesinden önce sürüm kontrolüne işlenmiş ve ardından tüm finalistler kilitli testte bir kez değerlendirilmiştir. Her finalist, mevcut proje modeliyle (sentetik veride eğitilmiş VGG16'dan başlatılıp FVEI'de ince ayarlanmış model; 25,13 m) görüş düzeyine göre tabakalı eşleştirilmiş bootstrap ve Wilcoxon testiyle, Holm düzeltmesi altında karşılaştırılmıştır.

**Zaman sızıntısı.** FVEI görüntülerindeki tarih-saat damgası karakter şablonu eşleştirmesiyle okunmuş, rastgele 100 görüntüde kör elle kontrolde 100/100 doğru bulunmuştur (Wilson %95 GA 0,963–1,000). Bu okumalarla kilitli bölmedeki zaman yakınlığı ölçülmüş ve makale modeli ile B-VGG16 için eğitim + doğrulama verisinde 5 katlı gün gruplu ve grupsuz çapraz doğrulama yapılmıştır (60 koşu). Damganın bir kısayol olarak kullanılıp kullanılmadığı, damga bölgesi maskelenerek sınanmıştır.

### 3.8. Dış geçerlilik ve yorumlanabilirlik

Bu analizlerin tümü betimleyicidir ve hiçbir seçimi değiştirmez. Her biri hesaplamadan önce sapma kaydına bir satırla sabitlenmiştir.

- **FRIDA sabit-MOR testi:** FRIDA ve FRIDA2'nin MOR = 80 m (%2 ölçeğinde 104,4 m) olan homojen, heterojen, bulutlu homojen ve bulutlu heterojen görüntüleri (84 sahne × 4) kullanılmıştır. Her sahne, o sahneyi eğitimde görmemiş dış katın modelleriyle tahmin edilmiştir.
- **CIDET:** Tek bir sabit kameradan alınmış ve 84–3 915 m (medyan 3 146 m) etiketli 977 gerçek görüntü [34], [35]. Etiketler eğitim aralığının çok dışında kaldığından yalnızca Spearman ρ raporlanmıştır (gün düzeyinde küme bootstrap GA).
- **FROSI:** 168 konum × 3 işaret türü × 7 sis düzeyi (50–400 m) = 3 528 sentetik, homojen sisli görüntü [19], [43]. Makale modeli, B-VGG16 (FVEI'de ince ayarlı), aynı iki mimarinin sentetik CV modelleri (18 modelin ortalaması) ve proje modeli değerlendirilmiştir. Ön kayda göre birincil ölçü Spearman ρ'dur. MAE iki ölçekte hesaplanmıştır: düzey MOR'dur (B; hedef = düzey × 1,3059) ve düzey %2 ölçeğindedir (A). Ön kayıt, veri sahiplerinin 18.12.2026'ya kadar eşiği yazılı bildirmesi hâlinde o ölçeğin birincil sayılmasını öngörmüştür. Veri sahibi analizden sonra bu sınırdan önce yanıt vermiş ve FROSI'nin tanımlandığı çalışmaya yönlendirmiştir; o çalışma görüş mesafesini %5 kontrastla ($d_{\text{vis}} = \ln 20/\beta$) tanımlar [43]. Bu nedenle ölçek B birincil, ölçek A duyarlılık analizi olarak raporlanmıştır; sayılar etiket değişikliğinden etkilenmemiştir. Söz konusu çalışma 100–400 m arası düzeyleri anlatır; 50 m düzeyine aynı tanımın uygulandığı varsayılmıştır.
- **Fiziksel dikkat değerlendirmesi:** $W$ ile geç ve orta katmanda CA içeren iki VGG16 modelinin Grad-CAM [44] haritaları ve CA satır ağırlıkları, piksel yoğunluğunun sis yoğunluğuna duyarlılığı olan $S = |\partial I/\partial\beta| = d\,t\,|J-A|$ haritasıyla görüntü başına Spearman ρ ile karşılaştırılmıştır. Model rastgeleleştirme sağlamlık testi [45], satır silme ve ekleme ve gökyüzü maskeleme uygulanmıştır.
- **Karmaşıklık:** 47 adayın parametre sayısı ve aynı GPU'da çıkarım süresi (batch 1, 20 ısınma + 200 ölçüm, iki tur) ölçülmüş; ResNet sürelerinin batch 1'de oynak çıkması üzerine batch 32 verimi ek olarak ölçülmüştür.

## 4. Bulgular

### 4.1. İç içe seçim hatası ve sentetik kazanan

İç içe seçim hatası **60,47 m** (%95 GA 49,69–70,76 m; MOR ölçeğinde 46,31 m) bulunmuştur. Altı katın dördünde P5, birer katta B-R50v1+CA@L, B-VGG11+CA@L ve B-VGG16G+SE@L seçilmiştir; yani seçim katlar arasında kararlı değildir. Sentetik kazanan $W$ = **P5** (ResNet-50 V1, `layer3` çıkışında SE) olmuştur; ortalama iç doğrulama hatası 48,56 m, CV dışı test hatası 51,05 m'dir. İkinci sırada aynı yerleşimde CA içeren P7 (52,84 m) yer almıştır.

**Tablo 3.** Seçilmiş yapılandırmaların CV dışı sonuçları (6 kat × 3 tohum; %2 ölçeği).

| Aday | Açıklama | CV dışı MAE (m) | RMSE (m) | R² | Eğitilebilir parametre (M) |
|---|---|---:|---:|---:|---:|
| P5 ($W$) | ResNet-50 V1 + SE @ layer3 | 51,05 | 88,23 | 0,867 | 1,25 |
| P7 | ResNet-50 V1 + CA @ layer3 | 52,84 | 87,25 | 0,870 | 1,22 |
| B-R50v1+CA@L | ResNet-50 V1 + CA @ layer4 | 55,85 | 93,51 | 0,850 | 1,51 |
| B-R50v1 | ResNet-50 V1 | 55,90 | 96,81 | 0,840 | 1,11 |
| B-VGG11 | VGG11 | 58,80 | 95,79 | 0,843 | 12,91 |
| B-VGG16 | VGG16 (resmî taban) | 62,99 | 103,04 | 0,818 | 12,91 |
| B-R50v2 | ResNet-50 V2 (resmî taban) | 67,79 | 115,91 | 0,770 | 1,11 |
| B-R18+CBAM@L | En kötü aday | 80,81 | 132,34 | 0,700 | 0,36 |

Onaylayıcı ailede P5, B-VGG16'dan (fark −11,94 m, GA −18,89…−5,39, Holm p = 0,005, 5/6 kat) ve B-R50v2'den (−16,74 m, GA −24,29…−7,99, Holm p = 0,002, 6/6 kat) anlamlı düzeyde iyi bulunmuştur. İki resmî taban arasındaki fark (B-R50v2 − B-VGG16 = +4,80 m, GA −5,51…14,06) belirsizdir. Ancak Nadeau–Bengio düzeltilmiş t-testinde P5–B-VGG16 farkı anlamlı değildir (p = 0,117); bu ikincil gösterge kat sayısının azlığından dolayı daha muhafazakârdır.

En iyiler kümesi 14 adaydan oluşmuştur: P5, P6, P7, B-R50v1+SE@L, B-R50v1+CA@L, B-R101+CA@L, B-VGG11 ve onun üç dikkatli sürümü, B-VGG16G ve onun üç dikkatli sürümü. Bu adaylar $W$'ye göre "kısmi kanıt" ya da daha zayıf bir etiket almıştır. Dolayısıyla sentetik veride tek bir "en iyi" model değil, ResNet-50 V1, VGG11 ve VGG16-GAP ailelerinden oluşan bir küme vardır.

**Yakınsama.** 846 koşunun 51'i 200 dönemlik bütçede erken durmadan bitmiştir. Bu koşular en çok B-R50v1 (8/18), B-VGG16G ve P5'te (6/18) görülmüştür. Protokol gereği bütçe artırılmamıştır; bu adayların sonuçları bütçeye duyarlı olabilir.

### 4.2. Omurga, başlık, ağırlık tarifi ve derinlik

VGG ailesinde derinlik arttıkça hata artmıştır (Page testi, Holm p = 0,007): en iyi VGG, VGG11'dir (58,80 m), en kötüsü VGG19'dur (71,55 m). ResNet ailesinde ise derinlikle hata azalma eğilimi göstermiştir (Holm p < 0,001); ResNet-34'ten ResNet-50'ye geçiş hatayı 18,93 m düşürmüştür (GA −25,93…−12,31, 6/6 kat, anlamlı iyileşme). ResNet-101, ResNet-50'den belirgin bir kazanç sağlamamıştır (+6,34 m, belirsiz). VGG16'da düzleştirme yerine GAP başlığı kullanmak hatayı değiştirmemiştir (+1,48 m, belirsiz). ResNet-50'de V2 ağırlık tarifi, V1'e göre 11,89 m daha yüksek hata vermiş (GA 3,19–19,42, 5/6 katta V1 iyi), ancak Holm sonrası anlamlılık sınırında kalmıştır (p = 0,056, kısmi kanıt). Bu bulgu, ImageNet doğruluğu daha yüksek ağırlıkların daha iyi aktarılmadığı gözlemiyle tutarlıdır [32]. Önceden yönü belirtilmiş dört hipotezin (düzleştirme > GAP, V1 > V2, CA > SE, CA'nın GAP başlıkta daha yararlı olması) hiçbiri desteklenmemiştir.

### 4.3. Dikkat modülleri ve yerleşim

Geç katmana eklenen dikkat modülleri 30 karşılaştırmanın **hiçbirinde** anlamlı iyileşme sağlamamıştır. 25 karşılaştırmada fark ±5 m içinde kalmış ve pratik eşdeğerlik etiketi almıştır; dördü belirsiz, biri (ResNet-18 + CBAM, +3,86 m) kısmi kanıt olarak kötüleşme yönündedir. Düzleştirme başlıklı VGG omurgalarında öğrenilen $\gamma$ değerleri çok küçüktür (medyan −0,03…−0,04); yani modüller tabanı neredeyse hiç değiştirmemiştir. GAP başlıklı VGG16'da ve ResNet'lerde $\gamma$ daha büyüktür (−0,17…−0,26), ancak bu da hatayı anlamlı biçimde değiştirmemiştir.

Orta katmanda ise iki karşılaştırma anlamlı iyileşme vermiştir. ResNet-50 V1'de `layer3` çıkışındaki SE (P5) hatayı 4,85 m azaltmıştır (GA −7,61…−1,92, Holm p = 0,014, 6/6 kat). VGG16'da 4. bloktaki CBAM (P2) hatayı 0,89 m azaltmıştır (GA −1,65…−0,18, Holm p = 0,045); bu fark istatistiksel olarak anlamlı ancak pratik olarak çok küçüktür. Aynı yerleşimdeki CA (P7) ve CBAM (P6), ResNet-50'de sayısal olarak iyileşme göstermiş (−3,05 m ve −1,52 m) ancak belirsiz kalmıştır. VGG16'nın geç katmanında CA ile SE arasında pratik eşdeğerlik bulunmuştur.

### 4.4. Ortama genelleme (LOEO)

Bir ortamın tamamı eğitimden çıkarıldığında seçim hatası **75,87 m**'ye (%95 GA 69,80–83,42) yükselmiştir. Ortam kayması tüm yapılandırmalarda hatayı 15–34 m artırmış; en büyük artış P5 (+33,76 m) ve B-R50v1'de (+32,44 m), en küçüğü B-VGG11'de (+15,27 m) görülmüştür. LOEO'da en düşük makro ortalama hatayı B-VGG11 vermiş (74,07 m), P5 11 yapılandırma içinde dördüncü olmuştur. Tüm modeller için en zor ortam FRIDA2 otoyol sahneleridir. Birincil CV ile LOEO sıralamaları arasındaki Spearman ρ 0,69'dur.

### 4.5. FVEI kilitli test

FVEI doğrulama hatasına göre makale modeli **P7** (3 tohum ortalaması 25,67 m; dağıtım tohumu 123) seçilmiş ve bu seçim kilitli testten önce kayda geçirilmiştir. Kilitli testte tüm finalistlerin tohum ortalamalı MAE'si 24,79–25,65 m aralığında kalmıştır (Tablo 4). Hiçbir finalist proje modelinden Holm düzeltmesinden sonra anlamlı farklı bulunmamıştır. Dağıtım modeli P7 (tohum 123) 24,37 m vermiş; proje modeline göre fark −0,76 m (GA −2,21…0,70, Holm p = 0,57) olmuştur.

**Tablo 4.** FVEI kilitli test sonuçları (482 kesin etiketli görüntü; tohum ortalaması).

| Model | MAE (m) | RMSE (m) | R² | Fark (m) [%95 GA] | Holm p |
|---|---:|---:|---:|---|---:|
| Proje modeli (VGG16, sentetik → FVEI) | 25,13 | 38,44 | 0,894 | — | — |
| P7 (makale modeli) | 24,79 | 38,63 | 0,893 | −0,34 [−1,61, 0,94] | 1,000 |
| P7, tohum 123 (dağıtım) | 24,37 | 38,32 | 0,895 | −0,76 [−2,21, 0,70] | 0,570 |
| B-R50v1+CA@L | 24,88 | 38,74 | 0,893 | −0,25 [−1,58, 1,08] | 1,000 |
| B-VGG16 | 25,11 | 38,33 | 0,895 | −0,03 [−1,14, 1,10] | 1,000 |
| P5 | 25,31 | 38,75 | 0,893 | +0,17 [−1,13, 1,48] | 1,000 |
| B-R50v2 | 25,65 | 39,83 | 0,887 | +0,51 [−0,80, 1,86] | 1,000 |

Tüm modellerde hata görüş düzeyiyle artmıştır (düzey 0'da yaklaşık 9–11 m, düzey 3'te 55–61 m). "500 m veya üstü" grubunda tahminlerin 500 m'yi aşma oranı proje modelinde %93,3, ImageNet'ten başlatılan finalistlerde ise tohum ortalaması olarak %3,2–26,4'tür ve tohumlar arasında çok değişkendir. Bu fark, sonuçlar görüldükten sonra yapılan betimleyici bir incelemede başlangıç noktasıyla tutarlı bulunmuştur: FVEI eğitim kümesinin en yüksek hedefi 499 m'dir ve yalnızca sentetik başlangıçlı model bu sınırın üzerini düzenli olarak tahmin etmiştir.

**Zaman sızıntısı.** Kilitli test görüntülerinin %98,1'inin aynı gün çekilmiş bir eğitim eşi vardır; en yakın eğitim karesine medyan uzaklık 6 dakikadır (çeyrekler 3–12 dk). Buna karşın gün gruplu çapraz doğrulama, grupsuz şemaya göre hatayı yalnızca P7'de 0,57 m (GA 0,08–1,07; %2,3) ve B-VGG16'da 0,49 m (GA 0,01–0,98; %2,0) artırmıştır. Gruplu şemada da P7 (25,21 m) B-VGG16'dan (25,37 m) biraz düşük hata vermiştir. Damga bölgesinin maskelenmesi hatayı en fazla 0,63 m değiştirmiştir; damga kayda değer bir kısayol olarak görünmemektedir.

### 4.6. Dış testler

**Heterojen sis (FRIDA, sabit MOR).** Homojen siste 22 yapılandırmanın medyan tahmini 107–124 m (gerçek 104,4 m), MAE'si 19–32 m'dir. Aynı sahnelerde heterojen sis, 22 yapılandırmanın tamamında tahmini yükseltmiştir: homojenden heterojene ortalama kayma +21 ile +102 m arasındadır ve hiçbir GA 0'ı içermemektedir. En az etkilenen aile VGG16-GAP (+21…+33 m), en çok etkilenenler ResNet-18 ve ResNet-34'tür (+87…+102 m). P5'te kayma +53,6 m, P7'de +49,0 m'dir. Bulut da tahminleri +12 ile +59 m yükseltmiştir. Dikkat eklemek kaymayı sistematik olarak azaltmamıştır.

**CIDET.** 47 yapılandırmanın Spearman ρ değerleri −0,02 ile 0,58 arasındadır. En iyiler VGG16 tabanlı modellerdir (ρ ≈ 0,57); sentetik kazanan P5 0,24, P7 0,30 ve ResNet-50 V2 ailesi yaklaşık 0 vermiştir. Medyan tahminler 264–974 m arasında sıkışmış, gerçek medyan ise 3 146 m'dir; modeller eğitimde 800 m'nin üzerini görmediği için bu beklenen bir sonuçtur. Etiketi ≤ 1 000 m olan 205 görüntüde ρ 0,73'e kadar çıkmıştır.

**FROSI.** Tablo 5, sis düzeylerinin sıralanmasını ve hatayı göstermektedir. Sıralama genel olarak iyidir: proje modeli ve FVEI'de ince ayarlanmış B-VGG16 her konumdaki 7 düzeyi neredeyse her zaman doğru sıralamıştır. Sentetik CV'deki P7 ise en zayıf sıralamayı vermiştir (ρ 0,44). Tüm modeller görüşü olduğundan kısa tahmin etmiş ve yüksek düzeylerde doyuma ulaşmıştır: 400 m düzeyinde medyan tahminler 108–221 m'dir. Bu nedenle MAE, birincil ölçek B'de (düzey MOR) 130–203 m'dir; düzeyler %2 ölçeğinde sayılırsa (ölçek A) 71–140 m'ye iner. İki ölçekte de modellerin sırası aynıdır: en düşük hatayı proje modeli, en yüksek hatayı sentetik CV'deki B-VGG16 vermiştir.

**Tablo 5.** FROSI sonuçları (3 528 görüntü; GA'lar 168 konum üzerinden küme bootstrap).

| Model | ρ [%95 GA] | Dizi içi ρ | MAE, ölçek B (m; birincil) | MAE, ölçek A (m; duyarlılık) |
|---|---|---:|---:|---:|
| Proje modeli (VGG16) | 0,856 [0,843, 0,870] | 0,999 | 130,2 | 70,9 |
| B-VGG16, sentetik CV | 0,830 [0,813, 0,849] | 0,980 | 203,1 | 139,7 |
| B-VGG16, FVEI (tohum 123) | 0,800 [0,781, 0,822] | 0,994 | 144,4 | 85,1 |
| P7, FVEI (makale modeli) | 0,705 [0,679, 0,733] | 0,955 | 150,8 | 93,0 |
| P7, sentetik CV | 0,440 [0,396, 0,486] | 0,685 | 176,2 | 117,2 |

### 4.7. Dikkat haritalarının fiziksel anlamı

Grad-CAM haritaları fiziksel duyarlılık haritası $S$ ile P5'te orta düzeyde (görüntü başına ρ 0,58, GA 0,53–0,63), CA içeren VGG16 modellerinde daha zayıf (0,33) örtüşmüştür. Başlık ve dikkat modülü rastgeleleştirildiğinde bu örtüşme 0,14 ve altına düşmüştür; yani Grad-CAM'in uyumu öğrenilmiş ağırlıklardan kaynaklanmaktadır. Buna karşılık CA satır ağırlıklarının $S$'nin satır profiliyle uyumu (0,25 ve 0,18), son evrişim aşaması da rastgeleleştirilmiş modelde daha yüksektir (0,57). Bu nedenle CA ağırlıkları fiziksel bir ilişkinin öğrenildiğine kanıt sayılamaz; görüntü yapısını yansıtıyor olabilir. Üç modelde de öğrenilen $\gamma$ negatiftir (P5 −0,27; VGG16 modelleri yaklaşık −0,05). Kapı biçimi gereği bu, yüksek dikkat ağırlığı alan satır ve sütunların görece bastırılması anlamına gelir. Tutarlı biçimde, CA ağırlığı en yüksek satırları silmek rastgele satırları silmekten 34–36 m daha az zarar vermiştir. Derinlik haritasının üst sınırındaki pikseller (gökyüzü ve çok uzak arazi) maskelendiğinde hata 26–36 m artmıştır.

### 4.8. Karmaşıklık

Dikkat modüllerinin maliyeti küçüktür: parametre artışı VGG'lerde en fazla %0,2, ResNet'lerde en fazla %2,1'dir. En iyiler kümesinde batch 1'de en hızlı aile VGG11'dir; önceden tanımlanmış kurala göre pratik öneri **B-VGG11**'dir (58,80 m; 7,15 ms). P5 ise 51,05 m ve 19,45 ms'dir. Batch 1'de ResNet tabanlı adayların süreleri turlar arasında oynak çıkmıştır (rastgele sırayla tekrarlanan ölçümde 23 ResNet adayından yalnızca 3'ü kararlı). Batch 32 veriminde fark küçülmektedir: B-VGG11 239, P5 211, P7 199 ve B-VGG16 120 görüntü/s.

## 5. Tartışma

**Sentetik üstünlük gerçek veriye taşınmadı.** Gruplu çapraz doğrulamada orta katmanında dikkat bulunan ResNet-50 modelleri VGG16 tabanından yaklaşık 12 m daha iyi olmuştur. Aynı mimariler FVEI'de ince ayarlandığında bu fark kaybolmuş; kilitli testte tüm finalistler 1,3 m'lik bir aralıkta toplanmıştır. Daha da önemlisi, sentetik veride en iyi olan ResNet-50 modelleri CIDET'te ve FROSI'de VGG tabanlı modellerin gerisinde kalmıştır. Sentetik veri yalnızca homojen sis ve beyaz atmosferik ışık içerdiğinden, bu veride öğrenilen mimari üstünlük, sentetik üretim sürecinin kendine özgü ipuçlarına uyumdan kaynaklanıyor olabilir. Bu yorum, sentetik veriyle eğitilen modellerin gerçek kameralara zayıf aktarıldığı bulgusuyla uyumludur [26].

**Seçim belirsizliği raporlanmalıdır.** İç içe seçim hatası (60,47 m), kazananın CV dışı hatasından (51,05 m) yaklaşık 9 m yüksektir ve katlar arasında dört farklı aday seçilmiştir. Tek bir bölmede yapılan bir karşılaştırma, bu belirsizliği görmeden kesin bir "en iyi model" ilan edebilir. Nitekim bu projenin önceki tek bölmeli değerlendirmesinde VGG16 (66,72 m) ResNet-50'den (124,62 m) çok daha iyi görünmüştü. Gruplu çapraz doğrulamada aynı iki resmî taban arasındaki fark belirsizdir (+4,80 m). Önceki büyük farkın bir kısmı, ResNet-50 için kullanılan V2 ağırlık tarifinden, bir kısmı da tek bölmenin varyansından kaynaklanıyor olabilir. Bu sonuçlar, mimari karşılaştırmalarında birden çok bölme, birden çok tohum ve seçim yönteminin kendisinin değerlendirilmesi gerektiğini göstermektedir [21], [20].

**Dikkat modülleri sınırlı katkı sağladı.** Literatürde dikkat modülleri genellikle tek bir mimaride ablasyonla değerlendirilmektedir [12], [13], [14]. Bu çalışmada aynı protokolde 10 omurgada geç dikkat çoğunlukla pratik olarak etkisiz bulunmuştur. Anlamlı katkı yalnızca ResNet-50'nin orta katmanındaki SE'de belirgindir ve bu katkı da gerçek veride kilitli test farkına dönüşmemiştir. Ayrıca CA ağırlıklarının fiziksel duyarlılıkla uyumu rastgele modelde de görülmüştür. Bu sonuçlar, dikkat haritalarının fiziksel yorumlanmasında sağlamlık testlerinin gerekli olduğunu göstermektedir [45].

**Zaman sızıntısı yaygın ama etkisi küçük.** FVEI'nin rastgele bölünmesi test görüntülerinin neredeyse tamamına dakikalar önceki ya da sonraki bir eğitim eşi bırakmıştır. Gün gruplu çapraz doğrulama bu sızıntının hatayı yaklaşık %2 düşük gösterdiğini ortaya koymuştur. Bu fark küçüktür ve modellerin sıralamasını değiştirmemiştir. Ancak tüm görüntülerin tek bir sahneden gelmesi nedeniyle yeni bir kameraya genelleme bu veriyle ölçülememiştir; LOEO sonuçları sentetik veride ortam kaymasının hatayı 15–34 m artırdığını göstermektedir. Gerçek dünyada da benzer bir kayma beklenmelidir.

**Ölçek ve sis türü.** Modeller sıralamayı ölçeğe göre daha iyi öğrenmiştir. FROSI'de ve CIDET'te tahmin ölçeği sıkışmış, heterojen siste görüş olduğundan uzun tahmin edilmiştir. Heterojen siste görüşün aşırı tahmini, güvenlik açısından en riskli hata türüdür: sürücüye ya da sisteme yolun olduğundan açık olduğu bildirilir. Sentetik eğitim verisine heterojen sis ve renkli atmosferik ışık eklemek, bu hatayı azaltmak için doğal bir sonraki adımdır.

**Sınırlılıklar.** (i) Omurgalar sentetik aşamada dondurulmuştur; tam ince ayarda sıralama farklı olabilir. (ii) Sentetik veri yalnızca 84 sahne ve homojen sis içerir; bazı ResNet adayları 200 dönemlik bütçede yakınsamamıştır. (iii) FVEI paylaşımı tek bir sahneden gelir ve kamera bilgisi içermez. (iv) FVEI etiket ölçeğinin kontrast eşiği doğrulanamamıştır; FROSI eşiği veri sahibinin yönlendirdiği yayından alınmıştır ve 50 m düzeyi için varsayımdır. FROSI görüntüleri FRIDA'ya göre çok daha geniş olduğundan 224 × 224'e daha güçlü sıkıştırılmıştır. (v) Çalışma tek görüntü kullanmaktadır; meteorolojik ve zamansal bilgi kullanan yaklaşımlar [34], [36] kapsam dışıdır. (vi) Bazı ek incelemeler (500 m grubundaki başlangıç noktası karşılaştırması gibi) sonuçlar görüldükten sonra yapılmış ve betimleyici olarak etiketlenmiştir.

## 6. Sonuç

Sisli görüntülerden görüş mesafesi regresyonu için 47 yapılandırma, ön kayıtlı bir protokolle ve gruplu, iç içe çapraz doğrulamayla karşılaştırılmıştır. Sentetik veride orta katmanında dikkat bulunan ResNet-50 modelleri en düşük hatayı vermiş, ancak seçim yönteminin yansız hatası (60,47 m) kazananın kendi hatasından belirgin biçimde yüksek çıkmıştır. Geç dikkat modülleri pratik olarak etkisiz bulunmuştur. Gerçek FVEI verisinde mimariler arasında anlamlı fark kalmamış; makale modeli P7 kilitli testte 24,37 m (tohum ortalaması 24,79 m) hata vermiş ve mevcut proje modelinden (25,13 m) anlamlı farklı bulunmamıştır. Dış testler, modellerin görüşü sıralayabildiğini ama ölçeği, özellikle heterojen siste ve eğitim aralığı dışında, yanlış kestirdiğini göstermiştir. Pratik açıdan, en iyiler kümesindeki en hızlı model olan VGG11 tabanlı yapılandırma (58,80 m, 7,15 ms) gömülü uygulamalar için makul bir seçenektir.

Gelecek çalışmalar için üç yön önerilmektedir: (i) heterojen sis ve gerçekçi atmosferik ışık içeren sentetik veri, (ii) birden çok kamera ve sahne içeren, kamera düzeyinde ayrılmış gerçek veri setleri ve (iii) görüntüyü meteorolojik ve zamansal bilgiyle birleştiren modellerin aynı protokolle değerlendirilmesi.

## Teşekkür

Bu çalışma TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı kapsamında desteklenmiştir [proje numarası]. FVEI veri setini paylaşan Zhao Youting ve çalışma arkadaşlarına, FRIDA, FRIDA2 ve FROSI veri setlerini erişime açan Université Gustave Eiffel araştırmacılarına ve CIDET veri setinin yazarlarına teşekkür ederiz.

## Çıkar Çatışması

Yazarlar çıkar çatışması olmadığını beyan eder.

## Veri ve Kod Erişilebilirliği

Kaynak kod, ön kayıt protokolü, sapma kaydı ve tüm toplu sonuçlar açık bir depoda yayımlanmıştır [39]. FRIDA, FRIDA2, FROSI ve CIDET veri setleri sahiplerinden ya da ilgili depolardan edinilebilir. FVEI veri sahibinin isteği üzerine, FVEI'ye ait görüntü bazlı bilgiler (dosya adları, etiketler, bölme atamaları ve tahminler) paylaşılmamaktadır; toplu metrikler depodaki raporlarda yer almaktadır.

## Yapay Zekâ Kullanım Beyanı

[Hedef derginin politikasına göre doldurulacak: kod geliştirme, analiz ve metin düzenlemede yapay zekâ destekli araçların kullanıldığı, tüm sonuçların yazarlarca denetlendiği belirtilecek.]

## Kaynaklar

[1] World Meteorological Organization, Guide to Instruments and Methods of Observation (WMO-No. 8), Volume I: Measurement of Meteorological Variables. Geneva: WMO, 2023.

[2] N. Hautière, J.-P. Tarel, J. Lavenant, and D. Aubert, “Automatic fog detection and estimation of visibility distance through use of an onboard camera,” Machine Vision and Applications, vol. 17, no. 1, pp. 8–20, 2006, doi: 10.1007/s00138-005-0011-1.

[3] Y. Qu et al., “Deep Learning-Based Atmospheric Visibility Detection,” Atmosphere, vol. 15, no. 11, Art. no. 1394, 2024, doi: 10.3390/atmos15111394.

[4] K. Ait Ouadil, S. Idbraim, T. Bouhsine, N. C. Bouaynaya, H. Alfergani, and C. C. Johnson, “Atmospheric visibility estimation: a review of deep learning approach,” Multimedia Tools and Applications, vol. 83, no. 12, pp. 36261–36286, 2023, doi: 10.1007/s11042-023-16855-z.

[5] H. Koschmieder, “Theorie der horizontalen Sichtweite,” Beiträge zur Physik der freien Atmosphäre, vol. 12, pp. 33–53, 171–181, 1924.

[6] Q. Li, S. Tang, X. Peng, and Q. Ma, “A Method of Visibility Detection Based on the Transfer Learning,” Journal of Atmospheric and Oceanic Technology, vol. 36, no. 10, pp. 1945–1956, 2019, doi: 10.1175/jtech-d-19-0025.1.

[7] J. Li, W. L. Lo, H. Fu, and H. S. H. Chung, “A Transfer Learning Method for Meteorological Visibility Estimation Based on Feature Fusion Method,” Applied Sciences, vol. 11, no. 3, Art. no. 997, 2021, doi: 10.3390/app11030997.

[8] A. Palvanov and Y. I. Cho, “VisNet: Deep Convolutional Neural Networks for Forecasting Atmospheric Visibility,” Sensors, vol. 19, no. 6, Art. no. 1343, 2019, doi: 10.3390/s19061343.

[9] L. Xun, H. Zhang, Q. Yan, Q. Wu, and J. Zhang, “VISOR-NET: Visibility Estimation Based on Deep Ordinal Relative Learning under Discrete-Level Labels,” Sensors, vol. 22, no. 16, Art. no. 6227, 2022, doi: 10.3390/s22166227.

[10] Q. Yan, T. Sun, J. Zhang, and L. Xun, “Visibility Estimation Based on Weakly Supervised Learning under Discrete Label Distribution,” Sensors, vol. 23, no. 23, Art. no. 9390, 2023, doi: 10.3390/s23239390.

[11] M. Song, X. Han, X. F. Liu, and Q. Li, “Visibility estimation via deep label distribution learning in cloud environment,” Journal of Cloud Computing, vol. 10, no. 1, Art. no. 46, 2021, doi: 10.1186/s13677-021-00261-7.

[12] W. L. Lo et al., “A Range-Aware Attention Framework for Meteorological Visibility Estimation,” Sensors, vol. 26, no. 6, Art. no. 1893, 2026, doi: 10.3390/s26061893.

[13] W. L. Lo et al., “VISR-CNN: A Dual-Stream Framework for Meteorological Visibility Estimation via Multi-Scale Transmission Attention and Spectral Gating,” Algorithms, vol. 19, no. 6, Art. no. 434, 2026, doi: 10.3390/a19060434.

[14] J. Liu, X. Chang, Y. Li, Y. Ji, J. Fu, and J. Zhong, “STCN-Net: A Novel Multi-Feature Stream Fusion Visibility Estimation Approach,” IEEE Access, vol. 10, pp. 120329–120342, 2022, doi: 10.1109/access.2022.3218456.

[15] C. Wang et al., “Study on the Classification Perception and Visibility Enhancement of Ship Navigation Environments in Foggy Conditions,” Journal of Marine Science and Engineering, vol. 11, no. 7, Art. no. 1298, 2023, doi: 10.3390/jmse11071298.

[16] J.-P. Tarel, N. Hautiere, A. Cord, D. Gruyer, and H. Halmaoui, “Improved visibility of road scene images under heterogeneous fog,” in Proc. 2010 IEEE Intelligent Vehicles Symposium, pp. 478–485, 2010, doi: 10.1109/ivs.2010.5548128.

[17] J.-P. Tarel, N. Hautiere, L. Caraffa, A. Cord, H. Halmaoui, and D. Gruyer, “Vision Enhancement in Homogeneous and Heterogeneous Fog,” IEEE Intelligent Transportation Systems Magazine, vol. 4, no. 2, pp. 6–20, 2012, doi: 10.1109/mits.2012.2189969.

[18] C. Sakaridis, D. Dai, and L. V. Gool, “Semantic Foggy Scene Understanding with Synthetic Data,” International Journal of Computer Vision, vol. 126, no. 9, pp. 973–992, 2018, doi: 10.1007/s11263-018-1072-8.

[19] R. Belaroussi and D. Gruyer, “Impact of reduced visibility from fog on traffic sign detection,” in Proc. 2014 IEEE Intelligent Vehicles Symposium Proceedings, pp. 1302–1306, 2014, doi: 10.1109/ivs.2014.6856535.

[20] G. C. Cawley and N. L. C. Talbot, “On over-fitting in model selection and subsequent selection bias in performance evaluation,” Journal of Machine Learning Research, vol. 11, pp. 2079–2107, 2010.

[21] S. Varma and R. Simon, “Bias in error estimation when using cross-validation for model selection,” BMC Bioinformatics, vol. 7, no. 1, Art. no. 91, 2006, doi: 10.1186/1471-2105-7-91.

[22] J. Hu, L. Shen, and G. Sun, “Squeeze-and-Excitation Networks,” in Proc. 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 7132–7141, 2018, doi: 10.1109/cvpr.2018.00745.

[23] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, “CBAM: Convolutional Block Attention Module,” in Lecture Notes in Computer Science, pp. 3–19, 2018, doi: 10.1007/978-3-030-01234-2_1.

[24] Q. Hou, D. Zhou, and J. Feng, “Coordinate Attention for Efficient Mobile Network Design,” in Proc. 2021 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 13708–13717, 2021, doi: 10.1109/cvpr46437.2021.01350.

[25] S. G. Narasimhan and S. K. Nayar, “Vision and the atmosphere,” International Journal of Computer Vision, vol. 48, no. 3, pp. 233–254, 2002, doi: 10.1023/A:1016328200723.

[26] C. Mourning, Z. Wang, and J. Murray, “AIR-VIEW: The Aviation Image Repository for Visibility Estimation of Weather, A Dataset and Benchmark,” arXiv preprint arXiv:2506.20939, 2025.

[27] J. Schaupp, C. Mourning, and J. Murray, “Synthetic Imagery in the Use of Training Visibility Estimators,” in Proc. AIAA SCITECH 2025 Forum, 2025, doi: 10.2514/6.2025-2325.

[28] S. Li, H. Fu, and W.-L. Lo, “Meteorological Visibility Evaluation on Webcam Weather Image Using Deep Learning Features,” International Journal of Computer Theory and Engineering, vol. 9, no. 6, pp. 455–461, 2017, doi: 10.7763/ijcte.2017.v9.1186.

[29] F. Outay, B. Taha, H. Chaabani, F. Kamoun, N. Werghi, and A. U.-H. Yasar, “Estimating ambient visibility in the presence of fog: a deep convolutional neural network approach,” Personal and Ubiquitous Computing, vol. 25, no. 1, pp. 51–62, 2019, doi: 10.1007/s00779-019-01334-w.

[30] Z. Xu et al., “HFGR: Hierarchical Fine‐Grained Regression for Visibility Estimation,” IET Image Processing, vol. 19, no. 1, Art. no. e70191, 2025, doi: 10.1049/ipr2.70191.

[31] J. You, S. Jia, X. Pei, and D. Yao, “DMRVisNet: Deep Multihead Regression Network for Pixel-Wise Visibility Estimation Under Foggy Weather,” IEEE Transactions on Intelligent Transportation Systems, vol. 23, no. 11, pp. 22354–22366, 2022, doi: 10.1109/tits.2022.3180229.

[32] S. Kornblith, J. Shlens, and Q. V. Le, “Do Better ImageNet Models Transfer Better?,” in Proc. 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 2656–2666, 2019, doi: 10.1109/cvpr.2019.00277.

[33] W. Yang, Y. Zhao, Q. Li, F. Zhu, and Y. Su, “Multi visual feature fusion based fog visibility estimation for expressway surveillance using deep learning network,” Expert Systems with Applications, vol. 234, Art. no. 121151, 2023, doi: 10.1016/j.eswa.2023.121151.

[34] J. Kopecká, D. Kopecký, D. Štursa, Z. Rácová, T. Krejčí, and P. Doležel, “Estimation of atmospheric visibility by deep learning model using multimodal dataset,” Knowledge-Based Systems, vol. 331, Art. no. 114732, 2026, doi: 10.1016/j.knosys.2025.114732.

[35] J. Kopecká, P. Doležel, D. Kopecký, D. Štursa, Z. Rácová, and T. Krejčí, “Estimation of Atmospheric Visibility by Deep Learning Model Using Multimodal Dataset,” Zenodo, 2025, dataset, doi: 10.5281/zenodo.15494899.

[36] X. Zhang, X. Yang, X. Guo, Y. He, Y. Chen, and H. Zha, “Multimodal Ordinal Learning for Atmospheric Visibility Recognition Using Visual and Meteorological Data,” Sensors, vol. 26, no. 23, Art. no. 7748, 2026, doi: 10.3390/s26237748.

[37] Q. Zhang, W. Hu, P. Ren, H. Tian, C. Ruan, and Y. Song, “Intelligent Visibility Estimation Under Sea Fog Conditions Based on Deep Learning,” Journal of Marine Science and Engineering, vol. 14, no. 20, Art. no. 1888, 2026, doi: 10.3390/jmse14201888.

[38] P. R. Hansen, A. Lunde, and J. M. Nason, “The model confidence set,” Econometrica, vol. 79, no. 2, pp. 453–497, 2011, doi: 10.3982/ECTA5771.

[39] İ. Öztürk, “fog-visibility-estimation: Kaynak kod, ön kayıt protokolü ve toplu sonuçlar,” GitHub deposu, 2026. [Çevrimiçi]. Erişim: https://github.com/ilydozttrk/fog-visibility-estimation

[40] S. Holm, “A simple sequentially rejective multiple test procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, pp. 65–70, 1979.

[41] E. B. Page, “Ordered hypotheses for multiple treatments: A significance test for linear ranks,” Journal of the American Statistical Association, vol. 58, no. 301, pp. 216–230, 1963, doi: 10.1080/01621459.1963.10500843.

[42] C. Nadeau and Y. Bengio, “Inference for the generalization error,” Machine Learning, vol. 52, no. 3, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.

[43] R. Belaroussi and D. Gruyer, “Road sign-aided estimation of visibility conditions,” in Proc. 14th IAPR International Conference on Machine Vision Applications (MVA), Tokyo, Japan, 2015, pp. 202–205, doi: 10.1109/MVA.2015.7153167.

[44] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. 2017 IEEE International Conference on Computer Vision (ICCV), pp. 618–626, 2017, doi: 10.1109/ICCV.2017.74.

[45] J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” in Proc. Advances in Neural Information Processing Systems 31 (NeurIPS), pp. 9505–9515, 2018.

