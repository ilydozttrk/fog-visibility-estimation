# Genişletilmiş Çalışma Protokolü (Ön Kayıt) — Açık Model Karşılaştırması: Derinlik, Attention ve Grup Tabanlı Çapraz Doğrulama

**Durum:** TASLAK (sürüm 2). Bu protokol, aşağıdaki deneylerin hiçbiri çalıştırılmadan önce commit edildiği anda bağlayıcı olur. Commit'ten sonra kural, eşik, aday listesi veya karşılaştırma aileleri sonuçlara bakılarak değiştirilmez. Zorunlu değişiklikler Bölüm 13'teki sapma kaydına tarih ve gerekçeyle yazılır.

**Tarih:** 27.10.2026 (sürüm 1: 24.10.2026, commit edilmedi)
**Dayanak:** Danışman geri bildirimleri (attention yerleşimi, mimari türevleri ve derinlik, çapraz doğrulama) ile önerinin "Yaygın Etki" bölümündeki akademik bildiri/makale çıktısı. Teknik gerekçe: [`docs/research_notes/danisman_geri_bildirimi_teknik_analiz.md`](research_notes/danisman_geri_bildirimi_teknik_analiz.md).
**Grup ve kat dosyası:** [`data/generated/scene_groups.csv`](../data/generated/scene_groups.csv), üreten betik `python -m src.data.scene_groups`.

### Sürüm 2'deki değişiklik

Sürüm 1, eski "VGG16 anlamlı düzeyde daha iyi" sonucunu açıklamaya ve sınamaya odaklanıyordu. Sürüm 2'nin amacı ise **açık bir yarışmadır**: Tüm aday omurgalar, başlıklar, attention mekanizmaları ve yerleşimler aynı protokolle eğitilir ve en iyi yapılandırma **önceden tanımlanmış, test kümesine bakmayan bir seçim kuralıyla** belirlenir. Sonucun VGG16 lehine çıkması beklenmez veya korunmaya çalışılmaz.

---

## 0. Kapsam ve sınırlar

- [`MODEL_SELECTION_PROTOCOL.md`](MODEL_SELECTION_PROTOCOL.md) kararı ("VGG16 anlamlı düzeyde daha iyi", sabit 14 sahnelik bölme) **tarihsel bir sonuç olarak** olduğu gibi raporlanır. Bu protokolün sonuçları onu değiştirmez; ama yeni yarışmanın kazananı farklı olabilir ve bu da olduğu gibi raporlanır.
- **TÜBİTAK proje sonucu** olarak kaydedilmiş model `results/checkpoints/vgg16_fvei_block5_best.pth` silinmez ve üzerine yazılmaz.
- **Makale modeli** Bölüm 8'deki FVEI finalist aşamasında, yalnızca FVEI doğrulama MAE'si ile seçilir. Seçimden önce hiçbir yeni aday FVEI kilitli testinde değerlendirilmez. Seçim kaydı commit edildikten sonra tüm finalistler kilitli testte **bir kez** değerlendirilir.
- Flask prototipindeki model, kullanıcının ayrı ve açık kararı olmadan değiştirilmez.
- Yeni çıktılar yalnızca `results/cv/` ve `results/fvei/finalists/` altına yazılır. `data/generated/labels.csv` ve FVEI manifesti değiştirilmez.
- **AGENTS.md uyumu:** Kural 1 (nihai model değişmez) bu protokolle "TÜBİTAK proje modeli değişmez; makale modeli Bölüm 8'e göre seçilir" biçiminde güncellenmelidir. Kural 8 (sentetik dondurma stratejisi) aynen korunur.

### 0.1 Protokol yazılmadan önce bilinenler (şeffaflık)

| Bilinen sonuç | Kaynak |
|---|---|
| Tek split: VGG16 66,72 m; ResNet50 124,62 m; VGG16 + CBAM 67,62 m; VGG16 + SE 72,44 m | `docs/reports/statistical_analysis.md` |
| Çoklu seed (14 sahne): VGG16 53,87 ± 0,81 m; ResNet50 (V2) 81,41 ± 1,94 m | Aynı |
| FVEI kilitli test: VGG16 sentetik→FVEI 25,13 m; ResNet50 sentetik→FVEI 27,48 m; VGG16 ImageNet→FVEI 24,33 m; FVEI doğrulama MAE'si (nihai model) 26,44 m | Aynı + `results/fvei/` |
| Eski test sahnelerinin 4'ünün neredeyse-kopya eşi olduğu ve bu sahnelerdeki betimleyici MAE | Teknik analiz, Bölüm 2.3 |
| Başlık parametreleri (VGG16 12,9 M; ResNet50 1,1 M) ve ağırlık sürümleri (V1/V2) | Kod ve torchvision metadata |
| FVEI görüntülerinde ekrana gömülü tarih-saat damgası (OSD) ve önceki üç kümeli sahne kümelemesi | `results/fvei/scene_clustering/` |

**Bilinmeyenler:** VGG11/13/19, VGG16-GAP, ResNet18/34/101, ResNet50-V1 ve Coordinate Attention için **hiçbir sonuç görülmemiştir**. Hiçbir yapılandırma grup tabanlı CV altında koşulmamıştır. Aday listesi ve yerleşimler hiçbir yeni sonuç görülmeden belirlenmiştir.

---

## 1. Araştırma soruları

| Kod | Soru | Tür |
|---|---|---|
| **RQ-Ana** | Aday omurga × başlık × attention × yerleşim yapılandırmalarından hangisi, grup tabanlı CV'de en düşük görüş mesafesi MAE'sini verir ve bu seçim yönteminin yansız hatası nedir? | Birincil |
| RQ0 | VGG–ResNet farkı başlık türü ve ön eğitim tarifinden ne ölçüde etkilenir? | İkincil |
| RQ1 | Aynı aile ve ağırlık tarifi içinde derinlik MAE'yi nasıl etkiler? | İkincil |
| RQ2 | Attention türü ve yerleşimi MAE'yi nasıl etkiler? | İkincil |
| RQ3 | Attention katkısı omurgalar ve başlık türleri arasında tutarlı mı? | İkincil |
| RQ4 | Sentetik yarışmanın finalistleri gerçek dünya (FVEI) verisinde nasıl sıralanır; sonuçlar yeni ortamlara ve sabit-MOR heterojen sise genellenir mi? | İkincil + betimleyici |

**Yönlü hipotezler** (yarışmanın sonucunu belirlemez, ayrıca raporlanır):

| Kod | Hipotez | Kaynak |
|---|---|---|
| H0a | VGG16 düzleştirme başlığı, VGG16-GAP'ten düşük MAE verir | Konum bilgisi |
| H0b | ResNet50-V1, ResNet50-V2'den düşük MAE verir | Kornblith ve ark. (2019) |
| H2a | Aynı yerleşimde CA, SE'den düşük MAE verir | Satır profili argümanı |
| H3 | CA katkısı GAP başlıkta düzleştirme başlığından büyüktür | Konum bilgisi |

---

## 2. Veri ve etiket tanımı

- **Sentetik veri:** 84 sahne × 8 düzey = 672 görüntü (`data/generated/labels.csv`).
- **Etiket:** Koschmieder %2 eşiği. Tüm MAE, RMSE ve farklar ayrıca **MOR (%5) ölçeğinde** raporlanır: $V_{\text{MOR}} = 0{,}7658\, V_{2\%}$. Kararlar %2 ölçeğinde verilir; ölçek doğrusal olduğundan kararlar aynıdır.
- **Ön işleme:** Mevcut `get_transforms` (224×224, ImageNet normalizasyonu). Augmentation yoktur.
- **FVEI:** Mevcut kilitli manifest (eğitim 2 245 / doğrulama 480 / test 482; 500 m grubu ayrı). Değiştirilmez.

---

## 3. Gruplar ve katlar

### 3.1 Grup kuralı

İki sahne, açık görüntülerinin (64×48 gri tonlama, bilinear) Pearson korelasyonu **ve** log-derinlik haritalarının korelasyonu birlikte 0,95'i aşarsa bağlanır. Gruplar tek bağlantılı bileşenlerdir. Etiket veya model çıktısı kullanılmaz.

**Sonuç:** 84 sahne → **70 grup**, 6 çok üyeli grup:

| Grup | Sahneler | Ortam |
|---|---|---|
| G01 | frida2 1, 2, 3, 4, 7, 8, 10, 12, 13 | Otoyol |
| G08 | frida2 16, 17, 19 | Kırsal |
| G20 | frida2 30, 47 | Kentsel |
| G39 | frida2 50, 51 | Kentsel |
| G42 | frida2 54, 55 | Kentsel |
| G48 | frida2 61, 62 | Kentsel |

G01, birbirine çok benzeyen farklı otoyol görüşlerini zincirleme birleştirir; bu durum sızıntı açısından ihtiyatlıdır ve kabul edilmiştir.

### 3.2 Ortamlar

| Ortam | Sahneler | Sayı |
|---|---|---:|
| `frida_urban` | FRIDA 1–18 | 18 |
| `frida2_highway` | FRIDA2 1–14 | 14 |
| `frida2_rural` | FRIDA2 15–24 | 10 |
| `frida2_urban` | FRIDA2 25–66 | 42 |

### 3.3 Birincil CV: 6 katlı Group K-Fold

- Kat ataması `scene_groups.csv` içindeki `cv_fold` sütunudur (seed 42; her katta 14 sahne / 112 görüntü).
- **Dış kat $k$ için:** test = `cv_fold == k`; iç doğrulama = `cv_fold == (k + 1) mod 6`; eğitim = kalan 4 kat (56 sahne / 448 görüntü).
- İç doğrulama hem erken durdurma hem de **iç içe seçim** (Bölüm 6.1) için kullanılır. Dış test katı hiçbir seçimde kullanılmaz.

### 3.4 Duyarlılık CV'si: Ortam-dışarıda-bırakma (LOEO, 4 kat)

- Test: bir ortamın tüm sahneleri. İç doğrulama: eğitim gruplarının %15'i (yukarı yuvarlanır), seed 42.
- Kapsam: 10 omurga yapılandırması (Bölüm 5, Tur 1) ve sentetik kazanan $W$. Betimleyicidir; karar üretmez.

---

## 4. Sabit eğitim protokolü (sentetik)

AGENTS kuralı 8 ile uyumludur; tüm adaylar için aynıdır.

| Ayar | Değer |
|---|---|
| Omurga | ImageNet ön eğitimli, tamamen dondurulmuş; BatchNorm eval modunda |
| Eğitilen | Regresyon başlığı; attention'lı adaylarda ayrıca attention modülü ve γ |
| Optimizer | Adam, LR 1e-4, weight decay 1e-5 |
| Kayıp | L1 |
| Batch | 16 |
| Durdurma | En fazla 200 epoch; iç doğrulama MAE'si 20 epoch iyileşmezse durur |
| Seçim | İç doğrulama MAE'sinin en düşük olduğu epoch |
| Eğitim seed'leri | 42, 7, 123 |
| Önbellek | Attention noktasına kadar olan dondurulmuş aktivasyonlar önbelleğe alınabilir; önbellekli ve önbelleksiz çıktıların eşitliği bir birim testle doğrulanır |

- 200 epoch'a erken durmadan ulaşan koşular `converged_within_budget = false` ile işaretlenir. **Bütçe artırılmaz.**
- Hiperparametre ayarlaması yapılmaz.

### 4.1 Zaman sınırı ve hesaplama bütçesi kuralı

Proje süresi 30.11.2026'da biter. Makale gönderimi 30.11.2026'ya kadar hedeflenir.

1. **Koşu sırası:** Tur 1 (omurgalar) → Tur 2 (geç attention) → Tur 3 (yerleşim) → FVEI finalistleri (Bölüm 8) → LOEO → Bölüm 9.1–9.2 → 9.3 → 9.4.
2. **FVEI finalist seçimi tarihi:** 13.11.2026. O güne kadar tüm katları ve seed'leri tamamlanmış sentetik adaylar arasından yapılır. Eksik adaylar finalist olamaz.
3. **Son koşu günü:** 22.11.2026. Bitmeyen bloklar bu sıraya göre "süre yetersizliği nedeniyle çalıştırılmadı" olarak raporlanır. Karşılaştırma ailelerinde eksik kalan karşılaştırmalar aileden çıkarılır; Holm düzeltmesi kalanlara uygulanır.
4. **Seed azaltma:** İlk gerçek koşudan **önce** dry-run ile toplam süre tahmin edilir. Tahmin 80 GPU saatini aşarsa bütün adaylar için seed'ler 42 ve 7'ye indirilir; karar sapma kaydına yazılır.
5. **Ek hesaplama:** Google Colab kullanılabilir. Her koşuda kullanılan cihaz `summary.json` dosyasına yazılır. Çıkarım süresi ölçümleri tek bir cihazda yapılır.

---

## 5. Aday listesi (sabit, uyarlamasız)

Tüm adaylar her dış katta ve her seed'de eğitilir. Aday listesi sonuçlara göre genişletilmez veya daraltılmaz.

### 5.1 Tanımlar

**Başlıklar ve ağırlıklar:**

| Kod | Tanım |
|---|---|
| `flatten` | AdaptiveAvgPool(7×7) → düzleştirme (25 088) → 512 → 128 → 1, ReLU, dropout 0,3 (mevcut VGG başlığı) |
| `gap` | AdaptiveAvgPool(1) → $C$ → 512 → 128 → 1, ReLU, dropout 0,3 (mevcut ResNet başlığı) |
| `V1` / `V2` | torchvision `IMAGENET1K_V1` / `IMAGENET1K_V2`; her adayda **açıkça** belirtilir, `DEFAULT` kullanılmaz |

**Attention mekanizmaları:**

| Mekanizma | Ayar |
|---|---|
| SE | Mevcut `SEBlock`, r = 16 |
| CBAM | Mevcut `CBAM`, r = 16, uzamsal çekirdek 7 |
| CA | Hou ve ark. (2021): satır ve sütun ortalama havuzlama, ara boyut max(8, C/32), 1×1 evrişim + BN + h-swish, iki 1×1 evrişim + sigmoid |

**Kapı biçimi (tüm attention'lı adaylarda):** $Y = (1-\gamma)\,X + \gamma\,\mathcal{A}(X)$, $\gamma_0 = 0$. $\mathcal{A}$ mekanizmanın standart çıktısıdır. γ = 0'da aday kendi tabanıyla birebir aynıdır.

**Yerleşimler:**

| Kod | Konum | Harita (VGG16 / ResNet50) |
|---|---|---|
| L (geç) | VGG: son evrişim ReLU'su sonrası, son pool öncesi. ResNet: `layer4` çıkışı, avgpool öncesi | 512×14×14 / 2 048×7×7 |
| V-M | VGG16 `features[22]` sonrası, `features[23]` (pool4) öncesi | 512×28×28 |
| V-E | VGG16 `features[15]` sonrası, `features[16]` (pool3) öncesi | 256×56×56 |
| R-M | ResNet50 `layer3` çıkışı (toplama ve ReLU sonrası) | 1 024×14×14 |

VGG11/13/19'da "L" yerleşimi, son evrişim bloğunun son ReLU'su ile son pool arasıdır (her VGG'de 512×14×14). ResNet18/34'te `layer4` çıkışı 512×7×7'dir.

### 5.2 Tur 1 — Omurgalar (10 aday)

| Kimlik | Omurga | Ağırlık | Başlık |
|---|---|---|---|
| B-VGG11 | VGG11 | V1 | flatten |
| B-VGG13 | VGG13 | V1 | flatten |
| **B-VGG16** | VGG16 | V1 | flatten (resmî model) |
| B-VGG19 | VGG19 | V1 | flatten |
| B-VGG16G | VGG16 | V1 | gap |
| B-R18 | ResNet18 | V1 | gap |
| B-R34 | ResNet34 | V1 | gap |
| B-R50v1 | ResNet50 | V1 | gap |
| **B-R50v2** | ResNet50 | V2 | gap (resmî model) |
| B-R101 | ResNet101 | V1 | gap |

### 5.3 Tur 2 — Geç attention, tam faktöriyel (30 aday)

Tur 1'deki **her** omurga × {SE, CBAM, CA} @ L. Kimlik biçimi: `<omurga>+<mekanizma>@L` (ör. `B-R34+CA@L`).

Gerekçe: Geç yerleşimde dondurulmuş aktivasyonlar önbelleğe alınabildiği için 30 adayın maliyeti düşüktür; bu sayede hiçbir omurga attention yarışmasından önceden elenmez.

### 5.4 Tur 3 — Yerleşim (7 aday)

| Kimlik | Tanım |
|---|---|
| P1–P3 | B-VGG16 + {SE, CBAM, CA} @ V-M |
| P4 | B-VGG16 + CA @ V-E |
| P5–P7 | B-R50v1 + {SE, CBAM, CA} @ R-M |

Gerekçe: Orta ve erken yerleşimler önbelleğin bir kısmını geçersiz kıldığı için pahalıdır. Bu nedenle yerleşim çalışması, önerinin iki resmî mimarisiyle sınırlıdır (ResNet50 için ağırlık tarifi karıştırıcısını dışlamak üzere V1). Bu sınırlama raporda açıkça yazılır.

**Toplam:** 47 aday × 6 kat × 3 seed = **846 koşu**. Bunların 126'sı (Tur 3) pahalıdır; kalanlar önbellekli başlık/attention eğitimidir.

---

## 6. Seçim ve değerlendirme

Gösterimler: $v(c,k)$ = aday $c$'nin dış kat $k$'daki iç doğrulama MAE'si (3 seed ortalaması); $t(c,k)$ = aynı modellerin dış test katı $k$'daki MAE'si (3 seed tahmin ortalamasıyla).

### 6.1 Birincil sonuç: iç içe seçim hatası

Kazananı aynı veriyle hem seçip hem değerlendirmek iyimser sonuç verir (seçim yanlılığı; Cawley ve Talbot, 2010). Bu nedenle birincil sonuç, **seçim yönteminin** hatasıdır:

1. Her dış kat $k$ için $c^*_k = \arg\min_c v(c,k)$ seçilir. Bu seçim yalnızca iç doğrulama katını kullanır; dış test katı $k$ görülmez.
2. $E_{\text{seçim}} = \frac{1}{6}\sum_k t(c^*_k, k)$ hesaplanır. Bu, "47 aday arasından iç doğrulamayla seçim yapmanın" yeni sahnelerdeki yansız hata tahminidir.
3. Belirsizlik: $c^*_k$'lerin CV dışı tahminleri birleştirilir ve 70 grup üzerinde grup-bootstrap %95 GA hesaplanır.
4. Her katta hangi adayın seçildiği (seçim kararlılığı) raporlanır.

### 6.2 Sentetik kazanan

- $W = \arg\min_c \frac{1}{6}\sum_k v(c,k)$ (ortalama iç doğrulama MAE'si). Eşitlikte daha az parametreli aday seçilir.
- $W$'nin CV dışı test MAE'si raporlanır; ancak seçimle aynı katları paylaştığı için iyimser olabileceği belirtilir. Yansız tahmin 6.1'dir.
- **"En iyiler kümesi":** $W$ ve 6.4'teki kurallara göre $W$'den "Anlamlı kötüleşme" etiketi almayan tüm adaylar. Bu, Model Güven Kümesi (Hansen, Lunde ve Nason, 2011) yaklaşımının basitleştirilmiş, Holm düzeltmeli bir karşılığıdır.

### 6.3 Karşılaştırma aileleri

Tüm karşılaştırmalar CV dışı tahminlerle, **grup düzeyinde** (70 grup) yapılır: grup MAE farklarına iki yönlü Wilcoxon işaretli sıralar testi, aile içi Holm düzeltmesi (α = 0,05), grup-bootstrap %95 GA (10 000 yeniden örnekleme, seed 42) ve kat tutarlılığı (6 katın kaçında).

| Aile | Karşılaştırmalar (referans → karşılaştırılan) | Sayı |
|---|---|---:|
| **F-K** (onaylayıcı) | B-VGG16 → $W$; B-R50v2 → $W$; B-VGG16 → B-R50v2 (resmî ikilinin CV altında tekrarı) | 3 |
| **F-Set** (en iyiler kümesi) | $W$ → diğer 46 aday | 46 |
| F-A (RQ0) | B-VGG16 → B-VGG16G (başlık); B-R50v1 → B-R50v2 (ağırlık tarifi) | 2 |
| F-B (RQ1, bitişik derinlik) | VGG11→13, 13→16, 16→19; R18→34, 34→50v1, 50v1→101 | 6 |
| F-T (RQ1, eğilim) | VGG {11, 13, 16, 19} ve ResNet {18, 34, 50v1, 101} için Page sıralı alternatif testi (bloklar = gruplar), iki yönlü | 2 |
| F-C (RQ2/3, geç attention) | Her omurga → aynı omurga + {SE, CBAM, CA} @ L | 30 |
| F-P (RQ2, yerleşim) | B-VGG16 → P1–P4; B-R50v1 → P5–P7 | 7 |
| F-H (hipotezler) | B-VGG16+SE@L → B-VGG16+CA@L (H2a); B-VGG16+CA@L → P3 (yerleşim); fark-içinde-fark $\Delta_g = (\text{MAE}_{\text{VGG16G}} - \text{MAE}_{\text{VGG16G+CA@L}}) - (\text{MAE}_{\text{VGG16}} - \text{MAE}_{\text{VGG16+CA@L}})$ (H3) | 3 |

Ayrıca, Holm düzeltmesine girmeyen ve karar üretmeyen ikincil göstergeler: kat başına MAE ± SS, Nadeau–Bengio düzeltilmiş t-testi, RMSE, R², ortalama işaretli hata, düzey bazında MAE.

### 6.4 Karşılaştırma etiketleri

Fark = MAE(karşılaştırılan) − MAE(referans).

| Koşul | Etiket |
|---|---|
| Holm p < 0,05 **ve** GA üst sınırı < 0 **ve** ≥ 5/6 katta karşılaştırılan daha iyi | **Anlamlı iyileşme** |
| Holm p < 0,05 **ve** GA alt sınırı > 0 **ve** ≥ 5/6 katta referans daha iyi | **Anlamlı kötüleşme** |
| GA tamamen [−5 m, +5 m] içinde (MOR'da ±3,83 m) | **Pratik eşdeğerlik** |
| GA 0'ı dışlıyor veya Holm p < 0,05, ama ilk iki satır tam sağlanmıyor | **Kısmi kanıt** |
| Diğer | **Belirsiz** |

Sıralama: ilk iki satır, sonra eşdeğerlik, sonra kısmi kanıt.

### 6.5 Hipotezlerin değerlendirilmesi

| Hipotez | Desteklendi sayılması için |
|---|---|
| H0a | B-VGG16 → B-VGG16G: "Anlamlı kötüleşme" |
| H0b | B-R50v1 → B-R50v2: "Anlamlı kötüleşme" |
| H2a | B-VGG16+SE@L → B-VGG16+CA@L: "Anlamlı iyileşme" |
| H3 | $\Delta_g$ medyanı > 0, Holm p < 0,05 ve GA alt sınırı > 0 |
| "Attention, omurga X'e katkı sağladı" | F-C veya F-P'de ilgili karşılaştırma "Anlamlı iyileşme" |
| "Yarışmanın kazananı resmî VGG16'dan anlamlı düzeyde iyi" | F-K'de B-VGG16 → $W$: "Anlamlı iyileşme" |

RQ1 yönsüzdür: F-T'de anlamlı bir Page testi, yönüyle birlikte "monoton eğilim" olarak raporlanır.

---

## 7. Sonuçların yorumlanması

- Yarışmanın kazananı VGG16 olabilir veya olmayabilir; **her iki sonuç da** aynı ayrıntıyla raporlanır.
- $W$ ile en iyiler kümesindeki diğer adaylar arasında anlamlı fark yoksa, makalede tek bir "en iyi model" değil, **eşdeğer en iyiler kümesi** sunulur. Bu kümeden pratik öneri, parametre sayısı ve çıkarım süresine göre (Bölüm 9.4) yapılır.
- Eski sabit-bölme protokolünün kararı ile CV yarışmasının sonucu farklıysa, ikisi de olduğu gibi raporlanır ve fark grup sızıntısı ile tek bölme varyansı bağlamında tartışılır.

---

## 8. Gerçek dünya aşaması: FVEI finalistleri ve makale modeli

### 8.1 Finalistler (13.11.2026'da belirlenir)

- Ortalama iç doğrulama MAE'sine göre ilk 3 sentetik aday,
- ve her durumda iki resmî model: B-VGG16 ve B-R50v2.
Çakışma varsa tekrar edilmez; toplam 3–5 finalist.

### 8.2 FVEI eğitimi

Tüm finalistler için aynıdır:

| Ayar | Değer |
|---|---|
| Başlangıç | Adayın ImageNet ağırlıkları (V1/V2 adaydaki gibi); attention γ₀ = 0; başlık rastgele |
| Eğitilen | Son evrişim aşaması (VGG Blok 5 / ResNet `layer4`), attention modülü (varsa), başlık |
| LR | Son aşama 1e-5; başlık ve attention 1e-4 |
| Diğer | Adam, weight decay 1e-5, L1, batch 16, 20 epoch, BatchNorm istatistikleri donuk |
| Seçim | Her seed'de en düşük doğrulama MAE'sinin görüldüğü epoch |
| Seed'ler | 42, 7, 123 |
| Veri | Mevcut kilitli manifest: eğitim 2 245, doğrulama 480 |

**Neden ImageNet başlangıcı:** Sentetik yarışmada her aday için 18 ayrı model (6 kat × 3 seed) vardır; tek bir sentetik checkpoint seçmek ek bir keyfi karar gerektirir. ImageNet başlangıcı tüm finalistler için eşit ve basittir. Şeffaflık notu: ImageNet→FVEI VGG16'nın kilitli test sonucu (24,33 m) bu karardan önce biliniyordu.

### 8.3 Makale modelinin seçimi

1. Makale modeli = 3 seed ortalama FVEI **doğrulama** MAE'si en düşük finalist. Eşitlikte daha az parametreli olan.
2. Dağıtım için o finalistin en düşük doğrulama MAE'li seed'i kullanılır.
3. Seçim, bir JSON dosyası olarak (`results/fvei/finalists/selection.json`) **kilitli test değerlendirmesinden önce commit edilir.**

### 8.4 Kilitli test değerlendirmesi

- Seçim commit'inden sonra tüm finalistler ve seed'ler kilitli testte **bir kez** değerlendirilir. Mevcut `evaluate_fvei.py --force` kullanılmaz; yeni çıktı dizinine yazan ayrı bir betik kullanılır.
- Raporlanan: MAE, RMSE, R², bias, düzey bazında MAE, 500 m grubunda ≥ 500 tahmin oranı.
- Karşılaştırma: her finalist → mevcut TÜBİTAK modeli (`vgg16_fvei_block5_best.pth`, 25,13 m). Görüntü düzeyinde, görüş düzeyine göre tabakalı eşleştirilmiş bootstrap ve Wilcoxon; Holm düzeltmesi.
- Test sonucu makale modelini **değiştirmez**; seçim 8.3'te kesinleşmiştir.

### 8.5 FVEI zaman damgası analizi (duyarlılık, karar üretmez)

FVEI görüntülerinde ekrana gömülü tarih-saat damgası (OSD) bulunur.

1. Damga OCR veya karakter şablonu eşleştirmesiyle okunur. Elle kontrol edilen 100 görüntülük rastgele bir örnekte doğruluk ≥ %95 değilse bu adım atlanır ve sınırlılık olarak raporlanır.
2. Kamera kimliği, önceki üç kümeli sahne kümelemesi ve elle doğrulamayla atanır.
3. **Betimleyici sızıntı ölçümü:** Kilitli testteki görüntülerin kaçının aynı (kamera, gün) grubundan eğitimde görüntüsü olduğu raporlanır.
4. **Gruplu duyarlılık:** Makale modeli ve B-VGG16 için, eğitim + doğrulama verisi üzerinde (kamera, gün) gruplarıyla 5 katlı StratifiedGroupKFold ve kamera-dışarıda-bırakma koşuları yapılır. Kilitli test bu analizde kullanılmaz.
5. Zaman sınırı: 18.11.2026'ya kadar OCR doğruluğu sağlanamazsa adım 3–4 yapılmaz.

Damga, modelin öğrenebileceği bir kısayoldur (tarih/saat). Bu nedenle 4. adımda ayrıca, damganın bulunduğu bölge maskelenmiş girdilerle tahmin değişimi ölçülür.

---

## 9. Dış geçerlilik ve yorumlanabilirlik (betimleyici, karar üretmez)

### 9.1 FRIDA sabit-MOR testi

- Veri: FRIDA ve FRIDA2'nin `U080`, `K080`, `L080`, `M080` görüntüleri (MOR = 80 m, proje ölçeğinde 104,4 m).
- Sızıntıyı önleme: Sahne $s$'nin görüntüsü yalnızca $s$'yi test katında tutan dış katın modelleriyle (3 seed ortalaması) tahmin edilir.
- Kapsam: Tur 1 omurgaları, $W$ ve en iyiler kümesi.
- Raporlanan: Sis türü başına medyan tahmin, 104,4 m'ye MAE ve homojen → heterojen kayma.

### 9.2 CIDET ve gelen yeni veriler

- CIDET: birincil CV modelleriyle (6 kat × 3 seed ortalaması) gerçek görüş mesafesiyle Spearman ρ. Ham MAE karşılaştırılmaz. CIDET üzerinde eğitim yapılmaz.
- 22.11.2026'dan önce gelen yeni veriler (HKCHC-VD, FROSI) yalnızca dış test olarak, makale modeli ve B-VGG16 ile değerlendirilir. Eğitim veya seçimde kullanılmaz.

### 9.3 Fiziksel attention değerlendirmesi

- Kapsam: $W$ attention içeriyorsa $W$; ayrıca B-VGG16+CA@L ve P3.
- CA satır ağırlıkları ve Grad-CAM haritaları, bilinen kontrast duyarlılığı haritası $d\,t\,|J-A|$ ile karşılaştırılır (görüntü başına Spearman ρ).
- Testler: satır silme/ekleme (en önemli %20 satır ve rastgele %20 satır), model rastgeleleştirme sağlamlık testi, gökyüzü maskeleme.
- Bu sonuçlar nedensel açıklama olarak sunulmaz.

### 9.4 Karmaşıklık

Tüm adaylar için: toplam ve eğitilebilir parametre sayısı, aynı GPU'da görüntü başına ortalama ve p95 çıkarım süresi (batch 1, 20 ısınma + 200 ölçüm), en iyi epoch medyanı. MAE–karmaşıklık Pareto cephesi çizilir.

---

## 10. Raporlama ve makale

- Tüm adaylar raporlanır; olumsuz ve belirsiz sonuçlar dahildir.
- Rapor `docs/reports/cv_analysis.md` olarak `src/evaluation/cv_analysis.py` tarafından otomatik üretilir. Her tablo hem %2 hem MOR ölçeğinde verilir; yakınsama uyarıları belirtilir.
- **Makalenin birincil iddiası** Bölüm 6.1'deki iç içe seçim hatası ve Bölüm 8'deki FVEI sonuçlarıdır. $W$'nin iyimser CV dışı MAE'si tek başına başlık sonucu olarak sunulmaz.
- Makale, 30.11.2026'ya kadar danışmanla birlikte belirlenen bir dergi veya konferansa gönderilir. Kabul bu tarihe kadar beklenmez.
- README'de bu çalışma, eski protokolün sonucundan ayrı bir "genişletilmiş çalışma" başlığı altında sunulur.

---

## 11. Komutlar (henüz uygulanmadı)

```bash
python -m src.data.scene_groups                                   # mevcut
python -m src.training.train_synthetic_cv --candidate B-VGG16 --dry-run
python -m src.training.train_synthetic_cv --round 1               # 10 omurga
python -m src.training.train_synthetic_cv --round 2               # 30 geç attention
python -m src.training.train_synthetic_cv --round 3               # 7 yerleşim
python -m src.evaluation.cv_analysis
python -m src.training.train_fvei_finalists                       # Bölüm 8.2
python -m src.evaluation.evaluate_fvei_finalists                  # Bölüm 8.4, seçim commit'inden sonra
```

Dry-run'da doğrulanacaklar: γ = 0'da kapılı adayın tabanla aynı çıktıyı verdiği; dondurulmuş parametrelerin gradyan almadığı; katlar arası grup kesişiminin boş olduğu; önbellek eşitliği.

---

## 12. Bu protokolde değişmeyecekler

- Bölüm 3'teki gruplar ve katlar (`scene_groups.csv`, kural ve seed).
- Bölüm 4'teki eğitim ayarları ve seed'ler (4.1'deki önceden tanımlı seed azaltma kuralı dışında).
- Bölüm 5'teki 47 aday ve yerleşimler.
- Bölüm 6'daki seçim kuralları, aileler, testler ve eşikler.
- Bölüm 8'deki finalist, eğitim ve seçim kuralları; seçimin test değerlendirmesinden önce commit edilmesi.
- TÜBİTAK proje modelinin silinmemesi ve FVEI kilitli testinin seçimde kullanılmaması.

---

## 13. Sapma kaydı

| Tarih | Değişiklik | Gerekçe | Sonuçlar görülmüş müydü? |
|---|---|---|---|
| 27.11.2026 | Bölüm 4.1, 8.1, 9.2 ve 10'daki tüm tarihler bir ay ileri alındı: FVEI finalist seçimi 13.11.2026 → **13.12.2026**; son koşu günü 22.11.2026 → **22.12.2026**; Bölüm 9.2'deki yeni veri kesim tarihi 22.11.2026 → **22.12.2026**; proje sonu ve makale gönderim hedefi 30.11.2026 → **31.12.2026**. Koşu sırası, 4.1'deki seed azaltma kuralı (80 GPU saati), aday listesi, eğitim ayarları, seçim kuralları ve eşikler değişmedi. | Ön kayıt 27.10.2026'da yazıldı, ancak deney altyapısı (Bölüm 11) planlanan sürede tamamlanamadı ve ön kayıt commit'i 27.11.2026'ya kaldı. Eski tarihlerin hepsi geçtiği için harfiyen uygulanırsa hiçbir blok çalıştırılamazdı. Proje süresinin Aralık 2026'ya uzatılacağı varsayılarak takvim kaydırıldı. | Hayır. Bu protokoldeki hiçbir aday eğitilmedi veya değerlendirilmedi; `results/cv/` yok. |
| 28.11.2026 | **Uygulama netleştirmesi, Bölüm 4.1 kural 4 (süre tahmini):** Dry-run'da her aday için dış kat 0, seed 42 ile 3 epoch koşulur ve epoch başına ortalama süre ölçülür. Tahmin, her koşunun 200 epoch'un tamamını sürdüğü varsayılarak **üst sınır** olarak hesaplanır: Σ (epoch başına süre × 200 × 18 koşu). Erken durdurma varsayılmaz. Bu üst sınır 80 GPU saatini aşarsa tüm adaylarda seed'ler 42 ve 7'ye indirilir. | Protokol tahmin yöntemini belirtmiyordu. Üst sınır en ihtiyatlı yöntemdir ve hiçbir sonuca dayanmaz. | Hayır. Yalnızca B-VGG16 ve B-VGG16+CA@L için 3 epoch'luk bir dry-run koşuldu (`results/cv/dry_run/`). Ekrana yazılan 3 epoch'luk doğrulama değerleri hiçbir karşılaştırmada kullanılmaz. |
| 28.11.2026 | **Uygulama netleştirmesi, Bölüm 5.1 (başlıklar):** `flatten` başlığında AdaptiveAvgPool(7×7), son max pool'dan sonra uygulanır. 224×224 girdide bu bir özdeşliktir ve mevcut VGG16 başlığıyla aynıdır (12 911 361 eğitilebilir parametre). `gap` başlığında AdaptiveAvgPool(1), son max pool'dan sonra uygulanır: VGG16-GAP'te 512×7×7, ResNet'lerde `layer4` çıkışı üzerinde. Bu, mevcut ResNet50 başlığıyla aynı konumdur (B-R50v2: 1 114 881 eğitilebilir parametre). | Protokol, VGG16-GAP'te havuzlamanın son max pool'dan önce mi sonra mı yapılacağını belirtmiyordu. ResNet başlığıyla aynı konum seçildi. | Hayır. |
| 28.11.2026 | **Uygulama netleştirmesi, Bölüm 4 (önbellek ve başlatma):** Attention noktasına kadar olan dondurulmuş çıktı, her (omurga, ağırlık, yerleşim) için 672 görüntüde bir kez hesaplanır ve bellekte fp32 olarak tutulur. Önbellekli ve önbelleksiz çıktıların eşitliği ile γ = 0'da kapılı adayın kendi tabanına eşitliği birim testlerle doğrulanır (`tests/test_cv_candidates.py`, tolerans 1e-6). Her koşuda başlık ve attention modülü, eğitim seed'i ile yeniden başlatılır. Karıştırma sırası da aynı seed'li bir üreteçten alınır ve son eksik batch atılmaz. Dondurulmuş katmanlar (BatchNorm dahil) eval modunda kalır. Attention modülü ve başlık train modundadır; CA içindeki BatchNorm da buna dahildir. Weight decay (1e-5) γ dahil tüm eğitilen parametrelere uygulanır. | Bölüm 4'teki "önbelleğe alınabilir" ifadesinin nasıl uygulandığını sonuçlardan önce sabitlemek. | Hayır. |
| 29.11.2026 | **Uygulama netleştirmesi, Bölüm 6 (analiz, `src/evaluation/cv_analysis.py`):** (1) CV dışı (OOF) tahmin: her görüntü, test olduğu dış kattaki seed modellerinin tahmin ortalamasıyla bir kez tahmin edilir; $t(c,k)$ bu tahminlerin kat $k$'daki MAE'sidir, $v(c,k)$ seed'lerin `best_validation_mae_m` ortalamasıdır. (2) Grup MAE'si, grubun görüntülerinin mutlak hata ortalamasıdır; Wilcoxon (iki yönlü, sıfır farklar atılır) 70 grup MAE çifti üzerinde yapılır. (3) Fark, $E_{\text{seçim}}$ ve H3 için %95 GA: görüntü düzeyindeki değerlerin ortalaması, 70 grup yerine konarak yeniden örneklenir (10 000, seed 42); yani GA genel MAE (farkı) içindir. (4) Kat tutarlılığı: kat MAE'si kesin olarak düşük olan taraf o katta "daha iyi" sayılır. (5) Bölüm 6.4: "Pratik eşdeğerlik" için GA sınırları [−5, +5] m dahil; "GA 0'ı dışlıyor" = alt sınır > 0 veya üst sınır < 0; satırlar tablodaki sırayla denetlenir. (6) Eşitlikte (6.1 ve 6.2) önce toplam, sonra eğitilebilir parametre sayısı az olan, sonra aday kimliği (alfabetik) seçilir. (7) F-K: $W$, B-VGG16 veya B-R50v2 ise tanımsız karşılaştırma (aday kendisiyle) aileden çıkarılır ve Holm aile boyutu küçülür. (8) F-T: Page testinde bloklar 70 grup, değerler grup MAE'leridir; iki yönlü p = 2 × min(artan, azalan tek yönlü p), en fazla 1. (9) H3: 70 $\Delta_g$ üzerinde tek örneklem iki yönlü Wilcoxon; p değeri F-H'nin diğer iki karşılaştırmasıyla birlikte Holm düzeltmesine girer; medyan $\Delta_g$'lerin medyanıdır. (10) Nadeau–Bengio testi 6 katın MAE farkları üzerinde, düzeltme 1/6 + 112/448, serbestlik derecesi 5; Holm'a girmez, karar üretmez. (11) Rapor ayrıca `results/cv/analysis/` altına CSV ve JSON tabloları yazar. | Protokol bu hesaplama ayrıntılarını belirtmiyordu; analiz sonuçları görülmeden sabitlemek. | Kısmen. Eğitim sırasında terminale koşu bazlı iç doğrulama MAE'leri yazdırıldı ve görüldü; yakınsamayan koşu sayıları biliniyor. Bunlardan aday ortalaması, test MAE'si, seçim veya karşılaştırma hesaplanmadı. Betik yalnızca sahte veriyle test edildi. |
| 29.11.2026 | **Sıra notu (içerik değişikliği yok):** Bir önceki satır (Bölüm 6 uygulama netleştirmesi) ile `src/evaluation/cv_analysis.py` ve `tests/test_cv_analysis.py`, analizden önce yazıldı, ancak commit'leri analizden **sonra** yapıldı. Dosya zamanları: betik ve testler 29.11.2026 13:01:37, önceki §13 satırı 13:04:46, analiz çıktısı (`docs/reports/cv_analysis.md`, `results/cv/analysis/`) 13:07:02. Commit edilen dosyalar analizde kullanılanlarla aynıdır ve sonuçlar görüldükten sonra değiştirilmemiştir. SHA-256: `cv_analysis.py` `8cc0c9ebb16a28ad7d94d5bfb31e2f48a741e9ea84412174d0c77ea9de96b5fc`, `test_cv_analysis.py` `18032b8d3b3d02b4bc148b19af77b70cc1c0c7f680df1f9415dff0474d372b57`. | Ön kayıt sırasındaki bu aksaklığı şeffaf biçimde kaydetmek. | Evet; bu not analiz sonuçları görüldükten sonra yazıldı. Önceki satır ve betik değiştirilmedi. |
| 29.11.2026 | **Uygulama netleştirmesi, Bölüm 8.1–8.3 (FVEI finalistleri, `src/training/train_fvei_finalists.py`):** (1) Finalistler `results/cv/analysis/candidates.csv` dosyasından kurala göre hesaplanır: P5, P7, B-R50v1+CA@L, B-VGG16, B-R50v2 (15 koşu). (2) Mimari, sentetik aşamadaki aday tanımıyla aynıdır (`cv_candidates`); attention aynı yerleşimdedir. "Son evrişim aşaması" yerleşimden bağımsız olarak VGG16'da Blok 5 (`features[24:]`, üç evrişim), ResNet50'de `layer4`'tür; P5 ve P7'de attention `layer3` çıkışında, eğitilen `layer4`'ün önünde kalır. (3) Önceden eğitilmiş omurgadaki tüm BatchNorm katmanları eval modundadır (istatistikler donuk); `layer4` içindekilerin affine parametreleri son aşamayla birlikte eğitilir (mevcut `finetune_fvei.py` ile aynı). CA içindeki yeni BatchNorm, sentetik aşamadaki gibi train modundadır. (4) LR grupları: son aşama 1e-5; başlık, attention modülü ve γ 1e-4; weight decay 1e-5 tüm eğitilen parametrelere uygulanır. (5) Seed, model oluşturulmadan önce ayarlanır (başlık ve attention başlatması); karıştırma sırası aynı seed'li bir üreteçten alınır; son eksik batch atılmaz. (6) Eğitim ve doğrulama görüntüleri bir kez çözülüp bellekte tutulur; dönüşümler deterministik olduğu için (yeniden boyutlandırma ve normalizasyon, augmentation yok) sonuç değişmez. Kilitli test kümesi bu betikte yüklenmez. (7) Her seed'de doğrulama MAE'sinin en düşük olduğu epoch'un ağırlıkları `best.pth` olarak saklanır. Doğrulama MAE'leri `summary.json` dosyasına yazılır ama `selection.json` oluşturulana kadar ekrana yazdırılmaz. (8) Bölüm 8.3: eşitlikte toplam parametre sayısı az olan, sonra aday kimliği; dağıtım seed'inde eşitlikte küçük seed numarası seçilir. `selection.json` bir kez yazılır, betik üzerine yazmayı reddeder. (9) Görüntü bazlı FVEI doğrulama tahminleri (`val_predictions.csv`) ve `best.pth` dosyaları commit edilmez. | Protokol bu uygulama ayrıntılarını belirtmiyordu; FVEI eğitimi başlamadan sabitlemek. | Hayır. Hiçbir finalist FVEI'de eğitilmedi; `results/fvei/finalists/` yok. Sentetik CV analizi (Bölüm 6) biliniyordu; finalist listesi onun kuralla hesaplanan sonucudur. |
| 29.11.2026 | **Uygulama netleştirmesi, Bölüm 8.4 (kilitli test, `src/evaluation/evaluate_fvei_finalists.py`):** (1) Betik, `selection.json` git'te izlenmiyorsa veya commit edilmemiş değişiklik içeriyorsa çalışmaz; `results/fvei/finalists/locked_test/evaluation.json` varsa da çalışmaz. `--force` seçeneği yoktur. (2) 5 finalistin 3 seed'inin tamamı (15 checkpoint) kilitli testte (482 kesin etiketli görüntü, düzey 0–3) ve 500 m grubunda bir kez değerlendirilir. Çalışma `evaluation.json` yazılmadan kesilirse aynı komut yeniden çalıştırılır; değerlendirme deterministiktir ve tek değerlendirme sayılır. (3) Finalist düzeyindeki MAE, seed'ler üzerinden ortalanmış görüntü başına mutlak hatanın ortalamasıdır (= seed MAE'lerinin ortalaması). RMSE, R², bias, düzey bazında MAE ve 500 m grubundaki ≥ 500 m tahmin oranı seed bazında ve seed ortalaması olarak raporlanır. (4) TÜBİTAK modeli yeniden çalıştırılmaz; mevcut kilitli test tahminleri (`results/fvei/vgg16_fvei_final_test_predictions.csv`, `vgg16_fvei_ceiling_predictions.csv`; MAE 25,13 m) kullanılır ve görüntü kümesinin aynı olduğu denetlenir. (5) Karşılaştırma ailesi (Holm, 6 karşılaştırma): 5 finalist (seed-ortalamalı görüntü hatası) ve dağıtılacak makale modeli checkpoint'i (P7, seed 123), her biri TÜBİTAK modeline karşı. Fark = MAE(model) − MAE(TÜBİTAK); %95 GA görüş düzeyine göre tabakalı görüntü düzeyinde bootstrap (10 000 tekrar, seed 42); iki yönlü eşleştirilmiş Wilcoxon (mevcut `stratified_bootstrap`, `paired_wilcoxon`, `holm_correction`). (6) Çıktılar: `results/fvei/finalists/locked_test/` (`metrics.csv`, `evaluation.json`; görüntü bazlı tahmin CSV'leri commit edilmez) ve `docs/reports/fvei_locked_test.md`. | Protokol bu uygulama ayrıntılarını belirtmiyordu; kilitli test yüklenmeden sabitlemek. | Hayır. Kilitli test finalistler için henüz yüklenmedi. FVEI doğrulama sonuçları ve seçim (`selection.json`, commit bfcb13b) biliniyordu; seçim bu satırdan etkilenmez. |
| 29.11.2026 | **Takvim düzeltmesi, Bölüm 8.5 adım 5:** OCR zaman sınırı 18.11.2026 → **18.12.2026**. 27.11.2026 satırı tüm tarihleri bir ay ileri almayı amaçlıyordu, ancak Bölüm 8.5'teki bu tarih listede unutuldu; protokol gövdesinde kaydırılmamış başka tarih yoktur. Aynı bir aylık kaydırma uygulanır; böylece sınır, son koşu gününden (22.12.2026) önce kalır. Bölüm 8.5'in adımları, %95 OCR doğruluk eşiği, 100 görüntülük elle kontrol, gruplama ((kamera, gün)), 5 katlı StratifiedGroupKFold ve kamera-dışarıda-bırakma koşuları, modeller (makale modeli P7 ve B-VGG16) ve kilitli testin bu analizde kullanılmaması değişmedi. Bölüm 8.5 karar üretmez; sonucu makale modelini (Bölüm 8.3) ve kilitli test raporunu (Bölüm 8.4) değiştirmez. | 27.11.2026 takvim kaydırmasındaki eksikliği gidermek; harfiyen uygulanırsa Bölüm 8.5 adım 3–4, yalnızca unutulan bir tarih nedeniyle yapılamazdı. | **Evet.** Bu satır, FVEI doğrulama sonuçları, makale modeli seçimi (`selection.json`, bfcb13b) ve finalistlerin kilitli test sonuçları (753a317) görüldükten sonra yazıldı. OCR ve Bölüm 8.5'in hiçbir adımı henüz başlatılmadı; zaman damgası, kamera kimliği veya (kamera, gün) grupları hakkında hiçbir sonuç bilinmiyor. |
| 29.11.2026 | **Uygulama netleştirmesi, Bölüm 3.4 (LOEO) ve birincil CV checkpoint'leri (`src/training/train_synthetic_cv.py`, `--mode loeo`, `--save-checkpoints`):** (1) Birincil CV koşuları (Bölüm 6) en iyi epoch'un başlık ve attention ağırlıklarını yalnızca bellekte tuttu ve kaydetmedi; bu altyapıdaki bir eksiklikti. Bölüm 9.1–9.3 bu modellere ihtiyaç duyduğu için 47 aday × 6 kat × 3 seed = 846 koşu, aynı kod yolu, ayarlar, katlar ve seed'lerle tekrarlanır; tek fark başlık ve attention ağırlıklarının `trainable.pth` olarak kaydedilmesidir (omurga değişmeyen ImageNet modelidir). Tekrar `results/cv/primary_checkpoints/` altına yazar; `results/cv/primary/` değişmez ve Bölüm 6'nın tüm sonuçlarının, W'nin ve finalistlerin tek kaynağı olarak kalır. Tekrar hiçbir Bölüm 6 veya 8 sonucunu değiştirmek için kullanılmaz. (2) Tekrarlanabilirlik: her koşu için `best_validation_mae_m` ve `best_epoch` orijinaliyle karşılaştırılır; en büyük mutlak fark ve en iyi epoch'u farklı olan koşu sayısı raporlanır. GPU'daki deterministik olmayan işlemler (`adaptive_avg_pool2d_backward_cuda`) nedeniyle küçük farklar beklenir. Bölüm 9.1–9.3 tekrarlanan modellerle yapılır. (3) LOEO: test = bir ortamın tüm sahneleri; iç doğrulama = diğer üç ortamın gruplarının ⌈%15⌉'i, sıralı grup kimlikleri üzerinde `numpy.random.default_rng(42).permutation` ile seçilir (tüm adaylar ve seed'ler için aynı); gruplar ortamlar arasında bölünmez. Eğitim / doğrulama / test görüntüleri: frida_urban 432 / 96 / 144 (8 doğrulama grubu), frida2_highway 480 / 80 / 112 (10), frida2_rural 512 / 80 / 80 (10), frida2_urban 280 / 56 / 336 (5). Eğitim ayarları ve seed'ler Bölüm 4'teki gibidir (42, 7, 123); kapsam Tur 1'in 10 omurgası ve `results/cv/analysis/cv_analysis.json` dosyasındaki W (P5): 11 × 4 × 3 = 132 koşu. LOEO koşuları da checkpoint kaydeder ve `results/cv/loeo/` altına yazar. (4) Sıra (Bölüm 4.1): önce LOEO, sonra checkpoint'li tekrar. (5) `*.pth` dosyaları commit edilmez. LOEO'nun nasıl özetleneceği, analiz betiği yazılmadan önce ayrı bir satırla sabitlenir. | Bölüm 9.1–9.3'ü protokolde yazıldığı gibi yapabilmek ve LOEO'yu çalıştırmadan önce uygulama ayrıntılarını sabitlemek. | Evet: Bölüm 6 (sentetik CV) ve Bölüm 8 (FVEI seçimi ve kilitli test) sonuçları biliniyordu. LOEO ve checkpoint'li tekrar henüz çalıştırılmadı; Bölüm 9 ile ilgili hiçbir sonuç bilinmiyor. |
| 30.11.2026 | **Analiz kuralı, Bölüm 3.4 (LOEO özeti; `src/evaluation/analyze_loeo.py`):** (1) Gösterim: $v(c,e)$ = yapılandırma $c$'nin, test ortamı $e$ dışarıda bırakıldığında iç doğrulama MAE'si (3 seed ortalaması); $t(c,e)$ = ortam $e$'nin test görüntülerindeki MAE (3 seed tahmin ortalamasıyla, Bölüm 6'daki gibi). Kapsam: Tur 1'in 10 omurgası ve W (P5), 11 yapılandırma. (2) Her yapılandırma için: ortam bazında $t(c,e)$ (4 değer); ortamlar arası makro ortalama $\bar t(c)=\frac14\sum_e t(c,e)$ (birincil LOEO özeti); 672 görüntünün tamamı üzerinden birleştirilmiş MAE; en kötü ortam ve MAE'si. Belirsizlik: birleştirilmiş tahminler üzerinde ortama göre tabakalı grup-bootstrap %95 GA (10 000 yeniden örnekleme, seed 42). (3) LOEO seçim hatası (Bölüm 6.1'in karşılığı): her $e$ için $c^*_e=\arg\min_c v(c,e)$ (eşitlikte daha az parametreli); $E^{\text{LOEO}}_{\text{seçim}}=\frac14\sum_e t(c^*_e,e)$, GA (2)'deki gibi; ortam başına seçilen yapılandırma raporlanır. (4) Birincil CV ile karşılaştırma (betimleyici): her $c$ için $\bar t(c)$ ile birincil CV dışı test MAE'si arasındaki fark ("ortam kayması bedeli"); 11 yapılandırmanın birincil CV MAE'sine göre ve $\bar t(c)$'ye göre sıralamaları arasında Spearman korelasyonu; W'nin LOEO sırası. (5) Ek tablolar: ortam × görüş düzeyi MAE'si (W ve B-VGG16); bütçe içinde yakınsamayan koşu sayısı (`converged_within_budget`). (6) Hipotez testi, Holm düzeltmesi veya anlamlılık etiketi yoktur. LOEO hiçbir seçimi değiştirmez: W, finalistler (Bölüm 8.1), makale modeli P7 ve kilitli test raporu aynı kalır. (7) Çıktılar: `results/cv/loeo/analysis/loeo_analysis.json` ve `docs/reports/cv_loeo.md`. | 29.11.2026 satırının (5) maddesi, LOEO özetinin analiz betiği yazılmadan ve test sonuçlarına bakılmadan önce sabitlenmesini gerektirir; Bölüm 3.4 yalnızca "betimleyici" der, hangi özetlerin raporlanacağını tanımlamaz. | **Kısmen.** Bölüm 6 ve 8 sonuçları biliniyordu. 132 LOEO koşusu tamamlandı; eğitim sırasında terminalde iç doğrulama MAE'leri ($v(c,e)$) görüldü. Test sonuçlarına bakılmadı; tek istisna, özet dosyasının biçimi kontrol edilirken görülen P5, frida_urban, seed 42 koşusunun test MAE'sidir (52.81 m). Başka hiçbir $t(c,e)$ değeri, birleştirilmiş sonuç veya sıralama görülmedi. |
| 04.12.2026 | **Uygulama netleştirmesi, Bölüm 8.5 adım 1 (OCR, `src/evaluation/fvei_timestamp_ocr.py`):** (1) Yöntem: karakter şablonu eşleştirmesi; OCR motoru, ek paket veya internet kullanılmaz. Damga her karede aynı konumda ve aynı yazı tipindedir; 14 rakam sabit hücrelerde okunur (33 × 48 piksel, satır 44–91). Hücre özelliği: beyaz ve siyah top-hat (5 × 5), z-ölçeklenmiş. Her hücrede en yüksek korelasyonlu rakam seçilir; takvim kısıtı uygulanmaz, geçersiz tarih-saatler düzeltilmez, işaretlenir. (2) Şablonlar: 36 çapa karenin rakam ortalamaları. Çapa damgaları kodlama yardımcısı (Claude) tarafından gözle okundu; listede, ilk denenen özellikte (mutlak fark) yanlış okunan iki kare de vardır. Çapalarda birini-dışarıda-bırak hatası 0/36. Çapalar elle kontrol örneğine girmez. (3) Doğruluk tanımı: elle kontrol örneği, çapa olmayan karelerin zip üye adına göre sıralı listesinden `numpy.random.default_rng(42)` ile çekilen 100 karedir. Kontrol kördür: kullanıcı yalnızca damga kırpıntılarını görür ve tarih-saati yazar; OCR okuması gösterilmez. Bir kare, 14 rakamın tamamı eşleşirse doğrudur; doğruluk = doğru / 100. Doğruluk ≥ 0,95 ise adım 1 geçilir (Wilson %95 GA raporlanır). Yalnızca tarih doğruluğu betimleyici olarak raporlanır. Kontrol bir kez puanlanır (`accuracy.json` varsa betik reddeder). (4) Kilitli test kareleri de okunur, çünkü adım 3 (sızıntı ölçümü) bunu gerektirir; bu, model değerlendirmesi değildir ve hiçbir model çalıştırılmaz. (5) Görüntü bazlı çıktılar (çapalar, okumalar, kontrol sayfaları) commit edilmez; yalnızca `summary.json` ve `accuracy.json` commit edilir. (6) Adım 2–4, Bölüm 8.5'teki gibi yalnızca adım 1 18.12.2026'ya kadar geçilirse yapılır; kamera atamasının ve gruplu koşuların ayrıntıları ayrı bir satırla, koşulardan önce sabitlenir. | Protokol OCR yöntemini, doğruluğun tanımını ve örnekleme yöntemini belirtmiyordu; bunları elle kontrolden önce sabitlemek. | **Kısmen.** Geliştirme sırasında 4 500 karenin tamamı okundu; okuma dağılımı (yıllar, geçersiz okuma sayısı) ve en düşük güvenli 8 + 6 karenin damgaları gözle incelendi. İlk özellikteki iki hata bu incelemede bulundu ve yöntem buna göre değiştirildi. Elle kontrol örneği henüz çekilmedi; doğruluk bilinmiyor. Zaman damgaları, kamera kimlikleri veya (kamera, gün) grupları üzerine hiçbir analiz yapılmadı. |
| 08.12.2026 | **Sapma ve uygulama netleştirmesi, Bölüm 8.5 adım 2–4 (kamera ataması, sızıntı ölçümü, gruplu duyarlılık, damga maskeleme):** (1) **Kamera (adım 2, sapma):** FVEI veri sahibi (Zhao Youting) 07.12.2026 tarihli e-postasında tüm görüntülerin aynı sahneden geldiğini ve görüntü başına kamera indeksi bulunmadığını bildirdi. Bu nedenle tüm görüntüler tek kameraya atanır; "önceki üç kümeli sahne kümelemesi" kullanılmaz (araştırma günlüğünde bu kümelerin görüş düzeyiyle güçlü biçimde ilişkili olduğu, sahne kimliği olmadığı kaydedilmişti). **Kamera-dışarıda-bırakma koşuları yapılamaz ve yapılmaz;** bu, makalede sınırlılık olarak raporlanır. Gruplar yalnızca **gün** olur. (2) **Gün tanımı:** OCR ile okunan damganın takvim tarihi (YYYY-AA-GG, damganın kendi yerel saati; gece yarısı sınırı). Gece yarısını aşan sis olayları iki güne bölünür; bunun etkisi (3)'teki en yakın zaman farkıyla betimlenir. OCR okumaları düzeltilmez (elle kontrol 100/100). (3) **Sızıntı ölçümü (adım 3, betimleyici):** Kilitli manifestin eğitim (2 245), doğrulama (480) ve test (482, düzey 0–3) kümeleri için gün sayısı ve gün başına görüntü sayısı; test görüntülerinden aynı günde en az bir eğitim görüntüsü bulunanların sayısı ve oranı (ayrıca eğitim + doğrulama için ve görüş düzeyine göre); her test görüntüsü için en yakın eğitim görüntüsüne zaman farkı (dakika; medyan, çeyrekler, ≤ 10 dk ve ≤ 60 dk oranları). 500 m grubu (900) aynı ölçülerle ayrıca raporlanır. Bu adımda hiçbir model çalıştırılmaz. (4) **Gruplu duyarlılık (adım 4):** Veri = kilitli manifestin eğitim + doğrulama kümeleri (2 725 görüntü, düzey 0–3); kilitli test ve 500 m grubu kullanılmaz. Dış bölme: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, tabaka = görüş düzeyi (0–3), grup = gün. İç doğrulama (en iyi epoch seçimi için): her dış katın eğitim kısmında aynı yöntemle (`StratifiedGroupKFold`, 5 kat, `random_state=42`) üretilen ilk katın ayrılan kısmı; geri kalanı eğitilir. **Karşılaştırma şeması (ek):** Gruplamanın etkisini eşleştirilmiş ölçebilmek için aynı koşular grupsuz şemayla da yapılır: dış ve iç bölmede `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Bölmeler tüm modeller ve seed'ler için aynıdır. Modeller: makale modeli mimarisi P7 ve B-VGG16, her katta Bölüm 8.2'deki ayarlarla ImageNet'ten yeniden eğitilir (20 epoch, seed 42, 7, 123; `train_fvei_finalists.py` ile aynı kod yolu; yalnızca eğitim/doğrulama görüntü listesi değişir). Toplam 2 model × 2 şema × 5 kat × 3 seed = 60 koşu. Dağıtılan makale modeli checkpoint'i (P7, seed 123) bu adımda kullanılmaz. (5) **Damga maskeleme:** Her koşunun en iyi checkpoint'i kendi dış katının ayrılan görüntülerini iki kez tahmin eder: özgün ve maskeli. Maske, özgün 1920 × 1080 karede x 1020–1840, y 30–110 dikdörtgenidir (damganın rakamları ve hafta günü karakterleri; ölçülen kapsam x 1043–1814, y 47–90) ve yeniden boyutlandırmadan önce ImageNet ortalama rengiyle (RGB 124, 116, 104; normalizasyondan sonra ≈ 0) doldurulur. Sol alttaki sabit "IP PTZ Dome" yazısı her karede aynı olduğu için maskelenmez. Modeller maskeli girdiyle yeniden eğitilmez. (6) **Özet:** Bölüm 6'daki gibi her görüntü, ayrıldığı dış kattaki 3 seed modelinin tahmin ortalamasıyla bir kez tahmin edilir (CV dışı tahmin). Her model ve şema için: CV dışı MAE, RMSE, bias, düzey bazında MAE; seed bazında MAE. Gruplama etkisi = MAE(gruplu) − MAE(grupsuz), aynı model içinde, aynı görüntüler üzerinde eşleştirilmiş. Maskeleme etkisi = MAE(maskeli) − MAE(özgün) ve ortalama mutlak tahmin değişimi |Δ| (m), her model ve şema için. %95 GA: gün düzeyinde küme bootstrap'ı (günler yeniden örneklenir, 10 000 tekrar, seed 42). Hipotez testi, Holm düzeltmesi veya anlamlılık etiketi yoktur. (7) **Karar üretmez:** Sonuç makale modelini (P7, seed 123), finalistleri, kilitli test raporunu ve TÜBİTAK modelini değiştirmez. (8) Çıktılar: `results/fvei/finalists/grouped_cv/` ve `docs/reports/fvei_grouped_cv.md`. Yalnızca toplu özetler (JSON ve CSV) commit edilir. Gün atamaları, kat atamaları, görüntü bazlı tahminler ve `*.pth` dosyaları commit edilmez (veri sahibi 07.12.2026'da metadata yayınlamaya izin vermedi; kural 5 kalıcıdır). (9) Koşular en geç 22.12.2026'da biter; bitmeyen koşu sayısı raporlanır. | Veri sahibinin yanıtı, protokolün öngördüğü kamera atamasını ve kamera-dışarıda-bırakma koşusunu olanaksız kılıyor. 04.12.2026 satırının (6) maddesi, gruplu koşuların ayrıntılarının koşulardan önce sabitlenmesini gerektirir. Grupsuz karşılaştırma şeması, "gruplu duyarlılık"ın neye göre ölçüleceğini protokol belirtmediği için eklendi. | **Kısmen.** Bölüm 6 ve 8 sonuçları (kilitli test dahil) ve OCR okumalarının yıl dağılımı (2019: 2 979, 2020: 1 521 kare) biliniyordu. Maske sınırları için tek bir karede damganın piksel kapsamı ölçüldü. Gün sayıları, gün bazlı sızıntı, zaman farkları ve hiçbir gruplu veya grupsuz koşu henüz hesaplanmadı veya çalıştırılmadı. |
| 11.12.2026 | **Uygulama netleştirmesi, Bölüm 9.1 (FRIDA sabit-MOR) ve Bölüm 9.2'nin CIDET kısmı (`src/evaluation/cv_external.py`):** (1) **Modeller:** Birincil CV'nin checkpoint'li tekrarı kullanılır (`results/cv/primary_checkpoints/`, 846 koşu; 846/846 koşuda orijinaliyle bire bir aynı). Omurga değişmeyen ImageNet modelidir; başlık ve attention ağırlıkları `trainable.pth`'den yüklenir. Ön işleme sentetik eğitimle aynıdır: RGB'ye çevirme, 224 × 224 yeniden boyutlandırma, ImageNet normalizasyonu. Hiçbir model yeniden eğitilmez veya ayarlanmaz. (2) **9.1 verisi:** FRIDA'nın 18 ve FRIDA2'nin 66 sahnesinin `U080` (homojen), `K080` (heterojen), `L080` (bulutlu homojen) ve `M080` (bulutlu heterojen) görüntüleri: 84 × 4 = 336 görüntü. Hedef MOR 80 m'dir; proje ölçeğinde (%2 kontrast) 80 × ln 0,02 / ln 0,05 = 104,4 m. Değerler proje ölçeğinde raporlanır, MOR karşılığı (× 0,7658) yanında verilir. (3) **Sızıntı önleme:** Sahne $s$, `data/generated/scene_groups.csv` dosyasında `cv_fold` = $k$ ise yalnızca dış kat $k$'nın 3 seed modelinin tahmin ortalamasıyla tahmin edilir. $s$'nin açık görüntüsünden üretilen sentetik görüntüler ve $s$'nin grubundaki tüm sahneler o katta testtir; yani modeller $s$'yi eğitimde ve iç doğrulamada görmemiştir. (4) **9.1 kapsamı:** Tur 1'in 10 omurgası ve en iyiler kümesinin (`results/cv/analysis/cv_analysis.json`, `best_set`, W = P5 dahil 14 aday) birleşimi, 22 yapılandırma: B-VGG11, B-VGG13, B-VGG16, B-VGG16G, B-VGG19, B-R18, B-R34, B-R50v1, B-R50v2, B-R101, P5, P6, P7, B-VGG11+SE@L, B-VGG11+CBAM@L, B-VGG11+CA@L, B-VGG16G+SE@L, B-VGG16G+CBAM@L, B-VGG16G+CA@L, B-R50v1+SE@L, B-R50v1+CA@L, B-R101+CA@L. (5) **9.1 raporu:** Her yapılandırma ve sis türü için medyan tahmin, 104,4 m'ye MAE ve medyan işaretli hata. Homojen → heterojen kayma, sahne başına eşleştirilmiş farklardır: K080 − U080 ve M080 − L080 (ortalama ve medyan). Bulut etkisi (L080 − U080, M080 − K080) betimleyici olarak verilir. %95 GA: CV grubuna (`group_id`, 70 grup) göre küme bootstrap'ı, 10 000 tekrar, seed 42. (6) **CIDET verisi:** Önceki denetimden geçen 977 görüntü: `data/processed/cidet/temporal_split/` altındaki train, validation ve test dosyalarının birleşimi. Etiket `visibility estimation average` sütunudur (84–3 915 m, 56 farklı değer, 277 gün). Hiçbir model CIDET'te eğitilmediği için CIDET'in kendi bölmesi bu analizde kullanılmaz; 977 görüntünün hepsi dış testtir. (7) **CIDET tahmini:** Her görüntü, yapılandırmanın 6 kat × 3 seed = 18 modelinin tahmin ortalamasıyla tahmin edilir. (8) **CIDET kapsamı:** 47 adayın tamamı. Protokol kapsamı belirtmiyor; çıkarım ucuzdur ve sonuçlara göre seçim yapılmaz. Tabloda 9.1'in 22 yapılandırması işaretlenir. (9) **CIDET raporu:** Birincil ölçü, 977 görüntüde tahmin ile etiket arasındaki Spearman ρ'dur. %95 GA gün düzeyinde küme bootstrap'ıyla hesaplanır (10 000 tekrar, seed 42). İkincil ölçüler (betimleyici): (a) etiketi ≤ 1 000 m olan 205 görüntüde ρ (sentetik eğitim aralığı olan 50–800 m'ye yakın bölge); (b) CIDET geçici test kümesindeki 145 görüntüde ρ. Aynı 145 görüntüde, TÜBİTAK sentetik VGG16'sının mevcut sıfır-atış tahminlerinden (`results/cidet/zero_shot/vgg16_cidet_temporal_test_predictions.csv`; yeniden çalıştırılmaz) hesaplanan ρ referans olarak verilir. Ham MAE raporlanmaz. (10) Hipotez testi, Holm düzeltmesi veya anlamlılık etiketi yoktur. Bu analizler W'yi, finalistleri, makale modelini (P7) veya hiçbir raporu değiştirmez. (11) **Çıktılar:** `results/cv/external/frida_mor/` ve `results/cv/external/cidet/` altına toplu JSON ve CSV dosyaları yazılır ve commit edilir; görüntü bazlı tahminler commit edilmez. Raporlar: `docs/reports/cv_frida_mor.md` ve `docs/reports/cv_cidet.md`. | Protokol bu bölümlerde ön işlemeyi, sahne–kat eşlemesinin kaynağını, 9.1 kapsamının açık listesini, CIDET'in kapsamını ve hangi görüntülerinin kullanılacağını ve belirsizlik yöntemini belirtmiyordu. Bunları hesaplamadan önce sabitlemek. | **Kısmen.** Bölüm 6, 8, 3.4 ve 8.5 sonuçları biliniyordu. TÜBİTAK çalışmasından sentetik VGG16'nın CIDET sıfır-atış sonuçları biliniyordu. Bu satırdaki hiçbir model FRIDA sis görüntülerinde veya CIDET'te henüz çalıştırılmadı. Yalnızca veri sayıları ve CIDET etiket dağılımı (977 görüntü, ≤ 1 000 m: 205, 56 farklı değer, 277 gün) incelendi. |
| 11.12.2026 | **Uygulama netleştirmesi, Bölüm 9.3 (fiziksel attention değerlendirmesi, `src/evaluation/cv_attention.py`):** (1) **Modeller:** W = P5 (B-R50v1 + SE @ R-M; SE satır ağırlığı üretmediği için yalnızca Grad-CAM), B-VGG16+CA@L ve P3 (B-VGG16 + CA @ V-M). Birincil CV checkpoint'leri kullanılır. Her görüntü, test olduğu dış katın 3 seed modeliyle işlenir (9.1'deki gibi sızıntısız). Haritalar seed'ler üzerinden ortalanır: her seed haritası önce kendi maksimumuna bölünür, sonra ortalama alınır. Tahminler de seed ortalamasıdır. (2) **Veri:** 672 sentetik görüntü (84 sahne × 8 düzey). (3) **Fiziksel duyarlılık haritası:** Üretim modeli $I = J t + A(1-t)$, $t = e^{-\beta d}$, A = 1 olduğundan $|\partial I/\partial \beta| = d\,t\,|J-A|$'dır. Harita, üretimde kullanılan derinlik $d$ (m), β ve açık görüntü $J$ ∈ [0, 1] ile 640 × 480 çözünürlükte, RGB kanalları üzerinden ortalanarak hesaplanır. Sonra alan ortalamasıyla 224 × 224'e ve karşılaştırılacak ızgaraya indirilir. Bu haritaya $S$ denir. (4) **CA ağırlıkları:** CA modülündeki satır ağırlıkları $a_h$ ([C, H]) ve sütun ağırlıkları $a_w$ ([C, W]), kanallar üzerinden ortalanır. Izgara: B-VGG16+CA@L için 14, P3 için 28. Kapı katsayısı γ ayrıca raporlanır. (5) **Grad-CAM (Selvaraju ve ark., 2017):** Hedef, tahmin edilen görüş mesafesidir (regresyon çıktısı). Katman, başlıktan önceki son evrişim çıktısıdır: VGG16'da son ReLU (14 × 14; L yerleşiminde kapı çıktısı), ResNet50'de `layer4` çıkışı (7 × 7). Birincil harita standart ReLU(Σ α_k A_k)'dir. İkincil olarak, regresyonda iki yönün de bilgi taşıdığı için |Σ α_k A_k| de raporlanır. (6) **Karşılaştırmalar (görüntü başına Spearman ρ):** (a) CA satır ağırlıkları ile $S$'nin aynı ızgaradaki satır profili; (b) CA sütun ağırlıkları ile $S$'nin sütun profili (ikincil); (c) Grad-CAM ile aynı ızgaraya indirilmiş $S$ (tüm hücreler). Özet: 672 görüntüde ortalama ve medyan ρ, ayrıca görüş düzeyine göre. Bir harita sabitse o görüntünün ρ'su tanımsız sayılır ve sayısı raporlanır. (7) **Satır silme ve ekleme:** Satırlar 224 piksellik girdi satırlarıdır; %20'si = 45 satır. Bir sıralamaya göre ilk 45 satır seçilir. Silmede bu satırlar 0 ile doldurulur (normalizasyondan sonra 0 = ImageNet ortalama rengi). Eklemede yalnızca bu satırlar korunur, geri kalan her şey 0 yapılır. Sıralamalar: (i) modelin CA satır ağırlıkları (yalnızca CA modelleri); (ii) modelin Grad-CAM satır profili (satır ortalaması); (iii) fiziksel $S$'nin satır profili; (iv) rastgele (her görüntü için 20 çekiliş, `numpy.random.default_rng(42)`, sonuç çekilişlerin ortalaması). Izgara profilleri 224 satıra doğrusal enterpolasyonla taşınır; eşitlikte küçük satır numarası önce gelir. Raporlanan: özgün MAE, her sıralama için silme ve ekleme MAE'si, ve (i)–(iii)'ün rastgeleye göre farkı. (8) **Model rastgeleleştirme sağlamlık testi (Adebayo ve ark., 2018):** (1) Başlık ve attention modülü eğitimdeki varsayılan başlatmayla (seed 0) yeniden başlatılır; (2) ayrıca son evrişim aşaması (VGG16 Blok 5 / ResNet50 `layer4`) da yeniden başlatılır. Her adımda Grad-CAM ve (CA modellerinde) satır ağırlıkları, özgünleriyle görüntü başına Spearman ρ ile karşılaştırılır. Rastgele modelin haritalarının $S$ ile ρ'su, (6)'daki değerler için referans olarak verilir. (9) **Gökyüzü maskeleme:** "Gökyüzü", derinlik haritasının üst sınırındaki piksellerdir (FRIDA 1 000 m, FRIDA2 500 m). Bu bölge gökyüzünü ve sınırın ötesindeki uzak alanları birlikte içerir; görüntü başına payı %3–54'tür. Maske 224 × 224'e alan oranı ≥ 0,5 ile indirilir ve bu pikseller 0 ile doldurulur. Raporlanan: MAE değişimi, ortalama mutlak tahmin kayması ve özgün Grad-CAM kütlesinin maske içindeki payı. (10) **Belirsizlik:** Ortalamalar ve farklar için %95 GA, 70 CV grubu üzerinden küme bootstrap'ıyla hesaplanır (10 000 tekrar, seed 42). Hipotez testi ve anlamlılık etiketi yoktur. Sonuçlar nedensel açıklama olarak sunulmaz ve hiçbir seçimi değiştirmez. (11) **Çıktılar:** `results/cv/attention/` (toplu JSON ve CSV commit edilir; görüntü bazlı değerler ve örnek görsel paneller commit edilmez, çünkü FRIDA görüntüleri yalnızca araştırma amaçlı kullanılabilir) ve `docs/reports/cv_attention.md`. | Protokol bu bölümde fiziksel haritanın hesabını, Grad-CAM katmanını ve hedefini, seed birleştirmeyi, silme/ekleme ve rastgeleleştirme ayrıntılarını ve gökyüzünün tanımını belirtmiyordu. Bunları hesaplamadan önce sabitlemek. | **Kısmen.** Bölüm 6, 8, 3.4, 8.5, 9.1 ve 9.2 sonuçları biliniyordu. Koşu özetlerinde kapı katsayısı γ yazılıydı, ancak toplu olarak incelenmedi. Bu üç modelin hiçbiri için attention ağırlığı, Grad-CAM, silme/ekleme veya maskeleme sonucu hesaplanmadı. Yalnızca derinlik haritalarının üst sınırı ve doygun piksel payı (%3–54) incelendi. |
| 11.12.2026 | **Uygulama netleştirmesi, Bölüm 9.4 (karmaşıklık, `src/evaluation/cv_complexity.py`):** (1) **Kapsam:** 47 adayın tamamı. (2) **Hazır değerler:** Toplam ve eğitilebilir parametre sayısı, CV dışı MAE (`oof_mae_m`) ve en iyi epoch medyanı (18 koşu) `results/cv/analysis/candidates.csv` dosyasından alınır. Bu değerler Bölüm 6'da hesaplanmıştı; parametre sayıları betikte modeller yeniden kurularak denetlenir. (3) **Çıkarım süresi:** Aday modelin tamamı (ImageNet omurgası + attention + başlık, `CandidateModel.forward`), aynı GPU'da (NVIDIA GeForce GTX 1650) ölçülür. Ayarlar: fp32, `eval()`, `torch.no_grad()`, `cudnn.benchmark = False`, batch 1, girdi 224 × 224. Girdi, ImageNet normalizasyonundan geçmiş tek bir sabit sentetik görüntüdür (`data/generated/labels.csv`'deki ilk görüntü); görüntü okuma ve ön işleme süreye dahil değildir. Her ölçümde `torch.cuda.synchronize()` önce ve sonra çağrılır ve `time.perf_counter` kullanılır. Ağırlıklar ölçümü etkilemediği için her aday rastgele başlatılmış başlıkla kurulur. Ölçüm iki turda yapılır: 1. tur aday listesi sırasıyla, 2. tur ters sırayla; her turda her aday için 20 ısınma ve 200 ölçüm. Raporlanan: 400 ölçümün ortalaması, medyanı ve p95'i (ms), ayrıca iki turun ortalamaları arasındaki fark (kararlılık denetimi). Ölçüm sırasında GPU'da başka iş çalışmaz. (4) **Pareto cepheleri:** MAE–toplam parametre ve MAE–GPU ortalama süre için ayrı ayrı. Bir aday, MAE'de ve maliyette en az biri kesin daha iyi olmak üzere hiçbiri daha kötü olmayan başka bir aday varsa elenir. MAE ayrıca MOR ölçeğinde verilir (× 0,7658). (5) **Pratik öneri (Bölüm 7'deki "eşdeğer en iyiler kümesi" için):** En iyiler kümesinde (`cv_analysis.json`, `best_set`, 14 aday) GPU ortalama süresi en düşük aday önerilir. En düşük süreye %5'ten yakın adaylar varsa bunlar arasında toplam parametresi en az olan seçilir. Öneri, W'yi (P5), makale modelini (P7) veya hiçbir seçimi değiştirmez; yalnızca pratik kullanım için betimleyici bir öneridir. (6) **Çıktılar:** `results/cv/complexity/` (`timing.csv`, `complexity.csv`, `analysis.json`) ve Pareto grafiği `figures/cv_complexity_pareto.png` (veri seti görüntüsü içermez); rapor `docs/reports/cv_complexity.md`. Hepsi commit edilir. | Protokol ölçüm ayrıntılarını (zamanlama yöntemi, girdi, tur sayısı), Pareto tanımını ve Bölüm 7'deki pratik önerinin kuralını belirtmiyordu. Bunları ölçümden önce sabitlemek. | **Kısmen.** Bölüm 6 sonuçları (MAE, parametre sayıları, en iyi epoch medyanları ve en iyiler kümesi) biliniyordu; pratik öneri kuralı bu bilgiyle yazıldı. Hiçbir çıkarım süresi henüz ölçülmedi. |
| 12.12.2026 | **Ek analiz, Bölüm 9.4 (süre ölçümünün kararlılığı, `src/evaluation/cv_complexity.py`):** Birincil ölçümde (f7cbbfc) çoğu ResNet adayının 2. turda yaklaşık iki kat hızlı ölçüldüğü görüldü. Bu ek ölçüm, bu kararsızlığı betimlemek için yapılır. **Birincil ölçüm, Pareto cepheleri ve pratik öneri (B-VGG11) bu ölçümün sonucundan bağımsız olarak değişmez**; `timing.csv`, `complexity.csv` ve `analysis.json` yeniden yazılmaz. (1) **Kapsam ve ortak ayarlar:** 47 adayın tamamı. Ayarlar birincil ölçümle aynı: aynı GPU (NVIDIA GeForce GTX 1650), fp32, `eval()`, `torch.no_grad()`, `cudnn.benchmark = False`, 224 × 224, aynı sabit görüntü; ön işleme dahil değil; her ölçümün önünde ve arkasında `torch.cuda.synchronize()`, `time.perf_counter`. Ölçüm sırasında GPU'da başka iş çalışmaz. (2) **Batch 1, karışık sıra:** 5 tur. Her turda adaylar yeni bir rastgele sıraya konur (`numpy.random.default_rng(42)`, tur başına bir permütasyon; sıralar kaydedilir). Her turda her aday yeniden kurulur; 20 ısınma ve 100 ölçüm yapılır. Aday başına raporlanan: 500 ölçümün medyanı, tur ortalamalarının medyanı, en küçüğü ve en büyüğü, tur ortalamalarının değişim katsayısı (SS / ortalama). Değişim katsayısı ≤ %10 olan aday "kararlı" diye etiketlenir (betimleyici etiket). (3) **Batch 32, verim:** Aynı görüntünün 32 kopyası. 2 tur (1. tur aday listesi sırasıyla, 2. tur ters sırayla); her turda her aday için 5 ısınma ve 30 ölçülen batch. Raporlanan: görüntü/saniye (32 / batch süresi) için 60 batch'in medyanı ve iki turun medyanları arasındaki fark (%). Bellek yetmezse aday "ölçülemedi" diye raporlanır; batch küçültülmez. (4) **Raporlama:** Ek ölçüm, `docs/reports/cv_complexity.md` dosyasına ayrı bir "Ek kararlılık ölçümü" bölümü olarak eklenir. Bölüm şunları içerir: aile bazında kararlı aday sayısı; batch 1 medyan süresinin birincil ölçümün ortalamasıyla karşılaştırılması; batch 32 verim sıralaması. Ek ölçüm sonucuyla yeni bir Pareto cephesi veya yeni bir öneri üretilmez. (5) **Çıktılar:** `results/cv/complexity/supplementary/` altında `interleaved.csv` (her ölçüm), `round_orders.json`, `throughput.csv` (her batch), `analysis.json`, `meta.json`. Hepsi commit edilir. | Birincil ölçümde ResNet adaylarının iki tur arasındaki farkı medyan %48'e ulaştı. Bu fark, ResNet sürelerini makalede kesin bir sayı olarak vermeyi engelliyor. Kararsızlığın sıradan mı, işlemci yükünden mi kaynaklandığını betimlemek ve GPU'ya bağlı, kararlı bir hız karşılaştırması (batch 32) eklemek. | **Evet.** Birincil ölçümün tüm sonuçları, kararsızlık dahil, biliniyordu ve bu ek ölçüm o yüzden eklendi. Bu nedenle ek ölçüm yalnızca betimleyicidir ve hiçbir birincil sonucu, cepheyi veya öneriyi değiştirmez. Ek ölçümün hiçbir süresi henüz ölçülmedi. |
| 13.12.2026 | **Uygulama netleştirmesi ve yorum kuralı, Bölüm 9.2'nin FROSI kısmı (`src/evaluation/cv_frosi.py`):** (1) **Veri:** `data/raw/frosi/FROSI.zip` içindeki `Fog/<düzey>/` altındaki 3 528 sisli görüntü: 168 sahne konumu × 3 işaret türü (`pieton`, `stop`, `vitesse`) × 7 sis düzeyi (50, 100, 150, 200, 250, 300, 400 m). Sissiz `Orig/` görüntüleri ve `Mask/` dosyaları kullanılmaz. FROSI eğitimde, seçimde veya ayarlamada kullanılmaz. (2) **Ön işleme:** Eğitimdekiyle aynı: RGB, 224 × 224'e yeniden boyutlandırma, ImageNet normalizasyonu. FROSI görüntüleri 1 400 × 600 (en-boy oranı 2.33, FRIDA'da 1.33) olduğu için yatay sıkıştırma daha güçlüdür; kırpma veya başka bir ön işleme denenmez, bu fark raporda sınırlılık olarak yazılır. (3) **Modeller:** (a) Protokolün adını verdiği iki model: makale modeli **P7, seed 123** (FVEI'de eğitilmiş, `results/fvei/finalists/P7/seed_123/best.pth`) ve **B-VGG16, seed 123** (FVEI finalisti; Bölüm 8.3'teki dağıtım tohumu kuralıyla, yani en düşük doğrulama MAE'siyle seçilen seed). (b) Aynı iki mimarinin sentetik birincil CV modelleri: P7 ve B-VGG16, her biri 6 kat × 3 seed = 18 checkpoint'in tahmin ortalaması (`results/cv/primary_checkpoints/`). FROSI hiçbir katta kullanılmadığı için kat ataması gerekmez; her checkpoint önce kendi sentetik test tahminlerini yeniden üretir (tolerans 0.01 m, Bölüm 9.1'deki gibi). (c) Başvuru: TÜBİTAK modeli `vgg16_fvei_block5_best.pth`. Başka model eklenmez. (4) **Birincil ölçü (ölçekten bağımsız):** Model başına tüm 3 528 görüntüde tahmin ile sis düzeyi arasındaki Spearman ρ; %95 GA, 168 sahne konumu üzerinden küme bootstrap'iyle (10 000 tekrar, seed 42). (5) **İkincil ölçüler:** (i) Dizi içi sıralama: 504 sissiz görüntünün her biri için 7 düzeyli dizide tahmin–düzey Spearman ρ'su; ortalaması (konum kümesi bootstrap GA) ve tahminleri 7 düzeyde kesin artan dizilerin oranı. (ii) Düzey başına medyan tahmin ve çeyrekler arası aralık. (iii) MAE ve ortalama işaretli hata (tahmin − hedef), konum kümesi bootstrap GA ile, toplam ve düzey başına, **iki ölçekte**: Ölçek A, düzey projenin %2 kontrast ölçeğindedir (hedef = düzey); Ölçek B, düzey %5 kontrast eşiğine (MOR, V = 3/k) dayanır (hedef = düzey × ln 0.02 / ln 0.05 = düzey × 1.3058). FVEI'de eğitilmiş modellerin çıktısı FVEI etiket ölçeğindedir ve bu ölçeğin kontrast eşiği de bilinmemektedir; bu modeller için de MAE iki ölçekte verilir ve raporda bu ek belirsizlik yazılır. (6) **Ölçek etiketi:** Gruyer veya Tarel 18.12.2026 sonuna kadar yazılı olarak FROSI düzeylerinin kontrast eşiğini bildirirse, bildirilen ölçek "birincil", diğeri "duyarlılık" diye etiketlenir. Yanıt gelmezse iki ölçek eşit ağırlıkta raporlanır ve makalede belirsizlik açıkça yazılır; 18.12.2026'dan sonra gelen bir yanıt raporda yalnızca not olarak eklenir. Etiket yalnızca yanıtın içeriğine bağlıdır; sayılar her iki durumda aynıdır ve yeniden hesaplanmaz. (7) **Zamanlama:** Hesaplama bu satır ve betik commit edildikten sonra, yanıtı beklemeden bir kez yapılır (`infer` çıktısı varsa betik çalışmaz). (8) **Çıktılar:** `results/cv/external/frosi/` altında `verification.json`, `analysis.json`, `summary.csv`, `levels.csv` (commit edilir) ve görüntü bazlı `predictions.csv` (FROSI kullanım koşulları netleşmediği için commit edilmez). Rapor: `docs/reports/cv_frosi.md`. Sonuçlar betimleyicidir; hiçbir seçimi, makale modelini veya TÜBİTAK modelini değiştirmez. | Bölüm 9.2 FROSI için yalnızca "makale modeli ve B-VGG16 ile dış test" diyor; modellerin hangi sürümü, ölçüler ve FROSI düzeylerinin ölçeği tanımlı değil. Veri sahibine 07.11, 02.12 ve 12.12.2026'da sorulan kontrast eşiği sorusu yanıtsız. Ölçekten bağımsız ρ'yu birincil yapmak ve MAE'yi iki ölçekte önceden sabitlemek, sonuçlara göre ölçek seçme olasılığını ortadan kaldırır. Sentetik CV modelleri, FROSI gibi sentetik bir veride FVEI ince ayarının etkisinden bağımsız bir karşılaştırma sağlar. | **Hayır.** Hiçbir model FROSI'de çalıştırılmadı; yalnızca arşivin yapısı (dosya sayıları, düzeyler, görüntü boyutu) incelendi. |
