# Transfer Öğrenme ile Sisli Görüntülerden Görüş Mesafesi Tahmini

TÜBİTAK 2209-A kapsamında yürütülen bu araştırma projesi, sisli hava koşullarında görüntü tabanlı **sürekli görüş mesafesi tahmini** için transfer öğrenme tabanlı CNN mimarilerini incelemektedir.

> **Proje durumu: Temel araştırma ve yazılım geliştirme tamamlandı.**

Çalışma kapsamında VGG16 ve ResNet50 mimarileri karşılaştırılmış, CBAM ve SE attention mekanizmaları değerlendirilmiş, seçilen VGG16 modeli gerçek dünya FVEI verisi üzerinde fine-tune edilmiş ve validation ile seçilen nihai model bağımsız held-out test setinde değerlendirilmiştir.

Nihai model Flask tabanlı web prototipine entegre edilmiştir.

> **Genişletilmiş çalışma (Kasım–Aralık 2026):** 47 aday ve 846 koşuluk ön kayıtlı bir karşılaştırma yapıldı. Özet için [Genişletilmiş Çalışma](#genişletilmiş-çalışma-kasımaralık-2026) bölümüne bakın. TÜBİTAK modeli değişmedi.

---

# TÜBİTAK 2209-A Araştırma Projesi

## Proje Başlığı

> **Transfer Öğrenme Temelli CNN Mimarilerinin Görüş Mesafesi Tahmininde Karşılaştırmalı Analizi**

## Proje Durumu

**Teknik geliştirme tamamlandı.**

Tamamlanan ana aşamalar:

- FRIDA / FRIDA2 veri hazırlama
- VGG16 temel modeli
- ResNet50 temel modeli
- Temel modellerin karşılaştırılması
- CBAM attention
- SE attention
- CIDET yardımcı gerçek dünya deneyleri
- Benchmark-Visibility stres testi
- FVEI veri seti denetimi
- FVEI benzerlik taraması
- Tekrarlanabilir FVEI bölmesi
- FVEI fine-tuning
- Validation tabanlı checkpoint seçimi
- Kilitli held-out FVEI testi
- Seviye bazlı hata analizi
- Flask API
- Web arayüzü
- Checkpoint'ten bağımsız otomatik API testleri
- Gerçek checkpoint ile uçtan uca çıkarım testi
- Nihai sonuç tabloları
- Nihai sonuç grafikleri
- Araştırma günlüğü
- Haftalık ilerleme dokümantasyonu
- Nihai sonuç özeti
- TÜBİTAK sonuç raporu taslakları
- Depo genelinde kalite kontrolü

Proje şu anda **nihai raporlama, danışman kontrolü ve yayın hazırlığı** aşamasındadır.

---

# Nihai Model

Gerçek dünya çıkarımı için nihai model:

> **VGG16 FVEI Block5 Fine-Tuned**

Checkpoint:

```text
vgg16_fvei_block5_best.pth
```

Seçilen epoch:

**12**

## Nihai FVEI Sonuçları

| Metrik | Sonuç |
|---|---:|
| Validation MAE | **26.4428 m** |
| Held-out Test MAE | **25.1347 m** |
| Held-out Test RMSE | **38.4440 m** |
| Held-out Test R² | **0.894442** |
| Held-out Test Bias | **+3.4534 m** |
| Test örnek sayısı | **482** |

Held-out test bölmesi checkpoint seçiminde veya hiperparametre ayarında kullanılmamıştır.

Nihai test sonuçları görüldükten sonra modelde ek bir ayar yapılmamıştır.

---

# Araştırma Hedefleri

Projenin ana hedefleri şunlardı:

1. Sisli görüntülerden sürekli görüş mesafesini tahmin etmek.
2. VGG16 ve ResNet50 mimarilerini transfer öğrenme ile uyarlamak.
3. Mimarileri MAE ile karşılaştırmak.
4. Seçilen temel model üzerinde attention mekanizmalarını değerlendirmek.
5. Sentetikten gerçeğe alan kaymasını incelemek.
6. Seçilen modeli gerçek dünya verisiyle fine-tune etmek.
7. Nihai modeli bağımsız bir held-out test setinde değerlendirmek.
8. Nihai modeli çalışan bir Flask prototipine entegre etmek.

Birincil model seçim metriği:

> **Ortalama Mutlak Hata — MAE**

---

# Araştırma Akışı

```text
FRIDA / FRIDA2
        ↓
Sentetik veri seti hazırlama
        ↓
Sahne bazlı bölme
        ↓
VGG16 temel modeli
        ↓
ResNet50 temel modeli
        ↓
Temel modellerin karşılaştırılması
        ↓
Seçilen sentetik temel model: VGG16
        ↓
CBAM attention
        ↓
SE attention
        ↓
VGG16 temel modeli korundu
        ↓
CIDET / Benchmark yardımcı deneyleri
        ↓
FVEI veri seti denetimi
        ↓
FVEI benzerlik taraması
        ↓
FVEI eğitim / doğrulama / kilitli test bölmesi
        ↓
VGG16 Block5 + regresyon başlığı fine-tuning
        ↓
Validation tabanlı checkpoint seçimi
        ↓
Kilitli FVEI nihai testi
        ↓
Nihai FVEI modeli
        ↓
Flask çıkarım prototipi
```

---

# 1. Sentetik Veri Seti — FRIDA / FRIDA2

Kontrollü mimari karşılaştırması, FRIDA ve FRIDA2'den türetilen sentetik sisli görüntülerle yapılmıştır.

| Özellik | Değer |
|---|---:|
| FRIDA temel sahne sayısı | 18 |
| FRIDA2 temel sahne sayısı | 66 |
| Toplam sahne | 84 |
| Görüş mesafesi seviyesi | 8 |
| Toplam görüntü | 672 |

Görüş mesafesi seviyeleri:

**50, 80, 100, 150, 200, 300, 500 ve 800 metre**

Aynı sahnenin farklı sis varyantlarının farklı veri bölmelerine düşme riskini azaltmak için **sahne bazlı bölme** kullanılmıştır.

## Sentetik Bölme

| Bölme | Görüntü |
|---|---:|
| Eğitim | 464 |
| Doğrulama | 96 |
| Test | 112 |

Rastgele seed:

**42**

---

# 2. VGG16 ve ResNet50

ImageNet ile ön eğitilmiş VGG16 ve ResNet50 mimarileri sürekli görüş mesafesi regresyonuna uyarlanmıştır.

## Temel Model Sonuçları

| Model | En iyi Validation MAE | Test MAE |
|---|---:|---:|
| **VGG16** | **69.9705 m** | **66.7227 m** |
| ResNet50 | 121.8414 m | 124.6181 m |

Mevcut FRIDA/FRIDA2 deney yapılandırmasında held-out test MAE'si daha düşük olan model VGG16'dır.

Seçilen sentetik temel model:

> **VGG16**

Başlangıçtaki araştırma hipotezi, residual mimarisi nedeniyle ResNet50'nin daha düşük hata vereceğini öngörüyordu. Mevcut veri seti ve eğitim yapılandırmasında deney sonuçları bu hipotezi **desteklememiştir**.

Bu sonuç, VGG16'nın ResNet50'den genel olarak üstün olduğu şeklinde yorumlanmamalıdır.

---

# 3. Attention Deneyleri

Seçilen VGG16 temel modeli üzerinde iki attention yaklaşımı değerlendirilmiştir:

- **CBAM — Convolutional Block Attention Module**
- **SE — Squeeze-and-Excitation**

## Sentetik Test Sonuçları

| Model | Validation MAE | Test MAE |
|---|---:|---:|
| **VGG16 temel model** | 69.9705 m | **66.7227 m** |
| VGG16 + CBAM | **69.3274 m** | 67.6214 m |
| VGG16 + SE | 70.6083 m | 72.4412 m |
| ResNet50 temel model | 121.8414 m | 124.6181 m |

CBAM validation MAE'sini az miktarda düşürmüş, ancak held-out sentetik test MAE'sini iyileştirmemiştir.

SE de temel model sonucunu iyileştirmemiştir.

Bu nedenle gerçek dünya uyarlamasının başlangıç noktası olarak orijinal VGG16 temel model checkpoint'i korunmuştur.

---

# 4. Sentetik Model Karşılaştırma Grafiği

![Sentetik model karşılaştırması](figures/synthetic_model_test_mae_comparison.png)

---

# 5. Yardımcı Gerçek Dünya Deneyleri

Nihai FVEI iş akışı kullanılabilir hale gelmeden önce CIDET ve Benchmark-Visibility yardımcı gerçek dünya deneyleri olarak kullanılmıştır.

Bu deneyler, sentetikten gerçeğe alan kayması ve veri setleri arası hedef aralığı duyarlılığı hakkında yararlı kanıt sağladıkları için korunmuştur.

Nihai FVEI checkpoint'inin seçiminde **kullanılmamışlardır**.

## CIDET Zero-Shot Değerlendirmesi

Sentetik VGG16 zero-shot MAE:

> **2258.8934 m**

Bu sonuç, sentetik eğitim düzeni ile CIDET arasında belirgin bir alan ve hedef aralığı kayması olduğunu göstermiştir.

## CIDET Fine-Tuning

| Strateji | Validation MAE |
|---|---:|
| Yalnızca başlık + L1 | 446.5714 m |
| Block5 + L1 | 326.6640 m |
| Block5 + dengeli örnekleme + L1 | 334.9808 m |
| Block5 + Huber | **324.1948 m** |

---

# 6. Benchmark-Visibility Stres Testi

CIDET geliştirme modeli, ek uyarlama yapılmadan Benchmark-Visibility üzerinde de değerlendirilmiştir.

| Metrik | Sonuç |
|---|---:|
| MAE | 11314.7801 m |
| RMSE | 13148.0802 m |
| Ortalama işaretli hata | -11310.9893 m |
| Pearson korelasyonu | 0.585183 |
| Tahmin aralığı | 97.43–1308.30 m |
| Hedef aralığı | 112–20000 m |

Deney, çok daha geniş bir hedef aralığında tahmin aralığının belirgin biçimde sıkıştığını ve sistematik olarak düşük tahmin yapıldığını göstermiştir.

Bu olumsuz sonuç, veri setleri arası genelleme bulgusu olarak korunmuş ve nihai FVEI modelinin ayarında kullanılmamıştır.

---

# 7. FVEI Veri Seti Denetimi

FVEI'ye erişim sağlandıktan sonra orijinal ZIP arşivi için özel bir denetim ve hazırlık hattı geliştirilmiştir.

Kaynak ZIP SHA256:

```text
07a04256b5e7df5319549e9546cf91da47817d978f52a36b6b53f6e43f36154d
```

## Denetim Özeti

| Kategori | Örnek |
|---|---:|
| Korunan | 4109 |
| Kesin etiketli | 3209 |
| Seviye 4 / 500 m analiz grubu | 900 |
| Reddedilen çelişkili kopyalar | 229 |
| Seviye aralığı dışında olduğu için reddedilen | 32 |
| Çıkarılan özdeş görüntüler | 130 |

## Kesin Etiket Dağılımı

| Seviye | Örnek | Gözlenen aralık |
|---|---:|---:|
| Seviye 0 | 785 | 12–49 m |
| Seviye 1 | 846 | 51–99 m |
| Seviye 2 | 793 | 101–199 m |
| Seviye 3 | 785 | 201–499 m |

500 m etiketi taşıyan 900 görüntü, kesin etiketli regresyon metriklerinden ayrı tutulmuştur.

> **Yöntemsel not:** 500 m grubunun tam olarak üst sınır/sansürlü değer mi olduğu, yayından önce resmî veri seti dokümantasyonundan bağımsız olarak doğrulanmalıdır.

---

# 8. FVEI Bölme Stratejisi

Kesin etiketli örnekler görüş seviyesine göre tabakalı olarak bölünmüştür.

Başlangıç hedef oranları:

```text
Eğitim      %70
Doğrulama   %15
Test        %15
```

Rastgele seed:

**42**

Eğitim öncesi yapılan sıkı bölmeler arası benzerlik taraması, doğrulama tarafında iki şüpheli örnek belirlemiştir:

Bu iki doğrulama örneği çıkarılmıştır. Dosya adları, FVEI veri sahibinin isteği üzerine (07.12.2026) yayınlanmaz; `src/data/split_fvei.py` bu iki dosyayı yol adlarının SHA-256 özetiyle tanır.

Test bölmesi değiştirilmemiştir.

## Nihai FVEI Bölmesi

| Bölme | Örnek |
|---|---:|
| Eğitim | 2245 |
| Doğrulama | 480 |
| Kilitli test | 482 |
| Benzerlik nedeniyle çıkarılan | 2 |
| Seviye 4 / 500 m analizi | 900 |

## Kesin Etiketli Seviye Dağılımı

| Bölme | Seviye 0 | Seviye 1 | Seviye 2 | Seviye 3 |
|---|---:|---:|---:|---:|
| Eğitim | 549 | 592 | 555 | 549 |
| Doğrulama | 117 | 126 | 119 | 118 |
| Test | 118 | 127 | 119 | 118 |

Mevcut FVEI hattında güvenilir sahne/kamera kimlikleri bulunmamaktadır.

Bu nedenle benzerlik taramasından sonra bile örnekler arasında kalan bağımlılık tamamen dışlanamaz.

---

# 9. FVEI Fine-Tuning

Başlangıç checkpoint'i:

```text
vgg16_baseline_best.pth
```

Fine-tuning stratejisi:

```text
VGG16 Blok 1–4     → Dondurulmuş
VGG16 Blok 5       → Eğitilebilir
Regresyon başlığı  → Eğitilebilir
```

## Eğitim Yapılandırması

| Parametre | Değer |
|---|---:|
| Epoch | 20 |
| Batch size | 16 |
| Blok 5 öğrenme oranı | 1e-5 |
| Regresyon başlığı öğrenme oranı | 1e-4 |
| Weight decay | 1e-5 |
| Kayıp | L1Loss / MAE |
| Rastgele seed | 42 |

Eğitilebilir parametreler:

| Parametre grubu | Sayı |
|---|---:|
| Blok 5 | 7,079,424 |
| Regresyon başlığı | 12,911,361 |

Geliştirme sırasında yalnızca eğitim ve doğrulama bölmeleri kullanılmıştır.

Kilitli test bölmesi eğitim hattının erişimine kapalı tutulmuştur.

---

# 10. FVEI Model Seçimi

Checkpoint, validation MAE'si kullanılarak seçilmiştir.

| Metrik | Sonuç |
|---|---:|
| En iyi epoch | **12** |
| En iyi validation MAE | **26.4428 m** |

Nihai checkpoint:

```text
vgg16_fvei_block5_best.pth
```

Eğitim MAE'si 12. epoch'tan sonra düşmeye devam ederken validation MAE'sinde kalıcı bir iyileşme görülmemiştir.

Bu davranış, validation ile seçilen checkpoint'ten sonra hafif bir aşırı öğrenme ile tutarlıdır.

## Fine-Tuning Eğrisi

![FVEI fine-tuning eğrisi](figures/fvei_finetuning_mae_curve.png)

---

# 11. Kilitli FVEI Test Değerlendirmesi

Checkpoint seçimi tamamlandıktan sonra, validation ile seçilen 12. epoch checkpoint'i daha önce hiç kullanılmamış 482 görüntülük kesin etiketli test bölmesinde değerlendirilmiştir.

## Nihai Test Sonuçları

| Metrik | Sonuç |
|---|---:|
| Test örnek sayısı | 482 |
| **MAE** | **25.1347 m** |
| **RMSE** | **38.4440 m** |
| **R²** | **0.894442** |
| Bias / ortalama işaretli hata | **+3.4534 m** |

Validation MAE:

> **26.4428 m**

Held-out test MAE:

> **25.1347 m**

Kilitli test sonuçları görüldükten sonra checkpoint seçimi, hiperparametre ayarı veya eğitim stratejisi değişikliği yapılmamıştır.

---

# 12. Seviye Bazlı FVEI Test Sonuçları

| Seviye | N | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| Seviye 0 | 118 | 11.1879 m | 14.2664 m | +7.5328 m |
| Seviye 1 | 127 | 12.5699 m | 15.7690 m | -3.7466 m |
| Seviye 2 | 119 | 21.8013 m | 29.4082 m | +8.4794 m |
| Seviye 3 | 118 | 55.9664 m | 68.5106 m | +2.0548 m |

Mevcut held-out FVEI testinde en yüksek MAE ve RMSE Seviye 3'te görülmüştür.

Seviye 3'teki bias'ın MAE ve RMSE'ye göre görece küçük olması, büyük hatanın yalnızca tek yönlü sistematik bir kaymayla açıklanamayacağını düşündürmektedir.

## Seviye Bazlı Hata Grafiği

![FVEI seviye bazlı hata karşılaştırması](figures/fvei_levelwise_error_comparison.png)

---

# 13. Seviye 4 / 500 m Ayrı Analizi

Bu gruptaki 900 örnek, kesin etiketli MAE, RMSE ve R² hesaplarından ayrı olarak değerlendirilmiştir.

| Metrik | Sonuç |
|---|---:|
| Örnek | 900 |
| Ortalama tahmin | 563.4542 m |
| Medyan tahmin | 559.8888 m |
| 500 m ve üzeri tahminler | 840 / 900 |
| 500 m ve üzeri oranı | %93.33 |
| 500 m altındaki ortalama açık | 1.6444 m |

Bu değerler ayrı raporlanmıştır ve standart kesin etiketli regresyon metrikleri olarak yorumlanmamalıdır.

---

# 14. Flask Web Prototipi

Nihai FVEI checkpoint'i Flask tabanlı bir araştırma prototipine entegre edilmiştir.

## Nihai Çıkarım Modeli

```text
VGG16 FVEI Block5 Fine-Tuned
```

## API Uç Noktaları

```text
GET  /
GET  /health
POST /predict
```

Web uygulaması şunları destekler:

- JPG / JPEG / PNG yükleme
- Görüntü önizleme
- Model çıkarımı
- Metre cinsinden görüş mesafesi tahmini
- REST tarzı tahmin uç noktası
- Sağlık kontrolü uç noktası

Örnek `/predict` yanıtı:

```json
{
  "visibility_m": 245.31,
  "unit": "m",
  "model": "VGG16 FVEI Block5 Fine-Tuned",
  "checkpoint_epoch": 12
}
```

Otomatik API testleri:

> **6 / 6 geçti**

Otomatik API test paketi checkpoint'ten bağımsızdır.

Gerçek nihai checkpoint ile yapılan ayrı bir yerel duman testi de aşağıdaki akışın tamamını başarıyla doğrulamıştır:

```text
yükleme
  ↓
görüntü çözme
  ↓
ön işleme
  ↓
VGG16 FVEI çıkarımı
  ↓
JSON yanıtı
```

---

# 15. Flask Prototipini Çalıştırma

Bir Python ortamı oluşturup etkinleştirin, ardından proje bağımlılıklarını kurun:

```bash
pip install -r requirements.txt
```

Eğitilmiş checkpoint bilerek Git ile izlenmemektedir.

Nihai checkpoint'i şu konuma yerleştirin:

```text
results/checkpoints/vgg16_fvei_block5_best.pth
```

Uygulamayı depo kökünden çalıştırın:

```bash
python -m src.api.app
```

Varsayılan yerel adres:

```text
http://127.0.0.1:5000
```

Sağlık kontrolü uç noktası:

```text
http://127.0.0.1:5000/health
```

---

# 16. Ön İşleme

Ortak çıkarım hattı:

```text
RGB dönüşümü
      ↓
224 × 224 yeniden boyutlandırma
      ↓
ToTensor
      ↓
ImageNet normalizasyonu
      ↓
VGG16
      ↓
Görüş mesafesi regresyonu
```

ImageNet normalizasyonu:

```text
Mean = [0.485, 0.456, 0.406]
Std  = [0.229, 0.224, 0.225]
```

---

# 17. Tekrarlanabilirlik

Birincil deney yapılandırması şunu kullanır:

> **Rastgele seed: 42**

Tekrarlanabilirlik önlemleri:

- sabit veri bölmeleri
- ortak ön işleme
- validation tabanlı checkpoint seçimi
- ayrı eğitim ve değerlendirme betikleri
- açık deney raporları
- desteklendiği yerlerde deterministik ayarlar

GPU eğitimi sırasında VGG16'nın kullandığı her CUDA işlemi için katı deterministik çalışma mümkün değildi.

Bu nedenle eğitim yardımcıları şunu kullanır:

```python
torch.use_deterministic_algorithms(
    True,
    warn_only=True,
)
```

Dolayısıyla GPU'da bit düzeyinde birebir aynı sonuç garanti edilmez.

---

# 18. Teknoloji Yığını

- Python
- PyTorch
- Torchvision
- Flask
- Pillow
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- HTML
- CSS
- JavaScript
- Pytest

---

# 19. Depo Yapısı

```text
.
├── data/
│   ├── generated/
│   ├── interim/
│   ├── processed/
│   ├── raw/
│   └── splits/
├── docs/
│   ├── literature/
│   ├── research_notes/
│   └── reports/
├── figures/
├── notebooks/
├── results/
├── src/
│   ├── api/
│   │   ├── static/
│   │   ├── templates/
│   │   ├── app.py
│   │   └── inference.py
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   └── training/
├── scripts/
│   └── sanitize_result_paths.py
├── tests/
├── .github/workflows/tests.yml
├── pytest.ini
├── README.md
└── requirements.txt
```

Veri setleri ve model checkpoint'leri bilerek Git takibinin dışında tutulmuştur. FVEI bölme manifesti ve görüntü bazlı altı FVEI tahmin CSV'si de yeniden dağıtım izni doğrulanana kadar yerelde tutulmaktadır. Toplu FVEI metrikleri, istatistik özetleri, eğitim geçmişleri ve grafikler, sentetik deney sonuçlarıyla birlikte yayımlanmıştır. Veri erişimi ve tekrar üretilebilirliğin kesin sınırları için bkz. [`docs/DATASETS.md`](docs/DATASETS.md).

Açık bir checkout'ta sentetik ve çoklu seed istatistikleri `python -m src.evaluation.statistical_analysis --no-figure --output-dir results/ci_statistics` komutuyla yeniden hesaplanabilir. Eksik FVEI tahmin dosyaları atlanır; bu komut ayrı bir dizine yazar ve yayımlanan tam raporu değiştirmez. FVEI bootstrap aralıklarını yeniden hesaplamak için orijinal özel tahmin CSV'leri gerekir. Aynı FVEI bölmesini elde etmek için de mevcut özel kilitli manifest gerekir; bu manifest yeniden üretilmemelidir.

---

# 20. Önemli Araştırma Dokümanları

## Nihai Proje Dokümanları

- [`final_results_summary.md`](docs/reports/final_results_summary.md)
- [`tubitak_final_report_draft.md`](docs/reports/tubitak_final_report_draft.md)
- [`tubitak_final_report_official_format.md`](docs/reports/tubitak_final_report_official_format.md)
- [`weekly_progress_log.md`](docs/reports/weekly_progress_log.md)

## Deney Raporları

- [`baseline_comparison.md`](docs/reports/baseline_comparison.md)
- [`attention_comparison.md`](docs/reports/attention_comparison.md)
- [`se_attention_comparison.md`](docs/reports/se_attention_comparison.md)
- [`fvei_real_world_evaluation.md`](docs/reports/fvei_real_world_evaluation.md)
- [`cidet_real_world_evaluation.md`](docs/reports/cidet_real_world_evaluation.md)
- [`benchmark_visibility_external_evaluation.md`](docs/reports/benchmark_visibility_external_evaluation.md)

## Genişletilmiş Çalışma Raporları

- [`cv_analysis.md`](docs/reports/cv_analysis.md)
- [`cv_reproducibility.md`](docs/reports/cv_reproducibility.md)
- [`cv_loeo.md`](docs/reports/cv_loeo.md)
- [`fvei_locked_test.md`](docs/reports/fvei_locked_test.md)
- [`fvei_grouped_cv.md`](docs/reports/fvei_grouped_cv.md)
- [`cv_frida_mor.md`](docs/reports/cv_frida_mor.md)
- [`cv_cidet.md`](docs/reports/cv_cidet.md)
- [`cv_frosi.md`](docs/reports/cv_frosi.md)
- [`cv_attention.md`](docs/reports/cv_attention.md)
- [`cv_complexity.md`](docs/reports/cv_complexity.md)

## İstatistik, Veri ve Tekrarlanabilirlik

- [`statistical_analysis.md`](docs/reports/statistical_analysis.md)
- [`DATASETS.md`](docs/DATASETS.md)
- [`REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)

## Araştırma Günlüğü

[`docs/research_notes/arastirma_gunlugu.md`](docs/research_notes/arastirma_gunlugu.md)

Nihai sonuç özeti ve TÜBİTAK rapor taslakları orijinal içeriklerini korumaktadır. Sonraki doğrulama deneyleri ve istatistiksel bulgular ayrı olarak [`docs/reports/statistical_analysis.md`](docs/reports/statistical_analysis.md) dosyasında ve aşağıdaki bölümlerde belgelenmiştir; bu taslakların gönderimden önce buna uygun editoryal güncellemeleri yapılmalıdır.

---

# İstatistiksel Analiz ve Doğrulama Deneyleri

Araştırma önerisi, hipotezi *istatistiksel olarak anlamlı* bir MAE farkı üzerinden kurmuştu. Bu artık kaydedilmiş tahminlerden, yeniden eğitim yapılmadan, [`src/evaluation/statistical_analysis.py`](src/evaluation/statistical_analysis.py) ile doğrudan sınanmaktadır. Tam rapor: [`docs/reports/statistical_analysis.md`](docs/reports/statistical_analysis.md).

Bir sahnenin 8 sis varyantı birbirinden bağımsız değildir. Bu nedenle sentetik test kümesinde (112 görüntü, 14 sahne) analiz birimi **sahnedir**: sahne düzeyinde Wilcoxon işaretli sıra testi, sahne düzeyinde küme bootstrap ile %95 güven aralığı ve Holm düzeltmesi.

| VGG16 temel modele karşı | MAE farkı [%95 GA] | VGG16'nın daha iyi olduğu sahne | Holm düzeltmeli p |
|---|---:|---:|---:|
| ResNet50 temel model | +57.90 m [48.84, 67.29] | 14 / 14 | 3.7 × 10⁻⁴ |
| VGG16 + CBAM | +0.90 m [−3.24, 5.39] | 8 / 14 | 0.76 |
| VGG16 + SE | +5.72 m [3.29, 7.95] | 13 / 14 | 0.0024 |

- VGG16 ile ResNet50 arasındaki fark istatistiksel olarak anlamlıdır, ancak hipotezin **tersi yönündedir**.
- CBAM istatistiksel olarak temel modelden ayırt edilemez.
- SE temel modelden anlamlı düzeyde kötüdür.
- FVEI kilitli test MAE: **25.13 m [23.12, 27.20]** (görüntü düzeyinde, seviyeye göre tabakalı bootstrap; sahne/kamera kimlikleri bulunmadığı için bu aralık biraz iyimser olabilir).

Yukarıdaki tablo orijinal seed 42 deneylerini açıklar. Genişletilmiş deneyler dondurulmuş [`model seçim protokolünü`](docs/MODEL_SELECTION_PROTOCOL.md) kullanır; komutlar ve kayıt kronolojisi [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) dosyasındadır.

| Doğrulama karşılaştırması | Test MAE (m) | Referansa göre fark [%95 GA] | Holm p / sonuç |
|---|---|---|---|
| **Birincil: VGG16 ve ResNet50, en fazla 200 epoch, patience 20, 5 seed** | VGG16 **53.87 ± 0.81**; ResNet50 **81.41 ± 1.94** | ResNet50 − VGG16: **+27.53 [7.94, 48.91] m** | **0.0419**; VGG16 5/5 seed'de daha iyi; yakınsama uyarısı aşağıda |
| Duyarlılık: iki mimari de 20 epoch, 5 seed | VGG16 63.99 ± 1.31; ResNet50 127.64 ± 3.71 | +63.65 [54.43, 72.84] m | 0.000366; ResNet50 hiçbir seed'de yakınsamadı |
| Duyarlılık: VGG16 20 epoch, ResNet50 50 epoch, 5 seed | VGG16 63.99 ± 1.31; ResNet50 86.29 ± 2.00 | +22.30 [11.75, 32.42] m | 0.00464; ResNet50 hiçbir seed'de yakınsamadı |
| Koşullu ResNet50 + CBAM / SE | Tam deneyler çalıştırılmadı | Tetikleme koşulu sağlanmadı | Mevcut VGG16 attention sonuçları geçerliliğini korur |
| FVEI: sentetikten gerçeğe ResNet50 ve nihai VGG16, seed 42 | ResNet50 27.48; VGG16 25.13 | +2.34 [0.62, 4.09] m | 0.0636; Holm düzeltmesinden sonra anlamlı fark yok |
| FVEI ablasyonu: ImageNet'ten gerçeğe VGG16 ve aşamalı nihai VGG16, seed 42 | ImageNet → gerçek 24.33; aşamalı 25.13 | −0.80 [−1.96, 0.38] m | 0.0700; sentetik aşamanın faydası gösterilemedi |

Birincil protokol kararının tam ifadesi **“VGG16 anlamlı düzeyde daha iyi (uyarı: tüm seed'ler bütçe içinde yakınsamadı)”** şeklindedir. VGG16 5/5 seed'de (58–96 epoch), ResNet50 ise 3/5 seed'de (132–179 epoch) erken durdu; ResNet50'nin 7 ve 123 seed'leri 200 epoch sınırına ulaştı. Bütçe artırılmadı. İstatistiksel koşullar kayıtlı bütçe içinde VGG16 lehinedir, ancak bu karşılaştırmada her ResNet50 seed'inin yakınsadığı gösterilmiş değildir. ResNet50'nin üstünlüğü hipotezi, bu sınırlamayla birlikte, bu deneyde ters yönde reddedilmiştir.

Sentetik değerler, sabit bir sahne bölmesinde beş eğitim seed'i üzerinden ortalama ± örneklem standart sapmasıdır. Güven aralıkları ve testler, eşleştirilmiş seed'ler üzerinden hatalar ortalandıktan sonra 14 sahneyi kullanır; yeni sahne bölmelerindeki performans hakkında bir sonuç vermez. Önceki sabit bütçeli sonuçlar kayıttan önce biliniyordu; bu nedenle yeni koşular bağımsız bir test kümesi tekrarı değildir. Gereken ResNet50 lehine kesin karar elde edilmediği için CBAM/SE tam eğitimleri atlanmıştır. Birincil karar ne "kısmi kanıt" ne de "anlamlı fark yok" olduğu için ikincil karmaşıklık karşılaştırması tetiklenmemiştir.

---

# Genişletilmiş Çalışma (Kasım–Aralık 2026)

TÜBİTAK projesi tamamlandıktan sonra, danışman geri bildirimleri üzerine ön kayıtlı bir genişletilmiş çalışma yapıldı. Amaç, makale için daha geniş ve daha sağlam bir model karşılaştırmasıdır: farklı derinlikler, attention mekanizmaları, attention yerleşimleri ve sahne gruplu çapraz doğrulama (CV).

- **Ön kayıt:** [`docs/EXTENDED_STUDY_PROTOCOL.md`](docs/EXTENDED_STUDY_PROTOCOL.md) (commit 2689959). Kurallar, eşikler ve aday listesi deneylerden önce commit edildi.
- **Uygulama ayrıntıları:** Her analizden önce protokolün 13. bölümüne ayrı bir satır olarak yazıldı ve commit edildi.
- **TÜBİTAK modeli değişmedi.** `vgg16_fvei_block5_best.pth`, TÜBİTAK proje modeli ve Flask prototipinin modeli olarak kalır. Makale için ayrı bir model, yalnızca FVEI doğrulama MAE'siyle seçildi.
- **Ölçek:** Sentetik metre değerleri, proje ölçeğindedir (%2 kontrast eşiği). MOR karşılığı için 0.7658 ile çarpılır.

## Tasarım

- **47 aday:**
  - Omurgalar: VGG11/13/16/19, GAP başlıklı VGG16 (B-VGG16G), ResNet-18/34/101 ve iki ImageNet ağırlık sürümüyle ResNet-50 (v1, v2).
  - Attention: SE, CBAM ve Coordinate Attention (CA). Geç katmanda ve (P1–P7 adaylarında) orta veya erken katmanda.
  - Omurgalar ImageNet ağırlıklarıyla dondurulur; yalnızca attention ve regresyon başlığı eğitilir.
- **Sentetik CV:** FRIDA/FRIDA2'nin 84 sahnesi, 70 sahne grubu, 6 dış kat × 3 seed. Toplam 47 × 6 × 3 = **846 koşu**.
- **Seçim:** Kazanan, iç doğrulama MAE'siyle seçildi. Seçim yönteminin hatası, iç içe CV ile yansız tahmin edildi.
- **FVEI aşaması:** Finalistler FVEI'de fine-tune edildi. Makale modeli FVEI doğrulama MAE'siyle seçildi ve **kilitli testten önce** commit edildi. Ardından tüm finalistler kilitli testte **bir kez** değerlendirildi.

## Sonuçlar

| Analiz | Ana sonuç | Rapor |
|---|---|---|
| Sentetik CV (Bölüm 6) | Sentetik kazanan **P5** (ResNet-50 + SE, orta katman): CV dışı MAE 51.05 m. İç içe seçim hatası **60.47 m** [49.69, 70.76]. En iyiler kümesi 14 aday. P5, B-VGG16'dan (62.99 m) ve B-R50v2'den (67.79 m) anlamlı düzeyde iyi. | [`cv_analysis.md`](docs/reports/cv_analysis.md) |
| Tekrarlanabilirlik | Birincil CV, checkpoint'ler kaydedilerek tekrarlandı: 846 / 846 koşuda doğrulama MAE'si ve en iyi epoch bire bir aynı. | [`cv_reproducibility.md`](docs/reports/cv_reproducibility.md) |
| Ortam-dışarıda-bırakma (LOEO) | Görülmemiş ortama genelleme daha zor: LOEO seçim hatası **75.87 m**. En zor ortam FRIDA2 otoyol. Betimleyici. | [`cv_loeo.md`](docs/reports/cv_loeo.md) |
| FVEI finalistleri ve makale modeli (Bölüm 8) | Finalistler: P5, P7, B-R50v1+CA@L, B-VGG16, B-R50v2. Makale modeli doğrulama MAE'siyle **P7** (ResNet-50 + CA, orta katman), seed 123. | [`fvei_locked_test.md`](docs/reports/fvei_locked_test.md) |
| FVEI kilitli test (Bölüm 8.4) | P7: 3 seed 24.79 m, seed 123 24.37 m. TÜBİTAK modeli 25.13 m. **Hiçbir finalist TÜBİTAK modelinden Holm sonrası anlamlı farklı değil.** | [`fvei_locked_test.md`](docs/reports/fvei_locked_test.md) |
| FVEI gün gruplu CV (Bölüm 8.5) | Tüm görüntüler tek sahneden; kamera-dışarıda-bırakma yapılamadı. Kilitli test görüntülerinin %98'i eğitimle aynı günü paylaşıyor (en yakın eğitim karesi medyan 6 dk). Gün gruplu CV, rastgele CV'den yalnızca ~%2 kötü: P7 +0.57 m, B-VGG16 +0.49 m. | [`fvei_grouped_cv.md`](docs/reports/fvei_grouped_cv.md) |
| FRIDA sabit-MOR (Bölüm 9.1) | Homojen siste MAE yaklaşık 19–32 m. Heterojen sis, 22 yapılandırmanın hepsinde tahmini yükseltiyor (+21 ile +102 m). En dayanıklı B-VGG16G ailesi, en duyarlı B-R18/R34. | [`cv_frida_mor.md`](docs/reports/cv_frida_mor.md) |
| CIDET sıralama (Bölüm 9.2) | Spearman ρ −0.02 ile 0.58 arasında. En iyiler VGG16 tabanlı (~0.57); P5 0.24, P7 0.30. Tahmin ölçeği sıkışık (medyan tahmin 264–974 m, gerçek medyan 3 146 m). | [`cv_cidet.md`](docs/reports/cv_cidet.md) |
| FROSI dış testi (Bölüm 9.2) | Sis düzeyleri iyi sıralanıyor (ρ 0.44–0.86; TÜBİTAK 0.86, B-VGG16 FVEI 0.80, P7 FVEI 0.71). Tüm modeller görüşü düşük tahmin ediyor ve yüksek düzeylerde doyuyor (400 m'de medyan tahmin 108–221 m). FROSI düzeylerinin kontrast eşiği doğrulanmadığı için MAE iki ölçekte verilir: %2 ölçeğinde 71–140 m, %5 ölçeğinde 130–203 m. | [`cv_frosi.md`](docs/reports/cv_frosi.md) |
| Attention ve Grad-CAM (Bölüm 9.3) | Grad-CAM, fiziksel duyarlılık haritasıyla orta düzeyde örtüşüyor (P5 ρ 0.58, VGG16 CA modelleri 0.33) ve model rastgeleleştirme testini geçiyor. CA satır ağırlıklarının fiziksel haritayla uyumu ise rastgele modelde de görülüyor; fiziksel öğrenmenin kanıtı değil. | [`cv_attention.md`](docs/reports/cv_attention.md) |
| Karmaşıklık (Bölüm 9.4) | P5 ve P7, MAE–parametre ve MAE–süre Pareto cephelerinde. Pratik öneri **B-VGG11** (58.80 m, batch 1'de 7.0 ms; P5 19.5 ms). Attention'ın maliyeti çok küçük. Toplu işlemede (batch 32) hız farkı küçülüyor: B-VGG11 239, P5 211 görüntü/s. | [`cv_complexity.md`](docs/reports/cv_complexity.md) |

![MAE–karmaşıklık Pareto cepheleri](figures/cv_complexity_pareto.png)

## Ne öğrendik?

1. **Önceki "VGG16 daha iyi" sonucu, geniş karşılaştırmada geçerli değil.** Aynı dondurulmuş omurga protokolüyle en iyi sentetik sonuçları, orta katmana attention eklenmiş ResNet-50 modelleri verdi. Önceki sonuç ([`MODEL_SELECTION_PROTOCOL.md`](docs/MODEL_SELECTION_PROTOCOL.md)) tek bir bölme ve iki modelle elde edilmişti ve tarihsel sonuç olarak olduğu gibi raporlanır.
2. **Sentetik üstünlük gerçek veriye taşınmadı.** FVEI kilitli testinde finalistler arasında anlamlı fark yok. CIDET'te ve FROSI'de sentetik kazananlar VGG16 tabanlı modellerin gerisinde (FROSI ρ: P7 sentetik CV 0.44, B-VGG16 sentetik CV 0.83).
3. **FVEI kilitli testi iyimser olabilir.** Test görüntüleri, eğitimle aynı günlerden ve dakikalar içinden geliyor. Ancak gün gruplu CV'de etki küçük (~%2).
4. **Heterojen sis ortak bir zayıflık.** Modeller yalnızca homojen sisle eğitildi ve heterojen siste görüşü sistematik olarak yüksek tahmin ediyor.
5. **Attention haritaları dikkatle yorumlanmalı.** CA ağırlıkları görüntünün yapısını yansıtıyor; öğrenilmiş fiziksel bir ilişkinin kanıtı değil.

## Sınırlılıklar

- Sentetik veri yalnızca homojen sis ve beyaz atmosferik ışık içerir.
- FVEI tek bir sahneden gelir. Kamera indeksi yoktur; görülmemiş kamera testi yapılamaz.
- FVEI veri sahibinin isteğiyle görüntü bazlı FVEI dosyaları (dosya adları, etiketler, bölme atamaları, tahminler) depoda yayınlanmaz. Toplu sonuçlar raporlardadır.
- FROSI düzeylerinin kontrast eşiği (%2 mi %5 mi) doğrulanmadı; FROSI görüntüleri eğitim verisinden daha geniş olduğu için 224 × 224'e daha güçlü sıkıştırılıyor.
- Süre ölçümleri tek bir GPU'da (GTX 1650) yapıldı. Batch 1'de ResNet süreleri oynaktır.

## Bekleyen

- **FROSI ölçek etiketi:** Veri sahibi 18.12.2026'ya kadar kontrast eşiğini bildirirse yalnızca hangi ölçeğin birincil olduğu etiketlenir; sayılar değişmez.
- Makale (gönderim hedefi 31.12.2026).

---

# 21. Temel Araştırma Bulguları

1. Mevcut FRIDA/FRIDA2 deney yapılandırmasında VGG16, ResNet50'den daha düşük held-out sentetik test MAE'si üretmiştir.

2. ResNet50'nin VGG16'dan daha iyi olacağını öngören başlangıç hipotezi desteklenmemiştir.

3. VGG16 sentetik test MAE'si **66.7227 m** olmuştur.

4. CBAM validation MAE'sini az miktarda iyileştirmiş, ancak held-out test MAE'sini iyileştirmemiştir.

5. SE, VGG16 temel modelini iyileştirmemiştir.

6. CIDET deneyleri belirgin bir sentetikten gerçeğe alan kayması olduğunu göstermiştir.

7. Benchmark-Visibility, hedef aralığına karşı yüksek duyarlılık ve tahmin aralığında sıkışma olduğunu göstermiştir.

8. FVEI fine-tuning'de validation MAE'si ile 12. epoch seçilmiştir.

9. FVEI validation MAE'si **26.4428 m** olmuştur.

10. Kilitli FVEI test MAE'si **25.1347 m** olmuştur.

11. Kilitli FVEI test RMSE'si **38.4440 m** olmuştur.

12. Kilitli FVEI test R²'si **0.894442** olmuştur.

13. Kesin etiketli FVEI grupları arasında en zor grup Seviye 3 olmuştur.

14. Nihai Flask prototipi validation ile seçilen FVEI checkpoint'ini kullanmaktadır.

15. Projenin **MAE < 100 m** hedefine hem seçilen sentetik temel modelde hem de nihai FVEI değerlendirmesinde ulaşılmıştır.

16. Kayıtlı 200 epoch / patience 20 protokolünde VGG16 **53.87 ± 0.81 m**, ResNet50 ise **81.41 ± 1.94 m** elde etmiş ve VGG16 beş eşleştirilmiş seed'in hepsinde daha iyi olmuştur. Sahne düzeyindeki fark **27.53 m [7.94, 48.91]**, Holm p = **0.0419**'dur. ResNet50'nin üstünlüğü hipotezi bu bütçe içinde ters yönde reddedilmiştir; ancak iki ResNet50 seed'i sınıra ulaştığı için bir yakınsama uyarısı vardır.

17. Mimariler arasındaki fark eğitim bütçesine bağlıdır. Eski iki sabit bütçede de (20 ve 50 epoch) tüm ResNet50 seed'leri son epoch'u seçmiştir; kayıtlı erken durdurma deneyinde ResNet50 seed'lerinin 3/5'i, VGG16 seed'lerinin 5/5'i yakınsamıştır. Birincil karşılaştırma iki erken durdurmalı grubu kullanır; sabit bütçeli karşılaştırmalar duyarlılık analizidir.

18. Kayıtlı tetikleme koşulu sağlanmadığı için ResNet50 + CBAM/SE tam deneyleri çalıştırılmamıştır. Mevcut VGG16 attention karşılaştırmaları, eldeki attention kanıtı olmaya devam etmektedir.

19. FVEI'de ResNet50'nin MAE'si nihai VGG16'dan biraz yüksektir (+2.34 m); fark Holm düzeltmesinden sonra anlamlı değildir (p = 0.0636). Bu tek seed'li sonuçlar ikincil kanıttır.

20. ImageNet → FVEI ablasyonu, sentetik eğitim aşamasının ölçülebilir bir fayda sağladığını göstermemiştir: aşamalı VGG16'dan farkı −0.80 m [−1.96, 0.38], Holm p = 0.0700'dür. Bu sonuç iki yöntemin eşdeğer olduğunu da göstermez.

21. Nihai kullanım modeli `vgg16_fvei_block5_best.pth` olarak kalmıştır; herhangi bir kilitli test sonucuna göre değiştirilmemiştir.

---

# 22. Tamamlanan İşler

- [x] Literatür taraması
- [x] FRIDA / FRIDA2 analizi
- [x] Sentetik veri seti hazırlama
- [x] Sahne bazlı bölme
- [x] VGG16 temel modeli
- [x] ResNet50 temel modeli
- [x] Temel modellerin karşılaştırılması
- [x] Sentetik model seçimi
- [x] CBAM uygulaması ve değerlendirmesi
- [x] SE uygulaması ve değerlendirmesi
- [x] Attention karşılaştırması
- [x] CIDET yardımcı deneyleri
- [x] Benchmark-Visibility stres testi
- [x] FVEI veri seti denetimi
- [x] Kopya ve benzerlik taraması
- [x] Tekrarlanabilir FVEI bölmesi
- [x] FVEI DataLoader
- [x] FVEI fine-tuning hattı
- [x] GPU ile fine-tuning
- [x] Validation tabanlı model seçimi
- [x] Kilitli FVEI nihai testi
- [x] Seviye bazlı hata analizi
- [x] Seviye 4 / 500 m ayrı analizi
- [x] Nihai FVEI çıkarım sarmalayıcısı
- [x] Flask API
- [x] Web arayüzü
- [x] Checkpoint'ten bağımsız Flask testleri
- [x] Gerçek checkpoint ile çıkarım duman testi
- [x] Nihai sonuç tabloları
- [x] Nihai sonuç grafikleri
- [x] Nihai sonuç özeti
- [x] Araştırma günlüğü güncellemesi
- [x] Haftalık ilerleme kaydı
- [x] Depo kalite kontrolü
- [x] TÜBİTAK sonuç raporu içerik taslağı
- [x] TÜBİTAK resmî formatta rapor taslağı

> **Temel araştırma ve yazılım geliştirme tamamlanmıştır.**

---

# 23. Kalan İşler

Kalan işler temel yazılım geliştirmeyle değil, **gönderim ve yayın hazırlığıyla** ilgilidir.

- [ ] TÜBİTAK harcama bölümünü resmî BİDEB kayıtlarıyla tamamlamak
- [ ] Nihai tarih ve imza alanlarını doldurmak
- [ ] Danışman düzeltmelerini uygulamak
- [ ] Nihai DOCX / PDF gönderim dosyalarını hazırlamak
- [ ] Yayına yönelik makale metnini hazırlamak

18.10.2026'da tamamlanan doğrulama deneyleri (bkz. `docs/REPRODUCIBILITY.md`):

- [x] Yerel çalışma doğrulaması: 41 test geçti; sentetik VGG16 ve ResNet50 + CBAM erken durdurma dry-run'ları CUDA üzerinde geçti; FVEI ResNet50 dry-run'ı da geçti (18.10.2026)
- [x] Model seçim ve koşullu attention protokolleri `a15671d` ve `1594009` commit'leriyle kaydedildi; ikisi de kesin yakınsama koşularından önce push edildi
- [x] CI iş akışı `.github/workflows/tests.yml` olarak kuruldu
- [x] Sentetik karşılaştırmaların istatistiksel anlamlılık analizi
- [x] Çoklu seed sentetik eğitim (VGG16, ResNet50, ResNet50 50 epoch)
- [x] Kayıtlı erken durdurma deneyleri: mimari başına 5 seed, en fazla 200 epoch, patience 20; VGG16 5/5, ResNet50 3/5 seed'de sınırdan önce erken durdu
- [x] Koşullu ResNet50 attention adımı kontrol edildi: tetikleme koşulu sağlanmadığı için tam eğitim atlandı
- [x] FVEI'de ResNet50 fine-tuning ve kilitli değerlendirme
- [x] VGG16 ImageNet → FVEI ablasyonu (sentetik aşamanın katkısı)

| Doğrulama deneyi | Test MAE (m) |
|---|---:|
| Sentetik VGG16, 20 epoch, 5 seed | 63.99 ± 1.31 |
| Sentetik ResNet50, 20 epoch, 5 seed | 127.64 ± 3.71 |
| Sentetik ResNet50, 50 epoch, 5 seed | 86.29 ± 2.00 |
| **Birincil sentetik VGG16, en fazla 200 epoch / patience 20, 5 seed** | **53.87 ± 0.81** |
| **Birincil sentetik ResNet50, en fazla 200 epoch / patience 20, 5 seed** | **81.41 ± 1.94** |
| Sentetikten FVEI'ye ResNet50, seed 42 | 27.48 |
| ImageNet'ten FVEI'ye VGG16, seed 42 | 24.33 |

Sentetik değerler, sahne bölmesi sabitken eğitim seed'leri üzerinden ortalama ± örneklem standart sapmasıdır. Her karşılaştırmada VGG16 beş eşleştirilmiş seed'in hepsinde daha düşük test MAE'si vermiştir. ResNet50 daha uzun eğitimle belirgin biçimde iyileşmiştir. Birincil erken durdurma karşılaştırması yine VGG16 lehinedir (fark +27.53 m, %95 GA 7.94–48.91; Holm p = 0.0419); ancak iki ResNet50 seed'i 200 epoch sınırına ulaştığı için bir uyarı vardır. Bütçe uzatılmamıştır.

FVEI'de orijinal VGG16 referansının MAE'si 25.13 m'dir. Bu referansa göre ResNet50'nin MAE farkı +2.34 m (%95 bootstrap GA 0.62–4.09; Holm düzeltmeli Wilcoxon p = 0.0636), yalnızca ImageNet ile başlatılan VGG16'nın farkı ise −0.80 m'dir (%95 GA −1.96–0.38; düzeltilmiş p = 0.0700). Düzeltilmiş Wilcoxon testlerinde iki karşılaştırma da anlamlılığa ulaşmamıştır. Bu ablasyon sentetik aşamanın faydasını göstermemiştir. Bu FVEI deneyleri tek eğitim seed'i kullanır; görüntü düzeyindeki aralıkları bilinmeyen sahne/kamera bağımlılığını hesaba katamaz. Kilitli test protokolü gereği orijinal kullanım checkpoint'i korunmuştur. Tam sonuçlar: [`statistical_analysis.md`](docs/reports/statistical_analysis.md).

İsteğe bağlı gelecek çalışma:

- [ ] FHVI erişimi sağlanırsa ek bir dış gerçek dünya değerlendirmesi yapmak

Mevcut kilitli FVEI test kümesi, bağımsız nihai test kümesi olarak tanımlanmaya devam ettiği sürece ileride model ayarı için yeniden kullanılmamalıdır.

---

# 24. Yöntemsel Notlar

Sonuçlar aşağıdaki sınırlılıklar göz önünde bulundurularak yorumlanmalıdır:

- Sentetik ve gerçek dünya MAE değerleri farklı veri dağılımlarına aittir; doğrudan eşdeğer performans ölçümleri olarak ele alınmamalıdır.
- FVEI kilitli test bölmesi model seçiminde kullanılmamıştır.
- Kilitli test sonucu görüldükten sonra ek ayar yapılmamıştır.
- FVEI bölmesi görüş seviyesine göre tabakalıdır.
- Mevcut hatta güvenilir FVEI sahne/kamera kimlik bilgisi bulunmamaktadır.
- Benzerlik taraması örnekler arasında kalan bağımlılığı azaltır, ancak tamamen ortadan kaldıramaz.
- İki şüpheli doğrulama örneği çıkarılmıştır; test bölmesi değiştirilmemiştir.
- Ana deneyler tek bir birincil bölme ve rastgele seed 42 kullanır.
- İstatistiksel testler ("İstatistiksel Analiz ve Doğrulama Deneyleri" bölümü) tek bölme ve seed 42 kullanır; seed değişkenliği çoklu seed deneyleriyle ayrıca değerlendirilmiştir.
- Bazı CUDA işlemleri katı biçimde deterministik değildir.
- Seviye 4 / 500 m etiketinin anlamı yayından önce kaynaktan bağımsız olarak doğrulanmalıdır.
- CIDET ve Benchmark sonuçları nihai FVEI checkpoint seçimini etkilememiştir.

---

# 25. Sorumluluk Reddi

Bu depo, **TÜBİTAK 2209-A Üniversite Öğrencileri Araştırma Projeleri Destekleme Programı** kapsamında geliştirilmiş akademik bir araştırma projesini içermektedir.

Model performansı veri seti dağılımına, kamera özelliklerine, çevre koşullarına ve görüş mesafesi aralığına bağlıdır.

Flask uygulaması bir araştırma prototipidir ve sertifikalı bir meteorolojik görüş mesafesi sensörünün yerini tutmaz.

Raporlanan MAE, RMSE ve R² değerleri veri seti düzeyindeki toplu performansı gösterir; tek bir yüklenen görüntü için garanti edilmiş bir hata sınırı olarak yorumlanmamalıdır.

---

# Lisans ve Veri Seti Kullanımı

Bu depo için özgün olarak geliştirilen yazılım ve dokümantasyon **MIT Lisansı** ile dağıtılmaktadır.

Üçüncü taraf veri setleri, ön eğitimli model bileşenleri ve dış kaynaklar kendi lisanslarına, kullanım koşullarına ve atıf gereksinimlerine tabidir.

Veri seti dosyaları ve eğitilmiş checkpoint'ler bu depo üzerinden yeniden dağıtılmamaktadır.
