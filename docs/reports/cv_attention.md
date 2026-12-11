# Fiziksel attention ve Grad-CAM değerlendirmesi (Bölüm 9.3)

Üretim: 2026-12-11: `python -m src.evaluation.cv_attention run` (39 dk)

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 9.3. Uygulama kuralı §13'te 11.12.2026 satırıyla sabitlendi (349c3e9). Kod hesaplamadan önce commit edildi (accdaa3).

**Betimleyicidir.** Haritalar modelin neye dayandığının nedensel bir açıklaması olarak sunulmaz. Hipotez testi ve anlamlılık etiketi yoktur. Hiçbir seçim değişmez.

## Kurulum

- **Modeller:**
  - P5 (sentetik kazanan W; ResNet50 + SE, `layer3` sonrası). SE satır ağırlığı üretmediği için bu modelde yalnızca Grad-CAM var.
  - B-VGG16+CA@L (CA geç katmanda).
  - P3 (CA orta katmanda).
- Her görüntü, test olduğu dış katın 3 seed modeliyle işlendi. Betiğin yüklediği modellerin tahminleri, CV'nin kaydettiği tahminlerle en fazla 0.0003 m farklı.
- **Veri:** 672 sentetik görüntü (84 sahne × 8 görüş düzeyi).
- **Fiziksel duyarlılık haritası:** $S = |\partial I/\partial\beta| = d\,t\,|J-A|$. Bu harita, bir pikselin sis yoğunluğundaki değişime ne kadar tepki verdiğini gösterir. Kameradan yaklaşık 1/β = V/3.9 uzaklıkta en yüksektir.
- **Güven aralıkları:** %95 düzeyinde, 70 CV grubu üzerinden küme bootstrap'ı (10 000 tekrar, seed 42).

| Model | Grad-CAM ızgarası | CA ızgarası | γ ortalaması [min, max] |
|---|---|---|---|
| P5 | 7×7 | — (SE) | -0.274 [-0.309, -0.229] |
| B-VGG16+CA@L | 14×14 | 14×14 | -0.041 [-0.050, -0.036] |
| P3 | 14×14 | 28×28 | -0.056 [-0.067, -0.047] |

**γ'nın anlamı:** Kapı $Y = (1-\gamma)X + \gamma A(X)$ biçimindedir. **Üç modelde de γ < 0'dır.** CA'da $A(X) = X\,a_h\,a_w$ olduğundan, bir konumun etkin çarpanı $1 + |\gamma|(1 - a_h a_w)$'dir. Yani CA ağırlığı **yüksek** olan satırlar (ve sütunlar) görece **bastırılır**. VGG16 modellerinde |γ| ≈ 0.04–0.07 olduğundan bu etki çok küçüktür; çarpan en fazla yaklaşık %7 değişir. Bu bir hesaplama değil, kapı formülünün doğrudan sonucudur ve aşağıdaki yorumlar için gereklidir.

## 1. Haritaların S ile uyumu (görüntü başına Spearman ρ)

| Ölçü | P5 | B-VGG16+CA@L | P3 |
|---|---|---|---|
| Grad-CAM ↔ S (birincil) | 0.58 [0.53, 0.63] (medyan 0.60) | 0.33 [0.26, 0.40] (medyan 0.32) | 0.33 [0.26, 0.40] (medyan 0.32) |
| \|Grad-CAM\| ↔ S (ikincil) | 0.58 [0.53, 0.62] (medyan 0.60) | 0.35 [0.28, 0.42] (medyan 0.34) | 0.35 [0.28, 0.42] (medyan 0.34) |
| CA satır ağırlıkları ↔ S satır profili | — | 0.25 [0.20, 0.31] (medyan 0.38) | 0.18 [0.13, 0.23] (medyan 0.28) |
| CA sütun ağırlıkları ↔ S sütun profili (ikincil) | — | -0.05 [-0.11, 0.01] (medyan -0.07) | 0.04 [-0.00, 0.09] (medyan 0.02) |
| Referans: Rastgele başlık + attention, Grad-CAM ↔ S | 0.09 [0.03, 0.15] | -0.06 [-0.09, -0.01] | -0.06 [-0.09, -0.01] |
| Referans: Rastgele başlık + attention, CA satırları ↔ S | — | -0.13 [-0.23, -0.04] | 0.28 [0.18, 0.38] |
| Referans: + rastgele son evrişim aşaması, Grad-CAM ↔ S | 0.14 [0.10, 0.18] | 0.11 [0.07, 0.15] | 0.11 [0.07, 0.15] |
| Referans: + rastgele son evrişim aşaması, CA satırları ↔ S | — | 0.57 [0.53, 0.62] | 0.28 [0.18, 0.38] |

Görüş düzeyine göre (ortalama ρ, düzeyler m cinsinden):

| Ölçü | Model | 50 | 80 | 100 | 150 | 200 | 300 | 500 | 800 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grad-CAM ↔ S | P5 | 0.60 | 0.56 | 0.54 | 0.52 | 0.53 | 0.56 | 0.61 | 0.69 |
| Grad-CAM ↔ S | B-VGG16+CA@L | 0.43 | 0.40 | 0.36 | 0.32 | 0.32 | 0.27 | 0.23 | 0.30 |
| Grad-CAM ↔ S | P3 | 0.43 | 0.39 | 0.35 | 0.32 | 0.32 | 0.27 | 0.23 | 0.30 |
| CA satırları ↔ S | B-VGG16+CA@L | 0.43 | 0.39 | 0.49 | 0.60 | 0.52 | 0.25 | -0.18 | -0.49 |
| CA satırları ↔ S | P3 | 0.34 | 0.30 | 0.41 | 0.53 | 0.48 | 0.24 | -0.26 | -0.60 |

## 2. Model rastgeleleştirme sağlamlık testi

Özgün ve rastgeleleştirilmiş modelin haritaları arasındaki görüntü başına ρ:

| Karşılaştırma | P5 | B-VGG16+CA@L | P3 |
|---|---|---|---|
| Adım 1: başlık + attention: Grad-CAM, özgün ↔ rastgele | 0.17 [0.12, 0.23] | -0.03 [-0.06, 0.00] | -0.03 [-0.06, 0.00] |
| Adım 1: başlık + attention: CA satırları, özgün ↔ rastgele | — | -0.16 [-0.20, -0.12] | 0.14 [0.10, 0.18] |
| Adım 2: + son evrişim aşaması: Grad-CAM, özgün ↔ rastgele | 0.12 [0.07, 0.17] | 0.09 [0.06, 0.12] | 0.09 [0.06, 0.12] |
| Adım 2: + son evrişim aşaması: CA satırları, özgün ↔ rastgele | — | 0.16 [0.12, 0.22] | 0.14 [0.10, 0.18] |

Not: γ = 0'a sıfırlandığı için B-VGG16+CA@L ile P3'ün rastgele modelleri aynı işleve sahiptir. Aynı tohumla başlatılan aynı başlık, kapının ise hiçbir etkisi yoktur. Grad-CAM satırlarının iki modelde aynı çıkması bundandır. P3'te CA, son evrişim aşamasından önce yer aldığı için 2. adım P3'ün CA ağırlıklarını değiştirmez.

## 3. Satır silme ve ekleme (45 / 224 satır = %20)

Silmede seçilen satırlar ImageNet ortalama rengiyle doldurulur. Eklemede yalnızca seçilen satırlar kalır. Fark = sıralamayla seçilen satırlarda MAE − rastgele 20 çekilişin ortalama MAE'si. Pozitif fark, o satırların rastgele satırlardan daha önemli olduğu anlamına gelir. Eklemede bu yorum tersine döner: **negatif** fark, o satırların tek başına rastgele satırlardan daha bilgilendirici olduğu anlamına gelir.

| Ölçü (MAE, m) | P5 | B-VGG16+CA@L | P3 |
|---|---|---|---|
| Özgün | 51.0 [41.2, 61.1] | 62.8 [53.6, 71.9] | 62.2 [53.1, 71.0] |
| Silme: rastgele 45 satır | 95.8 [87.7, 103.8] | 114.0 [106.7, 121.9] | 112.7 [105.5, 120.3] |
| Silme: Grad-CAM satırları − rastgele | 0.9 [-8.6, 9.4] | 5.3 [-4.9, 14.7] | 6.3 [-3.9, 15.5] |
| Silme: S satırları − rastgele | -6.2 [-22.0, 10.4] | 3.3 [-7.3, 13.3] | 3.5 [-7.3, 13.7] |
| Silme: CA satırları − rastgele | — | -36.3 [-42.9, -29.2] | -34.2 [-39.3, -28.5] |
| Ekleme: rastgele 45 satır | 164.7 [160.1, 168.9] | 167.9 [165.9, 169.9] | 167.3 [165.4, 169.4] |
| Ekleme: Grad-CAM satırları − rastgele | -37.4 [-47.6, -27.3] | 13.8 [8.2, 20.1] | 13.5 [7.4, 20.2] |
| Ekleme: S satırları − rastgele | -28.0 [-36.0, -19.7] | -16.8 [-22.3, -11.9] | -16.9 [-22.3, -11.9] |
| Ekleme: CA satırları − rastgele | — | 21.7 [17.7, 25.2] | 20.4 [16.8, 23.5] |

## 4. Gökyüzü maskeleme

"Gökyüzü", derinlik haritasının üst sınırındaki piksellerdir (FRIDA 1 000 m, FRIDA2 500 m). Bu bölge çok uzaktaki araziyi de içerir.

| Ölçü | P5 | B-VGG16+CA@L | P3 |
|---|---|---|---|
| MAE değişimi (m) | 26.1 [18.3, 34.6] | 35.8 [29.5, 43.1] | 36.0 [29.8, 43.1] |
| Ortalama mutlak tahmin kayması (m) | 59.6 [53.9, 65.0] | 63.5 [57.5, 69.8] | 63.8 [57.7, 70.1] |
| Grad-CAM kütlesinin maskedeki payı | 0.082 [0.072, 0.092] | 0.142 [0.123, 0.161] | 0.141 [0.122, 0.160] |
| Maskelenen piksel payı | 0.264 [0.225, 0.308] | 0.264 [0.225, 0.308] | 0.264 [0.225, 0.308] |

## Yorum

1. **Grad-CAM, fiziksel duyarlılıkla orta düzeyde örtüşüyor ve bu örtüşme modelden kaynaklanıyor.**
   - P5'te ρ = 0.58, VGG16 modellerinde 0.33.
   - Rastgele modellerde bu değer en fazla 0.14.
   - Rastgeleleştirme haritaları büyük ölçüde değiştiriyor (özgün ↔ rastgele ρ ≤ 0.17). Yani Grad-CAM yalnızca görüntünün kenar yapısını yansıtmıyor; sağlamlık testini geçiyor.
2. **CA satır ağırlıklarının S ile uyumu, fiziksel öğrenmenin kanıtı sayılamaz.**
   - Eğitilmiş B-VGG16+CA@L'de ρ = 0.25.
   - Rastgele son aşama ve rastgele CA ile bu değer 0.57'ye çıkıyor. Satır profili büyük ölçüde görüntünün yapısından (yol, ufuk, gökyüzü) geliyor.
   - Görüş düzeyine göre işaret de değişiyor: düşük görüşte pozitif, 500–800 m'de negatif.
   - Ayrıca γ < 0 olduğu için yüksek CA ağırlığı satırı bastırır, ve |γ| küçük olduğu için CA'nın çıktıya etkisi zaten sınırlıdır.
3. **Silme/ekleme testleri de bu tabloyla tutarlı.**
   - En yüksek CA ağırlıklı satırları silmek, rastgele satırları silmekten **daha az** zarar veriyor (−34 ile −36 m). Bunlar modelin dayandığı satırlar değil. Bu, γ < 0 okumasıyla uyumlu.
   - Grad-CAM veya S'ye göre satır silmek rastgeleden ayırt edilemiyor; GA'lar 0'ı içeriyor.
   - **Ekleme:** Yalnızca S'nin en duyarlı satırlarını bırakmak, üç modelde de rastgele satırlardan daha iyi tahmin veriyor (−17 ile −28 m). Grad-CAM satırları yalnızca P5'te rastgeleden iyi (−37 m).
   - Yorum: fiziksel olarak duyarlı bölge, tek başına görüş bilgisinin önemli bir kısmını taşıyor. Ancak modeller bu bilgiyi birçok satıra dağıtılmış olarak kullanıyor; tek bir %20'lik bant kritik değil.
4. **Gökyüzü maskeleme tahminleri belirgin biçimde bozuyor.**
   - MAE 26–36 m artıyor, tahminler ortalama 60–64 m kayıyor.
   - Buna karşın Grad-CAM kütlesinin yalnızca %8–14'ü maskelenen bölgede; bu bölge piksellerin %26'sını oluşturuyor.
   - Sisli görüntüde gökyüzü atmosferik ışığı (A) taşır, yani modelin kontrastı ölçtüğü referanstır. Ortalama gri renkle doldurmak bu referansı da değiştirir. Etkinin bir kısmı bu dağılım dışı girdiden kaynaklanıyor olabilir.
5. **P5 ile VGG16 farkı.** Sentetik kazanan P5'in Grad-CAM'i S'ye daha yakın (0.58'e karşı 0.33). P5'te yüksek görüşte (800 m) uyum en yüksek (0.69). VGG16'da ise düşük görüşte en yüksek (0.43). Bu fark betimleyicidir; Bölüm 9.2'deki CIDET sonuçlarıyla (P5 gerçek veride geride) birlikte okunmalıdır.
6. **Sınırlılıklar:**
   - S yalnızca sentetik görüntülerde, yani modellerin eğitildiği türden sisli görüntülerde tanımlı. Gerçek sisli görüntüler için fiziksel bir harita yok.
   - Silme ve maskeleme dolgusu girdiyi dağılım dışına çıkarır.
   - Grad-CAM, düşük çözünürlüklü (7×7 / 14×14) bir göstergedir.

## Tekrar üretim

```powershell
python -m src.evaluation.cv_attention run
```

Toplu çıktılar: `results/cv/attention/analysis.json` ve `summary.csv`. Görüntü bazlı değerler commit edilmez.
