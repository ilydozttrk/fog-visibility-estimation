# Ortam-dışarıda-bırakma (LOEO) duyarlılık CV'si

Üretim: 2026-11-30 17:49 — `python -m src.evaluation.analyze_loeo`

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 3.4; özet kuralı §13, 30.11.2026 satırı (betik yazılmadan önce commit edildi, 818e7db). **Betimleyicidir, karar üretmez:** W, finalistler, makale modeli (P7) ve kilitli test raporu değişmez. Hipotez testi ve anlamlılık etiketi yoktur.

Değerler metre cinsindendir; `a / b` biçiminde a = %2 kontrast ölçeği, b = MOR ölçeği (× 0.7658).

## Veri

| Test ortamı | Test görüntüsü | Test grubu |
|---|---:|---:|
| frida_urban | 144 | 18 |
| frida2_highway | 112 | 6 |
| frida2_rural | 80 | 8 |
| frida2_urban | 336 | 38 |

GA'lar her ortamın grupları kendi içinde yeniden örneklenerek hesaplanır. Grup sayısı az olan ortamlarda (özellikle frida2_highway) GA kaba bir belirsizlik göstergesidir.

## 1. Yapılandırma başına LOEO test MAE'si

Sıra $\bar t(c)$'ye (4 ortamın makro ortalaması) göredir. Her hücre 3 seed tahmin ortalamasının MAE'sidir.

| Sıra | Yapılandırma | F1-urban | F2-highway | F2-rural | F2-urban | $\bar t(c)$ | %95 GA | Birleştirilmiş MAE | En kötü ortam |
|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| 1 | B-VGG11 | 45.64 | 119.71 | 74.35 | 56.58 | 74.07 / 56.72 | [67.57, 82.72] / [51.75, 63.35] | 66.87 | F2-highway |
| 2 | B-R101 | 45.95 | 138.55 | 73.52 | 63.40 | 80.35 / 61.53 | [74.78, 86.45] / [57.26, 66.20] | 73.39 | F2-highway |
| 3 | B-VGG13 | 59.92 | 118.05 | 95.11 | 64.83 | 84.48 / 64.69 | [75.84, 91.46] / [58.08, 70.04] | 76.25 | F2-highway |
| 4 | **P5** (W) | 50.64 | 125.58 | 109.26 | 53.77 | 84.81 / 64.95 | [79.81, 92.29] / [61.12, 70.67] | 71.67 | F2-highway |
| 5 | B-R50v2 | 67.72 | 152.82 | 59.65 | 64.94 | 86.28 / 66.07 | [80.84, 94.41] / [61.91, 72.30] | 79.55 | F2-highway |
| 6 | B-R50v1 | 50.72 | 124.80 | 117.89 | 59.91 | 88.33 / 67.64 | [82.31, 96.14] / [63.03, 73.62] | 75.66 | F2-highway |
| 7 | B-VGG16G | 81.46 | 102.66 | 114.55 | 71.68 | 92.59 / 70.90 | [87.21, 99.67] / [66.78, 76.33] | 84.04 | F2-rural |
| 8 | B-VGG16 | 67.15 | 124.19 | 121.79 | 61.84 | 93.74 / 71.79 | [88.68, 100.45] / [67.91, 76.93] | 80.51 | F2-highway |
| 9 | B-VGG19 | 63.72 | 126.80 | 117.54 | 76.62 | 96.17 / 73.65 | [87.08, 106.41] / [66.68, 81.49] | 87.09 | F2-highway |
| 10 | B-R34 | 74.53 | 141.58 | 106.80 | 74.10 | 99.25 / 76.01 | [92.10, 109.62] / [70.53, 83.95] | 89.33 | F2-highway |
| 11 | B-R18 | 77.50 | 140.62 | 116.31 | 70.43 | 101.22 / 77.51 | [95.60, 107.87] / [73.21, 82.61] | 89.11 | F2-highway |

## 2. LOEO seçim hatası (Bölüm 6.1'in karşılığı)

Her test ortamı için yapılandırma yalnızca iç doğrulama MAE'siyle $v(c,e)$ seçildi; test ortamı seçimde görülmedi.

| Test ortamı | Seçilen | Test MAE |
|---|---|---:|
| frida_urban | P5 | 50.64 |
| frida2_highway | P5 | 125.58 |
| frida2_rural | B-R101 | 73.52 |
| frida2_urban | P5 | 53.77 |

$E^{\text{LOEO}}_{\text{seçim}}$ = **75.87 / 58.10 m**, %95 GA [69.80, 83.42] / [53.45, 63.88]; birleştirilmiş MAE 67.42 m; farklı seçim sayısı 2.

## 3. Birincil CV ile karşılaştırma

Ortam kayması bedeli = $\bar t(c)$ − birincil CV dışı test MAE'si (Bölüm 6, aynı yapılandırma).

| Yapılandırma | Birincil CV MAE | LOEO $\bar t(c)$ | Ortam kayması bedeli |
|---|---:|---:|---:|
| P5 | 51.05 | 84.81 | +33.76 |
| B-R50v1 | 55.90 | 88.33 | +32.44 |
| B-VGG11 | 58.80 | 74.07 | +15.27 |
| B-R101 | 62.23 | 80.35 | +18.12 |
| B-VGG16 | 62.99 | 93.74 | +30.76 |
| B-VGG16G | 64.47 | 92.59 | +28.12 |
| B-VGG13 | 65.85 | 84.48 | +18.62 |
| B-R50v2 | 67.79 | 86.28 | +18.49 |
| B-VGG19 | 71.55 | 96.17 | +24.62 |
| B-R34 | 74.83 | 99.25 | +24.42 |
| B-R18 | 76.96 | 101.22 | +24.26 |

Sıralama uyumu (Spearman, 11 yapılandırma): ρ = 0.691 (p = 0.019, yalnızca betimleyici). W (P5) LOEO'da 11 yapılandırma içinde 4. sırada.

## 4. Ortam × görüş düzeyi MAE'si

**P5 (W)**

| Görüş (m) | F1-urban | F2-highway | F2-rural | F2-urban |
|---:|---:|---:|---:|---:|
| 50 | 13.35 | 11.23 | 14.12 | 24.16 |
| 80 | 21.81 | 16.57 | 14.92 | 26.75 |
| 100 | 25.40 | 21.79 | 11.68 | 26.25 |
| 150 | 33.87 | 44.07 | 13.17 | 23.90 |
| 200 | 46.70 | 73.07 | 34.85 | 30.51 |
| 300 | 71.18 | 129.83 | 97.96 | 57.69 |
| 500 | 115.79 | 240.30 | 240.72 | 92.97 |
| 800 | 77.02 | 467.75 | 446.70 | 147.91 |

**B-VGG16**

| Görüş (m) | F1-urban | F2-highway | F2-rural | F2-urban |
|---:|---:|---:|---:|---:|
| 50 | 19.64 | 19.22 | 15.96 | 20.76 |
| 80 | 30.15 | 26.50 | 25.08 | 24.77 |
| 100 | 36.39 | 29.94 | 28.80 | 28.36 |
| 150 | 52.28 | 35.67 | 32.42 | 31.13 |
| 200 | 68.05 | 47.94 | 38.11 | 34.12 |
| 300 | 116.85 | 107.58 | 93.99 | 48.04 |
| 500 | 106.64 | 247.35 | 245.33 | 86.32 |
| 800 | 107.19 | 479.30 | 494.66 | 221.24 |

## 5. Yakınsama

| Yapılandırma | Bütçe içinde yakınsamayan koşu |
|---|---:|
| B-VGG11 | 0 / 12 |
| B-R101 | 0 / 12 |
| B-VGG13 | 0 / 12 |
| P5 | 1 / 12 |
| B-R50v2 | 3 / 12 |
| B-R50v1 | 3 / 12 |
| B-VGG16G | 4 / 12 |
| B-VGG16 | 0 / 12 |
| B-VGG19 | 0 / 12 |
| B-R34 | 0 / 12 |
| B-R18 | 1 / 12 |
