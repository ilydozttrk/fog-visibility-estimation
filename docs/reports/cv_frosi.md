# Bölüm 9.2: FROSI dış testi

Kaynak: `src/evaluation/cv_frosi.py`; kural: `docs/EXTENDED_STUDY_PROTOCOL.md` §13, 13.12.2026. Betimleyicidir; hiçbir seçimi, makale modelini veya TÜBİTAK modelini değiştirmez.

## Veri ve modeller

- FROSI: 168 konum × 3 işaret türü × 7 sis düzeyi (50–400 m) = 3528 sisli görüntü. FROSI hiçbir eğitim, seçim veya ayarda kullanılmadı.
- Ön işleme eğitimdekiyle aynı (224 × 224'e yeniden boyutlandırma). FROSI'nin en-boy oranı 2.33, FRIDA'nınki 1.33; görüntüler daha güçlü yatay sıkıştırılır. Bu bir alan farkıdır.
- Sentetik CV checkpoint doğrulaması: 36 koşu, en büyük fark 1.1e-13 m (tolerans 0.01 m).

## Ölçek

Ölçek A: düzey projenin %2 ölçeğinde (hedef = düzey). Ölçek B: düzey MOR'dur, %5 eşiği (hedef = düzey × 1.3059). FVEI'de eğitilmiş modellerin çıktısı FVEI etiket ölçeğindedir; onun eşiği bilinmiyor. Ölçek etiketi: ölçek B birincil, ölçek A duyarlılık analizi.

D. Gruyer 14.12.2026'da (18.12.2026 sınırından önce) e-postayla yanıt verdi ve eşik sorusu için FROSI'nin tanımlandığı MVA 2015 makalesine yönlendirdi (Belaroussi ve Gruyer, "Road sign-aided estimation of visibility conditions"). Makalenin 2. bölümü görüş mesafesini %5 kontrastla, d_vis = ln(20)/β olarak tanımlar; bu ölçek B'dir. Yanıt doğrudan bir sayı vermez, makaleye yönlendirir. Makale 100–400 m arası 6 yoğunluk anlatır; arşivdeki 50 m düzeyi makalede yoktur ve aynı tanımın bu düzeye de uygulandığı varsayılmıştır. Etiket analizden sonra, §13 kuralına göre değişti; sayılar yeniden hesaplanmadı.

## Birincil ölçü: Spearman ρ ve sıralama

| Model | ρ [%95 GA] | Dizi içi ρ ortalaması [%95 GA] | Kesin artan dizi oranı | Medyan tahmin (m) |
|---|---|---|---|---|
| P7 (FVEI, seed 123) | 0.705 [0.679, 0.733] | 0.955 [0.935, 0.972] | 77.4% | 128.1 |
| B-VGG16 (FVEI, seed 123) | 0.800 [0.781, 0.822] | 0.994 [0.989, 0.997] | 94.2% | 137.8 |
| P7 (synthetic CV, 18 models) | 0.440 [0.396, 0.486] | 0.685 [0.626, 0.743] | 41.3% | 84.2 |
| B-VGG16 (synthetic CV, 18 models) | 0.830 [0.813, 0.849] | 0.980 [0.974, 0.985] | 66.5% | 58.2 |
| TÜBİTAK VGG16 | 0.856 [0.843, 0.870] | 0.999 [0.999, 1.000] | 98.4% | 132.6 |

GA: 168 konum üzerinden küme bootstrap'i (10 000 tekrar, seed 42).

## MAE ve ortalama işaretli hata (iki ölçek)

| Model | MAE A [%95 GA] | Hata A | MAE B [%95 GA] | Hata B |
|---|---|---|---|---|
| P7 (FVEI, seed 123) | 93.0 [91.1, 94.9] | -85.5 | 150.8 [148.3, 153.4] | -148.8 |
| B-VGG16 (FVEI, seed 123) | 85.1 [82.2, 88.0] | -80.4 | 144.4 [140.8, 147.9] | -143.8 |
| P7 (synthetic CV, 18 models) | 117.2 [112.0, 122.4] | -108.8 | 176.2 [170.5, 181.9] | -172.2 |
| B-VGG16 (synthetic CV, 18 models) | 139.7 [137.1, 142.3] | -139.7 | 203.1 [200.4, 205.7] | -203.1 |
| TÜBİTAK VGG16 | 70.9 [66.6, 75.1] | -66.1 | 130.2 [125.2, 135.1] | -129.4 |

Hata = tahmin − hedef (m).

## Düzey başına medyan tahmin (m)

| Model | 50 m | 100 m | 150 m | 200 m | 250 m | 300 m | 400 m |
|---|---|---|---|---|---|---|---|
| P7 (FVEI, seed 123) | 52 | 102 | 121 | 131 | 140 | 145 | 152 |
| B-VGG16 (FVEI, seed 123) | 33 | 85 | 119 | 140 | 154 | 163 | 177 |
| P7 (synthetic CV, 18 models) | 36 | 72 | 78 | 86 | 99 | 111 | 131 |
| B-VGG16 (synthetic CV, 18 models) | 32 | 37 | 50 | 60 | 72 | 85 | 108 |
| TÜBİTAK VGG16 | 53 | 82 | 113 | 138 | 161 | 183 | 221 |

Hedef, ölçek A: 50, 100, 150, 200, 250, 300, 400 m; ölçek B: 65, 131, 196, 261, 326, 392, 522 m.
