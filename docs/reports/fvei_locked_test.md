# FVEI kilitli test değerlendirmesi (Bölüm 8.4)

Değerlendirme: 2026-11-29T20:24:58. Makale modeli **P7** (dağıtım seed'i 123) `selection.json` ile test görülmeden önce sabitlendi; bu sonuçlar seçimi değiştirmez.

Test: 482 kesin etiketli görüntü (düzey 0–3); 500 m grubu: 900 görüntü.

## Model ve seed bazında

| Model | Seed | MAE (m) | RMSE (m) | R² | Bias (m) | MAE d0 | MAE d1 | MAE d2 | MAE d3 | ≥500 (500 m grubu) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TÜBİTAK VGG16 (vgg16_fvei_block5_best.pth) | - | 25.13 | 38.44 | 0.894 | 3.45 | 11.19 | 12.57 | 21.80 | 55.97 | 93.3% |
| P5 | 42 | 25.22 | 38.64 | 0.893 | -3.72 | 9.86 | 12.57 | 22.29 | 57.16 | 0.0% |
| P5 | 7 | 25.44 | 38.32 | 0.895 | 0.79 | 10.70 | 12.20 | 24.41 | 55.44 | 0.0% |
| P5 | 123 | 25.26 | 39.28 | 0.890 | 0.89 | 9.12 | 13.48 | 22.53 | 56.85 | 31.4% |
| P5 | ortalama | 25.31 | 38.75 | 0.893 | -0.68 | 9.89 | 12.75 | 23.08 | 56.48 | 10.5% |
| P7 | 42 | 25.13 | 39.06 | 0.891 | 3.38 | 11.17 | 12.23 | 23.32 | 54.79 | 2.7% |
| P7 | 7 | 24.88 | 38.50 | 0.894 | -4.20 | 8.56 | 14.26 | 19.90 | 57.66 | 7.1% |
| P7 | 123 | 24.37 | 38.32 | 0.895 | -2.83 | 9.35 | 12.67 | 21.10 | 55.28 | 16.2% |
| P7 | ortalama | 24.79 | 38.63 | 0.893 | -1.22 | 9.69 | 13.05 | 21.44 | 55.91 | 8.7% |
| B-R50v1+CA@L | 42 | 25.26 | 39.56 | 0.888 | -8.98 | 9.68 | 12.49 | 20.00 | 59.90 | 0.0% |
| B-R50v1+CA@L | 7 | 24.61 | 38.24 | 0.896 | -0.06 | 9.08 | 13.35 | 22.07 | 54.81 | 7.7% |
| B-R50v1+CA@L | 123 | 24.78 | 38.42 | 0.895 | 2.13 | 10.06 | 12.37 | 22.00 | 55.67 | 8.6% |
| B-R50v1+CA@L | ortalama | 24.88 | 38.74 | 0.893 | -2.30 | 9.61 | 12.74 | 21.36 | 56.79 | 5.4% |
| B-VGG16 | 42 | 24.96 | 38.25 | 0.896 | -4.72 | 9.92 | 13.04 | 20.45 | 57.38 | 3.9% |
| B-VGG16 | 7 | 25.30 | 38.39 | 0.895 | -4.62 | 10.14 | 13.16 | 21.03 | 57.83 | 12.8% |
| B-VGG16 | 123 | 25.07 | 38.35 | 0.895 | 1.58 | 11.48 | 12.38 | 22.40 | 55.02 | 62.7% |
| B-VGG16 | ortalama | 25.11 | 38.33 | 0.895 | -2.59 | 10.51 | 12.86 | 21.29 | 56.74 | 26.4% |
| B-R50v2 | 42 | 26.11 | 40.21 | 0.885 | -2.05 | 10.31 | 11.94 | 22.22 | 61.08 | 0.0% |
| B-R50v2 | 7 | 25.71 | 40.08 | 0.885 | -5.83 | 8.29 | 13.42 | 22.62 | 59.46 | 1.8% |
| B-R50v2 | 123 | 25.13 | 39.20 | 0.890 | -4.24 | 8.77 | 13.05 | 22.22 | 57.43 | 7.9% |
| B-R50v2 | ortalama | 25.65 | 39.83 | 0.887 | -4.04 | 9.12 | 12.80 | 22.35 | 59.33 | 3.2% |

`ortalama`: seed'ler üzerinden ortalanmış metrikler (MAE = görüntü başına seed-ortalamalı mutlak hatanın ortalaması).

## TÜBİTAK modeline göre karşılaştırma

Fark = MAE(model) − MAE(TÜBİTAK); negatif değer modelin daha iyi olduğunu gösterir. %95 GA: görüş düzeyine göre tabakalı görüntü düzeyinde bootstrap (10000 tekrar, seed 42). p: iki yönlü eşleştirilmiş Wilcoxon; Holm ailesi 6 karşılaştırma.

| Model | MAE (m) | TÜBİTAK MAE (m) | Fark (m) | %95 GA | p | Holm p | Anlamlı |
|---|---:|---:|---:|---|---:|---:|---|
| P5 | 25.31 | 25.13 | +0.17 | [-1.13, +1.48] | 0.569 | 1.000 | Hayır |
| P7 | 24.79 | 25.13 | -0.34 | [-1.61, +0.94] | 0.397 | 1.000 | Hayır |
| B-R50v1+CA@L | 24.88 | 25.13 | -0.25 | [-1.58, +1.08] | 0.408 | 1.000 | Hayır |
| B-VGG16 | 25.11 | 25.13 | -0.03 | [-1.14, +1.10] | 0.876 | 1.000 | Hayır |
| B-R50v2 | 25.65 | 25.13 | +0.51 | [-0.80, +1.86] | 0.656 | 1.000 | Hayır |
| P7 (dağıtım, seed 123) | 24.37 | 25.13 | -0.76 | [-2.21, +0.70] | 0.095 | 0.570 | Hayır |

Sınırlılık: görüntüler kamera veya sahne paylaşabilir; görüntü düzeyindeki aralıklar gerçek belirsizlikten dar olabilir.

## Yorum notu (sonuçlar görüldükten sonra elle eklendi, 29.11.2026)

500 m grubundaki ≥ 500 m tahmin oranı TÜBİTAK modelinde %93,3, finalistlerde seed ortalaması olarak %3,2–26,4 ve seed'ler arasında çok değişken (ör. B-VGG16: %3,9–62,7). Bu bir hata değil, başlangıç noktası farkıdır:

- TÜBİTAK modeli sentetik veriyle eğitilmiş VGG16'dan (`vgg16_baseline_best.pth`) başlatıldı; 500 m grubundaki tahminlerinin medyanı 560 m.
- Finalistler Bölüm 8.2 gereği ImageNet ağırlıklarından başlatıldı. FVEI eğitim kümesindeki en yüksek hedef 499 m olduğundan 500 m'nin üzerine nadiren çıkarlar (P7 ve B-VGG16 seed medyanları 448–510 m).

Dolayısıyla sentetik ön eğitim, kesin etiketli MAE'yi ölçülebilir biçimde iyileştirmese de modelin eğitim aralığının üst sınırını aşan görüş mesafelerini ayırt etmesine katkı sağlıyor olabilir. Bu karşılaştırma ön kayıtlı bir test değildir ve başlangıç noktası dışındaki farkları (seed, mimari) ayırmaz; betimleyici olarak raporlanır.

## Ek yorum notu: aynı mimaride başlangıç noktası (sonuçlar görüldükten sonra elle eklendi, 04.12.2026)

Yukarıdaki notta başlangıç noktası mimariden ayrılmıyordu. Bunu ayırmak için mevcut iki VGG16 modelinin 500 m grubundaki tahminleri karşılaştırıldı. İki model aynı mimariye ve aynı FVEI eğitim ayarlarına sahiptir; yalnızca başlangıç noktaları farklıdır. Görüntü kümesi aynıdır (900 görüntü).

| Model | Başlangıç | Kesin etiketli MAE (m) | ≥ 500 m oranı | Medyan tahmin (m) | Çeyrekler (m) |
|---|---|---:|---:|---:|---|
| TÜBİTAK VGG16 (`vgg16_fvei_block5_best.pth`) | Sentetik VGG16 | 25,13 | %93,3 | 560 | 532–597 |
| `vgg16_fvei_imagenet_lastblock_s42` | ImageNet | 24,33 | %54,1 | 504 | 479–528 |

Bu karşılaştırmanın sınırları:

- **Ön kayıtlı değildir.** Karşılaştırmaya, yukarıdaki 500 m farkı görüldükten sonra bakıldı.
- **Yeni bir test değerlendirmesi içermez.** Yalnızca 18.10.2026'da üretilmiş mevcut çıktılar okundu (`results/fvei/vgg16_fvei_ceiling_predictions.csv`, `results/fvei/runs/vgg16_fvei_imagenet_lastblock_s42/ceiling_predictions.csv`; görüntü bazlı oldukları için commit edilmez).
- **Her iki model de tek seed'dir.** ImageNet başlangıçlı VGG16'da bu oran seed'e göre çok değişkendir (B-VGG16: %3,9–62,7); %54,1 bu aralığın içinde, %93,3 dışındadır. Sentetik başlangıçlı modelin seed değişkenliği bilinmez. Sentetik başlangıç birden çok seed ile denenmedi, çünkü bu kilitli testte yeni değerlendirme gerektirir.
- **Hiçbir seçimi veya sonucu değiştirmez.** Makale modeli (P7), finalistler ve yukarıdaki karşılaştırma tablosu aynı kalır.

Sonuç: Aynı mimaride de sentetik başlangıçlı model 500 m üstünü daha sık ayırt etti. Bu, yukarıdaki açıklamayla tutarlıdır, ancak tek seed nedeniyle bir başlangıç etkisinin kanıtı sayılmaz. Kesin etiketli MAE'de sentetik başlangıcın avantajı yoktur.
