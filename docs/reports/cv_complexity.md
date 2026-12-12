# Karmaşıklık ve çıkarım süresi (Bölüm 9.4)

Üretim: 2026-12-12; `python -m src.evaluation.cv_complexity time` (9 dk), ardından `analyze`.

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 9.4. Uygulama kuralı, §13'teki 11.12.2026 satırıyla ölçümden önce sabitlendi (1a90121).

**Betimleyicidir.** Hipotez testi yoktur. W (P5), makale modeli (P7) ve hiçbir seçim değişmez.

## Kurulum

- **Kapsam:** 47 adayın tamamı.
- **Hazır değerler:** MAE, parametre sayıları ve en iyi epoch medyanı `results/cv/analysis/candidates.csv` dosyasından alındı (Bölüm 6).
- **Parametre denetimi:** Her model yeniden kuruldu ve parametreler sayıldı. 47 adayın hepsinde değerler `candidates.csv` ile birebir aynı.
- **Süre ölçümü:** Modelin tamamı (omurga + attention + başlık) ölçüldü.
  - Donanım ve yazılım: NVIDIA GeForce GTX 1650, PyTorch 2.13.0+cu126.
  - Ayarlar: fp32, batch 1, 224 × 224 girdi, `cudnn.benchmark = False`.
  - Görüntü okuma ve ön işleme süreye dahil değil.
  - İki tur: 1. tur aday sırasıyla, 2. tur ters sırayla. Her turda her aday için 20 ısınma ve 200 ölçüm. Toplam 400 ölçümün ortalaması, medyanı ve p95'i raporlanıyor.

## Sonuçlar

Kalın yazılanlar, en iyiler kümesindeki 14 adaydır. Pareto sütununda P, parametre cephesinde; S, süre cephesinde olduğunu gösterir.

| Aday | CV dışı MAE (m) | MOR ölçeği (m) | Toplam param. (M) | Eğitilebilir (M) | Medyan en iyi epoch | GPU ort. (ms) | Medyan | p95 | Tur 2 − Tur 1 (%) | Pareto (param./süre) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P5** | 51.05 | 39.09 | 24.75 | 1.246 | 162.5 | 19.45 | 18.08 | 27.74 | -9.6 | P / S |
| **P7** | 52.84 | 40.47 | 24.72 | 1.215 | 91 | 18.96 | 18.19 | 24.75 | -0.9 | P / S |
| **P6** | 54.37 | 41.64 | 24.75 | 1.246 | 108.5 | 19.29 | 18.43 | 26.76 | -6.5 | – / – |
| **B-R50v1+CA@L** | 55.85 | 42.77 | 25.02 | 1.512 | 100.5 | 14.51 | 16.04 | 23.68 | -51.2 | – / S |
| B-R50v1 | 55.90 | 42.80 | 24.62 | 1.115 | 161.5 | 13.30 | 14.03 | 21.77 | -50.0 | P / S |
| **B-R50v1+SE@L** | 56.43 | 43.22 | 25.15 | 1.639 | 88 | 13.39 | 15.09 | 19.56 | -47.2 | – / – |
| **B-R101+CA@L** | 58.51 | 44.81 | 44.01 | 1.512 | 79.5 | 34.26 | 32.43 | 44.89 | -5.9 | – / – |
| B-R50v1+CBAM@L | 58.53 | 44.82 | 25.15 | 1.639 | 99.5 | 14.56 | 15.92 | 24.94 | -55.4 | – / – |
| **B-VGG11** | 58.80 | 45.03 | 22.13 | 12.911 | 50 | 7.15 | 7.14 | 7.49 | +4.7 | P / S |
| **B-VGG11+CBAM@L** | 59.30 | 45.42 | 22.16 | 12.944 | 49 | 7.24 | 7.18 | 7.59 | +1.6 | – / – |
| **B-VGG11+CA@L** | 59.33 | 45.43 | 22.16 | 12.937 | 53 | 7.13 | 7.05 | 7.60 | +1.7 | – / S |
| **B-VGG11+SE@L** | 59.44 | 45.52 | 22.16 | 12.944 | 52 | 7.28 | 7.21 | 7.43 | -2.0 | – / – |
| P2 | 62.10 | 47.56 | 27.66 | 12.944 | 43.5 | 13.37 | 13.24 | 13.77 | -0.6 | – / – |
| P3 | 62.23 | 47.65 | 27.65 | 12.937 | 43 | 13.14 | 13.11 | 13.42 | +0.1 | – / – |
| B-R101 | 62.23 | 47.66 | 43.62 | 1.115 | 119.5 | 25.86 | 28.86 | 42.27 | -55.7 | – / – |
| P4 | 62.73 | 48.04 | 27.63 | 12.918 | 39 | 13.34 | 13.21 | 13.56 | +1.3 | – / – |
| P1 | 62.75 | 48.06 | 27.66 | 12.944 | 37 | 12.97 | 12.93 | 13.37 | +4.1 | – / – |
| B-VGG16+CA@L | 62.84 | 48.12 | 27.65 | 12.937 | 42.5 | 13.01 | 13.06 | 13.39 | -3.6 | – / – |
| B-VGG16 | 62.99 | 48.24 | 27.63 | 12.911 | 43.5 | 12.80 | 12.81 | 13.41 | +4.3 | – / – |
| B-R101+SE@L | 63.25 | 48.44 | 44.14 | 1.639 | 74 | 31.88 | 30.44 | 41.26 | -5.0 | – / – |
| B-VGG16+CBAM@L | 63.45 | 48.59 | 27.66 | 12.944 | 34.5 | 13.02 | 12.93 | 13.58 | -5.0 | – / – |
| B-VGG16+SE@L | 63.48 | 48.61 | 27.66 | 12.944 | 38 | 12.84 | 12.90 | 13.21 | -3.5 | – / – |
| B-R101+CBAM@L | 63.95 | 48.97 | 44.14 | 1.639 | 86.5 | 32.71 | 31.33 | 42.67 | +3.4 | – / – |
| **B-VGG16G+SE@L** | 64.03 | 49.04 | 15.08 | 0.361 | 141 | 12.57 | 12.56 | 12.81 | -0.9 | P / – |
| **B-VGG16G+CA@L** | 64.23 | 49.19 | 15.07 | 0.354 | 127.5 | 12.76 | 12.63 | 13.02 | -1.3 | P / – |
| **B-VGG16G** | 64.47 | 49.37 | 15.04 | 0.328 | 161.5 | 13.09 | 13.45 | 14.02 | +10.3 | P / – |
| B-VGG13+CA@L | 65.43 | 50.11 | 22.34 | 12.937 | 39 | 9.95 | 9.87 | 10.45 | -5.3 | – / – |
| B-VGG13 | 65.85 | 50.43 | 22.32 | 12.911 | 38.5 | 9.85 | 9.85 | 10.34 | +4.7 | – / – |
| **B-VGG16G+CBAM@L** | 66.07 | 50.59 | 15.08 | 0.361 | 105 | 12.75 | 12.73 | 13.10 | +0.2 | – / – |
| B-VGG13+CBAM@L | 66.20 | 50.70 | 22.35 | 12.944 | 36 | 9.64 | 9.57 | 10.13 | +3.2 | – / – |
| B-VGG13+SE@L | 66.57 | 50.98 | 22.35 | 12.944 | 37 | 9.65 | 9.55 | 10.12 | +3.2 | – / – |
| B-R50v2+CA@L | 66.85 | 51.19 | 25.02 | 1.512 | 106.5 | 19.22 | 18.10 | 25.53 | +4.7 | – / – |
| B-R50v2 | 67.79 | 51.91 | 24.62 | 1.115 | 139.5 | 15.10 | 15.00 | 25.88 | -43.5 | – / – |
| B-R50v2+CBAM@L | 70.30 | 53.84 | 25.15 | 1.639 | 95.5 | 13.79 | 15.71 | 20.61 | -47.3 | – / – |
| B-R50v2+SE@L | 70.46 | 53.96 | 25.15 | 1.639 | 81.5 | 13.94 | 15.19 | 23.04 | -50.0 | – / – |
| B-VGG19 | 71.55 | 54.79 | 32.94 | 12.911 | 49.5 | 16.55 | 16.40 | 17.72 | +6.3 | – / – |
| B-VGG19+CA@L | 71.57 | 54.81 | 32.96 | 12.937 | 42 | 16.32 | 16.35 | 16.95 | -3.7 | – / – |
| B-VGG19+SE@L | 71.61 | 54.84 | 32.97 | 12.944 | 51.5 | 16.16 | 16.17 | 16.76 | -3.6 | – / – |
| B-VGG19+CBAM@L | 71.63 | 54.85 | 32.97 | 12.944 | 33.5 | 16.16 | 16.20 | 16.49 | -1.8 | – / – |
| B-R34+SE@L | 73.57 | 56.34 | 21.65 | 0.361 | 93 | 9.79 | 10.79 | 14.47 | -43.3 | – / – |
| B-R34 | 74.83 | 57.30 | 21.61 | 0.328 | 126 | 10.00 | 10.34 | 15.66 | -44.3 | – / – |
| B-R34+CBAM@L | 75.65 | 57.93 | 21.65 | 0.361 | 86.5 | 10.25 | 9.28 | 17.09 | -45.2 | – / – |
| B-R18 | 76.96 | 58.93 | 11.50 | 0.328 | 120 | 6.13 | 6.97 | 9.95 | -47.0 | P / S |
| B-R34+CA@L | 77.23 | 59.14 | 21.64 | 0.354 | 88.5 | 10.95 | 11.75 | 18.33 | -49.4 | – / – |
| B-R18+SE@L | 78.31 | 59.97 | 11.54 | 0.361 | 89.5 | 6.16 | 6.48 | 10.23 | -56.2 | – / – |
| B-R18+CA@L | 79.52 | 60.89 | 11.53 | 0.354 | 97 | 6.54 | 7.23 | 11.42 | -50.4 | – / – |
| B-R18+CBAM@L | 80.81 | 61.89 | 11.54 | 0.361 | 85.5 | 6.76 | 7.34 | 10.89 | -58.6 | – / – |

![Pareto cepheleri](../../figures/cv_complexity_pareto.png)

**Pareto cepheleri:**
- **MAE–parametre:** P5, P7, B-R50v1, B-VGG11, B-VGG16G+SE@L, B-VGG16G, B-VGG16G+CA@L, B-R18.
- **MAE–süre:** P5, P7, B-R50v1+CA@L, B-R50v1, B-VGG11, B-VGG11+CA@L, B-R18.

**Pratik öneri (§13 kuralı, madde 5): B-VGG11.**
- En iyiler kümesinde en hızlı aday 7.13 ms (B-VGG11+CA@L).
- Buna %5'ten yakın dört aday var: B-VGG11 ve onun üç attention'lı sürümü.
- Bunlar arasında en az parametreli olan B-VGG11 (22.13 M).
- B-VGG11'in CV dışı MAE'si 58.80 m. Bu değer W'den (P5, 51.05 m) 7.8 m yüksek, ama P5'ten yaklaşık 2.7 kat hızlı (7.15 ms'ye karşı 19.45 ms).

## Ölçüm kararlılığı

İki turun ortalamaları arasındaki fark, mimariye göre çok farklı çıktı:

| Grup | Aday sayısı | Mutlak tur farkı, medyan | En büyük |
|---|---:|---:|---:|
| VGG tabanlı (P1–P4 dahil) | 24 | %3.4 | %10.3 |
| P5–P7 (ResNet-50 tabanlı) | 3 | %6.5 | %9.6 |
| B-R101 ailesi | 4 | %5.5 | %55.7 (B-R101) |
| B-R18/R34/R50 aileleri | 16 | %48.3 | %58.6 |

- B-R18/R34/R50 ailelerindeki 16 adaydan 15'i ve B-R101, 2. turda yaklaşık iki kat hızlı ölçüldü (tur farkı −%30'dan büyük). Bu modellerde p95 değerleri de yüksek.
- **Olası açıklama (doğrulanmadı):** Batch 1'de küçük ResNet'ler çok sayıda kısa GPU çekirdeği çalıştırır. Bu yüzden süreleri, çekirdekleri başlatan işlemcinin yüküne ve güç durumuna duyarlıdır. VGG'ler ise daha az sayıda, daha uzun çekirdekle GPU'ya bağlıdır ve kararlıdır.
- **Sonuç:** Bu ResNet adaylarının süreleri belirsizdir. Bu sürelerin iki tur ortalaması, tek bir tura göre daha az yanlıdır. Ama bu tablo, bu modeller için kesin bir hız sıralaması vermez.
- **Önerinin sağlamlığı:** Öneri bu belirsizlikten etkilenmiyor. Yalnızca 1. tur veya yalnızca 2. tur kullanılsa da, en iyiler kümesinde en hızlı dört aday B-VGG11 ailesidir. En hızlı ResNet adayı, 2. turda bile bu ailenin en yavaşından %26 daha yavaş (B-R50v1+SE@L 9.25 ms'ye karşı B-VGG11 7.32 ms). Bu ek denetim betimleyicidir; öneri kuralı iki turun ortalamasıyla uygulandı.
- Ölçüm protokol gereği bir kez yapıldı ve tekrarlanmadı.

## Ek kararlılık ölçümü (§13, 12.12.2026)

Bu bölüm, birincil ölçümdeki ResNet kararsızlığı görüldükten sonra eklendi. Kural ölçümden önce sabitlendi (bdbee7d), kod 672488b. **Betimleyicidir:** Birincil ölçüm, Pareto cepheleri ve B-VGG11 önerisi değişmez.

- **Batch 1, karışık sıra:** 5 tur; her turda adaylar rastgele sıraya konuldu (seed 42). Her turda her aday için 20 ısınma ve 100 ölçüm yapıldı.
  - "Kararlı" etiketi: tur ortalamalarının değişim katsayısı ≤ %10.
- **Batch 32 verimi:** 2 tur (düz ve ters sıra); her turda 5 ısınma ve 30 batch. 47 adayın hepsi belleğe sığdı.
- Süre: 26.6 dk; ayarlar birincil ölçümle aynı.

| Aile | Aday | Kararlı | Değişim katsayısı, medyan [aralık] | Batch 32 medyan (görüntü/s) |
|---|---:|---:|---|---:|
| VGG tabanlı (P1–P4 dahil) | 24 | 23 | %3.2 [1.0, 10.7] | 120 |
| P5–P7 | 3 | 0 | %24.9 [18.4, 27.5] | 199 |
| B-R18 ailesi | 4 | 0 | %30.0 [16.1, 35.2] | 712 |
| B-R34 ailesi | 4 | 1 | %15.2 [5.4, 21.6] | 393 |
| B-R50v1/v2 aileleri | 8 | 2 | %16.5 [5.3, 42.6] | 222 |
| B-R101 ailesi | 4 | 0 | %12.7 [11.3, 14.4] | 127 |

Aday bazında (batch 32 verimine göre sıralı):

| Aday | Batch 1 medyan (ms) | Tur ortalamaları [en küçük, en büyük] (ms) | Değişim katsayısı | Kararlı | Birincil ortalama (ms) | Batch 32 (görüntü/s) | Batch 32 tur farkı (%) |
|---|---:|---|---:|---|---:|---:|---:|
| B-R18 | 6.25 | [4.22, 8.83] | 33.0% | hayır | 6.13 | 716.1 | -2.4 |
| B-R18+SE@L | 7.34 | [4.04, 10.90] | 35.2% | hayır | 6.16 | 712.6 | -1.7 |
| B-R18+CA@L | 8.82 | [5.24, 11.46] | 26.9% | hayır | 6.54 | 710.6 | -1.7 |
| B-R18+CBAM@L | 8.04 | [6.77, 10.30] | 16.1% | hayır | 6.76 | 706.6 | -1.5 |
| B-R34+CA@L | 14.05 | [13.70, 18.22] | 11.3% | hayır | 10.95 | 394.6 | -1.5 |
| B-R34+SE@L | 12.79 | [13.74, 15.64] | 5.4% | evet | 9.79 | 394.0 | -1.9 |
| B-R34+CBAM@L | 14.16 | [13.01, 22.04] | 21.6% | hayır | 10.25 | 392.7 | -2.0 |
| B-R34 | 10.52 | [7.97, 14.04] | 19.2% | hayır | 10.00 | 390.6 | -2.7 |
| B-VGG11 | 6.97 | [6.97, 7.54] | 3.2% | evet | 7.15 | 238.7 | -0.2 |
| B-VGG11+SE@L | 7.00 | [7.18, 9.08] | 10.7% | hayır | 7.28 | 235.1 | -2.5 |
| B-VGG11+CA@L | 7.22 | [7.21, 7.60] | 2.1% | evet | 7.13 | 233.3 | -1.7 |
| B-VGG11+CBAM@L | 7.32 | [7.12, 7.95] | 4.6% | evet | 7.24 | 232.6 | -1.9 |
| B-R50v2+SE@L | 19.62 | [18.23, 23.10] | 9.8% | evet | 13.94 | 223.2 | -1.9 |
| B-R50v2 | 19.05 | [19.16, 22.12] | 5.3% | evet | 15.10 | 222.8 | -2.4 |
| B-R50v1+SE@L | 17.23 | [12.92, 21.76] | 20.1% | hayır | 13.39 | 222.8 | -2.1 |
| B-R50v1 | 16.52 | [11.12, 23.62] | 24.7% | hayır | 13.30 | 222.2 | -2.9 |
| B-R50v1+CA@L | 17.14 | [15.05, 20.94] | 12.9% | hayır | 14.51 | 221.3 | -2.1 |
| B-R50v1+CBAM@L | 18.13 | [17.87, 22.85] | 10.2% | hayır | 14.56 | 220.6 | -1.7 |
| B-R50v2+CBAM@L | 18.50 | [9.12, 22.87] | 29.9% | hayır | 13.79 | 219.0 | +0.9 |
| B-R50v2+CA@L | 17.57 | [8.72, 23.92] | 42.6% | hayır | 19.22 | 215.4 | -2.1 |
| P5 | 16.19 | [9.85, 22.50] | 27.5% | hayır | 19.45 | 210.8 | -3.7 |
| P7 | 18.77 | [16.78, 25.62] | 18.4% | hayır | 18.96 | 198.7 | -0.1 |
| P6 | 18.43 | [12.96, 25.11] | 24.9% | hayır | 19.29 | 197.2 | -7.9 |
| B-VGG13 | 9.67 | [9.58, 10.86] | 4.9% | evet | 9.85 | 152.8 | -2.3 |
| B-VGG13+SE@L | 9.63 | [9.52, 10.38] | 4.3% | evet | 9.65 | 151.5 | -2.4 |
| B-VGG13+CBAM@L | 9.68 | [9.59, 10.34] | 3.0% | evet | 9.64 | 148.9 | -1.6 |
| B-VGG13+CA@L | 9.76 | [9.72, 10.26] | 2.0% | evet | 9.95 | 148.8 | +0.0 |
| B-R101 | 33.34 | [27.45, 40.43] | 14.4% | hayır | 25.86 | 130.7 | -2.9 |
| B-R101+SE@L | 36.27 | [36.05, 49.22] | 13.8% | hayır | 31.88 | 127.3 | -0.5 |
| B-R101+CBAM@L | 36.21 | [34.45, 46.53] | 11.3% | hayır | 32.71 | 126.9 | -0.5 |
| B-R101+CA@L | 36.91 | [32.19, 44.80] | 11.5% | hayır | 34.26 | 124.5 | -5.0 |
| B-VGG16G+CA@L | 12.53 | [12.37, 12.93] | 1.9% | evet | 12.76 | 120.3 | -1.4 |
| B-VGG16G | 12.60 | [12.39, 13.43] | 3.3% | evet | 13.09 | 120.0 | -1.7 |
| B-VGG16G+SE@L | 12.82 | [12.46, 13.29] | 2.6% | evet | 12.57 | 119.8 | -0.1 |
| B-VGG16+CA@L | 12.71 | [12.76, 13.82] | 3.5% | evet | 13.01 | 119.8 | -1.5 |
| B-VGG16 | 12.55 | [12.47, 13.96] | 4.8% | evet | 12.80 | 119.6 | -0.9 |
| B-VGG16+SE@L | 12.74 | [12.58, 12.88] | 1.0% | evet | 12.84 | 119.4 | -0.4 |
| B-VGG16G+CBAM@L | 12.84 | [12.35, 13.71] | 4.2% | evet | 12.75 | 119.4 | -1.2 |
| B-VGG16+CBAM@L | 13.04 | [12.64, 13.87] | 3.5% | evet | 13.02 | 118.9 | +0.5 |
| P1 | 12.92 | [12.55, 13.51] | 3.5% | evet | 12.97 | 114.6 | -3.8 |
| P3 | 12.92 | [12.81, 13.48] | 2.1% | evet | 13.14 | 112.7 | -2.9 |
| P2 | 13.16 | [12.99, 13.75] | 2.4% | evet | 13.37 | 112.6 | -2.7 |
| P4 | 13.06 | [13.08, 13.94] | 2.7% | evet | 13.34 | 111.9 | -4.2 |
| B-VGG19+SE@L | 15.94 | [15.78, 17.01] | 3.2% | evet | 16.16 | 99.5 | -1.7 |
| B-VGG19+CA@L | 16.21 | [16.07, 16.74] | 1.6% | evet | 16.32 | 99.3 | -1.7 |
| B-VGG19+CBAM@L | 15.70 | [15.60, 16.22] | 1.5% | evet | 16.16 | 98.9 | -2.2 |
| B-VGG19 | 15.72 | [15.57, 17.11] | 4.0% | evet | 16.55 | 98.7 | -0.2 |

**Bulgular:**

1. **ResNet kararsızlığı sıradan kaynaklanmıyor.**
   - Rastgele sırayla da VGG adaylarının 24'ünden 23'ü kararlı, ResNet tabanlı 23 adaydan yalnızca 3'ü kararlı.
   - ResNet tur ortalamaları turdan tura düzensiz değişiyor. Örneğin B-R18: 4.6, 6.8, 8.8, 8.8, 4.2 ms.
   - Yani birincil ölçümdeki "2. tur daha hızlı" örüntüsü, sabit bir sıra etkisi değil. Batch 1'de ResNet süreleri bu sistemde doğası gereği oynak.
   - İşlemci tarafındaki çekirdek başlatma yükü olası bir açıklama, ama doğrulanmadı.
2. **Batch 32 verimi kararlı.** İki tur arasındaki fark medyan %1.7, en fazla %7.9. Bu ölçüm, mimarilerin GPU'daki gerçek hesaplama maliyetini daha güvenilir biçimde karşılaştırıyor.
3. **Hız sıralaması kullanım biçimine bağlı.**
   - Batch 32'de ResNet'ler çok daha verimli: B-R18 716, B-R34 ~393, ResNet-50 tabanlılar 199–223 görüntü/s.
   - VGG16 tabanlılar ise ~112–120 görüntü/s.
   - P5 (211 görüntü/s), batch 32'de B-VGG16'dan (120) yaklaşık 1.8 kat hızlı. Batch 1'de ise ondan yavaş.
   - B-VGG11 ile P5 arasındaki fark batch 1'de ~2.7 kat iken, batch 32'de yalnızca ~1.13 kat (239'a karşı 211 görüntü/s).
4. **Pratik öneri iki kullanım biçiminde de tutarlı.**
   - En iyiler kümesinde batch 32'de de en verimli dört aday B-VGG11 ailesi (233–239 görüntü/s).
   - Ancak sonraki adaylara fark küçük: B-R50v1+SE@L 223, P5 211 görüntü/s.
   - Toplu işlemede (ör. arşiv görüntülerinin işlenmesi) B-VGG11'in hız avantajı küçüktür. Bu durumda P5'in daha düşük MAE'si, hız farkına göre daha ağır basabilir.
   - Bu not betimleyicidir; öneri kuralı birincil ölçümle uygulandı.
5. **Makalede raporlama:**
   - VGG süreleri iki ölçümde de tutarlı. Ek ölçümün batch 1 medyanı, birincil ortalamadan en fazla %5 farklı.
   - ResNet'ler için batch 1 süreleri bir aralık olarak verilmeli (tur ortalamalarının en küçüğü–en büyüğü).
   - Mimariler arası hız karşılaştırması için batch 32 verimi kullanılmalı.

Tekrar üretim:

```powershell
python -m src.evaluation.cv_complexity supp-time
```
```powershell
python -m src.evaluation.cv_complexity supp-analyze
```

Çıktılar `results/cv/complexity/supplementary/` altında: `interleaved.csv`, `throughput.csv`, `round_orders.json`, `meta.json`, `stability.csv`, `analysis.json`.

## Yorum

1. **Doğruluk ile maliyet arasında belirgin bir denge var.** En doğru iki aday (P5, P7) hem süre hem parametre cephesinde. Ancak bu adaylar, en hızlı VGG'lerden yaklaşık 2.7 kat yavaş.
2. **Attention'ın maliyeti küçük.** Geç katmana eklenen SE, CA ve CBAM, toplam parametreyi VGG'lerde en fazla %0.22, ResNet'lerde en fazla %2.1 artırıyor. Kararlı VGG ölçümlerinde süre etkisi −%4 ile +%2 arasında, yani ölçüm gürültüsü düzeyinde.
3. **Daha derin VGG daha iyi değil.** VGG11, VGG13/16/19'dan hem daha doğru hem daha hızlı. Bu, Bölüm 6'daki MAE sıralamasıyla tutarlı.
4. **Eğitilebilir parametre sayısı ile CV MAE arasında basit bir ilişki yok.** Örneğin B-VGG16G ailesi yalnızca ~0.35 M eğitilebilir parametreyle ~64 m MAE veriyor, ~12.9 M eğitilebilir parametreli B-VGG16 ise 63.0 m.
5. **Sınırlılıklar:**
   - Süreler tek bir masaüstü GPU'da ve batch 1'de ölçüldü. Başka donanımda veya büyük batch'te sıralama değişebilir.
   - Batch 1'de çoğu ResNet adayının süresi oynak; ek kararlılık ölçümü bunun sıradan kaynaklanmadığını gösterdi. Mimariler arası hız karşılaştırması için batch 32 verimi daha güvenilir.

## Tekrar üretim

```powershell
python -m src.evaluation.cv_complexity time
```
```powershell
python -m src.evaluation.cv_complexity analyze
```

Çıktılar `results/cv/complexity/` altında: `timing.csv` (her ölçüm), `timing_meta.json`, `complexity.csv`, `analysis.json`. Grafik: `figures/cv_complexity_pareto.png`.
