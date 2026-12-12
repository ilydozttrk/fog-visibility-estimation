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

## Yorum

1. **Doğruluk ile maliyet arasında belirgin bir denge var.** En doğru iki aday (P5, P7) hem süre hem parametre cephesinde. Ancak bu adaylar, en hızlı VGG'lerden yaklaşık 2.7 kat yavaş.
2. **Attention'ın maliyeti küçük.** Geç katmana eklenen SE, CA ve CBAM, toplam parametreyi VGG'lerde en fazla %0.22, ResNet'lerde en fazla %2.1 artırıyor. Kararlı VGG ölçümlerinde süre etkisi −%4 ile +%2 arasında, yani ölçüm gürültüsü düzeyinde.
3. **Daha derin VGG daha iyi değil.** VGG11, VGG13/16/19'dan hem daha doğru hem daha hızlı. Bu, Bölüm 6'daki MAE sıralamasıyla tutarlı.
4. **Eğitilebilir parametre sayısı ile CV MAE arasında basit bir ilişki yok.** Örneğin B-VGG16G ailesi yalnızca ~0.35 M eğitilebilir parametreyle ~64 m MAE veriyor, ~12.9 M eğitilebilir parametreli B-VGG16 ise 63.0 m.
5. **Sınırlılıklar:**
   - Süreler tek bir masaüstü GPU'da ve batch 1'de ölçüldü. Başka donanımda veya büyük batch'te sıralama değişebilir.
   - Çoğu ResNet adayının süresi belirsiz (yukarıya bakın).

## Tekrar üretim

```powershell
python -m src.evaluation.cv_complexity time
```
```powershell
python -m src.evaluation.cv_complexity analyze
```

Çıktılar `results/cv/complexity/` altında: `timing.csv` (her ölçüm), `timing_meta.json`, `complexity.csv`, `analysis.json`. Grafik: `figures/cv_complexity_pareto.png`.
