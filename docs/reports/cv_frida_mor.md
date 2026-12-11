# FRIDA sabit-MOR testi (Bölüm 9.1)

Üretim: 2026-12-11: `python -m src.evaluation.cv_external infer` ve `... analyze`

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 9.1. Uygulama kuralı §13'te 11.12.2026 satırıyla sabitlendi (98c2a97). Kod çıkarımdan önce commit edildi (37ae4bf).

**Betimleyicidir, karar üretmez:** W (P5), finalistler, makale modeli (P7) ve diğer raporlar değişmez. Hipotez testi ve anlamlılık etiketi yoktur.

## Kurulum

- **Veri:** FRIDA (18) ve FRIDA2 (66) sahnelerinin dört sisli görüntüsü, toplam 84 × 4 = 336 görüntü:
  - U080: homojen
  - K080: heterojen
  - L080: bulutlu homojen
  - M080: bulutlu heterojen
- **Gerçek görüş:** Dört türde de MOR 80 m. Bu, proje ölçeğinde (%2 kontrast) **104.4 m**'dir. Tablodaki değerler proje ölçeğindedir; MOR karşılığı için 0.7658 ile çarpılır.
- **Modeller:** Birincil CV'nin checkpoint'leri. Her sahne yalnızca o sahneyi (ve grubunu) eğitimde ve iç doğrulamada görmemiş dış katın 3 seed modelinin ortalamasıyla tahmin edildi.
- **Model doğrulaması:** 846 checkpoint'in her biri, kaydedilmiş sentetik test tahminlerini yeniden üretti. En büyük fark 0.002 m (`results/cv/external/verification.json`).
- **Güven aralıkları:** %95 düzeyinde, 70 CV grubu üzerinden küme bootstrap'ı (10 000 tekrar, seed 42).
- Sentetik eğitim verisi yalnızca **homojen** sis içerir (Koschmieder, beyaz atmosferik ışık; düzeyler 50–800 m).

## Sonuçlar

Hücrelerde medyan tahmin / 104.4 m'ye MAE verilir (m). Kaymalar sahne başına eşleştirilmiş farkların ortalamasıdır, yanında %95 GA.

| Yapılandırma | U080 homojen | K080 heterojen | L080 bulutlu hom. | M080 bulutlu het. | K − U | M − L | L − U | M − K |
|---|---|---|---|---|---|---|---|---|
| B-VGG11 | 118.4 / 29.3 | 170.5 / 80.5 | 138.9 / 44.5 | 196.2 / 96.7 | 58.4 [46.3, 73.7] | 54.8 [41.5, 71.4] | 22.1 | 18.4 |
| B-VGG11+SE@L | 118.0 / 29.1 | 168.8 / 79.7 | 140.5 / 44.1 | 196.0 / 95.9 | 57.4 [45.3, 72.5] | 54.1 [41.1, 70.7] | 21.8 | 18.6 |
| B-VGG11+CBAM@L | 117.8 / 29.3 | 169.1 / 80.4 | 140.8 / 44.4 | 195.2 / 96.5 | 57.8 [45.7, 72.9] | 54.4 [41.4, 70.9] | 21.7 | 18.3 |
| B-VGG11+CA@L | 116.8 / 29.2 | 169.0 / 80.8 | 140.6 / 44.5 | 196.6 / 97.0 | 58.6 [46.5, 73.7] | 54.8 [41.7, 71.3] | 22.2 | 18.5 |
| B-VGG13 | 120.7 / 29.9 | 169.3 / 75.7 | 142.4 / 46.8 | 195.1 / 97.7 | 52.9 [40.4, 67.9] | 51.7 [37.5, 68.9] | 25.2 | 24.0 |
| B-VGG16 | 123.3 / 28.2 | 148.5 / 72.5 | 143.7 / 42.2 | 166.5 / 87.8 | 44.8 [29.3, 65.3] | 44.2 [26.4, 67.6] | 21.2 | 20.5 |
| B-VGG16G | 110.8 / 26.6 | 119.7 / 63.9 | 129.0 / 36.3 | 141.6 / 69.3 | 26.0 [10.0, 45.9] | 27.2 [10.7, 48.3] | 14.5 | 15.7 |
| B-VGG16G+SE@L | 111.6 / 26.0 | 115.9 / 60.3 | 127.8 / 33.9 | 129.8 / 65.4 | 21.4 [6.2, 40.4] | 23.2 [7.5, 43.4] | 12.4 | 14.3 |
| B-VGG16G+CBAM@L | 113.4 / 26.0 | 117.2 / 62.2 | 126.0 / 34.2 | 128.9 / 67.5 | 22.2 [6.2, 42.8] | 23.2 [6.7, 44.9] | 12.6 | 13.6 |
| B-VGG16G+CA@L | 117.6 / 31.4 | 130.9 / 71.8 | 134.5 / 42.2 | 149.2 / 78.2 | 32.5 [15.0, 54.7] | 31.7 [13.3, 55.3] | 17.2 | 16.4 |
| B-VGG19 | 124.3 / 32.2 | 149.5 / 74.7 | 140.5 / 46.2 | 165.1 / 92.6 | 48.7 [31.0, 70.8] | 49.3 [30.5, 72.6] | 20.4 | 21.0 |
| B-R18 | 110.3 / 25.0 | 184.2 / 115.8 | 122.7 / 35.3 | 208.2 / 134.6 | 101.6 [80.8, 125.6] | 101.5 [78.9, 127.3] | 20.4 | 20.3 |
| B-R34 | 108.3 / 29.6 | 169.0 / 107.4 | 124.7 / 42.1 | 202.3 / 135.5 | 87.4 [68.4, 109.6] | 96.1 [74.0, 122.5] | 23.2 | 31.9 |
| B-R50v1 | 109.6 / 20.8 | 143.2 / 74.9 | 139.7 / 47.0 | 174.7 / 103.3 | 52.3 [35.8, 71.6] | 55.1 [36.6, 77.5] | 33.8 | 36.6 |
| B-R50v1+SE@L | 107.4 / 18.6 | 132.7 / 68.5 | 139.6 / 42.7 | 168.8 / 96.8 | 45.9 [30.1, 63.8] | 51.1 [33.9, 71.2] | 31.5 | 36.8 |
| B-R50v1+CA@L | 109.8 / 25.1 | 153.2 / 82.9 | 151.1 / 54.9 | 189.1 / 115.5 | 62.9 [45.4, 83.9] | 61.0 [41.2, 84.8] | 38.9 | 36.9 |
| B-R50v2 | 111.2 / 24.2 | 134.1 / 54.0 | 142.5 / 52.1 | 164.9 / 84.7 | 30.3 [16.3, 46.7] | 29.9 [14.4, 48.5] | 38.9 | 38.5 |
| B-R101 | 110.5 / 20.2 | 143.3 / 68.8 | 137.2 / 46.2 | 173.9 / 95.0 | 52.7 [39.9, 67.7] | 52.9 [40.2, 67.1] | 33.8 | 34.0 |
| B-R101+CA@L | 112.7 / 21.1 | 174.6 / 91.2 | 151.9 / 57.5 | 206.0 / 131.7 | 77.2 [62.3, 95.0] | 76.6 [62.2, 93.8] | 43.8 | 43.1 |
| P5 (W) | 107.4 / 20.2 | 146.0 / 73.9 | 138.1 / 45.1 | 168.5 / 101.2 | 53.6 [36.0, 74.7] | 55.4 [36.7, 78.3] | 32.2 | 34.1 |
| P6 | 110.3 / 19.3 | 143.6 / 71.6 | 145.4 / 46.7 | 184.3 / 103.0 | 51.5 [36.0, 70.1] | 54.6 [36.9, 75.9] | 35.7 | 38.8 |
| P7 | 107.3 / 24.1 | 145.2 / 70.2 | 156.0 / 65.6 | 199.3 / 118.1 | 49.0 [35.2, 64.8] | 52.0 [37.1, 69.4] | 55.4 | 58.5 |

## Yorum

1. **Homojen siste modeller doğruya yakın.** U080'de medyan tahminler 107–124 m, MAE 19–32 m. Medyan işaretli hata +3 ile +20 m arasında. Bu, eğitimdeki sis türüyle aynı türdür.
2. **Heterojen sis, bütün modellerde görüşün olduğundan uzun tahmin edilmesine yol açıyor.**
   - K − U kayması 22 yapılandırmanın hepsinde pozitif; ortalamalar +21 ile +102 m arasında ve GA'ların hiçbiri 0'ı içermiyor.
   - M − L kayması da aynı yönde.
   - MAE heterojen siste (K080) 54–116 m'ye, bulutlu heterojen siste (M080) 65–136 m'ye çıkıyor.
   - Sahne medyanlarında kayma daha küçük (K − U: 1–79 m). Yani etki birkaç sahnede çok büyük, ama yön tutarlı.
3. **Bulut da tahminleri yükseltiyor.** L − U ve M − K kaymaları +12 ile +59 m arasında.
4. **Yapılandırmalar arasında fark büyük.**
   - En az etkilenenler: B-VGG16G ailesi (GAP başlıklı VGG16). K − U ortalaması +21 ile +33 m, medyanı 1–10 m.
   - En çok etkilenenler: B-R18 ve B-R34 (+87 ile +102 m).
   - Sentetik kazanan P5: +53.6 m [36.0, 74.7]. Makale modeli P7: +49.0 m [35.2, 64.8].
   - Attention eklemek kaymayı sistematik olarak azaltmıyor. Örneğin B-R101'de +52.7 m, B-R101+CA@L'de +77.2 m.
5. **Sınırlılıklar:**
   - FRIDA'nın sisli görüntüleri de sentetiktir. Gerçek heterojen sisin davranışını yalnızca yaklaşık olarak temsil eder.
   - Sahneler, modellerin sentetik eğitimde gördüğü sahnelerle aynı kaynaktan gelir. Sızıntı, kat eşlemesiyle önlendi.

## Tekrar üretim

```powershell
python -m src.evaluation.cv_external infer
python -m src.evaluation.cv_external analyze
```

Toplu çıktılar: `results/cv/external/verification.json`, `results/cv/external/frida_mor/analysis.json` ve `summary.csv`. Görüntü bazlı tahminler commit edilmez.
