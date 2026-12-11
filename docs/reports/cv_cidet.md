# CIDET sıralama testi (Bölüm 9.2, CIDET kısmı)

Üretim: 2026-12-11: `python -m src.evaluation.cv_external infer` ve `... analyze`

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 9.2. Uygulama kuralı §13'te 11.12.2026 satırıyla sabitlendi (98c2a97). Kod çıkarımdan önce commit edildi (37ae4bf).

**Betimleyicidir, karar üretmez.** Hipotez testi ve anlamlılık etiketi yoktur. Ham MAE raporlanmaz, çünkü CIDET etiketleri modellerin eğitim aralığının çok dışındadır.

## Kurulum

- **Veri:** CIDET VO3, önceki denetimden geçen 977 görüntü (tek sabit kamera).
  - Etiket: `visibility estimation average`, 84–3 915 m, medyan 3 146 m.
  - 56 farklı değer, 277 gün.
  - Hiçbir model CIDET'te eğitilmedi; 977 görüntünün hepsi dış testtir.
- **Modeller:** 47 adayın tamamı. Her görüntü, adayın 6 kat × 3 seed = 18 CV modelinin tahmin ortalamasıyla tahmin edildi. 846 checkpoint'in hepsi sentetik test tahminlerini yeniden üreterek doğrulandı (en büyük fark 0.002 m).
- **Birincil ölçü:** 977 görüntüde Spearman ρ. %95 GA gün düzeyinde küme bootstrap'ıyla hesaplandı (10 000 tekrar, seed 42).
- **İkincil ölçüler:**
  - etiketi ≤ 1 000 m olan 205 görüntüde ρ;
  - CIDET geçici test kümesindeki 145 görüntüde ρ.
- **Eğitim aralığı:** Sentetik eğitim verisi 50–800 m arasındadır.

## Sonuçlar

Sıra ρ'ya göredir. "9.1" sütunu, Bölüm 9.1'in 22 yapılandırmasını işaretler.

| Aday | 9.1 | ρ (977) | %95 GA | ρ (≤ 1 000 m, 205) | ρ (geçici test, 145) | Medyan tahmin (m) | p95 tahmin (m) |
|---|---|---:|---|---:|---:|---:|---:|
| P4 |  | 0.576 | [0.471, 0.668] | 0.700 | 0.406 | 526 | 663 |
| P2 |  | 0.576 | [0.469, 0.668] | 0.701 | 0.408 | 530 | 668 |
| P3 |  | 0.575 | [0.468, 0.667] | 0.700 | 0.404 | 533 | 674 |
| P1 |  | 0.574 | [0.467, 0.667] | 0.702 | 0.406 | 516 | 648 |
| B-VGG16+CA@L |  | 0.571 | [0.465, 0.664] | 0.700 | 0.400 | 522 | 661 |
| B-VGG16 | ✓ | 0.571 | [0.464, 0.664] | 0.701 | 0.399 | 519 | 654 |
| B-VGG16+CBAM@L |  | 0.571 | [0.464, 0.664] | 0.700 | 0.401 | 516 | 651 |
| B-VGG16+SE@L |  | 0.571 | [0.464, 0.664] | 0.700 | 0.401 | 523 | 659 |
| B-VGG19+CA@L |  | 0.547 | [0.436, 0.645] | 0.723 | 0.446 | 264 | 328 |
| B-VGG19+CBAM@L |  | 0.545 | [0.434, 0.642] | 0.723 | 0.449 | 267 | 332 |
| B-VGG19 | ✓ | 0.545 | [0.433, 0.642] | 0.725 | 0.449 | 267 | 333 |
| B-VGG19+SE@L |  | 0.544 | [0.433, 0.641] | 0.726 | 0.443 | 268 | 333 |
| B-VGG13 | ✓ | 0.533 | [0.420, 0.635] | 0.694 | 0.483 | 490 | 656 |
| B-VGG13+CA@L |  | 0.532 | [0.419, 0.633] | 0.694 | 0.479 | 491 | 660 |
| B-VGG13+SE@L |  | 0.531 | [0.417, 0.633] | 0.692 | 0.482 | 489 | 657 |
| B-VGG13+CBAM@L |  | 0.530 | [0.417, 0.632] | 0.690 | 0.480 | 487 | 653 |
| B-R34+CA@L |  | 0.515 | [0.398, 0.618] | 0.607 | 0.260 | 689 | 832 |
| B-R34+SE@L |  | 0.512 | [0.392, 0.618] | 0.611 | 0.286 | 688 | 826 |
| B-R34 | ✓ | 0.504 | [0.386, 0.609] | 0.618 | 0.255 | 680 | 853 |
| B-R34+CBAM@L |  | 0.497 | [0.379, 0.603] | 0.587 | 0.258 | 660 | 812 |
| B-R101 | ✓ | 0.478 | [0.359, 0.586] | 0.642 | 0.341 | 588 | 718 |
| B-R101+CA@L | ✓ | 0.464 | [0.336, 0.578] | 0.672 | 0.358 | 573 | 689 |
| B-R101+CBAM@L |  | 0.459 | [0.342, 0.566] | 0.638 | 0.294 | 538 | 686 |
| B-VGG11 | ✓ | 0.459 | [0.339, 0.569] | 0.722 | 0.347 | 607 | 771 |
| B-VGG11+CA@L | ✓ | 0.459 | [0.339, 0.569] | 0.723 | 0.345 | 613 | 779 |
| B-VGG11+SE@L | ✓ | 0.458 | [0.339, 0.568] | 0.723 | 0.346 | 607 | 775 |
| B-VGG11+CBAM@L | ✓ | 0.457 | [0.338, 0.567] | 0.722 | 0.341 | 611 | 776 |
| B-R101+SE@L |  | 0.456 | [0.330, 0.570] | 0.636 | 0.331 | 564 | 682 |
| B-VGG16G+CA@L | ✓ | 0.360 | [0.228, 0.483] | 0.650 | 0.216 | 974 | 1267 |
| B-VGG16G+SE@L | ✓ | 0.355 | [0.223, 0.479] | 0.651 | 0.218 | 922 | 1205 |
| B-VGG16G | ✓ | 0.350 | [0.220, 0.474] | 0.639 | 0.199 | 912 | 1218 |
| P6 | ✓ | 0.328 | [0.202, 0.446] | 0.486 | 0.033 | 811 | 928 |
| B-VGG16G+CBAM@L | ✓ | 0.326 | [0.194, 0.449] | 0.628 | 0.161 | 861 | 1136 |
| B-R18+CA@L |  | 0.306 | [0.183, 0.417] | 0.450 | 0.051 | 435 | 500 |
| B-R18+SE@L |  | 0.304 | [0.182, 0.414] | 0.392 | 0.130 | 296 | 387 |
| P7 (makale) | ✓ | 0.302 | [0.178, 0.416] | 0.408 | 0.014 | 738 | 834 |
| B-R50v1+CA@L | ✓ | 0.289 | [0.162, 0.406] | 0.416 | 0.011 | 792 | 886 |
| B-R18 | ✓ | 0.283 | [0.157, 0.397] | 0.413 | 0.097 | 373 | 454 |
| B-R18+CBAM@L |  | 0.260 | [0.134, 0.377] | 0.385 | 0.079 | 294 | 365 |
| P5 (W) | ✓ | 0.241 | [0.110, 0.364] | 0.434 | -0.036 | 894 | 1043 |
| B-R50v1+SE@L | ✓ | 0.234 | [0.105, 0.355] | 0.400 | -0.017 | 774 | 871 |
| B-R50v1+CBAM@L |  | 0.207 | [0.079, 0.329] | 0.388 | -0.054 | 768 | 862 |
| B-R50v1 | ✓ | 0.164 | [0.031, 0.294] | 0.441 | -0.098 | 847 | 976 |
| B-R50v2 | ✓ | 0.109 | [-0.015, 0.228] | 0.493 | -0.028 | 607 | 709 |
| B-R50v2+CBAM@L |  | 0.057 | [-0.064, 0.178] | 0.453 | -0.074 | 560 | 649 |
| B-R50v2+SE@L |  | 0.049 | [-0.073, 0.170] | 0.469 | -0.065 | 541 | 635 |
| B-R50v2+CA@L |  | -0.024 | [-0.140, 0.089] | 0.369 | -0.075 | 567 | 659 |

**Referans:** TÜBİTAK sentetik VGG16'sının (`vgg16_baseline_best.pth`) mevcut sıfır-atış tahminleriyle aynı 145 geçici test görüntüsünde ρ = **0.420**. Bu tahminler yeniden çalıştırılmadı. Aynı görüntülerde CV'deki B-VGG16'nın ρ'su 0.399'dur.

## Yorum

1. **Modeller CIDET'te görüşü orta düzeyde sıralayabiliyor, ama ölçek tamamen sıkışık.**
   - En iyi ρ yaklaşık 0.58'dir.
   - Medyan tahminler 264–974 m arasında; gerçek medyan 3 146 m.
   - Bu, sonuçları görmeden önce beklenen bir durumdu: modeller 800 m'nin üstünü hiç görmedi.
2. **Eğitim aralığına yakın bölgede sıralama daha iyi.** Etiketi ≤ 1 000 m olan 205 görüntüde ρ 0.37–0.73 arasında. VGG11, VGG13, VGG16 ve VGG19 aileleri yaklaşık 0.69–0.73 ile en üstte.
3. **Mimariler arasında belirgin ayrım var.**
   - En üstte VGG16 tabanlı adaylar (P1–P4, B-VGG16 ve attention'lı türevleri; ρ ≈ 0.57) ile VGG19 ve VGG13 aileleri (ρ ≈ 0.53–0.55) var.
   - ResNet50 tabanlı adaylar en altta. B-R50v2 ailesinde ρ yaklaşık 0; GA'lar 0'ı içeriyor.
   - Sentetik kazanan P5'te ρ = 0.241, makale modeli P7'de ρ = 0.302.
   - Sentetik CV'de en iyi olan adayların CIDET sıralamasında geride kalması dikkat çekici. Ancak bu gözlem ön kayıtlı değildir ve iki sıralama arasındaki ilişki hesaplanmadı.
4. **Attention etkisi çoğunlukla küçük.** Aynı omurganın SE, CBAM ve CA türevleri ana omurgaya göre şu kadar farklı ρ veriyor:
   - VGG11/13/16/19: 0.005'ten az.
   - VGG16G, R18, R34 ve R101: en fazla yaklaşık 0.025.
   - ResNet50'de fark daha büyük, ama yönü tutarlı değil. B-R50v1'de 0.164'ten 0.207–0.289'a çıkıyor; B-R50v2'de 0.109'dan −0.024–0.057'ye iniyor.
5. **TÜBİTAK modeliyle tutarlı.** TÜBİTAK sentetik VGG16'sı (0.420) ile CV'deki B-VGG16 (0.399), aynı 145 görüntüde benzer ρ veriyor.
6. **Sınırlılıklar:**
   - CIDET tek bir kameradır.
   - Etiketler gün içi ortalamalardır: 56 farklı değer var ve aynı günün görüntüleri büyük ölçüde aynı etiketi taşır.
   - Bu yüzden ρ büyük ölçüde günler arası sıralamayı ölçer. Gün düzeyinde bootstrap bunu hesaba katar.

## Tekrar üretim

```powershell
python -m src.evaluation.cv_external infer
python -m src.evaluation.cv_external analyze
```

Toplu çıktılar: `results/cv/external/cidet/analysis.json` ve `summary.csv`. Görüntü bazlı tahminler commit edilmez.
