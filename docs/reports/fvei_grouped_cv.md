# FVEI gün-gruplu duyarlılık analizi (Bölüm 8.5)

Üretim: 2026-12-08: `python -m src.evaluation.fvei_grouped_cv leakage` ve `... analyze`

Protokol: `docs/EXTENDED_STUDY_PROTOCOL.md` Bölüm 8.5, adım 2–4. Kural §13'te 08.12.2026 satırıyla sabitlendi ve koşulardan önce commit edildi (a17a75d). Kod koşulardan önce commit edildi (345ab1f).

**Betimleyicidir, karar üretmez:** Makale modeli (P7, seed 123), finalistler, kilitli test raporu ve TÜBİTAK modeli değişmez. Hipotez testi ve anlamlılık etiketi yoktur. Kilitli test ve 500 m grubu bu analizde hiçbir modele verilmedi.

## Adım 2: kamera ve gün

- FVEI veri sahibi 07.12.2026'da tüm görüntülerin aynı sahneden geldiğini ve kamera indeksi olmadığını bildirdi.
- Bu nedenle tek kamera varsayıldı. Kamera-dışarıda-bırakma testi bu veriyle **yapılamaz** ve yapılmadı. Bu bir sınırlılıktır.
- Grup birimi **gündür**: damga OCR'ıyla okunan takvim tarihi. Adım 1'deki kör elle kontrolde OCR 100/100 doğruydu.

## Adım 3: kilitli bölmedeki zaman sızıntısı

Manifestteki görüntüler 254 güne yayılıyor. Eğitim 197, doğrulama 146, test 135 güne düşüyor. 500 m grubu 72 güne düşüyor.

| Ölçü | Kilitli test (482) | Doğrulama (480) | 500 m grubu (900) |
|---|---:|---:|---:|
| Aynı günde eğitim görüntüsü olan | 473 (%98.1) | 471 (%98.1) | 236 (%26.2) |
| En yakın eğitim karesine zaman farkı, medyan [Ç1, Ç3] | 6 dk [3, 12] | 6 dk [3, 12] | 1 589 dk [492, 3 841] |
| En yakın eğitim karesi ≤ 10 dk | %72.6 | %71.7 | %0.3 |
| En yakın eğitim karesi ≤ 60 dk | %94.8 | %93.1 | %4.4 |

Görüş düzeyine göre aynı günü paylaşan test görüntüleri:

| Düzey | 0 | 1 | 2 | 3 |
|---|---:|---:|---:|---:|
| Paylaşan | 118 / 118 | 127 / 127 | 118 / 119 | 110 / 118 |

Kilitli bölme rastgele yapıldığı için test görüntülerinin neredeyse tamamının birkaç dakika uzağında bir eğitim karesi bulunuyor. 500 m grubu büyük ölçüde başka günlerden geliyor.

## Adım 4: gruplu ve grupsuz CV

**Veri:** Eğitim + doğrulama, 2 725 görüntü, düzey 0–3.

**Bölmeler:** 5 dış kat. Her katta yaklaşık 1 745 görüntü eğitim, 436 iç doğrulama (en iyi epoch seçimi için) ve 545 test için kullanıldı.
- **Gruplu şema:** `StratifiedGroupKFold`, gün grupları. Hiçbir katta test günü eğitimde yok.
- **Grupsuz şema:** `StratifiedKFold`. Her katta test günlerinin 137–142'si eğitimde de var.

**Modeller:** P7 ve B-VGG16, Bölüm 8.2 ayarlarıyla ImageNet'ten yeniden eğitildi.
- Seed'ler: 42, 7, 123.
- Toplam 60 koşu; hepsi tamamlandı.
- En iyi epoch'u bütçenin sonuna (20) denk gelen koşu sayısı: 7 / 60. Dağılım: gruplu P7 3, grupsuz P7 2, grupsuz B-VGG16 2.

Her görüntü, test olduğu dış kattaki 3 seed modelinin tahmin ortalamasıyla tahmin edildi. Değerler metre cinsindendir. Güven aralıkları %95 düzeyindedir ve gün düzeyinde küme bootstrap'ıyla (10 000 tekrar, seed 42) hesaplandı.

### CV dışı hata

| Model | Şema | MAE | RMSE | Bias | MAE d0 | MAE d1 | MAE d2 | MAE d3 | Seed MAE aralığı |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| P7 | gruplu | 25.21 | 38.97 | −4.19 | 10.85 | 13.33 | 23.65 | 53.90 | 25.35–25.83 |
| P7 | grupsuz | 24.64 | 38.44 | −3.92 | 10.13 | 13.21 | 23.11 | 52.96 | 24.96–25.10 |
| B-VGG16 | gruplu | 25.37 | 39.21 | −6.11 | 10.55 | 14.58 | 22.94 | 54.25 | 25.58–25.70 |
| B-VGG16 | grupsuz | 24.88 | 38.73 | −5.93 | 9.79 | 13.99 | 22.46 | 54.14 | 25.04–25.18 |

### Gruplama etkisi

Gruplama etkisi = MAE(gruplu) − MAE(grupsuz). Aynı 2 725 görüntü üzerinde eşleştirilmiş olarak hesaplandı.

| Model | Etki | %95 GA | Göreli |
|---|---:|---|---:|
| P7 | +0.57 | [0.08, 1.07] | +%2.3 |
| B-VGG16 | +0.49 | [0.01, 0.98] | +%2.0 |

### Damga maskeleme

Damga bölgesi maskelendiğinde (yalnızca çıkarımda) MAE değişimi:

| Model | Şema | MAE değişimi | %95 GA | Ortalama mutlak tahmin kayması | %95 GA |
|---|---|---:|---|---:|---|
| P7 | gruplu | +0.18 | [−0.04, 0.40] | 3.02 | [2.80, 3.26] |
| P7 | grupsuz | +0.22 | [0.05, 0.38] | 2.80 | [2.64, 2.97] |
| B-VGG16 | gruplu | +0.36 | [0.10, 0.61] | 4.54 | [4.14, 4.93] |
| B-VGG16 | grupsuz | +0.63 | [0.30, 0.93] | 5.51 | [5.10, 5.89] |

Maskeleme bias'ı her durumda sıfıra doğru kaydırdı. Örneğin B-VGG16 grupsuz şemada bias −5.93'ten −1.76'ya indi.

## Yorum

1. **Zaman sızıntısı yaygın ama etkisi küçük.** Rastgele bölmede test görüntülerinin %98'i eğitimle aynı günü paylaşıyor. Buna rağmen günleri ayırmak MAE'yi yalnızca yaklaşık 0.5 m (%2) artırıyor. Güven aralıkları 0'ı kıl payı dışlıyor. Bu, kilitli testteki MAE değerlerinin (TÜBİTAK modeli 25.13 m, P7 24.79 m) aynı mertebede, yani birkaç yüzde iyimser olabileceğini düşündürür. Kilitli test eğitim + doğrulama verisinin tamamıyla değil, 2 245 görüntüyle eğitilmiş modellerden gelir; bu yüzden bu tahmin yaklaşık bir göstergedir.
2. **Sıralama değişmiyor.** Gruplu şemada da P7, B-VGG16'dan biraz düşük MAE veriyor (25.21 / 25.37). Fark, seed aralıklarıyla örtüşecek kadar küçük. Bu bulgu herhangi bir seçimi değiştirmez.
3. **Damga, kayda değer bir kısayol değil.** Maskeleme MAE'yi en fazla 0.6 m artırıyor ve tahminleri ortalama 3–6 m kaydırıyor. Maskeli girdi, modellerin eğitimde hiç görmediği bir dağılım değişikliğidir. Bu yüzden bu küçük artışın bir kısmı kısayol kullanımından değil, girdideki yapay değişiklikten kaynaklanıyor olabilir. Etkinin grupsuz şemada biraz daha büyük olması, modellerin damgadan aynı güne ait bir ipucu aldığıyla tutarlıdır, ama bunu kanıtlamaz.
4. **Sınırlılıklar:**
   - Tek kamera olduğu için sahne genellemesi ölçülemez.
   - Gün grupları gece yarısında bölünür.
   - Gruplu CV, kilitli testten farklı bir veri bölümü ve eğitim boyutu kullanır.

## Tekrar üretim

```powershell
python -m src.evaluation.fvei_grouped_cv leakage
python -m src.evaluation.fvei_grouped_cv train --zip-path "data/raw/fvei_source/fog open data.zip"
python -m src.evaluation.fvei_grouped_cv analyze
```

Toplu çıktılar `results/fvei/finalists/grouped_cv/` altındadır: `leakage.json`, `folds_summary.json`, `analysis.json`, `metrics.csv` ve koşu bazında `summary.json` ile `history.csv`. Gün ve kat atamaları ile görüntü bazlı tahminler, veri sahibinin isteği üzerine (07.12.2026) yayımlanmaz.
