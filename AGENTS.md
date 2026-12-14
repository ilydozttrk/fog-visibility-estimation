# Agent Instructions — fog-visibility-estimation

TÜBİTAK 2209-A projesi: VGG16 / ResNet50 transfer öğrenme ile sisli görüntülerden görüş mesafesi regresyonu. GitHub: https://github.com/ilydozttrk/fog-visibility-estimation

## Ortam

- Windows, Python sanal ortamı `.venv` (`.venv\Scripts\activate`).
- Tüm komutlar depo kökünden `python -m ...` biçiminde çalıştırılır (`src/training/dataloader.py` göreli `data/generated` yolu kullanır).
- Komut sırası ve tüm deneyler: `docs/REPRODUCIBILITY.md`. Veri setleri: `docs/DATASETS.md`.

## Kesin kurallar

1. **Kilitli FVEI test kümesi**: Test sonuçlarına bakarak hiperparametre, checkpoint, eğitim stratejisi veya **nihai model** değiştirme. `evaluate_fvei.py --force` kullanma. Model seçimi yalnızca validation MAE ile yapılır. (ImageNet→FVEI VGG16 testte biraz daha düşük MAE verdi; bu, nihai modeli değiştirmek için gerekçe DEĞİLDİR. Nihai model `vgg16_fvei_block5_best.pth` olarak kalır.) **Genişletilmiş çalışma** (`docs/EXTENDED_STUDY_PROTOCOL.md`): TÜBİTAK proje modeli `vgg16_fvei_block5_best.pth` değişmez ve Flask prototipi kullanıcının ayrı kararı olmadan değiştirilmez. Ayrı bir **makale modeli** yalnızca protokol Bölüm 8'e göre, FVEI doğrulama MAE'siyle seçilir; seçim, kilitli test değerlendirmesinden önce commit edilir.
2. **Mevcut checkpoint'lerin üzerine yazma**: `results/checkpoints/*_best.pth` dosyaları raporlanan sonuçların kaynağıdır. Yeni deneyler `results/checkpoints/fvei_runs/` ve `results/multiseed/` altına yazar. Genişletilmiş çalışmanın çıktıları yalnızca `results/cv/` ve `results/fvei/finalists/` altına yazılır.
3. `data/processed/fvei/fvei_final_split_manifest.csv` dosyasını yeniden üretme veya değiştirme.
4. `docs/reports/tubitak_final_report_*.md` ve `docs/reports/final_results_summary.md` dosyalarını kullanıcı açıkça istemedikçe düzenleme.
5. Veri seti görüntülerini (`data/raw`, `results/**/*.jpg`), `*.pth` dosyalarını FVEI split manifestini ve FVEI görüntü bazlı dosyaları (dosya adı, etiket, split/kat/gün ataması, tahmin, OCR okuması) commit etme; veri sahibi 07.12.2026'da metadata yayınlamaya izin vermedi, bu kural kalıcıdır. `codex/private-fvei-validation-backup` dalını push etme.
6. Commit öncesi `python scripts/sanitize_result_paths.py` çalıştır (mutlak `C:\...` yollarını temizler).
7. **Model seçim protokolü**: VGG16–ResNet50 kararı yalnızca `docs/MODEL_SELECTION_PROTOCOL.md` kuralına göre verilir. Protokolü, eşikleri veya `protocol_decision` fonksiyonunu sonuçları gördükten sonra değiştirme.
8. Sentetik deneylerde öğrenme oranı, batch size, kayıp fonksiyonu ve dondurma stratejisi önceki protokolle aynı kalır; yalnızca epoch bütçesi ve erken durdurma değişir.

## Tamamlanan işler

**Ekim 2026 çalışması (model seçim protokolü, commit bdb9623):** Yakınsama deneyleri (`vgg16_e200_p20`, `resnet50_e200_p20`, 5 seed) yapıldı; protokol kararı "VGG16 anlamlı düzeyde daha iyi" (uyarı: ResNet50'nin tüm seed'leri bütçe içinde yakınsamadı). Koşullu dikkat deneyi koşul sağlanmadığı için çalıştırılmadı. FVEI: nihai VGG16 25.13 m, `resnet50_fvei_synthetic_lastblock_s42` 27.48 m, `vgg16_fvei_imagenet_lastblock_s42` 24.33 m; Holm sonrası farklar anlamlı değil.

**Genişletilmiş çalışma (`docs/EXTENDED_STUDY_PROTOCOL.md`, Kasım 2026):**
- Ön kayıt 2689959, takvim sapması cbfdbc8 (son koşu günü 22.12.2026, gönderim 31.12.2026), CV altyapısı 0ba7e8d.
- Sentetik CV (Bölüm 6, 03760bd): 47 aday × 6 kat × 3 seed = 846 koşu. Sentetik kazanan W = P5; iç içe seçim hatası 60.47 m [49.69, 70.76]. Rapor: `docs/reports/cv_analysis.md`.
- FVEI finalistleri (Bölüm 8): P5, P7, B-R50v1+CA@L, B-VGG16, B-R50v2 (d03a0b7). Makale modeli doğrulama MAE'siyle **P7, seed 123** seçildi ve kilitli testten önce commit edildi (`results/fvei/finalists/selection.json`, bfcb13b).
- Kilitli test (Bölüm 8.4, 753a317): P7 3 seed 24.79 m, seed 123 24.37 m, TÜBİTAK modeli 25.13 m; hiçbir finalist TÜBİTAK modelinden Holm sonrası anlamlı farklı değil. Rapor: `docs/reports/fvei_locked_test.md`. Kilitli test yeniden değerlendirilmez; makale modeli P7 olarak kalır.
- Bölüm 8.5 OCR sınırı 18.12.2026'ya alındı (01306b0).
- LOEO (Bölüm 3.4) ve checkpoint'li birincil CV tekrarı (60c1050, 818e7db, d20a814): LOEO seçim hatası 75.87 m; tekrar 846/846 koşuda bire bir aynı. Raporlar: `docs/reports/cv_loeo.md`, `docs/reports/cv_reproducibility.md`.
- Kilitli test raporuna aynı mimaride başlangıç noktası notu eklendi (8f9924b; betimleyici, yeni değerlendirme yok).
- Bölüm 8.5 adım 1 (OCR, `src/evaluation/fvei_timestamp_ocr.py`; kural bd65023 ile kontrolden önce sabitlendi): 4 500 karenin damgası şablon eşleştirmesiyle okundu; kör elle kontrol 100/100 doğru (Wilson %95 GA [0.963, 1.0]), eşik ≥ 0.95 geçildi. `accuracy.json` yeniden puanlanmaz. Görüntü bazlı okumalar commit edilmez.
- Bölüm 8.5 adım 2–4 (§13 08.12.2026, a17a75d; kod 345ab1f): tek sahne (veri sahibi) → gün grupları, kamera-dışarıda-bırakma yapılamadı. Kilitli testin %98'i eğitimle aynı günü paylaşıyor (medyan en yakın kare 6 dk). Gruplu − grupsuz 5 katlı CV MAE: P7 +0.57 m [0.08, 1.07], B-VGG16 +0.49 m [0.01, 0.98] (~%2). Damga maskeleme MAE etkisi ≤ 0.6 m. Rapor: `docs/reports/fvei_grouped_cv.md`. Karar üretmez.
- Bölüm 9.1 ve 9.2 CIDET (§13 11.12.2026, 98c2a97; kod 37ae4bf; `src/evaluation/cv_external.py`): 846 checkpoint doğrulandı (en büyük fark 0.002 m). FRIDA sabit-MOR: homojen siste MAE 19–32 m; heterojen sis tüm 22 yapılandırmada tahmini yükseltiyor (K − U +21…+102 m; en az B-VGG16G ailesi, en çok B-R18/R34; P5 +54, P7 +49). CIDET Spearman ρ −0.02…0.58 (en iyi VGG16 tabanlılar ~0.57; P5 0.24, P7 0.30; B-R50v2 ailesi ~0); ölçek sıkışık (medyan tahmin 264–974 m, gerçek 3 146 m). Raporlar: `docs/reports/cv_frida_mor.md`, `docs/reports/cv_cidet.md`.
- Bölüm 9.3 (§13 11.12.2026, 349c3e9; kod accdaa3; `src/evaluation/cv_attention.py`): Grad-CAM ↔ fiziksel duyarlılık S = d t |J−A|: P5 ρ 0.58, VGG16 CA modelleri 0.33 (rastgele model ≤ 0.14; sağlamlık testini geçiyor). CA satır ağırlıkları ↔ S 0.18–0.25, ama rastgele modelde 0.57 → fiziksel öğrenme kanıtı değil. γ üç modelde de negatif (P5 −0.27, VGG ~−0.05): yüksek CA ağırlığı bastırır. CA-top satır silme rastgeleden az zararlı; S-satır ekleme rastgeleden iyi. Gökyüzü maskeleme MAE +26…+36 m. Rapor: `docs/reports/cv_attention.md`.
- Bölüm 9.4 (§13 11.12.2026, 1a90121; `src/evaluation/cv_complexity.py`): 47 aday, GTX 1650, batch 1, 2 tur × 200 ölçüm; parametre denetimi 47/47 aynı. Pratik öneri (en iyiler kümesinde en hızlı, %5 içinde en az parametre): **B-VGG11** (58.80 m, 7.15 ms; P5 51.05 m, 19.45 ms). Süre cephesi P5, P7, B-R50v1+CA@L, B-R50v1, B-VGG11, B-VGG11+CA@L, B-R18. VGG süreleri kararlı (tur farkı medyan %3.4); çoğu ResNet adayı 2. turda ~2 kat hızlı (belirsiz; öneriyi etkilemiyor). Ölçüm tekrarlanmaz. Ek kararlılık ölçümü (§13 12.12.2026, bdbee7d; kod 672488b; betimleyici, hiçbir sonucu değiştirmez): rastgele sırayla da VGG 23/24 kararlı, ResNet tabanlı 3/23 → oynaklık sıradan değil; batch 32 verimi kararlı (tur farkı medyan %1.7): B-R18 716, B-VGG11 239, P5 211, B-VGG16 120 görüntü/s. Makalede ResNet batch 1 süreleri aralık olarak, hız karşılaştırması batch 32 ile verilir. Rapor: `docs/reports/cv_complexity.md`.
- Bölüm 9.2 FROSI (§13 13.12.2026, 7e35236; `src/evaluation/cv_frosi.py`): 3 528 sisli görüntü (168 konum × 3 işaret × 7 düzey, 50–400 m), 5 model; 36 CV checkpoint doğrulandı. Sıralama iyi: ρ 0.71 (P7 FVEI), 0.80 (B-VGG16 FVEI), 0.44 (P7 sentetik CV), 0.83 (B-VGG16 sentetik CV), 0.86 (TÜBİTAK); dizi içi ρ 0.69–1.00. Tüm modeller görüşü düşük tahmin ediyor ve yüksek düzeylerde doyuyor (400 m'de medyan 108–221 m): MAE ölçek A 71–140 m, ölçek B 130–203 m. Ölçek etiketi (14.12.2026, kullanıcı onayı): Gruyer 14.12'de MVA 2015 makalesine yönlendirdi (görüş %5 kontrast, d = ln20/β) → ölçek B birincil, A duyarlılık; `cv_frosi.py relabel` yalnızca etiketi değiştirdi, sayılar aynı. 50 m düzeyi makalede yok (varsayım). Görüntü bazlı tahminler commit edilmez. Rapor: `docs/reports/cv_frosi.md`.

## Bekleyen işler (sırayla)

1. Makale (gönderim 31.12.2026): Türkçe dergi (kullanıcı kararı 13.12.2026; dergi henüz seçilmedi). Kaynak `docs/paper/makale_kaynak.md` ([@anahtar] atıfları), `python docs/paper/build_paper.py` ile `makale_taslagi.md` üretilir. Dergi seçilince kalıba aktarılacak.
2. Her commit öncesi `python scripts/sanitize_result_paths.py`. Commit ve push'u kullanıcı kendisi yapar; komutları ver.

## Bekleyen e-posta yanıtları (hatırlatmalar 02.12.2026'da gönderildi)

Veri seti yazışmaları kullanıcının Gmail hesabındadır; yanıt kontrolü oradan yapılır. Adresleri bu dosyaya yazma.

**Çalışmayı etkileyenler (veri alındı):**
- **FROSI — D. Gruyer (CC: J.-P. Tarel):** sis seviyeleri %5 kontrast eşiğine (V = 3/k) mı dayanıyor; `Mask/*.txt` sütunları (x, y, w, h, mesafe?); FRIDA/FRIDA2 ile sahne örtüşmesi, atıf ve kullanım koşulları. İlk soru 07.11.2026; hatırlatmalar 02.12 ve 12.12.2026 (sonuncusu yalnızca %5/%2 sorusuna odaklı, 18.12'ye kadar yanıt yoksa iki ölçek raporlanacağı bildirildi). **Yanıtladı (14.12.2026):** eşik için MVA 2015 makalesini ekledi (Belaroussi ve Gruyer; %5 kontrast). Mask sütunları, sahne örtüşmesi ve kullanım koşulları yanıtsız; teşekkür yanıtı kullanıcıda.
- **FVEI — Zhao Youting: YANITLADI (07.12.2026).** (a) 500 m etiketi "500 m veya üstü"; kesin değer metriklerinin dışında tutulur (kodumuz zaten böyle). (b) Tüm görüntüler aynı sahneden; kamera indeksi yok, görülmemiş kamera testi yapılamaz → §13 08.12.2026. (c) Metadata (dosya adları, etiketler, split atamaları, görüntü bazlı tahminler) yayınlanmayacak, gizli kalacak → kural 5 kalıcı. Makaleye ve raporlara atıf istendi. İki dosya adı (12.12.2026, kullanıcı kararı) README, `fvei_real_world_evaluation.md` ve araştırma günlüğünden kaldırıldı; `split_fvei.py` artık yol adlarının SHA-256 özetini kullanıyor (çıktı eski kodla bayt bayt aynı). Adlar eski commit'lerde (ce8e361, 446d793) duruyor; geçmiş yeniden yazılmadı.

**Yalnızca ileriki çalışma için (22.11.2026 sınırı geçtiği için §9.2'de kullanılamaz):**
- HKCHC-VD — Prof. Lo (ilk talep 25.10.2026).
- Otoyol veri seti (Sensors 2023) — Dr. Xiao, Dr. Sun (ilk talep 24.10.2026; makaledeki sorumlu yazar adresi ve bir CC adresi geri döndü).
- JS-FHVI / DG-FHVI — Dr. Guo, Prof. Huang (ilk talep 24.10.2026).
- FHVI — Dr. Yan, Dr. Xun (üç talep: 29.09, 02.10, 24.10.2026). 02.12'deki not "son" olarak gönderildi; tekrar yazılmaz.
