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
5. Veri seti görüntülerini (`data/raw`, `results/**/*.jpg`), `*.pth` dosyalarını ve lisans netleşene kadar FVEI split manifestini ile FVEI görüntü bazlı tahmin CSV'lerini commit etme. `codex/private-fvei-validation-backup` dalını push etme.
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

## Bekleyen işler (sırayla)

1. `src/training/train_synthetic_cv.py`: LOEO modu (Bölüm 3.4) ve başlık + attention checkpoint kaydı. Birincil CV koşuları checkpoint kaydetmedi; Bölüm 9.1–9.3 için 846 koşu aynı ayar ve seed'lerle, checkpoint kaydederek yeniden eğitilecek. §13 satırı koşulardan **önce** commit edilir. Bölüm 6 sonuçları ve seçimler orijinal koşulardan gelir, değişmez. Yeni çıktılar mevcut `results/cv/primary/` dosyalarının üzerine yazmaz.
2. LOEO koşuları (11 yapılandırma × 4 ortam katı), ardından checkpoint'li yeniden eğitim; tekrarlanabilirlik kontrolü (yeni ve orijinal doğrulama MAE'si).
3. Bölüm 8.5: OCR betiği ve 100 görüntülük elle kontrol (kullanıcı). Doğruluk ≥ %95 ve 18.12.2026'ya kadar sağlanırsa adım 3–4 (P7 ve B-VGG16 gruplu koşular); değilse sınırlılık olarak raporlanır.
4. Bölüm 9.1 (FRIDA sabit-MOR), 9.2 (CIDET Spearman; FROSI yanıtı beklenmektedir), 9.3 (attention ve Grad-CAM), 9.4 (karmaşıklık).
5. README'de ayrı "genişletilmiş çalışma" bölümü; makale (gönderim 31.12.2026).
6. Her commit öncesi `python scripts/sanitize_result_paths.py`. Commit ve push'u kullanıcı kendisi yapar; komutları ver.

## Bekleyen e-posta yanıtları (hatırlatmalar 02.12.2026'da gönderildi)

Veri seti yazışmaları kullanıcının Gmail hesabındadır; yanıt kontrolü oradan yapılır. Adresleri bu dosyaya yazma.

**Çalışmayı etkileyenler (veri alındı, sorular yanıtsız):**
- **FROSI — D. Gruyer (CC: J.-P. Tarel):** sis seviyeleri %5 kontrast eşiğine (V = 3/k) mı dayanıyor; `Mask/*.txt` sütunları (x, y, w, h, mesafe?); FRIDA/FRIDA2 ile sahne örtüşmesi, atıf ve kullanım koşulları. İlk soru 07.11.2026. Yanıt Bölüm 9.2 FROSI dış testini etkiler.
- **FVEI — Zhao Youting:** 500 m etiketi "≥ 500 m" mi; görüntü başına kamera indeksi (1/2/3); yalnızca metadata (dosya adı, etiket, split, tahmin) yayınlama izni. İlk soru 25.10.2026. Kamera indeksi 18.12.2026'dan önce gelirse §8.5 OCR yerine kullanılması protokol sapmasıdır; önce §13'e kaydedilir. Metadata izni gelene kadar kural 5 geçerli.

**Yalnızca ileriki çalışma için (22.11.2026 sınırı geçtiği için §9.2'de kullanılamaz):**
- HKCHC-VD — Prof. Lo (ilk talep 25.10.2026).
- Otoyol veri seti (Sensors 2023) — Dr. Xiao, Dr. Sun (ilk talep 24.10.2026; makaledeki sorumlu yazar adresi ve bir CC adresi geri döndü).
- JS-FHVI / DG-FHVI — Dr. Guo, Prof. Huang (ilk talep 24.10.2026).
- FHVI — Dr. Yan, Dr. Xun (üç talep: 29.09, 02.10, 24.10.2026). 02.12'deki not "son" olarak gönderildi; tekrar yazılmaz.
