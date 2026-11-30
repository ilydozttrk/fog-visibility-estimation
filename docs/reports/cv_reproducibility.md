# Birincil CV tekrarının tekrarlanabilirliği

Üretim: 2026-11-30 17:49 — `python -m src.evaluation.cv_reproducibility`

Protokol: §13, 29.11.2026 satırı, madde 2. Birincil CV (Bölüm 6) aynı kod yolu, ayarlar, katlar ve seed'lerle, başlık ve attention ağırlıkları kaydedilerek tekrarlandı. Bölüm 6'nın sonuçları orijinal koşulardan gelir; tekrar yalnızca Bölüm 9.1–9.3'teki modelleri sağlar.

| Ölçüt | Değer |
|---|---:|
| Karşılaştırılan koşu | 846 / 846 |
| Kaydedilen checkpoint | 846 |
| `best_validation_mae_m` en büyük mutlak fark (m) | 0.000000 |
| `best_validation_mae_m` ortalama mutlak fark (m) | 0.000000 |
| Doğrulama MAE'si bire bir aynı olan koşu | 846 |
| En iyi epoch'u farklı olan koşu | 0 |
| Sentetik kazanan W (orijinal → tekrar) | P5 → P5 |
