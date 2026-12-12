import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams["font.family"] = "Times New Roman"
fig, ax = plt.subplots(figsize=(8.2, 9.6), dpi=200); ax.set_xlim(0, 100); ax.set_ylim(0, 120); ax.axis("off")
def box(x, y, w, h, txt, fs=8.6, fc="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", ec="#333333", fc=fc, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, wrap=True)
def arrow(x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
for y, lab in [(104, "Tanımlama"), (62, "Tarama"), (13, "Dahil etme")]:
    ax.text(1.5, y, lab, rotation=90, ha="center", va="center", fontsize=9.5, fontweight="bold")
box(6, 100, 52, 15, "Veri tabanı aramalarıyla belirlenen kayıtlar (n = 1 439)\nOpenAlex, 7 sorgu (n = 1 123)\nSemantic Scholar, 3 sorgu (n = 270)\narXiv, 1 sorgu (n = 46)")
box(66, 100, 32, 15, "Kartopu (7 tohum çalışma)\nGeriye: 406 kaynak\nİleriye: 213 atıf", fc="#f4f4f4")
box(6, 84, 52, 9, "Yinelenenler çıkarıldıktan sonra kayıtlar (n = 1 045)\nÇıkarılan yinelenen (n = 394)")
box(6, 68, 52, 9, "Otomatik anahtar sözcük ön elemesi (n = 1 045)\nÇıkarılan: 1. aşama 267, 2. aşama 557")
box(6, 52, 52, 9, "Başlık taraması (n = 221)\nÇıkarılan (n = 97)")
box(6, 30, 52, 15, "Özet/uygunluk değerlendirmesi (n = 124)\nÇıkarılan (n = 79): klasik yöntem 31, görüntü dışı 11,\nözet yok 7, farklı görev 9, dil 2, düşük kanıt/ön baskı 19")
box(66, 30, 32, 15, "Kartopundan değerlendirilen (n = 11)\nÇıkarılan: özet yok (n = 1)\nDahil: 10 (biri başlık taramasında\nelenip geri alınan FROSI kaynağı)", fc="#f4f4f4")
box(20, 6, 62, 14, "Dahil edilen çalışmalar (n = 55)\nVeri tabanı 45 + kartopu 10\nTam/kısmi metin okunan 19; yalnız özet 32; yalnız ikincil özet 4\n(+16 yöntem/arka plan kaynağı sentez dışında)", fc="#eef3fb")
for y1, y2 in [(100, 93), (84, 77), (68, 61), (52, 45)]: arrow(32, y1, 32, y2)
arrow(32, 30, 45, 20); arrow(82, 100, 82, 45); arrow(82, 30, 62, 20)
plt.savefig("prisma_flow.png", bbox_inches="tight", facecolor="white"); print("ok")
