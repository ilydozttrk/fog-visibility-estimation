"""
scene_groups.py

Sentetik FRIDA/FRIDA2 sahneleri için çapraz doğrulama grupları ve kat
ataması üretir (docs/EXTENDED_STUDY_PROTOCOL.md, Bölüm 3).

Neden sahne yetmez
------------------
FRIDA2'deki bazı sahneler, aynı sanal yolun neredeyse aynı bakış
açılarıdır (yalnızca araç konumları değişir). Böyle iki sahne farklı
katlara düşerse model, test sahnesinin geometrisini eğitimde görmüş olur.

Grup kuralı (ön kayıtlı, etiket veya model çıktısı kullanmaz)
-------------------------------------------------------------
İki sahne, açık görüntü (LIma) korelasyonu VE log-derinlik haritası
korelasyonu aynı anda NEAR_DUPLICATE_THRESHOLD değerini aşarsa
bağlanır. Gruplar tek bağlantılı bileşenlerdir. Derinlik benzerliği
tek başına ayırt edici değildir (çoğu yol sahnesi benzer bir zemin
düzlemi derinliğine sahiptir); bu yüzden iki koşul birlikte aranır.

Ortam etiketleri
----------------
Duyarlılık analizi (ortam-dışarıda-bırakma) için her sahneye, sahne
numarası aralığına göre bir sanal ortam atanır. Aralıklar görsel
kontrolle belirlenmiştir.

Çıktı
-----
data/generated/scene_groups.csv (görüntü içermez). scene_id sıfırla
doldurulmuş metindir; okurken dtype=str kullanın.

Kullanım
--------
    python -m src.data.scene_groups
    python -m src.data.scene_groups --contact-sheet <yol.png>

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.generate_visibility_dataset import (
    RAW_DATASETS,
    find_scene_pairs,
    load_depth_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_CSV_PATH = PROJECT_ROOT / "data" / "generated" / "scene_groups.csv"

# Benzerlik, küçük gri tonlamalı küçük resimler üzerinde hesaplanır.
THUMBNAIL_SIZE = (64, 48)

# Ön kayıtlı eşik: görüntü ve log-derinlik korelasyonu birlikte aşmalı.
NEAR_DUPLICATE_THRESHOLD = 0.95

N_FOLDS = 6
FOLD_SEED = 42

EXPECTED_SCENE_COUNT = 84

# (veri seti, ilk sahne, son sahne) -> ortam. Görsel kontrolle belirlendi.
ENVIRONMENT_RANGES = (
    ("frida", 1, 18, "frida_urban"),
    ("frida2", 1, 14, "frida2_highway"),
    ("frida2", 15, 24, "frida2_rural"),
    ("frida2", 25, 66, "frida2_urban"),
)

CSV_FIELDNAMES = [
    "scene_key",
    "source_dataset",
    "scene_id",
    "group_id",
    "group_size",
    "environment",
    "cv_fold",
    "nearest_scene",
    "nearest_image_corr",
    "nearest_depth_corr",
]


# =============================================================================
# Similarity
# =============================================================================

def standardize(vector: np.ndarray) -> np.ndarray:
    """Sıfır ortalama, birim standart sapmaya getirir."""

    vector = np.asarray(vector, dtype=np.float64).ravel()
    std = vector.std()

    if std == 0:
        raise ValueError("Sabit bir vektör standartlaştırılamaz.")

    return (vector - vector.mean()) / std


def correlation_matrix(vectors: np.ndarray) -> np.ndarray:
    """Satırlar arası Pearson korelasyon matrisi."""

    standardized = np.stack([standardize(row) for row in vectors])
    return standardized @ standardized.T / standardized.shape[1]


def image_thumbnail(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as image:
        thumbnail = image.convert("L").resize(
            THUMBNAIL_SIZE,
            Image.BILINEAR,
        )
        return np.asarray(thumbnail, dtype=np.float64).ravel()


def depth_thumbnail(depth_path: Path) -> np.ndarray:
    """Log-derinlik küçük resmi (yakın plan farklarını öne çıkarır)."""

    depth_map_m = load_depth_map(depth_path)
    resized = Image.fromarray(depth_map_m.astype(np.float32)).resize(
        THUMBNAIL_SIZE,
        Image.BILINEAR,
    )
    return np.log(np.asarray(resized, dtype=np.float64)).ravel()


# =============================================================================
# Grouping
# =============================================================================

def near_duplicate_groups(
    scene_keys: list[str],
    image_corr: np.ndarray,
    depth_corr: np.ndarray,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> list[list[str]]:
    """
    İki koşul birlikte sağlandığında sahneleri bağlar ve tek bağlantılı
    bileşenleri döndürür. Gruplar ve grup içi sıra deterministiktir.
    """

    count = len(scene_keys)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(count):
        for j in range(i + 1, count):
            if image_corr[i, j] > threshold and depth_corr[i, j] > threshold:
                parent[find(i)] = find(j)

    components: dict[int, list[str]] = defaultdict(list)

    for index, key in enumerate(scene_keys):
        components[find(index)].append(key)

    return sorted(
        (sorted(members) for members in components.values()),
        key=lambda members: members[0],
    )


def environment_for(source_dataset: str, scene_id: str) -> str:
    number = int(scene_id)

    for dataset, first, last, environment in ENVIRONMENT_RANGES:
        if source_dataset == dataset and first <= number <= last:
            return environment

    raise ValueError(
        f"Ortam tanımlı değil: {source_dataset} sahne {scene_id}"
    )


def assign_folds(
    groups: list[list[str]],
    environments: dict[str, str],
    n_folds: int = N_FOLDS,
    seed: int = FOLD_SEED,
) -> dict[str, int]:
    """
    Grupları katlara atar; bir grup asla bölünmez.

    Büyük gruplar önce yerleştirilir. Her grup, kapasitesi yeten katlar
    arasında kendi ortamından en az sahne içeren kata (eşitlikte en az
    dolu kata) gider. Kapasite = ceil(sahne sayısı / kat sayısı).
    """

    total = sum(len(group) for group in groups)
    capacity = -(-total // n_folds)

    order = list(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)

    scene_count = [0] * n_folds
    environment_count = [Counter() for _ in range(n_folds)]
    group_fold: dict[str, int] = {}

    for group in order:
        environment = Counter(
            environments[key] for key in group
        ).most_common(1)[0][0]

        candidates = [
            fold for fold in range(n_folds)
            if scene_count[fold] + len(group) <= capacity
        ]

        if not candidates:
            raise RuntimeError("Grup hiçbir kata sığmıyor.")

        fold = min(
            candidates,
            key=lambda f: (
                environment_count[f][environment],
                scene_count[f],
                f,
            ),
        )

        scene_count[fold] += len(group)
        environment_count[fold][environment] += len(group)

        for key in group:
            group_fold[key] = fold

    return group_fold


# =============================================================================
# Pipeline
# =============================================================================

def collect_scenes() -> tuple[list[str], dict[str, tuple[str, str]], np.ndarray, np.ndarray]:
    scene_keys: list[str] = []
    meta: dict[str, tuple[str, str]] = {}
    image_vectors = []
    depth_vectors = []

    for dataset_name, dataset_dir in RAW_DATASETS.items():
        for scene_id, clear_image_path, depth_path in find_scene_pairs(dataset_dir):
            key = f"{dataset_name}_{scene_id}"
            scene_keys.append(key)
            meta[key] = (dataset_name, scene_id)
            image_vectors.append(image_thumbnail(clear_image_path))
            depth_vectors.append(depth_thumbnail(depth_path))

    if len(scene_keys) != EXPECTED_SCENE_COUNT:
        raise ValueError(
            f"Beklenen sahne sayısı {EXPECTED_SCENE_COUNT}, "
            f"bulunan {len(scene_keys)}."
        )

    return (
        scene_keys,
        meta,
        correlation_matrix(np.stack(image_vectors)),
        correlation_matrix(np.stack(depth_vectors)),
    )


def build_rows(
    scene_keys: list[str],
    meta: dict[str, tuple[str, str]],
    image_corr: np.ndarray,
    depth_corr: np.ndarray,
) -> list[dict[str, str | int | float]]:
    groups = near_duplicate_groups(scene_keys, image_corr, depth_corr)
    environments = {
        key: environment_for(*meta[key]) for key in scene_keys
    }
    folds = assign_folds(groups, environments)

    group_of = {}
    for number, group in enumerate(groups, start=1):
        for key in group:
            group_of[key] = (f"G{number:02d}", len(group))

    masked = image_corr.copy()
    np.fill_diagonal(masked, -np.inf)

    rows = []

    for index, key in enumerate(scene_keys):
        nearest = int(np.argmax(masked[index]))
        source_dataset, scene_id = meta[key]

        rows.append(
            {
                "scene_key": key,
                "source_dataset": source_dataset,
                "scene_id": scene_id,
                "group_id": group_of[key][0],
                "group_size": group_of[key][1],
                "environment": environments[key],
                "cv_fold": folds[key],
                "nearest_scene": scene_keys[nearest],
                "nearest_image_corr": round(float(image_corr[index, nearest]), 4),
                "nearest_depth_corr": round(float(depth_corr[index, nearest]), 4),
            }
        )

    return rows


def write_rows(rows: list[dict], output_path: Path = OUTPUT_CSV_PATH) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def load_scene_groups(csv_path: Path = OUTPUT_CSV_PATH) -> list[dict[str, str]]:
    with csv_path.open(mode="r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def save_contact_sheet(rows: list[dict], output_path: Path) -> None:
    """
    Çok üyeli grupları satır satır gösteren görsel kontrol sayfası.
    Veri seti görüntüsü içerdiği için depoya eklenmemelidir.
    """

    members: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if int(row["group_size"]) > 1:
            members[row["group_id"]].append(row["scene_key"])

    tile_w, tile_h = 160, 120
    width = max(len(keys) for keys in members.values()) * tile_w
    sheet = Image.new("RGB", (width, len(members) * tile_h), "white")

    for row_index, (_, keys) in enumerate(sorted(members.items())):
        for col_index, key in enumerate(keys):
            dataset_name, scene_id = key.rsplit("_", 1)
            image_path = RAW_DATASETS[dataset_name] / f"LIma-{scene_id}.png"
            with Image.open(image_path) as image:
                tile = image.convert("RGB").resize((tile_w, tile_h))
            sheet.paste(tile, (col_index * tile_w, row_index * tile_h))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def print_summary(rows: list[dict]) -> None:
    group_sizes = Counter(row["group_id"] for row in rows)
    multi = {group: size for group, size in group_sizes.items() if size > 1}

    print(f"Sahne sayısı: {len(rows)}")
    print(f"Grup sayısı: {len(group_sizes)} (çok üyeli: {len(multi)})")

    for group in sorted(multi):
        keys = [row["scene_key"] for row in rows if row["group_id"] == group]
        print(f"  {group}: {', '.join(keys)}")

    print("\nKat | sahne | görüntü | ortam dağılımı")

    for fold in range(N_FOLDS):
        fold_rows = [row for row in rows if row["cv_fold"] == fold]
        environments = Counter(row["environment"] for row in fold_rows)
        print(
            f"  {fold} | {len(fold_rows):5d} | {8 * len(fold_rows):7d} | "
            + ", ".join(f"{k}={v}" for k, v in sorted(environments.items()))
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=None,
        help="Çok üyeli grupların görsel kontrol sayfası (depoya eklemeyin).",
    )
    args = parser.parse_args()

    rows = build_rows(*collect_scenes())
    write_rows(rows)
    print_summary(rows)
    print(f"\nKaydedildi: {OUTPUT_CSV_PATH}")

    if args.contact_sheet is not None:
        save_contact_sheet(rows, args.contact_sheet)
        print(f"Kontrol sayfası: {args.contact_sheet}")


if __name__ == "__main__":
    main()
