from pathlib import Path
import random
import shutil


# ============================================================
# Beállítások
# ============================================================

DATASET_DIR = Path("dataset")

CLASSES = [
    "blue",
    "green",
    "orange",
    "red",
    "white",
    "yellow"
]

TRAIN_COUNT = 120
VAL_COUNT = 26
TEST_COUNT = 25

SEED = 42

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp"
}


# ============================================================
# Ellenőrzés
# ============================================================

EXPECTED_COUNT = TRAIN_COUNT + VAL_COUNT + TEST_COUNT

print("Dataset ellenőrzése...")

class_files = {}

for class_name in CLASSES:

    source_dir = DATASET_DIR / class_name

    if not source_dir.exists():
        raise FileNotFoundError(
            f"Nem található mappa: {source_dir}"
        )

    files = sorted([
        file
        for file in source_dir.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ])

    print(
        f"{class_name:10s}: "
        f"{len(files)} kép"
    )

    if len(files) != EXPECTED_COUNT:
        raise ValueError(
            f"A(z) '{class_name}' mappában "
            f"{len(files)} kép van, "
            f"de {EXPECTED_COUNT} képet vártam."
        )

    class_files[class_name] = files


print("\nMinden osztály rendben.")
print("Felosztás indítása...\n")


# ============================================================
# Train / Validation / Test mappák létrehozása
# ============================================================

for split in ["train", "val", "test"]:

    for class_name in CLASSES:

        destination = DATASET_DIR / split / class_name

        # Ha már vannak fájlok a célmappában, inkább álljunk meg
        if destination.exists():

            existing_files = [
                file
                for file in destination.iterdir()
                if file.is_file()
            ]

            if existing_files:
                raise FileExistsError(
                    f"A célmappa már tartalmaz fájlokat: "
                    f"{destination}"
                )

        destination.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# Random szétosztás
# ============================================================

for class_name in CLASSES:

    files = class_files[class_name]

    # Reprodukálható random sorrend
    rng = random.Random(SEED)
    rng.shuffle(files)

    train_files = files[:TRAIN_COUNT]

    val_files = files[
        TRAIN_COUNT:
        TRAIN_COUNT + VAL_COUNT
    ]

    test_files = files[
        TRAIN_COUNT + VAL_COUNT:
    ]


    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }


    for split_name, split_files in splits.items():

        destination_dir = (
            DATASET_DIR
            / split_name
            / class_name
        )

        for source_file in split_files:

            destination_file = (
                destination_dir
                / source_file.name
            )

            shutil.move(
                str(source_file),
                str(destination_file)
            )


    print(
        f"{class_name:10s} -> "
        f"train: {len(train_files):3d}, "
        f"val: {len(val_files):2d}, "
        f"test: {len(test_files):2d}"
    )


# ============================================================
# Régi, üres színmappák eltávolítása
# ============================================================

for class_name in CLASSES:

    old_dir = DATASET_DIR / class_name

    try:
        old_dir.rmdir()
    except OSError:
        print(
            f"Figyelem: {old_dir} nem üres, "
            f"ezért nem lett törölve."
        )


print("\nKész!")
print("\nÚj dataset struktúra:")

print("""
dataset/
├── train/
│   ├── blue/
│   ├── green/
│   ├── orange/
│   ├── red/
│   ├── white/
│   └── yellow/
│
├── val/
│   ├── blue/
│   ├── green/
│   ├── orange/
│   ├── red/
│   ├── white/
│   └── yellow/
│
└── test/
    ├── blue/
    ├── green/
    ├── orange/
    ├── red/
    ├── white/
    └── yellow/
""")