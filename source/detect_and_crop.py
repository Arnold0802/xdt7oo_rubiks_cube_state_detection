import shutil
from pathlib import Path
from typing import List

import cv2
from ultralytics import YOLO


# ====== BEÁLLÍTÁSOK ======
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "yolo12_best.pt"
INPUT_DIR = BASE_DIR / "0_cube_in"
OUTPUT_DIR = BASE_DIR / "1_cropped_cube"

# Ezeket a pipeline minden új futása előtt töröljük.
# Szándékosan csak az ismert kimeneti mappákat töröljük,
# így pl. egy .venv, .git vagy más projektmappa nem sérülhet.
OUTPUT_DIRS = [
    BASE_DIR / "1_cropped_cube",
    BASE_DIR / "2_cube_faces",
    BASE_DIR / "3_output",
]

# Pontosan az egyik névkonvenció használható.
VALID_INPUT_CONVENTIONS = [
    ("1.jpg", "2.jpg"),
    ("image_1.jpg", "image_2.jpg"),
]

CONF = 0.70
IMGSZ = 640
# =========================


def get_input_images(input_dir: Path) -> List[Path]:
    """Ellenőrzi a bemeneti mappát és fix sorrendben visszaadja a 2 képet."""
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Nem találom a bemeneti mappát: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"A bemeneti útvonal nem mappa: {input_dir}"
        )

    files = sorted(
        p.name for p in input_dir.iterdir()
        if p.is_file()
    )

    for first_name, second_name in VALID_INPUT_CONVENTIONS:
        expected = sorted([first_name, second_name])

        if files == expected:
            # Nem betűrendre hagyatkozunk, az első kép mindig *_1 / 1.jpg, a második pedig *_2 / 2.jpg.
            return [
                input_dir / first_name,
                input_dir / second_name,
            ]

    raise ValueError(
        f"A '{input_dir.name}' mappában pontosan két bemeneti képnek kell lennie, "
        "és csak az alábbi két névkonvenció egyike használható:\n"
        "  1) 1.jpg + 2.jpg\n"
        "  2) image_1.jpg + image_2.jpg\n\n"
        "A két konvenció nem keverhető.\n"
        f"Jelenlegi fájlok: {files if files else 'nincs fájl'}"
    )


def clear_output_directories() -> None:
    """Törli a pipeline korábbi kimeneti mappáit teljes tartalmukkal együtt."""
    print("Korábbi kimenetek törlése:")

    for directory in OUTPUT_DIRS:
        if directory.exists():
            if not directory.is_dir():
                raise RuntimeError(
                    f"A várt kimeneti mappa helyén fájl található: {directory}"
                )

            shutil.rmtree(directory)
            print(f"  Törölve: {directory.name}")
        else:
            print(f"  Nincs:   {directory.name}")

    print()


def main() -> None:
    # Először ellenőrizzük a bemenetet. Hibás bemenet esetén nem töröljük
    # a korábbi, esetleg még hasznos kimeneteket.
    image_paths = get_input_images(INPUT_DIR)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Nem találom a YOLO modellt: {MODEL_PATH}"
        )

    print("Bemeneti képek rendben:")
    print(f"  1. kép: {image_paths[0].name}")
    print(f"  2. kép: {image_paths[1].name}")
    print("  FONTOS: az 1. képen a Rubik's logóval ellátott oldal legyen felül.")
    print()

    # Csak érvényes bemenet után takarítjuk ki a korábbi futás eredményeit.
    clear_output_directories()

    # Az első lépés kimeneti mappájának újralétrehozása.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Kimeneti mappa: {OUTPUT_DIR}\n")

    model = YOLO(str(MODEL_PATH))

    for image_index, img_path in enumerate(image_paths, start=1):
        print(f"Feldolgozás: {img_path.name}")

        results = model.predict(
            source=str(img_path),
            conf=CONF,
            imgsz=IMGSZ,
            verbose=False,
        )

        result = results[0]
        boxes = result.boxes

        if boxes is None or len(boxes) == 0:
            raise RuntimeError(
                f"Nem találtam rubik kockát ezen a képen: {img_path.name}"
            )

        orig_img = result.orig_img

        # Ha több detektálás lenne, a legnagyobb confidence értékűt használjuk.
        best_index = int(boxes.conf.argmax().item())

        box = boxes.xyxy[best_index].cpu().numpy()
        conf = float(boxes.conf[best_index].cpu().item())
        cls_id = int(boxes.cls[best_index].cpu().item())

        x1, y1, x2, y2 = map(int, box)

        # Biztonsági korlátozás a képhatárokra.
        h, w = orig_img.shape[:2]

        x1 = max(0, min(x1, w))
        x2 = max(0, min(x2, w))
        y1 = max(0, min(y1, h))
        y2 = max(0, min(y2, h))

        if x2 <= x1 or y2 <= y1:
            raise RuntimeError(
                f"Hibás bounding box a képen: {img_path.name}"
            )

        # Kivágás az eredeti képből.
        crop = orig_img[y1:y2, x1:x2]

        # A kimenet fixen 1.png és 2.png
        crop_name = f"{image_index}.png"
        crop_path = OUTPUT_DIR / crop_name

        if not cv2.imwrite(str(crop_path), crop):
            raise RuntimeError(
                f"Nem sikerült elmenteni a kivágott képet: {crop_path}"
            )

        class_name = model.names[cls_id]

        print(
            f"  Osztály: {class_name}, "
            f"conf: {conf:.3f}, "
            f"bbox: [{x1}, {y1}, {x2}, {y2}]"
        )
        print(f"  Kivágott kép mentve: {crop_path}\n")

    print("Kész.")
    print(f"A két kivágott kép itt található: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
