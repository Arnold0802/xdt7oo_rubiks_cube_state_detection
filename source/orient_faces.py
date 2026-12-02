from pathlib import Path
import cv2


INPUT_DIR = Path("2_cube_faces")
FILES_TO_ROTATE = ["3.png", "4.png", "5.png"]


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"Nem találom a mappát: {INPUT_DIR}")

    for file_name in FILES_TO_ROTATE:
        image_path = INPUT_DIR / file_name

        if not image_path.exists():
            raise FileNotFoundError(f"Nem találom a képet: {image_path}")

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(f"Nem sikerült beolvasni a képet: {image_path}")

        rotated = cv2.rotate(
            image,
            cv2.ROTATE_90_COUNTERCLOCKWISE
        )

        if not cv2.imwrite(str(image_path), rotated):
            raise RuntimeError(f"Nem sikerült elmenteni a képet: {image_path}")

        print(f"Elforgatva: {file_name}")

    print("\nOrientation javítás kész.")


if __name__ == "__main__":
    main()
