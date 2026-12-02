from pathlib import Path
import subprocess
import sys
import time


# ============================================================
# Rubik-kocka feldolgozó pipeline
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

STEPS = [
    ("1/5 - Kocka kivágása", "detect_and_crop.py"),
    ("2/5 - Látható oldalak kinyerése", "extract_faces.py"),
    ("3/5 - Oldalak forgatása", "orient_faces.py"),
    ("4/5 - Színfelismerés és kiértékelés", "recognize_colors.py"),
    ("5/5 - Excel kimenet", "export_excel.py"),
]


def run_step(title: str, script_name: str) -> None:
    script_path = BASE_DIR / script_name

    if not script_path.exists():
        raise FileNotFoundError(
            f"Nem található a pipeline egyik fájlja:\n{script_path}"
        )

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    print(f"Futtatás: {script_name}\n")

    start_time = time.perf_counter()

    # Ugyanazzal a Python interpreterrel futtatjuk,
    # amellyel a START.py is elindult.
    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR,
        check=True
    )

    elapsed = time.perf_counter() - start_time

    print(f"\nKész: {script_name}")
    print(f"Idő: {elapsed:.2f} s")


def main() -> None:
    print("=" * 70)
    print("RUBIK-KOCKA FELDOLGOZÓ PIPELINE")
    print("=" * 70)

    total_start = time.perf_counter()

    try:
        for title, script_name in STEPS:
            run_step(title, script_name)

    except subprocess.CalledProcessError as exc:
        print("\n" + "!" * 70)
        print("A PIPELINE HIBÁVAL LEÁLLT")
        print("!" * 70)
        print(
            f"A hibát okozó lépés visszatérési kódja: {exc.returncode}"
        )
        sys.exit(exc.returncode)

    except Exception as exc:
        print("\n" + "!" * 70)
        print("A PIPELINE HIBÁVAL LEÁLLT")
        print("!" * 70)
        print(exc)
        sys.exit(1)

    total_elapsed = time.perf_counter() - total_start

    print("\n" + "=" * 70)
    print("A TELJES PIPELINE SIKERESEN LEFUTOTT")
    print("=" * 70)
    print(f"Teljes futási idő: {total_elapsed:.2f} s")
    print(f"Eredmények: {BASE_DIR / '3_output'}")


if __name__ == "__main__":
    main()
