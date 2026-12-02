from pathlib import Path
from collections import Counter
import csv

from openpyxl import Workbook
from openpyxl.styles import PatternFill, Border, Side, Alignment


# ============================================================
# Beállítások
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_CSV = BASE_DIR / "3_output" / "eredmeny.csv"
OUTPUT_DIR = BASE_DIR / "3_output"
OUTPUT_FILE = OUTPUT_DIR / "cube_result.xlsx"

# A megjelenítéshez használt fix színek.
# Ezeket szabadon módosíthatod.
COLOR_RGB = {
    "white":  "F2F2F2",
    "green":  "009B48",
    "orange": "FF7900",
    "blue":   "0045AD",
    "red":    "B71234",
    "yellow": "FFD500",
}

# Ha valamelyik színből nem pontosan 9 darab van,
# az összesítő sor ilyen halványpiros hátteret kap.
ERROR_FILL = "F4CCCC"

# Körülbelül 2 cm-es cellaméret.
# Excelben a sormagasság pontban, az oszlopszélesség
# karakter-alapú egységben van, ezért ez közelítő érték.
ROW_HEIGHT = 56.7
COLUMN_WIDTH = 10.8

# A hat kockaoldal helye a kiterített ábrán.
# Érték: (kezdő sor, kezdő oszlop), Excel 1-alapú indexeléssel.
FACE_POSITIONS = {
    6: (1, 4),   # D1:F3

    5: (4, 1),   # A4:C6
    1: (4, 4),   # D4:F6
    3: (4, 7),   # G4:I6
    4: (4, 10),  # J4:L6

    2: (7, 4),   # D7:F9
}

SUMMARY_ORDER = [
    "white",
    "green",
    "orange",
    "blue",
    "red",
    "yellow",
]


# ============================================================
# CSV beolvasása
# ============================================================

def load_results():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Nem találom az eredmény CSV fájlt: {INPUT_CSV}"
        )

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        rows = [
            [value.strip().lower() for value in row]
            for row in csv.reader(file)
            if row
        ]

    if len(rows) != 6:
        raise ValueError(
            f"Az eredmény CSV-nek pontosan 6 sort kell tartalmaznia. "
            f"Jelenleg {len(rows)} sor van."
        )

    for index, row in enumerate(rows, start=1):
        if len(row) != 9:
            raise ValueError(
                f"A(z) {index}. sorban 9 színnek kell lennie, "
                f"de {len(row)} található."
            )

    known_colors = set(COLOR_RGB)

    for face_index, row in enumerate(rows, start=1):
        for cell_index, color in enumerate(row, start=1):
            if color not in known_colors:
                raise ValueError(
                    f"Ismeretlen szín a CSV-ben: '{color}' "
                    f"(kép: {face_index}, cella: {cell_index})"
                )

    return rows


# ============================================================
# Excel létrehozása
# ============================================================

def main():
    results = load_results()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Cube"

    # --------------------------------------------------------
    # 2 cm körüli cellaméret
    # --------------------------------------------------------

    for col_letter in "ABCDEFGHIJKL":
        sheet.column_dimensions[col_letter].width = COLUMN_WIDTH

    for row in range(1, 10):
        sheet.row_dimensions[row].height = ROW_HEIGHT

    # --------------------------------------------------------
    # Cellakeret
    # --------------------------------------------------------

    thin_side = Side(
        style="thin",
        color="000000"
    )

    cell_border = Border(
        left=thin_side,
        right=thin_side,
        top=thin_side,
        bottom=thin_side
    )

    # --------------------------------------------------------
    # 6 oldal kirajzolása
    # --------------------------------------------------------

    for face_number, (start_row, start_col) in FACE_POSITIONS.items():

        # A CSV 1. sora az 1. képet jelenti, ezért -1.
        face_colors = results[face_number - 1]

        for cell_index, color_name in enumerate(face_colors):

            local_row = cell_index // 3
            local_col = cell_index % 3

            row = start_row + local_row
            col = start_col + local_col

            cell = sheet.cell(
                row=row,
                column=col
            )

            cell.fill = PatternFill(
                fill_type="solid",
                fgColor=COLOR_RGB[color_name]
            )

            cell.border = cell_border

    # --------------------------------------------------------
    # Színek összesítése
    # --------------------------------------------------------

    all_colors = [
        color
        for face in results
        for color in face
    ]

    counts = Counter(all_colors)

    summary_start_row = 10

    for i, color_name in enumerate(SUMMARY_ORDER):
        row = summary_start_row + i
        count = counts[color_name]

        # Az összesítő sor A:C celláit összevonjuk.
        sheet.merge_cells(
            start_row=row,
            start_column=1,
            end_row=row,
            end_column=3
        )

        cell = sheet.cell(
            row=row,
            column=1
        )

        cell.value = f"{color_name}: {count}"

        cell.alignment = Alignment(
            vertical="center",
            horizontal="left"
        )

        sheet.row_dimensions[row].height = 20

        # Ha a darabszám nem 9, halványpiros háttér.
        if count != 9:
            cell.fill = PatternFill(
                fill_type="solid",
                fgColor=ERROR_FILL
            )

    # --------------------------------------------------------
    # Mentés
    # --------------------------------------------------------

    workbook.save(OUTPUT_FILE)

    print(f"Excel elkészült: {OUTPUT_FILE}")

    print("\nSzínek darabszáma:")

    for color_name in SUMMARY_ORDER:
        count = counts[color_name]
        status = "OK" if count == 9 else "HIBA"

        print(
            f"  {color_name:7s}: "
            f"{count} ({status})"
        )


if __name__ == "__main__":
    main()
