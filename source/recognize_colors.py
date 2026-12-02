from pathlib import Path

import torch
import torch.nn as nn

from torchvision import transforms

import matplotlib.pyplot as plt

import cv2
import numpy as np

from PIL import Image


# ============================================================
# Beállítások
# ============================================================

INPUT_DIR = Path("2_cube_faces")
OUTPUT_DIR = Path("3_output")

MODEL_FILE = "color_classifier.pth"

# Kimeneti mappa létrehozása
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


##########################################################################################################
###         szín felismerés - BETANÍTOTT neurális háló betöltése                              ##############
##########################################################################################################


# CPU / GPU kiválasztása
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Használt eszköz: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Modell definíció
#
# FONTOS:
# Ennek pontosan ugyanolyannak kell lennie,
# mint amivel a color_classifier.pth modellt tanítottuk.
# ============================================================

class ColorClassifier(nn.Module):

    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(

            # 128x128
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 64x64
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 32x32
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Dropout(0.2),

            nn.Linear(
                64,
                num_classes
            )
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ============================================================
# Mentett modell betöltése
# ============================================================

checkpoint = torch.load(
    MODEL_FILE,
    map_location=device,
    weights_only=False
)


# A tanításkor elmentett osztálynevek
class_names = checkpoint["classes"]

num_classes = len(class_names)

print("\nSzínosztályok:")
print(class_names)


# A tanításkor használt képméret
IMAGE_SIZE = checkpoint.get(
    "image_size",
    128
)


# Ugyanaz a transzformáció, amit tanításkor használtunk
transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),
    transforms.ToTensor()
])


# Modell létrehozása
model = ColorClassifier(
    num_classes=num_classes
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

# Nagyon fontos:
# itt már NEM tanítunk
model.eval()


print("\nBetanított modell betöltve:")
print(MODEL_FILE)


# ============================================================
# Kép színének megállapítása
#
# Ez lényegében ugyanazt a szerepet tölti be,
# mint az eredeti kódban.
# ============================================================

def predict_image(
    image_bgr,
    model,
    transform,
    class_names
):

    model.eval()

    # OpenCV BGR -> RGB -> PIL
    # Nincs szükség ideiglenes temp.png fájlra.
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(
        image_rgb
    )

    # Transzformáció
    input_tensor = transform(
        image
    ).unsqueeze(0)

    input_tensor = input_tensor.to(
        device
    )

    # Előrejelzés
    with torch.no_grad():

        output = model(
            input_tensor
        )

        _, predicted = torch.max(
            output,
            1
        )

    # Osztály nevének lekérése
    predicted_class = class_names[
        predicted.item()
    ]

    return predicted_class



##########################################################################################################
###             RUBIK kocka OpenCV rész, a kis képek elkészítése felismeréshez              ##############
##########################################################################################################


def adjust_gamma(image, gamma=1.5):
    # gamma < 1 sötétíti,
    # gamma > 1 világosítja a képet

    invGamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** invGamma) * 255
        for i in np.arange(0, 256)
    ]).astype("uint8")

    return cv2.LUT(
        image,
        table
    )


# ============================================================
# Gamma-próbálkozások beállításai
# ============================================================

# Először a módosítatlan képekkel próbálkozunk (gamma = 1.0).
# Ha a darabszámok hibásak, a teljes 6 oldalas felismerés újraindul.
# Az adjust_gamma() függvény szerint 1 alatt sötétítünk,
# 1 felett világosítunk.
GAMMA_MIN = 0.6
GAMMA_MAX = 1.8
GAMMA_STEP = 0.1
EXPECTED_COUNT = 9
EXPECTED_COLORS = ("white", "yellow", "red", "orange", "blue", "green")


def feldolgoz_oldalakat(gamma):
    """Mind a hat oldalt felismeri a megadott gammával; nem ment fájlokat."""
    eredmeny = np.full((6, 9), "", dtype="<U20")
    eredeti_kepek = []

    for k in range(6):
        imgneve = INPUT_DIR / f"{k + 1}.png"
        image = cv2.imread(str(imgneve))
        if image is None:
            raise FileNotFoundError(f"Nem sikerült betölteni a képet: {imgneve}")

        # A kimeneti ábrákhoz megtartjuk az eredeti, módosítatlan képet.
        eredeti_kepek.append(image.copy())

        # A felismerés csak az aktuális gamma-próba másolatán történik.
        # Nem rajzolunk a bemenetre, mert az befolyásolná a besorolást.
        if abs(gamma - 1.0) > 1e-9:
            image = adjust_gamma(image, gamma)

        height, width = image.shape[:2]
        if height < 6 or width < 6:
            raise ValueError(f"Túl kicsi bemeneti kép: {imgneve} ({width}x{height})")

        # A cellahatárokat az eredeti kód 3x3-as felosztása adja.
        cell_height = height // 3
        cell_width = width // 3

        for i in range(9):
            sor, oszlop = divmod(i, 3)
            cell = image[
                sor * cell_height:(sor + 1) * cell_height,
                oszlop * cell_width:(oszlop + 1) * cell_width
            ]

            # Az 1. oldal logós középcellája fixen fehér.
            if k == 0 and i == 4:
                predicted_class = "white"
            else:
                h, w = cell.shape[:2]
                crop_width = max(1, int(w * 0.50))
                crop_height = max(1, int(h * 0.50))
                x = (w - crop_width) // 2
                y = (h - crop_height) // 2
                cropped_image = cell[y:y + crop_height, x:x + crop_width]
                predicted_class = predict_image(
                    cropped_image, model, transform, class_names
                )

            eredmeny[k, i] = str(predicted_class)

    return eredmeny, eredeti_kepek


def szinek_szamlalasa(eredmeny):
    """Az összes 54 cella színeloszlását adja vissza."""
    egyedi, darabszamok = np.unique(eredmeny, return_counts=True)
    return dict(zip(egyedi.tolist(), darabszamok.tolist()))


def minden_szin_kilenc(darabszamok):
    """Csak pontosan a hat elvárt szín 9-9 előfordulása elfogadható."""
    return (
        set(darabszamok) == set(EXPECTED_COLORS)
        and all(darabszamok.get(szin, 0) == EXPECTED_COUNT for szin in EXPECTED_COLORS)
    )


def kiir_szinstatisztikat(darabszamok):
    for szin in EXPECTED_COLORS:
        print(f"  {szin:>7}: {darabszamok.get(szin, 0)}/{EXPECTED_COUNT}")
    for szin in sorted(set(darabszamok) - set(EXPECTED_COLORS)):
        print(f"  Ismeretlen osztály {szin}: {darabszamok[szin]}")


def ment_ertekelt_kepek(eredmeny, eredeti_kepek):
    """Csak a kiválasztott próbálkozás 6 oldalát menti."""
    for k, oldal in enumerate(eredeti_kepek):
        rgb_image = cv2.cvtColor(oldal, cv2.COLOR_BGR2RGB)
        result_grid = eredmeny[k].reshape(3, 3)
        fig, (ax_image, ax_text) = plt.subplots(
            1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [3, 2]}
        )
        ax_image.imshow(rgb_image)
        ax_image.axis("off")
        ax_image.set_title(f"{k + 1}. oldal")
        ax_text.axis("off")
        ax_text.set_title("Felismert színek")

        x_positions = [0.17, 0.50, 0.83]
        y_positions = [0.75, 0.50, 0.25]
        for row in range(3):
            for col in range(3):
                ax_text.text(
                    x_positions[col], y_positions[row], result_grid[row, col],
                    ha="center", va="center", fontsize=14,
                    transform=ax_text.transAxes
                )

        plt.tight_layout()
        output_image = OUTPUT_DIR / f"oldal_{k + 1}.png"
        plt.savefig(output_image, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Kiértékelt kép mentve: {output_image}")


# ============================================================
# Külső vezérlés: 6 oldal -> színszámlálás -> gamma ismétlés
# ============================================================

# Az alapbeállítást minden esetben elmentjük a memóriába,
# hogy sikertelen gamma-keresés esetén pontosan ezt tudjuk kiírni.
print("\nAlap felismerés (gamma = 1.0)")
alap_eredmeny, alap_kepek = feldolgoz_oldalakat(1.0)
alap_darabszamok = szinek_szamlalasa(alap_eredmeny)
kiir_szinstatisztikat(alap_darabszamok)

color_array = alap_eredmeny
vegleges_kepek = alap_kepek
valasztott_gamma = 1.0
sikeres = minden_szin_kilenc(alap_darabszamok)

if not sikeres:
    print("\nHibás színszámok, gamma-keresés indítása...")
    # Egész lépésszámokkal építjük a listát, hogy ne legyen
    # lebegőpontos kerekítési hiba a léptetésnél.
    gamma_ertekek = [
        round(GAMMA_MIN + i * GAMMA_STEP, 3)
        for i in range(int(round((GAMMA_MAX - GAMMA_MIN) / GAMMA_STEP)) + 1)
    ]

    for gamma in gamma_ertekek:
        if abs(gamma - 1.0) < 1e-9:
            continue  # Az alappróba már megtörtént.

        print(f"\nÚjrapróbálkozás gamma = {gamma:.2f}")
        probalt_eredmeny, probalt_kepek = feldolgoz_oldalakat(gamma)
        darabszamok = szinek_szamlalasa(probalt_eredmeny)
        kiir_szinstatisztikat(darabszamok)

        if minden_szin_kilenc(darabszamok):
            color_array = probalt_eredmeny
            vegleges_kepek = probalt_kepek
            valasztott_gamma = gamma
            sikeres = True
            print(f"\nSikeres színeloszlás gamma = {gamma:.2f} értékkel!")
            break

if not sikeres:
    print("\nEgyik gammaérték sem adott 9-9 színt.")
    print("Az eredeti (gamma = 1.0) felismerés kerül mentésre.")
else:
    print(f"\nElfogadott gammaérték: {valasztott_gamma:.2f}")

print("\nVégleges színeloszlás:")
kiir_szinstatisztikat(szinek_szamlalasa(color_array))

# ============================================================
# Kimenetek: változatlan nevek a következő pipeline-lépéshez
# ============================================================
ment_ertekelt_kepek(color_array, vegleges_kepek)
print("\nTeljes szín tömb:")
print(color_array)

csv_path = OUTPUT_DIR / "eredmeny.csv"
np.savetxt(csv_path, color_array, fmt="%s", delimiter=",")
print(f"\nEredménytömb mentve: {csv_path}")
print("\n\nkész")
