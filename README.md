# Rubik-kocka állapotfelismerés mesterséges intelligencia segítségével

**Szakdolgozat – Márton Arnold**

## 1. A melléklet tartalma

| Fájl / könyvtár | Leírás |
| --- | --- |
| `100_test_runs/` | A 100 kockaállapoton végzett tesztelés adatai és eredményei. |
| `color_classifier/` | A színosztályozó neurális hálózathoz tartozó állományok. |
| `color_dataset/` | A színosztályozó modell adathalmazának mappája. |
| `source/` | A teljes állapotfelismerő program forráskódja. |
| `rubik_dataset/` | Az objektumdetektáló modellek adathalmaza. A repositoryban az augmentáció előtti változat található; a teljes adathalmaz Google Drive-on érhető el. |
| `yolo_models/` | A betanított YOLO-modellekhez tartozó állományok. |
| `requirements.txt` | A kész állapotfelismerő program Python-függőségei. |

## 2. Futtatási előfeltételek

A program futtatásához Python 3 és a `requirements.txt` fájlban felsorolt Python-csomagok szükségesek. A betanított modellek újbóli tanítása nem szükséges.

A színfelismerő modul automatikusan CUDA-kompatibilis GPU-t használ, amennyiben az a telepített PyTorch-környezetből elérhető. Ellenkező esetben CPU-n fut. GPU-s futtatáshoz kompatibilis NVIDIA-illesztőprogram és CUDA-támogatású PyTorch/Torchvision telepítés szükséges.

## 3. A program előkészítése

### Szükséges fájlok

A `source/` mappában az alábbi fájloknak kell rendelkezésre állniuk:

```text
source/
├── run_pipeline.py
├── detect_and_crop.py
├── extract_faces.py
├── orient_faces.py
├── recognize_colors.py
├── export_excel.py
├── yolo12_best.pt
└── color_classifier.pth
```

A két betanított modellfájlnak közvetlenül a Python-fájlok mellett kell elhelyezkednie.

### Bemeneti fényképek

A `source/` mappában létre kell hozni a `0_cube_in/` könyvtárat, majd el kell helyezni benne a két bemeneti fényképet.

A program két fájlnév-konvenciót fogad el:

- `1.jpg` és `2.jpg`, vagy
- `image_1.jpg` és `image_2.jpg`.

A két elnevezési mód nem keverhető. A bemeneti könyvtárban pontosan a két elvárt fájl szerepelhet.

A bemeneti fényképekre vonatkozó követelmények:

- A két fénykép ugyanazt a 3×3-as Rubik-kocka-állapotot ábrázolja.
- Képenként három oldal látható, együttesen lefedve mind a hat kockaoldalt.
- Az első képen a fehér, Rubik-logóval ellátott középmezőnek felül kell elhelyezkednie.
- A két felvétel között a kocka állapota nem változhat.

## 4. Telepítés és futtatás (Windows)

A repository gyökérkönyvtárából a Python-függőségek a következő paranccsal telepíthetők:

```powershell
python -m pip install -r requirements.txt
```

Már előkészített, megfelelő Python-környezet esetén a program közvetlenül indítható a `source/` könyvtárból:

```powershell
cd source
python run_pipeline.py
```

A `run_pipeline.py` a feldolgozási lépéseket automatikusan, a megfelelő sorrendben indítja el. A konzolon megjelenik az egyes lépések futási ideje és a teljes feldolgozási idő.

## 5. A feldolgozás lépései

1. `detect_and_crop.py` – A kocka YOLOv12s-alapú detektálása és kivágása.
2. `extract_faces.py` – A hat kockaoldal geometriai kinyerése.
3. `orient_faces.py` – A kockaoldalak tájolásának korrekciója.
4. `recognize_colors.py` – Cellaszintű színfelismerés és kiértékelés.
5. `export_excel.py` – A felismert kockaállapot Excel-formátumú mentése.

## 6. A feldolgozás eredményei

A program a `source/` könyvtáron belül automatikusan hozza létre az alábbi kimeneti mappákat:

| Könyvtár | Leírás |
| --- | --- |
| `1_cropped_cube/` | A két kivágott kockakép. |
| `2_cube_faces/` | A hat, egységes tájolású kockaoldal. |
| `2_cube_faces/debug/` | A geometriai feldolgozás hibakeresési képei. |
| `3_output/` | A végleges színfelismerési eredmények. |

A `3_output/` könyvtár fontosabb állományai:

| Fájl | Leírás |
| --- | --- |
| `oldal_1.png` – `oldal_6.png` | Az oldalak és a felismert színértékek. |
| `eredmeny.csv` | A hat oldal 54 cellájának színértékei. |
| `cube_result.xlsx` | A kocka kiterített színes állapota és a színenkénti darabszámok összesítése. |

Az Excel-kimenet kiemeli azokat a színeket, amelyek előfordulási száma eltér a kilenctől. A helyes színeloszlás önmagában nem igazolja a teljes kockaállapot hibátlan felismerését.

> **FONTOS:** Érvényes bemenet és meglévő YOLO-modell esetén a program minden új futtatás előtt törli a korábbi `1_cropped_cube/`, `2_cube_faces/` és `3_output/` könyvtárakat a teljes tartalmukkal együtt. A megőrizni kívánt eredményeket a következő futtatás előtt külön helyre kell másolni.
