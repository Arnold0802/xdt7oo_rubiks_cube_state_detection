import os
from itertools import combinations

import cv2
import numpy as np
from pathlib import Path

FACE_SIZE = 300  # kimeneti kép FACE_SIZE x FACE_SIZE 

# ====== PIPELINE BEÁLLÍTÁSOK ======
INPUT_DIR = "1_cropped_cube"
OUTPUT_DIR = "2_cube_faces"
DEBUG_SUBDIR = "debug"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ==================================


def cube_mask(img):
    """
    Bináris maszk készítése a kocka matricái alapján.
    Minden matrica  egy világos értékű terület, konvex négyszögként jelenik meg, amelyet a közel fekete műanyag rács vesz körül. 
    Emiatt adaptív küszöböléssel a matricák a háttér kinézetétől függetlenül jól elkülöníthetők.
    Az asztal, az árnyékok és a háttérben található objektumok kiszűrhetők, mivel ezek jellemzően túl nagyok, érintik a kép szélét, vagy nem konvex alakúak.
    A függvény a megtalált matricaterületek egyesített maszkját adja vissza. Ezek konvex burka megközelítőleg a Rubik-kocka sziluettjét adja, a vékony külső keret nélkül.
    """
    # A B, G és R csatornák közül a legnagyobb érték kiválasztása:
    # a matricák legalább egy színcsatornán magas értéket adnak,
    # míg a fekete keret minden színcsatornán alacsony értékű.
    bright = cv2.medianBlur(img, 5).max(axis=2)
    h, w = bright.shape
    block = max(3, (min(h, w) // 5) | 1)
    th = cv2.adaptiveThreshold(
        bright, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 10
    )
    # Becsillanás okozta összeköttetések megszüntetése a rácsnál és a külső keretnél
    k = max(3, (min(h, w) // 80) | 1)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    # RETR_LIST használata RETR_EXTERNAL helyett:
    # a matricák a háttérkomponens belső területén helyezkednek el,
    # ezért RETR_EXTERNAL használatával nem kerülnének felismerésre

    contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area, max_area = h * w * 0.0025, h * w * 0.07
    mask = np.zeros_like(bright)
    kept = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area < area < max_area):
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x < 2 or y < 2 or x + bw > w - 2 or y + bh > h - 2:
            continue  # A kép szélét érinti: valószínűleg asztal vagy háttérelem
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if area / hull_area < 0.8:
            continue  # Nem eléggé konvex ahhoz, hogy matricának tekintsük
        cv2.drawContours(mask, [cnt], -1, 255, -1)
        kept += 1
    if kept < 6:
        raise RuntimeError(f"Csak {kept} matricaszerű területet találtam - nincs kocka a képen?")
    return mask


def _line(p, q):
    """Két ponton átmenő homogén egyenes meghatározása"""
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


def expand_hexagon(bright, hexa):
    """A hatszög éleinek kiterjesztése a kocka tényleges körvonaláig.

    A matricák konvex burka a külső fekete keret miatt a valódi körvonalon
    belül helyezkedik el. Minden él esetén a kifelé mutató normálvektor mentén
    meghatározzuk a keret és a háttér határát, majd ennek alapján korrigáljuk
    az él helyzetét. A sarokpontokat a módosított szomszédos élek
    metszéspontjaiból számítjuk újra.
    """
    h, w = bright.shape
    c = hexa.mean(axis=0)
    n_pts = len(hexa)
    edge_len = np.mean(
        [np.linalg.norm(hexa[(i + 1) % n_pts] - hexa[i]) for i in range(n_pts)]
    )
    cap = max(4, int(edge_len * 0.12))
    fallback = edge_len * 0.035

    lines = []
    for i in range(n_pts):
        p, q = hexa[i], hexa[(i + 1) % n_pts]
        d = q - p
        normal = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if np.dot(normal, (p + q) / 2 - c) < 0:
            normal = -normal

        widths = []
        for t in np.linspace(0.1, 0.9, 17):
            base = p + t * d
            in_bezel = False
            for s in range(cap + 1):
                x, y = (base + s * normal).astype(int)
                if not (0 <= x < w and 0 <= y < h):
                    break
                if not in_bezel and bright[y, x] < 90:
                    in_bezel = True  # Belépés a sötét külső keret területére
                elif in_bezel and bright[y, x] > 110:
                    widths.append(s)  # Kilépés a keretből a háttér irányába
                    break
        m = float(np.median(widths)) if len(widths) >= 5 else fallback
        lines.append(_line(p + normal * m, q + normal * m))

    out = []
    for i in range(n_pts):
        x = np.cross(lines[i - 1], lines[i])
        out.append(x[:2] / x[2])
    return np.array(out)


def find_hexagon(mask):
    """A matricák konvex burkának redukálása a kocka 6 sziluettsarkára.
    Ha egy sarokmatrica nem kerül felismerésre, a konvex burok adott sarka
    levágott lehet. Ezért kezdetben több csúcspontot is elfogadunk, majd a
    hibásan kialakult kisebb éleket összevonjuk. A valódi sarokpontokat a
    szomszédos élek metszéspontjából állítjuk helyre.
    """
    pts = cv2.findNonZero(mask)
    if pts is None:
        raise RuntimeError("Nem találtam kockát a képen")
    hull = cv2.convexHull(pts)

    peri = cv2.arcLength(hull, True)
    hexa = None
    for eps in np.linspace(0.004, 0.06, 40):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) <= 12:
            hexa = approx.reshape(-1, 2).astype(np.float64)
            break
    if hexa is None or len(hexa) < 6:
        raise RuntimeError(
            "Nem találtam meg a 6 sarkot - "
            "ellenőrizd a _debug.png -t."
        )

    # Azt az élt vonjuk össze, amelynek eltávolítása a legkisebb területváltozást okozza.
    # A lekerekítési hibák és a levágott sarkok csak kis területet érintenek,
    # míg egy valódi hatszögél összevonása nagy háromszögnyi területváltozást eredményezne.
    # Így a valódi sarokpontok nem kerülnek eltávolításra.
    while len(hexa) > 6:
        n = len(hexa)
        best, best_cost, best_pt = None, None, None
        for i in range(n):
            j = (i + 1) % n
            x = np.cross(
                _line(hexa[i - 1], hexa[i]), _line(hexa[j], hexa[(j + 1) % n])
            )
            if abs(x[2]) < 1e-9:
                continue  # A szomszédos élek párhuzamosak, ezért nem vonhatók össze
            pt = x[:2] / x[2]
            d1, d2 = hexa[j] - hexa[i], pt - hexa[i]
            cost = abs(d1[0] * d2[1] - d1[1] * d2[0]) / 2
            if best_cost is None or cost < best_cost:
                best, best_cost, best_pt = i, cost, pt
        if best is None:
            raise RuntimeError("Nem sikerült a kocka körvonalát 6 sarokpontra egyszerűsíteni.")
        hexa[best] = best_pt
        hexa = np.delete(hexa, (best + 1) % n, axis=0)
    return hexa


def order_hexagon(pts):
    """A sarokpontok rendezése T, UR, LR, B, LL, UL sorrendbe, fentről indulva, az óramutató járásával megegyező irányban."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]          # Az y lefelé nő, ezért a sorrend a képen óramutató járása szerinti
    top = int(np.argmin(pts[:, 1]))     # Kezdés a legfelső sarokponttól
    return np.roll(pts, -top, axis=0)


def near_corner(T, UR, LR, B, LL, UL):
    """A három látható oldal találkozási pontjának kezdeti becslése.

    Mivel az egyes oldalak közelítőleg paralelogrammának tekinthetők,
    a közös sarokpont helyzete mindhárom oldal alapján megbecsülhető,
    majd ezek átlaga adja a kezdeti értéket.
    """
    c_top = UL + UR - T
    c_left = UL + B - LL
    c_right = UR + B - LR
    return (c_top + c_left + c_right) / 3.0


def snap_to_junction(bright, c, hexagon):
    """A becsült közös sarokpont illesztése a fekete Y-alakú rácscsomópontra.

    A három látható oldal egy vastag, fekete, háromirányú csomópontban találkozik.
    A program néhány mean-shift lépéssel a környezet legsötétebb pixeleinek
    súlypontja felé mozgatja a becsült pontot, így pontosítva annak helyzetét.
    """
    h, w = bright.shape
    scale = np.mean(np.linalg.norm(hexagon - hexagon.mean(axis=0), axis=1))
    r = max(8, int(scale * 0.18))
    for _ in range(3):
        x0, y0 = max(int(c[0]) - r, 0), max(int(c[1]) - r, 0)
        x1, y1 = min(int(c[0]) + r + 1, w), min(int(c[1]) + r + 1, h)
        win = bright[y0:y1, x0:x1]
        if win.size == 0:
            break
        thr = np.percentile(win, 25)
        if thr > 120:
            break  # Nincs sötét csomópont, ezért megtartjuk a geometriai becslést
        ys, xs = np.nonzero(win <= thr)
        c = np.array([x0 + xs.mean(), y0 + ys.mean()])
    return c


def refit_as_cube(pts7, w, h):
    """A 7 felismert pont illesztése egy 3D kockamodell vetületéhez.

    A solvePnP segítségével meghatározzuk a kocka helyzetét, majd a modell
    sarokpontjait visszavetítjük a képre. Ez csökkenti a detektálási hibák
    hatását, és segít a részben levágott sarokpontok helyreállításában.

    Sikertelen illesztés esetén None értéket ad vissza.
    """
    # Tengelyek: X az UL, Y az UR, Z a B pont felé mutat.
    # Ez az OpenCV lefelé növekvő y tengelyű kamerarendszerében jobbsodrású koordinátarendszert ad.
    # Az X->UR, Y->UL kiosztás tükrözött kockát eredményezne, amely nem illeszthető megfelelően.
    model = np.float32([
        [1, 1, 0],  # T
        [0, 1, 0],  # UR
        [0, 1, 1],  # LR
        [0, 0, 1],  # B
        [1, 0, 1],  # LL
        [1, 0, 0],  # UL
        [0, 0, 0],  # C (közös sarokpont)
    ])
    img_pts = np.float32(pts7).reshape(-1, 1, 2)
    diag = float(np.hypot(w, h))
    # Egy levágott vagy elcsúszott sarokpont ne rontsa el a teljes illesztést:
    # kipróbáljuk az összes olyan részhalmazt, amelyből egy vagy két pont hiányzik,
    # majd azt az illesztést tartjuk meg, amellyel a 7 sarokpont közül a legtöbb összhangban van.
    subsets = [tuple(range(7))]
    subsets += list(combinations(range(7), 6))
    subsets += list(combinations(range(7), 5))

    # Először szigorúbb toleranciával próbálkozunk. Ha nem alakul ki megfelelő egyezés
    # (például több sarokpont elcsúszott vagy a kép széle levágta), lazább toleranciával újrapróbáljuk.
    for inlier_tol in (0.012 * diag, 0.022 * diag):
        best_score, best_proj = None, None
        for f in (0.8, 1.2, 2.0, 3.5, 6.0):
            k = np.float32([
                [f * max(w, h), 0, w / 2],
                [0, f * max(w, h), h / 2],
                [0, 0, 1],
            ])
            for sub in subsets:
                sub = list(sub)
                ok, rvec, tvec = cv2.solvePnP(
                    model[sub], img_pts[sub], k, None, flags=cv2.SOLVEPNP_SQPNP
                )
                if not ok:
                    continue
                try:
                    rvec, tvec = cv2.solvePnPRefineLM(
                        model[sub], img_pts[sub], k, None, rvec, tvec
                    )
                except cv2.error:
                    continue
                proj, _ = cv2.projectPoints(model, rvec, tvec, k, None)
                proj = proj.reshape(-1, 2).astype(np.float64)
                res = np.linalg.norm(proj - pts7, axis=1)
                inl = res < inlier_tol
                if inl.sum() < 5:
                    continue
                score = (int(inl.sum()), -float(res[inl].mean()))
                if best_score is None or score > best_score:
                    best_score, best_proj = score, proj
        if best_proj is not None:
            return best_proj
    return None  # Nem találtunk a felismert sarokpontokra megfelelő kockaillesztést


def refine_hexagon_edges(bright, hexa):
    """A kocka sziluettjét alkotó élek helyzetének pontosítása.
    
    Az élekre merőleges fényességprofilokon megkeressük a sötét külső keret
    és a háttér közötti legerősebb átmenetet, majd az így kapott pontokra
    robusztus egyenest illesztünk. A sarokpontokat a pontosított szomszédos
    élek metszéspontjaiból számítjuk újra.
    
    Elégtelen kontraszt esetén az él korábbi helyzete marad érvényben.
    """
    h, w = bright.shape
    c = hexa.mean(axis=0)
    n = len(hexa)
    edge_len = np.mean(
        [np.linalg.norm(hexa[(i + 1) % n] - hexa[i]) for i in range(n)]
    )
    r = max(6, int(edge_len * 0.07))  # Keresési sugár az él mindkét oldalán
    ss = np.arange(-r, r + 1)

    lines = []
    for i in range(n):
        p, q = hexa[i], hexa[(i + 1) % n]
        d = q - p
        normal = np.array([d[1], -d[0]]) / np.linalg.norm(d)
        if np.dot(normal, (p + q) / 2 - c) < 0:
            normal = -normal

        pts = []
        for t in np.linspace(0.04, 0.96, 47):
            base = p + t * d
            xy = np.round(base + ss[:, None] * normal).astype(int)
            # A képhatáron kívüli mintákat a szélső pixelre korlátozzuk az eldobás helyett.
            # A szélső pixel ismétlése nem hoz létre mesterséges intenzitásátmenetet.
            xy[:, 0] = np.clip(xy[:, 0], 0, w - 1)
            xy[:, 1] = np.clip(xy[:, 1], 0, h - 1)
            prof = bright[xy[:, 1], xy[:, 0]].astype(np.float64)
            # A profil széleit a szélső érték ismétlésével egészítjük ki.
            # A nullákkal történő kitöltés hamis, nagy sötét-világos átmenetet hozna létre a profil végein.
            sm = np.convolve(np.pad(prof, 2, mode="edge"),
                             np.ones(5) / 5, mode="valid")
            diff = np.diff(sm)
            j = int(np.argmax(diff))  # A kifelé haladó legerősebb sötét-világos átmenet
            if not (2 <= j < len(sm) - 3):
                continue
            inside = sm[max(0, j - 6):j + 1].min()
            outside = sm[j + 1:j + 8].max()
            if diff[j] < 8 or outside - inside < 50 or inside > 120:
                continue  # Nem található megbízható átmenet a keret és a háttér között
            pts.append(base + (ss[j] + 0.5) * normal)

        if len(pts) >= 7:
            vx, vy, x0, y0 = cv2.fitLine(
                np.float32(pts), cv2.DIST_HUBER, 0, 0.01, 0.01
            ).ravel()
            lines.append(_line([x0, y0], [x0 + vx, y0 + vy]))
        else:
            lines.append(_line(p, q))  # Megtartjuk a modellillesztéssel meghatározott élt

    out = []
    for i in range(n):
        x = np.cross(lines[i - 1], lines[i])
        out.append(x[:2] / x[2])
    return np.array(out)


def warp_face(img, quad):
    """Egy kockaoldal négyszögének perspektivikus transzformálása síkbeli négyzetté."""
    dst = np.float32([[0, 0], [FACE_SIZE, 0], [FACE_SIZE, FACE_SIZE], [0, FACE_SIZE]])
    m = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, m, (FACE_SIZE, FACE_SIZE))


def extract_faces(img):
    """A kivágott kockaoldalak és a hibakeresési kép előállítása."""
    mask = cube_mask(img)
    bright = cv2.medianBlur(img, 5).max(axis=2)
    hexagon = expand_hexagon(bright, order_hexagon(find_hexagon(mask)))
    T, UR, LR, B, LL, UL = hexagon
    C = snap_to_junction(bright, near_corner(T, UR, LR, B, LL, UL), hexagon)

    refit = refit_as_cube(np.vstack([hexagon, C[None, :]]), img.shape[1], img.shape[0])
    if refit is not None:
        hexagon, C = refit[:6], refit[6]

    # Az élek helyzetének pontosítása a képen, majd a közös sarokpont
    # ismételt illesztése a finomított külső keret alapján.
    hexagon = refine_hexagon_edges(bright, hexagon)
    T, UR, LR, B, LL, UL = hexagon
    C = snap_to_junction(bright, C, hexagon)

    faces = {
        "top": warp_face(img, [T, UR, C, UL]),
        "left": warp_face(img, [UL, C, B, LL]),
        "right": warp_face(img, [C, UR, LR, B]),
    }

    debug = img.copy()
    hexagon = np.int32([T, UR, LR, B, LL, UL])
    cv2.polylines(debug, [hexagon], True, (0, 0, 255), 3)
    for p in (T, UR, LR, B, LL, UL, C):
        cv2.circle(debug, tuple(np.int32(p)), 8, (0, 255, 0), -1)
    cv2.line(debug, tuple(np.int32(C)), tuple(np.int32(UL)), (0, 0, 255), 2)
    cv2.line(debug, tuple(np.int32(C)), tuple(np.int32(UR)), (0, 0, 255), 2)
    cv2.line(debug, tuple(np.int32(C)), tuple(np.int32(B)), (0, 0, 255), 2)
    return faces, debug


def main():
    input_dir = Path(INPUT_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Nem találom a bemeneti mappát: {input_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = output_dir / DEBUG_SUBDIR
    debug_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted([
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])

    if len(image_paths) != 2:
        raise ValueError(
            f"A '{INPUT_DIR}' mappában pontosan 2 képnek kell lennie. "
            f"Jelenleg {len(image_paths)} feldolgozható kép található."
        )

    print(f"Talált bemeneti képek száma: {len(image_paths)}")
    print(f"Kimeneti mappa: {output_dir}\n")

    output_index = 1

    # A két képet név szerint rendezett sorrendben dolgozzuk fel.
    # Mindegyikből felső, bal és jobb sorrendben készül 3 oldal.
    for img_path in image_paths:
        print(f"Feldolgozás: {img_path.name}")

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(
                f"Nem sikerült beolvasni a képet: {img_path}"
            )

        faces, debug = extract_faces(img)

        debug_path = debug_dir / f"debug_{img_path.stem}.png"
        if not cv2.imwrite(str(debug_path), debug):
            raise RuntimeError(
                f"Nem sikerült elmenteni a debug képet: {debug_path}"
            )
        print(f"  debug -> {debug_path}")

        for face_name in ("top", "left", "right"):
            face = faces[face_name]

            out_path = output_dir / f"{output_index}.png"

            if not cv2.imwrite(str(out_path), face):
                raise RuntimeError(
                    f"Nem sikerült elmenteni a képet: {out_path}"
                )

            print(
                f"  {face_name:5s} -> {out_path.name}"
            )

            output_index += 1

        print()

    print("Kész.")
    print(f"Elkészült 6 kockaoldal: {output_dir}")
    print(f"Debug képek: {debug_dir}")


if __name__ == "__main__":
    main()
