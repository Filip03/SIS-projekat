"""Hibridna detekcija cestica: klasicna obrada + SAM2 sa point promptovima.

Tok:
  1. Klasika: maska "cestica vs izolacija" + watershed -> po jedan centar
     (marker) za svaku cesticu.
  2. SAM2: za svaki centar jedan pozitivan point prompt, a centri susjednih
     cestica kao negativni promptovi (da maska ne "pobjegne" u susjeda).
  3. Spajanje: SAM maske se sijeku sa klasicnom maskom, preklapanja se
     razrjesavaju, a gdje SAM zakaze, ostaje watershed regija.
  4. Izvoz: minAreaRect + broj piksela -> CSV u formatu iz projekta.

Pokretanje:
    python hybrid.py data/images predictions/ \
        --sam-config configs/sam2.1/sam2.1_hiera_l.yaml \
        --sam-checkpoint checkpoints/sam2.1_hiera_large.pt
    python hybrid.py data/images predictions/ --no-sam    # samo klasika
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
CSV_COLUMNS = ("centroid_x", "centroid_y", "area_px",
               "major_axis_px", "minor_axis_px", "orientation_deg")


# ---------------------------------------------------------------------------
# 1. Klasicna obrada
# ---------------------------------------------------------------------------

def normalize_illumination(gray: np.ndarray, sigma: float) -> np.ndarray:
    """Oduzima sporo promjenljivu pozadinu i vraca sliku u [0, 1]."""
    g = gray.astype(np.float32)
    background = cv2.GaussianBlur(g, (0, 0), sigma)
    flat = g / (background + 1e-3)
    lo, hi = np.percentile(flat, (1, 99))
    return np.clip((flat - lo) / (hi - lo + 1e-6), 0, 1)


def foreground_mask(bgr: np.ndarray, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Maska cestica i normalizovana svjetlina.

    Cestice su crvenkaste (visok a*) ili vrlo svijetle; izolacija je
    tamno siva. Kombinujemo oba signala i pragujemo Otsuom.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = normalize_illumination(lab[..., 0], p["bg_sigma"])
    a = lab[..., 1].astype(np.float32) - 128.0           # crvenkasto > 0
    a = np.clip(a / (np.percentile(a, 99) + 1e-6), 0, 1)

    score = np.maximum(L, p["color_weight"] * a + (1 - p["color_weight"]) * L)
    score8 = (score * 255).astype(np.uint8)
    score8 = cv2.GaussianBlur(score8, (0, 0), 1.0)
    _, mask = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = mask > 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    mask = ndi.binary_fill_holes(mask)
    return mask, L


def crack_map(L: np.ndarray, p: dict) -> np.ndarray:
    """Tanke linije (pukotine), i tamne i svijetle, kao maska."""
    sigmas = p["ridge_sigmas"]
    dark = sato(L, sigmas=sigmas, black_ridges=True)
    bright = sato(L, sigmas=sigmas, black_ridges=False)
    ridges = np.maximum(dark, 0.5 * bright)   # svijetle pukotine su rjedje
    thr = np.percentile(ridges, p["ridge_percentile"])
    return ridges > thr


def classical_labels(bgr: np.ndarray, p: dict):
    """Vraca (labele iz watersheda, centre markera kao (x, y), fg masku)."""
    fg, L = foreground_mask(bgr, p)
    fg = remove_small(ndi.label(fg)[0], p["min_area"]) > 0   # mrlje u izolaciji
    split = fg & ~crack_map(L, p) if p["use_cracks"] else fg

    dist = ndi.distance_transform_edt(split).astype(np.float32)
    # glatka udaljenost: hrapava ivica vise ne pravi lazne vrhove
    dist = cv2.GaussianBlur(dist, (0, 0), p["dist_smooth"])
    # tipican poluprecnik cestice odredjujemo iz same slike, ne hardkodujemo
    typical_r = float(np.percentile(dist[dist > 0], 90)) if dist.any() else 5.0

    # h-maxima: vrh postaje marker samo ako je bar h piksela visi od "sedla"
    # prema susjednom vrhu. Dvije cestice spojene uskim vratom imaju duboko
    # sedlo (dva markera); jedna izduzena cestica nema (jedan marker).
    if p["marker_mode"] == "log":
        # Relativni kriterijum, nezavisan od velicine cestice: dva vrha se
        # razdvajaju ako je sedlo izmedju njih nize od neck_ratio * nizi vrh.
        # (h-maxima na log(dist): log(vrh) - log(sedlo) > -log(neck_ratio))
        h = -math.log(p["neck_ratio"])
        peaks_mask = h_maxima(np.log1p(dist), h) & split
    else:
        h = max(1.0, p["h_frac"] * typical_r)
        peaks_mask = h_maxima(dist, h) & split
    markers, n = ndi.label(peaks_mask)

    labels = watershed(-dist, markers, mask=fg)
    labels = remove_small(labels, p["min_area"])
    com = ndi.center_of_mass(peaks_mask, markers, range(1, n + 1))
    centers = np.array([(c, r) for r, c in com], dtype=np.float32).reshape(-1, 2)
    return labels, centers, fg


def remove_small(labels: np.ndarray, min_area: int) -> np.ndarray:
    counts = np.bincount(labels.ravel())
    small = counts < min_area
    small[0] = False
    labels = labels.copy()
    labels[small[labels]] = 0
    return labels


# ---------------------------------------------------------------------------
# 2. SAM2 sa point promptovima (po plocicama, jer SAM interno radi na 1024 px)
# ---------------------------------------------------------------------------

class SamRefiner:
    def __init__(self, config: str, checkpoint: str, device: str | None = None):
        import os
        import torch
        # Na Pythonu 3.14 PyTorch nema TorchScript; SAM2 ga koristi samo da
        # ubrza predobradu slike, pa je obican (neskriptovan) modul isti.
        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda module, *args, **kwargs: module
        import sam2.build_sam as build_module
        from hydra import initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        # SAM2 trazi konfiguracije kao Python modul, sto na nekim kombinacijama
        # Python/hydra/editable instalacije ne radi. Dajemo hydri direktno
        # folder paketa; config ime (configs/sam2.1/...) je relativno na njega.
        # (sam2.__file__ moze biti None ako se paket ucita kao namespace.)
        package_dir = os.path.dirname(os.path.abspath(build_module.__file__))
        if not os.path.isdir(os.path.join(package_dir, "configs")):
            raise RuntimeError(f"Nema foldera 'configs' u {package_dir}")
        GlobalHydra.instance().clear()
        initialize_config_dir(config_dir=package_dir, version_base="1.2")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.device = device
        model = build_sam2(config, checkpoint, device=device)
        self.predictor = SAM2ImagePredictor(model)

    def refine(self, rgb: np.ndarray, centers: np.ndarray, fg: np.ndarray,
               p: dict, active: np.ndarray | None = None) -> list[tuple]:
        """Za svaki aktivni centar vraca (maska plocice, y0, x0, score, indeks).

        Svi centri sluze kao negativni promptovi susjedima, ali se maska
        trazi samo za aktivne (u drugom krugu: samo za nove centre).
        Maske se cuvaju u velicini plocice, ne cijele slike (memorija).
        """
        h, w = fg.shape
        tile, overlap = p["tile"], p["tile_overlap"]
        step = tile - overlap
        results = []
        done = np.zeros(len(centers), dtype=bool)
        if active is not None:
            done |= ~active

        ys = list(range(0, max(h - overlap, 1), step))
        xs = list(range(0, max(w - overlap, 1), step))
        for y0 in ys:
            for x0 in xs:
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                # centar obradjujemo u plocici gdje nije blizu ivice plocice
                m = overlap // 2
                inner = ((centers[:, 0] >= x0 + (m if x0 > 0 else 0))
                         & (centers[:, 0] < x1 - (m if x1 < w else 0))
                         & (centers[:, 1] >= y0 + (m if y0 > 0 else 0))
                         & (centers[:, 1] < y1 - (m if y1 < h else 0))
                         & ~done)
                todo = np.nonzero(inner)[0]
                if todo.size == 0:
                    continue
                crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
                with self.torch.inference_mode():
                    self.predictor.set_image(crop)
                    local = centers - np.array([x0, y0], dtype=np.float32)
                    for i in todo:
                        mask, score = self._one(local, i, fg[y0:y1, x0:x1], p)
                        done[i] = True
                        if mask is None:
                            continue
                        results.append((mask, y0, x0, score, i))
        return results

    def _one(self, local_centers, i, fg_crop, p):
        """Jedan pozitivan prompt + negativni u najblizim susjednim centrima."""
        point = local_centers[i]
        d = np.linalg.norm(local_centers - point, axis=1)
        d[i] = np.inf
        neighbors = np.argsort(d)[:p["n_negative"]]
        neighbors = neighbors[d[neighbors] < p["negative_radius"]]

        coords = np.vstack([point[None], local_centers[neighbors]])
        labels = np.array([1] + [0] * len(neighbors), dtype=np.int32)
        masks, scores, _ = self.predictor.predict(
            point_coords=coords, point_labels=labels, multimask_output=True)

        best, best_score = None, -1.0
        for mask, score in zip(masks.astype(bool), scores):
            area = int(mask.sum())
            if area < p["min_area"]:
                continue
            inside = (mask & fg_crop).sum() / area
            if inside < p["min_fg_fraction"]:     # maska je "pojela" izolaciju
                continue
            if score > best_score:
                best, best_score = mask & fg_crop, float(score)
        return best, best_score


def leftover_centers(sam_results, fg: np.ndarray, p: dict) -> np.ndarray:
    """Novi promptovi za dijelove maske koje nijedna SAM maska nije pokrila.

    Tipican slucaj: dvije krupne cestice spojene sirokom stranom dobiju jedan
    marker; SAM izdvoji jednu, a ostatak druge ostane nepokriven -> ovdje
    dobija svoj centar (najdublja tacka ostatka).
    """
    covered = np.zeros(fg.shape, dtype=bool)
    for mask, y0, x0, _, _ in sam_results:
        covered[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] |= mask
    left = fg & ~covered
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, k) > 0
    labels, n = ndi.label(left)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    dist = ndi.distance_transform_edt(left)
    sizes = np.bincount(labels.ravel())
    points = []
    for lab, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None or sizes[lab] < p["leftover_min_area"]:
            continue
        d = np.where(labels[sl] == lab, dist[sl], 0)
        r, c = np.unravel_index(int(d.argmax()), d.shape)
        points.append((c + sl[1].start, r + sl[0].start))
    return np.array(points, dtype=np.float32).reshape(-1, 2)


def merge(sam_results, ws_labels: np.ndarray, p: dict) -> np.ndarray:
    """SAM maske imaju prednost; preklapanja ide jacoj; rupe popuni watershed."""
    h, w = ws_labels.shape
    out = np.zeros((h, w), dtype=np.int32)
    order = sorted(sam_results, key=lambda r: -r[3])     # po SAM scoreu
    next_id = 1
    for mask, y0, x0, _, _ in order:
        view = out[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
        free = mask & (view == 0)
        n_free = int(free.sum())
        if n_free < p["keep_fraction"] * mask.sum() or n_free < p["min_area"]:
            continue
        view[free] = next_id
        next_id += 1

    # watershed regije koje SAM nije pokrio (npr. SAM odbacio masku)
    for lab in np.unique(ws_labels):
        if lab == 0:
            continue
        region = ws_labels == lab
        free = region & (out == 0)
        if free.sum() >= p["fallback_fraction"] * region.sum() and free.sum() >= p["min_area"]:
            out[free] = next_id
            next_id += 1
    return remove_small(out, p["min_area"])


# ---------------------------------------------------------------------------
# 3. Izvoz u CSV
# ---------------------------------------------------------------------------

def label_rows(labels: np.ndarray, min_area: int, box_pad: float = 1.0,
               box_method: str = "minarea", box_center: str = "centroid") -> list[dict]:
    """Jedan red po cestici.

    box_method: "minarea" - najmanji rotirani pravougaonik (cv2.minAreaRect)
                "pca"     - ugao iz glavne ose oblika (momenti drugog reda),
                            stranice = raspon piksela duz te ose i normale
    box_center: "centroid" - tezište piksela;  "box" - centar pravougaonika
    """
    rows = []
    objects = ndi.find_objects(labels)
    for lab, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        region = (labels[sl] == lab).astype(np.uint8)
        area = int(region.sum())
        if area < min_area:
            continue
        if box_method == "pca":
            ys, xs = np.nonzero(region)
            xs = xs + float(sl[1].start)
            ys = ys + float(sl[0].start)
            cx, cy = xs.mean(), ys.mean()
            cov = np.cov(np.vstack([xs - cx, ys - cy]))
            evals, evecs = np.linalg.eigh(cov)
            u = evecs[:, 1]                          # glavna osa
            v = np.array([-u[1], u[0]])
            pu = (xs - cx) * u[0] + (ys - cy) * u[1]
            pv = (xs - cx) * v[0] + (ys - cy) * v[1]
            if box_center == "box":
                mu, mv = (pu.max() + pu.min()) / 2, (pv.max() + pv.min()) / 2
                cx, cy = cx + mu * u[0] + mv * v[0], cy + mu * u[1] + mv * v[1]
            major = pu.max() - pu.min() + box_pad
            minor = max(pv.max() - pv.min() + box_pad, 1.0)
            if minor > major:
                major, minor, u = minor, major, v
            angle = math.degrees(math.atan2(u[1], u[0])) % 180.0
            rows.append({"centroid_x": float(cx), "centroid_y": float(cy),
                         "area_px": area, "major_axis_px": float(major),
                         "minor_axis_px": float(minor), "orientation_deg": angle})
            continue
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        pts = np.vstack(contours).reshape(-1, 2).astype(np.float32)
        pts += np.array([sl[1].start, sl[0].start], dtype=np.float32)
        rect = cv2.minAreaRect(pts)
        box = cv2.boxPoints(rect)                        # 4 ugla, redom
        # ugao duze strane racunamo sami: od +x ka +y (y ide nadolje)
        e1, e2 = box[1] - box[0], box[2] - box[1]
        len1, len2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        major_vec = e1 if len1 >= len2 else e2
        angle = math.degrees(math.atan2(major_vec[1], major_vec[0])) % 180.0
        # kontura ide kroz centre rubnih piksela, pa box_pad=1 obuhvati cijele
        # piksele; vece/manje vrijednosti ispravljaju sistematsko odstupanje
        # nase granice od anotacija (vidi diagnose.py)
        major = max(len1, len2) + box_pad
        minor = max(min(len1, len2) + box_pad, 1.0)
        if box_center == "box":
            cx, cy = float(rect[0][0]), float(rect[0][1])
        else:
            ys, xs = np.nonzero(region)
            cx, cy = float(xs.mean() + sl[1].start), float(ys.mean() + sl[0].start)
        rows.append({
            "centroid_x": cx,
            "centroid_y": cy,
            "area_px": area,
            "major_axis_px": major,
            "minor_axis_px": minor,
            "orientation_deg": angle,
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v)
                             for k, v in row.items()})


def save_overlay(bgr: np.ndarray, rows: list[dict], path: Path) -> None:
    vis = bgr.copy()
    for r in rows:
        rect = ((r["centroid_x"], r["centroid_y"]),
                (r["major_axis_px"], r["minor_axis_px"]), r["orientation_deg"])
        box = cv2.boxPoints(rect).astype(np.int32)
        cv2.polylines(vis, [box], True, (0, 255, 0), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), vis)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEFAULTS = dict(
    bg_sigma=60.0,            # sirina zamucenja za pozadinu (px)
    color_weight=0.6,         # koliko boja (a*) utice na masku
    use_cracks=False,         # prvo bez pukotina; ukljuci kad markeri valjaju
    ridge_sigmas=(1.0, 2.0),  # debljine pukotina koje trazimo
    ridge_percentile=98.5,    # samo najjace linije su pukotine
    dist_smooth=2.0,          # zamucenje distance mape (px)
    marker_mode="log",        # "log" (relativni vrat) ili "abs" (h_frac)
    neck_ratio=0.7,          # "log": razdvoji ako je vrat < 75% sire cestice
                              #   spojene -> povecaj (0.85); isjeckane -> smanji
    h_frac=0.25,              # "abs": dubina sedla kao dio tipicnog r
    shrink_px=1,              # suzi svaku cesticu za ovoliko px (maske prevelike)
    box_pad=2.0,              # px dodati na stranice boxa (moze i negativno)
    box_method="minarea",     # "minarea" (cv2.minAreaRect) ili "pca" (glavna osa)
    box_center="box",    # "centroid" (tezište piksela) ili "box" (centar boxa)
    min_area=500,             # globalni filter sitnih predikcija (sweep)
    tile=1024, tile_overlap=320,  # preklop >= precnik najvece cestice
    sam_rounds=2,             # 2. krug: promptovi za nepokrivene ostatke
    leftover_min_area=300,    # ostatak manji od ovoga ne dobija prompt
    n_negative=6, negative_radius=150.0,
    min_fg_fraction=0.85,     # SAM maska mora biti vecinom na cesticama
    keep_fraction=0.6,        # koliko maske mora ostati poslije preklapanja
    fallback_fraction=0.7,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--no-sam", action="store_true")
    ap.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    ap.add_argument("--sam-checkpoint", default="checkpoints/sam2.1_hiera_large.pt")
    ap.add_argument("--overlay-dir", type=Path, default=None,
                    help="Snimi slike sa nacrtanim boxovima, za pregled.")
    ap.add_argument("--save-labels", type=Path, default=None, metavar="DIR",
                    help="Snimi segmentaciju (prije naknadne obrade), da je "
                         "sweep.py --labels-dir moze koristiti bez SAM-a.")
    ap.add_argument("--from-labels", type=Path, default=None, metavar="DIR",
                    help="Ne segmentiraj ponovo: ucitaj snimljenu segmentaciju "
                         "(--save-labels) i uradi samo naknadnu obradu.")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Promijeni parametar, npr. --set h_frac=0.35 "
                         "--set use_cracks=True (moze vise puta).")
    args = ap.parse_args(argv)
    p = with_overrides(args.set)

    refiner = None if (args.no_sam or args.from_labels) else SamRefiner(args.sam_config, args.sam_checkpoint)

    paths = sorted(q for q in args.images.iterdir() if q.suffix.lower() in IMAGE_EXTS)
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if args.from_labels:
            labels = np.load(args.from_labels / f"{path.stem}.npz")["labels"]
            n_markers = int(labels.max())
        else:
            labels, n_markers = compute_labels(bgr, p, refiner)
        if args.save_labels:
            args.save_labels.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.save_labels / f"{path.stem}.npz", labels=labels)
        rows = finalize(labels, p)
        write_csv(rows, args.out / f"{path.stem}.csv")
        if args.overlay_dir:
            save_overlay(bgr, rows, args.overlay_dir / f"{path.stem}.png")
        print(f"{path.stem}: {n_markers} markera -> {len(rows)} cestica")
    return 0


def with_overrides(pairs: list[str]) -> dict:
    """DEFAULTS + izmjene oblika 'kljuc=vrijednost'."""
    import ast
    p = dict(DEFAULTS)
    for pair in pairs:
        key, _, value = pair.partition("=")
        if key not in p:
            raise SystemExit(f"Nepoznat parametar: {key}")
        try:
            p[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            p[key] = value      # tekst bez navodnika (PowerShell ih skida)
    return p


def predict_rows(bgr: np.ndarray, p: dict, refiner=None) -> tuple[list[dict], int]:
    """Cijeli pipeline za jednu sliku: vraca (redovi za CSV, broj markera)."""
    labels, n_markers = compute_labels(bgr, p, refiner)
    return finalize(labels, p), n_markers


def finalize(labels: np.ndarray, p: dict) -> list[dict]:
    """Naknadna obrada segmentacije (brza): suzavanje, filter, boxovi."""
    if p["shrink_px"] > 0:
        labels = shrink_labels(labels, p["shrink_px"])
    labels = remove_small(labels, p["min_area"])
    return label_rows(labels, p["min_area"], p["box_pad"],
                      p["box_method"], p["box_center"])


def compute_labels(bgr: np.ndarray, p: dict, refiner=None) -> tuple[np.ndarray, int]:
    """Segmentacija (spora, sa SAM-om): klasika + opciono SAM."""
    ws_labels, centers, fg = classical_labels(bgr, p)
    if refiner is not None and len(centers):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = refiner.refine(rgb, centers, fg, p)
        for _ in range(p["sam_rounds"] - 1):
            new = leftover_centers(results, fg, p)
            if len(new) == 0:
                break
            active = np.r_[np.zeros(len(centers), bool), np.ones(len(new), bool)]
            centers = np.vstack([centers, new])
            results += refiner.refine(rgb, centers, fg, p, active=active)
        labels = merge(results, ws_labels, p)
    else:
        labels = ws_labels
    return labels, len(centers)


def shrink_labels(labels: np.ndarray, radius: int) -> np.ndarray:
    """Suzi svaku cesticu za `radius` px (od pozadine i od susjeda).

    Piksel ostaje samo ako u krugu poluprecnika radius svi pikseli imaju
    istu labelu: tada su min i max filter labela jednaki i razliciti od 0.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (2 * radius + 1, 2 * radius + 1))
    lab = labels.astype(np.float32)          # tacno za labele < 2^24
    lo = cv2.erode(lab, k, borderType=cv2.BORDER_REPLICATE)
    hi = cv2.dilate(lab, k, borderType=cv2.BORDER_REPLICATE)
    return np.where((lo == hi) & (labels > 0), labels, 0).astype(np.int32)


if __name__ == "__main__":
    raise SystemExit(main())
