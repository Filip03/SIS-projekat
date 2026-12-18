"""Dijagnostika: zasto se GT cestice ne uparuju (na IoU 0.5).

Za svaku sliku razvrsta GT cestice (i njihovu povrsinu) u kategorije:
  matched   - uparena (IoU >= 0.5)
  merged    - nase predikcija pokriva nju I bar jos jednu GT cesticu
              (cestice spojene; pomaze manji h_frac, SAM, bolje pukotine)
  split     - pokriva je 2+ nasih predikcija (cestica isjeckana; veci h_frac)
  missed    - skoro nista je ne pokriva (maska je propustila; boje/prag)
  imprecise - pokrivena jednom predikcijom ali IoU < 0.5 (losa granica)
i broji lazne predikcije (ne preklapaju nijednu GT cesticu).

Nacrta i overlay: GT crveno, predikcije zeleno.

    python diagnose.py images/ gt/ predictions/ --overlay-dir diag/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

import grade
import hybrid

CATS = ("matched", "merged", "split", "missed", "imprecise")


def intersections(pred: dict, gt: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IoU matrica i iz nje povrsine presjeka (n_pred x n_gt)."""
    ious = grade.iou_matrix(pred, gt)
    ap = grade.box_areas(pred)[:, None]
    ag = grade.box_areas(gt)[None, :]
    inter = ious * (ap + ag) / (1.0 + ious)
    return ious, inter, ag[0]


def classify(pred: dict, gt: dict) -> tuple[list[str], int]:
    ious, inter, gt_area = intersections(pred, gt)
    pred_area = grade.box_areas(pred)
    assign = grade.match_greedy(ious, 0.5)
    matched_gt = set(assign[assign >= 0].tolist())

    cover = inter / gt_area[None, :]                 # koliko pred pokriva GT
    # koliko GT cestica (pretezno) lezi u svakoj predikciji
    gts_inside = (inter / np.minimum(gt_area[None, :], pred_area[:, None])
                  > 0.5).sum(axis=1)

    cats = []
    for j in range(gt_area.size):
        if j in matched_gt:
            cats.append("matched")
            continue
        col = cover[:, j]
        if col.size == 0 or col.max() < 0.3:
            cats.append("missed")
            continue
        best = int(col.argmax())
        if gts_inside[best] >= 2:
            cats.append("merged")
        elif (col > 0.2).sum() >= 2:
            cats.append("split")
        else:
            cats.append("imprecise")
    false_pos = int((inter.sum(axis=1) < 0.1 * pred_area).sum())
    return cats, false_pos


def draw(bgr, table, color, vis):
    if table["centroid_x"].size == 0:
        return
    corners = grade.rect_corners(table["centroid_x"], table["centroid_y"],
                                 table["major_axis_px"], table["minor_axis_px"],
                                 table["orientation_deg"])
    cv2.polylines(vis, [c.astype(np.int32) for c in corners], True, color, 1,
                  cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", type=Path)
    ap.add_argument("gt", type=Path)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--overlay-dir", type=Path, default=None)
    args = ap.parse_args()

    print("Udio povrsine GT cestica po kategoriji (u zagradi broj cestica)")
    print(f"{'image':<8}" + "".join(f"{c:>17}" for c in CATS)
          + f"{'lazne pred.':>13}{'GT area p5/p50/p95':>24}")
    for gt_path in sorted(args.gt.glob("*.csv")):
        pred_path = args.pred / gt_path.name
        if not pred_path.exists():
            print(f"{gt_path.stem:<8} nema predikcije")
            continue
        gt = grade.read_particles(gt_path)
        pred = grade.read_particles(pred_path)
        cats, false_pos = classify(pred, gt)
        weights = np.maximum(gt["area_px"], 0)
        total = weights.sum()
        cells = ""
        for c in CATS:
            sel = np.array([k == c for k in cats])
            share = weights[sel].sum() / total if total else 0
            cells += f"{share:>11.0%} ({int(sel.sum()):>4})"
        q = np.percentile(gt["area_px"], [5, 50, 95]).round().astype(int)
        print(f"{gt_path.stem:<8}{cells}{false_pos:>13}"
              f"{'/'.join(map(str, q)):>24}")

        # preciznost boxova: F1 po pragovima i odnos velicina uparenih parova
        per_t = grade.score_image(pred, gt)["per_threshold"]
        ious = grade.iou_matrix(pred, gt)
        a = grade.match_greedy(ious, 0.5)
        i_m = np.nonzero(a >= 0)[0]
        j_m = a[i_m]
        if i_m.size:
            d_major = np.median(pred["major_axis_px"][i_m] - gt["major_axis_px"][j_m])
            d_minor = np.median(pred["minor_axis_px"][i_m] - gt["minor_axis_px"][j_m])
            d_area = np.median(pred["area_px"][i_m] / np.maximum(gt["area_px"][j_m], 1))
            dang = np.abs(pred["orientation_deg"][i_m] - gt["orientation_deg"][j_m]) % 180
            dang = np.median(np.minimum(dang, 180 - dang))
            mean_iou = ious[i_m, j_m].mean()
        else:
            d_major = d_minor = d_area = dang = mean_iou = float("nan")
        print(f"{'':<8}F1 @0.5/0.75/0.9: {per_t[0.5]:.2f}/{per_t[0.75]:.2f}/{per_t[0.9]:.2f}"
              f"   upareni: IoU {mean_iou:.2f}, duza str. {d_major:+.1f}px, "
              f"kraca {d_minor:+.1f}px, povrsina x{d_area:.2f}, ugao {dang:.1f}°")

        if args.overlay_dir:
            img = next((p for p in args.images.iterdir() if p.stem == gt_path.stem
                        and p.suffix.lower() in hybrid.IMAGE_EXTS), None)
            if img is None:
                continue
            vis = cv2.imread(str(img), cv2.IMREAD_COLOR)
            draw(vis, gt, (0, 0, 255), vis)
            draw(vis, pred, (0, 255, 0), vis)
            args.overlay_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.overlay_dir / f"{gt_path.stem}.png"), vis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
