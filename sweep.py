"""Isprobava kombinacije parametara klasicnog dijela i ispisuje skor.

Koristi iste funkcije kao hybrid.py i grade.py, tako da je skor isti kao
kad pokrenes grade.py, samo bez pisanja CSV-ova za svaku kombinaciju.

    python sweep.py images/ gt/
    python sweep.py images/ gt/ --grid "h_frac=[0.15,0.25,0.35,0.5]" --grid "use_cracks=[False,True]"

Na kraju ispise najbolju kombinaciju; nju upisi u DEFAULTS u hybrid.py.
Parametri su zajednicki za sve slike (ne podesavaj ih po slici).
"""

from __future__ import annotations

import argparse
import ast
import itertools
import time
from pathlib import Path

import cv2
import numpy as np

import grade
import hybrid

DEFAULT_GRID = {
    "use_cracks": [False, True],
    "h_frac": [0.15, 0.25, 0.35, 0.5],
}


def rows_to_table(rows: list[dict]) -> dict[str, np.ndarray]:
    return {c: np.array([r[c] for r in rows], dtype=float)
            for c in grade.REQUIRED_COLUMNS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("images", type=Path)
    ap.add_argument("gt", type=Path)
    ap.add_argument("--grid", action="append", default=[], metavar="KEY=[...]",
                    help="Vrijednosti za jedan parametar; mijenja podrazumijevanu mrezu.")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Fiksni parametar za sve kombinacije.")
    ap.add_argument("--labels-dir", type=Path, default=None, metavar="DIR",
                    help="Koristi snimljenu segmentaciju (hybrid.py --save-labels) "
                         "i mijenjaj samo naknadnu obradu: shrink_px, min_area, "
                         "box_pad, box_method, box_center.")
    args = ap.parse_args()

    grid = dict(DEFAULT_GRID)
    if args.grid:
        grid = {}
        for item in args.grid:
            key, _, values = item.partition("=")
            grid[key] = list(ast.literal_eval(values))
    base = hybrid.with_overrides(args.set)
    for key in grid:
        if key not in base:
            raise SystemExit(f"Nepoznat parametar: {key}")

    post_keys = {"shrink_px", "min_area", "box_pad", "box_method", "box_center"}
    if args.labels_dir:
        other = [k for k in grid if k not in post_keys]
        if other:
            raise SystemExit(f"Sa --labels-dir mogu se mijenjati samo {sorted(post_keys)}; "
                             f"{other} trazi ponovnu segmentaciju.")

    images = {}
    for gt_path in sorted(args.gt.glob("*.csv")):
        if args.labels_dir:
            npz = args.labels_dir / f"{gt_path.stem}.npz"
            if not npz.exists():
                print(f"Nema {npz}, preskacem")
                continue
            source = np.load(npz)["labels"]
        else:
            img_path = next((q for q in args.images.iterdir()
                             if q.stem == gt_path.stem
                             and q.suffix.lower() in hybrid.IMAGE_EXTS), None)
            if img_path is None:
                print(f"Nema slike za {gt_path.stem}, preskacem")
                continue
            source = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        images[gt_path.stem] = (source, grade.read_particles(gt_path))
    names = list(images)

    keys = list(grid)
    header = "".join(f"{k:>12}" for k in keys) + "".join(f"{n:>8}" for n in names)
    print(header + f"{'MEAN':>8}{'s':>6}")
    best = (-1.0, None)
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = dict(base, **dict(zip(keys, combo)))
        t0 = time.time()
        scores, counts = [], []
        for name in names:
            source, gt_table = images[name]
            if args.labels_dir:
                rows = hybrid.finalize(source, p)
            else:
                rows, _ = hybrid.predict_rows(source, p)
            pred = rows_to_table(rows)
            scores.append(grade.score_image(pred, gt_table)["mean_f1"])
            counts.append(len(rows))
        mean = float(np.mean(scores))
        print("".join(f"{str(v):>12}" for v in combo)
              + "".join(f"{s:8.3f}" for s in scores)
              + f"{mean:8.4f}{time.time() - t0:6.0f}")
        print(" " * 12 * len(keys) + "".join(f"{c:8d}" for c in counts)
              + "   <- n_pred")
        if mean > best[0]:
            best = (mean, dict(zip(keys, combo)))

    n_gt = [int(images[n][1]["centroid_x"].size) for n in names]
    print(" " * 12 * len(keys) + "".join(f"{c:8d}" for c in n_gt) + "   <- n_gt")
    print(f"\nNajbolje: {best[1]}  mean_f1 = {best[0]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
