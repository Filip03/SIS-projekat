"""Automatic grading of particle-detection submissions.

Compares a directory of predicted CSVs against a directory of ground-truth
CSVs and prints one number: the area-weighted mean F1 score, averaged over
the images.

    python grade.py GT_DIR PRED_DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

#: IoU thresholds the F1 score is averaged over (COCO convention).
IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * step, 2) for step in range(10))

#: Columns every CSV must provide.
REQUIRED_COLUMNS = ("centroid_x", "centroid_y", "area_px",
                    "major_axis_px", "minor_axis_px", "orientation_deg")

#: Predictions are compared in blocks of this many rows, so that a huge
#: submission cannot exhaust memory in the overlap prefilter.
BLOCK_SIZE = 4096


class SubmissionError(Exception):
    """A CSV could not be used; the image scores 0 and the reason is shown."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def read_particles(path: Path) -> dict[str, np.ndarray]:
    """Read one CSV into arrays of centres, side lengths, angles and areas.

    Raises:
        SubmissionError: the file is missing a required column or contains a
            value that is not a finite number.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            names = reader.fieldnames or []
            missing = [c for c in REQUIRED_COLUMNS if c not in names]
            if missing:
                raise SubmissionError(
                    f"missing column(s): {', '.join(missing)}")
            rows = [[row[column] for column in REQUIRED_COLUMNS]
                    for row in reader]
    except OSError as error:
        raise SubmissionError(f"cannot read file ({error})") from error

    if not rows:
        return {name: np.zeros(0, dtype=float) for name in REQUIRED_COLUMNS}
    try:
        values = np.array(rows, dtype=float)
    except (TypeError, ValueError) as error:
        raise SubmissionError(f"non-numeric value in the table ({error})") from error
    if not np.isfinite(values).all():
        raise SubmissionError("table contains NaN or infinite values")

    return {name: values[:, index]
            for index, name in enumerate(REQUIRED_COLUMNS)}


# ---------------------------------------------------------------------------
# Geometry: rotated rectangles, without any image library
# ---------------------------------------------------------------------------

def rect_corners(
    centre_x: np.ndarray, centre_y: np.ndarray,
    width: np.ndarray, height: np.ndarray, angle_deg: np.ndarray,
) -> np.ndarray:
    """Corners of each oriented box as an (N, 4, 2) array.

    The angle is measured from the positive x-axis toward the positive
    y-axis, matching the orientation_deg column and cv2's RotatedRect.
    """
    angle = np.radians(np.asarray(angle_deg, dtype=float))
    along = np.stack([np.cos(angle), np.sin(angle)], axis=1)       # major axis
    across = np.stack([-np.sin(angle), np.cos(angle)], axis=1)     # minor axis
    centre = np.stack([centre_x, centre_y], axis=1)
    half_w = np.asarray(width, dtype=float)[:, None] / 2.0
    half_h = np.asarray(height, dtype=float)[:, None] / 2.0
    return np.stack([
        centre - half_w * along - half_h * across,
        centre + half_w * along - half_h * across,
        centre + half_w * along + half_h * across,
        centre - half_w * along + half_h * across,
    ], axis=1)


def box_areas(table: dict[str, np.ndarray]) -> np.ndarray:
    """Area of each particle's oriented box, needed for the IoU denominator."""
    return (np.maximum(table["major_axis_px"], 1e-6)
            * np.maximum(table["minor_axis_px"], 1e-6))


def _signed_area(polygon: np.ndarray) -> float:
    """Signed area of a polygon given as an (N, 2) array (shoelace formula)."""
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _line_intersection(start, end, edge_a, edge_b):
    """Intersection of segment start-end with the line through edge_a/edge_b."""
    direction = end - start
    edge = edge_b - edge_a
    denominator = edge[0] * direction[1] - edge[1] * direction[0]
    if abs(denominator) < 1e-12:
        return end
    offset = edge_a - start
    t = (edge[0] * offset[1] - edge[1] * offset[0]) / denominator
    return start + t * direction


def convex_intersection_area(subject: np.ndarray, clip: np.ndarray) -> float:
    """Area shared by two convex polygons (Sutherland-Hodgman clipping)."""
    if _signed_area(clip) < 0:
        clip = clip[::-1]
    output = [row for row in subject]
    for index in range(len(clip)):
        if not output:
            return 0.0
        edge_a, edge_b = clip[index], clip[(index + 1) % len(clip)]
        edge = edge_b - edge_a
        current_input, output = output, []
        previous = current_input[-1]
        previous_side = (edge[0] * (previous[1] - edge_a[1])
                         - edge[1] * (previous[0] - edge_a[0]))
        for point in current_input:
            side = (edge[0] * (point[1] - edge_a[1])
                    - edge[1] * (point[0] - edge_a[0]))
            if side >= 0.0:
                if previous_side < 0.0:
                    output.append(_line_intersection(previous, point, edge_a, edge_b))
                output.append(point)
            elif previous_side >= 0.0:
                output.append(_line_intersection(previous, point, edge_a, edge_b))
            previous, previous_side = point, side
    if len(output) < 3:
        return 0.0
    return abs(_signed_area(np.asarray(output)))


def iou_matrix(prediction: dict, ground_truth: dict) -> np.ndarray:
    """Rotated-IoU matrix (n_pred x n_gt), with an axis-aligned prefilter.

    Only pairs whose axis-aligned bounding boxes overlap are clipped against
    each other; everything else is left at zero, which keeps a dense image
    with a thousand particles well inside a second.
    """
    n_pred = prediction["centroid_x"].size
    n_gt = ground_truth["centroid_x"].size
    ious = np.zeros((n_pred, n_gt), dtype=float)
    if n_pred == 0 or n_gt == 0:
        return ious

    def corners_and_areas(table):
        corners = rect_corners(
            table["centroid_x"], table["centroid_y"],
            np.maximum(table["major_axis_px"], 1e-6),
            np.maximum(table["minor_axis_px"], 1e-6),
            table["orientation_deg"],
        )
        return corners, box_areas(table)

    pred_corners, pred_areas = corners_and_areas(prediction)
    gt_corners, gt_areas = corners_and_areas(ground_truth)
    pred_low, pred_high = pred_corners.min(axis=1), pred_corners.max(axis=1)
    gt_low, gt_high = gt_corners.min(axis=1), gt_corners.max(axis=1)

    for start in range(0, n_pred, BLOCK_SIZE):
        stop = min(start + BLOCK_SIZE, n_pred)
        overlap = (
            (pred_low[start:stop, None, 0] < gt_high[None, :, 0])
            & (pred_high[start:stop, None, 0] > gt_low[None, :, 0])
            & (pred_low[start:stop, None, 1] < gt_high[None, :, 1])
            & (pred_high[start:stop, None, 1] > gt_low[None, :, 1])
        )
        for local_i, j in zip(*np.nonzero(overlap)):
            i = start + local_i
            intersection = convex_intersection_area(pred_corners[i], gt_corners[j])
            if intersection <= 0.0:
                continue
            union = pred_areas[i] + gt_areas[j] - intersection
            if union > 0.0:
                ious[i, j] = intersection / union
    return ious


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------

def match_greedy(ious: np.ndarray, threshold: float) -> np.ndarray:
    """One-to-one matching, greedily by decreasing IoU above the threshold.

    Visiting candidate pairs in IoU order (rather than in file order) makes
    the result independent of how the submitted rows happen to be sorted.

    Returns:
        Array of length n_pred holding the matched ground-truth index, or -1.
    """
    n_pred, n_gt = ious.shape
    assignment = np.full(n_pred, -1, dtype=int)
    candidates = np.argwhere(ious >= threshold)
    if candidates.size == 0:
        return assignment
    order = np.lexsort((candidates[:, 1], candidates[:, 0],
                        -ious[candidates[:, 0], candidates[:, 1]]))
    taken_pred = np.zeros(n_pred, dtype=bool)
    taken_gt = np.zeros(n_gt, dtype=bool)
    for index in order:
        i, j = candidates[index]
        if taken_pred[i] or taken_gt[j]:
            continue
        taken_pred[i] = taken_gt[j] = True
        assignment[i] = j
    return assignment


def score_image(prediction: dict, ground_truth: dict) -> dict:
    """Area-weighted mean F1 of one image, plus the per-threshold details."""
    pred_weights = np.maximum(prediction["area_px"], 0.0)
    gt_weights = np.maximum(ground_truth["area_px"], 0.0)
    n_pred, n_gt = pred_weights.size, gt_weights.size

    if n_gt == 0:
        # degenerate, but define it rather than divide by zero
        value = 1.0 if n_pred == 0 else 0.0
        return {"mean_f1": value, "per_threshold": {t: value for t in IOU_THRESHOLDS},
                "n_pred": n_pred, "n_gt": n_gt}
    if n_pred == 0:
        return {"mean_f1": 0.0, "per_threshold": {t: 0.0 for t in IOU_THRESHOLDS},
                "n_pred": 0, "n_gt": n_gt}

    ious = iou_matrix(prediction, ground_truth)
    total_pred_weight = float(pred_weights.sum())
    total_gt_weight = float(gt_weights.sum())

    per_threshold = {}
    for threshold in IOU_THRESHOLDS:
        assignment = match_greedy(ious, threshold)
        matched = assignment >= 0
        precision = (float(pred_weights[matched].sum()) / total_pred_weight
                     if total_pred_weight > 0 else 0.0)
        recall = (float(gt_weights[assignment[matched]].sum()) / total_gt_weight
                  if total_gt_weight > 0 else 0.0)
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall > 0 else 0.0)
        per_threshold[threshold] = f1
    return {
        "mean_f1": float(np.mean(list(per_threshold.values()))),
        "per_threshold": per_threshold,
        "n_pred": n_pred,
        "n_gt": n_gt,
    }


def grade(gt_dir: Path, pred_dir: Path) -> tuple[float, list[dict]]:
    """Score every ground-truth image and return (final score, per-image rows)."""
    gt_files = sorted(gt_dir.glob("*.csv"))
    if not gt_files:
        raise SubmissionError(f"no ground-truth CSVs in {gt_dir}")

    rows = []
    for gt_path in gt_files:
        row = {"image": gt_path.stem, "mean_f1": 0.0,
               "n_pred": 0, "n_gt": 0, "note": ""}
        try:
            ground_truth = read_particles(gt_path)
        except SubmissionError as error:
            row["note"] = f"ground truth unreadable: {error}"
            rows.append(row)
            continue
        row["n_gt"] = int(ground_truth["centroid_x"].size)

        pred_path = pred_dir / f"{gt_path.stem}.csv"
        if not pred_path.exists():
            row["note"] = "no prediction file"
            rows.append(row)
            continue
        try:
            prediction = read_particles(pred_path)
        except SubmissionError as error:
            row["note"] = str(error)
            rows.append(row)
            continue

        result = score_image(prediction, ground_truth)
        row.update(mean_f1=result["mean_f1"], n_pred=result["n_pred"],
                   n_gt=result["n_gt"])
        row["per_threshold"] = result["per_threshold"]
        rows.append(row)

    final = float(np.mean([row["mean_f1"] for row in rows])) if rows else 0.0
    return final, rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python grade.py ground_truth/ submission/",
    )
    parser.add_argument("gt_dir", type=Path,
                        help="Directory with the ground-truth CSVs.")
    parser.add_argument("pred_dir", type=Path,
                        help="Directory with the submitted prediction CSVs.")
    parser.add_argument("--quiet", action="store_true",
                        help="Print only the final score, for batch grading.")
    parser.add_argument("--json", type=Path, default=None, metavar="PATH",
                        help="Also write the per-image breakdown as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    for directory in (args.gt_dir, args.pred_dir):
        if not directory.is_dir():
            print(f"Not a directory: {directory}", file=sys.stderr)
            return 2
    try:
        final, rows = grade(args.gt_dir, args.pred_dir)
    except SubmissionError as error:
        print(f"Cannot grade: {error}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"{'image':<16}{'n_pred':>8}{'n_gt':>8}{'mean_f1':>10}  note")
        for row in rows:
            print(f"{row['image']:<16}{row['n_pred']:>8}{row['n_gt']:>8}"
                  f"{row['mean_f1']:>10.4f}  {row['note']}")
        print(f"{'-' * 44}")
        print(f"{'images':<16}{len(rows):>8}")
    print(f"mean_f1 = {final:.4f}")

    if args.json:
        payload = {
            "mean_f1": final,
            "images": [
                {key: value for key, value in row.items() if key != "per_threshold"}
                | {"per_threshold": {str(t): v
                                     for t, v in row.get("per_threshold", {}).items()}}
                for row in rows
            ],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        if not args.quiet:
            print(f"Breakdown written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
