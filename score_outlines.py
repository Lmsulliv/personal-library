#!/usr/bin/env python3
"""Score book outlines against the hand-marked books in outlines/truth.json.

    .venv/bin/python score_outlines.py              # print the scores
    .venv/bin/python score_outlines.py -a DIR       # also draw hits, misses and false outlines

An outline counts as finding a book when their overlap (shared area over combined
area) is at least half, one outline per book. It is "tight" at three quarters. Outlines mostly inside an "unsure"
area, too cluttered to mark by hand, are not counted as false. Nothing is looked
up online.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
TRUTH = HERE / "outlines" / "truth.json"


def overlaps(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every pair: shared over combined area, and the share of `a` inside `b`."""
    a, b = np.asarray(a, float).reshape(-1, 1, 4), np.asarray(b, float).reshape(1, -1, 4)
    side = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    shared = np.clip(side, 0, None).prod(-1)
    area_a, area_b = (a[..., 2:] - a[..., :2]).prod(-1), (b[..., 2:] - b[..., :2]).prod(-1)
    return shared / np.maximum(1e-6, area_a + area_b - shared), shared / np.maximum(1e-6, area_a)


def score(boxes, books, unsure, least: float = 0.5) -> dict:
    """Match outlines to marked books, best overlap first."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    overlap, _ = overlaps(boxes, books)
    pairs, left = {}, overlap.copy()
    while left.size and left.max() >= least:
        i, j = np.unravel_index(left.argmax(), left.shape)
        pairs[int(i)] = int(j)
        left[i], left[:, j] = -1, -1
    excused = overlaps(boxes, unsure)[1].max(1, initial=0) > 0.5
    return {"pairs": pairs, "fit": [float(overlap[i, j]) for i, j in pairs.items()],
            "missed": [j for j in range(len(books)) if j not in pairs.values()],
            "false": [i for i in range(len(boxes)) if i not in pairs and not excused[i]]}


def summary(name: str, books: int, results: list[dict]) -> str:
    found, false = sum(len(r["pairs"]) for r in results), sum(len(r["false"]) for r in results)
    fit = [f for r in results for f in r["fit"]]
    return (f"{name:<14}{books:>6}{found:>7}{found / max(1, books):>7.0%}{books - found:>8}{false:>7}"
            f"{found / max(1, found + false):>9.0%}{sum(f >= 0.75 for f in fit):>7}{np.mean(fit) if fit else 0:>7.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score book outlines against hand-marked photos.")
    parser.add_argument("-a", "--annotate", type=Path, metavar="DIR",
                        help="draw found books green, missed ones red and false outlines orange")
    parser.add_argument("-m", "--model", type=Path, help="detector to test instead of book_detector.onnx")
    parser.add_argument("photos", nargs="*", metavar="NAME", help="only photos whose names start with this")
    args = parser.parse_args()

    import bookspotter
    from bookspotter import Reader, load_image
    if args.model:
        if not args.model.exists():
            parser.error(f"{args.model} not found")
        bookspotter.TRAINED_MODEL = args.model
    reader, results, total = Reader(), [], 0
    print(f"{'photo':<14}{'books':>6}{'found':>7}{'':>7}{'missed':>8}{'false':>7}{'correct':>9}{'tight':>7}{'fit':>7}")
    for name, marks in json.loads(TRUTH.read_text()).items():
        if args.photos and not name.startswith(tuple(args.photos)):
            continue
        path = next((p for p in (HERE / "outlines" / name, HERE / "toScan" / name) if p.exists()), None)
        if path is None:
            print(f"{name}: photo not found, skipped")
            continue
        image = load_image(str(path))
        boxes = [r.box for r in reader(image, detail=True)]
        result = score(boxes, marks["books"], marks["unsure"])
        results.append(result)
        total += len(marks["books"])
        print(summary(name[:12], len(marks["books"]), [result]), flush=True)
        if args.annotate:
            args.annotate.mkdir(parents=True, exist_ok=True)
            thick = max(1, round(max(image.shape[:2]) / 900))
            drawn = ([(boxes[i], (60, 200, 60)) for i in result["pairs"]]
                     + [(boxes[i], (0, 140, 255)) for i in result["false"]]
                     + [(marks["books"][j], (0, 0, 255)) for j in result["missed"]])
            for box, colour in drawn:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick)
            cv2.imwrite(str(args.annotate / f"{Path(name).stem}_score.jpg"), image)
    if len(results) > 1:
        print(summary("all", total, results))


if __name__ == "__main__":
    main()
