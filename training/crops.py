#!/usr/bin/env python3
"""Step 1: make training pictures from the photos marked in outlines/truth.json.

    .venv/bin/python training/crops.py CROPS_DIR              # use every marked photo
    .venv/bin/python training/crops.py CROPS_DIR -w timewheel # leave photos out, to test on them

Two thirds are pieces of the photos at the sizes bookspotter looks at, turned,
tilted, mirrored and recoloured. The rest are invented: shelves and piles built
from cut-out spines, and front covers. preview.png shows the first few.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE))
from bookspotter import load_image  # noqa: E402

SIZE = 448  # pixels, must match train.py
SCENE = 640  # invented scenes are drawn this big, then cropped
MOST_BOOKS, MOST_IGNORED = 160, 24
rng = np.random.default_rng(7)
chance = lambda p: rng.random() < p
to_bytes = lambda image: np.clip(image, 0, 255).astype(np.uint8)


class Photo:
    def __init__(self, path: Path, marks: dict):
        self.image = load_image(str(path))
        self.longest = max(self.image.shape[:2])
        self.books = np.array(marks["books"], float).reshape(-1, 4)
        self.unsure = np.array(marks["unsure"], float).reshape(-1, 4)
        self.levels = []  # smaller copies, so that shrinking stays smooth
        for times in (1, 1.4, 2, 2.8, 4, 5.6, 8):
            zoom = min(1.0, 640 * times / self.longest)
            self.levels.append((zoom, self.image if zoom == 1 else cv2.resize(
                self.image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)))
            if zoom == 1:
                break


def recolour(image: np.ndarray) -> np.ndarray:
    """Other lighting, tints, blur, noise and compression."""
    if chance(0.8):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + (rng.uniform(-90, 90) if chance(0.3) else 0) + rng.uniform(-8, 8)) % 180
        hsv[..., 1] *= rng.uniform(0.5, 1.4)
        image = cv2.cvtColor(to_bytes(hsv), cv2.COLOR_HSV2BGR)
    out = 255 * (image.astype(np.float32) / 255) ** math.exp(rng.uniform(-0.45, 0.45))
    out = (out - 128) * rng.uniform(0.7, 1.25) + 128 + rng.uniform(-25, 25)
    out = (out * (1 + rng.uniform(-0.07, 0.07, 3))).astype(np.float32)
    if chance(0.3):
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.4, 1.2))
    if chance(0.4):
        out = out + rng.normal(0, rng.uniform(2, 9), out.shape)
    out = to_bytes(out)
    if chance(0.3):
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 80))])[1], 1)
    return out


def crop(image: np.ndarray, boxes: list[np.ndarray], centre, zoom: float, turn: float, tilt: float,
         mirror: bool = False, stretch: float = 1.0) -> tuple[np.ndarray, list[np.ndarray]]:
    """A square piece round `centre`, and the boxes as they lie in it."""
    a = math.radians(turn + tilt)
    rotate = lambda t: np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    change = rotate(a) @ np.diag([zoom * stretch * (-1 if mirror else 1), zoom / stretch])
    shift = SIZE / 2 - change @ np.asarray(centre, float)
    out = cv2.warpAffine(image, np.column_stack([change, shift]), (SIZE, SIZE), flags=cv2.INTER_LINEAR,
                         borderValue=(114, 114, 114))
    level = rotate(-math.radians(tilt))
    moved = []
    for box in boxes:
        corners = np.stack([box[:, [0, 1]], box[:, [2, 1]], box[:, [2, 3]], box[:, [0, 3]]], 1) @ change.T + shift
        middle = corners.mean(1, keepdims=True)
        straight = (corners - middle) @ level.T + middle
        # A tilt makes the upright box of a thin book much too wide: go halfway.
        around = [np.concatenate([c.min(1), c.max(1)], 1) for c in (corners, straight)]
        moved.append((around[0] + around[1]) / 2)
    return out, moved


def visible(books: np.ndarray, unsure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Books mostly in the picture, and areas that count neither way."""
    keep, ignore = [], list(unsure.clip(0, SIZE))
    for book in books:
        seen = book.clip(0, SIZE)
        w, h = seen[2:] - seen[:2]
        if w > 1 and h > 1:
            enough = w * h >= 0.45 * (book[2] - book[0]) * (book[3] - book[1]) and min(w, h) >= 3.5
            (keep if enough else ignore).append(seen)
    return np.array(keep).reshape(-1, 4), np.array(ignore).reshape(-1, 4)


def from_photo(photos: list[Photo]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    photo = photos[rng.integers(len(photos))]
    largest = 6 if photo.longest >= 4000 else max(1, photo.longest / 640 * 1.3)
    zoom = 640 / photo.longest * math.exp(rng.uniform(math.log(0.8), math.log(min(7.5, largest * 1.25))))
    level, image = next((l for l in photo.levels if l[0] >= zoom * 0.99), photo.levels[-1])
    if chance(0.12):
        centre = rng.uniform(0, photo.image.shape[1]), rng.uniform(0, photo.image.shape[0])
    else:
        x1, y1, x2, y2 = photo.books[rng.integers(len(photo.books))]
        centre = np.array([rng.uniform(x1, x2), rng.uniform(y1, y2)]) + rng.normal(0, 90, 2) / zoom
    out, (books, unsure) = crop(image, [photo.books * level, photo.unsure * level], np.array(centre) * level,
                                zoom / level, turn=rng.choice([90, -90]) if chance(0.24) else 0,
                                tilt=rng.normal(0, 1.2), mirror=chance(0.35), stretch=math.exp(rng.uniform(-0.2, 0.2)))
    return out, *visible(books, unsure)


def surface(photos: list[Photo], h: int, w: int) -> np.ndarray:
    """A wall, plank or dark gap: a plain colour, or a stretched sliver of a photo."""
    if chance(0.35):
        base = np.full((h, w, 3), rng.uniform(10, 200, 3), np.float32)
    else:
        image = photos[rng.integers(len(photos))].image
        y, x = rng.integers(0, image.shape[0] - 12), rng.integers(0, image.shape[1] - 12)
        sliver = image[y:y + rng.integers(3, 12), x:x + rng.integers(3, 12)]
        base = cv2.resize(sliver, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    shade = np.linspace(rng.uniform(0.5, 1.2), rng.uniform(0.5, 1.2), h)[:, None, None]
    return to_bytes(base * shade + rng.normal(0, 3, (h, w, 3)))


def invented_cover(photos: list[Photo], h: int, w: int) -> np.ndarray:
    """Some picture or pattern with large lettering."""
    kind = rng.random()
    if kind < 0.5:
        image = photos[rng.integers(len(photos))].image
        side = int(max(8, min(image.shape[:2]) * rng.uniform(0.03, 0.25)))
        y, x = rng.integers(0, image.shape[0] - side), rng.integers(0, image.shape[1] - side)
        cover = cv2.resize(image[y:y + side, x:x + side], (w, h), interpolation=cv2.INTER_CUBIC)
        cover = cv2.GaussianBlur(cover, (0, 0), rng.uniform(0.5, 6))
    elif kind < 0.8:
        blobs = rng.integers(0, 255, (rng.integers(2, 7), rng.integers(2, 6), 3), np.uint8)
        cover = cv2.resize(blobs, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        cover = np.full((h, w, 3), rng.integers(0, 255, 3), np.uint8)
    colour = lambda: tuple(int(v) for v in rng.integers(0, 255, 3))
    point = lambda: (int(rng.integers(0, w)), int(rng.integers(0, h)))
    for _ in range(rng.integers(0, 7)):
        shape = rng.random()
        if shape < 0.4:
            cv2.circle(cover, point(), int(rng.uniform(0.03, 0.4) * w), colour(), -1 if chance(0.6) else 3, cv2.LINE_AA)
        elif shape < 0.7:
            points = np.int32(np.array(point()) + rng.normal(0, 0.25 * w, (rng.integers(3, 7), 2)))
            cv2.fillPoly(cover, [points], colour(), cv2.LINE_AA)
        else:
            cv2.line(cover, point(), point(), colour(), int(rng.integers(1, 8)), cv2.LINE_AA)
    ink = colour() if chance(0.3) else (255, 255, 255) if cover.mean() < 120 else (15, 15, 15)
    for start in (0.06, 0.75) if chance(0.7) else (0.4,):
        y = h * start
        for _ in range(rng.integers(1, 4)):
            text = "".join(rng.choice(list("ABCDEFGHIJKLMNOPRSTUVWY"), rng.integers(3, 10)))
            font = int(rng.choice([0, 2, 3, 4, 6]))
            (tw, th), _ = cv2.getTextSize(text, font, 1, 2)
            scale = min(w * rng.uniform(0.45, 0.92) / tw, h * 0.13 / th)
            y += th * scale * 1.35
            if y < h * 0.97:
                cv2.putText(cover, text, (int((w - tw * scale) / 2), int(y)), font, scale, ink,
                            max(1, int(scale * rng.uniform(1, 4))), cv2.LINE_AA)
    if chance(0.25):
        cv2.rectangle(cover, (int(w * 0.04),) * 2, (w - int(w * 0.04), h - int(w * 0.04)), ink, 2)
    if chance(0.5):
        cover[:, :max(2, w // 40)] //= 2  # the crease by the spine
    return cover


def cut_out(photo: Photo, book: np.ndarray, height: float) -> np.ndarray:
    x1, y1, x2, y2 = book.round().astype(int)
    piece = photo.image[max(0, y1):y2, max(0, x1):x2]
    zoom = height / len(piece)
    return cv2.resize(piece, (max(4, round(piece.shape[1] * zoom)), round(height)),
                      interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR)


def cover_scene(photos: list[Photo], covers: list, scene: np.ndarray) -> list[tuple]:
    books: list[tuple] = []
    for _ in range(rng.integers(1, 7)):
        h = int(rng.uniform(170, 470))
        cover = (cut_out(*covers[rng.integers(len(covers))], h) if covers and chance(0.25)
                 else invented_cover(photos, h, int(h * rng.uniform(0.6, 0.85))))
        x, y = rng.integers(0, SCENE - 60), rng.integers(0, SCENE - 120)
        cover = cover[:SCENE - y, :SCENE - x]
        box = (x, y, x + cover.shape[1], y + cover.shape[0])
        if all(min(box[2], b[2]) <= max(box[0], b[0]) + 4 or min(box[3], b[3]) <= max(box[1], b[1]) + 4 for b in books):
            scene[y:box[3], x:box[2]] = cover
            books.append(box)
    return books


def shelf_scene(photos: list[Photo], spines: list, scene: np.ndarray) -> list[tuple]:
    books, y = [], int(rng.integers(20, 120))
    while y < SCENE - 60:
        height = rng.uniform(90, 300)
        foot = int(y + height * 1.12)
        photo = spines[rng.integers(len(spines))][0]  # shelves often hold books that look alike
        pool = [s for s in spines if s[0] is photo] if chance(0.6) else spines
        x, last = int(rng.integers(-40, 60)), None
        while x < SCENE:
            if chance(0.07):
                gap = int(rng.uniform(5, 120))
                a, b, top, bottom = max(0, x), min(SCENE, x + gap), max(0, y - 25), min(foot, SCENE)
                if gap < 38 and chance(0.8) and b > a + 3 and bottom > top + 5:  # a post, not a book
                    scene[top:bottom, a:b] = cv2.resize(surface(photos, b - a, 40).transpose(1, 0, 2), (b - a, bottom - top))
                x += gap
            last = last if last is not None and chance(0.12) else pool[rng.integers(len(pool))]
            spine = cut_out(*last, height * rng.uniform(0.75, 1.05))
            spine = cv2.resize(spine, (max(5, int(spine.shape[1] * rng.uniform(0.75, 1.3))), len(spine)))
            wide, top, bottom = spine.shape[1], foot - len(spine), min(foot, SCENE)
            a, b = max(0, x), min(SCENE, x + wide)
            if bottom > top + 5 and b > a and top >= 0:
                scene[top:bottom, a:b] = to_bytes(spine[:bottom - top, a - x:b - x] * rng.uniform(0.75, 1.15))
                if b - a > 0.5 * wide and bottom - top > 0.6 * len(spine):
                    books.append((a, top, b, bottom))
                if chance(0.5) and b < SCENE:
                    scene[top:bottom, b - 1] //= 3
            x += wide + (int(rng.integers(0, 4)) if chance(0.2) else 0)
        plank = int(rng.integers(4, 22))
        if foot < SCENE:
            scene[foot:foot + plank] = surface(photos, min(plank, SCENE - foot), SCENE)
        y = foot + plank + int(rng.integers(5, 50))
    return books


def invented(photos: list[Photo], spines: list, covers: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    books: list[tuple] = []
    while not books:
        scene = surface(photos, SCENE, SCENE)
        books = cover_scene(photos, covers, scene) if chance(0.4) or not spines else shelf_scene(photos, spines, scene)
    x1, y1, x2, y2 = books[rng.integers(len(books))]
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) + rng.normal(0, 70, 2)
    out, (boxes,) = crop(scene, [np.array(books, float)], centre, rng.uniform(0.6, 1.25),
                         turn=rng.choice([0, 90, -90], p=[0.5, 0.25, 0.25]), tilt=rng.normal(0, 1))
    return out, *visible(boxes, np.zeros((0, 4)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Make training pictures from the marked photos.")
    parser.add_argument("output", type=Path, help="folder for the pictures; about 2 GB")
    parser.add_argument("-n", "--number", type=int, default=3000)
    parser.add_argument("-w", "--without", nargs="+", default=[], metavar="NAME",
                        help="leave out photos whose names start with this")
    args = parser.parse_args()
    photos = []
    for name, marks in json.loads((HERE / "outlines" / "truth.json").read_text()).items():
        path = next((p for p in (HERE / "outlines" / name, HERE / "toScan" / name) if p.exists()), None)
        if path is None:
            print(f"{name}: photo not found, skipped")
        elif not name.startswith(tuple(args.without)) and marks["books"]:
            photos.append(Photo(path, marks))
    if not photos:
        raise SystemExit("No marked photos to use.")
    sides = [(p, b, b[2] - b[0], b[3] - b[1]) for p in photos for b in p.books]
    spines = [(p, b) for p, b, w, h in sides if h > 1.8 * w and w > 10]
    covers = [(p, b) for p, b, w, h in sides if max(w, h) < 1.8 * min(w, h) and w > 100]

    args.output.mkdir(parents=True, exist_ok=True)
    images = np.lib.format.open_memmap(args.output / "images.npy", "w+", np.uint8, (args.number, SIZE, SIZE, 3))
    marks = {"books": np.zeros((args.number, MOST_BOOKS, 4), np.float32),
             "ignore": np.zeros((args.number, MOST_IGNORED, 4), np.float32)}
    preview = []
    for i in range(args.number):
        image, books, ignore = invented(photos, spines, covers) if chance(0.35) else from_photo(photos)
        images[i] = image = recolour(image)
        ignore = ignore[np.argsort(-(ignore[:, 2:] - ignore[:, :2]).prod(1))]  # the largest, if there are too many
        for name, boxes in (("books", books), ("ignore", ignore)):
            boxes = boxes[:marks[name].shape[1]]
            marks[name][i, :len(boxes)] = boxes
        if i < 12:
            image = image.copy()
            for boxes, colour in ((books, (60, 230, 60)), (ignore, (0, 140, 255))):
                for x1, y1, x2, y2 in boxes.astype(int):
                    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1)
            preview.append(image)
    images.flush()
    np.savez(args.output / "marks.npz", **marks)
    if len(preview) == 12:
        cv2.imwrite(str(args.output / "preview.png"), np.vstack([np.hstack(preview[i:i + 4]) for i in (0, 4, 8)]))
    print(f"{args.number} pictures from {len(photos)} photos in {args.output}")


if __name__ == "__main__":
    main()
