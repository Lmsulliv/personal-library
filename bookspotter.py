#!/usr/bin/env python3
"""Identify books in images, video files, webcams and network video streams.

Pipeline: YOLOX finds books -> RapidOCR reads covers and spines (any rotation)
-> text is grouped per book -> Open Library confirms title and author.
ISBN barcodes, when visible, are decoded and looked up directly.
Books that Open Library can't match are tried on Hardcover, given an API token.
Books that stay unrecognised get a guess based on partial text and neighbours.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import math
import os
import queue
import re
import sqlite3
import sys
import threading
import time
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from rapidfuzz import fuzz

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
MODEL_SHA256 = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
CACHE_DIR = Path(os.environ.get("BOOKSPOTTER_CACHE", Path.home() / ".cache" / "bookspotter"))
BOOK_CLASS = 73  # "book" in COCO
TRAINED_MODEL = Path(__file__).parent / "book_detector.onnx"  # made by training/, see the README
# Least scores for a book: one kept without support, one several views found, a
# faint one in line with others, and one from a single look (see combine_boxes).
TRAINED_CUTS, GENERAL_CUTS = (0.45, 0.35, 0.2, 0.4), (0.25, 0.12, 0.05, 0.25)
SMALL_PHOTO = 1600  # pixels on the long side; below this, a full shelf's spines are hard to read
VAGUE_SUBJECTS = {"fiction", "general", "nonfiction", "non-fiction", "large type books", "accessible book",
                  "protected daisy", "in library", "fiction, general", "new york times bestseller", "open library staff picks"}
# Cover blurbs, which can equal the title of some unrelated book.
BLURB = re.compile(r"motion picture|best.?sell|new york times|anniversary|now a major|award|winner|"
                   r"soon to be|netflix|million copies|introduction by|foreword by|special edition", re.I)
STOPWORDS = {"a", "an", "the", "of", "and", "in", "to", "on", "for", "by", "with", "at", "from"}


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- data types

@dataclass
class Line:
    """One line of recognised text."""
    text: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, axis-aligned
    size: float = 0.0  # letter height
    direction: tuple[float, float] = (1.0, 0.0)  # unit vector along the text

    @classmethod
    def from_quad(cls, text: str, quad) -> Line:
        """Build from the four corners (in order) of a possibly tilted box."""
        q = np.asarray(quad, float)
        across, down = (q[1] - q[0] + q[2] - q[3]) / 2, (q[3] - q[0] + q[2] - q[1]) / 2
        w, h = np.hypot(*across), np.hypot(*down)
        # Taller than wide means sideways text, unless it is just a letter or two.
        sideways = h > 1.5 * w and len(text) > 2
        axis = (down if sideways else across) / max(1e-6, h if sideways else w)
        return cls(text, (*q.min(0).tolist(), *q.max(0).tolist()),
                   float(w if sideways else h), tuple(axis.tolist()))

    @property
    def vertical(self) -> bool:
        return abs(self.direction[1]) > abs(self.direction[0])

    @property
    def centre(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class Region:
    """One physical book, as far as we can tell: a box plus the text on it."""
    box: tuple[float, float, float, float]
    lines: list[Line] = field(default_factory=list)
    isbn: str | None = None
    parent: Region | None = None  # set when split out of a larger region
    look: np.ndarray | None = None  # colour signature, see colours()
    corners: np.ndarray | None = None  # outline as four points, when more exact than the box

    @property
    def text(self) -> str:
        return " / ".join(l.text for l in self.lines)


@dataclass(frozen=True)
class Book:
    key: str
    title: str
    authors: tuple[str, ...]
    year: int | None
    isbn: str | None
    confidence: float
    series: tuple[tuple[str, str, str], ...] = ()  # (key, name, position)
    subjects: frozenset[str] = frozenset()
    reason: str = ""  # why this was guessed; empty for a confirmed match
    cover: int | None = None  # Open Library cover image id
    basis: str = ""  # for a confirmed match that needs explaining

    def __str__(self) -> str:
        by = f" by {', '.join(self.authors[:2])}" if self.authors else ""
        return f"{self.title}{by}" + (f" ({self.year})" if self.year else "")


# ----------------------------------------------------------------- detection

class BookDetector:
    """YOLOX-s tuned on marked shelves or, without that file, its general COCO
    weights. Only the 'book' class is used."""
    SIZE = 640

    def __init__(self, min_score: float = 0.05):
        """Weak finds are kept: combine_boxes() decides, once every view is in."""
        import onnxruntime as ort
        self.min_score = min_score
        trained = TRAINED_MODEL.exists()
        self.cuts = TRAINED_CUTS if trained else GENERAL_CUTS
        path = TRAINED_MODEL if trained else self._general_model()
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.SIZE // s
            ys, xs = np.mgrid[:n, :n]
            grids.append(np.stack([xs, ys], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    @staticmethod
    def _general_model() -> Path:
        path = CACHE_DIR / "yolox_s.onnx"
        if path.exists():
            return path
        log("Downloading book detector (36 MB, first run only)...")
        resp = requests.get(MODEL_URL, timeout=120)
        resp.raise_for_status()
        if hashlib.sha256(resp.content).hexdigest() != MODEL_SHA256:
            raise RuntimeError("Downloaded detector failed its checksum; not using it.")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        tmp.write_bytes(resp.content)
        tmp.replace(path)
        return path

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """One row per find: x1, y1, x2, y2, score."""
        h, w = image.shape[:2]
        r = self.SIZE / max(h, w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        canvas = np.full((self.SIZE, self.SIZE, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        out = self.session.run(None, {self.input: canvas.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        scores = out[:, 4] * out[:, 5 + BOOK_CLASS]
        keep = scores >= self.min_score
        if not keep.any():
            return np.zeros((0, 5))
        centre = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / r
        size = np.exp(out[keep, 2:4]) * self.stride[keep] / r
        xywh = np.concatenate([centre - size / 2, size], 1)
        idx = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), scores[keep].tolist(), self.min_score, 0.6), int).flatten()
        corners = np.concatenate([xywh[idx, :2], xywh[idx, :2] + xywh[idx, 2:]], 1).clip(0, (w, h, w, h))
        return np.column_stack([corners, scores[keep][idx]])


# ------------------------------------------------------------------ colour

LOOKALIKE = 0.92  # on test shelves: same-title spines ~0.93, others ~0.81


def colours(image: np.ndarray, box: tuple | None = None) -> np.ndarray | None:
    """Colour histogram that depends more on hue than on brightness."""
    if box is not None:
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        image = image[y1:y2, x1:x2]
    if image.size == 0:
        return None
    lab = cv2.cvtColor(cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
    hist = cv2.calcHist([lab], [0, 1, 2], None, [5, 18, 18], [0, 256, 32, 224, 32, 224])
    # Blur between neighbouring bins, so a slight shade difference still matches.
    hist = np.stack([cv2.GaussianBlur(h, (5, 5), 0) for h in hist])
    dark, light = np.pad(hist, ((1, 0), (0, 0), (0, 0)))[:-1], np.pad(hist, ((0, 1), (0, 0), (0, 0)))[1:]
    hist = hist + 0.5 * (dark + light)
    return hist / max(1e-6, float(hist.sum()))


def alike(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """0..1 similarity of two colour signatures."""
    return 0.0 if a is None or b is None else float(np.sqrt(a * b).sum())


def tint(image: np.ndarray, box: tuple | None = None) -> np.ndarray | None:
    """Typical lightness and hue, for ranking books against each other."""
    if box is not None:
        x1, y1, x2, y2 = (max(0, int(v)) for v in box)
        image = image[y1:y2, x1:x2]
    if image.size == 0:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    return np.r_[np.median(lab, 0), np.percentile(lab[:, 1:], [15, 85], axis=0).ravel()]


# ------------------------------------------------------- grouping text → books

def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    """Overlap of two intervals as a fraction of the shorter one."""
    return max(0.0, min(a2, b2) - max(a1, b1)) / max(1e-6, min(a2 - a1, b2 - b1))


def _same_spine(a: Line, b: Line) -> bool:
    """Whether b lies on the line of text a continues along (books may lean)."""
    ref, other = (a, b) if a.vertical else (b, a)
    dx, dy = other.centre[0] - ref.centre[0], other.centre[1] - ref.centre[1]
    offset = abs(dx * ref.direction[1] - dy * ref.direction[0])
    return offset < 0.3 * (a.size + b.size)


def _near(a: Line, b: Line) -> bool:
    """Whether two lines outside any detected book plausibly share one."""
    if a.vertical != b.vertical:
        return False
    if a.vertical:
        gap = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
        return _same_spine(a, b) and gap < 8 * max(a.size, b.size)
    gap = max(a.box[1], b.box[1]) - min(a.box[3], b.box[3])
    # Covers often have the title at the top and a centred author far below.
    widest = max(a.box[2] - a.box[0], b.box[2] - b.box[0])
    centred = abs(a.centre[0] - b.centre[0]) < 0.08 * widest
    return (gap < (5 if centred else 2.5) * max(a.size, b.size)
            and _overlap(a.box[0], a.box[2], b.box[0], b.box[2]) >= 0.3)


def _cluster(lines: list[Line], joined) -> list[list[Line]]:
    groups: list[list[Line]] = []
    for line in lines:
        hits = [g for g in groups if any(joined(line, other) for other in g)]
        groups = [g for g in groups if not any(g is h for h in hits)]
        groups.append([l for g in hits for l in g] + [line])
    return groups


def _bounds(lines: list[Line]) -> tuple[float, float, float, float]:
    b = np.array([l.box for l in lines])
    return (*b[:, :2].min(0).tolist(), *b[:, 2:].max(0).tolist())


def _shared(a: tuple, b: tuple) -> float:
    """Intersection of two boxes as a fraction of the smaller one."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def join_letters(pieces: list[tuple[str, np.ndarray]]) -> list[Line]:
    """Rebuild words whose upright letters are stacked down a spine.

    Close-set stacks are read whole; widely spaced ones arrive in pieces.
    """
    items = []
    for text, quad in pieces:
        text = text.replace("0", "O")
        (x1, y1), (x2, y2) = quad.min(0), quad.max(0)
        tall = (y2 - y1) / len(text)  # height per letter
        if text.isalpha() and tall > 0.6 * (x2 - x1):
            items.append((text, x1, y1, x2, y2, tall))
    stacks: list[list[tuple]] = []
    for item in sorted(items, key=lambda i: i[2]):
        _, x1, y1, x2, _, tall = item
        for stack in stacks:
            _, a1, _, a2, b2, above = stack[-1]
            if (abs((x1 + x2) - (a1 + a2)) / 2 < 0.35 * max(x2 - x1, a2 - a1)
                    and -0.5 * tall < y1 - b2 < 0.8 * tall and 0.6 < tall / above < 1.6):
                stack.append(item)
                break
        else:
            stacks.append([item])
    out = []
    for stack in stacks:
        text = "".join(i[0] for i in stack)
        if len(stack) >= 2 and len(text) >= 4:
            box = (min(i[1] for i in stack), stack[0][2], max(i[3] for i in stack), stack[-1][4])
            out.append(Line(text, tuple(map(float, box)), float(np.median([i[3] - i[1] for i in stack])), (0.0, 1.0)))
    return out


def merge_lines(scored: list[tuple[Line, float]]) -> list[Line]:
    """Drop repeat readings of the same text, keeping the fullest one."""
    kept: list[Line] = []
    for line, _ in sorted(scored, key=lambda ls: -len(ls[0].text) * ls[1] ** 3):
        if not any(line.vertical == k.vertical and _shared(line.box, k.box) > 0.5
                   and min(line.size, k.size) > 0.5 * max(line.size, k.size)
                   and (not line.vertical or _same_spine(line, k))
                   # a few letters of a longer word, cut off by a tile's edge
                   or len(line.text) <= 3 and line.text.isalpha() and line.text.lower() in k.text.lower()
                   and _shared(line.box, k.box) > 0.7 for k in kept):
            kept.append(line)
    return kept


def _tiles(shape: tuple, size: int) -> Iterator[tuple[int, int, int, int]]:
    """Overlapping squares of the given size that cover an image: x1, y1, x2, y2."""
    h, w = shape[:2]
    starts = lambda n: sorted({min(i, max(0, n - size)) for i in range(0, n, int(size * 0.7))})
    for y in starts(h):
        for x in starts(w):
            yield x, y, min(w, x + size), min(h, y + size)


def _whole(found: np.ndarray, tile: tuple, shape: tuple) -> np.ndarray:
    """Leave out books cut by a tile's edge; the next tile sees them whole."""
    x1, y1, x2, y2 = tile
    h, w = shape[:2]
    return found[((found[:, 0] > x1 + 3) | (x1 == 0)) & ((found[:, 1] > y1 + 3) | (y1 == 0))
                 & ((found[:, 2] < x2 - 3) | (x2 == w)) & ((found[:, 3] < y2 - 3) | (y2 == h))]


def _area(b: np.ndarray) -> np.ndarray:
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def _common(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Area that a box has in common with each of the others."""
    return np.clip(np.minimum(box[2:4], boxes[:, 2:4]) - np.maximum(box[:2], boxes[:, :2]), 0, None).prod(1)


def _merge_views(views: list[tuple[tuple, np.ndarray]]) -> np.ndarray:
    """Average the finds of each book over the views, and score it by how many
    of the views that had it whole found it, and how surely."""
    seen = np.array([v for v, _ in views], float)
    finds = np.concatenate([np.column_stack([f, np.full(len(f), i)]) for i, (_, f) in enumerate(views)])
    finds = finds[np.argsort(-finds[:, 4], kind="stable")]
    merged = []
    while len(finds):
        common = _common(finds[0], finds)
        same = common / np.maximum(1e-6, _area(finds[0]) + _area(finds) - common) > 0.5
        same[0] = True
        group, finds = finds[same], finds[~same]
        # A tile that held only part of the book would pull the average inwards.
        reach, view = np.r_[group[:, :2].min(0), group[:, 2:4].max(0)], seen[group[:, 5].astype(int)]
        whole = ((view[:, :2] <= reach[:2] + 2) & (view[:, 2:] >= reach[2:] - 2)).all(1)
        good = group[whole] if whole.any() else group
        box = np.average(good[:, :4], axis=0, weights=good[:, 4])
        best: dict[int, float] = {}
        for find in group:
            best.setdefault(int(find[5]), float(find[4]))  # strongest first
        able = int(((seen[:, :2] <= box[:2] + 2) & (seen[:, 2:] >= box[2:] - 2)).all(1).sum())
        merged.append((*box.tolist(), sum(best.values()) / max(able, len(best))))
    return np.array(merged).reshape(-1, 5)


def _lettered(boxes: np.ndarray, lines: list[Line]) -> np.ndarray:
    """Which boxes hold a line of text running the way it would on a book."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    cover = np.maximum(w, h) < 1.5 * np.minimum(w, h)
    found = np.zeros(len(boxes), bool)
    for line in lines:
        if sum(c.isalnum() for c in line.text) >= 3:
            quad = np.array(line.box)
            found |= ((_common(quad, boxes) > 0.75 * _area(quad)) & (cover | ((h > w) == line.vertical))
                      & (line.size > 0.15 * np.minimum(w, h)))
    return found


def _in_line(box: np.ndarray, others: np.ndarray) -> bool:
    """Whether a spine stands beside one of the others on the same shelf, or lies
    above or below one in the same pile: close by, similar in length, ends level."""
    w, h = box[2] - box[0], box[3] - box[1]
    if not len(others) or max(w, h) < 1.5 * min(w, h):
        return False
    across, along = (1, 0) if w > h else (0, 1)
    thick, length = min(w, h), max(w, h)
    thicks = others[:, across + 2] - others[:, across]
    lengths = others[:, along + 2] - others[:, along]
    uneven = np.abs(others[:, along + 2] - box[along + 2])
    if w > h:  # piles may be level at either end, but shelves only at the foot
        uneven = np.minimum(uneven, np.abs(others[:, along] - box[along]))
    gap = np.maximum(box[across] - others[:, across + 2], others[:, across] - box[across + 2])
    return bool(((lengths > 1.5 * thicks) & (lengths > 0.7 * length) & (length > 0.7 * lengths)
                 & (uneven < 0.08 * length) & (gap > -0.5 * np.minimum(thick, thicks))
                 & (gap < np.maximum(thick, thicks))).any())


def combine_boxes(views: list[tuple[tuple, np.ndarray]], lines: list[Line] = (),
                  cuts: tuple = GENERAL_CUTS) -> list[tuple]:
    """Settle on one box per book from several looks at the same image.

    Each view is the part of the image it covered, and its finds (x1, y1, x2, y2,
    score). Books that enough views agree on come first. They then vouch for faint
    finds in line with them, which fill the gaps in a shelf or pile. Text counts
    in a box's favour; a weak box with no text and nothing in line is dropped.
    `cuts` are the least scores, which depend on the detector.
    """
    sure, likely, faint, alone = cuts
    if len(views) == 1:  # one look has nothing to back it up
        likely = faint = alone
    boxes = _merge_views(views)
    text = _lettered(boxes, lines)
    score = boxes[:, 4] + 0.05 * text
    order = np.argsort(-boxes[:, 4], kind="stable")
    boxes, text, score = boxes[order], text[order], score[order]
    # A box round two or more much smaller, likelier ones is a shelf or a pile. If
    # it is the likelier, it is a cover, and they are parts of its picture.
    firm = boxes[score >= likely]
    single = [((_common(b, firm) > 0.8 * _area(firm)) & (_area(firm) < 0.6 * _area(b))
               & (firm[:, 4] > b[4])).sum() < 2 for b in boxes]
    kept: list[int] = []

    def free(i: int, most: float) -> bool:
        others = boxes[kept]
        return bool((_common(boxes[i], others) <= most * np.minimum(_area(boxes[i]), _area(others))).all())

    for i in range(len(boxes)):
        if score[i] >= likely and single[i] and free(i, 0.5):
            kept.append(i)
    grew = True
    while grew:  # each book added can vouch for the next one along
        grew = False
        for i in range(len(boxes)):
            if (i not in kept and single[i] and score[i] >= faint and free(i, 0.4)
                    and _in_line(boxes[i], boxes[kept])):
                kept.append(i)
                grew = True
    return [tuple(boxes[i, :4].tolist()) for i in kept
            if text[i] or boxes[i, 4] >= sure or _in_line(boxes[i], boxes[[k for k in kept if k != i]])]


def _adopt(loose: list[Line], regions: list[Region]) -> list[Line]:
    """Give text cut through by the top or bottom of a front cover's box back
    to that cover, growing the box. Returns the lines that remain loose."""
    rest = []
    for line in loose:
        x1, y1, x2, y2 = line.box
        homes = []
        for region in regions:
            a1, b1, a2, b2 = region.box
            cover = (len(region.lines) >= 2 and not any(l.vertical for l in region.lines)
                     and b2 - b1 > 0.9 * (a2 - a1))
            inside = (min(x2, a2) - max(x1, a1)) / max(1e-6, x2 - x1)
            if cover and not line.vertical and inside > 0.9 and (y1 < b2 < y2 or y1 < b1 < y2):
                homes.append((abs((x1 + x2) - (a1 + a2)), region))
        if homes:
            home = min(homes, key=lambda h: h[0])[1]
            home.lines.append(line)
            a1, b1, a2, b2 = home.box
            home.box = (min(a1, x1), min(b1, y1), max(a2, x2), max(b2, y2))
        else:
            rest.append(line)
    return rest


def group_lines(lines: list[Line], boxes: list[tuple]) -> list[Region]:
    """Assign text to detected books; cluster whatever falls outside them."""
    inside: dict[int, list[Line]] = {}
    loose: list[Line] = []
    used: set[int] = set()
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    for line in lines:
        # Upright boxes round leaning spines overlap the neighbouring books, so
        # leaning text is grouped by its own direction instead.
        cx, cy = line.centre
        hits = [i for i, b in enumerate(boxes) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        used.update(hits)
        if line.vertical and abs(line.direction[0]) > 0.08:
            loose.append(line)
            continue
        if hits:
            inside.setdefault(min(hits, key=lambda i: area(boxes[i])), []).append(line)
        else:
            loose.append(line)

    regions = [Region(b) for i, b in enumerate(boxes) if i not in used]
    for i, members in inside.items():
        x1, y1, x2, y2 = boxes[i]
        chars = sum(len(l.text) for l in members)
        sideways = sum(len(l.text) for l in members if l.vertical) > 0.6 * chars
        # The detector often draws one box round a run of spines: split it.
        if sideways and (x2 - x1) > 0.3 * (y2 - y1):
            columns = _cluster(members, _same_spine)
            if len(columns) > 1:
                regions += [Region(_bounds(c), c) for c in columns]
                continue
        regions.append(Region(boxes[i], members))
    loose = _adopt(loose, regions)
    clusters = _cluster(loose, _near)
    # Leaning text that fits just one free box, alone, is on that book.
    fits = [[i for i, b in enumerate(boxes) if i not in inside and _shared(b, _bounds(c)) > 0.7
             and area(_bounds(c)) < 1.2 * area(b)] for c in clusters]
    claims = Counter(i for f in fits for i in f)
    for cluster, fit in zip(clusters, fits):
        alone = len(fit) == 1 and claims[fit[0]] == 1 and fit[0] in used
        regions.append(Region(boxes[fit[0]] if alone else _bounds(cluster), cluster))
    for r in regions:
        r.lines.sort(key=lambda l: (l.box[1], l.box[0]))
    return regions


# ------------------------------------------------- artwork shared by a set

def _title_rows(lines: list[Line]) -> list[np.ndarray]:
    """Level rows of four or more small level titles, as on the spines of a set.
    Each row holds one box per title, left to right."""
    titles: list[tuple[np.ndarray, float]] = []  # box, height of one line
    for line in sorted(lines, key=lambda l: l.box[0]):
        if line.vertical or sum(c.isalnum() for c in line.text) < 2:
            continue
        box, high = np.array(line.box, float), line.box[3] - line.box[1]
        for i, (other, height) in enumerate(titles):  # lines of one title are stacked
            wide = sorted((box[2] - box[0], other[2] - other[0]))
            if (min(box[2], other[2]) - max(box[0], other[0]) > 0.5 * wide[0] and wide[1] < 3 * wide[0]
                    and max(box[1], other[1]) - min(box[3], other[3]) < 0.7 * min(high, height)
                    and 0.6 < high / max(1e-6, height) < 1.7):
                titles[i] = (np.r_[np.minimum(box[:2], other[:2]), np.maximum(box[2:], other[2:])], height)
                break
        else:
            titles.append((box, high))
    rows: list[list[tuple[np.ndarray, float]]] = []
    for box, high in sorted(titles, key=lambda t: t[0][0]):
        near = []
        for row in rows:
            last, height = row[-1]
            step = (box[0] + box[2] - last[0] - last[2]) / 2
            wide = max(box[2] - box[0], last[2] - last[0])
            level = min(box[3], last[3]) - max(box[1], last[1])
            if (box[0] > last[2] - 0.1 * wide and step < 4 * wide and 0.5 < high / max(1e-6, height) < 2
                    and level > 0.5 * min(box[3] - box[1], last[3] - last[1])):
                near.append((step, row))
        if near:
            min(near, key=lambda n: n[0])[1].append((box, high))
        else:
            rows.append([(box, high)])
    return [np.array([box for box, _ in row]) for row in rows if len(row) >= 4]


def _split_row(image: np.ndarray, titles: np.ndarray) -> list[tuple]:
    """Boxes of the books in a row of titles, parted at the dark grooves that run
    the height of the books between them. Empty if the grooves aren't clear."""
    step = float(np.median(np.diff((titles[:, 0] + titles[:, 2]) / 2)))
    if step < 12:
        return []
    zoom = 80 / step  # work with books about 80 pixels thick
    left, top = max(0, int(titles[0, 0] - 1.5 * step)), max(0, int(titles[:, 1].min() - 9 * step))
    part = image[top:int(titles[:, 3].max() + 9 * step), left:int(titles[-1, 2] + 1.5 * step)]
    part = cv2.resize(part, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA if zoom < 1 else cv2.INTER_LINEAR)
    lab = cv2.GaussianBlur(cv2.cvtColor(part, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 1)
    light, dark = lab[..., 0], np.zeros(lab.shape[:2], np.float32)
    dark[:, 5:-5] = np.minimum(light[:, :-10], light[:, 10:]) - light[:, 5:-5] > 4
    dark = cv2.dilate(dark, np.ones((1, 3)))
    side = (np.abs(cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)).max(2) > 16).astype(np.float32)
    side = cv2.dilate(side, np.ones((1, 3)))
    height, width = dark.shape
    titles = (titles - [left, top, left, top]) * zoom
    middles, head, foot = (titles[:, 0] + titles[:, 2]) / 2, int(titles[:, 1].min()), int(titles[:, 3].max())
    level = (head + foot) / 2

    def upright(marks: np.ndarray, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """For each column (at the titles' level), the most of it marked between two
        heights at any slight lean, and that lean."""
        ys = np.arange(max(0, start), min(height, end))
        most, lean = np.zeros(width), np.zeros(width)
        for slope in sorted(np.arange(-5, 6) / 100, key=abs):  # lean only if it's clearly better
            xs = np.round(np.arange(width) + slope * (ys - level)[:, None]).astype(int).clip(0, width - 1)
            share = marks[ys[:, None], xs].mean(0)
            better = share > most + 0.02
            lean[better], most[better] = slope, share[better]
        return most, lean

    def between(share: np.ndarray) -> list[int]:
        """The best column between each title and the next."""
        gaps = [(max(0, int(a[2]) - 3), int(b[0]) + 4) for a, b in zip(titles, titles[1:])]
        return [a + int(share[a:max(a + 1, b)].argmax()) for a, b in gaps]

    # Titles may be at the foot of the books or at their head.
    looks = [upright(dark, a, b) for a, b in ((head - 160, foot), (head, foot + 160))]
    share, lean = max(looks, key=lambda l: np.median(l[0][between(l[0])]))
    ys, y1, y2 = np.arange(height), head, foot
    for _ in range(3):  # follow the grooves to their ends, then place them better
        columns = [np.round(x + lean[x] * (ys - level)).astype(int).clip(0, width - 1) for x in between(share)]
        lit = cv2.blur(np.mean([dark[ys, c] for c in columns], 0).reshape(-1, 1), (1, 5)).ravel() > 0.5
        y1, y2 = head, foot
        while y1 > 0 and lit[max(0, y1 - 12):y1].any():
            y1 -= 1
        while y2 < height and lit[y2:y2 + 12].any():
            y2 += 1
        y1, y2 = y1 + int(lit[y1:].argmax()), y2 - int(lit[:y2][::-1].argmax())
        share, lean = upright(dark, y1, y2)
    if y2 - y1 < 2 * 80 or (share[between(share)] > 0.6).mean() < 0.9:
        return []

    grooves: list[int] = []  # a title that wasn't read still leaves two of these
    slack = 0.15 * (titles[:, 2] - titles[:, 0])
    for x in np.argsort(-share, kind="stable"):
        if share[x] <= 0.6:
            break
        if (middles[0] < x < middles[-1] and all(abs(x - g) > 20 for g in grooves)
                and not ((titles[:, 0] + slack < x) & (x < titles[:, 2] - slack)).any()):
            grooves.append(int(x))
    grooves.sort()
    if (np.diff(np.searchsorted(grooves, middles)) < 1).mean() > 0.1:
        return []
    # Titles are centred, which says roughly where the two outer books end.
    edge, tilt = upright(side, y1, y2)
    for middle, groove, at in ((middles[0], grooves[0], 0), (middles[-1], grooves[-1], len(grooves) + 1)):
        guess = 2 * middle - groove
        a, b = int(max(0, guess - 25)), int(min(width, guess + 26))
        if b <= a:
            return []
        near = edge[a:b] - 0.01 * np.abs(np.arange(a, b) - guess)
        x = a + int(near.argmax())
        if edge[x] < 0.6:
            x = int(np.clip(guess, 0, width - 1))
            tilt[x] = 0
        lean[x] = tilt[x]
        grooves.insert(at, x)
    xs = [left + (x + lean[x] * ((y1 + y2) / 2 - level)) / zoom for x in grooves]
    return [(a, top + y1 / zoom, b, top + y2 / zoom) for a, b in zip(xs, xs[1:])]


def split_sets(image: np.ndarray, lines: list[Line], boxes: list[tuple]) -> tuple[list[Line], list[tuple]]:
    """Part sets whose artwork or lettering runs across their spines, which hides
    where one book ends. Returns the lines that belong to single books, and the boxes."""
    for titles in _title_rows(lines):
        books = np.array(_split_row(image, titles)).reshape(-1, 4)
        if not len(books):
            continue
        x1, y1, x2, y2 = books[0, 0], books[0, 1], books[-1, 2], books[0, 3]
        across: dict[int, int] = {}  # line -> how many books' edges it runs over
        for line in lines:
            a, b, c, d = line.box
            trim = 0.1 * (c - a)
            if not line.vertical and y1 < (b + d) / 2 < y2:
                across[id(line)] = int(((a + trim < books[1:, 0]) & (books[1:, 0] < c - trim)).sum())
        old = np.array(boxes, float).reshape(-1, 4)
        common = np.array([_common(book, old) for book in books]).reshape(len(books), -1)
        found = (common > 0.5 * (_area(books)[:, None] + _area(old) - common)).any(1)
        if max(across.values(), default=0) < 2 and found.mean() > 0.7:
            continue  # nothing shared, and the detector managed
        lines = [l for l in lines if not across.get(id(l))]
        boxes = [q for q in boxes if not (x1 < (q[0] + q[2]) / 2 < x2 and y1 < (q[1] + q[3]) / 2 < y2)]
        boxes += [tuple(book) for book in books.tolist()]
    return lines, boxes


# ---------------------------------------------------------- fitting outlines

def _neighbours_meet(boxes: np.ndarray) -> set[tuple[int, int]]:
    """Give books side by side, or piled up, one boundary halfway between their
    boxes, which tend to spill over. Edits `boxes`; returns the (book, side) pairs moved."""
    old, met = boxes.copy(), set()
    for across, along in ((0, 1), (1, 0)):
        thick, length = old[:, across + 2] - old[:, across], old[:, along + 2] - old[:, along]
        middle, spine = old[:, across] + thick / 2, length > 1.5 * thick
        before: dict[int, int] = {}  # each book -> the one just before it
        for i in np.flatnonzero(spine):
            level = np.minimum(old[i, along + 2], old[:, along + 2]) - np.maximum(old[i, along], old[:, along])
            gap, least = old[:, across] - old[i, across + 2], np.minimum(thick[i], thick)
            after = np.flatnonzero(spine & (middle > middle[i]) & (level > 0.6 * np.minimum(length[i], length))
                                   & (np.abs(gap + 0.15 * least) < 0.45 * least))
            if len(after):
                j = int(after[middle[after].argmin()])
                if j not in before or middle[before[j]] < middle[i]:
                    before[j] = int(i)
        for j, i in before.items():
            boxes[i, across + 2] = boxes[j, across] = (old[i, across + 2] + old[j, across]) / 2
            met |= {(i, across + 2), (j, across)}
    return met


def _edge(strength: np.ndarray, at: float, outward: int, reach: int, tilt: int) -> tuple[float, float, float]:
    """The straightest long edge near column `at` of a square patch, preferring close
    ones: how much of it is there (0..1), and its column at the top and bottom."""
    size = len(strength)
    rows = np.arange(int(0.2 * size), int(0.8 * size))
    down = (rows - rows[0]) / (len(rows) - 1) - 0.5
    near = np.maximum(strength, np.maximum(np.roll(strength, 1, 1), np.roll(strength, -1, 1)))[rows]
    best = (-math.inf, 0.0, at, at)
    for shift in range(-reach * 2 // 3, reach + 1):  # may move further out than in
        for lean in range(-tilt, tilt + 1, 2):
            columns = np.clip(np.round(at + outward * shift + lean * down).astype(int), 0, size - 1)
            found = float(near[np.arange(len(rows)), columns].mean())
            value = found - 0.25 * abs(shift) / reach - 0.02 * abs(lean) / max(1, tilt)
            if value > best[0]:
                slope = lean / (len(rows) - 1)
                top = at + outward * shift - lean / 2 - slope * rows[0]
                best = (value, found, top, top + slope * (size - 1))
    return best[1:]


def _snap(image: np.ndarray, box: np.ndarray, cover: bool) -> np.ndarray:
    """Four corners for a book: a cover's sides, or a spine's ends, moved to the
    nearest long straight edge. Sides without a clear edge stay put."""
    book, margin = 192, 35  # pixels in the patch that is searched
    size = book + 2 * margin
    x1, y1, x2, y2 = box
    sx, sy = (x2 - x1) / book, (y2 - y1) / book
    left, top = x1 - margin * sx, y1 - margin * sy
    x0, y0 = max(0, int(left) - 8), max(0, int(top) - 8)
    part = image[y0:int(y2 + margin * sy) + 9, x0:int(x2 + margin * sx) + 9]
    if max(sx, sy) > 2:  # smooth before shrinking
        part = cv2.GaussianBlur(part, (0, 0), sigmaX=max(0.1, sx / 2.5), sigmaY=max(0.1, sy / 2.5))
    patch = cv2.warpAffine(part, np.array([[sx, 0, left - x0], [0, sy, top - y0]]), (size, size),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.GaussianBlur(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32), (3, 3), 0)
    lines = []  # left, right, top, bottom
    for dx, dy, wanted in ((1, 0, cover or sy < sx), (0, 1, cover or sy >= sx)):
        change = np.abs(cv2.Sobel(lab, cv2.CV_32F, dx, dy, ksize=3)).max(2)
        # Mostly how much of an edge is there, with a little for how strong it is.
        change = (0.8 * np.minimum(change / max(12.0, float(np.percentile(change, 90))), 1)
                  + 0.2 * change / max(12.0, float(change.max())))
        for at, outward in ((margin, -1), (margin + book, 1)):
            # A spine's end is searched for less far, or the shelf's own edge is found.
            reach, tilt = (24, 10) if cover else (12, 2)
            found, start, end = _edge(change if dx else change.T, at, outward, reach, tilt)
            lines.append((start, end) if wanted and found > 0.5 else (float(at), float(at)))
    corners = []
    for side, end in ((0, 2), (1, 2), (1, 3), (0, 3)):  # clockwise from the top left
        (a, a2), (b, b2) = lines[side], lines[end]
        m, n = (a2 - a) / (size - 1), (b2 - b) / (size - 1)
        x = (a + m * b) / (1 - m * n)
        corners.append((left + sx * x, top + sy * (b + n * x)))
    return np.array(corners)


def fit_outlines(image: np.ndarray, regions: list[Region]) -> None:
    """Tighten each region's box to its book, and set its corners."""
    if not regions:
        return
    boxes = np.array([r.box for r in regions], float)
    met = _neighbours_meet(boxes)
    h, w = image.shape[:2]
    for i, region in enumerate(regions):
        box = boxes[i]
        wide, tall = box[2:] - box[:2]
        if min(wide, tall) < 4:
            continue
        cover = max(wide, tall) < 1.7 * min(wide, tall) and not any((i, side) in met for side in range(4))
        corners = _snap(image, box, cover)
        if not cover:
            # Ends are close to level; spines lean as their lettering does.
            x1, x2 = corners[[0, 3], 0].mean(), corners[[1, 2], 0].mean()
            y1, y2 = corners[:2, 1].mean(), corners[2:, 1].mean()
            corners = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
        new = np.r_[corners.min(0), corners.max(0)].clip(0, (w, h, w, h))
        if (new[2:] - new[:2] < 0.7 * (box[2:] - box[:2])).any():
            continue
        if not cover:
            corners = _lean(corners, region.lines, tall > wide)
        region.box, region.corners = tuple(new.tolist()), corners.clip(0, (w, h))


def _lean(corners: np.ndarray, lines: list[Line], upright: bool) -> np.ndarray:
    """Tilt a spine's long sides to match its longest line of text."""
    along, across = (1, 0) if upright else (0, 1)
    lines = [l for l in lines if l.vertical == upright and len(l.text) >= 5]
    if not lines:
        return corners
    longest = max(lines, key=lambda l: l.box[along + 2] - l.box[along])
    slope = longest.direction[across] / longest.direction[along]
    if not 0.07 < abs(slope) < 0.4:  # smaller slopes are often misreadings
        return corners
    corners = corners.copy()
    corners[:, across] += slope * (corners[:, along] - corners[:, along].mean())
    return corners


# ------------------------------------------------------------------- reading

def valid_isbn(code: str) -> bool:
    return (len(code) == 13 and code.isdigit() and code[:3] in ("978", "979")
            and sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(code)) % 10 == 0)


class Reader:
    """Image -> regions with text and ISBNs."""

    def __init__(self):
        from rapidocr import RapidOCR
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        self.detect = BookDetector()
        self.ocr = RapidOCR(params={"Global.max_side_len": 3000, "Global.log_level": "error"})
        self.barcode = cv2.barcode.BarcodeDetector()

    def _read(self, image: np.ndarray, x0=0, y0=0, zoom=1.0) -> list[tuple[Line, float]]:
        """Lines with their OCR scores, in full-image coordinates."""
        result = self.ocr(image)
        lines, letters = [], []
        if result.txts:
            for text, score, quad in zip(result.txts, result.scores, result.boxes):
                if score >= 0.5 and 1 <= len(text.strip()) <= 3:
                    letters.append((text.strip(), (np.asarray(quad, float) / zoom + (x0, y0))))
                if score >= 0.6 and len(re.sub(r"\W", "", text)) >= 2:
                    lines.append((Line.from_quad(text.strip(), np.asarray(quad, float) / zoom + (x0, y0)), score))
        return lines + [(line, 0.98) for line in join_letters(letters)]  # fuller than a clipped reading

    def _find(self, image: np.ndarray, detail: bool, lines: list[Line]) -> list[tuple]:
        """Boxes round books. `detail` looks at several scales, as a spine that is
        lost in the whole photo can be plain in a tile, and a cover the reverse."""
        views = []
        longest = max(image.shape[:2])
        parts = [1, 2, 3, 4] if detail else [1]
        if detail and longest / 6 >= BookDetector.SIZE:  # smaller tiles would only be blown up
            parts.append(6)
        for part in parts:
            for x1, y1, x2, y2 in _tiles(image.shape, math.ceil(longest / part)):
                found = self.detect(image[y1:y2, x1:x2]) + (x1, y1, x1, y1, 0)
                views.append(((x1, y1, x2, y2), _whole(found, (x1, y1, x2, y2), image.shape)))
        return combine_boxes(views, lines, self.detect.cuts)

    def __call__(self, image: np.ndarray, detail: bool = False) -> list[Region]:
        """`detail` also reads enlarged tiles: slower, but finds small spines."""
        lines = self._read(image)
        longest = max(image.shape[:2])
        detail = detail and longest >= 1000
        if detail:
            size = max(600, longest // 3)
            zoom = min(2.0, max(1.0, 1300 / size))
            for x1, y1, x2, y2 in _tiles(image.shape, size):
                tile = image[y1:y2, x1:x2]
                if zoom > 1:
                    tile = cv2.resize(tile, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
                lines += self._read(tile, x1, y1, zoom)
        lines = merge_lines(lines)
        regions = group_lines(*split_sets(image, lines, self._find(image, detail, lines)))
        fit_outlines(image, regions)
        for code, box in self._isbns(image):
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            holder = next((r for r in regions if r.isbn is None and r.box[0] <= cx <= r.box[2]
                           and r.box[1] <= cy <= r.box[3]), None)
            if holder:
                holder.isbn = code
            else:
                regions.append(Region(box, isbn=code))
        for region in regions:
            region.look = colours(image, region.box)
        return regions

    def zoom(self, image: np.ndarray, box: tuple) -> list[str]:
        """Read one spine again, much enlarged, a slice at a time."""
        x1, y1, x2, y2 = box
        slack = 0.06 * min(x2 - x1, y2 - y1)  # outlines are tight; don't clip letters
        x1, y1, x2, y2 = (max(0, int(v)) for v in (x1 - slack, y1 - slack, x2 + slack, y2 + slack))
        spine = image[y1:y2, x1:x2]
        h, w = spine.shape[:2]
        if h < 20 or w < 8:
            return []
        found = []
        scale = min(8.0, max(2.0, 220 / w))
        slices = [(a / 20, a / 20 + 0.16) for a in range(0, 18, 2)] if h > w else [(0, 1)]
        for a, b in slices:
            part = cv2.resize(spine[int(a * h):max(int(a * h) + 4, int(b * h))], None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
            part = cv2.copyMakeBorder(part, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
            result = self.ocr(cv2.normalize(part, None, 0, 255, cv2.NORM_MINMAX))
            found += [t for t in (result.txts or []) if len(t.strip()) >= 3]
        return found

    def _isbns(self, image: np.ndarray) -> list[tuple[str, tuple]]:
        found = {}
        # The decoder misses some very crisp barcodes, so try a softened copy too.
        for img in (image, cv2.GaussianBlur(image, (5, 5), 0)):
            ok, codes, _, points = self.barcode.detectAndDecodeWithType(img)
            if ok and points is not None:
                for c, p in zip(codes, points):
                    if valid_isbn(c):
                        found.setdefault(c, (*p.min(0).tolist(), *p.max(0).tolist()))
        return list(found.items())


# ------------------------------------------------------------------ matching

def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.findall(r"\w+", re.sub(r"['’`]", "", text))


VOLUME = re.compile(r",?\s*\b(?:vol(?:ume)?\.?|tome|book|part)\s*(\d+)\s*$", re.I)


def shown_title(title: str, seen: list[str]) -> str:
    """Drop "Vol. 3" from a catalogue title unless that number is on the book."""
    m = VOLUME.search(title)
    return title[:m.start()].rstrip(" -:,") if m and m.start() and m[1] not in seen else title


def _coverage(wanted: list[str], seen: list[str]) -> float:
    """Fraction of `wanted` (by letters) found in `seen`, tolerating OCR slips."""
    if not wanted:
        return 0.0
    joined = "".join(wanted)
    # OCR frequently drops spaces: THEHOBBIT
    if len(joined) >= 6 and any(len(s) >= len(joined) and fuzz.partial_ratio(joined, s) >= 85 for s in seen):
        return 1.0
    found = sum(len(w) for w in wanted
                if any(w == s or (len(w) > 3 and fuzz.ratio(w, s) >= 80) for s in seen))
    return found / len(joined)


def _author_evidence(name: list[str], title_words: list[str], lines: list[Line]) -> int:
    """1: this author is on the book. -1: a namesake is. 0: no evidence."""
    if not name or len(name[-1]) <= 2 or name[-1] in title_words:
        return 0
    verdict = 0
    for line in lines:
        ws = words(line.text)
        if _coverage(name[-1:], ws) < 1:
            continue
        others = [w for w in ws if w.isalpha() and w not in STOPWORDS | {"dr", "prof", "sir", "mr", "mrs"}
                  and _coverage([w], title_words + name[-1:]) < 1]
        # "Bijay Kant" is not "Shashi Kant", but "M. Saiyid" may be "Matlubul Saiyid".
        if len(ws) <= 4 and others and name[:-1] and len(name[-1]) < sum(map(len, ws)) and not any(
                o[0] == g[0] for o in others for g in name[:-1]):
            verdict = verdict or -1
        else:
            verdict = 1
    return verdict


def score_match(title: str, authors: list[str], lines: list[Line]) -> float:
    """0..1 confidence that `lines` came from this book; 0 means rejected."""
    seen = [w for l in lines for w in words(l.text)]
    title_words = words(title)
    title_cov = _coverage(title_words, seen)
    verdicts = [_author_evidence(words(a), title_words, lines) for a in authors[:4]]
    author_hit = 1 in verdicts
    if not author_hit and -1 in verdicts:
        return 0.0  # same surname, different person
    # How much of the prominent (large) lettering does this book explain?
    known = title_words + [w for a in authors for w in words(a)]
    weight = explained = 0.0
    for line in lines:
        ws = words(line.text)
        n = sum(map(len, ws)) * line.size
        weight += n
        explained += n * _coverage(ws, known + ["".join(title_words)])
    explained /= weight or 1

    if title_cov < 0.75:
        return 0.0
    if not author_hit:
        # Without an author, only a distinctive title that accounts for most
        # of the lettering is believable.
        distinctive = [w for w in title_words if w not in STOPWORDS]
        if len(distinctive) < 2 or sum(map(len, distinctive)) < 8 or explained < 0.6:
            return 0.0
        exact = sum(len(w) for w in title_words if w in seen or "".join(title_words) in seen)
        if exact < 0.8 * len("".join(title_words)):
            return 0.0
    return 0.5 * title_cov + 0.3 * author_hit + 0.2 * explained


class LookupFailed(Exception):
    """The catalogue could not be reached (as opposed to: found nothing)."""


class SavedLookups:
    """The catalogues' answers, kept on disk so that later runs need not ask again."""
    KEEP, KEEP_EMPTY = 30 * 86400, 7 * 86400  # seconds; books do get added, so recheck misses sooner

    def __init__(self, path: Path):
        self.db: sqlite3.Connection | None = None
        self.lock = threading.Lock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Used from several threads, but only one at a time: see `lock`.
            self.db = sqlite3.connect(path, timeout=5, isolation_level=None, check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS lookups (query TEXT PRIMARY KEY, expires REAL, docs BLOB)")
            self.db.execute("DELETE FROM lookups WHERE expires < ?", (time.time(),))
        except (OSError, sqlite3.Error) as e:
            self._give_up(e)

    def _give_up(self, error: Exception) -> None:
        log(f"Not using saved lookups: {error}")
        self.db = None

    def get(self, query: str) -> list[dict] | None:
        with self.lock:
            if self.db is None:
                return None
            try:
                row = self.db.execute("SELECT docs FROM lookups WHERE query = ? AND expires >= ?",
                                      (query, time.time())).fetchone()
                return json.loads(zlib.decompress(row[0])) if row else None
            except (sqlite3.Error, zlib.error, ValueError) as e:
                self._give_up(e)
                return None

    def put(self, query: str, docs: list[dict]) -> None:
        with self.lock:
            if self.db is None:
                return
            try:
                self.db.execute("INSERT OR REPLACE INTO lookups VALUES (?, ?, ?)",
                                (query, time.time() + (self.KEEP if docs else self.KEEP_EMPTY),
                                 zlib.compress(json.dumps(docs).encode())))
            except sqlite3.Error as e:
                self._give_up(e)


class OpenLibrary:
    URL = "https://openlibrary.org/search.json"
    FIELDS = ("key,title,author_name,first_publish_year,isbn,edition_count,"
              "series_key,series_name,series_position,subject,cover_i")
    MIN_GAP = 1.0  # seconds between requests, per Open Library's guidelines
    KNOWN_GAP = 0.35  # the same for programs that give a contact email: 3 a second
    AT_ONCE = 3  # lookups under way together; replies take longer than the gaps

    def __init__(self, saved: SavedLookups | None = None, email: str = ""):
        self.saved = saved
        self.gap = self.KNOWN_GAP if email else self.MIN_GAP
        self.http = requests.Session()
        self.http.headers["User-Agent"] = "bookspotter/1.0" + (f" ({email})" if email else "")
        self.cache: dict[tuple, list[dict]] = {}
        self.lock = threading.Lock()  # for the counters and `asking`
        self.asking: dict[tuple, threading.Lock] = {}  # so that no query is sent twice
        self.next = 0.0  # when the next request may be sent
        self.stopped = False  # set when quitting, or lookups still queued would hold it up
        self.requests = 0  # including those answered from disk
        self.covers: dict[int, np.ndarray | None] = {}
        self.tints: dict[int, np.ndarray] = {}

    def cover_look(self, cover: int | None) -> np.ndarray | None:
        """Colours of a cover picture; None if there isn't one to be had."""
        if not cover or cover < 0:
            return None
        if cover not in self.covers:
            self.covers[cover] = None
            try:
                resp = self.http.get(f"https://covers.openlibrary.org/b/id/{cover}-M.jpg", timeout=8)
                image = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR) if resp.ok and resp.content else None
                if image is not None:
                    self.covers[cover] = colours(image)
                    self.tints[cover] = tint(image)
            except requests.RequestException:
                pass  # only ever a tie-breaker, so carry on without it
        return self.covers[cover]

    def together(self, calls: list[Callable]) -> Iterator:
        """Results of lookups made a few at a time, in the order given. One that
        failed gives its LookupFailed."""
        pool = ThreadPoolExecutor(self.AT_ONCE)
        try:
            for job in [pool.submit(call) for call in calls]:
                try:
                    yield job.result()
                except LookupFailed as e:
                    yield e
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _wait_turn(self) -> None:
        """Space out requests, whichever threads they come from."""
        with self.lock:
            now = time.monotonic()
            turn = max(now, self.next)
            self.next = turn + self.gap
            self.requests += 1
        time.sleep(turn - now)

    def _get(self, **params) -> list[dict]:
        key = tuple(sorted(params.items()))
        with self.lock:
            asking = self.asking.setdefault(key, threading.Lock())
        with asking:
            if key not in self.cache:
                self.cache[key] = self._fetch(key, params)
            return self.cache[key]

    def _fetch(self, key: tuple, params: dict) -> list[dict]:
        # The fields are part of the query: asking for new ones must not find old answers.
        query = json.dumps([self.FIELDS, key])
        docs = self.saved.get(query) if self.saved else None
        if docs is not None:
            with self.lock:
                self.requests += 1  # so effort limits, and thus results, are the same on every run
            return docs
        error: Exception | None = None
        for attempt in range(3):
            if not self.stopped:
                self._wait_turn()
            if self.stopped:
                raise LookupFailed("stopped")
            try:
                docs = self._ask(params)
                if self.saved and docs is not None:
                    self.saved.put(query, docs)
                return docs or []
            except (requests.RequestException, ValueError) as e:
                error = e
                with self.lock:  # everyone backs off
                    self.next = max(self.next, time.monotonic() + self.MIN_GAP * 2 ** (attempt + 1))
        raise LookupFailed(str(error))

    def _ask(self, params: dict) -> list[dict] | None:
        """Send one request. None means the query was refused, which isn't worth saving."""
        resp = self.http.get(self.URL, params={"limit": 10, **params, "fields": self.FIELDS}, timeout=15)
        if resp.status_code == 429 or resp.status_code >= 500:
            raise requests.HTTPError(f"HTTP {resp.status_code}")
        # Other 4xx: the query itself was unusable, so no results.
        return resp.json().get("docs", []) if resp.ok else None

    @staticmethod
    def _book(doc: dict, confidence: float, isbn: str | None = None) -> Book:
        if isbn is None:
            isbn = next((i for i in doc.get("isbn", []) if valid_isbn(i)), None)
        return Book(doc["key"], doc["title"], tuple(doc.get("author_name", [])),
                    doc.get("first_publish_year"), isbn, round(confidence, 2),
                    tuple(zip(doc.get("series_key", []), doc.get("series_name", []), doc.get("series_position", []))),
                    frozenset(s.lower() for s in doc.get("subject", [])) - VAGUE_SUBJECTS,
                    cover=doc.get("cover_i"))

    @staticmethod
    def _queries(lines: list[Line]) -> list[str]:
        """Most specific first. Every word must match, so also try subsets."""
        big = sorted(lines, key=lambda l: -l.size)
        # Long digit runs are library labels and barcodes, never titles.
        texts = [" ".join(w for w in words(l.text) if not re.fullmatch(r"\d{5,}", w)) for l in big]
        texts = [t for t in texts if t][:4]
        options = []
        everything = " ".join(texts)
        if len(everything.split()) <= 10:
            options.append(everything)
        options += [" ".join(texts[:2])]
        # Survive one bad word per line: a title's first word + a surname.
        if len(texts) >= 2:
            first = lambda t: next((w for w in t.split() if len(w) >= 4), "")
            for a, b in ((texts[0], texts[1]), (texts[1], texts[0])):
                if first(a) and len(b.split()[-1]) >= 4:
                    options.append(f"{first(a)} {b.split()[-1]}")
        options += [f"{texts[i]} {texts[j]}" for i, j in ((0, 2), (1, 2)) if j < len(texts)]
        options += texts[:2]
        # Words at either end are often cut off or misread; try the solid middle.
        for t in texts[:2]:
            core = [w for w in t.split() if len(w) >= 4]
            if len(core) >= 3:
                options += [" ".join(core[:3]), " ".join(core[-3:])]
        return [q for q in dict.fromkeys(options) if len(q) >= 4][:8]

    def identify(self, region: Region, tries: int = 6) -> Book | None:
        if region.isbn:
            docs = self._get(isbn=region.isbn)
            if docs:
                return self._book(docs[0], 1.0, region.isbn)
        lines = [l for l in region.lines if not BLURB.search(l.text)]
        text = [w for l in lines for w in words(l.text)]
        if len([w for w in text if len(w) > 2 and w not in STOPWORDS]) < 2:
            return None  # one word can't be confirmed on its own; saves lookups
        best, best_rank = None, 0.0
        for q in self._queries(lines)[:tries]:
            for doc in self._get(q=q):
                if not doc.get("title"):
                    continue
                title = shown_title(doc["title"], text)
                score = score_match(title, doc.get("author_name", []), lines)
                # Break near-ties by exact wording ("Saga", not "Sagas"), then popularity.
                exact = sum(len(w) for w in words(title) if w in text) / max(1, len("".join(words(title))))
                rank = score and score + 0.1 * exact + 0.02 * math.log10(1 + doc.get("edition_count", 0))
                if rank > best_rank:
                    best, best_rank = self._book(doc, score), rank
                    if title != doc["title"]:  # right series, volume unknown
                        best = replace(best, title=title, isbn=None)
            if best and best.confidence >= 0.85:
                break
        # Scores of 0.8+ need an author match. Below that, a cover showing only
        # an author's name could match a biography titled with that name.
        if best and best.confidence < 0.8 and self._is_author(best.title):
            return None
        return best

    def _is_author(self, name: str) -> bool:
        wanted = sorted(words(name))
        return any(sorted(words(a)) == wanted
                   for doc in self._get(author=name) for a in doc.get("author_name", []))


class Hardcover(OpenLibrary):
    """A second catalogue, for identify() only. Its answers are put in Open Library's
    form, so both are matched equally strictly. Series are left out: their keys mean
    nothing to Open Library, which is what the rest of the program asks about them.
    """
    URL = "https://api.hardcover.app/v1/graphql"  # allows 60 requests a minute, 5000 a day
    FIELDS = "hardcover: slug,title,author_names,release_year,isbns"  # also sets its saved lookups apart
    KEY = "hardcover:"  # what its book keys start with
    QUERY = 'query ($q: String!) { search(query: $q, query_type: "Book", per_page: 10) { results } }'

    def __init__(self, token: str, saved: SavedLookups | None = None):
        super().__init__(saved)
        self.http.headers["Authorization"] = "Bearer " + re.sub(r"^bearer\s+", "", token.strip(), flags=re.I)

    def _ask(self, params: dict) -> list[dict]:
        (kind, wanted), = params.items()  # one of q, isbn or author; all go in the same search box
        resp = self.http.post(self.URL, json={"query": self.QUERY, "variables": {"q": wanted}}, timeout=15)
        if resp.status_code in (401, 403):
            raise LookupFailed(f"it refused the token in HARDCOVER_TOKEN (HTTP {resp.status_code})")
        if not resp.ok:
            raise requests.HTTPError(f"HTTP {resp.status_code}")
        try:
            found = [hit["document"] for hit in resp.json()["data"]["search"]["results"]["hits"]]
        except (KeyError, TypeError) as e:  # GraphQL reports errors with HTTP 200
            raise ValueError(f"unexpected answer: {resp.text[:200]}") from e
        docs = [{"key": self.KEY + d["slug"], "title": d["title"], "author_name": d.get("author_names") or [],
                 "first_publish_year": d.get("release_year"), "isbn": d.get("isbns") or []}
                for d in found if d.get("slug") and d.get("title")]
        # The search tolerates typos, which must not turn one ISBN into another.
        return [d for d in docs if wanted in d["isbn"]] if kind == "isbn" else docs


# ---------------------------------------------------------------- memory

def bare(title: str) -> str:
    """Equal for versions of one title: "The Mall" and "Mall", "Soul Smith" and "Soulsmith"."""
    return "".join(w for w in words(title) if w not in STOPWORDS)


def identity(book: Book) -> tuple[str, ...]:
    """Title and surname: Open Library often lists one book under several entries."""
    return (" ".join(words(book.title)) or book.key, *words(" ".join(book.authors[:1]))[-1:])


class Memory:
    """Confirmed books from every scan so far. Guesses are never kept: they would
    count as evidence next time, and so confirm their own mistakes."""

    def __init__(self, path: Path):
        self.path: Path | None = path
        self.books: dict[tuple, Book] = {}
        try:
            self.books = self._load()
        except (OSError, ValueError, KeyError, TypeError) as e:
            log(f"Not using remembered books, {path} is unreadable: {e!r}")
            self.path = None  # leave the file alone; it may be repairable

    def _load(self) -> dict[tuple, Book]:
        if not self.path.exists():
            return {}
        books = [Book(d["key"], d["title"], tuple(d["authors"]), d["year"], None, 1.0,
                      tuple(tuple(s) for s in d["series"]), cover=d["cover"])
                 for d in json.loads(self.path.read_text(encoding="utf-8"))]
        return {identity(b): b for b in books}

    def add(self, book: Book) -> None:
        if book.reason or identity(book) in self.books:
            return
        self.books[identity(book)] = book
        if not self.path:
            return
        try:
            self.books = {**self._load(), **self.books}  # another run may have added some
            rows = [{"key": b.key, "title": b.title, "authors": b.authors, "year": b.year,
                     "series": b.series, "cover": b.cover} for b in self.books.values()]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.part")
            tmp.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            log(f"Could not save remembered books: {e!r}")
            self.path = None


# ----------------------------------------------------------- second look

def likeness(title: str, authors: tuple[str, ...], lines: list[Line]) -> float:
    """Loose 0..1 similarity for partly legible text; ignores filler words."""
    solid = lambda ws: [w for w in ws if len(w) > 2 and w not in STOPWORDS]
    seen = solid([w for l in lines for w in words(l.text)])
    wanted = solid(words(title))
    if not seen or not wanted:
        return 0.0

    def close(need: str, have: str) -> float:
        # A cut-off or run-together word: "pathfi", "goldenkamuy". The reverse,
        # "vidya" for "vidyasagar", is a different word.
        if need == have:
            return 100
        if len(need) >= 4 and (have.startswith(need) or have.endswith(need)):
            return 95
        return fuzz.ratio(need, have)

    def cover(need: list[str], have: list[str]) -> float:
        total = 0.0
        for n in need:
            best = max((close(n, h) for h in have), default=0)
            total += len(n) * (best / 100 if best >= 70 else 0)
        return total / sum(map(len, need))

    # "BRANDON SANDERSON" alone is an author, not "Brandon Sanderson Sampler".
    names = solid([w for a in authors for w in words(a)])
    if names and set(wanted) & set(names) and cover(seen, names) >= 0.8:
        return 0.0
    title_cov = cover(wanted, seen)
    if title_cov < 0.5:
        return 0.0
    return 0.6 * title_cov + 0.4 * cover(seen, wanted + ["".join(wanted)] + solid([w for a in authors for w in words(a)]))


class SecondLook:
    """Revisits a whole scene once the easy books are known.

    1. Separates stacked books whose text was read as one block.
    2. Lets books vouch for each other: several titles by one author, or from
       one series, are no coincidence. That author's other books are then
       compared with whatever is still unrecognised.
    3. Joins a title and author printed as parallel lines on one spine.
    4. Asks the backup catalogue, if any, about books still not found.
    5. Works out which volume is which in a row from one series.
    6. Guesses what is left, from partial text, series and volume numbers,
       spine colours, and neighbouring books.

    Books remembered from earlier scans vouch too, but more weakly: they only
    back up what some text here already suggests, and can only confirm a book
    that is itself remembered. Anything else they support is a guess.
    """

    BACKUP_PAUSE = 300  # seconds to leave the backup catalogue alone after it fails

    def __init__(self, library: OpenLibrary, guess: bool = True, memory: Memory | None = None,
                 backup: Hardcover | None = None):
        self.library, self.guessing, self.memory, self.backup = library, guess, memory, backup
        self.backup_from = -math.inf  # when the backup may next be used
        self.stop_at = math.inf
        self.recalled: dict[tuple, Book] = {}  # remembered books not already confirmed in this scene
        self.past: dict[tuple[str, str], dict[str, str]] = {}  # their labels -> bare title -> title

    @property
    def _tired(self) -> bool:
        return self.library.requests >= self.stop_at

    def __call__(self, found: list[tuple[Region, Book | None]], blanks: bool = True,
                 image: np.ndarray | None = None, zoom=None) -> list[tuple[Region, Book | None]]:
        """`zoom(image, box)` rereads one spine; without it only known text is used."""
        found = self._split(found)
        here = {identity(b) for _, b in found if b}
        self.recalled = {k: b for k, b in (self.memory.books if self.memory else {}).items() if k not in here}
        self.past = {}
        for b in self.recalled.values():
            for label in self._labels(b):
                self.past.setdefault(label, {})[bare(b.title)] = b.title
        found = self._agree(found)
        # Everything after this chases the hardest cases, so cap the effort.
        self.stop_at = self.library.requests + 50
        found = self._ask_backup(self._join(found))
        if not self.guessing:
            return found
        return self._volumes(self._reinforce(self._guess(found, blanks)), image, zoom)

    def _ask_backup(self, found):
        out = list(found)
        for i, (region, book) in enumerate(found):
            if book or not self.backup or time.monotonic() < self.backup_from:
                continue
            try:
                match = self.backup.identify(region, tries=2)
            except LookupFailed as e:  # it's only a backup, so carry on without it
                self.backup_from = time.monotonic() + self.BACKUP_PAUSE
                log(f"Not using Hardcover for the next {self.BACKUP_PAUSE // 60} minutes: {e}")
                continue
            if match:
                out[i] = (region, replace(match, basis="found on Hardcover, not on Open Library"))
        return out

    # -- telling volumes apart

    def _volumes(self, found, image, zoom):
        """Fit whole rows of one series to its list of volumes.

        Each spine is scored against each volume on its volume title (reread
        enlarged, since only a few titles are possible) and on colour relative
        to the rest of the row. Shelf order then links the spines: consecutive
        volumes are favoured, out-of-order ones cost something but are allowed.
        """
        out = list(found)
        for key in sorted({k for _, b in found if b for k, _, _ in b.series}):
            members = [i for i, (_, b) in enumerate(out) if b and any(k == key for k, _, _ in b.series)]
            if not any(self._volume_unknown(out[i][1], key) for i in members):
                continue
            docs = self.library._get(q=f"series_key:{key}", limit=60)
            volumes = {}
            for b in (self.library._book(d, 0) for d in docs if d.get("title")):
                n = self._position(b, key)
                if n and n not in volumes:
                    volumes[n] = b
            # A badly misread spine standing between two members belongs too.
            name = next(n for i in members for k, n, _ in out[i][1].series if k == key)
            for i, (region, book) in enumerate(out):
                if book is None and region.lines and volumes and any(
                        fuzz.ratio(w, g) >= 65 for l in region.lines for w in words(l.text) if len(w) >= 4
                        for g in words(name) if len(g) >= 4):
                    row = next((row for row, _ in self._rows([(j, out[j][0]) for j in [*members, i]]) if i in row), [i])
                    if i not in (row[0], row[-1]):
                        members.append(i)
                        out[i] = (region, replace(volumes[min(volumes)], title=name, confidence=0.3, isbn=None,
                                                  reason=f'text resembles the books on both sides, from {name}; volume not legible'))
            for row, upright in self._rows([(i, out[i][0]) for i in members]):
                # Looking similar isn't enough to join a row at its end.
                stranger = lambda i: out[i][1].reason.startswith("title not legible")
                while row and stranger(row[0]):
                    row = row[1:]
                while row and stranger(row[-1]):
                    row = row[:-1]
                if len(row) >= 3 and len(volumes) >= len(row):
                    self._fit_row(key, row, upright, volumes, out, image, zoom)
        return out

    @staticmethod
    def _volume_unknown(book: Book, key: str) -> bool:
        return bool(book.reason) and any(words(book.title) == words(n) for k, n, _ in book.series if k == key)

    @staticmethod
    def _rows(members) -> list[tuple[list[int], bool]]:
        """Split books into unbroken rows (or flat stacks), in shelf order."""
        if not members:
            return []
        boxes = {i: r.box for i, r in members}
        upright = sum(b[3] - b[1] for b in boxes.values()) >= sum(b[2] - b[0] for b in boxes.values())
        lo, hi, s1, s2 = (0, 2, 1, 3) if upright else (1, 3, 0, 2)
        thick = float(np.median([b[hi] - b[lo] for b in boxes.values()]))
        rows: list[list[int]] = []
        for i in sorted(boxes, key=lambda i: boxes[i][lo] + boxes[i][hi]):
            b = boxes[i]
            for row in rows:
                last = boxes[row[-1]]
                if _overlap(b[s1], b[s2], last[s1], last[s2]) > 0.4 and b[lo] - last[hi] < 1.6 * thick:
                    # Two boxes on one spine count once.
                    if (b[lo] + b[hi]) / 2 - (last[lo] + last[hi]) / 2 > 0.4 * thick:
                        row.append(i)
                    break
            else:
                rows.append([i])
        return [(row, upright) for row in rows]

    def _fit_row(self, key, row, upright, volumes, out, image, zoom) -> None:
        numbers = sorted(volumes)
        name = next(n for b in volumes.values() for k, n, _ in b.series if k == key)
        generic = set(words(name)) | STOPWORDS | {"book", "volume"}
        own = {n: [w for w in words(re.sub(r"\(.*?\)", "", volumes[n].title)) if w not in generic and len(w) >= 4]
               for n in numbers}
        # A spine's box may cover only its lettering; its neighbours show its full height.
        boxes = np.array([out[i][0].box for i in row], float)
        full = boxes.copy()
        a, b = (1, 3) if upright else (0, 2)
        full[:, a], full[:, b] = np.median(boxes[:, a]), np.median(boxes[:, b])
        full[:, a], full[:, b] = np.minimum(full[:, a], boxes[:, a]), np.maximum(full[:, b], boxes[:, b])

        text, seen = np.zeros((len(row), len(numbers))), {}
        for x, i in enumerate(row):
            read = [w for l in out[i][0].lines for w in words(l.text)]
            if image is not None and zoom:
                read += [w for t in zoom(image, tuple(full[x])) for w in words(t)]
            read = [w for w in read if len(w) >= 4 and w.isalpha()
                    and not any(fuzz.ratio(w, g) >= 70 for g in generic if len(g) >= 4)]
            for y, n in enumerate(numbers):
                for t in own[n]:
                    for w in read:
                        like = fuzz.ratio(t, w) / 100
                        if t in w or t.startswith(w) or t.endswith(w):  # stuck to another word, or cut off
                            like = max(like, 0.9 if len(w) >= 0.6 * len(t) else 0.7)
                        if like > text[x, y]:
                            text[x, y], seen[x, y] = like, w
        # Below 0.45, similarity between two words is noise.
        score = 3 * np.clip((text - 0.45) / 0.55, 0, 1)

        for n in numbers:
            self.library.cover_look(volumes[n].cover)
        covers = [self.library.tints.get(volumes[n].cover) for n in numbers]
        spines = [tint(image, tuple(f)) for f in full] if image is not None else [None]
        have = [y for y, c in enumerate(covers) if c is not None]
        colour = np.zeros_like(score)
        if len(have) >= 3 and all(t is not None for t in spines):
            # Compare "bluest of the row" with "bluest of the covers", so that
            # the room's lighting drops out.
            relative = lambda m: (m - m.mean(0)) / (m.std(0) + 1e-6)
            p, q = relative(np.array(spines)), relative(np.array([covers[y] for y in have]))
            near = -np.linalg.norm(p[:, None] - q[None], axis=2)
            colour[:, have] = 0.35 * (near - near.mean(1, keepdims=True)) / (near.std(1, keepdims=True) + 1e-6)
        score = score + colour

        # People mostly own unbroken runs, so skipping volumes costs a little,
        # unless the shelf shows room for an unread book there.
        lo, hi = (0, 2) if upright else (1, 3)
        thick = float(np.median(boxes[:, hi] - boxes[:, lo]))
        steps = []
        for x in range(1, len(row)):
            room = max(0, round((boxes[x, lo] - boxes[x - 1, hi]) / thick))
            steps.append(np.array([[-min(1.0, 0.35 * abs(n - m - 1 - room)) if n > m else -1.5
                                    for n in numbers] for m in numbers]))
        # Upright books run left to right; a flat stack may run either way.
        ways = [steps] if upright else [steps, [t.T for t in steps]]
        totals = [self._best_through(score, w) for w in ways]
        through = max(totals, key=lambda t: t.max())
        order = through.argmax(1)
        leads = [float(t[y] - np.max(np.delete(t, y))) for t, y in zip(through, order)]
        for x, i in enumerate(row):
            region, old = out[i]
            y = int(order[x])
            n, book = numbers[y], volumes[numbers[y]]
            lead = leads[x]
            clear = text[x, y] >= 0.85 and text[x, y] - np.max(np.delete(text[x], y)) > 0.2
            if not old.reason or max(leads) < 0.5:
                continue  # already confirmed, or nothing in this row is solid enough to build on
            clues = []
            if text[x, y] >= 0.5:
                clues.append(f'title {"reads" if text[x, y] >= 0.7 else "looks faintly"} like "{seen[x, y]}"')
            if colour[x, y] >= 0.3:
                clues.append("colour fits this volume")
            clues.append("shelf order")
            if lead < 0.1:
                rival = numbers[int(np.argsort(through[x])[-2])]
                clues.append(f"but #{rival} fits almost as well")
            why = f"#{n} is the best fit in a row of {len(row)} from {name} ({', '.join(clues)})"
            if clear:
                out[i] = (region, replace(book, confidence=0.88, isbn=None, reason="", basis=why))
            else:
                out[i] = (region, replace(book, confidence=round(0.4 + 0.35 * min(1.0, lead / 1.5), 2), isbn=None, reason=why))

    @staticmethod
    def _best_through(score: np.ndarray, steps: list[np.ndarray]) -> np.ndarray:
        """For each spine and volume, the best total of any arrangement of the
        whole row that puts that volume there. steps[x] links spine x to x + 1."""
        ahead, behind = score.copy(), np.zeros_like(score)
        for x in range(1, len(score)):
            ahead[x] += (ahead[x - 1][:, None] + steps[x - 1]).max(0)
        for x in range(len(score) - 2, -1, -1):
            behind[x] = (steps[x] + score[x + 1][None] + behind[x + 1][None]).max(1)
        return ahead + behind

    def _reinforce(self, found):
        """Raise guesses that stand beside other books of the same series, or
        less so by the same author where Open Library lists no series.

        Only books recognised from their own text count as support. A guess
        made from its neighbours can gain from them, but not vouch for them.
        """
        def own_text(book: Book) -> bool:
            return not book.reason or book.reason.startswith(("partly matches", "spine shows volume"))

        def side_by_side(a: Region, b: Region) -> bool:
            tall = (a.box[3] - a.box[1]) + (b.box[3] - b.box[1]) >= (a.box[2] - a.box[0]) + (b.box[2] - b.box[0])
            lo, hi, s1, s2 = (0, 2, 1, 3) if tall else (1, 3, 0, 2)
            thick = max(a.box[hi] - a.box[lo], b.box[hi] - b.box[lo])
            gap = max(a.box[lo], b.box[lo]) - min(a.box[hi], b.box[hi])
            return _overlap(a.box[s1], a.box[s2], b.box[s1], b.box[s2]) > 0.4 and gap < 1.5 * thick

        out = list(found)
        def names(book: Book) -> dict[str, str]:
            return {k: n for k, n, _ in book.series} or {a: a for a in book.authors[:1]}

        for key in sorted({k for _, b in found if b for k in names(b)}):
            todo = {i for i, (_, b) in enumerate(found) if b and key in names(b)}
            while todo:
                run, edge = set(), [todo.pop()]
                while edge:
                    i = edge.pop()
                    run.add(i)
                    beside = {j for j in todo if side_by_side(found[i][0], found[j][0])}
                    todo -= beside
                    edge += beside
                for i in run:
                    region, book = out[i]
                    others = {found[j][1].title: found[j] for j in run
                              if own_text(found[j][1]) and words(found[j][1].title) != words(book.title)}
                    if not book.reason or not others:
                        continue
                    boost = (0.07 if book.series else 0.04) * min(3, len(others))
                    why = f"beside {len(others)} other(s) {'from' if book.series else 'by'} {names(book)[key]}"
                    # Standing in volume order is evidence in its own right.
                    mine = self._position(book, key)
                    at = lambda r: (r.box[0] + r.box[2]) / 2
                    if mine and own_text(book) and any(
                            (v := self._position(b, key)) and abs(v - mine) == 1 and (v > mine) == (at(r) > at(region))
                            and _overlap(region.box[1], region.box[3], r.box[1], r.box[3]) > 0.4 for r, b in others.values()):
                        boost, why = boost + 0.05, why + ", in volume order"
                    raised = round(min(0.95, book.confidence + boost), 2)
                    if own_text(book) and len(others) >= 2 and raised >= 0.8:
                        book = replace(book, confidence=raised, reason="", basis=f"{book.reason}; {why}")
                    else:
                        book = replace(book, confidence=min(raised, 0.79), reason=f"{book.reason}; {why}")
                    out[i] = (region, book)
        return out

    @staticmethod
    def _parts(region: Region, book: Book | None) -> list[Region]:
        """Lines that might each be a book of their own."""
        flat = [l for l in region.lines if not l.vertical]
        if len(flat) < 2 or len(flat) != len(region.lines) or region.isbn:
            return []
        known = words(" ".join([book.title, *book.authors])) if book else []
        return [Region(l.box, [l], parent=region, look=region.look) for l in flat[:8]
                if len(ws := words(l.text)) >= 3 and not (book and _coverage(ws, known) > 0.4)]

    def _all(self, calls: list[Callable]) -> Iterator:
        """Like together(), but stops at the first failure."""
        for result in self.library.together(calls):
            if isinstance(result, LookupFailed):
                raise result
            yield result

    def _split(self, found):
        out = []
        maybe = [self._parts(region, book) for region, book in found]
        matches = self._all([partial(self.library.identify, part, tries=2) for some in maybe for part in some])
        for (region, book), some in zip(found, maybe):
            parts = []
            for part in some:
                match = next(matches)
                # Blurbs can equal some obscure title, so demand an author.
                if match and match.confidence >= 0.8 and (book is None or match.key != book.key):
                    parts.append((part, match))
            if book or not parts:
                out.append((region, book))
            else:
                taken = {id(p.lines[0]) for p, _ in parts}
                rest = [l for l in region.lines if id(l) not in taken]
                if rest:
                    out.append((Region(_bounds(rest), rest, parent=region, look=region.look), None))
            out += parts
        return out

    @staticmethod
    def _fit(book: Book, region: Region) -> float:
        return likeness(book.title, book.authors + tuple(name for _, name, _ in book.series), region.lines)

    @staticmethod
    def _labels(book: Book) -> set[tuple[str, str]]:
        """What this book could have in common with others."""
        return {("series", key) for key, _, _ in book.series} | {
            ("author", a) for a in book.authors[:2] if a.lower() not in ("anonymous", "various", "various authors")}

    def _agree(self, found):
        open_ = {}
        for i, (region, book) in enumerate(found):
            lines = [l for l in region.lines if not BLURB.search(l.text)]
            if (book is None and any(len(w) >= 4 and w.isalpha() for l in lines for w in words(l.text))
                    and not self._only_series(region, [b for _, b in found if b])):
                open_[i] = replace(region, lines=lines)
        if len(open_) < (1 if self.recalled else 2):
            return found
        # Every book each spine might be, going by its title alone.
        maybe: dict[int, list[Book]] = {}
        queries = {}
        for i, region in open_.items():
            solid = [w for l in sorted(region.lines, key=lambda l: -l.size) for w in words(l.text)
                     if len(w) >= 4 and w not in STOPWORDS and w.isalpha()][:4]
            # Any one readable word will do. Small words often stick: OFATHENA.
            solid += [m[1] for w in solid if (m := re.fullmatch(r"(?:ofthe|the|of)(\w{4,})", w))]
            if solid:
                queries[i] = f"title:({' OR '.join(dict.fromkeys(solid))})"
        answers = dict(zip(queries, self._all([partial(self.library._get, q=q, limit=100) for q in queries.values()])))
        for i, region in open_.items():
            docs = answers.get(i, [])
            books = [self.library._book(d, 0) for d in docs if d.get("title")] + list(self.recalled.values())
            maybe[i] = [b for b in books if self._fit(b, region) >= 0.8]

        texts = [words(l.text) for region, _ in found for l in region.lines]
        printed: dict[str, bool] = {}

        def name_seen(author: str) -> bool:
            """Whether an author's full name appears on some spine."""
            if author not in printed:
                name = words(author)
                printed[author] = len(name) >= 2 and any(len(t) >= 2 and _coverage(name, t) >= 0.9 for t in texts)
            return printed[author]

        out, spent = list(found), set()
        while True:
            # One vote per spine, however many versions of its title exist.
            ballots: dict[tuple, dict[int, tuple[float, str]]] = {}
            for i, books in maybe.items():
                if out[i][1] is None:
                    for b in books:
                        for label in self._labels(b) - spent:
                            vote = (self._fit(b, open_[i]), b.title)
                            ballots.setdefault(label, {})[i] = max(vote, ballots.get(label, {}).get(i, vote))
            for i, (_, b) in enumerate(out):
                for label in (self._labels(b) - spent) if b else ():
                    ballots.setdefault(label, {})[i] = (1.0, b.title)
            votes, before = {}, {}
            for label, ballot in ballots.items():
                same = {bare(t): t for _, t in ballot.values()}
                votes[label] = set(same.values())
                before[label] = sorted(t for k, t in self.past.get(label, {}).items() if k not in same)
            # Two titles from one series, or three by one author, are convincing.
            def strength(label, titles: int) -> int:
                n = titles + (label[0] == "series" or name_seen(label[1])) if titles >= 2 else 0
                return n if n >= 3 else 0

            # What this scene shows by itself goes ahead of anything that leans on memory.
            strong = {k: (strength(k, len(v)), strength(k, len(v) + len(before[k]))) for k, v in votes.items()}
            strong = {k: n for k, n in strong.items() if any(n)}
            if not strong:
                self._repeats(open_, out)
                return out
            label = max(strong, key=lambda k: (strong[k], k))
            spent.add(label)
            self._apply(label, sorted(votes[label]), before[label], strong[label][0] > 0, open_, out)

    def _repeats(self, open_, out) -> None:
        """The same word on several spines is probably the name of a series."""
        counts = Counter(w for i, region in open_.items() if out[i][1] is None
                         for w in {w for l in region.lines for w in words(l.text)} if len(w) >= 5 and w.isalpha())
        for word, n in counts.most_common(3):
            if n < 3:
                break
            found: dict[str, list[Book]] = {}
            weight: Counter = Counter()
            for d in self.library._get(q=f"series_name:({word})", limit=100):
                book = self.library._book(d, 0) if d.get("title") else None
                for key, name, _ in book.series if book else ():
                    if word in words(name):
                        found.setdefault(key, []).append(book)
                        weight[key] += d.get("edition_count", 0)
            if not weight:
                continue
            key = weight.most_common(1)[0][0]
            volumes = sorted(found[key], key=lambda b: self._position(b, key) or 999)
            name = next(nm for k, nm, _ in volumes[0].series if k == key)
            why = f'"{word}" is on {n} spines here, which fits the series {name}'
            for i, region in open_.items():
                seen = [w for l in region.lines for w in words(l.text)]
                if out[i][1] is not None or not any(fuzz.ratio(word, w) >= 80 for w in seen):
                    continue
                fit, book = max(((self._fit(b, region), b) for b in volumes), key=lambda t: t[0])
                if fit >= 0.7 and words(book.title) != words(name):
                    book = replace(book, confidence=round(0.75 * fit, 2), isbn=None, reason=f"partly matches the text; {why}")
                else:
                    book = replace(volumes[0], title=name, confidence=0.5, isbn=None, reason=why + "; volume not legible")
                out[i] = (out[i][0], book)

    def _apply(self, label, voters, before, enough, open_, out) -> None:
        """Compare everything unrecognised with one author's or series' books.

        `voters` are titles in this scene and `before` those from earlier scans;
        `enough` says whether the voters are convincing without the latter.
        """
        kind, value = label
        docs = self.library._get(**({"q": f"series_key:{value}"} if kind == "series" else {"author": value}), limit=100)
        books = [self.library._book(d, 0) for d in docs if d.get("title")]
        books = [b for b in books if label in self._labels(b)]
        name = value if kind == "author" else next((n for b in books for k, n, _ in b.series if k == value), "a series")
        for i, region in open_.items():
            if out[i][1] is not None:
                continue
            ranked = sorted(((self._fit(b, region), b) for b in books), key=lambda t: -t[0])
            if not ranked or ranked[0][0] < 0.7:
                continue
            fit, book = ranked[0]
            others = [v for v in voters if words(v) != words(book.title)][:3]
            why = f"{len(voters)} books here fit {name}" + (f" (also {', '.join(others)})" if others else "")
            if not enough:
                past = [t for t in before if bare(t) != bare(book.title)]
                why = f"fits {name}, like {', '.join(past[:3] or others)} from earlier scans"
                if fit >= 0.9 and identity(book) in self.recalled and len(past) + len(others) >= 2:
                    book = replace(book, confidence=0.8, isbn=None, basis=f"already seen in an earlier scan; {why}")
                else:
                    book = replace(book, confidence=round(0.75 * fit, 2), isbn=None,
                                   reason=f"partly matches the text; {why}")
            elif fit >= 0.9 and len(others) >= 2:
                book = replace(book, confidence=round(min(0.9, 0.6 + 0.05 * len(voters)), 2), isbn=None, basis=why)
            else:
                book = replace(book, confidence=round(0.75 * fit, 2), isbn=None, reason=f"partly matches the text; {why}")
            out[i] = (out[i][0], book)

    def _join(self, found):
        open_ = [r for r, b in found if b is None and r.lines and all(l.vertical for l in r.lines)]
        joined: dict[int, tuple[Region, Book] | None] = {}
        for i, a in enumerate(open_):
            if len(words(a.text)) > 5:
                continue  # already a full title; it had its chance
            for b in open_[i + 1:]:
                if id(a) in joined or id(b) in joined or self.library.requests >= self.stop_at - 25:
                    continue
                la, lb = max(a.lines, key=lambda l: len(l.text)), max(b.lines, key=lambda l: len(l.text))
                dx, dy = lb.centre[0] - la.centre[0], lb.centre[1] - la.centre[1]
                offset = abs(dx * la.direction[1] - dy * la.direction[0])
                if offset > 0.9 * (la.size + lb.size) or _overlap(a.box[1], a.box[3], b.box[1], b.box[3]) < 0.5:
                    continue
                both = Region(_bounds(a.lines + b.lines), a.lines + b.lines, parent=a, look=a.look)
                match = self.library.identify(both, tries=3)
                if match and match.confidence >= 0.8:
                    joined[id(a)], joined[id(b)] = (both, match), None
        out = []
        for region, book in found:
            if id(region) not in joined:
                out.append((region, book))
            elif joined[id(region)]:
                out.append(joined[id(region)])
        return out

    # -- guessing

    def _guess(self, found, blanks):
        sure = [(r, b) for r, b in found if b]
        taken = {b.key for _, b in sure}
        out = []
        for region, book in found:
            if book is None:
                near = self._neighbours(region, sure)
                legible = any(len(w) >= 4 and w.isalpha() for l in region.lines for w in words(l.text))
                # Not merely a patch of a book that is already known.
                apart = not any(_shared(region.box, r.box) > 0.3 for r, _ in sure)
                if legible:
                    book = self._from_volume(region, near, taken) or self._from_text(region, near, taken)
                    if book is None and self._only_series(region, near) and apart:
                        book = self._from_position(region, sure, taken)
                elif blanks and not region.isbn and apart:
                    book = self._from_position(region, sure, taken)
                if book:
                    taken.add(book.key)
            out.append((region, book))
        return out

    @staticmethod
    def _neighbours(region, sure) -> list[Book]:
        """The four closest confirmed books, leaving out the far side of the scene."""
        def gap(box):
            a = region.box
            return math.hypot(max(0, box[0] - a[2], a[0] - box[2]), max(0, box[1] - a[3], a[1] - box[3]))
        spread = np.array([r.box for r, _ in sure] + [region.box])
        reach = 0.6 * math.hypot(*(spread[:, 2:].max(0) - spread[:, :2].min(0)))
        close = sorted(((gap(r.box), i) for i, (r, _) in enumerate(sure)))
        return [sure[i][1] for g, i in close[:4] if g <= reach]

    def _related(self, book: Book) -> list[Book]:
        """Other books in the same series, then by the same author."""
        docs = []
        for key, _, _ in book.series[:2]:
            docs += self.library._get(q=f"series_key:{key}", limit=60)
        if book.authors:
            docs += self.library._get(author=book.authors[0], limit=60)
        return [self.library._book(d, 0) for d in docs if d.get("title")]

    @staticmethod
    def _topics(book: Book) -> set[str]:
        """Individual words from a book's subjects, minus uninformative ones."""
        dull = {"fiction", "general", "books", "book", "juvenile", "stories", "translations", "into", "english",
                "literature", "series", "york", "times", "bestseller", "other", "life", "form"}
        return {w for s in book.subjects for w in words(s) if len(w) >= 4 and w.isascii() and w.isalpha()} - dull

    @classmethod
    def _genre(cls, near: list[Book]) -> str:
        """Search filter for the topics these books have most in common."""
        counts = Counter(w for b in near for w in cls._topics(b))
        top = sorted(counts, key=lambda w: (-counts[w], w))[:6]
        return f" subject:({' OR '.join(top)})" if top else ""

    @classmethod
    def _link(cls, book: Book, near: list[Book]) -> tuple[float, str]:
        """How strongly a candidate belongs beside these books, and why."""
        for n in near:
            for key, name, _ in book.series:
                if any(key == k for k, _, _ in n.series):
                    return 0.3, f'same series as nearby "{n.title}" ({name})'
        for n in near:
            if n.authors and n.authors[0] in book.authors:
                return 0.25, f'same author as nearby "{n.title}"'
        for n in near:
            topics = sorted(cls._topics(book) & cls._topics(n))
            if len(topics) >= 2 or book.subjects & n.subjects:
                return 0.12, f'similar subject to nearby "{n.title}"' + (f" ({', '.join(topics[:4])})" if topics else "")
        return 0.0, ""

    def _recall_link(self, book: Book) -> tuple[float, str]:
        """Like _link, for earlier scans: worth less than a neighbour, more than a shared topic."""
        if identity(book) in self.recalled:
            return 0.2, "already seen in an earlier scan"
        for label in sorted(self._labels(book), reverse=True):  # series first
            titles = [t for k, t in self.past.get(label, {}).items() if k != bare(book.title)]
            if titles:
                return 0.2, f'same {label[0]} as "{titles[0]}" from an earlier scan'
        return 0.0, ""

    @staticmethod
    def _only_series(region, near) -> bool:
        """Whether the text is just a neighbour's series or author name."""
        seen = [w for l in region.lines for w in words(l.text)]
        return any(_coverage(seen, words(" ".join([*n.authors, *(name for _, name, _ in n.series)]))) >= 0.75
                   for n in near if n.series)

    def _from_volume(self, region, near, taken) -> Book | None:
        """A series (or its author) and a volume number say exactly which book."""
        seen = [w for l in region.lines for w in words(l.text)]
        numbers = {w.lstrip("0") for w in seen if re.fullmatch(r"\d{1,3}", w)} - {""}
        if len(numbers) != 1:
            return None
        number = numbers.pop()
        series = {}
        for n in near:
            for key, name, _ in n.series:
                if _coverage(words(name), seen) >= 0.75 or (n.authors and _coverage(words(n.authors[0])[-1:], seen) == 1):
                    series[key] = (name, f' (as is nearby "{n.title}")')
        if not series:  # nothing nearby to go on; the spine may name its own series
            for line in region.lines:
                ws = [w for w in words(line.text) if not w.isdigit()]
                if len([w for w in ws if len(w) >= 4 and w not in STOPWORDS]) < 2:
                    continue
                for d in self.library._get(q=f'series_name:"{" ".join(ws)}"'):
                    for key, name in zip(d.get("series_key", []), d.get("series_name", [])):
                        if _coverage(words(name), ws) >= 0.9:
                            series[key] = (name, "")
        for key, (name, where) in series.items():
            for d in self.library._get(q=f"series_key:{key}", limit=60):
                b = self.library._book(d, 0)
                if b.key not in taken and any(k == key and pos == number for k, _, pos in b.series):
                    return replace(b, confidence=0.75 if where else 0.65, isbn=None,
                                   reason=f"spine shows volume {number} of {name}{where}")
        return None

    def _from_text(self, region, near, taken) -> Book | None:
        region = replace(region, lines=[l for l in region.lines if not BLURB.search(l.text)])
        if not region.lines:
            return None
        seen = [w for l in region.lines for w in words(l.text)]
        for n in near:
            # A stray author or series name from the book next door.
            if _coverage(seen, words(" ".join([n.title, *n.authors, *(name for _, name, _ in n.series)]))) >= 0.75:
                return None
        pool = [b for n in near for b in self._related(n)] + list(self.recalled.values())
        # The least common words are usually the longest; one may be misread.
        longest = sorted({w for l in region.lines for w in words(l.text) if len(w) >= 5 and w.isalpha()},
                         key=lambda w: (-len(w), w))[:3]
        queries = OpenLibrary._queries(region.lines)[:3]  # already cached
        queries += [" ".join(longest[:2])] + longest[:1]
        genre = self._genre(near)
        if genre and not self._tired:
            # The start of a word survives cut-offs and run-together text.
            for w in longest[:2]:
                docs = self.library._get(q=f"{w[:5]}*{genre}", limit=40)
                if len(docs) == 40 and len(w) >= 9:  # too many to be sure it's among them
                    docs = docs + self.library._get(q=f"{w[:7]}*{genre}", limit=40)
                pool += [self.library._book(d, 0) for d in docs if d.get("title")]
        for q in dict.fromkeys(queries):
            if self._tired:
                break
            pool += [self.library._book(d, 0) for d in self.library._get(q=q) if d.get("title")]
        options = []
        for b in {b.key: b for b in pool}.values():
            text = likeness(shown_title(b.title, seen), b.authors, region.lines)
            link, why = max(self._link(b, near), self._recall_link(b), key=lambda l: l[0])
            # With no neighbour to back it up, one matching word is just chance.
            solid = [w for w in words(b.title) if len(w) >= 4 and w not in STOPWORDS]
            # A shared subject is weaker backing than a shared author or series.
            needed = 0.85 if not link else 0.55 if link >= 0.25 else 0.75
            if link < 0.25 and sum(map(len, seen)) < 6:
                continue
            if text < needed or (not link and len(solid) < 2):
                continue
            score = round(min(0.79, 0.55 * text + link), 2)
            options.append(replace(b, title=shown_title(b.title, seen), confidence=score, isbn=None,
                                   reason="partly matches the text" + (f"; {why}" if why else "")))
        options.sort(key=lambda b: -b.confidence)
        close = [b for b in options if b.confidence >= options[0].confidence - 0.08][:4]
        if len(close) < 2:
            return close[0] if close else None
        # Cover pictures are often of another edition, so colour only settles
        # near-ties: it moves a score by at most 0.05.
        ranked = []
        for b in close:
            match = alike(region.look, self.library.cover_look(b.cover))
            if match:
                b = replace(b, confidence=round(b.confidence + max(-0.05, min(0.05, (match - 0.81) / 2)), 2),
                            reason=b.reason + ("; cover colours are similar" if match >= 0.9 else ""))
            ranked.append(b)
        return max(ranked, key=lambda b: b.confidence)

    def _from_position(self, region, sure, taken) -> Book | None:
        """A book whose title cannot be read: use series order, a volume number,
        and whether it looks like the book beside it."""
        a = region.box
        across = (a[3] - a[1]) >= (a[2] - a[0])  # upright books have neighbours left and right
        lo, hi, s1, s2 = (0, 2, 1, 3) if across else (1, 3, 0, 2)
        thick, mid = a[hi] - a[lo], (a[lo] + a[hi]) / 2
        row = [(r, b) for r, b in sure if _overlap(a[s1], a[s2], r.box[s1], r.box[s2]) > 0.5]
        place = lambda r: (r.box[lo] + r.box[hi]) / 2
        left = sorted((x for x in row if place(x[0]) < mid), key=lambda x: -place(x[0]))
        right = sorted((x for x in row if place(x[0]) > mid), key=lambda x: place(x[0]))
        left = left if left and a[lo] - left[0][0].box[hi] < 3 * thick else []
        right = right if right and right[0][0].box[lo] - a[hi] < 3 * thick else []

        if left and right:
            p, n = left[0][1], right[0][1]
            for key, name, pos in p.series:
                other = self._position(n, key)
                if other is None or not pos.isdigit():
                    continue
                first, last = sorted((int(pos), other))
                missing = [m for v in range(first + 1, last) if (m := self._volume(p, key, v, taken))]
                if missing:
                    return replace(missing[0], confidence=round(0.6 / len(missing), 2), isbn=None,
                                   reason=f'title not legible; #{self._position(missing[0], key)} of {name} would fit '
                                          f'between "{p.title}" and "{n.title}"')
                return None

        # The nearest book on either side that touches this one and is as thick.
        beside = []
        for side, step in ((left, 1), (right, -1)):
            if side:
                r = side[0][0]
                gap = a[lo] - r.box[hi] if step == 1 else r.box[lo] - a[hi]
                if gap < 0.6 * thick and 0.5 < (r.box[hi] - r.box[lo]) / max(1, thick) < 2:
                    beside.append((side, step, alike(region.look, r.look)))
        beside.sort(key=lambda x: -x[2])

        numbers = {w for l in region.lines for w in words(l.text) if re.fullmatch(r"\d{1,2}", w)}
        for side, step, match in beside:
            near = side[0][1]
            for key, name, pos in near.series:
                if not pos.isdigit():
                    continue
                if len(numbers) == 1:
                    number = int(next(iter(numbers)))
                    book = self._volume(near, key, number, taken)
                    if book:
                        return replace(book, confidence=0.5, isbn=None,
                                       reason=f'spine shows only "{number}"; that volume of {name} would suit nearby "{near.title}"')
                    continue
                # Extend a run (#11, #12, ...) or a set with matching spines.
                run = len(side) > 1 and self._position(side[1][1], key) == int(pos) - step
                if across and (run or match >= LOOKALIKE):
                    book = self._volume(near, key, int(pos) + step, taken)
                    if book:
                        why = "continues the order of the books beside it" if run else "its colours match"
                        return replace(book, confidence=0.45 if run and match >= LOOKALIKE else 0.35, isbn=None,
                                       reason=f'title not legible; next to "{near.title}" ({name} #{pos}) and {why}')

        if left and right and left[0][1].authors[:1] == right[0][1].authors[:1] != ():
            p = left[0][1]
            rest = [b for b in self._related(p) if b.key not in taken and b.authors[:1] == p.authors[:1]]
            if rest:
                return replace(rest[0], confidence=0.15, isbn=None,
                               reason=f"title not legible; {p.authors[0]} is on both sides, and this is a well-known title")
        if beside and beside[0][2] >= LOOKALIKE and not numbers:
            near = beside[0][0][0][1]
            return replace(near, confidence=0.3, isbn=None,
                           reason=f'title not legible; same colours as "{near.title}" beside it, so perhaps another volume or copy')
        return None

    @staticmethod
    def _position(book: Book, key: str) -> int | None:
        return next((int(p) for k, _, p in book.series if k == key and p.isdigit()), None)

    def _volume(self, book: Book, key: str, number: int, taken: set[str]) -> Book | None:
        """Volume `number` of a series that `book` belongs to."""
        docs = self.library._get(q=f"series_key:{key}", limit=60)
        return next((b for b in (self.library._book(d, 0) for d in docs if d.get("title"))
                     if b.key not in taken and self._position(b, key) == number), None)


# -------------------------------------------------------------------- output

class Results:
    """Distinct books seen so far."""

    def __init__(self, path: Path | None, memory: Memory | None = None):
        self.path, self.memory = path, memory
        self.books: dict[tuple, dict] = {}

    def add(self, book: Book, source: str) -> None:
        if self.memory:
            self.memory.add(book)
        key = identity(book)
        old = self.books.get(key)
        if old and old["status"] == "identified" and book.reason:
            return
        upgraded = old and old["status"] == "guess" and not book.reason
        if old is None or upgraded:
            print(f"[{'guess ' if book.reason else ''}{book.confidence:.0%}] {book}" + (f"  ISBN {book.isbn}" if book.isbn else "")
                  + f"  <- {source}" + (f"\n    why: {book.reason or book.basis}" if book.reason or book.basis else ""), flush=True)
        elif old["confidence"] >= book.confidence:
            return
        backup = book.key.startswith(Hardcover.KEY)
        self.books[key] = {
            "status": "guess" if book.reason else "identified",
            "title": book.title, "authors": "; ".join(book.authors), "year": book.year,
            "isbn": book.isbn, "confidence": book.confidence,
            "source": old["source"] if old else source,
            "openlibrary": "" if backup else f"https://openlibrary.org{book.key}", "guess_reason": book.reason,
            "hardcover": f"https://hardcover.app/books/{book.key.removeprefix(Hardcover.KEY)}" if backup else ""}
        self.save()

    def save(self) -> None:
        if not self.path:
            return
        rows = list(self.books.values())
        tmp = self.path.with_name(self.path.name + ".part")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            if self.path.suffix.lower() == ".json":
                json.dump(rows, f, indent=2, ensure_ascii=False)
            else:
                w = csv.DictWriter(f, ["status", "title", "authors", "year", "isbn", "confidence", "source",
                                       "openlibrary", "guess_reason", "hardcover"])
                w.writeheader()
                w.writerows(rows)
        tmp.replace(self.path)


def annotate(image: np.ndarray, found: list[tuple[Region, Book | None]]) -> np.ndarray:
    out = image.copy()
    scale = max(0.5, max(out.shape[:2]) / 1800)
    thick = max(1, round(2 * scale))
    for region, book in sorted(found, key=lambda f: f[1] is not None):
        x1, y1, x2, y2 = map(int, region.box)
        colour = (150, 150, 150) if not book else (0, 130, 240) if book.reason else (60, 180, 60)
        if region.corners is None:
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        else:
            cv2.polylines(out, [np.round(region.corners).astype(int)], True, colour, thick, cv2.LINE_AA)
        if book:
            # OpenCV's built-in font is ASCII only.
            label = unicodedata.normalize("NFKD", book.title).encode("ascii", "ignore").decode()[:45] or "book"
            label += "?" if book.reason else ""
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, thick)
            if y2 - y1 > 1.3 * (x2 - x1) and tw > 1.5 * (x2 - x1):
                # Upright spine: write along it, so neighbours' labels don't collide.
                fit = min(1.0, (y2 - y1) / (tw + 4), (x2 - x1) / (th + base + 4))
                font, line = 0.6 * scale * fit, max(1, round(thick * fit))
                (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, line)
                tag = np.full((th + base + 2, tw + 4, 3), colour, np.uint8)
                cv2.putText(tag, label, (2, th + 1), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), line, cv2.LINE_AA)
                tag = cv2.rotate(tag, cv2.ROTATE_90_CLOCKWISE)
                top, left = max(0, y1), max(0, x1)
                tag = tag[:out.shape[0] - top, :out.shape[1] - left]
                out[top:top + tag.shape[0], left:left + tag.shape[1]] = tag
                continue
            x = max(0, min(x1, out.shape[1] - tw))
            y = max(th + base, y1)
            cv2.rectangle(out, (x, y - th - base), (x + tw, y), colour, -1)
            cv2.putText(out, label, (x, y - base // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale,
                        (255, 255, 255), thick, cv2.LINE_AA)
    return out


# ------------------------------------------------------------ still / file input

def small_photo(shape: tuple, name: str, count: int) -> str | None:
    """Advice for a crowded photo with too few pixels; a few large covers are fine."""
    h, w = shape[:2]
    if max(h, w) >= SMALL_PHOTO or count <= 5:
        return None
    advice = "use the original photo if you have it, or photograph fewer books at a time"
    if re.search(r"_1_\d{3}_[a-z]\.\w+$", name):  # what Apple Photos calls its reduced copies
        advice = ("the name suggests a reduced copy from Apple Photos, "
                  "so try File > Export > Export Unmodified Original there")
    return f"{name}: only {w}x{h} pixels, so small lettering may be misread; {advice}"


class App:
    def __init__(self, args):
        self.args = args
        self.reader = Reader()
        saved = SavedLookups(CACHE_DIR / "lookups.sqlite")
        email = os.environ.get("OPENLIBRARY_EMAIL", "").strip()
        if email and not re.fullmatch(r"[!-~]+@[!-~]+\.[!-~]+", email):
            log("Ignoring OPENLIBRARY_EMAIL, which is not an email address; lookups will be slower.")
            email = ""
        self.library = OpenLibrary(saved, email)
        token = os.environ.get("HARDCOVER_TOKEN", "").strip()
        if not token:
            log("Using Open Library only; set HARDCOVER_TOKEN to try Hardcover for books it lacks (see README).")
        memory = None if args.no_memory else Memory(CACHE_DIR / "library.json")
        if memory and memory.books:
            log(f"Remembering {len(memory.books)} book(s) from earlier scans.")
        self.second_look = SecondLook(self.library, not args.no_guess, memory,
                                      Hardcover(token, saved) if token else None)
        self.results = Results(args.output, memory)
        self.errors = 0
        self.written: set[Path] = set()

    def process(self, image: np.ndarray, source: str, detail: bool, still: bool = False) -> list[tuple[Region, Book | None]]:
        found = []
        regions = self.reader(image, detail)
        count = sum(1 for r in regions if r.lines or r.isbn)
        warning = small_photo(image.shape, source, count) if still else None
        if warning:
            log(warning)
        if count > 15:
            log(f"{source}: looking up {count} pieces of text; this may take a few minutes")
        # On a full shelf, books vouching for each other does more than persistence.
        tries = 6 if count <= 15 else 3
        lookups = self.library.together([partial(self.library.identify, region, tries=tries) for region in regions])
        for region, book in zip(regions, lookups):
            if isinstance(book, LookupFailed):
                self.errors += 1
                log(f"  lookup failed for \"{region.text}\": {book}")
                book = None
            if book:
                self.results.add(book, source)
            found.append((region, book))
        if count > 15:
            log(f"{source}: taking a second look at the {sum(b is None and bool(r.lines) for r, b in found)} unrecognised")
        try:
            found = self.second_look(found, image=image, zoom=self.reader.zoom)
        except LookupFailed as e:
            self.errors += 1
            log(f"  could not finish guessing: {e}")
        for region, book in found:
            if book:
                self.results.add(book, source)
            elif region.text and self.args.verbose:
                log(f"  no match ({source}): {region.text}")
        return found

    def image(self, image: np.ndarray, name: str) -> None:
        found = self.process(image, name, detail=True, still=True)
        if not any(b for _, b in found):
            log(f"{name}: no books identified ({len(found)} candidate(s), use -v for the text read)")
        if self.args.annotate:
            self.args.annotate.mkdir(parents=True, exist_ok=True)
            target = self.args.annotate / f"{Path(name).stem}_books.jpg"
            n = 2
            while target in self.written:
                target = target.with_name(f"{Path(name).stem}_books_{n}.jpg")
                n += 1
            self.written.add(target)
            if not cv2.imwrite(str(target), annotate(image, found)):
                raise RuntimeError(f"could not write {target}")

    def video_file(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, round(fps * self.args.interval))
        n = 0
        while cap.grab():
            if n % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    t = int(n / fps)
                    self.process(frame, f"{Path(path).name}@{t // 60}:{t % 60:02d}", self.args.detail)
            n += 1
        cap.release()
        if n == 0:
            raise RuntimeError(f"no readable frames in {path}")

    def live(self, source: int | str) -> None:
        Live(self, source).run()


# ---------------------------------------------------------------- live input

class Live:
    """Three threads keep video smooth: capture, reading (OCR), and lookups."""

    def __init__(self, app: App, source: int | str):
        self.app, self.source = app, source
        self.stop = threading.Event()
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.failure: str | None = None
        self.overlay: list[tuple[Region, Book | None]] = []
        self.known: list[dict] = []  # text seen so far and what it resolved to
        self.jobs: queue.Queue = queue.Queue()
        self.reviewed: set[frozenset] = set()  # scenes already given a second look

    def _capture(self) -> None:
        network = isinstance(self.source, str)
        opened_once, retries = False, 0
        while not self.stop.is_set():
            cap = cv2.VideoCapture(self.source)
            if isinstance(self.source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            while not self.stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                opened_once, retries = True, 0
                self.frame, self.frame_id = frame, self.frame_id + 1
            cap.release()
            retries += 1
            if self.stop.is_set():
                return
            if not network or not opened_once or retries > 5:
                self.failure = "video stream ended" if opened_once else (
                    f"cannot open {'stream' if network else 'camera'} {self.source}"
                    + ("" if network else " (on macOS, allow camera access for your terminal in "
                       "System Settings > Privacy & Security > Camera)"))
                self.stop.set()
                return
            log("Stream dropped, reconnecting...")
            self.stop.wait(min(10, 2 ** retries))

    def _recall(self, region: Region) -> dict | None:
        """Return what we know of this text, queueing a lookup the first time."""
        text = region.isbn or " ".join(words(region.text))
        if len(text) < 4:
            return None
        entry = next((k for k in self.known if k["text"] == text or
                      (not region.isbn and fuzz.token_sort_ratio(k["text"], text) >= 88)), None)
        if entry is None:
            entry = {"text": text, "seen": 0, "queued": False, "done": False, "book": None}
            self.known = self.known[-499:] + [entry]
        entry["seen"] += 1
        # Text must persist across two reads, which filters motion blur.
        if not entry["queued"] and (region.isbn or entry["seen"] >= 2):
            entry["queued"] = True
            self.jobs.put((entry, region))
        return entry

    def _review(self, scene: list[tuple[Region, dict | None]]) -> None:
        """Once everything steady in view is looked up, work on the rest."""
        scene = [(r, e) for r, e in scene if e and e["seen"] >= 2]
        if not scene or not all(e["done"] for _, e in scene):
            return
        if all(e["book"] and not e["book"].reason for _, e in scene):
            return
        key = frozenset(e["text"] for _, e in scene)
        if key not in self.reviewed:
            self.reviewed.add(key)
            self.jobs.put((None, scene))

    def _second_look(self, scene: list[tuple[Region, dict]]) -> None:
        entries = {id(r): e for r, e in scene}
        found = [(r, e["book"] if e["book"] and not e["book"].reason else None) for r, e in scene]
        for region, book in self.app.second_look(found, blanks=False):
            if not book:
                continue
            while id(region) not in entries and region.parent:
                region = region.parent
            entry = entries.get(id(region))
            if entry and (entry["book"] is None or entry["book"].reason):
                entry["book"] = book
            self.app.results.add(book, f"live {time.strftime('%H:%M:%S')}")

    def _read(self) -> None:
        done = 0
        while not self.stop.is_set():
            if self.frame is None or self.frame_id == done:
                self.stop.wait(0.02)
                continue
            frame, done = self.frame, self.frame_id
            started = time.monotonic()
            scene = [(r, self._recall(r)) for r in self.app.reader(frame, self.app.args.detail)]
            self.overlay = [(r, e["book"] if e else None) for r, e in scene]
            self._review(scene)
            self.stop.wait(max(0.0, self.app.args.interval - (time.monotonic() - started)))

    def _lookup(self) -> None:
        while not self.stop.is_set():
            try:
                entry, region = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if entry is None:  # `region` is a whole scene here
                    self._second_look(region)
                    continue
                entry["book"] = self.app.library.identify(region)
                entry["done"] = True
            except LookupFailed as e:
                log(f"Open Library unavailable, will retry: {e}")
                if entry is None:
                    self.reviewed.clear()
                else:
                    entry["queued"] = False
                continue
            if entry["book"]:
                self.app.results.add(entry["book"], f"live {time.strftime('%H:%M:%S')}")
            elif self.app.args.verbose:
                log(f"  no match: {region.text}")

    def _guard(self, fn) -> None:
        try:
            fn()
        except Exception as e:  # a dead worker must not leave a frozen window
            self.failure = f"{type(e).__name__}: {e}"
            self.stop.set()

    def run(self) -> None:
        threads = [threading.Thread(target=self._guard, args=(f,), daemon=True)
                   for f in (self._capture, self._read, self._lookup)]
        for t in threads:
            t.start()
        show = not self.app.args.no_window
        log("Watching. " + ("Press q in the window to quit." if show else "Press Ctrl+C to quit."))
        try:
            while not self.stop.is_set():
                if show and self.frame is not None:
                    cv2.imshow("bookspotter", annotate(self.frame, self.overlay))
                    if cv2.waitKey(15) & 0xFF in (ord("q"), 27):
                        break
                else:
                    self.stop.wait(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop.set()
            deadline = time.monotonic() + 3
            for t in threads:
                t.join(timeout=max(0.0, deadline - time.monotonic()))
            if show:
                cv2.destroyAllWindows()
        if self.failure:
            raise RuntimeError(self.failure)


# ----------------------------------------------------------------------- CLI

def load_heic(data: bytes, source: str) -> np.ndarray:
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener
    register_heif_opener()
    try:
        with Image.open(io.BytesIO(data)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")  # turn the right way up
    except (OSError, ValueError, SyntaxError) as e:
        raise RuntimeError(f"not a readable image: {source}") from e
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def load_image(source: str) -> np.ndarray:
    if "://" in source:
        resp = requests.get(source, timeout=30, headers={"User-Agent": "bookspotter/1.0"})
        resp.raise_for_status()
        data = resp.content
    else:
        data = Path(source).read_bytes()
    if data[4:8] == b"ftyp":  # HEIC/HEIF, the iPhone default; OpenCV can't read it
        return load_heic(data, source)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise RuntimeError(f"not a readable image: {source}")
    return image


def run_source(app: App, source: str) -> None:
    if source.isdigit():
        return app.live(int(source))
    if "://" in source:
        path = urlparse(source).path
        if Path(path).suffix.lower() in IMAGE_EXTS:
            return app.image(load_image(source), Path(path).name)
        return app.live(source)
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise RuntimeError(f"no images in {path}")
        for p in files:
            try:
                app.image(load_image(str(p)), p.name)
            except (RuntimeError, OSError) as e:
                app.errors += 1
                log(f"error: {e}")
        return None
    if not path.exists():
        raise RuntimeError(f"no such file: {source}")
    if path.suffix.lower() in IMAGE_EXTS:
        return app.image(load_image(str(path)), path.name)
    return app.video_file(str(path))


def main() -> int:
    p = argparse.ArgumentParser(description="Identify books in images or live video.")
    p.add_argument("sources", nargs="*", default=["0"], metavar="SOURCE",
                   help="image, folder of images, video file, stream URL (rtsp/http), or camera number (default: 0)")
    p.add_argument("-o", "--output", type=Path, help="save the books found to a .csv or .json file")
    p.add_argument("-a", "--annotate", type=Path, metavar="DIR", help="save images with the books outlined")
    p.add_argument("--interval", type=float, default=0.5, help="seconds between analysed video frames (default: 0.5)")
    p.add_argument("--detail", action="store_true",
                   help="read video frames in enlarged tiles too, for crowded shelves (slower; images always do this)")
    p.add_argument("--no-guess", action="store_true", help="only report confirmed books")
    p.add_argument("--no-memory", action="store_true",
                   help="don't use or add to the books remembered from earlier scans (for shelves that aren't yours)")
    p.add_argument("--no-window", action="store_true", help="don't open a preview window for live video")
    p.add_argument("-v", "--verbose", action="store_true", help="also show text that matched no book")
    args = p.parse_args()
    if args.output and args.output.suffix.lower() not in (".csv", ".json"):
        p.error("--output must end in .csv or .json")
    if args.interval < 0:
        p.error("--interval cannot be negative")

    app = None
    try:
        app = App(args)
        for source in args.sources:
            try:
                run_source(app, source)
            except (RuntimeError, OSError) as e:
                app.errors += 1
                log(f"error: {e}")
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError) as e:
        log(f"error: {e}")
        return 1
    finally:
        if app:
            app.library.stopped = True
    app.results.save()
    guesses = sum(b["status"] == "guess" for b in app.results.books.values())
    log(f"{len(app.results.books) - guesses} book(s) identified" + (f", {guesses} guessed." if guesses else "."))
    return 1 if app.errors else 0


if __name__ == "__main__":
    sys.exit(main())
