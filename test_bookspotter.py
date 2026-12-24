"""Offline tests: python -m unittest"""
import csv
import math
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from bookspotter import (GENERAL_CUTS, TRAINED_CUTS, App, BookDetector, Hardcover, Line, LookupFailed, Memory, OpenLibrary, Reader, Region, Results, SavedLookups, SecondLook, small_photo, alike, colours, combine_boxes, fit_outlines, group_lines, join_letters, likeness, merge_lines, score_match, split_sets,
                         valid_isbn)


def line(text, x, y, w, h):
    return Line.from_quad(text, [(x, y), (x + w, y), (x + w, y + h), (x, y + h)])


def leaning(text, cx, cy, length, size, degrees):
    """Sideways text whose reading direction is `degrees` from horizontal."""
    a = math.radians(degrees)
    ux, uy = math.cos(a) * length / 2, math.sin(a) * length / 2
    vx, vy = math.sin(a) * size / 2, -math.cos(a) * size / 2
    return Line.from_quad(text, [(cx - ux - vx, cy - uy - vy), (cx - ux + vx, cy - uy + vy),
                                 (cx + ux + vx, cy + uy + vy), (cx + ux - vx, cy + uy - vy)])


class FakeLibrary(OpenLibrary):
    def __init__(self, docs):
        super().__init__()
        self.docs = docs

    def _get(self, **params):
        if "author" in params:
            return [d for d in self.docs if params["author"] in d["author_name"]]
        return self.docs


def doc(title, author):
    return {"key": "/works/" + title, "title": title, "author_name": [author], "edition_count": 1}


class Grouping(unittest.TestCase):
    def texts(self, lines, boxes=()):
        return sorted(sorted(l.text for l in r.lines) for r in group_lines(lines, list(boxes)) if r.lines)

    def test_adjacent_upright_spines_are_split(self):
        lines = [line("DUNE", 10, 10, 30, 100), line("HERBERT", 10, 150, 30, 120),
                 line("EMMA", 60, 10, 30, 100), line("AUSTEN", 60, 150, 30, 120)]
        want = [["AUSTEN", "EMMA"], ["DUNE", "HERBERT"]]
        self.assertEqual(self.texts(lines, [(0, 0, 100, 300)]), want)  # one box for both
        self.assertEqual(self.texts(lines), want)                      # nothing detected

    def test_leaning_spines_are_split(self):
        # Two parallel spines at 75 degrees whose upright boxes overlap.
        a = math.radians(75)
        lines = []
        for x, title, author in ((100, "DUNE", "HERBERT"), (150, "EMMA", "AUSTEN")):
            lines += [leaning(title, x, 100, 120, 30, 75),
                      leaning(author, x + 160 * math.cos(a), 100 + 160 * math.sin(a), 120, 30, 75)]
        self.assertEqual(self.texts(lines, [(0, 0, 300, 350)]), [["AUSTEN", "EMMA"], ["DUNE", "HERBERT"]])

    def test_leaning_text_keeps_the_box_round_its_book(self):
        box = (95, 20, 175, 420)
        regions = group_lines([leaning("BEYONDERS", 120, 120, 200, 30, 82)], [box])
        self.assertEqual([r.box for r in regions], [box])

    def test_cover_text_stays_together(self):
        lines = [line("DUNE", 50, 50, 200, 60), line("FRANK HERBERT", 50, 400, 200, 30)]
        self.assertEqual(self.texts(lines, [(0, 0, 300, 500)]), [["DUNE", "FRANK HERBERT"]])

    def test_undetected_cover_with_distant_author(self):
        lines = [line("HOBBIT", 317, 86, 359, 104), line("J.R.R. TOLKIEN", 305, 546, 399, 66)]
        self.assertEqual(self.texts(lines), [["HOBBIT", "J.R.R. TOLKIEN"]])

    def test_text_on_the_edge_of_a_cover_is_kept(self):
        cover = [line("PAINTER", 170, 60, 140, 50), line("BRANDON", 150, 420, 180, 45)]
        surname, below = line("SANDERSON", 130, 465, 220, 48), line("SOMETHING ELSE", 130, 600, 220, 48)
        self.assertEqual(self.texts(cover + [surname, below], [(0, 0, 360, 482)]),
                         [["BRANDON", "PAINTER", "SANDERSON"], ["SOMETHING ELSE"]])

    def test_text_on_the_edge_of_a_spine_is_not_taken(self):
        lines = [line("DUNE HERBERT", 10, 10, 30, 200), line("OTHER", 0, 294, 50, 20)]
        self.assertEqual(self.texts(lines, [(0, 0, 50, 300)]), [["DUNE HERBERT"], ["OTHER"]])

    def test_stacked_letters_become_words(self):
        def column(word, x, y, size):
            return [(c, np.array([(x, y + i * size * 1.4), (x + size, y + i * size * 1.4),
                                  (x + size, y + i * size * 1.4 + size), (x, y + i * size * 1.4 + size)], float))
                    for i, c in enumerate(word)]
        pieces = column("DUNE", 10, 0, 40) + column("EMMA", 100, 0, 40) + column("AUSTEN", 105, 270, 22)
        self.assertEqual(sorted(l.text for l in join_letters(pieces)), ["AUSTEN", "DUNE", "EMMA"])
        self.assertEqual(join_letters(column("1234", 10, 0, 40)), [])  # volume numbers in a stack


class CombiningBoxes(unittest.TestCase):
    PHOTO = (0, 0, 1000, 1000)

    def combine(self, *views, lines=()):
        return [tuple(round(v) for v in b) for b in
                combine_boxes([(view, np.array(finds, float).reshape(-1, 5)) for view, finds in views], lines)]

    def twice(self, *finds, lines=()):
        """What is kept when two views agree on everything."""
        return sorted(self.combine((self.PHOTO, finds), (self.PHOTO, finds), lines=lines))

    def test_views_of_one_book_are_averaged_towards_the_surest(self):
        got = self.combine((self.PHOTO, [(100, 100, 140, 400, 0.2)]), ((0, 0, 500, 500), [(104, 100, 144, 400, 0.6)]))
        self.assertEqual(got, [(103, 100, 143, 400)])

    def test_box_round_several_books_is_dropped(self):
        spines = [(x, 100, x + 40, 400, 0.5) for x in (100, 140, 180)]
        self.assertEqual(self.combine((self.PHOTO, [(95, 95, 225, 405, 0.4), *spines])),
                         [s[:4] for s in spines])

    def test_cover_wins_over_less_likely_pieces_of_its_picture(self):
        pieces = [(x, 110, x + 60, 380, 0.4) for x in (110, 200, 300)]
        title = line("YUMI", 115, 150, 50, 20)  # text in a piece doesn't put it first
        self.assertEqual(self.combine((self.PHOTO, [(100, 100, 400, 550, 0.42), *pieces]), lines=[title]),
                         [(100, 100, 400, 550)])

    def test_least_scores_depend_on_the_detector(self):
        found = np.array([(100, 100, 140, 400, 0.3)], float)
        self.assertEqual(len(combine_boxes([(self.PHOTO, found)], [], GENERAL_CUTS)), 1)
        self.assertEqual(len(combine_boxes([(self.PHOTO, found)], [], TRAINED_CUTS)), 0)

    def test_find_that_other_views_missed_needs_to_be_strong(self):
        tiles = [((0, 0, 500, 500), []), ((0, 0, 400, 500), [])]
        self.assertEqual(self.combine((self.PHOTO, [(100, 100, 140, 400, 0.3)]), *tiles), [])
        self.assertEqual(len(self.combine((self.PHOTO, [(100, 100, 140, 400, 0.9)]), *tiles)), 1)

    def test_views_that_could_not_see_the_book_do_not_count_against_it(self):
        elsewhere = [((500, 0, 1000, 500), []), ((0, 500, 500, 1000), [])]
        self.assertEqual(len(self.combine((self.PHOTO, [(100, 100, 140, 400, 0.3)]), *elsewhere)), 1)

    def test_tile_holding_part_of_a_cover_does_not_shrink_it(self):
        got = self.combine((self.PHOTO, [(100, 100, 500, 700, 0.5)]), ((0, 200, 600, 800), [(100, 210, 500, 700, 0.9)]))
        self.assertEqual(got, [(100, 100, 500, 700)])

    def test_piece_of_a_book_is_dropped(self):
        self.assertEqual(self.combine((self.PHOTO, [(100, 100, 140, 400, 0.8), (102, 250, 138, 400, 0.4)])),
                         [(100, 100, 140, 400)])

    def test_books_in_a_row_vouch_for_faint_ones_between_and_beyond(self):
        row = [(100, 100, 140, 400, 0.6), (140, 110, 180, 402, 0.06), (180, 100, 220, 401, 0.06)]
        self.assertEqual(self.twice(*row), [b[:4] for b in row])

    def test_books_in_a_pile_vouch_for_faint_ones(self):
        pile = [(100, 100, 400, 140, 0.6), (102, 140, 380, 175, 0.06)]
        self.assertEqual(self.twice(*pile), [b[:4] for b in pile])

    def test_faint_finds_out_of_line_are_dropped(self):
        book = (100, 100, 140, 400, 0.6)
        for other in ((140, 180, 180, 480, 0.06),   # stands lower than the shelf
                      (300, 100, 340, 400, 0.06),   # too far away
                      (140, 300, 180, 400, 0.06)):  # much shorter
            self.assertEqual(self.twice(book, other), [book[:4]])

    def test_faint_finds_cannot_vouch_for_each_other(self):
        self.assertEqual(self.twice(*[(x, 100, x + 20, 200, 0.08) for x in range(100, 200, 20)]), [])  # a wall vent

    def test_faint_find_does_not_push_out_a_book(self):
        row = [(100, 100, 140, 400, 0.6), (140, 100, 200, 400, 0.4)]
        self.assertEqual(self.twice(*row, (125, 100, 165, 400, 0.11)), [b[:4] for b in row])

    def test_weak_box_on_its_own_needs_text(self):
        box = (100, 100, 140, 400, 0.15)
        self.assertEqual(self.twice(box), [])
        self.assertEqual(self.twice(box, lines=[line("DUNE", 105, 150, 30, 120)]), [box[:4]])
        self.assertEqual(self.twice(box, lines=[line("DUNE", 60, 150, 120, 30)]), [])  # runs off the box

    def test_nothing_found(self):
        self.assertEqual(self.combine((self.PHOTO, [])), [])


class ChoosingTheDetector(unittest.TestCase):
    def load(self, trained: Path):
        with (mock.patch("onnxruntime.InferenceSession") as session, mock.patch("bookspotter.TRAINED_MODEL", trained),
              mock.patch.object(BookDetector, "_general_model", return_value=Path("general.onnx"))):
            return BookDetector().cuts, session.call_args[0][0]

    def test_trained_detector_is_used_if_it_is_there(self):
        self.assertEqual(self.load(Path(__file__)), (TRAINED_CUTS, __file__))

    def test_general_detector_is_the_fallback(self):
        self.assertEqual(self.load(Path("missing.onnx")), (GENERAL_CUTS, "general.onnx"))


class Scales(unittest.TestCase):
    def tiles(self, height, width, detail=True):
        reader, sizes = Reader.__new__(Reader), []
        look = lambda tile: sizes.append(max(tile.shape[:2])) or np.zeros((0, 5))
        reader.detect = mock.Mock(side_effect=look, cuts=GENERAL_CUTS)
        reader._find(np.zeros((height, width, 3), np.uint8), detail, [])
        return set(sizes)

    def test_finest_tiles_are_only_for_photos_with_the_detail(self):
        self.assertEqual(self.tiles(4032, 3024), {4032, 2016, 1344, 1008, 672})
        self.assertEqual(self.tiles(1200, 900), {1200, 600, 400, 300})
        self.assertEqual(self.tiles(4032, 3024, detail=False), {4032})


class SharedArtwork(unittest.TestCase):
    """A set of six books, x = 100 to 580, whose lettering runs across them."""

    def setUp(self):
        rng = np.random.default_rng(1)
        self.image = np.full((600, 700, 3), 30, np.uint8)
        self.image[100:500, 100:580] = cv2.resize(rng.integers(90, 250, (10, 12, 3), np.uint8), (480, 400))
        for x in range(180, 580, 80):
            self.image[100:500, x - 1:x + 2] = 10
        self.titles = [line(f"TITLE {i}", 110 + 80 * i, 470, 60, 15) for i in range(6)]
        self.across = line("THE GREAT SAGA", 140, 200, 400, 80)

    def test_set_is_parted_at_its_grooves(self):
        lines, boxes = split_sets(self.image, self.titles + [self.across], [(90, 90, 590, 510)])
        self.assertEqual(lines, self.titles)  # shared lettering is on no single book
        want = [(100 + 80 * i, 100, 180 + 80 * i, 500) for i in range(6)]
        np.testing.assert_allclose(sorted(boxes), want, atol=5)

    def test_title_that_was_not_read_still_leaves_its_book(self):
        titles = self.titles[:2] + self.titles[3:]
        _, boxes = split_sets(self.image, titles + [self.across], [])
        self.assertEqual(len(boxes), 6)

    def test_books_already_found_are_left_alone(self):
        found = [(98 + 80 * i, 105, 181 + 80 * i, 495) for i in range(6)]
        self.assertEqual(split_sets(self.image, self.titles, found), (self.titles, found))

    def test_no_grooves_no_split(self):
        image = np.full_like(self.image, 200)
        lines = self.titles + [self.across]
        self.assertEqual(split_sets(image, lines, [(90, 90, 590, 510)]), (lines, [(90, 90, 590, 510)]))


class FittingOutlines(unittest.TestCase):
    def fit(self, image, *regions):
        fit_outlines(image, list(regions))
        return regions

    def close(self, got, want, within):
        np.testing.assert_allclose(np.array(got, float), np.array(want, float), atol=within)

    def test_cut_off_tilted_cover_is_followed_on_all_sides(self):
        book = np.array([(100, 110), (398, 100), (410, 540), (112, 550)])
        image = np.full((700, 550, 3), 200, np.uint8)
        cv2.fillPoly(image, [book], (60, 40, 30))
        region, = self.fit(image, Region((95, 95, 415, 500)))  # misses the bottom
        self.close(region.corners, book, 5)
        self.close(region.box, (100, 100, 410, 550), 5)

    def test_neighbours_share_a_boundary(self):
        image = np.full((500, 300, 3), 128, np.uint8)
        a, b = self.fit(image, Region((50, 50, 104, 400)), Region((96, 60, 150, 400)))
        self.assertEqual((a.box[2], b.box[0]), (100, 100))
        self.close(a.box, (50, 50, 100, 400), 0.01)  # nothing to snap to elsewhere

    def test_spine_end_moves_to_the_edge_but_not_to_the_shelf(self):
        image = np.full((600, 300, 3), 200, np.uint8)
        image[100:500, 50:100] = 40
        image[40:44] = 0  # a shelf above
        region, = self.fit(image, Region((50, 110, 100, 495)))
        self.close(region.box, (50, 100, 100, 500), 3)

    def test_spine_leans_with_its_text(self):
        image = np.full((500, 300, 3), 128, np.uint8)
        text = leaning("BEYONDERS", 110, 100, 200, 25, 80)
        region, = self.fit(image, Region((80, 50, 140, 400), [text]))
        (top, _), (bottom, _) = region.corners[0], region.corners[3]
        self.close(bottom - top, -350 / math.tan(math.radians(100)), 1)
        self.close(region.box, (80, 50, 140, 400), 0.01)

    def test_no_regions(self):
        self.fit(np.zeros((50, 50, 3), np.uint8))


class Matching(unittest.TestCase):
    def test_tolerates_ocr_slips_and_missing_spaces(self):
        lines = [line("THEHOBB1T", 0, 0, 300, 60), line("J.R.R. TOLKEIN", 0, 100, 300, 30)]
        self.assertGreater(score_match("The Hobbit", ["J.R.R. Tolkien"], lines), 0.8)

    def test_short_title_needs_author(self):
        lines = [line("what is it about", 0, 0, 300, 40)]
        self.assertEqual(score_match("It", ["Stephen King"], lines), 0)

    def test_namesake_author_rejected(self):
        lines = [line("Dr. Bijay Kant", 0, 0, 200, 30), line("Political History of North India", 0, 50, 400, 30)]
        title = "Political History of Mid-North India"
        self.assertEqual(score_match(title, ["Shashi Kant"], lines), 0)
        self.assertGreater(score_match(title, ["B. Kant"], lines), 0.8)

    def test_volume_number_is_not_invented(self):
        lib = FakeLibrary([doc("A Centaur's Life Vol. 1", "Kei Murayama")])
        spine = lambda *t: Region((0, 0, 1, 1), [line(x, 0, 40 * i, 300, 30) for i, x in enumerate(t)])
        self.assertEqual(lib.identify(spine("A Centaur's Life")).title, "A Centaur's Life")
        self.assertEqual(lib.identify(spine("A Centaur's Life", "1 Murayama")).title, "A Centaur's Life Vol. 1")

    def test_unrelated_book_rejected(self):
        self.assertEqual(score_match("Emma", ["Jane Austen"], [line("DUNE", 0, 0, 100, 40)]), 0)

    def test_author_name_alone_is_not_a_biography(self):
        docs = [doc("Ernst Jünger", "Yves de Smet"), doc("Eumeswil", "Ernst Jünger")]
        region = Region((0, 0, 1, 1), [line("Ernst Jünger", 0, 0, 200, 40)])
        self.assertIsNone(FakeLibrary(docs).identify(region))

    def test_isbn_checksum(self):
        self.assertTrue(valid_isbn("9780441172719"))
        self.assertFalse(valid_isbn("9780441172718"))
        self.assertFalse(valid_isbn("4006381333931"))  # valid EAN, not a book


class Guessing(unittest.TestCase):
    """Three volumes on a shelf; the middle one is unrecognised."""

    def setUp(self):
        self.docs = [{**doc(t, "Lemony Snicket"), "series_key": ["S"], "series_name": ["Unfortunate Events"],
                      "series_position": [str(n)]}
                     for n, t in ((9, "The Carnivorous Carnival"), (10, "The Slippery Slope"), (11, "The Grim Grotto"),
                                  (12, "The Penultimate Peril"))]
        self.lib = FakeLibrary(self.docs)

    def shelf(self, middle, right=2):
        left, right = self.lib._book(self.docs[1], 0.9), self.lib._book(self.docs[right], 0.9)
        found = [(Region((0, 0, 40, 300)), left), (Region((50, 0, 90, 300), middle), None),
                 (Region((100, 0, 140, 300)), right)]
        return SecondLook(self.lib)(found)[1][1]

    def test_blank_spine_fills_series_gap(self):
        guess = self.shelf([], right=3)
        self.assertEqual(guess.title, "The Grim Grotto")
        self.assertIn("#11", guess.reason)

    def test_blank_spine_without_gap_is_not_guessed(self):
        self.assertIsNone(self.shelf([], right=2))

    def test_partial_text_uses_neighbours(self):
        guess = self.shelf([line("PENULTIM", 55, 20, 30, 200)])
        self.assertEqual(guess.title, "The Penultimate Peril")
        self.assertIn("same series", guess.reason or guess.basis)

    def paint(self, *bgr):
        return colours(np.full((50, 20, 3), bgr, np.uint8))

    def row(self, *books, blank):
        """Upright books side by side; None marks the unknown one."""
        found = []
        for i, item in enumerate(books):
            box = (50 * i, 0, 50 * i + 45, 300)
            if item is None:
                found.append((Region(box, blank[0], look=blank[1]), None))
            else:
                n, look = item
                found.append((Region(box, look=look), self.lib._book(self.docs[n], 0.9)))
        return next(b for (r, b), item in zip(SecondLook(self.lib)(found), books) if item is None)

    def test_colours(self):
        # Flat swatches are the hardest case: real spines have a spread of shades.
        self.assertGreater(alike(self.paint(30, 30, 200), self.paint(35, 35, 180)), 0.5)
        self.assertLess(alike(self.paint(30, 30, 200), self.paint(200, 60, 30)), 0.3)

    def test_series_and_number_pick_the_volume(self):
        guess = self.shelf([line("Unfortunate Events", 55, 20, 30, 150), line("12", 55, 200, 30, 30)])
        self.assertEqual(guess.title, "The Penultimate Peril")

    def test_series_name_alone_uses_position(self):
        blue = self.paint(200, 60, 30)
        text = [line("Unfortunate Events", 105, 20, 30, 200)]
        self.assertEqual(self.row((1, blue), (2, blue), None, blank=(text, blue)).title, "The Penultimate Peril")

    def test_matching_colours_suggest_next_volume(self):
        red, blue = self.paint(30, 30, 200), self.paint(200, 60, 30)
        self.assertEqual(self.row((2, red), None, blank=([], red)).title, "The Penultimate Peril")
        self.assertEqual(self.row(None, (2, red), blank=([], red)).title, "The Slippery Slope")
        self.assertIsNone(self.row((2, red), None, blank=([], blue)))

    def test_run_of_volumes_is_continued(self):
        red, blue = self.paint(30, 30, 200), self.paint(200, 60, 30)
        self.assertEqual(self.row((1, red), (2, red), None, blank=([], blue)).title, "The Penultimate Peril")

    def test_likeness_of_damaged_words(self):
        like = lambda title, text: likeness(title, (), [line(text, 0, 0, 200, 30)])
        self.assertGreater(like("Golden Kamuy", "GOLDENKAMUY*"), 0.8)
        self.assertGreater(like("Mayangnokcha, the pathfinder", "MAYANGNOKCH The Pathfind"), 0.8)
        self.assertGreater(like("Vidyasagar", "Bo.k of Vidyasagar"), 0.8)
        self.assertLess(like("I am Vidya", "Bo.k of Vidyasagar"), 0.7)

    def test_contradicting_text_is_not_guessed(self):
        self.assertIsNone(self.shelf([line("COOKING PASTA", 55, 20, 30, 200)]))

    def test_repeat_readings_keep_the_fullest(self):
        full, part = line("CYBER CRIME", 10, 10, 30, 200), line("CRIME", 11, 100, 29, 110)
        self.assertEqual([l.text for l in merge_lines([(part, 0.99), (full, 0.95)])], ["CYBER CRIME"])

    def test_small_label_does_not_hide_title(self):
        title, label = line("HOBBIT", 317, 86, 359, 104), line("31143010068998", 577, 85, 102, 20)
        self.assertEqual(len(merge_lines([(title, 0.99), (label, 0.99)])), 2)

    def test_blurb_is_not_a_title(self):
        region = Region((0, 0, 1, 1), [line("NOW A MAJOR MOTION PICTURE", 0, 0, 400, 30)])
        self.assertIsNone(FakeLibrary([doc("Now a Major Motion Picture", "Cori McCarthy")]).identify(region))


class ShelfLibrary(FakeLibrary):
    """Answers title:, series_key: and author searches from a fixed list."""

    def _get(self, **params):
        q = params.get("q", "")
        if "author" in params:
            return [d for d in self.docs if params["author"] in d["author_name"]]
        if q.startswith("series_key:"):
            return [d for d in self.docs if q[11:] in d.get("series_key", [])]
        if q.startswith("title:"):
            wanted = q[7:-1].lower().split(" or ")
            return [d for d in self.docs if any(w in d["title"].lower() for w in wanted)]
        return []


class MutualSupport(unittest.TestCase):
    def shelf(self, docs, *texts):
        found = [(Region((50 * i, 0, 50 * i + 40, 300), [line(t, 50 * i, 10, 30, 200)]), None)
                 for i, t in enumerate(texts)]
        return [b for _, b in SecondLook(ShelfLibrary(docs))(found)]

    def test_one_word_titles_by_one_author_confirm_each_other(self):
        docs = [doc(t, "Will Wight") for t in ("Unsouled", "Blackflame", "Skysworn", "Ghostwater", "Reaper")]
        docs += [doc("Reaper", "Someone Else"), doc("Blackflame", "Another Person")]
        books = self.shelf(docs, "UNSOULED", "BLACKFLAME", "SKYSWORN", "REAPER", "CHOSTWATER")
        self.assertEqual([b.authors[0] for b in books], ["Will Wight"] * 5)
        self.assertEqual([bool(b.reason) for b in books[:4]], [False] * 4)  # confirmed
        self.assertEqual(books[4].title, "Ghostwater")  # misread, found on the author's list

    def test_unrelated_one_word_titles_stay_unconfirmed(self):
        docs = [doc("Reaper", "A Person"), doc("Calamity", "B Person"), doc("Hunter", "C Person")]
        books = self.shelf(docs, "REAPER", "CALAMITY", "HUNTER")
        self.assertFalse([b for b in books if b and not b.reason])

    def reinforced(self, gap=50, titles=("Alpha", "Beta", "Gamma"), reason="partly matches the text"):
        lib = FakeLibrary([])
        found = [(Region((gap * i, 0, gap * i + 40, 300)), replace(lib._book(
            {**doc(t, "A Writer"), "series_key": ["S"], "series_name": ["Greek"], "series_position": [str(i + 1)]}, 0.67),
            reason=reason)) for i, t in enumerate(titles)]
        return [b for _, b in SecondLook(lib)._reinforce(found)]

    def test_adjacent_series_guesses_strengthen_each_other(self):
        self.assertEqual([(b.reason, b.confidence) for b in self.reinforced()], [("", 0.86)] * 3)

    def test_scattered_or_circular_guesses_do_not(self):
        self.assertEqual([b.confidence for b in self.reinforced(gap=500)], [0.67] * 3)
        self.assertEqual([b.confidence for b in self.reinforced(titles=("Alpha",) * 3)], [0.67] * 3)
        self.assertEqual([b.confidence for b in self.reinforced(reason="title not legible")], [0.67] * 3)

    def volumes(self, *labels, gap_after=None, same_look=()):
        """Fit a row of spines; labels are what is read of each volume title."""
        titles = ["Keeper Saga", "Exile", "Everblaze", "Neverseen", "Lodestar", "Nightfall", "Flashback", "Legacy"]
        lib = ShelfLibrary([{**doc(t, "S. M."), "series_key": ["K"], "series_name": ["Keeper Saga"],
                             "series_position": [str(i + 1)]} for i, t in enumerate(titles)])
        found, x = [], 0
        for i, label in enumerate(labels):
            why = "title not legible; same colours" if i in same_look else "volume not legible"
            found.append((Region((x, 0, x + 40, 300), [line(label, x, 200, 38, 10)] if label else []),
                          replace(lib._book(lib.docs[0], 0.5), reason=why)))
            x += 45 + (45 if i == gap_after else 0)
        return [b for _, b in SecondLook(lib)._volumes(found, None, None)]

    def test_volumes_between_readable_ones_follow_from_order(self):
        books = self.volumes("EXILE", "", "", "", "NIGHTFALL")
        self.assertEqual([b.title for b in books], ["Exile", "Everblaze", "Neverseen", "Lodestar", "Nightfall"])
        self.assertEqual([not b.reason for b in books], [True, False, False, False, True])  # only what was read

    def test_garbled_volume_titles(self):
        self.assertEqual([b.title for b in self.volumes("", "EVERBIAZE", "MVERSEEN", "BACK")],
                         ["Exile", "Everblaze", "Neverseen", "Flashback"])
        self.assertTrue(self.volumes("", "", "BACK")[2].reason)  # four letters don't confirm

    def test_books_out_of_order_are_believed_if_readable(self):
        self.assertEqual([b.title for b in self.volumes("NIGHTFALL", "EXILE", "LODESTAR")],
                         ["Nightfall", "Exile", "Lodestar"])

    def test_gap_on_shelf_leaves_room_for_a_volume(self):
        books = self.volumes("EXILE", "", "", gap_after=0)
        self.assertEqual([b.title for b in books], ["Exile", "Neverseen", "Lodestar"])

    def test_lookalike_at_the_end_is_not_a_volume(self):
        self.assertTrue(self.volumes("", "EXILE", "EVERBLAZE", "NEVERSEEN", same_look=(0,))[0].reason.startswith("title not"))

    def test_misread_spine_between_members_joins_the_row(self):
        look = SecondLook(ShelfLibrary([]))
        lib = look.library = ShelfLibrary([{**doc(t, "S. M."), "series_key": ["K"], "series_name": ["Keeper Saga"],
                                            "series_position": [str(i + 1)]} for i, t in enumerate(("Keeper Saga", "Exile", "Everblaze", "Neverseen"))])
        vague = replace(lib._book(lib.docs[0], 0.5), reason="volume not legible")
        spine = lambda i, t: Region((45 * i, 0, 45 * i + 40, 300), [line(t, 45 * i, 20, 30, 150)])
        found = [(spine(0, "KEEPER"), vague), (spine(1, "KEFPE"), None), (spine(2, "EVERBLAZE"), vague),
                 (spine(3, "KEFPE"), None)]
        books = [b for _, b in look._volumes(found, None, None)]
        self.assertEqual([b and b.title for b in books], ["Keeper Saga", "Exile", "Everblaze", None])

    def test_nothing_to_go_on_changes_nothing(self):
        self.assertTrue(all("volume not legible" == b.reason for b in self.volumes("", "", "")))

    def test_one_spine_has_one_vote(self):
        docs = [doc(t, "R. T. Cusick") for t in ("Mall", "The Mall", "Mall, The", "Lifeguard")]
        self.assertFalse([b for b in self.shelf(docs, "MALL", "SONTX") if b and not b.reason])
        self.assertFalse([b for b in self.shelf(docs, "MALL", "SONTX") if b and "books here fit" in b.reason])

    def test_author_name_is_not_a_title(self):
        self.assertEqual(likeness("Brandon Sanderson Sampler", ("Brandon Sanderson",),
                                  [line("BRANDON SANDERSIN", 0, 0, 200, 30)]), 0)


class TempDir(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        quiet = mock.patch("bookspotter.log")
        self.log = quiet.start()
        self.addCleanup(quiet.stop)


class Remembering(TempDir):
    TITLES = ("Unsouled", "Blackflame", "Skysworn", "Reaper")

    def setUp(self):
        super().setUp()
        self.docs = [doc(t, "Will Wight") for t in self.TITLES] + [doc("Reaper", "Someone Else")]
        self.path = self.dir / "library.json"

    def remember(self, *titles, reason=""):
        memory = Memory(self.path)
        for t in titles:
            memory.add(replace(OpenLibrary._book(doc(t, "Will Wight"), 0.9), reason=reason))
        return Memory(self.path)  # as the next run would read it

    def look(self, text, memory):
        found = [(Region((0, 0, 40, 300), [line(text, 0, 10, 30, 200)]), None)]
        return SecondLook(ShelfLibrary(self.docs), memory=memory)(found)[0][1]

    def test_guesses_are_not_remembered(self):
        self.assertFalse(self.remember("Reaper", reason="a hunch").books)

    def test_remembered_book_is_recognised_again(self):
        book = self.look("REAPER", self.remember("Unsouled", "Blackflame", "Reaper"))
        self.assertEqual((book.title, book.authors, book.reason), ("Reaper", ("Will Wight",), ""))
        self.assertIn("earlier scan", book.basis)

    def test_memory_alone_only_guesses_at_new_books(self):
        book = self.look("REAPER", self.remember("Unsouled", "Blackflame", "Skysworn"))
        self.assertEqual(book.authors, ("Will Wight",))
        self.assertIn("earlier scans", book.reason)

    def test_memory_needs_support_from_the_scene(self):
        memory = self.remember(*self.TITLES)
        self.assertIsNone(self.look("COOKING PASTA", memory))
        self.assertIsNone(self.look("REAPER", None))

    def test_only_confirmed_results_are_added(self):
        memory = Memory(self.path)
        results = Results(None, memory)
        with mock.patch("builtins.print"):
            results.add(OpenLibrary._book(doc("Unsouled", "Will Wight"), 0.9), "a.jpg")
            results.add(replace(OpenLibrary._book(doc("Reaper", "Will Wight"), 0.5), reason="a hunch"), "a.jpg")
        self.assertEqual([b.title for b in Memory(self.path).books.values()], ["Unsouled"])

    def test_two_runs_at_once_keep_each_others_books(self):
        a, b = Memory(self.path), Memory(self.path)
        a.add(OpenLibrary._book(doc("Unsouled", "Will Wight"), 0.9))
        b.add(OpenLibrary._book(doc("Reaper", "Will Wight"), 0.9))
        self.assertEqual(len(Memory(self.path).books), 2)

    def test_damaged_file_is_left_alone(self):
        self.path.write_text("[{oops")
        self.assertFalse(self.remember("Reaper").books)
        self.assertEqual(self.path.read_text(), "[{oops")


class SavingLookups(TempDir):
    def ask(self, docs, ok=True, status=200, **params):
        """What a fresh run gets for this query, and how many requests it took."""
        library = OpenLibrary(SavedLookups(self.dir / "lookups.sqlite"))
        library.http.get = mock.Mock(return_value=mock.Mock(ok=ok, status_code=status, json=lambda: {"docs": docs}))
        return library._get(**params), library.http.get.call_count

    def test_next_run_does_not_ask_again(self):
        self.assertEqual(self.ask([doc("Emma", "Jane Austen")], q="emma"), ([doc("Emma", "Jane Austen")], 1))
        self.assertEqual(self.ask([], q="emma"), ([doc("Emma", "Jane Austen")], 0))
        self.assertEqual(self.ask([], q="dune")[1], 1)  # another query

    def test_saved_answers_count_towards_effort_limits(self):
        for _ in range(2):  # asked, then from disk
            library = OpenLibrary(SavedLookups(self.dir / "lookups.sqlite"))
            library.http.get = mock.Mock(return_value=mock.Mock(ok=True, status_code=200, json=lambda: {"docs": []}))
            library._get(q="emma")
            self.assertEqual(library.requests, 1)

    def test_nothing_found_is_saved_too(self):
        self.ask([], q="sontx")
        self.assertEqual(self.ask([], q="sontx")[1], 0)

    def test_answers_expire(self):
        self.ask([doc("Emma", "Jane Austen")], q="emma")
        with mock.patch("bookspotter.time.time", return_value=time.time() + 31 * 86400):
            self.assertEqual(self.ask([], q="emma")[1], 1)

    def test_refusals_are_not_saved(self):
        self.ask([], ok=False, status=403, q="emma")
        self.assertEqual(self.ask([], q="emma")[1], 1)

    def test_damaged_file_does_not_stop_lookups(self):
        (self.dir / "lookups.sqlite").write_text("not a database" * 100)
        self.assertEqual(self.ask([doc("Emma", "Jane Austen")], q="emma"), ([doc("Emma", "Jane Austen")], 1))


class ContactEmail(TempDir):
    """Open Library allows three times the requests to those who give an email."""

    def app(self, email):
        settings = {"OPENLIBRARY_EMAIL": email, "HARDCOVER_TOKEN": "secret"}
        with mock.patch.dict("os.environ", settings), mock.patch("bookspotter.Reader"), \
                mock.patch("bookspotter.CACHE_DIR", self.dir):
            return App(mock.Mock(no_memory=True, no_guess=False, output=None))

    def waits(self, library, statuses):
        """Seconds waited before each request, if the replies took no time."""
        library.saved = None
        library.http.get = mock.Mock(side_effect=[
            mock.Mock(ok=s == 200, status_code=s, json=lambda: {"docs": []}) for s in statuses])
        now, waits = [1000.0], []
        def sleep(seconds):
            waits.append(round(seconds, 2))
            now[0] += seconds
        with mock.patch("bookspotter.time.monotonic", lambda: now[0]), mock.patch("bookspotter.time.sleep", sleep):
            for i in range(statuses.count(200)):
                library._get(q=str(i))
        return waits

    def test_email_goes_to_open_library_only(self):
        app = self.app("me@example.com")
        self.assertEqual(app.library.http.headers["User-Agent"], "bookspotter/1.0 (me@example.com)")
        self.assertNotIn("me@example.com", str(app.second_look.backup.http.headers))

    def test_only_with_an_email_are_lookups_faster(self):
        self.assertEqual(self.waits(self.app("me@example.com").library, [200] * 3), [0, 0.35, 0.35])
        self.assertEqual(self.waits(self.app("").library, [200] * 3), [0, 1, 1])
        self.assertEqual(self.app("me@example.com").second_look.backup.gap, 1)  # Hardcover has its own limit

    def test_failures_still_slow_it_down(self):
        self.assertEqual(self.waits(self.app("me@example.com").library, [429, 503, 200]), [0, 2, 4])

    def test_bad_address_is_ignored(self):
        library = self.app("your email").library
        self.assertEqual((library.http.headers["User-Agent"], library.gap), ("bookspotter/1.0", 1))
        self.assertIn("OPENLIBRARY_EMAIL", self.log.call_args_list[0][0][0])


class Together(unittest.TestCase):
    """Several lookups at once."""

    def library(self, reply=lambda q: [], takes=0.03, gap=0.0):
        library = OpenLibrary()
        library.MIN_GAP, library.gap = 0.01, gap
        self.sent, self.busy, self.most = [], 0, 0
        lock = threading.Lock()

        def ask(params):
            with lock:
                self.sent.append((time.monotonic(), params["q"]))
                self.busy += 1
                self.most = max(self.most, self.busy)
            time.sleep(takes)
            with lock:
                self.busy -= 1
            return reply(params["q"])
        library._ask = ask
        return library

    def ask(self, library, *queries):
        return list(library.together([lambda q=q: library._get(q=q) for q in queries]))

    def test_three_at_once_answered_in_order(self):
        library = self.library(lambda q: [{"title": q}])
        self.assertEqual([d[0]["title"] for d in self.ask(library, *"abcdefg")], list("abcdefg"))
        self.assertEqual(self.most, 3)

    def test_requests_are_still_spaced_out(self):
        self.ask(self.library(takes=0.1, gap=0.04), *"abcdef")
        times = [t for t, _ in self.sent]
        self.assertGreaterEqual(min(b - a for a, b in zip(times, times[1:])), 0.03)

    def test_same_question_is_sent_and_counted_once(self):
        library = self.library()
        self.ask(library, "a", "a", "a", "b")
        self.assertEqual((sorted(q for _, q in self.sent), library.requests), (["a", "b"], 2))

    def test_one_failure_does_not_spoil_the_others(self):
        def reply(q):
            if q == "b":
                raise ValueError("broken")
            return [{"title": q}]
        a, b, c = self.ask(self.library(reply), *"abc")
        self.assertEqual((a[0]["title"], type(b), c[0]["title"]), ("a", LookupFailed, "c"))

    def test_quitting_drops_queued_lookups(self):
        library = self.library(gap=60)
        library.stopped = True
        started = time.monotonic()
        self.assertTrue(all(isinstance(r, LookupFailed) for r in self.ask(library, *"abcdef")))
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(self.sent, [])


class Backup(TempDir):
    """Hardcover, asked only about what Open Library lacks."""
    EMMA = {"slug": "emma", "title": "Emma", "author_names": ["Jane Austen"], "release_year": 1815,
            "isbns": ["9780141439587"]}

    def hardcover(self, *found, status=200, body=None):
        catalogue = Hardcover("Bearer secret", SavedLookups(self.dir / "lookups.sqlite"))
        catalogue.MIN_GAP = catalogue.gap = 0
        body = body or {"data": {"search": {"results": {"hits": [{"document": d} for d in found]}}}}
        catalogue.http.post = mock.Mock(return_value=mock.Mock(
            ok=status < 400, status_code=status, json=lambda: body, text=str(body)))
        return catalogue

    def spine(self, *texts, isbn=None):
        return Region((0, 0, 40, 300), [line(t, 10 * i, 10, 9, 200) for i, t in enumerate(texts)], isbn)

    def look(self, backup, region, docs=(), **options):
        return SecondLook(ShelfLibrary(list(docs)), backup=backup, **options)([(region, None)])[0][1]

    def test_finds_what_open_library_lacks(self):
        for guess in (True, False):
            book = self.look(self.hardcover(self.EMMA), self.spine("EMMA", "JANE AUSTEN"), guess=guess)
            self.assertEqual((book.title, book.authors, book.year, book.reason), ("Emma", ("Jane Austen",), 1815, ""))
            self.assertIn("Hardcover", book.basis)

    def test_not_asked_about_books_already_found(self):
        backup = self.hardcover(self.EMMA)
        known = OpenLibrary._book(doc("Dune", "Frank Herbert"), 0.9)
        found = SecondLook(ShelfLibrary([]), backup=backup)([(self.spine("DUNE", "HERBERT"), known)])
        self.assertEqual(found[0][1], known)
        backup.http.post.assert_not_called()

    def test_matches_as_strictly_as_open_library(self):
        self.assertIsNone(self.look(self.hardcover(self.EMMA), self.spine("DUNE", "FRANK HERBERT")))
        self.assertIsNone(self.look(self.hardcover(self.EMMA), self.spine("EMMA", "SOMETHING")))

    def test_only_the_exact_isbn_counts(self):
        self.assertEqual(self.look(self.hardcover(self.EMMA), self.spine(isbn="9780141439587")).isbn, "9780141439587")
        self.assertIsNone(self.look(self.hardcover(self.EMMA), self.spine(isbn="9780441172719")))

    def test_token_is_sent_once_prefixed(self):
        self.assertEqual(self.hardcover().http.headers["Authorization"], "Bearer secret")

    def test_refused_token_is_reported_and_not_retried(self):
        backup = self.hardcover(status=401)
        look = SecondLook(ShelfLibrary([]), backup=backup)
        found = [(self.spine("EMMA", "JANE AUSTEN"), None), (self.spine("DUNE", "FRANK HERBERT"), None)]
        self.assertEqual([b for _, b in look(found)], [None, None])
        self.assertEqual(backup.http.post.call_count, 1)
        self.assertIn("HARDCOVER_TOKEN", self.log.call_args[0][0])
        self.assertNotIn("secret", self.log.call_args[0][0])

    def test_failures_are_not_saved_as_nothing_found(self):
        for failing in (self.hardcover(status=429), self.hardcover(body={"errors": [{"message": "timeout"}]})):
            with self.assertRaises(LookupFailed):
                failing._get(q="emma")
        self.assertEqual(len(self.hardcover(self.EMMA)._get(q="emma")), 1)

    def test_answers_are_saved_apart_from_open_librarys(self):
        self.hardcover(self.EMMA)._get(q="emma")
        again = self.hardcover()
        self.assertEqual(again._get(q="emma")[0]["title"], "Emma")
        again.http.post.assert_not_called()
        library = OpenLibrary(SavedLookups(self.dir / "lookups.sqlite"))
        library.http.get = mock.Mock(return_value=mock.Mock(ok=True, status_code=200, json=lambda: {"docs": []}))
        self.assertEqual(library._get(q="emma"), [])

    def test_saved_results_link_to_the_right_site(self):
        results = Results(self.dir / "books.csv")
        with mock.patch("builtins.print"):
            results.add(OpenLibrary._book(doc("Dune", "Frank Herbert"), 0.9), "a.jpg")
            results.add(self.look(self.hardcover(self.EMMA), self.spine("EMMA", "JANE AUSTEN")), "a.jpg")
        with (self.dir / "books.csv").open(encoding="utf-8") as f:
            dune, emma = csv.DictReader(f)
        self.assertEqual((dune["openlibrary"], dune["hardcover"]), ("https://openlibrary.org/works/Dune", ""))
        self.assertEqual((emma["openlibrary"], emma["hardcover"]), ("", "https://hardcover.app/books/emma"))


class SmallPhotos(unittest.TestCase):
    def test_warns_only_when_crowded_and_small(self):
        self.assertIn("768x1024", small_photo((1024, 768, 3), "shelf.jpg", 60))
        self.assertIsNone(small_photo((1024, 768, 3), "covers.jpg", 5))
        self.assertIsNone(small_photo((4032, 3024, 3), "shelf.jpg", 60))

    def test_recognises_reduced_copies_from_apple_photos(self):
        self.assertIn("Export Unmodified", small_photo((1024, 768, 3), "3584C51A_1_105_c.jpeg", 60))
        self.assertNotIn("Export Unmodified", small_photo((1024, 768, 3), "shelf_1.jpeg", 60))


if __name__ == "__main__":
    unittest.main()
