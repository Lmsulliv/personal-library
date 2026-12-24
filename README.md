# bookspotter

Identifies books in photos, video files, webcams and network streams.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install --only-binary :all: -r requirements.txt

`--only-binary` stops pip from compiling OpenCV from source, which is very slow.
The first run downloads a 36 MB detection model to `~/.cache/bookspotter`.

### Contact email for Open Library (optional)

Open Library allows three lookups a second instead of one if you give a contact email. No account
or key is needed. Add this to `~/.zshrc`, then open a new terminal:
`export OPENLIBRARY_EMAIL="you@example.com"`

The address is sent to Open Library with every request, and nowhere else.

### Hardcover (optional)

Books that Open Library doesn't have can be looked up on [Hardcover](https://hardcover.app) too.
This needs a free account and an API token:

1. Create a key [with only the search permission](https://hardcover.app/account/api/keys/new?scope=read:catalog:search).
2. Add it to `~/.zshrc`, then open a new terminal: `export HARDCOVER_TOKEN="your token"`

Keep the token out of this folder and don't share it. When it expires, scans carry on without
Hardcover and say so. To turn Hardcover off, remove the line.

## Use

    .venv/bin/python bookspotter.py                        # default webcam
    .venv/bin/python bookspotter.py 1                      # another camera
    .venv/bin/python bookspotter.py rtsp://host/stream     # network stream
    .venv/bin/python bookspotter.py shelf.jpg photos/      # images and folders
    .venv/bin/python bookspotter.py tour.mp4 -o books.csv  # video, save results

| Option | Effect |
| --- | --- |
| `-o FILE` | save the books found as `.csv` or `.json` (overwrites the file) |
| `-a DIR` | save copies of images with the books outlined |
| `--detail` | read video frames as closely as images: finds small spines, but each frame takes seconds |
| `--no-guess` | only report confirmed books |
| `--interval N` | seconds between analysed video frames (default 0.5) |
| `--no-memory` | don't use or add to the books remembered from earlier scans |
| `--no-window` | live video without a preview window |
| `-v` | also show text that matched no book |

Images can be JPEG, PNG, WebP, BMP, TIFF or HEIC (iPhone photos).

Press `q` in the preview window to quit. On macOS, the first webcam run asks for
camera permission for your terminal or editor.

## How it works

1. YOLOX, tuned on hand-marked shelves, finds books, and RapidOCR reads text at any angle, including upright
   letters stacked down a spine.
2. Text is grouped into one set per book, including leaning spines.
3. Open Library is searched, and a result counts only if its title and author
   (or a long, distinctive title) match the text. ISBN barcodes are looked up directly.

4. Books vouch for each other. One-word titles are too common to trust alone, but several
   that fit one author or series confirm each other, and that author's other books are then
   compared with the misread spines nearby.
5. Images are also read in enlarged, overlapping tiles, so a crowded shelf yields many books. Books
   are looked for at four scales (five in photos of about 3900 pixels or more), and an outline is kept only if enough of the views that could see
   that book agree on it. Outlines round several books, or part of one, are dropped. Faint finds
   count if they line up with books already found on the same shelf or pile, and weak ones with
   no text that stand alone are dropped. A whole cover wins over less likely pieces of its picture.
   When artwork or lettering runs across a whole set, a level row of small titles shows where its books
   are, and they are parted at the dark grooves between them; the shared lettering is left out.
   Outlines are then fitted: neighbours share one boundary, spine ends and all four sides of a cover
   move to the nearest clear edge, and spines lean as their lettering does.
6. Books still not found are looked up on Hardcover, if set up, and matched just as strictly. These
   show `why: found on Hardcover`, and link to it in the `hardcover` column of saved files.
7. Unrecognised books get a guess, from the strongest evidence available:
   - one word repeated on several spines, which is usually a series name
   - a series name (or its author) plus a volume number on the spine
   - partly legible text that fits a book by the same author, in the same series, or on a
     similar subject to its neighbours
   - its place on the shelf: a missing volume between two others, or the next one in a run
   - colours that closely match the book beside it: the next volume, or another copy
   - colours of the catalogue's cover picture, only to settle close calls

   Books with no legible text are guessed in images and video files, not live video.

8. Different books from one series standing side by side strengthen each other, more so in volume
   order. With enough of their own text read, they become confirmed.

9. In a row of three or more from one series, each spine is matched to a volume using its volume
   title (reread enlarged), its colours relative to the rest of the row, and shelf order. This needs
   Open Library to list the series with volume numbers, and stays a guess unless the title is read.
   Images and video files use all three clues; live video uses only the text and order.

Guesses print as `[guess 60%]` with the reason, are outlined in orange with a `?`
(confirmed books are green), and have `status` set to `guess` in saved files.

### Memory

Confirmed books are remembered in `~/.cache/bookspotter/library.json` and count as evidence
in later scans. They can confirm a book seen before, but only suggest a new one. Guesses are
never remembered. Use `--no-memory` for shelves that aren't yours. To forget a wrong book,
delete its entry; to forget everything, delete the file.

Answers from Open Library and Hardcover are saved in `lookups.sqlite` in the same folder for 30 days (7 if
nothing was found), so scanning the same shelf again is much faster. It is safe to delete.

Images stay on your computer. The text read from them is sent to Open Library,
and cover pictures are downloaded from it. With Hardcover set up, text from books that
Open Library couldn't match is sent there too.

## Limits

- Text must be legible. Distant shelves, blur and ornate lettering are missed.
- Use original photos. Dragging from Apple Photos can give a reduced copy; use File > Export >
  Export Unmodified Original. Crowded photos under 1600 pixels on the long side get a warning.
- New lookups are limited to about one a second on each site (three on Open Library with an email), so a crowded shelf can take a few minutes the first time.
- Guesses are often wrong. If neighbours have nothing useful in common, no guess is made.
- Books missing from Open Library (and Hardcover, if set up) are not identified; `-v` shows their text.
- The percentage is a text-match score, not a probability. Books with nearly the
  same title and author surname can be confused.
- The ISBN is that of the edition only when it came from a barcode. Otherwise it
  is one of the ISBNs listed for the title.

## Checking the outlines

`outlines/truth.json` holds the 555 books marked by hand in seven photos in `toScan`, plus areas too
cluttered to mark. After changing how books are found, compare the scores:

    .venv/bin/python score_outlines.py          # books found, missed, falsely and tightly outlined
    .venv/bin/python score_outlines.py -a DIR   # also draw them: found green, missed red, false orange

It works offline and leaves out photos that have been moved; copies in `outlines/` are used too. To add a photo,
add its name to the file with boxes as `[left, top, right, bottom]` in pixels.

### Training the detector

`book_detector.onnx` is the general YOLOX-s detector tuned on the marked photos. If it is missing, the general
one is downloaded and used instead; it finds fewer books. To tune it again after marking more photos:

    .venv/bin/python training/crops.py CROPS_DIR                      # makes training pictures, about 2 GB
    python3 training/train.py CROPS_DIR book_detector.onnx            # needs TensorFlow; 10 to 20 minutes

`CROPS_DIR` can be any folder, and can be deleted afterwards. Scores on photos the detector was trained on
are flattering. For a fair test, leave a bookcase out, with every photo of it, and score only that:

    .venv/bin/python training/crops.py CROPS_DIR -w timewheel
    python3 training/train.py CROPS_DIR test.onnx
    .venv/bin/python score_outlines.py -m test.onnx timewheel

Tested that way, bookcase by bookcase, the tuned detector finds 490 of the 555 books with 43 false outlines;
the general one finds 466 with 45. The least scores a find needs (`TRAINED_CUTS`) were chosen on the same photos.

Tests: `.venv/bin/python -m unittest`
