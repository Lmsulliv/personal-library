# bookspotter

Identifies books in photos, video files, webcams and network streams.

## Setup

On Windows, see [below](#windows). Otherwise this needs a Mac with Apple silicon, [Rust](https://rustup.rs), [Homebrew](https://brew.sh) and Apple's command line tools
(`xcode-select --install`).

    scripts/build-native.sh      # once: OpenCV, ffmpeg, libheif and ONNX Runtime; about 10 minutes
    cargo build --release

The script builds only the parts that are needed, in `~/.cache/bookspotter-build`, and changes nothing else on
the computer. The program uses the libraries there, so keep that folder. The models for
reading text are downloaded to `~/.cache/bookspotter` when first needed: 139 MB for photos and `--detail`, 32 MB for
other video.

### Windows

Needs 64-bit Windows, [Rust](https://rustup.rs), [git](https://git-scm.com) and the C++ part of
[Visual Studio's build tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (2019 or later). In PowerShell:

    scripts\build-native.ps1     # once: OpenCV, ONNX Runtime, LLVM and libheif; downloads about 1 GB
    cargo build --release

If Windows refuses to run the script, start it with `powershell -ExecutionPolicy Bypass -File scripts\build-native.ps1`.
It keeps everything in `%USERPROFILE%\.cache\bookspotter-build`, and puts the DLLs that the programs need in
`target\release`: run it again after `cargo clean`, or if this folder is moved.

Photos and video are read with the graphics card, of any make, if it supports DirectX 12: 6 to 13 times as fast
as an 8-core processor on an RTX 5070, depending on what else uses it. If that doesn't work, or its memory is full, the processor takes over and a message says so.
Set `BOOKSPOTTER_DEVICE` to `cpu` to leave the card alone.

Elsewhere in this file, read these for their Mac counterparts:

| Mac | Windows |
| --- | --- |
| `target/release/bookspotter` | `target\release\bookspotter.exe` |
| `scripts/build-library.sh --keep` | `scripts\build-library.ps1 -Keep` |
| `~/.cache/bookspotter` | `%USERPROFILE%\.cache\bookspotter` |
| `export NAME="value"` in `~/.zshrc` | `[Environment]::SetEnvironmentVariable('NAME', 'value', 'User')`, once |

### Open Library on this computer (optional)

By default books are looked up on openlibrary.org, which allows only about one lookup a second. A
copy of its catalogue on this computer answers in milliseconds:

    scripts/build-library.sh

This downloads Open Library's monthly files (about 18 GB, deleted afterwards; `--keep` keeps them) and
makes an index in `~/.cache/bookspotter/openlibrary` (about 5 GB). Run it again to update: the copy only
knows books added before its date, which is shown when a scan starts. Use `--online` to look
books up on openlibrary.org instead, or delete the folder to go back to that for good.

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

### Hardcover on this computer (optional)

Hardcover allows one lookup a second, which is most of the wait once Open Library is on this computer.
A copy of its catalogue has no such limit:

    target/release/index_hardcover

Hardcover has no files to download, so this asks for all its books, 1000 at a time, with your token. That is
about 3200 requests of the 5000 it allows a day, and takes about an hour. It can be stopped, and carries on when run
again. The index goes in `~/.cache/bookspotter/hardcover`, and the downloaded pages are deleted afterwards (`--keep`
keeps them). Run it again to update: it then downloads everything anew. The copy is used instead of the website, and
without a token; use `--online` to ask the website, or delete the folder to go back to that for good.

Copies made before 27 December 2026 lack the volume numbers of series. They still work, but only find volumes that
have their number in the title, as manga do. Series such as Fablehaven, whose volumes have titles of their own, need
a new copy.

## Use

    target/release/bookspotter                        # default webcam
    target/release/bookspotter 1                      # another camera
    target/release/bookspotter rtsp://host/stream     # network stream
    target/release/bookspotter shelf.jpg photos/      # images and folders
    target/release/bookspotter tour.mp4 -o books.csv  # video, save results
    target/release/bookspotter --shelf all.jpg left.jpg right.jpg -a out  # one bookshelf in several photos

| Option | Effect |
| --- | --- |
| `-o FILE` | save the books found as `.csv` or `.json` (overwrites the file) |
| `-a DIR` | save copies of images with the books outlined |
| `-s`, `--shelf PHOTO...` | these photos, or those in a folder, are of [one bookshelf](#one-bookshelf-in-several-photos); give it again for another shelf |
| `-r DIR` | queue the books found for [checking by hand](#checking-the-books) |
| `--detail` | read video frames as closely as images: finds small spines, but each frame takes seconds |
| `--no-guess` | only report confirmed books |
| `--interval N` | seconds between analysed video frames (default 0.5) |
| `--no-memory` | don't use or add to the books remembered from earlier scans |
| `--no-window` | live video without a preview window |
| `--online` | use openlibrary.org and hardcover.app even if there are copies of them on this computer |
| `-v` | also show text that matched no book |

Images can be JPEG, PNG, WebP, BMP, TIFF or HEIC (iPhone photos). Folders are scanned for images and `.mov` videos
(iPhone videos); give other videos, such as `.mp4`, by name.

Press `q` in the preview window to quit. On macOS, the first webcam run asks for
camera permission for your terminal or editor.

### One bookshelf in several photos

Photos of the same bookshelf can be put together: one of the whole shelf from further away, with close ones of parts of
it, or only close ones that overlap. Each book then counts once, is read in every photo that shows it, and is
recognised with the whole shelf as its surroundings. With `-a DIR` this saves two pictures of the whole shelf, made from the
sharpest photo at each place: `NAME_shelf.jpg`, and `NAME_shelf_books.jpg` with the books labelled.

There are two ways to say which photos belong together:

- `--shelf` with the photos, or with a folder that has only those: `--shelf photos/bedroom -a out`. It takes everything
  up to the next option, so give other photos to scan before it. The shelf is called after the folder, or else after
  the first photo.
- a file `shelves.json` in a folder of photos, which is used each time that folder is scanned. Photos
  that it doesn't name are scanned as usual.

      {
        "Bedroom": ["IMG_3140.JPG", "IMG_3141.heic", "IMG_3142.heic"],
        "Hall": ["IMG_2759.jpg", "IMG_2760.jpg"]
      }

The order of the photos doesn't matter, and they may be taken from different sides and distances. Each needs to overlap
with at least one other; a photo that doesn't fit is named and scanned by itself. Take them on the same
day if you can, as books that were moved in between may be shown twice or not at all.

## How it works

1. YOLOX, tuned on hand-marked shelves, finds books, and the PP-OCRv6 models read text at any angle, including upright
   letters stacked down a spine. Images, and video with `--detail`, are read with the medium models, which
   identify about a third more books but take three to four times as long; other video uses the small ones.
2. Text is grouped into one set per book.
   In images, and with `--detail`, books that lean or stand diagonally are handled apart: for each way that
   lettering leans (from about 5 degrees), that part of the photo is turned until it is straight, books are looked
   for there as anywhere else, and their outlines are turned back. A straight box round a diagonal book
   would take in its neighbours.
   In images, and with `--detail`, each spine is then read again by itself: laid level, made one size,
   and packed on sheets with the others. This adds text that was missed, and replaces a line only with a clearly
   fuller one. Many spines have the title down them and the author or volume across, so standing ones are also read
   as they stand, once enlarged. Words across a spine are only read that way, as they may come out upside down on one
   that was laid level.
   Thin books often share an outline. It is parted if the titles in it run side by side, and either much the same
   words are on both sides, as with volumes of a series, or a dark groove between them runs the length of the spine.
   Each book is then read once more by itself.
3. Open Library is searched, and a result counts only if its title and author
   (or a long, distinctive title) match the text. Without the author, a title with a number doesn't match a book that
   only shows other numbers. ISBN barcodes are looked up directly.
   Praise and advertising are left out first: "#1 New York Times bestseller", "Winner of the Pulitzer Prize", "Now a
   major motion picture", and the other books in "By the author of ...". They are often on several lines, so lines that
   stand together in letters of about one size are read as one. A title in larger letters, such as "New York", is kept.

4. Books vouch for each other. One-word titles are too common to trust alone, but several
   that fit one author or series confirm each other, and that author's other books are then
   compared with the misread spines nearby.
   With a copy of Open Library on this computer, words that were run together (`THELOSTHERO`) are
   then taken apart, and what is still unknown is looked up again. Misread letters
   (`RHYTHMOWAR / BRANDON SANDERSO`) are compared with the words of the whole catalogue, and a book counts only if
   its title and author fit as a whole, or a long title by itself fits nearly exactly, and no other book fits
   better. Subtitles may be missing, and letters that look alike count as nearer. These show
   `some letters were misread` as the reason. If that goes by one line that is at most half of the text, and the
   author isn't on the book, it is a guess. A copy of Hardcover on this computer is searched in the same way.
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
   Some series, manga above all, show only their name and a small number on the spine. With a copy of either
   catalogue on this computer, such a name is looked up as a series, and the number picks the volume: `7`, `VII`,
   `SEVEN` or `Vol. 7`. If the number can't be read, the guess is the series, with `volume not legible` as the
   reason. Another book that just has the same name gives way, unless its author is on the spine, or it has many editions
   and fewer than three spines show the name.
7. Unrecognised books get a guess, from the strongest evidence available:
   - one word repeated on several spines, which is usually a series name
   - a series name (or its author) plus a volume number on the spine, in digits, Roman numerals or words
   - partly legible text that fits a book by the same author, in the same series, or on a
     similar subject to its neighbours
   - the author and the start of a title (`SANDERSON / MIST`), beside other books by that author
   - badly misread text (`FHE TIRAN'T CURSE`), compared as a whole with all books by the authors and in the series
     around it: those are few, so it may be further off than if it could be any book
   - its place on the shelf: the volume missing from a run (#1, #2, ?, #4), or the next one in it. The
     longer the run, the surer. What can be read on the spine then only has to resemble that title,
     and one odd word doesn't rule it out, but several do
     (misread letters don't count). A book that shows only the name of its series is placed the same way
   - colours that closely match the book beside it: the next volume, or another copy
   - colours of the catalogue's cover picture, only to settle close calls

   Books with no legible text are guessed in images and video files, not live video.

8. Different books from one series standing side by side strengthen each other, more so in volume
   order. With enough of their own text read, they become confirmed.

9. In a row of three or more from one series, each spine is matched to a volume using its volume
   title (reread enlarged), its colours relative to the rest of the row, and shelf order. This needs
   Open Library to list the series with volume numbers, and stays a guess unless the title is read.
   Images and video files use all three clues; live video uses only the text and order.

10. With a copy of Open Library on this computer, the spines in images that are still not certain are read in two more
    ways, much enlarged and with more contrast, and each reading goes through steps 3 to 9 with the known books around
    it. The best answer counts. As more readings also give more chances to be wrong, a short title is only confirmed
    if several of them agree, and the name of a series never is. This finds more books, but takes about a third longer.

Guesses print as `[guess 60%]` with the reason, are outlined in orange with a `?`
(confirmed books are green), and have `status` set to `guess` in saved files.

### How photos of one shelf are put together

1. Each photo is read by itself, as above.
2. Small details that look the same in two photos (SIFT) show how one lies over the other. As the spines are about in one
   plane, one flat mapping does for a whole photo, with small shifts for books that stand out. The photo that shows
   most of what the others do is the frame, and the others are laid over it, if need be by way of each other.
3. Outlines at the same place are the same book, unless their text says otherwise. The photo that shows all of a book best gives
   its outline: a sharp one, but one counts for less towards its edges, and the frame is preferred to photos that are
   hardly sharper. A book that one photo has at one place and another photo at another was moved, and is kept once. An
   outline without text is left out if a better photo shows something else there.
4. The picture is made from the sharpest photo at each place, with its colours matched to the frame. No seam
   runs through a book.
5. The books are first recognised in each photo by itself. Photos that agree on a book make each other surer. What is
   still unknown is then looked up by its text from all photos together, and the books of the whole shelf vouch
   for each other as in step 4 above, with the text of each photo in turn.

### Memory

Confirmed books are remembered in `~/.cache/bookspotter/library.json` and count as evidence
in later scans. They can confirm a book seen before, but only suggest a new one. Guesses are
never remembered. Use `--no-memory` for shelves that aren't yours. To forget a wrong book,
delete its entry; to forget everything, delete the file.

Answers from Open Library and Hardcover are saved in `lookups.sqlite` in the same folder for 30 days (7 if
nothing was found), so scanning the same shelf again is much faster. It is safe to delete.

Images stay on your computer. The text read from them is sent to Open Library, unless there is a
copy of it on this computer, and cover pictures are downloaded from it. With Hardcover set up, text from books that
Open Library couldn't match is sent there too, unless there is a copy of it on this computer.

## Limits

- Text must be legible. Distant shelves, blur and ornate lettering are missed.
- Use original photos. Dragging from Apple Photos can give a reduced copy; use File > Export >
  Export Unmodified Original. Crowded photos under 1600 pixels on the long side get a warning.
- New lookups are limited to about one a second on each site (three on Open Library with an email), so a crowded shelf
  can take a few minutes the first time. Copies of them on this computer have no such limit.
  With several photos, each one's lookups are made while the next is read, which hides most of the wait.
- Guesses are often wrong. If neighbours have nothing useful in common, no guess is made.
- Books missing from Open Library (and Hardcover, if set up) are not identified; `-v` shows their text.
- The percentage is a text-match score, not a probability. Books with nearly the
  same title and author surname can be confused.
- The ISBN is that of the edition only when it came from a barcode. Otherwise it
  is one of the ISBNs listed for the title.

## Checking the books

Scan with `-r` to queue every outline, recognised or not, then go through them one at a time in the browser:

    target/release/bookspotter toScan -r review
    target/release/review_books review

Both can run at once: books appear on the page as each photo is done. Each one is shown in its photo, and below that
by itself as it is seen from the front: what the camera saw at an angle is stretched until it is a rectangle again, with
the text level. That is made when it is shown, so it works for earlier scans too. Then there are these choices:

| Key | Verdict |
| --- | --- |
| `C` | correct |
| `W` | wrong: search for the right book, or type it in. Also sets the book for an outline that wasn't identified |
| `U` | unknown: there is no telling which book it is |
| `B` | bad outline: not one whole book |

At first only guesses and outlines that weren't identified are shown, as those need checking most. The menus above the
book choose others: identified ones, guesses or unidentified ones only, or everything, from one photo or all.

The search for the right book sees through spelling mistakes, half-typed words and missing spaces, and puts the closest
match first. Of books with the same title, those by the author with the most books in the photo come first. (openlibrary.org,
which is asked if there is no copy of it on this computer, needs the words spelled right.)

The scanner doesn't read the books that way. Tried on 551 books with a verdict, it read them no better, as it already
straightens each line of text, and lost about as many right answers as it gained.

`Z` undoes, `←` and `→` go back and skip, `A` shows the whole photo and `F` turns the book over. The table at the
bottom counts the verdicts, with the share of identified books and guesses that were right.

Verdicts are saved at once, in `verdicts.json` in the same folder, and are never changed by scanning. After changing the program,
scan the same photos into the same folder again: outlines in the same place are marked from the earlier verdicts, right or wrong
by the book you said it was, and only the rest wait for review. Renaming or moving a photo doesn't matter, but editing
it makes it a new one.

In a video, each book recognised is queued once, from the first frame it was seen in; outlines that weren't identified are left out.
Webcams and streams aren't queued. The page can only be opened on this computer. It searches the copy of Open Library
if there is one, and otherwise openlibrary.org. Verdicts don't change what is remembered from earlier scans.

## Checking the outlines

`outlines/truth.json` holds the 1668 books marked by eye in 16 photos in `toScan`, plus areas too
cluttered to mark. After changing how books are found, compare the scores:

    target/release/score_outlines          # books found, missed, falsely and tightly outlined
    target/release/score_outlines -a DIR   # also draw them: found green, missed red, false orange

It works offline and leaves out photos that have been moved; copies in `outlines/` are used too. To add a photo,
add its name to the file with boxes as `[left, top, right, bottom]` in pixels. A leaning book takes a fifth
number, the degrees it is turned clockwise about its middle; its box is as if it stood straight.

### Training the detector

`book_detector.onnx` is the general YOLOX-s detector tuned on the marked photos. If it is missing, the general
one is downloaded and used instead; it finds fewer books. To tune it again after marking more photos:

    cargo build --release -p bookspotter-crops
    cargo build --release --manifest-path training/Cargo.toml --target-dir target/training
    target/release/crops CROPS_DIR                                    # makes training pictures, about 2 GB
    target/training/release/train CROPS_DIR book_detector.onnx        # about 15 minutes

The trainer runs on the graphics chip and needs about 3.5 GB of free memory. Its build takes several GB in
`target/training`, which can be deleted afterwards. Two runs on the same pictures differ very slightly.

`CROPS_DIR` can be any folder, and can be deleted afterwards. Scores on photos the detector was trained on
are flattering. For a fair test, leave a bookcase out, with every photo of it, and score only that:

    target/release/crops CROPS_DIR -w timewheel
    target/training/release/train CROPS_DIR test.onnx
    target/release/score_outlines -m test.onnx timewheel

Tested that way, bookcase by bookcase, the tuned detector finds 490 of the 555 books with 43 false outlines;
the general one finds 466 with 45. The least scores a find needs (`TRAINED_CUTS`) were chosen on the same photos.

The 555 are the books in the first seven photos, the only ones this detector was tuned on. In the nine photos marked
later it finds 997 of 1113 with 119 false outlines. Their marks were started from its own outlines and corrected by eye,
which flatters it a little. Tuning it further on those nine too, tested home by home, didn't help: 993 found, 109 false,
and outlines that fit less closely.

## The code

| Folder | What it does |
| --- | --- |
| `crates/core` | text matching, and which text and boxes belong to one book; no images or network |
| `crates/ocr` | reads text: a port of the parts of [RapidOCR](https://github.com/RapidAI/RapidOCR) that are needed |
| `crates/vision` | finds books, fits outlines, reads barcodes and picture files, and lays photos of one shelf over each other |
| `crates/lookup` | Open Library and Hardcover (online, or copies on this computer), memory, and guessing from neighbours |
| `crates/cli` | putting it all together: the `bookspotter`, `review_books`, `index_books`, `index_hardcover` and `score_outlines` programs, and live video |
| `crates/crops`, `training` | tuning the detector |

Tests: `cargo test`, and `cargo test --release --manifest-path training/Cargo.toml --target-dir target/training`
for the trainer. They work offline.
