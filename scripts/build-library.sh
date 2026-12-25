#!/bin/zsh
# Makes or renews the copy of Open Library's catalogue on this computer: downloads the latest
# monthly files (about 18 GB), then makes the index bookspotter searches. An interrupted
# download carries on where it stopped. With --keep, the files are not deleted afterwards.
set -euo pipefail

here=${0:A:h:h}
folder=${BOOKSPOTTER_CACHE:-$HOME/.cache/bookspotter}/dumps
index=$here/target/release/index_books
[[ -x $index ]] || { echo "First run: cargo build --release" >&2; exit 1; }
mkdir -p $folder

# The address of the latest file names its month: .../ol_dump_2026-11-30/ol_dump_works_...
latest=$(curl -fsS -o /dev/null -w '%{redirect_url}' https://openlibrary.org/data/ol_dump_works_latest.txt.gz)
date=$(sed -nE 's/.*ol_dump_works_([0-9-]+)\.txt\.gz$/\1/p' <<< $latest)
[[ -n $date ]] || { echo "Could not tell which month is the latest" >&2; exit 1; }
files=()
for kind in other authors works editions; do
  name=ol_dump_${kind}_$date.txt.gz
  files+=($folder/$name)
  [[ -e $folder/$name ]] && continue
  echo "Downloading $name"
  curl -fL --retry 20 --retry-delay 5 --retry-all-errors -C - -o $folder/$name.part ${latest:h}/$name
  mv $folder/$name.part $folder/$name
done
$index $folder
[[ ${1:-} == --keep ]] || rm -f $files
