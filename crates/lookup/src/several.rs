//! Searching for books that have at least some of several words, each of which may be spelled in
//! many ways. The index's own search goes through all books with any of them, which takes long if
//! one is a common word. But a book with two of three words has one of the two rarest: this only
//! goes through those, and then checks them for the commonest.

use std::cmp::Ordering;

use tantivy::fieldnorm::FieldNormReader;
use tantivy::postings::{Postings, SegmentPostings};
use tantivy::query::Bm25Weight;
use tantivy::schema::{Field, IndexRecordOption};
use tantivy::{
    DocAddress, DocId, DocSet, Executor, Result, Score, Searcher, SegmentReader, TERMINATED, Term,
};

/// The ways one word may be spelled, and where, with what each counts for. The best one that a
/// book has counts.
pub(crate) type Ways = Vec<(Term, Score)>;

/// Books that are looked at together, so that what is known of each fits in the processor's cache.
const WINDOW: usize = 1 << 14;

/// The books that have one word in one field of one part of the index.
struct Holders {
    books: SegmentPostings,
    lengths: FieldNormReader,
    weight: Bm25Weight,
}

impl Holders {
    fn score(&self) -> Score {
        let length = self.lengths.fieldnorm_id(self.books.doc());
        self.weight.score(length, self.books.term_freq())
    }
}

/// The best few of many books, for one way of ranking them.
struct Best {
    /// What the logarithm of a book's number of editions counts for.
    popularity: Score,
    limit: usize,
    books: Vec<(Score, DocAddress)>,
    /// What a book must score to be among them, once there are enough.
    least: Score,
}

fn better(a: &(Score, DocAddress), b: &(Score, DocAddress)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

impl Best {
    fn new(limit: usize, popularity: Score) -> Best {
        Best {
            popularity,
            limit,
            books: Vec::new(),
            least: Score::NEG_INFINITY,
        }
    }

    fn offer(&mut self, words: Score, editions: Score, place: DocAddress) {
        let score = words + self.popularity * editions;
        if score >= self.least {
            self.books.push((score, place));
            if self.books.len() >= 2 * self.limit {
                self.cut();
            }
        }
    }

    fn cut(&mut self) {
        self.books.sort_unstable_by(better);
        self.books.truncate(self.limit);
        if self.books.len() == self.limit {
            self.least = self.books.last().map_or(self.least, |b| b.0);
        }
    }
}

/// What is known so far of the books in a window.
struct Window {
    /// What the words found count for together.
    total: Vec<Score>,
    words: Vec<u8>,
    /// What the present word counts for.
    word: Vec<Score>,
    /// Which books have the present word, and any word: one bit for each.
    has: Vec<u64>,
    any: Vec<u64>,
}

fn each(bits: &[u64], mut use_it: impl FnMut(usize)) {
    for (i, &bits) in bits.iter().enumerate() {
        let mut left = bits;
        while left != 0 {
            use_it(64 * i + left.trailing_zeros() as usize);
            left &= left - 1;
        }
    }
}

impl Window {
    fn new() -> Window {
        Window {
            total: vec![0.0; WINDOW],
            words: vec![0; WINDOW],
            word: vec![0.0; WINDOW],
            has: vec![0; WINDOW / 64],
            any: vec![0; WINDOW / 64],
        }
    }

    fn found(&mut self, at: usize, score: Score) {
        let (i, bit) = (at / 64, 1 << (at % 64));
        self.word[at] = if self.has[i] & bit == 0 {
            score
        } else {
            self.word[at].max(score)
        };
        self.has[i] |= bit;
    }

    /// Count the present word, and go on to the next.
    fn next_word(&mut self) {
        let (total, words, word) = (&mut self.total, &mut self.words, &self.word);
        each(&self.has, |at| {
            total[at] += word[at];
            words[at] += 1;
        });
        for (any, has) in self.any.iter_mut().zip(&mut self.has) {
            *any |= std::mem::take(has);
        }
    }

    fn clear(&mut self) {
        let (total, words) = (&mut self.total, &mut self.words);
        each(&self.any, |at| (total[at], words[at]) = (0.0, 0));
        self.any.fill(0);
    }
}

/// The books that have at least `least` of some words. There is an answer for each of `rankings`:
/// how many books, and how much the logarithm of their number of editions counts beside how well
/// the words match.
pub(crate) fn several<const N: usize>(
    searcher: &Searcher,
    helpers: &Executor,
    words: &[Ways],
    least: usize,
    rankings: [(usize, Score); N],
    editions: &str,
) -> Result<[Vec<(Score, DocAddress)>; N]> {
    let weigh = |(term, boost): &(Term, Score)| -> Result<(Field, Term, Bm25Weight)> {
        let weight = Bm25Weight::for_terms(searcher, std::slice::from_ref(term))?;
        Ok((term.field(), term.clone(), weight.boost_by(*boost)))
    };
    let words = words.iter().map(|ways| ways.iter().map(weigh).collect());
    let words: Vec<Vec<(Field, Term, Bm25Weight)>> = words.collect::<Result<_>>()?;
    let look = |(part, segment): (usize, &SegmentReader)| -> Result<[Best; N]> {
        let mut best = rankings.map(|(limit, popularity)| Best::new(limit, popularity));
        let mut holders: Vec<(u64, Vec<Holders>)> = Vec::new();
        for ways in &words {
            let (mut count, mut found) = (0, Vec::new());
            for (field, term, weight) in ways {
                let index = segment.inverted_index(*field)?;
                if let Some(books) = index.read_postings(term, IndexRecordOption::WithFreqs)? {
                    count += u64::from(books.doc_freq());
                    found.push(Holders {
                        books,
                        lengths: segment.get_fieldnorms_reader(*field)?,
                        weight: weight.clone(),
                    });
                }
            }
            if !found.is_empty() {
                holders.push((count, found));
            }
        }
        if holders.len() < least || least == 0 {
            return Ok(best);
        }
        holders.sort_by_key(|(count, _)| *count);
        let mut rare: Vec<Vec<Holders>> = holders.into_iter().map(|(_, h)| h).collect();
        let mut common = rare.split_off(rare.len() + 1 - least);
        let editions = segment.fast_fields().u64(editions)?.first_or_default_col(0);

        let mut window = Window::new();
        loop {
            let next = rare.iter().flatten().map(|h| h.books.doc()).min();
            let Some(next) = next.filter(|&doc| doc != TERMINATED) else {
                break;
            };
            let start = next - next % WINDOW as DocId;
            let end = start + WINDOW as DocId;
            for ways in &mut rare {
                for holders in ways {
                    while holders.books.doc() < end {
                        let at = (holders.books.doc() - start) as usize;
                        window.found(at, holders.score());
                        holders.books.advance();
                    }
                }
                window.next_word();
            }
            for (i, ways) in common.iter_mut().enumerate() {
                let left = common_left(least, i);
                let mut open: Vec<DocId> = Vec::new();
                each(&window.any, |at| {
                    if usize::from(window.words[at]) + left >= least {
                        open.push(start + at as DocId);
                    }
                });
                for holders in ways {
                    for &doc in &open {
                        if holders.books.doc() < doc {
                            holders.books.seek(doc);
                        }
                        if holders.books.doc() == doc {
                            window.found((doc - start) as usize, holders.score());
                        }
                    }
                }
                window.next_word();
            }
            each(&window.any, |at| {
                if usize::from(window.words[at]) >= least {
                    let doc = start + at as DocId;
                    let editions = (1.0 + editions.get_val(doc) as Score).ln();
                    for best in &mut best {
                        best.offer(
                            window.total[at],
                            editions,
                            DocAddress::new(part as u32, doc),
                        );
                    }
                }
            });
            window.clear();
        }
        Ok(best)
    };
    let mut all = rankings.map(|(limit, popularity)| Best::new(limit, popularity));
    for part in helpers.map(look, searcher.segment_readers().iter().enumerate())? {
        for (all, part) in all.iter_mut().zip(part) {
            all.books.extend(part.books);
        }
    }
    Ok(all.map(|mut best| {
        best.cut();
        best.books
    }))
}

/// How many of the commonest words are still to be checked, before the one at `i`.
fn common_left(least: usize, i: usize) -> usize {
    least - 1 - i
}

#[cfg(test)]
mod tests {
    use tantivy::collector::TopDocs;
    use tantivy::query::{BooleanQuery, BoostQuery, DisjunctionMaxQuery, Occur, Query, TermQuery};
    use tantivy::schema::{FAST, Schema, TEXT};
    use tantivy::{Index, doc};

    use super::*;

    /// Compared with the index's own search, over more than one window and part.
    #[test]
    fn finds_what_the_index_does() {
        let mut schema = Schema::builder();
        let title = schema.add_text_field("title", TEXT);
        let author = schema.add_text_field("author", TEXT);
        let editions = schema.add_u64_field("editions", FAST);
        let index = Index::create_in_ram(schema.build());
        let mut writer = index.writer_with_num_threads(1, 20_000_000).unwrap();
        let mut state = 7u64;
        let mut random = |below: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % below
        };
        for i in 0..40_000 {
            // The first words are much commoner than the last.
            let mut some = |n: u64| -> String {
                let words = (0..n).map(|_| format!("w{}", random(60).min(random(60))));
                words.collect::<Vec<_>>().join(" ")
            };
            let (t, a) = (some(4), some(2));
            writer
                .add_document(doc!(title => t, author => a, editions => random(50)))
                .unwrap();
            if i == 25_000 {
                writer.commit().unwrap();
            }
        }
        writer.commit().unwrap();
        let searcher = index.reader().unwrap().searcher();
        let ways = |words: &[(&str, Score)]| -> Ways {
            let both =
                |&(w, n): &(&str, Score)| [title, author].map(|f| (Term::from_field_text(f, w), n));
            words.iter().flat_map(both).collect()
        };
        let words = [
            ways(&[("w0", 1.0), ("w31", 0.5)]),
            ways(&[("w40", 1.0), ("w44", 0.8), ("missing", 1.0)]),
            ways(&[("w3", 0.7)]),
            ways(&[("absent", 1.0)]),
            ways(&[("w50", 1.0)]),
        ];
        for least in 1..=4 {
            let clause = |ways: &Ways| -> (Occur, Box<dyn Query>) {
                let ways = ways.iter().map(|(term, n)| -> Box<dyn Query> {
                    let term = TermQuery::new(term.clone(), IndexRecordOption::WithFreqs);
                    Box::new(BoostQuery::new(Box::new(term), *n))
                });
                (
                    Occur::Should,
                    Box::new(DisjunctionMaxQuery::new(ways.collect())),
                )
            };
            let clauses = words.iter().map(clause).collect();
            let query = BooleanQuery::with_minimum_required_clauses(clauses, least);
            let expected = TopDocs::with_limit(25).order_by_score();
            let expected = searcher.search(&query, &expected).unwrap();
            let helpers = Executor::single_thread();
            let rankings = [(25, 0.0), (10, 2.0)];
            let [plain, famous] =
                several(&searcher, &helpers, &words, least, rankings, "editions").unwrap();
            assert_eq!(plain.len(), expected.len(), "{least}");
            for (a, b) in plain.iter().zip(&expected) {
                assert!((a.0 - b.0).abs() < 1e-3, "{least}: {a:?} {b:?}");
            }
            assert!(famous.len() <= 10 && famous.is_sorted_by(|a, b| a.0 >= b.0));
        }
    }
}
