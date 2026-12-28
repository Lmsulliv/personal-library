//! `Vocabulary`: the real words that one with misread letters may have been.

use std::collections::HashMap;

/// A word as it was read, for comparing many others with it.
struct Spelling {
    /// Which places in the word have a letter: one bit for each.
    ascii: [u64; 128],
    others: HashMap<char, u64>,
    length: usize,
    kinds: u32,
}

impl Spelling {
    /// None for a word that is longer than any real one.
    fn new(word: &str) -> Option<Spelling> {
        let length = word.chars().count();
        if length >= 64 {
            return None;
        }
        let (mut ascii, mut others) = ([0; 128], HashMap::new());
        for (i, c) in word.chars().enumerate() {
            match ascii.get_mut(c as usize) {
                Some(places) => *places |= 1 << i,
                None => *others.entry(c).or_default() |= 1 << i,
            }
        }
        Some(Spelling {
            ascii,
            others,
            length,
            kinds: kinds(word),
        })
    }

    fn places(&self, c: char) -> u64 {
        let other = || self.others.get(&c).copied().unwrap_or(0);
        self.ascii.get(c as usize).copied().unwrap_or_else(other)
    }

    /// How many letters two words can have in common at most, going by which they have at all.
    fn most_common(&self, length: usize, kinds: u32) -> usize {
        let lacks = |a: u32, b: u32| (a & !b).count_ones() as usize;
        (self.length - lacks(self.kinds, kinds)).min(length - lacks(kinds, self.kinds))
    }

    /// The most letters that are in both words in the same order.
    fn common(&self, other: &str) -> usize {
        let mut row = !0_u64;
        for c in other.chars() {
            let used = row & self.places(c);
            row = row.wrapping_add(used) | (row - used);
        }
        (!row & ((1 << self.length) - 1)).count_ones() as usize
    }
}

/// Which letters a word has: one bit for each of a to z, and a few that all others share.
fn kinds(word: &str) -> u32 {
    word.chars().fold(0, |kinds, c| {
        kinds
            | 1 << match c {
                'a'..='z' => c as u32 - 'a' as u32,
                _ => 26 + c as u32 % 6,
            }
    })
}

/// The same as `fuzz::ratio`.
fn ratio(common: usize, total: usize) -> f64 {
    200.0 * common as f64 / total as f64
}

struct Entry {
    /// Where it ends in `letters`. It starts where the one before ends.
    end: u32,
    kinds: u32,
    /// How many books have it.
    uses: u32,
}

pub(crate) struct Vocabulary {
    /// All the words without spaces, the shortest first.
    letters: String,
    words: Vec<Entry>,
    /// How many words have fewer letters than this.
    shorter: Vec<usize>,
}

impl Vocabulary {
    /// From words and how many books have them.
    pub fn new(uses: HashMap<String, u64>) -> Vocabulary {
        let sized = uses.into_iter().map(|(w, n)| (w.chars().count(), w, n));
        let mut sized: Vec<(usize, String, u64)> = sized.collect();
        sized.sort_unstable();
        let mut letters = String::new();
        let (mut words, mut shorter) = (Vec::with_capacity(sized.len()), vec![0]);
        for (length, word, uses) in sized {
            if shorter.len() <= length {
                shorter.resize(length + 1, words.len());
            }
            letters += &word;
            words.push(Entry {
                end: u32::try_from(letters.len()).unwrap_or(u32::MAX),
                kinds: kinds(&word),
                uses: u32::try_from(uses).unwrap_or(u32::MAX),
            });
        }
        shorter.push(words.len());
        Vocabulary {
            letters,
            words,
            shorter,
        }
    }

    fn word(&self, i: usize) -> &str {
        let start = i.checked_sub(1).map_or(0, |i| self.words[i].end);
        &self.letters[start as usize..self.words[i].end as usize]
    }

    /// The words most like this one, the likeliest first: those that many books have count for
    /// more. `least` is how alike they have to be, from 0 to 100.
    pub fn nearest(&self, word: &str, least: f64, most: usize) -> Vec<(String, f64)> {
        let Some(spelling) = Spelling::new(word) else {
            return Vec::new();
        };
        let mut near: Vec<(f64, f64, &str)> = Vec::new();
        for (length, among) in self.shorter.windows(2).enumerate() {
            let total = spelling.length + length;
            let enough = |common: usize| common > 0 && ratio(common, total) >= least;
            if !enough(spelling.length.min(length)) {
                continue;
            }
            for i in among[0]..among[1] {
                let entry = &self.words[i];
                if !enough(spelling.most_common(length, entry.kinds)) {
                    continue; // nearly all of them
                }
                let other = self.word(i);
                let common = spelling.common(other);
                if enough(common) {
                    let alike = ratio(common, total);
                    let rank = alike + 1.5 * f64::from(entry.uses).ln();
                    near.push((rank, alike, other));
                }
            }
        }
        near.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(b.2)));
        let near = near.into_iter().take(most);
        near.map(|(_, alike, w)| (w.to_owned(), alike)).collect()
    }
}

#[cfg(test)]
mod tests {
    use bookspotter_core::fuzz;

    use super::*;

    #[test]
    fn skips_no_word_that_is_near() {
        let words = [
            "fish", "fist", "dish", "finish", "fisk", "wish", "miller", "tiller", "milieu",
            "müller", "мир", "миръ", "exist", "exit", "anna", "banana",
        ];
        let uses = words.iter().zip(1..).map(|(w, n)| (w.to_string(), n * n));
        let vocabulary = Vocabulary::new(uses.clone().collect());
        for word in ["fisk", "mullet", "мар", "eant", "bananna", "x", ""] {
            for least in [50.0, 66.0, 74.0] {
                let near = uses.clone().map(|(w, n)| (fuzz::ratio(word, &w), n, w));
                let mut near: Vec<_> = near.filter(|n| n.0 >= least).collect();
                near.sort_by(|a, b| {
                    let rank = |n: &(f64, u64, String)| n.0 + 1.5 * (n.1 as f64).ln();
                    rank(b).total_cmp(&rank(a)).then(a.2.cmp(&b.2))
                });
                let near: Vec<String> = near.into_iter().map(|n| n.2).take(5).collect();
                let got = vocabulary.nearest(word, least, 5).into_iter();
                assert_eq!(got.map(|n| n.0).collect::<Vec<_>>(), near, "{word} {least}");
            }
        }
        assert!(vocabulary.nearest(&"m".repeat(64), 10.0, 5).is_empty());
    }
}
