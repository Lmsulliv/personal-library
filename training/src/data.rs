//! The training pictures: images.npy, too large to read at once, and marks.npz.

use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, ensure};

use crate::SIZE;

pub type Box4 = [f32; 4]; // left, top, right, bottom

const IMAGE: usize = SIZE * SIZE * 3;

/// Reads the start of an .npy file: its number type and shape.
fn npy_header(file: &mut impl Read) -> Result<(String, Vec<usize>)> {
    let mut start = [0; 8];
    file.read_exact(&mut start)?;
    ensure!(start.starts_with(b"\x93NUMPY"), "not an .npy file");
    let mut size = [0; 4]; // two bytes in version 1
    file.read_exact(&mut size[..if start[6] == 1 { 2 } else { 4 }])?;
    let mut header = vec![0; u32::from_le_bytes(size) as usize];
    file.read_exact(&mut header)?;
    let header = String::from_utf8(header)?;
    let after = |key: &str| {
        header
            .split_once(key)
            .map(|(_, rest)| rest.trim_start())
            .context("odd .npy header")
    };
    ensure!(
        after("'fortran_order':")?.starts_with("False"),
        "the .npy file is stored by columns"
    );
    let kind = after("'descr':")?
        .split('\'')
        .nth(1)
        .context("odd .npy header")?
        .to_owned();
    let shape = after("'shape':")?
        .trim_start_matches('(')
        .split(')')
        .next()
        .unwrap_or_default();
    let shape = shape
        .split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::parse);
    Ok((kind, shape.collect::<Result<_, _>>()?))
}

pub struct Images {
    file: File,
    start: u64,
    count: usize,
}

impl Images {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let (kind, shape) = npy_header(&mut file)?;
        ensure!(
            kind == "|u1" && shape.len() == 4 && shape[1..] == [SIZE, SIZE, 3],
            "unexpected contents: {kind} {shape:?}"
        );
        Ok(Self {
            start: file.stream_position()?,
            file,
            count: shape[0],
        })
    }

    /// These pictures one after another, each as its blue, green and red planes.
    pub fn read(&mut self, pick: &[usize]) -> Result<Vec<f32>> {
        let (mut pixels, mut planes) = (vec![0; IMAGE], Vec::with_capacity(pick.len() * IMAGE));
        for &i in pick {
            self.file
                .seek(SeekFrom::Start(self.start + (i * IMAGE) as u64))?;
            self.file.read_exact(&mut pixels)?;
            for colour in 0..3 {
                planes.extend(pixels[colour..].iter().step_by(3).map(|&v| f32::from(v)));
            }
        }
        Ok(planes)
    }
}

pub struct Crops {
    pub images: Images,
    /// For each picture its books, and the areas that count neither way. Empty rows are left out.
    pub books: Vec<Vec<Box4>>,
    pub ignore: Vec<Vec<Box4>>,
}

impl Crops {
    pub fn open(folder: &Path) -> Result<Self> {
        let path = folder.join("images.npy");
        let images =
            Images::open(&path).with_context(|| format!("cannot read {}", path.display()))?;
        let path = folder.join("marks.npz");
        let marks = || -> Result<_> {
            let mut marks = zip::ZipArchive::new(BufReader::new(File::open(&path)?))?;
            let mut read = |name| boxes(&mut marks.by_name(name)?, images.count).context(name);
            Ok((read("books.npy")?, read("ignore.npy")?))
        };
        let (books, ignore) = marks().with_context(|| format!("cannot read {}", path.display()))?;
        Ok(Self {
            images,
            books,
            ignore,
        })
    }

    pub fn len(&self) -> usize {
        self.images.count
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn boxes(file: &mut impl Read, count: usize) -> Result<Vec<Vec<Box4>>> {
    let (kind, shape) = npy_header(file)?;
    ensure!(
        kind == "<f4" && shape.len() == 3 && shape[0] == count && shape[2] == 4,
        "unexpected contents: {kind} {shape:?}"
    );
    let mut bytes = vec![];
    file.read_to_end(&mut bytes)?;
    let numbers: Vec<_> = bytes
        .as_chunks()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let rows = numbers.as_chunks::<4>().0;
    ensure!(rows.len() == count * shape[1], "the file is cut short");
    let used = |rows: &[Box4]| rows.iter().copied().filter(|b| b[2] > 0.0).collect();
    Ok((0..count)
        .map(|i| used(&rows[i * shape[1]..][..shape[1]]))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_npy_headers() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 160, 4), }  \n";
        let mut file = b"\x93NUMPY\x01\x00".to_vec();
        file.extend((header.len() as u16).to_le_bytes());
        file.extend(header.bytes());
        assert_eq!(
            npy_header(&mut file.as_slice()).unwrap(),
            ("<f4".into(), vec![3, 160, 4])
        );
        assert!(npy_header(&mut &b"PK\x03\x04 something else"[..]).is_err());
    }
}
