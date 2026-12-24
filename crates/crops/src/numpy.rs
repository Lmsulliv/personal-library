//! Writing arrays in numpy's file formats, which the training program reads.

use std::fs::File;
use std::io::{Seek, Write};
use std::path::Path;

use anyhow::Result;
use zip::write::SimpleFileOptions;

/// The header of a .npy file, padded so that the data starts at a multiple of 64 bytes.
pub fn header(kind: &str, shape: &[usize]) -> Vec<u8> {
    let shape = shape.iter().map(|n| format!("{n}, ")).collect::<String>();
    let mut text = format!(
        "{{'descr': '{kind}', 'fortran_order': False, 'shape': ({}), }}",
        shape.trim_end()
    );
    let length = (10 + text.len() + 1).next_multiple_of(64) - 10;
    text.push_str(&" ".repeat(length - text.len() - 1));
    text.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend(u16::try_from(length).expect("short header").to_le_bytes());
    out.extend(text.bytes());
    out
}

/// Several float arrays in one .npz file.
pub fn save_floats(path: &Path, arrays: &[(&str, &[usize], &[f32])]) -> Result<()> {
    let mut zip = zip::ZipWriter::new(File::create(path)?);
    for (name, shape, values) in arrays {
        zip.start_file(
            format!("{name}.npy"),
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
        )?;
        write_all(&mut zip, shape, values)?;
    }
    zip.finish()?;
    Ok(())
}

fn write_all<W: Write + Seek>(
    zip: &mut zip::ZipWriter<W>,
    shape: &[usize],
    values: &[f32],
) -> Result<()> {
    zip.write_all(&header("<f4", shape))?;
    zip.write_all(
        &values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_are_as_numpy_writes_them() {
        let got = header("|u1", &[2, 3]);
        assert_eq!(got.len() % 64, 0);
        assert_eq!(got.last(), Some(&b'\n'));
        assert!(
            got[10..].starts_with(b"{'descr': '|u1', 'fortran_order': False, 'shape': (2, 3,), }")
        );
    }
}
