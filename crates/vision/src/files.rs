//! Where models and saved data are kept, and fetching the models that are missing.

use std::path::{Path, PathBuf};
use std::time::Duration;
use std::{fs, process};

use anyhow::{Context, Result, bail};
use bookspotter_core::log;
use bookspotter_ocr::Networks;
use sha2::{Digest, Sha256};

/// A file to download, and the SHA-256 sum that it must have.
struct Model {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
}

const DETECTOR: Model = Model {
    file: "yolox_s.onnx",
    url: "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx",
    sha256: "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
};

/// Tells which way up a line of text is.
const TURN: Model = Model {
    file: bookspotter_ocr::TURN,
    url: "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    sha256: "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
};

/// Finds and reads lines of text.
fn readers(networks: Networks) -> [Model; 3] {
    let (detect, recognise) = match networks {
        Networks::Small => (
            (
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx",
                "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
            ),
            (
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
                "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
            ),
        ),
        Networks::Medium => (
            (
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/det/PP-OCRv6_det_medium.onnx",
                "92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2",
            ),
            (
                "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.9.2/onnx/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx",
                "eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b",
            ),
        ),
    };
    let model = |file, (url, sha256)| Model { file, url, sha256 };
    [
        model(networks.detect(), detect),
        TURN,
        model(networks.recognise(), recognise),
    ]
}

/// `CACHE_DIR`: $BOOKSPOTTER_CACHE, or ~/.cache/bookspotter
pub fn cache_dir() -> PathBuf {
    std::env::var_os("BOOKSPOTTER_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::home_dir()
                .unwrap_or_default()
                .join(".cache")
                .join("bookspotter")
        })
}

/// The general book detector, downloaded if it isn't there yet.
pub fn general_detector() -> Result<PathBuf> {
    let folder = cache_dir();
    fetch_missing(
        &folder,
        &[DETECTOR],
        "book detector (36 MB, first run only)",
    )?;
    Ok(folder.join(DETECTOR.file))
}

/// Where the models that read text are kept.
pub(crate) fn ocr_folder() -> PathBuf {
    cache_dir().join("ocr-models")
}

/// The folder with the models that read text, downloaded if they aren't there yet.
pub fn ocr_models(networks: Networks) -> Result<PathBuf> {
    let folder = ocr_folder();
    let what = match networks {
        Networks::Small => "text reader for video (32 MB, first time only)",
        Networks::Medium => "text reader for photos (139 MB, first time only)",
    };
    fetch_missing(&folder, &readers(networks), what)?;
    Ok(folder)
}

fn fetch_missing(folder: &Path, models: &[Model], what: &str) -> Result<()> {
    let missing: Vec<&Model> = models
        .iter()
        .filter(|m| !folder.join(m.file).exists())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    log(format!("Downloading {what}..."));
    for model in missing {
        let data = download(model.url, Duration::from_secs(120))?;
        let sum: String = Sha256::digest(&data)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        if sum != model.sha256 {
            bail!(
                "Downloaded {} failed its checksum; not using it.",
                model.file
            );
        }
        // Written beside and then renamed, so that a broken-off run leaves no half file.
        fs::create_dir_all(folder)?;
        let path = folder.join(model.file);
        let half = path.with_extension(format!("{}.part", process::id()));
        fs::write(&half, &data)
            .and_then(|()| fs::rename(&half, &path))
            .with_context(|| format!("could not save {}", path.display()))?;
    }
    Ok(())
}

/// What a web address holds. `patience` is the longest wait for the server to say something.
pub(crate) fn download(url: &str, patience: Duration) -> Result<Vec<u8>> {
    let mut response = ureq::get(url)
        .config()
        .user_agent("bookspotter/1.0")
        .timeout_connect(Some(patience))
        .timeout_recv_response(Some(patience))
        .timeout_per_read(Some(patience))
        .build()
        .call()
        .with_context(|| format!("could not download {url}"))?;
    let body = response.body_mut().with_config().limit(1 << 30);
    body.read_to_vec()
        .with_context(|| format!("could not download {url}"))
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    /// A server on this computer that answers each request with the same thing.
    fn serve(status: &'static str, body: &'static [u8]) -> &'static str {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/model", server.local_addr().unwrap());
        thread::spawn(move || {
            for stream in server.incoming() {
                let mut stream = stream.unwrap();
                let request = BufReader::new(stream.try_clone().unwrap());
                request
                    .lines()
                    .map_while(Result::ok)
                    .take_while(|l| !l.is_empty())
                    .for_each(drop);
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .and_then(|()| stream.write_all(body))
                .unwrap();
            }
        });
        url.leak()
    }

    const HELLO: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    #[test]
    fn missing_model_is_fetched_once() {
        let folder = tempfile::tempdir().unwrap();
        let deep = folder.path().join("a/b");
        let model = Model {
            file: "m.onnx",
            url: serve("200 OK", b"hello"),
            sha256: HELLO,
        };
        fetch_missing(&deep, &[model], "test").unwrap();
        assert_eq!(fs::read(deep.join("m.onnx")).unwrap(), b"hello");
        assert_eq!(fs::read_dir(&deep).unwrap().count(), 1); // nothing left over
        let unreachable = Model {
            file: "m.onnx",
            url: "http://127.0.0.1:1/",
            sha256: HELLO,
        };
        fetch_missing(&deep, &[unreachable], "test").unwrap();
    }

    #[test]
    fn wrong_or_refused_download_is_not_kept() {
        let folder = tempfile::tempdir().unwrap();
        for (url, why) in [
            (serve("200 OK", b"other"), "checksum"),
            (serve("404 Not Found", b"hello"), "download"),
        ] {
            let model = Model {
                file: "m.onnx",
                url,
                sha256: HELLO,
            };
            let error = fetch_missing(folder.path(), &[model], "test").unwrap_err();
            assert!(error.to_string().contains(why), "{error}");
        }
        assert_eq!(fs::read_dir(folder.path()).unwrap().count(), 0);
    }
}
