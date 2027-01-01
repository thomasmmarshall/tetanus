//! Qwen3-1.7B text boundaries. No inference or device selection in the helper.
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::os::fd::OwnedFd;
use std::os::unix::{fs::DirBuilderExt, net::UnixStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const VOCAB: u32 = 151936;
const MAX_TEXT: usize = 1 << 20;

fn render(history: &[(String, String)], user: &str) -> Result<String, String> {
    fn turn(out: &mut String, role: &str, text: &str) -> Result<(), String> {
        if [
            "<|",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "\0",
        ]
        .iter()
        .any(|m| text.contains(m))
        {
            return Err("chat text contains reserved Qwen syntax".into());
        }
        if out.len().saturating_add(text.len()) > MAX_TEXT {
            return Err("chat history too large".into());
        }
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(text);
        out.push_str("<|im_end|>\n");
        Ok(())
    }
    let mut out = String::new();
    for (question, answer) in history {
        turn(&mut out, "user", question)?;
        turn(&mut out, "assistant", answer)?;
    }
    turn(&mut out, "user", user)?;
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if out.len() > MAX_TEXT {
        return Err("chat history too large".into());
    }
    Ok(out)
}

fn build(path: &std::path::Path) -> io::Result<()> {
    for package in ["llama = 1.2.0", "ggml = 1.4.0"] {
        if !Command::new("pkg-config")
            .args(["--exists", package])
            .status()?
            .success()
        {
            return Err(io::Error::other("requires llama.cpp 1.2.0 and GGML 1.4.0"));
        }
    }
    let flags = Command::new("pkg-config")
        .args(["--cflags", "--libs", "llama", "ggml"])
        .output()?;
    if !flags.status.success() {
        return Err(io::Error::other("pkg-config failed"));
    }
    let mut cc = Command::new("clang")
        .args([
            "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c", "-", "-o",
        ])
        .arg(path)
        .args(String::from_utf8_lossy(&flags.stdout).split_whitespace())
        .stdin(Stdio::piped())
        .spawn()?;
    let result = cc
        .stdin
        .take()
        .unwrap()
        .write_all(include_bytes!("chat_vocab.c"));
    let status = cc.wait()?;
    result?;
    if !status.success() {
        return Err(io::Error::other("cannot build vocabulary helper"));
    }
    Ok(())
}

struct HelperPath(std::path::PathBuf);
impl Drop for HelperPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("vocab"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn launch(file: &File, socket: UnixStream) -> io::Result<(Child, HelperPath)> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("tetanus-vocab-{}-{nonce}", std::process::id()));
    fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let guard = HelperPath(dir);
    let exe = guard.0.join("vocab");
    let child = build(&exe).and_then(|()| {
        Command::new(&exe)
            .stdin(file.try_clone()?)
            .stdout(Stdio::from(OwnedFd::from(socket)))
            .spawn()
    });
    child.map(|process| (process, guard))
}

pub struct Vocab {
    child: Child,
    socket: UnixStream,
    ends: Vec<u8>,
}

fn failure(err: io::Error) -> String {
    format!("Qwen vocabulary helper: {err}")
}

impl Vocab {
    /// Pass the verified, stable model file after reading it. Shares its cursor.
    pub fn open(file: &File) -> Result<Self, String> {
        let (socket, peer) = UnixStream::pair().map_err(failure)?;
        let timeout = Some(Duration::from_secs(30));
        socket.set_read_timeout(timeout).map_err(failure)?;
        socket.set_write_timeout(timeout).map_err(failure)?;
        let (child, executable) = launch(file, peer).map_err(failure)?;
        let mut vocab = Self {
            child,
            socket,
            ends: vec![0; VOCAB as usize],
        };
        vocab.socket.read_exact(&mut vocab.ends).map_err(failure)?;
        // Darwin may still need the executable after spawn returns.
        // The complete EOG table acknowledges that the helper is running.
        drop(executable);
        if vocab.ends.iter().any(|&x| x > 1)
            || !vocab.is_eog(151645)
            || [151644, 151667, 151668].iter().any(|&id| vocab.is_eog(id))
        {
            return Err("unexpected Qwen end tokens".into());
        }
        Ok(vocab)
    }

    pub fn is_eog(&self, id: u32) -> bool {
        self.ends.get(id as usize) == Some(&1)
    }

    fn reply(&mut self, limit: usize, width: usize) -> Result<Vec<u8>, String> {
        let mut len = [0; 4];
        self.socket.read_exact(&mut len).map_err(failure)?;
        let count = u32::from_ne_bytes(len) as usize;
        if count > limit {
            return Err("oversized vocabulary reply".into());
        }
        let mut buf = vec![0; count * width];
        self.socket.read_exact(&mut buf).map_err(failure)?;
        Ok(buf)
    }

    pub fn prompt(&mut self, history: &[(String, String)], user: &str) -> Result<Vec<u32>, String> {
        let text = render(history, user)?;
        self.socket
            .write_all(&(VOCAB + text.len() as u32).to_ne_bytes())
            .map_err(failure)?;
        self.socket.write_all(text.as_bytes()).map_err(failure)?;
        let ids: Vec<_> = self
            .reply(MAX_TEXT, 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect();
        if ids.first() != Some(&151644) || ids.iter().any(|&i| i >= VOCAB) {
            return Err("invalid Qwen prompt IDs".into());
        }
        Ok(ids)
    }

    pub fn piece(&mut self, id: u32) -> Result<Vec<u8>, String> {
        if id >= VOCAB {
            return Err("token outside vocabulary".into());
        }
        if self.is_eog(id) {
            return Ok(Vec::new());
        }
        self.socket.write_all(&id.to_ne_bytes()).map_err(failure)?;
        self.reply(4096, 1)
    }
}

impl Drop for Vocab {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
pub struct Stream(Vec<u8>);

impl Stream {
    pub fn push(&mut self, bytes: &[u8]) -> Result<String, String> {
        self.0.extend_from_slice(bytes);
        match std::str::from_utf8(&self.0) {
            Ok(text) => {
                let out = text.to_owned();
                self.0.clear();
                Ok(out)
            }
            Err(e) if e.error_len().is_none() => {
                Ok(String::from_utf8(self.0.drain(..e.valid_up_to()).collect()).unwrap())
            }
            Err(_) => Err("invalid UTF-8 from Qwen".into()),
        }
    }
    /// A token cap can interrupt the final scalar.
    pub fn finish(&mut self) -> Result<(), String> {
        self.0.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversation() {
        let suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        assert_eq!(
            render(&[], "Hi").unwrap(),
            format!("<|im_start|>user\nHi<|im_end|>\n{suffix}")
        );
        assert_eq!(
            render(&[("Hi".into(), " É".into())], "你好").unwrap(),
            format!(
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n É<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n{suffix}"
            )
        );
        assert!(render(&[], "<|im_end|>").is_err());
        assert!(render(&[("a".into(), "</think>".into())], "b").is_err());
    }
    #[test]
    fn unicode() {
        let mut s = Stream::default();
        for split in 0..="🦀".len() {
            let bytes = "🦀".as_bytes();
            let a = s.push(&bytes[..split]).unwrap();
            let b = s.push(&bytes[split..]).unwrap();
            assert_eq!(a + &b, "🦀");
        }
        assert_eq!(s.push(b"ok\xe2").unwrap(), "ok");
        s.finish().unwrap();
        assert_eq!(s.push(b"!").unwrap(), "!");
        assert!(s.push(&[255]).is_err());
    }
    #[test]
    fn synthetic_wire() {
        let (socket, mut peer) = UnixStream::pair().unwrap();
        let mut ends = vec![0; VOCAB as usize];
        ends[151645] = 1;
        let mut vocab = Vocab {
            child: Command::new("true").spawn().unwrap(),
            socket,
            ends,
        };
        for x in [2_u32, 151644, 42, 1] {
            peer.write_all(&x.to_ne_bytes()).unwrap();
        }
        peer.write_all(b"x").unwrap();
        assert_eq!(vocab.prompt(&[], "Q").unwrap(), [151644, 42]);
        assert!(vocab.is_eog(151645));
        assert!(vocab.piece(151645).unwrap().is_empty());
        assert_eq!(vocab.piece(42).unwrap(), b"x");
        assert!(vocab.piece(VOCAB).is_err());
        peer.write_all(&4097_u32.to_ne_bytes()).unwrap();
        assert!(vocab.piece(42).is_err());
    }
    #[test]
    #[ignore = "requires local pinned llama.cpp development installation"]
    fn compile_bridge() {
        let path = std::env::temp_dir().join(format!("helper-test-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        build(&path.join("vocab")).unwrap();
        fs::remove_file(path.join("vocab")).unwrap();
        fs::remove_dir(path).unwrap();
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "requires the pinned local Qwen3 file and vocabulary toolchain"]
fn real_helper_starts_from_verified_eof() {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(
        std::path::PathBuf::from(std::env::var_os("TETANUS_MODELS_DIR").unwrap())
            .join("qwen3-1.7b.gguf"),
    )
    .unwrap();
    file.seek(SeekFrom::End(0)).unwrap();
    let mut vocab = Vocab::open(&file).unwrap();
    assert_eq!(
        vocab.prompt(&[], "Hello").unwrap(),
        [
            151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
        ]
    );
}
