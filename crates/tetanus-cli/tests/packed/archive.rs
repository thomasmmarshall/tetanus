use std::{
    fs::File,
    io::{Read, Write},
    process::{Command, Stdio},
};

pub(super) fn read_verified(env: &str, maximum: u64, digest: &str) -> Vec<u8> {
    let path = std::env::var_os(env).expect("synthetic E05 archive path");
    let mut bytes = Vec::new();
    File::open(path)
        .expect("open E05 archive")
        .take(maximum + 1)
        .read_to_end(&mut bytes)
        .expect("read E05 archive");
    assert!(bytes.len() as u64 <= maximum);
    assert!(
        matches_sha256(&bytes, digest),
        "E05 archive SHA-256 mismatch"
    );
    bytes
}

pub(super) struct Archive<'a>(pub(super) &'a [u8]);

impl<'a> Archive<'a> {
    pub(super) fn take(&mut self, bytes: usize) -> &'a [u8] {
        let (head, tail) = self
            .0
            .split_at_checked(bytes)
            .expect("truncated E05 fixture");
        self.0 = tail;
        head
    }

    pub(super) fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    pub(super) fn floats(&mut self, count: usize) -> Vec<f32> {
        self.take(count * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&bytes| f32::from_le_bytes(bytes))
            .collect()
    }
}

fn matches_sha256(bytes: &[u8], expected: &str) -> bool {
    let mut process = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("start macOS shasum");
    process
        .stdin
        .take()
        .expect("shasum stdin")
        .write_all(bytes)
        .expect("hash E05 archive");
    let output = process.wait_with_output().expect("read shasum result");
    assert!(output.status.success(), "E05 fixture digest command failed");
    std::str::from_utf8(&output.stdout)
        .expect("text shasum result")
        .split_ascii_whitespace()
        .next()
        == Some(expected)
}

#[test]
fn rejects_mutated_or_empty_archive_digest() {
    let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert!(matches_sha256(b"abc", digest));
    assert!(!matches_sha256(b"abd", digest));
    assert!(!matches_sha256(b"", digest));
}
