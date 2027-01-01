//! Borrow the exact packed embedding row selected by a rollout token.

use std::io;
use tetanus_gguf::{PackedType, PackedView};

const VOCABULARY: u32 = 151_936;
const HIDDEN: u32 = 2048;

/// Select one Q4_K row from the verified Qwen3 rollout embedding table.
/// The slice borrows 1152 payload bytes from the source, excluding padding.
pub fn token_row<'a>(table: PackedView<'a>, token: u32) -> io::Result<&'a [u8]> {
    token_row_for_vocabulary(table, token, VOCABULARY)
}

pub(super) fn token_row_for_vocabulary(
    table: PackedView<'_>,
    token: u32,
    vocabulary: u32,
) -> io::Result<&[u8]> {
    if (table.encoding(), table.k(), table.n()) != (PackedType::Q4K, HIDDEN, vocabulary) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("expected a {vocabulary} × {HIDDEN} Q4_K rollout embedding table"),
        ));
    }
    table.row(token).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("rollout token {token} is outside vocabulary {vocabulary}"),
        )
    })
}
