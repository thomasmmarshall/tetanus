#[path = "support/rollout_embedding.rs"]
mod rollout_embedding;

use rollout_embedding::{token_row, token_row_for_vocabulary};
use std::io::ErrorKind;
use tetanus_gguf::{PackedType, PackedView};

const ROW_BYTES: usize = 1152;
const STRIDE: usize = ROW_BYTES + 11;
const FILE_OFFSET: usize = 9;

#[test]
fn borrows_exact_first_last_and_repeated_rows_without_padding() {
    let end = FILE_OFFSET + 2 * STRIDE + ROW_BYTES;
    let mut file = vec![0xa5; end];
    for index in 0..3 {
        let start = FILE_OFFSET + index * STRIDE;
        for (column, byte) in file[start..start + ROW_BYTES].iter_mut().enumerate() {
            *byte = (index * 31 + column % 127) as u8;
        }
    }
    let table = PackedView::new(
        &file,
        FILE_OFFSET as u64,
        3,
        2048,
        STRIDE as u64,
        PackedType::Q4K,
    )
    .unwrap();
    let first = token_row_for_vocabulary(table, 0, 3).unwrap();
    let last = token_row_for_vocabulary(table, 2, 3).unwrap();
    let repeated = token_row_for_vocabulary(table, 2, 3).unwrap();
    assert_eq!(first, &file[FILE_OFFSET..FILE_OFFSET + ROW_BYTES]);
    assert_eq!(last, &file[end - ROW_BYTES..end]);
    assert!(std::ptr::eq(
        first,
        &file[FILE_OFFSET..FILE_OFFSET + ROW_BYTES]
    ));
    assert!(std::ptr::eq(last, &file[end - ROW_BYTES..end]));
    assert!(std::ptr::eq(last, repeated));
    assert_ne!(first, last);
    for token in [3, u32::MAX] {
        let error = token_row_for_vocabulary(table, token, 3).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    let wrong_vocabulary = token_row(table, 0).unwrap_err();
    assert_eq!(wrong_vocabulary.kind(), ErrorKind::InvalidData);
    assert!(wrong_vocabulary.to_string().contains("151936"));
}

#[test]
fn rejects_wrong_encoding_and_hidden_width() {
    let file = [0; 1680];
    for (width, stride, encoding) in [(2048, 1680, PackedType::Q6K), (1024, 576, PackedType::Q4K)] {
        let table = PackedView::new(&file, 0, 1, width, stride, encoding).unwrap();
        let error = token_row_for_vocabulary(table, 0, 1).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidData);
    }
}
