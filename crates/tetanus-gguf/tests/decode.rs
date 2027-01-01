use tetanus_gguf::{PackedType, PackedView};

#[test]
fn f32_uses_the_requested_little_endian_row_and_preserves_output_on_error() {
    let mut file = [0xa5; 29];
    file[19..27].copy_from_slice(&[0, 0, 0, 0x80, 0, 0, 0x60, 0xc0]);
    let view = PackedView::new(&file, 7, 2, 2, 12, PackedType::F32).unwrap();
    let mut row = [42.0; 2];
    view.decode_row_f32(1, &mut row).unwrap();
    assert_eq!(row.map(f32::to_bits), [0x8000_0000, 0xc060_0000]);
    for index in [2, u32::MAX] {
        assert!(view.decode_row_f32(index, &mut row).is_err());
    }
    assert!(view.decode_row_f32(1, &mut row[..1]).is_err());
    assert_eq!(row.map(f32::to_bits), [0x8000_0000, 0xc060_0000]);
}

#[test]
fn q4k_decodes_high_coefficients_affine_minima_and_block_stride() {
    let mut block = [0; 144];
    // d = 0.5, dmin = 1. Group 0: s=2,m=3. Group 4: s=33,m=20.
    block[..16].copy_from_slice(&[
        0x00, 0x38, 0x00, 0x3c, 0x82, 1, 0, 0, 0x43, 2, 0, 0, 0x41, 0, 0, 0,
    ]);
    block[16..48].fill(0x75);
    block[80..112].fill(2);
    let mut file = vec![0x77; 13];
    file.extend(block);
    block[0..2].copy_from_slice(&[0, 0xb8]); // d = -0.5 for the next block.
    file.extend(block);
    let view = PackedView::new(&file, 13, 1, 512, 288, PackedType::Q4K).unwrap();
    let mut row = [42.0; 512];
    view.decode_row_f32(0, &mut row).unwrap();
    for (group, expected) in row.as_chunks::<32>().0.iter().zip([
        2.0, 1.5, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, -8.0, -5.5, 0.0, 0.0, -53.0, 0.0, 0.0, 0.0,
    ]) {
        assert_eq!(*group, [expected; 32]);
    }
}

#[test]
fn q6k_decodes_all_planes_and_signed_scales_across_halves() {
    let mut bytes = [0; 210];
    bytes[..32].fill(0x21);
    bytes[32..64].fill(0x43);
    bytes[64..96].fill(0x65);
    bytes[96..128].fill(0x87);
    bytes[128..192].fill(0b11_10_01_00);
    bytes[192..208].copy_from_slice(&[
        1, 254, 3, 252, 5, 250, 7, 248, 9, 246, 11, 244, 13, 242, 15, 240,
    ]);
    bytes[208..].copy_from_slice(&[0, 0x38]); // d = 0.5.
    let view = PackedView::new(&bytes, 0, 1, 256, 210, PackedType::Q6K).unwrap();
    let mut row = [42.0; 256];
    view.decode_row_f32(0, &mut row).unwrap();
    for (group, expected) in row.as_chunks::<16>().0.iter().zip([
        -15.5, 31.0, -19.5, 26.0, 5.0, -6.0, 70.0, -80.0, -121.5, 135.0, -49.5, 54.0, 39.0, -42.0,
        180.0, -192.0,
    ]) {
        assert_eq!(*group, [expected; 16]);
    }
}
