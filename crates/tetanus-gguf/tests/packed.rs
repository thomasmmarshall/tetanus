use tetanus_gguf::{Header, PackedType, PackedView, Tensor, packed_views};

#[test]
fn borrows_padded_rows_without_charging_a_final_stride() {
    for (format, length) in [(PackedType::Q4K, 144), (PackedType::Q6K, 210)] {
        let stride = length + 13;
        let offset = 32;
        let mut file = vec![0; offset + stride + length];
        file[offset..offset + length].fill(17);
        file[offset + stride..].fill(48);
        let view = PackedView::new(&file, offset as u64, 2, 256, stride as u64, format).unwrap();
        assert_eq!(view.bytes(), &file[offset..]);
        assert_eq!(view.file_offset(), 32);
        assert_eq!((view.n(), view.k()), (2, 256));
        assert_eq!(view.stride_bytes(), stride as u64);
        assert_eq!(view.row_payload_bytes(), length as u64);
        assert_eq!(view.encoding(), format);
        assert_eq!(view.row(0).unwrap(), vec![17; length]);
        assert_eq!(
            view.row(1).unwrap().as_ptr(),
            file[offset + stride..].as_ptr()
        );
        assert_eq!(view.row(2), None);
        assert!(
            PackedView::new(&file[..file.len() - 1], 32, 2, 256, stride as u64, format).is_err()
        );
    }
}

#[test]
fn rejects_invalid_geometry_and_overflow() {
    let file = [0; 512];
    for (start, rows, width, stride) in [
        (0, 0, 256, 144),
        (0, 1, 0, 144),
        (0, 1, 255, 144),
        (0, 2, 256, 143),
        (u64::MAX, 1, 256, 144),
        (0, 3, 256, u64::MAX),
        (0, 2, 256, u64::MAX),
    ] {
        assert!(PackedView::new(&file, start, rows, width, stride, PackedType::Q4K).is_err());
    }
}

fn tensor(name: &str, offset: u64) -> Tensor {
    Tensor {
        name: name.into(),
        dimensions: vec![8],
        block_elements: 1,
        block_bytes: 4,
        dtype: "F32",
        elements: 8,
        bytes: 32,
        offset,
    }
}

#[test]
fn checks_descriptor_rank_type_and_extent() {
    let file = [0; 64];
    let mut tensor = tensor("norm", 32);
    let vector = PackedView::from_tensor(&file, &tensor).unwrap();
    assert_eq!((vector.n(), vector.k()), (1, 8));
    tensor.dimensions = vec![4, 2];
    assert_eq!(
        PackedView::from_tensor(&file, &tensor)
            .unwrap()
            .row(1)
            .unwrap()
            .len(),
        16
    );
    tensor.dimensions = vec![4, 2, 1];
    assert!(PackedView::from_tensor(&file, &tensor).is_err());
    tensor.dimensions = vec![u64::from(u32::MAX) + 1];
    assert!(PackedView::from_tensor(&file, &tensor).is_err());
    tensor.dimensions = vec![8];
    tensor.dtype = "F16";
    assert!(PackedView::from_tensor(&file, &tensor).is_err());
    tensor.dtype = "F32";
    tensor.bytes -= 1;
    assert!(PackedView::from_tensor(&file, &tensor).is_err());
    tensor.bytes += 1;
    tensor.block_elements = 0;
    assert!(PackedView::from_tensor(&file, &tensor).is_err());
}

#[test]
fn preserves_directory_order_and_rejects_duplicated_physical_ranges() {
    let file = [0; 96];
    let mut header = Header {
        architecture: "synthetic".into(),
        block_count: None,
        expert_count: None,
        expert_used_count: None,
        expert_shared_count: None,
        directory_end: 24,
        data_offset: 32,
        tensors: vec![tensor("second", 64), tensor("first", 32)],
        integer_metadata: Default::default(),
        float32_metadata: Default::default(),
    };
    let views = packed_views(&file, &header).unwrap();
    assert_eq!(
        views
            .iter()
            .map(PackedView::file_offset)
            .collect::<Vec<_>>(),
        [64, 32]
    );
    let alias = views[1];
    assert_eq!(alias.bytes().as_ptr(), views[1].bytes().as_ptr());
    for invalid_offset in [31, 33, 64, 65] {
        header.tensors[1].offset = invalid_offset;
        assert!(packed_views(&file, &header).is_err());
    }
}
