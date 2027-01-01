#[path = "support/activation_ledger.rs"]
mod activation_ledger;

use activation_ledger::ledger;

#[test]
fn registered_capture_schedules() {
    println!(
        "width\tarm\tuseful_f32\tpayload\ttransport_metadata\tcapture_or_tile\tlocal_metadata\treduction\tsession_scratch\tpeak"
    );
    for (width, useful, expected) in [
        (4, 112, [(192, 36, 280), (112, 24, 195), (32, 0, 159)]),
        (
            257,
            7196,
            [(12336, 36, 15460), (7196, 24, 10315), (2056, 0, 8255)],
        ),
    ] {
        let sizes = ledger(width, 4, &[1, 2, 4], 3).unwrap();
        assert_eq!(sizes.useful_activation, useful);
        let arms = [
            ("padded", sizes.padded),
            ("compact", sizes.compact),
            ("streamed", sizes.streamed),
        ];
        for ((name, arm), (payload, transport_metadata, peak)) in arms.into_iter().zip(expected) {
            assert_eq!(
                (arm.payload, arm.transport_metadata, arm.peak),
                (payload, transport_metadata, peak),
                "width {width}, arm {name}"
            );
            println!(
                "{width}\t{name}\t{useful}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                arm.payload,
                arm.transport_metadata,
                arm.capture_or_tile,
                arm.local_metadata,
                arm.reduction,
                arm.session_scratch,
                arm.peak
            );
        }
    }
}

#[test]
fn one_row_can_cost_more_to_summarize() {
    let sizes = ledger(4, 1, &[1], 1).unwrap();
    assert_eq!(sizes.compact.payload, 16);
    assert_eq!(sizes.streamed.payload, 32);
    assert_eq!(sizes.compact.peak, 77);
    assert_eq!(sizes.streamed.peak, 109);
}

#[test]
fn rejects_invalid_shapes_and_byte_overflow() {
    assert!(ledger(0, 4, &[1], 1).is_none());
    assert!(ledger(4, 4, &[], 1).is_none());
    assert!(ledger(4, 4, &[0], 1).is_none());
    assert!(ledger(4, 4, &[5], 1).is_none());
    assert!(ledger(4, 4, &[1], 0).is_none());
    assert!(ledger(4, usize::MAX, &[1, 1], 1).is_none());
    assert!(ledger(usize::MAX, 4, &[1], 1).is_none());
    assert!(ledger(4, 4, &[1], usize::MAX).is_none());
    assert!(ledger(4, usize::MAX / 16, &[1], 1).is_none());
}

#[test]
fn block_zero_width_excludes_toy_session_scratch() {
    for (rows, tile, expected) in [
        (1, 1, (24576, 73737, 122889)),
        (1, 3, (24576, 73737, 172043)),
        (3, 3, (73728, 122891, 172043)),
    ] {
        let sizes = ledger(6144, rows, &[rows], tile).unwrap();
        assert_eq!(sizes.streamed.payload, 49152);
        assert_eq!(
            (
                sizes.compact.payload,
                sizes.compact.peak - sizes.compact.session_scratch,
                sizes.streamed.peak - sizes.streamed.session_scratch,
            ),
            expected,
            "rows {rows}, tile {tile}"
        );
    }
}
