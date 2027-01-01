use tetanus_arena::{Budget, Error, Mode, Plan, Value, plan};

const BUDGET: Budget = Budget {
    limit: 4096,
    resident_weights: 1024,
    state_bytes_per_token: 32,
    token_capacity: 8,
    fixed_bytes: 48,
    conversion_bytes: 128,
};

fn value(bytes: usize, alignment: usize, first_write: u64, last_use: u64) -> Value {
    Value {
        bytes,
        alignment,
        first_write,
        last_use,
        gpu_through: None,
    }
}

#[test]
fn pending_reads_pin_storage_through_completion_even_on_cancel() {
    let pending = Value {
        gpu_through: Some(4),
        ..value(16, 8, 0, 1)
    };
    // A cancel marker at step 2 only stops future work. The previous read
    // still has to drain before its storage can serve the next request.
    let schedule = [value(8, 8, 5, 5), pending, value(8, 8, 2, 4)];
    let shared = plan(BUDGET, &schedule, Mode::Reuse).unwrap();
    let isolated = plan(BUDGET, &schedule, Mode::Dedicated).unwrap();
    assert_eq!(shared.ranges(), &[0..8, 0..16, 16..24]);
    assert_eq!(isolated.ranges(), &[24..32, 0..16, 16..24]);
    assert_eq!(shared.scratch_bytes, 24);
    assert_eq!(isolated.scratch_bytes, 32);
    assert_eq!(shared.retire_after, Some(5));
    let cancelled = plan(BUDGET, &[pending], Mode::Reuse).unwrap();
    assert_eq!(cancelled.retire_after, Some(4));
}

#[test]
fn fills_interior_gap_after_expiry_and_accounts_for_trailing_padding() {
    let schedule = [
        value(3, 1, 0, 3),
        value(9, 4, 0, 0),
        value(1, 16, 0, 3),
        value(8, 8, 1, 3),
    ];
    let layout = plan(BUDGET, &schedule, Mode::Reuse).unwrap();
    assert_eq!(layout.ranges(), &[0..3, 4..13, 16..17, 8..16]);
    assert_eq!(layout.base_alignment, 16);
    assert_eq!(layout.scratch_bytes, 32);
    assert_eq!(layout.state_bytes, 256);
    assert_eq!(layout.total_bytes, 1488);
}

#[test]
fn refuses_growth_copies_and_dedicated_layout_over_the_limit() {
    let values = [value(32, 1, 0, 0), value(32, 1, 1, 1)];
    let mut budget = BUDGET;
    budget.limit = 1488;
    assert!(plan(budget, &values, Mode::Reuse).is_ok());
    let expected = Err(Error::OverBudget {
        required: 1520,
        limit: 1488,
    });
    assert_eq!(plan(budget, &values, Mode::Dedicated), expected);
    budget.token_capacity += 1;
    assert_eq!(plan(budget, &values, Mode::Reuse), expected);
    budget.token_capacity -= 1;
    budget.conversion_bytes += 32;
    assert_eq!(plan(budget, &values, Mode::Reuse), expected);
}

#[test]
fn no_scratch_still_charges_persistent_state_and_conversion() {
    let layout = plan(BUDGET, &[], Mode::Reuse).unwrap();
    assert!(layout.ranges().is_empty());
    assert_eq!(layout.scratch_bytes, 0);
    assert_eq!(layout.total_bytes, 1456);
    assert_eq!(layout.retire_after, None);
}

#[test]
fn rejects_invalid_descriptors_and_size_overflow_without_backing_storage() {
    let valid = value(1, 1, 1, 1);
    for invalid in [
        value(0, 1, 0, 0),
        value(1, 0, 0, 0),
        value(1, 3, 0, 0),
        value(1, 1, 1, 0),
        Value {
            gpu_through: Some(0),
            ..valid
        },
    ] {
        let result = plan(BUDGET, &[valid, invalid], Mode::Reuse);
        assert_eq!(result, Err(Error::InvalidValue { index: 1 }));
    }
    let mut budget = BUDGET;
    budget.token_capacity = usize::MAX;
    assert_eq!(plan(budget, &[], Mode::Reuse), Err(Error::Overflow));
    let huge = value(usize::MAX, 1, 0, u64::MAX);
    let padded = value(usize::MAX, 2, 0, 1);
    for mode in [Mode::Dedicated, Mode::Reuse] {
        assert_eq!(plan(BUDGET, &[huge], mode), Err(Error::Overflow));
        assert_eq!(plan(BUDGET, &[padded], mode), Err(Error::Overflow));
        assert_eq!(plan(BUDGET, &[huge, valid], mode), Err(Error::Overflow));
    }
}

// Check the output by replaying writes and reads, independent of placement order.
// Never recycle a byte without checking its poison marker first.
fn replay(layout: &Plan, values: &[Value], marker: u8, bytes: &mut [u8]) -> usize {
    let mut high = 0;
    for step in 0..=layout.retire_after.unwrap() {
        for (id, v) in values.iter().enumerate() {
            if step == v.first_write {
                let range = layout.ranges()[id].clone();
                high = high.max(range.end);
                assert_eq!(range.len(), v.bytes);
                assert_eq!(range.start % v.alignment, 0);
                let slot = &mut bytes[range];
                assert!(slot.iter().all(|&x| x == 0xff));
                slot.fill(marker + id as u8);
            }
        }
        for (id, v) in values.iter().enumerate() {
            let last = v.last_use.max(v.gpu_through.unwrap_or(v.last_use));
            if (v.first_write..=last).contains(&step) {
                let slot = &mut bytes[layout.ranges()[id].clone()];
                assert!(slot.iter().all(|&x| x == marker + id as u8));
                if step == last {
                    slot.fill(0xff);
                }
            }
        }
    }
    assert!(bytes.iter().all(|&x| x == 0xff));
    high
}

#[test]
fn replay_two_sessions_with_unsorted_writes_gpu_tails_and_poisoned_gaps() {
    for seed in 0..32u64 {
        let values: Vec<_> = (0..48u64)
            .map(|i| {
                let first = (i * 5 + seed) % 13;
                let size = (i * 3 + seed) % 19 + 1;
                let alignment = 1 << ((i + seed) % 5);
                Value {
                    gpu_through: Some(first + (i + seed) % 6),
                    ..value(size as usize, alignment, first, first + i % 3)
                }
            })
            .collect();
        for mode in [Mode::Reuse, Mode::Dedicated] {
            let layout = plan(BUDGET, &values, mode).unwrap();
            assert_eq!(layout, plan(BUDGET, &values, mode).unwrap());
            let mut bytes = vec![0xff; layout.scratch_bytes];
            for marker in [1, 101] {
                let high = replay(&layout, &values, marker, &mut bytes);
                assert_eq!(high.next_multiple_of(layout.base_alignment), bytes.len());
            }
        }
    }
}
