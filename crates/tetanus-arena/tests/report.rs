//! Explicitly queued host-only E08 planning report. No model or GPU required.

use std::hint::black_box;
use std::time::Instant;
use tetanus_arena::{Budget, Mode, Value, plan};

#[test]
#[ignore = "run only in the reserved measurement window, in release mode"]
fn report() {
    let budget = Budget {
        limit: 256 << 20,
        resident_weights: 128 << 20,
        state_bytes_per_token: 16 << 10,
        token_capacity: 4096,
        fixed_bytes: 1 << 20,
        conversion_bytes: 8 << 20,
    };
    let mut graph = Vec::new();
    for layer in 0..28 {
        for op in 0..8 {
            let first = 8 * layer + op;
            graph.push(Value {
                bytes: 4096 * (1 + op as usize),
                alignment: 256,
                first_write: first,
                last_use: first + 1,
                gpu_through: Some(first + 3),
            });
        }
    }

    println!("pair,mode,plans,elapsed_ns,scratch_bytes,touched_high_bytes,total_bytes");
    for pair in 0..=20 {
        let mut modes = [Mode::Dedicated, Mode::Reuse];
        if pair % 2 == 1 {
            modes.reverse();
        }
        for mode in modes {
            let layout = plan(budget, &graph, mode).unwrap();
            let mut scratch = vec![0u8; layout.scratch_bytes];
            let mut high = 0;
            for range in layout.ranges() {
                scratch[range.clone()].fill(1);
                high = high.max(range.end);
            }
            black_box(scratch);
            assert_eq!(high, layout.scratch_bytes);
            let start = Instant::now();
            for _ in 0..1000 {
                black_box(plan(budget, black_box(&graph), mode).unwrap());
            }
            let elapsed = start.elapsed().as_nanos();
            if pair != 0 {
                println!(
                    "{pair},{mode:?},1000,{elapsed},{},{high},{}",
                    layout.scratch_bytes, layout.total_bytes
                );
            }
        }
    }
}
