use tetanus_cli::metal_pointwise::{Error, Operation, validate};

#[test]
fn byte_ranges_fail_before_dispatch() {
    let valid = [(1, 4, 28), (1, 12, 28), (1, 20, 28)];
    assert_eq!(validate(2, valid), Ok(()));
    assert_eq!(validate(0, valid), Err(Error::InvalidCount));
    assert_eq!(validate(usize::MAX, valid), Err(Error::InvalidCount));
    assert_eq!(validate(3, valid), Err(Error::OutOfBounds(2)));
    for i in 0..3 {
        let mut bad = valid;
        bad[i].1 += 1;
        assert_eq!(validate(2, bad), Err(Error::Unaligned(i)));
        bad[i] = (1, usize::MAX - 3, usize::MAX);
        assert_eq!(validate(2, bad), Err(Error::OutOfBounds(i)));
    }
    for i in 0..2 {
        let mut bad = valid;
        bad[2].1 = bad[i].1 + 4;
        assert_eq!(validate(2, bad), Err(Error::Overlap(i)));
        bad[2].0 = 2;
        assert_eq!(validate(2, bad), Ok(()));
    }
}

// Widen the stored inputs and use the direct formula. The fixture's
// smallest gate is -100, so the independent FP64 exponential stays finite.
fn oracle(op: Operation, a: f32, b: f32) -> f64 {
    let (a, b) = (f64::from(a), f64::from(b));
    match op {
        Operation::Residual => a + b,
        Operation::SwiGlu => a * b / (1.0 + (-a).exp()),
    }
}

const INPUTS: [(f32, f32); 12] = [
    (-100., f32::from_bits(227 << 23)),
    (100., -3.),
    (-1., 2.),
    (1., -2.),
    (-0.125, -0.5),
    (0.125, 0.5),
    (-8., 16.),
    (8., -16.),
    (0., 7.),
    (0.25, 0.),
    (1.0 / 4096.0, -1.0 / 4096.0),
    (-0., 1.),
];

#[test]
fn oracle_distinguishes_operands_and_negative_overflow() {
    let (gate, up) = INPUTS[0];
    let y = oracle(Operation::SwiGlu, gate, up);
    assert!(y < -1e-12 && y > -1e-11);
    assert_eq!(gate / (1. + (-gate).exp()) * up, 0.);
    assert_ne!(y, oracle(Operation::SwiGlu, up, gate));
    for (x, y) in INPUTS {
        assert!(oracle(Operation::SwiGlu, x, y).is_finite());
        assert_eq!(oracle(Operation::Residual, x, y) as f32, x + y);
    }
}

#[cfg(target_os = "macos")]
#[path = "support/metal_error.rs"]
mod metal_error;

#[cfg(target_os = "macos")]
mod gpu {
    use super::{
        INPUTS, Operation,
        metal_error::{Verdict, compare},
        oracle,
    };
    use objc2_metal::*;
    use tetanus_cli::metal_pointwise::{BufferBinding, Error, Pointwise};

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {}

    #[test]
    #[ignore = "requires an exclusive physical Metal slot"]
    fn synthetic_pointwise() {
        objc2::rc::autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().unwrap();
            let queue = device.newCommandQueue().unwrap();
            let ops = Pointwise::new(&device).unwrap();
            for op in [Operation::Residual, Operation::SwiGlu] {
                eprintln!("{op:?} width {}", ops.thread_execution_width(op));
                for n in [1, 31, 32, 33, 2048, 6144, 6145] {
                    let mut data = vec![-919.0_f32; 3 * n + 4];
                    let offsets = [1, n + 2, 2 * n + 3];
                    let mut expected = Vec::with_capacity(n);
                    for i in 0..n {
                        let (a, b) = INPUTS[i % INPUTS.len()];
                        data[offsets[0] + i] = a;
                        data[offsets[1] + i] = b;
                        data[offsets[2] + i] = f32::NAN;
                        expected.push(oracle(op, a, b));
                    }
                    let bytes = size_of_val(&data[..]);
                    let buffer = device
                        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                        .unwrap();
                    // SAFETY: fresh shared allocation covers all initialized F32 bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr().cast::<u8>(),
                            buffer.contents().cast::<u8>().as_ptr(),
                            bytes,
                        );
                    }
                    let bindings = offsets.map(|i| BufferBinding {
                        buffer: &buffer,
                        offset: 4 * i,
                    });
                    let command = queue.commandBuffer().unwrap();
                    let encoder = command.computeCommandEncoder().unwrap();
                    let mut overlap = bindings;
                    overlap[2] = bindings[1];
                    // SAFETY: same-device allocation retained and untouched through
                    // completion. Overlap must be rejected before any dispatch.
                    unsafe {
                        assert_eq!(ops.encode(&encoder, op, n, overlap), Err(Error::Overlap(1)));
                        ops.encode(&encoder, op, n, bindings).unwrap();
                    }
                    encoder.endEncoding();
                    command.commit();
                    command.waitUntilCompleted();
                    assert_eq!(
                        command.status(),
                        MTLCommandBufferStatus::Completed,
                        "{:?}",
                        command.error()
                    );
                    // SAFETY: all bytes initialized, command completed, buffer alive
                    // and unmodified for the lifetime of this shared read.
                    let actual = unsafe {
                        std::slice::from_raw_parts(
                            buffer.contents().cast::<f32>().as_ptr(),
                            data.len(),
                        )
                    };
                    let start = offsets[2];
                    assert!(
                        actual[..start]
                            .iter()
                            .zip(&data)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert_eq!(actual.last(), data.last());
                    let result = &actual[start..start + n];
                    let stats = compare(result, &expected, None).unwrap();
                    assert_eq!(stats.verdict, Verdict::Unchecked);
                    for (i, (&y, &r)) in result.iter().zip(&expected).enumerate() {
                        // For gate=100 the denominator rounds to exactly 1.
                        if op == Operation::Residual
                            || r == 0.0
                            || INPUTS[i % INPUTS.len()].0 == 100.0
                        {
                            assert_eq!(y, r as f32, "{op:?} n={n} index={i}");
                        } else {
                            assert_eq!(y.signum(), r.signum() as f32);
                            assert_ne!(y, 0.);
                        }
                    }
                    let worst = result
                        .iter()
                        .zip(&expected)
                        .position(|(&y, &r)| (f64::from(y) - r).abs() == stats.max_abs)
                        .unwrap();
                    println!("{op:?} {stats:?} worst={worst}");
                }
            }
        });
    }
}
