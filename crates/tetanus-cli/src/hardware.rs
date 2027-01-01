use std::{
    fs::{self, File, OpenOptions},
    hint::black_box,
    io::{self, Read, Seek, Write},
    os::{fd::AsRawFd, raw::c_int},
    path::PathBuf,
    process::Command,
    time::Instant,
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState, NSString};
use objc2_metal::*;

const COLS: usize = 4096;
const WARMUPS: usize = 5;
const REPETITIONS: usize = 30;
const SEED: u64 = 1;
const BLOCK_BYTES: usize = 1024 * 1024;
const FILE_BLOCKS: usize = 256;
const F_NOCACHE: c_int = 48;

unsafe extern "C" {
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

#[derive(Default)]
struct Samples {
    host: Vec<f64>,
    gpu: Vec<f64>,
}

impl Samples {
    fn record(&mut self, iteration: usize, host: f64, gpu: Option<f64>) {
        if iteration >= WARMUPS {
            self.host.push(host);
            self.gpu.extend(gpu);
        }
    }

    fn report(&self, name: &str, rows: usize, bytes: usize) -> f64 {
        let (host, host_p95) = quantiles(&self.host);
        let (gpu, gpu_p95) = if self.gpu.len() == self.host.len() {
            let (median, p95) = quantiles(&self.gpu);
            (Some(median), Some(p95))
        } else {
            (None, None)
        };
        let digits = |value: Option<f64>| value.map_or(String::new(), |v| format!("{v:.9}"));
        println!(
            "{name},{rows},{bytes},{},{host:.9},{host_p95:.9},{},{},{:.3},{}",
            self.host.len(),
            digits(gpu),
            digits(gpu_p95),
            bytes as f64 / host,
            gpu.map_or(String::new(), |seconds| format!(
                "{:.3}",
                bytes as f64 / seconds
            ))
        );
        host
    }
}

fn quantiles(samples: &[f64]) -> (f64, f64) {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let count = sorted.len();
    let median = (sorted[(count - 1) / 2] + sorted[count / 2]) / 2.0;
    (median, sorted[(count * 95).div_ceil(100) - 1])
}

struct Synthetic(u64);

impl Synthetic {
    fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn float(&mut self) -> f32 {
        ((self.word() >> 48) as f32 - 32768.0) / 32768.0
    }
}

fn shell_output(program: &str, arguments: &[&str]) -> Result<String, String> {
    let output = Command::new(program)
        .args(arguments)
        .output()
        .map_err(|e| format!("{program}: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "{program}: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    String::from_utf8(output.stdout).map_err(|e| e.to_string())
}

pub(crate) fn swap_outs() -> Result<u64, String> {
    shell_output("/usr/bin/vm_stat", &[])?
        .lines()
        .find_map(|line| line.strip_prefix("Swapouts:"))
        .and_then(|value| value.trim().trim_end_matches('.').parse().ok())
        .ok_or_else(|| "could not read cumulative swap-outs from vm_stat".into())
}

fn check_conditions(initial_swap_outs: u64) -> Result<(), String> {
    let thermal = NSProcessInfo::processInfo().thermalState();
    if thermal.0 >= NSProcessInfoThermalState::Serious.0 {
        return Err(format!("thermal state reached {}", thermal.0));
    }
    let swap_outs = swap_outs()?;
    if swap_outs > initial_swap_outs {
        return Err(format!(
            "swap-outs rose from {initial_swap_outs} to {swap_outs} pages"
        ));
    }
    // The pressure-level sysctl can be restricted, including inside the Codex sandbox.
    if let Ok(level) = shell_output(
        "/usr/sbin/sysctl",
        &["-n", "kern.memorystatus_vm_pressure_level"],
    ) && matches!(level.trim(), "2" | "4")
    {
        return Err(format!(
            "macOS reported memory pressure level {}",
            level.trim()
        ));
    }
    let free = shell_output("/usr/bin/memory_pressure", &["-Q"])?
        .lines()
        .find_map(|line| line.strip_prefix("System-wide memory free percentage:"))
        .and_then(|value| value.trim().trim_end_matches('%').parse::<u32>().ok())
        .ok_or("could not read macOS memory free percentage")?;
    if free < 10 {
        return Err(format!("memory pressure query reported {free}% free"));
    }
    Ok(())
}

fn make_pipeline(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    name: &str,
) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
    let kernel = library
        .newFunctionWithName(&NSString::from_str(name))
        .ok_or_else(|| format!("missing Metal kernel {name}"))?;
    device
        .newComputePipelineStateWithFunction_error(&kernel)
        .map_err(|e| e.to_string())
}

fn buffer(
    device: &ProtocolObject<dyn MTLDevice>,
    elements: usize,
) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, String> {
    device
        .newBufferWithLength_options(
            elements * size_of::<u32>(),
            MTLResourceOptions::StorageModeShared,
        )
        .ok_or_else(|| format!("Metal allocation failed for {elements} words"))
}

struct Shape {
    rows: usize,
    matrix: Retained<ProtocolObject<dyn MTLBuffer>>,
    vector: Retained<ProtocolObject<dyn MTLBuffer>>,
    output: Retained<ProtocolObject<dyn MTLBuffer>>,
}

impl Shape {
    fn new(device: &ProtocolObject<dyn MTLDevice>, rows: usize) -> Result<Self, String> {
        let matrix = buffer(device, rows * COLS)?;
        let vector = buffer(device, COLS)?;
        let output = buffer(device, rows)?;
        let mut random = Synthetic(SEED);
        // SAFETY: these fresh shared buffers are aligned, sized for the writes and are not in flight.
        unsafe {
            for i in 0..COLS {
                vector
                    .contents()
                    .cast::<f32>()
                    .as_ptr()
                    .add(i)
                    .write(random.float());
            }
            for i in 0..rows * COLS {
                matrix
                    .contents()
                    .cast::<f32>()
                    .as_ptr()
                    .add(i)
                    .write(random.float());
            }
        }
        Ok(Self {
            rows,
            matrix,
            vector,
            output,
        })
    }

    fn inputs(&self) -> (&[f32], &[f32]) {
        // SAFETY: initialized shared buffers remain read-only through all CPU and GPU uses.
        unsafe {
            (
                std::slice::from_raw_parts(
                    self.matrix.contents().cast().as_ptr(),
                    self.rows * COLS,
                ),
                std::slice::from_raw_parts(self.vector.contents().cast().as_ptr(), COLS),
            )
        }
    }
}

fn metal_dispatch(
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    shape: Option<&Shape>,
    timed: bool,
) -> Result<(f64, Option<f64>), String> {
    objc2::rc::autoreleasepool(|_| {
        let start = timed.then(Instant::now);
        let command = queue.commandBuffer().ok_or("no Metal command buffer")?;
        let encoder = command
            .computeCommandEncoder()
            .ok_or("no Metal compute encoder")?;
        encoder.setComputePipelineState(pipeline);
        // SAFETY: each bound buffer covers every index the kernel reads or writes.
        // Each group has exactly one SIMD group and produces one row.
        unsafe {
            if let Some(shape) = shape {
                encoder.setBuffer_offset_atIndex(Some(&shape.matrix), 0, 0);
                encoder.setBuffer_offset_atIndex(Some(&shape.vector), 0, 1);
                encoder.setBuffer_offset_atIndex(Some(&shape.output), 0, 2);
            }
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: shape.map_or(1, |shape| shape.rows),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: pipeline.threadExecutionWidth(),
                    height: 1,
                    depth: 1,
                },
            );
        }
        encoder.endEncoding();
        command.commit();
        command.waitUntilCompleted();
        let host = start.map(|start| start.elapsed().as_secs_f64());
        if command.status() != MTLCommandBufferStatus::Completed {
            return Err(format!("Metal dispatch failed: {:?}", command.error()));
        }
        let Some(host) = host else {
            return Ok((0.0, None));
        };
        let start_gpu = command.GPUStartTime();
        let gpu = command.GPUEndTime() - start_gpu;
        Ok((
            host,
            (start_gpu > 0.0 && gpu.is_finite() && gpu > 0.0).then_some(gpu),
        ))
    })
}

fn scalar(matrix: &[f32], vector: &[f32], output: &mut [f32]) {
    for (row, value) in matrix.as_chunks::<COLS>().0.iter().zip(output) {
        *value = row
            .iter()
            .zip(vector)
            .map(|(&weight, &input)| weight * input)
            .sum();
    }
}

fn validate_dot(
    row: usize,
    label: &str,
    value: f32,
    reference: f64,
    magnitude: f64,
) -> Result<(), String> {
    let error = (f64::from(value) - reference).abs();
    let threshold = 1e-5 + 1e-4 * magnitude;
    if !error.is_finite() || error > threshold {
        return Err(format!(
            "{label} row {row}: {value} versus {reference}, tolerance {threshold}"
        ));
    }
    Ok(())
}

fn validate_matrix(shape: &Shape, cpu: &[f32]) -> Result<(), String> {
    let (matrix, vector) = shape.inputs();
    // SAFETY: a completed matrix dispatch initialized exactly rows F32 values.
    let gpu = unsafe {
        std::slice::from_raw_parts(shape.output.contents().cast::<f32>().as_ptr(), shape.rows)
    };
    for (i, row) in matrix.as_chunks::<COLS>().0.iter().enumerate() {
        let (reference, magnitude) =
            row.iter()
                .zip(vector)
                .fold((0.0, 0.0), |(sum, abs), (&weight, &input)| {
                    let product = f64::from(weight) * f64::from(input);
                    (sum + product, abs + product.abs())
                });
        validate_dot(i, "scalar", cpu[i], reference, magnitude)?;
        validate_dot(i, "Metal", gpu[i], reference, magnitude)?;
    }
    Ok(())
}

fn validate_scan(shape: &Shape) -> Result<(), String> {
    let (matrix, _) = shape.inputs();
    // SAFETY: a completed stream dispatch initialized exactly rows U32 checksums.
    let gpu = unsafe {
        std::slice::from_raw_parts(shape.output.contents().cast::<u32>().as_ptr(), shape.rows)
    };
    for (i, row) in matrix.as_chunks::<COLS>().0.iter().enumerate() {
        let expected = row
            .iter()
            .fold(0u32, |sum, value| sum.wrapping_add(value.to_bits()));
        if expected != gpu[i] {
            return Err(format!(
                "stream checksum failed at row {i}: {} versus {expected}",
                gpu[i]
            ));
        }
    }
    Ok(())
}

fn validate_shape(
    shape: &Shape,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipelines: &Pipelines,
    cpu: &mut [f32],
) -> Result<(), String> {
    let (matrix, vector) = shape.inputs();
    scalar(matrix, vector, cpu);
    metal_dispatch(queue, &pipelines[0], Some(shape), false)?;
    validate_matrix(shape, cpu)?;
    metal_dispatch(queue, &pipelines[1], Some(shape), false)?;
    validate_scan(shape)
}

fn measure_shape(
    shape: &Shape,
    queue: &ProtocolObject<dyn MTLCommandQueue>,
    pipelines: &Pipelines,
    initial_swap_outs: u64,
) -> Result<(), String> {
    let (matrix, vector) = shape.inputs();
    let mut cpu = vec![0.0; shape.rows];
    validate_shape(shape, queue, pipelines, &mut cpu)?;

    let mut samples: [Samples; 4] = std::array::from_fn(|_| Samples::default());
    for iteration in 0..WARMUPS + REPETITIONS {
        check_conditions(initial_swap_outs)?;
        let order = if iteration % 2 == 0 {
            [0, 1, 2, 3]
        } else {
            [3, 2, 1, 0]
        };
        for operation in order {
            let (host, gpu) = match operation {
                0 | 1 => metal_dispatch(queue, &pipelines[operation], Some(shape), true)?,
                2 => metal_dispatch(queue, &pipelines[operation], None, true)?,
                _ => {
                    let start = Instant::now();
                    scalar(black_box(matrix), black_box(vector), black_box(&mut cpu));
                    black_box(&cpu);
                    (start.elapsed().as_secs_f64(), None)
                }
            };
            samples[operation].record(iteration, host, gpu);
        }
    }
    check_conditions(initial_swap_outs)?;
    let bytes = size_of_val(matrix);
    let matrix_host = samples[0].report("metal_matvec", shape.rows, bytes);
    let scan_host = samples[1].report("metal_stream_checksum", shape.rows, bytes);
    samples[2].report("metal_empty_dispatch", shape.rows, 0);
    samples[3].report("rust_scalar_matvec", shape.rows, bytes);
    if shape.rows >= 4096 {
        let full_gpu = samples[..2]
            .iter()
            .all(|sample| sample.gpu.len() == REPETITIONS);
        let (matrix_seconds, scan_seconds) = if full_gpu {
            (quantiles(&samples[0].gpu).0, quantiles(&samples[1].gpu).0)
        } else {
            (matrix_host, scan_host)
        };
        let clock = if full_gpu { "GPU" } else { "host" };
        eprintln!(
            "{} rows: matrix/scan throughput ratio {:.3} ({clock})",
            shape.rows,
            scan_seconds / matrix_seconds
        );
    }
    Ok(())
}

struct Scratch(PathBuf);

impl Scratch {
    fn create() -> io::Result<(Self, File)> {
        let path =
            std::env::temp_dir().join(format!("tetanus-hardware-{}.bin", std::process::id()));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok((Self(path), file))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.0) {
            eprintln!(
                "could not remove scratch file {}: {error}",
                self.0.display()
            );
        }
    }
}

fn nocache(file: &File) -> io::Result<()> {
    // SAFETY: fd is live and Darwin's F_NOCACHE accepts a C int flag.
    if unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as c_int) } == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn fill_block(random: &mut Synthetic, block: &mut [u8]) {
    for bytes in block.as_chunks_mut::<{ size_of::<u64>() }>().0 {
        bytes.copy_from_slice(&random.word().to_le_bytes());
    }
}

fn verify_file(file: &mut File, block: &mut [u8]) -> io::Result<()> {
    file.rewind()?;
    let mut random = Synthetic(SEED);
    let mut expected = vec![0; block.len()];
    for index in 0..FILE_BLOCKS {
        file.read_exact(block)?;
        fill_block(&mut random, &mut expected);
        if block != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("synthetic file differs in block {index}"),
            ));
        }
    }
    Ok(())
}

fn storage(initial_swap_outs: u64) -> Result<(), String> {
    check_conditions(initial_swap_outs)?;
    let (scratch, mut writer) =
        Scratch::create().map_err(|e| format!("create scratch file: {e}"))?;
    let mut block = vec![0u8; BLOCK_BYTES];
    let mut random = Synthetic(SEED);
    let mut buffered = File::open(&scratch.0).map_err(|e| e.to_string())?;
    let mut hinted = File::open(&scratch.0).map_err(|e| e.to_string())?;
    nocache(&hinted).map_err(|e| format!("F_NOCACHE: {e}"))?;
    for index in 0..FILE_BLOCKS {
        if index % 32 == 0 {
            check_conditions(initial_swap_outs)?;
        }
        fill_block(&mut random, &mut block);
        writer
            .write_all(&block)
            .map_err(|e| format!("stage synthetic file: {e}"))?;
    }
    writer
        .sync_all()
        .map_err(|e| format!("sync synthetic file: {e}"))?;
    drop(writer);

    verify_file(&mut buffered, &mut block).map_err(|e| format!("buffered validation: {e}"))?;
    verify_file(&mut hinted, &mut block).map_err(|e| format!("F_NOCACHE validation: {e}"))?;
    let mut files = [buffered, hinted];
    let mut samples = [Samples::default(), Samples::default()];
    for iteration in 0..WARMUPS + REPETITIONS {
        check_conditions(initial_swap_outs)?;
        let order = if iteration % 2 == 0 { [0, 1] } else { [1, 0] };
        for operation in order {
            let file = &mut files[operation];
            file.rewind().map_err(|e| e.to_string())?;
            let start = Instant::now();
            for _ in 0..FILE_BLOCKS {
                file.read_exact(&mut block)
                    .map_err(|e| format!("read synthetic file: {e}"))?;
            }
            samples[operation].record(iteration, start.elapsed().as_secs_f64(), None);
        }
    }
    check_conditions(initial_swap_outs)?;
    for file in &mut files {
        verify_file(file, &mut block).map_err(|e| e.to_string())?;
    }
    let bytes = BLOCK_BYTES * FILE_BLOCKS;
    samples[0].report("file_read_buffered_warm", 0, bytes);
    samples[1].report("file_read_f_nocache_hint", 0, bytes);
    Ok(())
}

type Pipelines = [Retained<ProtocolObject<dyn MTLComputePipelineState>>; 3];

fn hardware_pipelines(device: &ProtocolObject<dyn MTLDevice>) -> Result<Pipelines, String> {
    let library = device
        .newLibraryWithSource_options_error(
            &NSString::from_str(include_str!("hardware.metal")),
            None,
        )
        .map_err(|e| e.to_string())?;
    Ok([
        make_pipeline(device, &library, "matrix_vector")?,
        make_pipeline(device, &library, "stream_checksum")?,
        make_pipeline(device, &library, "empty_dispatch")?,
    ])
}

pub fn check() -> Result<(), String> {
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device visible")?;
    let pipelines = hardware_pipelines(&device)?;
    let queue = device.newCommandQueue().ok_or("no Metal command queue")?;
    let shape = Shape::new(&device, 1024)?;
    validate_shape(&shape, &queue, &pipelines, &mut vec![0.0; shape.rows])?;
    metal_dispatch(&queue, &pipelines[2], None, false)?;
    println!("Metal hardware kernels passed F32 matvec and stream checksum validation");
    Ok(())
}

pub fn run() -> Result<(), String> {
    if cfg!(debug_assertions) {
        return Err(
            "run the hardware benchmark with cargo run --release --locked -- hardware".into(),
        );
    }
    let initial_swap_outs = swap_outs()?;
    let thermal = NSProcessInfo::processInfo().thermalState();
    eprintln!(
        "seed={SEED}, initial_swap_outs_pages={initial_swap_outs}, initial_thermal_state={}",
        thermal.0
    );
    check_conditions(initial_swap_outs)?;
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device visible")?;
    eprintln!(
        "Metal device={}, recommended_working_set_bytes={}",
        device.name(),
        device.recommendedMaxWorkingSetSize()
    );
    let pipelines = hardware_pipelines(&device)?;
    let queue = device.newCommandQueue().ok_or("no Metal command queue")?;
    println!(
        "operation,rows,logical_bytes,samples,host_median_s,host_p95_s,gpu_median_s,gpu_p95_s,logical_bytes_per_host_s,logical_bytes_per_gpu_s"
    );
    for rows in [1024, 4096, 16384] {
        check_conditions(initial_swap_outs)?;
        eprintln!("starting Metal shape {rows}x{COLS}");
        let shape = Shape::new(&device, rows)?;
        measure_shape(&shape, &queue, &pipelines, initial_swap_outs)?;
    }
    eprintln!("starting 256 MiB synthetic sequential reads; physical device bytes unobserved");
    storage(initial_swap_outs)?;
    eprintln!("finished all hardware controls");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_use_middle_average_and_nearest_rank() {
        let samples: Vec<_> = (1..=30).rev().map(f64::from).collect();
        assert_eq!(quantiles(&samples), (15.5, 29.0));
    }

    #[test]
    fn numerical_gate_rejects_nonfinite_and_out_of_tolerance() {
        assert!(validate_dot(0, "test", f32::NAN, 0.0, 1.0).is_err());
        assert!(validate_dot(0, "test", 0.001, 0.0, 1.0).is_err());
        assert!(validate_dot(0, "test", 0.0001, 0.0, 1.0).is_ok());
    }

    #[test]
    fn seed_repeats_and_advances_between_blocks() {
        let mut first = [0; 16];
        let mut second = [0; 16];
        let mut random = Synthetic(SEED);
        fill_block(&mut random, &mut first);
        fill_block(&mut random, &mut second);
        assert_ne!(first, second);
        fill_block(&mut Synthetic(SEED), &mut second);
        assert_eq!(first, second);
    }
}
