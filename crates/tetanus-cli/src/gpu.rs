use objc2_foundation::NSString;
use objc2_metal::*;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub fn check() -> Result<(), String> {
    let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device visible")?;
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(include_str!("check.metal")), None)
        .map_err(|e| e.to_string())?;
    let kernel = library
        .newFunctionWithName(&NSString::from_str("check"))
        .ok_or("missing kernel")?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&kernel)
        .map_err(|e| e.to_string())?;
    let expected = [1u32, 4, 9, 16];
    let buffer = device
        .newBufferWithLength_options(
            size_of_val(&expected),
            MTLResourceOptions::StorageModeShared,
        )
        .ok_or("allocation failed")?;
    let queue = device.newCommandQueue().ok_or("no command queue")?;
    let command = queue.commandBuffer().ok_or("no command buffer")?;
    let encoder = command
        .computeCommandEncoder()
        .ok_or("no compute encoder")?;
    encoder.setComputePipelineState(&pipeline);
    let size = MTLSize {
        width: expected.len(),
        height: 1,
        depth: 1,
    };
    // SAFETY: one thread per allocated uint, bound at index zero, no CPU access in flight.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(&buffer), 0, 0);
        encoder.dispatchThreads_threadsPerThreadgroup(size, size);
    }
    encoder.endEncoding();
    command.commit();
    command.waitUntilCompleted();
    if command.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("Metal execution failed: {:?}", command.error()));
    }
    // SAFETY: shared storage is aligned and the completed kernel wrote all four elements.
    let actual = unsafe { buffer.contents().cast::<[u32; 4]>().read() };
    if actual != expected {
        return Err(format!("expected {expected:?}, received {actual:?}"));
    }
    println!("{}: Metal compute passed {actual:?}", device.name());
    Ok(())
}
