//! Native host counters for test-only phase logging. The process footprint
//! pair is captured together, while the system counters are read separately.

use std::io;
use std::mem::{MaybeUninit, offset_of, size_of};
use std::ptr;

pub(super) struct Snapshot {
    pub(super) phys_footprint_bytes: u64,
    pub(super) lifetime_max_phys_footprint_bytes: u64,
    pub(super) pressure_level: u64,
    pub(super) swapouts_pages: u64,
    pub(super) page_bytes: u64,
}

pub(super) fn snapshot() -> io::Result<Snapshot> {
    let mut usage = MaybeUninit::<libc::rusage_info_v4>::uninit();
    // SAFETY: The output points to writable storage for the requested V4 ABI.
    let status = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            usage.as_mut_ptr().cast(),
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: A successful V4 query initialized the V4 result.
    let usage = unsafe { usage.assume_init() };
    Ok(Snapshot {
        phys_footprint_bytes: usage.ri_phys_footprint,
        lifetime_max_phys_footprint_bytes: usage.ri_lifetime_max_phys_footprint,
        pressure_level: pressure_level()?,
        swapouts_pages: swapouts()?,
        page_bytes: page_bytes()?,
    })
}

pub(super) fn page_bytes() -> io::Result<u64> {
    // SAFETY: sysconf accepts this constant and takes no pointers.
    let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(page_bytes)
        .ok()
        .filter(|bytes| *bytes != 0)
        .ok_or_else(|| io::Error::other("sysconf returned an invalid page size"))
}

fn pressure_level() -> io::Result<u64> {
    let mut level: libc::c_int = 0;
    let mut size = size_of::<libc::c_int>();
    // SAFETY: The name is NUL terminated and size describes the writable
    // output buffer. A null new-value pointer requests a read.
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_vm_pressure_level".as_ptr(),
            ptr::from_mut(&mut level).cast(),
            &mut size,
            ptr::null_mut(),
            0,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    validate_pressure(level, size)
}

fn validate_pressure(level: libc::c_int, size: usize) -> io::Result<u64> {
    if size != size_of::<libc::c_int>() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected memory pressure width ({size} bytes)"),
        ));
    }
    Ok(u64::from(level.cast_unsigned()))
}

unsafe extern "C" {
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
}

#[allow(deprecated)] // Use the existing libc Mach bindings without adding a crate.
fn swapouts() -> io::Result<u64> {
    // SAFETY: A non-null return owns one send-right reference in this task.
    let host = unsafe { libc::mach_host_self() };
    if host == 0 {
        return Err(io::Error::other("mach_host_self returned a null port"));
    }
    let mut stats = MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: The buffer accommodates count Mach integers for HOST_VM_INFO64.
    let status = unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        )
    };
    // SAFETY: Release exactly the reference acquired above on either outcome.
    let release = unsafe { mach_port_deallocate(libc::mach_task_self(), host) };
    if status != libc::KERN_SUCCESS {
        return Err(io::Error::other(format!(
            "host_statistics64 failed ({status})"
        )));
    }
    if release != libc::KERN_SUCCESS {
        return Err(io::Error::other(format!(
            "mach_port_deallocate failed ({release})"
        )));
    }
    validate_vm_count(count)?;
    // SAFETY: The buffer was zero-initialized and the validated response
    // includes swapouts. All fields of the structure are integers.
    Ok(unsafe { stats.assume_init() }.swapouts)
}

fn validate_vm_count(count: libc::mach_msg_type_number_t) -> io::Result<()> {
    let swapouts_end = offset_of!(libc::vm_statistics64, swapouts) + size_of::<u64>();
    let bytes = count as usize * size_of::<libc::integer_t>();
    if bytes < swapouts_end || count > libc::HOST_VM_INFO64_COUNT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected HOST_VM_INFO64 count {count}"),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rusage_layout_matches_the_macos_sdk() {
        assert_eq!(size_of::<libc::rusage_info_v4>(), 296);
        assert_eq!(offset_of!(libc::rusage_info_v4, ri_phys_footprint), 72);
        assert_eq!(
            offset_of!(libc::rusage_info_v4, ri_lifetime_max_phys_footprint),
            240
        );
    }

    #[test]
    fn pressure_requires_a_complete_level_and_preserves_unknown_values() {
        let width = size_of::<libc::c_int>();
        for level in [0, 1, 2, 3, 4] {
            assert_eq!(validate_pressure(level, width).unwrap(), level as u64);
        }
        assert_eq!(validate_pressure(-1, width).unwrap(), u64::from(u32::MAX));
        for bytes in [0, width - 1, width + 1] {
            assert_eq!(
                validate_pressure(4, bytes).unwrap_err().kind(),
                io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn vm_statistics_must_include_the_entire_swapouts_counter() {
        // The SDK layout places swapouts at byte 120 and counts 32-bit words.
        const WITH_SWAPOUTS: libc::mach_msg_type_number_t = 32;
        assert!(validate_vm_count(WITH_SWAPOUTS - 1).is_err());
        assert!(validate_vm_count(WITH_SWAPOUTS).is_ok());
        assert!(validate_vm_count(libc::HOST_VM_INFO64_COUNT).is_ok());
        assert!(validate_vm_count(libc::HOST_VM_INFO64_COUNT + 1).is_err());
    }
}
