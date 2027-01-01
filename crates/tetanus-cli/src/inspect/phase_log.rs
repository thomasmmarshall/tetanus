//! Test-worker phase-v1 JSONL evidence. Timestamps share one writer-local
//! monotonic epoch and cannot be joined to timestamps from another process.
use std::{
    fs::{File, OpenOptions},
    io::{self, Write},
    path::Path,
    time::Instant,
};

#[cfg(target_os = "macos")]
use super::phase_probe::{self, Snapshot};

#[cfg(not(target_os = "macos"))]
struct Snapshot {
    page_bytes: u64,
    phys_footprint_bytes: u64,
    lifetime_max_phys_footprint_bytes: u64,
    pressure_level: u64,
    swapouts_pages: u64,
}

pub(super) struct PhaseLog {
    file: File,
    snapshot: fn() -> io::Result<Snapshot>,
    epoch: Instant,
    page_bytes: u64,
    seq: u64,
    previous: Option<Snapshot>,
    failed: bool,
}

impl PhaseLog {
    #[cfg(target_os = "macos")]
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(super) fn new(path: &Path, commit: &str, registry_id: u64) -> io::Result<Self> {
        let page_bytes = phase_probe::page_bytes()?;
        Self::with_snapshot(path, commit, registry_id, page_bytes, phase_probe::snapshot)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn rollout(path: &Path, commit: &str, registry_id: u64) -> io::Result<Self> {
        Self::open(
            path,
            commit,
            registry_id,
            phase_probe::page_bytes()?,
            phase_probe::snapshot,
            true,
        )
    }

    fn with_snapshot(
        path: &Path,
        commit: &str,
        registry_id: u64,
        page_bytes: u64,
        snapshot: fn() -> io::Result<Snapshot>,
    ) -> io::Result<Self> {
        Self::open(path, commit, registry_id, page_bytes, snapshot, false)
    }

    fn open(
        path: &Path,
        commit: &str,
        registry_id: u64,
        page_bytes: u64,
        snapshot: fn() -> io::Result<Snapshot>,
        rollout: bool,
    ) -> io::Result<Self> {
        if commit.len() != 40
            || !commit
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(invalid("expected a 40-character lowercase commit"));
        }
        if registry_id == 0 {
            return Err(invalid("expected a positive Metal registry ID"));
        }
        if page_bytes == 0 {
            return Err(invalid("expected a positive page size"));
        }

        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(path)?;
        let (schema, schedules) = if rollout {
            ("phase-rollout-v1", "[[1,1,1]]")
        } else {
            ("phase-v1", "[[3],[1,1,1],[1,2],[2,1]]")
        };
        let pid = std::process::id();
        writeln!(
            file,
            r#"{{"schema":"{schema}","commit":"{commit}","pid":{pid},"registry_id":{registry_id},"page_bytes":{page_bytes},"schedules":{schedules},"pool":false}}"#
        )?;
        file.flush()?;
        Ok(Self {
            file,
            snapshot,
            epoch: Instant::now(),
            page_bytes,
            seq: 0,
            previous: None,
            failed: false,
        })
    }

    pub(super) fn record(
        &mut self,
        phase: &str,
        schedule: Option<usize>,
        chunk_end: Option<usize>,
        allocated_bytes: impl FnOnce() -> u64,
    ) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other(
                "phase log stopped after an earlier failure",
            ));
        }
        self.failed = true;
        match (phase, schedule, chunk_end) {
            ("baseline" | "verified_source" | "final", None, None)
            | ("uploaded" | "released" | "serialized", Some(0..=3), None)
            | ("completed", Some(0..=3), Some(1..=3)) => {}
            _ => return Err(invalid("invalid phase, schedule or chunk end")),
        }

        let begin_ns = self.elapsed_ns()?;
        let sample = (self.snapshot)()?;
        let metal_current_allocated_bytes = allocated_bytes();
        let end_ns = self.elapsed_ns()?;

        let seq = self.seq;
        let next_seq = seq
            .checked_add(1)
            .ok_or_else(|| invalid("phase sequence overflow"))?;
        let schedule = nullable(schedule);
        let chunk_end = nullable(chunk_end);
        let Snapshot {
            phys_footprint_bytes,
            lifetime_max_phys_footprint_bytes,
            pressure_level,
            swapouts_pages,
            ..
        } = sample;
        writeln!(
            self.file,
            concat!(
                r#"{{"seq":{seq},"begin_ns":{begin_ns},"end_ns":{end_ns},"schedule":{schedule},"chunk_end":{chunk_end},"phase":"{phase}","#,
                r#""phys_footprint_bytes":{phys_footprint_bytes},"lifetime_max_phys_footprint_bytes":{lifetime_max_phys_footprint_bytes},"#,
                r#""pressure_level":{pressure_level},"swapouts_pages":{swapouts_pages},"metal_current_allocated_bytes":{metal_current_allocated_bytes}}}"#,
            ),
            seq = seq,
            begin_ns = begin_ns,
            end_ns = end_ns,
            schedule = schedule,
            chunk_end = chunk_end,
            phase = phase,
            phys_footprint_bytes = phys_footprint_bytes,
            lifetime_max_phys_footprint_bytes = lifetime_max_phys_footprint_bytes,
            pressure_level = pressure_level,
            swapouts_pages = swapouts_pages,
            metal_current_allocated_bytes = metal_current_allocated_bytes,
        )?;
        self.file.flush()?;
        self.validate_snapshot(&sample)?;
        self.seq = next_seq;
        self.previous = Some(sample);
        self.failed = false;
        Ok(())
    }

    fn elapsed_ns(&self) -> io::Result<u64> {
        u64::try_from(self.epoch.elapsed().as_nanos())
            .map_err(|_| invalid("phase timestamp overflow"))
    }

    fn validate_snapshot(&self, sample: &Snapshot) -> io::Result<()> {
        if sample.page_bytes != self.page_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "phase page size changed from {} to {}",
                    self.page_bytes, sample.page_bytes
                ),
            ));
        }
        if sample.phys_footprint_bytes > sample.lifetime_max_phys_footprint_bytes
            || !matches!(sample.pressure_level, 1 | 2 | 4)
        {
            return Err(invalid("invalid phase memory snapshot"));
        }
        if self.previous.as_ref().is_some_and(|previous| {
            sample.swapouts_pages < previous.swapouts_pages
                || sample.lifetime_max_phys_footprint_bytes
                    < previous.lifetime_max_phys_footprint_bytes
        }) {
            return Err(invalid("phase memory counters regressed"));
        }
        if sample.pressure_level == 4 {
            return Err(invalid("critical phase memory pressure"));
        }
        Ok(())
    }
}

fn nullable(value: Option<usize>) -> String {
    value.map_or_else(|| "null".into(), |value| value.to_string())
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };

    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const PAGE_SIZE: u64 = 16_384;
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Fixture(PathBuf);

    impl Fixture {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!(
                "tetanus-phase-log-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> PathBuf {
            self.0.join("phase.jsonl")
        }

        fn contents(&self) -> String {
            fs::read_to_string(self.path()).unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_file(self.path());
            let _ = fs::remove_dir(&self.0);
        }
    }

    fn healthy() -> io::Result<Snapshot> {
        Ok(Snapshot {
            page_bytes: PAGE_SIZE,
            phys_footprint_bytes: 114,
            lifetime_max_phys_footprint_bytes: 121,
            pressure_level: 1,
            swapouts_pages: 3,
        })
    }

    fn begin(fixture: &Fixture, snapshot: fn() -> io::Result<Snapshot>) -> PhaseLog {
        PhaseLog::with_snapshot(&fixture.path(), COMMIT, 928, PAGE_SIZE, snapshot).unwrap()
    }

    fn ns_field(row: &str, key: &str) -> u64 {
        row.split_once(key)
            .unwrap()
            .1
            .split_once(',')
            .unwrap()
            .0
            .parse()
            .unwrap()
    }

    #[test]
    fn rollout_header_declares_only_the_singleton_schedule() {
        let fixture = Fixture::new();
        let _log = PhaseLog::open(&fixture.path(), COMMIT, 928, PAGE_SIZE, healthy, true).unwrap();
        let header = fixture.contents();
        assert!(header.contains(r#""schema":"phase-rollout-v1""#));
        assert!(header.contains(r#""schedules":[[1,1,1]],"pool":false"#));
    }

    #[test]
    fn exact_header_and_flush_bracket_allocation_without_hidden_sample() {
        let fixture = Fixture::new();
        thread_local! {
            static PROBES: Cell<usize> = const { Cell::new(0) };
        }
        let mut log = begin(&fixture, || {
            PROBES.set(PROBES.get() + 1);
            healthy()
        });
        assert_eq!(PROBES.get(), 0);
        let pid = std::process::id();
        assert_eq!(
            fixture.contents(),
            format!(
                r#"{{"schema":"phase-v1","commit":"{COMMIT}","pid":{pid},"registry_id":928,"page_bytes":16384,"schedules":[[3],[1,1,1],[1,2],[2,1]],"pool":false}}"#
            ) + "\n"
        );
        let epoch = log.epoch;
        let allocation_time = Cell::new(0);
        log.record("baseline", None, None, || {
            assert_eq!(PROBES.get(), 1);
            allocation_time.set(epoch.elapsed().as_nanos() as u64);
            0
        })
        .unwrap();
        log.record("completed", Some(2), Some(3), || 417).unwrap();
        assert_eq!(PROBES.get(), 2);

        let output = fixture.contents();
        assert!(output.ends_with('\n'));
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines.len(), 3);
        let first_begin = ns_field(lines[1], r#""begin_ns":"#);
        let first_end = ns_field(lines[1], r#""end_ns":"#);
        let second_begin = ns_field(lines[2], r#""begin_ns":"#);
        let second_end = ns_field(lines[2], r#""end_ns":"#);
        assert!(first_begin <= allocation_time.get());
        assert!(allocation_time.get() <= first_end);
        assert!(first_end <= second_begin);
        assert!(second_begin <= second_end);
        assert_eq!(
            lines[1],
            format!(
                r#"{{"seq":0,"begin_ns":{first_begin},"end_ns":{first_end},"schedule":null,"chunk_end":null,"phase":"baseline","phys_footprint_bytes":114,"lifetime_max_phys_footprint_bytes":121,"pressure_level":1,"swapouts_pages":3,"metal_current_allocated_bytes":0}}"#
            )
        );
        assert_eq!(
            lines[2],
            format!(
                r#"{{"seq":1,"begin_ns":{second_begin},"end_ns":{second_end},"schedule":2,"chunk_end":3,"phase":"completed","phys_footprint_bytes":114,"lifetime_max_phys_footprint_bytes":121,"pressure_level":1,"swapouts_pages":3,"metal_current_allocated_bytes":417}}"#
            )
        );
    }

    #[test]
    fn rejects_bad_header_and_never_overwrites() {
        let fixture = Fixture::new();
        let path = fixture.path();
        for (commit, registry, page) in [
            (COMMIT, 0, PAGE_SIZE),
            ("broken", 1, PAGE_SIZE),
            (COMMIT, 1, 0),
        ] {
            assert!(PhaseLog::with_snapshot(&path, commit, registry, page, healthy).is_err());
            assert!(!path.exists());
        }
        let log = begin(&fixture, healthy);
        let header = fixture.contents();
        let retry = PhaseLog::with_snapshot(&path, COMMIT, 1, PAGE_SIZE, healthy);
        assert!(matches!(retry, Err(e) if e.kind() == io::ErrorKind::AlreadyExists));
        assert_eq!(fixture.contents(), header);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o077, 0);
        }
        drop(log);
    }

    #[test]
    fn flushes_critical_or_invalid_snapshot_before_stopping() {
        for (snapshot, marker) in [
            (
                (|| {
                    let mut sample = healthy()?;
                    sample.pressure_level = 4;
                    Ok(sample)
                }) as fn() -> io::Result<Snapshot>,
                r#""pressure_level":4"#,
            ),
            (
                || {
                    let mut sample = healthy()?;
                    sample.pressure_level = 3;
                    Ok(sample)
                },
                r#""pressure_level":3"#,
            ),
            (
                || {
                    let mut sample = healthy()?;
                    sample.phys_footprint_bytes = 122;
                    Ok(sample)
                },
                r#""phys_footprint_bytes":122"#,
            ),
            (
                || {
                    let mut sample = healthy()?;
                    sample.page_bytes = 0;
                    Ok(sample)
                },
                r#""phase":"baseline""#,
            ),
        ] {
            let fixture = Fixture::new();
            let mut log = begin(&fixture, snapshot);
            assert!(log.record("baseline", None, None, || 200).is_err());
            let output = fixture.contents();
            assert_eq!(output.lines().count(), 2);
            assert!(output.ends_with('\n'));
            assert!(output.contains(marker));
            assert!(log.record("final", None, None, || panic!()).is_err());
            assert_eq!(fixture.contents(), output);
        }
    }

    #[test]
    fn preserves_a_counter_reset_row() {
        thread_local! {
            static FIRST: Cell<bool> = const { Cell::new(true) };
        }
        let fixture = Fixture::new();
        let mut log = begin(&fixture, || {
            let mut sample = healthy()?;
            if !FIRST.replace(false) {
                sample.swapouts_pages = 2;
            }
            Ok(sample)
        });
        log.record("baseline", None, None, || 0).unwrap();
        assert!(log.record("verified_source", None, None, || 0).is_err());
        let output = fixture.contents();
        assert_eq!(output.lines().count(), 3);
        assert!(
            output
                .lines()
                .last()
                .unwrap()
                .contains(r#""swapouts_pages":2"#)
        );
    }

    #[test]
    fn page_mismatch_reports_both_sizes_after_flushing() {
        let fixture = Fixture::new();
        let mut log = begin(&fixture, || {
            let mut sample = healthy()?;
            sample.page_bytes = 4096;
            Ok(sample)
        });
        let err = log.record("baseline", None, None, || 0).unwrap_err();
        assert_eq!(
            err.to_string(),
            "phase page size changed from 16384 to 4096"
        );
        assert_eq!(fixture.contents().lines().count(), 2);
    }

    #[test]
    fn a_fatal_final_snapshot_is_preserved_in_a_complete_receipt() {
        thread_local! {
            static PROBES: Cell<usize> = const { Cell::new(0) };
            static FINAL_FIELDS: Cell<(u64, u64)> = const { Cell::new((PAGE_SIZE, 1)) };
        }
        for (page, pressure, expected_error) in [
            (PAGE_SIZE, 4, "critical phase memory pressure"),
            (4096, 1, "phase page size changed from 16384 to 4096"),
        ] {
            PROBES.set(0);
            FINAL_FIELDS.set((page, pressure));
            let fixture = Fixture::new();
            let mut log = begin(&fixture, || {
                let ordinal = PROBES.get() + 1;
                PROBES.set(ordinal);
                let mut sample = healthy()?;
                if ordinal == 23 {
                    (sample.page_bytes, sample.pressure_level) = FINAL_FIELDS.get();
                }
                Ok(sample)
            });

            log.record("baseline", None, None, || 0).unwrap();
            log.record("verified_source", None, None, || 0).unwrap();
            for (schedule, chunks) in [&[3][..], &[1, 1, 1], &[1, 2], &[2, 1]]
                .into_iter()
                .enumerate()
            {
                log.record("uploaded", Some(schedule), None, || 17).unwrap();
                let mut end = 0;
                for size in chunks {
                    end += size;
                    log.record("completed", Some(schedule), Some(end), || 17)
                        .unwrap();
                }
                log.record("released", Some(schedule), None, || 0).unwrap();
                log.record("serialized", Some(schedule), None, || 0)
                    .unwrap();
            }
            assert_eq!(PROBES.get(), 22);
            let prefix = fixture.contents();
            assert_eq!(prefix.lines().count(), 23);

            let error = log.record("final", None, None, || 29).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_eq!(error.to_string(), expected_error);
            let complete = fixture.contents();
            let final_row = complete.strip_prefix(&prefix).unwrap();
            assert_eq!(complete.lines().count(), 24);
            assert!(final_row.ends_with('\n'));
            assert!(final_row.starts_with(r#"{"seq":22,"#));
            assert!(final_row.contains(r#""schedule":null,"chunk_end":null,"phase":"final""#));
            assert!(final_row.contains(&format!(r#""pressure_level":{pressure},"#)));
            assert!(final_row.contains(r#""metal_current_allocated_bytes":29}"#));

            assert!(log.record("final", None, None, || panic!()).is_err());
            assert_eq!(PROBES.get(), 23);
            assert_eq!(fixture.contents(), complete);
        }
    }

    #[test]
    fn a_write_failure_stops_later_sampling() {
        let fixture = Fixture::new();
        let mut log = begin(&fixture, healthy);
        let header = fixture.contents();
        log.file = File::open(fixture.path()).unwrap();
        assert!(log.record("baseline", None, None, || 0).is_err());
        log.file = OpenOptions::new()
            .append(true)
            .open(fixture.path())
            .unwrap();
        assert!(log.record("final", None, None, || panic!()).is_err());
        assert_eq!(fixture.contents(), header);
    }

    #[test]
    fn an_unsampled_failure_poison_stops_without_a_fabricated_row() {
        let fixture = Fixture::new();
        let mut log = begin(&fixture, || Err(io::Error::other("probe failed")));
        let header = fixture.contents();
        assert!(log.record("baseline", None, None, || panic!()).is_err());
        assert!(log.record("final", None, None, || panic!()).is_err());
        assert_eq!(fixture.contents(), header);

        let fixture = Fixture::new();
        let mut log = begin(&fixture, || panic!());
        let header = fixture.contents();
        assert!(log.record("completed", Some(0), None, || panic!()).is_err());
        assert_eq!(fixture.contents(), header);
    }
}
