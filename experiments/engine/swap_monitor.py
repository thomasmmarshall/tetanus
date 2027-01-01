"""Prospective stop rules for an absolute system swap-out sample stream."""

from collections import deque


_MODES = frozenset({"correctness", "research", "performance", "memory", "production"})
_UINT64_MAX = (1 << 64) - 1
_SECOND = 1_000_000_000
_MIB = 1 << 20
_MAX_GAP_NS = 3 * _SECOND
_WARNING_NS = 3 * _SECOND
_WINDOW_NS = 10 * _SECOND
_WINDOW_LIMIT = 128 * _MIB
_TOTAL_LIMIT = 256 * _MIB
_RESEARCH_LIMIT = 64 * _MIB
_V2_TOTAL_LIMIT = 1024 * _MIB


def _uint64(value):
    return type(value) is int and 0 <= value <= _UINT64_MAX


class Monitor:
    """Validate one job from its pre-launch baseline to its teardown sample.

    Each observation returns cumulative system swap-out bytes since baseline.
    A positive value flags swap. Policy v2 uses a shared cumulative limit
    for all modes, including performance. Policy v1 is the default.
    All stops latch. The caller supplies timestamps and samples, bounds probe
    execution, and owns job teardown and final telemetry collection.
    """

    def __init__(self, mode, deadline_ns, *, policy="v1"):
        if type(mode) is not str or mode not in _MODES:
            raise ValueError("unknown swap policy mode")
        if not _uint64(deadline_ns) or deadline_ns == 0:
            raise ValueError("invalid monotonic deadline")
        if type(policy) is not str or policy not in ("v1", "v2"):
            raise ValueError("unknown swap policy version")
        self._policy = policy
        self._mode = mode
        self._deadline_ns = deadline_ns
        self._last_time = None
        self._page_bytes = None
        self._baseline_pages = None
        self._warning_since = None
        self._window = deque()
        self._failure = None

    def _stop(self, reason):
        self._failure = reason
        raise ValueError(reason)

    def _check_clock(self, monotonic_ns):
        if self._failure is not None:
            raise ValueError(self._failure)
        if not _uint64(monotonic_ns):
            self._stop("invalid monotonic timestamp")
        if self._last_time is not None and monotonic_ns < self._last_time:
            self._stop("monotonic clock moved backwards")
        if monotonic_ns >= self._deadline_ns:
            self._stop("job deadline reached")
        if self._window and monotonic_ns - self._window[-1][0] > _MAX_GAP_NS:
            self._stop("swap telemetry sample gap exceeded 3 seconds")
        self._last_time = monotonic_ns

    def check_time(self, monotonic_ns):
        """Check the job deadline and telemetry gap between observations."""
        self._check_clock(monotonic_ns)
        if not self._window:
            self._stop("missing swap telemetry baseline")

    def observe(self, monotonic_ns, page_bytes, swapouts_pages, pressure_level):
        """Record an absolute counter and macOS pressure level (1, 2 or 4)."""
        self._check_clock(monotonic_ns)
        if not _uint64(page_bytes) or page_bytes == 0 or page_bytes & (page_bytes - 1):
            self._stop("invalid page size")
        if not _uint64(swapouts_pages):
            self._stop("invalid absolute swap-out counter")
        if type(pressure_level) is not int or pressure_level not in (1, 2, 4):
            self._stop("invalid memory pressure level")

        if pressure_level == 4:
            self._stop("critical memory pressure")
        if not self._window:
            if pressure_level != 1:
                self._stop("baseline memory pressure must be normal")
            self._page_bytes = page_bytes
            self._baseline_pages = swapouts_pages
            self._window.append((monotonic_ns, swapouts_pages))
            return 0

        previous_ns, previous_pages = self._window[-1]
        if monotonic_ns == previous_ns:
            self._stop("duplicate swap sample timestamp")
        if page_bytes != self._page_bytes:
            self._stop("system page size changed")
        if swapouts_pages < previous_pages:
            self._stop("absolute swap-out counter decreased")

        if pressure_level == 1:
            self._warning_since = None
        elif self._warning_since is None:
            self._warning_since = monotonic_ns
        elif monotonic_ns - self._warning_since >= _WARNING_NS:
            self._stop("warning memory pressure sustained for 3 seconds")

        total_bytes = (swapouts_pages - self._baseline_pages) * page_bytes
        if self._policy == "v2":
            if total_bytes >= _V2_TOTAL_LIMIT:
                self._stop(f"v2 cumulative swap limit reached: {total_bytes} bytes")
            self._window.clear()
        else:
            self._check_v1_swap(monotonic_ns, page_bytes, swapouts_pages, total_bytes)
        self._window.append((monotonic_ns, swapouts_pages))
        return total_bytes

    def _check_v1_swap(self, monotonic_ns, page_bytes, swapouts_pages, total_bytes):
        cutoff_ns = monotonic_ns - _WINDOW_NS
        while len(self._window) > 1 and self._window[1][0] <= cutoff_ns:
            self._window.popleft()

        _, anchor_pages = self._window[0]
        recent_bytes = (swapouts_pages - anchor_pages) * page_bytes
        if recent_bytes >= _WINDOW_LIMIT:
            self._stop(f"runaway swap: {recent_bytes} bytes in the trailing window")
        if total_bytes >= _TOTAL_LIMIT:
            self._stop(f"runaway swap: {total_bytes} cumulative bytes")
        if self._mode == "research" and total_bytes >= _RESEARCH_LIMIT:
            self._stop(f"research swap limit reached: {total_bytes} bytes")
        if self._mode == "performance" and total_bytes > 0:
            self._stop(f"performance requires zero additional swap: {total_bytes} bytes")
