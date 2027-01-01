import unittest

from swap_monitor import Monitor


S = 1_000_000_000
MIB = 1 << 20
PAGE = 16384
INITIAL = 5_000_000


def monitor(mode="correctness", *, deadline=100 * S, policy="v1"):
    result = Monitor(mode, deadline, policy=policy)
    result.observe(0, PAGE, INITIAL, 1)
    return result


def sample(result, seconds, mib=0, *, pressure=1):
    return result.observe(seconds * S, PAGE, INITIAL + mib * (MIB // PAGE), pressure)


class PolicyTests(unittest.TestCase):
    def test_v2_all_modes_flag_swap_and_stop_at_exact_job_cap(self):
        cap = 1024 * MIB
        for mode in ("correctness", "research", "performance", "memory", "production"):
            with self.subTest(mode=mode):
                result = monitor(mode, policy="v2")
                self.assertEqual(result.observe(1, PAGE, INITIAL + 1, 1), PAGE)
                self.assertEqual(result.observe(2, PAGE, INITIAL + cap // PAGE - 1, 1), cap - PAGE)
                with self.assertRaisesRegex(ValueError, f"v2 cumulative swap limit reached: {cap} bytes"):
                    result.observe(3, PAGE, INITIAL + cap // PAGE, 1)
                with self.assertRaisesRegex(ValueError, "v2 cumulative"):
                    result.check_time(4)

    def test_v2_retains_baseline_across_long_jobs(self):
        result = monitor("performance", policy="v2")
        for seconds in range(1, 21):
            self.assertEqual(sample(result, seconds, 50 * seconds), 50 * seconds * MIB)
        with self.assertRaisesRegex(ValueError, "v2 cumulative"):
            sample(result, 21, 1024)

    def test_policy_default_remains_v1_and_unknown_policy_is_rejected(self):
        result = Monitor("performance", 10 * S)
        sample(result, 0)
        with self.assertRaisesRegex(ValueError, "zero additional swap"):
            sample(result, 1, 1)
        for policy in ("v3", None, True, []):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(ValueError, "unknown swap policy version"):
                    Monitor("memory", S, policy=policy)

    def test_v2_keeps_pressure_clock_and_counter_stops(self):
        with self.assertRaisesRegex(ValueError, "critical memory pressure"):
            sample(monitor(policy="v2"), 1, 512, pressure=4)
        result = monitor(policy="v2")
        sample(result, 1, 256, pressure=2)
        with self.assertRaisesRegex(ValueError, "warning memory pressure"):
            sample(result, 4, 256, pressure=2)
        with self.assertRaisesRegex(ValueError, "counter decreased"):
            monitor(policy="v2").observe(1, PAGE, INITIAL - 1, 1)
        with self.assertRaisesRegex(ValueError, "sample gap"):
            monitor(policy="v2").check_time(3 * S + 1)
        with self.assertRaisesRegex(ValueError, "job deadline"):
            monitor(policy="v2", deadline=S).check_time(S)

    def test_existing_swap_outs_do_not_count_against_job(self):
        for mode in ("correctness", "research", "performance", "memory", "production"):
            with self.subTest(mode=mode):
                self.assertEqual(sample(monitor(mode), 1), 0)

    def test_positive_delta_flags_correctness_memory_and_production(self):
        for mode in ("correctness", "memory", "production"):
            with self.subTest(mode=mode):
                result = monitor(mode)
                self.assertEqual(result.observe(1, PAGE, INITIAL + 1, 1), PAGE)
                self.assertEqual(result.observe(2, PAGE, INITIAL + 1, 1), PAGE)
                self.assertEqual(result.observe(3, PAGE, INITIAL + 3, 1), 3 * PAGE)

    def test_performance_stops_on_first_new_page(self):
        result = monitor("performance")
        with self.assertRaisesRegex(ValueError, "zero additional swap"):
            result.observe(1, PAGE, INITIAL + 1, 1)
        with self.assertRaisesRegex(ValueError, "zero additional swap"):
            result.check_time(2)

    def test_research_cap_is_inclusive(self):
        result = monitor("research")
        self.assertEqual(result.observe(1, PAGE, INITIAL + (64 * MIB // PAGE) - 1, 1), 64 * MIB - PAGE)
        with self.assertRaisesRegex(ValueError, "research swap limit"):
            sample(result, 2, 64)

    def test_window_cap_is_inclusive_and_uses_initial_baseline(self):
        result = monitor()
        self.assertEqual(sample(result, 1, 127), 127 * MIB)
        with self.assertRaisesRegex(ValueError, "trailing window"):
            sample(result, 2, 128)

    def test_window_uses_latest_anchor_at_or_before_cutoff(self):
        result = monitor()
        for second, mib in [(1, 40), (3, 100), (4, 120), (7, 120), (10, 120)]:
            sample(result, second, mib)
        # At 13s the anchor is exactly 3s (100 MiB), not 1s or 4s.
        self.assertEqual(sample(result, 13, 227), 227 * MIB)
        # At 13s plus 1ns the anchor is still 3s, so the next MiB trips it.
        with self.assertRaisesRegex(ValueError, "trailing window"):
            result.observe(13 * S + 1, PAGE, INITIAL + 228 * (MIB // PAGE), 1)

    def test_global_cap_catches_growth_below_rolling_limit(self):
        result = monitor("memory")
        for index in range(1, 16):
            mib = min(255, 64 * ((index + 3) // 4))
            sample(result, index * 3, mib)
        self.assertEqual(result.observe(46 * S, PAGE, INITIAL + (256 * MIB // PAGE) - 1, 1), 256 * MIB - PAGE)
        with self.assertRaisesRegex(ValueError, "cumulative bytes"):
            sample(result, 47, 256)

    def test_critical_pressure_stops_every_mode(self):
        for mode in ("correctness", "research", "performance", "memory", "production"):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "critical memory pressure"):
                    sample(monitor(mode), 1, pressure=4)

    def test_warning_requires_normal_baseline_and_resets_after_normal(self):
        with self.assertRaisesRegex(ValueError, "baseline memory pressure"):
            sample(Monitor("research", 100 * S), 0, pressure=2)
        result = monitor("research")
        sample(result, 1, pressure=2)
        sample(result, 3, pressure=2)
        sample(result, 4)
        sample(result, 5, pressure=2)
        result.observe(8 * S - 1, PAGE, INITIAL, 2)
        with self.assertRaisesRegex(ValueError, "sustained"):
            sample(result, 8, pressure=2)

    def test_missing_baseline_and_sample_gap_stop(self):
        with self.assertRaisesRegex(ValueError, "missing .* baseline"):
            Monitor("memory", 10 * S).check_time(0)
        result = monitor()
        result.check_time(3 * S)
        sample(result, 3)
        result.check_time(6 * S)
        with self.assertRaisesRegex(ValueError, "sample gap"):
            result.observe(6 * S + 1, PAGE, INITIAL, 1)
        with self.assertRaisesRegex(ValueError, "sample gap"):
            monitor().check_time(3 * S + 1)

    def test_clock_polls_interleave_with_samples_without_resetting_gap(self):
        result = monitor()
        for tick in range(1, 31):
            result.check_time(tick * (S // 10))
            if tick % 10 == 0:
                sample(result, tick // 10)
        result.check_time(6 * S)
        with self.assertRaisesRegex(ValueError, "sample gap"):
            result.check_time(6 * S + S // 10)

    def test_deadline_has_no_grace(self):
        for use_sample in (False, True):
            with self.subTest(use_sample=use_sample):
                result = monitor(deadline=3 * S)
                result.check_time(3 * S - 1)
                with self.assertRaisesRegex(ValueError, "deadline"):
                    sample(result, 3) if use_sample else result.check_time(3 * S)

    def test_rejects_clock_and_counter_discontinuity(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            sample(monitor(), 0)
        result = monitor()
        result.check_time(1)
        with self.assertRaisesRegex(ValueError, "backwards"):
            sample(result, 0)
        with self.assertRaisesRegex(ValueError, "counter decreased"):
            monitor().observe(1, PAGE, INITIAL - 1, 1)
        with self.assertRaisesRegex(ValueError, "page size changed"):
            monitor().observe(1, 4096, INITIAL, 1)

    def test_rejects_malformed_policy_and_samples(self):
        for mode, deadline in [(None, 99), ("Research", 99), ("memory", 0),
                               ("memory", True), ("memory", 1 << 64)]:
            with self.subTest(mode=mode, deadline=deadline):
                with self.assertRaises(ValueError):
                    Monitor(mode, deadline)
        for args in [
            (True, PAGE, INITIAL, 1), (-1, PAGE, INITIAL, 1),
            (1, 0, INITIAL, 1), (1, 3, INITIAL, 1), (1, PAGE, None, 1),
            (1, PAGE, 1 << 64, 1), (1, PAGE, 1.0, 1), (1, PAGE, True, 1),
            (1, PAGE, INITIAL, True), (1, PAGE, INITIAL, 3),
        ]:
            with self.subTest(args=args):
                with self.assertRaisesRegex(ValueError, "invalid"):
                    monitor().observe(*args)


if __name__ == "__main__":
    unittest.main()
