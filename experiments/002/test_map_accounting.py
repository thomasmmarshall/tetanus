import unittest
from collections import Counter, defaultdict
from itertools import permutations

from map_accounting import View, account, rounded_mib_bounds, two_union_bounds


class MapAccountingTests(unittest.TestCase):
    def test_matches_enumerated_bytes_and_pages(self):
        sizes = {"file": 13, "other": 9, "unused": 6}
        rows = [
            View("cpu", "cpu", "file", 0, 6),
            View("metal", "metal", "file", 2, 6),
            View("third", "third", "file", 3, 5),
            View("alias", "metal", "file", 2, 6),
            View("touching", "metal", "file", 6, 7),
            View("tail", "cpu", "file", 12, 13),
            View("other", "cpu", "other", 2, 6),
        ]
        logical = Counter()
        exclusive = Counter()
        expected = {}
        for backing, size in sizes.items():
            owners = defaultdict(set)
            pages = set()
            logical_backing = 0
            for row in rows:
                if row.backing == backing:
                    for byte in range(row.start, row.end):
                        owners[byte].add(row.owner)
                        pages.add(byte // 4)
                        logical[row.owner] += 1
                        logical_backing += 1
            exclusive.update(next(iter(group)) for group in owners.values() if len(group) == 1)
            expected[backing] = {
                "logical_bytes": logical_backing,
                "unique_bytes": len(owners),
                "duplicated_bytes": logical_backing - len(owners),
                "shared_bytes": sum(len(group) >= 2 for group in owners.values()),
                "uncovered_bytes": size - len(owners),
                "page_rounded_bytes": len(pages) * 4,
            }
        for head in permutations(rows[:4]):
            result = account(sizes, (*head, *rows[4:]), page_size=4, independent_copy_bytes=17)
            self.assertEqual(result["backings"], expected)
            self.assertEqual(result["logical_by_owner"], dict(logical))
            self.assertEqual(result["exclusive_by_owner"], {owner: exclusive[owner] for owner in logical})
            for key in ("logical_bytes", "unique_bytes", "duplicated_bytes", "shared_bytes"):
                self.assertEqual(result[key], sum(row[key] for row in expected.values()))
            self.assertEqual(result["independent_copy_bytes"], 17)

    def test_rejects_unknown_backing_and_invalid_ranges(self):
        good = View("valid", "cpu", "file", 0, 4)
        invalid = [
            good,
            View("unknown", "cpu", "unknown", 0, 4),
            View("negative", "cpu", "file", -1, 4),
            View("reversed", "cpu", "file", 3, 1),
            View("empty", "cpu", "file", 1, 1),
            View("past_end", "cpu", "file", 0, 5),
            View("missing_owner", "", "file", 0, 4),
        ]
        for row in invalid:
            with self.subTest(row=row), self.assertRaises(ValueError):
                account({"file": 4}, [good, row], page_size=4)
        with self.assertRaises(ValueError):
            account({"file": 4}, [good], page_size=0)

    def test_conditioned_historical_bounds(self):
        cpu = rounded_mib_bounds(30428)
        metal = rounded_mib_bounds(237591)
        self.assertEqual(cpu, (319055463, 319065948))
        self.assertEqual(metal, (2491316962, 2491327447))
        self.assertEqual(
            two_union_bounds(cpu, metal, 2497281120),
            {"intersection": (313091305, 319065948), "union": (2491316962, 2497281120)},
        )
        self.assertEqual(two_union_bounds((2, 2), (3, 3), 10)["intersection"], (0, 2))
        with self.assertRaises(ValueError):
            two_union_bounds((2, 11), (3, 3), 10)


if __name__ == "__main__":
    unittest.main()
