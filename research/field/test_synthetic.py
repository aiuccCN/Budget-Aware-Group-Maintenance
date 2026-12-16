"""Small, invented unitless inputs. No external files or network required."""

import unittest
import numpy as np

if __package__:
    from .derive_field import derive, raw_monthly, shutdowns, spans
    from .extend_profile import Plan, compare_prefix, get_profile, source
    from .verify_field import rank, rho, summarize, verify
else:
    from derive_field import derive, raw_monthly, shutdowns, spans
    from extend_profile import Plan, compare_prefix, get_profile, source
    from verify_field import rank, rho, summarize, verify


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        self.plan = Plan(split=12, period=4, minimum_active=3, segment_lengths=(2, 2),
                         online_above=((0, .7), (1, .6)), offline_below=((0, .2), (1, .3)),
                         pressure_columns=(1, 2), load_floor=.25, load_span=.5)
        self.grid = np.ones((32, 3))
        self.grid[:, 1] = np.repeat([.8, 1., 1., .78, .98, .85, 1., 1.2], 4)
        self.grid[:, 2] = 2 - self.grid[:, 1]
        self.grid[16:20] = .01
        self.index = np.arange(len(self.grid))
        self.block = {k: (self.index, self.grid[:, k]) for k in range(3)}
        self.block[2] = (self.index[1:], self.grid[1:, 2])

    def test_source(self):
        seq = [(self.index[:9], self.grid[:9]), (self.index[6:], self.grid[6:])]
        data = source(seq, len(self.grid), require_overlap=True)
        np.testing.assert_array_equal(data, self.grid)
        wrong = self.grid[6:].copy()
        wrong[0, 1] += .01
        with self.assertRaises(ValueError):
            source([seq[0], (self.index[6:], wrong)], len(self.grid))
        with self.assertRaises(ValueError):
            source([seq[0], (self.index[10:], self.grid[10:])], len(self.grid))
        with self.assertRaises(ValueError):
            raw_monthly([self.block, self.block], len(self.grid), self.plan)

    def test_sample_medians_and_veto(self):
        test = dict(self.block)
        test[1] = (np.r_[self.index, 16, 16, 17, 18],
                   np.r_[self.grid[:, 1], .02, .8, .05, np.nan])
        raw, seen, veto, counts = raw_monthly([test], len(self.grid), self.plan)
        self.assertAlmostEqual(raw[16, 0], .02)
        self.assertAlmostEqual(raw[17, 0], .03)
        self.assertEqual(counts[1], len(self.grid) + 3)
        self.assertTrue(seen[16].all() and veto[16] and not veto[17])

    def test_gaps(self):
        off = np.array([True, False, True, False, True, True])
        on = np.array([False, False, False, True, False, False])
        self.assertEqual(spans(off, on, 1), [(0, 3), (4, 6)])
        seen = np.ones((len(off), 2), dtype=bool)
        veto = ~off
        veto[0] = True
        e = shutdowns(off, on, seen, veto, [(0, len(off))], [1])[0]
        self.assertEqual((e["strict_first"], e["strict_longest"]), (1, 2))
        self.assertEqual((e["bridge_1_longest"], e["bridge_1_longest_excluded"]), (2, 1))
        self.assertEqual(e["vetoed"], 1)
        with self.assertRaises(ValueError):
            shutdowns(off, on, seen, veto, [(0, 3)], [])

    def test_rank_and_summary(self):
        self.assertEqual(rank([8, 8, 3]), [2.5, 2.5, 1.])
        self.assertIsNone(rho([8, 8], [3, 4]))
        profile, size = get_profile(self.grid, self.plan)
        self.assertEqual(size, 3)
        self.assertEqual([w["grid_0"] for w in profile], [0, 1, 3, 3])
        with self.assertRaises(ValueError):
            compare_prefix(profile, [dict(profile[0], command=-1)])
        record = derive(self.grid, [self.block], self.plan, register_end=len(self.grid),
                        episodes=[(16, 20)], allowances=[1], previous=profile[:2])
        stats = summarize(record, self.plan, support_column=1, support_minimum=4,
                          prefix_length=1, job_minutes=[2, 5], load_factor=.8, low=.3, high=.65)
        self.assertEqual(stats["timing"]["strict_first"], {2: 1, 5: 0})
        self.assertEqual(stats["segments"][0]["distribution"]["skipped_minutes"], 4)
        self.assertEqual(stats["segments"][0]["agreement"][0]["contiguous"], 0)
        self.assertEqual(stats["segments"][1]["agreement"][0]["contiguous"], 1)
        self.assertEqual(stats["prefix"][0]["n"], 1)
        record["rows"][0]["command"] += .1
        with self.assertRaises(ValueError):
            verify(record, self.plan)


if __name__ == "__main__":
    unittest.main()
