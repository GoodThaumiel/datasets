"""All inputs are synthetic IDs. No model, network or data files."""

import itertools
import unittest

from audit import summarize


def block(pairs, name="x"):
    return {
        "call": name,
        "anchor": 0,
        "horizon": len(pairs),
        "slots": [
            {"j": j + 1, "y": y, "picked": p, "ids": list(range(16))}
            for j, (y, p) in enumerate(pairs)
        ],
    }


class AuditTest(unittest.TestCase):
    def test_all_paths(self):
        for n in range(1, 8):
            for bits in itertools.product((0, 1), repeat=n):
                x = block([(0, i) for i in bits])
                d = summarize([x])
                expected = bits.index(1) if 1 in bits else n
                self.assertEqual(d["totals"]["hit"], expected)
                self.assertEqual(d["totals"]["reject"], int(1 in bits))
                self.assertEqual(d["totals"]["reached"], min(expected + 1, n))
                self.assertEqual(d["prefix_match_sums"]["selector"], expected)
                self.assertEqual(d["prefix_match_sums"]["oracle1"], n)
                self.assertEqual(
                    sum(v["reached"] for v in d["slots"]), min(expected + 1, n)
                )

    def test_ranks_and_short(self):
        d = summarize(
            [
                block([(0, 0), (2, 2), (16, 0), (0, 0)]),
                block([(4, 2)], "b"),
                block([(0, 1)], "c"),
                block([(1, 1)], "d"),
            ]
        )
        t = d["totals"]
        self.assertEqual(
            [t[k] for k in ("kept", "rescue", "break_top1", "wrong_in_set", "miss")],
            [1, 2, 1, 1, 1],
        )
        self.assertEqual(
            [t[k] for k in ("r1", "r2", "r4", "r8", "r16")], [2, 3, 4, 5, 5]
        )
        self.assertEqual(d["slots"][0]["end_after_hit"], 1)
        self.assertEqual(d["slots"][1]["reached"], 1)
        self.assertEqual(t["net_known"], 1)
        self.assertIsNone(d["slots"][4]["conditional_reject"])
        self.assertEqual(d["prefix_match_sums"]["oracle16"], 5)

    def test_incomplete(self):
        x = block([(0, 1)])
        x["horizon"] = 7
        del x["slots"][0]["ids"]
        d = summarize([x])
        self.assertEqual(d["complete_common_anchor_count"], 0)
        self.assertEqual(d["totals"]["unknown"], 1)
        self.assertIsNone(d["totals"]["net_known"])
        x["slots"][0]["picked"] = 0
        with self.assertRaises(ValueError):
            summarize([x])

    def test_invalid(self):
        x = block([(0, 0)])
        with self.assertRaises(ValueError):
            summarize([x, x])
        for k, v in [("j", 2), ("picked", 16), ("ids", [1] * 16), ("ids", [0, 1])]:
            x = block([(0, 0)])
            x["slots"][0][k] = v
            with self.assertRaises(ValueError):
                summarize([x])


if __name__ == "__main__":
    unittest.main()
