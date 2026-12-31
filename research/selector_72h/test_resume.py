"""Fault injection on local temporary files; no destructive test on real data."""
import datetime as dt
import json
import os
from pathlib import Path
import tempfile
import unittest
import warnings

import torch

from demo import fake, update
from resume import create_clock, latest, publish, read_clock, tick, writer
from selector import PathSelector


def save_two(path):
    for i in range(2):
        folder = path / f"rank{i}"
        folder.mkdir()
        (folder / "cursor").write_text("ok")


def verify_two(path, step):
    for i in range(2):
        if (path / f"rank{i}" / "cursor").read_text() != "ok":
            raise ValueError("incomplete rank group")


class FaultTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.identity = {"run_id": "toy", "arm": "J1", "recipe": "toy", "world_size": 2}

    def test_writer_and_clock(self):
        with writer(self.root) as root:
            with self.assertRaises(BlockingIOError):
                with writer(root):
                    self.fail("second writer entered")
            clock = create_clock(root)
            self.assertGreater(tick(root), 71 * 3600)
        self.assertEqual(read_clock(self.root), clock)
        with self.assertRaises(FileExistsError):
            create_clock(self.root)
        later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
        (self.root / "last_utc").write_text(later.isoformat())
        with self.assertRaises(ValueError):
            read_clock(self.root)
        (self.root / "clock.json").write_text("{}")
        with self.assertRaises(ValueError):
            read_clock(self.root)

    def test_partial_write_and_corrupt_latest(self):
        with writer(self.root) as root:
            self.assertIsNone(latest(root, self.identity, verify_two))
            oldest = publish(root, 25, self.identity, save_two, verify_two)
            with self.assertRaises(FileExistsError):
                publish(root, 25, self.identity, save_two, verify_two)

            def interrupt(folder):
                save_two(folder)
                raise InterruptedError("before commit")

            with self.assertRaises(InterruptedError):
                publish(root, 50, self.identity, interrupt, verify_two)
            self.assertEqual(latest(root, self.identity, verify_two), (oldest, 25))
            new = publish(root, 50, self.identity, save_two, verify_two)
            (new / "rank1/cursor").write_text("xx")
            with self.assertWarns(RuntimeWarning):
                self.assertEqual(latest(root, self.identity, verify_two), (oldest, 25))
            repair = publish(root, 50, self.identity, save_two, verify_two)
            self.assertNotEqual(repair, new)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.assertEqual(latest(root, self.identity, verify_two), (repair, 50))
                with self.assertRaises(RuntimeError):
                    latest(root, dict(self.identity, arm="J0"), verify_two)
                (oldest / "COMMITTED").unlink()
                (repair / "rank0/cursor").unlink()
                with self.assertRaises(RuntimeError):
                    latest(root, self.identity, verify_two)

    def test_missing_rank_and_foreign_links(self):
        with writer(self.root) as root:
            with self.assertRaises(FileNotFoundError):
                publish(root, 0, self.identity, lambda p: (p/"rank0").mkdir(), verify_two)
            with self.assertRaises(ValueError):
                publish(root, 1, self.identity, lambda p: os.symlink("missing", p/"link"),
                        lambda p, s: None)
            with self.assertRaises(RuntimeError):
                latest(root, self.identity, verify_two)

    def test_restart_matches_uninterrupted_toy_adamw(self):
        torch.set_num_threads(1)
        torch.manual_seed(72)
        examples = [fake(i)[0] for i in range(3)]
        state = fake()[1]

        def init():
            m = PathSelector(31, 12, 8, "two")
            m.load_s0(state)
            opt = torch.optim.AdamW(m.parameters(), lr=.001)
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, .95)
            return m, opt, sched

        def run(trio, count):
            m, opt, sched = trio
            ids = []
            for _ in range(count):
                i = int(torch.randint(3, ()))
                ids.append(i)
                update(m, opt, [(examples[i], 8)], rho=.5)
                sched.step()
            return ids

        trio = init()
        run(trio, 3)
        # This file is made by this test itself in its private temp directory.
        def save(path):
            m, opt, sched = trio
            torch.save(dict(model=m.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), rng=torch.get_rng_state()),
                       path/"toy.pt")
            (path/"progress.json").write_text(json.dumps({"cursor": 3}))

        def check(path, step):
            if json.loads((path/"progress.json").read_text())["cursor"] != step:
                raise ValueError("bad cursor")

        with writer(self.root) as root:
            publish(root, 3, self.identity, save, check)
        seq = run(trio, 4)
        with writer(self.root) as root:
            folder, done = latest(root, self.identity, check)
        restored = init()
        record = torch.load(folder/"toy.pt", map_location="cpu", weights_only=True)
        for obj, key in zip(restored, ("model", "opt", "sched")):
            obj.load_state_dict(record[key])
        torch.set_rng_state(record["rng"])
        self.assertEqual(run(restored, 7-done), seq)
        for name, value in trio[0].state_dict().items():
            self.assertTrue(torch.equal(value, restored[0].state_dict()[name]))
        self.assertEqual(trio[2].state_dict(), restored[2].state_dict())


if __name__ == "__main__":
    unittest.main()
