"""Run with python -m unittest test_cpu. No GPU or distributed setup."""

import json
import unittest
from pathlib import Path

import torch
from shapes import models, ms

from eval_harness import unit
from packing import pack


class OperatorTests(unittest.TestCase):
    def test_reference(self):
        unit()

    def test_tiling(self):
        payload = torch.arange(2 * 128 * 128, dtype=torch.int32).to(torch.uint8).view(2, 128, 128)
        scales = torch.arange(2 * 128 * 8, dtype=torch.int32).to(torch.uint8).view(2, 128, 8)
        for first in (True, False):
            packed, sf = pack((payload, scales), first)
            low, high = packed.unbind(-1)
            parts = torch.stack(((low & 15) | (high << 4), (low >> 4) | (high & 240)), -1)
            a = parts.permute(0, 1, 3, 7, 5, 2, 4, 9, 6, 8).flatten(2, 4).flatten(3)
            b = sf.transpose(2, 3).flatten(-2)
            for actual, raw in ((a, payload), (b, scales)):
                result = (
                    actual.unflatten(2, (2, 32)).transpose(1, 2).flatten(1, 3)
                    if first
                    else actual.flatten(1, 2)
                )
                self.assertTrue(torch.equal(result, raw))

    def test_plans(self):
        root = Path(__file__).parent
        plans = json.loads((root / "plans.json").read_text())
        self.assertEqual(set(plans), set(models))
        for model, rows in plans.items():
            self.assertEqual(set(rows), set(map(str, ms)))
            for size, entry in rows.items():
                cfg, m = entry["config"], int(size)
                self.assertEqual(cfg["pre"], int(m >= 128))
                self.assertEqual(m % cfg["wave"], 0)
                self.assertTrue((root / (entry["library"] + ".cu")).is_file())
                self.assertNotIn("route", cfg)
                self.assertNotIn("sample", cfg)
                self.assertEqual(
                    cfg["engine"], "persistent" if m <= 8 else "mid" if m <= 256 else "large"
                )

    def test_peer_teams(self):
        for world in (4, 8):
            for teams in (1, 2, 4, 8):
                if teams > world:
                    continue
                for width in (16, 35, 47, 55, 64):
                    count = 113
                    jobs = []
                    for b in range(width):
                        team, first = b % teams, b // teams
                        step = 1 + (width - 1 - team) // teams
                        for z in range(1, world // teams + 1):
                            dst = 3 ^ ((z % (world // teams)) + team * (world // teams))
                            jobs.extend((dst, j) for j in range(first, count, step))
                    self.assertEqual(
                        sorted(jobs), [(i, j) for i in range(world) for j in range(count)]
                    )


if __name__ == "__main__":
    unittest.main()
