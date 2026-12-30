import unittest
from pathlib import Path
import numpy as np
from dotmoss_verify.model import Audit, PROFILES, InstanceRecord
from dotmoss_verify.cad import check_depth
from dotmoss_verify.quality import frame_quality, peak


class Quality(unittest.TestCase):
    def setUp(self):
        self.z = np.full((44, 44), 1000.0)
        self.v = np.ones_like(self.z, bool)
        self.depth = self.z.astype(np.uint16)
        self.rgb = np.zeros((44, 44, 3), np.uint8)

    def check(self):
        a = Audit(Path("."), PROFILES["bop-real"])
        a.inst = InstanceRecord(
            0, 1, np.eye(3), np.ones(3), {"px_count_visib": int(self.v.sum())}
        )
        check_depth(a, self.z, self.v, self.depth, 1.0, np.eye(3), np.ones_like(self.v))
        return a, a.rows[-1]["measured"]

    def quality(self, foreground=True):
        a = Audit(Path("."), PROFILES["bop-real"])
        frame_quality(
            a, self.rgb, self.depth, foreground, self.v if foreground else None
        )
        return a

    def test_single(self):
        self.depth[:] = 0
        self.depth[10, 10] = 1000
        a, r = self.check()
        self.assertEqual(r["samples"], 1)
        self.assertEqual(r["valid_ratio"], 1 / 1600)
        self.assertEqual(r["state"], "invalid_depth")
        self.assertEqual(a.status, "INSUFFICIENT")
        self.assertEqual(a.coverage()["C6"]["applied"], 0)

    def test_bare_minimum(self):
        self.v[:] = False
        self.v[:12, :12] = True
        self.depth[6:] = 0
        a, r = self.check()
        self.assertEqual((r["samples"], r["valid_ratio"], a.status), (32, 0.5, "PASS"))
        self.depth[2, 2] = 0
        self.assertEqual(self.check()[0].status, "INSUFFICIENT")

    def test_half(self):
        self.depth[22:] = 0
        self.assertEqual(self.check()[0].status, "PASS")
        self.depth[21, 21] = 0
        self.assertEqual(self.check()[0].status, "INSUFFICIENT")

    def test_tiny(self):
        self.v[4:] = False
        self.assertEqual(self.check()[1]["state"], "small_object")

    def test_hidden_or_corrupt(self):
        self.v[:] = False
        self.assertEqual(self.check()[1]["state"], "expected_occlusion")
        self.v[:] = True
        self.depth[:] = 65535
        self.assertEqual(self.check()[1]["state"], "invalid_depth")

    def test_patch(self):
        self.depth[9:13, 10:14] = 1550
        a, r = self.check()
        self.assertEqual(a.status, "FAIL")
        self.assertEqual(r["median_abs_relative"], 0)
        self.assertEqual(r["over_5pct"], 0.01)
        self.assertEqual(r["peak5"]["count"], 16)
        self.assertGreater(r["max_relative"], r["p99"])
        self.depth[9, 10] = 1000
        self.assertEqual(self.check()[0].status, "PASS")

    def test_exact_thresholds(self):
        self.depth[:] = 1020
        self.assertEqual(self.check()[0].status, "PASS")
        self.depth[9:13, 10:14] = 1050
        self.assertEqual(self.check()[1]["over_5pct"], 0.0)

    def test_global_distribution(self):
        self.depth[2:8] = 1100
        r = self.check()[1]
        self.assertAlmostEqual(r["p90"], 0.1)
        self.assertAlmostEqual(r["p95"], 0.1)
        self.assertAlmostEqual(r["over_2pct"], 0.15)

    def test_chunk_boundary(self):
        m = np.zeros((310, 60), bool)
        m[254:259, 5:10] = True
        self.assertEqual(peak(m), dict(xy=[5, 254], count=25))

    def test_black(self):
        self.assertEqual(self.quality().rows[0]["field"], "black RGB")
        self.rgb[:] = [200, 10, 2]
        self.assertEqual(self.quality().rows[0]["field"], "constant RGB")

    def test_empty_dark(self):
        self.depth[:] = 0
        self.assertEqual(self.quality(False).coverage()["R1"]["errors"], 0)
        self.rgb[::2] = 1
        self.depth[:] = 1000
        self.assertFalse(self.quality().rows)

    def test_global_depth(self):
        for value in [0, 65535]:
            self.depth[:] = value
            self.assertEqual(self.quality().status, "FAIL")
            self.assertNotEqual(self.quality(False).status, "FAIL")

    def test_depth_patch(self):
        for value in [0, 65535, 2000]:
            self.depth[10:14, 10:14] = value
            self.assertIn("depth patch", [r["field"] for r in self.quality().rows])

    def test_partial_saturation(self):
        self.depth[3, 3] = 65535
        self.assertIn("partial saturation", [r["field"] for r in self.quality().rows])
        self.assertEqual(self.check()[1]["saturated_px"], 1)
