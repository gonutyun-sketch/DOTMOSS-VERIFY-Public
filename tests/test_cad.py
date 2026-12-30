import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
from PIL import Image
from bench.accuracy import fixture, oracle, solid, CASES, K, W, H
from dotmoss_verify.cad import iou, erode
from dotmoss_verify.mesh import Mesh, load_ply
from dotmoss_verify.raster import render
from dotmoss_verify.model import Audit, PROFILES
from dotmoss_verify.checks import run


class Projection(unittest.TestCase):
    def test_analytic(self):
        for name, kind, r, rot, center, near, n in CASES[:8]:
            with self.subTest(name=name):
                ref = oracle(kind, r, rot, np.array(center), near)
                z = render(solid(kind, r, n), K, rot, np.array(center), (W, H), near)
                core = erode((z > 0) & (ref > 0))
                self.assertTrue(core.any())
                self.assertGreaterEqual(iou(z > 0, ref > 0), 0.99)
                self.assertLessEqual(np.median(abs(z[core] / ref[core] - 1)), 0.005)

    def test_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ply"
            for prefix, label in [("<", "little"), (">", "big")]:
                head = f"ply\nformat binary_{label}_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
                data = head.encode() + struct.pack(
                    prefix + "9fB3i", 0, 0, 1, 0, 1, 1, 1, 0, 1, 3, 0, 1, 2
                )
                path.write_bytes(data)
                self.assertEqual(load_ply(path).faces.tolist(), [[0, 1, 2]])
                path.write_bytes(data[:-1])
                with self.assertRaises(ValueError):
                    load_ply(path)
                path.write_bytes(data[:-4] + struct.pack(prefix + "i", 3))
                with self.assertRaises(ValueError):
                    load_ply(path)

    def test_zbuffer(self):
        v = np.array([[0.0, 0.0, 2.0], [8.0, 0.0, 2.0], [0.0, 8.0, 2.0]])
        for ids in [[[0, 1, 2], [3, 4, 5]], [[5, 4, 3], [2, 1, 0]]]:
            z = render(
                Mesh(np.vstack((v, v * 2)), np.array(ids)),
                np.eye(3),
                np.eye(3),
                np.zeros(3),
                (6, 6),
            )
            self.assertEqual(z[1, 1], 2)
            self.assertEqual(z[5, 5], 0)

    def test_behind(self):
        self.assertFalse(
            render(solid("cube", 2), K, np.eye(3), np.array([0, 0, -3]), (40, 30)).any()
        )

    def test_limits(self):
        for size, near in [((9999, 9999), 1), ((32, 32), 0), ((32, 32), float("nan"))]:
            with self.assertRaises(ValueError):
                render(solid("cube", 1), K, np.eye(3), np.zeros(3), size, near)

    def test_degenerate(self):
        z = render(
            Mesh(np.ones((3, 3)), np.array([[0, 1, 2]])),
            K,
            np.eye(3),
            np.zeros(3),
            (W, H),
        )
        self.assertFalse(z.any())


class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.scene = fixture(self.root, 160)
        self.models = self.root / "models"

    def audit(self, **kwargs):
        return run(
            Audit(self.scene, PROFILES["bop-pbr-2020"], cad=self.models, **kwargs)
        )

    def test_hidden(self):
        a = self.audit()
        self.assertEqual(a.status, "INSUFFICIENT")
        self.assertEqual(a.coverage()["C6"]["skipped"], 1)
        self.assertEqual(a.coverage()["C5"]["applied"], 4)
        self.assertEqual(a.coverage()["C5"]["errors"], 0)

    def test_bad_model(self):
        (self.models / "obj_000001.ply").write_bytes(b"invalid")
        a = self.audit()
        self.assertEqual(a.coverage()["C5"]["skipped"], 1)
        self.assertEqual(a.coverage()["C6"]["skipped"], 2)

    def test_scale(self):
        p = self.scene / "scene_camera.json"
        d = json.loads(p.read_bytes())
        d["0"]["depth_scale"] = 1.0
        p.write_text(json.dumps(d))
        a = self.audit()
        self.assertEqual(a.coverage()["C6"]["errors"], 3)
        self.assertEqual(a.coverage()["C5"]["errors"], 0)
        self.assertTrue(
            any(
                r["check_id"] == "C6"
                and r["measured"].get("hypothesis") == "depth_scale_or_unit_x10"
                for r in a.rows
            )
        )

    def test_translation(self):
        p = self.scene / "scene_gt.json"
        d = json.loads(p.read_bytes())
        d["0"][0]["cam_t_m2c"][0] += 240
        p.write_text(json.dumps(d))
        self.assertEqual(self.audit().coverage()["C5"]["errors"], 1)

    def test_saturation(self):
        Image.fromarray(np.full((120, 160), 65535, np.uint16)).save(
            self.scene / "depth/000000.png"
        )
        a = self.audit()
        self.assertEqual(a.coverage()["C6"]["applied"], 0)
        self.assertEqual(a.coverage()["C6"]["skip_rate"], 1)
        self.assertTrue(any(r["field"] == "saturation" for r in a.rows))

    def test_visibility(self):
        a = self.audit(visibility=True)
        rows = [r for r in a.rows if r["check_id"] == "C7"]
        self.assertEqual(len(rows), 4)
        for key in ["5", "15"]:
            self.assertTrue(rows[3]["measured"][key]["matching_empty"])
            self.assertIsNone(rows[3]["measured"][key]["iou"])
            self.assertEqual(rows[0]["measured"][key]["iou"], 1.0)
        self.assertEqual(a.coverage()["C7"]["errors"], 0)

    def test_delta(self):
        p = self.scene / "depth/000000.png"
        with Image.open(p) as im:
            d = np.asarray(im).copy()
        d[60, 70] = 8800
        Image.fromarray(d).save(p)
        a = self.audit(visibility=True)
        stats = next(row["measured"] for row in a.rows if row["check_id"] == "C7")
        self.assertLess(stats["5"]["iou"], stats["15"]["iou"])

    def test_outside(self):
        p = self.scene / "scene_gt.json"
        data = json.loads(p.read_bytes())
        data["0"][0]["cam_t_m2c"][0] = 10000
        p.write_text(json.dumps(data))
        a = self.audit()
        self.assertEqual(a.coverage()["C5"]["errors"], 1)
        self.assertEqual(a.coverage()["C6"]["skipped"], 2)
