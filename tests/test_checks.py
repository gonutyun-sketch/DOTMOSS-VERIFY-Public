import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from dotmoss_verify.model import Audit, PROFILES
from dotmoss_verify.reader import frames
from dotmoss_verify.checks import run, bbox
from dotmoss_verify.cli import results
from dotmoss_verify.toy import generate


class TestScene(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "ycbv/train_pbr/000000"
        generate(self.path)

    def audit(self, profile="bop-pbr-2020", **kwargs):
        return run(Audit(self.path, PROFILES[profile], **kwargs))

    def errors(self, **kwargs):
        return {
            r["check_id"] for r in self.audit(**kwargs).rows if r["severity"] == "error"
        }

    def edit(self, key, fn):
        path = self.path / f"scene_{key}.json"
        data = json.loads(path.read_bytes())
        fn(data)
        path.write_text(json.dumps(data))

    def test_clean_profiles_and_hidden(self):
        for profile in list(PROFILES)[:3]:
            a = self.audit(profile)
            self.assertEqual(len(a.rows), 1)
            self.assertEqual(a.rows[0]["severity"], "info")
            self.assertEqual(a.rows[0]["measured"]["missing_share"], 1)
            self.assertIsNone(a.rows[0]["measured"]["per_instance"]["3"])
            self.assertTrue(any(s["gt_index"] == 2 for s in a.skips))
            self.assertEqual(a.checked["R2"], 4)

    def test_golden(self):
        self.assertEqual(
            results(self.audit()), Path(__file__).with_name("golden.jsonl").read_bytes()
        )

    def test_exclusive(self):
        self.assertEqual(self.errors(profile="exclusive-segmentation"), {"C2"})

    def test_reader_and_units(self):
        f = next(frames(Audit(self.path, PROFILES["bop-real"])))
        self.assertEqual(f.camera.K.shape, (3, 3))
        self.assertEqual(f.load_depth_mm()[60, 70], 890)
        self.assertEqual(f.load_depth_mm()[60, 80], 0)
        self.assertEqual(f.instances[2].obj_id, 3)

    def test_single_pixel(self):
        self.assertEqual(bbox(np.ones((1, 1), bool)), [0, 0, 0, 0])
        self.assertEqual(bbox(np.ones((1, 1), bool), 1), [0, 0, 1, 1])
        self.assertEqual(bbox(np.zeros((2, 1), bool)), [-1] * 4)

    def test_injections(self):
        for fault, code in [("B5", "S1"), ("B11", "C4"), ("B15", "C3")]:
            with self.subTest(fault=fault):
                self.path = self.root / fault / "000000"
                generate(self.path, fault=fault)
                self.assertIn(code, self.errors())

    def test_more_frames(self):
        self.path = self.root / "other"
        generate(self.path, frames=3, count=1)
        self.edit("camera", lambda d: d["1"].update(cam_K=[1]))
        a = self.audit()
        self.assertEqual([r["im_id"] for r in a.rows if r["check_id"] == "C2"], [0, 2])
        self.assertEqual(self.errors(), {"S1"})

    def test_duplicate(self):
        (self.path / "scene_gt.json").write_text('{"0":[],"0":[]}')
        self.assertIn("duplicate key", self.audit().rows[0]["measured"])

    def test_ids(self):
        self.edit("camera", lambda d: d.update({"1": d["0"]}))
        self.assertEqual(self.errors(), {"S1"})

    def test_models(self):
        p = self.path.parent.parent / "models"
        p.mkdir()
        (p / "models_info.json").write_text('{"1":{}}')
        self.assertEqual(self.errors(), {"S1"})

    def test_missing_gt(self):
        (self.path / "scene_gt.json").unlink()
        self.assertEqual(self.errors(), {"S1"})

    def test_missing_optional(self):
        (self.path / "mask/000000_000000.png").unlink()
        (self.path / "scene_gt_info.json").unlink()
        self.assertFalse(self.errors())
        self.assertTrue(any(s["check_id"] == "C1" for s in self.audit().skips))

    def test_missing_rgb(self):
        (self.path / "rgb/000000.png").unlink()
        self.assertEqual(self.errors(), {"S1"})

    def test_jpeg(self):
        p = self.path / "rgb/000000.png"
        with Image.open(p) as im:
            im.save(p.with_suffix(".jpg"))
        p.unlink()
        self.assertFalse(self.errors())

    def test_resolution(self):
        self.assertEqual(self.errors(size=(100, 100)), {"S1"})

    def test_bad_depth_type(self):
        Image.new("L", (160, 120)).save(self.path / "depth/000000.png")
        self.assertEqual(self.errors(), {"S1"})

    def test_corrupt_mask(self):
        p = self.path / "mask/000000_000000.png"
        p.write_bytes(b"bad")
        self.assertEqual(self.errors(), {"S1"})
        Image.new("L", (160, 120), 42).save(p)
        self.assertEqual(self.errors(), {"S1"})

    def test_nonfinite(self):
        for v in [float("nan"), float("inf"), True, "1"]:
            self.edit("camera", lambda d: d["0"].update(depth_scale=v))
            self.assertEqual(self.errors(), {"S1"})

    def test_scale(self):
        self.edit("camera", lambda d: d["0"].pop("depth_scale"))
        self.assertEqual(self.errors(), {"S2"})
        self.edit("camera", lambda d: d["0"].update(depth_scale=0))
        self.assertEqual(self.errors(), {"S2"})

    def test_camera(self):
        self.edit("camera", lambda d: d["0"].update(cam_K=[0, 0, -1, 0, 1, 0, 0, 0, 0]))
        self.assertEqual(
            {r["severity"] for r in self.audit().rows}, {"info", "warning", "error"}
        )

    def test_pose(self):
        self.edit(
            "gt",
            lambda d: d["0"][0].update(
                cam_R_m2c=[-1, 0, 0, 0, 1, 0, 0, 0, 1], cam_t_m2c=[0, 0, 0]
            ),
        )
        self.assertEqual(
            [r["field"] for r in self.audit().rows if r["check_id"] == "S2"],
            ["cam_R_m2c", "cam_t_m2c.z"],
        )

    def test_counts(self):
        self.edit(
            "gt_info", lambda d: d["0"][0].update(px_count_all=0, visib_fract=1.1)
        )
        self.assertIn("C4", self.errors())

    def test_outside_and_hidden(self):
        a = np.zeros((120, 160), np.uint8)
        a[1, 2] = 255
        Image.fromarray(a).save(self.path / "mask_visib/000000_000003.png")
        self.assertEqual(self.errors(), {"C1", "C3", "C4", "R2"})

    def test_coco_order(self):
        self.edit("gt_coco", lambda d: d["annotations"].reverse())
        self.assertFalse(self.errors())

    def test_coco_unknown_image(self):
        self.edit("gt_coco", lambda d: d["annotations"][0].update(image_id=900))
        self.assertIn("S1", self.errors())

    def test_fraction_tolerance(self):
        self.edit("gt_info", lambda d: d["0"][3].update(visib_fract=0.0000009))
        self.assertFalse(self.errors())
        self.edit("gt_info", lambda d: d["0"][3].update(visib_fract=0.000001))
        self.assertEqual(self.errors(), {"C4"})

    def test_no_overlap(self):
        self.path = self.root / "single"
        generate(self.path, count=1)
        self.assertFalse(self.errors(profile="exclusive-segmentation"))

    def test_cli(self):
        def invoke(out, profile):
            return subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "dotmoss_verify.cli",
                    "check",
                    str(self.path),
                    "--out",
                    str(self.root / out),
                    "--profile",
                    profile,
                ],
                capture_output=True,
            )

        self.assertEqual(invoke("result", "bop-real").returncode, 0)
        self.assertEqual(invoke("result", "bop-real").returncode, 2)
        self.assertEqual(invoke("exclusive", "exclusive-segmentation").returncode, 1)
        self.assertTrue((self.root / "result/manifest.json").is_file())
