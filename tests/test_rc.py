"""Release safety regressions through the public CLI."""
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid import A, B, command, scene


class Release(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.s, self.m = scene(self.root, [[(A,A,None), (B,B,None)]] * 2)

    def inspect(self, name):
        return command("inspect", self.s, "--out", self.root/name, "--models", self.m,
                       "--backend", "cpu", "--convention", "minus-half-5mm")

    def test_corrupt_png_crc(self):
        for kind in ("rgb", "depth", "mask", "mask_visib"):
            with self.subTest(kind=kind):
                p = self.s/kind/("000000_000000.png" if kind.startswith("mask") else "000000.png")
                raw = p.read_bytes()
                data = bytearray(raw)
                i = data.index(b"IDAT")
                data[i+4+int.from_bytes(data[i-4:i], "big")] ^= 1
                p.write_bytes(data)
                self.assertEqual(self.inspect(kind), 1)
                report = json.loads((self.root/kind/"report.json").read_bytes())
                self.assertEqual(report["objects"][0]["decision"], "REJECT")
                p.write_bytes(raw)

    def test_missing_end(self):
        p = self.s/"rgb/000000.png"
        p.write_bytes(p.read_bytes()[:-12])
        self.assertEqual(self.inspect("end"), 1)

    def test_supplied_null_and_optional_absence(self):
        p = self.s/"scene_gt_info.json"
        data = json.loads(p.read_bytes())
        data["0"][0] = None
        p.write_text(json.dumps(data))
        self.assertEqual(self.inspect("null"), 1)
        p.unlink()
        self.assertEqual(self.inspect("optional"), 0)

    def test_catalog_and_resume(self):
        p = self.m/"models_info.json"
        p.write_bytes(b'{"1":{}}')
        args = ["--models", self.m, "--backend", "cpu", "--convention", "minus-half-5mm"]
        for i, code in enumerate([0, 1, 0]):
            stamp = p.stat()
            p.write_bytes(b'{"2":{}}' if i == 1 else b'{"1":{}}')
            os.utime(p, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            self.assertEqual(command("batch", self.s, "--out", self.root/"batch", *args), code)
            self.assertEqual(self.inspect(str(i)), code)
