"""Content-based batch recovery, using only the built-in synthetic fixture."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hybrid import scene, B, observe_workers
from dotmoss_verify import cli
from dotmoss_verify.hybrid import batch


class Resume(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name)
        self.data, self.models = scene(root, [[(B, B, None)]])
        self.out = root / "out"
        self.result = self.out / "scenes" / self.data.name
        self.gt = self.data / "scene_gt.json"
        self.cad = self.models / "obj_000001.ply"

    def go(self, *more, out=None):
        args = ["dotmoss-verify", "batch", str(self.data), "--models", str(self.models),
                "--out", str(out or self.out), "--convention", "minus-half-5mm", "--backend", "cpu", *more]
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", args), contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                code = cli.main()
            except SystemExit as exc:
                code = exc.code
        return code, buf.getvalue()

    def same_metadata(self, path, data):
        old = path.stat()
        self.assertNotEqual(path.read_bytes(), data)
        path.write_bytes(data)
        os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
        new = path.stat()
        self.assertEqual((old.st_size, old.st_mtime_ns), (new.st_size, new.st_mtime_ns))

    def shift(self):
        d = json.loads(self.gt.read_bytes())
        t = d["0"][0]["cam_t_m2c"]
        self.assertEqual(t[0], 60.0)
        t[0] += 20.0
        self.same_metadata(self.gt, json.dumps(d).encode())

    def test_20mm_same_size_same_mtime(self):
        self.assertEqual(self.go()[0], 0)
        self.assertIn("1 finished before", self.go()[1])
        self.shift()
        code, text = self.go()
        fresh = self.out.parent / "fresh"
        self.assertEqual(self.go(out=fresh)[0], 1)
        expected = (fresh / "scenes" / self.data.name / "report.json").read_bytes()
        self.assertEqual(json.loads(expected)["objects"][0]["decision"], "REJECT")
        self.assertEqual(code, 1, text)
        self.assertIn("0 finished before", text)
        self.assertEqual((self.result / "report.json").read_bytes(), expected)

    def test_every_input_same_metadata(self):
        self.assertEqual(self.go()[0], 0)
        for p in [*sorted(q for q in self.data.rglob("*") if q.is_file()), self.cad]:
            with self.subTest(file=p.name, kind=p.parent.name):
                original = p.read_bytes()
                self.same_metadata(p, bytes([original[0] ^ 1]) + original[1:])
                self.assertIn("0 finished before", self.go()[1])
                self.same_metadata(p, original)
                self.assertEqual(self.go()[0], 0)

    def test_integrity_and_old_format(self):
        self.assertEqual(self.go()[0], 0)
        for name, contents in [("done.json", b"null"), ("done.json", b'{"input":[]}' ),
                               ("manifest.json", b"{}"), ("summary.txt", b""), ("report.html", b"x"),
                               ("report.json", b"{}")]:
            with self.subTest(file=name):
                (self.result / name).write_bytes(contents)
                code, text = self.go()
                self.assertEqual(code, 0, text)
                self.assertIn("0 finished before", text)
        p = self.result / "done.json"
        d = json.loads(p.read_bytes())
        d.update(status="FAIL", objects={"REJECT": 999})
        p.write_text(json.dumps(d))
        code, text = self.go()
        self.assertEqual(code, 0, text)
        self.assertIn("0 finished before", text)

    def test_settings_isolation(self):
        self.assertEqual(self.go()[0], 0)
        for extra in [("--near-mm", "2"), ("--pictures",), ("--backend", "auto"),
                      ("--convention", "integer-5mm")]:
            self.assertEqual(self.go(*extra)[0], 2)
        self.assertIn("1 finished before", self.go("--jobs", "1")[1])

    def during(self, change):
        fired = []
        def inject(proc):
            fired.append(proc.pid)
            change()
        with observe_workers(batch, after=inject):
            code, text = self.go()
        self.assertEqual(len(fired), 1)
        self.assertEqual(code, 6, text)
        self.assertFalse((self.result / "done.json").exists())
        self.assertFalse(json.loads((self.out / "batch.json").read_bytes())["total"]["complete"])

    def test_injection_exception_reaps_worker(self):
        children = []
        def interrupt(proc):
            children.append(proc)
            raise RuntimeError("test injection stopped")
        with observe_workers(batch, after=interrupt):
            with self.assertRaisesRegex(RuntimeError, "test injection stopped"):
                self.go()
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(children[0].stdin.closed)
        logs = list((self.out / "unfinished").glob("*-start.log"))
        self.assertEqual(len(logs), 1)
        logs[0].unlink()  # Windows refuses this while the child's handle is open.
        self.assertEqual(self.go()[0], 0)

    def test_pose_during_inspection(self):
        self.during(self.shift)
        self.assertEqual(self.go()[0], 1)

    def test_transient_worker_answer_lock_preserves_rejection(self):
        self.shift()
        read = Path.read_text
        attempts = []
        def locked(path, *args, **kwargs):
            if path.suffix == ".code":
                attempts.append(path.name)
                if len(attempts) == 1:
                    raise PermissionError("worker answer temporarily locked")
            return read(path, *args, **kwargs)
        with mock.patch.object(Path, "read_text", locked):
            code, text = self.go()
        self.assertEqual(code, 1, text)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(attempts[0], attempts[1])
        doc = json.loads((self.result / "report.json").read_bytes())
        self.assertEqual(doc["objects"][0]["decision"], "REJECT")
        self.assertIn("1 finished before", self.go()[1])

    def test_persistent_worker_answer_lock_is_an_error(self):
        read = Path.read_text
        def locked(path, *args, **kwargs):
            if path.suffix == ".code":
                raise PermissionError("worker answer still locked")
            return read(path, *args, **kwargs)
        with mock.patch.object(Path, "read_text", locked):
            code, text = self.go()
        self.assertEqual(code, 6, text)
        self.assertIn("worker answer still locked", text)
        self.assertFalse((self.result / "done.json").exists())
        self.assertFalse(json.loads((self.out / "batch.json").read_bytes())["total"]["complete"])
        self.assertEqual(self.go()[0], 0)

    def test_cad_during_inspection(self):
        self.during(lambda: self.same_metadata(self.cad, self.cad.read_bytes().replace(b"-40.0", b"-41.0")))
        self.assertIn("0 finished before", self.go()[1])

    def test_previous_hit_changed_before_finish(self):
        self.assertEqual(self.go()[0], 0)
        read = batch.kept
        def race(*args, **kwargs):
            value = read(*args, **kwargs)
            self.shift()
            return value
        with mock.patch.object(batch, "kept", race):
            code, text = self.go()
        self.assertEqual(code, 6, text)
        self.assertFalse((self.result / "done.json").exists())


if __name__ == "__main__":
    unittest.main()
