import ast
import hashlib
import os
from pathlib import Path
import unittest
import numpy as np
from dotmoss_verify import reference as ref


class TestReference(unittest.TestCase):
    def test_delta_boundary(self):
        scene = np.array([[0, 100, 100, 100]])
        model = np.array([[150, 105, 106, 0]])
        np.testing.assert_array_equal(
            ref.estimate_visib_mask_gt(scene, model, 5), [[True, True, False, False]]
        )

    @unittest.skipUnless(
        os.getenv("BOP_SOURCE"), "set BOP_SOURCE to pinned source directory"
    )
    def test_upstream(self):
        original = {"np": np}
        for name, digest in [
            (
                "misc",
                "300f4b65e28a2f487bb0aa7e76689a701dbb340940205ee1051f59c923b68ce0",
            ),
            (
                "visibility",
                "3776fd4e242a09d87403f6d164e2a2faff290c2b2435679e57077f6b854119f9",
            ),
        ]:
            raw = (Path(os.environ["BOP_SOURCE"]) / (name + ".py")).read_bytes()
            raw = raw.replace(b"\r\n", b"\n")  # git may check out CRLF on Windows
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
            # Only the original definitions, excluding unrelated rendering imports.
            tree = ast.parse(raw)
            tree.body = [n for n in tree.body if getattr(n, "name", None) in vars(ref)]
            exec(compile(tree, name, "exec"), original)
        rng = np.random.default_rng(42)
        for _ in range(100):
            d = rng.integers(0, 2048, (19, 32), dtype=np.uint16)
            k = np.array([[rng.uniform(20, 200), 0, 16], [0, 88, 9], [0, 0, 1]])
            dist = original["depth_im_to_dist_im_fast"](d, k)
            np.testing.assert_array_equal(ref.depth_im_to_dist_im_fast(d, k), dist)
            for mode in ("bop18", "bop19"):
                args = (dist, np.roll(dist, 1), 5, mode)
                np.testing.assert_array_equal(
                    ref.estimate_visib_mask_gt(*args),
                    original["estimate_visib_mask_gt"](*args),
                )
            for clip in (True, False):
                args = (*rng.integers(-10, 50, (2, 32)), (32, 19), clip)
                self.assertEqual(
                    ref.calc_2d_bbox(*args), original["calc_2d_bbox"](*args)
                )
