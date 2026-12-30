"""CAD depth backends. All return camera z in mm at integer pixel positions of the K they are given.

cpu     the existing rasterizer, always available, unchanged
embree  Intel Embree through the optional package `embreex`, about ten times faster
"""

import numpy as np
from ..cad import bounds
from ..mesh import Mesh
from ..raster import render


def box(xyz, k, w, h):
    """Pixel box that holds every projected vertex, clipped to 0..w, 0..h."""
    uv = xyz @ k.T
    uv = uv[:, :2] / uv[:, 2:]
    lo = np.maximum(np.floor(uv.min(0)) - 2, 0).astype(int)
    hi = np.minimum(np.ceil(uv.max(0)) + 3, [w, h]).astype(int)
    return *lo, *hi


class Cpu:
    name = "cpu"
    most = 100  # every rendering costs as much as a whole one

    def window(self, mesh, k, r, t, area, near):
        x0, y0, x1, y1 = area
        local = k.copy()
        local[:2, 2] -= [x0, y0]
        return render(mesh, local, r, t, (x1 - x0, y1 - y0), near)

    def depth(self, mesh: Mesh, k, r, t, size, near=1.0, tile=512) -> tuple[np.ndarray, int, list[int]]:
        """Depth inside the image, plus pixel count and box of the shape on the 3x BOP canvas."""
        w, h = size
        if min(w, h) < 1 or w * h > 16_777_216:
            raise ValueError("invalid image size")
        z = np.zeros((h, w))
        big = k.copy()
        big[:2, 2] += [w, h]
        xyz = mesh.vertices.astype(float) @ r.T + t
        area = box(xyz, big, 3 * w, 3 * h) if (xyz[:, 2] >= near).all() else (0, 0, 3 * w, 3 * h)
        total, ends = 0, []
        for y in range(area[1], area[3], tile):
            for x in range(area[0], area[2], tile):
                a = x, y, min(x + tile, area[2]), min(y + tile, area[3])
                part = self.window(mesh, big, r, t, a, near)
                on = part > 0
                if not on.any():
                    continue
                total += int(on.sum())
                bx, by, bw, bh = bounds(on)
                ends.append((x + bx, y + by, x + bx + bw, y + by + bh))
                c = max(a[0], w), max(a[1], h), min(a[2], 2 * w), min(a[3], 2 * h)
                if c[0] < c[2] and c[1] < c[3]:
                    z[c[1] - h : c[3] - h, c[0] - w : c[2] - w] = part[c[1] - y : c[3] - y, c[0] - x : c[2] - x]
        if not total:
            return z, 0, [-1] * 4
        e = np.array(ends)
        x0, y0, x1, y1 = [int(v) for v in (*e[:, :2].min(0), *e[:, 2:].max(0))]
        return z, total, [x0 - w, y0 - h, x1 - x0, y1 - y0]


    def at_pixels(self, mesh, k, r, t, size, near, y, x):
        """Depth at some pixels only."""
        return self.depth(mesh, k, r, t, size, near)[0][y, x]


class Embree(Cpu):
    name = "embree"
    most = 600
    kept = {}  # shared, so the next scene finds the CAD ready

    def __init__(self):
        from embreex import rtcore_scene
        from embreex.mesh_construction import TriangleMesh

        self.scene, self.triangles = rtcore_scene.EmbreeScene, TriangleMesh

    def window(self, mesh, k, r, t, area, near):
        if self.crosses(mesh, r, t, near):
            # embreex exposes no near distance, so shapes crossing the near plane keep the exact path.
            return super().window(mesh, k, r, t, area, near)
        x0, y0, x1, y1 = area
        yy, xx = np.mgrid[y0:y1, x0:x1]
        return self.trace(mesh, k, r, t, yy.ravel(), xx.ravel()).reshape(xx.shape)

    def crosses(self, mesh, r, t, near):
        return (mesh.vertices @ r[2] + t[2]).min() < near

    def at_pixels(self, mesh, k, r, t, size, near, y, x):
        if self.crosses(mesh, r, t, near):
            return super().at_pixels(mesh, k, r, t, size, near, y, x)
        return self.trace(mesh, k, r, t, y, x)

    def trace(self, mesh, k, r, t, row, col):
        if id(mesh) not in self.kept:
            while self.kept and sum(len(m.faces) for _, _, m in self.kept.values()) > 2_000_000:
                del self.kept[next(iter(self.kept))]
            scene = self.scene()
            self.kept[id(mesh)] = scene, self.triangles(scene, mesh.vertices[mesh.faces].astype(np.float32)), mesh
        y = (row - k[1, 2]) / k[1, 1]
        d = np.c_[(col - k[0, 2] - k[0, 1] * y) / k[0, 0], y, np.ones(len(y))]
        # Rays live in model space and are not normalised, the hit parameter is camera z.
        start = np.broadcast_to(-r.T @ t, d.shape).astype(np.float32)
        hit = self.kept[id(mesh)][0].run(start.copy(), (d @ r).astype(np.float32), output=True)
        return np.where(hit["primID"] >= 0, hit["tfar"], 0).astype(float)


def select(name="auto"):
    """Returns (backend, note). `auto` never fails, an explicit `embree` does when it is missing."""
    if name == "cpu":
        return Cpu(), "requested"
    if name not in ("auto", "embree"):
        raise ValueError(f"unknown backend {name}")
    try:
        return Embree(), "requested" if name == "embree" else "embreex found"
    except (ImportError, OSError) as exc:
        if name == "embree":
            raise ValueError(f"backend embree is not available: {exc}. Install the optional extra or use --backend cpu") from exc
        return Cpu(), f"embreex not available ({type(exc).__name__}), using the built-in rasterizer"
