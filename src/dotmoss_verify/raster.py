"""Two-sided, integer pixel centres, perspective-correct CPU z-buffer."""

from collections.abc import Iterator
import numpy as np
from .mesh import Mesh


def clip(face: np.ndarray, near: float) -> Iterator[np.ndarray]:
    """Clip a single triangle to z >= near, triangulate the resulting polygon."""
    poly = []
    a = face[-1]
    for b in face:
        if (a[2] >= near) != (b[2] >= near):
            p = a + (b - a) * ((near - a[2]) / (b[2] - a[2]))
            p[2] = near
            poly.append(p)
        if b[2] >= near:
            poly.append(b)
        a = b
    for j in range(1, len(poly) - 1):
        yield np.array([poly[0], poly[j], poly[j + 1]])


def draw(z: np.ndarray, tri: np.ndarray, k: np.ndarray) -> None:
    h, w = z.shape
    uv = tri @ k.T
    xy = uv[:, :2] / uv[:, 2, None]
    (ax, ay), (bx, by), (cx, cy) = xy.tolist()
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    if abs(area) < 1e-12:
        return
    # Closed edges avoid cracks. Z-min resolves shared edges independently of order.
    x0 = max(0, int(np.ceil(min(ax, bx, cx) - 1e-9)))
    x1 = min(w, int(np.floor(max(ax, bx, cx) + 1e-9)) + 1)
    y0 = max(0, int(np.ceil(min(ay, by, cy) - 1e-9)))
    y1 = min(h, int(np.floor(max(ay, by, cy) + 1e-9)) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    iz = 1 / tri[:, 2]
    for top in range(y0, y1, 128):
        y = np.arange(top, min(top + 128, y1))[:, None] - ay
        for left in range(x0, x1, 256):
            x = np.arange(left, min(left + 256, x1))[None, :] - ax
            b = (x * (cy - ay) - y * (cx - ax)) / area
            c = (y * (bx - ax) - x * (by - ay)) / area
            a = 1 - b - c
            q = a * iz[0] + b * iz[1] + c * iz[2]
            inside = (a >= -1e-11) & (b >= -1e-11) & (c >= -1e-11) & (q > 0)
            patch = z[top : top + len(y), left : left + x.size]
            np.minimum(
                patch,
                np.divide(1.0, q, out=np.zeros_like(q), where=inside),
                out=patch,
                where=inside,
            )


def render(
    mesh: Mesh,
    k: np.ndarray,
    r: np.ndarray,
    t: np.ndarray,
    size: tuple[int, int],
    near: float = 1.0,
) -> np.ndarray:
    w, h = size
    if min(w, h) < 1 or w * h > 16_777_216 or not 1e-6 <= near <= 1e9:
        raise ValueError("invalid image size or near plane")
    v, faces = mesh.vertices, mesh.faces
    for x, shape in ((k, (3, 3)), (r, (3, 3)), (t, (3,))):
        if x.shape != shape or not np.isfinite(x).all() or np.max(abs(x)) > 1e9:
            raise ValueError("invalid projection parameters")
    if (
        min(k[0, 0], k[1, 1]) <= 0
        or not np.array_equal(k[2], [0, 0, 1])
        or np.linalg.norm(r.T @ r - np.eye(3)) >= 1e-4
        or np.linalg.det(r) <= 0
    ):
        raise ValueError("expected pinhole intrinsics and proper rotation")
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not len(v)
        or not np.isfinite(v).all()
        or np.max(abs(v)) > 1e9
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(v)
    ):
        raise ValueError("invalid triangle mesh")
    camera = v.astype(float) @ r.T + t
    z = np.full((h, w), np.inf)
    for start in range(0, len(faces), 4096):
        batch = camera[faces[start : start + 4096]]
        valid = batch[:, :, 2] >= near
        for tri in batch[valid.all(axis=1)]:
            draw(z, tri, k)
        for tri in batch[valid.any(axis=1) & ~valid.all(axis=1)]:
            for part in clip(tri, near):
                draw(z, part, k)
    z[~np.isfinite(z)] = 0
    return z
