"""Development fixtures only. Analytic intersections, no mesh or external data."""

import json
from pathlib import Path
import numpy as np
from PIL import Image

# shape, center in mm, half extent/radius. Last cube is hidden.
OBJECTS = [
    ("cube", -100, 0, 1000, 110),
    ("sphere", 90, 0, 1060, 160),
    ("cylinder", 640, 0, 1040, 100),
    ("cube", -140, 0, 1400, 60),
]


def surface(
    x: np.ndarray, y: np.ndarray, kind: str, a: int, b: int, c: int, r: int
) -> np.ndarray:
    """Intersect (x*z, y*z, z) with an axis-aligned solid."""
    if kind == "cube":
        lo, hi = c - r, c + r
        for ray, center in ((x, a), (y, b)):
            u, v = (center - r) / ray, (center + r) / ray
            lo = np.maximum(lo, np.minimum(u, v))
            hi = np.minimum(hi, np.maximum(u, v))
        return np.where(lo <= hi, lo, np.inf)
    sphere = kind == "sphere"
    aa = 1 + x * x + (y * y if sphere else 0)
    bb = c + a * x + (b * y if sphere else 0)
    disc = bb * bb - aa * (c * c + a * a + (b * b if sphere else 0) - r * r)
    root = np.sqrt(np.maximum(0, disc))
    lo, hi = (bb - root) / aa, (bb + root) / aa
    if not sphere:
        lo = np.maximum(lo, -r / abs(y))
        hi = np.minimum(hi, r / abs(y))
    return np.where((disc >= 0) & (lo <= hi), lo, np.inf)


def box(mask: np.ndarray, dx: int = 0, dy: int = 0) -> list[int]:
    y, x = np.nonzero(mask)
    if not x.size:
        return [-1] * 4
    return [int(x.min()) - dx, int(y.min()) - dy, int(np.ptp(x)), int(np.ptp(y))]


def generate(
    path: Path, frames: int = 1, fault: str = "clean", width: int = 160, count: int = 4
) -> None:
    if width not in (160, 640) or not 1 <= frames <= 100 or not 1 <= count <= 4:
        raise ValueError("Expected 160/640 width, 1..100 frames and 1..4 objects")
    path.mkdir(parents=True, exist_ok=False)
    for sub in ("rgb", "depth", "mask", "mask_visib"):
        (path / sub).mkdir()
    w, h, f = width, width * 3 // 4, width * 25 // 32
    cx, cy = (w - 1) / 2, (h - 1) / 2
    x = (np.arange(-w, 2 * w)[None, :] - cx) / f
    y = (np.arange(-h, 2 * h)[:, None] - cy) / f
    crop = np.s_[h : 2 * h, w : 2 * w]
    gt, camera, info, anns = {}, {}, {}, []
    layers, full, poses = [], [], []
    for i, obj in enumerate(OBJECTS[:count]):
        z = surface(x, y, *obj)
        layers.append(z[crop].copy())
        full.append(np.isfinite(z))
        poses.append(
            dict(
                obj_id=i + 1,
                cam_R_m2c=np.eye(3, dtype=int).ravel().tolist(),
                cam_t_m2c=list(obj[1:4]),
            )
        )
    nearest = np.min(layers, axis=0)
    depth = np.where(np.isfinite(nearest), np.rint(nearest * 10), 0).astype("uint16")
    # Missing measured depth at an overlap is visible for both BOP19 objects.
    depth[h // 2, w // 2] = 0
    norm = np.sqrt(1 + x[:, w : 2 * w] ** 2 + y[h : 2 * h] ** 2)
    rgb = np.zeros((h, w, 3), dtype="uint8")
    rgb[5:10, 5:10] = 90
    depth[5:10, 5:10] = 5000
    for j in range(frames):
        key = str(j)
        gt[key], info[key] = poses, []
        camera[key] = dict(cam_K=[f, 0, cx, 0, f, cy, 0, 0, 1], depth_scale=0.1)
        for i, layer in enumerate(layers):
            rgb[np.isfinite(layer) & (layer == nearest)] = [
                (200, 50, 30),
                (40, 180, 80),
                (30, 80, 200),
                (180, 180, 180),
            ][i]
            m = full[i][crop]
            v = m & ((depth == 0) | ((layer - depth / 10.0) * norm <= 5))
            n, total = int(v.sum()), int(full[i].sum())
            info[key].append(
                dict(
                    px_count_all=total,
                    px_count_visib=n,
                    px_count_valid=int((m & (depth > 0)).sum()),
                    visib_fract=n / total,
                    bbox_obj=box(full[i], w, h) if n else [-1] * 4,
                    bbox_visib=box(v),
                )
            )
            if n:
                bbox = box(m)
                if fault == "B15" and i == 1:
                    area = bbox[2] * bbox[3]
                else:
                    bbox[2] += 1
                    bbox[3] += 1
                    area = n
                anns.append(
                    dict(
                        id=len(anns),
                        image_id=j,
                        category_id=i + 1,
                        bbox=bbox,
                        area=area,
                    )
                )
            for sub, mask in [
                ("mask", v if fault == "B11" and i == 1 else m),
                ("mask_visib", v),
            ]:
                Image.fromarray(mask.astype("uint8") * 255).save(
                    path / sub / f"{j:06}_{i:06}.png"
                )
        if fault == "B5":
            info[key].pop()
        for sub, data in [("rgb", rgb), ("depth", depth)]:
            Image.fromarray(data).save(path / sub / f"{j:06}.png")
    for name, data in [
        ("gt", gt),
        ("camera", camera),
        ("gt_info", info),
        ("gt_coco", dict(annotations=anns)),
    ]:
        (path / f"scene_{name}.json").write_text(json.dumps(data), encoding="utf8")
