"""Synthetic development benchmark. Analytic ray/solid truth, independent mesh ray probe."""

import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dotmoss_verify.mesh import Mesh, load_ply
from dotmoss_verify.raster import render
from dotmoss_verify.cad import erode, iou
from dotmoss_verify.toy import OBJECTS, generate

W, H = 320, 240
K = np.array([[252.0, 0, 159.5], [0, 248.0, 119.5], [0, 0, 1.0]])
Y, X = np.indices((H, W))
RAYS = np.stack(
    ((X - K[0, 2]) / K[0, 0], (Y - K[1, 2]) / K[1, 1], np.ones_like(X)), axis=-1
)
IDENTITY = np.eye(3)


def solid(kind: str, r: float, n: int = 96) -> Mesh:
    if kind == "cube":
        v = np.array(
            [[x, y, z] for z in [-1, 1] for y in [-1, 1] for x in [-1, 1]], float
        )
        f = []
        for a, b, c, d in [
            (0, 1, 3, 2),
            (4, 5, 7, 6),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 2, 6, 4),
            (1, 3, 7, 5),
        ]:
            f.extend([(a, b, c), (a, c, d)])
        return Mesh(v * r, np.array(f))
    angles = np.arange(n) * 2 * np.pi / n
    heights = (
        np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[1:-1]
        if kind == "sphere"
        else [-1, 1]
    )
    points = [[0, -1, 0]]
    faces = []
    for j, h in enumerate(heights):
        y, rad = (np.sin(h), np.cos(h)) if kind == "sphere" else (h, 1.0)
        points.extend(zip(rad * np.cos(angles), np.full(n, y), rad * np.sin(angles)))
        for i in range(n):
            a = 1 + j * n + i
            b = 1 + j * n + (i + 1) % n
            if not j:
                faces.append((0, a, b))
            else:
                faces.extend([(a - n, b - n, b), (a - n, b, a)])
            if j == len(heights) - 1:
                faces.append((1 + len(heights) * n, b, a))
    points.append([0, 1, 0])
    return Mesh(np.array(points) * r, np.array(faces))


def save(mesh: Mesh, p: Path) -> None:
    with p.open("w", encoding="ascii") as f:
        print(
            f"ply\nformat ascii 1.0\nelement vertex {len(mesh.vertices)}\nproperty double x\nproperty double y\nproperty double z\nelement face {len(mesh.faces)}\nproperty list uchar int vertex_indices\nend_header",
            file=f,
        )
        np.savetxt(f, mesh.vertices, fmt="%.17g")
        np.savetxt(
            f, np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)), fmt="%d"
        )


def oracle(
    kind: str, r: float, rot: np.ndarray, t: np.ndarray, near: float
) -> np.ndarray:
    # Camera ray in local object coordinates o + z*d. Slabs and quadratics only.
    d = RAYS @ rot
    o = -t @ rot
    lo = np.full((H, W), -np.inf)
    hi = -lo
    for j in [0, 1, 2] if kind == "cube" else [1] if kind == "cylinder" else []:
        a, b = (-r - o[j]) / d[:, :, j], (r - o[j]) / d[:, :, j]
        lo = np.maximum(lo, np.minimum(a, b))
        hi = np.minimum(hi, np.maximum(a, b))
    if kind != "cube":
        idx = [0, 2] if kind == "cylinder" else [0, 1, 2]
        v = d[:, :, idx]
        aa = (v * v).sum(-1)
        bb = v @ o[idx]
        delta = bb**2 - aa * (o[idx] @ o[idx] - r * r)
        root = np.sqrt(np.maximum(delta, 0))
        lo = np.maximum(lo, (-bb - root) / aa)
        hi = np.minimum(hi, (-bb + root) / aa)
        hi[delta < 0] = -np.inf
    # Two-sided triangle surfaces. A clipped entry exposes the exit, not a solid cap.
    return np.where((hi >= lo) & (hi >= near), np.where(lo >= near, lo, hi), 0.0)


def probe(
    mesh: Mesh,
    rot: np.ndarray,
    t: np.ndarray,
    near: float,
    z: np.ndarray,
    truth: np.ndarray,
) -> dict:
    # Independent convex half-space ray interval on the SAME polyhedron.
    tri = mesh.vertices[mesh.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals *= np.sign((normals * tri[:, 0]).sum(1))[:, None]
    offsets = (normals * tri[:, 0]).sum(1) + normals @ (t @ rot)
    pick = np.random.default_rng(42)
    fg = np.flatnonzero(truth)
    ids = np.unique(
        np.r_[
            pick.choice(W * H, 128, replace=False),
            pick.choice(fg, min(128, len(fg)), replace=False),
            np.flatnonzero((truth > 0) != (z > 0))[:512],
        ]
    )
    out = []
    for chunk in np.array_split(ids, (len(ids) + 31) // 32):
        den = normals @ (RAYS.reshape(-1, 3)[chunk] @ rot).T
        q = np.divide(offsets[:, None], den, out=np.zeros_like(den), where=den != 0)
        enter = np.where(den < 0, q, -np.inf).max(0)
        leave = np.where(den > 0, q, np.inf).min(0)
        bad = ((den == 0) & (offsets[:, None] < 0)).any(0)
        out.extend(
            np.where(
                (enter <= leave + 1e-8) & (leave >= near) & ~bad,
                np.where(enter >= near, enter, leave),
                0,
            )
        )
    ray = np.asarray(out)
    actual = z.flat[ids]
    ok = (actual > 0) & (ray > 0)
    return dict(
        probe_rays=len(ids),
        probe_disagree=int(((actual > 0) != (ray > 0)).sum()),
        probe_common=int(ok.sum()),
        probe_max_mm=float(abs(actual[ok] - ray[ok]).max()) if ok.any() else None,
    )


def rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


CASES = [
    ("cube", "cube", 130, IDENTITY, [0, 0, 850], 1, 96),
    ("sphere", "sphere", 145, IDENTITY, [-52, 17, 800], 1, 96),
    ("cylinder", "cylinder", 140, IDENTITY, [34, 14, 795], 1, 96),
    ("rotated", "cube", 140, rotation(0.61), [16, -15, 720], 1, 96),
    ("cropped", "cube", 155, rotation(0.43), [421, 15, 760], 1, 96),
    ("front", "cube", 98, IDENTITY, [-62, 0, 610], 1, 96),
    ("behind", "sphere", 160, IDENTITY, [62, 0, 900], 1, 96),
    ("near", "cube", 21, rotation(0.52), [7, 0, 64], 48, 96),
    ("coarse sphere", "sphere", 145, IDENTITY, [-52, 17, 800], 1, 12),
    ("coarse cylinder", "cylinder", 140, IDENTITY, [34, 14, 795], 1, 12),
    ("outside", "cube", 50, IDENTITY, [1000, 0, 700], 1, 96),
]


def palette(z: np.ndarray, truth: np.ndarray) -> np.ndarray:
    d = truth[truth > 0]
    a = np.clip((z - d.min()) / max(1, np.ptp(d)), 0, 1) if d.size else z
    result = np.stack([75 + 148 * (1 - a), 204 - 106 * a, 225 - 25 * a], -1).astype(
        "uint8"
    )
    result[z == 0] = [15, 26, 44]
    return result


def benchmark(out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=False)
    board = Image.new("RGB", (1024, 70 + len(CASES) * 188), (9, 17, 31))
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=17)
    draw.text(
        (24, 14),
        "DOTMOSS VERIFY     /     CPU CAD projection     •     320 x 240 px     /     millimetres",
        font=font,
        fill="white",
    )
    for x, label in [
        (24, "T0  /  object"),
        (260, "Analytic depth"),
        (510, "Raster depth"),
        (760, "Residual   x10"),
    ]:
        draw.text((x, 43), label, font=font, fill="#91d8e8")
    rows = []
    layers = {}
    for i, (name, kind, r, rot, center, near, n) in enumerate(CASES):
        t = np.array(center, float)
        mesh = solid(kind, r, n)
        truth = oracle(kind, r, rot, t, near)
        times = []
        for _ in range(3):
            start = time.perf_counter_ns()
            z = render(mesh, K, rot, t, (W, H), near)
            times.append((time.perf_counter_ns() - start) / 1e6)
        common = (truth > 0) & (z > 0)
        core = erode(common)
        score = iou(z > 0, truth > 0)
        relative = abs(z[core] / truth[core] - 1)
        median = float(np.median(relative)) if relative.size else None
        state = (
            "N/A"
            if median is None or score is None
            else "PASS"
            if score >= 0.99 and median <= 0.005
            else "FAIL"
        )
        row = dict(
            name=name,
            group="primary" if i < 8 else "control",
            faces=len(mesh.faces),
            iou=score,
            interior=int(core.sum()),
            median_relative=median,
            max_relative=float(relative.max()) if relative.size else None,
            state=state,
            ms_median=float(np.median(times)),
            ms_1=times[0],
            ms_2=times[1],
            ms_3=times[2],
            **probe(mesh, rot, t, near, z, truth),
        )
        rows.append(row)
        layers[name] = (truth, z)
        err = np.zeros_like(z)
        err[common] = abs(z[common] / truth[common] - 1)
        heat = np.zeros((H, W, 3), np.uint8)
        heat[:] = [15, 26, 44]
        heat[common] = [28, 68, 88]
        heat[:, :, 0] += np.minimum(225, err * 2550).astype("uint8")
        heat[(truth > 0) & ~common] = [255, 88, 75]
        heat[(z > 0) & ~common] = [255, 213, 52]
        y = 70 + i * 188
        draw.text((24, y + 14), name.upper(), font=font, fill="white")
        draw.text(
            (24, y + 46),
            state,
            font=font,
            fill="#68daba" if state == "PASS" else "#ffaf68",
        )
        if median is not None:
            draw.text(
                (24, y + 80),
                f"IoU   {score:.6f}\nDepth   {median * 100:.5f}%\n{len(mesh.faces):,} triangles",
                font=font,
                fill="#cddbef",
                spacing=7,
            )
        for x, array in zip(
            (260, 510, 760), (palette(truth, truth), palette(z, truth), heat)
        ):
            im = Image.fromarray(array)
            board.paste(im.resize((240, 180), Image.Resampling.NEAREST), (x, y))
            if x == 510:
                im.save(out / (name.replace(" ", "_") + ".png"))
    board.save(out / "comparison.png")
    a, b = layers["front"], layers["behind"]

    def visible(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (y > 0) & ((x == 0) | (y < x))

    visible_score = iou(visible(a[0], b[0]), visible(a[1], b[1]))

    def combined(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where((x > 0) & ((y == 0) | (x <= y)), x, y)

    gt, pred = combined(a[0], b[0]), combined(a[1], b[1])
    Image.fromarray(palette(pred, gt)).save(out / "occlusion.png")
    primary = rows[:8]
    measured = [x for x in primary if x["state"] != "N/A"]
    summary = dict(
        primary_measured=len(measured),
        primary_total=len(primary),
        visibility_iou=visible_score,
        occluded_pixels=int(((b[0] > 0) & ~visible(a[0], b[0])).sum()),
        mean_iou=float(np.mean([x["iou"] for x in measured])) if measured else None,
        min_iou=min(x["iou"] for x in measured) if measured else None,
        mean_median_relative=float(np.mean([x["median_relative"] for x in measured]))
        if measured
        else None,
        worst_median_relative=max(x["median_relative"] for x in measured)
        if measured
        else None,
        all_pass=all(
            x["state"] == "PASS"
            and not x["probe_disagree"]
            and x["probe_common"] > 0
            and x["probe_max_mm"] < 1e-6
            for x in primary
        ),
    )
    with (out / "accuracy.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return rows


def fixture(root: Path, width: int = 640) -> Path:
    scene = root / "train_pbr/000000"
    generate(scene, width=width)
    models = root / "models"
    models.mkdir()
    for j, (kind, *_, r) in enumerate(OBJECTS, 1):
        p = models / f"obj_{j:06}.ply"
        save(solid(kind, r), p)
        load_ply(p)
    (models / "models_info.json").write_text(
        json.dumps({str(i): {} for i in range(1, 5)})
    )
    return scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.fixture:
        fixture(args.fixture)
    benchmark(args.out)
