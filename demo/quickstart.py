"""Five label errors before and after the repair, checked with `dotmoss-verify inspect`.

  python demo/quickstart.py <new output folder> [--backend auto|cpu|embree]

The scenes are made on the spot from an own test shape. No download, no GPU.

1 pose 2 mm off             FAIL, one incident with the size of the error
2 visible mask copied       FAIL, the visible mask ignores the object in front
  from the full mask
3 gt_info left over from    FAIL, labels contradict each other
  an older export
4 one of two objects moved  FAIL. For this object alone another pixel rule would explain the
  by half a pixel           difference, but the second object contradicts that rule
5 correct labels, declared  REVIEW, the data is fine but its boxes follow another rule
  with the wrong convention

After the repair every scene passes. In case 5 the repair is the declared convention, not the data.
"""
import argparse
import html
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src").is_dir():
    sys.path.insert(0, str(ROOT / "src"))
from dotmoss_verify.mesh import load_ply
from dotmoss_verify.raster import render

W, H = 640, 480
K = np.array([[700.0, 0, 322.4], [0, 700, 236.1], [0, 0, 1]])
R = np.array([[0.8, -0.36, 0.48], [0.6, 0.48, -0.64], [0, 0.8, 0.6]])
BACK, FRONT = np.array([-14.0, 6, 430]), np.array([34.0, -4, 370])
FAR = np.array([-90.0, 30, 1150]), np.array([80.0, -40, 1150])  # half a pixel is 0.8 mm at this distance
WHAT = (
    ("Pose label 2 mm sideways", "자세 라벨이 옆으로 2 mm 틀림"),
    ("Visible mask ignores the object in front", "앞을 가린 물체를 빼지 않은 가시 마스크"),
    ("gt_info left over from an older export", "이전 출력에서 남은 gt_info"),
    ("One of two objects moved by half a pixel", "두 물체 중 하나만 반 픽셀 이동"),
    ("Correct data, wrong convention declared", "데이터는 맞고 규약 선언이 틀림"),
)
OPTIONS = ("pose_2mm_off", "visible_mask_ignores_occluder", "stale_gt_info", "one_object_half_pixel_off", "wrong_convention")
WANTED = (1, 1, 1, 1, 5)
PLAIN, COUNTS = "minus-half-5mm", "minus-half-5mm-pixel-count"


def bracket():
    """Own test shape: an L-shaped block, mm. No symmetry, so every pose error is visible."""
    p = [(-40, -25), (45, -25), (45, 0), (5, 0), (5, 30), (-40, 30)]
    v = [(x, y, z) for z in (-12, 14) for x, y in p]
    f = [(0, 2, 1), (0, 3, 2), (0, 4, 3), (0, 5, 4), (6, 7, 8), (6, 8, 9), (6, 9, 10), (6, 10, 11)]
    for i in range(6):
        j = (i + 1) % 6
        f += [(i, j, 6 + j), (i, 6 + j, 6 + i)]
    return v, f


def box(m):
    y, x = np.nonzero(m)
    return [int(x.min()), int(y.min()), int(np.ptp(x)), int(np.ptp(y))]


def info(m, v):
    a, n = int(m.sum()), int(v.sum())
    return dict(bbox_obj=box(m), bbox_visib=box(v), px_count_all=a, px_count_valid=a, px_count_visib=n, visib_fract=n / a)


def write(scene, mesh, places, option=None):
    for d in ("rgb", "depth", "mask", "mask_visib"):
        (scene / d).mkdir(parents=True)
    corner = K - [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]]
    z = [render(mesh, corner, R, t, (W, H)) for t in places]
    near = np.min([np.where(q > 0, q, np.inf) for q in z], 0)
    masks = [q > 0 for q in z]
    seen = [m & (q <= near) for m, q in zip(masks, z)]
    labels = [info(m, v) for m, v in zip(masks, seen)]
    poses = [p.copy() for p in places]
    if option == "pose_2mm_off":
        poses[1][0] += 2
    if option == "visible_mask_ignores_occluder":
        seen[0] = masks[0].copy()
        labels[0] = info(masks[0], seen[0])
    if option == "stale_gt_info":
        labels[1]["bbox_visib"][0] += 7
        labels[1]["px_count_visib"] -= 900
    if option == "one_object_half_pixel_off":
        poses[0][:2] -= 0.5 * poses[0][2] / K[0, 0]
    ground = 800 if places[0][2] < 700 else 1400
    depth = np.where(np.isfinite(near), near, ground)
    shade = np.clip(230 - (depth - places[1][2] + 20) * 0.45, 40, 230).astype(np.uint8)
    Image.fromarray(np.stack([shade, shade, (shade * 0.9).astype(np.uint8)], -1)).save(scene / "rgb/000000.png")
    Image.fromarray(np.rint(depth * 10).astype(np.uint16)).save(scene / "depth/000000.png")
    for i in range(2):
        for d, m in (("mask", masks[i]), ("mask_visib", seen[i])):
            Image.fromarray(m.astype(np.uint8) * 255).save(scene / d / f"000000_{i:06d}.png")
    gt = [dict(cam_R_m2c=R.ravel().tolist(), cam_t_m2c=p.tolist(), obj_id=1) for p in poses]
    for name, value in (("camera", dict(cam_K=K.ravel().tolist(), depth_scale=0.1)), ("gt", gt), ("gt_info", labels)):
        (scene / f"scene_{name}.json").write_text(json.dumps({"0": value}, indent=1), encoding="utf8")
    return poses, seen


def rim(m):
    p = np.pad(m, 1)
    return m & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def draw(scene, mesh, poses, seen, title):
    """Stored visible masks tinted, CAD outline at the stored pose in magenta."""
    im = np.array(Image.open(scene / "rgb/000000.png"))
    for m, c in zip(seen, ((60, 140, 255), (255, 170, 40))):
        im[m] = im[m] * 0.6 + np.array(c) * 0.4
    for t in poses:
        im[rim(render(mesh, K - [[0, 0, 0.5], [0, 0, 0.5], [0, 0, 0]], R, t, (W, H)) > 0)] = (230, 0, 170)
    im = Image.fromarray(im).crop((160, 90, 520, 390))
    ImageDraw.Draw(im).text((8, 6), title, "white")
    return im



def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--backend", default="auto", choices=("auto", "cpu", "embree"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    models = a.out / "models"
    models.mkdir()
    v, f = bracket()
    head = f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"
    (models / "obj_000001.ply").write_text(head + "".join("%g %g %g\n" % q for q in v) + "".join("3 %d %d %d\n" % q for q in f), encoding="ascii")
    paths = ([str(ROOT / "src")] if (ROOT / "src").is_dir() else []) + [os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in paths if p), "PYTHONUTF8": "1"}
    mesh, text, table, page, bad = load_ply(models / "obj_000001.ply"), [], [], [], 0
    for n, (option, code) in enumerate(zip(OPTIONS, WANTED), 1):
        name, pictures, states = f"{n}_{option}", [], []
        places = FAR if option == "one_object_half_pixel_off" else (BACK, FRONT)
        for side, wanted in (("before", code), ("after", 0)):
            scene, out = a.out / "scenes" / name / side, a.out / name / side
            poses, seen = write(scene, mesh, places, option if side == "before" else None)
            out.parent.mkdir(exist_ok=True)
            convention = COUNTS if option == "wrong_convention" and side == "before" else PLAIN
            run = [sys.executable, "-m", "dotmoss_verify.cli", "inspect", str(scene), "--models", str(models), "--convention", convention, "--backend", a.backend, "--out", str(out)]
            r = subprocess.run(run, capture_output=True, text=True, encoding="utf8", env=env)
            if r.returncode not in (0, 1, 3, 5):
                sys.exit(r.stderr)
            bad += r.returncode != wanted
            states.append(r.stdout.split()[0])
            pictures.append(draw(scene, mesh, poses, seen, f"{name} {side}: {states[-1]}"))
            text += [f"== {name} {side} (exit {r.returncode}, expected {wanted})", r.stdout]
        both = Image.new("RGB", (pictures[0].width * 2 + 6, pictures[0].height), "white")
        both.paste(pictures[0], (0, 0))
        both.paste(pictures[1], (pictures[0].width + 6, 0))
        both.save(a.out / f"{name}.png")
        found = next((line[2:] for line in text[-3].splitlines() if line.startswith("- [")), "")
        page.append(f"<h2>{n}. {WHAT[n - 1][0]}<br><small>{WHAT[n - 1][1]}</small></h2><p>{states[0]} &rarr; {states[1]}. {html.escape(found)}</p><img src='{name}.png' alt='before and after'><p><a href='{name}/before/report.html'>report before</a> &middot; <a href='{name}/after/report.html'>report after</a></p>")
        table.append(f"{name:34}{states[0]:8}{states[1]}")
    text += [f"{'case':34}{'before':8}after", *table, "", "all as expected" if not bad else f"{bad} results differ from the expected ones"]
    (a.out / "summary.txt").write_text("\n".join(text) + "\n", encoding="utf8")
    head = "<!doctype html><meta charset='utf-8'><title>DOTMOSS VERIFY demo</title><style>body{font:16px sans-serif;max-width:760px;margin:24px auto;padding:0 12px}img{max-width:100%}small{color:#555}</style>"
    (a.out / "index.html").write_text(head + "<h1>Five label errors</h1><p>Colour: stored visible mask. Magenta: CAD at the stored pose. Left before, right after the repair.<br>색: 저장된 가시 마스크. 자홍색: 저장된 자세로 그린 CAD. 왼쪽은 고치기 전, 오른쪽은 고친 뒤.</p>" + "".join(page), encoding="utf8")
    print("\n".join(text))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
