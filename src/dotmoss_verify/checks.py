"""One frame at a time. COCO matching is order independent."""

from collections import Counter
import numpy as np
from PIL import Image
from .model import Audit, FrameRecord
from .reader import frames
from .cad import check_cad, erode
from .quality import frame_quality


def rotation(a: Audit, key: str, r: np.ndarray) -> None:
    with np.errstate(all="ignore"):
        err = float(np.linalg.norm(r.T @ r - np.eye(3)))
        det = float(np.linalg.det(r))
    if not (err < 1e-4 and 0.999 <= det <= 1.001):
        a.emit(
            "S2",
            key,
            dict(det=f"{det:.9g}", orthogonal_error=f"{err:.9g}"),
            "proper rotation, Frobenius <1e-4, det 0.999..1.001",
        )


def camera(a: Audit, frame: FrameRecord) -> None:
    a.mark("S2")
    cam = frame.camera
    k = cam.K
    a.cameras[str(frame.im_id)] = dict(
        raw_K=k.tolist(),
        projection_K=a.profile.projection(k).tolist(),
        pixel_offset=a.profile.pixel_offset,
        delta_mm=a.profile.delta_mm,
    )
    if k[0, 0] <= 0 or k[1, 1] <= 0 or not np.array_equal(k[2], [0, 0, 1]):
        a.emit("S2", "cam_K", k.tolist(), "positive fx,fy and last row [0,0,1]")
    if k[0, 0] != k[1, 1]:
        a.emit(
            "S2",
            "fx,fy",
            [float(k[0, 0]), float(k[1, 1])],
            "non-square pixels allowed",
            "info",
        )
    if a.size and not (0 <= k[0, 2] < a.size[0] and 0 <= k[1, 2] < a.size[1]):
        a.emit("S2", "principal point", k[:2, 2].tolist(), a.size, "warning")
    if cam.depth_scale is None or cam.depth_scale <= 0:
        a.emit("S2", "depth_scale", cam.depth_scale, "positive mm/unit")
    if cam.R_w2c is not None:
        rotation(a, "cam_R_w2c", cam.R_w2c)


def buffer(
    a: Audit, frame: FrameRecord, kind: str, i: int | None = None
) -> np.ndarray | None:
    path = frame.image_path(kind, i)
    if i is not None and not path.exists():
        a.unavailable(kind, f"{kind}/{path.name}")
        a.skip("S1", f"{kind}/{path.name} missing")
        return None
    try:
        data = frame.load(kind, i, a.fetch(path))
        size = data.shape[1], data.shape[0]
        if a.size is None:
            a.size = size
        if a.size != size:
            a.emit("S1", f"{kind}/{path.name}", size, a.size)
            return None
        return data
    except (
        ValueError,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
        OverflowError,
    ) as exc:
        a.emit("S1", f"{kind}/{path.name}", str(exc), "valid image")
        return None


def bbox(mask: np.ndarray, add: int = 0) -> list[int]:
    xs = np.flatnonzero(mask.any(axis=0))
    ys = np.flatnonzero(mask.any(axis=1))
    if not len(xs):
        return [-1] * 4
    return [
        int(xs[0]),
        int(ys[0]),
        int(xs[-1] - xs[0]) + add,
        int(ys[-1] - ys[0]) + add,
    ]


def annotation(
    a: Audit, m: np.ndarray | None, v: np.ndarray | None, depth: np.ndarray | None
) -> None:
    d = a.inst.info
    if d is None:
        for check in ("C3", "C4", "R2"):
            a.skip(check, "no aligned gt_info")
        return

    def compare(field: str, expected: object) -> None:
        if d[field] != expected:
            a.emit(
                "C3" if field.startswith("bbox") else "C4", field, d[field], expected
            )

    a.mark("C4")
    total, n, valid = (d["px_count_" + k] for k in ("all", "visib", "valid"))
    if max(n, valid) > total:
        a.emit("C4", "visible,valid", [n, valid], f"each <= {total}")
    frac = n / total if total else 0
    if not 0 <= d["visib_fract"] <= 1 or abs(d["visib_fract"] - frac) >= 1e-6:
        a.emit("C4", "visib_fract", d["visib_fract"], frac)
    if v is not None:
        a.mark("R2")
        compare("px_count_visib", int(v.sum()))
        if bool(n) != bool(v.any()):
            a.emit("R2", "visible mask nonempty", bool(v.any()), bool(n))
        a.mark("C3")
        compare("bbox_visib", bbox(v,a.profile.bbox_add))
    else:
        for check in ("R2", "C3", "C4"):
            a.skip(check, "no visible mask")
    if v is None and (n == 0 or m is not None):
        a.mark("C3")
    if n == 0:
        compare("bbox_obj", [-1] * 4)
    if m is None:
        a.skip("C3", "no object mask")
        a.skip("C4", "no object mask")
        return
    area = int(m.sum())
    edge = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
    if edge or not area:
        a.skip("C3", "offscreen extent unknown")
        a.skip("C4", "only lower bound for total")
        if total < area:
            a.emit("C4", "px_count_all", total, f">= {area}")
    else:
        if n:
            compare("bbox_obj", bbox(m,a.profile.bbox_add))
        compare("px_count_all", area)
    if depth is not None:
        compare("px_count_valid", int(np.count_nonzero(m & (depth > 0))))
    else:
        a.skip("C4", "valid count requires depth")


def geometry(
    a: Audit, frame: FrameRecord, depth: np.ndarray | None, rgb: np.ndarray | None
) -> None:
    inside = None
    foreground = any(i.info and i.info["px_count_visib"] > 0 for i in frame.instances)
    if not frame.instances and a.cad:
        a.incomplete = True
    owners = None
    complete = True
    pairs = []
    expected = Counter()
    for inst in frame.instances:
        a.inst = inst
        a.mark("S1")
        a.mark("S2")
        rotation(a, "cam_R_m2c", inst.R_m2c)
        if inst.t_m2c[2] <= 0:
            a.emit("S2", "cam_t_m2c.z", float(inst.t_m2c[2]), ">0 mm")
        m = buffer(a, frame, "mask", inst.gt_index)
        v = buffer(a, frame, "mask_visib", inst.gt_index)
        if v is not None:
            if owners is None:
                owners = np.zeros(v.shape, dtype=np.uint32)
            owners += v
            foreground = foreground or bool(v.any())
            if inside is None:
                inside = erode(v)
            else:
                inside |= erode(v)
            pairs.append((inst.gt_index, np.packbits(v), int(v.sum())))
        if m is None or v is None:
            complete = False
            a.skip("C1", "need both masks")
        else:
            a.mark("C1")
            outside = v & ~m
            if outside.any():
                y, x = np.unravel_index(outside.argmax(), v.shape)
                a.emit(
                    "C1",
                    "mask_visib outside mask",
                    dict(pixels=int(outside.sum()), first_xy=[int(x), int(y)]),
                    "0 pixels, verify mask pair",
                )
            if v.any():
                expected[(inst.obj_id, *bbox(m, 1), int(v.sum()))] += 1
        annotation(a, m, v, depth)
        if a.cad:
            check_cad(a, frame, m, v, depth)
    a.inst = None
    frame_quality(a, rgb, depth, foreground, inside)
    if frame.coco is not None:
        if complete:
            a.mark("C3")
            actual = Counter(
                (d["category_id"], *d["bbox"], d["area"]) for d in frame.coco
            )
            if actual != expected:
                a.emit(
                    "C3",
                    "COCO [category,x,y,w,h,visible_area]",
                    sorted((actual - expected).elements()),
                    sorted((expected - actual).elements()),
                )
        else:
            a.skip("C3", "COCO requires complete mask pairs")
    if owners is None or len(pairs) != len(frame.instances):
        a.skip("C2", "incomplete or absent visible masks")
        return
    a.mark("C2")
    multi = owners >= 2
    count, union = int(multi.sum()), int(np.count_nonzero(owners))
    packed = np.packbits(multi)
    ratios = {
        str(i): int(np.bitwise_count(bits & packed).sum()) / n if n else None
        for i, bits, n in pairs
    }
    missing = int(np.count_nonzero(multi & (depth == 0))) if depth is not None else None
    a.emit(
        "C2",
        "visible overlap",
        dict(
            multi=count,
            union=union,
            ratio=count / union if union else None,
            per_instance=ratios,
            missing_share=missing / count if count and missing is not None else None,
        ),
        "exclusive" if a.profile.exclusive else "BOP permits overlap",
        "error" if count and a.profile.exclusive else "info",
    )


def run(a: Audit) -> Audit:
    for frame in frames(a):
        rgb = buffer(a, frame, "rgb")
        depth = buffer(a, frame, "depth")
        camera(a, frame)
        if a.cad and depth is not None and (depth == 65535).any():
            scale = frame.camera.depth_scale
            a.emit(
                "C6",
                "saturation",
                dict(
                    share=float((depth == 65535).mean()),
                    limit_mm=65535 * scale if scale and 0 < scale <= 1e9 else None,
                ),
                "unsaturated samples",
                "warning",
            )
        geometry(a, frame, depth, rgb)
    return a
