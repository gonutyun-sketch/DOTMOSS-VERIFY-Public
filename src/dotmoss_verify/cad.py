"""CAD checks use the object-alone projection, plus stored visible support for C6."""

import numpy as np
from .quality import peak
from .robust import mask_stats, classify, model_class, C5_RULE, c7_detail
from .mesh import Mesh
from .reference import estimate_visib_mask_gt
from .model import Audit, FrameRecord
from .raster import render


def erode(mask: np.ndarray, border: bool = False) -> np.ndarray:
    h, w = mask.shape
    a = np.pad(mask, 2, constant_values=border)
    x = np.logical_and.reduce([a[:, i : i + w] for i in range(5)])
    return np.logical_and.reduce([x[j : j + h] for j in range(5)])


def iou(x: np.ndarray, y: np.ndarray) -> float | None:
    n = int((x | y).sum())
    return int((x & y).sum()) / n if n else None


def silhouette(x: np.ndarray, y: np.ndarray) -> dict:
    core = (erode(x, True) | erode(~x, True)) & (erode(y, True) | erode(~y, True))
    return mask_stats(x, y, core)


def gap(a: Audit, key: str, reason: str) -> None:
    a.skip(key, reason)
    a.incomplete = True


def check_cad(
    a: Audit,
    f: FrameRecord,
    m: np.ndarray | None,
    v: np.ndarray | None,
    depth: np.ndarray | None,
) -> None:
    inst = a.inst
    path = a.cad / f"obj_{inst.obj_id:06}.ply"
    cam = f.camera
    k = a.profile.projection(cam.K)
    try:
        if not a.size or inst.t_m2c[2] <= 0:
            raise ValueError("missing resolution or invalid object z")
        mesh = a.mesh(path)
        z = render(mesh, k, inst.R_m2c, inst.t_m2c, a.size, a.near)
        if not z.any() and (m is None or not m.any()):
            raise ValueError("no projected surface in frame")
    except (OSError, ValueError, OverflowError) as exc:
        for key in ["C5", "C6", "C7"] if a.visibility else ["C5", "C6"]:
            gap(a, key, f"{path.name}: {exc}")
        a.emit(
            "C6",
            "coverage",
            dict(
                state="projection_unavailable",
                reason=str(exc),
                samples=0,
                valid_ratio=None,
            ),
            "usable CAD",
            "info",
        )
        return
    evaluate(a, f, mesh, z, m, v, depth, model_class(a, inst.obj_id))


def evaluate(a, f, mesh, z, m, v, depth, symmetry, canvas=None):
    """Same decision path for CLI and cached dev projections."""
    k = a.profile.projection(f.camera.K)
    if a.visibility:
        reproduce(a, f, mesh, z, v, depth, canvas)
    support = check_depth(a, z, v, depth, f.camera.depth_scale, k, m)
    if m is None:
        gap(a, "C5", "missing object mask")
        return
    stats = silhouette(z > 0, m)
    level = classify(stats, symmetry, support)
    if stats["core_iou"] is None and not stats["full_trigger"]:
        gap(a, "C5", "insufficient core and no supported full-shape residual")
    else:
        a.mark("C5")
        if level != "info" and (iou(z > 0, ~m) or 0) >= 0.9:
            stats["hypothesis"] = "inverted mask"
    a.emit("C5", "amodal silhouette", stats, C5_RULE, level)


def check_depth(
    a: Audit,
    z: np.ndarray,
    v: np.ndarray | None,
    depth: np.ndarray | None,
    scale: float | None,
    k: np.ndarray,
    m: np.ndarray | None,
) -> dict | None:
    minimum = dict(
        min_samples=32,
        min_valid_ratio=0.5,
        median_relative_max=0.02,
        local_relative=0.05,
        local_count_min=16,
        window=5,
    )
    result = dict(samples=0, valid_ratio=None, interior=None)

    def unavailable(state: str, reason: str) -> None:
        gap(a, "C6", state + ": " + reason)
        a.emit(
            "C6",
            "coverage",
            dict(**result, state=state, reason=reason),
            minimum,
            "info",
        )

    if v is None:
        unavailable("missing_mask", "visible mask unavailable")
        return
    interior = erode(v)
    n = int(interior.sum())
    result.update(interior=n, visible_px=int(v.sum()))
    if not v.any():
        info = a.inst.info if a.inst else None
        if (
            info
            and info["px_count_visib"] == 0
            and m is not None
            and m.any()
            and (z > 0).any()
        ):
            unavailable(
                "expected_occlusion", "empty visibility consistent with BOP labels"
            )
        else:
            unavailable(
                "unconfirmed_empty", "no independent label support for occlusion"
            )
        return
    if not n:
        unavailable("small_object", "no interior after 2px erosion")
        return
    if depth is None or not scale or not 0 < scale <= 1e9:
        unavailable("invalid_input", "require depth and positive mm scale")
        return
    good = interior & (depth > 0) & (depth < 65535)
    valid = good & (z > 0)
    count = int(valid.sum())
    result.update(
        samples=count,
        valid_ratio=count / n,
        stored_valid_px=int(good.sum()),
        stored_valid_ratio=int(good.sum()) / n,
        missing_px=int((interior & (depth == 0)).sum()),
        saturated_px=int((interior & (depth == 65535)).sum()),
        no_projection_px=int((good & (z <= 0)).sum()),
    )
    if not count:
        unavailable(
            "no_overlap" if good.any() else "invalid_depth",
            "no usable depth correspondence",
        )
        return
    stored = depth[valid] * float(scale)
    target = z[valid]
    ratio = stored / target
    errors = abs(stored - target) / target
    err, p90, p95, p99 = map(float, np.percentile(errors, [50, 90, 95, 99]))
    med = float(np.median(ratio))
    hot = np.zeros_like(valid)
    hot[valid] = errors > 0.05
    local = peak(hot)
    result.update(
        median_ratio=med,
        median_abs_mm=float(np.median(abs(stored - target))),
        median_abs_relative=err,
        p90=p90,
        p95=p95,
        p99=p99,
        max_relative=float(errors.max()),
        over_2pct_px=int((errors > 0.02).sum()),
        over_5pct_px=int((errors > 0.05).sum()),
        over_2pct=float(np.mean(errors > 0.02)),
        over_5pct=float(np.mean(errors > 0.05)),
        peak5=local,
    )
    if count < 32 or count / n < 0.5:
        state = (
            "insufficient_area"
            if n < 32
            else "invalid_depth"
            if good.sum() < 32 or good.sum() / n < 0.5
            else "low_overlap"
        )
        unavailable(state, "need at least 32 correspondences and 50% interior coverage")
        return
    a.mark("C6")
    result.update(state="measured", local_alert=local["count"] >= 16)
    if err > 0.02:
        for factor in (0.001, 0.1, 10, 1000):
            if abs(med / factor - 1) < 0.02:
                result["hypothesis"] = f"depth_scale_or_unit_x{factor}"
        y, x = np.nonzero(valid)
        ray = np.sqrt(
            1 + ((x - k[0, 2]) / k[0, 0]) ** 2 + ((y - k[1, 2]) / k[1, 1]) ** 2
        )
        if np.median(abs(ratio / ray - 1)) < 0.02:
            result["hypothesis"] = "ray_distance_not_z"
    a.emit(
        "C6",
        "visible interior z (mm)",
        result,
        minimum,
        "error" if err > 0.02 or result["local_alert"] else "info",
    )
    return result


def bounds(mask: np.ndarray, dx: int = 0, dy: int = 0) -> list[int]:
    x = np.flatnonzero(mask.any(0))
    y = np.flatnonzero(mask.any(1))
    return (
        [int(x[0]) - dx, int(y[0]) - dy, int(x[-1] - x[0]), int(y[-1] - y[0])]
        if len(x)
        else [-1] * 4
    )


def count_box(box,add):
    if add and box!=[-1]*4:
        return [*box[:2],box[2]+add,box[3]+add]
    return box


def tiled_extent(mesh,k,r,t,w,h,near,tile=512):
    """Accumulate disjoint pixel tiles of the original 3w x 3h plane."""
    left,top,right,bottom=0,0,w*3,h*3
    xyz=mesh.vertices.astype(float)@r.T+t
    if np.all(xyz[:,2]>=near):
        uv=xyz@k.T
        uv=uv[:,:2]/uv[:,2:]
        left,top=np.maximum(np.floor(uv.min(0))-2,0).astype(int)
        right,bottom=np.minimum(np.ceil(uv.max(0))+3,[3*w,3*h]).astype(int)
    total=0
    x0,y0,x1,y1=3*w,3*h,-1,-1
    for y in range(int(top),int(bottom),tile):
        for x in range(int(left),int(right),tile):
            local=k.copy()
            local[:2,2]-=[x,y]
            mask=render(mesh,local,r,t,(min(tile,int(right)-x),min(tile,int(bottom)-y)),near)>0
            if not mask.any():continue
            total+=int(mask.sum())
            a,b,c,d=bounds(mask)
            x0,y0=min(x0,x+a),min(y0,y+b)
            x1,y1=max(x1,x+a+c),max(y1,y+b+d)
    return total,([x0-w,y0-h,x1-x0,y1-y0] if total else [-1]*4)


def strip_visibility(depth,scale,z,k,rows=128):
    # Same pinhole distance and float32 BOP19 comparison, bounded scratch space.
    h,w=z.shape
    xx=(np.arange(w)-k[0,2])/np.float64(k[0,0])
    out={d:np.empty((h,w),bool) for d in (5,15)}
    for y in range(0,h,rows):
        sl=slice(y,min(h,y+rows))
        yy=(np.arange(sl.start,sl.stop)[:,None]-k[1,2])/np.float64(k[1,1])
        def dist(a):
            return np.sqrt((xx*a)**2+(yy*a)**2+a.astype(np.float64)**2)
        scene=dist(depth[sl].astype(float)*scale)
        model=dist(z[sl])
        for d,buf in out.items():
            buf[sl]=estimate_visib_mask_gt(scene,model,d)
    return out


def reproduce(
    a: Audit,
    f: FrameRecord,
    mesh: Mesh,
    z: np.ndarray,
    v: np.ndarray | None,
    depth: np.ndarray | None,
    canvas=None,
) -> None:
    cam = f.camera
    k = a.profile.projection(cam.K)
    if (
        v is None
        or depth is None
        or not cam.depth_scale
        or not 0 < cam.depth_scale <= 1e9
    ):
        gap(a, "C7", "need measured scene depth, scale and visibility mask")
        return
    if k[0, 1] != 0 or k[1, 0] != 0 or min(k[0, 0], k[1, 1]) < 1e-6:
        gap(a, "C7", "reference expects zero skew and standard focal lengths")
        return
    h, w = z.shape
    inst = a.inst
    if w * h > 16_777_216:
        gap(a, "C7", "native image exceeds 16 MP")
        return
    if not (z > 0).any():
        gap(a, "C7", "object outside image or degenerate")
        return
    big = k.copy()
    big[:2, 2] += [w, h]
    if canvas is None and 9*w*h > 16_777_216:
        total,full_box=tiled_extent(mesh,big,inst.R_m2c,inst.t_m2c,w,h,a.near)
    else:
        if canvas is None:
            canvas=render(mesh,big,inst.R_m2c,inst.t_m2c,(3*w,3*h),a.near)>0
        total=int(canvas.sum())
        full_box=bounds(canvas,w,h)
    full_box=count_box(full_box,a.profile.bbox_add)
    report={}
    for delta,vis in strip_visibility(depth,cam.depth_scale,z,k).items():
        count = int(vis.sum())
        info = dict(
            px_count_all=total,
            px_count_valid=int(((z > 0) & (depth > 0)).sum()),
            px_count_visib=count,
            visib_fract=count / total if total else 0.0,
            bbox_visib=count_box(bounds(vis),a.profile.bbox_add),
            bbox_obj=full_box if count else [-1] * 4,
        )
        diff = (
            None
            if inst.info is None
            else [
                key
                for key, val in info.items()
                if (
                    abs(inst.info[key] - val) >= 1e-6
                    if key == "visib_fract"
                    else inst.info[key] != val
                )
            ]
        )
        stats = silhouette(vis, v)
        report[str(delta)] = dict(
            **stats,
            **c7_detail(stats, info, inst.info, diff),
            matching_empty=not count and not v.any(),
            info=info,
            differing_fields=diff,
        )
    selected = report[str(a.profile.delta_mm)]
    if inst.info is None:
        a.skip("C7", "no gt_info for metadata comparison")
    a.mark("C7")
    mismatch = selected["mask"]["warning"]
    report["selected_mm"] = a.profile.delta_mm
    report["pixel_offset"] = a.profile.pixel_offset
    report["raw_K"] = cam.K.tolist()
    report["projection_K"] = k.tolist()
    a.emit(
        "C7",
        "BOP19 ray distance by delta (mm)",
        report,
        dict(profile_mm=a.profile.delta_mm),
        "warning" if mismatch or selected["differing_fields"] else "info",
    )
