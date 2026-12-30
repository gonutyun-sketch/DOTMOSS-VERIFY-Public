"""CAD against stored evidence for one object. Measures only, no limits in this file.

Coarse values answer "does it match" (overlap, contour distance, depth error).
Fine values answer "by how much is it off": one robust 6-DoF correction from depth and outline together,
what stays unexplained after that correction, and how the stored visible mask differs once pixels that
the BOP19 rule cannot decide are set aside.
"""

import numpy as np

FEW = 50  # visible pixels below which the visible mask is not compared
REACH = 6  # px searched on both sides of the outline
PAIRS = 16  # pixel pairs below which the depth noise is unknown, which is not the same as zero
WAYS = (((0, 1),), ((1, 0), (1, 1), (1, -1)))  # along the row, or for narrow objects the three other directions


def shift_or(m, n, fill=False):
    """Grow a mask by n pixels in the 8-neighbourhood."""
    h, w = m.shape
    p = np.pad(m, n, constant_values=fill)
    x = np.logical_or.reduce([p[:, i : i + w] for i in range(2 * n + 1)])
    return np.logical_or.reduce([x[j : j + h] for j in range(2 * n + 1)])


def rim(m, n=2):
    return shift_or(m, n) & shift_or(~m, n)


def outline(m):
    """Boundary pixels of m. The image border itself is not an outline."""
    p = np.pad(m, 1, mode="edge")
    return m & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def overlap(a, b):
    n = int((a | b).sum())
    return int((a & b).sum()) / n if n else None


def contour_distance(a, b):
    """Mean nearest distance between two outlines in px, both directions, capped at 64 px."""
    p, q = outline(a), outline(b)
    if not p.any() or not q.any():
        return None
    return float(np.concatenate([nearest(p, q), nearest(q, p)]).mean())


def nearest(src, dst):
    points, targets = (np.argwhere(m).astype(np.float32) for m in (src, dst))
    best = np.full(len(points), 64.0, np.float32)
    order = np.argsort(targets[:, 0], kind="stable")
    targets = targets[order]
    for i in range(0, len(points), 256):
        part = points[i : i + 256]
        for reach in (4, 64):  # most outlines are close, look there first
            lo, hi = np.searchsorted(targets[:, 0], [part[:, 0].min() - reach, part[:, 0].max() + reach + 1])
            near = targets[lo:hi]
            if len(near):
                d = np.sqrt(((part[:, None] - near[None]) ** 2).sum(-1)).min(1)
                best[i : i + 256] = np.minimum(d, 64)
                if d.max() <= reach:
                    break
    return best


def normal2d(m, y, x):
    """Outward normal of a mask from the 7x7 centre of mass."""
    r = 3
    p = np.pad(m, r, mode="edge").astype(np.float32)
    dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
    gy = sum(b * p[y + r + b, x + r + a] for b, a in zip(dy.ravel(), dx.ravel()))
    gx = sum(a * p[y + r + b, x + r + a] for b, a in zip(dy.ravel(), dx.ravel()))
    n = np.hypot(gx, gy)
    ok = n > 8
    n[~ok] = 1
    return -gx / n, -gy / n, ok


def outline_offsets(model, stored):
    """Signed outward displacement of the stored outline at model outline pixels, in px."""
    y, x = np.nonzero(outline(model))
    if not len(y):
        return None
    nx, ny, ok = normal2d(model, y, x)
    steps = np.arange(-REACH, REACH + 0.25, 0.5)
    px = np.rint(x[:, None] + nx[:, None] * steps).astype(int)
    py = np.rint(y[:, None] + ny[:, None] * steps).astype(int)
    h, w = model.shape
    ok &= (px.min(1) >= 0) & (py.min(1) >= 0) & (px.max(1) < w) & (py.max(1) < h)
    if ok.sum() < 12:
        return None
    x, y, nx, ny, px, py = x[ok], y[ok], nx[ok], ny[ok], px[ok], py[ok]
    return x, y, nx, ny, (stored[py, px].sum(1) - model[py, px].sum(1).astype(float)) * 0.5


def surface(z, k):
    """Points and normals of a rendered depth map, only where the 3x3 neighbourhood is smooth."""
    h, w = z.shape
    y, x = np.nonzero(z > 0)
    if not len(y):
        return None
    y0, y1, x0, x1 = max(y.min(), 1), min(y.max(), h - 2), max(x.min(), 1), min(x.max(), w - 2)
    if y0 > y1 or x0 > x1:
        return None
    s = np.s_[y0 - 1 : y1 + 2, x0 - 1 : x1 + 2]
    yy, xx = np.mgrid[s]
    c = z[s].astype(float)
    p = np.stack([(xx - k[0, 2]) / k[0, 0] * c, (yy - k[1, 2]) / k[1, 1] * c, c], -1)
    du, dv = p[1:-1, 2:] - p[1:-1, :-2], p[2:, 1:-1] - p[:-2, 1:-1]
    n = np.cross(du, dv)
    mid = p[1:-1, 1:-1]
    ray = mid / np.maximum(mid[..., 2:], 1e-9)
    along = (n * ray).sum(-1)
    length = np.linalg.norm(n, axis=-1) * np.linalg.norm(ray, axis=-1)
    good = np.ones(mid.shape[:2], bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            good &= c[dy : dy + good.shape[0], dx : dx + good.shape[1]] > 0
    bend = abs(c[1:-1, 2:] + c[1:-1, :-2] - 2 * c[1:-1, 1:-1]) + abs(c[2:, 1:-1] + c[:-2, 1:-1] - 2 * c[1:-1, 1:-1])
    good &= (abs(along) > 0.2 * length) & (bend < 1.0)
    row, col = np.nonzero(good)
    return row + y0, col + x0, mid[row, col], n[row, col] / along[row, col][:, None]


def mad(r):
    return 1.4826 * float(np.median(abs(r - np.median(r)))) if len(r) else 0.0


def steps_apart(e, usable, lag, way):
    """Differences of e between usable pixels lag steps apart, in the given directions."""
    out = []
    for dy, dx in way:
        a = np.s_[lag * dy :, lag * dx :] if dx >= 0 else np.s_[lag * dy :, : -lag]
        b = np.s_[: -lag * dy or None, : -lag * dx or None] if dx >= 0 else np.s_[: -lag * dy, lag:]
        both = usable[a] & usable[b]
        out.append((e[a] - e[b])[both])
    return np.concatenate(out)


def grain(e, usable, lag=4, ways=WAYS):
    """Depth noise from differences between pixels a few steps apart. A wrong pose changes the error slowly over the
    surface, so unlike the spread of the error itself this does not grow with it.

    None when no direction has enough pairs. 0.0 is a measurement: enough pairs and no difference between them."""
    for way in ways:
        d = steps_apart(e, usable, lag, way)
        if len(d) >= PAIRS:
            return mad(d) / 2**0.5
    return None


def shared_noise(e, usable):
    """Pixels per independent noise value. 1 for noise of single pixels, 9 when 3x3 neighbours share it. When that
    cannot be measured the largest value is used, so that the pose score does not look more certain than it is."""
    for way in WAYS:
        whole = grain(e, usable, 6, (way,))
        if whole is None:
            continue
        if whole < 0.3:  # rounding and CAD facets, not sensor noise
            return 1.0
        near = [grain(e, usable, k, (way,)) for k in (1, 2, 3, 4)]
        if None not in near:
            return min(25.0, (1 + 2 * sum(max(0.0, 1 - (g / whole) ** 2) for g in near)) ** 2)
    level = grain(e, usable)
    return 1.0 if level is not None and level < 0.3 else 25.0


def fit(z, k_depth, stored_z, usable, offsets, k_mask, z_mask, vertices):
    """Robust small-motion correction that would move the CAD onto the evidence.

    Returns the mean vertex displacement in mm, and the outline offset and shift left after it. Directions that the
    evidence does not constrain stay at zero and are counted, they are not proof of a correct pose.
    """
    centre = vertices.mean(0)
    radius = max(1.0, float(np.sqrt(((vertices - centre) ** 2).sum(1).mean())))
    blocks = []
    sf = surface(z, k_depth)
    if sf is not None:
        y, x, p, n = sf
        on = usable[y, x]
        y, x, p, n = y[on], x[on], p[on], n[on]
        if len(y) > 6000:
            pick = np.linspace(0, len(y) - 1, 6000).astype(int)
            y, x, p, n = y[pick], x[pick], p[pick], n[pick]
        if len(y) >= 16:
            blocks.append([np.c_[np.cross(p - centre, n) / radius, n], stored_z[y, x] - z[y, x], 0.1, 50.0, "depth"])
    if offsets is not None:
        x, y, nx, ny, s = offsets
        depth = z_mask[y, x]
        ax, ay = nx * k_mask[0, 0] / depth, ny * k_mask[1, 1] / depth
        rx, ry = (x - k_mask[0, 2]) / k_mask[0, 0], (y - k_mask[1, 2]) / k_mask[1, 1]
        p = np.c_[rx * depth, ry * depth, depth]
        n = np.c_[ax, ay, -ax * rx - ay * ry]
        blocks.append([np.c_[np.cross(p - centre, n) / radius, n], s, 0.5, REACH - 0.5, "outline"])
        flat = np.c_[nx, ny]
    if not blocks:
        return None
    move = np.zeros(6)
    prior = np.eye(6) / 10.0**2
    for turn in range(8):
        a, b = prior.copy(), np.zeros(6)
        for j, r, floor, cap, _ in blocks:
            e = r - j @ move
            scale = max(floor, mad(e))
            w = np.minimum(1, 2 * scale / np.maximum(abs(e), 1e-9)) * (abs(r) < cap) / scale**2
            w /= 4.0  # neighbouring pixels are not independent
            a += j.T @ (w[:, None] * j)
            b += j.T @ (w * r)
        step = np.linalg.solve(a, b)
        done = abs(step - move).max() < 1e-4
        move = step
        if done:
            break
    turn, slide = move[:3] / radius, move[3:]
    delta = np.cross(turn, vertices - centre) + slide
    spread = np.sqrt(np.linalg.eigvalsh(np.linalg.inv(a)))
    out = dict(
        pose_mm=float(np.sqrt((delta**2).sum(1).mean())),
        pose_along_view_mm=float(slide[2]),
        pose_sideways_mm=float(np.hypot(*slide[:2])),
        pose_turn_deg=float(np.degrees(np.linalg.norm(turn))),
        free_directions=int((spread > 1.0).sum()),
    )
    for j, r, floor, cap, name in blocks:
        e = (r - j @ move)[abs(r) < cap]
        if not len(e):
            continue
        if name == "outline":
            # A mask file moved as a whole: the outward mean cancels, the 2D shift does not.
            q = flat[abs(r) < cap]
            out["outline_shift_px"] = float(np.linalg.norm(np.linalg.solve(q.T @ q + np.eye(2) * 1e-6, q.T @ np.clip(e, -REACH, REACH))))
        out[name + "_left"] = float(np.mean(e)) if name == "outline" else float(np.median(e))
        out[name + "_left_p90"] = float(np.percentile(abs(e), 90))
    return out


def measure(model_mask_z, model_depth_z, k_mask, k_depth, mask, visible, depth_mm, saturated, delta, vertices, shared=None, slack=0.0, scale=0.1, keep=None, foreign=None):
    """All arrays share one image size. depth_mm is 0 where the scene has no depth. vertices in camera mm.

    shared marks pixels that several visible masks claim. Their depth can belong to another object, so they
    say nothing about this pose. foreign marks pixels in the visible masks of other objects.
    """
    m, reasons = {}, {}
    model = model_mask_z > 0
    if mask is None:
        reasons["outline"] = "no object mask stored"
    elif not model.any():
        reasons["outline"] = "CAD projects outside the image"
    elif not mask.any():
        reasons["outline"] = "stored object mask is empty"
        m["iou"] = 0.0
    else:
        m["iou"] = overlap(model, mask)
        m["contour_px"] = contour_distance(model, mask)
        if visible is not None:
            hidden = mask & ~visible
            hidden &= shift_or(hidden & ~shift_or(~hidden, 1), 1)  # areas, not single pixels that noise has moved over the limit
            m["mask_hidden_share"] = float(hidden.sum() / mask.sum())
    offsets = outline_offsets(model, mask) if "contour_px" in m else None
    if offsets is None and "outline" not in reasons:
        reasons["outline_fit"] = "outline mostly cut by the image border"
    solid = model_depth_z > 0
    if visible is None or depth_mm is None:
        reasons["depth"] = "no visible mask stored" if visible is None else "no usable depth image or depth scale"
        usable = np.zeros_like(model)
        stored = np.zeros_like(model_depth_z)
        around = None
    else:
        from .occlusion import noise_ceiling, noise_around

        stored = depth_mm
        around = noise_around(model_depth_z, depth_mm, saturated)
        usable = solid & visible & (depth_mm > 0) & ~saturated
        if shared is not None:
            m["shared_px"] = int((usable & shared).sum())
            usable &= ~shared
        n = int(usable.sum())
        m["depth_px"] = n
        if n < 16:
            reasons["depth"] = "fewer than 16 visible pixels with depth" + (" outside pixels shared with other objects" if m.get("shared_px") else "")
        else:
            e = depth_mm[usable] - model_depth_z[usable]
            m.update(depth_mm=float(np.median(abs(e))), depth_p90_mm=float(np.percentile(abs(e), 90)),
                     grain_mm=grain(depth_mm - model_depth_z, usable))
            if around is not None and m["grain_mm"] is not None and m["grain_mm"] > noise_ceiling(around[0]):
                # Pixels that jump by more than the picture is noisy are no noise: the label covers edges of other things.
                m.update(jumps_mm=m["grain_mm"], grain_mm=noise_ceiling(around[0]))
            if m["grain_mm"] is None:
                m["depth_spread_mm"] = mad(e)  # noise and pose error together, so the noise is not larger
    if vertices[:, 2].min() > 1 and (offsets is not None or usable.sum() >= 16):
        r = fit(model_depth_z, k_depth, stored, usable, offsets, k_mask, model_mask_z, vertices)
        if r:
            m.update(r)
        from .evidence import channels

        inner = solid & visible & ~rim(solid) if visible is not None else solid
        holes = bool((stored[inner] == 0).any())
        off = saturated if saturated is not None else np.zeros(stored.shape, bool)
        m.update(channels(model_depth_z, k_depth, stored, off, usable, holes, model_mask_z, k_mask, mask, slack, vertices, scale, keep, shared_noise(stored - model_depth_z, usable), m.get("grain_mm"), foreign))
    if visible is not None and depth_mm is not None:
        from .occlusion import look_behind

        m.update(look_behind(model_depth_z, depth_mm, saturated, usable, foreign, around, "depth_score" in m and m.get("grain_mm") is not None))
    if visible is not None and depth_mm is not None and model.any():
        m.update(visibility(model_mask_z, k_mask, visible, depth_mm, delta, m.get("depth_left_p90", 0.0), m.get("grain_mm")))
    return m, reasons


def visibility(z, k, visible, depth_mm, delta, noise, grain_mm=None):
    """Stored visible mask against the BOP19 rule. Every differing pixel gets one cause.

    grain_mm None: unknown for the stored visible pixels. It is then taken from all pixels that the rule calls visible.
    If that fails too, nothing is measured, because noise and a wrong mask cannot be told apart."""
    h, w = z.shape
    model = z > 0
    ys, xs = np.nonzero(model | visible)
    s = np.s_[max(0, ys.min() - 3) : min(h, ys.max() + 4), max(0, xs.min() - 3) : min(w, xs.max() + 4)]
    yy, xx = np.mgrid[s]
    ray = np.sqrt(1 + ((xx - k[0, 2]) / k[0, 0]) ** 2 + ((yy - k[1, 2]) / k[1, 1]) ** 2)
    z, model, visible, scene = z[s], model[s], visible[s], depth_mm[s]
    behind = (z - scene) * ray
    rule = model & ((scene == 0) | (behind.astype(np.float32) <= delta))
    left = rule ^ visible
    if int((rule | visible).sum()) < FEW:
        return {}
    if grain_mm is None:
        grain_mm = grain(scene - z, rule & (scene > 0))
        if grain_mm is None:
            return {}
    decided = left & (scene > 0) & (abs(behind - delta) >= 4 * grain_mm)  # holes and noise prove nothing
    n = max(1, int((rule | visible).sum()))
    out = dict(visible_iou=1 - int(decided.sum()) / n, visible_diff_px=int(left.sum()))
    cause = {}
    for name, area in (
        ("no_depth", scene == 0),
        ("outline", rim(model)),
        ("occlusion_edge", rim(visible)),
        ("near_limit", abs(behind - delta) < max(min(10.0, max(1.0, 3 * noise)), 4 * grain_mm)),
    ):
        cause[name] = int((left & area).sum())
        left = left & ~area
    cause["unexplained"] = int(left.sum())
    out["visible_causes"] = cause
    out["visible_unexplained"] = cause["unexplained"] / n
    # Mean outward shift of the visible edge where depth exists. Random sampling cancels, eroded masks do not.
    band = rim(rule) & (scene > 0) & (abs(behind - delta) >= 4 * grain_mm)  # noise decides the others
    length = int(outline(rule).sum())
    if length >= 24:
        out["visible_edge_px"] = float((int((visible & ~rule & band).sum()) - int((rule & ~visible & band).sum())) / length)
    return out
