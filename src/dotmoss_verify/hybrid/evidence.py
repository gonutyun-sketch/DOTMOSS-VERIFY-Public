"""Pose evidence from two separate channels, each with its own uncertainty.

depth  surface depth and the outline seen in the depth image. Uses the pixel rule of the depth renderer only,
       so an uncertain mask renderer cannot blur it.
mask   outline of the stored object mask. Its sample position inside the pixel is an unknown shift
       (two extra parameters with a prior), not a wider limit.

Both are linearised around the stored pose. The unknown is the motion that would align the CAD: three rotations
scaled by the object radius and three translations, all in mm. The score is the length of that motion measured in
its own standard deviations, where SYSTEMATIC mm is added to every direction for errors no covariance knows about.
A direction the picture does not fix has a large deviation and therefore cannot raise the score.
"""

import numpy as np
from .geometry import REACH, mad, normal2d, outline, outline_offsets, surface

SYSTEMATIC = 0.12  # mm, CAD rounding, file quantisation, linearisation
VIEW = 0.25  # mm along the view: half-float depth is rounded down by that much, and noise added later hides the steps
WIDE = 10.0  # mm, prior on every motion
SHARE = 2.0  # neighbouring pixels are not independent. Noise that is seen to be shared is counted before, see shared_noise
SILHOUETTE_PX, MASK_PX = 0.5, 0.5
TAIL = 3.0
PATCHES = 4
CONTRAST = 20.0  # mm the background must lie behind the edge


def lever(x, y, nx, ny, depth, k, centre, radius):
    """Derivative of the outline position, px along its normal, for the six motions."""
    ax, ay = nx * k[0, 0] / depth, ny * k[1, 1] / depth
    rx, ry = (x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1]
    p = np.c_[rx * depth, ry * depth, depth]
    n = np.c_[ax, ay, -ax * rx - ay * ry]
    return np.c_[np.cross(p - centre, n) / radius, n]


def depth_outline(z, stored, saturated, hidden, noise, foreign=None):
    """Offset of the edge between object and background in the depth image, at the CAD outline.

    Only rays whose inner end lies on the CAD surface and whose outer end lies clearly behind it are used. An object
    in front, a touching object or missing depth removes the ray. foreign: pixels in the visible masks of other objects.
    """
    y, x = np.nonzero(outline(z > 0))
    if len(y) < 12:
        return None
    nx, ny, ok = normal2d(z > 0, y, x)
    steps = np.arange(-REACH, REACH + 0.25, 0.5)
    px = np.rint(x[:, None] + nx[:, None] * steps).astype(int)
    py = np.rint(y[:, None] + ny[:, None] * steps).astype(int)
    h, w = z.shape
    ok &= (px.min(1) >= 0) & (py.min(1) >= 0) & (px.max(1) < w) & (py.max(1) < h)
    x, y, nx, ny, px, py = x[ok], y[ok], nx[ok], ny[ok], px[ok], py[ok]
    if len(x) < 12:
        return None
    seen = np.where(saturated[py, px], np.inf, stored[py, px])
    empty = seen == 0
    if not hidden:  # no hole on the object itself, so zero depth outside it means "nothing there"
        seen = np.where(empty, np.inf, seen)
        empty[:] = False
    edge, cad = z[y, x][:, None], z[py, px]
    contrast = max(CONTRAST, 8 * noise)
    band = max(12.0, 6 * noise)  # an object in front must not pass for the surface, however noisy the picture
    inner, outer = steps <= -REACH + 1.5, steps >= REACH - 1.5
    ok = (cad[:, inner] > 0).all(1) & (abs(seen - np.where(cad > 0, cad, edge))[:, inner] < band).all(1)
    ok &= (cad[:, outer] == 0).all(1) & (seen[:, outer] > edge + contrast).all(1)
    ok &= ~empty.any(1) & (seen > np.where(cad > 0, cad, edge) - band).all(1)
    if foreign is not None:
        ok &= ~(foreign[py, px] & (seen < edge + contrast / 2)).any(1)
    if ok.sum() < 12:
        return None
    limit = edge + contrast / 2 + np.maximum(0, cad - edge)
    s = ((seen < limit).sum(1) - (cad > 0).sum(1)) * 0.5
    return x[ok], y[ok], nx[ok], ny[ok], s[ok].astype(float)


def spread(e, floor):
    """Deviation of the residuals. The 90 % point counts too: a wrong CAD or sampling jitter gives few but large
    residuals that the median alone would hide, and the pose is then less certain than it looks. At most TAIL times
    the middle part, so that a few pixels cannot hide a clear error."""
    if not len(e):
        return floor
    middle = max(floor, mad(e))
    return min(max(middle, float(np.percentile(abs(e - np.median(e)), 90)) / 1.645), TAIL * middle)


def solve(blocks, extra):
    """Robust least squares. blocks: (J, r, sigma floor, cap, patch). extra: prior deviations of the nuisance columns.

    The covariance has two parts: independent noise, and what neighbouring residuals have in common (a patch of the
    surface that is off as a whole, as with a slightly different CAD). The second is the usual cluster-robust
    estimate over PATCHES x PATCHES image cells.
    """
    n = 6 + len(extra)
    prior = np.diag(np.r_[np.full(6, WIDE**-2), 1 / np.maximum(np.asarray(extra, float), 1e-3) ** 2])
    move = np.zeros(n)
    for _ in range(12):
        a, b, sigmas = prior.copy(), np.zeros(n), []
        for j, r, floor, cap, _ in blocks:
            e = r - j @ move
            sigma = spread(e[abs(r) < cap], floor)
            w = np.minimum(1, 2 * sigma / np.maximum(abs(e), 1e-9)) * (abs(r) < cap) / sigma**2 / SHARE
            a += j.T @ (w[:, None] * j)
            b += j.T @ (w * r)
            sigmas.append(sigma)
        step = np.linalg.solve(a, b)
        done = abs(step - move).max() < 1e-4
        move = step
        if done:
            break
    cov = np.linalg.inv(a)
    pull, used = np.zeros((PATCHES**2, n)), set()
    for (j, r, floor, cap, patch), sigma in zip(blocks, sigmas):
        e = r - j @ move
        w = np.minimum(1, 2 * sigma / np.maximum(abs(e), 1e-9)) * (abs(r) < cap) / sigma**2 / SHARE
        np.add.at(pull, patch, j * (w * e)[:, None])
        used |= set(np.unique(patch).tolist())
    common = cov @ pull.T @ pull @ cov * len(used) / max(1, len(used) - 6)
    return move, cov + common, sigmas


def depth_step(values, scale):
    """Step between neighbouring depth values, mm, when the file holds fewer values than its unit allows, otherwise 0.

    16-bit floats know only every 0.5 mm above half a metre and 1 mm above one metre, and some writers round down. The
    depth is then off by up to half a step everywhere, which no average removes."""
    known = np.unique(values)
    if len(known) < 8:
        return 0.0
    step = float(np.percentile(np.diff(known), 10))
    return step if step > 1.5 * scale else 0.0


def score(move, cov, step=0.0):
    """Length of the motion in standard deviations. step: see depth_step, an error along the view."""
    c = cov[:6, :6] + SYSTEMATIC**2 * np.eye(6)
    c[5, 5] += max(VIEW, step / 2) ** 2
    return float(np.sqrt(move[:6] @ np.linalg.solve(c, move[:6])))


def rule_shift(p, n, r, k, floor, patch):
    """How far the depth image is shifted from the declared pixel rule towards a shift by half a pixel in x and y.

    0 means the declared rule, 1 or -1 the other one. Returns (shift, its deviation) or None. One object cannot tell this
    from a pose error, so engine.depth_rule only asks objects whose mask confirms the pose, and all of a scene together.
    A constant depth offset is left open.
    """
    g = 0.5 * p[:, 2] * (n[:, 0] / k[0, 0] + n[:, 1] / k[1, 1])
    j = np.c_[g, np.ones(len(g))]
    if np.ptp(g) < 1e-3:
        return None
    x = np.zeros(2)
    for _ in range(12):
        e = r - j @ x
        sigma = spread(e, floor)
        w = np.minimum(1, 2 * sigma / np.maximum(abs(e), 1e-9)) / sigma**2 / SHARE
        a = j.T @ (w[:, None] * j) + np.eye(2) * 1e-9
        new = np.linalg.solve(a, j.T @ (w * r))
        if abs(new - x).max() < 1e-5:
            break
        x = new
    pull = np.zeros((PATCHES**2, 2))
    np.add.at(pull, patch, j * (w * (r - j @ x))[:, None])
    c = np.linalg.inv(a)
    c = c + c @ pull.T @ pull @ c
    return float(x[0]), float(np.sqrt(c[0, 0]))


def channels(z, k_depth, stored, saturated, usable, holes, z_mask, k_mask, mask, slack, vertices, scale, keep=None, shared=1.0, grain=None, foreign=None):
    """Measurements of both channels for one object. Keys are missing when a channel has no evidence.

    grain: depth noise measured between pixels, which a wrong pose does not raise. A fit of six values to a few points leaves
    small residuals, so without this floor the score of a small visible area would look more certain than the picture is."""
    out = {}
    centre = vertices.mean(0)
    radius = max(1.0, float(np.sqrt(((vertices - centre) ** 2).sum(1).mean())))
    depth_blocks, mask_blocks, step = [], [], 0.0
    sf = surface(z, k_depth) if usable.any() else None
    if sf is not None:
        y, x, p, n = sf
        on = usable[y, x]
        y, x, p, n = y[on], x[on], p[on], n[on]
        most = min(6000, max(16, int(len(y) / shared)))  # neighbours with the same noise count once
        if len(y) > most:
            pick = np.linspace(0, len(y) - 1, most).astype(int)
            y, x, p, n = y[pick], x[pick], p[pick], n[pick]
        if len(y) >= 16:
            r = stored[y, x] - z[y, x]
            step = depth_step(stored[y, x], scale)
            if step:
                out["depth_step_mm"] = step
            depth_blocks.append((np.c_[np.cross(p - centre, n) / radius, n], r, max(0.05, scale / 2, step / 2, grain or 0.0), 50.0, (x, y)))
            noise = mad(r)
            edge = depth_outline(z, stored, saturated, holes, noise, foreign)
            out["depth_noise_mm"] = noise
            if edge is not None:
                ex, ey, nx, ny, s = edge
                depth_blocks.append((lever(ex, ey, nx, ny, z[ey, ex], k_depth, centre, radius), s, SILHOUETTE_PX, REACH - 0.5, (ex, ey)))
                out["depth_outline_px"] = len(ex)
    offsets = outline_offsets(z_mask > 0, mask) if mask is not None and (z_mask > 0).any() and mask.any() else None
    if offsets is not None:
        x, y, nx, ny, s = offsets
        mask_blocks.append((np.c_[lever(x, y, nx, ny, z_mask[y, x], k_mask, centre, radius), nx, ny], s, MASK_PX, REACH - 0.5, (x, y)))
    ys, xs = np.nonzero(z > 0) if (z > 0).any() else np.nonzero(z_mask > 0)

    def patch(x, y):
        cell = [np.clip((v - lo.min()) * PATCHES // (np.ptp(lo) + 1), 0, PATCHES - 1).astype(int) for v, lo in ((x, xs), (y, ys))]
        return cell[0] + PATCHES * cell[1]

    if depth_blocks:
        found = rule_shift(p, n, r, k_depth, depth_blocks[0][2], patch(x, y) if offsets is None else patch(*depth_blocks[0][4]))
        if found is not None and not step:
            out["rule_shift"], out["rule_shift_sd"] = found
    if keep is not None:
        keep += [(*b[:4], np.zeros(len(b[1]), int)) for b in depth_blocks]
    systems = {}
    depth_blocks, mask_blocks = ([(*b[:4], patch(*b[4])) for b in part] for part in (depth_blocks, mask_blocks))
    if depth_blocks:
        systems["depth"] = solve(depth_blocks, ())
    if mask_blocks:
        systems["mask"] = solve(mask_blocks, (slack / 2,) * 2)
        if depth_blocks:
            systems["both"] = solve([(np.c_[j, np.zeros((len(j), 2))], r, f, c, q) for j, r, f, c, q in depth_blocks] + mask_blocks, (slack / 2,) * 2)
    for name, (move, cov, _) in systems.items():
        out[f"{name}_score"] = score(move, cov, step)
        turn, slide = move[:3] / radius, move[3:6]
        out[f"{name}_pose_mm"] = float(np.sqrt(((np.cross(turn, vertices - centre) + slide) ** 2).sum(1).mean()))
        if len(move) > 6:
            out[f"{name}_mask_shift_px"] = [float(v) for v in move[6:]]
    if systems:
        name = "both" if "both" in systems else next(iter(systems))
        out.update(reach_of(systems[name][1], radius))
        if "depth" in systems:
            out["depth_sideways_reach"] = reach_of(systems["depth"][1], radius)["sideways_worst"]
    return out


def reach_of(cov, radius):
    """Motion per unit of score: multiply by (limit + margin) to get the smallest error that is still found.

    sideways: over directions across the view, best and worst. turn: worst axis, degrees.
    """
    info = np.linalg.inv(cov[:6, :6] + SYSTEMATIC**2 * np.eye(6))
    side = np.linalg.eigvalsh(info[3:5, 3:5])
    turn = np.linalg.eigvalsh(info[:3, :3])
    deg = np.degrees(1 / radius)
    return dict(sideways_worst=float(side[0] ** -0.5), sideways_best=float(side[1] ** -0.5), along_view=float(info[5, 5] ** -0.5),
                turn_worst_deg=float(turn[0] ** -0.5 * deg), turn_best_deg=float(turn[2] ** -0.5 * deg))
