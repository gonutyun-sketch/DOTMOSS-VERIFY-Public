"""Evidence for objects that other objects hide, fully or in part.

A pose needs a surface to speak for it. When little of an object is seen, 8.0 leaned on the full object mask, but an exporter
draws that mask from the same pose it writes into the label. The tests here use the depth image alone, which shows the scene
whatever the label says:

  see-through  the picture shows something clearly behind the CAD surface. A solid object cannot be seen through
  ghost        nearly all of the area that no other object covers holds a surface shortly in front of the CAD, at an even
               distance and ending where the CAD ends. Then the object itself is there and the label puts it too far away, which a
               visibility rule books as "hidden". Something without a label in front of the object has another shape
  few_z        depth of a handful of visible pixels against the noise of this picture, for areas too small for a pose fit

None of them says that a pose is right. An object that shows nothing stays HOLD.
"""

import numpy as np
from .geometry import mad, shift_or

EDGE = 2  # px left out along the CAD outline, where a fraction of a pixel decides what is seen
GAP = 6.0  # mm, more than the visibility tolerance of BOP plus the difference of a simplified CAD
SIGMAS = 4.5
NEAR_MM = 50.0  # a surface further in front than this belongs to something else
FEWEST = 6  # see-through pixels that count
GHOST_FEWEST = 12
GHOST_GOES_ON = 0.2  # share of the pixels around the outline where the surface in front may go on
GHOST_RING = 20  # pixels around the outline needed to say so
UNSEEN = 0.10  # share of a full mask that is hidden, from which on it counts as computed and not as seen
SPOT = 3  # visible pixels that few_z needs
MODEL = 1.0  # mm, allowance of few_z for CAD simplification and rounding
WINSOR = 25.0  # one pixel counts at most as five deviations
LAG = 4


def bends(d, lag=LAG):
    """Second differences of the depth, in both directions. Even surfaces cancel, whatever their slope.

    Three equal values are left out: a background filled with one number is not a surface without noise."""
    out = []
    for a in (d, d.T):
        if a.shape[1] > 2 * lag:
            p, q, r = a[:, : -2 * lag], a[:, lag:-lag], a[:, 2 * lag :]
            ok = (p > 0) & (q > 0) & (r > 0) & ~((p == q) & (q == r))
            out.append((p - 2 * q + r)[ok])
    return np.concatenate(out) if out else np.zeros(0)


def picture_noise(depth_mm, beyond=0.0):
    """(deviation in mm, pixels that share one noise value) of the depth image around an object, or None.

    Unlike the noise measured on the object this exists for hidden objects and does not grow with a wrong pose.
    Only depth from `beyond` on is used: sensors get worse with distance, so nearer surfaces would promise too much."""
    d = np.where(depth_mm >= beyond, depth_mm, 0.0)
    b = bends(d)
    if len(b) < 100:
        return None
    whole = mad(b) / 6**0.5
    if whole < 0.05:
        return whole, 1.0
    # correlation at 1, 2 and 3 px from first differences around their median
    share = 1.0
    for lag in (1, 2, 3):
        a, c = d[:, :-lag], d[:, lag:]
        near = mad((a - c)[(a > 0) & (c > 0)]) / 2**0.5
        share += 2 * max(0.0, 1 - (near / whole) ** 2)
    return whole, min(25.0, share**2)


def noise_around(z, depth_mm, saturated):
    """picture_noise for the distance of this object. Pixels at the largest value of the file format are no measurement."""
    if not (z > 0).any():
        return None
    if saturated is not None:
        depth_mm = np.where(saturated, 0.0, depth_mm)
    middle = float(np.median(z[z > 0]))
    found = picture_noise(depth_mm, 0.85 * middle)
    if found is not None:
        return found
    # Only nearer surfaces around it, mostly the thing that hides it. The noise of depth cameras grows with the square of the
    # distance at most, so the value is raised by that much and cannot promise more than this distance allows.
    found = picture_noise(depth_mm)
    if found is None:
        return None
    return found[0] * max(1.0, middle / float(np.median(depth_mm[depth_mm > 0]))) ** 2, found[1]


def noise_ceiling(noise):
    """Largest noise that is believed on the object. Correct objects of the development data stay below 1.2 x the picture."""
    return 2 * noise + 2.0


def lowest(a):
    """Smallest value of every 3x3 neighbourhood."""
    p = np.pad(a, 1, mode="edge")
    x = np.minimum(np.minimum(p[:, :-2], p[:, 1:-1]), p[:, 2:])
    return np.minimum(np.minimum(x[:-2], x[1:-1]), x[2:])


def inside(z):
    solid = z > 0
    return solid & ~shift_or(~solid, EDGE)


def contradictions(z, depth_mm, saturated, foreign, noise):
    """See-through and ghost shares of the CAD area. z: CAD depth, foreign: pixels the visible masks of other objects claim."""
    core = inside(z)
    n = int(core.sum())
    if n < FEWEST:
        return {}
    tol = max(GAP, SIGMAS * noise)
    # Three by three pixels must agree, so that one noisy pixel or a hair of an edge proves nothing.
    known = np.where(saturated, np.inf, depth_mm)
    back = lowest(known) - -lowest(-z) > tol  # nearest picture depth behind the furthest CAD depth
    through = int((core & back).sum())
    out = dict(through_px=through, through_share=through / n if through >= FEWEST else 0.0)
    if foreign is not None:
        free = core & ~shift_or(foreign, 1) & (depth_mm > 0)
        area = int(free.sum())
        ghost = own_surface(z, depth_mm, foreign, free, tol, noise)
        out.update(free_px=area, ghost_px=ghost, ghost_share=ghost / area if ghost >= GHOST_FEWEST else 0.0)
    return out


def own_surface(z, depth_mm, foreign, free, tol, noise):
    """Pixels of `free` that hold a surface with the shape of this CAD in front of it. 0 when that surface is something else."""
    front = z - depth_mm
    found = free & (lowest(np.where(depth_mm > 0, front, -np.inf)) > tol) & (front < NEAR_MM)
    if found.sum() < GHOST_FEWEST:
        return 0
    gap = float(np.median(front[found]))
    even = found & (abs(front - gap) < max(2.0, 2.5 * noise))
    # Carry the CAD depth a few pixels past its outline. The object's own surface ends there, another one goes on.
    solid = z > 0
    on = np.where(solid, z, 0.0)
    for _ in range(5):
        p = np.pad(on, 1)
        on = np.where(on > 0, on, np.maximum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]))
    ring = shift_or(solid, 5) & ~shift_or(solid, 2) & ~foreign & (depth_mm > 0)
    n = int(ring.sum())
    if n < GHOST_RING or (ring & (abs(on - gap - depth_mm) < max(6.0, 4 * noise))).sum() > GHOST_GOES_ON * n:
        return 0
    return int(even.sum())


def few(z, depth_mm, usable, noise, share):
    """Depth of a few visible pixels against the CAD, in deviations of what the noise allows."""
    n = int(usable.sum())
    if n < SPOT:
        return None
    r = depth_mm[usable] - z[usable]
    q = np.minimum(r**2 / (noise**2 + MODEL**2), WINSOR)
    return max(0.0, float((q - 1).sum() / np.sqrt(2 * n * min(share, n))))


def look_behind(z, depth_mm, saturated, usable, foreign, around, fitted):
    """All measurements of this file. around: result of noise_around. fitted: a pose score exists, so few_z is not needed."""
    if around is None:
        return {}
    noise, share = around
    out = dict(picture_noise_mm=noise, **contradictions(z, depth_mm, saturated, foreign, noise))
    if not fitted:
        value = few(z, depth_mm, usable, noise, share)
        if value is not None:
            out["few_z"] = value
    return out
