"""Development-only alert criteria from the v0.3 protocol."""

import numpy as np
from .model import Audit


def peak(mask: np.ndarray) -> dict:
    """Densest full 5x5 window with its top-left corner. Bounded scratch space."""
    h, w = mask.shape
    best = dict(count=0, xy=None)
    if min(h, w) < 5:
        return best
    for start in range(0, h - 4, 256):
        block = mask[start : start + 260]
        rows = sum((block[:, j : j + w - 4] for j in range(5)), np.uint8(0))
        counts = sum((rows[j : j + len(rows) - 4] for j in range(5)), np.uint8(0))
        y, x = np.unravel_index(counts.argmax(), counts.shape)
        if counts[y, x] > best["count"]:
            best = dict(count=int(counts[y, x]), xy=[int(x), int(y) + start])
    return best


def patch_evidence(depth: np.ndarray, inside: np.ndarray) -> dict:
    # Windows count interior pixels only, so the part of the image around them is enough.
    rows, cols = (np.flatnonzero(inside.any(axis)) for axis in (1, 0))
    y0, x0 = max(0, int(rows[0]) - 4), max(0, int(cols[0]) - 4)
    part = np.s_[y0 : int(rows[-1]) + 5, x0 : int(cols[-1]) + 5]
    depth, inside = depth[part], inside[part]

    def whole(found):
        return dict(found, xy=[found["xy"][0] + x0, found["xy"][1] + y0]) if found["xy"] else found

    missing = whole(peak(inside & ((depth == 0) | (depth == 65535))))
    # Compare to four interior neighbours at distance 4. Require two votes.
    votes = np.zeros(depth.shape, np.uint8)
    valid = inside & (depth > 0) & (depth < 65535)
    for axis in (0, 1):
        for step in (-4, 4):
            a, b = slice(4, None), slice(None, -4)
            if step < 0:
                a, b = b, a
            dst, src = (
                ((a, slice(None)), (b, slice(None)))
                if axis == 0
                else ((slice(None), a), (slice(None), b))
            )
            x, y = depth[dst], depth[src]
            votes[dst] += (
                valid[dst] & valid[src] & (abs(x.astype(np.float32) - y) > 0.2 * y)
            )
    return dict(invalid=missing, discontinuity=whole(peak(votes >= 2)))


def frame_quality(
    a: Audit,
    rgb: np.ndarray | None,
    depth: np.ndarray | None,
    foreground: bool,
    inside: np.ndarray | None,
) -> None:
    if rgb is None or depth is None:
        a.skip("R1", "missing or unreadable RGB/depth")
    if rgb is None and depth is None:
        return
    a.mark("R1")
    if rgb is not None and foreground:
        color = rgb[0, 0]
        if (rgb == color).all():
            a.emit(
                "R1",
                "black RGB" if not color.any() else "constant RGB",
                color.tolist(),
                "inspect uniform appearance with labelled foreground",
                "warning",
            )
    if depth is None:
        return
    sat = int((depth == 65535).sum())
    if not depth.any() or sat == depth.size:
        a.emit(
            "R1",
            "all depth missing" if not sat else "all depth saturated",
            dict(pixels=depth.size, foreground=foreground),
            "valid depth on visible foreground",
            "error" if foreground else "info",
        )
        return
    if sat:
        a.emit(
            "R1",
            "partial saturation",
            dict(count=sat, share=sat / depth.size),
            "inspect clipped values",
            "warning",
        )
    if inside is None or not inside.any():
        a.skip("R1", "no visible interior for patch comparison")
        return
    result = patch_evidence(depth, inside)
    if max(d["count"] for d in result.values()) >= 16:
        a.emit(
            "R1",
            "depth patch",
            result,
            "<16 invalid or discontinuous pixels per 5x5 interior",
            "warning",
        )
