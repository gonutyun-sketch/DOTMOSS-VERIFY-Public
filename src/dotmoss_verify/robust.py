"""Development rules. No frame-specific calibration or best-profile selection."""
from pathlib import Path
import json
import numpy as np

C5_RULE = dict(core_min=.90, full_min=.90, outside_px=12, outside_ratio=.02,
               strong_ratio=.05, small_px=400, support_p95=.02,
               support_min_px=32, support_share=.10,
               small_outside_min=3, small_xor_min=12, supported_full_min=.95)


def symmetry_label(item):
    if not isinstance(item, dict):
        return "unknown"
    if item.get("symmetries_continuous"):
        return "continuous"
    if item.get("symmetries_discrete"):
        return "discrete"
    # Absence in BOP metadata is not proof of physical asymmetry.
    return "undeclared"


def model_class(a, obj_id):
    path = Path(a.cad) / "models_info.json"
    if a.model_catalog is None:
        a.model_catalog = {}
        if path.is_file():
            try:
                data = json.loads(a.fetch(path))
                if not isinstance(data, dict):
                    raise ValueError
                a.model_catalog = data
            except (ValueError, OSError):
                a.skip("C5", "unreadable models_info.json, symmetry unknown")
    return symmetry_label(a.model_catalog.get(str(obj_id)))


def mask_stats(x, y, core):
    union = x | y
    different = x ^ y
    n = int(union.sum())
    residual = int(different.sum())
    inside = int((core & union).sum())
    missed = int((core & different).sum())
    # Once per mask. A lost/gained pixel is significant if its counterpart
    # has no support within Chebyshev radius 1, even inside the old 2px band.
    def beyond(src, other):
        h, w = src.shape
        padded = np.pad(other, 1)
        close = np.zeros_like(src)
        for dy in range(3):
            for dx in range(3):
                close |= padded[dy:dy+h, dx:dx+w]
        return int((src & ~close).sum())

    outside = beyond(x, y) + beyond(y, x) if residual else 0
    return dict(
        model_px=int(x.sum()), stored_px=int(y.sum()), union_px=n,
        core_model_px=int((x & core).sum()), core_stored_px=int((y & core).sum()),
        core_union_px=inside, excluded_union_px=n-inside,
        retained=inside/n if n else None,
        xor_px=residual, core_xor_px=missed, boundary_xor_px=residual-missed,
        outside_1px=outside, outside_share=outside/n if n else None,
        iou=1-residual/n if n else None,
        core_iou=1-missed/inside if inside else None,
    )


def classify(stats, symmetry, depth):
    """Geometry consistency, never an angle test. Eligible depth is supporting evidence."""
    cfg = C5_RULE
    core, full = stats["core_iou"], stats["iou"]
    stable = core is not None and core < cfg["core_min"]
    outside = stats["outside_share"] or 0
    mass = stats["outside_1px"] >= cfg["outside_px"] and outside >= cfg["outside_ratio"]
    rescued = full is not None and full < cfg["full_min"] and mass
    support = bool(depth and depth.get("state") == "measured" and
                   depth["p95"] > cfg["support_p95"] and
                   depth["over_2pct_px"] >= cfg["support_min_px"] and
                   depth["over_2pct"] >= cfg["support_share"])
    # Iteration 2. A few separated pixels on a small support carry more
    # weight than a single boundary shift. Additional paths only warn.
    small = (0 < stats["stored_px"] < cfg["small_px"] and full is not None and
             full < cfg["full_min"] and stats["xor_px"] >= cfg["small_xor_min"] and
             stats["outside_1px"] >= cfg["small_outside_min"] and outside >= cfg["outside_ratio"])
    supported = support and mass and full is not None and full < cfg["supported_full_min"]
    stats.update(symmetry=symmetry, core_trigger=stable, full_trigger=rescued or small or supported,
                 small_trigger=small, corroborated_trigger=supported,
                 depth_support=support, depth_eligible=bool(depth and depth.get("state")=="measured"))
    if not (stable or rescued):
        return "warning" if small or supported else "info"
    if 0 < stats["stored_px"] < cfg["small_px"]:
        return "warning"
    if stable:
        return "error"
    if symmetry in ("continuous", "discrete") and not support:
        return "warning"
    return "error" if outside >= cfg["strong_ratio"] or support else "warning"


def metadata_delta(info, stored):
    if stored is None:
        return None
    out = {}
    for name, observed in info.items():
        reference = stored[name]
        if observed == reference:
            continue
        if isinstance(observed, list):
            delta = [abs(p-q) for p,q in zip(observed, reference)]
            relative = [d / abs(q) if q else None for d,q in zip(delta,reference)]
        else:
            delta = abs(observed-reference)
            relative = delta / abs(reference) if reference else None
        out[name] = dict(stored=reference, projected=observed, absolute=delta,
                         relative=relative)
    return out


def c7_detail(stats, info, stored, fields):
    # Preserve the historical warning predicates, plus *all* exact residuals.
    reference = stats["stored_px"]
    error = stats["xor_px"]
    count = abs(stats["model_px"] - reference)
    return dict(
        mask=dict(unequal=bool(error), warning=stats["iou"] is not None and stats["iou"] < .99,
                  xor_px=error, relative_to_stored=error/reference if reference else None,
                  area_abs_px=count, area_relative=count/reference if reference else None,
                  boundary_px=stats["boundary_xor_px"], interior_px=stats["core_xor_px"],
                  denominator_px=reference, size="empty" if not reference else
                  ("small" if reference < 400 else "large")),
        metadata=dict(available=stored is not None, warning=bool(fields),
                      exact_differences=metadata_delta(info, stored),
                      warning_fields=fields),
    )
