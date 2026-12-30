"""Turns measurements into incidents. One incident is one likely error, whatever number of checks saw it."""

import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

_FILE = json.loads((Path(__file__).parent / "limits.json").read_text(encoding="utf8"))
LIMITS = _FILE["limits"]
UNCERTAIN_MASK = _FILE["uncertain_mask"]  # instead of LIMITS when the mask renderer has a documented position error
# metric: (direction, what it speaks about, plain name)
METRICS = {
    "depth_score": ("max", "pose", "pose error seen in the depth image, in standard deviations"),
    "both_score": ("max", "pose", "pose error seen in depth and mask together, in standard deviations"),
    "refit_gain": ("max", "pose", "share of wrong mask pixels that another pose removes, see refit.py"),
    "refit_z": ("max", "pose", "wrong mask pixels that another pose removes, in standard deviations of a count"),
    "joint_score": ("max", "pose", "depth_score and refit_z together. The images are independent, so their squares add"),
    "through_share": ("max", "pose", "share of the CAD area behind which the depth image shows something further away"),
    "ghost_share": ("max", "pose", "share of the area no other object covers that holds a surface shortly in front of the CAD"),
    "few_z": ("max", "pose", "depth of the few visible pixels against the noise of the picture, in standard deviations"),
    "rule_gain": ("max", "mask", "the same for integer pixel centres in the mask"),
    "pose_mm": ("abs", "pose", "correction that would align the CAD, mm"),
    "depth_mm": ("max", "pose", "median depth error, mm"),
    "depth_p90_mm": ("max", "pose", "90th percentile depth error, mm"),
    "contour_px": ("max", "mask", "mean outline distance, px"),
    "iou": ("min", "mask", "object mask overlap"),
    "outline_left": ("abs", "mask", "outline offset left after the correction, px"),
    "outline_shift_px": ("max", "mask", "shift of the whole outline left after the correction, px"),
    "visible_iou": ("min", "visible", "visible mask overlap with the BOP19 rule"),
    "visible_unexplained": ("max", "visible", "visible mask share without a harmless cause"),
    "visible_edge_px": ("abs", "visible", "mean shift of the visible edge, px"),
}
FEW_PIXELS = 1.5  # refit_z below which a gain is no evidence
REFIT = ("refit_gain", "refit_z")
VISIBLE_FIELDS = ("mask_visib outside mask", "bbox_visib", "px_count_visib", "visib_fract", "visible mask nonempty", "visible,valid")
ROUNDING_PX = 2
NOISE_SHARE = {"depth_mm": 0.6745, "depth_p90_mm": 1.645}  # of the noise deviation, for a correct pose
TITLES = {
    "labels": "stored labels contradict each other",
    "pose": "CAD at the stored pose does not match depth and mask",
    "mask": "object mask does not match the CAD outline",
    "visible": "visible mask does not follow depth and CAD",
    "metadata": "gt_info does not match the CAD beyond the image border",
    "convention": "data follows another pixel rule than the declared one",
    "sampling": "mask is shifted by part of a pixel: another sample position of the renderer, or a pose error",
    "box_convention": "boxes follow the other width and height rule",
    "input": "input cannot be used",
}


def finite(v):
    return v is not None and bool(np.isfinite(v))


FOUND = ("finds_sideways_mm", "finds_along_view_mm", "finds_turn_deg")
# Without these an object was not checked, whatever the other values say.
NEEDED = (("outline", ("iou", "contour_px")), ("depth", ("depth_px", "depth_mm", "depth_p90_mm", "depth_score", *FOUND)), ("outline_fit", ("mask_score", "both_score", "refit_gain")))


def missing_evidence(m, reasons):
    """Why this object cannot get a PASS, as a list of dict(code, reason). Empty when all needed values exist and are finite.

    reasons are the open points the measurement itself reported. An outline cut by the image border ("outline_fit") is no
    obstacle as long as the depth image alone gives a pose score.
    """
    out = [dict(code=f"no_{part}", reason=reasons[part]) for part in ("outline", "depth") if part in reasons]
    broken = sorted(k for k, v in m.items() if isinstance(v, (int, float, list, tuple, np.number)) and not np.isfinite(v).all())
    if broken:
        out.append(dict(code="not_finite", reason="not a finite number: " + ", ".join(broken)))
    if m.get("grain_mm") is None and "depth" not in reasons:
        out.append(dict(code="no_noise_level", reason="depth noise unknown: too few pixel pairs on the object to measure it"))
    for part, names in NEEDED:
        gone = [n for n in names if m.get(n) is None]
        if part in reasons or not gone:
            continue
        if part == "outline_fit" and any(i["code"] in ("no_outline", "no_depth", "no_pose_score") for i in out):
            continue  # follows from the cause that is named already
        if "depth_score" in gone:
            out.append(dict(code="no_pose_score", reason="no pose score from the depth image: too few smooth surface pixels with depth (thin, tiny or seen at a steep angle)"))
        else:
            out.append(dict(code="missing_value", reason="not measured: " + ", ".join(gone)))
    return out


def measured(m, convention, px_mm, limits=None):
    """(name, value, limit) of every metric that has both. A value that is not a finite number is no evidence, neither for
    nor against the label, see missing_evidence. Slack is the documented position error of the mask renderer."""
    slack = convention.sampling_slack_px
    for name in METRICS:
        if name == "pose_mm" and any(s in m for s in ("depth_score", "mask_score", "both_score")):
            continue  # one limit in mm cannot be right for every distance and visible area
        value, limit = m.get(name), (limits or LIMITS).get(name)
        if limits is None and (slack or not convention.sample_seen and name not in REFIT):
            limit = UNCERTAIN_MASK.get(name, limit)
        if not finite(value) or limit is None:
            continue
        if name in NOISE_SHARE and limits is None:
            noise = m.get("grain_mm")
            if noise is None:
                noise = m.get("depth_spread_mm")  # an upper bound: what exceeds this limit is not noise
            if not (finite(noise) and finite(m.get("depth_px"))):
                continue  # without the noise level nobody knows what this depth error means
            # What this noise alone would give. Few visible pixels make the value itself uncertain.
            limit = max(limit, 1.5 * NOISE_SHARE[name] * noise * (1 + 6 / max(1, m["depth_px"]) ** 0.5))
        if name in ("outline_left", "outline_shift_px", "visible_edge_px", "contour_px"):
            limit += slack
        elif name == "pose_mm":
            limit += slack * px_mm
        elif name in ("iou", "visible_iou") and slack:
            limit -= slack * m.get("outline_share", 0)
        if finite(limit):
            yield name, value, limit


def smallest_found(m, convention, limits=None):
    """Smallest pose error this picture would reveal in 9 of 10 cases, for the least favourable direction and axis.

    Follows from distance, resolution, visible area and depth noise of this object. A PASS says nothing about less.
    """
    if "sideways_worst" not in m:
        return {}
    values = {name: limit for name, _, limit in measured(m, convention, m.get("px_mm", 0), limits)}
    need = min(values.get("both_score", np.inf), values.get("depth_score", np.inf)) + 1.28
    if not np.isfinite(need):
        return {}
    alone = {}
    if finite(m.get("depth_sideways_reach")) and finite(values.get("depth_score")):
        alone["depth_finds_sideways_mm"] = (values["depth_score"] + 1.28) * m["depth_sideways_reach"]  # without the object mask
    return dict(**alone, finds_sideways_mm=need * m["sideways_worst"], finds_along_view_mm=need * m["along_view"], finds_turn_deg=need * m["turn_worst_deg"])


def exceeded(m, convention, px_mm, limits=None):
    """Evidence list."""
    out = []
    values = {name: limit for name, _, limit in measured(m, convention, px_mm, limits)}
    for name, value, limit in measured(m, convention, px_mm, limits):
        kind, topic, text = METRICS[name]
        bad = value < limit if kind == "min" else abs(value) > limit
        if name == "joint_score" and (out or not convention.sample_seen or convention.sampling_slack_px):
            continue  # adds nothing, or part of the mask difference may belong to the renderer
        if name == "refit_gain" and finite(m.get("refit_z")) and m["refit_z"] < FEW_PIXELS:
            continue  # a large share of a handful of pixels
        if bad:
            if name == "both_score" and out and out[-1]["check"] == "depth_score":
                continue  # the same error, already named
            if name == "both_score" and m.get("depth_sideways_reach", np.inf) < 2 * m.get("sideways_worst", 0):
                topic = "mask"  # depth alone would have seen a wrong pose
            if name in REFIT and "depth_score" in m and m.get("refit_mm", 0) > values.get("depth_score", np.inf) * m.get("depth_sideways_reach", np.inf):
                topic = "mask"  # the same
            if name == "refit_z" and out and out[-1]["check"] == "refit_gain":
                continue  # the same pixels
            out.append(dict(layer="geometry", check=name, topic=topic, value=value, limit=limit, meaning=text))
    return out


def sampling(bad, m):
    """True when only mask pixels speak against the label and a sample position nobody confirmed would explain them."""
    return bool(bad) and all(e["check"] in REFIT for e in bad) and finite(m.get("loose_differs")) and m["loose_differs"] < 0.5 * m["mask_differs"]


def deviation(name, value):
    """Distance from a perfect match, so that two rules can be compared."""
    return 1 - value if METRICS[name][0] == "min" else abs(value)


def misfit(m, convention, px_mm, limits=None):
    """Largest measured deviation as a share of its limit. Above 1 means outside the limits."""
    return max((deviation(n, v) / max(deviation(n, l), 1e-9) for n, v, l in measured(m, convention, px_mm, limits)), default=0.0)


def from_rows(rows):
    """Errors of the structure layer as evidence."""
    return [
        dict(layer="structure", check=r["check_id"], topic="visible" if r["field"] in VISIBLE_FIELDS else "labels",
             value=r["measured"], limit=r["expected"], meaning=r["field"])
        for r in rows if r["severity"] == "error"
    ]


def rounding(row):
    """The writer counts pixels in a second rendering on a larger canvas. One or two edge pixels can fall differently."""
    if row["check_id"] != "C4" or not row["field"].startswith("px_count"):
        return False
    try:
        off, count = abs(row["measured"] - row["expected"]), row["expected"]
    except TypeError:
        return False
    return off <= min(ROUNDING_PX, max(1, 0.01 * count))


def explain(geometry):
    topics = {e["topic"] for e in geometry}
    return "pose" if "pose" in topics else "mask" if "mask" in topics else "visible"


def merge_object(structure, geometry, metadata):
    """Incidents of one object. Two layers that blame the same file become one incident."""
    out = []
    if geometry:
        cause = explain(geometry)
        # The mask file is wrong when labels disagree about it while pose and depth agree.
        same = [e for e in structure if cause in ("mask", "visible") and (cause == "mask" or e["topic"] == "visible")]
        if same:
            structure = [e for e in structure if e not in same]
            out.append(dict(cause="labels", evidence=same + geometry))
        else:
            out.append(dict(cause=cause, evidence=geometry))
            if cause == "pose" and any(e["topic"] == "visible" for e in geometry) and not any(e["topic"] == "mask" for e in geometry):
                out[-1]["hint"] = "The object mask fits the CAD. Check first whether the visible mask contains an object in front, then the pose."
    if structure:
        out.append(dict(cause="labels", evidence=structure))
    if metadata and not geometry:
        joined = next((i for i in out if i["cause"] == "labels"), None)
        if joined:
            joined["evidence"] += metadata
        else:
            out.append(dict(cause="metadata", evidence=metadata))
    return out


def order(key):
    """Sort key for (image, object). None means the whole image or the whole scene and comes first."""
    return tuple(-1 if v is None else v for v in key)


def merge_scope(per_object, measured):
    """Raise an incident to frame or scene level when every checked object shares its cause."""
    alone = {im for im, n in Counter(k[0] for k in measured).items() if n == 1}
    incidents = [dict(level="defect", scope="object", objects=[key], **i) for key, items in per_object.items() for i in items]
    for scope, group in (("frame", lambda key: key[0]), ("scene", lambda key: None)):
        totals = defaultdict(set)
        for key in measured:
            totals[group(key)].add(key if scope == "frame" else key[0])
        kept, buckets = [], defaultdict(list)
        for i in incidents:
            if i["cause"] in ("pose", "mask", "visible", "labels") and (scope == "frame" or i["scope"] == "frame" or i["objects"][0][0] in alone):
                buckets[(i["cause"], group(i["objects"][0]))].append(i)
            else:
                kept.append(i)
        for (cause, g), items in buckets.items():
            covered = {k if scope == "frame" else k[0] for i in items for k in i["objects"]}
            if len(covered) > 1 and covered == totals[g]:
                worst = max(items, key=lambda i: len(i["evidence"]))
                kept.append(dict(worst, scope=scope, objects=sorted({k for i in items for k in i["objects"]}, key=order),
                                 evidence=[e for i in items for e in i["evidence"]]))
            else:
                kept += items
        incidents = kept
    for i in incidents:
        i["title"] = TITLES[i["cause"]]
        i["findings_merged"] = len(i["evidence"])
    return sorted(incidents, key=lambda i: (i["level"] != "defect", i["scope"] != "scene", i["scope"] != "frame", order(i["objects"][0]), i["cause"]))
