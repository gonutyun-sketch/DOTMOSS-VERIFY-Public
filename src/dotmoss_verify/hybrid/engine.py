"""One pass over a BOP scene with three separate layers.

structure   do the stored files agree with each other (existing S, C1-C4 and R checks, unchanged)
geometry    does the CAD at the stored pose match depth and masks (selectable backend)
convention  is a difference explained by a declared or by another known pixel, box or visibility rule
"""

import json
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
from .. import checks
from ..mesh import load_ply  # noqa: F401  used by callers
from ..model import Audit, PROFILES
from ..reader import frames
from . import backends, geometry
from .convention import CONVENTIONS, RULES, SAMPLES, Convention, rule_name, sampled, shifted
from .occlusion import UNSEEN
from .refit import agrees, best_shift, retest, sample_cost
from .incidents import TITLES, deviation, exceeded, finite, from_rows, merge_object, merge_scope, misfit, missing_evidence, order, rounding, sampling, smallest_found

MAX_DEPTH = 65535
FRAME = 24  # px, more than every search distance of the measurements
SCORES = ("depth_score", "both_score", "refit_gain", "refit_z", "joint_score")
BLIND_MM = 5.0  # an object whose picture could hide more than this is not judged
BLUNT_MM = 2.0  # mention objects whose smallest detectable shift is larger
EXACT = 0.02  # differing mask pixels per outline pixel of an object that is met to the pixel
SURE = 5.0  # deviations of a shift that all depth images share
COUNT_PX, COUNT_SHARE = 6, 0.02  # difference of px_count_all: pixels, and share of the length of the outline
CLEAR = 0.5  # share of a limit below which two rules are not told apart


def profile_for(c: Convention):
    """Structure rules of the existing checks that belong to a convention."""
    if c.name in PROFILES:
        return PROFILES[c.name]
    return replace(PROFILES["bop-blenderproc-default"], name=c.name, delta_mm=int(c.delta_mm))


def window(images, shape):
    """Slices around every nonzero pixel of the images, FRAME wider where the image has room, and their first row and column."""
    rows, cols = (np.flatnonzero(np.logical_or.reduce([(v != 0).any(axis) for v in images])) for axis in (1, 0))
    if not len(rows):
        return np.s_[:, :], (0, 0)
    y, x = max(0, int(rows[0]) - FRAME), max(0, int(cols[0]) - FRAME)
    return np.s_[y : min(shape[0], int(rows[-1]) + FRAME + 1), x : min(shape[1], int(cols[-1]) + FRAME + 1)], (y, x)


def look(backend, mesh, c, k, r, t, size, mask, visible, depth, scale, shared=None, foreign=None, near=1.0, limits=None, final=True, quick=False):
    """Render under one convention and measure. Returns measurements, open points, canvas count and box.

    final=False leaves the re-render test out when another value is outside its limit already, quick=True its last search."""
    km, kd = c.k_mask(k), c.k_depth(k)
    zm, total, box = backend.depth(mesh, km, r, t, size, near)
    zd = zm if c.mask_offset == c.depth_offset else backend.depth(mesh, kd, r, t, size, near)[0]
    good = depth is not None and scale is not None and 0 < scale <= 1e9
    xyz = mesh.vertices.astype(float) @ r.T + t
    blocks = []
    # Nothing further than FRAME px from the object or its masks takes part, so the rest of the image is left out.
    part, corner = window([v for v in (zm, zd, mask, visible) if v is not None], zm.shape)
    whole, corner = (zm, zd, mask, visible, depth, shared, foreign), np.array([[0, 0, corner[1]], [0, 0, corner[0]], [0, 0, 0]])
    zm, zd, mask, visible, depth, shared, foreign = (v if v is None else v[part] for v in whole)
    m, reasons = geometry.measure(zm, zd, km - corner, kd - corner, mask, visible, depth * float(scale) if good else None,
                                  depth == MAX_DEPTH if good else None, c.delta_mm, xyz, shared,
                                  c.sampling_slack_px, float(scale) if good else 0.1, blocks, foreign)
    zm, mask = whole[0], whole[2]
    edge, area = int(geometry.outline(zm > 0).sum()), int((zm > 0).sum())
    m["outline_share"] = edge / area if area else 0.0
    m["px_mm"] = float(xyz[:, 2].mean() / k[0, 0])
    if xyz[:, 2].min() <= 1:
        reasons.setdefault("depth", "the CAD reaches the camera plane, so no pose score is possible")
    elif "contour_px" in m and (final or not exceeded(m, c, m["px_mm"], limits)):
        m.update(retest(lambda k, r, t, y, x: backend.at_pixels(mesh, k, r, t, size, near, y, x), km, r, t, mask, xyz, zm, c.sampling_slack_px, blocks, not c.sample_seen, quick, backend.most))
        if finite(m.get("depth_score")) and finite(m.get("refit_z")):
            m["joint_score"] = float(np.hypot(m["depth_score"], m["refit_z"]))
    return m, reasons, dict(total=total, box=box, edge=edge, z=zm)


def counted_outside(info, canvas, area, exact):
    """px_count_all of an object that the image border cuts or that lies outside, against the CAD on the 3x canvas.

    Such an object has no complete mask, often none at all, but the exporter has counted it on a larger canvas. The count comes
    from the pose that was drawn. If the label holds another pose, the two contradict each other. An equal count proves nothing.
    area: pixels of the stored mask. An exporter that counts inside the image only repeats that number.
    exact: masks of this scene meet their CAD to the pixel, so a count may be compared to the pixel as well."""
    n = info["px_count_all"]
    if not exact or n <= area or not canvas["total"]:
        return []
    room = max(COUNT_PX, COUNT_SHARE * 2 * sum(canvas["box"][2:]))
    if abs(n - canvas["total"]) <= room:
        return []
    return [dict(layer="convention", check="px_count_all", topic="labels", value=n, limit=canvas["total"], meaning="pixel count on the 3x canvas, compared to the pixel")]


def beyond_border(info, canvas, rows_skipped, slack, box_add):
    """gt_info fields that stored masks cannot confirm because the object leaves the image."""
    if info is None or not rows_skipped or not info["px_count_visib"]:
        return []
    out = []
    room = canvas["edge"] * (0.5 + slack) + 16
    if abs(info["px_count_all"] - canvas["total"]) > max(room, 0.02 * canvas["total"]):
        out.append(dict(layer="convention", check="px_count_all", topic="labels", value=info["px_count_all"], limit=canvas["total"], meaning="pixel count on the 3x canvas"))
    box = [*canvas["box"][:2], canvas["box"][2] + box_add, canvas["box"][3] + box_add]
    if max(abs(a - b) for a, b in zip(info["bbox_obj"], box)) > 3:
        out.append(dict(layer="convention", check="bbox_obj", topic="labels", value=info["bbox_obj"], limit=box, meaning="object box including the part outside the image"))
    return out


def with_rule(c, rule, sample=None):
    d = replace(c, mask_offset=rule[0], depth_offset=rule[1], sampling_slack_px=0.4 if rule[0] != rule[1] else 0.0, sample=None, sample_seen=True, declared=None)
    return sampled(d, *sample()) if sample and d.sampling_slack_px else d


def find_sample(backend, scene, models, near, offset=-0.5):
    """(sample position, seen) of the renderer that drew the masks of this scene. One scene has one renderer.

    A mask is exact, so at the right position a correct object differs in a pixel or two and at the others in many. Two
    objects that agree settle it, or one when the scene has no more. When no object agrees with any position, all poses may be
    wrong, the CAD may be a simplified one, or the renderer is unknown. Then the position is taken where a small motion of the
    CAD leaves the fewest differing pixels, and `seen` is False.
    """
    quiet, votes, tries, meshes = Audit(Path(scene), PROFILES["bop-blenderproc-default"], None), Counter(), [], {}
    for f in frames(quiet):
        for inst in f.instances:
            mask = checks.buffer(quiet, f, "mask", inst.gt_index)
            if mask is None or not mask.any() or inst.t_m2c[2] <= 0:
                continue
            try:
                if inst.obj_id not in meshes:
                    meshes[inst.obj_id] = quiet.mesh(Path(models) / f"obj_{inst.obj_id:06}.ply")
                mesh, k, r, t = meshes[inst.obj_id], shifted(f.camera.K, offset), inst.R_m2c, inst.t_m2c
                if (mesh.vertices @ r[2] + t[2]).min() <= max(near, 1):
                    continue
                for s in sorted(SAMPLES, key=lambda s: -votes[s]):
                    z = backend.depth(mesh, k + np.array([[0, 0, s[0] / 16], [0, 0, s[1] / 16], [0, 0, 0]]), r, t, quiet.size, near)[0]
                    if agrees(z, mask):
                        votes[s] += 1
                        break
            except (OSError, ValueError, OverflowError):
                continue
            tries.append((mesh, k, r, t, mask))
            if votes and votes.most_common(1)[0][1] > 1 or len(tries) >= 12:
                break
        if votes and votes.most_common(1)[0][1] > 1 or len(tries) >= 12:
            break
    if votes:
        return votes.most_common(1)[0][0], True
    if not tries:
        return SAMPLES[0], False

    def at(s, k):
        return k + np.array([[0, 0, s[0] / 16], [0, 0, s[1] / 16], [0, 0, 0]])

    # A renderer nobody listed: one shift that meets the masks of two objects to the pixel. Wrong poses do not agree on one.
    # Half a pixel is left out, because that is another pixel rule.
    if len(tries) > 1:
        found = np.array([16 * best_shift(backend, mesh, k, r, t, quiet.size, near, mask) for mesh, k, r, t, mask in tries[:3]])
        pairs = [(found[i] + found[j]) / 2 for i in range(len(found)) for j in range(i) if abs(found[i] - found[j]).max() <= 2]
        for s in [*found, *(p + [dx, dy] for p in pairs for dx in (0, -0.75, 0.75) for dy in (0, -0.75, 0.75))]:
            s = tuple(round(float(v), 2) for v in s)
            if max(map(abs, s)) <= 7 and sum(agrees(backend.depth(mesh, at(s, k), r, t, quiet.size, near)[0], mask) for mesh, k, r, t, mask in tries) > 1:
                return s, True
    cost = {s: sum(sample_cost(backend, mesh, at(s, k), r, t, quiet.size, near, mask) for mesh, k, r, t, mask in tries[:4]) for s in SAMPLES}
    return min(SAMPLES, key=cost.get), False


def under(backend, mesh, c, rule, args, near, limits, sample=None, quick=False):
    """The convention with another pixel rule, measured. Exporters also differ in the visibility tolerance, so the
    declared one is tried first and then the usual ones. Returns (convention, measurements) of the best fit."""
    best = None
    for delta in dict.fromkeys((c.delta_mm, 5, 15)):
        d = replace(with_rule(c, rule, sample), delta_mm=delta)
        if best is None:
            m, _, canvas = look(backend, mesh, d, *args, near=near, limits=limits, final=False, quick=quick)
        else:  # only the visible mask depends on the tolerance
            m = dict(best[1])
            k, _, _, _, mask, visible, depth, scale, *_ = args
            if visible is not None and "visible_unexplained" in m:
                m.update(geometry.visibility(canvas["z"], d.k_mask(k), visible, depth * float(scale), delta, m.get("depth_left_p90", 0.0), m.get("grain_mm")))
                if "refit_gain" not in m and "contour_px" in m and not exceeded(m, d, m["px_mm"], limits):
                    m = look(backend, mesh, d, *args, near=near, quick=quick)[0]
        if best is None or misfit(m, d, m["px_mm"], limits) < misfit(best[1], best[0], m["px_mm"], limits):
            best = d, m
        if misfit(m, d, m["px_mm"], limits) <= CLEAR:
            break
    return best


def other_rules(backend, mesh, c, args, near, limits, bad, sample=None):
    """Known pixel rules, other than the declared one, that explain everything measured.

    Passing the limits is not enough. A pose score that was too large must also be halved, or be clearly normal: with noisy
    depth even the right rule leaves a score. A value that cannot be measured under the other rule explains nothing,
    except rule_gain, which exists for uncertain mask renderers only.
    Mask values only have to pass: the sample position of an uncertain mask renderer keeps some of the difference.
    """
    found = []
    for rule in RULES:
        if rule == c.rule:
            continue
        d, m = under(backend, mesh, c, rule, args, near, limits, sample, quick=True)
        if m.get("mask_differs") and not exceeded(m, d, m["px_mm"], limits):
            d, m = under(backend, mesh, c, rule, args, near, limits, sample)  # it may pass: now with the full search
        if not exceeded(m, d, m["px_mm"], limits) and all(
            (e["check"] == "rule_gain" or finite(m.get(e["check"]))) and (e["check"] not in SCORES or deviation(e["check"], m[e["check"]]) <= max(0.5 * deviation(e["check"], e["value"]), CLEAR * e["limit"])) for e in bad
        ):
            found.append(rule)
    return found


def shared_rules(objects, geometry_bad):
    """{rule: objects outside the limits that it explains}, for rules that explain at least half of them.

    One scene has one exporter. A scene can still hold a wrong label besides a wrong declaration, so the objects a
    rule does not explain stay defects.
    """
    found = {}
    for rule in RULES:
        hit = [key for key in geometry_bad if rule in (objects[key]["rules"] or ())]
        if hit and 2 * len(hit) >= len(geometry_bad):
            found[rule] = hit
    return found


def contradicts(declared, other):
    """An object that fits the declared rule speaks against another one that it leaves, or fits clearly worse."""
    return other > 1 or (other > CLEAR and other > 2 * declared)


def claimed(masks, index, shape):
    """Pixels in the visible masks of the other objects of an image, or None when one of those masks is unknown."""
    others = [v for i, v in masks.items() if i != index]
    if any(v is None or v.shape != shape for v in others):
        return None
    return np.logical_or.reduce(others) if others else np.zeros(shape, bool)


def confront(engine, scene, c, objects, meshes, bad, near, limits, sample=None):
    """Measure the objects that fit the declared rule again under each rule that would explain the others."""
    rules = shared_rules(objects, bad)
    if not rules:
        return
    quiet = Audit(Path(scene), profile_for(c), None)
    for f in frames(quiet):
        depth, masks = checks.buffer(quiet, f, "depth"), {}
        for inst in f.instances:
            masks[inst.gt_index] = [checks.buffer(quiet, f, kind, inst.gt_index) for kind in ("mask", "mask_visib")]
        seen = [v for _, v in masks.values() if v is not None]
        shared = np.sum(seen, 0) > 1 if len(seen) > 1 else None
        for inst in f.instances:
            key = (f.im_id, inst.gt_index)
            o = objects.get(key)
            if o is None or key in bad or o["m"].get("iou") is None:
                continue
            args = (f.camera.K, inst.R_m2c, inst.t_m2c, quiet.size, *masks[inst.gt_index], depth, f.camera.depth_scale, shared,
                    claimed({i: v for i, (_, v) in masks.items()}, inst.gt_index, quiet.size[::-1]))
            mine = misfit(o["m"], c, o["m"]["px_mm"], limits)
            o["fit"] = {}
            for rule in rules:
                d, m = under(engine, meshes[inst.obj_id], c, rule, args, near, limits, sample)
                o["fit"][rule] = dict(declared=mine, other=misfit(m, d, m["px_mm"], limits))


def depth_rule(objects, c, bad):
    """The pixel rule all depth images of the scene follow, when it is clearly not the declared one, and its objects.

    Half a pixel in depth alone is too little for one object: a tilted surface changes by a few tenths of a mm. But
    every object shows the same shift, and an object whose mask is met to the pixel has the right pose.
    """
    mask, depth = c.rule
    other = next(((m, d) for m, d in RULES if m == mask and d != depth), None)
    if other is None:
        return None
    way = 1 if other[1] > depth else -1
    use = {k: (way * o["m"]["rule_shift"], o["m"]["rule_shift_sd"]) for k, o in objects.items()
           if k not in bad and finite(o["m"].get("rule_shift")) and o["m"].get("refit_gain") == 0 and o["m"].get("mask_differs", 1) <= EXACT}
    if not use:
        return None
    s, sd = np.array(list(use.values())).T
    w = 1 / (sd**2 + 0.1**2)
    mean, dev = float((w * s).sum() / w.sum()), float(w.sum() ** -0.5)
    if abs(mean - 1) > 0.35 or mean < SURE * dev:
        return None
    return other, sorted(use, key=order), mean, dev


def boxes_against(objects, rows):
    """Objects with a checked box that is right under the declared box rule."""
    wrong = Counter((r["im_id"], r["gt_index"]) for r in rows if r["severity"] == "error" and r["check_id"] == "C3" and r["field"].startswith("bbox"))
    return [key for key, o in objects.items() if wrong[key] < o.get("boxes", 0)]


def box_rule(rows, box_add):
    """True when every label error is a box whose width and height are both one step off the other way."""
    wanted = -1 if box_add else 1
    errors = [r for r in rows if r["severity"] == "error"]
    boxes = [r for r in errors if r["check_id"] == "C3" and r["field"].startswith("bbox")]
    return bool(boxes) and len(boxes) == len(errors) and all(
        r["measured"][:2] == r["expected"][:2] and [a - b for a, b in zip(r["measured"][2:], r["expected"][2:])] == [wanted] * 2 for r in boxes)


def judge(objects, rows, skips, c, limits=None, notes=()):
    """objects: {key: dict(m, reasons, metadata, rules)}. Pure decision step, used by tests and experiments alike."""
    per_object, geometry_bad, unsure, open_points = {}, {}, {}, Counter()
    rounded = [r for r in rows if r["severity"] == "error" and rounding(r)]
    rows = [r for r in rows if not (r["severity"] == "error" and rounding(r))]
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["im_id"], r["gt_index"])].append(r)
    boxes = box_rule(rows, c.bbox_add)
    box_against = boxes_against(objects, rows) if boxes else []
    boxes = boxes and not box_against
    for key, o in objects.items():
        bad = exceeded(o["m"], c, o["m"].get("px_mm", 0), limits)
        if bad:
            geometry_bad[key] = bad
        structure = [] if boxes else from_rows(by_key.pop(key, []))
        if not c.sample_seen and sampling(bad, o["m"]) and not (o["rules"] or structure or o["metadata"]):
            unsure[key] = bad
            geometry_bad.pop(key)
            bad = []
        per_object[key] = merge_object(structure, bad, o["metadata"])
    if not boxes:
        for key, rest in by_key.items():
            structure = from_rows(rest)
            if structure:
                per_object.setdefault(key, []).append(dict(cause="labels" if structure[0]["check"].startswith("C") else "input", evidence=structure))
    extra = []
    considered, against = shared_rules(objects, geometry_bad), {}
    for rule in considered:
        against[rule] = [key for key, o in objects.items() if rule in o.get("fit", {}) and contradicts(**o["fit"][rule])]
    free = [rule for rule in considered if not against[rule]]
    most = max((len(considered[rule]) for rule in free), default=0)
    shared = {rule for rule in free if len(considered[rule]) == most}
    explained = [key for key in geometry_bad if any(key in considered[rule] for rule in shared)]
    if considered and not shared:
        why = f"Another pixel rule would explain this, but {min(map(len, against.values()))} object(s) of this scene fit the declared rule and contradict it."
        for key in {k for hit in considered.values() for k in hit}:
            for i in per_object[key]:
                if i["cause"] in ("pose", "mask", "visible"):
                    i["hint"] = " ".join(filter(None, (i.get("hint"), why)))
    moved = depth_rule(objects, c, {*geometry_bad, *unsure})
    if moved and not shared:
        rule, hit, mean, dev = moved
        extra.append(dict(level="convention", scope="scene", cause="convention", title=TITLES["convention"], objects=hit, findings_merged=len(hit), fits=[rule_name(rule)], certain=len(hit) > 1,
                          evidence=[dict(layer="geometry", check="rule_shift", topic="convention", value=mean, limit=0.5, meaning=f"common shift of all depth images, 0 = declared rule, 1 = the other rule, deviation {dev:.2g}")],
                          hint="Masks fit the declared rule to the pixel, depth follows the other one. Set the profile that names this rule and run again."))
    if unsure:
        evidence = [e for bad in unsure.values() for e in bad]
        extra.append(dict(level="convention", scope="scene", cause="sampling", title=TITLES["sampling"], objects=sorted(unsure, key=order), evidence=evidence, findings_merged=len(evidence), certain=False,
                          hint="No object of this scene shows where this renderer takes its mask samples. Check one object whose pose is certain."))
    if shared:
        evidence = [e for key in explained for e in geometry_bad[key]]
        extra.append(dict(level="convention", scope="scene", cause="convention", title=TITLES["convention"], objects=sorted(explained, key=order),
                          evidence=evidence, findings_merged=len(evidence), fits=sorted(rule_name(r) for r in shared), certain=len(explained) > 1,
                          hint="Set the profile that names this rule and run again. " + ("One object alone cannot tell this from a real shift of half a pixel." if len(objects) == 1 else "Only one object speaks for it." if len(explained) == 1 else "No object that fits the declared rule contradicts it.")))
        for key in explained:
            per_object[key] = [i for i in per_object[key] if i["cause"] not in ("pose", "mask", "visible")]
    if boxes:
        hit = [r for r in rows if r["severity"] == "error"]
        extra.append(dict(level="convention", scope="scene", cause="box_convention", title=TITLES["box_convention"], objects=sorted({(r["im_id"], r["gt_index"]) for r in hit}, key=order),
                          evidence=from_rows(hit), findings_merged=len(hit), certain=len(hit) > 2, hint="Use the matching *-pixel-count profile, or the plain one."))
    incidents = extra + merge_scope({k: v for k, v in per_object.items() if v}, list(objects) or list(per_object))
    for r in rows:
        if r["check_id"] == "C2" and r["severity"] == "info" and r["measured"]["multi"]:
            incidents.append(dict(level="notice", scope="frame", cause="overlap", title="pixels owned by more than one visible mask", objects=[(r["im_id"], None)],
                                  evidence=[dict(layer="structure", check="C2", topic="visible", value=r["measured"]["multi"], limit="allowed by BOP within the tolerance", meaning="shared pixels")],
                                  findings_merged=1, hint="Use exclusive-segmentation when every pixel must have one owner."))
        elif r["severity"] == "warning":
            incidents.append(dict(level="notice", scope="frame", cause="quality", title=r["field"], objects=[(r["im_id"], r["gt_index"])],
                                  evidence=[dict(layer="structure", check=r["check_id"], topic="quality", value=r["measured"], limit=r["expected"], meaning=r["field"])], findings_merged=1))
    for r in rounded:
        incidents.append(dict(level="notice", scope="object", cause="rounding", title="pixel count differs by one or two edge pixels", objects=[(r["im_id"], r["gt_index"])],
                              evidence=[dict(layer="structure", check=r["check_id"], topic="labels", value=r["measured"], limit=r["expected"], meaning=r["field"])], findings_merged=1))
    rule_check = [dict(rule=rule_name(r), explains=sorted(considered[r], key=order), contradicted_by=sorted(against[r], key=order),
                       neutral=sorted((k for k, o in objects.items() if r in o.get("fit", {}) and k not in against[r]), key=order),
                       misfit=[dict(object=k, **objects[k]["fit"][r]) for k in sorted((k for k in objects if r in objects[k].get("fit", {})), key=order)]) for r in sorted(considered)]
    if box_against:
        rule_check.append(dict(rule="other box rule", explains=sorted({(r["im_id"], r["gt_index"]) for r in rows if r["severity"] == "error"}, key=order), contradicted_by=sorted(box_against, key=order), neutral=[], misfit=[]))
    decisions, lacking = {}, {}
    for key, o in objects.items():
        defect = any(i["level"] == "defect" and (key in i["objects"] or (key[0], None) in i["objects"] or (None, None) in i["objects"]) for i in incidents)
        moved = any(i["level"] == "convention" and key in i["objects"] for i in incidents)
        lacking[key] = missing_evidence(o["m"], o["reasons"])
        for i in lacking[key]:
            if i["code"] not in ("no_outline", "no_depth"):  # those are in reasons
                open_points[("geometry", "evidence", i["reason"])] += 1
        sideways = o["m"].get("finds_sideways_mm")
        sideways = sideways if finite(sideways) else 0  # missing_evidence has named it
        blind = sideways > BLIND_MM
        if blind:
            lacking[key].append(dict(code="blind", reason=f"position errors of {BLIND_MM:g} mm could stay hidden"))
        alone = o["m"].get("depth_finds_sideways_mm")
        hidden = o["m"].get("mask_hidden_share", 0)  # nobody sees these pixels, so an exporter has drawn them from some pose
        if finite(alone) and alone > BLIND_MM and hidden > UNSEEN and not blind:
            lacking[key].append(dict(code="mask_only", reason=f"{hidden:.0%} of the object mask is hidden and therefore computed, maybe from this same label. The visible depth alone could miss {BLIND_MM:g} mm"))
        decisions[key] = "REJECT" if defect else "REVIEW" if moved else "HOLD" if lacking[key] else "PASS"
        for part, why in o["reasons"].items():
            open_points[("geometry", part, why)] += 1
        if o["m"].get("free_directions"):
            open_points[("geometry", "pose", f"{o['m']['free_directions']} of 6 movement directions not fixed by the evidence (symmetry or small visible area)")] += 1
        if blind:
            open_points[("geometry", "pose", f"position errors of {BLIND_MM:g} mm could stay hidden, so this object is not judged")] += 1
        elif sideways > BLUNT_MM:
            open_points[("geometry", "pose", f"position errors below {BLUNT_MM:g} mm can stay hidden (few visible pixels, distance or depth noise)")] += 1
    for s in skips:
        if s["check_id"] not in ("C5", "C6", "C7"):
            open_points[("structure", s["check_id"], s["reason"])] += 1
    level = {i["level"] for i in incidents}
    status = "FAIL" if "defect" in level else "REVIEW" if "convention" in level else "INSUFFICIENT" if not objects or "HOLD" in decisions.values() else "PASS"
    return dict(status=status, decisions=decisions, missing_evidence=lacking, incidents=incidents, rule_check=rule_check,
                not_checked=[dict(layer=a, item=b, reason=w, objects=n) for (a, b, w), n in sorted(open_points.items())], notes=list(notes))


def inspect(scene: Path, models: Path | None, convention: str, backend="auto", near=1.0, limits=None):
    """Returns (report dict, audit). The audit holds input hashes and the raw structure findings."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown convention {convention}")
    c = CONVENTIONS[convention]
    engine, note = backends.select(backend)
    a = Audit(Path(scene), profile_for(c), None)
    objects, meshes, outside, border = {}, {}, set(), {}
    sample = lru_cache(None)(lambda: find_sample(engine, scene, models, near))
    if c.sampling_slack_px and models is not None:
        c = sampled(c, *sample())
    for f in frames(a, Path(models) if models is not None else None):
        cache, load = {}, f.load

        def once(kind, index=None, data=None, cache=cache, load=load):
            if (kind, index) not in cache:
                cache[kind, index] = load(kind, index, data)
            return cache[kind, index]

        f.load = once
        rgb, depth = checks.buffer(a, f, "rgb"), checks.buffer(a, f, "depth")
        checks.camera(a, f)
        if depth is not None and (depth == MAX_DEPTH).any():
            a.emit("C6", "saturation", dict(share=float((depth == MAX_DEPTH).mean())), "unsaturated samples", "warning")
        checks.geometry(a, f, depth, rgb)
        seen = [v for (kind, _), v in cache.items() if kind == "mask_visib" and v.shape == a.size[::-1]]
        shared = np.sum(seen, 0) > 1 if len(seen) > 1 else None
        for inst in f.instances:
            key = (f.im_id, inst.gt_index)
            o = objects[key] = dict(m={}, reasons={}, metadata=[], rules=None, boxes=0)
            if inst.info is not None:
                full, part = (cache.get((kind, inst.gt_index)) for kind in ("mask", "mask_visib"))
                ok = [x is not None and x.shape == a.size[::-1] and x.any() for x in (full, part)]
                inside = ok[0] and not (full[0].any() or full[-1].any() or full[:, 0].any() or full[:, -1].any())
                o["boxes"] = int(ok[1]) + int(bool(inside and inst.info["px_count_visib"]))
            if models is None:
                o["reasons"] = dict(outline="no CAD folder given", depth="no CAD folder given")
                continue
            path = Path(models) / f"obj_{inst.obj_id:06}.ply"
            try:
                if inst.t_m2c[2] <= 0 or not a.size:
                    raise ValueError("object behind the camera or no image size")
                if inst.obj_id not in meshes:
                    meshes[inst.obj_id] = a.mesh(path)
                mask, visible = (cache.get((kind, inst.gt_index)) for kind in ("mask", "mask_visib"))
                if any(x is not None and x.shape != a.size[::-1] for x in (mask, visible)):
                    raise ValueError("mask size differs from the image size")
                foreign = claimed({i.gt_index: cache.get(("mask_visib", i.gt_index)) for i in f.instances}, inst.gt_index, a.size[::-1])
                args = f.camera.K, inst.R_m2c, inst.t_m2c, a.size, mask, visible, depth, f.camera.depth_scale, shared, foreign
                o["m"], o["reasons"], canvas = look(engine, meshes[inst.obj_id], c, *args, near=near)
            except (OSError, ValueError, OverflowError) as exc:
                why = f"{path.name}: {'file missing' if isinstance(exc, FileNotFoundError) else exc}"
                o["reasons"] = dict(outline=why, depth=why)
                continue
            o["m"].update(smallest_found(o["m"], c, limits))
            cut = any(s["im_id"] == f.im_id and s["gt_index"] == inst.gt_index and s["reason"] == "offscreen extent unknown" for s in a.skips)
            o["metadata"] = beyond_border(inst.info, canvas, cut, c.sampling_slack_px, c.bbox_add)
            if cut and inst.info is not None and not o["metadata"]:
                border[key] = inst.info, dict(canvas, z=None), 0 if mask is None else int(mask.sum())
            bad = exceeded(o["m"], c, o["m"]["px_mm"], limits)
            if bad:
                o["rules"] = other_rules(engine, meshes[inst.obj_id], c, args, near, limits, bad, sample)
                outside.add(key)
    # One folder of CAD and one renderer: every mask that shows an outline has to meet its CAD before counts are compared to the pixel.
    met = [o["m"]["mask_differs"] <= EXACT for key, o in objects.items() if finite(o["m"].get("mask_differs")) and key not in outside]
    for key, (info, canvas, area) in border.items():
        objects[key]["metadata"] = counted_outside(info, canvas, area, bool(met) and all(met) and c.sample_seen and not c.sampling_slack_px)
    confront(engine, scene, c, objects, meshes, outside, near, limits, sample)
    report = judge(objects, a.rows, a.skips, c, limits)
    report["backend"] = dict(name=engine.name, note=note)
    report["convention"] = vars(c)
    report["measurements"] = {k: o["m"] for k, o in objects.items()}
    return report, a
