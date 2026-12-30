"""Result pages for people: one self-contained HTML file per scene and one for a batch. No scripts, no network."""

import base64
import html
import io
import json
from collections import Counter
from pathlib import Path

STATUS = {
    "PASS": ("#1a7f37", "Everything that could be checked agrees."),
    "FAIL": ("#c62828", "At least one label error. Start with the incidents."),
    "REVIEW": ("#9a6700", "The data seems to follow another convention than the declared one. Check the declaration first."),
    "INSUFFICIENT": ("#57606a", "No error found, but some objects could not be judged. That is not a confirmation."),
    "ERROR": ("#8250df", "The scene could not be checked. It counts neither as right nor as wrong."),
}
DECISION = {
    "REJECT": "a label error was found",
    "REVIEW": "another convention would explain the difference",
    "HOLD": "not enough evidence, neither right nor wrong. An error on this object is not found",
    "PASS": "all required values were measured and fit",
}
ADVICE = {
    "pose": "Compare pose, unit and camera matrix with the renderer. Make sure that the CAD is the file that was rendered.",
    "mask": "Look for a mask of another image or object, a mask that was dilated or cut, or faces missing in the mask renderer.",
    "visible": "Check whether the visible mask leaves out the object in front, and which visibility tolerance the exporter uses.",
    "labels": "Write scene_gt_info.json again from the masks. It is often left over from an older export.",
    "metadata": "Check how the exporter counts the part of an object outside the image.",
    "convention": "Do not change the data yet. Read in the documentation of your generator where pixel centres lie, then declare that rule.",
    "box_convention": "Declare the profile with -pixel-count, or the one without it.",
    "input": "Repair the file named in the evidence, then check again.",
}
WARNING = "For rendered (synthetic) data only. On images of a real depth sensor nearly every correct label is reported as wrong."
CSS = """body{font:15px/1.5 system-ui,sans-serif;max-width:1080px;margin:24px auto;padding:0 16px;color:#1f2328;background:#fff}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #d0d7de;padding:5px 8px;text-align:left;vertical-align:top}
.n{text-align:right}.s{color:#fff;border-radius:4px;padding:1px 8px;font-weight:600;white-space:nowrap}.w{border-left:4px solid #9a6700;background:#fff8e1;padding:8px 12px}
.i{border:1px solid #d0d7de;border-radius:6px;padding:10px 14px;margin:12px 0}small{color:#57606a}img{max-width:100%}a{color:#0969da}"""


def esc(v):
    return html.escape(str(v), quote=True)


def badge(status):
    return f'<span class="s" style="background:{STATUS[status][0]}">{status}</span>'


def short(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    text = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
    return text if len(text) <= 120 else text[:117] + "..."


def table(head, rows):
    """head: names, a leading # marks a number column. Cells are HTML already."""
    cls = [' class="n"' if h.startswith("#") else "" for h in head]
    line = lambda tag, cells: "<tr>" + "".join(f"<{tag}{c}>{x}</{tag}>" for c, x in zip(cls, cells)) + "</tr>"
    return "<table>" + line("th", [esc(h.lstrip("#")) for h in head]) + "".join(line("td", r) for r in rows) + "</table>"


def shell(title, body):
    return f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n'


def place(i):
    first = i["objects"][0] if i["objects"] else {}
    if i["scope"] == "scene":
        return f"whole scene, {len(i['objects'])} objects"
    if first.get("image") is None:
        return "scene files"
    return f"image {first['image']}" + ("" if first.get("object") is None else f", object {first['object']}")


def scene_page(doc, name="scene", pictures=None, most=200):
    """Page of one report.json document."""
    n = Counter(o["decision"] for o in doc["objects"])
    alerts = [i for i in doc["incidents"] if i["level"] != "notice"]
    out = [f"<h1>{esc(name)} {badge(doc['status'])}</h1><p>{STATUS[doc['status']][1]}</p>", f'<p class="w">{WARNING}</p>',
           f"<p>Declared convention: <b>{esc(doc['convention']['name'])}</b></p>", "<h2>Objects</h2>",
           table(["Decision", "#Objects", "Meaning"], [[k, n[k], v] for k, v in DECISION.items()]), f"<h2>Incidents: {len(alerts)}</h2>"]
    if not alerts:
        out.append("<p>None.</p>")
    for k, i in enumerate(alerts[:most]):
        rows = [[esc(e["meaning"]), esc(short(e["value"])), esc(short(e["limit"]))] for e in i["evidence"][:6]]
        more = f"<small>and {len(i['evidence']) - 6} more findings with the same cause</small>" if len(i["evidence"]) > 6 else ""
        picture = f'<p><img alt="CAD outline and stored mask outline" src="{pictures[k]}"><br><small>Magenta: CAD at the stored pose. Blue: stored object mask.</small></p>' if pictures and k in pictures else ""
        out.append(f'<div class="i"><b>{esc(place(i))}: {esc(i["title"])}</b><p><b>What to do:</b> {ADVICE.get(i["cause"], "")}</p>'
                   + (f"<p>{esc(i['hint'])}</p>" if i.get("hint") else "") + picture + table(["Evidence", "Measured", "Limit or expected"], rows) + more + "</div>")
    if len(alerts) > most:
        out.append(f"<p>{len(alerts) - most} more in report.json.</p>")
    held = Counter("; ".join(e["reason"] for e in o["missing_evidence"]) for o in doc["objects"] if o["decision"] == "HOLD")
    if held:
        out += ["<h2>Not judged (HOLD)</h2>", table(["Reason", "#Objects"], [[esc(r), c] for r, c in held.most_common(30)])]
    if doc["not_checked"]:
        out += ["<h2>Not checked</h2>", table(["Item", "Reason", "#Times"], [[esc(x["item"]), esc(x["reason"]), x["objects"]] for x in doc["not_checked"][:30]])]
    return shell(f"{name}: {doc['status']}", "\n".join(out))


def batch_page(name, rows, waiting, settings):
    """rows: dicts of batch.digest or failed scenes, worst first."""
    n, objects, causes = Counter(r["status"] for r in rows), Counter(), {}
    for r in rows:
        objects.update(r["objects"])
        for cause, (title, count) in r["causes"].items():
            c = causes.setdefault(cause, [title, 0, 0])
            c[1] += count
            c[2] += 1
    out = [f"<h1>{esc(name)}</h1>", f'<p class="w">{WARNING}</p>', f"<p>{len(rows)} scenes checked" + (f", <b>{waiting} not checked yet</b>. Run the same command again to continue." if waiting else ".") + f" Declared convention: <b>{esc(settings['convention'])}</b></p>",
           "<h2>Scenes</h2>", table(["Status", "#Scenes", "Meaning"], [[badge(k), n[k], v[1]] for k, v in STATUS.items() if n[k]]),
           "<h2>Objects</h2>", table(["Decision", "#Objects", "Meaning"], [[k, objects[k], v] for k, v in DECISION.items()])]
    if causes:
        order = sorted(causes.items(), key=lambda kv: -kv[1][1])
        out += ["<h2>What to repair first</h2>", table(["Problem", "#Objects or files", "#Scenes", "What to do"], [[esc(t), c, s, ADVICE.get(k, "")] for k, (t, c, s) in order])]
    out += ["<h2>Every scene</h2>"]
    lines = []
    for r in rows:
        link = f'<a href="scenes/{esc(r["scene"])}/report.html">{esc(r["scene"])}</a>' if r["status"] != "ERROR" else f"{esc(r['scene'])}<br><small>{esc(r['error'])}</small>"
        lines.append([badge(r["status"]), link, *(r["objects"].get(k, 0) for k in DECISION), f"{r['seconds']:.1f}"])
    out.append(table(["Status", "Scene", *("#" + k for k in DECISION), "#Seconds"], lines))
    return shell(name, "\n".join(out))


def draw(scene, models, doc, most=20):
    """{incident number: data URI} with the stored mask and the CAD outline over the photo, for the first incidents that name one object."""
    import numpy as np
    from PIL import Image
    from ..mesh import load_ply
    from . import backends, geometry
    from .convention import shifted

    gt, cam = (json.loads((Path(scene) / f"scene_{n}.json").read_text(encoding="utf-8-sig")) for n in ("gt", "camera"))
    backend, out, meshes = backends.select("auto")[0], {}, {}
    for k, i in enumerate([i for i in doc["incidents"] if i["level"] != "notice"]):
        key = next((o for o in i["objects"] if o["object"] is not None), None)
        if len(out) >= most or key is None or models is None:
            continue
        try:
            im, index = str(key["image"]), key["object"]
            g, stem = gt[im][index], f"{int(im):06d}"
            photo = next((Path(scene) / k2 / (stem + s) for k2 in ("rgb", "gray") for s in (".png", ".jpg", ".jpeg") if (Path(scene) / k2 / (stem + s)).exists()), None)
            if photo is None:
                continue
            a = np.array(Image.open(photo).convert("RGB"))
            size, lines = a.shape[1::-1], []
            mask = Path(scene) / "mask" / f"{stem}_{index:06d}.png"
            if mask.exists():
                lines.append((np.array(Image.open(mask)) > 0, (40, 120, 255)))
            if g["obj_id"] not in meshes:
                meshes[g["obj_id"]] = load_ply(Path(models) / f"obj_{g['obj_id']:06d}.ply")
            K = shifted(cam[im]["cam_K"] if len(cam[im]["cam_K"]) == 3 else np.reshape(cam[im]["cam_K"], (3, 3)), doc["convention"]["mask_offset"])
            z = backend.depth(meshes[g["obj_id"]], K, np.reshape(g["cam_R_m2c"], (3, 3)), np.array(g["cam_t_m2c"], float), size)[0]
            lines.append((z > 0, (230, 0, 170)))
            y, x = np.nonzero(np.logical_or.reduce([m for m, _ in lines]))
            if not len(y):
                continue
            pad = 12 + max(np.ptp(y), np.ptp(x)) // 8
            box = max(0, x.min() - pad), max(0, y.min() - pad), min(size[0], x.max() + pad), min(size[1], y.max() + pad)
            factor = max(1, min(6, 480 // max(1, box[2] - box[0], box[3] - box[1])))
            big = np.array(Image.fromarray(a).crop(box).resize(((box[2] - box[0]) * factor, (box[3] - box[1]) * factor), Image.Resampling.NEAREST))
            for m, colour in lines:
                part = np.repeat(np.repeat(m[box[1]:box[3], box[0]:box[2]], factor, 0), factor, 1)
                big[geometry.outline(part)] = colour
            buffer = io.BytesIO()
            Image.fromarray(big).save(buffer, "PNG", optimize=True)
            out[k] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            continue  # a picture is a help for the reader. Without it the numbers still stand
    return out
