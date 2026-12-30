"""`dotmoss-verify inspect`: structure, geometry and convention checks in one report."""

import hashlib
import json
import math
from pathlib import Path
from .. import privacy
from . import view
from .convention import CONVENTIONS
from .engine import inspect
from .incidents import LIMITS

EXIT = {"PASS": 0, "FAIL": 1, "INSUFFICIENT": 3, "REVIEW": 5}


def add_parser(sub):
    p = sub.add_parser(
        "inspect",
        help="check one scene: one incident per likely error, with evidence and open points",
    )
    p.add_argument("scene", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--convention", required=True, choices=CONVENTIONS, help="how the data was written, never guessed")
    p.add_argument("--models", type=Path, help="folder with obj_NNNNNN.ply in mm, enables the geometry layer")
    p.add_argument("--backend", choices=("auto", "cpu", "embree"), default="auto", help="auto uses embreex when installed, otherwise the built-in rasterizer")
    p.add_argument("--near-mm", type=float, default=1.0)
    p.add_argument("--pictures", action="store_true", help="add outline pictures to report.html. The page then contains parts of your images")


def name(key):
    im, index = key
    return dict(image=im, object=index)


def plain(v):
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return round(v, 6) if math.isfinite(v) else None  # JSON has no NaN. missing_evidence names the value
    return v


def document(report):
    """JSON form. Objects are named by image and list position, as in scene_gt.json."""
    out = dict(report)
    out["incidents"] = [dict(i, objects=[name(k) for k in i["objects"]]) for i in report["incidents"]]
    out["objects"] = [
        dict(**name(k), decision=d, missing_evidence=report["missing_evidence"][k], measurements=report["measurements"][k]) for k, d in report["decisions"].items()
    ]
    out["rule_check"] = [dict(r, **{k: [name(x) for x in r[k]] for k in ("explains", "contradicted_by", "neutral")}, misfit=[dict(x, object=name(x["object"])) for x in r["misfit"]]) for r in report["rule_check"]]
    del out["decisions"], out["measurements"], out["missing_evidence"]
    return plain(out)


def where(i):
    if i["scope"] == "scene":
        return f"whole scene, {len(i['objects'])} objects"
    im, index = i["objects"][0]
    if i["scope"] == "frame" or index is None:
        return f"image {im}" if im is not None else "scene files"
    return f"image {im} object {index}"


def short(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(map(short, v)) + "]"
    return str(v)


def summary(report, lines=40):
    n = {k: list(report["decisions"].values()).count(k) for k in ("REJECT", "REVIEW", "HOLD", "PASS")}
    raw = sum(i["findings_merged"] for i in report["incidents"] if i["level"] != "notice")
    alerts = [i for i in report["incidents"] if i["level"] != "notice"]
    text = [
        f"{report['status']}  objects: " + " ".join(f"{k}={v}" for k, v in n.items()),
        f"convention {report['convention']['name']}, backend {report['backend']['name']} ({report['backend']['note']})",
        f"{len(alerts)} incidents from {raw} findings",
    ]
    for i in alerts[:lines]:
        text.append(f"- [{i['level']}] {where(i)}: {i['title']}")
        for e in i["evidence"][:3]:
            word = "limit" if e["layer"] == "geometry" else "expected"
            text.append(f"    {e['check']}: {e['meaning']} = {short(e['value'])}, {word} {short(e['limit'])}")
        if len(i["evidence"]) > 3:
            text.append(f"    and {len(i['evidence']) - 3} more findings with the same cause")
        if i.get("fits"):
            text.append("    fits: " + ", ".join(i["fits"]))
        if i.get("hint"):
            text.append("    " + i["hint"])
    if len(alerts) > lines:
        text.append(f"... {len(alerts) - lines} more in report.json")
    held = [k for k, d in report["decisions"].items() if d == "HOLD"]
    if held:
        text.append("Not judged (HOLD):")
        text += [f"- image {k[0]} object {k[1]}: " + "; ".join(i["reason"] for i in report["missing_evidence"][k]) for k in held[:lines]]
        if len(held) > lines:
            text.append(f"- ... {len(held) - lines} more in report.json")
    if report["not_checked"]:
        text.append("Not checked:")
        text += [f"- {n['item']}: {n['reason']} ({n['objects']}x)" for n in report["not_checked"][:15]]
        if len(report["not_checked"]) > 15:
            text.append(f"- ... {len(report['not_checked']) - 15} more in report.json")
    text.append("Note: " + view.WARNING)
    return "\n".join(text) + "\n"


def run(args, environment):
    if args.out.resolve().is_relative_to(args.scene.resolve()):
        raise ValueError("write results outside the input scene")
    if not args.scene.is_dir():
        raise ValueError("scene directory does not exist")
    if args.models and not args.models.is_dir():
        raise ValueError("model folder does not exist")
    if not 1e-6 <= args.near_mm <= 1e9:
        raise ValueError("invalid near plane")
    report, audit = inspect(args.scene, args.models, args.convention, args.backend, args.near_mm)
    args.out.mkdir(parents=True, exist_ok=False)
    doc = document(report)
    doc["limits"] = LIMITS
    doc["inputs_sha256"] = audit.hashes
    folders = privacy.names(args.scene, args.models, args.out)
    doc = privacy.clean(doc, folders)
    data = (json.dumps(doc, indent=1, allow_nan=False) + "\n").encode()
    (args.out / "report.json").write_bytes(data)
    text = privacy.clean(summary(report), folders)
    (args.out / "summary.txt").write_bytes(text.encode())
    page = view.scene_page(json.loads(data), args.scene.resolve().name, view.draw(args.scene, args.models, json.loads(data)) if args.pictures else None)
    (args.out / "report.html").write_bytes(page.encode())
    manifest = dict(env=environment, report_sha256=hashlib.sha256(data).hexdigest(), status=report["status"])
    (args.out / "manifest.json").write_bytes((json.dumps(manifest, indent=1) + "\n").encode())
    print(text, end="")
    return EXIT[report["status"]]
