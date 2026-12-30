import argparse
from dataclasses import replace
from collections import Counter
import hashlib
import json
import platform
from pathlib import Path
import sys
import subprocess
import numpy as np
import PIL
from . import __version__
from .candidate import RULE, assess
from . import privacy
from .hybrid import batch, command, view
from .model import Audit, PROFILES
from .checks import run
from .toy import generate


def revision() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        pillow=PIL.__version__,
        backend="cpu",
        version=__version__,
        git=revision(),
        source_sha256=hashlib.sha256(
            b"".join(
                p.read_bytes().replace(b"\r\n", b"\n")
                for p in sorted(Path(__file__).parent.rglob("*.py"))
            )
        ).hexdigest(),
    )


def encode(x: object) -> str:
    if isinstance(x, dict):
        return (
            "{" + ",".join(json.dumps(k) + ":" + encode(x[k]) for k in sorted(x)) + "}"
        )
    if isinstance(x, (list, tuple)):
        return "[" + ",".join(map(encode, x)) + "]"
    if type(x) is float:
        return format(x, ".6f")
    return json.dumps(x, allow_nan=False)


def results(a: Audit) -> bytes:
    keys = ("im_id", "gt_index", "check_id", "field")
    rows = sorted(
        a.rows, key=lambda row: tuple(-1 if row[k] is None else row[k] for k in keys)
    )

    def serialize(row):
        if row["check_id"] in ("C5", "C6", "C7"):
            return json.dumps(
                row, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        return encode(row)

    return "".join(serialize(row) + "\n" for row in rows).encode()


def main() -> int:
    parser = argparse.ArgumentParser(prog="dotmoss-verify", description="Checks labels, masks, depth and CAD of synthetic BOP scenes against each other.", epilog=view.WARNING)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("env")
    toy = sub.add_parser("toy")
    toy.add_argument("scene", type=Path)
    toy.add_argument("--fault", choices=["clean", "B5", "B11", "B15"], default="clean")
    toy.add_argument("--frames", type=int, default=1)
    toy.add_argument("--width", type=int, default=160)
    check = sub.add_parser("check")
    check.add_argument("scene", type=Path)
    check.add_argument("--out", required=True, type=Path)
    check.add_argument("--profile", choices=PROFILES)
    check.add_argument(
        "--diagnostic",
        action="store_true",
        help="Unconfirmed conventions. Record severities without a verdict.",
    )
    check.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    check.add_argument(
        "--models", type=Path, help="enable C5/C6 using obj_NNNNNN.ply in mm"
    )
    check.add_argument("--near-mm", type=float, default=1.0)
    check.add_argument(
        "--visibility",
        action="store_true",
        help="C7 BOP19 visibility (requires --models)",
    )
    check.add_argument(
        "--candidate",
        action="store_true",
        help="also write candidate.json, the stricter experimental C5/C6 rule "
        "(requires --models). Status and exit code stay unchanged.",
    )
    command.add_parser(sub)
    batch.add_parser(sub)
    args = parser.parse_args()
    try:
        if args.action == "inspect":
            return command.run(args, environment())
        if args.action == "batch":
            return batch.run(args, environment())
        if args.action == "env":
            print(json.dumps(environment()))
            return 0
        if args.action == "toy":
            generate(args.scene, args.frames, args.fault, args.width)
            return 0
        if not args.scene.is_dir():
            parser.error("scene directory does not exist")
        if args.size and min(args.size) <= 0:
            parser.error("expected positive image dimensions")
        if not args.profile:
            print(
                "Convention not inferred. CAD comparisons are diagnostic only.",
                file=sys.stderr,
            )
        if not 1e-6 <= args.near_mm <= 1e9:
            parser.error("invalid near plane")
        if args.visibility and (
            args.models is None or args.profile == "exclusive-segmentation"
        ):
            parser.error("--visibility needs --models and a BOP profile")
        if args.candidate and args.models is None:
            parser.error("--candidate needs --models")
        scene = args.scene.resolve()
        if args.out.resolve().is_relative_to(scene):
            parser.error("write results outside the input scene")
        args.out.mkdir(parents=True, exist_ok=False)
        profile = PROFILES[
            args.profile or ("unconfirmed" if args.models else "bop-pbr-2020")
        ]
        if args.diagnostic:
            profile = replace(profile, diagnostic=True)
        audit = run(
            Audit(
                scene,
                profile,
                tuple(args.size) if args.size else None,
                cad=args.models,
                near=args.near_mm,
                visibility=args.visibility,
            )
        )
        folders = privacy.names(args.scene, args.models, args.out)
        audit.rows, audit.skips = privacy.clean(audit.rows, folders), privacy.clean(audit.skips, folders)
        data = results(audit)
        (args.out / "findings.jsonl").write_bytes(data)
        errors = sum(r["severity"] == "error" for r in audit.rows)
        config = dict(
            profile=vars(audit.profile),
            cad=bool(args.models),
            visibility=args.visibility,
            near_mm=args.near_mm,
            assumed=args.profile is None,
            size=args.size,
        )
        manifest = dict(
            env=environment(),
            config=config,
            seed=42,
            dataset=scene.parent.parent.name,
            split=scene.parent.name,
            scene=scene.name,
            command=[Path(x).name if Path(x).is_absolute() else x for x in sys.argv[1:]],
            resolution=audit.size,
            cameras=audit.cameras,
            errors=errors,
            diagnostic_only=profile.diagnostic,
            status=audit.status,
            coverage=audit.coverage(),
            skips=audit.skips,
            inputs=audit.hashes,
            findings=Counter(r["check_id"] for r in audit.rows),
            input_sha256=hashlib.sha256(encode(audit.hashes).encode()).hexdigest(),
            config_sha256=hashlib.sha256(encode(config).encode()).hexdigest(),
            output_sha256=hashlib.sha256(data).hexdigest(),
        )
        (args.out / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf8", newline="\n"
        )
        print(
            f"{audit.status} errors={errors} skips={len(audit.skips)} findings={len(audit.rows)}"
        )
        if audit.status == "INSUFFICIENT":
            reasons = dict.fromkeys(f"{s['check_id']} {s['reason']}" for s in audit.skips)
            print("not fully checked: " + "; ".join(list(reasons)[:5]), file=sys.stderr)
        if args.candidate:
            objects = assess(audit)
            count = Counter(o["decision"] for o in objects)
            (args.out / "candidate.json").write_text(
                json.dumps(
                    dict(experimental=True, rule=RULE, summary=count, objects=objects),
                    indent=2,
                )
                + "\n",
                encoding="utf8",
                newline="\n",
            )
            print(
                "candidate (experimental) "
                + " ".join(f"{k}={count[k]}" for k in ("REJECT", "HOLD", "PASS"))
            )
        return {"PASS": 0, "FAIL": 1, "INSUFFICIENT": 3, "DIAGNOSTIC": 4}[audit.status]
    except (OSError, ValueError) as exc:
        parser.error(privacy.clean(str(exc), privacy.names(*(getattr(args, k, None) for k in ("scene", "root", "models", "out")))))


if __name__ == "__main__":
    sys.exit(main())
