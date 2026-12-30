"""Strict BOP JSON input. Keep frames independent if a record is malformed."""

import json
import math
from decimal import Decimal, DecimalException
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
import numpy as np
from .model import Audit, Camera, InstanceRecord, FrameRecord


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def unique(pairs: list) -> dict:
    d = {}
    for key, value in pairs:
        require(key not in d, f"duplicate key {key}")
        d[key] = value
    return d


def integer_token(x):
    # Compare before binary64 rounding, including exponent notation.
    if type(x) is Decimal:
        require(x.is_finite() and x.copy_abs()<=2**53 and x==x.to_integral_value(),
                "expected exact integral numeric token")
        return int(x)
    if type(x) is float:
        require(math.isfinite(x) and abs(x)<=2**53 and x.is_integer(),"expected integer")
        return int(x)
    require(type(x) is int and abs(x)<=2**53,"expected integer")
    return x


def decode_number_fields(pairs):
    d=unique(pairs)
    for k,v in d.items():
        if k in ("px_count_all","px_count_valid","px_count_visib","obj_id","image_id","category_id") and type(v) is Decimal:
            d[k]=integer_token(v)
        elif k in ("bbox_obj","bbox_visib") and type(v) is list:
            d[k]=[integer_token(t) if type(t) is Decimal else t for t in v]
        elif type(v) is Decimal:
            d[k]=float(v)
        elif type(v) is list:
            d[k]=[float(t) if type(t) is Decimal else t for t in v]
    return d


def read(path: Path, a: Audit) -> dict:
    require(path.stat().st_size <= 64 * 1024**2, f"{path.name} exceeds 64 MiB")
    obj = json.loads(
        a.fetch(path).decode("utf-8-sig"),
        object_pairs_hook=decode_number_fields,
        parse_float=Decimal,
        parse_constant=lambda s: require(False, f"nonfinite {s}"),
    )
    require(isinstance(obj, dict), f"{path.name} expected object")
    return obj


def number(x: object) -> bool:
    return type(x) in (float, int) and math.isfinite(x)


def vector(d: dict, key: str, n: int) -> np.ndarray:
    v = d.get(key)
    require(
        isinstance(v, list) and len(v) == n and all(map(number, v)),
        f"{key} expected {n} finite numbers",
    )
    return np.array(v, float).reshape((3, 3) if n == 9 else (3,))


def parse_info(d: dict) -> None:
    require(isinstance(d, dict), "expected instance info object")
    for k in ("bbox_visib", "bbox_obj"):
        b = d.get(k)
        if isinstance(b,list):
            b = d[k] = [integer_token(t) for t in b]
        require(
            isinstance(b, list) and len(b) == 4 and all(type(t) is int for t in b),
            f"{k} expected four integers",
        )
    for k in ("px_count_all", "px_count_visib", "px_count_valid"):
        require(
            0 <= integer_token(d.get(k)) <= 2**53,
            f"{k} expected nonnegative integer",
        )
    require(number(d.get("visib_fract")), "visib_fract expected finite number")


def coco_groups(data: dict) -> dict[int, list]:
    out = defaultdict(list)
    require(isinstance(data.get("annotations"), list), "expected annotations list")
    for i, ann in enumerate(data["annotations"]):
        require(
            isinstance(ann, dict)
            and all(type(ann.get(k)) is int for k in ("image_id", "category_id"))
            and number(ann.get("area"))
            and isinstance(ann.get("bbox"), list)
            and len(ann["bbox"]) == 4
            and all(map(number, ann["bbox"])),
            f"invalid annotation {i}",
        )
        out[ann["image_id"]].append(ann)
    return out


INVALID = (DecimalException,OSError, ValueError, OverflowError, RecursionError)


def frames(a: Audit, models_dir: Path | None = None) -> Iterator[FrameRecord]:
    files = {}
    models = (models_dir or a.cad or a.scene.parent.parent / "models") / "models_info.json"
    a.mark("S1")
    for key in ("gt", "camera", "gt_info", "gt_coco", "models"):
        path = models if key == "models" else a.scene / f"scene_{key}.json"
        if key not in ("gt", "camera") and not path.exists():
            a.unavailable(key, path.name)
            if key != "models" or a.cad or key in a.profile.required:
                a.skip("S1", path.name + " absent")
            continue
        try:
            d = read(path, a)
            if key == "gt_coco":
                files[key] = coco_groups(d)
            else:
                require(
                    all(
                        k.isascii() and k.isdigit() and len(k) <= 9 and str(int(k)) == k
                        for k in d
                    ),
                    "expected canonical nonnegative integer keys",
                )
                files[key] = d
        except INVALID as exc:
            a.emit("S1", path.name, str(exc), "readable BOP object")
    if "gt" not in files or "camera" not in files:
        a.skip("frame", "required scene JSON unavailable")
        return
    gt = files["gt"]
    inventory(a, gt)
    if "gt_coco" in files:
        unknown = sorted(i for i in files["gt_coco"] if str(i) not in gt)
        if unknown:
            a.emit("S1", "scene_gt_coco.json image_id", unknown, "present in scene_gt")
    if not gt:
        a.emit("S1", "scene_gt.json", 0, "at least one frame")
    for name in ("camera", "gt_info"):
        if name in files and gt.keys() != files[name].keys():
            a.emit(
                "S1",
                f"scene_{name}.json keys",
                sorted(gt.keys() ^ files[name].keys()),
                "no differing IDs",
            )
    for key in sorted(gt, key=int):
        a.im, a.inst = int(key), None
        a.mark("S1")
        if "gt_coco" not in files:
            a.skip("C3", "no COCO annotations")
        try:
            c = files["camera"].get(key)
            require(isinstance(c, dict), "scene_camera expected frame object")
            scale = c.get("depth_scale")
            require(
                scale is None or number(scale), "depth_scale expected finite number"
            )
            cam = Camera(
                vector(c, "cam_K", 9),
                scale,
                vector(c, "cam_R_w2c", 9) if "cam_R_w2c" in c else None,
                vector(c, "cam_t_w2c", 3) if "cam_t_w2c" in c else None,
            )
            require(isinstance(gt[key], list), "scene_gt expected list")
            infos = files.get("gt_info", {}).get(key)
            if key in files.get("gt_info", {}) and (
                not isinstance(infos, list) or len(infos) != len(gt[key])
            ):
                a.emit(
                    "S1",
                    "scene_gt_info.json length",
                    len(infos) if isinstance(infos, list) else "non-list",
                    len(gt[key]),
                )
                infos = None
            records = []
            for i, item in enumerate(gt[key]):
                try:
                    require(
                        isinstance(item, dict)
                        and type(item.get("obj_id")) is int
                        and item["obj_id"] > 0,
                        "expected positive obj_id",
                    )
                    if "models" in files and str(item["obj_id"]) not in files["models"]:
                        a.emit(
                            "S1",
                            f"scene_gt[{i}].obj_id",
                            item["obj_id"],
                            "listed in models_info.json",
                        )
                    info = infos[i] if infos else None
                    if infos is not None:
                        try:
                            parse_info(info)
                        except INVALID as exc:
                            # One broken entry says nothing about the pose or the other objects.
                            a.emit("S1", f"scene_gt_info[{i}]", str(exc), "valid instance info")
                            a.rows[-1]["gt_index"], info = i, None
                    records.append(
                        InstanceRecord(
                            i,
                            item["obj_id"],
                            vector(item, "cam_R_m2c", 9),
                            vector(item, "cam_t_m2c", 3),
                            info,
                        )
                    )
                except INVALID as exc:
                    raise ValueError(f"GTID {i}: {exc}") from exc
            yield FrameRecord(
                a.scene,
                a.im,
                cam,
                records,
                files["gt_coco"].get(a.im, []) if "gt_coco" in files else None,
            )
        except INVALID as exc:
            a.emit("S1", "frame schema", str(exc), "valid BOP frame")
            a.skip("frame", "schema failure")
            for rule in ["S2", "C2", "C3", "R1"]:
                a.skip(rule, "frame schema failure")
            if isinstance(gt[key], list):
                for idx in range(len(gt[key])):
                    for rule in (
                        ["S2", "C1", "C3", "C4", "R2"]
                        + (["C5", "C6"] if a.cad else [])
                        + (["C7"] if a.visibility else [])
                    ):
                        a.skips.append(
                            dict(
                                **(a.location() | {"gt_index": idx}),
                                check_id=rule,
                                reason="frame schema failure",
                            )
                        )
    a.im, a.inst = None, None


def inventory(a: Audit, gt: dict) -> None:
    """Reverse lookup detects files surviving a JSON deletion."""
    import re

    for kind in ("rgb", "depth", "mask", "mask_visib"):
        folder = a.scene / kind
        if not folder.is_dir():
            continue
        seen = set()
        mask = kind.startswith("mask")
        for file in sorted(folder.iterdir()):
            if not file.is_file() or file.name.startswith("."):
                continue
            name = f"{kind}/{file.name}"
            match = re.fullmatch(r"([0-9]{6,9})(?:_([0-9]{6,9}))?", file.stem)
            if (
                not match
                or bool(match[2]) != mask
                or file.suffix
                not in ((".jpg", ".jpeg", ".png") if kind == "rgb" else (".png",))
            ):
                a.emit("S1", name, "unexpected filename", "canonical BOP image")
                continue
            key = str(int(match[1]))
            idx = int(match[2]) if mask else None
            canonical = f"{int(key):06}" + (f"_{idx:06}" if mask else "")
            if key not in gt:
                a.emit("S1", name, "orphan frame", "image ID in scene_gt")
            elif mask and isinstance(gt[key], list) and idx >= len(gt[key]):
                a.emit("S1", name, "orphan mask", "GTID in scene_gt")
            elif (key, idx) in seen or file.stem != canonical:
                a.emit(
                    "S1", name, "duplicate or noncanonical", "one file per GT target"
                )
            seen.add((key, idx))
