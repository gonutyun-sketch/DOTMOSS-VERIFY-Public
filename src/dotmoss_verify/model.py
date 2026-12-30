from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import io
import zlib
import numpy as np
from PIL import Image
from .mesh import load_ply


@dataclass(frozen=True)
class Profile:
    name: str
    delta_mm: int
    exclusive: bool = False
    required: tuple[str, ...] = ()
    pixel_offset: float = 0.0
    diagnostic: bool = False
    bbox_add: int = 0

    def projection(self, raw):
        result = np.array(raw, dtype=float, copy=True)
        result[:2, 2] += self.pixel_offset
        return result


PROFILES = {
    p.name: p
    for p in (
        Profile("bop-pbr-2020", 5),
        Profile("bop-blenderproc-default", 15),
        Profile("bop-real", 15),
        *(
            Profile(f"{centre}-{delta}mm", delta, pixel_offset=shift)
            for centre, shift in (("integer", 0.0), ("minus-half", -0.5))
            for delta in (5, 15)
        ),
        Profile("unconfirmed", 5, diagnostic=True),
        Profile("exclusive-segmentation", 0, True, ("mask", "mask_visib")),
        Profile(
            "bop-strict",
            5,
            False,
            ("mask", "mask_visib", "gt_info", "gt_coco", "models"),
        ),
        *(Profile(f"{centre}-{delta}mm-pixel-count",delta,pixel_offset=shift,bbox_add=1)
          for centre,shift in (("integer",0.0),("minus-half",-0.5)) for delta in (5,15)),
    )
}


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    depth_scale: float | None
    R_w2c: np.ndarray | None
    t_w2c: np.ndarray | None


@dataclass(frozen=True)
class InstanceRecord:
    gt_index: int
    obj_id: int
    R_m2c: np.ndarray
    t_m2c: np.ndarray
    info: dict | None


def verify_png(data: bytes) -> None:
    """A successful pixel decode does not check every CRC or require IEND."""
    offset = 8
    view = memoryview(data)
    while offset + 12 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        end = offset + 8 + size
        if end + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        if zlib.crc32(view[offset + 4:end]) != int.from_bytes(data[end:end + 4], "big"):
            raise ValueError("PNG chunk CRC mismatch")
        if data[offset + 4:offset + 8] == b"IEND":
            if size:
                raise ValueError("invalid PNG IEND")
            return
        offset = end + 4
    raise ValueError("missing PNG IEND")


@dataclass
class FrameRecord:
    scene: Path
    im_id: int
    camera: Camera
    instances: list[InstanceRecord]
    coco: list[dict] | None

    def image_path(self, kind: str, index: int | None = None) -> Path:
        stem = f"{self.im_id:06}" + ("" if index is None else f"_{index:06}")
        base = self.scene / kind / stem
        if kind == "rgb":
            for ext in (".jpg", ".jpeg"):
                if base.with_suffix(ext).is_file():
                    return base.with_suffix(ext)
        return base.with_suffix(".png")

    def load(self, kind: str, index: int | None = None, data: bytes | None = None) -> np.ndarray:
        if data is None:
            data = self.image_path(kind, index).read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > 16_777_216:
                raise ValueError("image exceeds 16 MP limit")
            if im.format == "PNG":
                verify_png(data)
            if kind == "rgb":
                if im.format not in ("JPEG", "PNG") or im.mode != "RGB":
                    raise ValueError("expected RGB JPEG/PNG")
                return np.asarray(im)
            if im.format != "PNG":
                raise ValueError("expected PNG")
            a = np.asarray(im)
            if kind == "depth":
                if a.dtype != np.uint16 or a.ndim != 2:
                    raise ValueError("expected uint16 depth PNG")
                return a
            if a.ndim != 2 or not (((a == 0) | (a == 1) | (a == 255)).all()):
                raise ValueError("expected binary mask (0/1/255)")
            return a != 0

    def load_depth_mm(self) -> np.ndarray:
        scale = self.camera.depth_scale
        if scale is None or scale <= 0:
            raise ValueError("depth_scale must be positive")
        return self.load("depth").astype(float) * scale


MESHES = {}  # sha256 of the file -> mesh


@dataclass
class Audit:
    scene: Path
    profile: Profile
    size: tuple[int, int] | None = None
    rows: list[dict] = field(default_factory=list)
    skips: list[dict] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)
    checked: dict[str, int] = field(default_factory=dict)
    im: int | None = None
    inst: InstanceRecord | None = None

    incomplete: bool = False
    applied: dict[str, set] = field(default_factory=dict)
    cad: Path | None = None
    near: float = 1.0
    visibility: bool = False
    model_catalog: dict | None = None
    cameras: dict = field(default_factory=dict)

    def unavailable(self, kind: str, detail: str) -> None:
        if kind in self.profile.required:
            self.emit("S1", detail, "missing", "required by " + self.profile.name)
        elif kind != "models" or self.cad is not None:
            self.incomplete = True

    @property
    def status(self) -> str:
        if self.profile.diagnostic:
            return "DIAGNOSTIC"
        if any(r["severity"] == "error" for r in self.rows):
            return "FAIL"
        return "INSUFFICIENT" if self.incomplete else "PASS"

    def coverage(self) -> dict:
        summary = {}
        for key in ["S1", "S2", "C1", "C2", "C3", "C4", "R1", "R2", "C5", "C6", "C7"]:
            done = self.applied.get(key, set())
            gaps = {
                (r["im_id"], r["gt_index"]) for r in self.skips if r["check_id"] == key
            }
            n = len(done | gaps)
            enabled = key not in ("C5", "C6", "C7") or (
                self.visibility if key == "C7" else self.cad is not None
            )

            def unit(target: tuple) -> str:
                return (
                    "scene"
                    if target[0] is None
                    else "frame"
                    if target[1] is None
                    else "instance"
                )

            units = {}
            for level in ("scene", "frame", "instance"):
                total = {t for t in done | gaps if unit(t) == level}
                if total:
                    units[level] = dict(
                        targets=len(total),
                        applied=len(total & done),
                        partial=len(total & done & gaps),
                        skipped=len(total - done),
                        skip_rate=len(total - done) / len(total),
                    )
            summary[key] = dict(
                enabled=enabled,
                by_level=units,
                targets=n,
                applied=len(done),
                partial=len(done & gaps),
                applied_rate=len(done) / n if n else None,
                warnings=sum(
                    r["check_id"] == key and r["severity"] == "warning"
                    for r in self.rows
                ),
                skipped=len(gaps - done),
                skip_rate=len(gaps - done) / n if n else None,
                complete_rate=len(done - gaps) / n if n else None,
                errors=sum(
                    r["check_id"] == key and r["severity"] == "error" for r in self.rows
                ),
            )
        return summary

    def fetch(self, path: Path) -> bytes:
        """Read a file once. The recorded hash belongs to exactly the bytes that are returned and decoded."""
        data = path.read_bytes()
        self.hashes[
            path.relative_to(self.scene).as_posix()
            if path.is_relative_to(self.scene)
            else "models/" + path.name
        ] = hashlib.sha256(data).hexdigest()
        return data

    def mesh(self, path: Path):
        """CAD file, parsed again only when its bytes are new to this process."""
        if path.stat().st_size > 128 * 1024**2:
            raise ValueError("PLY exceeds 128 MiB")
        data = self.fetch(path)
        key = self.hashes["models/" + path.name]
        if key not in MESHES:
            while MESHES and sum(len(m.faces) for m in MESHES.values()) > 2_000_000:
                del MESHES[next(iter(MESHES))]
            MESHES[key] = load_ply(path, data)
        return MESHES[key]

    def mark(self, check: str) -> None:
        self.applied.setdefault(check, set()).add(
            (self.im, self.inst.gt_index if self.inst else None)
        )
        self.checked[check] = self.checked.get(check, 0) + 1

    def location(self) -> dict:
        return dict(
            scene_id=self.scene.name,
            im_id=self.im,
            gt_index=self.inst.gt_index if self.inst else None,
            obj_id=self.inst.obj_id if self.inst else None,
        )

    def skip(self, check: str, reason: str) -> None:
        self.skips.append(dict(**self.location(), check_id=check, reason=reason))

    def emit(
        self,
        check: str,
        field: str,
        actual: object,
        expected: object,
        severity: str = "error",
    ) -> None:
        self.rows.append(
            dict(
                **self.location(),
                profile=self.profile.name,
                **({"diagnostic_only": True} if self.profile.diagnostic else {}),
                check_id=check,
                severity=severity,
                field=field,
                measured=actual,
                expected=expected,
            )
        )
