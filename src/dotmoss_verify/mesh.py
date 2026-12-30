"""Bounded triangle PLY reader for BOP. Positions and translations are mm."""

from dataclasses import dataclass
from pathlib import Path
import io
import struct
import numpy as np


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray


FORMATS = dict(
    char="b",
    uchar="B",
    short="h",
    ushort="H",
    int="i",
    uint="I",
    float="f",
    double="d",
    int8="b",
    uint8="B",
    int16="h",
    uint16="H",
    int32="i",
    uint32="I",
    float32="f",
    float64="d",
)


def at_once(f, kind, cols, face, nv, nf, indices, prefix) -> Mesh | None:
    """The same reading without a Python loop. None when any rule of the slow path could be broken."""
    try:
        if kind == "ascii":
            lines = f.read().split(b"\n")[: nv + nf]
            if len(lines) < nv + nf or not all(lines) or max(map(len, lines)) >= 4096:
                return None
            xyz = np.loadtxt(lines[:nv], comments=None, ndmin=2)
            faces = np.loadtxt(lines[nv:], comments=None, ndmin=2, dtype=np.int64)
            if xyz.shape != (nv, len(cols)) or faces.shape != (nf, 4):
                return None
            xyz, count, ids = xyz[:, indices], faces[:, 0], faces[:, 1:]
        else:
            vertex = np.dtype([(f"c{i}", prefix + code) for i, (_, code) in enumerate(cols)])
            row = np.dtype([("n", prefix + face[0]), ("v", prefix + face[1], 3)])
            data = f.read(nv * vertex.itemsize + nf * row.itemsize)
            if len(data) != nv * vertex.itemsize + nf * row.itemsize:
                return None
            v = np.frombuffer(data, vertex, nv)
            t = np.frombuffer(data, row, nf, nv * vertex.itemsize)
            xyz, count, ids = np.stack([v[f"c{i}"].astype(float) for i in indices], 1), t["n"], t["v"].astype(np.int64)
    except (ValueError, OverflowError):
        return None
    if not np.isfinite(xyz).all() or (count != 3).any() or ids.min() < 0 or ids.max() >= nv:
        return None
    return Mesh(xyz.copy(), ids.astype(np.int32))


def load_ply(path: Path, data: bytes | None = None) -> Mesh:
    if (path.stat().st_size if data is None else len(data)) > 128 * 1024**2:
        raise ValueError("PLY exceeds 128 MiB")
    with path.open("rb") if data is None else io.BytesIO(data) as f:

        def line() -> list[str]:
            b = f.readline(4097)
            if not b or len(b) > 4096:
                raise ValueError("truncated or long PLY record")
            return b.decode("ascii").strip().split()

        if line() != ["ply"]:
            raise ValueError("missing ply signature")
        fmt = line()
        if fmt not in (
            ["format", "ascii", "1.0"],
            ["format", "binary_little_endian", "1.0"],
            ["format", "binary_big_endian", "1.0"],
        ):
            raise ValueError("unsupported PLY format")
        elements = {}
        cols = []
        face = None
        for _ in range(256):
            t = line()
            if not t or t[0] in ("comment", "obj_info"):
                continue
            if t == ["end_header"]:
                break
            if t[0] == "element" and len(t) == 3:
                if t[1] in elements or not 0 < int(t[2]) <= 1_000_000:
                    raise ValueError("invalid or oversized PLY element")
                elements[t[1]] = int(t[2])
            elif (
                list(elements) == ["vertex"]
                and len(t) == 3
                and t[0] == "property"
                and t[1] in FORMATS
            ):
                cols.append((t[2], FORMATS[t[1]]))
            elif (
                list(elements) == ["vertex", "face"]
                and len(t) == 5
                and t[:2] == ["property", "list"]
                and t[4] in ("vertex_index", "vertex_indices")
                and face is None
                and all(FORMATS.get(k) in list("bBhHiI") for k in t[2:4])
            ):
                face = FORMATS[t[2]] + 3 * FORMATS[t[3]]
            else:
                raise ValueError("unsupported PLY declaration: " + " ".join(t))
        else:
            raise ValueError("oversized PLY header")
        names = [k for k, _ in cols]
        if (
            not face
            or len(names) != len(set(names))
            or len(names) > 32
            or not set("xyz") <= set(names)
        ):
            raise ValueError("expected xyz vertices followed by triangle list")
        indices = [names.index(k) for k in "xyz"]
        xyz = np.empty((elements["vertex"], 3), float)
        tri = np.empty((elements["face"], 3), np.int32)
        prefix = ">" if "big" in fmt[1] else "<"
        start = f.tell()
        quick = at_once(f, fmt[1], cols, face, len(xyz), len(tri), indices, prefix)
        if quick is not None:
            return quick
        f.seek(start)  # something is unusual: read record by record, which names the place

        def record(schema: struct.Struct) -> tuple | list:
            if fmt[1] == "ascii":
                return line()
            data = f.read(schema.size)
            if len(data) != schema.size:
                raise ValueError("truncated binary PLY")
            return schema.unpack(data)

        vf = struct.Struct(prefix + "".join(k for _, k in cols))
        ff = struct.Struct(prefix + face)
        for i in range(len(xyz)):
            vals = record(vf)
            if len(vals) != len(cols):
                raise ValueError(f"vertex {i}: wrong property count")
            xyz[i] = [float(vals[j]) for j in indices]
        if not np.isfinite(xyz).all():
            raise ValueError("nonfinite PLY coordinates")
        for i in range(len(tri)):
            row = record(ff)
            if len(row) != 4 or int(row[0]) != 3:
                raise ValueError(f"face {i}: expected triangle")
            ids = list(map(int, row[1:]))
            if min(ids) < 0 or max(ids) >= len(xyz):
                raise ValueError(f"face {i}: vertex index out of bounds")
            tri[i] = ids
        return Mesh(xyz, tri)
