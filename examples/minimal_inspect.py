"""Smallest complete run: make one scene with a wrong pose label, check it, read the result.

  python examples/minimal_inspect.py <new output folder>
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import quickstart
from dotmoss_verify.mesh import load_ply


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    models, scene, result = out / "models", out / "scene", out / "result"
    models.mkdir(parents=True, exist_ok=False)

    # A CAD file in mm, and one image with two copies of the object. The pose of object 1 is 2 mm off.
    v, f = quickstart.bracket()
    rows = ["ply", "format ascii 1.0", f"element vertex {len(v)}", "property float x", "property float y", "property float z"]
    rows += [f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    rows += ["%g %g %g" % tuple(p) for p in v] + ["3 %d %d %d" % tuple(t) for t in f]
    (models / "obj_000001.ply").write_text("\n".join(rows) + "\n", encoding="ascii")
    quickstart.write(scene, load_ply(models / "obj_000001.ply"), (quickstart.BACK, quickstart.FRONT), "pose_2mm_off")

    # The same as: dotmoss-verify inspect <scene> --models <models> --convention minus-half-5mm --out <result>
    command = [sys.executable, "-m", "dotmoss_verify.cli", "inspect", str(scene), "--models", str(models)]
    code = subprocess.run([*command, "--convention", "minus-half-5mm", "--backend", "cpu", "--out", str(result)]).returncode

    report = json.loads((result / "report.json").read_text(encoding="utf8"))
    print("\nscene status:", report["status"], "- exit code:", code)
    for o in report["objects"]:
        print(f"image {o['image']} object {o['object']}: {o['decision']}")
    good = code == 1 and [o["decision"] for o in report["objects"]] == ["PASS", "REJECT"]
    print("as expected" if good else "not as expected: object 1 should be REJECT and object 0 PASS")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
