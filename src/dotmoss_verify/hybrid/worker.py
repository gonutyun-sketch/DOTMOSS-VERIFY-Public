"""Private batch child. Checks one scene after another, each from a private copy of the bytes named in the cache key.

A job arrives as one JSON line on stdin. Everything printed goes to the log of the job, also what the system writes when the
process dies. The exit code of the job appears as a file next to its log, complete or not at all. Python, NumPy and the parsed
CAD stay loaded between scenes, nothing else does.
"""
import json
import os
from pathlib import Path
import shutil
import sys

from .. import cli
from .batch import fingerprint, write


def one(job):
    part, cad = Path(job["part"]), job["cad"] and Path(job["cad"])
    base = part.with_suffix(".in")
    staged = base / Path(job["scene"]).name
    try:
        if fingerprint(Path(job["scene"]), copy_to=staged) != job["input"]:
            raise ValueError("scene or CAD changed before inspection")
        sys.argv[1:] = ["inspect", str(staged), "--out", str(part), *job["options"], *(["--models", str(cad)] if cad else [])]
        code = cli.main()
        if cad:
            # The copy of the CAD serves the whole batch, so every use is compared with the hashes of its key again.
            used = json.loads((part / "report.json").read_bytes())["inputs_sha256"]
            used = {k[7:]: v for k, v in used.items() if k.startswith("models/")}
            if any(job["files"].get(k) != v for k, v in used.items()) or {p.name for p in cad.iterdir() if p.is_file()} != {k for k in job["files"] if "/" not in k}:
                raise ValueError("the private copy of the CAD changed during inspection")
        return code
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 6
    except OSError:
        print("could not stage inputs in private temporary storage")
        return 6
    except ValueError as exc:
        print(exc)
        return 6
    except MemoryError:
        print("not enough memory")
        return 6
    finally:
        shutil.rmtree(base, ignore_errors=True)


def main():
    cli.environment = keep(cli.environment)
    for line in sys.stdin:
        job = json.loads(line)
        part = Path(job["part"])
        log = os.open(part.with_suffix(".log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.close(log)
        code = one(job)
        sys.stdout.flush()
        sys.stderr.flush()
        write(part.with_suffix(".code"), str(code))


def keep(f):
    value = f()
    return lambda: value


if __name__ == "__main__":
    sys.exit(main())
