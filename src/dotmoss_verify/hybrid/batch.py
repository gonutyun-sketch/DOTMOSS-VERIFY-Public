"""`dotmoss-verify batch`: check many scenes, survive failures, continue after an interruption.

Worker processes check one scene after another with the `inspect` command. A crash, lack of memory or a timeout costs one
scene, because its worker is replaced. So is every worker after RENEW scenes, which gives back all memory. A result appears under scenes/ only when it is complete. Run the same command again to continue:
finished scenes whose files did not change are kept, failed ones are tried again.
"""

import csv
import hashlib
import io
import json
import math
from importlib import metadata
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .. import privacy
from . import view
from .convention import CONVENTIONS

EXIT = {"ERROR": 6, "FAIL": 1, "REVIEW": 5, "INSUFFICIENT": 3, "PASS": 0}  # worst first
STOPPED = 130
RENEW = 50


def add_parser(sub):
    p = sub.add_parser("batch", help="inspect every scene below a folder, continue after an interruption, write one overview")
    p.add_argument("root", type=Path, help="folder with scenes at any depth, for example train_pbr")
    p.add_argument("--out", required=True, type=Path, help="new folder, or the folder of an earlier run to continue")
    p.add_argument("--convention", required=True, choices=CONVENTIONS, help="how the data was written, never guessed")
    p.add_argument("--models", type=Path, help="folder with obj_NNNNNN.ply in mm")
    p.add_argument("--backend", choices=("auto", "cpu", "embree"), default="auto")
    p.add_argument("--near-mm", type=float, default=1.0)
    p.add_argument("--jobs", type=int, default=0, help="scenes at the same time (default: half of the processors, at most 4)")
    p.add_argument("--timeout-min", type=float, default=0, help="stop a scene after this many minutes and report it as ERROR (default: never)")
    p.add_argument("--pictures", action="store_true", help="add outline pictures to the scene pages. The pages then contain parts of your images")


def raise_walk_error(exc):
    raise exc


def find(root):
    """Scene folders below root, by name. Folders inside a scene are not searched."""
    out = []
    for folder, below, files in os.walk(root, onerror=raise_walk_error):
        if {"scene_gt.json", "scene_camera.json"} & set(files):
            out.append(Path(folder))
            below.clear()
        below.sort()
    return sorted(out)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(folder, only=None, copy_to=None, files_to=None):
    """Hash typed relative paths and file contents. Optionally stage those exact bytes and list the hash of every file."""
    if folder is None:
        return None
    h = hashlib.sha256()
    if copy_to is not None:
        copy_to.mkdir(parents=True)
    for here, dirs, files in os.walk(folder, onerror=raise_walk_error):
        dirs.sort()
        for name in [*dirs, *sorted(files)]:
            path = Path(here) / name
            directory = name in dirs
            catalog = path.parent == folder and name.lower() == "models_info.json"
            if only and not directory and not name.lower().endswith(only) and not catalog:
                continue
            if path.is_symlink() or path.is_junction():
                raise ValueError("batch inputs must not contain links or junctions")
            rel = path.relative_to(folder)
            h.update(b"D" if directory else b"F")
            h.update(rel.as_posix().encode("utf8", "surrogatepass") + b"\0")
            if directory:
                if copy_to is not None:
                    (copy_to / rel).mkdir()
                continue
            if not path.is_file():
                raise ValueError("missing or non-regular batch input")
            if copy_to is None:
                value = sha(path)
            else:
                digest = hashlib.sha256()
                with path.open("rb") as src, (copy_to / rel).open("xb") as dst:
                    while block := src.read(256 * 1024):
                        digest.update(block)
                        dst.write(block)
                value = digest.hexdigest()
            h.update(bytes.fromhex(value))
            if files_to is not None:
                files_to[rel.as_posix()] = value
    return h.hexdigest()


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def runtime(backend):
    from .backends import select

    actual = select(backend)[0].name
    return dict(renderer=actual, embreex=metadata.version("embreex") if actual == "embree" else None,
                limits_sha256=sha(Path(__file__).with_name("limits.json")))


def write(path, data):
    """Complete or not at all."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(data.encode("utf8") if isinstance(data, str) else data)
    replace(part, path)


def read_worker_code(path):
    """A newly published answer can briefly be locked by another Windows process."""
    for delay in (0.02, 0.08, 0.2):
        try:
            return int(path.read_text())
        except PermissionError:
            time.sleep(delay)
    return int(path.read_text())  # persistent errors must fail the scene


def replace(old, new):
    for wait in (0.1, 0.3, 1, 2, None):
        try:
            return os.replace(old, new)
        except PermissionError:  # a virus scanner or viewer can hold a new file for a moment
            if wait is None:
                raise
            time.sleep(wait)


class Lock:
    """Held by the system for as long as this process lives, so nothing is left behind after a crash."""

    def __init__(self, path):
        self.file = open(path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.file.close()
            raise ValueError("another batch is writing to this output folder") from exc

    def release(self):
        self.file.close()


def digest(folder, settings):
    """What the overview needs from one finished scene. Raises when the result is not complete."""
    data = (folder / "report.json").read_bytes()
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if manifest["report_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("report.json is damaged")
    doc = json.loads(data)
    if (manifest["env"] != settings["environment"] or manifest["status"] != doc["status"]
            or doc["status"] not in EXIT or doc["status"] == "ERROR"
            or doc["backend"]["name"] != settings["renderer"]
            or doc["convention"]["name"] != settings["convention"]):
        raise ValueError("inspection environment or status mismatch")
    causes, named = {}, {}
    for i in doc["incidents"]:
        if i["level"] == "notice":
            continue
        c = causes.setdefault(i["cause"], [i["title"], 0])
        c[1] += max(1, len(i["objects"]))
        for o in i["objects"]:
            named.setdefault((o["image"], o["object"]), []).append(i["title"])
    general = named.get((None, None), [])
    objects = []
    for o in doc["objects"]:
        if o["decision"] != "PASS":
            why = [*named.get((o["image"], o["object"]), []), *named.get((o["image"], None), []), *general] if o["decision"] != "HOLD" else [e["reason"] for e in o["missing_evidence"]]
            objects.append([o["image"], o["object"], o["decision"], "; ".join(dict.fromkeys(why))])
    return dict(status=doc["status"], objects=dict(Counter(o["decision"] for o in doc["objects"])), causes=causes, listed=objects)


def record(folder, mark, settings, seconds):
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid duration")
    files = {name: sha(folder / name) for name in ("report.json", "manifest.json", "report.html", "summary.txt")}
    done = dict(digest(folder, settings), seconds=seconds, input=mark, files=files,
                report_sha256=files["report.json"], settings_sha256=checksum(settings))
    return dict(done, checksum=checksum(done))


def kept(folder, mark, settings):
    """Recompute the overview from verified outputs. Old or incomplete entries are misses."""
    try:
        done = json.loads((folder / "done.json").read_bytes())
        if done["input"] == mark and done == record(folder, mark, settings, done["seconds"]):
            return done
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError):
        pass
    return None


def last_line(path):
    """The message a failed check ended with."""
    lines = [x.strip() for x in path.read_text(encoding="utf8", errors="replace").splitlines() if x.strip()]
    return lines[-1][-300:] if lines else ""


def overview(out, name, results, waiting, settings):
    """index.html, scenes.csv, objects.csv and batch.json, each written completely or not at all."""
    rank = {k: n for n, k in enumerate(EXIT)}
    rows = sorted(results, key=lambda r: (rank[r["status"]], r["scene"]))
    n, objects = Counter(r["status"] for r in rows), Counter()
    for r in rows:
        objects.update(r["objects"])
    a, b = io.StringIO(), io.StringIO()
    w = csv.writer(a, lineterminator="\n")
    w.writerow(["scene", "status", *view.DECISION, "seconds", "error"])
    v = csv.writer(b, lineterminator="\n")
    v.writerow(["scene", "image", "object", "decision", "reason"])
    for r in rows:
        w.writerow([cell(r["scene"]), r["status"], *(r["objects"].get(k, 0) for k in view.DECISION), round(r["seconds"], 2), cell(r.get("error", ""))])
        v.writerows([cell(r["scene"]), *o[:3], cell(o[3])] for o in r["listed"])
    write(out / "scenes.csv", a.getvalue())
    write(out / "objects.csv", b.getvalue())
    write(out / "index.html", view.batch_page(name, rows, waiting, settings))
    total = dict(scenes=dict(n), objects=dict(objects), not_checked_yet=waiting, complete=not waiting and not n["ERROR"])
    write(out / "batch.json", json.dumps(dict(settings=settings, total=total), indent=1) + "\n")
    return n, objects


def cell(text):
    """A spreadsheet must not read a folder name as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def run(args, environment):
    root, out = args.root.resolve(), args.out.resolve()
    if not root.is_dir():
        raise ValueError("the folder to check does not exist")
    if out == root or out.is_relative_to(root):
        raise ValueError("write results outside the folder that is checked")
    if args.models and not args.models.is_dir():
        raise ValueError("model folder does not exist")
    if args.jobs < 0 or args.timeout_min < 0:
        raise ValueError("--jobs and --timeout-min cannot be negative")
    if not 1e-6 <= args.near_mm <= 1e9:
        raise ValueError("invalid near plane")
    if args.models and out.is_relative_to(args.models.resolve()):
        raise ValueError("write results outside the CAD folder")
    scenes = find(root)
    if not scenes:
        raise ValueError("no scene found: a scene folder holds scene_gt.json and scene_camera.json")
    jobs = args.jobs or max(1, min(4, (os.cpu_count() or 2) // 2))
    settings = dict(convention=args.convention, models=bool(args.models), backend=args.backend, near_mm=args.near_mm, pictures=args.pictures,
                    cache_format=2, environment=environment, **runtime(args.backend))
    if out.exists() and any(out.iterdir()) and not (out / "settings.json").exists():
        raise ValueError("the output folder holds other files. Name a new folder, or the folder of an earlier batch")
    out.mkdir(parents=True, exist_ok=True)
    lock = Lock(out / "batch.lock")
    try:
        if (out / "settings.json").exists():
            if json.loads((out / "settings.json").read_bytes()) != settings:
                raise ValueError("the output folder belongs to a batch with other settings or another version. Name a new folder")
        else:
            write(out / "settings.json", json.dumps(settings, indent=1) + "\n")
        # An interrupted verification must not leave a previous "complete" overview.
        overview(out, root.name, [], len(scenes), settings)
        return work(args, root, out, scenes, jobs, settings)
    finally:
        lock.release()


def work(args, root, out, scenes, jobs, settings):
    temporary = out / "unfinished"
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(exist_ok=True)
    names = {s: root.name if s == root else s.relative_to(root).as_posix() for s in scenes}
    cad = fingerprint(args.models, ".ply")
    folders = privacy.names(root, out, args.models, Path(sys.prefix), Path(__file__).parents[2])
    results, todo, running, marks = {}, [], {}, {}

    def failure(scene, exc, seconds=0):
        shutil.rmtree(out / "scenes" / names[scene], ignore_errors=True)
        return dict(scene=names[scene], status="ERROR", error=privacy.clean(str(exc), folders),
                    seconds=seconds, objects={}, causes={}, listed=[])

    def lookup(s):
        try:
            mark = [fingerprint(s), cad, names[s]]
            return mark, kept(out / "scenes" / names[s], mark, settings), None
        except (OSError, ValueError) as exc:
            return None, None, exc

    # Hashing releases the interpreter lock, so threads read several scenes at once.
    with ThreadPoolExecutor(jobs) as pool:
        looked = list(pool.map(lookup, scenes))
    for s, (mark, done, exc) in zip(scenes, looked):
        if exc is not None:
            results[s] = failure(s, exc)
            continue
        marks[s] = mark
        if done:
            results[s] = dict(done, scene=names[s])
        else:
            todo.append(s)
    print(f"{len(scenes)} scenes, {len(results)} finished before, {len(todo)} to check, {jobs} at a time", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    here = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (here, env.get("PYTHONPATH", "")) if p)
    stage, files = None, {}
    if todo and args.models:
        # One private copy of the CAD serves all scenes. Workers compare what they used with these hashes.
        stage = temporary / f"{os.getpid()}-cad"
        try:
            if fingerprint(args.models, ".ply", stage, files) != cad:
                raise ValueError("CAD changed before inspection")
        except (OSError, ValueError) as exc:
            results.update((s, failure(s, exc)) for s in todo)
            todo = []
    options = ["--convention", args.convention, "--backend", args.backend, "--near-mm", str(args.near_mm)] + (["--pictures"] if args.pictures else [])
    idle, done_by = [], Counter()

    def worker():
        while idle:
            p = idle.pop()
            if p.poll() is None and done_by[p] < RENEW:
                return p
            retire(p)
        with open(temporary / f"{os.getpid()}-start.log", "ab") as sink:
            return subprocess.Popen([sys.executable, "-m", "dotmoss_verify.hybrid.worker"], stdin=subprocess.PIPE, stdout=sink, stderr=subprocess.STDOUT, env=env)

    def retire(p):
        """End of input is the request to leave. Nobody waits long for it."""
        try:
            p.stdin.close()
            p.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
            p.wait()

    begin, shown, total, code = time.monotonic(), time.monotonic(), len(todo), None

    def finish(s, r):
        results[s] = r
        count = len([x for x in scenes if x in results])
        fresh = total - len(todo) - len(running)
        left = (time.monotonic() - begin) / max(1, fresh) * (total - fresh)
        extra = f"  {r['error']}" if r["status"] == "ERROR" else ""
        print(f"[{count}/{len(scenes)}] {r['status']:12} {r['scene']}  {r['seconds']:.1f} s{extra}" + (f"  about {left / 60:.0f} min left" if left > 90 else ""), flush=True)

    try:
        number = 0
        while todo or running:
            while todo and len(running) < jobs:
                s = todo.pop(0)
                number += 1
                part = temporary / f"{os.getpid()}-{number}"
                mark = marks[s]
                start = time.monotonic()
                p = worker()
                try:
                    p.stdin.write(json.dumps(dict(scene=str(s), part=str(part), input=mark[0], cad=stage and str(stage), files=files, options=options)).encode() + b"\n")
                    p.stdin.flush()
                except OSError:
                    pass  # it died, which is reported below
                running[p] = s, part, part.with_suffix(".log"), mark, start
            for p in list(running):
                s, part, log, mark, start = running[p]
                seconds, late = time.monotonic() - start, False
                answer = part.with_suffix(".code")
                ended = p.poll()
                if not answer.exists() and ended is None:
                    late = bool(args.timeout_min) and seconds > 60 * args.timeout_min
                    if not late:
                        continue
                    p.kill()
                    p.wait()
                del running[p]
                idle.append(p)
                try:
                    if late:
                        raise ValueError(f"stopped after {args.timeout_min:g} minutes")
                    ended = read_worker_code(answer) if answer.exists() else ended
                    if ended == EXIT["ERROR"] or not (part / "manifest.json").exists():
                        raise ValueError(last_line(log) or f"the check ended with code {ended} and no result")
                    r = record(part, mark, settings, seconds)
                    if ended != EXIT[r["status"]]:
                        raise ValueError("inspection ended unexpectedly")
                    write(part / "done.json", json.dumps(r) + "\n")
                    target = out / "scenes" / names[s]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists():
                        shutil.rmtree(target)
                    replace(part, target)
                    r["scene"] = names[s]
                except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, MemoryError) as exc:
                    r = failure(s, exc, seconds)
                done_by[p] += 1 if r["status"] != "ERROR" else RENEW  # start afresh after a failure
                finish(s, r)
            if time.monotonic() - shown > 60:
                overview(out, root.name, results.values(), len(scenes) - len(results), settings)
                shown = time.monotonic()
            time.sleep(0.01)
    except KeyboardInterrupt:
        code = STOPPED
    finally:
        for p in running:
            p.kill()
        for p in running:
            p.wait()
        for p in idle:
            retire(p)
    # Recheck hits too: a different worker may have run for hours since lookup.
    try:
        if find(root) != scenes:
            raise ValueError("scene list changed during batch")
        if (json.loads((out / "settings.json").read_bytes()) != settings
                or runtime(args.backend) != {k: settings[k] for k in ("renderer", "embreex", "limits_sha256")}):
            raise ValueError("settings changed during batch")
        if fingerprint(args.models, ".ply") != cad:
            raise ValueError("CAD changed during batch")
    except (ValueError, OSError) as exc:
        for s in scenes:
            results[s] = failure(s, exc)

    def recheck(s):
        try:
            if fingerprint(s) != marks[s][0]:
                raise ValueError("scene changed during batch")
            if not kept(out / "scenes" / names[s], marks[s], settings):
                raise ValueError("result changed during batch")
        except (ValueError, OSError) as exc:
            return exc

    good = [s for s in results if results[s]["status"] != "ERROR"]
    with ThreadPoolExecutor(jobs) as pool:
        for s, exc in zip(good, pool.map(recheck, good)):
            if exc is not None:
                results[s] = failure(s, exc)
    waiting = len(scenes) - len(results)
    n, objects = overview(out, root.name, results.values(), waiting, settings)
    shutil.rmtree(temporary, ignore_errors=True)
    print("scenes: " + " ".join(f"{k}={n[k]}" for k in EXIT if n[k]) + "   objects: " + " ".join(f"{k}={objects[k]}" for k in view.DECISION))
    if code == STOPPED:
        print(f"stopped, {waiting} scenes not checked yet. Run the same command again to continue")
        return code
    print("overview: index.html in the output folder")
    print("Note: " + view.WARNING)
    return next(EXIT[k] for k in EXIT if n[k])
