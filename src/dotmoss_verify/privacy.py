"""Keeps folder names of the user's computer out of everything that is written or printed."""

import re
from pathlib import Path


def names(*folders):
    """All spellings of these folders in messages, longest first. Error texts show a path as given, resolved, and with doubled backslashes."""
    out = set()
    for f in [*folders, Path.home()]:
        if f is None:
            continue
        for p in {Path(f), Path(f).absolute(), Path(f).resolve()}:
            if len(p.parts) < 2:
                continue  # "." or a drive alone would hit harmless text
            for s in (str(p), p.as_posix()):
                out |= {s, s.replace("\\", "\\\\")}
    return sorted(out, key=lambda s: (-len(s), s))


def clean(value, found):
    """The same value without the folder names, for text at any depth of dicts and lists."""
    if isinstance(value, str):
        for s in found:
            if s.lower() in value.lower():
                value = re.sub(re.escape(s) + r"[\\/]*", "", value, flags=re.IGNORECASE)
        return value
    if isinstance(value, dict):
        return {clean(k, found): clean(v, found) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v, found) for v in value]
    return tuple(clean(v, found) for v in value) if isinstance(value, tuple) else value
