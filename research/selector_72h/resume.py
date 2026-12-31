"""Immutable, checksummed generations for a *single writer* on a persistent POSIX FS.

Payload format and semantic validation belong to the internal adapter. A checksum
detects damage, not malicious files. Never deserialize untrusted checkpoints.
Call publish() only after all ranks have closed their files at one logical step.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import uuid
import warnings


META = "GENERATION.json"
SEAL = "COMMITTED"
PATTERN = re.compile(r"g([0-9]{12})-[a-f0-9]{32}")
UTC = dt.timezone.utc


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def durable_mkdir(path):
    if not path.is_dir():
        durable_mkdir(path.parent)
        path.mkdir(exist_ok=True)
        sync_dir(path.parent)
    if path.is_symlink():
        raise ValueError("symlinked directory")


def write_bytes(path, contents):
    with path.open("xb") as sink:
        sink.write(contents)
        sink.flush()
        os.fsync(sink.fileno())


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


@contextlib.contextmanager
def writer(root):
    """Hold for the lifetime of a run coordinator or of one job, not just a save."""
    root = Path(root)
    durable_mkdir(root)
    with (root / ".writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield root
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def create_clock(root):
    """Call exactly once under writer(), never as an automatic resume fallback."""
    root = Path(root)
    if any(p.name != ".writer.lock" for p in root.iterdir()):
        raise FileExistsError("clock init needs an empty new directory")
    start = dt.datetime.now(UTC).replace(microsecond=0)
    def stamp(hours):
        return (start + dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    clock = {"run_id": uuid.uuid4().hex, "start_utc": stamp(0),
             "deadlines": {str(h): stamp(h) for h in (6,12,24,36,52,64,72)}}
    write_bytes(root / "clock.json", encoded(clock))
    write_bytes(root / "clock.sha256", digest(root / "clock.json").encode())
    sync_dir(root)
    return clock


def read_clock(root):
    root = Path(root)
    if digest(root / "clock.json") != (root / "clock.sha256").read_text():
        raise ValueError("clock integrity failure")
    clock = json.loads((root / "clock.json").read_text())
    start = dt.datetime.fromisoformat(clock["start_utc"].replace("Z", "+00:00"))
    if start > dt.datetime.now(UTC):
        raise ValueError("clock rollback")
    for hours in (6,12,24,36,52,64,72):
        expect = (start + dt.timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if expect != clock["deadlines"][str(hours)]:
            raise ValueError("deadline changed")
    if (root / "last_utc").exists():
        mark = dt.datetime.fromisoformat((root / "last_utc").read_text())
        if not start <= mark <= dt.datetime.now(UTC):
            raise ValueError("clock rollback since previous heartbeat")
    return clock


def tick(root):
    """Coordinator heartbeat under writer(). Persist the last trusted UTC."""
    root = Path(root)
    clock = read_clock(root)
    now = dt.datetime.now(UTC)
    tmp = root / (".time-" + uuid.uuid4().hex)
    write_bytes(tmp, now.isoformat().encode())
    tmp.replace(root / "last_utc")
    sync_dir(root)
    end = dt.datetime.fromisoformat(clock["deadlines"]["72"].replace("Z", "+00:00"))
    return max(0, int((end - now).total_seconds()))


def inventory(base, *, sync=False):
    files, dirs = {}, [base]
    # Explicit iterdir recursion propagates I/O errors instead of skipping subtrees.
    for folder in dirs:
        for path in folder.iterdir():
            if path.is_symlink():
                raise ValueError("symlinked payload")
            name = path.relative_to(base).as_posix()
            if name in (META, SEAL):
                if sync or not path.is_file():
                    raise ValueError("reserved name")
                continue
            if path.is_dir():
                dirs.append(path)
            elif path.is_file() and path.stat().st_nlink == 1:
                if sync:
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                files[name] = [path.stat().st_size, digest(path)]
            else:
                raise ValueError("invalid payload")
    if not files:
        raise ValueError("empty payload")
    if sync:
        for folder in reversed(dirs):
            sync_dir(folder)
    return files


def verify(folder, identity):
    folder = Path(folder)
    match = PATTERN.fullmatch(folder.name)
    if not match or folder.is_symlink():
        raise ValueError("invalid generation path")
    for name in (META, SEAL):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or linked metadata")
    if (folder / SEAL).read_text() != digest(folder / META):
        raise ValueError("unsealed generation")
    meta = json.loads((folder / META).read_text())
    if not isinstance(meta, dict) or meta.get("version") != 1 or meta.get("name") != folder.name:
        raise ValueError("bad generation schema")
    if meta.get("identity") != identity or meta.get("step") != int(match.group(1)):
        raise ValueError("wrong run, arm, recipe, rank layout or cursor")
    if inventory(folder) != meta.get("files"):
        raise ValueError("payload inventory/hash mismatch")
    return meta


def publish(root, step, identity, save, check):
    """Use a distinct job directory per arm/shard/cell and hold its writer lock.

    save(temp_dir) must finish all ranks and close files before it returns.
    check(dir, step) checks e.g. rank completeness, optimizer/cursor consistency.
    Both callbacks must raise on failure. check must be read-only.
    """
    root = Path(root)
    if type(step) is not int or not 0 <= step < 10**12:
        raise ValueError("invalid logical step")
    if not isinstance(identity, dict) or not identity or json.loads(encoded(identity)) != identity:
        raise ValueError("need a nonempty JSON-stable identity")
    if any(root.glob(f"g{step:012d}-*")):
        # Allow a repair generation only when no valid copy of this step exists.
        for old in root.glob(f"g{step:012d}-*"):
            try:
                verify(old, identity)
                check(old, step)
            except ValueError:
                continue
            raise FileExistsError("already committed")
    stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=root))
    name = f"g{step:012d}-{uuid.uuid4().hex}"
    save(stage)
    check(stage, step)
    meta = dict(version=1, name=name, identity=identity, step=step, files=inventory(stage, sync=True))
    write_bytes(stage / META, encoded(meta))
    write_bytes(stage / SEAL, digest(stage / META).encode())
    sync_dir(stage)
    final = root / name
    stage.rename(final)
    sync_dir(root)
    verify(final, identity)
    return final


def latest(root, identity, check):
    """Newest semantically valid committed snapshot; never silently start over.

    Return None only when explicitly initializing a new, empty job.
    Missing roots, partial-only and all-corrupt jobs require a recovery decision.
    """
    root = Path(root)
    children = list(root.iterdir())
    generations = sorted((p for p in children if PATTERN.fullmatch(p.name)), reverse=True)
    for folder in generations:
        try:
            meta = verify(folder, identity)
            check(folder, meta["step"])
            return folder, meta["step"]
        except (ValueError, FileNotFoundError) as error:
            warnings.warn(f"reject {folder.name}: {error}", RuntimeWarning)
    if any(p.name != ".writer.lock" for p in children):
        raise RuntimeError("no valid generation; inspect job and restore from verified parent")
    return None


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["init-clock", "clock"])
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    if args.action == "init-clock":
        with writer(args.directory) as root:
            result = create_clock(root)
    else:
        result = read_clock(args.directory)
    print(json.dumps(result, indent=2, sort_keys=True))
