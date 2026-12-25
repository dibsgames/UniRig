"""Reviewed offline profile. Explicit setup only. Requires Python 3.11+."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "reviewed_models"
INDEX = json.loads((ROOT / "reviewed.json").read_text())


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected, size=None):
    if (path.is_symlink() or not path.is_file()
            or (size is not None and path.stat().st_size != size)
            or digest(path) != expected):
        raise ValueError(f"Missing or unverified file: {path}. Run python pinned.py explicitly.")
    return path


def local(name):
    entry = INDEX[name]
    if "items" in entry:
        return check((CACHE / name).with_suffix(".safetensors"), entry["converted"])
    return check(CACHE / name, entry["sha256"], entry["size"])


def convert(source, entry, target):
    # Fixed layouts derived from these exact archives only. Never open data.pkl.
    check(source, entry["sha256"], entry["size"])
    header, offset = {}, 0
    with zipfile.ZipFile(source) as archive:
        prefix = archive.namelist()[0].split("/")[0]
        members = []
        for name, (index, dtype, shape) in entry["items"].items():
            size = math.prod(shape) * {"F32": 4, "I64": 8}[dtype]
            member = archive.getinfo(f"{prefix}/data/{index}")
            if member.file_size != size:
                raise ValueError(name)
            members.append(member)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
            offset += size
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with open(target, "xb") as out:
            out.write(struct.pack("<Q", len(raw)))
            out.write(raw)
            for member in members:
                with archive.open(member) as stream:
                    shutil.copyfileobj(stream, out, 1024 * 1024)
    check(target, entry["converted"])


def prepare(name, source_dir):
    entry = INDEX[name]
    target = CACHE / name
    if "items" in entry:
        target = target.with_suffix(".safetensors")
    if target.exists():
        return local(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        source = Path(tmp) / "download"
        if source_dir:
            shutil.copyfile(source_dir / name, source)
        else:
            with urllib.request.urlopen(entry["url"], timeout=120) as response, source.open("xb") as out:
                if not response.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                while chunk := response.read(1024 * 1024):
                    if out.tell() + len(chunk) > entry["size"]:
                        raise ValueError("Excess bytes")
                    out.write(chunk)
        if "items" in entry:
            converted = Path(tmp) / "converted"
            convert(source, entry, converted)
            source = converted
        else:
            check(source, entry["sha256"], entry["size"])
        os.replace(source, target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, help="Local tree matching reviewed.json instead of HTTPS")
    cli.add_argument("--only", action="append", choices=INDEX.keys())
    args = cli.parse_args()
    for key in args.only or INDEX:
        print(prepare(key, args.source))
