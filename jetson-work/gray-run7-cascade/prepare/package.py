"""Seal the Jetson handoff, then read back and verify every payload."""
import gzip
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "apollo-run7-gray-cascade"
TARGET = ROOT / "packages" / (NAME + ".tar.gz")


def digest(stream):
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024*1024), b""):
        result.update(block)
    return result.hexdigest()


def files():
    entries = [("README.md", ROOT/"README.md"),("scenario.json", ROOT/"scenario.json")]
    for p in sorted((ROOT/"handoff").iterdir()):
        if p.suffix in (".md", ".py", ".sh") and p.is_file():
            entries.append((p.name,p))
    for folder in ("native","models","fixtures"):
        for p in sorted((ROOT/folder).rglob("*")):
            if p.is_file() and not any(t.startswith(".") or t=="__pycache__" for t in p.relative_to(ROOT).parts):
                entries.append((p.relative_to(ROOT).as_posix(),p))
    for name in ("prepare/reference.py","prepare/check_geometry.py","validation/cpu-holdout.json"):
        entries.append((name,ROOT/name))
    return sorted(entries)


def add(tar, name, data, count, mode):
    info = tarfile.TarInfo(NAME+"/"+name)
    info.size = count
    info.mode = mode
    tar.addfile(info,data)


def main():
    TARGET.parent.mkdir(exist_ok=True)
    pending=TARGET.with_suffix(".tmp")
    expected={}
    with pending.open("wb") as raw, gzip.GzipFile(fileobj=raw,mode="wb",mtime=0,filename="",compresslevel=2) as archive:
        with tarfile.open(fileobj=archive,mode="w|") as tar:
            for name,path in files():
                if name in expected or path.is_symlink():
                    raise ValueError(f"Duplicate path or symlink: {name}")
                with path.open("rb") as f:
                    expected[name]=digest(f)
                    f.seek(0)
                    add(tar,name,f,path.stat().st_size,0o755 if path.stat().st_mode & 0o111 else 0o644)
            checks="".join(f"{value}  {key}\n" for key,value in expected.items()).encode()
            add(tar,"SHA256SUMS",io.BytesIO(checks),len(checks),0o644)
    seen=set()
    with tarfile.open(pending, "r|gz") as tar:
        for entry in tar:
            name=PurePosixPath(entry.name).relative_to(NAME).as_posix()
            if not entry.isfile() or name in seen or ".." in PurePosixPath(name).parts:
                raise ValueError(f"Unexpected archive entry {name}")
            seen.add(name)
            stream=tar.extractfile(entry)
            if name=="SHA256SUMS":
                assert stream.read()==checks
            elif digest(stream)!=expected[name]:
                raise ValueError(f"Checksum mismatch for {name}")
    if seen != set(expected)|{"SHA256SUMS"}:
        raise ValueError("Missing archive members")
    os.replace(pending,TARGET)
    with TARGET.open("rb") as f:
        sha=digest(f)
    status=f"Verified {len(expected)} files plus SHA256SUMS, {TARGET.stat().st_size:,} archive bytes.\nSHA256 {sha}\n"
    (ROOT / "validation/archive-verification.txt").write_text(status)
    print(status,end="")


if __name__=="__main__":
    main()
