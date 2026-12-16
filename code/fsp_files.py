"""Prepare and restore the two optional Lumerical projects on GitHub Releases.

Uses only Python's standard library. All operations verify SHA-256.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "report"
PART_SIZE = 1536 * 1024**2
BUFFER = 8 * 1024**2
FILES = {
    "multispectral": (
        "Multispectral_full_FDTD.fsp",
        5577276243,
        "44be4fdb1bac91014878c76540d8a49d6ff94f4fa13f60390db099c869c8021f",
    ),
    "rggb": (
        "RGGB_full_FDTD.fsp",
        4188969197,
        "cf12712e801d52be3ecc37285ce7883f401c768a4bee9c95555f161c2f942f2c",
    ),
}


def parts(folder, name, size):
    for index, offset in enumerate(range(0, size, PART_SIZE), start=1):
        yield folder / f"{name}.part{index:02d}", min(PART_SIZE, size - offset)


def check_size(path, size):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing file or wrong length: {path} (expected {size} bytes)")


def transfer(source, size, digest, dest=None):
    remaining = size
    while remaining:
        chunk = source.read(min(BUFFER, remaining))
        if not chunk:
            raise ValueError("Unexpected end of file")
        digest.update(chunk)
        if dest is not None:
            dest.write(chunk)
        remaining -= len(chunk)


def confirm(digest, expected, name):
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}. Check the download or file version.")
    print(f"Verified {name}  {expected}", flush=True)


def verify(path, size, expected):
    check_size(path, size)
    digest = hashlib.sha256()
    with path.open("rb") as source:
        transfer(source, size, digest)
    confirm(digest, expected, path.name)


def split(folder, name, size, expected):
    path = REPORT / name
    check_size(path, size)
    folder.mkdir(exist_ok=True, parents=True)
    outputs = list(parts(folder, name, size))
    if any(p.exists() for p, _ in outputs):
        raise FileExistsError("Choose an empty location for new release assets.")
    if shutil.disk_usage(folder).free < size:
        raise OSError("Insufficient free space for release assets")
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        with path.open("rb") as source:
            for target, count in outputs:
                with (Path(staging) / target.name).open("xb") as out:
                    transfer(source, count, digest, out)
        confirm(digest, expected, name)
        for target, _ in outputs:
            (Path(staging) / target.name).rename(target)
            print("Prepared", target.name)


def join(folder, name, size, expected):
    path = REPORT / name
    if path.exists():
        verify(path, size, expected)
        return
    inputs = list(parts(folder, name, size))
    for part, count in inputs:
        check_size(part, count)
    REPORT.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(REPORT).free < size:
        raise OSError("Insufficient free space to restore the FSP project")
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=REPORT) as staging:
        pending = Path(staging) / name
        with pending.open("xb") as out:
            for part, count in inputs:
                with part.open("rb") as source:
                    transfer(source, count, digest, out)
        confirm(digest, expected, name)
        if path.exists():
            raise FileExistsError(str(path))
        pending.rename(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["split", "join", "verify"])
    p.add_argument("--device", choices=["all", *FILES], default="all")
    p.add_argument("--parts", type=Path, default=REPO.parent / "PMCF-Net-assets",
                   help="Release parts directory, outside the repository")
    args = p.parse_args()
    folder = args.parts.expanduser().resolve()
    if args.action == "split" and (folder == REPO or REPO in folder.parents):
        p.error("Write the release parts outside the repository.")
    try:
        for key, (name, size, expected) in FILES.items():
            if args.device not in ("all", key):
                continue
            if args.action == "verify":
                verify(REPORT / name, size, expected)
            else:
                {"join": join, "split": split}[args.action](folder, name, size, expected)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
