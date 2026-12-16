"""Fetch only the pinned upstream files needed to evaluate CSC."""
import hashlib
import io
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TTC = ROOT / "external" / "ttc"
REVISION = "793fbff69cd7b63881e761e9a73a38e76b3ce5bf"
URL = f"https://codeload.github.com/Sxing2/CLIP-Test-time-Counterattacks/zip/{REVISION}"
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def manifest():
    for line in (ROOT / "ttc.sha256").read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        yield relative, checksum


def verify():
    for relative, checksum in manifest():
        path = TTC / relative
        if not path.is_file() or digest(path) != checksum:
            raise RuntimeError(
                f"Missing or modified {relative}. Run python -m csc.dependencies"
            )


def install(archive):
    with zipfile.ZipFile(archive) as source:
        prefix = source.namelist()[0].split("/")[0]
        for relative, checksum in manifest():
            data = source.read(f"{prefix}/{relative}")
            if hashlib.sha256(data).hexdigest() != checksum:
                raise RuntimeError(f"Unexpected content: {relative}")
            dest = TTC / relative
            if dest.exists():
                if digest(dest) != checksum:
                    raise RuntimeError(f"Refusing to overwrite {dest}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
    verify()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--archive", type=Path, help="Local TTC source ZIP for offline setup"
    )
    args = parser.parse_args()
    if args.archive:
        install(args.archive)
    else:
        with urllib.request.urlopen(URL, timeout=90) as resp:
            install(io.BytesIO(resp.read()))
    print("Verified TTC", REVISION)
