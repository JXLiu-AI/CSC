"""One fresh CUDA process per split. Never resume into an existing run."""

import argparse
import subprocess
import sys
from pathlib import Path

from .verify import TARGETS, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path.home() / ".cache/clip/ViT-B-32.pt"
    )
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("duplicate dataset")
    if any((args.output / name).exists() for name in args.datasets):
        parser.error("output already exists; select a new directory")
    if not args.checkpoint.is_file():
        parser.error("supply a ViT-B/32 checkpoint")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "csc.inspect_data",
            "--data",
            str(args.data),
            "--datasets",
            *args.datasets,
        ],
        check=True,
    )
    for name in args.datasets:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "csc.evaluate",
                "--dataset",
                name,
                "--data",
                str(args.data),
                "--output",
                str(args.output / name),
                "--checkpoint",
                str(args.checkpoint),
            ],
            check=True,
        )
    return report(args.output, args.datasets)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
