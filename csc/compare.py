"""Compare full runs to archived observations, independently of paper targets."""
import argparse
import json
from pathlib import Path

from .dependencies import ROOT
from .verify import verify_run, read, require, TARGETS, matches


def compare(run, archive, name):
    values = verify_run(run, name)
    verify_run(archive, name)
    for key in ("inputs_sha256", "correct"):
        require(
            read(run / "result.json")[key] == read(archive / "result.json")[key],
            f"different {key}",
        )
    for i, pair in enumerate(
        zip(
            (run / "batches.jsonl").read_text().splitlines(),
            (archive / "batches.jsonl").read_text().splitlines(),
            strict=True,
        )
    ):
        require(json.loads(pair[0]) == json.loads(pair[1]), f"batch {i} differs")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT / "evidence/rtx3090")
    parser.add_argument("--datasets", nargs="+", choices=TARGETS, required=True)
    args = parser.parse_args()
    passed = True
    for name in args.datasets:
        run, archive = args.root / name, args.archive / name
        try:
            require(
                run.resolve() != archive.resolve(),
                "cannot compare an archive to itself",
            )
            scores = compare(run, archive, name)
            status = "MATCH" if matches(scores, TARGETS[name]) else "MISMATCH"
            print(f"{name}: reference counts and input stream MATCH; Table 1 {status}")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"{name}: reference check failed: {exc}")
            passed = False
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
