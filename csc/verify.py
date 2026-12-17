"""Recompute CSC accuracies from complete, original-protocol evaluation logs."""

import argparse
import json
import math
import re
from pathlib import Path

from .config import REFERENCE_PATH, normalize_config
from .dependencies import CLIP_SHA, REVISION, ROOT


def read(path):
    return json.loads(path.read_text())


TARGETS = read(ROOT / "configs/targets.json")
CONFIG = read(REFERENCE_PATH)
SPLITS = read(ROOT / "configs/splits.json")
METRICS = ("clean_mv", "clean", "robust_mv", "robust")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_run(folder, name):
    meta = read(folder / "manifest.json")
    split = SPLITS[name]
    n = split["count"]
    require(meta["dataset"] == name, "wrong dataset")
    require(meta["limit_batches"] is None, "limited run")
    require(meta.get("sequence") is None, "continuous RNG stream, not a standalone run")
    require(normalize_config(meta["config"]) == CONFIG, "non-reference configuration")
    require(meta["expected"] == n, "wrong split")
    require(meta["prompts_sha256"] == split["prompts_sha256"], "wrong prompts")
    require(meta["ttc"] == REVISION, "wrong TTC version")
    require(meta["checkpoint_sha256"] == CLIP_SHA, "wrong checkpoint")
    result = read(folder / "result.json")
    require(
        re.fullmatch("[0-9a-f]{64}", result["inputs_sha256"]), "invalid input digest"
    )
    batch_size = CONFIG["batch_size"]
    counts = dict.fromkeys(METRICS, 0)
    seen = 0
    with (folder / "batches.jsonl").open() as batches:
        for i, line in enumerate(batches):
            batch = json.loads(line)
            size = min(n - seen, batch_size)
            require(
                size > 0 and batch["batch"] == i and batch["size"] == size,
                f"unexpected or duplicate batch {i}",
            )
            for key in METRICS:
                count = batch["correct"][key]
                require(
                    type(count) is int and 0 <= count <= size, f"invalid {key} count"
                )
                counts[key] += count
            seen += size
    require(seen == n == result["seen"], "partial split")
    require(counts == result["correct"], "totals disagree with batches")
    values = {key: 100 * val / n for key, val in counts.items()}
    for key in METRICS:
        require(
            math.isclose(
                values[key], result["accuracy"][key], abs_tol=1e-10, rel_tol=0
            ),
            f"inconsistent {key} accuracy",
        )
    return [values["clean"], values["robust"]]


def matches(values, targets):
    return all(f"{x:.2f}" == f"{y:.2f}" for x, y in zip(values, targets, strict=True))


def report(root, datasets):
    passed = True
    print("Dataset         Measured C/R     Table 1 C/R      Status")
    for name in datasets:
        try:
            observed = verify_run(root / name, name)
            target = TARGETS[name]
            same = matches(observed, target)
            print(
                f"{name:15} {observed[0]:5.2f}/{observed[1]:5.2f}      "
                f"{target[0]:5.2f}/{target[1]:5.2f}      {'MATCH' if same else 'MISMATCH'}"
            )
            passed &= same
        except (ValueError, KeyError, TypeError, OSError) as ex:
            print(f"{name:15} INCOMPLETE/INVALID: {ex}")
            passed = False
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--datasets", choices=TARGETS, nargs="+", default=list(TARGETS))
    args = parser.parse_args()
    raise SystemExit(0 if report(args.root, args.datasets) else 1)
