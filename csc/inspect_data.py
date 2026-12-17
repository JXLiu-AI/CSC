"""Validate split size and prompt order in a prepared data tree without downloading."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from .data import prepare
from .dependencies import ROOT, TTC
from .evaluate import load_backend


def inspect(backend, args, name):
    dataset, _, tokens = prepare(backend, args, name)
    for index in [0, len(dataset) - 1]:
        image, label = dataset[index]
        if tuple(image.shape) != (3, 224, 224) or not 0 <= int(label) < len(tokens):
            raise ValueError(f"Unexpected image or target at index {index}")
    result = dict(
        count=len(dataset),
        classes=len(tokens),
        prompts_sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
    )
    if name == "SUN397":
        names = [
            p.relative_to(dataset._data_dir).as_posix() for p in dataset._image_files
        ]
        result["file_order_sha256"] = hashlib.sha256(
            "\n".join(names).encode()
        ).hexdigest()
    return result


def main():
    choices = json.loads((ROOT / "configs/targets.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = p.parse_args()
    backend = load_backend()
    root = args.data.resolve(strict=True)
    spec = SimpleNamespace(
        root=str(root),
        imagenet_root=str(root / "ImageNet"),
        evaluate=True,
        batch_size=256,
        num_workers=0,
    )
    os.chdir(TTC)
    errors = []
    for name in args.datasets:
        try:
            meta = inspect(backend, spec, name)
            print(json.dumps({name: meta}), flush=True)
        except Exception as err:
            errors.append(name)
            print(f"{name}: {err}", flush=True)
    if errors:
        raise SystemExit(f"Could not validate: {errors}")


if __name__ == "__main__":
    main()
